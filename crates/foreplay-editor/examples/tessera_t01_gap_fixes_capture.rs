// SPDX-License-Identifier: GPL-3.0-only
//! Wave N G3z — Tessera T-01 gap-fix evidence capture.
//!
//! One release run of the real headless editor UI (`ForeplayEditorApp::render_ui`) produces:
//!
//! 1. **Same-view before/after pair for the persistent 1M node.** The *before* frame is the
//!    editor's normal legacy viewport (`ViewMode3D::LitPbrAgx` → `draw_pbr_agx_viewport` →
//!    `render_viewport_frame`, editor-default rays tier, no reduced config). The *after* frame is
//!    `ViewMode3D::TesseraVisBufGpuDriven` in the same UI, same window/layout, same camera,
//!    same persistent `IrScene` node and no tick between the two frames. The legacy target is
//!    480×300; the GPU-driven target is padded to 512×300 and the editor paints the centred
//!    480 columns (`uv` crop), so the pair is compared after that identical centred crop.
//! 2. **Per-frame view timing.** Host wall around fixed-input 512×300 GPU-driven frames
//!    (`render_frame_gpu_only` = encode+submit; `render_frame` = plus the CPU presentation copy)
//!    and the legacy `UnifiedSceneRenderer` view (`render_legacy_control_frame`, blocking capture,
//!    editor-default ray tier). Also proves identical pixels across two repeated windows.
//!    No GPU timestamps are available and none are claimed.
//! 3. **Authored GLB through the persistent node path.** After the 1M phase the node is removed
//!    and an ordinary `MeshInstance3D` node carrying only `tessera_authored_glb_path` (the
//!    shipped rainline `beech-2.glb`) is inserted through `EditorCommand::InsertNode`; normal
//!    scene sync loads it and the real GPU-driven UI draws it. A forced draw-item cache wipe +
//!    tick proves the node (not an injected item) is the source.
//! 4. **Dispatch count correction evidence.** The receipt reports the corrected per-frame total
//!    from the view (`cull + prepare + 6 = 13`), with `prepare_dispatch_count() = 3`.
//!
//! This is still a headless offscreen UI capture: `desktop_window_screenshot = false`,
//! `t01_closed = false`. Nothing here claims an on-screen presented frame, GPU frame time or a
//! second backend.
//!
//! Usage:
//!   cargo run --release -p foreplay-editor --example tessera_t01_gap_fixes_capture -- \
//!       --out docs/design/tessera-t01-gap-fixes-v1

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::Vec3;
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{ViewMode3D, with_viewport_resident_state};
use foreplay_editor::tessera_authored_glb::{
    TESSERA_AUTHORED_GLB_PROPERTY, tessera_authored_glb_node_path,
    tessera_authored_glb_scene_node, tessera_authored_glb_tri_mesh,
};
use foreplay_editor::tessera_gpu_driven_view::{
    tessera_gpu_driven_1m_scene_node, tessera_gpu_driven_sphere_params_from_node,
};
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{EditorCommand, IrScene, NodeId};
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

const USAGE: &str = "\
tessera_t01_gap_fixes_capture — Wave N G3z same-view before/after, view timing and authored GLB

USAGE:
    cargo run --release -p foreplay-editor --example tessera_t01_gap_fixes_capture -- --out <dir>
        [--width <px>] [--height <px>] [--timing-frames <n>] [--legacy-timing-frames <n>]
        [--warmup <n>]

  --out                    Output directory (created if missing)
  --width / --height       Offscreen editor window size (default 1440×900; the viewport is
                           clamped to 480×300 raw / 512×300 padded exactly as the live editor)
  --timing-frames          GPU-driven frames per timed block (default 48)
  --legacy-timing-frames   legacy UnifiedSceneRenderer timing frames (default 5)
  --warmup                 GPU-driven warm-up frames before timing (default 4)
";

/// Shipped authored GLB (rainline European beech, 5,708 triangles, 3 primitives). Relative to
/// the repository root, which is the documented `cargo run` working directory.
const GLB_REL_PATH: &str = "crates/foreplay-player/src/bin/rainline/data/beech-2.glb";

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    timing_frames: u32,
    legacy_timing_frames: u32,
    warmup: u32,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut out = PathBuf::from("docs/design/tessera-t01-gap-fixes-v1");
        let mut width = 1440u32;
        let mut height = 900u32;
        let mut timing_frames = 48u32;
        let mut legacy_timing_frames = 5u32;
        let mut warmup = 4u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = PathBuf::from(value()?),
                "--width" => width = value()?.parse()?,
                "--height" => height = value()?.parse()?,
                "--timing-frames" => timing_frames = value()?.parse()?,
                "--legacy-timing-frames" => legacy_timing_frames = value()?.parse()?,
                "--warmup" => warmup = value()?.parse()?,
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }
        Ok(Self {
            out,
            width: width.max(640),
            height: height.max(480),
            timing_frames: timing_frames.max(4),
            legacy_timing_frames: legacy_timing_frames.max(2),
            warmup,
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 * fraction).floor() as usize).min(sorted.len() - 1);
    sorted[index]
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v
}

fn timing_stats(samples: &[f64]) -> serde_json::Value {
    let s = sorted(samples);
    json!({
        "samples": s.len(),
        "min_ms": s.first().copied().unwrap_or(0.0),
        "median_ms": percentile(&s, 0.5),
        "p95_ms": percentile(&s, 0.95),
        "max_ms": s.last().copied().unwrap_or(0.0),
        "samples_ms": samples,
    })
}

fn host_loadavg() -> String {
    std::process::Command::new("uptime")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}

/// Offscreen egui_wgpu target that rasterizes the full editor UI exactly as the editor's egui
/// frame tessellates it (same pattern as the G3w 1M scene capture).
struct OffscreenEditorUi {
    renderer: egui_wgpu::Renderer,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl OffscreenEditorUi {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let renderer = egui_wgpu::Renderer::new(device, format, Default::default());
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tessera_t01_gap_fixes_editor_ui_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            renderer,
            target,
            view,
            width,
            height,
        }
    }

    fn frame(
        &mut self,
        ctx: &egui::Context,
        app: &mut ForeplayEditorApp,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        step: u32,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let width = self.width;
        let height = self.height;
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        let rect =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width as f32, height as f32));
        let input = egui::RawInput {
            screen_rect: Some(rect),
            time: Some(f64::from(step) / 60.0),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| app.render_ui(ui));
        for (id, deltas) in out.textures_delta.set.drain() {
            for delta in deltas {
                self.renderer.update_texture(device, queue, id, &delta);
            }
        }
        out.textures_delta.clear();
        let jobs = ctx.tessellate(out.shapes, screen.pixels_per_point);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_t01_gap_fixes_ui_encoder"),
        });
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_t01_gap_fixes_ui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.renderer
                .render(&mut pass.forget_lifetime(), &jobs, &screen);
        }

        let row_bytes = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_t01_gap_fixes_ui_readback"),
            size: u64::from(height) * u64::from(row_bytes),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(extra.into_iter().chain([encoder.finish()]));

        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        let rgba = slice
            .get_mapped_range()?
            .chunks_exact(row_bytes as usize)
            .flat_map(|row| row[..width as usize * 4].iter().copied())
            .collect();
        readback.unmap();
        Ok(rgba)
    }
}

/// Legacy-vs-GPU-driven image comparison after the editor's centred padding crop.
struct SameViewCompare {
    width: u32,
    height: u32,
    padded_width: u32,
    crop_left: u32,
    padded_pixels: u64,
    legacy_background: [u8; 4],
    legacy_mask_pixels: u64,
    gpu_mask_pixels: u64,
    both_pixels: u64,
    only_legacy_pixels: u64,
    only_gpu_driven_pixels: u64,
    coverage_iou: f64,
    pixels_equal: u64,
    pixels_different: u64,
    mean_abs_channel_diff: f64,
    max_channel_diff: u32,
    union_mask_pixels: u64,
    mean_abs_channel_diff_over_union: f64,
    image_different_fraction: f64,
    diff_preview: Vec<u8>,
    gpu_cropped: Vec<u8>,
}

fn compare_same_view(
    legacy: &[u8],
    legacy_width: u32,
    legacy_height: u32,
    gpu: &[u8],
    gpu_width: u32,
    gpu_height: u32,
    gpu_depth_bits: &[u32],
) -> Result<SameViewCompare, String> {
    if gpu_height != legacy_height {
        return Err(format!(
            "same-view pair heights differ: legacy {legacy_height} vs gpu {gpu_height}"
        ));
    }
    if gpu_width < legacy_width || (gpu_width - legacy_width) % 2 != 0 {
        return Err(format!(
            "same-view pair width mismatch: legacy {legacy_width}, gpu {gpu_width} (expected even centred padding)"
        ));
    }
    let crop_left = (gpu_width - legacy_width) / 2;
    let total = (legacy_width * legacy_height) as usize;
    if legacy.len() != total * 4 || gpu.len() != (gpu_width * gpu_height * 4) as usize {
        return Err("same-view pair unexpected RGBA byte count".into());
    }
    if gpu_depth_bits.len() != (gpu_width * gpu_height) as usize {
        return Err("GPU depth bit count does not match GPU target size".into());
    }

    // The legacy background is the dominant flat clear colour; verify it is the border colour.
    let mut colours: BTreeMap<[u8; 4], u64> = BTreeMap::new();
    for px in legacy.chunks_exact(4) {
        *colours.entry([px[0], px[1], px[2], px[3]]).or_default() += 1;
    }
    let (background, background_count) = colours
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .ok_or("legacy image is empty")?;
    if background_count < total as u64 / 2 {
        return Err(format!(
            "legacy background is not dominant ({background_count} of {total} pixels)"
        ));
    }
    for (x, y) in [
        (0u32, 0u32),
        (legacy_width - 1, 0),
        (0, legacy_height - 1),
        (legacy_width - 1, legacy_height - 1),
    ] {
        let i = ((y * legacy_width + x) * 4) as usize;
        if legacy[i..i + 4] != background {
            return Err(format!(
                "legacy corner ({x},{y}) is not the dominant clear colour"
            ));
        }
    }

    let mut legacy_mask_pixels = 0u64;
    let mut gpu_mask_pixels = 0u64;
    let mut both_pixels = 0u64;
    let mut only_legacy_pixels = 0u64;
    let mut only_gpu_driven_pixels = 0u64;
    let mut pixels_equal = 0u64;
    let mut pixels_different = 0u64;
    let mut abs_sum = 0u64;
    let mut max_channel_diff = 0u32;
    let mut union_mask_pixels = 0u64;
    let mut union_abs_sum = 0u64;
    let mut gpu_cropped = vec![0u8; total * 4];
    let mut diff_preview = vec![0u8; total * 4];

    for y in 0..legacy_height {
        for x in 0..legacy_width {
            let li = ((y * legacy_width + x) * 4) as usize;
            let gi = ((y * gpu_width + (x + crop_left)) * 4) as usize;
            let gd = &gpu[gi..gi + 4];
            gpu_cropped[li..li + 4].copy_from_slice(gd);
            let ld = &legacy[li..li + 4];
            let legacy_mask = ld != background;
            let gpu_mask = gpu_depth_bits[(y * gpu_width + (x + crop_left)) as usize] != 0;
            if legacy_mask {
                legacy_mask_pixels += 1;
            }
            if gpu_mask {
                gpu_mask_pixels += 1;
            }
            match (legacy_mask, gpu_mask) {
                (true, true) => both_pixels += 1,
                (true, false) => only_legacy_pixels += 1,
                (false, true) => only_gpu_driven_pixels += 1,
                (false, false) => {}
            }
            let mut local_sum = 0u64;
            let mut local_max = 0u32;
            for c in 0..4 {
                let diff = u32::from(ld[c]).abs_diff(u32::from(gd[c]));
                local_sum += u64::from(diff);
                local_max = local_max.max(diff);
            }
            abs_sum += local_sum;
            max_channel_diff = max_channel_diff.max(local_max);
            if local_max == 0 {
                pixels_equal += 1;
            } else {
                pixels_different += 1;
            }
            if legacy_mask || gpu_mask {
                union_mask_pixels += 1;
                union_abs_sum += local_sum;
            }
            let v = (local_max.min(64) * 4) as u8;
            diff_preview[li] = v;
            diff_preview[li + 1] = v;
            diff_preview[li + 2] = v;
            diff_preview[li + 3] = 255;
        }
    }
    let union = both_pixels + only_legacy_pixels + only_gpu_driven_pixels;
    let coverage_iou = if union > 0 {
        both_pixels as f64 / union as f64
    } else {
        0.0
    };
    Ok(SameViewCompare {
        width: legacy_width,
        height: legacy_height,
        padded_width: gpu_width,
        crop_left,
        padded_pixels: u64::from(gpu_width) * u64::from(gpu_height),
        legacy_background: background,
        legacy_mask_pixels,
        gpu_mask_pixels,
        both_pixels,
        only_legacy_pixels,
        only_gpu_driven_pixels,
        coverage_iou,
        pixels_equal,
        pixels_different,
        mean_abs_channel_diff: abs_sum as f64 / (total as f64 * 4.0),
        max_channel_diff,
        union_mask_pixels,
        mean_abs_channel_diff_over_union: if union_mask_pixels > 0 {
            union_abs_sum as f64 / (union_mask_pixels as f64 * 4.0)
        } else {
            0.0
        },
        image_different_fraction: pixels_different as f64 / total as f64,
        diff_preview,
        gpu_cropped,
    })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_t01_gap_fixes_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    if cfg!(debug_assertions) {
        return Err("this capture must be run with --release (timing benchmark)".into());
    }
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;
    let t_start = Instant::now();
    let loadavg_start = host_loadavg();

    let mut app = ForeplayEditorApp::new("Tessera T-01 gap fixes capture");
    app.set_workspace(EditorWorkspace::Workspace3D);
    app.selected_node = None;
    // The Wave I 1M proof's primary camera (same as G3w): eye (0,0,58.041), fov 15 deg.
    app.camera_3d = Camera3D {
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        distance: 58.041,
        target: Vec3::ZERO,
        fov_y: 15.0_f32.to_radians(),
    };
    // BEFORE: the actual default editor 3D viewport path (no reduced rays/config override).
    app.view_mode_3d = ViewMode3D::LitPbrAgx;

    let editor_gpu = app
        .render_device
        .as_ref()
        .ok_or("editor has no wgpu device")?;
    let adapter_info = editor_gpu
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err("adapter is DeviceType::Cpu (software fallback) — this capture requires hardware".into());
    }
    let adapter_json = json!({
        "name": adapter_info.name,
        "backend": format!("{:?}", adapter_info.backend),
        "device_type": format!("{:?}", adapter_info.device_type),
        "driver": adapter_info.driver,
        "driver_info": adapter_info.driver_info,
        "device": adapter_info.device,
        "vendor": adapter_info.vendor,
        "is_hardware_accelerated_report": editor_gpu.is_hardware_accelerated(),
        "adapter_summary": editor_gpu.adapter_summary(),
        "timestamp_query_feature": editor_gpu
            .adapter()
            .map(|a| a.features().contains(wgpu::Features::TIMESTAMP_QUERY))
            .unwrap_or(false),
    });
    let wgpu_device = editor_gpu
        .device()
        .ok_or("editor has no wgpu device")?
        .clone();
    let wgpu_queue = editor_gpu
        .queue()
        .ok_or("editor has no wgpu queue")?
        .clone();

    let ctx = egui::Context::default();
    foreplay_editor::worldcraft::install_icons(&ctx);
    let mut ui = OffscreenEditorUi::new(&wgpu_device, args.width, args.height);

    // ---- Persistent 1M node (same editor command path as G3w; no draw-item injection) ------
    let node_1m_id = NodeId::new(1, 1).ok_or("invalid NodeId")?;
    let node_1m = tessera_gpu_driven_1m_scene_node(node_1m_id);
    let node_1m_params = tessera_gpu_driven_sphere_params_from_node(&node_1m)
        .ok_or("1M scene node does not carry the displaced-sphere primitive")?;
    app.execute_command(EditorCommand::InsertNode {
        node: node_1m.clone(),
    });
    if app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_1m_id)
        .is_none()
    {
        return Err("EditorCommand::InsertNode did not persist the 1M scene node".into());
    }
    let scene_1m_fscn = app.session.tree.active_scene.to_fscn_string();
    let scene_1m_rt = IrScene::from_fscn_str(&scene_1m_fscn)
        .map_err(|e| format!("persisted 1M .fscn failed to parse: {e:?}"))?;
    let persisted_1m_params = scene_1m_rt
        .nodes
        .get(&node_1m_id)
        .and_then(tessera_gpu_driven_sphere_params_from_node);
    if persisted_1m_params != Some(node_1m_params) {
        return Err("1M scene node parameters changed through .fscn persistence".into());
    }
    let scene_1m_no_mesh_payload =
        !scene_1m_fscn.contains("positions") && scene_1m_fscn.len() < 2048;

    let loop_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);

    // ---- 1. BEFORE: real legacy editor view via the real UI ---------------------------------
    let legacy_ui_started = Instant::now();
    let legacy_ui_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 0)?;
    let legacy_ui_frame_ms = legacy_ui_started.elapsed().as_secs_f64() * 1000.0;
    let (legacy_rgba, legacy_width, legacy_height, legacy_used_hardware_gpu, legacy_rays_label, legacy_config) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            let config = &state.frame_input.config;
            (
                state.rgba_scratch.clone(),
                state.last_render_size[0],
                state.last_render_size[1],
                state.used_hardware_gpu,
                state.rays_tier.label().to_string(),
                json!({
                    "enable_occlusion_culling": config.enable_occlusion_culling,
                    "enable_multimesh_indirect": config.enable_multimesh_indirect,
                    "enable_decals": config.enable_decals,
                    "enable_ssgi": config.enable_ssgi,
                    "enable_ssr": config.enable_ssr,
                    "enable_sss": config.enable_sss,
                    "enable_volumetric_fog": config.enable_volumetric_fog,
                    "enable_taa": config.enable_taa,
                    "rays_enable_rt_shadows": config.rays.enable_rt_shadows,
                    "rays_enable_restir_di": config.rays.enable_restir_di,
                    "rays_enable_rt_gi_bounce": config.rays.enable_rt_gi_bounce,
                    "readback_mode": format!("{:?}", config.readback_mode),
                    "time_seconds": config.time_seconds,
                    "frame_index": config.frame_index,
                    "clear_color": config.scene.clear_color,
                }),
            )
        });
    let legacy_tick_count = app.session.tree.tick_count;
    let node_count_after_legacy = app.session.tree.active_scene.nodes.len();
    if legacy_rgba.len() != (legacy_width * legacy_height * 4) as usize {
        return Err("legacy viewport buffer size does not match last_render_size".into());
    }

    // ---- 1. AFTER: same UI, same node, same camera/tick, GPU-driven view mode ---------------
    app.view_mode_3d = ViewMode3D::TesseraVisBufGpuDriven;
    let gpu_ui1_started = Instant::now();
    let _gpu_ui1_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 1)?;
    let gpu_ui_frame_1_ms = gpu_ui1_started.elapsed().as_secs_f64() * 1000.0;
    // Enable the capture-only per-frame wgpu Validation scope after the view exists.
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        if let Some(view) = state.tessera_gpu_driven_view.as_mut() {
            view.set_validation_scope(true);
        }
    });
    let gpu_ui2_started = Instant::now();
    let gpu_ui2_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 2)?;
    let gpu_ui_frame_2_ms = gpu_ui2_started.elapsed().as_secs_f64() * 1000.0;
    let after_tick_count = app.session.tree.tick_count;

    #[allow(clippy::type_complexity)]
    let (
        gpu_rgba,
        gpu_width,
        gpu_height,
        gpu_frames_rendered,
        builds_after_1m,
        validation_creation_error,
        validation_render_error,
        validation_creation_checked,
        validation_render_scopes,
        view_counts,
        scene_digest,
        cull_dispatch_count,
        prepare_dispatch_count,
        total_compute_dispatches,
        vram,
        dispatch_summary,
    ) = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        let view = state.tessera_gpu_driven_view.as_ref()?;
        let dispatch = view.dispatch_counts();
        Some((
            view.last_frame_rgba.clone(),
            view.width,
            view.height,
            view.frames_rendered,
            state.tessera_gpu_driven_view_builds,
            view.validation_creation_error.clone(),
            view.validation_render_error.clone(),
            view.validation_creation_checked,
            view.validation_render_scopes,
            view.counts.clone(),
            view.scene_digest,
            view.cull_dispatch_count(),
            view.prepare_dispatch_count(),
            view.total_compute_dispatches(),
            *view.vram_stats(),
            json!({
                "hierarchy_cull_dispatches": view.cull_dispatch_count(),
                "prepare_dispatches": view.prepare_dispatch_count(),
                "total_cull_passes": view.cull_dispatch_count() + view.prepare_dispatch_count(),
                "produce_dispatches": 1,
                "clear_dispatches": 1,
                "raster_indirect_dispatches": 1,
                "finalize_dispatches": 1,
                "hw_fallback_dispatches": 1,
                "shade_dispatches": 1,
                "composite_graphics_passes": 1,
                "total_compute_dispatches": view.total_compute_dispatches(),
                "raster_indirect": dispatch.raster_indirect,
                "raster_workgroups_capacity_grid": dispatch.raster_workgroups,
                "clear_workgroups": dispatch.clear_workgroups,
                "shade_workgroups": dispatch.shade_workgroups,
                "composite_vertices": dispatch.composite_vertices,
                "composite_instances": dispatch.composite_instances,
                "culler_buffer_count": view.culler_buffer_count(),
                "culler_buffer_bytes": view.culler_buffer_bytes(),
            }),
        ))
    })
    .ok_or("the editor viewport did not build a GPU-driven Tessera VisBuf view")?;
    if let Some(error) = &validation_creation_error {
        return Err(format!("wgpu Validation error during view creation: {error}").into());
    }
    if let Some(error) = &validation_render_error {
        return Err(format!("wgpu Validation error during view render: {error}").into());
    }
    if !validation_creation_checked || validation_render_scopes == 0 {
        return Err("wgpu Validation error-scope instrumentation did not run".into());
    }
    if builds_after_1m != 1 {
        return Err(format!("expected 1 persistent 1M view build, saw {builds_after_1m}").into());
    }
    if legacy_tick_count != after_tick_count {
        return Err("a tick happened between the before/after same-view frames".into());
    }
    if global_draw_items_len_is_not_one(&ctx, &app) {
        return Err("the viewport draw-item list is not exactly the persistent 1M node".into());
    }

    // Verification-only readbacks (after the two UI frames; never part of the draw path).
    let (cull_1m, produced_1m, frame_1m) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<_, String> {
            let view = state
                .tessera_gpu_driven_view
                .as_ref()
                .ok_or("no GPU-driven view")?;
            let device = app.render_device.as_ref().ok_or("no render device")?;
            Ok((
                view.verification_cull_readback(device)?,
                view.verification_work_items(device)?,
                view.verification_snapshot(device)?,
            ))
        })?;
    if cull_1m.selected_count != 3_787 || produced_1m.produced_count != 3_787 {
        return Err(format!(
            "1M GPU selection changed: cull {} / produced {} (expected 3,787)",
            cull_1m.selected_count, produced_1m.produced_count
        )
        .into());
    }
    let covered_1m = frame_1m.covered_pixel_count();
    if covered_1m != 31_027 {
        return Err(format!("1M GPU covered pixels {covered_1m} != 31,027").into());
    }
    if view_counts.source_triangles != 1_006_560 || view_counts.dag_clusters != 20_971 {
        return Err("1M scene source/DAG counts changed".into());
    }
    if total_compute_dispatches != 13
        || cull_dispatch_count != 4
        || prepare_dispatch_count != 3
    {
        return Err(format!(
            "dispatch count is not the corrected 13: cull {cull_dispatch_count} + prepare {prepare_dispatch_count} + 6 = {total_compute_dispatches}"
        )
        .into());
    }

    // ---- 1. compare the same-view pair ------------------------------------------------------
    let same_view = compare_same_view(
        &legacy_rgba,
        legacy_width,
        legacy_height,
        &gpu_rgba,
        gpu_width,
        gpu_height,
        &frame_1m.depth_bits,
    )
    .map_err(|e| format!("same-view compare failed: {e}"))?;
    if same_view.coverage_iou < 0.99 {
        return Err(format!(
            "same-view coverage IoU {:.6} < 0.99",
            same_view.coverage_iou
        )
        .into());
    }
    let before_png = args.out.join("before_legacy_ui_view_1m.png");
    RgbaImage::from_raw(legacy_width, legacy_height, legacy_rgba.clone())
        .ok_or("unexpected legacy buffer size")?
        .save(&before_png)?;
    let after_png = args.out.join("after_gpu_driven_ui_view_1m.png");
    RgbaImage::from_raw(legacy_width, legacy_height, same_view.gpu_cropped.clone())
        .ok_or("unexpected cropped GPU buffer size")?
        .save(&after_png)?;
    let after_padded_png = args.out.join("after_gpu_driven_ui_view_1m_padded.png");
    RgbaImage::from_raw(gpu_width, gpu_height, gpu_rgba.clone())
        .ok_or("unexpected GPU buffer size")?
        .save(&after_padded_png)?;
    let diff_png = args.out.join("diff_1m.png");
    RgbaImage::from_raw(legacy_width, legacy_height, same_view.diff_preview.clone())
        .ok_or("unexpected diff buffer size")?
        .save(&diff_png)?;
    let legacy_ui_png_path = args.out.join("editor_ui_before_legacy_1m.png");
    RgbaImage::from_raw(args.width, args.height, legacy_ui_png)
        .ok_or("unexpected legacy UI screenshot size")?
        .save(&legacy_ui_png_path)?;
    let gpu_ui_png_path = args.out.join("editor_ui_after_gpu_driven_1m.png");
    RgbaImage::from_raw(args.width, args.height, gpu_ui2_png)
        .ok_or("unexpected GPU UI screenshot size")?
        .save(&gpu_ui_png_path)?;
    fs::write(args.out.join("tessera_1m_scene.fscn"), &scene_1m_fscn)?;

    // ---- 2. per-frame view timing (fixed camera/time; release host wall) --------------------
    let cam_512 = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.tessera_gpu_driven_last_camera.clone()
    })
    .ok_or("GPU-driven view state has no camera")?;
    let lights = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.frame_input.lights.clone()
    });
    let time_sec = app.session.tree.tick_count as f32 / 60.0;

    for _ in 0..args.warmup {
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<(), String> {
            let device = app.render_device.as_ref().ok_or("no render device")?;
            let view = state
                .tessera_gpu_driven_view
                .as_mut()
                .ok_or("no GPU-driven view")?;
            view.render_frame_gpu_only(device, &cam_512, time_sec, &lights)
                .map(|_| ())
        })?;
    }
    let mut gpu_only_ms = Vec::with_capacity(args.timing_frames as usize);
    for _ in 0..args.timing_frames {
        let started = Instant::now();
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<(), String> {
            let device = app.render_device.as_ref().ok_or("no render device")?;
            let view = state
                .tessera_gpu_driven_view
                .as_mut()
                .ok_or("no GPU-driven view")?;
            view.render_frame_gpu_only(device, &cam_512, time_sec, &lights)
                .map(|_| ())
        })?;
        gpu_only_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    let pixel_hash_block1 = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<String, String> {
        let device = app.render_device.as_ref().ok_or("no render device")?;
        let view = state
            .tessera_gpu_driven_view
            .as_ref()
            .ok_or("no GPU-driven view")?;
        Ok(sha256_hex(&view.verification_snapshot(device)?.to_rgba8_bytes()))
    })?;
    // Second identical block: proves deterministic pixel output for identical inputs.
    let mut gpu_only_block2_ms = Vec::with_capacity(args.timing_frames as usize);
    for _ in 0..args.timing_frames {
        let started = Instant::now();
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<(), String> {
            let device = app.render_device.as_ref().ok_or("no render device")?;
            let view = state
                .tessera_gpu_driven_view
                .as_mut()
                .ok_or("no GPU-driven view")?;
            view.render_frame_gpu_only(device, &cam_512, time_sec, &lights)
                .map(|_| ())
        })?;
        gpu_only_block2_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    let pixel_hash_block2 = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<String, String> {
        let device = app.render_device.as_ref().ok_or("no render device")?;
        let view = state
            .tessera_gpu_driven_view
            .as_ref()
            .ok_or("no GPU-driven view")?;
        Ok(sha256_hex(&view.verification_snapshot(device)?.to_rgba8_bytes()))
    })?;
    let deterministic_frames = pixel_hash_block1 == pixel_hash_block2;
    if !deterministic_frames {
        return Err("identical fixed-input GPU-driven frames did not produce the same pixels".into());
    }

    // Presentation-copy variant: exactly what the editor viewport calls (`render_frame`).
    let presentation_frames = args.timing_frames;
    for _ in 0..2 {
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<(), String> {
            let device = app.render_device.as_ref().ok_or("no render device")?;
            let view = state
                .tessera_gpu_driven_view
                .as_mut()
                .ok_or("no GPU-driven view")?;
            view.render_frame(device, &cam_512, time_sec, &lights).map(|_| ())
        })?;
    }
    let mut gpu_presenting_ms = Vec::with_capacity(presentation_frames as usize);
    for _ in 0..presentation_frames {
        let started = Instant::now();
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<(), String> {
            let device = app.render_device.as_ref().ok_or("no render device")?;
            let view = state
                .tessera_gpu_driven_view
                .as_mut()
                .ok_or("no GPU-driven view")?;
            view.render_frame(device, &cam_512, time_sec, &lights).map(|_| ())
        })?;
        gpu_presenting_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }

    // Legacy "current path" total frame at the same camera / 512×300 target: the editor's
    // UnifiedSceneRenderer control entry (same config/ray tier as the legacy UI frame above,
    // blocking capture so each sample is a complete frame including the readback).
    let mut legacy_timing_used_hardware_gpu = legacy_used_hardware_gpu;
    // One untimed warm-up so the first 512x300 legacy sample does not carry one-time setup.
    let legacy_warmup_started = Instant::now();
    let legacy_warmup = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.render_legacy_control_frame(&app, &cam_512, gpu_width, gpu_height)
    });
    let legacy_warmup_ms = legacy_warmup_started.elapsed().as_secs_f64() * 1000.0;
    match legacy_warmup {
        Some(frame) => legacy_timing_used_hardware_gpu &= frame.used_hardware_gpu,
        None => return Err("legacy UnifiedSceneRenderer warm-up returned None".into()),
    }
    let mut legacy_timing_ms = Vec::with_capacity(args.legacy_timing_frames as usize);
    for _ in 0..args.legacy_timing_frames {
        let started = Instant::now();
        let control = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state.render_legacy_control_frame(&app, &cam_512, gpu_width, gpu_height)
        });
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        match control {
            Some(frame) => {
                legacy_timing_used_hardware_gpu &= frame.used_hardware_gpu;
                legacy_timing_ms.push(ms);
            }
            None => return Err("legacy UnifiedSceneRenderer control returned None (no frame)".into()),
        }
    }
    let gpu_presenting_p95 = percentile(&sorted(&gpu_presenting_ms), 0.95);
    let legacy_p95 = percentile(&sorted(&legacy_timing_ms), 0.95);
    let gpu_only_p95 = percentile(&sorted(&gpu_only_ms), 0.95);

    // ---- 3. authored GLB through the persistent node path -----------------------------------
    let (_hero_mesh, hero_stats) = tessera_authored_glb_tri_mesh(GLB_REL_PATH)
        .map_err(|e| format!("authored GLB beech-2 load failed: {e}"))?;
    app.execute_command(EditorCommand::RemoveNode { node: node_1m });
    if app
        .session
        .tree
        .active_scene
        .nodes
        .contains_key(&node_1m_id)
    {
        return Err("1M node was not removed before the authored-GLB phase".into());
    }
    let hero_node_id = NodeId::new(1, 2).ok_or("invalid NodeId")?;
    let hero_node = tessera_authored_glb_scene_node(hero_node_id, "Beech2Authored", GLB_REL_PATH);
    app.execute_command(EditorCommand::InsertNode { node: hero_node });
    let hero_scene_fscn = app.session.tree.active_scene.to_fscn_string();
    let hero_rt = IrScene::from_fscn_str(&hero_scene_fscn)
        .map_err(|e| format!("persisted hero .fscn failed to parse: {e:?}"))?;
    let hero_rt_node = hero_rt
        .nodes
        .get(&hero_node_id)
        .ok_or("persisted hero .fscn does not contain the hero node")?;
    if tessera_authored_glb_node_path(hero_rt_node) != Some(GLB_REL_PATH) {
        return Err("persisted hero node lost its tessera_authored_glb_path".into());
    }
    if hero_rt_node.properties.len() != 1
        || hero_rt_node.properties.contains_key("positions")
        || hero_scene_fscn.contains("positions")
        || hero_scene_fscn.len() > 2048
    {
        return Err("hero .fscn must carry the path only (no mesh arrays)".into());
    }
    let bounds_min = Vec3::from_array(hero_stats.bounds_min);
    let bounds_max = Vec3::from_array(hero_stats.bounds_max);
    let hero_center = (bounds_min + bounds_max) * 0.5;
    let hero_radius = ((bounds_max - bounds_min).length() * 0.5).max(0.1);
    let hero_fov = 40.0_f32.to_radians();
    let hero_distance = hero_radius / (hero_fov * 0.5).sin() * 1.15;
    app.camera_3d = Camera3D {
        yaw: -0.62,
        pitch: 0.10,
        distance: hero_distance,
        target: hero_center,
        fov_y: hero_fov,
    };
    app.selected_node = Some(hero_node_id);
    app.session.verify_headless_ticks(1);
    let hero_ui1_started = Instant::now();
    let _hero_ui1_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 3)?;
    let hero_ui_frame_1_ms = hero_ui1_started.elapsed().as_secs_f64() * 1000.0;
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        if let Some(view) = state.tessera_gpu_driven_view.as_mut() {
            view.set_validation_scope(true);
        }
    });
    let hero_ui2_started = Instant::now();
    let hero_ui2_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 4)?;
    let hero_ui_frame_2_ms = hero_ui2_started.elapsed().as_secs_f64() * 1000.0;
    let (hero_rgba, hero_w, hero_h, hero_frames_rendered, hero_builds, hero_view_counts, hero_scene_digest, hero_creation_err, hero_render_err, hero_validation_scopes) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            let view = state.tessera_gpu_driven_view.as_ref()?;
            Some((
                view.last_frame_rgba.clone(),
                view.width,
                view.height,
                view.frames_rendered,
                state.tessera_gpu_driven_view_builds,
                view.counts.clone(),
                view.scene_digest,
                view.validation_creation_error.clone(),
                view.validation_render_error.clone(),
                view.validation_render_scopes,
            ))
        })
        .ok_or("hero GPU-driven view missing after first hero UI frame")?;
    if let Some(error) = hero_creation_err.as_ref().or(hero_render_err.as_ref()) {
        return Err(format!("hero GPU-driven view validation error: {error}").into());
    }
    if hero_builds != 2 {
        return Err(format!("expected 2 total persistent view builds (1M + hero), saw {hero_builds}").into());
    }
    if hero_view_counts.source_triangles != hero_stats.triangles
        || hero_view_counts.source_vertices != hero_stats.vertices
    {
        return Err(format!(
            "hero view geometry {} tris / {} verts != authored GLB {} tris / {} verts",
            hero_view_counts.source_triangles,
            hero_view_counts.source_vertices,
            hero_stats.triangles,
            hero_stats.vertices
        )
        .into());
    }
    let (hero_cull, hero_produced, hero_frame) = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| -> Result<_, String> {
        let view = state.tessera_gpu_driven_view.as_ref().ok_or("no hero view")?;
        let device = app.render_device.as_ref().ok_or("no render device")?;
        Ok((
            view.verification_cull_readback(device)?,
            view.verification_work_items(device)?,
            view.verification_snapshot(device)?,
        ))
    })?;
    let hero_covered = hero_frame.covered_pixel_count();
    if hero_cull.selected_count == 0 || hero_produced.produced_count != hero_cull.selected_count {
        return Err(format!(
            "hero GPU selection failed: selected {} produced {}",
            hero_cull.selected_count, hero_produced.produced_count
        )
        .into());
    }
    if hero_covered == 0 {
        return Err("hero GPU-driven frame covered 0 pixels".into());
    }
    let hero_glb_png = args.out.join("hero_beech2_gpu_driven.png");
    RgbaImage::from_raw(hero_w, hero_h, hero_rgba)
        .ok_or("unexpected hero frame size")?
        .save(&hero_glb_png)?;
    let hero_ui_png_path = args.out.join("editor_ui_hero_beech2.png");
    RgbaImage::from_raw(args.width, args.height, hero_ui2_png)
        .ok_or("unexpected hero UI screenshot size")?
        .save(&hero_ui_png_path)?;
    fs::write(args.out.join("tessera_beech2_scene.fscn"), &hero_scene_fscn)?;

    // Forced resync: wipe the cached draw items, tick, and require the next UI frame to
    // regenerate the hero draw item from the persistent node without rebuilding the view.
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.frame_input.draw_items.clear();
    });
    app.session.verify_headless_ticks(1);
    let _hero_ui3_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, 5)?;
    let (hero_items_after_resync, hero_builds_after_resync, hero_frames_after_resync, hero_draw_digest_unchanged) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            (
                state.frame_input.draw_items.len(),
                state.tessera_gpu_driven_view_builds,
                state.tessera_gpu_driven_view.as_ref().map_or(0, |v| v.frames_rendered),
                state.tessera_gpu_driven_view.as_ref().map(|v| v.scene_digest == hero_scene_digest),
            )
        });
    if hero_items_after_resync != 1
        || hero_builds_after_resync != hero_builds
        || hero_draw_digest_unchanged != Some(true)
    {
        return Err(format!(
            "hero forced resync failed: items {}, builds {} (was {}), digest unchanged {:?}",
            hero_items_after_resync, hero_builds_after_resync, hero_builds, hero_draw_digest_unchanged
        )
        .into());
    }

    let loop_validation_error = pollster::block_on(loop_scope.pop());
    if let Some(error) = &loop_validation_error {
        return Err(format!(
            "wgpu Validation error during the whole capture: {error}"
        )
        .into());
    }

    // ---- receipt ---------------------------------------------------------------------------
    let gpu_only_all = [gpu_only_ms.clone(), gpu_only_block2_ms.clone()].concat();
    let timing = json!({
        "protocol": "release build; one fixed 512x300 camera/time/lights, persistent GPU-driven view; wall-clock Instant around each view call; no GPU timestamps are taken or claimed (adapter TIMESTAMP_QUERY feature recorded only as a fact, the view does not use it)",
        "what_is_timed": {
            "gpu_driven_encode_submit": "render_frame_gpu_only: cull + produce + clear + indirect raster + finalize + HW fallback + shade + composite encode + submit (no readback, no present)",
            "gpu_driven_presenting": "render_frame: the above plus the editor's CPU presentation readback (last_frame_rgba) — what ViewMode3D::TesseraVisBufGpuDriven calls via render_tessera_gpu_driven_frame",
            "legacy_unified": "Viewport3dResidentState::render_legacy_control_frame at the same 512x300 camera, editor-default RaysHouseTier::M1RtShadows, blocking capture — the existing UnifiedSceneRenderer current path as one complete frame including its readback",
        },
        "gpu_driven_encode_submit": timing_stats(&gpu_only_all),
        "gpu_driven_encode_submit_block1": timing_stats(&gpu_only_ms),
        "gpu_driven_encode_submit_block2": timing_stats(&gpu_only_block2_ms),
        "gpu_driven_presenting": timing_stats(&gpu_presenting_ms),
        "legacy_unified": timing_stats(&legacy_timing_ms),
        "warmup_frames": args.warmup,
        "deterministic_fixed_input_frames": {
            "definition": "two separate runs of N identical fixed-input GPU-driven frames; their verification pixel SHA-256 must be equal",
            "block1_rgba_sha256": pixel_hash_block1,
            "block2_rgba_sha256": pixel_hash_block2,
            "equal": deterministic_frames,
        },
        "legacy_timing_used_hardware_gpu": legacy_timing_used_hardware_gpu,
        "legacy_unified_warmup_ms": legacy_warmup_ms,
        "legacy_ui_before_frame_ms": legacy_ui_frame_ms,
        "gpu_driven_ui_frame_1_ms_including_one_time_build": gpu_ui_frame_1_ms,
        "gpu_driven_ui_frame_2_ms": gpu_ui_frame_2_ms,
        "comparison": {
            "gpu_driven_presenting_p95_le_legacy_unified_p95": gpu_presenting_p95 <= legacy_p95,
            "gpu_driven_presenting_p95_ms": gpu_presenting_p95,
            "legacy_unified_p95_ms": legacy_p95,
            "gpu_driven_encode_submit_p95_ms": gpu_only_p95,
            "ratio_legacy_over_gpu_presenting_p95": if gpu_presenting_p95 > 0.0 { legacy_p95 / gpu_presenting_p95 } else { 0.0 },
        },
        "caveats": [
            "Host wall times are noisy under other machine load; the load average at start/end is recorded.",
            "No GPU timestamp query is encoded inside the view; these numbers are host encode+submit (gpu_only) or host wall to a blocking readback (legacy) and must not be read as GPU execution time.",
            "The legacy benchmark uses the editor's UnifiedSceneRenderer control entry at 512x300 with its default ray tier, blocking capture; the live legacy UI path at 480x300 uses AsyncStagingRing after its first frame. The legacy UI before-frame time is recorded separately.",
            "The benchmark compares per-view-call times, not the whole egui UI frame. The GPU-driven UI frame timings are recorded but include UI tessellation and the one-time 1M DAG build on frame 1.",
        ],
    });

    let checks = json!({
        "same_view_before_legacy_used_hardware_gpu": legacy_used_hardware_gpu,
        "same_view_coverage_iou_ge_0_99": same_view.coverage_iou >= 0.99,
        "dispatch_total_is_13": total_compute_dispatches == 13,
        "gpu_driven_presenting_p95_le_legacy_unified_p95": gpu_presenting_p95 <= legacy_p95,
        "deterministic_fixed_input_frames_equal": deterministic_frames,
        "hero_authored_glb_through_persistent_node": hero_view_counts.source_triangles == hero_stats.triangles,
        "hero_visible_pixels": hero_covered > 0,
        "hero_forced_resync_kept_one_build": hero_builds_after_resync == hero_builds,
        "no_validation_errors": loop_validation_error.is_none() && validation_creation_error.is_none() && validation_render_error.is_none() && hero_creation_err.is_none() && hero_render_err.is_none(),
        "no_desktop_window_claim": true,
    });
    let all_checks_pass = checks
        .as_object()
        .map(|o| o.values().all(|v| v.as_bool() == Some(true)))
        .unwrap_or(false);
    let loadavg_end = host_loadavg();

    let receipt = json!({
        "schema": "foreplay.tessera_t01_gap_fixes.v1",
        "date": "2026-12-22",
        "board_item": "Wave N G3z",
        "mode": "ENGINE R&D / Track X / Wave N G3z (Tessera T-01 gap-fix evidence)",
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "t01_closed": false,
        "all_checks_pass": all_checks_pass,
        "checks": &checks,
        "adapter": adapter_json,
        "host": {
            "loadavg_start": loadavg_start,
            "loadavg_end": loadavg_end,
            "total_capture_wall_ms": t_start.elapsed().as_secs_f64() * 1000.0,
        },
        "ui": {
            "path": "ForeplayEditorApp::render_ui -> tabs::viewport_3d::show -> draw_pbr_agx_viewport (before) / draw_tessera_gpu_driven_viewport (after) -> offscreen egui_wgpu target",
            "ui_window": [args.width, args.height],
            "mode_before": "ViewMode3D::LitPbrAgx",
            "mode_after": "ViewMode3D::TesseraVisBufGpuDriven",
            "offscreen": true,
            "desktop_window": false,
        },
        "persistent_1m_node": {
            "inserted_through": "ForeplayEditorApp::execute_command(EditorCommand::InsertNode { node }) BEFORE UI frame 0",
            "node_id": {"index": node_1m_id.index, "generation": node_1m_id.generation.get()},
            "parameters": {"stacks": node_1m_params.0, "slices": node_1m_params.1, "radius": node_1m_params.2},
            "fscn_bytes": scene_1m_fscn.len(),
            "fscn_sha256": sha256_hex(scene_1m_fscn.as_bytes()),
            "fscn_round_trips_parameters": true,
            "fscn_has_no_mesh_payload": scene_1m_no_mesh_payload,
            "fscn_written": "tessera_1m_scene.fscn",
            "draw_item_injection_used": false,
            "draw_items_before_after": 1,
            "view_builds": builds_after_1m,
            "ticks_between_before_and_after": 0,
            "tick_count_after": after_tick_count,
        },
        "same_view_before_after": {
            "what": "real editor UI same-view pair: legacy LitPbrAgx viewport then GPU-driven viewport, same UI/window/layout, same persistent 1M node, same camera, same tick (0), same lighting; editor-default legacy ray tier (not reduced)",
            "before": {
                "path": "app.render_ui -> draw_pbr_agx_viewport -> Viewport3dResidentState::render_viewport_frame -> UnifiedSceneRenderer",
                "used_hardware_gpu": legacy_used_hardware_gpu,
                "rays_tier": legacy_rays_label,
                "legacy_config": legacy_config,
                "width": legacy_width,
                "height": legacy_height,
                "rgba_sha256": sha256_hex(&legacy_rgba),
                "png": "before_legacy_ui_view_1m.png",
                "ui_frame_ms": legacy_ui_frame_ms,
            },
            "after": {
                "path": "app.render_ui -> draw_tessera_gpu_driven_viewport -> sync_scene_into_reusable_input -> render_tessera_gpu_driven_frame",
                "padded_width": gpu_width,
                "height": gpu_height,
                "crop_left_columns": same_view.crop_left,
                "crop_right_columns": same_view.crop_left,
                "compared_width": legacy_width,
                "rationale": "the GPU-driven target is padded to a multiple of 64 and the editor paints the centred raw viewport (uv crop), so the centred 480 columns are exactly the pixels the legacy 480-wide view shows; padded frame saved separately",
                "padded_rgba_sha256": sha256_hex(&gpu_rgba),
                "cropped_rgba_sha256": sha256_hex(&same_view.gpu_cropped),
                "png": "after_gpu_driven_ui_view_1m.png",
                "padded_png": "after_gpu_driven_ui_view_1m_padded.png",
                "ui_frame_ms": gpu_ui_frame_2_ms,
            },
            "common": {
                "camera_eye": cam_512.position.to_array(),
                "camera_fov_y_radians": cam_512.fov_y_radians,
                "camera_near": cam_512.near,
                "camera_far": cam_512.far,
                "camera_aspect_gpu_padded": cam_512.aspect_ratio,
                "tick_count": after_tick_count,
                "time_seconds": time_sec,
                "node_count_after_legacy": node_count_after_legacy,
                "scene_node": "Tessera1MDisplacedSphere",
            },
            "pixel_diff": {
                "pixels_total": same_view.width * same_view.height,
                "pixels_equal": same_view.pixels_equal,
                "pixels_different": same_view.pixels_different,
                "different_fraction": same_view.image_different_fraction,
                "mean_abs_channel_diff_0_255": same_view.mean_abs_channel_diff,
                "max_channel_diff_0_255": same_view.max_channel_diff,
                "mean_abs_channel_diff_over_union_mask": same_view.mean_abs_channel_diff_over_union,
                "note": "the two views use different shading/clear colour so a whole-frame colour equality is not expected; coverage IoU is the geometry/visibility comparison, and the diff is recorded honestly",
                "diff_png": "diff_1m.png",
            },
            "coverage": {
                "legacy_background_rgba": same_view.legacy_background,
                "legacy_mask_pixels": same_view.legacy_mask_pixels,
                "gpu_mask_pixels_from_depth_bits": same_view.gpu_mask_pixels,
                "both_pixels": same_view.both_pixels,
                "only_legacy_pixels": same_view.only_legacy_pixels,
                "only_gpu_driven_pixels": same_view.only_gpu_driven_pixels,
                "union_pixels": same_view.union_mask_pixels,
                "coverage_iou": same_view.coverage_iou,
                "what": "legacy mask = pixel differs from the dominant legacy clear colour; GPU mask = compressed depth bits != 0 in the same centred crop",
            },
        },
        "dispatch": {
            "total_compute_dispatches_per_frame": total_compute_dispatches,
            "count_formula": "cull dispatches 4 + prepare dispatches 3 + produce 1 + clear 1 + indirect raster 1 + finalize 1 + indirect HW fallback 1 + shade 1 = 13 (+ composite graphics pass)",
            "corrected_from_wave_m_receipt_total": 10,
            "hierarchy_cull_dispatches": cull_dispatch_count,
            "prepare_dispatches": prepare_dispatch_count,
            "prepare_workgroups_per_dispatch": [1, 1, 1],
            "prepare_note": "cs_hierarchy_prepare_dispatch after every non-bottom non-empty LOD level (NaniteClusterHierarchyCullerGpu::prepare_dispatch_count())",
            "breakdown": dispatch_summary,
            "cull_schedule_top_down": cull_1m.dispatched_workgroups,
            "cull_selected_clusters": cull_1m.selected_count,
            "cull_selected_by_lod": cull_1m.selected_by_lod(),
            "produced_work_items": produced_1m.produced_count,
            "raster_indirect_args_readback": produced_1m.raster_dispatch,
        },
        "scene_1m_view": {
            "counts": {
                "draw_items": view_counts.draw_items,
                "instances": view_counts.instances,
                "source_vertices": view_counts.source_vertices,
                "source_triangles": view_counts.source_triangles,
                "dag_clusters": view_counts.dag_clusters,
                "dag_lod_count": view_counts.dag_lod_count,
                "dag_clusters_per_lod": view_counts.dag_clusters_per_lod,
                "dag_triangles_per_lod": view_counts.dag_triangles_per_lod,
                "dag_total_cluster_triangles": view_counts.dag_total_cluster_triangles,
                "dag_edges": view_counts.dag_edges,
                "dag_roots": view_counts.dag_roots,
                "dag_leaves": view_counts.dag_leaves,
            },
            "scene_digest": scene_digest,
            "covered_pixels_gpu": covered_1m,
            "covered_fraction": covered_1m as f64 / (u64::from(gpu_width) * u64::from(gpu_height)) as f64,
            "frames_rendered_after_two_ui_frames": gpu_frames_rendered,
            "validation_creation_error": validation_creation_error,
            "validation_render_error": validation_render_error,
            "validation_creation_checked": validation_creation_checked,
            "validation_render_scopes": validation_render_scopes,
            "vram_stats": {
                "compressed_geometry_bytes": vram.compressed_geometry_bytes,
                "equivalent_uncompressed_bytes": vram.equivalent_uncompressed_bytes,
                "compression_ratio": vram.compression_ratio,
                "uncompressed_vertex_buffer_bytes": vram.uncompressed_vertex_buffer_bytes,
            },
        },
        "timing": &timing,
        "hero_beech2": {
            "asset": {
                "path_relative_to_repo_root": GLB_REL_PATH,
                "file_bytes": hero_stats.file_bytes,
                "file_sha256": sha256_hex(&fs::read(GLB_REL_PATH)?),
                "triangles": hero_stats.triangles,
                "vertices": hero_stats.vertices,
                "nodes_with_mesh": hero_stats.nodes_with_mesh,
                "primitives_total": hero_stats.primitives_total,
                "primitives_non_triangle": hero_stats.primitives_non_triangle,
                "primitives_merged": hero_stats.primitives_merged,
                "material_names": hero_stats.material_names,
                "bounds_min": hero_stats.bounds_min,
                "bounds_max": hero_stats.bounds_max,
                "authority": "shipped rainline/data/beech-2.glb (European Beech, tevy; see its PROVENANCE.md)",
            },
            "persistent_node": {
                "property": TESSERA_AUTHORED_GLB_PROPERTY,
                "property_count": 1,
                "inserted_through": "EditorCommand::InsertNode after EditorCommand::RemoveNode of the 1M node",
                "fscn_bytes": hero_scene_fscn.len(),
                "fscn_sha256": sha256_hex(hero_scene_fscn.as_bytes()),
                "fscn_round_trips_path": true,
                "fscn_has_no_mesh_payload": true,
                "fscn_written": "tessera_beech2_scene.fscn",
                "draw_item_injection_used": false,
                "forced_resync": {
                    "wiped_cached_draw_items": true,
                    "ticked": true,
                    "draw_items_after": hero_items_after_resync,
                    "view_builds_after": hero_builds_after_resync,
                    "frames_rendered_after": hero_frames_after_resync,
                    "view_reused_same_scene_digest": hero_draw_digest_unchanged == Some(true),
                },
            },
            "view": {
                "mode": "ViewMode3D::TesseraVisBufGpuDriven through the real editor UI (app.render_ui)",
                "width": hero_w,
                "height": hero_h,
                "source_triangles": hero_view_counts.source_triangles,
                "source_vertices": hero_view_counts.source_vertices,
                "dag_clusters": hero_view_counts.dag_clusters,
                "dag_lod_count": hero_view_counts.dag_lod_count,
                "dag_clusters_per_lod": hero_view_counts.dag_clusters_per_lod,
                "selected_clusters": hero_cull.selected_count,
                "produced_work_items": hero_produced.produced_count,
                "cull_overflow": hero_cull.overflow,
                "produced_overflow": hero_produced.overflow,
                "covered_pixels": hero_covered,
                "covered_fraction": hero_covered as f64 / (u64::from(hero_w) * u64::from(hero_h)) as f64,
                "frames_rendered_after_two_ui_frames": hero_frames_rendered,
                "view_builds_total_after_hero": hero_builds,
                "validation_render_scopes": hero_validation_scopes,
                "scene_digest": hero_scene_digest,
                "png": "hero_beech2_gpu_driven.png",
                "ui_png": "editor_ui_hero_beech2.png",
                "ui_frame_1_ms_including_dag_build": hero_ui_frame_1_ms,
                "ui_frame_2_ms": hero_ui_frame_2_ms,
            },
            "camera": {
                "target": hero_center.to_array(),
                "distance": hero_distance,
                "fov_y_radians": hero_fov,
                "yaw": -0.62,
                "pitch": 0.10,
            },
            "scope": "single static authored GLB merged into one TriangulatedMesh (all triangle primitives); single shared DAG geometry; material boundaries kept as material_slots but the viewport draw item still uses one albedo colour; 5,708 triangles is not a 1M-class hero mesh",
        },
        "validation": {
            "whole_capture_wgpu_validation_scope_error": loop_validation_error
                .as_ref()
                .map(|error| error.to_string()),
            "per_frame_validation_scopes": validation_render_scopes,
            "scope_mode": "capture-only wgpu Validation scopes; default editor is not instrumented",
        },
        "limitations": [
            "Headless offscreen editor UI capture: no on-screen presented desktop window/screenshot (desktop_window_screenshot=false); the console lock is unchanged and not retried here.",
            "Host wall timing only: no GPU timestamps are encoded in the view; TIMESTAMP_QUERY adapter feature is recorded as a fact only. Do not read these as GPU execution times.",
            "The legacy benchmark is the UnifiedSceneRenderer control entry with blocking capture at 512x300 (default ray tier); the live UI legacy path runs 480x300 and switches to AsyncStagingRing. The legacy UI before-frame wall time is recorded separately.",
            "Same-view pair: the legacy and GPU-driven views shade differently and use different clear colours, so whole-frame pixel equality is not expected; geometry agreement is the coverage IoU after the editor's own centred padding crop. No depth comparison is claimed for this pair (the legacy live path exposes no depth readback).",
            "Hero class is one authored static GLB (beech-2, 5,708 triangles) merged into a single DAG geometry, not a 1M hero or multi-mesh hierarchy; the GPU-driven culler still supports one shared geometry per view.",
            "No second backend (non-Apple) evidence, no streaming/skinning, no Hi-Z (still opt-in and off), no zero-copy present for the GPU-driven view.",
            "The capture edits the shared editor source (dispatch count formula + authored GLB node resolver); old Wave M receipts remain untouched as historical evidence and report the old total of 10.",
            "t01_closed remains false in this receipt.",
        ],
    });
    let receipt_path = args.out.join("receipt.json");
    let receipt_text = serde_json::to_string_pretty(&receipt)?;
    fs::write(&receipt_path, &receipt_text)?;
    let receipt_sha = sha256_hex(receipt_text.as_bytes());
    fs::write(args.out.join("receipt.sha256"), format!("{receipt_sha}  receipt.json\n"))?;
    fs::write(
        args.out.join("frame_timings.json"),
        serde_json::to_string_pretty(&timing)?,
    )?;

    println!("same-view: coverage IoU {:.9}, legacy mask {} / GPU mask {} / both {} / only-legacy {} / only-gpu {}, pixel diff {}/{} (mean abs {:.3})",
        same_view.coverage_iou,
        same_view.legacy_mask_pixels,
        same_view.gpu_mask_pixels,
        same_view.both_pixels,
        same_view.only_legacy_pixels,
        same_view.only_gpu_driven_pixels,
        same_view.pixels_different,
        same_view.width * same_view.height,
        same_view.mean_abs_channel_diff,
    );
    println!("dispatch: cull {} + prepare {} + 6 = {} compute dispatches/frame (+composite)",
        cull_dispatch_count, prepare_dispatch_count, total_compute_dispatches);
    println!("timing p95: gpu encode+submit {:.3} ms, gpu presenting {:.3} ms, legacy unified {:.3} ms (host wall, no GPU timestamp claim)",
        gpu_only_p95, gpu_presenting_p95, legacy_p95);
    println!("hero beech-2: {} tris / {} verts -> DAG {} clusters, selected {}, covered {} px, builds {}",
        hero_view_counts.source_triangles,
        hero_view_counts.source_vertices,
        hero_view_counts.dag_clusters,
        hero_cull.selected_count,
        hero_covered,
        hero_builds,
    );
    println!("all_checks_pass={all_checks_pass}; receipt {}", receipt_path.display());
    println!("receipt sha256 {receipt_sha}");
    if !all_checks_pass {
        return Err("one or more capture checks did not pass".into());
    }
    Ok(())
}

fn global_draw_items_len_is_not_one(ctx: &egui::Context, app: &ForeplayEditorApp) -> bool {
    with_viewport_resident_state(ctx, app.render_device.as_ref(), |state| {
        state.frame_input.draw_items.len() != 1
    })
}
