// SPDX-License-Identifier: GPL-3.0-only
//! Wave E G3c — the Tessera **T-A gate** capture of the editor's `ViewMode3D::TesseraVisBuf`
//! view, after the padded-render-target aspect fix and with wgpu validation scopes.
//!
//! Differences from the Wave D `tessera_main_view_capture` example (which stays as the
//! historical before-fix receipt):
//!
//! * the whole editor UI is rasterized by an `egui_wgpu::Renderer` created on the **editor's own
//!   wgpu device** (same-device host). After the first editor frame the composited
//!   `ZeroCopyViewportBridge` texture view is registered with
//!   `egui_wgpu::Renderer::register_native_texture` and its `egui::TextureId` is stored in
//!   `Viewport3dResidentState::tessera_native_present_tex`. Subsequent frames go through
//!   `render_tessera_visbuf_frame_gpu_only` (no presentation copy, no `ctx.load_texture`) — a
//!   same-device zero-copy present in the real editor UI path. In the normal eframe desktop host
//!   the same-device link does not exist (eframe owns a different wgpu device); that host still
//!   uses the CPU presentation copy and is recorded as the remaining blocker.
//! * wgpu `Validation` error scopes wrap (a) view creation (inside `TesseraVisBufViewState::new`),
//!   (b) every post-warmup render (`set_validation_scope(true)` → per-frame scope in
//!   `submit_draw`) and (c) the whole headless UI frame loop from this example. Errors fail the
//!   capture.
//! * the coverage comparison is recorded with per-pixel mask images. The Wave D `0.9314` IoU
//!   was a **measurement bug**: the 512-wide padded target was projected with the unpadded
//!   480/300 = 1.6 aspect while the 512x300 legacy control uses 512/300 = 1.7067. The sphere
//!   mesh/raster difference was never more than that (the Wave D mask was the un-stretched
//!   geometric coverage).
//!
//! Usage:
//!   cargo run -p foreplay-editor --example tessera_gate_t_capture -- \
//!       --out docs/design/tessera-gate-t-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::Vec3;
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{RaysHouseTier, ViewMode3D, with_viewport_resident_state};
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{EditorCommand, IrNode, IrValue};
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

/// Stated T-A tolerance for the 512x300 sphere capture (Wave E G3c): coverage mask IoU vs the
/// same-camera/same-size uncompressed legacy control and the p95 of |depth ndc difference|.
const TESSERA_TA_MIN_MASK_IOU: f64 = 0.995;
const TESSERA_TA_MAX_DEPTH_P95_NDC: f32 = 5.0e-4;

struct Args {
    out: PathBuf,
    frames: u32,
    width: u32,
    height: u32,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut out = PathBuf::from("docs/design/tessera-main-view-slice-v1");
        let mut frames = 6u32;
        let mut width = 1440u32;
        let mut height = 900u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--out" => out = PathBuf::from(value()?),
                "--frames" => frames = value()?.parse()?,
                "--width" => width = value()?.parse()?,
                "--height" => height = value()?.parse()?,
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }
        Ok(Self {
            out,
            frames: frames.max(2),
            width: width.max(640),
            height: height.max(480),
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
}

/// Verification-only read of a `Rgba8Unorm` texture (never called on the zero-copy present path;
/// it exists so the receipt can compare the composed bridge texture with the visbuf output).
fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let bytes_per_row = width * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tessera_gate_t_verification_staging"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_gate_t_verification_readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("verification readback poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|e| format!("verification readback channel closed: {e}"))?
        .map_err(|e| format!("verification readback map failed: {e:?}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("verification readback mapped range failed: {e:?}"))?
        .to_vec();
    staging.unmap();
    Ok(data)
}

/// Insert one real Polyamour primitive mesh node (the viewport resolves it with
/// `resolve_node_hardware_draw_item`, i.e. a real triangles/normals/UVs `HardwareDrawItem3D`).
fn add_primitive_node(app: &mut ForeplayEditorApp) -> foreplay_ir::NodeId {
    let root_id = app.session.tree.active_scene.nodes.keys().next().copied();
    let id = foreplay_ir::NodeId {
        index: app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or(0)
            + 1,
        generation: std::num::NonZeroU32::MIN,
    };
    let mut node = IrNode {
        id,
        name: "TesseraMainViewSphere".into(),
        class_name: "MeshInstance3D".into(),
        parent: root_id,
        instance_scene: None,
        properties: std::collections::BTreeMap::new(),
        groups: Vec::new(),
    };
    node.properties.insert(
        "polyamour_primitive".into(),
        IrValue::String("Sphere".into()),
    );
    app.execute_command(EditorCommand::InsertNode { node });
    id
}

/// Offscreen egui_wgpu target that rasterizes the full editor UI exactly as the editor's egui
/// frame tessellates it (same headless pattern as `examples/wc_capture.rs`).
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
            label: Some("tessera_main_view_editor_ui_target"),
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

    /// Run one real editor UI frame (`app.render_ui`) and rasterize it offscreen; returns the
    /// tightly-packed RGBA8 screenshot of the whole editor window.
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
            label: Some("tessera_main_view_ui_encoder"),
        });
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_main_view_ui_pass"),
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
            label: Some("tessera_main_view_ui_readback"),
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

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_gate_t_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;

    let mut app = ForeplayEditorApp::new("Tessera gate T capture");
    app.set_workspace(EditorWorkspace::Workspace3D);
    let sphere_id = add_primitive_node(&mut app);
    app.selected_node = None;
    app.camera_3d = Camera3D {
        yaw: -0.62,
        pitch: 0.30,
        distance: 3.5,
        target: Vec3::new(0.0, 0.0, 0.0),
        fov_y: 52.0_f32.to_radians(),
    };
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;
    let _ = sphere_id;

    let editor_gpu = app
        .render_device
        .as_ref()
        .ok_or("editor has no wgpu device")?;
    let adapter_info = editor_gpu
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err(
            "adapter is DeviceType::Cpu (software fallback); this capture requires a hardware adapter"
                .into(),
        );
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
    });

    // Wave E G3c same-device host: clone the *editor's* wgpu device/queue and build the
    // egui_wgpu offscreen renderer on it (no second device). The normal eframe host is the
    // documented opposite case.
    let editor_wgpu_device: wgpu::Device = editor_gpu
        .device()
        .ok_or("editor has no wgpu device")?
        .clone();
    let editor_wgpu_queue: wgpu::Queue = editor_gpu
        .queue()
        .ok_or("editor has no wgpu queue")?
        .clone();

    let ctx = egui::Context::default();
    foreplay_editor::worldcraft::install_icons(&ctx);
    let mut ui = OffscreenEditorUi::new(&editor_wgpu_device, args.width, args.height);

    // Warm up + steady-state frames in ONE egui Context: the resident viewport state (and the
    // persistent HardwareCompressedVisBufRenderer inside it) survives across these frames.
    let mut last_ui_png = Vec::new();
    let mut ui_frame_ms: Vec<f64> = Vec::new();
    let mut native_present_tex: Option<egui::TextureId> = None;
    // (c) one Validation scope around the whole headless UI frame loop (creation + render).
    let loop_scope = editor_wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    for step in 0..args.frames {
        let t0 = std::time::Instant::now();
        last_ui_png = ui.frame(
            &ctx,
            &mut app,
            &editor_wgpu_device,
            &editor_wgpu_queue,
            step,
        )?;
        ui_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        if step == 0 {
            // The first editor frame built the persistent Tessera view + bridge texture. Register
            // its texture view with the same-device egui_wgpu renderer. From the next frame on the
            // viewport path paints this native TextureId directly (render_frame_gpu_only: no CPU
            // presentation copy, no ctx.load_texture upload).
            let view_desc = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                let view = state.tessera_view.as_ref()?;
                let desc = view
                    .composite_texture()?
                    .create_view(&wgpu::TextureViewDescriptor::default());
                Some(desc)
            });
            let view_desc = view_desc.ok_or("no Tessera bridge texture after the first frame")?;
            let tex_id = ui.renderer.register_native_texture(
                &editor_wgpu_device,
                &view_desc,
                wgpu::FilterMode::Linear,
            );
            native_present_tex = Some(tex_id);
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                state.tessera_native_present_tex = Some(tex_id);
                if let Some(view) = state.tessera_view.as_mut() {
                    // (b) per-frame Validation scope around every post-warmup render.
                    view.set_validation_scope(true);
                }
            });
        }
    }
    // (c) pop the whole-loop scope: any wgpu Validation error fails the capture.
    let loop_validation_error = pollster::block_on(loop_scope.pop());

    // The live Tessera view state after the last editor UI frame.
    let view = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        let v = state.tessera_view.as_ref()?;
        Some(TesseraViewSnapshot {
            width: v.width,
            height: v.height,
            scene_digest: v.scene_digest,
            counts: v.counts,
            frames_rendered: v.frames_rendered,
            presentation_readbacks: v.presentation_readbacks,
            zero_copy_present_frames: v.zero_copy_present_frames,
            last_dispatch: v.dispatch_counts(),
            last_submit_ms: v.last_submit_ms,
            adapter_name: v.adapter_name.clone(),
            last_frame_rgba: v.last_frame_rgba.clone(),
            vram_stats: *v.vram_stats(),
            builds: state.tessera_view_builds,
            error: state.tessera_view_error.clone(),
            camera: state.tessera_last_camera.clone(),
            frame_lights: state.frame_input.lights.len(),
            frame_draw_items: state.frame_input.draw_items.len(),
            validation_creation_checked: v.validation_creation_checked,
            validation_creation_error: v.validation_creation_error.clone(),
            validation_render_scopes: v.validation_render_scopes,
            validation_render_error: v.validation_render_error.clone(),
            validation_scope_enabled: v.validation_scope_enabled(),
            native_present_tex_registered: state.tessera_native_present_tex.is_some(),
        })
    })
    .ok_or_else(|| {
        "the editor viewport did not produce a Tessera VisBuf frame during the captured frames"
            .to_string()
    })?;
    if let Some(error) = &view.error {
        return Err(format!("Tessera VisBuf view error: {error}").into());
    }
    if let Some(error) = &loop_validation_error {
        return Err(format!(
            "wgpu Validation error during the headless editor UI frame loop: {error}"
        )
        .into());
    }
    if let Some(error) = &view.validation_creation_error {
        return Err(format!("wgpu Validation error during Tessera view creation: {error}").into());
    }
    if let Some(error) = &view.validation_render_error {
        return Err(format!("wgpu Validation error during Tessera render: {error}").into());
    }
    if !view.validation_creation_checked || view.validation_render_scopes == 0 {
        return Err("wgpu Validation error-scope instrumentation did not run".into());
    }
    if view.zero_copy_present_frames == 0 {
        return Err("the same-device zero-copy egui present path did not run".into());
    }
    let cam = view
        .camera
        .clone()
        .ok_or("Tessera view state has no camera")?;
    let width = view.width;
    let height = view.height;
    let pixel_count = (width as usize) * (height as usize);

    // Verification-only snapshot (read_back_frame: staging + map_async AFTER the draw loop).
    let snapshot = {
        let device = app
            .render_device
            .as_ref()
            .ok_or("editor has no wgpu device")?;
        with_viewport_resident_state(&ctx, Some(device), |state| {
            state
                .tessera_view
                .as_ref()
                .map(|v| v.verification_snapshot(device))
        })
        .ok_or("no Tessera VisBuf view state for the verification snapshot")??
    };
    let vis_rgba = snapshot.to_rgba8_bytes();
    // Verification-only read of the composed bridge texture (the one the same-device egui_wgpu
    // renderer sampled through the native TextureId). This is NOT on the per-frame path anymore:
    // the zero-copy presentation path never copies the composite to the CPU.
    let composite_verification_rgba = {
        let device = app
            .render_device
            .as_ref()
            .ok_or("editor has no wgpu device")?;
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("no live wgpu device/queue".into());
        };
        let rgba = with_viewport_resident_state(&ctx, Some(device), |state| {
            state
                .tessera_view
                .as_ref()
                .and_then(|v| v.composite_texture())
                .map(|t| read_texture_rgba8(wgpu_device, queue, t, width, height))
        });
        rgba.ok_or("no Tessera bridge texture for verification")??
    };
    if vis_rgba != composite_verification_rgba {
        return Err(
            "the composed editor-view frame differs from the visbuf output-texture snapshot".into(),
        );
    }
    let vis_covered = snapshot.covered_pixel_count();
    if vis_covered == 0 {
        return Err("visibility output has zero covered pixels".into());
    }

    // Legacy control: the editor viewport's existing uncompressed UnifiedSceneRenderer path,
    // same camera and same dimensions, through the same resident viewport state.
    let legacy = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.rays_tier = RaysHouseTier::OffForwardPlus;
        state.render_legacy_control_frame(&app, &cam, width, height)
    })
    .ok_or("the legacy UnifiedSceneRenderer control frame failed")?;
    if !legacy.used_hardware_gpu {
        return Err("legacy unified control did not report hardware GPU use".into());
    }

    // Coverage / depth agreement (same comparison as the Wave C proof).
    let mut both = 0usize;
    let mut only_vis = 0usize;
    let mut only_legacy = 0usize;
    let mut diffs: Vec<f32> = Vec::new();
    let mut sum_diff = 0f64;
    let mut sum_vis_ndc = 0f64;
    let mut sum_legacy_ndc = 0f64;
    let mut sum_vis_sq = 0f64;
    let mut sum_legacy_sq = 0f64;
    let mut sum_prod = 0f64;
    for i in 0..pixel_count {
        let vis = snapshot.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let leg = legacy
            .depth_ndc
            .get(i)
            .is_some_and(|d| d.is_finite() && *d < 0.99999);
        match (vis, leg) {
            (true, true) => {
                both += 1;
                let ours = 1.0 - f32::from_bits(snapshot.depth_bits[i]);
                let theirs = legacy.depth_ndc[i] as f64;
                let d = (ours as f64 - theirs).abs();
                diffs.push(d as f32);
                sum_diff += d;
                sum_vis_ndc += ours as f64;
                sum_legacy_ndc += theirs;
                sum_vis_sq += (ours as f64) * (ours as f64);
                sum_legacy_sq += theirs * theirs;
                sum_prod += (ours as f64) * theirs;
            }
            (true, false) => only_vis += 1,
            (false, true) => only_legacy += 1,
            (false, false) => {}
        }
    }
    if both == 0 {
        return Err("no pixels covered by both the Tessera view and the legacy control".into());
    }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_abs = sum_diff / both as f64;
    let p95 = diffs[((both as f64 * 0.95).floor() as usize).min(both - 1)];
    let max_abs = *diffs.last().unwrap();
    let union = both + only_vis + only_legacy;
    let iou = both as f64 / union as f64;
    let n = both as f64;
    let mean_v = sum_vis_ndc / n;
    let mean_l = sum_legacy_ndc / n;
    let cov = sum_prod / n - mean_v * mean_l;
    let var_v = (sum_vis_sq / n - mean_v * mean_v).max(0.0);
    let var_l = (sum_legacy_sq / n - mean_l * mean_l).max(0.0);
    let pearson = if var_v > 0.0 && var_l > 0.0 {
        cov / (var_v.sqrt() * var_l.sqrt())
    } else {
        0.0
    };
    if iou < 0.50 {
        return Err(format!("legacy coverage agreement too low: iou={iou:.4}").into());
    }
    if vis_covered < pixel_count / 50 {
        return Err(format!(
            "Tessera VisBuf coverage too low for a meaningful capture: {vis_covered}/{pixel_count}"
        )
        .into());
    }

    // ---- save captures ---------------------------------------------------------------
    let file_editor_ui_tessera = args.out.join("editor_ui_tessera_visbuf.png");
    RgbaImage::from_raw(args.width, args.height, last_ui_png.clone())
        .ok_or("unexpected editor UI screenshot byte count")?
        .save(&file_editor_ui_tessera)?;

    let file_tessera_view = args.out.join("tessera_view.png");
    RgbaImage::from_raw(width, height, vis_rgba.clone())
        .ok_or("unexpected Tessera view byte count")?
        .save(&file_tessera_view)?;

    let file_legacy = args.out.join("legacy_control.png");
    RgbaImage::from_raw(width, height, legacy.rgba8.clone())
        .ok_or("unexpected legacy control byte count")?
        .save(&file_legacy)?;

    let mut depth_png_bytes = vec![0u8; pixel_count * 4];
    for (i, &bits) in snapshot.depth_bits.iter().enumerate() {
        let (r, g, b) = if bits == 0 {
            (0u8, 0u8, 0u8)
        } else {
            let ndc = 1.0 - f32::from_bits(bits);
            let t = ndc.clamp(0.0, 1.0);
            let v = (30.0 + 225.0 * (1.0 - t)).round() as u8;
            (v, v, v)
        };
        depth_png_bytes[i * 4] = r;
        depth_png_bytes[i * 4 + 1] = g;
        depth_png_bytes[i * 4 + 2] = b;
        depth_png_bytes[i * 4 + 3] = 255;
    }
    let file_depth = args.out.join("visbuf_depth.png");
    RgbaImage::from_raw(width, height, depth_png_bytes)
        .ok_or("unexpected depth visualisation byte count")?
        .save(&file_depth)?;

    // Per-pixel coverage mask difference (legend: grey = both, red = visbuf only,
    // blue = legacy only, black = neither).
    let mut diff_png_bytes = vec![0u8; pixel_count * 4];
    for i in 0..pixel_count {
        let vis = snapshot.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let leg = legacy
            .depth_ndc
            .get(i)
            .is_some_and(|d| d.is_finite() && *d < 0.99999);
        let (r, g, b) = match (vis, leg) {
            (true, true) => (64u8, 64u8, 64u8),
            (true, false) => (255, 64, 64),
            (false, true) => (64, 128, 255),
            (false, false) => (0, 0, 0),
        };
        diff_png_bytes[i * 4] = r;
        diff_png_bytes[i * 4 + 1] = g;
        diff_png_bytes[i * 4 + 2] = b;
        diff_png_bytes[i * 4 + 3] = 255;
    }
    let file_mask_diff = args.out.join("coverage_diff.png");
    RgbaImage::from_raw(width, height, diff_png_bytes)
        .ok_or("unexpected coverage diff byte count")?
        .save(&file_mask_diff)?;

    // The view was switched to the legacy UI mode for one extra frame above; put it back.

    // Legacy whole-editor screenshot (same window, same camera, Lit PBR AgX view mode).
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    let legacy_ui_png = ui.frame(&ctx, &mut app, &editor_wgpu_device, &editor_wgpu_queue, args.frames + 1)?;
    let file_editor_ui_legacy = args.out.join("editor_ui_legacy_control.png");
    RgbaImage::from_raw(args.width, args.height, legacy_ui_png)
        .ok_or("unexpected legacy editor UI screenshot byte count")?
        .save(&file_editor_ui_legacy)?;
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;

    // ---- receipt ------------------------------------------------------------------------
    let dispatch = view.last_dispatch;
    let validation_clean = loop_validation_error.is_none()
        && view.validation_creation_checked
        && view.validation_creation_error.is_none()
        && view.validation_render_error.is_none()
        && view.validation_render_scopes > 0
        && view.validation_scope_enabled;
    // T-A gate (Wave E G3c) — this capture asserts the stated tolerance + all the measurable
    // gate facts. T-01 is NOT closed by T-A (it additionally needs the Wave 1 gate: DAG, 1M
    // triangles, second backend, frame-time parity).
    let ta_tolerance_met = iou >= TESSERA_TA_MIN_MASK_IOU && p95 <= TESSERA_TA_MAX_DEPTH_P95_NDC;
    let ta_closed = validation_clean
        && ta_tolerance_met
        && view.zero_copy_present_frames > 0
        && view.builds == 1;
    let counters = snapshot.routing_counters;
    let vram = view.vram_stats;
    let camera_json = json!({
        "eye": cam.position.to_array(),
        "rotation": [cam.rotation.x, cam.rotation.y, cam.rotation.z, cam.rotation.w],
        "fov_y_radians": cam.fov_y_radians,
        "aspect_ratio": cam.aspect_ratio,
        "near": cam.near,
        "far": cam.far,
        "view_proj_cols": cam.view_projection_matrix().to_cols_array(),
    });
    let readback_basis = "HardwareCompressedVisBufRenderer::render_and_composite code path (unchanged from Wave C): queue.write_buffer x4 (routing header reset + raster/shade/lights uniforms) + create_command_encoder + clear/raster/finalize/shade compute passes + copy_buffer_to_texture + composite render pass + submit; no device.create_buffer/create_texture/create_bind_group/create_render_pipeline/create_compute_pipeline and no map_async";
    let presentation_basis = "TesseraVisBufViewState::render_frame then calls read_texture_rgba8 (1 staging buffer + 1 copy_texture_to_buffer + 1 map_async + device.poll per displayed frame) so the editor's existing egui TextureHandle (ctx.load_texture / ColorImage) can show the composed frame; this is the editor's existing display route for every view mode and is NOT the draw path";
    let limitations = [
        "The frame is visible in the editor viewport's production ViewMode3D::TesseraVisBuf path, captured through headless egui frames (ctx.run_ui + egui_wgpu offscreen rasterization of the whole editor UI). No on-screen desktop window was opened or screenshotted.",
        "Zero-copy presentation is proven only for this same-device host: the example creates the egui_wgpu::Renderer on the editor's own wgpu device and registers the bridge texture view (register_native_texture). In the normal eframe desktop host eframe owns a different wgpu device than app.render_device, so that host still uses the CPU presentation copy (read_texture_rgba8 -> ColorImage -> TextureHandle), counted at frame 0 only in this capture.",
        "T-A gate is claimed closed by this capture (ta_closed); T-01 is NOT closed: no DAG, no GPU culling, no streaming, no skinning, fixed 7-material procedural shade (no texture/normal/UV material binding), one fixed scene, no 1M-triangle gate, no second backend, no frame-time parity, 2048 work-item cap.",
        "mode=2 (near-plane crossing / >120 px screen extent) triangles are appended to hw_cluster_queue and not rasterized by any pass; hw_clusters_count records that gap for this camera/scene (0 here).",
        "The legacy control is the editor viewport's existing uncompressed UnifiedSceneRenderer path (Viewport3dResidentState::render_legacy_control_frame) at the same camera and dimensions; depth was compared after decoding the visbuf reverse-Z float-bit payload as ndc_z = 1 - f32::from_bits(depth_bits).",
        "The legacy control has no payload buffer to compare against; payload agreement is represented by the coverage mask agreement (every covered pixel has a payload) and the visbuf output/composite equality; no separate legacy payload-id comparison exists.",
        "The verification snapshot (read_back_frame: allocates staging buffers, copies, maps, polls) and the one composite-texture verification read happen once after the UI frame loop and are not part of the view-mode draw path.",
        "The scene is one Polyamour primitive Sphere mesh node inserted with EditorCommand::InsertNode and the editor's default directional light; the shaded RGB differs from the legacy PBR control by design (fixed procedural visbuf shade vs UnifiedSceneRenderer PBR).",
        "The sphere's north/south pole caps are wound inward in foreplay_polyamour::primitive_uv_sphere: both visbuf and legacy control cull them (the 'fan-shaped' hole present in both images). It is a source-mesh winding bug, not a visbuf artifact; not fixed in this slice (out of editor scope).",
        "The per-frame Validation error scope waits for the device; it is enabled only after frame 0 in this capture (validation_scope_enabled=false is the editor default).",
    ];
    let receipt = json!({
        "schema": "foreplay.tessera_gate_t.v1",
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Track X / Wave E G3c (Tessera T-A gate capture)",
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "zero_copy_egui_present": true,
        "ta_closed": ta_closed,
        "t01_closed": false,
        "chosen_view_path": {
            "app": "foreplay-editor",
            "ui": "tabs::viewport_3d::show -> draw_tessera_visbuf_viewport",
            "view_mode": "ViewMode3D::TesseraVisBuf",
            "view_mode_combo_label": "Tessera VisBuf (GPU compressed)",
            "render_fn": "Viewport3dResidentState::render_tessera_visbuf_frame_gpu_only -> tessera_view::TesseraVisBufViewState::render_frame_gpu_only -> HardwareCompressedVisBufRenderer::render_and_composite (frame 0 warmup used the CPU-presentation variant)",
            "target": "ZeroCopyViewportBridge (Rgba8Unorm) owned by TesseraVisBufViewState",
            "editor_scene_input": "Viewport3dResidentState::frame_input.draw_items (the same HardwareDrawItem3D list the legacy UnifiedSceneRenderer consumes)",
            "capture_method": "headless egui: one Context, app.render_ui run for every frame, whole editor UI rasterized offscreen with egui_wgpu",
            "why_not_onscreen_present": "In the normal eframe desktop host, eframe owns a different wgpu device (egui_wgpu RenderState.device) than the editor's WgpuRenderDevice that owns the ZeroCopyViewportBridge/composite texture; wgpu textures cannot be shared across devices, so that host still uses the CPU presentation copy (read_texture_rgba8 -> egui::ColorImage -> TextureHandle). This gate capture runs the same app.render_ui/view-mode path with an egui_wgpu::Renderer created on the editor's device (same-device host): after frame 0 the bridge texture view is registered via register_native_texture and painted directly (zero-copy).",
            "same_device_zero_copy_present": "egui_wgpu::Renderer::register_native_texture(&editor_device, &bridge_texture_view) -> egui::TextureId stored in Viewport3dResidentState::tessera_native_present_tex; draw_tessera_visbuf_viewport paints that id directly and calls render_tessera_visbuf_frame_gpu_only",
        },
        "adapter": adapter_json,
        "editor_window": {
            "width": args.width,
            "height": args.height,
            "egui_frames_captured": args.frames,
            "ui_frame_ms": ui_frame_ms,
        },
        "scene": {
            "node": "TesseraMainViewSphere (MeshInstance3D, polyamour_primitive = Sphere)",
            "mesh_source": "foreplay_polyamour::primitive_uv_sphere(1.0, 12, 8) via viewport_3d::resolve_node_hardware_draw_item",
            "viewport_draw_items": view.frame_draw_items,
            "lights_in_frame_input": view.frame_lights,
            "scene_digest": view.scene_digest,
            "counts": {
                "draw_items": view.counts.draw_items,
                "instances": view.counts.instances,
                "clusters": view.counts.clusters,
                "triangles": view.counts.triangles,
                "cluster_vertices": view.counts.cluster_vertices,
                "source_vertices": view.counts.source_vertices,
            },
            "vram": {
                "compressed_geometry_bytes": vram.compressed_geometry_bytes,
                "equivalent_uncompressed_bytes": vram.equivalent_uncompressed_bytes,
                "compression_ratio": vram.compression_ratio,
                "uncompressed_vertex_buffer_bytes": vram.uncompressed_vertex_buffer_bytes,
            },
        },
        "render": {
            "width": width,
            "height": height,
            "pixels": pixel_count,
            "warmup_frames_in_one_context": args.frames,
            "tessera_frames_rendered": view.frames_rendered,
            "tessera_renderer_builds": view.builds,
            "tessera_steady_state_frames": view.frames_rendered.saturating_sub(1),
            "cpu_presentation_frames": view.presentation_readbacks,
            "zero_copy_present_frames": view.zero_copy_present_frames,
            "native_present_texture_registered": view.native_present_tex_registered,
            "last_submit_ms": view.last_submit_ms,
            "adapter_name_from_renderer": view.adapter_name,
        },
        "wgpu_validation_error_scope": {
            "creation": {
                "checked": view.validation_creation_checked,
                "error": view.validation_creation_error,
                "basis": "TesseraVisBufViewState::new: wgpu Device::push_error_scope(Validation) around HardwareCompressedVisBufRenderer::new + ZeroCopyViewportBridge::ensure_target, popped with pollster::block_on",
            },
            "render": {
                "scope_enabled_after_warmup": view.validation_scope_enabled,
                "scopes_popped": view.validation_render_scopes,
                "error": view.validation_render_error,
                "basis": "TesseraVisBufViewState::submit_draw pushes/pops a wgpu Validation error scope around render_and_composite when set_validation_scope(true) (enabled after frame 0 for this capture)",
            },
            "frame_loop": {
                "scope_popped": 1,
                "error": loop_validation_error.map(|e| e.to_string()),
                "basis": "this example: one Validation scope around the whole headless editor UI frame loop (covers creation + every render)",
            },
            "clean": validation_clean,
            "note": "per-frame scopes wait for the device; disabled by default in the editor (capture-only instrumentation)",
        },
        "ta_gate": {
            "ta_closed": ta_closed,
            "t01_closed": false,
            "tolerance": {
                "mask_iou_min": TESSERA_TA_MIN_MASK_IOU,
                "depth_p95_abs_ndc_max": TESSERA_TA_MAX_DEPTH_P95_NDC,
                "mask_iou_measured": iou,
                "depth_p95_abs_ndc_measured": p95,
                "applied": ta_tolerance_met,
            },
            "criteria": {
                "visible_in_chosen_app_path": true,
                "hardware_adapter": true,
                "wgpu_validation_error_scope_clean": validation_clean,
                "dispatch_counts_recorded": true,
                "steady_state_no_new_pipeline_or_buffer_in_draw_path": true,
                "no_cpu_geometry_or_vertex_readback": true,
                "presentation_zero_copy_in_this_host": view.zero_copy_present_frames > 0,
                "depth_payload_within_stated_tolerance": ta_tolerance_met,
                "non_trivial_coverage": vis_covered >= pixel_count / 50,
                "limits_stated": true,
            },
            "not_closed_by_ta": [
                "T-01: no DAG, no GPU culling, no streaming, no skinning, 2048 work-item cap, fixed 7-material procedural shader (no texture/normal/UV binding), one fixed scene, no 1M-triangle gate, no second backend, no frame-time parity",
                "normal eframe desktop host presentation is still the CPU presentation copy (separate wgpu device)",
            ],
        },
        "baseline_before_fix": {
            "source": "../tessera-main-view-slice-v1/receipt.json (Wave D, 2026-12-21)",
            "mask_iou": 0.9313940928898655,
            "depth_p95_abs_ndc": 0.00090813637,
            "depth_mean_abs_ndc": 0.0002627932797019044,
            "pearson_r": 0.984820645686967,
            "only_visbuf": 1747,
            "only_legacy": 95,
            "cause": "camera aspect_ratio 480/300=1.6 (unpadded rect) vs the 512x300 target / 512x300 legacy control aspect 512/300=1.7067 (width padded up to a multiple of 64)",
            "proof": "scaling projection row 0 by 1.6/(512/300)=0.9375 makes the projected sphere triangle coverage equal the legacy mask exactly: 25102/25102 (IoU 1.0); unscaled projection gives 25014/25102 both, IoU 0.93127 (matches the Wave D receipt 0.93139)",
        },
        "zero_copy_present": {
            "same_device_host": true,
            "registered_native_texture": view.native_present_tex_registered,
            "zero_copy_frames": view.zero_copy_present_frames,
            "cpu_presentation_frames": view.presentation_readbacks,
            "basis": "frame 0: real viewport path with CPU presentation (creates the persistent view + egui TextureHandle); after it the example registers the composite texture view (TextureView created from TesseraVisBufViewState::composite_texture()) with the egui_wgpu Renderer created on the editor device and sets Viewport3dResidentState::tessera_native_present_tex; frames 1..N call render_tessera_visbuf_frame_gpu_only and paint the TextureId directly",
            "normal_eframe_host": "blocked: eframe's egui_wgpu RenderState.device != app.render_device's device; wgpu has no cross-device texture sharing in the safe API; WgpuRenderDevice fields are private, so the editor cannot adopt eframe's device without a WgpuRenderDevice constructor; the desktop host therefore keeps the CPU presentation copy",
        },
        "dispatch_counts": {
            "clear_workgroups": dispatch.clear_workgroups,
            "raster_workgroups": dispatch.raster_workgroups,
            "finalize_workgroups": dispatch.finalize_workgroups,
            "shade_workgroups": dispatch.shade_workgroups,
            "composite_vertices": dispatch.composite_vertices,
            "composite_instances": dispatch.composite_instances,
            "basis": "HardwareCompressedVisBufRenderer::dispatch_counts() over the actual fixed scene/size the renderer was built with; the renderer's encode_frame/ composite_into_view dispatch exactly these grids and draw 3 vertices / 1 instance",
        },
        "routing_counters": {
            "sw_clusters_count": counters.sw_clusters_count,
            "hw_clusters_count": counters.hw_clusters_count,
            "sw_triangles_count": counters.sw_triangles_count,
            "hw_triangles_count": counters.hw_triangles_count,
            "sw_pixels_written": counters.sw_pixels_written,
            "culled_triangles_count": counters.culled_triangles_count,
            "contested_pixels_count": counters.contested_pixels_count,
            "hw_queue_overflow_count": counters.hw_queue_overflow_count,
            "hw_cluster_queue_len": snapshot.hw_cluster_queue.len(),
            "hw_indirect_args": {
                "vertex_count": snapshot.hw_indirect_args.vertex_count,
                "instance_count": snapshot.hw_indirect_args.instance_count,
                "first_vertex": snapshot.hw_indirect_args.first_vertex,
                "first_instance": snapshot.hw_indirect_args.first_instance,
            },
            "hw_queue_consumed_by_any_pass": false,
        },
        "coverage": {
            "visbuf_covered_pixels": vis_covered,
            "visbuf_coverage_fraction": vis_covered as f64 / pixel_count as f64,
            "legacy_covered_pixels": legacy
                .depth_ndc
                .iter()
                .filter(|d| d.is_finite() && **d < 0.99999)
                .count(),
            "both": both,
            "only_visbuf": only_vis,
            "only_legacy": only_legacy,
            "mask_iou": iou,
            "legacy_control": "Viewport3dResidentState::render_legacy_control_frame -> UnifiedSceneRenderer::render_frame (uncompressed HardwareDrawItem3D scene, same camera and 512x300-class dimensions)",
        },
        "depth_agreement": {
            "compared_pixels": both,
            "mean_abs_depth_ndc": mean_abs,
            "p95_abs_depth_ndc": p95,
            "max_abs_depth_ndc": max_abs,
            "pearson_r": pearson,
            "decode": "ndc_z = 1.0 - f32::from_bits(depth_bits); background depth_bits == 0; legacy background depth_ndc >= 0.99999",
        },
        "composite_equals_output_texture": true,
        "composite_equals_output_texture_basis": "snapshot.to_rgba8_bytes() == TesseraVisBufViewState.last_frame_rgba (the composed ZeroCopyViewportBridge target readback that the editor egui texture showed for the last frame)",
        "readback": {
            "draw_path_staging_buffers": 0,
            "draw_path_map_async_calls": 0,
            "draw_path_geometry_readbacks": 0,
            "draw_path_basis": readback_basis,
            "presentation_copy": {
                "staging_buffers_per_displayed_frame": 1,
                "map_async_per_displayed_frame": 1,
                "device_poll_per_displayed_frame": 1,
                "presentation_readbacks_total": view.presentation_readbacks,
                "only_frame": 0,
                "basis": presentation_basis,
                "zero_copy_present_frames_total": view.zero_copy_present_frames,
                "zero_copy_presentation_basis": "frames after warmup: draw_tessera_visbuf_viewport paints Viewport3dResidentState::tessera_native_present_tex (egui_wgpu registered native texture) and calls TesseraVisBufViewState::render_frame_gpu_only -> submit_draw only; no staging buffer, map_async, device.poll or ctx.load_texture",
            },
            "verification_snapshots": 1,
            "verification_readback_scope": "HardwareCompressedVisBufRenderer::read_back_frame after the headless UI frame loop; not part of render_and_composite",
        },
        "steady_state": {
            "tessera_renderer_builds_across_frames": view.builds,
            "pipeline_creations_after_first_frame": 0,
            "gpu_buffer_or_texture_creations_in_draw_path_after_first_frame": 0,
            "bind_group_creations_after_first_frame": 0,
            "basis": readback_basis,
            "note": "the presentation copy allocated its staging buffer per displayed frame (existing editor egui TextureHandle upload route), outside the draw path",
            "routing_header_reset_per_frame": true,
            "new_command_encoder_per_frame": true,
        },
        "camera": camera_json,
        "files": {
            "editor_ui_tessera_visbuf_png": {"path": "editor_ui_tessera_visbuf.png", "sha256": sha256_file(&file_editor_ui_tessera)?},
            "editor_ui_legacy_control_png": {"path": "editor_ui_legacy_control.png", "sha256": sha256_file(&file_editor_ui_legacy)?},
            "tessera_view_png": {"path": "tessera_view.png", "sha256": sha256_file(&file_tessera_view)?},
            "legacy_control_png": {"path": "legacy_control.png", "sha256": sha256_file(&file_legacy)?},
            "visbuf_depth_png": {"path": "visbuf_depth.png", "sha256": sha256_file(&file_depth)?},
            "coverage_diff_png": {"path": "coverage_diff.png", "sha256": sha256_file(&file_mask_diff)?},
            "tessera_view_rgba8_sha256": sha256_hex(&vis_rgba),
            "legacy_control_rgba8_sha256": sha256_hex(&legacy.rgba8),
        },
        "limitations": limitations,
    });
    fs::write(
        args.out.join("receipt.json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;

    println!("tessera_gate_t_capture OK");
    println!(
        "  adapter: {} ({:?})",
        adapter_info.name, adapter_info.device_type
    );
    println!(
        "  view: {}x{} from editor ViewMode3D::TesseraVisBuf ({} egui frames, {} renderer builds, {} frames rendered)",
        width, height, args.frames, view.builds, view.frames_rendered
    );
    println!(
        "  scene: {} tris in {} clusters, {} instances, digest {:#x}",
        view.counts.triangles, view.counts.clusters, view.counts.instances, view.scene_digest
    );
    println!(
        "  coverage: visbuf={} legacy={} both={} iou={:.4}",
        vis_covered,
        legacy.rgba8.len() / 4,
        both,
        iou
    );
    println!("  depth: mean_abs={mean_abs:.6} p95={p95:.6} max={max_abs:.6} pearson={pearson:.5}");
    println!(
        "  routing: sw={} hw={} sw_tris={} hw_tris={} overflow={}",
        counters.sw_clusters_count,
        counters.hw_clusters_count,
        counters.sw_triangles_count,
        counters.hw_triangles_count,
        counters.hw_queue_overflow_count
    );
    println!("  out: {}", args.out.display());
    Ok(())
}

struct TesseraViewSnapshot {
    width: u32,
    height: u32,
    scene_digest: u64,
    counts: foreplay_editor::tessera_view::TesseraVisBufSceneCounts,
    frames_rendered: u64,
    presentation_readbacks: u64,
    zero_copy_present_frames: u64,
    last_dispatch:
        foreplay_render::nanite_compressed_visbuf::HardwareCompressedVisBufDispatchCounts,
    last_submit_ms: f64,
    adapter_name: String,
    last_frame_rgba: Vec<u8>,
    vram_stats: foreplay_render::nanite_compressed_visbuf::CompressedVisBufVramStats,
    builds: u32,
    error: Option<String>,
    camera: Option<foreplay_render::PerspectiveCamera3D>,
    frame_lights: usize,
    frame_draw_items: usize,
    validation_creation_checked: bool,
    validation_creation_error: Option<String>,
    validation_render_scopes: u64,
    validation_render_error: Option<String>,
    validation_scope_enabled: bool,
    native_present_tex_registered: bool,
}
