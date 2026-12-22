// SPDX-License-Identifier: GPL-3.0-only
//! Wave D G3b — capture the editor's **Tessera VisBuf** view mode against a legacy control.
//!
//! The editor's 3D viewport (`tabs::viewport_3d::show`) has a `ViewMode3D::TesseraVisBuf`
//! entry in its view-mode combo. When selected, the viewport scene's `HardwareDrawItem3D`s are
//! chunked into `PackedClusterPool` clusters and drawn by one persistent, GPU-resident
//! `HardwareCompressedVisBufRenderer` composited into the editor's `ZeroCopyViewportBridge`
//! texture. This example:
//!
//! 1. builds a real `ForeplayEditorApp` with a real Polyamour primitive mesh node (`Sphere`),
//!    the editor's camera and the default directional light;
//! 2. sets `app.view_mode_3d = ViewMode3D::TesseraVisBuf` and runs the **actual editor UI**
//!    (`app.render_ui`) for several headless egui frames in one `egui::Context` — the resident
//!    viewport state (and so the `HardwareCompressedVisBufRenderer`) persists across frames;
//! 3. rasterizes the whole editor UI with `egui_wgpu` into an offscreen texture (the same
//!    headless pattern as the existing `wc_capture` example) and saves that editor screenshot;
//! 4. saves the raw Tessera VisBuf frame the editor texture was showing and takes a
//!    verification-only `read_back_frame` snapshot (depth/routing counters);
//! 5. renders the legacy control through the editor's existing uncompressed
//!    `Viewport3dResidentState::render_legacy_control_frame` (UnifiedSceneRenderer, same camera
//!    and dimensions), compares coverage/depth and writes `receipt.json`.
//!
//! What it is NOT: an on-screen desktop-window screenshot, and not a GPU zero-copy egui present.
//! The editor's `WgpuRenderDevice` is a different wgpu device from eframe's egui-wgpu renderer,
//! so the composed `ZeroCopyViewportBridge` texture goes through the existing editor display
//! route: CPU presentation copy → `egui::ColorImage` → `TextureHandle`. The draw path
//! (`render_and_composite`) itself has no staging buffer / map_async (see the receipt).
//!
//! Usage:
//!   cargo run -p foreplay-editor --example tessera_main_view_capture -- \
//!       --out docs/design/tessera-main-view-slice-v1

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
use foreplay_render::WgpuRenderDevice;
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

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
        eprintln!("tessera_main_view_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;

    let mut app = ForeplayEditorApp::new("Tessera main view slice");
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

    // The egui_wgpu offscreen renderer runs on the same adapter via its own WgpuRenderDevice
    // (the same headless pattern as examples/wc_capture.rs); the editor viewport itself renders
    // on `app.render_device`.
    let ui_gpu = WgpuRenderDevice::new_or_fallback();
    let ui_device = ui_gpu
        .device()
        .ok_or("no device for the egui offscreen renderer")?;
    let ui_queue = ui_gpu
        .queue()
        .ok_or("no queue for the egui offscreen renderer")?;

    let ctx = egui::Context::default();
    foreplay_editor::worldcraft::install_icons(&ctx);
    let mut ui = OffscreenEditorUi::new(ui_device, args.width, args.height);

    // Warm up + steady-state frames in ONE egui Context: the resident viewport state (and the
    // persistent HardwareCompressedVisBufRenderer inside it) survives across these frames.
    let mut last_ui_png = Vec::new();
    let mut ui_frame_ms: Vec<f64> = Vec::new();
    for step in 0..args.frames {
        let t0 = std::time::Instant::now();
        last_ui_png = ui.frame(&ctx, &mut app, ui_device, ui_queue, step)?;
        ui_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // The live Tessera view state that the last editor UI frame rendered into its egui texture.
    let view = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        let v = state.tessera_view.as_ref()?;
        Some(TesseraViewSnapshot {
            width: v.width,
            height: v.height,
            scene_digest: v.scene_digest,
            counts: v.counts,
            frames_rendered: v.frames_rendered,
            presentation_readbacks: v.presentation_readbacks,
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
        })
    })
    .ok_or_else(|| {
        "the editor viewport did not produce a Tessera VisBuf frame during the captured frames"
            .to_string()
    })?;
    if let Some(error) = &view.error {
        return Err(format!("Tessera VisBuf view error: {error}").into());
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
    if vis_rgba != view.last_frame_rgba {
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

    // Legacy whole-editor screenshot (same window, same camera, Lit PBR AgX view mode).
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    let legacy_ui_png = ui.frame(&ctx, &mut app, ui_device, ui_queue, args.frames + 1)?;
    let file_editor_ui_legacy = args.out.join("editor_ui_legacy_control.png");
    RgbaImage::from_raw(args.width, args.height, legacy_ui_png)
        .ok_or("unexpected legacy editor UI screenshot byte count")?
        .save(&file_editor_ui_legacy)?;
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;

    // ---- receipt ------------------------------------------------------------------------
    let dispatch = view.last_dispatch;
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
        "The frame is visible in the editor viewport's production ViewMode3D::TesseraVisBuf path, captured through headless egui frames (ctx.run_ui + egui_wgpu offscreen rasterization of the whole editor UI, the same pattern as examples/wc_capture.rs). No on-screen desktop window was opened or screenshotted.",
        "NOT a GPU zero-copy egui present: the editor's WgpuRenderDevice is a separate wgpu device from eframe's egui-wgpu Renderer, so the ZeroCopyViewportBridge texture cannot be registered with egui and is read back to CPU for the egui::TextureHandle upload (one presentation copy per displayed frame, counted in readback.presentation_copy).",
        "The T-A gate is NOT closed and T-01 is NOT closed: no DAG, no GPU culling, no streaming, no skinning, fixed 7-material procedural shade (no texture/normal/UV material binding), one fixed scene, no 1M-triangle gate, no second backend, no frame-time parity.",
        "mode=2 (near-plane crossing / >120 px screen extent) triangles are appended to hw_cluster_queue and not rasterized by any pass; hw_clusters_count records that gap for this camera/scene.",
        "The legacy control is the editor viewport's existing uncompressed UnifiedSceneRenderer path (Viewport3dResidentState::render_legacy_control_frame) at the same camera and dimensions; depth was compared after decoding the visbuf reverse-Z float-bit payload as ndc_z = 1 - f32::from_bits(depth_bits). Coverage/depth agreement is measured, not a formal T-A tolerance gate.",
        "The verification snapshot (read_back_frame: allocates staging buffers, copies, maps, polls) is called once after the UI frame loop and is not part of the view-mode draw path.",
        "The scene is one Polyamour primitive Sphere mesh node inserted with EditorCommand::InsertNode and the editor's default directional light; the shaded RGB differs from the legacy PBR control by design (fixed procedural visbuf shade vs UnifiedSceneRenderer PBR).",
    ];
    let receipt = json!({
        "schema": "foreplay.tessera_main_view_slice.v1",
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Track X / Wave D G3b (Tessera main-view integration)",
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "zero_copy_egui_present": false,
        "ta_closed": false,
        "t01_closed": false,
        "chosen_view_path": {
            "app": "foreplay-editor",
            "ui": "tabs::viewport_3d::show -> draw_tessera_visbuf_viewport",
            "view_mode": "ViewMode3D::TesseraVisBuf",
            "view_mode_combo_label": "Tessera VisBuf (GPU compressed)",
            "render_fn": "Viewport3dResidentState::render_tessera_visbuf_frame -> tessera_view::TesseraVisBufViewState::render_frame -> HardwareCompressedVisBufRenderer::render_and_composite",
            "target": "ZeroCopyViewportBridge (Rgba8Unorm) owned by TesseraVisBufViewState",
            "editor_scene_input": "Viewport3dResidentState::frame_input.draw_items (the same HardwareDrawItem3D list the legacy UnifiedSceneRenderer consumes)",
            "capture_method": "headless egui: one Context, app.render_ui run for every frame, whole editor UI rasterized offscreen with egui_wgpu",
            "why_not_onscreen_present": "eframe owns a different wgpu device (egui_wgpu RenderState.device) than the editor's WgpuRenderDevice that owns the ZeroCopyViewportBridge/composite texture; textures cannot be shared across wgpu devices, so the composed frame goes through the editor's existing CPU egui::TextureHandle upload route",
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
            "last_submit_ms": view.last_submit_ms,
            "adapter_name_from_renderer": view.adapter_name,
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
                "basis": presentation_basis,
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
            "tessera_view_rgba8_sha256": sha256_hex(&vis_rgba),
            "legacy_control_rgba8_sha256": sha256_hex(&legacy.rgba8),
        },
        "limitations": limitations,
    });
    fs::write(
        args.out.join("receipt.json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;

    println!("tessera_main_view_capture OK");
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
}
