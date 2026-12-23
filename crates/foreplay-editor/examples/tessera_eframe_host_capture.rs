// SPDX-License-Identifier: GPL-3.0-only
//! Wave F G3g — deterministic capture of the **stock eframe host's same-device Tessera present**
//! path, without opening a window.
//!
//! The normal editor entry point (`src/main.rs`) now hands its own `WgpuRenderDevice`
//! (instance/adapter/device/queue) to `eframe` through the public, safe
//! `egui_wgpu::WgpuSetup::Existing` and installs eframe's resulting `RenderState` with
//! `ForeplayEditorApp::install_tessera_egui_wgpu_host`. This example reproduces the second half
//! of that wiring headlessly and deterministically:
//!
//! * it builds a `RenderState` (same public fields as eframe's) whose `egui_wgpu::Renderer` is
//!   created on the **editor's own** `wgpu::Device`/`Queue`;
//! * it installs it with `install_tessera_egui_wgpu_host` (device identity is checked with
//!   `wgpu::Device`'s `PartialEq`, not by name);
//! * it also verifies that `existing_device_wgpu_configuration(&editor_device)` is a
//!   `WgpuSetup::Existing` whose instance/adapter/device/queue are the editor's own handles — the
//!   handoff `src/main.rs` gives to the real eframe window host;
//! * then it runs real editor UI frames (`egui::Context::run_ui` → `ForeplayEditorApp::render_ui`
//!   → the production `ViewMode3D::TesseraVisBuf` draw path) and rasterizes the whole UI
//!   offscreen with the same renderer.
//!
//! Frame 0 creates the persistent Tessera view + bridge texture and does the one CPU
//! presentation copy (`render_frame`) while the bridge texture view is registered with the
//! same-device `egui_wgpu::Renderer` (`register_native_texture`). Frames 1..N go through
//! `render_tessera_visbuf_frame_gpu_only` and paint the registered `egui::TextureId` directly:
//! `zero_copy_present_frames = N - 1`, `presentation_readbacks = 1`.
//!
//! It does NOT open an actual eframe window/surface (`desktop_window_screenshot=false`); that
//! on-device check remains documented in `docs/design/tessera-eframe-host-v1/README.md`.
//!
//! Usage:
//!   cargo run -p foreplay-editor --example tessera_eframe_host_capture -- \
//!       --out docs/design/tessera-eframe-host-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::Vec3;
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{ViewMode3D, with_viewport_resident_state};
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{EditorCommand, IrNode, IrValue};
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
        let mut out = PathBuf::from("docs/design/tessera-eframe-host-v1");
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

/// Insert one real Polyamour primitive mesh node (the viewport resolves it with
/// `resolve_node_hardware_draw_item`, i.e. a real triangles/normals/UVs `HardwareDrawItem3D`).
fn add_primitive_node(app: &mut ForeplayEditorApp) {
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
        name: "TesseraEframeHostSphere".into(),
        class_name: "MeshInstance3D".into(),
        parent: None,
        instance_scene: None,
        properties: std::collections::BTreeMap::new(),
        groups: Vec::new(),
    };
    node.properties.insert(
        "polyamour_primitive".into(),
        IrValue::String("Sphere".into()),
    );
    app.execute_command(EditorCommand::InsertNode { node });
}

/// Offscreen target for the whole editor UI, using the `RenderState.renderer` that the editor's
/// Tessera view registers its bridge texture with.
struct OffscreenUi {
    target: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl OffscreenUi {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tessera_eframe_host_ui_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            target,
            view,
            width,
            height,
        }
    }

    /// Run one real editor UI frame (`app.render_ui`) and rasterize the whole UI offscreen.
    fn frame(
        &self,
        ctx: &egui::Context,
        app: &mut ForeplayEditorApp,
        state: &egui_wgpu::RenderState,
        step: u32,
    ) -> Result<(), Box<dyn Error>> {
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: 1.0,
        };
        let rect =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(self.width as f32, self.height as f32));
        let input = egui::RawInput {
            screen_rect: Some(rect),
            time: Some(f64::from(step) / 60.0),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| app.render_ui(ui));
        {
            let mut renderer = state.renderer.write();
            for (id, deltas) in out.textures_delta.set.drain() {
                for delta in deltas {
                    renderer.update_texture(&state.device, &state.queue, id, &delta);
                }
            }
        }
        out.textures_delta.clear();
        let jobs = ctx.tessellate(out.shapes, screen.pixels_per_point);

        let mut encoder = state
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tessera_eframe_host_ui_encoder"),
            });
        let mut renderer = state.renderer.write();
        let extra =
            renderer.update_buffers(&state.device, &state.queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_eframe_host_ui_pass"),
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
            renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
        }
        drop(renderer);
        state
            .queue
            .submit(extra.into_iter().chain([encoder.finish()]));
        Ok(())
    }

    /// Read the final offscreen UI screenshot (RGBA8) for the capture PNG.
    fn read_back(&self, state: &egui_wgpu::RenderState) -> Result<Vec<u8>, Box<dyn Error>> {
        let row_bytes = (self.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_eframe_host_ui_readback"),
            size: u64::from(self.height) * u64::from(row_bytes),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = state
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tessera_eframe_host_ui_readback_encoder"),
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
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        state.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        state.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        let rgba = slice
            .get_mapped_range()?
            .chunks_exact(row_bytes as usize)
            .flat_map(|row| row[..self.width as usize * 4].iter().copied())
            .collect();
        readback.unmap();
        Ok(rgba)
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_eframe_host_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;

    let mut app = ForeplayEditorApp::new("Tessera eframe host capture");
    app.set_workspace(EditorWorkspace::Workspace3D);
    add_primitive_node(&mut app);
    app.selected_node = None;
    app.camera_3d = Camera3D {
        yaw: -0.62,
        pitch: 0.30,
        distance: 3.5,
        target: Vec3::new(0.0, 0.0, 0.0),
        fov_y: 52.0_f32.to_radians(),
    };
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;

    // Everything borrowed from the app's render_device is cloned/derived in this block so the
    // app can be borrowed mutably again for the UI frames below.
    let (
        adapter_info,
        editor_wgpu_device,
        editor_wgpu_queue,
        editor_adapter,
        editor_instance,
        wgpu_config,
        adapter_summary,
        is_hardware_accelerated,
    ) = {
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
        let editor_wgpu_device: wgpu::Device = editor_gpu
            .device()
            .ok_or("editor has no wgpu device")?
            .clone();
        let editor_wgpu_queue: wgpu::Queue = editor_gpu
            .queue()
            .ok_or("editor has no wgpu queue")?
            .clone();
        let editor_adapter = editor_gpu
            .adapter()
            .ok_or("editor has no wgpu adapter")?
            .clone();
        let editor_instance = editor_gpu.instance().clone();
        // ---- the handoff src/main.rs gives the real eframe window host --------------------
        let wgpu_config = foreplay_editor::tessera_eframe_host::existing_device_wgpu_configuration(
            editor_gpu,
        )
        .ok_or("existing_device_wgpu_configuration returned None for a live editor device")?;
        (
            adapter_info,
            editor_wgpu_device,
            editor_wgpu_queue,
            editor_adapter,
            editor_instance,
            wgpu_config,
            editor_gpu.adapter_summary(),
            editor_gpu.is_hardware_accelerated(),
        )
    };
    let (handoff_kind, handoff_instance_same, handoff_adapter_same, handoff_device_same, handoff_queue_same) =
        match &wgpu_config.wgpu_setup {
            egui_wgpu::WgpuSetup::Existing(existing) => (
                "Existing",
                existing.instance == editor_instance,
                existing.adapter == editor_adapter,
                existing.device == editor_wgpu_device,
                existing.queue == editor_wgpu_queue,
            ),
            _ => ("CreateNew", false, false, false, false),
        };
    if !(handoff_instance_same && handoff_adapter_same && handoff_device_same && handoff_queue_same)
    {
        return Err("editor->eframe WgpuSetup::Existing does not reuse the editor handles".into());
    }

    // ---- same-device egui-wgpu RenderState (eframe's public fields) -----------------------
    let target_format = wgpu::TextureFormat::Rgba8Unorm;
    let egui_renderer =
        egui_wgpu::Renderer::new(&editor_wgpu_device, target_format, Default::default());
    let render_state = egui_wgpu::RenderState {
        adapter: editor_adapter.clone(),
        available_adapters: vec![editor_adapter.clone()],
        instance: editor_instance.clone(),
        device: editor_wgpu_device.clone(),
        queue: editor_wgpu_queue.clone(),
        target_format,
        renderer: Arc::new(egui::epaint::mutex::RwLock::new(egui_renderer)),
        surface_config: egui_wgpu::SurfaceConfig::HIGH_THROUGHPUT,
    };
    app.install_tessera_egui_wgpu_host(&render_state)?;
    let host_installed = app.tessera_egui_wgpu_host.is_some();

    let ctx = egui::Context::default();
    foreplay_editor::worldcraft::install_icons(&ctx);
    let ui = OffscreenUi::new(&render_state.device, args.width, args.height);

    let mut frame_history = Vec::new();
    for step in 0..args.frames {
        let before = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state
                .tessera_view
                .as_ref()
                .map(|v| (v.frames_rendered, v.presentation_readbacks, v.zero_copy_present_frames))
        });
        ui.frame(&ctx, &mut app, &render_state, step)?;
        let after = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            (
                state
                    .tessera_view
                    .as_ref()
                    .map(|v| (v.frames_rendered, v.presentation_readbacks, v.zero_copy_present_frames)),
                state.tessera_native_present_tex.is_some(),
                state.tessera_view_error.clone(),
            )
        });
        let (frames_rendered, presentation_readbacks, zero_copy_present_frames) =
            after.0.unwrap_or((0, 0, 0));
        if let Some(error) = &after.2 {
            return Err(format!("Tessera VisBuf view error on frame {step}: {error}").into());
        }
        frame_history.push(json!({
            "frame": step,
            "before": before.map(|(f, r, z)| json!({"frames_rendered": f, "presentation_readbacks": r, "zero_copy_present_frames": z})),
            "after": {
                "frames_rendered": frames_rendered,
                "presentation_readbacks": presentation_readbacks,
                "zero_copy_present_frames": zero_copy_present_frames,
                "native_present_tex_set": after.1,
            }
        }));
        eprintln!(
            "frame {step}: frames={frames_rendered} readbacks={presentation_readbacks} zero_copy={zero_copy_present_frames} native={}",
            after.1
        );
    }

    let view = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        let v = state.tessera_view.as_ref()?;
        Some((
            v.width,
            v.height,
            v.scene_digest,
            v.counts,
            v.frames_rendered,
            v.presentation_readbacks,
            v.zero_copy_present_frames,
            v.dispatch_counts(),
            v.last_submit_ms,
            v.adapter_name.clone(),
            v.vram_stats().clone(),
            state.tessera_view_builds,
            state.tessera_native_present_tex.is_some(),
            state.tessera_native_present_registrations,
            state.tessera_native_present_releases,
            state.tessera_native_present_error.clone(),
        ))
    })
    .ok_or("the editor viewport did not produce a Tessera VisBuf view")?;
    let (
        view_width,
        view_height,
        scene_digest,
        counts,
        frames_rendered,
        presentation_readbacks,
        zero_copy_present_frames,
        dispatch,
        last_submit_ms,
        adapter_name,
        vram_stats,
        builds,
        native_tex_set,
        registrations,
        releases,
        native_error,
    ) = view;

    if builds != 1 {
        return Err(format!("expected one persistent Tessera build, got {builds}").into());
    }
    if presentation_readbacks != 1 {
        return Err(format!(
            "expected exactly one CPU presentation copy (frame 0), got {presentation_readbacks}"
        )
        .into());
    }
    if zero_copy_present_frames != u64::from(args.frames - 1) {
        return Err(format!(
            "expected {} zero-copy frames, got {zero_copy_present_frames}",
            args.frames - 1
        )
        .into());
    }
    if !native_tex_set || registrations != 1 || releases != 0 {
        return Err("unexpected Tessera native texture registration counters".into());
    }
    if let Some(error) = &native_error {
        return Err(format!("native registration error: {error}").into());
    }

    // ---- capture PNG: the whole editor UI of the last (zero-copy) frame ----------------------
    let last_ui_png = ui.read_back(&render_state)?;
    if last_ui_png.len() != (args.width as usize) * (args.height as usize) * 4 {
        return Err("unexpected editor UI screenshot byte count".into());
    }
    let lit_pixels = last_ui_png
        .chunks_exact(4)
        .filter(|px| px[0] > 24 || px[1] > 24 || px[2] > 24)
        .count();
    if lit_pixels < 10_000 {
        return Err(format!("editor UI screenshot has too few lit pixels: {lit_pixels}").into());
    }
    let png_path = args.out.join("editor_ui_tessera_eframe_host.png");
    RgbaImage::from_raw(args.width, args.height, last_ui_png.clone())
        .ok_or("unexpected editor UI screenshot byte count")?
        .save(&png_path)?;

    let receipt = json!({
        "schema": "foreplay.tessera_eframe_host.v1",
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Track X convergence / Wave F G3g (Tessera stock eframe host same-device zero-copy)",
        "adapter": {
            "name": adapter_info.name,
            "backend": format!("{:?}", adapter_info.backend),
            "device_type": format!("{:?}", adapter_info.device_type),
            "driver": adapter_info.driver,
            "driver_info": adapter_info.driver_info,
            "device": adapter_info.device,
            "vendor": adapter_info.vendor,
            "adapter_name_from_renderer": adapter_name,
            "adapter_summary": adapter_summary,
            "is_hardware_accelerated_report": is_hardware_accelerated,
        },
        "handoff": {
            "mechanism": "eframe::egui_wgpu::WgpuSetup::Existing built from the editor's WgpuRenderDevice (instance = editor_gpu.instance(), adapter = editor_gpu.adapter(), device = editor_gpu.device(), queue = editor_gpu.queue())",
            "where": "crates/foreplay-editor/src/main.rs: native_options.wgpu_options = existing_device_wgpu_configuration(app.render_device)",
            "setup_kind": handoff_kind,
            "instance_same": handoff_instance_same,
            "adapter_same": handoff_adapter_same,
            "device_same": handoff_device_same,
            "queue_same": handoff_queue_same,
            "host_install_ok": host_installed,
            "host_device_equals_editor_device": render_state.device == editor_wgpu_device,
            "basis": "existing_device_wgpu_configuration() returns the editor's cloned wgpu handles in WgpuSetup::Existing; src/main.rs assigns that configuration to eframe::NativeOptions and installs cc.wgpu_render_state with install_tessera_egui_wgpu_host (same wgpu::Instance Arc identity AND same wgpu::Device; Device PartialEq alone can collide across instances)",
        },
        "capture_host": {
            "method": "headless same-device host: egui_wgpu::Renderer::new(editor_device, Rgba8Unorm) wrapped in a manually constructed public egui_wgpu::RenderState; app.install_tessera_egui_wgpu_host(&state); one egui::Context; each frame = ctx.run_ui(app.render_ui) -> renderer.update_texture -> tessellate -> update_buffers -> offscreen render pass -> submit; final frame read back to PNG",
            "actual_eframe_window": false,
            "desktop_window_screenshot": false,
            "why_not_onscreen": "No on-screen eframe window was opened (headless capture). The WgpuSetup::Existing handoff that the real eframe entry point uses is constructed and checked for handle identity here; eframe's own surface creation, begin_pass and winit event loop are not exercised by this capture.",
            "egui_frames": args.frames,
            "width": args.width,
            "height": args.height,
            "final_screenshot_lit_pixels": lit_pixels,
        },
        "frame_history": frame_history,
        "zero_copy": {
            "same_device_host": true,
            "host_install_ok": host_installed,
            "registered_native_texture": native_tex_set,
            "registrations": registrations,
            "stale_registrations_released": releases,
            "native_present_error": native_error,
            "cpu_presentation_frames": presentation_readbacks,
            "zero_copy_present_frames": zero_copy_present_frames,
            "tessera_frames_rendered": frames_rendered,
            "tessera_renderer_builds": builds,
            "basis": "frame 0: ViewMode3D::TesseraVisBuf -> draw_tessera_visbuf_viewport -> render_tessera_visbuf_frame (one read_texture_rgba8 presentation copy, creates the persistent view) -> ensure_native_present_registration -> register_native_texture(bridge texture view); frames 1..N: view_current && tessera_native_present_tex -> render_tessera_visbuf_frame_gpu_only (render_and_composite only: no read_texture_rgba8, no staging, no map_async, no device.poll, no ctx.load_texture) and painter.image(native_id)",
            "stock_eframe_host_wiring_present": true,
            "actual_eframe_window_verified": false,
        },
        "tessera_view": {
            "width": view_width,
            "height": view_height,
            "scene_digest": scene_digest,
            "scene_counts": {
                "draw_items": counts.draw_items,
                "instances": counts.instances,
                "clusters": counts.clusters,
                "triangles": counts.triangles,
                "cluster_vertices": counts.cluster_vertices,
                "source_vertices": counts.source_vertices,
            },
            "dispatch_counts": {
                "clear_workgroups": dispatch.clear_workgroups,
                "raster_workgroups": dispatch.raster_workgroups,
                "finalize_workgroups": dispatch.finalize_workgroups,
                "shade_workgroups": dispatch.shade_workgroups,
                "composite_vertices": dispatch.composite_vertices,
                "composite_instances": dispatch.composite_instances,
            },
            "last_submit_ms": last_submit_ms,
            "vram": {
                "uncompressed_vertex_buffer_bytes": vram_stats.uncompressed_vertex_buffer_bytes,
                "compressed_geometry_bytes": vram_stats.compressed_geometry_bytes,
                "equivalent_uncompressed_bytes": vram_stats.equivalent_uncompressed_bytes,
                "compression_ratio": vram_stats.compression_ratio,
            },
        },
        "gate_flags": {
            "g3g_same_device_host_wiring_delivered": true,
            "g3g_wgpu_setup_existing_handoff_built": handoff_kind == "Existing" && handoff_device_same,
            "g3g_deterministic_same_device_host_test_added": true,
            "g3g_headless_same_device_zero_copy_frames_measured": zero_copy_present_frames > 0,
            "g3g_actual_eframe_window_zero_copy_verified": false,
            "stock_eframe_cpu_presentation_copy_removed_for_installed_host": native_tex_set && zero_copy_present_frames > 0,
            "ta_closed_for_gate_capture_wave_e": true,
            "t01_closed": false,
        },
        "limitations": [
            "This is a headless same-device host capture: no actual eframe window, winit event loop, surface, begin_pass or on-screen screenshot was produced. Whether the real window host takes the zero-copy path (it should: main.rs hands its own device to eframe and installs cc.wgpu_render_state) is not observed here.",
            "The editor's WgpuRenderDevice::new_or_fallback instance is wgpu::Instance::default() without a display handle. On platforms whose presentation requires a display-handle instance (eframe names Wayland with GLES), the WgpuSetup::Existing handoff may not yield a surface-compatible instance; not exercised on this macOS/Metal machine.",
            "Only the ViewMode3D::TesseraVisBuf view mode's present path is studied. The rest of the editor's UnifiedSceneRenderer viewport path still uses its CPU readback route.",
            "T-01 is still open: no DAG/hierarchical culling, no streaming, no 1M-triangle gate, no frame-time parity, one fixed 168-triangle sphere scene and the 2048-work-item compressed-visbuf cap.",
            "The frame-0 CPU presentation copy is still made once per view creation/rebuild (by design: it creates the persistent renderer and bridge texture before native registration); the zero-copy path starts with the next frame.",
            "The same-device host test and this capture construct egui_wgpu::RenderState manually from its public fields (the same fields eframe fills). eframe's own RenderState construction is not exercised headlessly."
        ],
    });
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)?;
    fs::write(args.out.join("receipt.json"), &receipt_bytes)?;

    let artifacts = json!({
        "editor_ui_tessera_eframe_host.png": {
            "sha256": sha256_hex(&fs::read(&png_path)?),
            "bytes": fs::metadata(&png_path)?.len(),
        },
        "receipt.json": {
            "sha256": sha256_hex(&receipt_bytes),
            "bytes": receipt_bytes.len(),
        }
    });
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("cannot resolve the workspace root from CARGO_MANIFEST_DIR")?;
    let source_files: Vec<_> = [
        "crates/foreplay-editor/src/tessera_eframe_host.rs",
        "crates/foreplay-editor/src/tessera_view.rs",
        "crates/foreplay-editor/src/tabs/viewport_3d.rs",
        "crates/foreplay-editor/src/lib.rs",
        "crates/foreplay-editor/src/main.rs",
        "crates/foreplay-editor/examples/tessera_eframe_host_capture.rs",
        "crates/foreplay-render/src/wgpu_backend.rs",
    ]
    .iter()
    .map(|rel| {
        let bytes = fs::read(root.join(rel))?;
        Ok(json!({"path": rel, "bytes": bytes.len(), "sha256": sha256_hex(&bytes)}))
    })
    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let manifest = json!({
        "schema": "foreplay.tessera_eframe_host.manifest.v1",
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Track X / Wave F G3g (Tessera stock eframe host same-device zero-copy)",
        "state": "same_device_host_wiring_delivered__headless_same_device_zero_copy_measured__actual_eframe_window_unverified",
        "authority": [
            "../continuum-tessera-closure-board.md",
            "../tessera-gate-t-v1/README.md",
            "../tessera-gate-t-v1/receipt.json"
        ],
        "gate_flags": receipt["gate_flags"],
        "measured": {
            "frames": args.frames,
            "tessera_frames_rendered": frames_rendered,
            "presentation_readbacks": presentation_readbacks,
            "zero_copy_present_frames": zero_copy_present_frames,
            "registrations": registrations,
            "tessera_renderer_builds": builds,
            "width": view_width,
            "height": view_height,
            "scene_digest": scene_digest,
        },
        "artifacts": artifacts,
        "source_files": source_files,
        "commands": [
            "CARGO_TARGET_DIR=/tmp/foreplay-tessera-eframe-target cargo test -p foreplay-editor --lib tessera_eframe_host -- --nocapture",
            "CARGO_TARGET_DIR=/tmp/foreplay-tessera-eframe-target cargo run -p foreplay-editor --example tessera_eframe_host_capture -- --out docs/design/tessera-eframe-host-v1"
        ],
    });
    fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    println!(
        "tessera eframe host capture: adapter={} {}x{} frames={} tessera_frames={} presentation_readbacks={} zero_copy_present_frames={} builds={} registrations={}",
        adapter_info.name,
        view_width,
        view_height,
        args.frames,
        frames_rendered,
        presentation_readbacks,
        zero_copy_present_frames,
        builds,
        registrations
    );
    println!(
        "handoff: setup_kind={handoff_kind} instance_same={handoff_instance_same} adapter_same={handoff_adapter_same} device_same={handoff_device_same} queue_same={handoff_queue_same}"
    );
    Ok(())
}
