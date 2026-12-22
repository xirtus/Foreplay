// SPDX-License-Identifier: GPL-3.0-only
//! Wave K G3v — headless editor-UI capture of the opt-in real hardware `RenderPass` consumer in
//! the production `ViewMode3D::TesseraVisBuf` editor view path.
//!
//! What this proves:
//!
//! 1. The *real* editor view path (`tabs::viewport_3d::show` → `draw_tessera_visbuf_viewport`
//!    → `Viewport3dResidentState::render_tessera_visbuf_frame` →
//!    `TesseraVisBufViewState::render_frame` → `HardwareCompressedVisBufRenderer::render_and_composite`)
//!    is driven through the per-view opt-in setting
//!    [`Viewport3dResidentState::tessera_hw_consumer`](foreplay_editor::tabs::viewport_3d::Viewport3dResidentState::tessera_hw_consumer)
//!    = `HwQueueConsumerMode::RenderPass` (same value as `FOREPLAY_TESSERA_HW_RENDER_PASS=1`).
//! 2. Two real editor scenes are captured through the headless full-UI egui frames:
//!    * `gate_sphere_168`: the Wave D gate scene (one Polyamour sphere, 168 triangles) —
//!      passes through the opt-in RenderPass selection but has NO mode-2 clusters, so its frame
//!      must stay byte-identical to the default ComputeFallback frame;
//!    * `mode2_ground_plane`: the same sphere plus a large `Plane` node whose big triangles
//!      exceed `TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX` → routed to `hw_cluster_queue` and
//!      actually consumed by the graphics `RenderPass` (`draw_indirect` + vertex pulling).
//! 3. For both scenes the RenderPass frame is compared with the ComputeFallback frame (the G3j
//!    oracle) per pixel: mask / depth / payload / work-item index / colour, plus the legacy
//!    `UnifiedSceneRenderer` control's coverage and depth.
//! 4. A steady-state window (production draw entry, GPU-only, no presentation copy, no
//!    readback) measures the wgpu-HAL resource counter delta across N frames after warmup — 0
//!    allocations in both consumers.
//!
//! Not claimed: T-01 closure, GPU timing, an on-screen window screenshot (this is the headless
//! egui-UI rasterization used by the earlier Wave D / Wave J editor captures), or the
//! GPU-driven view mode (which is unchanged).
//!
//! Usage:
//!   cargo run -p foreplay-editor --example tessera_main_view_renderpass_capture -- \
//!       --out docs/design/tessera-main-view-renderpass-v1

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::Vec3;
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{
    RaysHouseTier, ViewMode3D, ViewportLegacyControlFrame, with_viewport_resident_state,
};
use foreplay_editor::tessera_view::TesseraVisBufSceneCounts;
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{EditorCommand, IrNode, IrValue};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, HardwareCompressedVisBufDispatchCounts, HwQueueConsumerMode,
};
use image::RgbaImage;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
tessera_main_view_renderpass_capture — Wave K G3v editor-UI capture of the opt-in RenderPass consumer

USAGE:
    cargo run -p foreplay-editor --example tessera_main_view_renderpass_capture -- --out <dir>
        [--frames <n>] [--width <px>] [--height <px>] [--warmup <n>] [--steady <n>]
";

struct Args {
    out: PathBuf,
    frames: u32,
    width: u32,
    height: u32,
    warmup: u32,
    steady: u32,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut out = PathBuf::from("docs/design/tessera-main-view-renderpass-v1");
        let mut frames = 6u32;
        let mut width = 1440u32;
        let mut height = 900u32;
        let mut warmup = 3u32;
        let mut steady = 16u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = PathBuf::from(value()?),
                "--frames" => frames = value()?.parse()?,
                "--width" => width = value()?.parse()?,
                "--height" => height = value()?.parse()?,
                "--warmup" => warmup = value()?.parse()?,
                "--steady" => steady = value()?.parse()?,
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }
        Ok(Self {
            out,
            frames: frames.max(2),
            width: width.max(640),
            height: height.max(480),
            warmup,
            steady: steady.max(1),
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

fn consumer_key(mode: HwQueueConsumerMode) -> &'static str {
    match mode {
        HwQueueConsumerMode::ComputeFallback => "compute_fallback",
        HwQueueConsumerMode::RenderPass => "render_pass",
    }
}

fn consumer_name(mode: HwQueueConsumerMode) -> &'static str {
    match mode {
        HwQueueConsumerMode::ComputeFallback => "ComputeFallback",
        HwQueueConsumerMode::RenderPass => "RenderPass",
    }
}

/// Insert one real Polyamour primitive mesh node (resolved by the viewport's
/// `resolve_node_hardware_draw_item` into triangles + normals + UVs).
fn add_primitive(
    app: &mut ForeplayEditorApp,
    name: &str,
    primitive: &str,
    position: [f32; 3],
    scale: [f32; 3],
) -> foreplay_ir::NodeId {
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
        name: name.into(),
        class_name: "MeshInstance3D".into(),
        parent: root_id,
        instance_scene: None,
        properties: std::collections::BTreeMap::new(),
        groups: Vec::new(),
    };
    node.properties.insert(
        "polyamour_primitive".into(),
        IrValue::String(primitive.into()),
    );
    node.properties
        .insert("position".into(), IrValue::Vec3(position));
    node.properties.insert("scale".into(), IrValue::Vec3(scale));
    app.execute_command(EditorCommand::InsertNode { node });
    id
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SceneKind {
    /// The Wave D / gate sphere scene: one `Sphere` node at the origin (168 triangles).
    GateSphere,
    /// The same sphere plus a large ground `Plane` node whose triangles exceed the editor's
    /// 120 px SW raster extent limit → routed to `hw_cluster_queue` (mode 2).
    Mode2GroundPlane,
}

impl SceneKind {
    fn key(self) -> &'static str {
        match self {
            SceneKind::GateSphere => "gate_sphere_168",
            SceneKind::Mode2GroundPlane => "mode2_ground_plane",
        }
    }

    fn build(self, app: &mut ForeplayEditorApp) {
        add_primitive(app, "TesseraRenderPassSphere", "Sphere", [0.0; 3], [1.0; 3]);
        if matches!(self, SceneKind::Mode2GroundPlane) {
            // primitive_plane(4.0) is two triangles in the XZ plane at y=0; scaled 3x it spans
            // 12 x 12 world units at y=-1.05. At the editor's 512x300-class target both triangles
            // project well beyond the 120 px SW limit and are routed to hw_cluster_queue.
            add_primitive(
                app,
                "TesseraRenderPassGroundPlane",
                "Plane",
                [0.0, -1.05, 0.0],
                [3.0, 1.0, 3.0],
            );
        }
    }
}

/// Offscreen egui_wgpu target that rasterizes the full editor UI exactly as the editor's egui
/// frame tessellates it (the headless pattern from the Wave D / Wave J editor captures).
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
            label: Some("tessera_renderpass_view_editor_ui_target"),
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
            label: Some("tessera_renderpass_view_ui_encoder"),
        });
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_renderpass_view_ui_pass"),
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
            label: Some("tessera_renderpass_view_ui_readback"),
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

/// HAL resource counters from `device.get_internal_counters()` (same measurement as the Wave J
/// GPU-driven editor proof). Authoritative for the "no steady-state allocations" claim.
#[derive(Clone, Copy, Debug, Default)]
struct HalCounters {
    buffers: isize,
    textures: isize,
    texture_views: isize,
    bind_groups: isize,
    bind_group_layouts: isize,
    render_pipelines: isize,
    compute_pipelines: isize,
    pipeline_layouts: isize,
    shader_modules: isize,
    command_encoders: isize,
    memory_allocations: isize,
    buffer_memory: isize,
    texture_memory: isize,
}

fn snapshot_hal(device: &wgpu::Device) -> HalCounters {
    let hal = device.get_internal_counters().hal;
    HalCounters {
        buffers: hal.buffers.read(),
        textures: hal.textures.read(),
        texture_views: hal.texture_views.read(),
        bind_groups: hal.bind_groups.read(),
        bind_group_layouts: hal.bind_group_layouts.read(),
        render_pipelines: hal.render_pipelines.read(),
        compute_pipelines: hal.compute_pipelines.read(),
        pipeline_layouts: hal.pipeline_layouts.read(),
        shader_modules: hal.shader_modules.read(),
        command_encoders: hal.command_encoders.read(),
        memory_allocations: hal.memory_allocations.read(),
        buffer_memory: hal.buffer_memory.read(),
        texture_memory: hal.texture_memory.read(),
    }
}

impl HalCounters {
    fn delta(self, before: HalCounters) -> HalCounters {
        HalCounters {
            buffers: self.buffers - before.buffers,
            textures: self.textures - before.textures,
            texture_views: self.texture_views - before.texture_views,
            bind_groups: self.bind_groups - before.bind_groups,
            bind_group_layouts: self.bind_group_layouts - before.bind_group_layouts,
            render_pipelines: self.render_pipelines - before.render_pipelines,
            compute_pipelines: self.compute_pipelines - before.compute_pipelines,
            pipeline_layouts: self.pipeline_layouts - before.pipeline_layouts,
            shader_modules: self.shader_modules - before.shader_modules,
            command_encoders: self.command_encoders - before.command_encoders,
            memory_allocations: self.memory_allocations - before.memory_allocations,
            buffer_memory: self.buffer_memory - before.buffer_memory,
            texture_memory: self.texture_memory - before.texture_memory,
        }
    }

    fn resource_delta_sum(self) -> isize {
        self.buffers
            + self.textures
            + self.texture_views
            + self.bind_groups
            + self.bind_group_layouts
            + self.render_pipelines
            + self.compute_pipelines
            + self.pipeline_layouts
            + self.shader_modules
            + self.memory_allocations
            + self.buffer_memory
            + self.texture_memory
    }

    fn to_json(self) -> Value {
        json!({
            "buffers": self.buffers,
            "textures": self.textures,
            "texture_views": self.texture_views,
            "bind_groups": self.bind_groups,
            "bind_group_layouts": self.bind_group_layouts,
            "render_pipelines": self.render_pipelines,
            "compute_pipelines": self.compute_pipelines,
            "pipeline_layouts": self.pipeline_layouts,
            "shader_modules": self.shader_modules,
            "command_encoders": self.command_encoders,
            "memory_allocations": self.memory_allocations,
            "buffer_memory": self.buffer_memory,
            "texture_memory": self.texture_memory,
        })
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn sum_stats(values: &[f64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sum: f64 = sorted.iter().sum();
    json!({
        "samples": sorted.len(),
        "min_ms": sorted.first().copied().unwrap_or(0.0),
        "median_ms": percentile(&sorted, 0.5),
        "mean_ms": if sorted.is_empty() { 0.0 } else { sum / sorted.len() as f64 },
        "p95_ms": percentile(&sorted, 0.95),
        "max_ms": sorted.last().copied().unwrap_or(0.0),
    })
}

/// Everything the live `TesseraVisBufViewState` reported after the headless UI frame loop.
#[derive(Clone, Debug)]
struct ViewTelemetry {
    hw_queue_consumer: String,
    counts: TesseraVisBufSceneCounts,
    dispatch: HardwareCompressedVisBufDispatchCounts,
    frames_rendered: u64,
    presentation_readbacks: u64,
    zero_copy_present_frames: u64,
    builds: u32,
    scene_digest: u64,
    last_submit_ms: f64,
    last_frame_rgba: Vec<u8>,
    validation_creation_checked: bool,
    validation_creation_error: Option<String>,
    validation_render_scopes: u64,
    validation_render_error: Option<String>,
    adapter_name: String,
    width: u32,
    height: u32,
    frame_draw_items: usize,
    frame_lights: usize,
}

struct SteadyWindow {
    warmup_frames: u32,
    measured_frames: u32,
    hal_delta: HalCounters,
    submit_sorted: Vec<f64>,
    devices_frames_after: u64,
    presentation_readbacks_after: u64,
    zero_copy_frames_after: u64,
}

fn telemetry_json(t: &ViewTelemetry) -> Value {
    let counts = t.counts;
    let d = t.dispatch;
    json!({
        "hw_queue_consumer": t.hw_queue_consumer,
        "counts": {
            "draw_items": counts.draw_items,
            "instances": counts.instances,
            "clusters": counts.clusters,
            "triangles": counts.triangles,
            "cluster_vertices": counts.cluster_vertices,
            "source_vertices": counts.source_vertices,
        },
        "dispatch": {
            "clear_workgroups": d.clear_workgroups,
            "raster_workgroups": d.raster_workgroups,
            "finalize_workgroups": d.finalize_workgroups,
            "shade_workgroups": d.shade_workgroups,
            "hw_fallback_indirect": d.hw_fallback_indirect,
            "hw_render_pass_indirect": d.hw_render_pass_indirect,
            "hw_render_pass_draw_indirect_calls": d.hw_render_pass_draw_indirect_calls,
            "raster_indirect": d.raster_indirect,
            "composite_vertices": d.composite_vertices,
            "composite_instances": d.composite_instances,
        },
        "frames_rendered": t.frames_rendered,
        "presentation_readbacks": t.presentation_readbacks,
        "zero_copy_present_frames": t.zero_copy_present_frames,
        "tessera_view_builds": t.builds,
        "scene_digest": t.scene_digest,
        "last_submit_ms": t.last_submit_ms,
        "width": t.width,
        "height": t.height,
        "frame_draw_items": t.frame_draw_items,
        "frame_lights": t.frame_lights,
        "validation": {
            "creation_checked": t.validation_creation_checked,
            "creation_error": t.validation_creation_error,
            "render_scopes": t.validation_render_scopes,
            "render_error": t.validation_render_error,
        },
        "adapter_name": t.adapter_name,
    })
}

struct SceneRun {
    telemetry: ViewTelemetry,
    snapshot: CompressedVisBufFrameOutput,
    legacy: ViewportLegacyControlFrame,
    last_ui_png: Vec<u8>,
    legacy_ui_png: Vec<u8>,
    steady: SteadyWindow,
    loop_validation_error: Option<String>,
    view_error: Option<String>,
    ui_frame_ms: Vec<f64>,
    composite_equals_last_frame: bool,
}

/// Run one full headless editor session (fresh app + egui Context) for `scene` with the
/// viewport resident state configured to `consumer`.
fn run_scene(
    scene: SceneKind,
    consumer: HwQueueConsumerMode,
    args: &Args,
) -> Result<SceneRun, Box<dyn Error>> {
    let mut app = ForeplayEditorApp::new(&format!(
        "Tessera renderpass view {} {}",
        scene.key(),
        consumer_key(consumer)
    ));
    app.set_workspace(EditorWorkspace::Workspace3D);
    scene.build(&mut app);
    app.selected_node = None;
    app.camera_3d = Camera3D {
        yaw: -0.62,
        pitch: 0.30,
        distance: 3.5,
        target: Vec3::new(0.0, 0.0, 0.0),
        fov_y: 52.0_f32.to_radians(),
    };
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;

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
    let wgpu_device: wgpu::Device = editor_gpu
        .device()
        .ok_or("editor has no wgpu device")?
        .clone();
    let wgpu_queue: wgpu::Queue = editor_gpu
        .queue()
        .ok_or("editor has no wgpu queue")?
        .clone();

    let ctx = egui::Context::default();
    foreplay_editor::worldcraft::install_icons(&ctx);
    let mut ui = OffscreenEditorUi::new(&wgpu_device, args.width, args.height);

    // The opt-in flag: set the public per-resident-state config field BEFORE the first UI
    // frame. That frame builds the view through the production draw_tessera_visbuf_viewport ->
    // render_tessera_visbuf_frame path, which applies the consumer to the fresh view.
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.tessera_hw_consumer = consumer;
    });

    let loop_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut last_ui_png = Vec::new();
    let mut ui_frame_ms = Vec::new();
    for step in 0..args.frames {
        let started = std::time::Instant::now();
        last_ui_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, step)?;
        ui_frame_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        if step == 0 {
            // Capture-only per-frame Validation scope for all post-first frames.
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                if let Some(view) = state.tessera_view.as_mut() {
                    view.set_validation_scope(true);
                }
            });
        }
    }
    let loop_validation_error = pollster::block_on(loop_scope.pop()).map(|e| e.to_string());

    let view_error = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.tessera_view_error.clone()
    });
    let telemetry = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        let view = state.tessera_view.as_ref()?;
        Some(ViewTelemetry {
            hw_queue_consumer: format!("{:?}", view.hw_queue_consumer()),
            counts: view.counts,
            dispatch: view.dispatch_counts(),
            frames_rendered: view.frames_rendered,
            presentation_readbacks: view.presentation_readbacks,
            zero_copy_present_frames: view.zero_copy_present_frames,
            builds: state.tessera_view_builds,
            scene_digest: view.scene_digest,
            last_submit_ms: view.last_submit_ms,
            last_frame_rgba: view.last_frame_rgba.clone(),
            validation_creation_checked: view.validation_creation_checked,
            validation_creation_error: view.validation_creation_error.clone(),
            validation_render_scopes: view.validation_render_scopes,
            validation_render_error: view.validation_render_error.clone(),
            adapter_name: view.adapter_name.clone(),
            width: view.width,
            height: view.height,
            frame_draw_items: state.frame_input.draw_items.len(),
            frame_lights: state.frame_input.lights.len(),
        })
    })
    .ok_or("the editor viewport did not build a TesseraVisBuf view")?;

    let cam = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.tessera_last_camera.clone()
    })
    .ok_or("Tessera VisBuf view state has no camera")?;
    let width = telemetry.width;
    let height = telemetry.height;

    // The per-frame validation scope waits for the device; turn it off for the steady window
    // (which measures host encode+submit time and HAL allocations only).
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        if let Some(view) = state.tessera_view.as_mut() {
            view.set_validation_scope(false);
        }
    });

    // ---- steady-state window: production view draw entry, GPU-only (no presentation copy,
    // no readback, no validation scope) ------------------------------------------------------
    for _ in 0..args.warmup {
        let ok = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state.render_tessera_visbuf_frame_gpu_only(&app, &cam, width, height)
        });
        if !ok {
            let error = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                state.tessera_view_error.clone()
            });
            return Err(format!("steady warmup frame failed: {error:?}").into());
        }
    }
    let hal_before = snapshot_hal(&wgpu_device);
    let mut steady_submit_ms: Vec<f64> = Vec::new();
    for _ in 0..args.steady {
        let ms = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            if state.render_tessera_visbuf_frame_gpu_only(&app, &cam, width, height) {
                state.tessera_view.as_ref().map(|v| v.last_submit_ms)
            } else {
                None
            }
        })
        .ok_or("steady-state RenderPass view frame failed")?;
        steady_submit_ms.push(ms);
    }
    let hal_after = snapshot_hal(&wgpu_device);
    let hal_delta = hal_after.delta(hal_before);
    steady_submit_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let (devices_frames_after, presentation_readbacks_after, zero_copy_frames_after) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            match state.tessera_view.as_ref() {
                Some(view) => (
                    view.frames_rendered,
                    view.presentation_readbacks,
                    view.zero_copy_present_frames,
                ),
                None => (0, 0, 0),
            }
        });

    // ---- verification-only snapshot after the steady window (not part of the draw path) ----
    let device = app
        .render_device
        .as_ref()
        .ok_or("editor has no wgpu device")?;
    let snapshot = with_viewport_resident_state(&ctx, Some(device), |state| {
        state
            .tessera_view
            .as_ref()
            .map(|view| view.verification_snapshot(device))
    })
    .ok_or("no Tessera VisBuf view state for the verification snapshot")??;
    let composite_equals_last_frame = snapshot.to_rgba8_bytes() == telemetry.last_frame_rgba;

    // The editor viewport's existing uncompressed UnifiedSceneRenderer control at the same
    // camera / dimensions (Wave D pattern).
    let legacy = with_viewport_resident_state(&ctx, Some(device), |state| {
        state.rays_tier = RaysHouseTier::OffForwardPlus;
        state.render_legacy_control_frame(&app, &cam, width, height)
    })
    .ok_or("the legacy UnifiedSceneRenderer control frame failed")?;

    // Whole-editor screenshot of the same UI in the legacy Lit PBR AgX view mode.
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    let legacy_ui_png = ui.frame(&ctx, &mut app, &wgpu_device, &wgpu_queue, args.frames + 1)?;
    app.view_mode_3d = ViewMode3D::TesseraVisBuf;

    Ok(SceneRun {
        telemetry,
        snapshot,
        legacy,
        last_ui_png,
        legacy_ui_png,
        steady: SteadyWindow {
            warmup_frames: args.warmup,
            measured_frames: args.steady,
            hal_delta,
            submit_sorted: steady_submit_ms,
            devices_frames_after,
            presentation_readbacks_after,
            zero_copy_frames_after,
        },
        loop_validation_error,
        view_error,
        ui_frame_ms,
        composite_equals_last_frame,
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameComparison {
    a_covered: usize,
    b_covered: usize,
    both: usize,
    only_a: usize,
    only_b: usize,
    union: usize,
    mask_iou: f64,
    depth_compared: usize,
    depth_exact_bits: usize,
    depth_mean_abs: f64,
    depth_p95_abs: f64,
    depth_max_abs: f64,
    payload_equal: usize,
    work_item_equal: usize,
    rgba_equal: usize,
    depth_bits_equal_all: bool,
    payloads_equal_all: bool,
    work_item_indices_equal_all: bool,
    rgba8_equal_all: bool,
}

/// Compare frame `a` (RenderPass) against frame `b` (ComputeFallback).
fn compare_frames(
    a: &CompressedVisBufFrameOutput,
    b: &CompressedVisBufFrameOutput,
) -> FrameComparison {
    let n = (a.width * a.height) as usize;
    let mut c = FrameComparison {
        depth_bits_equal_all: a.depth_bits == b.depth_bits,
        payloads_equal_all: a.payloads == b.payloads,
        work_item_indices_equal_all: a.work_item_indices == b.work_item_indices,
        rgba8_equal_all: a.rgba8 == b.rgba8,
        ..Default::default()
    };
    let mut diffs: Vec<f32> = Vec::new();
    let mut sum = 0.0f64;
    let mut max = 0.0f64;
    for i in 0..n {
        let ac = a.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let bc = b.depth_bits.get(i).copied().unwrap_or(0) != 0;
        match (ac, bc) {
            (true, true) => {
                c.both += 1;
                let da = 1.0 - f32::from_bits(a.depth_bits[i]);
                let db = 1.0 - f32::from_bits(b.depth_bits[i]);
                let d = (da - db).abs();
                diffs.push(d);
                sum += d as f64;
                max = max.max(f64::from(d));
                if a.depth_bits[i] == b.depth_bits[i] {
                    c.depth_exact_bits += 1;
                }
                if a.payloads.get(i) == b.payloads.get(i) {
                    c.payload_equal += 1;
                }
                if a.work_item_indices.get(i) == b.work_item_indices.get(i) {
                    c.work_item_equal += 1;
                }
                if a.rgba8.get(i) == b.rgba8.get(i) {
                    c.rgba_equal += 1;
                }
            }
            (true, false) => c.only_a += 1,
            (false, true) => c.only_b += 1,
            (false, false) => {}
        }
    }
    c.a_covered = c.both + c.only_a;
    c.b_covered = c.both + c.only_b;
    c.union = c.both + c.only_a + c.only_b;
    c.mask_iou = if c.union == 0 {
        1.0
    } else {
        c.both as f64 / c.union as f64
    };
    c.depth_compared = c.both;
    diffs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    c.depth_mean_abs = if c.both == 0 {
        0.0
    } else {
        sum / c.both as f64
    };
    c.depth_p95_abs = diffs
        .get(((c.both as f64 * 0.95).floor() as usize).min(c.both.saturating_sub(1)))
        .copied()
        .map(f64::from)
        .unwrap_or(0.0);
    c.depth_max_abs = max;
    c
}

impl FrameComparison {
    fn to_json(&self) -> Value {
        json!({
            "render_pass_covered_pixels": self.a_covered,
            "compute_fallback_covered_pixels": self.b_covered,
            "both": self.both,
            "only_render_pass": self.only_a,
            "only_compute_fallback": self.only_b,
            "mask_iou": self.mask_iou,
            "depth_compared_pixels": self.depth_compared,
            "depth_exact_bits_pixels": self.depth_exact_bits,
            "depth_mean_abs_ndc": self.depth_mean_abs,
            "depth_p95_abs_ndc": self.depth_p95_abs,
            "depth_max_abs_ndc": self.depth_max_abs,
            "payload_equal_on_common": self.payload_equal,
            "work_item_index_equal_on_common": self.work_item_equal,
            "rgba8_equal_on_common": self.rgba_equal,
            "depth_bits_equal_all_pixels": self.depth_bits_equal_all,
            "payloads_equal_all_pixels": self.payloads_equal_all,
            "work_item_indices_equal_all_pixels": self.work_item_indices_equal_all,
            "rgba8_equal_all_pixels": self.rgba8_equal_all,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct LegacyComparison {
    vis_covered: usize,
    legacy_covered: usize,
    both: usize,
    only_vis: usize,
    only_legacy: usize,
    union: usize,
    mask_iou: f64,
    depth_compared: usize,
    depth_mean_abs: f64,
    depth_p95_abs: f64,
    depth_max_abs: f64,
    pearson_r: f64,
}

fn legacy_covered(legacy: &ViewportLegacyControlFrame, i: usize) -> bool {
    legacy
        .depth_ndc
        .get(i)
        .is_some_and(|d| d.is_finite() && *d < 0.99999)
}

fn compare_to_legacy(
    frame: &CompressedVisBufFrameOutput,
    legacy: &ViewportLegacyControlFrame,
) -> LegacyComparison {
    let n = (frame.width * frame.height) as usize;
    let mut c = LegacyComparison::default();
    let mut diffs: Vec<f32> = Vec::new();
    let mut sum = 0.0f64;
    let mut max = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut sum_l = 0.0f64;
    let mut sum_vv = 0.0f64;
    let mut sum_ll = 0.0f64;
    let mut sum_vl = 0.0f64;
    for i in 0..n {
        let vis = frame.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let leg = legacy_covered(legacy, i);
        match (vis, leg) {
            (true, true) => {
                c.both += 1;
                let ours = (1.0 - f32::from_bits(frame.depth_bits[i])) as f64;
                let theirs = legacy.depth_ndc[i] as f64;
                let d = (ours - theirs).abs();
                diffs.push(d as f32);
                sum += d;
                max = max.max(d);
                sum_v += ours;
                sum_l += theirs;
                sum_vv += ours * ours;
                sum_ll += theirs * theirs;
                sum_vl += ours * theirs;
            }
            (true, false) => c.only_vis += 1,
            (false, true) => c.only_legacy += 1,
            (false, false) => {}
        }
    }
    c.vis_covered = c.both + c.only_vis;
    c.legacy_covered = c.both + c.only_legacy;
    c.union = c.both + c.only_vis + c.only_legacy;
    c.mask_iou = if c.union == 0 {
        0.0
    } else {
        c.both as f64 / c.union as f64
    };
    c.depth_compared = c.both;
    diffs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    c.depth_mean_abs = if c.both == 0 {
        0.0
    } else {
        sum / c.both as f64
    };
    c.depth_p95_abs = diffs
        .get(((c.both as f64 * 0.95).floor() as usize).min(c.both.saturating_sub(1)))
        .copied()
        .map(f64::from)
        .unwrap_or(0.0);
    c.depth_max_abs = max;
    if c.both > 0 {
        let nf = c.both as f64;
        let mean_v = sum_v / nf;
        let mean_l = sum_l / nf;
        let cov = sum_vl / nf - mean_v * mean_l;
        let var_v = (sum_vv / nf - mean_v * mean_v).max(0.0);
        let var_l = (sum_ll / nf - mean_l * mean_l).max(0.0);
        c.pearson_r = if var_v > 0.0 && var_l > 0.0 {
            cov / (var_v.sqrt() * var_l.sqrt())
        } else {
            0.0
        };
    }
    c
}

impl LegacyComparison {
    fn to_json(&self) -> Value {
        json!({
            "visbuf_covered_pixels": self.vis_covered,
            "legacy_covered_pixels": self.legacy_covered,
            "both": self.both,
            "only_visbuf": self.only_vis,
            "only_legacy": self.only_legacy,
            "mask_iou": self.mask_iou,
            "depth_compared_pixels": self.depth_compared,
            "depth_mean_abs_ndc": self.depth_mean_abs,
            "depth_p95_abs_ndc": self.depth_p95_abs,
            "depth_max_abs_ndc": self.depth_max_abs,
            "pearson_r": self.pearson_r,
            "decode": "ndc_z = 1.0 - f32::from_bits(depth_bits); legacy covered = finite depth_ndc < 0.99999",
        })
    }
}

fn coverage_diff_frame_vs_frame(
    a: &CompressedVisBufFrameOutput,
    b: &CompressedVisBufFrameOutput,
) -> Vec<u8> {
    let n = (a.width * a.height) as usize;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let ac = a.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let bc = b.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let (r, g, bl) = match (ac, bc) {
            (true, true) => (55u8, 140u8, 255u8),
            (true, false) => (255, 64, 64),
            (false, true) => (64, 230, 110),
            (false, false) => (0, 0, 0),
        };
        out[i * 4] = r;
        out[i * 4 + 1] = g;
        out[i * 4 + 2] = bl;
        out[i * 4 + 3] = 255;
    }
    out
}

fn coverage_diff_frame_vs_legacy(
    a: &CompressedVisBufFrameOutput,
    legacy: &ViewportLegacyControlFrame,
) -> Vec<u8> {
    let n = (a.width * a.height) as usize;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let ac = a.depth_bits.get(i).copied().unwrap_or(0) != 0;
        let bc = legacy_covered(legacy, i);
        let (r, g, bl) = match (ac, bc) {
            (true, true) => (55u8, 140u8, 255u8),
            (true, false) => (255, 64, 64),
            (false, true) => (64, 230, 110),
            (false, false) => (0, 0, 0),
        };
        out[i * 4] = r;
        out[i * 4 + 1] = g;
        out[i * 4 + 2] = bl;
        out[i * 4 + 3] = 255;
    }
    out
}

fn save_png(
    out: &Path,
    file: &str,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> Result<(String, Value), Box<dyn Error>> {
    let path = out.join(file);
    RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| format!("unexpected RGBA byte count for {file}"))?
        .save(&path)?;
    let sha = sha256_file(&path)?;
    Ok((file.to_string(), json!({"sha256": sha})))
}

fn scenario_key_checks(checks: &mut Map<String, Value>, key: &str, name: &str, pass: bool) {
    checks.insert(format!("{key}.{name}"), json!(pass));
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;

    let gate_rp = run_scene(
        SceneKind::GateSphere,
        HwQueueConsumerMode::RenderPass,
        &args,
    )?;
    let gate_fb = run_scene(
        SceneKind::GateSphere,
        HwQueueConsumerMode::ComputeFallback,
        &args,
    )?;
    let mode2_rp = run_scene(
        SceneKind::Mode2GroundPlane,
        HwQueueConsumerMode::RenderPass,
        &args,
    )?;
    let mode2_fb = run_scene(
        SceneKind::Mode2GroundPlane,
        HwQueueConsumerMode::ComputeFallback,
        &args,
    )?;

    // The adapter is the same for all four runs (fresh device per app). Record it once.
    let probe_app = ForeplayEditorApp::new("Tessera renderpass adapter probe");
    let adapter_info = probe_app
        .render_device
        .as_ref()
        .and_then(|d| d.adapter())
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    let adapter_json = json!({
        "name": adapter_info.name,
        "backend": format!("{:?}", adapter_info.backend),
        "device_type": format!("{:?}", adapter_info.device_type),
        "driver": adapter_info.driver,
        "driver_info": adapter_info.driver_info,
        "device": adapter_info.device,
        "vendor": adapter_info.vendor,
        "is_hardware_accelerated_report": probe_app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated()),
    });
    drop(probe_app);

    let mut checks: Map<String, Value> = Map::new();
    let mut files: Map<String, Value> = Map::new();
    let mut scenarios: Map<String, Value> = Map::new();

    for (scene, rp, fb) in [
        (SceneKind::GateSphere, &gate_rp, &gate_fb),
        (SceneKind::Mode2GroundPlane, &mode2_rp, &mode2_fb),
    ] {
        let key = scene.key();
        let width = rp.telemetry.width;
        let height = rp.telemetry.height;
        let frame_cmp = compare_frames(&rp.snapshot, &fb.snapshot);
        let legacy_cmp_rp = compare_to_legacy(&rp.snapshot, &rp.legacy);
        let legacy_cmp_fb = compare_to_legacy(&fb.snapshot, &fb.legacy);

        // ---- save PNG captures ----------------------------------------------------------
        for (mode, run) in [("render_pass", rp), ("compute_fallback", fb)] {
            let entry = save_png(
                &args.out,
                &format!("{key}_{mode}_view.png"),
                width,
                height,
                run.snapshot.to_rgba8_bytes(),
            )?;
            files.insert(entry.0, entry.1);
            let entry = save_png(
                &args.out,
                &format!("{key}_{mode}_editor_ui.png"),
                args.width,
                args.height,
                run.last_ui_png.clone(),
            )?;
            files.insert(entry.0, entry.1);
        }
        let entry = save_png(
            &args.out,
            &format!("{key}_legacy_control.png"),
            width,
            height,
            rp.legacy.rgba8.clone(),
        )?;
        files.insert(entry.0, entry.1);
        let entry = save_png(
            &args.out,
            &format!("{key}_legacy_editor_ui.png"),
            args.width,
            args.height,
            rp.legacy_ui_png.clone(),
        )?;
        files.insert(entry.0, entry.1);
        let entry = save_png(
            &args.out,
            &format!("{key}_coverage_diff_render_pass_vs_compute_fallback.png"),
            width,
            height,
            coverage_diff_frame_vs_frame(&rp.snapshot, &fb.snapshot),
        )?;
        files.insert(entry.0, entry.1);
        let entry = save_png(
            &args.out,
            &format!("{key}_coverage_diff_render_pass_vs_legacy.png"),
            width,
            height,
            coverage_diff_frame_vs_legacy(&rp.snapshot, &rp.legacy),
        )?;
        files.insert(entry.0, entry.1);

        // ---- telemetry and check derivation ---------------------------------------------
        let rp_rt = &rp.snapshot.routing_counters;
        let fb_rt = &fb.snapshot.routing_counters;
        let rp_hw = &rp.snapshot.hw_queue_counters;
        let fb_hw = &fb.snapshot.hw_queue_counters;
        let rp_rp_dispatch = rp.telemetry.dispatch;
        let fb_dispatch = fb.telemetry.dispatch;

        let base_run_checks = |prefix: &str,
                               run: &SceneRun,
                               is_render_pass: bool,
                               checks: &mut Map<String, Value>|
         -> bool {
            let ok_build = run.telemetry.builds == 1;
            let ok_frames = run.telemetry.frames_rendered == u64::from(args.frames);
            let ok_presentation = run.telemetry.presentation_readbacks == u64::from(args.frames);
            let ok_val_creation = run.telemetry.validation_creation_checked
                && run.telemetry.validation_creation_error.is_none();
            let ok_val_render = run.telemetry.validation_render_error.is_none()
                && run.loop_validation_error.is_none()
                && run.telemetry.validation_render_scopes >= u64::from(args.frames - 1);
            let ok_error = run.view_error.is_none();
            let ok_consumer = run.telemetry.hw_queue_consumer
                == if is_render_pass {
                    "RenderPass"
                } else {
                    "ComputeFallback"
                };
            let ok_composite = run.composite_equals_last_frame;
            let ok_legacy_hw = run.legacy.used_hardware_gpu;
            for (name, cond) in [
                ("one_persistent_view_build", ok_build),
                ("frames_rendered_eq_ui_frames", ok_frames),
                ("cpu_presentation_readbacks_eq_ui_frames", ok_presentation),
                ("validation_creation_checked_clean", ok_val_creation),
                ("validation_render_scopes_clean", ok_val_render),
                ("no_view_error", ok_error),
                ("view_consumer_matches_request", ok_consumer),
                ("composite_equals_last_ui_frame_bytes", ok_composite),
                ("legacy_control_used_hardware_gpu", ok_legacy_hw),
            ] {
                scenario_key_checks(checks, prefix, name, cond);
            }
            ok_build
                && ok_frames
                && ok_presentation
                && ok_val_creation
                && ok_val_render
                && ok_error
                && ok_consumer
                && ok_composite
                && ok_legacy_hw
        };

        base_run_checks(&format!("{key}.render_pass"), rp, true, &mut checks);
        base_run_checks(&format!("{key}.compute_fallback"), fb, false, &mut checks);

        let rp_dispatch_ok = rp_dispatch_ok(rp_rp_dispatch)
            && rp.snapshot.hw_consumer == HwQueueConsumerMode::RenderPass;
        let fb_dispatch_ok = fb_dispatch_ok(fb_dispatch)
            && fb.snapshot.hw_consumer == HwQueueConsumerMode::ComputeFallback;
        scenario_key_checks(
            &mut checks,
            key,
            "render_pass_dispatch_render_pass_consumer",
            rp_dispatch_ok,
        );
        scenario_key_checks(
            &mut checks,
            key,
            "compute_fallback_dispatch_fallback_consumer",
            fb_dispatch_ok,
        );
        scenario_key_checks(
            &mut checks,
            key,
            "render_pass_no_compute_fallback_dispatch",
            rp.snapshot.hw_fallback_dispatch == [0, 0, 0],
        );
        scenario_key_checks(
            &mut checks,
            key,
            "steady_zero_hal_allocations_render_pass",
            rp.steady.hal_delta.resource_delta_sum() == 0,
        );
        scenario_key_checks(
            &mut checks,
            key,
            "steady_zero_hal_allocations_compute_fallback",
            fb.steady.hal_delta.resource_delta_sum() == 0,
        );

        let is_mode2_scene = scene == SceneKind::Mode2GroundPlane;
        if is_mode2_scene {
            scenario_key_checks(
                &mut checks,
                key,
                "mode2_clusters_routed",
                rp_rt.hw_clusters_count > 0,
            );
            scenario_key_checks(
                &mut checks,
                key,
                "render_pass_consumed_queue",
                rp_hw.clusters_consumed > 0
                    && rp.snapshot.hw_indirect_args.instance_count > 0
                    && rp.snapshot.hw_indirect_args.vertex_count > 0,
            );
            scenario_key_checks(
                &mut checks,
                key,
                "compute_fallback_consumed_queue",
                fb_hw.clusters_consumed > 0 && fb.snapshot.hw_fallback_dispatch[0] > 0,
            );
        } else {
            scenario_key_checks(
                &mut checks,
                key,
                "gate_scene_has_no_mode2_clusters",
                rp_rt.hw_clusters_count == 0 && fb_rt.hw_clusters_count == 0,
            );
            scenario_key_checks(
                &mut checks,
                key,
                "bit_identical_to_compute_fallback_without_mode2_work",
                frame_cmp.depth_bits_equal_all
                    && frame_cmp.payloads_equal_all
                    && frame_cmp.work_item_indices_equal_all
                    && frame_cmp.rgba8_equal_all,
            );
        }

        // RenderPass vs ComputeFallback parity (different rasterization models: tolerance on
        // depth, exact coverage up to boundary pixels).
        let frame_parity = frame_cmp.mask_iou >= 0.999
            && frame_cmp.depth_mean_abs <= 1.0e-4
            && frame_cmp.payload_equal == frame_cmp.both
            && frame_cmp.work_item_equal == frame_cmp.both;
        scenario_key_checks(
            &mut checks,
            key,
            "render_pass_vs_compute_fallback_parity",
            frame_parity,
        );

        // Legacy control agreement is the same scale as the Wave D / G3j gate (coverage IoU /
        // depth p95) and is measured for both consumers.
        let legacy_parity_rp =
            legacy_cmp_rp.mask_iou >= 0.99 && legacy_cmp_rp.depth_p95_abs <= 5.0e-4;
        let legacy_parity_fb =
            legacy_cmp_fb.mask_iou >= 0.99 && legacy_cmp_fb.depth_p95_abs <= 5.0e-4;
        scenario_key_checks(
            &mut checks,
            key,
            "render_pass_vs_legacy_control_parity",
            legacy_parity_rp,
        );
        scenario_key_checks(
            &mut checks,
            key,
            "compute_fallback_vs_legacy_control_parity",
            legacy_parity_fb,
        );

        let rp_json = json!({
            "requested_consumer": consumer_name(HwQueueConsumerMode::RenderPass),
            "telemetry": telemetry_json(&rp.telemetry),
            "routing_counters": {
                "sw_clusters_count": rp_rt.sw_clusters_count,
                "hw_clusters_count": rp_rt.hw_clusters_count,
                "sw_triangles_count": rp_rt.sw_triangles_count,
                "hw_triangles_count": rp_rt.hw_triangles_count,
                "sw_pixels_written": rp_rt.sw_pixels_written,
                "culled_triangles_count": rp_rt.culled_triangles_count,
                "contested_pixels_count": rp_rt.contested_pixels_count,
                "hw_queue_overflow_count": rp_rt.hw_queue_overflow_count,
                "hw_cluster_queue_len": rp.snapshot.hw_cluster_queue.len(),
            },
            "hw_indirect_args": {
                "vertex_count": rp.snapshot.hw_indirect_args.vertex_count,
                "instance_count": rp.snapshot.hw_indirect_args.instance_count,
                "first_vertex": rp.snapshot.hw_indirect_args.first_vertex,
                "first_instance": rp.snapshot.hw_indirect_args.first_instance,
            },
            "hw_queue_counters": {
                "clusters_consumed": rp_hw.clusters_consumed,
                "triangles_considered": rp_hw.triangles_considered,
                "triangles_rasterized": rp_hw.triangles_rasterized,
                "pixels_written": rp_hw.pixels_written,
                "pixel_contests": rp_hw.pixel_contests,
            },
            "hw_consumer_reported_by_frame_output": format!("{:?}", rp.snapshot.hw_consumer),
            "hw_fallback_dispatch": rp.snapshot.hw_fallback_dispatch,
            "hw_cluster_queue": rp.snapshot.hw_cluster_queue,
            "verification_after_steady_window": {
                "covered_pixels": rp.snapshot.covered_pixel_count(),
                "composite_equals_last_ui_frame_bytes": rp.composite_equals_last_frame,
            },
            "steady_state": {
                "warmup_frames": rp.steady.warmup_frames,
                "measured_frames": rp.steady.measured_frames,
                "hal_delta": rp.steady.hal_delta.to_json(),
                "resource_delta_sum": rp.steady.hal_delta.resource_delta_sum(),
                "zero_resource_allocations": rp.steady.hal_delta.resource_delta_sum() == 0,
                "submit_ms": sum_stats(&rp.steady.submit_sorted),
                "basis": "device.get_internal_counters().hal delta across render_tessera_visbuf_frame_gpu_only frames after warmup; production view draw path, GPU-only (no CPU presentation copy); NOT GPU frame time",
                "frames_rendered_after": rp.steady.devices_frames_after,
                "presentation_readbacks_after": rp.steady.presentation_readbacks_after,
                "zero_copy_frames_after": rp.steady.zero_copy_frames_after,
            },
            "ui_frame_ms": sum_stats(&rp.ui_frame_ms),
            "view_error": rp.view_error,
            "loop_validation_error": rp.loop_validation_error,
        });
        let fb_json = json!({
            "requested_consumer": consumer_name(HwQueueConsumerMode::ComputeFallback),
            "telemetry": telemetry_json(&fb.telemetry),
            "routing_counters": {
                "sw_clusters_count": fb_rt.sw_clusters_count,
                "hw_clusters_count": fb_rt.hw_clusters_count,
                "sw_triangles_count": fb_rt.sw_triangles_count,
                "hw_triangles_count": fb_rt.hw_triangles_count,
                "sw_pixels_written": fb_rt.sw_pixels_written,
                "culled_triangles_count": fb_rt.culled_triangles_count,
                "contested_pixels_count": fb_rt.contested_pixels_count,
                "hw_queue_overflow_count": fb_rt.hw_queue_overflow_count,
                "hw_cluster_queue_len": fb.snapshot.hw_cluster_queue.len(),
            },
            "hw_indirect_args": {
                "vertex_count": fb.snapshot.hw_indirect_args.vertex_count,
                "instance_count": fb.snapshot.hw_indirect_args.instance_count,
                "first_vertex": fb.snapshot.hw_indirect_args.first_vertex,
                "first_instance": fb.snapshot.hw_indirect_args.first_instance,
            },
            "hw_queue_counters": {
                "clusters_consumed": fb_hw.clusters_consumed,
                "triangles_considered": fb_hw.triangles_considered,
                "triangles_rasterized": fb_hw.triangles_rasterized,
                "pixels_written": fb_hw.pixels_written,
                "pixel_contests": fb_hw.pixel_contests,
            },
            "hw_consumer_reported_by_frame_output": format!("{:?}", fb.snapshot.hw_consumer),
            "hw_fallback_dispatch": fb.snapshot.hw_fallback_dispatch,
            "hw_cluster_queue": fb.snapshot.hw_cluster_queue,
            "verification_after_steady_window": {
                "covered_pixels": fb.snapshot.covered_pixel_count(),
                "composite_equals_last_ui_frame_bytes": fb.composite_equals_last_frame,
            },
            "steady_state": {
                "warmup_frames": fb.steady.warmup_frames,
                "measured_frames": fb.steady.measured_frames,
                "hal_delta": fb.steady.hal_delta.to_json(),
                "resource_delta_sum": fb.steady.hal_delta.resource_delta_sum(),
                "zero_resource_allocations": fb.steady.hal_delta.resource_delta_sum() == 0,
                "submit_ms": sum_stats(&fb.steady.submit_sorted),
                "basis": "device.get_internal_counters().hal delta across render_tessera_visbuf_frame_gpu_only frames after warmup; production view draw path, GPU-only (no CPU presentation copy); NOT GPU frame time",
                "frames_rendered_after": fb.steady.devices_frames_after,
                "presentation_readbacks_after": fb.steady.presentation_readbacks_after,
                "zero_copy_frames_after": fb.steady.zero_copy_frames_after,
            },
            "ui_frame_ms": sum_stats(&fb.ui_frame_ms),
            "view_error": fb.view_error,
            "loop_validation_error": fb.loop_validation_error,
        });

        scenarios.insert(
            key.to_string(),
            json!({
                "scene": {
                    "description": match scene {
                        SceneKind::GateSphere => "one Polyamour Sphere node at origin (168 triangles), the Wave D gate scene",
                        SceneKind::Mode2GroundPlane => "Sphere node + large Polyamour Plane node (ground) whose triangles exceed the 120 px SW raster extent limit",
                    },
                    "counts": {
                        "draw_items": rp.telemetry.frame_draw_items,
                        "lights_in_frame_input": rp.telemetry.frame_lights,
                        "instances": rp.telemetry.counts.instances,
                        "clusters": rp.telemetry.counts.clusters,
                        "triangles": rp.telemetry.counts.triangles,
                        "cluster_vertices": rp.telemetry.counts.cluster_vertices,
                        "source_vertices": rp.telemetry.counts.source_vertices,
                    },
                    "scene_digest": rp.telemetry.scene_digest,
                },
                "render_pass": rp_json,
                "compute_fallback": fb_json,
                "render_pass_vs_compute_fallback": frame_cmp.to_json(),
                "legacy_control": {
                    "render_pass_vs_legacy": legacy_cmp_rp.to_json(),
                    "compute_fallback_vs_legacy": legacy_cmp_fb.to_json(),
                },
            }),
        );
    }

    let all_checks_pass = checks.values().all(|v| v == &json!(true));
    let failed: Vec<String> = checks
        .iter()
        .filter(|(_, v)| *v != &json!(true))
        .map(|(k, _)| k.clone())
        .collect();

    let receipt = json!({
        "schema": "foreplay.tessera_main_view_renderpass.v1",
        "date": "2026-12-22",
        "mode": "ENGINE R&D / Track X / Wave K G3v (opt-in RenderPass consumer in the real editor TesseraVisBuf view)",
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "t01_closed": false,
        "adapter": adapter_json,
        "flag": {
            "env": "FOREPLAY_TESSERA_HW_RENDER_PASS",
            "truthy_values": ["1", "true", "on", "yes", "renderpass", "render-pass", "render_pass"],
            "default": "unset/other -> HwQueueConsumerMode::ComputeFallback",
            "per_view_field": "Viewport3dResidentState::tessera_hw_consumer",
            "view_state_api": ["TesseraVisBufViewState::hw_queue_consumer", "TesseraVisBufViewState::enable_hw_render_pass", "TesseraVisBufViewState::disable_hw_render_pass", "TesseraVisBufViewState::set_hw_queue_consumer", "TesseraVisBufViewState::new_with_hw_consumer"],
            "applied_at": "next render_tessera_visbuf_frame_impl call: set_hw_queue_consumer(device, self.tessera_hw_consumer); persists across view rebuilds",
            "scope": "ViewMode3D::TesseraVisBuf only; the GPU-driven view mode and all other modes are unchanged",
            "default_changed": false,
        },
        "view_path": {
            "app": "foreplay-editor",
            "ui": "tabs::viewport_3d::show -> draw_tessera_visbuf_viewport",
            "view_mode": "ViewMode3D::TesseraVisBuf",
            "config_field": "Viewport3dResidentState::tessera_hw_consumer (opt-in)",
            "draw": "render_tessera_visbuf_frame_impl -> TesseraVisBufViewState::render_frame / render_frame_gpu_only -> HardwareCompressedVisBufRenderer::render_and_composite",
            "capture_method": "headless egui: fresh Context per run, app.render_ui for every frame, whole editor UI rasterized offscreen with egui_wgpu on the editor's own wgpu device; per-run wgpu Validation error scope and per-frame view validation scope",
            "why_not_onscreen": "no on-screen desktop window was opened or screenshotted; this is the same headless-UI capture method as the Wave D/Wave J editor captures",
        },
        "editor_window": {
            "width": args.width,
            "height": args.height,
            "egui_frames_per_run": args.frames,
        },
        "all_checks_pass": all_checks_pass,
        "checks": Value::Object(checks),
        "scenarios": Value::Object(scenarios),
        "files": Value::Object(files),
        "limitations": [
            "Headless egui-UI rasterization capture (one fresh egui::Context per run, whole editor UI through egui_wgpu offscreen); NOT an on-screen desktop-window screenshot and NOT a GPU zero-copy egui present.",
            "RenderPass vs ComputeFallback are different rasterization models (hardware top-left coverage vs per-pixel ray test): parity is measured per pixel as mask/depth/payload/work-item/colour and reported; it is not asserted to be bit-exact except on the gate scene where no cluster is routed to the mode-2 queue.",
            "The steady-state HAL delta window runs the production view draw entry (render_tessera_visbuf_frame_gpu_only -> render_frame_gpu_only) after the UI loop, with no presentation copy and no readbacks. It is NOT GPU frame time and says nothing about the existing per-displayed-frame CPU presentation copy, which still allocates its staging buffer outside the draw path.",
            "The mode-2 scene is a small synthetic editor scene (Polyamour sphere + large ground plane) chosen to trigger the SW raster extent limit in the real editor view path; it is not a scene-coverage or 1M-triangle claim. T-01 remains open.",
            "The GPU-driven view mode (TesseraVisBufGpuDriven), the 1M-triangle view, Hi-Z, streaming, multi-mesh hierarchies, skinning and frame-time parity are not touched or claimed by this slice.",
            "wgpu Validation error scopes around the headless UI loop and per-frame view renders are capture-only instrumentation; the default view has validation scopes off because popping them waits for the device.",
        ],
    });

    fs::write(
        args.out.join("receipt.json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;

    println!("tessera_main_view_renderpass_capture OK={all_checks_pass}");
    println!(
        "  adapter: {} ({:?})",
        adapter_info.name, adapter_info.device_type
    );
    for key in ["gate_sphere_168", "mode2_ground_plane"] {
        let s = &receipt["scenarios"][key];
        let rp = &s["render_pass"];
        println!(
            "  {key}: clusters={} tris={} | RP hw_clusters={} consumed={} indirect={:?} | fb hw_clusters={} consumed={} dispatch={:?}",
            s["scene"]["counts"]["clusters"],
            s["scene"]["counts"]["triangles"],
            rp["routing_counters"]["hw_clusters_count"],
            rp["hw_queue_counters"]["clusters_consumed"],
            rp["hw_indirect_args"],
            s["compute_fallback"]["routing_counters"]["hw_clusters_count"],
            s["compute_fallback"]["hw_queue_counters"]["clusters_consumed"],
            s["compute_fallback"]["hw_fallback_dispatch"],
        );
        println!(
            "    RP vs FB: iou={:.6} depth_mean={:.3e} payload_eq={}/{} workitem_eq={}/{} rgba_eq={}/{}",
            s["render_pass_vs_compute_fallback"]["mask_iou"],
            s["render_pass_vs_compute_fallback"]["depth_mean_abs_ndc"]
                .as_f64()
                .unwrap_or(0.0),
            s["render_pass_vs_compute_fallback"]["payload_equal_on_common"],
            s["render_pass_vs_compute_fallback"]["both"],
            s["render_pass_vs_compute_fallback"]["work_item_index_equal_on_common"],
            s["render_pass_vs_compute_fallback"]["both"],
            s["render_pass_vs_compute_fallback"]["rgba8_equal_on_common"],
            s["render_pass_vs_compute_fallback"]["both"],
        );
        println!(
            "    RP vs legacy: iou={:.6} p95={:.3e} | FB vs legacy: iou={:.6} p95={:.3e}",
            s["legacy_control"]["render_pass_vs_legacy"]["mask_iou"],
            s["legacy_control"]["render_pass_vs_legacy"]["depth_p95_abs_ndc"]
                .as_f64()
                .unwrap_or(0.0),
            s["legacy_control"]["compute_fallback_vs_legacy"]["mask_iou"],
            s["legacy_control"]["compute_fallback_vs_legacy"]["depth_p95_abs_ndc"]
                .as_f64()
                .unwrap_or(0.0),
        );
        println!(
            "    steady HAL delta: RP={} FB={}",
            s["render_pass"]["steady_state"]["resource_delta_sum"],
            s["compute_fallback"]["steady_state"]["resource_delta_sum"],
        );
    }
    println!("  out: {}", args.out.display());
    if !all_checks_pass {
        return Err(format!("failed checks: {failed:?}").into());
    }
    Ok(())
}

fn rp_dispatch_ok(d: HardwareCompressedVisBufDispatchCounts) -> bool {
    d.hw_render_pass_indirect
        && d.hw_render_pass_draw_indirect_calls == 1
        && !d.hw_fallback_indirect
}

fn fb_dispatch_ok(d: HardwareCompressedVisBufDispatchCounts) -> bool {
    d.hw_fallback_indirect
        && !d.hw_render_pass_indirect
        && d.hw_render_pass_draw_indirect_calls == 0
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_main_view_renderpass_capture: {error}");
        std::process::exit(1);
    }
}
