// SPDX-License-Identifier: GPL-3.0-only
//! Wave L G3x — conservative Hi-Z occlusion bound into the GPU-driven editor view.
//!
//! The real editor GPU-driven view (`ViewMode3D::TesseraVisBufGpuDriven` →
//! `TesseraGpuDrivenViewState::render_frame`) now has an opt-in Hi-Z path:
//!
//! 1. frame N renders (plain hierarchy cull) and its compressed-VisBuf depth output
//!    (`CompressedVisBufFrameOutput::depth_bits`, reverse-Z) is captured as the
//!    previous-frame depth (`TesseraGpuDrivenViewState::enable_hiz_occlusion`);
//! 2. the reverse-Z depth is converted to standard near-to-far depth, uploaded through an
//!    R32Float texture + full-screen `@builtin(frag_depth)` pass into a `Depth32Float` source
//!    texture, and reduced by `NaniteHiZPyramid` (G3t max-depth mips);
//! 3. frame N+1 calls `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz` with the same
//!    `view_proj` that produced that depth (the G3t conservative AABB vs Hi-Z predicate);
//! 4. any camera change makes the current `view_proj` differ bitwise: that frame culls plain
//!    and re-captures its depth; the next frame resumes Hi-Z. No temporal reprojection is
//!    claimed.
//!
//! The scene is the Wave K 1M-triangle displaced sphere instanced twice: a back sphere at the
//! origin and an identical front sphere 20 m closer to the camera (the occluder). Both are real
//! editor `HardwareDrawItem3D`s injected into the viewport's draw list (same capture bridge as
//! the Wave K G3u example).
//!
//! What is measured (all on the real editor view, Apple M5 / Metal):
//!   * baseline (Hi-Z off) vs Hi-Z selection keys/triangles/visited/workgroups;
//!   * Hi-Z selection is a subset of the same-view plain selection; the rendered depth, rgba8
//!     and resolved visbuf identity are identical pixel-for-pixel (no false cull);
//!   * GPU Hi-Z selection == CPU oracle `hierarchical_cull_clusters_top_down_hiz` over the
//!     read-back GPU pyramid; GPU plain selection == CPU plain oracle;
//!   * independently, every vertex of every omitted plain-cut cluster is behind the captured
//!     previous-frame depth at its pixel (independent of the Hi-Z mip predicate);
//!   * steady-state `render_frame_gpu_only` window with Hi-Z enabled: HAL counters and host
//!     encode+submit times; plus a plain-cull control window for comparison.
//!
//! Usage:
//!   cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_hiz_capture -- \
//!       --out docs/design/tessera-gpu-driven-view-hiz-v1

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{ViewMode3D, with_viewport_resident_state};
use foreplay_editor::tessera_gpu_driven_view::{
    TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD, TesseraGpuDrivenScene,
    tessera_gpu_driven_1m_scene_draw_item,
};
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_render::nanite_cluster_gpu::{
    DEFAULT_CULL_FLAGS, GpuHierarchyCullReadback, NaniteCullParams,
    hierarchical_cull_clusters_top_down, hierarchical_cull_clusters_top_down_hiz,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, GpuCompressedClusterWorkItem,
};
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

const USAGE: &str = "\
tessera_gpu_driven_view_hiz_capture — Wave L G3x conservative Hi-Z in the editor GPU-driven view

USAGE:
    cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_hiz_capture -- --out <dir>
        [--frames <n>] [--width <px>] [--height <px>] [--warmup <n>] [--steady <n>]

  --frames   total headless editor UI frames (frame 0 primes the empty scene signature; frames
             1-2 are plain baseline frames; after frame 2 Hi-Z is enabled in the resident view
             and frames 3.. run the Hi-Z cull; default 6, minimum 5)
  --width    offscreen editor UI width (default 1440)
  --height   offscreen editor UI height (default 900)
  --warmup   steady-state warm-up draw-only frames (default 3)
  --steady   measured steady-state draw-only frames (default 16)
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
        let mut out = PathBuf::from("docs/design/tessera-gpu-driven-view-hiz-v1");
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
        if frames < 5 {
            return Err("--frames must be >= 5 (1 prime + 2 plain + 2 Hi-Z UI frames)".into());
        }
        Ok(Self {
            out,
            frames,
            width,
            height,
            warmup,
            steady,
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

/// Offscreen egui_wgpu target that rasterizes the full editor UI exactly as the editor's egui
/// frame tessellates it (same headless pattern as the Wave K G3u capture).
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
            label: Some("tessera_gpu_driven_hiz_editor_ui_target"),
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

    /// One real editor UI frame (`app.render_ui`) rasterized offscreen; returns the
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
            label: Some("tessera_gpu_driven_hiz_ui_encoder"),
        });
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_gpu_driven_hiz_ui_pass"),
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
            label: Some("tessera_gpu_driven_hiz_ui_readback"),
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
            .get_mapped_range()
            .map_err(|e| format!("ui readback map failed: {e}"))?
            .chunks_exact(row_bytes as usize)
            .flat_map(|row| row[..width as usize * 4].iter().copied())
            .collect();
        readback.unmap();
        Ok(rgba)
    }
}

/// HAL resource counters from `device.get_internal_counters()`.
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

    fn to_json(self) -> serde_json::Value {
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

fn fnv1a64_words(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn fnv1a64_u64s(values: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for value in values {
        for b in value.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// Resolve per-pixel visbuf identity through the GPU-produced work-item table.
///
/// The packed payload's meshlet field encodes the compacted work-item slot, so the payload
/// alone is NOT a stable identity when the selection changes. The depth-resolved
/// `work_item_indices` → work item → `(instance, cluster)` mapping is.
fn resolved_pixel_identities(
    frame: &CompressedVisBufFrameOutput,
    work_items: &[GpuCompressedClusterWorkItem],
) -> Vec<u64> {
    frame
        .work_item_indices
        .iter()
        .enumerate()
        .map(|(px, &wi)| {
            if frame.depth_bits[px] == 0 {
                return 0;
            }
            if wi == u32::MAX {
                return u64::MAX;
            }
            let item = &work_items[wi as usize];
            (1u64 << 63)
                | ((item.cluster_id as u64) << 32)
                | ((item.instance_id as u64) << 8)
                | u64::from(frame.payloads[px] & 0x3F)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
struct IndependentOcclusionScan {
    omitted_clusters: u64,
    omitted_vertices: u64,
    omitted_vertices_in_front_of_depth: u64,
    kept_clusters_checked: u64,
    kept_clusters_all_vertices_behind_depth: u64,
}

/// Project every triangle vertex of `cluster` of `instance` and compare its standard NDC depth
/// with the captured previous-frame depth at that pixel. Returns
/// `(vertices_checked, vertices_not_proven_behind_depth)`.
fn cluster_vertices_behind_previous_depth(
    scene: &TesseraGpuDrivenScene,
    view_proj: &Mat4,
    width: u32,
    height: u32,
    depth_bits: &[u32],
    instance: u32,
    cluster: u32,
) -> (u64, u64) {
    let cluster_meta = &scene.mesh.clusters[cluster as usize];
    let start = cluster_meta.first_index as usize;
    let end = start + cluster_meta.index_count as usize;
    let model = Mat4::from_cols_array_2d(&scene.culler_instances[instance as usize].model);
    let mut checked = 0u64;
    let mut not_behind = 0u64;
    for &vertex_index in &scene.mesh.indices[start..end] {
        checked += 1;
        let local = Vec3::from_array(scene.mesh.vertices[vertex_index as usize].pos);
        let world = model.transform_point3(local);
        let clip = *view_proj * world.extend(1.0);
        if clip.w <= 1.0e-4 {
            not_behind += 1;
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        let u = ndc.x * 0.5 + 0.5;
        let v = 0.5 - ndc.y * 0.5;
        if !(0.0..1.0).contains(&u)
            || !(0.0..1.0).contains(&v)
            || !(0.0..1.0).contains(&ndc.z)
        {
            not_behind += 1;
            continue;
        }
        let ix = ((u * width as f32) as u32).min(width - 1);
        let iy = ((v * height as f32) as u32).min(height - 1);
        let standard_depth =
            1.0 - f32::from_bits(depth_bits[(iy * width + ix) as usize]);
        if ndc.z <= standard_depth + 1.0e-7 {
            not_behind += 1;
        }
    }
    (checked, not_behind)
}

fn independent_occlusion_scan(
    scene: &TesseraGpuDrivenScene,
    view_proj: &Mat4,
    width: u32,
    height: u32,
    depth_bits: &[u32],
    baseline: &GpuHierarchyCullReadback,
    hiz: &GpuHierarchyCullReadback,
) -> IndependentOcclusionScan {
    let baseline_keys = baseline.sorted_selection_keys();
    let hiz_keys = hiz.sorted_selection_keys();
    let mut scan = IndependentOcclusionScan::default();
    for &(instance, cluster) in &baseline_keys {
        let (checked, not_behind) = cluster_vertices_behind_previous_depth(
            scene,
            view_proj,
            width,
            height,
            depth_bits,
            instance,
            cluster,
        );
        if hiz_keys.binary_search(&(instance, cluster)).is_ok() {
            scan.kept_clusters_checked += 1;
            if checked > 0 && not_behind == 0 {
                scan.kept_clusters_all_vertices_behind_depth += 1;
            }
        } else {
            scan.omitted_clusters += 1;
            scan.omitted_vertices += checked;
            scan.omitted_vertices_in_front_of_depth += not_behind;
        }
    }
    scan
}

fn level_stats_match(gpu: &GpuHierarchyCullReadback, cpu: &foreplay_render::nanite_cluster_gpu::HierarchicalClusterCut) -> bool {
    gpu.level_stats.len() == cpu.level_stats.len()
        && gpu
            .level_stats
            .iter()
            .zip(&cpu.level_stats)
            .all(|(g, c)| {
                g.visited == c.visited
                    && g.frustum_culled == c.frustum_culled
                    && g.backface_culled == c.backface_culled
                    && g.selected == c.selected
                    && g.descended == c.descended
                    && g.children_enqueued == c.children_enqueued
                    && g.dead_end == 0
                    && g.hiz_culled == c.hiz_culled
            })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_gpu_driven_view_hiz_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;
    let t_start = Instant::now();

    let mut app = ForeplayEditorApp::new("Tessera GPU-driven Hi-Z editor view capture");
    app.set_workspace(EditorWorkspace::Workspace3D);
    app.selected_node = None;
    // Same camera direction as the G3u view, pulled back/widened so the 20 m-closer occluder
    // sphere (same 1M geometry/instance) fills the view behind the back sphere.
    app.camera_3d = Camera3D {
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        distance: 36.0,
        target: Vec3::ZERO,
        fov_y: 35.0_f32.to_radians(),
    };
    app.view_mode_3d = ViewMode3D::TesseraVisBufGpuDriven;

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

    let loop_scope = editor_wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);

    // ---- UI frame 0: empty scene, primed so the injected draw items survive later syncs.
    let mut last_ui_png = ui.frame(&ctx, &mut app, &editor_wgpu_device, &editor_wgpu_queue, 0)?;
    let (_prime_items, prime_builds) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            (
                state.frame_input.draw_items.len(),
                state.tessera_gpu_driven_view_builds,
            )
        });
    if prime_builds != 0 {
        return Err(format!("expected an empty prime frame, saw {prime_builds} builds").into());
    }

    // ---- inject two instances of the same 1M-triangle displaced sphere: a back sphere at the
    // origin and an identical front sphere 20 m closer to the camera (the occluder).
    let back = tessera_gpu_driven_1m_scene_draw_item();
    let mut front = back.clone();
    front.model_matrix = Mat4::from_translation(Vec3::new(0.0, 0.0, 20.0));
    front.albedo_color = [1.0, 0.55, 0.25, 1.0];
    let injected_triangles = back.indices.len() / 3;
    let injected_vertices = back.vertices.len();
    if injected_triangles != 1_006_560 {
        return Err(format!(
            "1M scene has {injected_triangles} triangles, expected 1,006,560"
        )
        .into());
    }
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.frame_input.draw_items = vec![back, front];
    });
    let draw_items_after_inject =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state.frame_input.draw_items.len()
        });
    if draw_items_after_inject != 2 {
        return Err("duplicated 1M draw-item injection did not stick".into());
    }

    // ---- UI loop: frames 1-2 plain (Hi-Z off); enable Hi-Z after frame 2 (captures frame 2's
    // depth into the resident view); frames 3.. run the Hi-Z cull through the real view.
    let mut ui_frame_ms: Vec<f64> = Vec::new();
    let mut draw_items_preserved = true;
    let mut enabled_at_ui_frame = None;
    for step in 1..args.frames {
        let started = Instant::now();
        last_ui_png = ui.frame(
            &ctx,
            &mut app,
            &editor_wgpu_device,
            &editor_wgpu_queue,
            step,
        )?;
        ui_frame_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let (items, builds, rendered) =
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                (
                    state.frame_input.draw_items.len(),
                    state.tessera_gpu_driven_view_builds,
                    state
                        .tessera_gpu_driven_view
                        .as_ref()
                        .map_or(0, |view| view.frames_rendered),
                )
            });
        if items != 2 {
            draw_items_preserved = false;
        }
        if step == 1 {
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                if let Some(view) = state.tessera_gpu_driven_view.as_mut() {
                    view.set_validation_scope(true);
                }
            });
            if builds != 1 || rendered != 1 {
                return Err(format!(
                    "first draw UI frame expected 1 view build / 1 rendered frame, saw {builds} / {rendered}"
                )
                .into());
            }
        }
        if step == 2 {
            let device_ref = app
                .render_device
                .as_ref()
                .ok_or("editor has no wgpu device at Hi-Z enable")?;
            let enable_result: Result<(), String> = with_viewport_resident_state(
                &ctx,
                Some(device_ref),
                |state| match state.tessera_gpu_driven_view.as_mut() {
                    Some(view) => view.enable_hiz_occlusion(device_ref),
                    None => Err("no GPU-driven view at the Hi-Z enable point".into()),
                },
            );
            enable_result?;
            enabled_at_ui_frame = Some(step);
        }
    }
    let loop_validation_error = pollster::block_on(loop_scope.pop());
    if !draw_items_preserved {
        return Err(
            "the injected 1M draw items were replaced by a scene sync during the UI loop".into(),
        );
    }

    let (
        taken_view,
        builds,
        view_error,
        last_camera,
        lights,
        draw_items,
        last_view_tex_size,
    ) = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        (
            state.tessera_gpu_driven_view.take(),
            state.tessera_gpu_driven_view_builds,
            state.tessera_gpu_driven_view_error.clone(),
            state.tessera_gpu_driven_last_camera.clone(),
            state.frame_input.lights.clone(),
            state.frame_input.draw_items.len(),
            state.tessera_gpu_driven_view_tex.as_ref().map(|t| t.size()),
        )
    });
    let mut view = taken_view
        .ok_or("the editor viewport did not build a GPU-driven Tessera VisBuf view")?;
    if let Some(error) = &view_error {
        return Err(format!("Tessera GPU-driven view error: {error}").into());
    }
    if let Some(error) = &loop_validation_error {
        return Err(format!(
            "wgpu Validation error during the headless editor UI frame loop: {error}"
        )
        .into());
    }
    if let Some(error) = &view.validation_creation_error {
        return Err(format!("wgpu Validation error during view creation: {error}").into());
    }
    if let Some(error) = &view.validation_render_error {
        return Err(format!("wgpu Validation error during view render: {error}").into());
    }
    if !view.validation_creation_checked || view.validation_render_scopes == 0 {
        return Err("wgpu Validation error-scope instrumentation did not run".into());
    }
    if draw_items != 2 {
        return Err("the viewport draw-item list no longer holds both 1M instances".into());
    }
    if builds != 1 {
        return Err(format!("expected 1 persistent view build, saw {builds}").into());
    }
    let expected_rendered = u64::from(args.frames - 1);
    if view.frames_rendered != expected_rendered {
        return Err(format!(
            "expected {expected_rendered} GPU-driven UI frames, the view rendered {}",
            view.frames_rendered
        )
        .into());
    }
    let cam = last_camera.ok_or("GPU-driven view state has no camera")?;
    let width = view.width;
    let height = view.height;
    let pixel_count = (width as usize) * (height as usize);
    let device = app
        .render_device
        .as_ref()
        .ok_or("editor has no wgpu device")?;
    let (Some(wgpu_device), Some(_queue)) = (device.device(), device.queue()) else {
        return Err("no live wgpu device/queue".into());
    };

    // ---- UI-phase Hi-Z counters (the resident view enabled Hi-Z after UI frame 2).
    let ui_hiz_stats = view.hiz_stats();
    let ui_hiz_frames_expected = expected_rendered.saturating_sub(2);
    if !ui_hiz_stats.enabled
        || !ui_hiz_stats.depth_valid
        || ui_hiz_stats.depth_captures != 1
        || ui_hiz_stats.hiz_cull_frames != ui_hiz_frames_expected
        || ui_hiz_stats.plain_cull_frames != 0
    {
        return Err(format!(
            "UI Hi-Z phase counters unexpected: enabled={} valid={} captures={} hiz_frames={} (expected {ui_hiz_frames_expected}) plain={}",
            ui_hiz_stats.enabled,
            ui_hiz_stats.depth_valid,
            ui_hiz_stats.depth_captures,
            ui_hiz_stats.hiz_cull_frames,
            ui_hiz_stats.plain_cull_frames
        )
        .into());
    }

    // ================= controlled A/B at one fixed camera and time =====================
    // Disable Hi-Z (plain baseline), read back; enable Hi-Z (captures this baseline frame's
    // depth as the previous-frame depth), render one Hi-Z frame, read back.
    let time_sec = 0.0f32;
    view.disable_hiz_occlusion();
    if view.hiz_enabled() {
        return Err("disable_hiz_occlusion did not clear the Hi-Z state".into());
    }
    view.render_frame(device, &cam, time_sec, &lights)?;
    let baseline_cull = view.verification_cull_readback(device)?;
    let baseline_produced = view.verification_work_items(device)?;
    let baseline_frame = view.verification_snapshot(device)?;
    let baseline_rgba = view.last_frame_rgba.clone();

    view.enable_hiz_occlusion(device)?;
    let after_enable = view.hiz_stats();
    if !after_enable.depth_valid || after_enable.depth_captures != 1 {
        return Err(format!(
            "enable_hiz_occlusion did not capture the previous baseline frame depth: {after_enable:?}"
        )
        .into());
    }
    // The depth's source view-projection must be exactly the current camera view-projection.
    if view.hiz_source_view_proj() != Some(cam.view_projection_matrix()) {
        return Err("Hi-Z depth source view_proj does not match the current camera".into());
    }

    view.render_frame(device, &cam, time_sec, &lights)?;
    let hiz_stats = view.hiz_stats();
    let hiz_cull = view.verification_cull_readback(device)?;
    let hiz_produced = view.verification_work_items(device)?;
    let hiz_frame = view.verification_snapshot(device)?;
    let hiz_rgba = view.last_frame_rgba.clone();
    if hiz_stats.hiz_cull_frames != 1
        || hiz_stats.plain_cull_frames != 0
        || hiz_stats.depth_captures != 1
        || hiz_stats.pyramid_builds != 1
    {
        return Err(format!(
            "first Hi-Z frame counters unexpected (expected 1 Hi-Z cull, 0 plain, 1 capture, 1 pyramid build): {hiz_stats:?}"
        )
        .into());
    }

    // ---- selection comparison ----
    let baseline_keys = baseline_cull.sorted_selection_keys();
    let hiz_keys = hiz_cull.sorted_selection_keys();
    let subset = hiz_keys
        .iter()
        .all(|key| baseline_keys.binary_search(key).is_ok());
    let selected_reduction = 1.0
        - f64::from(hiz_cull.selected_count) / f64::from(baseline_cull.selected_count.max(1));
    let triangle_reduction = 1.0
        - hiz_cull.selected_triangles() as f64
            / baseline_cull.selected_triangles().max(1) as f64;
    let visited_reduction = 1.0
        - hiz_cull.nodes_visited() as f64 / baseline_cull.nodes_visited().max(1) as f64;

    // ---- end-to-end no-false-cull: identify pixels through produced work items ----
    let baseline_identity =
        resolved_pixel_identities(&baseline_frame, &baseline_produced.work_items);
    let hiz_identity = resolved_pixel_identities(&hiz_frame, &hiz_produced.work_items);
    let mut depth_mismatches = 0usize;
    let mut rgba_mismatches = 0usize;
    let mut identity_mismatches = 0usize;
    for px in 0..pixel_count {
        if baseline_frame.depth_bits[px] != hiz_frame.depth_bits[px] {
            depth_mismatches += 1;
        }
        if baseline_frame.rgba8[px] != hiz_frame.rgba8[px] {
            rgba_mismatches += 1;
        }
        if baseline_identity[px] != hiz_identity[px] {
            identity_mismatches += 1;
        }
    }
    let composite_matches_output = hiz_rgba == hiz_frame.to_rgba8_bytes();
    let baseline_composite_matches_output = baseline_rgba == baseline_frame.to_rgba8_bytes();
    let baseline_snapshot_pixels = baseline_frame.covered_pixel_count();
    let hiz_snapshot_pixels = hiz_frame.covered_pixel_count();

    // ---- CPU mirror of the exact GPU Hi-Z traversal (read-back GPU pyramid mips) ----
    let params = NaniteCullParams {
        view_proj: cam.view_projection_matrix(),
        projection: cam.projection_matrix(),
        camera_pos: cam.position,
        near_plane: cam.near.max(1e-4),
        viewport_width: width,
        viewport_height: height,
        pixel_error_threshold: view.pixel_error_threshold,
        cull_flags: DEFAULT_CULL_FLAGS,
    };
    let cpu_hiz_pyramid = view.verification_hiz_cpu_pyramid(device)?;
    let source_view_proj = view
        .hiz_source_view_proj()
        .ok_or("Hi-Z depth source view_proj disappeared")?;
    let cpu_hiz_cut = hierarchical_cull_clusters_top_down_hiz(
        &view.scene.mesh,
        &view.scene.culler_instances,
        &params,
        &cpu_hiz_pyramid,
        &source_view_proj,
        hiz_stats.depth_bias,
    )?;
    let mut cpu_hiz_keys: Vec<(u32, u32)> = cpu_hiz_cut
        .selected
        .iter()
        .map(|draw| (draw.instance_index, draw.cluster_index))
        .collect();
    cpu_hiz_keys.sort_unstable();
    let cpu_hiz_match = cpu_hiz_keys == hiz_keys
        && cpu_hiz_cut.nodes_visited == hiz_cull.nodes_visited()
        && level_stats_match(&hiz_cull, &cpu_hiz_cut)
        && cpu_hiz_cut.selected_triangles == hiz_cull.selected_triangles();
    let cpu_plain_cut = hierarchical_cull_clusters_top_down(
        &view.scene.mesh,
        &view.scene.culler_instances,
        &params,
    )?;
    let mut cpu_plain_keys: Vec<(u32, u32)> = cpu_plain_cut
        .selected
        .iter()
        .map(|draw| (draw.instance_index, draw.cluster_index))
        .collect();
    cpu_plain_keys.sort_unstable();
    let cpu_plain_match = cpu_plain_keys == baseline_keys
        && cpu_plain_cut.nodes_visited == baseline_cull.nodes_visited()
        && level_stats_match(&baseline_cull, &cpu_plain_cut);

    // ---- independent vertex-level no-false-cull scan against the previous-frame depth ----
    let independent_scan = independent_occlusion_scan(
        &view.scene,
        &cam.view_projection_matrix(),
        width,
        height,
        &baseline_frame.depth_bits,
        &baseline_cull,
        &hiz_cull,
    );

    // ================= steady-state windows (draw-only, no readbacks) =====================
    // Hi-Z window: depth is valid for this camera, so no capture/readback runs; each frame is
    // encode_cull_with_hiz (build skipped: pyramid is clean) + produces/raster/shade/composite.
    for _ in 0..args.warmup {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
    }
    let captures_before_window = view.hiz_stats().depth_captures;
    let hiz_frames_before_window = view.hiz_stats().hiz_cull_frames;
    let hiz_hal_before = snapshot_hal(wgpu_device);
    let mut hiz_submit_ms: Vec<f64> = Vec::with_capacity(args.steady as usize);
    for _ in 0..args.steady {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
        hiz_submit_ms.push(view.last_submit_ms);
    }
    let hiz_hal_delta = snapshot_hal(wgpu_device).delta(hiz_hal_before);
    let hiz_window_stats = view.hiz_stats();
    let hiz_window_captures = hiz_window_stats.depth_captures - captures_before_window;
    let hiz_window_frames = hiz_window_stats.hiz_cull_frames - hiz_frames_before_window;
    hiz_submit_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Plain control window for host timing / HAL comparison.
    view.disable_hiz_occlusion();
    for _ in 0..args.warmup {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
    }
    let plain_hal_before = snapshot_hal(wgpu_device);
    let mut plain_submit_ms: Vec<f64> = Vec::with_capacity(args.steady as usize);
    for _ in 0..args.steady {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
        plain_submit_ms.push(view.last_submit_ms);
    }
    let plain_hal_delta = snapshot_hal(wgpu_device).delta(plain_hal_before);
    plain_submit_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let all_checks_pass = subset
        && hiz_cull.selected_count < baseline_cull.selected_count
        && hiz_cull.hiz_culled > 0
        && hiz_cull.overflow == 0
        && hiz_produced.overflow == 0
        && hiz_produced.selected_count == hiz_cull.selected_count
        && hiz_produced.produced_count == hiz_cull.selected_count
        && hiz_produced.raster_dispatch[0] == hiz_cull.selected_count
        && depth_mismatches == 0
        && rgba_mismatches == 0
        && identity_mismatches == 0
        && composite_matches_output
        && baseline_composite_matches_output
        && baseline_snapshot_pixels == hiz_snapshot_pixels
        && cpu_hiz_match
        && cpu_plain_match
        && independent_scan.omitted_vertices > 0
        && independent_scan.omitted_vertices_in_front_of_depth == 0
        && hiz_window_captures == 0
        && hiz_window_frames == u64::from(args.steady);

    // ---- save captures ----
    let file_editor_ui = args.out.join("editor_ui_hiz.png");
    RgbaImage::from_raw(args.width, args.height, last_ui_png.clone())
        .ok_or("unexpected editor UI screenshot byte count")?
        .save(&file_editor_ui)?;
    let file_baseline = args.out.join("baseline_no_hiz.png");
    RgbaImage::from_raw(width, height, baseline_frame.to_rgba8_bytes())
        .ok_or("unexpected baseline view byte count")?
        .save(&file_baseline)?;
    let file_hiz = args.out.join("hiz_view.png");
    RgbaImage::from_raw(width, height, hiz_frame.to_rgba8_bytes())
        .ok_or("unexpected Hi-Z view byte count")?
        .save(&file_hiz)?;

    let mut depth_png_bytes = vec![0u8; pixel_count * 4];
    for (i, &bits) in hiz_frame.depth_bits.iter().enumerate() {
        let v = if bits == 0 {
            0u8
        } else {
            let ndc = 1.0 - f32::from_bits(bits);
            (30.0 + 225.0 * (1.0 - ndc.clamp(0.0, 1.0))).round() as u8
        };
        depth_png_bytes[i * 4] = v;
        depth_png_bytes[i * 4 + 1] = v;
        depth_png_bytes[i * 4 + 2] = v;
        depth_png_bytes[i * 4 + 3] = 255;
    }
    let file_depth = args.out.join("hiz_depth.png");
    RgbaImage::from_raw(width, height, depth_png_bytes)
        .ok_or("unexpected depth visualisation byte count")?
        .save(&file_depth)?;

    // Pixel diff: black = identical, red = different depth/rgba/identity (expected: all black).
    let mut diff_bytes = vec![0u8; pixel_count * 4];
    for px in 0..pixel_count {
        let same = baseline_frame.depth_bits[px] == hiz_frame.depth_bits[px]
            && baseline_frame.rgba8[px] == hiz_frame.rgba8[px]
            && baseline_identity[px] == hiz_identity[px];
        if !same {
            diff_bytes[px * 4] = 255;
            diff_bytes[px * 4 + 3] = 255;
        } else {
            diff_bytes[px * 4 + 1] = 24;
            diff_bytes[px * 4 + 2] = 24;
            diff_bytes[px * 4 + 3] = 255;
        }
    }
    let file_diff = args.out.join("pixel_diff.png");
    RgbaImage::from_raw(width, height, diff_bytes)
        .ok_or("unexpected pixel diff byte count")?
        .save(&file_diff)?;

    let ui_ms_sorted = {
        let mut v = ui_frame_ms.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v
    };

    // ---- receipt ----
    let dispatch = view.dispatch_counts();
    let vram = *view.vram_stats();
    let receipt = json!({
        "schema": "foreplay.tessera_gpu_driven_view_hiz.v1",
        "date": "2026-12-22",
        "board_item": "Wave L G3x",
        "mode": "ENGINE R&D / Track X / Wave L G3x (conservative Hi-Z bound into the GPU-driven editor view)",
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "all_checks_pass": all_checks_pass,
        "t01_closed": false,
        "adapter": adapter_json,
        "hiz": {
            "enabled_by": "TesseraGpuDrivenViewState::enable_hiz_occlusion (after UI frame 2; captures that frame's depth)",
            "enable_env": "FOREPLAY_TESSERA_GPU_DRIVEN_HIZ=1 (opt-in; default off -> plain cull unchanged)",
            "depth_source": "previous frame compressed-VisBuf depth output: HardwareCompressedVisBufRenderer::read_back_frame -> CompressedVisBufFrameOutput::depth_bits (reverse-Z f32 bits)",
            "depth_conversion": "reverse-Z -> standard 1-z (1.0=far, sky never occludes); R32Float upload texture -> full-screen @builtin(frag_depth) pass -> Depth32Float source texture (write_texture to Depth32Float is forbidden by wgpu)",
            "pyramid": {
                "width": hiz_stats.pyramid_width,
                "height": hiz_stats.pyramid_height,
                "mips": hiz_stats.pyramid_mips,
                "format": "R32Float max-depth mips (NaniteHiZPyramid)",
                "depth_texture": [width, height],
            },
            "depth_bias": hiz_stats.depth_bias,
            "reuse_guard": "bitwise view_proj equality with the view_proj that produced the captured depth; a view change runs one plain frame then re-captures (view_invalidations counts it). No temporal reprojection is claimed.",
            "view_invalidations": hiz_stats.view_invalidations,
            "depth_captures": hiz_stats.depth_captures,
            "pyramid_builds": hiz_stats.pyramid_builds,
            "last_capture_ms": hiz_stats.last_capture_ms,
            "ui_phase": {
                "enabled_at_ui_frame": enabled_at_ui_frame,
                "hiz_cull_frames": ui_hiz_stats.hiz_cull_frames,
                "plain_cull_frames": ui_hiz_stats.plain_cull_frames,
                "depth_captures": ui_hiz_stats.depth_captures,
            },
        },
        "scene": {
            "node": "none (two 1M HardwareDrawItem3D instances injected into Viewport3dResidentState.frame_input.draw_items after the empty prime frame, same capture bridge as G3u)",
            "mesh_source": "tessera_gpu_driven_1m_scene_draw_item(): displaced sphere 700x720 r5.0, 1,006,560 tris / 505,421 verts",
            "instances": 2,
            "instance_layout": "instance 0: back sphere at origin; instance 1: identical front sphere translated (0,0,20) -- 20 m closer to the camera eye (0,0,36) (occluder)",
            "injected_triangles": injected_triangles,
            "injected_vertices": injected_vertices,
            "draw_items_preserved_through_ui_loop": draw_items_preserved,
            "viewport_draw_items": draw_items,
            "scene_digest": view.scene_digest,
            "view_builds": builds,
            "ui_frames": args.frames,
            "ui_frames_with_hiz": ui_hiz_stats.hiz_cull_frames,
            "frames_rendered": view.frames_rendered,
            "width": width,
            "height": height,
            "ui_width": args.width,
            "ui_height": args.height,
            "ui_last_viewport_texture_size": last_view_tex_size,
            "camera": {
                "eye": cam.position.to_array(),
                "fov_y_radians": cam.fov_y_radians,
                "aspect_ratio": cam.aspect_ratio,
                "near": cam.near,
                "far": cam.far,
                "time_sec": time_sec,
                "view_proj_cols": cam.view_projection_matrix().to_cols_array(),
            },
            "counts": {
                "draw_items": view.counts.draw_items,
                "instances": view.counts.instances,
                "source_vertices": view.counts.source_vertices,
                "source_triangles": view.counts.source_triangles,
                "dag_clusters": view.counts.dag_clusters,
                "dag_lod_count": view.counts.dag_lod_count,
                "dag_clusters_per_lod": view.counts.dag_clusters_per_lod,
                "dag_triangles_per_lod": view.counts.dag_triangles_per_lod,
                "dag_total_cluster_triangles": view.counts.dag_total_cluster_triangles,
                "dag_edges": view.counts.dag_edges,
                "dag_roots": view.counts.dag_roots,
                "dag_leaves": view.counts.dag_leaves,
                "identity_pool_headers": view.scene.identity_pool.headers.len(),
                "compressed_geometry_bytes": vram.compressed_geometry_bytes,
                "equivalent_uncompressed_bytes": vram.equivalent_uncompressed_bytes,
                "compression_ratio": vram.compression_ratio,
                "uncompressed_vertex_buffer_bytes": vram.uncompressed_vertex_buffer_bytes,
            },
        },
        "chosen_view_path": {
            "app": "foreplay-editor",
            "ui": "app.render_ui -> tabs::viewport_3d::show -> sync_scene_into_reusable_input -> draw_tessera_gpu_driven_viewport -> render_tessera_gpu_driven_frame",
            "view_mode": "ViewMode3D::TesseraVisBufGpuDriven",
            "render_fn": "TesseraGpuDrivenViewState::render_frame -> submit_draw -> NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz (Hi-Z frames) + HardwareCompressedVisBufRenderer::encode_gpu_driven_frame + composite_into_view in ONE command encoder/submit",
            "draw_path_cpu_selection_uploads": 0,
        },
        "selection": {
            "baseline_no_hiz": {
                "selected_clusters": baseline_cull.selected_count,
                "selected_triangles": baseline_cull.selected_triangles(),
                "selected_by_lod": baseline_cull.selected_by_lod(),
                "nodes_visited": baseline_cull.nodes_visited(),
                "dispatched_workgroups": baseline_cull.dispatched_workgroups,
                "total_dispatched_workgroups": baseline_cull.total_dispatched_workgroups(),
                "raster_dispatch": baseline_produced.raster_dispatch,
                "covered_pixels": baseline_snapshot_pixels,
            },
            "hiz": {
                "selected_clusters": hiz_cull.selected_count,
                "selected_triangles": hiz_cull.selected_triangles(),
                "selected_by_lod": hiz_cull.selected_by_lod(),
                "nodes_visited": hiz_cull.nodes_visited(),
                "dispatched_workgroups": hiz_cull.dispatched_workgroups,
                "total_dispatched_workgroups": hiz_cull.total_dispatched_workgroups(),
                "raster_dispatch": hiz_produced.raster_dispatch,
                "covered_pixels": hiz_snapshot_pixels,
                "hiz_tested": hiz_cull.hiz_tested,
                "hiz_culled": hiz_cull.hiz_culled,
                "hiz_culled_by_lod_total": hiz_cull.hiz_culled_by_lod_total(),
                "hiz_culled_by_lod": hiz_cull.level_stats.iter().map(|s| s.hiz_culled).collect::<Vec<_>>(),
                "hiz_skipped": hiz_cull.hiz_skipped,
                "frontier_len": hiz_cull.frontier_len,
            },
            "selected_reduction_fraction": selected_reduction,
            "triangle_reduction_fraction": triangle_reduction,
            "visited_reduction_fraction": visited_reduction,
            "hiz_selection_is_subset_of_baseline": subset,
            "subset_dropped_clusters": baseline_cull.selected_count - hiz_cull.selected_count,
            "produced_work_items": {
                "baseline": baseline_produced.produced_count,
                "hiz": hiz_produced.produced_count,
                "hiz_selected": hiz_produced.selected_count,
                "hiz_overflow": hiz_produced.overflow,
                "hiz_raster_dispatch": hiz_produced.raster_dispatch,
            },
            "cull_overflow": [baseline_cull.overflow, hiz_cull.overflow],
        },
        "correctness": {
            "depth_mismatch_pixels": depth_mismatches,
            "rgba8_mismatch_pixels": rgba_mismatches,
            "resolved_identity_mismatch_pixels": identity_mismatches,
            "covered_pixels_equal": baseline_snapshot_pixels == hiz_snapshot_pixels,
            "baseline_rgba_hash": format!("{:#018x}", fnv1a64_words(&baseline_frame.rgba8)),
            "hiz_rgba_hash": format!("{:#018x}", fnv1a64_words(&hiz_frame.rgba8)),
            "baseline_depth_hash": format!("{:#018x}", fnv1a64_words(&baseline_frame.depth_bits)),
            "hiz_depth_hash": format!("{:#018x}", fnv1a64_words(&hiz_frame.depth_bits)),
            "baseline_identity_hash": format!("{:#018x}", fnv1a64_u64s(&baseline_identity)),
            "hiz_identity_hash": format!("{:#018x}", fnv1a64_u64s(&hiz_identity)),
            "composite_texture_equals_output_frame": composite_matches_output,
            "baseline_composite_texture_equals_output_frame": baseline_composite_matches_output,
            "identity_note": "resolved through depth-resolved work_item_indices -> produced work item -> (instance, cluster); raw payload meshlet bits encode the compacted work-item slot and are not a stable identity across selections",
        },
        "cpu_oracle": {
            "builder": "hierarchical_cull_clusters_top_down_hiz(mesh, instances, params, CpuHiZPyramid read back from the live GPU pyramid, source view_proj, depth_bias)",
            "hiz_selection_and_level_stats_match_gpu": cpu_hiz_match,
            "plain_selection_and_level_stats_match_gpu": cpu_plain_match,
            "pyramid_mips_read_back": cpu_hiz_pyramid.mip_count(),
            "hiz_oracle_nodes_visited": cpu_hiz_cut.nodes_visited,
            "hiz_oracle_selected": cpu_hiz_cut.selected_clusters,
            "hiz_oracle_selected_triangles": cpu_hiz_cut.selected_triangles,
            "hiz_oracle_hiz_culled": cpu_hiz_cut.level_stats.iter().map(|s| s.hiz_culled).sum::<u32>(),
            "source_view_proj_equals_current": true,
        },
        "independent_no_false_cull": {
            "method": "for every plain-cut cluster omitted by Hi-Z, project all its triangle vertices with the same view_proj (instance model matrix applied) and require ndc.z > standard depth (1 - reverse-Z depth_bits) at the vertex pixel; independent of the Hi-Z mip predicate",
            "omitted_clusters": independent_scan.omitted_clusters,
            "omitted_vertices_checked": independent_scan.omitted_vertices,
            "omitted_vertices_in_front_of_depth": independent_scan.omitted_vertices_in_front_of_depth,
            "false_culls": independent_scan.omitted_vertices_in_front_of_depth,
            "kept_clusters_checked": independent_scan.kept_clusters_checked,
            "kept_clusters_all_vertices_behind_depth_conservative_slack": independent_scan.kept_clusters_all_vertices_behind_depth,
            "scan_note": "vertex-level check against the captured depth; the GPU Hi-Z predicate itself is AABB/mip-conservative and may keep provably occluded fine clusters",
        },
        "stepping": {
            "hi_z_tested": hiz_cull.hiz_tested,
            "nodes_visited": hiz_cull.nodes_visited(),
            "hiz_test_runs_after_earlier_gates": true,
            "hiz_skipped": hiz_cull.hiz_skipped,
        },
        "dispatch": {
            "cull_dispatches_per_frame": view.cull_dispatch_count(),
            "cull_workgroups_static_capacity": view.cull_total_workgroups(),
            "produce_workgroups": view.produce_workgroups(),
            "work_item_capacity": view.work_item_capacity(),
            "total_compute_dispatches_per_frame": view.total_compute_dispatches(),
            "culler_buffer_count": view.culler_buffer_count(),
            "culler_buffer_bytes": view.culler_buffer_bytes(),
            "visbuf": {
                "clear_workgroups": dispatch.clear_workgroups,
                "raster_workgroups_capacity_grid": dispatch.raster_workgroups,
                "raster_indirect": dispatch.raster_indirect,
                "finalize_workgroups": dispatch.finalize_workgroups,
                "hw_fallback_indirect": dispatch.hw_fallback_indirect,
                "shade_workgroups": dispatch.shade_workgroups,
                "composite_vertices": dispatch.composite_vertices,
                "composite_instances": dispatch.composite_instances,
            },
            "extra_hi_z_work": "on a capture frame only: one full-screen depth-write render pass (3 vertices) + cs_hiz_from_depth (w/8 x h_pow2/8) + 9 downsample mips. Steady Hi-Z frames rebuild nothing (pyramid dirty flag false) and add only the encode_cull_with_hiz call (G3t API creates one temporary bind group per call).",
        },
        "steady_state": {
            "warmup_frames": args.warmup,
            "measured_frames": args.steady,
            "mode": "render_frame_gpu_only: GPU-driven draw path only, no presentation copy",
            "hiz_window": {
                "frames": hiz_window_frames,
                "depth_captures": hiz_window_captures,
                "readbacks_in_window": hiz_window_captures,
                "hal_delta": hiz_hal_delta.to_json(),
                "resource_delta_sum": hiz_hal_delta.resource_delta_sum(),
                "zero_resource_allocations": hiz_hal_delta.resource_delta_sum() == 0,
                "host_encode_submit": {
                    "samples": hiz_submit_ms.len(),
                    "min_ms": hiz_submit_ms.first().copied().unwrap_or(0.0),
                    "median_ms": percentile(&hiz_submit_ms, 0.5),
                    "p95_ms": percentile(&hiz_submit_ms, 0.95),
                    "max_ms": hiz_submit_ms.last().copied().unwrap_or(0.0),
                },
                "what": "host wall around encode+submit of a Hi-Z GPU-driven frame (cull with Hi-Z + produce + clear + indirect raster + finalize + indirect HW fallback + shade + composite); NOT GPU frame time; excludes the one-time depth capture",
            },
            "plain_control_window": {
                "hal_delta": plain_hal_delta.to_json(),
                "resource_delta_sum": plain_hal_delta.resource_delta_sum(),
                "zero_resource_allocations": plain_hal_delta.resource_delta_sum() == 0,
                "host_encode_submit": {
                    "samples": plain_submit_ms.len(),
                    "min_ms": plain_submit_ms.first().copied().unwrap_or(0.0),
                    "median_ms": percentile(&plain_submit_ms, 0.5),
                    "p95_ms": percentile(&plain_submit_ms, 0.95),
                    "max_ms": plain_submit_ms.last().copied().unwrap_or(0.0),
                },
            },
        },
        "timing": {
            "depth_capture_wall_ms": hiz_stats.last_capture_ms,
            "depth_capture_includes": "HardwareCompressedVisBufRenderer::read_back_frame (6 staging buffers incl. depth/rgba8/payload/work-item index/routing/HW counters) + reverse-Z conversion + R32Float upload + frag-depth pass submit; one capture per view (enable / camera change)",
            "ui_frames_ms": ui_frame_ms,
            "ui_frames_median_ms": percentile(&ui_ms_sorted, 0.5),
            "capture_start_to_steady_done_ms": t_start.elapsed().as_secs_f64() * 1000.0,
            "note": "host wall; first UI frame with the 1M scene includes the one-time DAG + identity pool build; NOT GPU frame time",
        },
        "validation": {
            "creation_scope_popped": view.validation_creation_checked,
            "creation_error": view.validation_creation_error,
            "per_frame_scopes": view.validation_render_scopes,
            "per_frame_error": view.validation_render_error,
            "whole_loop_error": loop_validation_error.map(|e| e.to_string()),
            "pixel_error_threshold": TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD,
        },
        "limits": [
            "First integration: depth source is the previous frame's VisBuf depth output, captured by a CPU readback (HardwareCompressedVisBufRenderer::read_back_frame, 6 staging buffers) and re-uploaded; it runs only when no valid depth exists for the current view_proj (enable + after a camera change), not every frame.",
            "Depth reuse requires bitwise-equal view_proj: a camera change runs one plain frame and recaptures; temporal reprojection / disocclusion handling under a moving camera is NOT claimed or implemented.",
            "Scene changes that rebuild TesseraGpuDrivenViewState reset Hi-Z (first frame plain, then capture); a caller changing instances without a rebuild must call invalidate_hiz_depth().",
            "Hi-Z uses the existing G3t NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz API unchanged: it creates one temporary bind group per Hi-Z cull call (no bound-HiZ hierarchy API yet) and builds the pyramid bind group when the depth capture is rebuilt. Steady-state HAL delta reflects this.",
            "Reversed-Z -> standard depth is 1 - z with clamping; NaN becomes 1.0 (far, never occludes). Default G3t depth bias 5e-4 in standard near-to-far NDC; the editor viewport camera near 0.1 / far 1000 makes the bias relatively large, so this capture keeps the occluder 20 m in front of the back sphere (measured reduction reported below).",
            "Headless egui_wgpu UI capture (no on-screen desktop window); presentation still uses the editor CPU presentation copy (bridge texture -> ColorImage -> egui TextureHandle), not zero-copy present.",
            "One shared DAG geometry per view (two instances of the same 1M mesh); 1M draw items are injected after the prime UI frame (no persistent scene-node source); release host wall only, not GPU frame time; one hardware adapter (Apple M5 / Metal).",
            "The 'kept but all vertices behind previous depth' count is a conservative-slack observation from the independent vertex scan, not a claim that the Hi-Z predicate is tight."
        ],
    });

    let receipt_path = args.out.join("receipt.json");
    let receipt_text = serde_json::to_string_pretty(&receipt)?;
    fs::write(&receipt_path, &receipt_text)?;
    let receipt_sha = sha256_file(&receipt_path)?;
    fs::write(
        args.out.join("receipt.sha256"),
        format!("{receipt_sha}  receipt.json\n"),
    )?;

    println!(
        "adapter: {} ({:?}/{:?})",
        adapter_info.name, adapter_info.backend, adapter_info.device_type
    );
    println!(
        "scene: {} tris x2 instances, DAG {} clusters / {} LOD {:?}; view {}x{}; {} UI frames ({} Hi-Z)",
        injected_triangles,
        view.counts.dag_clusters,
        view.counts.dag_lod_count,
        view.counts.dag_clusters_per_lod,
        width,
        height,
        args.frames,
        ui_hiz_stats.hiz_cull_frames,
    );
    println!(
        "selection: baseline {} clusters / {} tris / visited {} / wg {} -> Hi-Z {} / {} / visited {} / wg {} (hiz tested {} culled {} skipped {}), reduction {:.2}% clusters / {:.2}% tris",
        baseline_cull.selected_count,
        baseline_cull.selected_triangles(),
        baseline_cull.nodes_visited(),
        baseline_cull.total_dispatched_workgroups(),
        hiz_cull.selected_count,
        hiz_cull.selected_triangles(),
        hiz_cull.nodes_visited(),
        hiz_cull.total_dispatched_workgroups(),
        hiz_cull.hiz_tested,
        hiz_cull.hiz_culled,
        hiz_cull.hiz_skipped,
        selected_reduction * 100.0,
        triangle_reduction * 100.0,
    );
    println!(
        "correctness: subset {} depth diff {} rgba diff {} identity diff {} covered {}; cpu_hiz {} cpu_plain {}; independent scan omitted_clusters {} vertices {} in_front {}; conservative slack {}",
        subset,
        depth_mismatches,
        rgba_mismatches,
        identity_mismatches,
        hiz_snapshot_pixels,
        cpu_hiz_match,
        cpu_plain_match,
        independent_scan.omitted_clusters,
        independent_scan.omitted_vertices,
        independent_scan.omitted_vertices_in_front_of_depth,
        independent_scan.kept_clusters_all_vertices_behind_depth,
    );
    println!(
        "steady Hi-Z ({} frames, captures {}): HAL delta sum {}; host encode+submit median {:.3} ms p95 {:.3} ms; plain control median {:.3} ms p95 {:.3} ms (HAL sum {})",
        args.steady,
        hiz_window_captures,
        hiz_hal_delta.resource_delta_sum(),
        percentile(&hiz_submit_ms, 0.5),
        percentile(&hiz_submit_ms, 0.95),
        percentile(&plain_submit_ms, 0.5),
        percentile(&plain_submit_ms, 0.95),
        plain_hal_delta.resource_delta_sum(),
    );
    println!("depth capture wall: {:.2} ms (one-time)", hiz_stats.last_capture_ms);
    println!("all_checks_pass: {all_checks_pass}");
    println!("receipt: {} (sha256 {receipt_sha})", receipt_path.display());
    println!("ui capture: {}", file_editor_ui.display());
    let _ = (file_baseline, file_hiz, file_depth, file_diff);
    Ok(())
}
