// SPDX-License-Identifier: GPL-3.0-only
//! Wave L G3w — persistent 1M-triangle scene node through the editor's GPU-driven hierarchical
//! VisBuf view.
//!
//! The Wave K G3u capture injected the `HardwareDrawItem3D` into
//! `Viewport3dResidentState::frame_input.draw_items` after UI frame 0 primed the scene signature;
//! any scene sync/tick dropped it. This capture instead:
//!
//! 1. inserts one normal `IrNode` (`class_name = "MeshInstance3D"`) into the active `IrScene`
//!    through `EditorCommand::InsertNode` BEFORE the first UI frame. The node stores only
//!    `polyamour_primitive = "tessera_displaced_sphere"` and three numeric parameters
//!    (`tessera_displaced_sphere_stacks = 700`, `..._slices = 720`, `..._radius = 5.0`) — no mesh
//!    arrays;
//! 2. runs the unmodified editor UI (`app.render_ui` → `tabs::viewport_3d::show` →
//!    `sync_scene_into_reusable_input` → `resolve_node_tri_mesh` →
//!    `draw_tessera_gpu_driven_viewport` → `render_tessera_gpu_driven_frame`); the viewport
//!    regenerates the 1,006,560-triangle displaced sphere from the node on every scene sync;
//! 3. advances a real scene tick (`verify_headless_ticks(1)` → `SceneTree::step_frame`) before
//!    each subsequent UI frame, forcing `sync_scene_into_reusable_input` to rebuild the draw-item
//!    list from the scene node each time;
//! 4. wipes the cached `frame_input.draw_items`, selects the node and ticks again, proving the
//!    next UI frame regenerates the item from the scene node (the exact operation that lost the
//!    old injected item).
//!
//! Then the same verification suffix as Wave K G3u: the 1M draw item flows through
//! `Viewport3dResidentState::render_tessera_gpu_driven_frame`:
//! 1. the frame hashes the 1M draw item,
//!    calls `TesseraGpuDrivenScene::from_draw_items` → `ClusterDagBuilder` (4 LOD levels,
//!    20,971 cluster DAG nodes) → identity-indexed compressed pool (every DAG cluster encoded
//!    once; the CPU work-item list from the bridge is dropped, never uploaded).
//! 2. Each UI frame is one submission: `NaniteClusterHierarchyCullerGpu::encode_cull` (one
//!    dispatch per LOD level) → GPU work-item produce (reads the culler's visible records +
//!    atomic state on the GPU) → clear → **indirect** SW raster → finalize → indirect HW
//!    fallback → shade → composite. Zero CPU-selected ids uploaded.
//! 3. After the UI loop and a separate steady-state window (draw-only, no readbacks), the
//!    example does **verification-only** readbacks: cull selection, GPU-produced work items,
//!    frame output, composite texture. The CPU-bridge oracle is built from the readback keys
//!    and must match the GPU-driven frame exactly (depth / rgba8 / resolved identity).
//!
//! Usage:
//!   cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_1m_scene_capture -- \
//!       --out docs/design/tessera-gpu-driven-mainview-1m-scene-v1

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::Vec3;
use eframe::egui_wgpu;
use eframe::wgpu;
use foreplay_editor::camera::Camera3D;
use foreplay_editor::tabs::viewport_3d::{ViewMode3D, with_viewport_resident_state};
use foreplay_editor::tessera_gpu_driven_view::{
    TESSERA_GPU_DRIVEN_1M_RADIUS, TESSERA_GPU_DRIVEN_1M_SLICES, TESSERA_GPU_DRIVEN_1M_STACKS,
    TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE, TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD,
    TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY, TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY,
    TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY, gpu_driven_shade_config,
    tessera_gpu_driven_1m_scene_node, tessera_gpu_driven_sphere_params_from_node,
};
use foreplay_editor::tessera_view::TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX;
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{EditorCommand, IrScene, NodeId};
use foreplay_render::nanite_cluster_gpu::GpuHierarchyCullReadback;
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, GpuCompressedClusterWorkItem, GpuDrivenWorkItemReadback,
    HardwareCompressedVisBufPipeline,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use image::RgbaImage;
use serde_json::json;
use sha2::{Digest, Sha256};

const USAGE: &str = "\
tessera_gpu_driven_view_1m_scene_capture — Wave L G3w persistent 1M scene-node editor GPU-driven VisBuf capture

USAGE:
    cargo run --release -p foreplay-editor --example tessera_gpu_driven_view_1m_scene_capture -- --out <dir>
        [--frames <n>] [--width <px>] [--height <px>] [--warmup <n>] [--steady <n>]
        [--skip-legacy-control]

  --frames              normal headless editor UI frames drawing the 1M scene node (frame 0
                        draws it directly from the scene insert; each later frame is preceded by
                        one scene tick). One extra forced-resync frame (wipe draw items, select
                        node, tick) is always run. Default 6.
";

struct Args {
    out: PathBuf,
    frames: u32,
    width: u32,
    height: u32,
    warmup: u32,
    steady: u32,
    legacy_control: bool,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn Error>> {
        let mut out = PathBuf::from("docs/design/tessera-gpu-driven-mainview-1m-scene-v1");
        let mut frames = 6u32;
        let mut width = 1440u32;
        let mut height = 900u32;
        let mut warmup = 3u32;
        let mut steady = 16u32;
        let mut legacy_control = true;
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
                "--skip-legacy-control" => legacy_control = false,
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }
        Ok(Self {
            out,
            // at least 3 normal UI frames drawing the scene-node 1M mesh, plus the forced-resync
            // frame (after the first frame a per-frame wgpu Validation scope is enabled).
            frames: frames.max(3),
            width: width.max(640),
            height: height.max(480),
            warmup,
            steady: steady.max(1),
            legacy_control,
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
/// frame tessellates it (same headless pattern as `tessera_gpu_driven_view_capture.rs`).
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
            label: Some("tessera_gpu_driven_1m_editor_ui_target"),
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
            label: Some("tessera_gpu_driven_1m_ui_encoder"),
        });
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tessera_gpu_driven_1m_ui_pass"),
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
            label: Some("tessera_gpu_driven_1m_ui_readback"),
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
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Resolve every covered pixel to a canonical `(source DAG cluster, instance, primitive)`
/// identity independent of the work-item slot ordering (GPU atomics make the order view-dependent).
fn resolve_identities(
    frame: &CompressedVisBufFrameOutput,
    work_items: &[GpuCompressedClusterWorkItem],
    source_cluster_of_pool: Option<&[u32]>,
) -> Result<Vec<u64>, String> {
    let mut ids = Vec::with_capacity(frame.work_item_indices.len());
    for (px, &wi) in frame.work_item_indices.iter().enumerate() {
        if frame.depth_bits[px] == 0 {
            if wi != u32::MAX {
                return Err(format!(
                    "pixel {px}: background depth but work-item index {wi}"
                ));
            }
            ids.push(0);
            continue;
        }
        if wi == u32::MAX {
            return Err(format!(
                "pixel {px}: covered depth but background work-item index"
            ));
        }
        let item = work_items.get(wi as usize).ok_or_else(|| {
            format!(
                "pixel {px}: work-item index {wi} out of range ({} slots)",
                work_items.len()
            )
        })?;
        let cluster = match source_cluster_of_pool {
            Some(map) => *map.get(item.cluster_id as usize).ok_or_else(|| {
                format!(
                    "pixel {px}: cluster_id {} outside oracle map",
                    item.cluster_id
                )
            })?,
            None => item.cluster_id,
        };
        let prim = frame.payloads[px] & 0x3F;
        ids.push(
            (1u64 << 63)
                | ((cluster as u64) << 32)
                | ((item.instance_id as u64) << 8)
                | prim as u64,
        );
    }
    Ok(ids)
}

struct FrameCompare {
    covered_pixels_gpu: usize,
    covered_pixels_oracle: usize,
    depth_mismatch_pixels: usize,
    rgba8_mismatch_pixels: usize,
    identity_mismatch_pixels: usize,
    identity_hash_gpu: u64,
    identity_hash_oracle: u64,
    rgba8_hash_gpu: u64,
    rgba8_hash_oracle: u64,
    depth_hash_gpu: u64,
    depth_hash_oracle: u64,
    raw_payload_equal: bool,
    raw_work_item_indices_equal: bool,
    routing_sw_clusters_equal: bool,
    routing_sw_triangles_equal: bool,
}

impl FrameCompare {
    fn exact(&self) -> bool {
        self.covered_pixels_gpu == self.covered_pixels_oracle
            && self.depth_mismatch_pixels == 0
            && self.rgba8_mismatch_pixels == 0
            && self.identity_mismatch_pixels == 0
            && self.identity_hash_gpu == self.identity_hash_oracle
            && self.rgba8_hash_gpu == self.rgba8_hash_oracle
            && self.depth_hash_gpu == self.depth_hash_oracle
            && self.routing_sw_clusters_equal
            && self.routing_sw_triangles_equal
    }
}

fn compare_frames(
    gpu: &CompressedVisBufFrameOutput,
    gpu_items: &[GpuCompressedClusterWorkItem],
    oracle: &CompressedVisBufFrameOutput,
    oracle_items: &[GpuCompressedClusterWorkItem],
    oracle_source_clusters: &[u32],
) -> Result<FrameCompare, String> {
    if gpu.depth_bits.len() != oracle.depth_bits.len() {
        return Err("frame pixel count mismatch".into());
    }
    let gpu_ids = resolve_identities(gpu, gpu_items, None)?;
    let oracle_ids = resolve_identities(oracle, oracle_items, Some(oracle_source_clusters))?;
    let depth_mismatch_pixels = gpu
        .depth_bits
        .iter()
        .zip(&oracle.depth_bits)
        .filter(|(a, b)| a != b)
        .count();
    let rgba8_mismatch_pixels = gpu
        .rgba8
        .iter()
        .zip(&oracle.rgba8)
        .filter(|(a, b)| a != b)
        .count();
    let identity_mismatch_pixels = gpu_ids
        .iter()
        .zip(&oracle_ids)
        .filter(|(a, b)| a != b)
        .count();
    Ok(FrameCompare {
        covered_pixels_gpu: gpu.covered_pixel_count(),
        covered_pixels_oracle: oracle.covered_pixel_count(),
        depth_mismatch_pixels,
        rgba8_mismatch_pixels,
        identity_mismatch_pixels,
        identity_hash_gpu: fnv1a64_u64s(&gpu_ids),
        identity_hash_oracle: fnv1a64_u64s(&oracle_ids),
        rgba8_hash_gpu: fnv1a64_words(&gpu.rgba8),
        rgba8_hash_oracle: fnv1a64_words(&oracle.rgba8),
        depth_hash_gpu: fnv1a64_words(&gpu.depth_bits),
        depth_hash_oracle: fnv1a64_words(&oracle.depth_bits),
        raw_payload_equal: gpu.payloads == oracle.payloads,
        raw_work_item_indices_equal: gpu.work_item_indices == oracle.work_item_indices,
        routing_sw_clusters_equal: gpu.routing_counters.sw_clusters_count
            == oracle.routing_counters.sw_clusters_count,
        routing_sw_triangles_equal: gpu.routing_counters.sw_triangles_count
            == oracle.routing_counters.sw_triangles_count,
    })
}

/// Validate the GPU-produced work items equal the culler's visible records slot-for-slot
/// (verification only — uses the readbacks made after the draw loop).
fn validate_production(
    cull: &GpuHierarchyCullReadback,
    produced: &GpuDrivenWorkItemReadback,
    header_triangles: &[u32],
) -> Result<(), String> {
    if cull.overflow != 0 {
        return Err(format!("hierarchy cull overflow {}", cull.overflow));
    }
    if produced.overflow != 0 {
        return Err(format!("produce pass overflow {}", produced.overflow));
    }
    if cull.selected.len() != cull.selected_count as usize {
        return Err(format!(
            "cull.selected len {} != selected_count {}",
            cull.selected.len(),
            cull.selected_count
        ));
    }
    if produced.selected_count != cull.selected_count {
        return Err(format!(
            "produce selected_count {} != cull.selected_count {}",
            produced.selected_count, cull.selected_count
        ));
    }
    if produced.produced_count != cull.selected_count {
        return Err(format!(
            "produced_count {} != selected_count {}",
            produced.produced_count, cull.selected_count
        ));
    }
    if produced.raster_dispatch != [cull.selected_count, 1, 1] {
        return Err(format!(
            "raster dispatch args {:?} != [{}, 1, 1]",
            produced.raster_dispatch, cull.selected_count
        ));
    }
    if produced.work_items.len() < cull.selected_count as usize {
        return Err(format!(
            "work-item capacity {} < selected count {}",
            produced.work_items.len(),
            cull.selected_count
        ));
    }
    for i in 0..cull.selected_count as usize {
        let draw = &cull.selected[i];
        let item = &produced.work_items[i];
        if item.instance_id != draw.instance_index || item.cluster_id != draw.cluster_index {
            return Err(format!(
                "work item {i} = (instance {}, cluster {}) != visible draw (instance {}, cluster {})",
                item.instance_id, item.cluster_id, draw.instance_index, draw.cluster_index
            ));
        }
        if item.const_attr_mask != 0
            || item.const_normal_oct != 0
            || item.const_material_id != 0
            || item.cluster_flags != 0
            || item._pad0 != 0
            || item._pad1 != 0
        {
            return Err(format!("work item {i} has non-zero constant-page fields"));
        }
        let header_tris = *header_triangles
            .get(item.cluster_id as usize)
            .ok_or_else(|| format!("work item {i}: cluster {} outside pool", item.cluster_id))?;
        if header_tris != draw.index_count / 3 {
            return Err(format!(
                "work item {i}: identity pool header {} has {header_tris} tris, draw index_count {} = {} tris",
                item.cluster_id,
                draw.index_count,
                draw.index_count / 3
            ));
        }
    }
    Ok(())
}

/// Verification-only read of an `Rgba8Unorm` texture.
fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let bytes_per_row = width * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tessera_gpu_driven_1m_verification_staging"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_gpu_driven_1m_verification_readback"),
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

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 * fraction).floor() as usize).min(sorted.len() - 1);
    sorted[index]
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tessera_gpu_driven_view_1m_capture: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.out)?;

    let t_start = std::time::Instant::now();
    let mut app = ForeplayEditorApp::new("Tessera GPU-driven 1M editor view capture");
    app.set_workspace(EditorWorkspace::Workspace3D);
    app.selected_node = None;
    // The Wave I 1M proof's primary view (view 18) camera: eye (0, 0, 58.041), fov 15 deg.
    app.camera_3d = Camera3D {
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        distance: 58.041,
        target: Vec3::ZERO,
        fov_y: 15.0_f32.to_radians(),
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

    // ---- Wave L G3w: the 1M displaced sphere is a real persistent scene asset. Insert one
    // normal IrNode through the EditorCommand bus BEFORE any UI frame; the node stores only the
    // primitive keyword + three numeric parameters. No `frame_input.draw_items` injection exists
    // anywhere in this capture — the viewport's normal scene sync resolves the mesh.
    let scene_node_id = NodeId::new(1, 1).expect("valid node id");
    let scene_node_started = std::time::Instant::now();
    let scene_node = tessera_gpu_driven_1m_scene_node(scene_node_id);
    let scene_node_build_ms = scene_node_started.elapsed().as_secs_f64() * 1000.0;
    let persisted_params = tessera_gpu_driven_sphere_params_from_node(&scene_node)
        .ok_or("the 1M scene node does not carry the displaced-sphere primitive")?;
    if persisted_params
        != (
            TESSERA_GPU_DRIVEN_1M_STACKS,
            TESSERA_GPU_DRIVEN_1M_SLICES,
            TESSERA_GPU_DRIVEN_1M_RADIUS,
        )
    {
        return Err(format!(
            "1M scene node parameters are {persisted_params:?}, expected (700, 720, 5.0)"
        )
        .into());
    }
    let scene_node_property_count = scene_node.properties.len();
    let scene_node_property_text_bytes: usize = scene_node
        .properties
        .iter()
        .map(|(key, value)| key.len() + format!("{value:?}").len())
        .sum();
    let insert_started = std::time::Instant::now();
    app.execute_command(EditorCommand::InsertNode {
        node: scene_node.clone(),
    });
    let scene_node_insert_ms = insert_started.elapsed().as_secs_f64() * 1000.0;
    if app
        .session
        .tree
        .active_scene
        .nodes
        .get(&scene_node_id)
        .is_none()
    {
        return Err("EditorCommand::InsertNode did not persist the 1M scene node".into());
    }
    let persisted_scene_text = app.session.tree.active_scene.to_fscn_string();
    let persisted_scene = IrScene::from_fscn_str(&persisted_scene_text)
        .map_err(|e| format!("persisted 1M .fscn failed to parse: {e:?}"))?;
    let persisted_node = persisted_scene
        .nodes
        .get(&scene_node_id)
        .ok_or("the persisted .fscn does not contain the 1M scene node")?;
    let persisted_round_trip_params = tessera_gpu_driven_sphere_params_from_node(persisted_node);
    if persisted_round_trip_params != Some(persisted_params) {
        return Err("the 1M scene node parameters changed through .fscn persistence".into());
    }
    let scene_has_no_mesh_payload = !persisted_scene_text.contains("positions")
        && !persisted_scene_text.contains("vertices")
        && persisted_scene_text.len() < 2048;
    if !scene_has_no_mesh_payload {
        return Err("the persisted 1M scene text unexpectedly carries mesh arrays".into());
    }
    let scene_contains_primitive_keyword =
        persisted_scene_text.contains("tessera_displaced_sphere");

    let loop_scope = editor_wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);

    // ---- Real editor UI frames. Frame 0 already draws the 1M mesh from the scene node (no
    // empty prime frame). Every later frame is preceded by a real SceneTree tick, which changes
    // `compute_scene_signature` and forces `sync_scene_into_reusable_input` to regenerate the
    // draw-item list from the scene node.
    let mut ui_frame_ms: Vec<f64> = Vec::new();
    let mut sync_frames: Vec<serde_json::Value> = Vec::new();
    let mut all_draw_items_from_scene = true;
    let mut last_scene_signature = 0u64;
    for step in 0..args.frames {
        if step > 0 {
            app.session.verify_headless_ticks(1);
        }
        let started = std::time::Instant::now();
        let _ui_frame_png = ui.frame(
            &ctx,
            &mut app,
            &editor_wgpu_device,
            &editor_wgpu_queue,
            step,
        )?;
        ui_frame_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let (items, builds, rendered, signature, tick, error) =
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                (
                    state.frame_input.draw_items.len(),
                    state.tessera_gpu_driven_view_builds,
                    state
                        .tessera_gpu_driven_view
                        .as_ref()
                        .map_or(0, |v| v.frames_rendered),
                    state.last_scene_signature,
                    app.session.tree.tick_count,
                    state.tessera_gpu_driven_view_error.clone(),
                )
            });
        if let Some(error) = error {
            return Err(
                format!("Tessera GPU-driven view error on UI frame {step}: {error}").into(),
            );
        }
        if items != 1 {
            all_draw_items_from_scene = false;
        }
        if builds != 1 {
            return Err(format!(
                "the persistent view must build once; UI frame {step} reports {builds} builds"
            )
            .into());
        }
        if rendered != u64::from(step + 1) {
            return Err(format!(
                "UI frame {step}: expected {} rendered frames, view reports {rendered}",
                step + 1
            )
            .into());
        }
        if step > 0 && signature == last_scene_signature {
            return Err(format!(
                "the tick before UI frame {step} did not invalidate the scene signature"
            )
            .into());
        }
        sync_frames.push(json!({
            "ui_frame": step,
            "tick_count": tick,
            "scene_signature": format!("{signature:#018x}"),
            "signature_changed_since_previous_frame": step == 0 || signature != last_scene_signature,
            "draw_items": items,
            "view_builds": builds,
            "frames_rendered": rendered,
        }));
        if step == 0 {
            // After the 1M view exists, turn on the per-frame wgpu Validation scope for all
            // remaining UI frames (capture-only instrumentation; the editor default is off).
            with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
                if let Some(view) = state.tessera_gpu_driven_view.as_mut() {
                    view.set_validation_scope(true);
                }
            });
        }
        last_scene_signature = signature;
    }

    // ---- Forced resync proof: wipe the cached draw-item list (what the old injection relied
    // on), select the scene node and tick. The next UI frame must regenerate the 1M draw item
    // from the persistent scene node — same digest, so the persistent view is not rebuilt.
    with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
        state.frame_input.draw_items.clear();
    });
    app.selected_node = Some(scene_node_id);
    app.session.verify_headless_ticks(1);
    let forced_started = std::time::Instant::now();
    let forced_resync_ui_png = ui.frame(
        &ctx,
        &mut app,
        &editor_wgpu_device,
        &editor_wgpu_queue,
        args.frames,
    )?;
    let forced_resync_ui_frame_ms = forced_started.elapsed().as_secs_f64() * 1000.0;
    let (forced_items, forced_builds, forced_frames, forced_signature, forced_tick, forced_error) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            (
                state.frame_input.draw_items.len(),
                state.tessera_gpu_driven_view_builds,
                state
                    .tessera_gpu_driven_view
                    .as_ref()
                    .map_or(0, |v| v.frames_rendered),
                state.last_scene_signature,
                app.session.tree.tick_count,
                state.tessera_gpu_driven_view_error.clone(),
            )
        });
    if let Some(error) = forced_error {
        return Err(format!("Tessera GPU-driven view error after forced resync: {error}").into());
    }
    if forced_items != 1 || forced_builds != 1 {
        return Err(format!(
            "forced resync (wiped draw-item cache, selected node, tick) expected 1 draw item / 1 persistent build, saw {forced_items} / {forced_builds}"
        )
        .into());
    }
    if forced_frames != u64::from(args.frames + 1) {
        return Err(format!(
            "forced resync expected {} rendered frames, view reports {forced_frames}",
            args.frames + 1
        )
        .into());
    }
    if forced_signature == last_scene_signature {
        return Err("the forced-resync tick did not invalidate the scene signature".into());
    }
    let forced_resync = json!({
        "what": "cache wipe plus node selection plus one tick — the operation that dropped the Wave K injected item; the following UI frame must regenerate the 1M draw item from the scene node",
        "wipe_cached_draw_items": true,
        "selected_node": true,
        "tick_count": forced_tick,
        "scene_signature": format!("{forced_signature:#018x}"),
        "signature_changed": true,
        "draw_items_after_resync": forced_items,
        "view_builds": forced_builds,
        "frames_rendered": forced_frames,
        "ui_frame_ms": forced_resync_ui_frame_ms,
    });
    let loop_validation_error = pollster::block_on(loop_scope.pop());
    if !all_draw_items_from_scene {
        return Err(
            "a UI frame did not have exactly one scene-node draw item after scene sync".into(),
        );
    }

    let (mut view, builds, view_error, last_camera, lights, draw_items, last_view_tex_size) =
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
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
    let mut view = view
        .take()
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
    if draw_items != 1 {
        return Err("the viewport draw-item list no longer holds the 1M item".into());
    }
    if builds != 1 {
        return Err(format!("expected 1 persistent view build, saw {builds}").into());
    }
    let expected_rendered = u64::from(args.frames + 1);
    if view.frames_rendered != expected_rendered {
        return Err(format!(
            "expected {expected_rendered} GPU-driven UI frames ({} normal + 1 forced resync), the view rendered {}",
            args.frames,
            view.frames_rendered
        )
        .into());
    }
    // Captured before the draw-only steady window below increments `frames_rendered` again.
    let ui_frames_rendered = view.frames_rendered;
    let cam = last_camera.ok_or("GPU-driven view state has no camera")?;
    let width = view.width;
    let height = view.height;
    let pixel_count = (width as usize) * (height as usize);
    let device = app
        .render_device
        .as_ref()
        .ok_or("editor has no wgpu device")?;
    let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
        return Err("no live wgpu device/queue".into());
    };
    let time_sec = app.session.tree.tick_count as f32 / 60.0;
    let total_build_and_start_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // ---- steady-state window: draw-only, no presentation copy, no readbacks ------------
    for _ in 0..args.warmup {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
    }
    let hal_before = snapshot_hal(wgpu_device);
    let mut submit_ms: Vec<f64> = Vec::with_capacity(args.steady as usize);
    for _ in 0..args.steady {
        view.render_frame_gpu_only(device, &cam, time_sec, &lights)?;
        submit_ms.push(view.last_submit_ms);
    }
    let hal_delta = snapshot_hal(wgpu_device).delta(hal_before);
    submit_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let submit_stats = json!({
        "samples": submit_ms.len(),
        "min_ms": submit_ms.first().copied().unwrap_or(0.0),
        "median_ms": percentile(&submit_ms, 0.5),
        "p95_ms": percentile(&submit_ms, 0.95),
        "max_ms": submit_ms.last().copied().unwrap_or(0.0),
        "what": "host wall around encode+submit of one GPU-driven frame (cull + produce + clear + indirect raster + finalize + indirect HW fallback + shade + composite); NOT GPU frame time",
    });
    let zero_steady_allocations = hal_delta.resource_delta_sum() == 0;

    // ---- verification-only readbacks (after the steady window) -------------------------
    let cull = view.verification_cull_readback(device)?;
    let produced = view.verification_work_items(device)?;
    let frame = view.verification_snapshot(device)?;
    validate_production(&cull, &produced, &view.scene.header_triangles)
        .map_err(|e| format!("GPU-produced work list validation failed: {e}"))?;
    if produced.selected_count != cull.selected_count {
        return Err("selected counts differ between cull and produce readbacks".into());
    }

    // The CPU-bridge oracle is built from the verification readback keys only. It never feeds
    // the editor's GPU-driven renderer.
    let oracle_started = std::time::Instant::now();
    let selection: Vec<(u32, u32)> = cull
        .sorted_selection_keys()
        .into_iter()
        .map(|(instance, cluster)| (cluster, instance))
        .collect();
    let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
        &view.scene.mesh,
        &selection,
        view.scene.encode_options,
    )?;
    if bridge.work_items.len() != selection.len() {
        return Err(format!(
            "CPU-bridge oracle emitted {} work items for {} selected clusters",
            bridge.work_items.len(),
            selection.len()
        )
        .into());
    }
    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX,
        ..SwRasterConfig::default()
    };
    let shade = gpu_driven_shade_config(cam.position, time_sec, &lights);
    let oracle_pipeline = HardwareCompressedVisBufPipeline::new(wgpu_device);
    let oracle = oracle_pipeline.execute(
        wgpu_device,
        queue,
        width,
        height,
        cam.view_projection_matrix(),
        &raster_cfg,
        &shade,
        &bridge.packed_pool,
        &bridge.work_items,
        &view.scene.visbuf_instances,
        &[],
    )?;
    let oracle_ms = oracle_started.elapsed().as_secs_f64() * 1000.0;
    let compare = compare_frames(
        &frame,
        &produced.work_items,
        &oracle,
        &bridge.work_items,
        &bridge.source_cluster_indices,
    )?;
    if !compare.exact() {
        return Err(format!(
            "GPU-driven frame differs from the CPU-bridge oracle: depth {} / rgba8 {} / identity {} mismatched pixels, coverage {}/{}",
            compare.depth_mismatch_pixels,
            compare.rgba8_mismatch_pixels,
            compare.identity_mismatch_pixels,
            compare.covered_pixels_gpu,
            compare.covered_pixels_oracle
        )
        .into());
    }
    let frame_rgba = frame.to_rgba8_bytes();
    let composite_verification = {
        let texture = view
            .composite_texture()
            .ok_or("no GPU-driven composite bridge texture")?;
        read_texture_rgba8(wgpu_device, queue, texture, width, height)?
    };
    if composite_verification != frame_rgba {
        return Err("composed editor-view texture differs from the visbuf output frame".into());
    }

    // ---- optional legacy control (the editor viewport's UnifiedSceneRenderer path) ------
    let legacy_json;
    let mut legacy_ui_note = String::new();
    if args.legacy_control {
        let legacy_started = std::time::Instant::now();
        let legacy = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state.rays_tier = foreplay_editor::tabs::viewport_3d::RaysHouseTier::OffForwardPlus;
            state.render_legacy_control_frame(&app, &cam, width, height)
        });
        if let Some(legacy) = legacy {
            let mut both = 0usize;
            let mut only_vis = 0usize;
            let mut only_legacy = 0usize;
            let mut diffs: Vec<f32> = Vec::new();
            for i in 0..pixel_count {
                let vis = frame.depth_bits.get(i).copied().unwrap_or(0) != 0;
                let leg = legacy
                    .depth_ndc
                    .get(i)
                    .is_some_and(|d| d.is_finite() && *d < 0.99999);
                match (vis, leg) {
                    (true, true) => {
                        both += 1;
                        let ours = 1.0 - f32::from_bits(frame.depth_bits[i]);
                        let theirs = legacy.depth_ndc[i] as f64;
                        diffs.push((ours as f64 - theirs).abs() as f32);
                    }
                    (true, false) => only_vis += 1,
                    (false, true) => only_legacy += 1,
                    (false, false) => {}
                }
            }
            let union = both + only_vis + only_legacy;
            let coverage_iou_vs_legacy = if union > 0 {
                both as f64 / union as f64
            } else {
                0.0
            };
            let mean_abs_depth_ndc_vs_legacy = if both > 0 {
                diffs.iter().map(|d| f64::from(*d)).sum::<f64>() / both as f64
            } else {
                0.0
            };
            diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let depth_p95_vs_legacy = diffs
                .get(((both as f64 * 0.95).floor() as usize).min(both.saturating_sub(1)))
                .copied()
                .unwrap_or(0.0);
            legacy_json = json!({
                "path": "Viewport3dResidentState::render_legacy_control_frame (UnifiedSceneRenderer, uncompressed HardwareDrawItem3D)",
                "used_hardware_gpu": legacy.used_hardware_gpu,
                "coverage_iou_vs_legacy": coverage_iou_vs_legacy,
                "both_pixels": both,
                "only_gpu_driven_pixels": only_vis,
                "only_legacy_pixels": only_legacy,
                "depth_mean_abs_ndc": mean_abs_depth_ndc_vs_legacy,
                "depth_p95_abs_ndc": depth_p95_vs_legacy,
                "wall_ms": legacy_started.elapsed().as_secs_f64() * 1000.0,
                "note": "the hierarchical cut selects its own LODs (see selected_clusters_by_lod), so coverage/depth vs the flat LOD0 legacy control are reported, not required equal",
            });
            let file_legacy = args.out.join("legacy_control_1m.png");
            RgbaImage::from_raw(width, height, legacy.rgba8.clone())
                .ok_or("unexpected legacy control byte count")?
                .save(&file_legacy)?;
            legacy_ui_note = format!(
                "legacy control: coverage IoU {:.6}, both {} / only-gpu {} / only-legacy {}, depth p95 {:.3e}",
                coverage_iou_vs_legacy, both, only_vis, only_legacy, depth_p95_vs_legacy
            );
        } else {
            legacy_json = json!({"skipped": "render_legacy_control_frame returned None"});
        }
    } else {
        legacy_json = json!({"skipped": "--skip-legacy-control"});
    }

    // ---- save captures ---------------------------------------------------------------
    let file_editor_ui = args.out.join("editor_ui_gpu_driven_1m.png");
    RgbaImage::from_raw(args.width, args.height, forced_resync_ui_png.clone())
        .ok_or("unexpected editor UI screenshot byte count")?
        .save(&file_editor_ui)?;
    let file_view = args.out.join("gpu_driven_view_1m.png");
    RgbaImage::from_raw(width, height, frame_rgba.clone())
        .ok_or("unexpected GPU-driven view byte count")?
        .save(&file_view)?;
    let file_oracle = args.out.join("oracle_control_1m.png");
    RgbaImage::from_raw(width, height, oracle.to_rgba8_bytes())
        .ok_or("unexpected oracle view byte count")?
        .save(&file_oracle)?;

    let mut depth_png_bytes = vec![0u8; pixel_count * 4];
    for (i, &bits) in frame.depth_bits.iter().enumerate() {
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
    let file_depth = args.out.join("gpu_driven_depth_1m.png");
    RgbaImage::from_raw(width, height, depth_png_bytes)
        .ok_or("unexpected depth visualisation byte count")?
        .save(&file_depth)?;
    // The persistent scene asset itself: parameters only, no vertex/index arrays.
    let scene_file = args.out.join("tessera_1m_scene.fscn");
    fs::write(&scene_file, &persisted_scene_text)?;

    // ---- receipt ------------------------------------------------------------------------
    let counts = &view.counts;
    let vram = *view.vram_stats();
    let dispatch = view.dispatch_counts();
    let cull_schedule: Vec<serde_json::Value> = view
        .cull_dispatch_schedule()
        .into_iter()
        .map(|(lod, workgroups)| json!({"lod_level": lod, "workgroups": workgroups}))
        .collect();
    let selected_by_lod = cull.selected_by_lod();
    let ui_ms_sorted = {
        let mut v = ui_frame_ms.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v
    };
    let all_checks_pass = compare.exact()
        && zero_steady_allocations
        && builds == 1
        && all_draw_items_from_scene
        && forced_items == 1
        && forced_builds == 1
        && scene_has_no_mesh_payload
        && scene_contains_primitive_keyword
        && persisted_round_trip_params == Some(persisted_params)
        && ui_frames_rendered == expected_rendered
        && composite_verification == frame_rgba
        && view.validation_creation_error.is_none()
        && view.validation_render_error.is_none();
    let receipt = json!({
        "schema": "foreplay.tessera_gpu_driven_mainview_1m_scene.v1",
        "date": "2026-12-22",
        "board_item": "Wave L G3w",
        "mode": "ENGINE R&D / Track X / Wave L G3w (persistent 1M-triangle scene node through the editor GPU-driven hierarchical visbuf view)",
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "app_view_receipt": true,
        "desktop_window_screenshot": false,
        "all_checks_pass": all_checks_pass,
        "t01_closed": false,
        "adapter": adapter_json,
        "chosen_view_path": {
            "app": "foreplay-editor",
            "ui": "app.render_ui -> tabs::viewport_3d::show -> sync_scene_into_reusable_input -> draw_tessera_gpu_driven_viewport -> render_tessera_gpu_driven_frame",
            "view_mode": "ViewMode3D::TesseraVisBufGpuDriven",
            "view_mode_combo_label": "Tessera VisBuf (GPU-driven hierarchy)",
            "render_fn": "Viewport3dResidentState::render_tessera_gpu_driven_frame -> TesseraGpuDrivenViewState::render_frame -> submit_draw: NaniteClusterHierarchyCullerGpu::encode_cull + HardwareCompressedVisBufRenderer::encode_gpu_driven_frame + composite_into_view in ONE command encoder/submit",
            "draw_path_readbacks": 0,
            "draw_path_cpu_selection_uploads": 0,
        },
        "scene": {
            "node": "persistent IrScene node (MeshInstance3D) inserted with EditorCommand::InsertNode BEFORE UI frame 0; no frame_input.draw_items injection anywhere in this capture",
            "mesh_source": "viewport_3d::resolve_node_tri_mesh -> tessera_gpu_driven_view::tessera_gpu_driven_displaced_sphere_tri_mesh(700, 720, 5.0), regenerated from the node's polyamour_primitive + parameters by sync_scene_into_reusable_input -> resolve_node_hardware_draw_item",
            "persistent_scene_node": {
                "node_id": {"index": scene_node_id.index, "generation": scene_node_id.generation.get()},
                "name": scene_node.name,
                "class_name": scene_node.class_name,
                "polyamour_primitive": TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE,
                "property_keys": {
                    "primitive": "polyamour_primitive",
                    "stacks": TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY,
                    "slices": TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY,
                    "radius": TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY,
                },
                "parameters": {
                    "stacks": TESSERA_GPU_DRIVEN_1M_STACKS,
                    "slices": TESSERA_GPU_DRIVEN_1M_SLICES,
                    "radius": TESSERA_GPU_DRIVEN_1M_RADIUS,
                },
                "property_count": scene_node_property_count,
                "property_text_bytes_estimate": scene_node_property_text_bytes,
                "scene_node_build_ms": scene_node_build_ms,
                "insert_ms": scene_node_insert_ms,
                "inserted_through": "ForeplayEditorApp::execute_command(EditorCommand::InsertNode { node })",
                "persisted_scene_fscn_bytes": persisted_scene_text.len(),
                "persisted_scene_fscn_sha256": sha256_hex(persisted_scene_text.as_bytes()),
                "persisted_scene_round_trips": true,
                "persisted_scene_has_primitive_keyword": scene_contains_primitive_keyword,
                "persisted_scene_has_no_mesh_payload": scene_has_no_mesh_payload,
                "mesh_arrays_written_to_disk": 0,
                "generated_geometry_u32_indices": counts.source_triangles * 3,
                "generated_geometry_index_bytes": counts.source_triangles * 3 * 4,
            },
            "scene_sync": {
                "what": "every later UI frame is preceded by a real SceneTree tick (verify_headless_ticks(1) -> step_frame -> tick_count+1); compute_scene_signature hashes tick_count + the primitive/parameters, so sync_scene_into_reusable_input clears and rebuilds draw_items from the scene node each frame; the regenerated digest is identical so the persistent view is never rebuilt",
                "normal_ui_frames": args.frames,
                "ticked_before_each_non_first_normal_frame": true,
                "per_frame_observations": sync_frames,
                "forced_resync": forced_resync,
            },
            "viewport_draw_items": draw_items,
            "scene_digest": view.scene_digest,
            "view_builds": builds,
            "ui_frames_rendered": ui_frames_rendered,
            "frames_rendered": view.frames_rendered,
            "ui_frames_normal": args.frames,
            "ui_frames_total_including_forced_resync": args.frames + 1,
            "ui_frames_with_1m_view": args.frames + 1,
            "presentation_readbacks": view.presentation_readbacks,
            "draw_only_frames": view.draw_only_frames,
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
                "view_proj_cols": cam.view_projection_matrix().to_cols_array(),
            },
            "counts": {
                "draw_items": counts.draw_items,
                "instances": counts.instances,
                "source_vertices": counts.source_vertices,
                "source_triangles": counts.source_triangles,
                "dag_clusters": counts.dag_clusters,
                "dag_lod_count": counts.dag_lod_count,
                "dag_clusters_per_lod": counts.dag_clusters_per_lod,
                "dag_triangles_per_lod": counts.dag_triangles_per_lod,
                "dag_total_cluster_triangles": counts.dag_total_cluster_triangles,
                "dag_edges": counts.dag_edges,
                "dag_roots": counts.dag_roots,
                "dag_leaves": counts.dag_leaves,
                "procedural_1m": {"stacks": TESSERA_GPU_DRIVEN_1M_STACKS, "slices": TESSERA_GPU_DRIVEN_1M_SLICES, "radius": TESSERA_GPU_DRIVEN_1M_RADIUS},
            },
            "dag": {
                "builder": "ClusterDagBuilder::try_build_with_diagnostics(ClusterBuildConfig::default(), editor mesh positions/normals/uvs/indices)",
                "validated": true,
                "stats_cluster_count": view.scene.dag_stats.cluster_count,
                "stats_edge_count": view.scene.dag_stats.edge_count,
                "stats_root_count": view.scene.dag_stats.root_count,
                "stats_leaf_count": view.scene.dag_stats.leaf_count,
                "stats_nodes_by_lod": view.scene.dag_stats.nodes_by_lod,
                "stats_roots_by_lod": view.scene.dag_stats.roots_by_lod,
                "stats_leaves_by_lod": view.scene.dag_stats.leaves_by_lod,
                "stats_max_children_per_parent": view.scene.dag_stats.max_children_per_parent,
                "diagnostics": {
                    "groups_attempted": view.scene.dag_diagnostics.groups_attempted,
                    "groups_simplified": view.scene.dag_diagnostics.groups_simplified,
                    "pair_fallback_groups": view.scene.dag_diagnostics.pair_fallback_groups,
                    "pair_fallbacks_simplified": view.scene.dag_diagnostics.pair_fallbacks_simplified,
                    "pass_through_parents": view.scene.dag_diagnostics.pass_through_parents,
                    "parent_links": view.scene.dag_diagnostics.parent_links,
                },
            },
            "identity_pool": {
                "note": "static geometry asset: every DAG cluster at every LOD encoded once (identity indexed); the CPU work-item list returned by the bridge was discarded, never uploaded",
                "headers": view.scene.identity_pool.headers.len(),
                "vertex_words": view.scene.identity_pool.vertex_words.len(),
                "index_words": view.scene.identity_pool.index_words.len(),
                "profile": "HighPrecision16B",
                "global_grid_snap_exponent": view.scene.grid_snap_exponent,
                "compressed_geometry_bytes": vram.compressed_geometry_bytes,
                "equivalent_uncompressed_bytes": vram.equivalent_uncompressed_bytes,
                "compression_ratio": vram.compression_ratio,
                "uncompressed_vertex_buffer_bytes": vram.uncompressed_vertex_buffer_bytes,
            },
        },
        "dispatch": {
            "hierarchy_cull": {
                "dispatches_per_frame": view.cull_dispatch_count(),
                "total_workgroups_per_cull_static_capacity": view.cull_total_workgroups(),
                "actual_indirect_workgroups_per_lod": cull.dispatched_workgroups,
                "actual_indirect_workgroups_total": cull.dispatched_workgroups.iter().sum::<u32>(),
                "schedule_top_down": cull_schedule,
                "grid": "per-LOD frontier capacity dispatch (readback also records the GPU-written indirect counts)",
            },
            "prepare": {
                "dispatches_per_frame": view.prepare_dispatch_count(),
                "workgroups_per_dispatch": [1, 1, 1],
                "note": "one single-workgroup cs_hierarchy_prepare_dispatch after every non-bottom non-empty LOD level (omitted from the Wave M receipt total of 10)",
            },
            "produce": {
                "dispatches_per_frame": 1,
                "workgroups": [view.produce_workgroups(), 1, 1],
                "workgroup_size": 64,
                "grid": "static ceil(max_selected_draws/64) capacity grid; threads beyond GPU selected count early-out",
                "work_item_capacity": view.work_item_capacity(),
            },
            "visbuf": {
                "clear_workgroups": dispatch.clear_workgroups,
                "raster_workgroups_capacity_grid": dispatch.raster_workgroups,
                "raster_indirect": dispatch.raster_indirect,
                "raster_args_readback": produced.raster_dispatch,
                "finalize_workgroups": dispatch.finalize_workgroups,
                "hw_fallback_indirect": dispatch.hw_fallback_indirect,
                "hw_fallback_args_readback": frame.hw_fallback_dispatch,
                "shade_workgroups": dispatch.shade_workgroups,
                "composite_vertices": dispatch.composite_vertices,
                "composite_instances": dispatch.composite_instances,
            },
            "total_compute_dispatches_per_frame": view.total_compute_dispatches(),
            "count_formula": "cull dispatches + prepare dispatches (1 per non-bottom LOD) + produce 1 + clear 1 + indirect raster 1 + finalize 1 + indirect HW fallback 1 + shade 1",
            "culler_buffer_count": view.culler_buffer_count(),
            "culler_buffer_bytes": view.culler_buffer_bytes(),
        },
        "selection": {
            "cull_selected_count": cull.selected_count,
            "produced_count": produced.produced_count,
            "cull_overflow": cull.overflow,
            "produced_overflow": produced.overflow,
            "selected_triangles": cull.selected_triangles(),
            "selected_clusters_by_lod": selected_by_lod,
            "nodes_visited": cull.nodes_visited(),
            "frontier_len": cull.frontier_len,
            "raster_dispatch_args": produced.raster_dispatch,
            "produced_work_items_match_readback_visible_records_slot_for_slot": true,
            "produce_pass_reads": "culler visible_draws + atomic cull_state buffers directly (GPU)",
            "cpu_selected_ids_uploaded": 0,
        },
        "oracle": {
            "cpu_oracle_built_from": "verification-only readbacks: sorted (instance, cluster) keys -> TesseraDagVisBufSelection::from_dag_selection_with_options -> HardwareCompressedVisBufPipeline::execute",
            "covered_pixels_gpu": compare.covered_pixels_gpu,
            "covered_pixels_oracle": compare.covered_pixels_oracle,
            "covered_fraction_gpu": compare.covered_pixels_gpu as f64 / pixel_count as f64,
            "depth_mismatch_pixels": compare.depth_mismatch_pixels,
            "rgba8_mismatch_pixels": compare.rgba8_mismatch_pixels,
            "identity_mismatch_pixels": compare.identity_mismatch_pixels,
            "identity_hash_gpu": format!("{:#018x}", compare.identity_hash_gpu),
            "identity_hash_oracle": format!("{:#018x}", compare.identity_hash_oracle),
            "rgba8_hash_gpu": format!("{:#018x}", compare.rgba8_hash_gpu),
            "rgba8_hash_oracle": format!("{:#018x}", compare.rgba8_hash_oracle),
            "depth_hash_gpu": format!("{:#018x}", compare.depth_hash_gpu),
            "depth_hash_oracle": format!("{:#018x}", compare.depth_hash_oracle),
            "raw_payload_equal": compare.raw_payload_equal,
            "raw_work_item_indices_equal": compare.raw_work_item_indices_equal,
            "sw_clusters_equal": compare.routing_sw_clusters_equal,
            "sw_triangles_equal": compare.routing_sw_triangles_equal,
            "composite_texture_equals_output_frame": composite_verification == frame_rgba,
            "all_exact": compare.exact(),
            "oracle_selected_clusters": bridge.work_items.len(),
            "oracle_index_count": bridge.index_count,
            "oracle_clusters_per_lod": bridge.clusters_per_lod,
            "oracle_wall_ms": oracle_ms,
        },
        "legacy_control": legacy_json,
        "steady_state": {
            "warmup_frames": args.warmup,
            "measured_frames": args.steady,
            "mode": "render_frame_gpu_only (GPU-driven draw path only; no presentation copy, no readbacks)",
            "readbacks_in_window": 0,
            "hal_delta": hal_delta.to_json(),
            "resource_delta_sum": hal_delta.resource_delta_sum(),
            "zero_resource_allocations": zero_steady_allocations,
            "cpu_encode_submit": submit_stats,
        },
        "timing": {
            "capture_start_to_steady_done_ms": total_build_and_start_ms,
            "first_ui_frame_with_1m_ms": ui_frame_ms.first().copied().unwrap_or(0.0),
            "ui_frames_with_1m_ms": ui_frame_ms,
            "ui_frames_with_1m_median_ms": percentile(&ui_ms_sorted, 0.5),
            "forced_resync_ui_frame_ms": forced_resync_ui_frame_ms,
            "scene_node_build_and_insert_ms": scene_node_build_ms + scene_node_insert_ms,
            "note": "host wall; first 1M UI frame includes the one-time DAG build + identity pool build + GPU view construction; NOT GPU frame time",
        },
        "validation": {
            "creation_scope_popped": view.validation_creation_checked,
            "creation_error": view.validation_creation_error,
            "per_frame_scopes": view.validation_render_scopes,
            "per_frame_error": view.validation_render_error,
            "whole_loop_error": loop_validation_error.map(|e| e.to_string()),
            "pixel_error_threshold": TESSERA_GPU_DRIVEN_PIXEL_ERROR_THRESHOLD,
        },
        "live_ui_gaps": [
            "The 1M DAG build runs inside the first UI frame that draws the scene node (one-time ~5 s release) and allocates a ~46 MB identity geometry pool; the editor UI blocks during that frame.",
            "Per-frame gpu_driven_scene_digest hashes all 505,421 vertices and 3,019,680 indices (20 MB); a tick-driven scene sync also regenerates the 1M TriangulatedMesh + HardwareDrawItem3D from the node parameters.",
            "Only a single shared 1M DAG geometry per view (multi-mesh hierarchy traversal is not implemented by NaniteClusterHierarchyCullerGpu).",
            "The primitive is resolved by the 3D viewport mesh resolver (selected or not); the Polyamour Model tab's evaluate_active_polyamour_mesh does not know this primitive keyword and would show its Cube fallback if opened on the node.",
            "Headless egui_wgpu UI capture: no on-screen desktop window was opened/screenshotted.",
            "Presentation still uses the editor's CPU presentation copy (bridge texture -> ColorImage -> egui TextureHandle), not zero-copy egui present.",
            "Hierarchy cull dispatches one per LOD level at static frontier capacity; produce grid is static capacity early-out; only the SW raster dispatch is GPU-count indirect. Hi-Z is opt-in and left off by this capture; no streaming, skinning or GPU frame-time measurement."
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
        "persistent scene: MeshInstance3D node via EditorCommand::InsertNode, polyamour_primitive={} params 700x720 r5.0, fscn {} B; {} normal UI frames with {} ticks between them + 1 forced resync (wipe draw items + select node + tick), total ticks {}: draw_items={}, view_builds={}, ui_frames_rendered={}",
        TESSERA_GPU_DRIVEN_DISPLACED_SPHERE_PRIMITIVE,
        persisted_scene_text.len(),
        args.frames,
        args.frames - 1,
        app.session.tree.tick_count,
        draw_items,
        builds,
        ui_frames_rendered,
    );
    println!(
        "scene: {} tris / {} verts, {} draw item -> DAG {} clusters over {} LOD {:?}, identity pool {} headers ({} B compressed)",
        counts.source_triangles,
        counts.source_vertices,
        counts.draw_items,
        counts.dag_clusters,
        counts.dag_lod_count,
        counts.dag_clusters_per_lod,
        counts.dag_clusters,
        vram.compressed_geometry_bytes,
    );
    println!(
        "selection: selected {} clusters / {} tris (by LOD {:?}), produced {} (raster args {:?}), {} cull dispatch(es) {} static workgroups + produce {} workgroups; {} total compute dispatches",
        cull.selected_count,
        cull.selected_triangles(),
        selected_by_lod,
        produced.produced_count,
        produced.raster_dispatch,
        view.cull_dispatch_count(),
        view.cull_total_workgroups(),
        view.produce_workgroups(),
        view.total_compute_dispatches(),
    );
    println!(
        "oracle: covered {}/{} px, depth diff {}, rgba8 diff {}, identity diff {}; identity hash {}; composite == output: {}",
        compare.covered_pixels_gpu,
        compare.covered_pixels_oracle,
        compare.depth_mismatch_pixels,
        compare.rgba8_mismatch_pixels,
        compare.identity_mismatch_pixels,
        format!("{:#018x}", compare.identity_hash_gpu),
        composite_verification == frame_rgba,
    );
    if !legacy_ui_note.is_empty() {
        println!("{legacy_ui_note}");
    }
    println!(
        "steady ({} frames, no readbacks): HAL delta sum {}, zero allocs: {}; host encode+submit median {:.3} ms p95 {:.3} ms",
        args.steady,
        hal_delta.resource_delta_sum(),
        zero_steady_allocations,
        percentile(&submit_ms, 0.5),
        percentile(&submit_ms, 0.95),
    );
    println!(
        "timing: first 1M UI frame {:.1} ms, remaining UI frames median {:.2} ms, total capture {:.1} ms",
        ui_frame_ms.first().copied().unwrap_or(0.0),
        percentile(&ui_ms_sorted, 0.5),
        total_build_and_start_ms
    );
    println!("receipt: {} (sha256 {receipt_sha})", receipt_path.display());
    println!(
        "ui captures: {} / {}",
        file_editor_ui.display(),
        file_view.display()
    );
    let _ = (file_oracle, file_depth);
    Ok(())
}
