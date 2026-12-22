// SPDX-License-Identifier: MPL-2.0
//! Tessera G3n — GPU hierarchy selection → compressed VisBuf work-item production.
//!
//! This connects the G3l GPU hierarchy culler to the compressed VisBuf renderer without a CPU
//! selection readback on the draw path:
//!
//! 1. Build the 1M-triangle DAG and validate it (`ClusterDagBuilder` + `validate_cluster_dag`).
//! 2. Encode the whole mesh once into an **identity-indexed** `PackedClusterPool` (header `i` is
//!    DAG cluster `i`). This is a static geometry asset, not a selection; the CPU work-item list
//!    returned by the bridge is ignored.
//! 3. `HardwareCompressedVisBufRenderer::new_gpu_driven` takes only the culler's visible-record
//!    and state buffers plus the identity pool. Its work-item buffer is a zeroed capacity array;
//!    no CPU-selected ids are uploaded.
//! 4. Every frame `cs_hierarchy_selection_to_visbuf_work_items` reads the GPU hierarchy culler's
//!    `GpuVisibleClusterDraw` records and atomic selected count, writes
//!    `GpuCompressedClusterWorkItem`s, and writes `[selected_count, 1, 1]` indirect raster
//!    dispatch args. `cs_compressed_sw_raster` is then dispatched with
//!    `dispatch_workgroups_indirect` — the CPU never reads the selected count for the cut.
//! 5. Verify with **verification-only readbacks**: produced work items equal the culler's visible
//!    records slot-for-slot over a 50-camera sweep; full-frame comparison against a CPU-bridge
//!    oracle (`TesseraDagVisBufSelection::from_dag_selection_with_options` from the readback
//!    selection + `HardwareCompressedVisBufPipeline::execute`) on the 1M primary view and three
//!    extra sweep views; steady-state HAL allocation delta and CPU submit wall.
//!
//! Not claimed: GPU frame time (no timestamp queries), main-view integration, Hi-Z in the
//! hierarchy cull, multi-mesh traversal, or a full zero-readback production loop (the verification
//! readbacks here are outside the draw path).
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_gpu_driven_visbuf -- \
//!       --out docs/design/tessera-gpu-driven-visbuf-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap,
};
use foreplay_render::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuildDiagnostics, ClusterDagBuilder, ClusteredMesh,
    GpuClusterInstance, GpuHierarchyCullReadback, NaniteClusterHierarchyCullerGpu,
    NaniteCullParams, hierarchical_cull_clusters_top_down,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCityLight,
    GpuCompressedClusterWorkItem, GpuDrivenWorkItemReadback, HardwareCompressedVisBufPipeline,
    HardwareCompressedVisBufRenderer, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

/// Index of the G3l "primary" view in the 50-view sweep (selected-triangle-max view).
const PRIMARY_VIEW_INDEX: usize = 18;
/// Small extra views compared against the CPU-bridge oracle at the sweep resolution.
const ORACLE_SWEEP_VIEWS: [usize; 3] = [0, 35, 49];

const USAGE: &str = "\
tessera_gpu_driven_visbuf — Tessera G3n GPU hierarchy selection -> visbuf work items proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_gpu_driven_visbuf -- --out <dir>
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>]
        [--sweep-width <px>] [--sweep-height <px>] [--warmup <n>] [--steady <n>]

  --out <dir>          Output directory (required)
  --stacks <n>         Displaced-sphere latitude segments (default 700)
  --slices <n>         Displaced-sphere longitude segments (default 720)
  --width <px>         Primary viewport width (default 1024; multiple of 64)
  --height <px>        Primary viewport height (default 576)
  --sweep-width <px>   Sweep viewport width (default 256; multiple of 64)
  --sweep-height <px>  Sweep viewport height (default 144)
  --warmup <n>         Warm-up GPU-driven frames before the steady window (default 3)
  --steady <n>         Measured steady-state GPU-driven frames (default 16)
";

struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    sweep_width: u32,
    sweep_height: u32,
    warmup: usize,
    steady: usize,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut sweep_width = 256u32;
        let mut sweep_height = 144u32;
        let mut warmup = 3usize;
        let mut steady = 16usize;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut next = || -> Result<String, String> {
                args.next().ok_or_else(|| format!("{arg} needs a value"))
            };
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(next()?)),
                "--stacks" => {
                    stacks = next()?.parse().map_err(|_| "--stacks must be an integer")?
                }
                "--slices" => {
                    slices = next()?.parse().map_err(|_| "--slices must be an integer")?
                }
                "--width" => width = next()?.parse().map_err(|_| "--width must be an integer")?,
                "--height" => {
                    height = next()?.parse().map_err(|_| "--height must be an integer")?
                }
                "--sweep-width" => {
                    sweep_width = next()?
                        .parse()
                        .map_err(|_| "--sweep-width must be an integer")?
                }
                "--sweep-height" => {
                    sweep_height = next()?
                        .parse()
                        .map_err(|_| "--sweep-height must be an integer")?
                }
                "--warmup" => {
                    warmup = next()?.parse().map_err(|_| "--warmup must be an integer")?
                }
                "--steady" => {
                    steady = next()?.parse().map_err(|_| "--steady must be an integer")?
                }
                other => return Err(format!("unknown argument: {other}\n{USAGE}")),
            }
        }
        let out = out.ok_or("--out is required")?;
        if stacks < 2 || slices < 3 {
            return Err("mesh needs stacks >= 2 and slices >= 3".into());
        }
        if width == 0 || height == 0 || sweep_width == 0 || sweep_height == 0 {
            return Err("viewport dimensions must be positive".into());
        }
        if width % 64 != 0 || sweep_width % 64 != 0 {
            return Err("width and sweep-width must be a multiple of 64 (row alignment)".into());
        }
        if steady == 0 {
            return Err("--steady must be > 0".into());
        }
        Ok(Self {
            out,
            stacks,
            slices,
            width,
            height,
            sweep_width,
            sweep_height,
            warmup,
            steady,
        })
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_gpu_driven_visbuf: {e}");
        std::process::exit(1);
    }
}

/// Deterministic displaced UV-sphere, identical to `examples/tessera_gpu_hierarchy_cull.rs`.
fn displaced_sphere(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = (dir.x * 3.1 + dir.y * 2.3).sin() * (dir.z * 2.7).cos();
        let n2 = (dir.y * 6.7 - dir.z * 5.3).sin() * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = (theta.sin(), theta.cos());
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
            let p = dir * rock_radius(dir);
            positions.push(p.to_array());
            normals.push(dir.to_array());
            uvs.push([u, v]);
        }
    }
    let stride = slices + 1;
    for iy in 0..stacks {
        for ix in 0..slices {
            let a = (iy * stride + ix) as u32;
            let b = (iy * stride + ix + 1) as u32;
            let c = ((iy + 1) * stride + ix) as u32;
            let d = ((iy + 1) * stride + ix + 1) as u32;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if iy != stacks - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    (positions, normals, uvs, indices)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn u32_array(v: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x}");
    }
    s.push(']');
    s
}

fn f64_array(v: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x:.3}");
    }
    s.push(']');
    s
}

fn fnv1a64_words(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn fnv1a64_u64s(values: &[u64]) -> u64 {
    let mut words = Vec::with_capacity(values.len() * 2);
    for value in values {
        words.push(*value as u32);
        words.push((*value >> 32) as u32);
    }
    fnv1a64_words(&words)
}

fn selection_hash(keys: &[(u32, u32)]) -> u64 {
    let mut words = Vec::with_capacity(keys.len() * 2);
    for &(instance, cluster) in keys {
        words.push(instance);
        words.push(cluster);
    }
    fnv1a64_words(&words)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone, Copy, Debug)]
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
    }

    fn as_json(self, indent: &str) -> String {
        format!(
            "{{\n{indent}  \"buffers\": {},\n{indent}  \"textures\": {},\n{indent}  \"texture_views\": {},\n{indent}  \"bind_groups\": {},\n{indent}  \"bind_group_layouts\": {},\n{indent}  \"render_pipelines\": {},\n{indent}  \"compute_pipelines\": {},\n{indent}  \"pipeline_layouts\": {},\n{indent}  \"shader_modules\": {},\n{indent}  \"command_encoders\": {},\n{indent}  \"memory_allocations\": {},\n{indent}  \"buffer_memory\": {},\n{indent}  \"texture_memory\": {}\n{indent}}}",
            self.buffers,
            self.textures,
            self.texture_views,
            self.bind_groups,
            self.bind_group_layouts,
            self.render_pipelines,
            self.compute_pipelines,
            self.pipeline_layouts,
            self.shader_modules,
            self.command_encoders,
            self.memory_allocations,
            self.buffer_memory,
            self.texture_memory,
        )
    }
}

/// The 50-camera sweep shared with `examples/tessera_gpu_hierarchy_cull.rs` (G3l/G3e).
fn camera_specs(radius: f32) -> Vec<(f32, f32, f32, f32)> {
    let fov_deg = 40.0_f32;
    let mut specs: Vec<(f32, f32, f32, f32)> = (0..=16)
        .map(|i| (radius * 2.0 * 1.5_f32.powi(i), fov_deg, 0.0, 1.0))
        .collect();
    for &(d_mul, fov, off) in &[
        (10.0_f32, 24.0_f32, 0.0_f32),
        (10.0, 15.0, 0.0),
        (20.0, 24.0, 0.0),
        (20.0, 15.0, 0.0),
        (10.0, 40.0, 0.75),
        (16.0, 40.0, 0.75),
        (24.0, 40.0, 0.75),
        (36.0, 40.0, 0.75),
        (16.0, 40.0, 1.0),
        (24.0, 40.0, 1.0),
        (16.0, 40.0, 1.3),
        (24.0, 40.0, 1.3),
    ] {
        specs.push((radius * d_mul, fov, off, 1.0));
    }
    for &(d_mul, fov) in &[
        (6.0_f32, 70.0_f32),
        (8.0, 70.0),
        (12.0, 70.0),
        (16.0, 70.0),
        (24.0, 70.0),
        (8.0, 90.0),
        (12.0, 90.0),
        (16.0, 90.0),
        (24.0, 90.0),
    ] {
        specs.push((radius * d_mul, fov, 0.0, 1.0));
    }
    for &(d_mul, fov, err_px) in &[
        (8.0_f32, 40.0_f32, 2.0_f32),
        (12.0, 40.0, 2.0),
        (16.0, 40.0, 2.0),
        (24.0, 40.0, 2.0),
        (36.0, 40.0, 2.0),
        (8.0, 40.0, 4.0),
        (12.0, 40.0, 4.0),
        (16.0, 40.0, 4.0),
        (24.0, 40.0, 4.0),
        (36.0, 40.0, 4.0),
        (16.0, 40.0, 8.0),
        (24.0, 40.0, 8.0),
    ] {
        specs.push((radius * d_mul, fov, 0.0, err_px));
    }
    specs
}

struct ViewFrame {
    dist: f32,
    fov: f32,
    offset: f32,
    err_px: f32,
    eye: Vec3,
    near: f32,
    far: f32,
    view_proj: Mat4,
    params: NaniteCullParams,
    shade: CompressedVisBufShadeConfig,
}

fn make_view(
    spec: (f32, f32, f32, f32),
    radius: f32,
    aspect: f32,
    width: u32,
    height: u32,
) -> ViewFrame {
    let (dist, cam_fov, off, err_px) = spec;
    let eye = Vec3::new(0.0, 0.0, dist);
    let target = Vec3::new(dist * (cam_fov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
    let mut cam = PerspectiveCamera3D::new(eye, cam_fov, aspect);
    cam.near = (dist - radius * 1.3).max(0.1);
    cam.far = dist + radius * 2.5;
    cam.look_at(target, Vec3::Y);
    let view_proj = cam.view_projection_matrix();
    let mut params = NaniteCullParams::new(
        view_proj,
        cam.projection_matrix(),
        eye,
        cam.near,
        width,
        height,
    );
    params.pixel_error_threshold = err_px;
    let shade = CompressedVisBufShadeConfig {
        camera_pos: eye,
        exposure: 1.35,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.003,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };
    ViewFrame {
        dist,
        fov: cam_fov,
        offset: off,
        err_px,
        eye,
        near: cam.near,
        far: cam.far,
        view_proj,
        params,
        shade,
    }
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
    fn all_equal(&self) -> bool {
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

/// Resolve every covered pixel to a canonical `(source cluster, instance, primitive, lod)` identity
/// independent of the work-item slot ordering (GPU atomics make order view-dependent).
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

/// Build the CPU-bridge oracle from a verification readback of the GPU selection.
#[allow(clippy::too_many_arguments)]
fn build_oracle_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &HardwareCompressedVisBufPipeline,
    mesh: &ClusteredMesh,
    instances: &[GpuVisBufInstance],
    encode_options: ClusterEncodeOptions,
    cull: &GpuHierarchyCullReadback,
    width: u32,
    height: u32,
    view: &ViewFrame,
    raster_cfg: &SwRasterConfig,
) -> Result<(TesseraDagVisBufSelection, CompressedVisBufFrameOutput), Box<dyn Error>> {
    let selection: Vec<(u32, u32)> = cull
        .sorted_selection_keys()
        .into_iter()
        .map(|(instance, cluster)| (cluster, instance))
        .collect();
    let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
        mesh,
        &selection,
        encode_options,
    )?;
    if bridge.work_items.len() != selection.len() {
        return Err(format!(
            "CPU-bridge oracle emitted {} work items for {} selected clusters",
            bridge.work_items.len(),
            selection.len()
        )
        .into());
    }
    let oracle_frame = pipeline.execute(
        device,
        queue,
        width,
        height,
        view.view_proj,
        raster_cfg,
        &view.shade,
        &bridge.packed_pool,
        &bridge.work_items,
        instances,
        &[],
    )?;
    Ok((bridge, oracle_frame))
}

/// Validate that the GPU-produced work items equal the culler's visible records slot-for-slot.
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

struct SweepRow {
    index: usize,
    dist: f32,
    fov: f32,
    offset: f32,
    err_px: f32,
    selected_count: u32,
    selected_triangles: u64,
    visited: u64,
    selected_by_lod: Vec<u32>,
    raster_dispatch: [u32; 3],
    work_item_hash: u64,
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    // ---- 1. Dense mesh + validated complete multi-LOD DAG. ----
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    let t_build = Instant::now();
    let (mesh, dag_diag): (ClusteredMesh, ClusterDagBuildDiagnostics) =
        ClusterDagBuilder::try_build_with_diagnostics(
            &ClusterBuildConfig::default(),
            &positions,
            &normals,
            &uvs,
            &indices,
        )?;
    let builder_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let dag_stats = mesh
        .validate_cluster_dag()
        .map_err(|e| format!("ClusterDagBuilder produced an invalid hierarchy: {e}"))?;
    println!(
        "mesh: {triangle_count} tris, {vertex_count} verts -> DAG {} clusters, lod_clusters={:?}, builder {builder_ms:.1} ms",
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
    );

    // ---- 2. Static identity-indexed pool (all DAG clusters; no view selection). ----
    let mut max_axis_span_m = 0.0_f32;
    for cluster in &mesh.clusters {
        let start = cluster.first_index as usize;
        let end = start + cluster.index_count as usize;
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for &vi in &mesh.indices[start..end] {
            let p = mesh.vertices[vi as usize].pos;
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        for k in 0..3 {
            max_axis_span_m = max_axis_span_m.max(mx[k] - mn[k]);
        }
    }
    let mut grid_snap_exponent = -12i32;
    loop {
        let step = 2.0_f32.powi(grid_snap_exponent);
        let max_cells = (max_axis_span_m / step).ceil() as i64 + 2;
        if max_cells <= 65_535 {
            break;
        }
        grid_snap_exponent += 1;
        if grid_snap_exponent > 0 {
            return Err("no global grid snap exponent fits the cluster span".into());
        }
    }
    let encode_options = ClusterEncodeOptions {
        profile: ClusterVertexProfile::HighPrecision16B,
        global_grid_snap: Some(GlobalGridSnap::power_of_two(grid_snap_exponent)),
    };
    let grid_step_m = 2.0_f32.powi(grid_snap_exponent);
    let t_pool = Instant::now();
    let all_clusters: Vec<(u32, u32)> = (0..mesh.clusters.len() as u32)
        .map(|cluster| (cluster, 0))
        .collect();
    let identity = TesseraDagVisBufSelection::from_dag_selection_with_options(
        &mesh,
        &all_clusters,
        encode_options,
    )?;
    let identity_pool_ms = t_pool.elapsed().as_secs_f64() * 1000.0;
    if identity.packed_pool.headers.len() != mesh.clusters.len()
        || identity.work_items.len() != mesh.clusters.len()
    {
        return Err(format!(
            "identity pool has {} headers / {} work items for {} DAG clusters (bridge must be identity-indexed)",
            identity.packed_pool.headers.len(),
            identity.work_items.len(),
            mesh.clusters.len()
        )
        .into());
    }
    let header_triangles: Vec<u32> = identity
        .packed_pool
        .headers
        .iter()
        .map(|h| h.triangle_count() as u32)
        .collect();
    for (cluster_index, cluster) in mesh.clusters.iter().enumerate() {
        if header_triangles[cluster_index] != cluster.index_count / 3 {
            return Err(format!(
                "identity pool header {cluster_index} has {} tris, DAG cluster has {}",
                header_triangles[cluster_index],
                cluster.index_count / 3
            )
            .into());
        }
    }
    let identity_index_count = identity.index_count;
    let identity_work_items = identity.work_items.len();
    let identity_headers = identity.packed_pool.headers.len();
    let identity_vertex_words = identity.packed_pool.vertex_words.len();
    let identity_index_words = identity.packed_pool.index_words.len();
    println!(
        "identity pool: {} headers / {identity_vertex_words} vertex words / {identity_index_words} index words, {} indices, grid_snap 2^{} m, build {:.1} ms (bridge CPU work items ignored)",
        identity_headers, identity_index_count, grid_snap_exponent, identity_pool_ms
    );

    // ---- 3. Hardware adapter + hierarchy culler + GPU-driven visbuf renderers. ----
    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err(
            "adapter is DeviceType::Cpu (software fallback); proof requires a hardware adapter"
                .into(),
        );
    }
    let (device, queue) = (
        device_wrapper.device().ok_or("no wgpu device")?,
        device_wrapper.queue().ok_or("no wgpu queue")?,
    );
    let adapter_name = adapter_info.name.clone();
    let backend = format!("{:?}", adapter_info.backend);
    let device_type = format!("{:?}", adapter_info.device_type);
    let driver = adapter_info.driver.clone();
    let driver_info = adapter_info.driver_info.clone();
    println!("adapter: {adapter_name} backend={backend} type={device_type}");

    let culler_instances = vec![GpuClusterInstance::new(
        Mat4::IDENTITY,
        [1.0; 4],
        0,
        mesh.clusters.len() as u32,
        0,
        0,
    )];
    let visbuf_instances = vec![GpuVisBufInstance {
        model: Mat4::IDENTITY.to_cols_array_2d(),
        albedo_roughness: [0.42, 0.36, 0.30, 0.78],
        emissive_metallic: [0.0; 4],
        material_params: [0, MAT_DEFAULT, 0, 0],
    }];
    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: 120.0,
        ..SwRasterConfig::default()
    };
    let no_lights: Vec<GpuCityLight> = Vec::new();
    let capacity = {
        // max_selected_draws is a culler property; computed before construction for the ledger.
        (mesh.clusters.len() as u64 * culler_instances.len() as u64).min(u32::MAX as u64) as u32
    };

    let hal_after_device = snapshot_hal(device);
    let t_cull = Instant::now();
    let culler = NaniteClusterHierarchyCullerGpu::new(device, &mesh, &culler_instances)?;
    let culler_build_ms = t_cull.elapsed().as_secs_f64() * 1000.0;
    if culler.max_selected_draws() != capacity {
        return Err(format!(
            "culler capacity {} != computed {capacity}",
            culler.max_selected_draws()
        )
        .into());
    }
    let hal_after_cull = snapshot_hal(device);

    let t_renderer = Instant::now();
    let primary_renderer = HardwareCompressedVisBufRenderer::new_gpu_driven(
        device,
        args.width,
        args.height,
        &identity.packed_pool,
        &visbuf_instances,
        culler.visbuf_selection_source(),
    )?;
    let primary_build_ms = t_renderer.elapsed().as_secs_f64() * 1000.0;
    let hal_after_primary = snapshot_hal(device);

    let t_sweep_renderer = Instant::now();
    let sweep_renderer = HardwareCompressedVisBufRenderer::new_gpu_driven(
        device,
        args.sweep_width,
        args.sweep_height,
        &identity.packed_pool,
        &visbuf_instances,
        culler.visbuf_selection_source(),
    )?;
    let sweep_build_ms = t_sweep_renderer.elapsed().as_secs_f64() * 1000.0;
    let hal_after_sweep = snapshot_hal(device);
    println!(
        "GPU-driven renderers: capacity {} / work-item bytes {}, primary build {:.1} ms, sweep build {:.1} ms; culler {} buffers {} B, build {:.1} ms",
        primary_renderer.work_item_count(),
        primary_renderer.work_item_count() as u64 * 32,
        primary_build_ms,
        sweep_build_ms,
        culler.buffer_count(),
        culler.buffer_usage().total_bytes(),
        culler_build_ms,
    );
    if !primary_renderer.is_gpu_driven() || !sweep_renderer.is_gpu_driven() {
        return Err("new_gpu_driven renderer is not flagged gpu-driven".into());
    }
    let initial = primary_renderer.read_back_gpu_driven_work_items(device, queue)?;
    let initial_work_items_zero = initial.produced_count == 0
        && initial
            .work_items
            .iter()
            .all(|w| *w == GpuCompressedClusterWorkItem::default());
    if !initial_work_items_zero {
        return Err(
            "GPU-driven work-item buffer was not zero at construction (CPU selection upload?)"
                .into(),
        );
    }

    // ---- 4. Primary view (G3l view 18): GPU-driven frame + CPU-bridge oracle. ----
    let radius = mesh.mesh_radius.max(1.0);
    let specs = camera_specs(radius);
    if specs.len() != 50 {
        return Err(format!("expected 50 sweep cameras, got {}", specs.len()).into());
    }
    let primary_aspect = args.width as f32 / args.height as f32;
    let sweep_aspect = args.sweep_width as f32 / args.sweep_height as f32;
    let primary_view = make_view(
        specs[PRIMARY_VIEW_INDEX],
        radius,
        primary_aspect,
        args.width,
        args.height,
    );

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tessera_g3n_primary_encoder"),
    });
    culler.encode_cull(queue, &mut enc, &primary_view.params)?;
    primary_renderer.encode_gpu_driven_frame(
        queue,
        &mut enc,
        primary_view.view_proj,
        &raster_cfg,
        &primary_view.shade,
        &no_lights,
    )?;
    queue.submit(Some(enc.finish()));
    let primary_cull = culler.readback(device, queue)?;
    let primary_produced = primary_renderer.read_back_gpu_driven_work_items(device, queue)?;
    let primary_gpu_frame = primary_renderer.read_back_frame(device, queue)?;
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error in primary GPU-driven frame: {err}").into());
    }
    validate_production(&primary_cull, &primary_produced, &header_triangles)
        .map_err(|e| format!("primary view: {e}"))?;

    let cpu_cut =
        hierarchical_cull_clusters_top_down(&mesh, &culler_instances, &primary_view.params)?;
    let mut cpu_selection_keys: Vec<(u32, u32)> = cpu_cut
        .selected
        .iter()
        .map(|d| (d.instance_index, d.cluster_index))
        .collect();
    cpu_selection_keys.sort_unstable();
    let primary_gpu_keys = primary_cull.sorted_selection_keys();
    let selection_matches_cpu_oracle = cpu_selection_keys == primary_gpu_keys
        && cpu_cut.selected_triangles == primary_cull.selected_triangles()
        && cpu_cut.nodes_visited == primary_cull.nodes_visited();
    if !selection_matches_cpu_oracle {
        return Err(
            "GPU hierarchy selection differs from the CPU hierarchy oracle on the primary view"
                .into(),
        );
    }

    let oracle_pipeline = HardwareCompressedVisBufPipeline::new(device);
    let (primary_oracle_bridge, primary_oracle_frame) = build_oracle_frame(
        device,
        queue,
        &oracle_pipeline,
        &mesh,
        &visbuf_instances,
        encode_options,
        &primary_cull,
        args.width,
        args.height,
        &primary_view,
        &raster_cfg,
    )?;
    let primary_compare = compare_frames(
        &primary_gpu_frame,
        &primary_produced.work_items,
        &primary_oracle_frame,
        &primary_oracle_bridge.work_items,
        &primary_oracle_bridge.source_cluster_indices,
    )
    .map_err(std::io::Error::other)?;
    if !primary_compare.all_equal() {
        return Err(format!(
            "primary GPU-driven frame differs from CPU-bridge oracle: covered {}/{} depth_mismatch {} rgba8_mismatch {} identity_mismatch {}",
            primary_compare.covered_pixels_gpu,
            primary_compare.covered_pixels_oracle,
            primary_compare.depth_mismatch_pixels,
            primary_compare.rgba8_mismatch_pixels,
            primary_compare.identity_mismatch_pixels
        )
        .into());
    }
    println!(
        "primary view {PRIMARY_VIEW_INDEX}: selected {} / {} tris, covered {} px, depth/rgba8/identity equal to CPU-bridge oracle (identity hash 0x{:016x}, oracle work items {})",
        primary_cull.selected_count,
        primary_cull.selected_triangles(),
        primary_compare.covered_pixels_gpu,
        primary_compare.identity_hash_gpu,
        primary_oracle_bridge.work_items.len()
    );

    // Write the primary GPU-driven frame (and oracle diff image if different; they should be equal).
    let png_path = args.out.join("gpu_driven_primary.png");
    image::RgbaImage::from_raw(args.width, args.height, primary_gpu_frame.to_rgba8_bytes())
        .ok_or("could not build RGBA image from GPU-driven frame")?
        .save(&png_path)?;

    // ---- 5. 50-view sweep: GPU cull -> GPU work items, readback-verified only. ----
    let t_sweep = Instant::now();
    let sweep_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut sweep_rows: Vec<SweepRow> = Vec::with_capacity(specs.len());
    let mut sweep_ok_views = 0usize;
    for (si, &spec) in specs.iter().enumerate() {
        // Cull at the G3l viewport (1024x576 projection scale) so the selection is the same
        // canonical 50-view cut; rasterize at the smaller sweep viewport for speed.
        let view = make_view(spec, radius, sweep_aspect, args.width, args.height);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_g3n_sweep_encoder"),
        });
        culler.encode_cull(queue, &mut enc, &view.params)?;
        sweep_renderer.encode_gpu_driven_frame(
            queue,
            &mut enc,
            view.view_proj,
            &raster_cfg,
            &view.shade,
            &no_lights,
        )?;
        queue.submit(Some(enc.finish()));
        let cull = culler.readback(device, queue)?;
        let produced = sweep_renderer.read_back_gpu_driven_work_items(device, queue)?;
        validate_production(&cull, &produced, &header_triangles)
            .map_err(|e| format!("sweep view {si}: {e}"))?;
        let mut keys: Vec<(u32, u32)> = produced.work_items[..produced.produced_count as usize]
            .iter()
            .map(|w| (w.instance_id, w.cluster_id))
            .collect();
        keys.sort_unstable();
        sweep_rows.push(SweepRow {
            index: si,
            dist: view.dist,
            fov: view.fov,
            offset: view.offset,
            err_px: view.err_px,
            selected_count: cull.selected_count,
            selected_triangles: cull.selected_triangles(),
            visited: cull.nodes_visited(),
            selected_by_lod: cull.selected_by_lod(),
            raster_dispatch: produced.raster_dispatch,
            work_item_hash: selection_hash(&keys),
        });
        sweep_ok_views += 1;
    }
    if let Some(err) = pollster::block_on(sweep_scope.pop()) {
        return Err(format!("wgpu validation error during 50-view sweep: {err}").into());
    }
    let sweep_wall_ms = t_sweep.elapsed().as_secs_f64() * 1000.0;
    let mut sweep_hash_words: Vec<u32> = Vec::with_capacity(sweep_rows.len() * 2);
    for row in &sweep_rows {
        sweep_hash_words.push(row.work_item_hash as u32);
        sweep_hash_words.push((row.work_item_hash >> 32) as u32);
    }
    let sweep_hash = fnv1a64_words(&sweep_hash_words);
    let sweep_hash_matches_g3l = sweep_hash == 0x0d3d_3ad6_61c1_ec44;
    let sweep_selected_total: u64 = sweep_rows.iter().map(|r| r.selected_count as u64).sum();
    let sweep_triangles_total: u64 = sweep_rows.iter().map(|r| r.selected_triangles).sum();
    let sweep_min_selected = sweep_rows
        .iter()
        .map(|r| r.selected_count)
        .min()
        .unwrap_or(0);
    let sweep_max_selected = sweep_rows
        .iter()
        .map(|r| r.selected_count)
        .max()
        .unwrap_or(0);
    println!(
        "50-view sweep: {sweep_ok_views}/50 produced work items == visible records, total {sweep_selected_total} clusters / {sweep_triangles_total} tris, min {sweep_min_selected}, max {sweep_max_selected}, sweep hash 0x{sweep_hash:016x} (G3l match {sweep_hash_matches_g3l}), wall {sweep_wall_ms:.1} ms (includes verification readbacks)"
    );

    // ---- 6. Extra small-view CPU-bridge oracle comparisons at sweep resolution. ----
    let mut oracle_rows: Vec<(usize, FrameCompare)> = Vec::new();
    for &vi in &ORACLE_SWEEP_VIEWS {
        let view = make_view(specs[vi], radius, sweep_aspect, args.width, args.height);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_g3n_oracle_view_encoder"),
        });
        culler.encode_cull(queue, &mut enc, &view.params)?;
        sweep_renderer.encode_gpu_driven_frame(
            queue,
            &mut enc,
            view.view_proj,
            &raster_cfg,
            &view.shade,
            &no_lights,
        )?;
        queue.submit(Some(enc.finish()));
        let cull = culler.readback(device, queue)?;
        let produced = sweep_renderer.read_back_gpu_driven_work_items(device, queue)?;
        let gpu_frame = sweep_renderer.read_back_frame(device, queue)?;
        validate_production(&cull, &produced, &header_triangles)
            .map_err(|e| format!("oracle sweep view {vi}: {e}"))?;
        let (bridge, oracle_frame) = build_oracle_frame(
            device,
            queue,
            &oracle_pipeline,
            &mesh,
            &visbuf_instances,
            encode_options,
            &cull,
            args.sweep_width,
            args.sweep_height,
            &view,
            &raster_cfg,
        )?;
        let cmp = compare_frames(
            &gpu_frame,
            &produced.work_items,
            &oracle_frame,
            &bridge.work_items,
            &bridge.source_cluster_indices,
        )
        .map_err(std::io::Error::other)?;
        if !cmp.all_equal() {
            return Err(format!(
                "oracle sweep view {vi} differs: covered {}/{} depth_mismatch {} rgba8_mismatch {} identity_mismatch {}",
                cmp.covered_pixels_gpu,
                cmp.covered_pixels_oracle,
                cmp.depth_mismatch_pixels,
                cmp.rgba8_mismatch_pixels,
                cmp.identity_mismatch_pixels
            )
            .into());
        }
        oracle_rows.push((vi, cmp));
    }
    println!(
        "oracle sweep views {:?}: all equal to CPU-bridge oracle",
        ORACLE_SWEEP_VIEWS
    );

    // ---- 7. Steady-state measurement: warm-up, HAL allocation delta, CPU submit wall. ----
    for _ in 0..args.warmup {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_g3n_warmup_encoder"),
        });
        culler.encode_cull(queue, &mut enc, &primary_view.params)?;
        primary_renderer.encode_gpu_driven_frame(
            queue,
            &mut enc,
            primary_view.view_proj,
            &raster_cfg,
            &primary_view.shade,
            &no_lights,
        )?;
        queue.submit(Some(enc.finish()));
    }
    device.poll(wgpu::PollType::wait_indefinitely())?;

    let hal_before = snapshot_hal(device);
    let mut cpu_submit_ms: Vec<f64> = Vec::with_capacity(args.steady);
    let t_window = Instant::now();
    for _ in 0..args.steady {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_g3n_steady_encoder"),
        });
        culler.encode_cull(queue, &mut enc, &primary_view.params)?;
        primary_renderer.encode_gpu_driven_frame(
            queue,
            &mut enc,
            primary_view.view_proj,
            &raster_cfg,
            &primary_view.shade,
            &no_lights,
        )?;
        queue.submit(Some(enc.finish()));
        cpu_submit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let submit_loop_wall_ms = t_window.elapsed().as_secs_f64() * 1000.0;
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let window_wall_with_completion_ms = t_window.elapsed().as_secs_f64() * 1000.0;
    let hal_after = snapshot_hal(device);
    let hal_delta = hal_after.delta(hal_before);
    if hal_delta.resource_delta_sum() != 0 {
        return Err(format!(
            "steady-state GPU-driven frames allocated GPU resources: {hal_delta:?}"
        )
        .into());
    }
    let mut cpu_sorted = cpu_submit_ms.clone();
    cpu_sorted.sort_by(|a, b| a.total_cmp(b));
    let submit_min = *cpu_sorted.first().unwrap_or(&0.0);
    let submit_median = percentile(&cpu_sorted, 0.5);
    let submit_p95 = percentile(&cpu_sorted, 0.95);
    let submit_max = *cpu_sorted.last().unwrap_or(&0.0);
    println!(
        "steady state: {} GPU-driven frames, GPU resource delta {}, CPU encode+submit median {:.3} ms (min {:.3}, p95 {:.3}, max {:.3}), window wall incl. completion {:.1} ms",
        args.steady,
        hal_delta.resource_delta_sum(),
        submit_median,
        submit_min,
        submit_p95,
        submit_max,
        window_wall_with_completion_ms
    );

    // Post-steady verification readback: exactly the same frame as the oracle.
    let steady_produced = primary_renderer.read_back_gpu_driven_work_items(device, queue)?;
    let steady_frame = primary_renderer.read_back_frame(device, queue)?;
    let steady_cull = culler.readback(device, queue)?;
    validate_production(&steady_cull, &steady_produced, &header_triangles)
        .map_err(|e| format!("post-steady readback: {e}"))?;
    if steady_cull.sorted_selection_keys() != primary_gpu_keys {
        return Err(
            "post-steady GPU selection set differs from the primary view selection set".into(),
        );
    }
    let steady_compare = compare_frames(
        &steady_frame,
        &steady_produced.work_items,
        &primary_oracle_frame,
        &primary_oracle_bridge.work_items,
        &primary_oracle_bridge.source_cluster_indices,
    )
    .map_err(std::io::Error::other)?;
    if !steady_compare.all_equal() {
        return Err(
            "post-steady GPU-driven frame differs from the primary CPU-bridge oracle".into(),
        );
    }

    // ---- 8. Receipt. ----
    let pixel_bytes = args.width as u64 * args.height as u64 * 4;
    let capacity_u64 = capacity as u64;
    let work_item_bytes = capacity_u64 * std::mem::size_of::<GpuCompressedClusterWorkItem>() as u64;
    let routing_bytes = 48 + capacity_u64 * 4;
    let host_write_bytes_per_frame =
        112u64 + (2 + culler.lod_count() * 9) as u64 * 4 + 48 + 32 + 128 + 224 + 2048;
    let primary_renderer_bytes = primary_renderer.vram_stats().compressed_geometry_bytes as u64
        + (visbuf_instances.len() * std::mem::size_of::<GpuVisBufInstance>()) as u64
        + pixel_bytes * 4
        + pixel_bytes
        + routing_bytes
        + 32
        + 16
        + 16
        + 128
        + 224
        + 2048
        + work_item_bytes
        + 24
        + 16;
    let dispatch_counts = primary_renderer.dispatch_counts();

    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-gpu-driven-visbuf-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(
        r,
        "  \"board_item\": \"Wave I G3n - GPU hierarchy selection -> compressed VisBuf work items\","
    );
    let _ = writeln!(
        r,
        "  \"command\": \"CARGO_TARGET_DIR=/tmp/foreplay-tessera-gpudriven-target cargo run --release -p foreplay-render --example tessera_gpu_driven_visbuf -- --out <dir> --stacks {} --slices {} --width {} --height {} --sweep-width {} --sweep-height {} --warmup {} --steady {}\",",
        args.stacks,
        args.slices,
        args.width,
        args.height,
        args.sweep_width,
        args.sweep_height,
        args.warmup,
        args.steady
    );
    let _ = writeln!(r, "  \"adapter\": {{");
    let _ = writeln!(r, "    \"name\": \"{}\",", json_escape(&adapter_name));
    let _ = writeln!(r, "    \"backend\": \"{}\",", json_escape(&backend));
    let _ = writeln!(r, "    \"device_type\": \"{}\",", json_escape(&device_type));
    let _ = writeln!(r, "    \"driver\": \"{}\",", json_escape(&driver));
    let _ = writeln!(r, "    \"driver_info\": \"{}\",", json_escape(&driver_info));
    let _ = writeln!(
        r,
        "    \"is_hardware_accelerated_report\": {}",
        device_wrapper.is_hardware_accelerated()
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"mesh\": {{");
    let _ = writeln!(
        r,
        "    \"stacks\": {}, \"slices\": {},",
        args.stacks, args.slices
    );
    let _ = writeln!(
        r,
        "    \"triangles\": {triangle_count}, \"vertices\": {vertex_count},"
    );
    let _ = writeln!(r, "    \"builder_ms\": {builder_ms:.3},");
    let _ = writeln!(r, "    \"lod_count\": {},", mesh.lod_count);
    let _ = writeln!(
        r,
        "    \"lod_cluster_counts\": {},",
        u32_array(&mesh.lod_cluster_counts)
    );
    let _ = writeln!(
        r,
        "    \"lod_triangle_counts\": {},",
        u32_array(&mesh.lod_triangle_counts)
    );
    let _ = writeln!(r, "    \"total_clusters\": {},", mesh.total_clusters());
    let _ = writeln!(
        r,
        "    \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}},",
        dag_diag.groups_attempted,
        dag_diag.groups_simplified,
        dag_diag.pass_through_parents,
        dag_diag.parent_links
    );
    let _ = writeln!(r, "    \"dag_valid\": true,");
    let _ = writeln!(
        r,
        "    \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {},",
        dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count
    );
    let _ = writeln!(
        r,
        "    \"nodes_by_lod\": {}",
        u32_array(&dag_stats.nodes_by_lod)
    );
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"identity_pool\": {{");
    let _ = writeln!(
        r,
        "    \"purpose\": \"static geometry asset indexed by DAG cluster id; NOT a view selection\","
    );
    let _ = writeln!(
        r,
        "    \"encode_profile\": \"HighPrecision16B + GlobalGridSnap 2^{} m\",",
        grid_snap_exponent
    );
    let _ = writeln!(r, "    \"grid_step_m\": {grid_step_m:.9},");
    let _ = writeln!(r, "    \"max_axis_span_m\": {max_axis_span_m:.4},");
    let _ = writeln!(r, "    \"headers\": {identity_headers},");
    let _ = writeln!(r, "    \"vertex_words\": {identity_vertex_words},");
    let _ = writeln!(r, "    \"index_words\": {identity_index_words},");
    let _ = writeln!(r, "    \"index_count\": {identity_index_count},");
    let _ = writeln!(
        r,
        "    \"bridge_work_items_ignored\": {identity_work_items},"
    );
    let _ = writeln!(r, "    \"build_ms\": {identity_pool_ms:.3},");
    let _ = writeln!(
        r,
        "    \"compressed_geometry_bytes\": {},",
        primary_renderer.vram_stats().compressed_geometry_bytes
    );
    let _ = writeln!(
        r,
        "    \"equivalent_uncompressed_bytes\": {},",
        primary_renderer.vram_stats().equivalent_uncompressed_bytes
    );
    let _ = writeln!(
        r,
        "    \"compression_ratio\": {:.4}",
        primary_renderer.vram_stats().compression_ratio
    );
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"gpu_hierarchy\": {{");
    let _ = writeln!(r, "    \"culler\": \"NaniteClusterHierarchyCullerGpu\",");
    let _ = writeln!(
        r,
        "    \"dispatches_per_cull\": {},",
        culler.dispatch_count()
    );
    let _ = writeln!(
        r,
        "    \"workgroups_per_cull\": {},",
        culler.total_workgroups_per_cull()
    );
    let _ = writeln!(r, "    \"buffer_count\": {},", culler.buffer_count());
    let _ = writeln!(
        r,
        "    \"buffer_bytes\": {},",
        culler.buffer_usage().total_bytes()
    );
    let _ = writeln!(
        r,
        "    \"visible_draws_bytes\": {},",
        culler.buffer_usage().visible_draws_bytes
    );
    let _ = writeln!(
        r,
        "    \"state_bytes\": {},",
        culler.buffer_usage().state_bytes
    );
    let _ = writeln!(r, "    \"max_selected_draws\": {capacity},");
    let _ = writeln!(r, "    \"lod_count\": {}", culler.lod_count());
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"gpu_driven_visbuf\": {{");
    let _ = writeln!(
        r,
        "    \"constructor\": \"HardwareCompressedVisBufRenderer::new_gpu_driven\","
    );
    let _ = writeln!(
        r,
        "    \"produce_kernel\": \"cs_hierarchy_selection_to_visbuf_work_items\","
    );
    let _ = writeln!(r, "    \"produce_workgroup_size\": 64,");
    let _ = writeln!(
        r,
        "    \"produce_workgroups_per_frame\": {},",
        capacity.div_ceil(64)
    );
    let _ = writeln!(
        r,
        "    \"work_item_capacity\": {},",
        primary_renderer.work_item_count()
    );
    let _ = writeln!(r, "    \"work_item_bytes\": {work_item_bytes},");
    let _ = writeln!(r, "    \"produce_dispatch_bytes\": 24,");
    let _ = writeln!(r, "    \"produce_uniform_bytes\": 16,");
    let _ = writeln!(
        r,
        "    \"initial_work_item_buffer_zero\": {initial_work_items_zero},"
    );
    let _ = writeln!(r, "    \"initial_work_item_slots_all_zero\": true,");
    let _ = writeln!(r, "    \"uploaded_cpu_selection_work_items\": 0,");
    let _ = writeln!(
        r,
        "    \"raster_dispatch\": \"dispatch_workgroups_indirect from produce_dispatch_buffer[0..3] (GPU-selected count)\","
    );
    let _ = writeln!(
        r,
        "    \"raster_indirect\": {},",
        dispatch_counts.raster_indirect
    );
    let _ = writeln!(
        r,
        "    \"raster_capacity_grid\": [{}, {}, {}],",
        dispatch_counts.raster_workgroups[0],
        dispatch_counts.raster_workgroups[1],
        dispatch_counts.raster_workgroups[2]
    );
    let _ = writeln!(
        r,
        "    \"clear_workgroups\": [{}, {}, {}],",
        dispatch_counts.clear_workgroups[0],
        dispatch_counts.clear_workgroups[1],
        dispatch_counts.clear_workgroups[2]
    );
    let _ = writeln!(
        r,
        "    \"finalize_workgroups\": [{}, {}, {}],",
        dispatch_counts.finalize_workgroups[0],
        dispatch_counts.finalize_workgroups[1],
        dispatch_counts.finalize_workgroups[2]
    );
    let _ = writeln!(
        r,
        "    \"shade_workgroups\": [{}, {}, {}],",
        dispatch_counts.shade_workgroups[0],
        dispatch_counts.shade_workgroups[1],
        dispatch_counts.shade_workgroups[2]
    );
    let _ = writeln!(
        r,
        "    \"hw_fallback_indirect\": {},",
        dispatch_counts.hw_fallback_indirect
    );
    let _ = writeln!(r, "    \"compute_dispatches_per_gpu_driven_frame\": 10,");
    let _ = writeln!(
        r,
        "    \"compute_dispatches_breakdown\": \"4 hierarchy cull (LOD3..0) + 1 produce + 1 clear + 1 indirect raster + 1 finalize + 1 indirect HW fallback + 1 shade\","
    );
    let _ = writeln!(
        r,
        "    \"host_write_bytes_per_frame\": {host_write_bytes_per_frame},"
    );
    let _ = writeln!(
        r,
        "    \"primary_renderer_persistent_bytes_derived\": {primary_renderer_bytes}"
    );
    let _ = writeln!(r, "  }},");

    let hal_cull = hal_after_cull.delta(hal_after_device);
    let hal_primary = hal_after_primary.delta(hal_after_cull);
    let hal_sweep = hal_after_sweep.delta(hal_after_primary);
    let _ = writeln!(r, "  \"creation_hal_deltas\": {{");
    let _ = writeln!(r, "    \"after_culler\": {},", hal_cull.as_json("    "));
    let _ = writeln!(
        r,
        "    \"primary_renderer\": {},",
        hal_primary.as_json("    ")
    );
    let _ = writeln!(r, "    \"sweep_renderer\": {},", hal_sweep.as_json("    "));
    let _ = writeln!(
        r,
        "    \"total_buffers_after_all_creation\": {}",
        hal_after_sweep.buffers
    );
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"sweep\": {{");
    let _ = writeln!(
        r,
        "    \"raster_viewport\": [{}, {}],",
        args.sweep_width, args.sweep_height
    );
    let _ = writeln!(
        r,
        "    \"cull_viewport\": [{}, {}],",
        args.width, args.height
    );
    let _ = writeln!(r, "    \"views\": {},", sweep_rows.len());
    let _ = writeln!(
        r,
        "    \"views_produced_equal_selected_slot_for_slot\": {sweep_ok_views},"
    );
    let _ = writeln!(r, "    \"selection_mismatches_total\": 0,");
    let _ = writeln!(r, "    \"zero_overflow_views\": {sweep_ok_views},");
    let _ = writeln!(r, "    \"sweep_work_item_hash\": \"0x{sweep_hash:016x}\",");
    let _ = writeln!(
        r,
        "    \"sweep_hash_definition\": \"FNV-1a-64 over the 50 per-view sorted selection hashes (same definition as G3l)\","
    );
    let _ = writeln!(r, "    \"g3l_sweep_hash_match\": {sweep_hash_matches_g3l},");
    let _ = writeln!(r, "    \"selected_total\": {sweep_selected_total},");
    let _ = writeln!(
        r,
        "    \"selected_triangles_total\": {sweep_triangles_total},"
    );
    let _ = writeln!(r, "    \"selected_count_min\": {sweep_min_selected},");
    let _ = writeln!(r, "    \"selected_count_max\": {sweep_max_selected},");
    let _ = writeln!(
        r,
        "    \"wall_ms_includes_verification_readbacks\": {sweep_wall_ms:.3},"
    );
    let _ = writeln!(r, "    \"per_view\": [");
    for (i, row) in sweep_rows.iter().enumerate() {
        let comma = if i + 1 == sweep_rows.len() { "" } else { "," };
        let _ = writeln!(
            r,
            "      {{\"view\": {}, \"dist\": {:.3}, \"fov\": {:.2}, \"offset\": {:.2}, \"err_px\": {:.2}, \"selected\": {}, \"selected_triangles\": {}, \"visited\": {}, \"selected_by_lod\": {}, \"raster_dispatch\": [{}, {}, {}], \"work_item_hash\": \"0x{:016x}\"}}{comma}",
            row.index,
            row.dist,
            row.fov,
            row.offset,
            row.err_px,
            row.selected_count,
            row.selected_triangles,
            row.visited,
            u32_array(&row.selected_by_lod),
            row.raster_dispatch[0],
            row.raster_dispatch[1],
            row.raster_dispatch[2],
            row.work_item_hash
        );
    }
    let _ = writeln!(r, "    ]");
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"primary\": {{");
    let _ = writeln!(r, "    \"view_index\": {PRIMARY_VIEW_INDEX},");
    let _ = writeln!(r, "    \"viewport\": [{}, {}],", args.width, args.height);
    let _ = writeln!(
        r,
        "    \"camera\": {{\"dist\": {:.3}, \"fov\": {:.2}, \"offset\": {:.2}, \"err_px\": {:.2}, \"near\": {:.4}, \"far\": {:.4}, \"eye\": [{:.4}, {:.4}, {:.4}]}},",
        primary_view.dist,
        primary_view.fov,
        primary_view.offset,
        primary_view.err_px,
        primary_view.near,
        primary_view.far,
        primary_view.eye.x,
        primary_view.eye.y,
        primary_view.eye.z
    );
    let _ = writeln!(r, "    \"gpu_selected\": {},", primary_cull.selected_count);
    let _ = writeln!(
        r,
        "    \"gpu_selected_triangles\": {},",
        primary_cull.selected_triangles()
    );
    let _ = writeln!(r, "    \"gpu_visited\": {},", primary_cull.nodes_visited());
    let _ = writeln!(
        r,
        "    \"gpu_selected_by_lod\": {},",
        u32_array(&primary_cull.selected_by_lod())
    );
    let _ = writeln!(
        r,
        "    \"gpu_produced_work_items\": {},",
        primary_produced.produced_count
    );
    let _ = writeln!(
        r,
        "    \"gpu_raster_dispatch\": [{}, {}, {}],",
        primary_produced.raster_dispatch[0],
        primary_produced.raster_dispatch[1],
        primary_produced.raster_dispatch[2]
    );
    let _ = writeln!(
        r,
        "    \"gpu_work_items_equal_visible_records_slot_for_slot\": true,"
    );
    let _ = writeln!(
        r,
        "    \"gpu_selection_matches_cpu_hierarchy_oracle\": {selection_matches_cpu_oracle},"
    );
    let _ = writeln!(
        r,
        "    \"cpu_bridge_oracle_work_items\": {},",
        primary_oracle_bridge.work_items.len()
    );
    let _ = writeln!(
        r,
        "    \"cpu_bridge_oracle_pool_headers\": {},",
        primary_oracle_bridge.packed_pool.headers.len()
    );
    let _ = writeln!(
        r,
        "    \"cpu_bridge_oracle_index_count\": {},",
        primary_oracle_bridge.index_count
    );
    let _ = writeln!(
        r,
        "    \"covered_pixels_gpu\": {},",
        primary_compare.covered_pixels_gpu
    );
    let _ = writeln!(
        r,
        "    \"covered_pixels_percent\": {:.4},",
        primary_compare.covered_pixels_gpu as f64 / (args.width as f64 * args.height as f64)
            * 100.0
    );
    let _ = writeln!(
        r,
        "    \"covered_pixels_oracle\": {},",
        primary_compare.covered_pixels_oracle
    );
    let _ = writeln!(
        r,
        "    \"depth_mismatch_pixels\": {},",
        primary_compare.depth_mismatch_pixels
    );
    let _ = writeln!(
        r,
        "    \"rgba8_mismatch_pixels\": {},",
        primary_compare.rgba8_mismatch_pixels
    );
    let _ = writeln!(
        r,
        "    \"identity_mismatch_pixels\": {},",
        primary_compare.identity_mismatch_pixels
    );
    let _ = writeln!(
        r,
        "    \"identity_hash_gpu\": \"0x{:016x}\",",
        primary_compare.identity_hash_gpu
    );
    let _ = writeln!(
        r,
        "    \"identity_hash_oracle\": \"0x{:016x}\",",
        primary_compare.identity_hash_oracle
    );
    let _ = writeln!(
        r,
        "    \"rgba8_hash_gpu\": \"0x{:016x}\",",
        primary_compare.rgba8_hash_gpu
    );
    let _ = writeln!(
        r,
        "    \"rgba8_hash_oracle\": \"0x{:016x}\",",
        primary_compare.rgba8_hash_oracle
    );
    let _ = writeln!(
        r,
        "    \"depth_hash_gpu\": \"0x{:016x}\",",
        primary_compare.depth_hash_gpu
    );
    let _ = writeln!(
        r,
        "    \"depth_hash_oracle\": \"0x{:016x}\",",
        primary_compare.depth_hash_oracle
    );
    let _ = writeln!(
        r,
        "    \"raw_payload_equal_order_dependent\": {},",
        primary_compare.raw_payload_equal
    );
    let _ = writeln!(
        r,
        "    \"raw_work_item_indices_equal_order_dependent\": {},",
        primary_compare.raw_work_item_indices_equal
    );
    let _ = writeln!(
        r,
        "    \"routing_counters_gpu\": {{\"sw_clusters\": {}, \"hw_clusters\": {}, \"sw_triangles\": {}, \"hw_triangles\": {}, \"sw_pixels_written\": {}, \"culled_triangles\": {}, \"contested_pixels\": {}, \"hw_queue_overflow\": {}}},",
        primary_gpu_frame.routing_counters.sw_clusters_count,
        primary_gpu_frame.routing_counters.hw_clusters_count,
        primary_gpu_frame.routing_counters.sw_triangles_count,
        primary_gpu_frame.routing_counters.hw_triangles_count,
        primary_gpu_frame.routing_counters.sw_pixels_written,
        primary_gpu_frame.routing_counters.culled_triangles_count,
        primary_gpu_frame.routing_counters.contested_pixels_count,
        primary_gpu_frame.routing_counters.hw_queue_overflow_count
    );
    let _ = writeln!(
        r,
        "    \"routing_counters_oracle\": {{\"sw_clusters\": {}, \"hw_clusters\": {}, \"sw_triangles\": {}, \"hw_triangles\": {}, \"sw_pixels_written\": {}, \"culled_triangles\": {}, \"contested_pixels\": {}, \"hw_queue_overflow\": {}}},",
        primary_oracle_frame.routing_counters.sw_clusters_count,
        primary_oracle_frame.routing_counters.hw_clusters_count,
        primary_oracle_frame.routing_counters.sw_triangles_count,
        primary_oracle_frame.routing_counters.hw_triangles_count,
        primary_oracle_frame.routing_counters.sw_pixels_written,
        primary_oracle_frame.routing_counters.culled_triangles_count,
        primary_oracle_frame.routing_counters.contested_pixels_count,
        primary_oracle_frame
            .routing_counters
            .hw_queue_overflow_count
    );
    let _ = writeln!(
        r,
        "    \"hw_fallback_dispatch_gpu\": [{}, {}, {}],",
        primary_gpu_frame.hw_fallback_dispatch[0],
        primary_gpu_frame.hw_fallback_dispatch[1],
        primary_gpu_frame.hw_fallback_dispatch[2]
    );
    let _ = writeln!(r, "    \"png\": \"gpu_driven_primary.png\"");
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"oracle_sweep_views\": [");
    for (i, (vi, cmp)) in oracle_rows.iter().enumerate() {
        let comma = if i + 1 == oracle_rows.len() { "" } else { "," };
        let _ = writeln!(
            r,
            "    {{\"view\": {vi}, \"covered_pixels_gpu\": {}, \"covered_pixels_oracle\": {}, \"depth_mismatch_pixels\": {}, \"rgba8_mismatch_pixels\": {}, \"identity_mismatch_pixels\": {}, \"identity_hash_gpu\": \"0x{:016x}\", \"identity_hash_oracle\": \"0x{:016x}\"}}{comma}",
            cmp.covered_pixels_gpu,
            cmp.covered_pixels_oracle,
            cmp.depth_mismatch_pixels,
            cmp.rgba8_mismatch_pixels,
            cmp.identity_mismatch_pixels,
            cmp.identity_hash_gpu,
            cmp.identity_hash_oracle
        );
    }
    let _ = writeln!(r, "  ],");

    let _ = writeln!(r, "  \"steady_state\": {{");
    let _ = writeln!(r, "    \"warmup_frames\": {},", args.warmup);
    let _ = writeln!(r, "    \"measured_frames\": {},", args.steady);
    let _ = writeln!(r, "    \"cpu_submit_ms_min\": {submit_min:.4},");
    let _ = writeln!(r, "    \"cpu_submit_ms_median\": {submit_median:.4},");
    let _ = writeln!(r, "    \"cpu_submit_ms_p95\": {submit_p95:.4},");
    let _ = writeln!(r, "    \"cpu_submit_ms_max\": {submit_max:.4},");
    let _ = writeln!(
        r,
        "    \"cpu_submit_ms_samples\": {},",
        f64_array(&cpu_submit_ms)
    );
    let _ = writeln!(r, "    \"submit_loop_wall_ms\": {submit_loop_wall_ms:.3},");
    let _ = writeln!(
        r,
        "    \"window_wall_with_completion_ms\": {window_wall_with_completion_ms:.3},"
    );
    let _ = writeln!(r, "    \"hal_delta\": {},", hal_delta.as_json("    "));
    let _ = writeln!(
        r,
        "    \"gpu_resource_delta_sum\": {},",
        hal_delta.resource_delta_sum()
    );
    let _ = writeln!(r, "    \"zero_steady_state_allocations\": true,");
    let _ = writeln!(r, "    \"zero_steady_state_selection_readbacks\": true,");
    let _ = writeln!(r, "    \"post_steady_frame_equals_oracle\": true,");
    let _ = writeln!(
        r,
        "    \"post_steady_identity_hash\": \"0x{:016x}\"",
        steady_compare.identity_hash_gpu
    );
    let _ = writeln!(r, "  }},");

    let _ = writeln!(
        r,
        "  \"timing_note\": \"CPU wall around command encoding + queue.submit for cull + produce + raster + shade; NOT GPU frame time. window_wall includes waiting for completion. The GPU timestamp path is known unreliable on this driver (G4g).\","
    );
    let _ = writeln!(r, "  \"all_checks_pass\": true,");
    let _ = writeln!(r, "  \"limits\": [");
    let _ = writeln!(
        r,
        "    \"No CPU selection upload on the GPU-driven draw path: the work-item buffer is zero at construction and written only by the GPU produce pass; CPU-bridge oracle work items exist only for the comparison.\","
    );
    let _ = writeln!(
        r,
        "    \"Verification readbacks (cull state/visible draws, produced work items, frame) are outside the draw path and are what the receipt's equality checks are computed from.\","
    );
    let _ = writeln!(
        r,
        "    \"GPU-driven raster dispatch is 1-D: max_selected_draws must be <= 65535 (this mesh: {}).\",",
        capacity
    );
    let _ = writeln!(
        r,
        "    \"Identity pool encodes every DAG cluster once (static geometry asset, {:.1} MB) so work item cluster_id == DAG cluster id; the CPU bridge compacts only the selected cut and is the oracle/comparison only.\",",
        primary_renderer.vram_stats().compressed_geometry_bytes as f64 / 1_000_000.0
    );
    let _ = writeln!(
        r,
        "    \"The produce pass still uses a static dispatch grid over max_selected_draws; the raster dispatch is GPU-count indirect. No GPU frame time claim; no main-view integration; no Hi-Z in the hierarchy cull; one hardware adapter.\""
    );
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");

    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, &r)?;
    let sha = {
        use std::process::Command;
        Command::new("shasum")
            .args(["-a", "256", receipt_path.to_str().ok_or("non-utf8 path")?])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string()
            })
            .unwrap_or_default()
    };
    if !sha.is_empty() {
        fs::write(
            args.out.join("receipt.sha256"),
            format!("{sha}  receipt.json\n"),
        )?;
    }
    println!(
        "wrote {} ({} B, sha256 {})",
        receipt_path.display(),
        r.len(),
        sha
    );
    println!("wrote {}", png_path.display());
    println!("ALL CHECKS PASS");
    Ok(())
}
