// SPDX-License-Identifier: MPL-2.0
//! Tessera G3i — the full LOD0 cut (7,923 clusters / 1,006,560 triangles) drawn through the
//! compressed VisBuf renderer in one frame.
//!
//! This is a runnable proof, not a main-view / steady-state engine loop. It measures:
//!
//! 1. A real `ClusterDagBuilder` hierarchy over the dense (1,006,560-triangle) procedural sphere,
//!    validated with `ClusteredMesh::validate_cluster_dag`. Wave F fixed the hierarchy so LOD0 is
//!    exactly 7,923 clusters and no cluster is an orphan.
//! 2. The **complete LOD0 leaf level** — all 7,923 LOD0 clusters, no frustum / backface / LOD
//!    selection — encoded by `TesseraDagVisBufSelection::from_dag_selection_with_options` with
//!    `HighPrecision16B` + `GlobalGridSnap::power_of_two(-12)` (the G3h hole fix: one shared
//!    world grid for every cluster) into 7,923 compressed VisBuf work items whose `index_count`
//!    sums to 3,019,680 indices = 1,006,560 triangles.
//! 3. One persistent `HardwareCompressedVisBufRenderer` over that work list: raster dispatch
//!    `[7923, 1, 1]`, actual SW/HW routing counters, 1024×576 coverage, per-pixel work-item index
//!    validity (including items >= 2,048, which the legacy 12-bit payload field cannot name),
//!    payload alias consistency, two bit-identical verification readbacks, and live wgpu-HAL
//!    steady-state resource counters over `--steady-frames` GPU-only `render()` frames.
//! 4. A legacy uncompressed `UnifiedSceneRenderer` full-LOD0 mesh from the same camera (hardware
//!    GPU) as the coverage / depth reference (`legacy_control.png`, `coverage_diff.png`).
//!
//! What this does NOT prove: a main-view / live editor frame loop, a GPU hierarchical or
//! GPU-driven cut (the LOD0 cut is simply the whole leaf level), mixed-LOD selection, `mode = 2`
//! HW triangle rasterization, streaming, skinning, a second backend, or GPU frame time (the
//! submit_ms numbers are CPU wall clock around `render()`).
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_million_draw_slice -- \
//!       --out docs/design/tessera-million-draw-slice-v1
//!
//! Flags: --out <dir> (required), --width <px> (1024), --height <px> (576),
//!        --warmup-frames <n> (3), --steady-frames <n> (16).

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, VISBUF_CLEAR_PAYLOAD, unpack_visbuf_payload,
};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap,
};
use foreplay_render::nanite_cluster_gpu::{ClusterBuildConfig, ClusterDagBuilder, ClusterDagStats};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem, HardwareCompressedVisBufRenderer,
    LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD, MAT_DEFAULT, MAX_COMPRESSED_WORK_ITEMS,
    MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE, max_work_items_for_device,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};

const TARGET_LOD0_CLUSTERS: usize = 7_923;
const TARGET_LOD0_TRIANGLES: usize = 1_006_560;
const TARGET_LOD0_INDEX_COUNT: u64 = (TARGET_LOD0_TRIANGLES * 3) as u64;
/// G3h global-grid-snap exponent: step = 2^-12 m = 0.000244140625 m, 16-16-16 profile.
const GRID_SNAP_EXPONENT: i32 = -12;

const USAGE: &str = "\
tessera_million_draw_slice — Tessera G3i full LOD0 cut through the compressed VisBuf renderer

USAGE:
    cargo run --release -p foreplay-render --example tessera_million_draw_slice -- --out <dir> \
        [--width <px>] [--height <px>] [--warmup-frames <n>] [--steady-frames <n>]

  --out <dir>            Output directory (created if missing). Required.
  --width <px>           Frame width, multiple of 64 (default 1024)
  --height <px>          Frame height (default 576)
  --warmup-frames <n>    Frames submitted before the steady-state counter window (default 3)
  --steady-frames <n>    Frames submitted inside the steady-state counter window (default 16)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    warmup_frames: u32,
    steady_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup_frames = 3u32;
        let mut steady_frames = 16u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--width" => {
                    width = args
                        .next()
                        .ok_or("--width needs a number")?
                        .parse()
                        .map_err(|_| "--width must be a positive integer")?;
                }
                "--height" => {
                    height = args
                        .next()
                        .ok_or("--height needs a number")?
                        .parse()
                        .map_err(|_| "--height must be a positive integer")?;
                }
                "--warmup-frames" => {
                    warmup_frames = args
                        .next()
                        .ok_or("--warmup-frames needs a number")?
                        .parse()
                        .map_err(|_| "--warmup-frames must be a positive integer")?;
                }
                "--steady-frames" => {
                    steady_frames = args
                        .next()
                        .ok_or("--steady-frames needs a number")?
                        .parse()
                        .map_err(|_| "--steady-frames must be a positive integer")?;
                }
                other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
            }
        }
        let out = out.ok_or_else(|| format!("--out is required\n\n{USAGE}"))?;
        Ok(Self {
            out,
            width,
            height,
            warmup_frames,
            steady_frames,
        })
    }
}

/// Deterministic displaced UV-sphere: the same generator the G3e hierarchy proof used, so the
/// validated DAG and the 7,923-cluster / 1,006,560-triangle LOD0 level are the Wave F numbers.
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

fn count_interior_holes(covered: &[bool], width: usize, height: usize) -> u64 {
    let mut holes = 0u64;
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let i = y * width + x;
            if !covered[i]
                && covered[i - 1]
                && covered[i + 1]
                && covered[i - width]
                && covered[i + width]
            {
                holes += 1;
            }
        }
    }
    holes
}

/// Order-sensitive 64-bit FNV-1a over little-endian `u32` words (a deterministic content hash
/// for the verification readbacks; not a cryptographic digest).
fn fnv1a64(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn u32_array(bits: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, b) in bits.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{b}");
    }
    s.push(']');
    s
}

fn f64_array(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, b) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{b}");
    }
    s.push(']');
    s
}

/// Snapshot of the live wgpu-HAL object counters (`wgpu` `counters` feature, enabled for
/// examples/tests by the `[dev-dependencies]` entry in `crates/foreplay-render/Cargo.toml`).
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

    /// Resource counts that must not change across steady-state `render()` frames. Command
    /// encoders are per-frame transients; they are reported separately instead of folded in.
    fn gpu_resource_delta_sum(self) -> isize {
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
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn control_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.05, 0.06, 0.075], 0.18);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    cfg.scene.shadow.layer_resolution = 512;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_million_draw_slice: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    if args.width % 64 != 0 {
        return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
    }

    // --- 1. Dense 1,006,560-triangle sphere + validated complete hierarchy (Wave F builder). ---
    let (positions, normals, uvs, indices) = displaced_sphere(700, 720, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    if triangle_count != TARGET_LOD0_TRIANGLES {
        return Err(format!(
            "source mesh has {triangle_count} triangles, expected {TARGET_LOD0_TRIANGLES}"
        )
        .into());
    }
    let t_build = Instant::now();
    let (mesh, dag_diag) = ClusterDagBuilder::try_build_with_diagnostics(
        &ClusterBuildConfig::default(),
        &positions,
        &normals,
        &uvs,
        &indices,
    )?;
    let builder_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let dag_stats: ClusterDagStats = mesh
        .validate_cluster_dag()
        .map_err(|e| format!("ClusterDagBuilder produced an invalid hierarchy: {e}"))?;
    let lod0_clusters = mesh.lod_cluster_counts[0] as usize;
    let lod0_triangles = mesh.lod_triangle_counts[0] as usize;
    if lod0_clusters != TARGET_LOD0_CLUSTERS || lod0_triangles != TARGET_LOD0_TRIANGLES {
        return Err(format!(
            "LOD0 is {lod0_clusters} clusters / {lod0_triangles} triangles, expected {TARGET_LOD0_CLUSTERS} / {TARGET_LOD0_TRIANGLES}"
        )
        .into());
    }
    if lod0_triangles != triangle_count {
        return Err("LOD0 triangle count does not preserve the source mesh".into());
    }
    println!(
        "mesh: {triangle_count} tris, {vertex_count} verts -> DAG {} clusters, lod_clusters={:?}, lod_triangles={:?}, builder {:.1} ms",
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        mesh.lod_triangle_counts,
        builder_ms
    );
    println!(
        "DAG valid: nodes_by_lod={:?} roots_by_lod={:?} leaves_by_lod={:?} diag={:?}",
        dag_stats.nodes_by_lod, dag_stats.roots_by_lod, dag_stats.leaves_by_lod, dag_diag
    );

    // --- 2. The LOD0 cut: ALL LOD0 leaf clusters (the full 1,006,560-triangle leaf level). ---
    let selection: Vec<(u32, u32)> = mesh
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.lod_level == 0)
        .map(|(i, _)| (i as u32, 0u32))
        .collect();
    if selection.len() != TARGET_LOD0_CLUSTERS {
        return Err(format!(
            "LOD0 selection has {} clusters, expected {TARGET_LOD0_CLUSTERS}",
            selection.len()
        )
        .into());
    }
    // No selected cluster may have another selected cluster as an ancestor (leaves cannot).
    let selected_set: std::collections::HashSet<u32> = selection.iter().map(|&(c, _)| c).collect();
    let mut ancestor_overlap_violations = 0usize;
    let mut non_leaf_selected = 0usize;
    for &(c, _) in &selection {
        let cluster = &mesh.clusters[c as usize];
        if cluster.parent_cluster.is_none() {
            non_leaf_selected += 1;
        }
        let mut cur = cluster.parent_cluster;
        let mut hops = 0;
        while let Some(p) = cur {
            if selected_set.contains(&p) {
                ancestor_overlap_violations += 1;
                break;
            }
            hops += 1;
            if hops > 64 {
                break;
            }
            cur = mesh.clusters[p as usize].parent_cluster;
        }
    }
    if ancestor_overlap_violations != 0 || non_leaf_selected != 0 {
        return Err(format!(
            "LOD0 selection is not the leaf level: overlap={ancestor_overlap_violations} parentless={non_leaf_selected}"
        )
        .into());
    }
    let source_selected_tris: u64 = selection
        .iter()
        .map(|&(c, _)| mesh.clusters[c as usize].index_count as u64 / 3)
        .sum();

    // G3h hole fix: encode every cluster on ONE shared world grid (HighPrecision16B 16-16-16
    // positions, step 2^-12 m). A boundary vertex shared by two independently encoded clusters
    // then quantizes to the same integer grid cell and decodes bit-identically.
    let grid_step_m = 2.0_f32.powi(GRID_SNAP_EXPONENT);
    let mut max_lod0_cluster_axis_span_m = 0.0_f32;
    let mut max_lod0_cluster_axis_span_grid_cells = 0u64;
    for &(c, _) in &selection {
        let cluster = &mesh.clusters[c as usize];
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
            max_lod0_cluster_axis_span_m = max_lod0_cluster_axis_span_m.max(mx[k] - mn[k]);
            // Same rounding the codec applies: round(p / step) per vertex, then span in cells.
            let gmin = (mn[k] / grid_step_m).round() as i64;
            let gmax = (mx[k] / grid_step_m).round() as i64;
            max_lod0_cluster_axis_span_grid_cells =
                max_lod0_cluster_axis_span_grid_cells.max((gmax - gmin).max(0) as u64);
        }
    }
    if max_lod0_cluster_axis_span_grid_cells > 65_535 {
        return Err(format!(
            "LOD0 cluster grid span {} cells exceeds the 16-16-16 limit 65535 at step {grid_step_m} m",
            max_lod0_cluster_axis_span_grid_cells
        )
        .into());
    }
    let encode_options = ClusterEncodeOptions {
        profile: ClusterVertexProfile::HighPrecision16B,
        global_grid_snap: Some(GlobalGridSnap::power_of_two(GRID_SNAP_EXPONENT)),
    };

    let t_bridge = Instant::now();
    let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
        &mesh,
        &selection,
        encode_options,
    )?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    if bridge.work_items.len() != TARGET_LOD0_CLUSTERS {
        return Err(format!(
            "bridge emitted {} work items, expected {TARGET_LOD0_CLUSTERS}",
            bridge.work_items.len()
        )
        .into());
    }
    let lod0_index_count_from_clusters: u64 = mesh.clusters[..lod0_clusters]
        .iter()
        .map(|c| c.index_count as u64)
        .sum();
    if bridge.index_count != TARGET_LOD0_INDEX_COUNT
        || bridge.index_count != lod0_index_count_from_clusters
        || source_selected_tris != TARGET_LOD0_TRIANGLES as u64
    {
        // Note: `ClusteredMesh::indices` holds the reordered indices of every LOD level
        // concatenated (7,946,250 here); the LOD0 cut is the first 3,019,680 of them.
        return Err(format!(
            "bridge index_count {} != expected {} (LOD0 clusters sum {}, source selected tris {})",
            bridge.index_count,
            TARGET_LOD0_INDEX_COUNT,
            lod0_index_count_from_clusters,
            source_selected_tris
        )
        .into());
    }
    if bridge.lod_levels.iter().any(|&l| l != 0) {
        return Err("bridge emitted a non-LOD0 work item in the LOD0 cut".into());
    }
    let mut work_item_index_counts_match = true;
    for (i, &(c, _)) in selection.iter().enumerate() {
        if bridge.source_cluster_indices[i] != c
            || bridge.instance_ids[i] != 0
            || bridge.lod_levels[i] != 0
        {
            work_item_index_counts_match = false;
            break;
        }
        // The work item's cluster id is its pool header index.
        if bridge.work_items[i].cluster_id as usize != i {
            work_item_index_counts_match = false;
            break;
        }
        if bridge.packed_pool.headers[i].triangle_count() as u32
            != mesh.clusters[c as usize].index_count / 3
        {
            work_item_index_counts_match = false;
            break;
        }
    }
    if !work_item_index_counts_match {
        return Err("bridge work item / source cluster / pool header mismatch".into());
    }
    if bridge.clusters_per_lod.first().copied() != Some(TARGET_LOD0_CLUSTERS as u32)
        || bridge.clusters_per_lod.iter().skip(1).any(|&n| n != 0)
    {
        return Err(format!(
            "bridge LOD histogram {:?} != [{TARGET_LOD0_CLUSTERS}, 0, ...]",
            bridge.clusters_per_lod
        )
        .into());
    }
    let total_work_item_tris: u64 = (0..bridge.work_items.len())
        .map(|i| bridge.packed_pool.headers[i].triangle_count() as u64)
        .sum();
    println!(
        "LOD0 cut: {} clusters / {} tris / {} indices (all LOD0 leaves), bridge {:.1} ms, headers={} vertex_words={} index_words={}",
        bridge.work_items.len(),
        bridge.index_count / 3,
        bridge.index_count,
        bridge_ms,
        bridge.packed_pool.headers.len(),
        bridge.packed_pool.vertex_words.len(),
        bridge.packed_pool.index_words.len()
    );

    // --- 3. Hardware device + one persistent compressed VisBuf renderer over all 7,923 items. ---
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
    let (wgpu_device, wgpu_queue) = (
        device_wrapper.device().ok_or("no wgpu device")?,
        device_wrapper.queue().ok_or("no wgpu queue")?,
    );
    let adapter_name = adapter_info.name.clone();
    let backend = format!("{:?}", adapter_info.backend);
    let device_type = format!("{:?}", adapter_info.device_type);
    let driver = adapter_info.driver.clone();
    let driver_info = adapter_info.driver_info.clone();
    println!("adapter: {adapter_name} backend={backend} type={device_type}");

    let max_work_items = max_work_items_for_device(wgpu_device);
    if bridge.work_items.len() > max_work_items {
        return Err(format!(
            "{} work items exceed this adapter's capacity {max_work_items}",
            bridge.work_items.len()
        )
        .into());
    }
    let limits = wgpu_device.limits();
    let max_items_by_storage_binding = (limits.max_storage_buffer_binding_size as usize)
        / std::mem::size_of::<GpuCompressedClusterWorkItem>();
    let max_items_by_routing_binding =
        (limits.max_storage_buffer_binding_size as usize).saturating_sub(48) / 4;
    let max_items_by_buffer_size =
        (limits.max_buffer_size as usize) / std::mem::size_of::<GpuCompressedClusterWorkItem>();

    let aspect = args.width as f32 / args.height as f32;
    let fov_deg = 40.0_f32;
    let radius = mesh.mesh_radius.max(1.0);
    let distance = radius * 2.0;
    let eye = Vec3::new(0.0, 0.0, distance);
    let target = Vec3::ZERO;
    let mut cam = PerspectiveCamera3D::new(eye, fov_deg, aspect);
    cam.near = (distance - radius * 1.3).max(0.1);
    cam.far = distance + radius * 2.5;
    cam.look_at(target, Vec3::Y);
    let view_proj = cam.view_projection_matrix();

    let instances = vec![GpuVisBufInstance {
        model: Mat4::IDENTITY.to_cols_array_2d(),
        albedo_roughness: [0.42, 0.36, 0.30, 0.78],
        emissive_metallic: [0.0; 4],
        material_params: [0, MAT_DEFAULT, 0, 0],
    }];
    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: 120.0,
        ..SwRasterConfig::default()
    };
    let shade_cfg = CompressedVisBufShadeConfig {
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
    let no_lights: Vec<foreplay_render::nanite_compressed_visbuf::GpuCityLight> = Vec::new();

    let build_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let t_renderer = Instant::now();
    let renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        args.width,
        args.height,
        &bridge.packed_pool,
        &bridge.work_items,
        &instances,
    )?;
    let build_ms = t_renderer.elapsed().as_secs_f64() * 1000.0;
    if let Some(err) = pollster::block_on(build_scope.pop()) {
        return Err(format!("wgpu validation error creating visbuf renderer: {err}").into());
    }
    if renderer.work_item_count() as usize != TARGET_LOD0_CLUSTERS {
        return Err(format!(
            "renderer.work_item_count() = {} != {TARGET_LOD0_CLUSTERS}",
            renderer.work_item_count()
        )
        .into());
    }
    let dispatch = renderer.dispatch_counts();
    let expected_raster = [TARGET_LOD0_CLUSTERS as u32, 1, 1];
    if dispatch.raster_workgroups != expected_raster {
        return Err(format!(
            "raster dispatch {:?} != expected {expected_raster:?}",
            dispatch.raster_workgroups
        )
        .into());
    }
    let expected_clear = [(args.width * args.height).div_ceil(64), 1, 1];
    if dispatch.clear_workgroups != expected_clear {
        return Err(format!(
            "clear dispatch {:?} != expected {expected_clear:?}",
            dispatch.clear_workgroups
        )
        .into());
    }
    let expected_shade = [args.width.div_ceil(8), args.height.div_ceil(8), 1];
    if dispatch.shade_workgroups != expected_shade {
        return Err(format!(
            "shade dispatch {:?} != expected {expected_shade:?}",
            dispatch.shade_workgroups
        )
        .into());
    }
    println!(
        "renderer: {} work items, raster dispatch {:?}, build {:.1} ms, device max work items {}",
        renderer.work_item_count(),
        dispatch.raster_workgroups,
        build_ms,
        max_work_items
    );

    // --- 4. Warm-up + steady-state frames (GPU-only render(), no readback). ---
    let render_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut warmup_ms: Vec<f64> = Vec::with_capacity(args.warmup_frames as usize);
    for _ in 0..args.warmup_frames {
        let t0 = Instant::now();
        renderer.render(
            wgpu_device,
            wgpu_queue,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &no_lights,
        );
        warmup_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    // Let any lazy driver-side allocation settle before opening the counter window.
    wgpu_device.poll(wgpu::PollType::wait_indefinitely())?;

    let hal_before = snapshot_hal(wgpu_device);
    let mut steady_ms: Vec<f64> = Vec::with_capacity(args.steady_frames as usize);
    for _ in 0..args.steady_frames {
        let t0 = Instant::now();
        renderer.render(
            wgpu_device,
            wgpu_queue,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &no_lights,
        );
        steady_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    wgpu_device.poll(wgpu::PollType::wait_indefinitely())?;
    let hal_after = snapshot_hal(wgpu_device);
    if let Some(err) = pollster::block_on(render_scope.pop()) {
        return Err(format!("wgpu validation error during visbuf render: {err}").into());
    }
    let hal_delta = hal_after.delta(hal_before);
    if hal_delta.gpu_resource_delta_sum() != 0 {
        return Err(format!("steady-state render() allocated GPU resources: {hal_delta:?}").into());
    }
    let mut steady_sorted = steady_ms.clone();
    steady_sorted.sort_by(|a, b| a.total_cmp(b));
    let steady_min = steady_sorted[0];
    let steady_median = percentile(&steady_sorted, 0.5);
    let steady_p95 = percentile(&steady_sorted, 0.95);
    let steady_max = *steady_sorted.last().unwrap_or(&0.0);
    let mut warmup_sorted = warmup_ms.clone();
    warmup_sorted.sort_by(|a, b| a.total_cmp(b));
    println!(
        "steady: {} frames, GPU resource delta={} (buffers {} bind_groups {} pipelines {} shaders {}), CPU submit median {:.3} ms (min {:.3}, p95 {:.3}, max {:.3})",
        args.steady_frames,
        hal_delta.gpu_resource_delta_sum(),
        hal_delta.buffers,
        hal_delta.bind_groups,
        hal_delta.compute_pipelines + hal_delta.render_pipelines,
        hal_delta.shader_modules,
        steady_median,
        steady_min,
        steady_p95,
        steady_max
    );

    // --- 5. Verification-only readbacks: two frames must be bit-identical. ---
    let snap_a = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    renderer.render(
        wgpu_device,
        wgpu_queue,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &no_lights,
    );
    let snap = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    let twice_identical = snap_a.rgba8 == snap.rgba8
        && snap_a.depth_bits == snap.depth_bits
        && snap_a.payloads == snap.payloads
        && snap_a.work_item_indices == snap.work_item_indices;
    if !twice_identical {
        return Err("two consecutive LOD0 visbuf frames are not bit-identical".into());
    }
    let hash_rgba = fnv1a64(&snap.rgba8);
    let hash_depth = fnv1a64(&snap.depth_bits);
    let hash_payload = fnv1a64(&snap.payloads);
    let hash_work_item = fnv1a64(&snap.work_item_indices);
    let covered = snap.covered_pixel_count();
    if covered == 0 {
        return Err("the LOD0 visbuf frame covered zero pixels".into());
    }
    if !snap.used_hardware_gpu {
        return Err("visbuf frame did not report hardware GPU use".into());
    }

    let pw = args.width as usize;
    let ph = args.height as usize;
    let pixel_count = pw * ph;
    let work_item_count = bridge.work_items.len();

    // Per-pixel validation against the authoritative 32-bit work-item index buffer.
    let mut pixels_lt_2048 = 0u64;
    let mut pixels_ge_2048 = 0u64;
    let mut invalid_work_items = 0u64;
    let mut covered_without_index = 0u64;
    let mut background_with_index = 0u64;
    let mut invalid_payloads = 0u64;
    let mut payload_alias_mismatches = 0u64;
    let mut hits = vec![0u32; work_item_count];
    let mut max_work_item_index_seen = 0u32;
    for i in 0..pixel_count {
        let d = snap.depth_bits[i];
        let wi = snap.work_item_indices[i];
        if d == 0 {
            if wi != u32::MAX {
                background_with_index += 1;
            }
            continue;
        }
        if wi == u32::MAX {
            covered_without_index += 1;
            continue;
        }
        if wi as usize >= work_item_count {
            invalid_work_items += 1;
            continue;
        }
        hits[wi as usize] += 1;
        max_work_item_index_seen = max_work_item_index_seen.max(wi);
        if (wi as usize) < LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD {
            pixels_lt_2048 += 1;
        } else {
            pixels_ge_2048 += 1;
        }
        let payload = snap.payloads[i];
        if payload == VISBUF_CLEAR_PAYLOAD {
            invalid_payloads += 1;
        } else {
            let (instance_id, meshlet_slot, _prim_id) = unpack_visbuf_payload(payload);
            if instance_id != 0 || (meshlet_slot >> 1) != ((wi as usize) & 0x7FF) as u32 {
                payload_alias_mismatches += 1;
            }
        }
    }
    let distinct_items_covering_pixels = hits.iter().filter(|&&h| h > 0).count();
    if invalid_work_items != 0
        || covered_without_index != 0
        || background_with_index != 0
        || invalid_payloads != 0
        || payload_alias_mismatches != 0
    {
        return Err(format!(
            "per-pixel work-item/payload validation failed: invalid_wi={invalid_work_items} covered_without_index={covered_without_index} bg_with_index={background_with_index} invalid_payloads={invalid_payloads} payload_alias={payload_alias_mismatches}"
        )
        .into());
    }
    if pixels_ge_2048 == 0 {
        return Err(
            "no covered pixel was shaded by a work item index >= 2,048 (the cap removal was not exercised)"
                .into(),
        );
    }
    println!(
        "frame: covered={covered}/{pixel_count} ({:.2}%), <2048 px={pixels_lt_2048}, >=2048 px={pixels_ge_2048}, distinct items covering pixels={distinct_items_covering_pixels}, max wi seen={max_work_item_index_seen}, payload_alias mismatches={payload_alias_mismatches}",
        100.0 * covered as f64 / pixel_count as f64
    );

    // Coverage mask, interior holes, routing consistency.
    let vis_cov: Vec<bool> = snap.depth_bits.iter().map(|&b| b != 0).collect();
    let interior_hole_pixels = count_interior_holes(&vis_cov, pw, ph);
    let mut hole_coords: Vec<(usize, usize)> = Vec::new();
    for y in 1..ph.saturating_sub(1) {
        for x in 1..pw.saturating_sub(1) {
            let i = y * pw + x;
            if !vis_cov[i] && vis_cov[i - 1] && vis_cov[i + 1] && vis_cov[i - pw] && vis_cov[i + pw]
            {
                hole_coords.push((x, y));
            }
        }
    }
    let routing = snap.routing_counters;
    if routing.sw_clusters_count as usize != work_item_count {
        return Err(format!(
            "sw_clusters_count {} != work items {work_item_count}",
            routing.sw_clusters_count
        )
        .into());
    }
    if routing.hw_clusters_count != 0 {
        return Err(format!(
            "expected the SW compute path for all work items, hw_clusters_count={}",
            routing.hw_clusters_count
        )
        .into());
    }
    if routing.sw_triangles_count as u64 != bridge.index_count / 3
        || routing.hw_triangles_count != 0
    {
        return Err(format!(
            "routing triangles {} + {} != {}",
            routing.sw_triangles_count,
            routing.hw_triangles_count,
            bridge.index_count / 3
        )
        .into());
    }
    let vram = renderer.vram_stats().clone();

    // --- 6. Legacy uncompressed control: full LOD0 mesh through UnifiedSceneRenderer. ---
    let mut all_vertices: Vec<HardwareVertex3D> = Vec::with_capacity(vertex_count);
    for i in 0..vertex_count {
        all_vertices.push(HardwareVertex3D {
            position: positions[i],
            normal: normals[i],
            uv: uvs[i],
            color: [1.0, 1.0, 1.0, 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    let mut cam_legacy = PerspectiveCamera3D::new(eye, fov_deg, aspect);
    cam_legacy.near = cam.near;
    cam_legacy.far = cam.far;
    cam_legacy.look_at(target, Vec3::Y);
    let mut unified = UnifiedSceneRenderer::new(Some(&device_wrapper));
    let mut input = UnifiedRenderFrameInput::new(args.width, args.height, cam_legacy);
    input.config = control_config();
    input.draw_items.push(HardwareDrawItem3D {
        vertices: all_vertices,
        indices: indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: [0.52, 0.46, 0.36, 1.0],
        roughness: 0.82,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: false,
    });
    input.lights.push(ClusteredLight3D::directional(
        [0.42, -0.34, -0.84],
        [1.0, 0.93, 0.82],
        3.2,
        false,
    ));
    let legacy = unified.render_frame(Some(&device_wrapper), &input)?;
    if !legacy.used_hardware_gpu {
        return Err("legacy uncompressed control did not report hardware GPU use".into());
    }
    let legacy_cov: Vec<bool> = legacy
        .depth_ndc
        .iter()
        .map(|d| d.is_finite() && *d < 0.99999)
        .collect();
    let legacy_covered = legacy_cov.iter().filter(|&&c| c).count();
    let legacy_interior_holes = count_interior_holes(&legacy_cov, pw, ph);

    let mut both = 0usize;
    let mut only_vis = 0usize;
    let mut only_legacy = 0usize;
    let mut holes_legacy_covered = 0u64;
    let mut holes_legacy_outside = 0u64;
    for i in 0..pixel_count {
        match (vis_cov[i], legacy_cov[i]) {
            (true, true) => both += 1,
            (true, false) => only_vis += 1,
            (false, true) => only_legacy += 1,
            (false, false) => {}
        }
    }
    for &(x, y) in &hole_coords {
        if legacy_cov[y * pw + x] {
            holes_legacy_covered += 1;
        } else {
            holes_legacy_outside += 1;
        }
    }
    let union = both + only_vis + only_legacy;
    let mask_iou = both as f64 / union.max(1) as f64;

    // Depth agreement over pixels covered by both (reverse-Z depth_bits -> NDC depth).
    let mut depth_diffs: Vec<f32> = Vec::new();
    for i in 0..pixel_count {
        if vis_cov[i] && legacy_cov[i] {
            let ours = 1.0 - f32::from_bits(snap.depth_bits[i]);
            let theirs = legacy.depth_ndc[i] as f32;
            depth_diffs.push((ours - theirs).abs());
        }
    }
    depth_diffs.sort_by(|a, b| a.total_cmp(b));
    let depth_p95 = if depth_diffs.is_empty() {
        0.0
    } else {
        depth_diffs[((depth_diffs.len() as f64 * 0.95).floor() as usize).min(depth_diffs.len() - 1)]
    };
    let depth_mean = if depth_diffs.is_empty() {
        0.0
    } else {
        depth_diffs.iter().sum::<f32>() / depth_diffs.len() as f32
    };
    let depth_max = depth_diffs.last().copied().unwrap_or(0.0);
    let depth_exact_matches = depth_diffs.iter().filter(|d| **d == 0.0).count();

    // --- 7. Images + receipt. ---
    let frame_png = args.out.join("visbuf_lod0_frame.png");
    let rgba = snap.to_rgba8_bytes();
    image::RgbaImage::from_raw(args.width, args.height, rgba)
        .ok_or("could not build RGBA image from visbuf snapshot")?
        .save(&frame_png)?;
    let legacy_png = args.out.join("legacy_control.png");
    image::RgbaImage::from_raw(args.width, args.height, legacy.rgba8.clone())
        .ok_or("could not build legacy control RGBA image")?
        .save(&legacy_png)?;
    let mut diff_bytes = vec![0u8; pixel_count * 4];
    for i in 0..pixel_count {
        let (r, g, b) = match (vis_cov[i], legacy_cov[i]) {
            (true, true) => (128u8, 128u8, 128u8),
            (true, false) => (220u8, 48u8, 48u8),
            (false, true) => (48u8, 80u8, 220u8),
            (false, false) => (0u8, 0u8, 0u8),
        };
        diff_bytes[i * 4] = r;
        diff_bytes[i * 4 + 1] = g;
        diff_bytes[i * 4 + 2] = b;
        diff_bytes[i * 4 + 3] = 255;
    }
    let diff_png = args.out.join("coverage_diff.png");
    image::RgbaImage::from_raw(args.width, args.height, diff_bytes)
        .ok_or("could not build coverage diff image")?
        .save(&diff_png)?;

    let work_item_bytes = work_item_count * std::mem::size_of::<GpuCompressedClusterWorkItem>();
    let pixel_buffer_bytes = pixel_count * 4;
    let routing_bytes = 48 + work_item_count * 4;

    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-million-draw-slice-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-21\",");
    let _ = writeln!(
        r,
        "  \"board_item\": \"Wave G G3i tessera-million-draw-slice-v1\","
    );
    let _ = writeln!(
        r,
        "  \"command\": \"cargo run --release -p foreplay-render --example tessera_million_draw_slice -- --out <dir> --width {} --height {} --warmup-frames {} --steady-frames {}\",",
        args.width, args.height, args.warmup_frames, args.steady_frames
    );
    let _ = writeln!(r, "  \"adapter\": {{");
    let _ = writeln!(r, "    \"name\": \"{}\",", json_escape(&adapter_name));
    let _ = writeln!(r, "    \"backend\": \"{}\",", json_escape(&backend));
    let _ = writeln!(r, "    \"device_type\": \"{}\",", json_escape(&device_type));
    let _ = writeln!(r, "    \"driver\": \"{}\",", json_escape(&driver));
    let _ = writeln!(r, "    \"driver_info\": \"{}\",", json_escape(&driver_info));
    let _ = writeln!(
        r,
        "    \"is_hardware_accelerated_report\": {},",
        device_wrapper.is_hardware_accelerated()
    );
    let _ = writeln!(
        r,
        "    \"adapter_summary\": \"{}\"",
        json_escape(&device_wrapper.adapter_summary())
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"mesh\": {{");
    let _ = writeln!(
        r,
        "    \"kind\": \"deterministic procedural displaced UV-sphere (closed; same generator as G3e, not an authored asset)\","
    );
    let _ = writeln!(r, "    \"stacks\": 700, \"slices\": 720,");
    let _ = writeln!(
        r,
        "    \"triangles\": {}, \"vertices\": {},",
        triangle_count, vertex_count
    );
    let _ = writeln!(r, "    \"builder_ms\": {:.3},", builder_ms);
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
    let _ = writeln!(r, "    \"mesh_radius\": {:.6}", mesh.mesh_radius);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"dag_hierarchy\": {{");
    let _ = writeln!(r, "    \"valid\": true,");
    let _ = writeln!(
        r,
        "    \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {},",
        dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count
    );
    let _ = writeln!(
        r,
        "    \"nodes_by_lod\": {},",
        u32_array(&dag_stats.nodes_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"roots_by_lod\": {},",
        u32_array(&dag_stats.roots_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"leaves_by_lod\": {},",
        u32_array(&dag_stats.leaves_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"max_children_per_parent\": {},",
        dag_stats.max_children_per_parent
    );
    let _ = writeln!(
        r,
        "    \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pair_fallback_groups\": {}, \"pair_fallbacks_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}}",
        dag_diag.groups_attempted,
        dag_diag.groups_simplified,
        dag_diag.pair_fallback_groups,
        dag_diag.pair_fallbacks_simplified,
        dag_diag.pass_through_parents,
        dag_diag.parent_links
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"lod0_cut\": {{");
    let _ = writeln!(
        r,
        "    \"kind\": \"complete LOD0 leaf level: every LOD0 cluster of the validated hierarchy, no frustum / backface / LOD selection\","
    );
    let _ = writeln!(
        r,
        "    \"lod0_clusters\": {lod0_clusters}, \"lod0_triangles\": {lod0_triangles},"
    );
    let _ = writeln!(
        r,
        "    \"work_items\": {}, \"triangles\": {}, \"index_count\": {},",
        bridge.work_items.len(),
        bridge.index_count / 3,
        bridge.index_count
    );
    let _ = writeln!(
        r,
        "    \"clusters_per_lod\": {},",
        u32_array(&bridge.clusters_per_lod)
    );
    let _ = writeln!(
        r,
        "    \"all_lod_levels_zero\": {},",
        bridge.lod_levels.iter().all(|&l| l == 0)
    );
    let _ = writeln!(
        r,
        "    \"ancestor_overlap_violations\": {ancestor_overlap_violations},"
    );
    let _ = writeln!(
        r,
        "    \"parentless_selected_clusters\": {non_leaf_selected},"
    );
    let _ = writeln!(
        r,
        "    \"source_triangles_selected\": {source_selected_tris},"
    );
    let _ = writeln!(
        r,
        "    \"index_count_equals_lod0_triangle_count_times_3\": {},",
        bridge.index_count == (lod0_triangles as u64) * 3
    );
    let _ = writeln!(
        r,
        "    \"bridge_work_item_header_total_triangles\": {total_work_item_tris},"
    );
    let _ = writeln!(
        r,
        "    \"flat_legacy_cap_2048\": {MAX_COMPRESSED_WORK_ITEMS},"
    );
    let _ = writeln!(
        r,
        "    \"over_legacy_cap_factor\": {:.4}",
        bridge.work_items.len() as f64 / MAX_COMPRESSED_WORK_ITEMS as f64
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"bridge\": {{");
    let _ = writeln!(r, "    \"work_item_count\": {},", bridge.work_items.len());
    let _ = writeln!(r, "    \"index_count\": {},", bridge.index_count);
    let _ = writeln!(
        r,
        "    \"clusters_per_lod\": {},",
        u32_array(&bridge.clusters_per_lod)
    );
    let _ = writeln!(r, "    \"bridge_ms\": {:.3},", bridge_ms);
    let _ = writeln!(
        r,
        "    \"encoded_pool_headers\": {},",
        bridge.packed_pool.headers.len()
    );
    let _ = writeln!(
        r,
        "    \"encoded_vertex_words\": {}, \"encoded_index_words\": {}",
        bridge.packed_pool.vertex_words.len(),
        bridge.packed_pool.index_words.len()
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"encoding\": {{");
    let _ = writeln!(
        r,
        "    \"api\": \"TesseraDagVisBufSelection::from_dag_selection_with_options\","
    );
    let _ = writeln!(
        r,
        "    \"profile\": \"HighPrecision16B (16-16-16 position, 16 B/vertex)\","
    );
    let _ = writeln!(
        r,
        "    \"global_grid_snap_exponent\": {GRID_SNAP_EXPONENT},"
    );
    let _ = writeln!(r, "    \"global_grid_snap_step_m\": {grid_step_m:.12e},");
    let _ = writeln!(r, "    \"all_clusters_use_the_same_world_grid\": true,");
    let _ = writeln!(
        r,
        "    \"max_lod0_cluster_axis_span_m\": {max_lod0_cluster_axis_span_m:.6},"
    );
    let _ = writeln!(
        r,
        "    \"max_lod0_cluster_axis_span_grid_cells\": {max_lod0_cluster_axis_span_grid_cells},"
    );
    let _ = writeln!(r, "    \"grid_span_cell_limit_16_16_16\": 65535,");
    let _ = writeln!(
        r,
        "    \"note\": \"G3h hole fix: shared world grid removes cluster-seam quantization cracks. Profile/step match the G3h 1,460-cluster fix (HighPrecision16B + 2^-12 m); the step is valid for every LOD0 cluster here (span <= 65535 cells; asserted)\""
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"renderer\": {{");
    let _ = writeln!(
        r,
        "    \"work_item_count\": {},",
        renderer.work_item_count()
    );
    let _ = writeln!(r, "    \"build_ms\": {:.3},", build_ms);
    let _ = writeln!(r, "    \"device_max_work_items\": {max_work_items},");
    let _ = writeln!(
        r,
        "    \"max_compressed_work_items_absolute\": {MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE},"
    );
    let _ = writeln!(
        r,
        "    \"device_limits\": {{ \"max_storage_buffer_binding_size\": {}, \"max_buffer_size\": {}, \"max_items_by_storage_binding\": {}, \"max_items_by_routing_binding\": {}, \"max_items_by_buffer_size\": {}, \"max_items_by_dispatch_grid\": {}, \"effective_upper_bound_work_items\": {} }},",
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        max_items_by_storage_binding,
        max_items_by_routing_binding,
        max_items_by_buffer_size,
        MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE,
        max_work_items
    );
    let _ = writeln!(r, "    \"work_items_buffer_bytes\": {work_item_bytes},");
    let _ = writeln!(
        r,
        "    \"work_item_index_buffer_bytes\": {pixel_buffer_bytes},"
    );
    let _ = writeln!(r, "    \"routing_buffer_bytes\": {routing_bytes},");
    let _ = writeln!(
        r,
        "    \"frame_storage_buffers_bytes\": {{ \"depth\": {pixel_buffer_bytes}, \"payload\": {pixel_buffer_bytes}, \"rgba8\": {pixel_buffer_bytes}, \"work_item_index\": {pixel_buffer_bytes}, \"output_texture\": {pixel_buffer_bytes} }},"
    );
    let _ = writeln!(
        r,
        "    \"dispatch\": {{ \"clear\": {}, \"raster\": {}, \"finalize\": {}, \"shade\": {}, \"composite_vertices\": {}, \"composite_instances\": {} }},",
        u32_array(&dispatch.clear_workgroups),
        u32_array(&dispatch.raster_workgroups),
        u32_array(&dispatch.finalize_workgroups),
        u32_array(&dispatch.shade_workgroups),
        dispatch.composite_vertices,
        dispatch.composite_instances
    );
    let _ = writeln!(
        r,
        "    \"vram_stats\": {{ \"uncompressed_vertex_buffer_bytes\": {}, \"compressed_geometry_bytes\": {}, \"equivalent_uncompressed_bytes\": {}, \"compression_ratio\": {:.4} }}",
        vram.uncompressed_vertex_buffer_bytes,
        vram.compressed_geometry_bytes,
        vram.equivalent_uncompressed_bytes,
        vram.compression_ratio
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"steady_state\": {{");
    let _ = writeln!(
        r,
        "    \"warmup_frames\": {}, \"measured_frames\": {},",
        args.warmup_frames, args.steady_frames
    );
    let _ = writeln!(
        r,
        "    \"render_calls_before_verification_readback\": {},",
        args.warmup_frames + args.steady_frames
    );
    let _ = writeln!(r, "    \"cpu_geometry_readback_in_draw_path\": false,");
    let _ = writeln!(
        r,
        "    \"hal_counters_feature\": \"wgpu counters (dev-dependency feature, enabled for examples/tests)\","
    );
    let _ = writeln!(r, "    \"hal_before\": {},", hal_before.as_json("    "));
    let _ = writeln!(r, "    \"hal_after\": {},", hal_after.as_json("    "));
    let _ = writeln!(r, "    \"hal_delta\": {},", hal_delta.as_json("    "));
    let _ = writeln!(
        r,
        "    \"gpu_resource_allocations_in_steady_frames\": {},",
        hal_delta.gpu_resource_delta_sum()
    );
    let _ = writeln!(
        r,
        "    \"cpu_submit_ms\": {{ \"min\": {:.4}, \"median\": {:.4}, \"p95\": {:.4}, \"max\": {:.4} }},",
        steady_min, steady_median, steady_p95, steady_max
    );
    let _ = writeln!(
        r,
        "    \"cpu_submit_ms_samples\": {},",
        f64_array(&steady_ms.iter().map(|v| *v as f32).collect::<Vec<_>>())
    );
    let _ = writeln!(
        r,
        "    \"warmup_cpu_submit_ms_median\": {:.4},",
        percentile(&warmup_sorted, 0.5)
    );
    let _ = writeln!(
        r,
        "    \"note\": \"cpu_submit_ms is CPU wall clock around render() (uniform writes + encode + submit), not GPU frame time; hal_delta is from live wgpu-HAL counters reported by device.get_internal_counters(); command_encoders are transient per-frame handles and are reported separately, not counted as steady-state resource growth\""
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"frame\": {{");
    let _ = writeln!(
        r,
        "    \"width\": {}, \"height\": {}, \"total_pixels\": {pixel_count},",
        args.width, args.height
    );
    let _ = writeln!(
        r,
        "    \"covered_pixels\": {covered}, \"sky_pixels\": {},",
        snap.sky_pixel_count()
    );
    let _ = writeln!(
        r,
        "    \"covered_fraction\": {:.6},",
        covered as f64 / pixel_count as f64
    );
    let _ = writeln!(
        r,
        "    \"work_item_indices\": {{ \"pixels_lt_2048\": {pixels_lt_2048}, \"pixels_ge_2048\": {pixels_ge_2048}, \"invalid_work_item_pixels\": {invalid_work_items}, \"covered_without_index\": {covered_without_index}, \"background_with_index\": {background_with_index}, \"distinct_items_covering_pixels\": {distinct_items_covering_pixels}, \"max_work_item_index_seen\": {max_work_item_index_seen} }},"
    );
    let _ = writeln!(
        r,
        "    \"payload\": {{ \"invalid_payload_pixels\": {invalid_payloads}, \"alias_low_11_bit_mismatches\": {payload_alias_mismatches} }},"
    );
    let _ = writeln!(
        r,
        "    \"routing_counters\": {{ \"sw_clusters_count\": {}, \"hw_clusters_count\": {}, \"sw_triangles_count\": {}, \"hw_triangles_count\": {}, \"sw_pixels_written\": {}, \"culled_triangles_count\": {}, \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {} }},",
        routing.sw_clusters_count,
        routing.hw_clusters_count,
        routing.sw_triangles_count,
        routing.hw_triangles_count,
        routing.sw_pixels_written,
        routing.culled_triangles_count,
        routing.contested_pixels_count,
        routing.hw_queue_overflow_count
    );
    let _ = writeln!(
        r,
        "    \"hw_cluster_queue_len\": {}, \"hw_indirect_args\": [{}, {}, {}, {}],",
        snap.hw_cluster_queue.len(),
        snap.hw_indirect_args.vertex_count,
        snap.hw_indirect_args.instance_count,
        snap.hw_indirect_args.first_vertex,
        snap.hw_indirect_args.first_instance
    );
    let _ = writeln!(r, "    \"used_hardware_gpu\": {},", snap.used_hardware_gpu);
    let _ = writeln!(r, "    \"interior_hole_pixels\": {interior_hole_pixels},");
    let _ = writeln!(
        r,
        "    \"interior_hole_pixels_legacy_covered\": {holes_legacy_covered},"
    );
    let _ = writeln!(
        r,
        "    \"interior_hole_pixels_legacy_outside\": {holes_legacy_outside},"
    );
    let _ = writeln!(r, "    \"interior_hole_pixels_sample_xy\": {},", {
        let mut s = String::from("[");
        for (i, &(x, y)) in hole_coords.iter().take(32).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "[{x}, {y}]");
        }
        s.push(']');
        s
    });
    let _ = writeln!(
        r,
        "    \"two_consecutive_frames_bit_identical\": {twice_identical},"
    );
    let _ = writeln!(
        r,
        "    \"hashes_fnv1a64\": {{ \"rgba8\": \"0x{hash_rgba:016x}\", \"depth_bits\": \"0x{hash_depth:016x}\", \"payloads\": \"0x{hash_payload:016x}\", \"work_item_indices\": \"0x{hash_work_item:016x}\" }},"
    );
    let _ = writeln!(r, "    \"frame_png\": \"visbuf_lod0_frame.png\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"legacy_control\": {{");
    let _ = writeln!(
        r,
        "    \"kind\": \"UnifiedSceneRenderer uncompressed full-LOD0 mesh, same camera/config (control)\","
    );
    let _ = writeln!(
        r,
        "    \"used_hardware_gpu\": {},",
        legacy.used_hardware_gpu
    );
    let _ = writeln!(
        r,
        "    \"covered_pixels\": {legacy_covered}, \"covered_fraction\": {:.6},",
        legacy_covered as f64 / pixel_count as f64
    );
    let _ = writeln!(r, "    \"interior_hole_pixels\": {legacy_interior_holes},");
    let _ = writeln!(
        r,
        "    \"both_covered\": {both}, \"only_visbuf\": {only_vis}, \"only_legacy\": {only_legacy}, \"mask_iou\": {mask_iou:.6},"
    );
    let _ = writeln!(
        r,
        "    \"depth_pairs_compared\": {}, \"depth_exact_matches\": {depth_exact_matches},",
        depth_diffs.len()
    );
    let _ = writeln!(
        r,
        "    \"depth_mean_abs_ndc\": {depth_mean:.7}, \"depth_p95_abs_ndc\": {depth_p95:.7}, \"depth_max_abs_ndc\": {depth_max:.7},"
    );
    let _ = writeln!(
        r,
        "    \"control_png\": \"legacy_control.png\", \"coverage_diff_png\": \"coverage_diff.png\""
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"dag_validation_ok\": true,");
    let _ = writeln!(r, "    \"lod0_cut_complete\": true,");
    let _ = writeln!(
        r,
        "    \"bridge_work_item_count_matches_lod0_clusters\": true,"
    );
    let _ = writeln!(r, "    \"bridge_index_count_matches_source\": true,");
    let _ = writeln!(r, "    \"routing_clusters_equal_work_items\": true,");
    let _ = writeln!(r, "    \"routing_triangles_equal_cut_triangles\": true,");
    let _ = writeln!(r, "    \"dispatch_raster_equals_work_items\": true,");
    let _ = writeln!(
        r,
        "    \"work_item_index_validity\": \"every covered pixel has a work_item_indices entry < 7923; every background pixel is u32::MAX; pixels >= 2048 > 0\","
    );
    let _ = writeln!(
        r,
        "    \"payload_validity\": \"every covered pixel has a non-clear payload with instance 0 and meshlet_slot >> 1 == work_item_index & 0x7FF (legacy 12-bit alias)\","
    );
    let _ = writeln!(r, "    \"readback_is_draw_path\": false,");
    let _ = writeln!(
        r,
        "    \"readback_note\": \"read_back_frame is verification-only (staging buffers + map_async); it runs after the measured steady-state render() frames; the LOD0 cut is the full leaf level computed on CPU and encoded once at build time (NOT a GPU-driven selection)\""
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limitations\": [");
    let limitations = [
        "No main-view / live editor frame loop and no GPU hierarchical or GPU-driven traversal: the LOD0 cut is simply every LOD0 leaf cluster of the validated DAG, chosen on CPU and encoded once before the render loop.",
        "Not a mixed-LOD cut: all 7,923 work items are LOD0, so this proves the renderer can draw the complete LOD0 level in one frame, not that the DAG hierarchy reduces triangles.",
        "The 1,006,560-triangle mesh is a deterministic procedural displaced sphere (same generator as G3e), not an authored asset.",
        "No mode=2 HW rasterization: hw_clusters_count = 0 and the HW indirect args are un-rasterized; the SW compute rasterizer draws all 7,923 work items.",
        "No GPU frame time: cpu_submit_ms is CPU wall clock around render() only; device.poll waits outside the timer. Not a frame-time parity claim.",
        "Single backend (this host's adapter); no streaming, no skinning, no authored material binding; legacy control is UnifiedSceneRenderer full uncompressed LOD0 with its own shader, so the comparison is coverage/depth, not payload equality.",
        "The 12-bit payload meshlet_slot keeps its old bit width (work items >= 2,048 alias mod 2,048); the authoritative per-pixel index is the extra 32-bit work_item_indices buffer (4 B/pixel + one atomic store per winning pixel).",
        "Steady-state allocs are measured with wgpu-HAL live object counters only; the Metal counter set reports 0 for memory byte/allocation counters (memory_allocations/buffer_memory/texture_memory are 0).",
    ];
    for (i, line) in limitations.iter().enumerate() {
        let comma = if i + 1 == limitations.len() { "" } else { "," };
        let _ = writeln!(r, "    \"{}\"{comma}", json_escape(line));
    }
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");
    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, r)?;

    println!(
        "wrote {} and {}",
        receipt_path.display(),
        frame_png.display()
    );
    println!(
        "visbuf: covered={} px ({:.2}%), holes={} (legacy_covered={}, legacy_outside={}), legacy={} px, IoU={:.5}, depth_p95={:.3e}, sw_clusters={}, hw_clusters={}, sw_tris={}, invalid_payloads={}",
        covered,
        100.0 * covered as f64 / pixel_count as f64,
        interior_hole_pixels,
        holes_legacy_covered,
        holes_legacy_outside,
        legacy_covered,
        mask_iou,
        depth_p95,
        routing.sw_clusters_count,
        routing.hw_clusters_count,
        routing.sw_triangles_count,
        invalid_payloads
    );
    Ok(())
}
