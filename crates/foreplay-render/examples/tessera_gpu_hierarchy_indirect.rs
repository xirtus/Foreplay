// SPDX-License-Identifier: MPL-2.0
//! Tessera G3r — GPU-driven indirect dispatch for the top-down cluster-DAG hierarchy cull.
//!
//! Same 50-camera sweep, same 1M-triangle procedurally displaced sphere, same complete DAG and
//! the same `NaniteClusterHierarchyCullerGpu` as G3l. The traversal change is how each LOD
//! level's compute grid is sized: instead of dispatching the static per-level ceiling
//! (`ceil(level_nodes * instances / 64)` workgroups) and early-outing, every level is launched
//! with `dispatch_workgroups_indirect` from a 12-byte args block that the previous level's
//! single-invocation prepare pass writes from the GPU frontier length.
//!
//! Per view the proof records and compares:
//!  * the static ceiling grid (before) and the actual indirect grid (after), per LOD level;
//!  * actual indirect workgroups == ceil(frontier_len / 64) (1-workgroup floor, clamped to the
//!    static ceiling) on all 50 views;
//!  * selected set / draw records / draw args / per-level stats == CPU oracle == flat GPU cull on
//!    all 50 views (unchanged selected set);
//!  * deterministic repeat hashes, dispatch counts and total workgroups.
//!
//! This proof does NOT add Hi-Z occlusion, GPU frame-time measurement, main-view integration or
//! zero-readback steady state. It measures workgroup-count reduction, not GPU time.
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_indirect -- \
//!       --out docs/design/tessera-gpu-hierarchy-indirect-v1 [--stacks 700 --slices 720]

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuildDiagnostics, ClusterDagBuilder, ClusterDagGpuTopology,
    ClusterDagStats, ClusteredMesh, DEFAULT_CULL_FLAGS, GpuClusterCullStats,
    GpuDrawIndexedIndirectArgs, GpuHierarchyCullReadback, GpuVisibleClusterDraw,
    NaniteClusterCullerGpu, NaniteClusterHierarchyCullerGpu, NaniteCullParams,
    NANITE_CULL_WORKGROUP_SIZE, hierarchical_cull_clusters_top_down, hierarchy_indirect_workgroups,
};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_gpu_hierarchy_indirect — Tessera G3r indirect per-level GPU hierarchy cull proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_indirect -- --out <dir>
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>]

  --out <dir>       Output directory (created if missing). Required.
  --stacks <n>      Displaced-sphere latitude segments (default 700)
  --slices <n>      Displaced-sphere longitude segments (default 720)
  --width <px>      Cull viewport width (default 1024; provenance only, no raster)
  --height <px>     Cull viewport height (default 576)
";

struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--stacks" => {
                    stacks = args
                        .next()
                        .ok_or("--stacks needs a number")?
                        .parse()
                        .map_err(|_| "--stacks must be a positive integer")?;
                }
                "--slices" => {
                    slices = args
                        .next()
                        .ok_or("--slices needs a number")?
                        .parse()
                        .map_err(|_| "--slices must be a positive integer")?;
                }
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
                other => return Err(format!("unknown argument: {other}\n{USAGE}")),
            }
        }
        let out = out.ok_or("--out is required")?;
        if stacks < 2 || slices < 3 {
            return Err("mesh needs stacks >= 2 and slices >= 3".into());
        }
        Ok(Self {
            out,
            stacks,
            slices,
            width,
            height,
        })
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_gpu_hierarchy_cull: {e}");
        std::process::exit(1);
    }
}

/// Deterministic displaced UV-sphere, identical to `examples/tessera_dag_hierarchy.rs`.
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

fn u64_array(v: &[u64]) -> String {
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

/// FNV-1a-64 over sorted `(instance, cluster)` selection keys (little-endian u32 words).
fn selection_hash(keys: &[(u32, u32)]) -> u64 {
    let mut words = Vec::with_capacity(keys.len() * 2);
    for &(instance, cluster) in keys {
        words.push(instance);
        words.push(cluster);
    }
    fnv1a64_words(&words)
}

fn sorted_cpu_keys(
    cpu: &foreplay_render::nanite_cluster_gpu::HierarchicalClusterCut,
) -> Vec<(u32, u32)> {
    let mut keys: Vec<(u32, u32)> = cpu
        .selected
        .iter()
        .map(|v| (v.instance_index, v.cluster_index))
        .collect();
    keys.sort_unstable();
    keys
}

fn ancestor_overlap_violations(mesh: &ClusteredMesh, keys: &[(u32, u32)]) -> usize {
    let set: HashSet<u32> = keys.iter().map(|&(_, c)| c).collect();
    let mut violations = 0usize;
    for &(_, cid) in keys {
        let mut cur = mesh.clusters[cid as usize].parent_cluster;
        while let Some(parent) = cur {
            if set.contains(&parent) {
                violations += 1;
                break;
            }
            cur = mesh.clusters[parent as usize].parent_cluster;
        }
    }
    violations
}

/// Per-level statistics parity between the GPU readback and the CPU oracle.
fn level_stats_match(
    gpu: &GpuHierarchyCullReadback,
    cpu: &foreplay_render::nanite_cluster_gpu::HierarchicalClusterCut,
) -> bool {
    if gpu.level_stats.len() != cpu.level_stats.len() {
        return false;
    }
    gpu.level_stats.iter().zip(&cpu.level_stats).all(|(g, c)| {
        g.visited == c.visited
            && g.frustum_culled == c.frustum_culled
            && g.backface_culled == c.backface_culled
            && g.selected == c.selected
            && g.descended == c.descended
            && g.children_enqueued == c.children_enqueued
            && g.dead_end == 0
    })
}

fn sorted_draw_args(draws: &[GpuDrawIndexedIndirectArgs]) -> Vec<(u32, u32, u32, i32, u32)> {
    let mut v: Vec<_> = draws
        .iter()
        .map(|d| {
            (
                d.index_count,
                d.instance_count,
                d.first_index,
                d.base_vertex,
                d.first_instance,
            )
        })
        .collect();
    v.sort_unstable();
    v
}

fn sorted_visible(mut v: Vec<GpuVisibleClusterDraw>) -> Vec<GpuVisibleClusterDraw> {
    v.sort_by_key(|d| (d.instance_index, d.cluster_index));
    v
}

struct ViewResult {
    distance: f32,
    fov: f32,
    target_x: f32,
    err_px: f32,
    near: f32,
    far: f32,
    selected: u32,
    selected_triangles: u64,
    selected_index_count: u64,
    visited: u64,
    flat_total_tested: u64,
    selected_by_lod: Vec<u32>,
    visited_by_lod: Vec<u32>,
    frustum_by_lod: Vec<u32>,
    backface_by_lod: Vec<u32>,
    descended_by_lod: Vec<u32>,
    children_by_lod: Vec<u32>,
    frontier_len: Vec<u32>,
    overlap_violations: usize,
    cpu_match: bool,
    flat_match: bool,
    repeat_match: bool,
    records_match: bool,
    draw_args_match: bool,
    stats_match: bool,
    hash_gpu: u64,
    hash_gpu_second: u64,
    hash_cpu: u64,
    hash_flat: u64,
    hierarchy_ms: f64,
    cpu_ms: f64,
    static_workgroups_by_lod: Vec<u32>,
    indirect_workgroups_by_lod: Vec<u32>,
    static_workgroups_total: u32,
    indirect_workgroups_total: u32,
    indirect_workgroups_total_second: u32,
    indirect_counts_match_frontier: bool,
    indirect_within_static_ceiling: bool,
    repeat_counts_match: bool,
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    // --- 1. Dense mesh + validated complete multi-LOD DAG. ---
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
    let dag_stats: ClusterDagStats = mesh
        .validate_cluster_dag()
        .map_err(|e| format!("ClusterDagBuilder produced an invalid hierarchy: {e}"))?;
    let topology = ClusterDagGpuTopology::from_mesh(&mesh)?;
    println!(
        "mesh: {triangle_count} tris, {vertex_count} verts -> DAG {} clusters, lod_clusters={:?}, lod_triangles={:?}, builder {builder_ms:.1} ms",
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        mesh.lod_triangle_counts,
    );
    println!(
        "DAG valid: nodes_by_lod={:?} roots_by_lod={:?} leaves_by_lod={:?} diag={dag_diag:?}",
        dag_stats.nodes_by_lod, dag_stats.roots_by_lod, dag_stats.leaves_by_lod,
    );

    // --- 2. Hardware adapter, hierarchy culler, flat GPU cull (second oracle). ---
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

    let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
    let t_setup = Instant::now();
    let (flat_culler, scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(device, &[&mesh], &placements)?;
    let hier = NaniteClusterHierarchyCullerGpu::new(device, &mesh, &scene.instances)?;
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;
    let buffer_usage = hier.buffer_usage();
    let dispatch_schedule = hier.dispatch_schedule();
    let dispatch_count = hier.dispatch_count();
    let total_workgroups_per_cull = hier.total_workgroups_per_cull();
    let static_workgroups_by_lod: Vec<u32> = hier
        .frontier_capacities()
        .iter()
        .map(|c| c.div_ceil(NANITE_CULL_WORKGROUP_SIZE))
        .collect();
    let static_workgroups_total: u32 = static_workgroups_by_lod.iter().sum();
    assert_eq!(static_workgroups_total, total_workgroups_per_cull);
    let cull_dispatches_per_cull = hier.dispatch_count();
    let prepare_dispatches_per_cull = hier.prepare_dispatch_count();
    let total_compute_dispatches_per_cull = hier.total_compute_dispatches_per_cull();
    println!(
        "hierarchy culler: lod_levels={} dispatches={} workgroups/cull={} buffers={} bytes={} (setup {setup_ms:.1} ms)",
        hier.lod_count(),
        dispatch_count,
        total_workgroups_per_cull,
        hier.buffer_count(),
        buffer_usage.total_bytes(),
    );
    for d in &dispatch_schedule {
        println!(
            "  dispatch lod={} workgroups={} frontier_capacity={}",
            d.lod_level, d.workgroups, d.frontier_capacity
        );
    }

    // --- 3. Same 50-camera sweep as the G3e hierarchy proof. ---
    let aspect = args.width as f32 / args.height as f32;
    let fov_deg = 40.0_f32;
    let radius = mesh.mesh_radius.max(1.0);
    let mut camera_specs: Vec<(f32, f32, f32, f32)> = (0..=16)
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
        camera_specs.push((radius * d_mul, fov, off, 1.0));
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
        camera_specs.push((radius * d_mul, fov, 0.0, 1.0));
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
        camera_specs.push((radius * d_mul, fov, 0.0, err_px));
    }

    // Topology-only deterministic digest (node records + child adjacency).
    let mut topology_words = Vec::new();
    for n in &topology.nodes {
        topology_words.extend_from_slice(&[n.parent, n.first_child, n.child_count, n.flags]);
    }
    topology_words.extend_from_slice(&topology.child_indices);
    let topology_hash = fnv1a64_words(&topology_words);

    let mut views: Vec<ViewResult> = Vec::with_capacity(camera_specs.len());
    let mut sweep_words_first = Vec::new();
    let mut sweep_words_second = Vec::new();
    let sweep_start = Instant::now();
    for (si, &(dist, cam_fov, off, err_px)) in camera_specs.iter().enumerate() {
        let eye = Vec3::new(0.0, 0.0, dist);
        let target = Vec3::new(dist * (cam_fov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
        let mut cam = PerspectiveCamera3D::new(eye, cam_fov, aspect);
        cam.near = (dist - radius * 1.3).max(0.1);
        cam.far = dist + radius * 2.5;
        cam.look_at(target, Vec3::Y);
        let mut params = NaniteCullParams::new(
            cam.view_projection_matrix(),
            cam.projection_matrix(),
            eye,
            cam.near,
            args.width,
            args.height,
        );
        params.pixel_error_threshold = err_px;

        // 3a. GPU hierarchy cull (run 1) + readback.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t_h = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_gpu_hierarchy_enc"),
        });
        hier.encode_cull(queue, &mut enc, &params)?;
        queue.submit(Some(enc.finish()));
        let gpu = hier.readback(device, queue)?;
        let hierarchy_ms = t_h.elapsed().as_secs_f64() * 1000.0;
        let expected_indirect_by_lod: Vec<u32> = hier
            .frontier_capacities()
            .iter()
            .enumerate()
            .map(|(lod, &cap)| hierarchy_indirect_workgroups(gpu.frontier_len[lod], cap))
            .collect();
        let indirect_workgroups_by_lod = gpu.dispatched_workgroups.clone();
        if indirect_workgroups_by_lod.len() != hier.lod_count() as usize {
            return Err(format!("indirect dispatch count vector length mismatch on view {si}").into());
        }
        let indirect_counts_match_frontier = indirect_workgroups_by_lod == expected_indirect_by_lod;
        if !indirect_counts_match_frontier {
            return Err(format!(
                "indirect dispatch counts on view {si} do not follow the GPU frontier: got {indirect_workgroups_by_lod:?}, expected {expected_indirect_by_lod:?}"
            )
            .into());
        }
        let indirect_within_static_ceiling = indirect_workgroups_by_lod
            .iter()
            .zip(&static_workgroups_by_lod)
            .all(|(actual, ceiling)| actual <= ceiling);
        if !indirect_within_static_ceiling {
            return Err(format!("indirect dispatch counts exceed the static ceiling on view {si}").into());
        }
        let indirect_workgroups_total = gpu.total_dispatched_workgroups();
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(
                format!("wgpu validation error during hierarchy cull view {si}: {err}").into(),
            );
        }
        if gpu.overflow != 0 {
            return Err(format!("hierarchy cull overflow on view {si}: {}", gpu.overflow).into());
        }
        let gpu_keys = gpu.sorted_selection_keys();

        // 3b. CPU top-down oracle.
        let t_c = Instant::now();
        let cpu = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)?;
        let cpu_ms = t_c.elapsed().as_secs_f64() * 1000.0;
        let cpu_keys = sorted_cpu_keys(&cpu);
        let cpu_match = gpu_keys == cpu_keys
            && gpu.selected_count == cpu.selected_clusters
            && gpu.selected_triangles() == cpu.selected_triangles
            && gpu.nodes_visited() == cpu.nodes_visited;
        let stats_match = level_stats_match(&gpu, &cpu);
        let records_match =
            sorted_visible(gpu.selected.clone()) == sorted_visible(cpu.selected.clone());
        let draw_args_match = sorted_draw_args(&gpu.draws) == sorted_draw_args(&cpu.draw_args);

        // 3c. Flat GPU cull (existing cs_cull_clusters) as a second oracle.
        let mut enc_flat = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_gpu_hierarchy_flat_enc"),
        });
        flat_culler.encode_cull(queue, &mut enc_flat, &params);
        queue.submit(Some(enc_flat.finish()));
        let (flat_stats, _flat_draws, flat_vis): (
            GpuClusterCullStats,
            Vec<GpuDrawIndexedIndirectArgs>,
            Vec<GpuVisibleClusterDraw>,
        ) = flat_culler.readback_indirect_draws(device, queue)?;
        let mut flat_clusters: Vec<u32> = flat_vis.iter().map(|v| v.cluster_index).collect();
        flat_clusters.sort_unstable();
        let mut hier_clusters: Vec<u32> = gpu_keys.iter().map(|&(_, c)| c).collect();
        hier_clusters.sort_unstable();
        let flat_match =
            flat_clusters == hier_clusters && flat_stats.visible_draws == gpu.selected_count;
        let hash_flat =
            selection_hash(&hier_clusters.iter().map(|&c| (0u32, c)).collect::<Vec<_>>());

        // 3d. Deterministic repeat of the GPU hierarchy cull.
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_gpu_hierarchy_repeat_enc"),
        });
        hier.encode_cull(queue, &mut enc2, &params)?;
        queue.submit(Some(enc2.finish()));
        let gpu2 = hier.readback(device, queue)?;
        let gpu2_keys = gpu2.sorted_selection_keys();
        let hash_gpu = selection_hash(&gpu_keys);
        let hash_gpu_second = selection_hash(&gpu2_keys);
        let repeat_counts_match = gpu2.dispatched_workgroups == gpu.dispatched_workgroups;
        let indirect_workgroups_total_second = gpu2.total_dispatched_workgroups();
        let repeat_match = gpu2_keys == gpu_keys && hash_gpu == hash_gpu_second;

        let overlap_violations = ancestor_overlap_violations(&mesh, &gpu_keys);
        sweep_words_first.push((hash_gpu & 0xffff_ffff) as u32);
        sweep_words_first.push((hash_gpu >> 32) as u32);
        sweep_words_second.push((hash_gpu_second & 0xffff_ffff) as u32);
        sweep_words_second.push((hash_gpu_second >> 32) as u32);

        let visited_by_lod: Vec<u32> = gpu.level_stats.iter().map(|s| s.visited).collect();
        let frustum_by_lod: Vec<u32> = gpu.level_stats.iter().map(|s| s.frustum_culled).collect();
        let backface_by_lod: Vec<u32> = gpu.level_stats.iter().map(|s| s.backface_culled).collect();
        let descended_by_lod: Vec<u32> = gpu.level_stats.iter().map(|s| s.descended).collect();
        let children_by_lod: Vec<u32> = gpu
            .level_stats
            .iter()
            .map(|s| s.children_enqueued)
            .collect();

        println!(
            "sweep[{si}]: dist={dist:.1} fov={cam_fov:.0} off={off:.1} errpx={err_px:.1} selected={} tris={} visited={}/{} lod={:?} gpu==cpu={} gpu==flat={} repeat={} hash={hash_gpu:016x}",
            gpu.selected_count,
            gpu.selected_triangles(),
            gpu.nodes_visited(),
            cpu.flat_total_tested,
            gpu.selected_by_lod(),
            cpu_match,
            flat_match,
            repeat_match,
        );
        views.push(ViewResult {
            distance: dist,
            fov: cam_fov,
            target_x: target.x,
            err_px,
            near: cam.near,
            far: cam.far,
            selected: gpu.selected_count,
            selected_triangles: gpu.selected_triangles(),
            selected_index_count: gpu.selected.iter().map(|d| d.index_count as u64).sum(),
            visited: gpu.nodes_visited(),
            flat_total_tested: cpu.flat_total_tested,
            selected_by_lod: gpu.selected_by_lod(),
            visited_by_lod,
            frustum_by_lod,
            backface_by_lod,
            descended_by_lod,
            children_by_lod,
            frontier_len: gpu.frontier_len.clone(),
            overlap_violations,
            cpu_match,
            flat_match,
            repeat_match,
            records_match,
            draw_args_match,
            stats_match,
            hash_gpu,
            hash_gpu_second,
            hash_cpu: selection_hash(&cpu_keys),
            hash_flat,
            hierarchy_ms,
            cpu_ms,
            static_workgroups_by_lod: static_workgroups_by_lod.clone(),
            indirect_workgroups_by_lod,
            static_workgroups_total,
            indirect_workgroups_total,
            indirect_workgroups_total_second,
            indirect_counts_match_frontier,
            indirect_within_static_ceiling,
            repeat_counts_match,
        });
    }
    let sweep_wall_ms = sweep_start.elapsed().as_secs_f64() * 1000.0;
    let sweep_hash_first = fnv1a64_words(&sweep_words_first);
    let sweep_hash_second = fnv1a64_words(&sweep_words_second);

    let views_cpu = views.iter().filter(|v| v.cpu_match).count();
    let views_flat = views.iter().filter(|v| v.flat_match).count();
    let views_repeat = views.iter().filter(|v| v.repeat_match).count();
    let views_records = views.iter().filter(|v| v.records_match).count();
    let views_draw_args = views.iter().filter(|v| v.draw_args_match).count();
    let views_stats = views.iter().filter(|v| v.stats_match).count();
    let views_overlap_zero = views.iter().filter(|v| v.overlap_violations == 0).count();
    let min_visited = views.iter().map(|v| v.visited).min().unwrap_or(0);
    let max_visited = views.iter().map(|v| v.visited).max().unwrap_or(0);
    let min_visited_fraction = views
        .iter()
        .map(|v| v.visited as f64 / v.flat_total_tested.max(1) as f64)
        .fold(f64::INFINITY, f64::min);
    let max_visited_fraction = views
        .iter()
        .map(|v| v.visited as f64 / v.flat_total_tested.max(1) as f64)
        .fold(0.0_f64, f64::max);
    let primary_idx = views
        .iter()
        .enumerate()
        .max_by_key(|(_, v)| v.selected_triangles)
        .map(|(i, _)| i)
        .ok_or("sweep produced no views")?;
    let primary = &views[primary_idx];

    let views_indirect = views
        .iter()
        .filter(|v| v.indirect_counts_match_frontier && v.indirect_within_static_ceiling)
        .count();
    let views_repeat_counts = views.iter().filter(|v| v.repeat_counts_match).count();
    let total_static_workgroups: u64 = views
        .iter()
        .map(|v| u64::from(v.static_workgroups_total))
        .sum();
    let total_indirect_workgroups: u64 = views
        .iter()
        .map(|v| u64::from(v.indirect_workgroups_total))
        .sum();
    let total_indirect_workgroups_second: u64 = views
        .iter()
        .map(|v| u64::from(v.indirect_workgroups_total_second))
        .sum();
    let total_hierarchy_dispatches = views.len() as u64 * cull_dispatches_per_cull as u64 * 2;
    let total_prepare_dispatches = views.len() as u64 * prepare_dispatches_per_cull as u64 * 2;
    let total_compute_dispatches = views.len() as u64 * total_compute_dispatches_per_cull as u64 * 2;
    let total_prepare_workgroups = total_prepare_dispatches; // each prepare pass is one 1x1x1 workgroup
    let total_hierarchy_workgroups =
        total_indirect_workgroups + total_indirect_workgroups_second + total_prepare_workgroups;
    let total_static_workgroups_two_runs = total_static_workgroups * 2;
    let workgroup_reduction_fraction =
        1.0 - (total_indirect_workgroups as f64) / (total_static_workgroups.max(1) as f64);
    let min_indirect_workgroups = views
        .iter()
        .map(|v| v.indirect_workgroups_total)
        .min()
        .unwrap_or(0);
    let max_indirect_workgroups = views
        .iter()
        .map(|v| v.indirect_workgroups_total)
        .max()
        .unwrap_or(0);
    let mean_indirect_workgroups = total_indirect_workgroups as f64 / views.len().max(1) as f64;
    let mut sorted_totals: Vec<u32> = views.iter().map(|v| v.indirect_workgroups_total).collect();
    sorted_totals.sort_unstable();
    let median_indirect_workgroups = sorted_totals
        .get(sorted_totals.len() / 2)
        .copied()
        .unwrap_or(0);
    let views_with_fewer_workgroups = views
        .iter()
        .filter(|v| v.indirect_workgroups_total < v.static_workgroups_total)
        .count();
    let views_with_empty_frontier_levels = views
        .iter()
        .filter(|v| {
            v.frontier_len
                .iter()
                .enumerate()
                .any(|(lod, &len)| len == 0 && hier.frontier_capacities()[lod] > 0)
        })
        .count();
    let lod_count = hier.lod_count() as usize;
    let per_level_indirect_sum: Vec<u64> = (0..lod_count)
        .map(|lod| {
            views
                .iter()
                .map(|v| u64::from(v.indirect_workgroups_by_lod[lod]))
                .sum()
        })
        .collect();
    let per_level_indirect_mean: Vec<f64> = per_level_indirect_sum
        .iter()
        .map(|sum| *sum as f64 / views.len().max(1) as f64)
        .collect();
    let per_level_static_workgroups = static_workgroups_by_lod.clone();
    let sweep_hierarchy_wall_ms: f64 = views.iter().map(|v| v.hierarchy_ms).sum();
    let sweep_cpu_oracle_wall_ms: f64 = views.iter().map(|v| v.cpu_ms).sum();
    let total_flat_dispatches = views.len() as u64;

    let all_ok = views_cpu == views.len()
        && views_flat == views.len()
        && views_repeat == views.len()
        && views_records == views.len()
        && views_draw_args == views.len()
        && views_stats == views.len()
        && views_overlap_zero == views.len()
        && views_indirect == views.len()
        && views_repeat_counts == views.len()
        && sweep_hash_first == sweep_hash_second
        && total_indirect_workgroups == total_indirect_workgroups_second;

    // --- 4. Receipt. ---
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-gpu-hierarchy-indirect-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(
        r,
        "  \"board_item\": \"Wave H G3l - GPU hierarchy traversal (first GPU compute kernel)\","
    );
    let _ = writeln!(
        r,
        "  \"command\": \"CARGO_TARGET_DIR=/tmp/foreplay-tessera-hierarchy-indirect-target cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_indirect -- --out <dir> --stacks {} --slices {} --width {} --height {}\",",
        args.stacks, args.slices, args.width, args.height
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
        "    \"kind\": \"deterministic procedural displaced UV-sphere (closed; not an authored asset)\","
    );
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
        "    \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pair_fallback_groups\": {}, \"pair_fallbacks_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}}",
        dag_diag.groups_attempted,
        dag_diag.groups_simplified,
        dag_diag.pair_fallback_groups,
        dag_diag.pair_fallbacks_simplified,
        dag_diag.pass_through_parents,
        dag_diag.parent_links
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"dag\": {{");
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
        "    \"gpu_topology\": {{\"nodes\": {}, \"child_indices\": {}, \"roots\": {}, \"max_lod_level\": {}, \"topology_hash_fnv1a64\": \"0x{topology_hash:016x}\"}}",
        topology.nodes.len(),
        topology.child_indices.len(),
        topology.roots.len(),
        topology.max_lod_level
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"gpu_traversal\": {{");
    let _ = writeln!(r, "    \"kernel\": \"cs_hierarchy_cull_clusters\",");
    let _ = writeln!(
        r,
        "    \"prepare_kernel\": \"cs_hierarchy_prepare_dispatch\","
    );
    let _ = writeln!(
        r,
        "    \"wgsl_source\": \"NANITE_CLUSTER_HIERARCHY_CULL_WGSL + NANITE_HIERARCHY_DISPATCH_ARGS_WGSL in nanite_cluster_gpu.rs\","
    );
    let _ = writeln!(r, "    \"workgroup_size\": 64,");
    let _ = writeln!(
        r,
        "    \"passes\": \"four level-synchronous indirect cull dispatches (dispatch_workgroups_indirect, top LOD first) plus three single-invocation prepare dispatches; the prepare pass converts the final GPU frontier_len into the next level's args\","
    );
    let _ = writeln!(r, "    \"indirect_dispatch\": true,");
    let _ = writeln!(r, "    \"cull_dispatches_per_cull\": {cull_dispatches_per_cull},");
    let _ = writeln!(
        r,
        "    \"prepare_dispatches_per_cull\": {prepare_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"total_compute_dispatches_per_cull\": {total_compute_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"cull_dispatches_before_per_cull\": {cull_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"total_compute_dispatches_before_per_cull\": {cull_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_per_cull\": {total_workgroups_per_cull},"
    );
    let _ = writeln!(r, "    \"static_dispatch_schedule\": [");
    for (i, d) in dispatch_schedule.iter().enumerate() {
        let comma = if i + 1 == dispatch_schedule.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            r,
            "      {{\"lod_level\": {}, \"workgroups\": {}, \"frontier_capacity\": {}}}{comma}",
            d.lod_level, d.workgroups, d.frontier_capacity
        );
    }
    let _ = writeln!(r, "    ],");
    let _ = writeln!(
        r,
        "    \"frontier_capacities\": {},",
        u32_array(hier.frontier_capacities())
    );
    let _ = writeln!(
        r,
        "    \"frontier_offsets\": {},",
        u32_array(hier.frontier_offsets())
    );
    let _ = writeln!(
        r,
        "    \"seeded_top_frontier_items\": {},",
        hier.seeded_frontier_items()
    );
    let _ = writeln!(
        r,
        "    \"max_selected_draws\": {},",
        hier.max_selected_draws()
    );
    let _ = writeln!(r, "    \"buffer_count\": {},", hier.buffer_count());
    let _ = writeln!(r, "    \"buffer_usage_bytes\": {{");
    let _ = writeln!(r, "      \"clusters\": {},", buffer_usage.clusters_bytes);
    let _ = writeln!(r, "      \"instances\": {},", buffer_usage.instances_bytes);
    let _ = writeln!(r, "      \"dag_nodes\": {},", buffer_usage.dag_nodes_bytes);
    let _ = writeln!(
        r,
        "      \"child_indices\": {},",
        buffer_usage.child_indices_bytes
    );
    let _ = writeln!(
        r,
        "      \"dispatch_args\": {},",
        buffer_usage.dispatch_args_bytes
    );
    let _ = writeln!(
        r,
        "      \"frontier_items\": {},",
        buffer_usage.frontier_bytes
    );
    let _ = writeln!(
        r,
        "      \"visible_draws\": {},",
        buffer_usage.visible_draws_bytes
    );
    let _ = writeln!(
        r,
        "      \"indirect_draws\": {},",
        buffer_usage.indirect_draws_bytes
    );
    let _ = writeln!(r, "      \"state\": {},", buffer_usage.state_bytes);
    let _ = writeln!(
        r,
        "      \"frame_uniform\": {},",
        buffer_usage.frame_uniform_bytes
    );
    let _ = writeln!(
        r,
        "      \"pass_uniforms\": {},",
        buffer_usage.pass_uniforms_bytes
    );
    let _ = writeln!(r, "      \"total\": {}", buffer_usage.total_bytes());
    let _ = writeln!(r, "    }},");
    let _ = writeln!(
        r,
        "    \"host_uploads\": [\"GpuClusterBounds (sphere/cone/errors)\", \"GpuClusterInstance (transforms/mesh_info)\", \"GpuClusterDagNode (parent/first_child/child_count/flags)\", \"child index adjacency list\", \"(instance, root) top-frontier seed only\", \"pass uniforms\", \"state template: zero counters + seeded frontier length\", \"dispatch args template: top-level x seeded from the root count only\"],"
    );
    let _ = writeln!(r, "    \"selection_computed_on_cpu\": false,");
    let _ = writeln!(r, "    \"selected_ids_uploaded\": false,");
    let _ = writeln!(r, "    \"supports_hiz_occlusion\": false,");
    let _ = writeln!(r, "    \"setup_ms\": {setup_ms:.3}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"sweep\": {{");
    let _ = writeln!(r, "    \"views\": {},", views.len());
    let _ = writeln!(r, "    \"views_matching_cpu_oracle\": {views_cpu},");
    let _ = writeln!(r, "    \"views_matching_flat_gpu_cull\": {views_flat},");
    let _ = writeln!(
        r,
        "    \"views_matching_cpu_oracle_record_fields\": {views_records},"
    );
    let _ = writeln!(
        r,
        "    \"views_matching_cpu_oracle_draw_args\": {views_draw_args},"
    );
    let _ = writeln!(
        r,
        "    \"views_matching_cpu_oracle_level_stats\": {views_stats},"
    );
    let _ = writeln!(r, "    \"views_deterministic_repeat\": {views_repeat},");
    let _ = writeln!(
        r,
        "    \"views_zero_ancestor_overlap\": {views_overlap_zero},"
    );
    let _ = writeln!(r, "    \"min_hierarchy_nodes_visited\": {min_visited},");
    let _ = writeln!(r, "    \"max_hierarchy_nodes_visited\": {max_visited},");
    let _ = writeln!(
        r,
        "    \"min_visited_fraction_of_flat\": {min_visited_fraction:.6},"
    );
    let _ = writeln!(
        r,
        "    \"max_visited_fraction_of_flat\": {max_visited_fraction:.6},"
    );
    let _ = writeln!(r, "    \"hierarchy_runs_per_view\": 2,");
    let _ = writeln!(
        r,
        "    \"views_indirect_counts_match_frontier\": {views_indirect},"
    );
    let _ = writeln!(
        r,
        "    \"views_indirect_counts_deterministic_repeat\": {views_repeat_counts},"
    );
    let _ = writeln!(
        r,
        "    \"views_with_fewer_workgroups_than_static\": {views_with_fewer_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"views_with_empty_frontier_levels\": {views_with_empty_frontier_levels},"
    );
    let _ = writeln!(
        r,
        "    \"cull_dispatches_per_cull\": {cull_dispatches_per_cull}, \"prepare_dispatches_per_cull\": {prepare_dispatches_per_cull}, \"total_compute_dispatches_per_cull\": {total_compute_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_per_cull\": {total_workgroups_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_all_views_one_run\": {total_static_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_all_views_two_runs\": {total_static_workgroups_two_runs},"
    );
    let _ = writeln!(
        r,
        "    \"indirect_workgroups_all_views_first_run\": {total_indirect_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"indirect_workgroups_all_views_second_run\": {total_indirect_workgroups_second},"
    );
    let _ = writeln!(
        r,
        "    \"prepare_workgroups_all_views_two_runs\": {total_prepare_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"workgroup_reduction_fraction_vs_static\": {workgroup_reduction_fraction:.6},"
    );
    let _ = writeln!(
        r,
        "    \"min_indirect_workgroups_per_cull\": {min_indirect_workgroups}, \"max_indirect_workgroups_per_cull\": {max_indirect_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"mean_indirect_workgroups_per_cull\": {mean_indirect_workgroups:.3}, \"median_indirect_workgroups_per_cull\": {median_indirect_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"per_level_static_workgroups\": {},",
        u32_array(&per_level_static_workgroups)
    );
    let _ = writeln!(
        r,
        "    \"per_level_indirect_workgroups_sum\": {},",
        u64_array(&per_level_indirect_sum)
    );
    let _ = writeln!(
        r,
        "    \"per_level_indirect_workgroups_mean\": {},",
        f64_array(&per_level_indirect_mean)
    );
    let _ = writeln!(
        r,
        "    \"total_hierarchy_cull_dispatches\": {total_hierarchy_dispatches},"
    );
    let _ = writeln!(
        r,
        "    \"total_hierarchy_prepare_dispatches\": {total_prepare_dispatches},"
    );
    let _ = writeln!(
        r,
        "    \"total_hierarchy_compute_dispatches\": {total_compute_dispatches},"
    );
    let _ = writeln!(
        r,
        "    \"total_hierarchy_workgroups_dispatched\": {total_hierarchy_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"hierarchy_encode_submit_readback_wall_ms_sum\": {sweep_hierarchy_wall_ms:.3},"
    );
    let _ = writeln!(
        r,
        "    \"cpu_oracle_wall_ms_sum\": {sweep_cpu_oracle_wall_ms:.3},"
    );
    let _ = writeln!(
        r,
        "    \"total_flat_gpu_cull_dispatches\": {total_flat_dispatches},"
    );
    let _ = writeln!(
        r,
        "    \"sweep_selection_hash_fnv1a64\": \"0x{sweep_hash_first:016x}\","
    );
    let _ = writeln!(
        r,
        "    \"sweep_selection_hash_second_run\": \"0x{sweep_hash_second:016x}\","
    );
    let _ = writeln!(
        r,
        "    \"sweep_wall_ms_including_readbacks\": {sweep_wall_ms:.3}"
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"views\": [");
    for (i, v) in views.iter().enumerate() {
        let comma = if i + 1 == views.len() { "" } else { "," };
        let _ = writeln!(r, "    {{");
        let _ = writeln!(
            r,
            "      \"view\": {i}, \"distance_m\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2}, \"near\": {:.4}, \"far\": {:.3},",
            v.distance, v.fov, v.target_x, v.err_px, v.near, v.far
        );
        let _ = writeln!(
            r,
            "      \"flags\": {}, \"selected_clusters\": {}, \"selected_triangles\": {}, \"selected_index_count\": {},",
            DEFAULT_CULL_FLAGS, v.selected, v.selected_triangles, v.selected_index_count
        );
        let _ = writeln!(
            r,
            "      \"selected_by_lod\": {},",
            u32_array(&v.selected_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"visited_by_lod\": {},",
            u32_array(&v.visited_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"frontier_len_by_lod\": {},",
            u32_array(&v.frontier_len)
        );
        let _ = writeln!(
            r,
            "      \"frustum_culled_by_lod\": {},",
            u32_array(&v.frustum_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"backface_culled_by_lod\": {},",
            u32_array(&v.backface_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"descended_by_lod\": {},",
            u32_array(&v.descended_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"children_enqueued_by_lod\": {},",
            u32_array(&v.children_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"hierarchy_nodes_visited\": {}, \"flat_total_tested\": {}, \"visited_fraction\": {:.6},",
            v.visited,
            v.flat_total_tested,
            v.visited as f64 / v.flat_total_tested.max(1) as f64
        );
        let _ = writeln!(
            r,
            "      \"static_workgroups_by_lod\": {}, \"indirect_workgroups_by_lod\": {},",
            u32_array(&v.static_workgroups_by_lod),
            u32_array(&v.indirect_workgroups_by_lod)
        );
        let _ = writeln!(
            r,
            "      \"static_workgroups_total\": {}, \"indirect_workgroups_total\": {}, \"indirect_workgroups_total_second\": {},",
            v.static_workgroups_total, v.indirect_workgroups_total, v.indirect_workgroups_total_second
        );
        let _ = writeln!(
            r,
            "      \"workgroups_saved\": {}, \"workgroup_reduction_fraction\": {:.6},",
            v.static_workgroups_total.saturating_sub(v.indirect_workgroups_total),
            1.0 - v.indirect_workgroups_total as f64 / v.static_workgroups_total.max(1) as f64
        );
        let _ = writeln!(
            r,
            "      \"indirect_counts_match_frontier\": {}, \"indirect_within_static_ceiling\": {}, \"repeat_counts_match\": {},",
            v.indirect_counts_match_frontier, v.indirect_within_static_ceiling, v.repeat_counts_match
        );
        let _ = writeln!(
            r,
            "      \"matches_cpu_oracle\": {}, \"matches_flat_gpu_cull\": {}, \"deterministic_repeat\": {}, \"records_match\": {}, \"draw_args_match\": {}, \"level_stats_match\": {},",
            v.cpu_match,
            v.flat_match,
            v.repeat_match,
            v.records_match,
            v.draw_args_match,
            v.stats_match
        );
        let _ = writeln!(
            r,
            "      \"ancestor_overlap_violations\": {},",
            v.overlap_violations
        );
        let _ = writeln!(
            r,
            "      \"hash_gpu_fnv1a64\": \"0x{:016x}\", \"hash_gpu_second_fnv1a64\": \"0x{:016x}\", \"hash_cpu_fnv1a64\": \"0x{:016x}\", \"hash_flat_gpu_fnv1a64\": \"0x{:016x}\",",
            v.hash_gpu, v.hash_gpu_second, v.hash_cpu, v.hash_flat
        );
        let _ = writeln!(
            r,
            "      \"hierarchy_encode_submit_readback_wall_ms\": {:.3}, \"cpu_oracle_ms\": {:.3}",
            v.hierarchy_ms, v.cpu_ms
        );
        let _ = writeln!(r, "    }}{comma}");
    }
    let _ = writeln!(r, "  ],");
    let _ = writeln!(r, "  \"primary_view_index\": {primary_idx},");
    let _ = writeln!(r, "  \"primary_view\": {{");
    let _ = writeln!(
        r,
        "    \"distance_m\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2}, \"near\": {:.4}, \"far\": {:.3},",
        primary.distance, primary.fov, primary.target_x, primary.err_px, primary.near, primary.far
    );
    let _ = writeln!(
        r,
        "    \"selected_clusters\": {}, \"selected_triangles\": {}, \"selected_by_lod\": {},",
        primary.selected,
        primary.selected_triangles,
        u32_array(&primary.selected_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"hierarchy_nodes_visited\": {}, \"flat_total_tested\": {}, \"visited_fraction\": {:.6},",
        primary.visited,
        primary.flat_total_tested,
        primary.visited as f64 / primary.flat_total_tested.max(1) as f64
    );
    let _ = writeln!(
        r,
        "    \"visited_by_lod\": {}, \"frontier_len_by_lod\": {}, \"frustum_culled_by_lod\": {}, \"backface_culled_by_lod\": {}, \"descended_by_lod\": {}, \"children_enqueued_by_lod\": {},",
        u32_array(&primary.visited_by_lod),
        u32_array(&primary.frontier_len),
        u32_array(&primary.frustum_by_lod),
        u32_array(&primary.backface_by_lod),
        u32_array(&primary.descended_by_lod),
        u32_array(&primary.children_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"cull_dispatches_per_cull\": {cull_dispatches_per_cull}, \"prepare_dispatches_per_cull\": {prepare_dispatches_per_cull}, \"total_compute_dispatches_per_cull\": {total_compute_dispatches_per_cull},"
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_by_lod\": {}, \"indirect_workgroups_by_lod\": {},",
        u32_array(&primary.static_workgroups_by_lod),
        u32_array(&primary.indirect_workgroups_by_lod)
    );
    let _ = writeln!(
        r,
        "    \"static_workgroups_total\": {}, \"indirect_workgroups_total\": {}, \"workgroups_saved\": {}, \"workgroup_reduction_fraction\": {:.6},",
        primary.static_workgroups_total,
        primary.indirect_workgroups_total,
        primary.static_workgroups_total.saturating_sub(primary.indirect_workgroups_total),
        1.0 - primary.indirect_workgroups_total as f64 / primary.static_workgroups_total.max(1) as f64
    );
    let _ = writeln!(
        r,
        "    \"hash_gpu_fnv1a64\": \"0x{:016x}\", \"hash_gpu_second_fnv1a64\": \"0x{:016x}\", \"hash_cpu_fnv1a64\": \"0x{:016x}\", \"hash_flat_gpu_fnv1a64\": \"0x{:016x}\"",
        primary.hash_gpu, primary.hash_gpu_second, primary.hash_cpu, primary.hash_flat
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(
        r,
        "    \"all_views_gpu_equals_cpu_oracle\": {},",
        views_cpu == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_gpu_equals_flat_gpu_cull\": {},",
        views_flat == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_record_fields_equal\": {},",
        views_records == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_draw_args_equal\": {},",
        views_draw_args == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_level_stats_equal\": {},",
        views_stats == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_deterministic_repeat\": {},",
        views_repeat == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_no_ancestor_overlap\": {},",
        views_overlap_zero == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_indirect_counts_match_frontier\": {},",
        views_indirect == views.len()
    );
    let _ = writeln!(
        r,
        "    \"all_views_indirect_counts_deterministic_repeat\": {},",
        views_repeat_counts == views.len()
    );
    let _ = writeln!(
        r,
        "    \"indirect_workgroups_identical_across_two_runs\": {},",
        total_indirect_workgroups == total_indirect_workgroups_second
    );
    let _ = writeln!(
        r,
        "    \"views_with_fewer_workgroups_than_static\": {views_with_fewer_workgroups},"
    );
    let _ = writeln!(
        r,
        "    \"sweep_hash_identical_across_two_runs\": {},",
        sweep_hash_first == sweep_hash_second
    );
    let _ = writeln!(r, "    \"all_checks_pass\": {}", all_ok);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limitations\": [");
    let limitations = [
        "Indirect per-level dispatch: four level-synchronous cull dispatches (dispatch_workgroups_indirect, top -> LOD0) plus three single-invocation prepare dispatches per cull. The prepare pass reads the finished GPU frontier_len and writes the next level's [ceil(len/64), 1, 1] args; cull dispatch call count is unchanged (4), total compute dispatches per cull rise from 4 to 7.",
        "The actual per-level grid is ceil(frontier_len/64) with a 1-workgroup floor for non-empty levels (clamped to the static ceiling); an empty frontier level still dispatches one early-out workgroup. The grid is driven only by the GPU frontier length, never by a CPU selection readback.",
        "No GPU Hi-Z / occlusion in the hierarchy kernel (the flat cs_cull_clusters Hi-Z path is unchanged); CULL_FLAG_HIZ_OCCLUSION is still rejected by encode_cull. This proof measured dispatch/workgroup reduction only, no Hi-Z gain.",
        "Readback is required to verify the cut: the proof does 2 state/output readback submits per view (state+dispatch args, then outputs) and re-runs the cull for determinism. There is no steady-state zero-readback draw loop and no GPU timing; wall milliseconds are CPU submit/map time, not GPU frame time.",
        "Single ClusteredMesh per culler, instances must address mesh 0 with mesh_info[1] >= node count (same precondition as the CPU hier oracle). Multi-mesh scene traversal is not implemented.",
        "hierarchy_encode_submit_readback_wall_ms and cpu_oracle_ms are CPU wall-clock timings including queue submission and staging maps; they are not GPU frame time. The added prepare dispatches cost a little encode/submit time on the CPU side.",
        "single hardware adapter/backend (this host); no claim about other GPUs, WebGPU browser backends or performance parity.",
        "The mesh is a deterministic procedural displaced sphere, not an authored asset; the 50 camera specs are identical to the G3e/G3l hierarchy proofs for comparability.",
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
        "sweep: {} views, cpu_oracle={} flat_gpu={} record_fields={} draw_args={} stats={} repeat={} overlap_zero={} sweep_hash=0x{:016x}",
        views.len(),
        views_cpu,
        views_flat,
        views_records,
        views_draw_args,
        views_stats,
        views_repeat,
        views_overlap_zero,
        sweep_hash_first
    );
    println!(
        "indirect: static_workgroups/cull={} indirect_workgroups/cull min={} max={} mean={:.2} median={} total_saved={}/{} ({:.2}%)",
        total_workgroups_per_cull,
        min_indirect_workgroups,
        max_indirect_workgroups,
        mean_indirect_workgroups,
        median_indirect_workgroups,
        total_static_workgroups - total_indirect_workgroups,
        total_static_workgroups,
        workgroup_reduction_fraction * 100.0
    );
    println!(
        "primary view {primary_idx}: selected={} tris={} visited={}/{} lod={:?} static_wg={:?} indirect_wg={:?} hash=0x{:016x}",
        primary.selected,
        primary.selected_triangles,
        primary.visited,
        primary.flat_total_tested,
        primary.selected_by_lod,
        primary.static_workgroups_by_lod,
        primary.indirect_workgroups_by_lod,
        primary.hash_gpu
    );
    println!("wrote {}", receipt_path.display());
    if !all_ok {
        return Err(format!(
            "GPU hierarchy verification failed: cpu={views_cpu}/{} flat={views_flat}/{} records={views_records}/{} draw_args={views_draw_args}/{} stats={views_stats}/{} repeat={views_repeat}/{} overlap_zero={views_overlap_zero}/{} sweep_hash_equal={}",
            views.len(), views.len(), views.len(), views.len(), views.len(), views.len(), views.len(), sweep_hash_first == sweep_hash_second
        )
        .into());
    }
    Ok(())
}
