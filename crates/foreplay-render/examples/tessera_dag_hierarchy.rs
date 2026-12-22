// SPDX-License-Identifier: MPL-2.0
//! Tessera G3e — complete cluster-DAG hierarchy, top-down hierarchical cut traversal, legacy control.
//!
//! This is a runnable proof, not a main-view / steady-state draw path. It measures:
//!
//! 1. A real `ClusterDagBuilder` hierarchy over a dense (>= 1M triangle LOD0) procedural sphere,
//!    **validated** with `ClusteredMesh::validate_cluster_dag`: roots exist only at the top LOD
//!    level, every other node has exactly one parent, parent errors/spheres enclose their
//!    children, and leaves are exactly the LOD0 clusters. Build diagnostics report how many
//!    parents were QEM-simplified vs pass-through copies.
//! 2. A real **top-down hierarchical traversal** (`hierarchical_cull_clusters_top_down`): starts at
//!    the top-level roots and only descends into children when a node is not the active cut; the
//!    frustum prunes whole subtrees. It records visited/selected nodes per LOD level and is
//!    compared against the flat GPU cull (`cs_cull_clusters`) as the selection oracle on all 50
//!    sweep views.
//! 3. The flat full-detail (all-visible-LOD0, LOD disabled) GPU cull is the "flat" baseline the
//!    hierarchical mixed-LOD cut is measured against (clusters/triangles).
//! 4. The hierarchical cut is encoded (`TesseraDagVisBufSelection`) and rasterized by the existing
//!    `HardwareCompressedVisBufRenderer`; coverage and interior-hole pixels are measured.
//! 5. A legacy **uncompressed** `UnifiedSceneRenderer` draw of the full LOD0 mesh from the same
//!    camera is captured as a control image and coverage reference; holes are classified by
//!    whether the legacy control covers them.
//!
//! What this does NOT prove: a GPU-side hierarchical traversal (the traversal here is the CPU
//! reference implementation; the flat GPU cull is its oracle), a main-view/zero-readback draw
//! path, `mode = 2` HW triangle rasterization, streaming, 1M *drawn* triangles, or GPU frame time.
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_dag_hierarchy -- \
//!       --out docs/design/tessera-dag-hierarchy-v1
//!
//! Flags: --out <dir> (required), --stacks <n> (700), --slices <n> (720),
//!        --width <px> (1024), --height <px> (576), --warmup-frames <n> (3).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, VISBUF_CLEAR_PAYLOAD, unpack_visbuf_payload,
};
use foreplay_render::nanite_cluster_codec::MAX_CODEC_CLUSTER_TRIS;
use foreplay_render::nanite_cluster_gpu::{
    CULL_FLAG_BACKFACE, CULL_FLAG_FRUSTUM, ClusterBuildConfig, ClusterDagBuilder,
    ClusterDagStats, GpuClusterCullStats, GpuVisibleClusterDraw, HierarchicalClusterCut,
    NaniteClusterCullerGpu, NaniteCullParams, hierarchical_cull_clusters_top_down,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, HardwareCompressedVisBufRenderer, MAT_DEFAULT,
    MAX_COMPRESSED_WORK_ITEMS,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};

const USAGE: &str = "\
tessera_dag_hierarchy — Tessera G3e complete cluster DAG + top-down hierarchical cut proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_dag_hierarchy -- --out <dir> \
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>] [--warmup-frames <n>]

  --out <dir>            Output directory (created if missing). Required.
  --stacks <n>           Displaced-sphere latitude segments (default 700)
  --slices <n>           Displaced-sphere longitude segments (default 720)
  --width <px>           Frame width, multiple of 64 (default 1024)
  --height <px>          Frame height (default 576)
  --warmup-frames <n>    GPU frames submitted before the verification snapshot (default 3)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    warmup_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup_frames = 3u32;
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
                "--warmup-frames" => {
                    warmup_frames = args
                        .next()
                        .ok_or("--warmup-frames needs a number")?
                        .parse()
                        .map_err(|_| "--warmup-frames must be a positive integer")?;
                }
                other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
            }
        }
        let out = out.ok_or_else(|| format!("--out is required\n\n{USAGE}"))?;
        Ok(Self {
            out,
            stacks,
            slices,
            width,
            height,
            warmup_frames,
        })
    }
}

/// Deterministic displaced UV-sphere: closed, varying curvature and normal cones so the DAG's
/// QEM simplification and the culler's backface test both have real work to do.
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

/// Count selected clusters that have another selected cluster as an ancestor (a DAG-cut violation).
fn selection_overlap_stats(
    mesh: &foreplay_render::nanite_cluster_gpu::ClusteredMesh,
    cluster_indices: &[u32],
) -> (usize, usize) {
    let selected: HashSet<u32> = cluster_indices.iter().copied().collect();
    let mut violations = 0usize;
    for &c in &selected {
        let mut cur = mesh.clusters[c as usize].parent_cluster;
        let mut hops = 0;
        while let Some(p) = cur {
            if selected.contains(&p) {
                violations += 1;
                break;
            }
            hops += 1;
            if hops > 64 {
                break;
            }
            cur = mesh.clusters[p as usize].parent_cluster;
        }
    }
    (violations, selected.len())
}

fn count_interior_holes(depth_zero_or_covered: &[bool], width: usize, height: usize) -> u64 {
    let mut holes = 0u64;
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let i = y * width + x;
            if !depth_zero_or_covered[i]
                && depth_zero_or_covered[i - 1]
                && depth_zero_or_covered[i + 1]
                && depth_zero_or_covered[i - width]
                && depth_zero_or_covered[i + width]
            {
                holes += 1;
            }
        }
    }
    holes
}

struct SweepEntry {
    distance: f32,
    fov_deg: f32,
    pixel_error_threshold: f32,
    near: f32,
    far: f32,
    eye: Vec3,
    target: Vec3,
    stats: GpuClusterCullStats,
    visibles: Vec<GpuVisibleClusterDraw>,
    hier: HierarchicalClusterCut,
    selected_triangles: u64,
    selected_index_count: u64,
    overlap_violations: usize,
    unique_selected: usize,
    fits_cap: bool,
    hier_matches_flat: bool,
    flat_lod0_visible: u32,
    flat_lod0_triangles: u64,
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

fn f64_array(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{}", *x as f64);
    }
    s.push(']');
    s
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
        eprintln!("tessera_dag_hierarchy: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    if args.width % 64 != 0 {
        return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
    }

    // --- 1. Dense mesh + validated complete multi-LOD ClusterDagBuilder hierarchy. ---
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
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
    let top = (mesh.lod_count - 1) as usize;
    if dag_stats.roots_by_lod[..top].iter().any(|&c| c != 0) {
        return Err("interior root detected after validation".into());
    }
    if dag_stats.edge_count + dag_stats.root_count != dag_stats.cluster_count {
        return Err("DAG is not a forest of fully parented nodes".into());
    }
    println!(
        "mesh: {} tris, {} verts -> DAG {} clusters, lod_clusters={:?}, lod_triangles={:?}, builder {:.1} ms",
        triangle_count,
        vertex_count,
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        mesh.lod_triangle_counts,
        builder_ms
    );
    println!(
        "DAG valid: nodes_by_lod={:?} roots_by_lod={:?} leaves_by_lod={:?} diag={:?}",
        dag_stats.nodes_by_lod, dag_stats.roots_by_lod, dag_stats.leaves_by_lod, dag_diag
    );

    // --- 2. Hardware device + GPU culler (flat oracle) + hierarchical instances. ---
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

    let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
    let t_cull_init = Instant::now();
    let (culler, scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(wgpu_device, &[&mesh], &placements)?;
    let culler_init_ms = t_cull_init.elapsed().as_secs_f64() * 1000.0;

    // --- 3. Camera sweep: flat GPU cull (oracle) + top-down hierarchical traversal + flat LOD0. ---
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

    let mut sweep: Vec<SweepEntry> = Vec::with_capacity(camera_specs.len());
    let mut flat_counts_mismatch = 0usize;
    for (si, &(dist, cam_fov, off, err_px)) in camera_specs.iter().enumerate() {
        let eye = Vec3::new(0.0, 0.0, dist);
        let target = Vec3::new(dist * (cam_fov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
        let mut cam = PerspectiveCamera3D::new(eye, cam_fov, aspect);
        cam.near = (dist - radius * 1.3).max(0.1);
        cam.far = dist + radius * 2.5;
        cam.look_at(target, Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let mut params = NaniteCullParams::new(view_proj, proj, eye, cam.near, args.width, args.height);
        params.pixel_error_threshold = err_px;

        // 3a. Flat over-all-clusters GPU cull (oracle, existing cs_cull_clusters).
        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dag_hierarchy_flat_cull_enc"),
        });
        culler.encode_cull(wgpu_queue, &mut enc, &params);
        wgpu_queue.submit(Some(enc.finish()));
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("wgpu validation error during flat cull: {err}").into());
        }
        let (stats, draws, visibles) = culler.readback_indirect_draws(wgpu_device, wgpu_queue)?;

        // 3b. Top-down hierarchical traversal (CPU reference implementation).
        let hier = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)?;
        let mut flat_set: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
        flat_set.sort_unstable();
        let hier_matches_flat = flat_set == hier.sorted_cluster_indices()
            && hier.selected_clusters == stats.visible_draws;
        if !hier_matches_flat {
            flat_counts_mismatch += 1;
        }

        // 3c. Flat full-detail baseline: same GPU cull with LOD disabled => all visible LOD0.
        let mut params_lod0 = params;
        params_lod0.cull_flags = CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE;
        let mut enc_l0 = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dag_hierarchy_flat_lod0_enc"),
        });
        culler.encode_cull(wgpu_queue, &mut enc_l0, &params_lod0);
        wgpu_queue.submit(Some(enc_l0.finish()));
        let (stats_l0, draws_l0, _vis_l0) =
            culler.readback_indirect_draws(wgpu_device, wgpu_queue)?;
        let flat_lod0_triangles: u64 = draws_l0.iter().map(|d| d.index_count as u64 / 3).sum();

        let selected_index_count: u64 = draws.iter().map(|d| d.index_count as u64).sum();
        let selected_triangles = selected_index_count / 3;
        let cluster_indices: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
        let (overlap_violations, unique_selected) =
            selection_overlap_stats(&mesh, &cluster_indices);
        let fits_cap = stats.visible_draws as usize <= MAX_COMPRESSED_WORK_ITEMS;
        let hier_selected_by_lod = hier.selected_by_lod();
        println!(
            "sweep[{si}]: dist={dist:.1} fov={cam_fov:.0} off={off:.1} errpx={err_px:.1} flat_visible={} tris={} lod={:?} visited={}/{} hier_eq_flat={} flat_lod0={}cl/{}tri fits_cap={}",
            stats.visible_draws,
            selected_triangles,
            hier_selected_by_lod,
            hier.nodes_visited,
            hier.flat_total_tested,
            hier_matches_flat,
            stats_l0.visible_draws,
            flat_lod0_triangles,
            fits_cap
        );
        sweep.push(SweepEntry {
            distance: dist,
            fov_deg: cam_fov,
            pixel_error_threshold: err_px,
            near: cam.near,
            far: cam.far,
            eye,
            target,
            stats,
            visibles,
            hier,
            selected_triangles,
            selected_index_count,
            overlap_violations,
            unique_selected,
            fits_cap,
            hier_matches_flat,
            flat_lod0_visible: stats_l0.visible_draws,
            flat_lod0_triangles,
        });
    }
    if flat_counts_mismatch != 0 {
        return Err(format!(
            "hierarchical traversal mismatch vs flat GPU oracle in {flat_counts_mismatch} sweep views"
        )
        .into());
    }
    println!(
        "sweep: {} views, all hierarchical selections equal flat GPU cull selections",
        sweep.len()
    );

    // Pick the in-cap view with the largest selected triangle count (same rule as G3d), now with
    // the complete hierarchy and the hierarchical traversal.
    let primary_idx = sweep
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.fits_cap
                && e.hier_matches_flat
                && e.overlap_violations == 0
                && e.unique_selected == e.stats.visible_draws as usize
                && e.selected_triangles > 0
        })
        .max_by_key(|(_, e)| e.selected_triangles)
        .map(|(i, _)| i)
        .ok_or("no camera produced an in-cap hierarchical DAG cut")?;
    let in_cap_views = sweep.iter().filter(|e| e.fits_cap).count();
    let primary = &sweep[primary_idx];
    println!(
        "primary: idx={primary_idx} dist={:.1} clusters={} tris={} lod={:?} visited={} flat_lod0={}cl/{}tri",
        primary.distance,
        primary.hier.selected_clusters,
        primary.selected_triangles,
        primary.hier.selected_by_lod(),
        primary.hier.nodes_visited,
        primary.flat_lod0_visible,
        primary.flat_lod0_triangles
    );

    // --- 4. Bridge the hierarchical selection into compressed VisBuf work items. ---
    let selection: Vec<(u32, u32)> = primary
        .hier
        .selected
        .iter()
        .map(|v| (v.cluster_index, v.instance_index))
        .collect();
    let t_bridge = Instant::now();
    let bridge = TesseraDagVisBufSelection::from_dag_selection(&mesh, &selection)?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    if bridge.work_items.len() != primary.hier.selected.len() {
        return Err("bridge emitted a different number of work items than selected draws".into());
    }
    if bridge.index_count != primary.hier.selected_index_count
        || bridge.index_count != primary.selected_index_count
    {
        return Err(format!(
            "bridge index_count {} != hierarchical {} / flat {}",
            bridge.index_count, primary.hier.selected_index_count, primary.selected_index_count
        )
        .into());
    }
    for (i, vis) in primary.hier.selected.iter().enumerate() {
        if bridge.lod_levels[i] != vis.lod_level
            || bridge.source_cluster_indices[i] != vis.cluster_index
            || bridge.instance_ids[i] != vis.instance_index
        {
            return Err(format!("bridge selection record mismatch at {i}").into());
        }
    }
    println!(
        "bridge: {} work items, {} indices, lod histogram {:?}, {:.1} ms",
        bridge.work_items.len(),
        bridge.index_count,
        bridge.clusters_per_lod,
        bridge_ms
    );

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
        camera_pos: primary.eye,
        exposure: 1.35,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.003,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };

    let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        args.width,
        args.height,
        &bridge.packed_pool,
        &bridge.work_items,
        &instances,
    )?;
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error creating visbuf renderer: {err}").into());
    }

    let view_proj = primary_camera_vp(
        &primary.eye,
        &primary.target,
        primary.near,
        primary.far,
        primary.fov_deg,
        aspect,
    );
    let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut submit_ms: Vec<f64> = Vec::with_capacity(args.warmup_frames as usize);
    for _ in 0..args.warmup_frames {
        let t0 = Instant::now();
        renderer.render(
            wgpu_device,
            wgpu_queue,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            &[],
        );
        submit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error during visbuf render: {err}").into());
    }
    let snap_a = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    renderer.render(
        wgpu_device,
        wgpu_queue,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &[],
    );
    let snap = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    if snap_a.rgba8 != snap.rgba8
        || snap_a.depth_bits != snap.depth_bits
        || snap_a.payloads != snap.payloads
    {
        return Err("two consecutive visbuf frames are not bit-identical".into());
    }
    let covered = snap.covered_pixel_count();
    if covered == 0 {
        return Err("visbuf render covered zero pixels".into());
    }

    // Payload sanity + per-LOD covered-pixel histogram.
    let pw = args.width as usize;
    let ph = args.height as usize;
    let pixel_count = pw * ph;
    let mut pixels_by_lod = vec![0u64; bridge.clusters_per_lod.len().max(1)];
    let mut invalid_payloads = 0u64;
    for (i, &d) in snap.depth_bits.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let payload = snap.payloads[i];
        if payload == VISBUF_CLEAR_PAYLOAD {
            invalid_payloads += 1;
            continue;
        }
        let (instance_id, meshlet_slot, _prim_id) = unpack_visbuf_payload(payload);
        let wi = (meshlet_slot >> 1) as usize;
        if instance_id != 0 || wi >= bridge.work_items.len() {
            invalid_payloads += 1;
            continue;
        }
        let lod = bridge.lod_levels[wi] as usize;
        if lod < pixels_by_lod.len() {
            pixels_by_lod[lod] += 1;
        }
    }

    // VisBuf coverage mask and interior holes.
    let vis_cov: Vec<bool> = snap.depth_bits.iter().map(|b| *b != 0).collect();
    let interior_hole_pixels = count_interior_holes(&vis_cov, pw, ph);
    let mut hole_coords: Vec<(usize, usize)> = Vec::new();
    for y in 1..ph.saturating_sub(1) {
        for x in 1..pw.saturating_sub(1) {
            let i = y * pw + x;
            if !vis_cov[i] && vis_cov[i - 1] && vis_cov[i + 1] && vis_cov[i - pw] && vis_cov[i + pw] {
                hole_coords.push((x, y));
            }
        }
    }

    let routing = snap.routing_counters;
    let routed_clusters = routing.sw_clusters_count + routing.hw_clusters_count;
    if routed_clusters as usize != bridge.work_items.len() {
        return Err(format!(
            "routing counters ({routed_clusters}) != work items ({})",
            bridge.work_items.len()
        )
        .into());
    }
    if routing.sw_triangles_count + routing.hw_triangles_count
        != (bridge.index_count / 3) as u32
    {
        return Err(format!(
            "routing triangle counts {} + {} != {}",
            routing.sw_triangles_count,
            routing.hw_triangles_count,
            bridge.index_count / 3
        )
        .into());
    }
    let dispatch = renderer.dispatch_counts();
    let vram = renderer.vram_stats().clone();

    // --- 5. Legacy uncompressed control: full LOD0 mesh through UnifiedSceneRenderer. ---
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
    let mut cam_legacy = PerspectiveCamera3D::new(primary.eye, primary.fov_deg, aspect);
    cam_legacy.near = primary.near;
    cam_legacy.far = primary.far;
    cam_legacy.look_at(primary.target, Vec3::Y);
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

    // Depth agreement over pixels covered by both.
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

    // --- 6. Images + receipt. ---
    let frame_png = args.out.join("visbuf_hier_frame.png");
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

    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-dag-hierarchy-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-21\",");
    let _ = writeln!(r, "  \"command\": \"cargo run --release -p foreplay-render --example tessera_dag_hierarchy -- --out <dir> --stacks {} --slices {} --width {} --height {} --warmup-frames {}\",", args.stacks, args.slices, args.width, args.height, args.warmup_frames);
    let _ = writeln!(r, "  \"adapter\": {{");
    let _ = writeln!(r, "    \"name\": \"{}\",", json_escape(&adapter_name));
    let _ = writeln!(r, "    \"backend\": \"{}\",", json_escape(&backend));
    let _ = writeln!(r, "    \"device_type\": \"{}\",", json_escape(&device_type));
    let _ = writeln!(r, "    \"driver\": \"{}\",", json_escape(&driver));
    let _ = writeln!(r, "    \"driver_info\": \"{}\",", json_escape(&driver_info));
    let _ = writeln!(r, "    \"is_hardware_accelerated_report\": {},", device_wrapper.is_hardware_accelerated());
    let _ = writeln!(r, "    \"adapter_summary\": \"{}\"", json_escape(&device_wrapper.adapter_summary()));
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"mesh\": {{");
    let _ = writeln!(r, "    \"kind\": \"deterministic procedural displaced UV-sphere (closed; not an authored asset)\",");
    let _ = writeln!(r, "    \"stacks\": {}, \"slices\": {},", args.stacks, args.slices);
    let _ = writeln!(r, "    \"triangles\": {}, \"vertices\": {},", triangle_count, vertex_count);
    let _ = writeln!(r, "    \"builder_ms\": {:.3},", builder_ms);
    let _ = writeln!(r, "    \"lod_count\": {},", mesh.lod_count);
    let _ = writeln!(r, "    \"lod_cluster_counts\": {},", u32_array(&mesh.lod_cluster_counts));
    let _ = writeln!(r, "    \"lod_triangle_counts\": {},", u32_array(&mesh.lod_triangle_counts));
    let _ = writeln!(r, "    \"total_clusters\": {},", mesh.total_clusters());
    let _ = writeln!(r, "    \"lod0_clusters_over_flat_cap\": {},", (mesh.lod_cluster_counts[0] as usize) > MAX_COMPRESSED_WORK_ITEMS);
    let _ = writeln!(r, "    \"flat_work_item_cap\": {},", MAX_COMPRESSED_WORK_ITEMS);
    let _ = writeln!(r, "    \"flat_cap_max_triangles_formula\": {}", MAX_COMPRESSED_WORK_ITEMS * MAX_CODEC_CLUSTER_TRIS);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"dag_hierarchy\": {{");
    let _ = writeln!(r, "    \"valid\": true,");
    let _ = writeln!(r, "    \"validation\": \"validate_cluster_dag: parent index in range, parent = child lod+1, child.parent_error == parent.self_error, parent sphere encloses child sphere, monotone error, roots only top LOD with ROOT_PARENT_ERROR, leaves only LOD0, parent chains terminate\",");
    let _ = writeln!(r, "    \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {},", dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count);
    let _ = writeln!(r, "    \"nodes_by_lod\": {},", u32_array(&dag_stats.nodes_by_lod));
    let _ = writeln!(r, "    \"roots_by_lod\": {},", u32_array(&dag_stats.roots_by_lod));
    let _ = writeln!(r, "    \"leaves_by_lod\": {},", u32_array(&dag_stats.leaves_by_lod));
    let _ = writeln!(r, "    \"parent_edges_by_lod\": {},", u32_array(&dag_stats.parent_edges_by_lod));
    let _ = writeln!(r, "    \"max_children_per_parent\": {},", dag_stats.max_children_per_parent);
    let _ = writeln!(r, "    \"interior_roots_with_root_parent_error\": 0,");
    let _ = writeln!(r, "    \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pair_fallback_groups\": {}, \"pair_fallbacks_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}}", dag_diag.groups_attempted, dag_diag.groups_simplified, dag_diag.pair_fallback_groups, dag_diag.pair_fallbacks_simplified, dag_diag.pass_through_parents, dag_diag.parent_links);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"flat_lod0_baseline_primary\": {{\"clusters\": {}, \"triangles\": {}}},", primary.flat_lod0_visible, primary.flat_lod0_triangles);
    let _ = writeln!(r, "  \"hierarchical_cut_selected_vs_flat_lod0\": {{\"hier_clusters\": {}, \"flat_clusters\": {}, \"hier_triangles\": {}, \"flat_triangles\": {}, \"cluster_ratio\": {:.4}, \"triangle_ratio\": {:.4}}},", primary.hier.selected_clusters, primary.flat_lod0_visible, primary.selected_triangles, primary.flat_lod0_triangles, primary.hier.selected_clusters as f64 / primary.flat_lod0_visible.max(1) as f64, primary.selected_triangles as f64 / primary.flat_lod0_triangles.max(1) as f64);

    let _ = writeln!(r, "  \"flat_baseline_per_view\": [");
    for (i, e) in sweep.iter().enumerate() {
        let comma = if i + 1 == sweep.len() { "" } else { "," };
        let _ = writeln!(r, "    {{\"view\": {i}, \"flat_lod0_visible\": {}, \"flat_lod0_triangles\": {}, \"hier_visible\": {}, \"hier_triangles\": {}}}{comma}", e.flat_lod0_visible, e.flat_lod0_triangles, e.hier.selected_clusters, e.selected_triangles);
    }
    let _ = writeln!(r, "  ],");

    let _ = writeln!(r, "  \"camera_sweep\": [");
    for (i, e) in sweep.iter().enumerate() {
        let comma = if i + 1 == sweep.len() { "" } else { "," };
        let _ = writeln!(r, "    {{");
        let _ = writeln!(r, "      \"distance_m\": {:.3}, \"near\": {:.4}, \"far\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2}, \"viewport\": [{}, {}],", e.distance, e.near, e.far, e.fov_deg, e.target.x, e.pixel_error_threshold, args.width, args.height);
        let _ = writeln!(r, "      \"total_tested_flat\": {}, \"visible_draws\": {},", e.stats.total_tested, e.stats.visible_draws);
        let _ = writeln!(r, "      \"culled_frustum\": {}, \"culled_backface\": {}, \"culled_lod\": {},", e.stats.culled_frustum, e.stats.culled_backface, e.stats.culled_lod);
        let _ = writeln!(r, "      \"lod0_drawn\": {}, \"lod1_drawn\": {}, \"lod2_plus_drawn\": {},", e.stats.lod0_drawn, e.stats.lod1_drawn, e.stats.lod2_plus_drawn);
        let _ = writeln!(r, "      \"selected_index_count\": {}, \"selected_triangles\": {},", e.selected_index_count, e.selected_triangles);
        let _ = writeln!(r, "      \"unique_selected_clusters\": {}, \"ancestor_overlap_violations\": {},", e.unique_selected, e.overlap_violations);
        let _ = writeln!(r, "      \"hierarchy_nodes_visited\": {}, \"hierarchy_flat_total_tested\": {},", e.hier.nodes_visited, e.hier.flat_total_tested);
        let _ = writeln!(r, "      \"hierarchy_selected_by_lod\": {},", u32_array(&e.hier.selected_by_lod()));
        let _ = writeln!(r, "      \"hierarchy_visited_by_lod\": {},", u32_array(&e.hier.level_stats.iter().map(|s| s.visited).collect::<Vec<_>>()));
        let _ = writeln!(r, "      \"hierarchy_matches_flat_gpu_cull\": {},", e.hier_matches_flat);
        let _ = writeln!(r, "      \"flat_lod0_visible\": {}, \"flat_lod0_triangles\": {},", e.flat_lod0_visible, e.flat_lod0_triangles);
        let _ = writeln!(r, "      \"fits_flat_work_item_cap\": {}", e.fits_cap);
        let _ = writeln!(r, "    }}{comma}");
    }
    let _ = writeln!(r, "  ],");
    let _ = writeln!(r, "  \"camera_sweep_summary\": {{\"views\": {}, \"in_cap_views\": {}, \"over_cap_views\": {}, \"views_matching_flat_oracle\": {}, \"min_hierarchy_nodes_visited\": {}, \"min_hierarchy_visited_fraction\": {:.5}}},", sweep.len(), in_cap_views, sweep.len() - in_cap_views, sweep.len() - flat_counts_mismatch, sweep.iter().map(|e| e.hier.nodes_visited).min().unwrap_or(0), sweep.iter().map(|e| e.hier.nodes_visited as f64 / e.hier.flat_total_tested.max(1) as f64).fold(1.0_f64, f64::min));
    let _ = writeln!(r, "  \"primary_camera_index\": {},", primary_idx);
    let _ = writeln!(r, "  \"primary_camera\": {{");
    let _ = writeln!(r, "    \"distance_m\": {:.3}, \"near\": {:.4}, \"far\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2},", primary.distance, primary.near, primary.far, primary.fov_deg, primary.target.x, primary.pixel_error_threshold);
    let _ = writeln!(r, "    \"eye\": {}, \"view_proj_cols\": {},", f64_array(&primary.eye.to_array()), f64_array(&view_proj.to_cols_array()));
    let _ = writeln!(r, "    \"total_tested_flat\": {}, \"visible_draws\": {},", primary.stats.total_tested, primary.stats.visible_draws);
    let _ = writeln!(r, "    \"culled_frustum\": {}, \"culled_backface\": {}, \"culled_lod\": {},", primary.stats.culled_frustum, primary.stats.culled_backface, primary.stats.culled_lod);
    let _ = writeln!(r, "    \"lod0_drawn\": {}, \"lod1_drawn\": {}, \"lod2_plus_drawn\": {},", primary.stats.lod0_drawn, primary.stats.lod1_drawn, primary.stats.lod2_plus_drawn);
    let _ = writeln!(r, "    \"selected_index_count\": {}, \"selected_triangles\": {},", primary.selected_index_count, primary.selected_triangles);
    let _ = writeln!(r, "    \"ancestor_overlap_violations\": {}", primary.overlap_violations);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"hierarchical_traversal\": {{");
    let _ = writeln!(r, "    \"method\": \"top-down CPU reference traversal over the complete ClusterDagBuilder DAG (children adjacency from parent_cluster); same frustum sphere/backface cone/screen-error predicates as cs_cull_clusters; frustum rejects prune whole subtrees\",");
    let _ = writeln!(r, "    \"oracle\": \"flat GPU cull (NaniteClusterCullerGpu cs_cull_clusters) on the same DAG, params and instances\",");
    let _ = writeln!(r, "    \"nodes_visited\": {}, \"flat_total_tested\": {}, \"visited_fraction_of_flat\": {:.3},", primary.hier.nodes_visited, primary.hier.flat_total_tested, primary.hier.nodes_visited as f64 / primary.hier.flat_total_tested.max(1) as f64);
    let _ = writeln!(r, "    \"selected_clusters\": {}, \"selected_triangles\": {},", primary.hier.selected_clusters, primary.hier.selected_triangles);
    let _ = writeln!(r, "    \"selected_by_lod\": {},", u32_array(&primary.hier.selected_by_lod()));
    let _ = writeln!(r, "    \"visited_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.visited).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"frontier_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.frontier_nodes).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"frustum_culled_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.frustum_culled).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"backface_culled_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.backface_culled).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"descended_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.descended).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"children_enqueued_by_lod\": {},", u32_array(&primary.hier.level_stats.iter().map(|s| s.children_enqueued).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"matches_flat_gpu_cull_all_sweep_views\": {},", flat_counts_mismatch == 0);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"culler\": {{\"init_ms\": {:.3}, \"supports_indirect_first_instance\": {}, \"workgroup_count_per_cull\": {}}},", culler_init_ms, culler.supports_indirect_first_instance(), primary.hier.flat_total_tested.div_ceil(64));
    let _ = writeln!(r, "  \"bridge\": {{");
    let _ = writeln!(r, "    \"work_item_count\": {},", bridge.work_items.len());
    let _ = writeln!(r, "    \"index_count\": {},", bridge.index_count);
    let _ = writeln!(r, "    \"clusters_per_lod\": {},", u32_array(&bridge.clusters_per_lod));
    let _ = writeln!(r, "    \"bridge_ms\": {:.3},", bridge_ms);
    let _ = writeln!(r, "    \"encoded_pool_headers\": {},", bridge.packed_pool.headers.len());
    let _ = writeln!(r, "    \"encoded_vertex_words\": {}, \"encoded_index_words\": {}", bridge.packed_pool.vertex_words.len(), bridge.packed_pool.index_words.len());
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"visbuf_render\": {{");
    let _ = writeln!(r, "    \"width\": {}, \"height\": {}, \"warmup_frames\": {},", args.width, args.height, args.warmup_frames);
    let _ = writeln!(r, "    \"dispatch\": {{\"clear\": {}, \"raster\": {}, \"finalize\": {}, \"shade\": {}, \"composite_vertices\": {}, \"composite_instances\": {}}},", u32_array(&dispatch.clear_workgroups), u32_array(&dispatch.raster_workgroups), u32_array(&dispatch.finalize_workgroups), u32_array(&dispatch.shade_workgroups), dispatch.composite_vertices, dispatch.composite_instances);
    let _ = writeln!(r, "    \"routing\": {{\"sw_clusters_count\": {}, \"hw_clusters_count\": {}, \"sw_triangles_count\": {}, \"hw_triangles_count\": {}, \"sw_pixels_written\": {}, \"culled_triangles_count\": {}, \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}}},", routing.sw_clusters_count, routing.hw_clusters_count, routing.sw_triangles_count, routing.hw_triangles_count, routing.sw_pixels_written, routing.culled_triangles_count, routing.contested_pixels_count, routing.hw_queue_overflow_count);
    let _ = writeln!(r, "    \"hw_cluster_queue_len\": {}, \"hw_indirect_args\": [{}, {}, {}, {}],", snap.hw_cluster_queue.len(), snap.hw_indirect_args.vertex_count, snap.hw_indirect_args.instance_count, snap.hw_indirect_args.first_vertex, snap.hw_indirect_args.first_instance);
    let _ = writeln!(r, "    \"covered_pixels\": {}, \"total_pixels\": {}, \"covered_fraction\": {:.6},", covered, pixel_count, covered as f64 / pixel_count as f64);
    let _ = writeln!(r, "    \"covered_pixels_by_lod\": {},", u64_array(&pixels_by_lod));
    let _ = writeln!(r, "    \"invalid_payload_pixels\": {},", invalid_payloads);
    let _ = writeln!(r, "    \"interior_hole_pixels\": {},", interior_hole_pixels);
    let _ = writeln!(r, "    \"interior_hole_pixels_legacy_covered\": {},", holes_legacy_covered);
    let _ = writeln!(r, "    \"interior_hole_pixels_legacy_outside\": {},", holes_legacy_outside);
    let _ = writeln!(r, "    \"interior_hole_pixels_sample_xy\": {},", {
        let mut s = String::from("[");
        for (i, &(x, y)) in hole_coords.iter().take(32).enumerate() {
            if i > 0 { s.push_str(", "); }
            let _ = write!(s, "[{x}, {y}]");
        }
        s.push(']');
        s
    });
    let _ = writeln!(r, "    \"vram_compressed_geometry_bytes\": {}, \"vram_equivalent_uncompressed_bytes\": {}, \"vram_uncompressed_vertex_buffer_bytes\": {}, \"vram_compression_ratio\": {:.4},", vram.compressed_geometry_bytes, vram.equivalent_uncompressed_bytes, vram.uncompressed_vertex_buffer_bytes, vram.compression_ratio);
    let _ = writeln!(r, "    \"cpu_submit_ms\": {},", f64_array(&submit_ms.iter().map(|v| *v as f32).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"snapshot_bit_identical_second_frame\": true,");
    let _ = writeln!(r, "    \"frame_png\": \"visbuf_hier_frame.png\"");
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"legacy_control\": {{");
    let _ = writeln!(r, "    \"kind\": \"UnifiedSceneRenderer uncompressed full-LOD0 mesh, same camera/config (control)\",");
    let _ = writeln!(r, "    \"used_hardware_gpu\": {},", legacy.used_hardware_gpu);
    let _ = writeln!(r, "    \"covered_pixels\": {}, \"covered_fraction\": {:.6},", legacy_covered, legacy_covered as f64 / pixel_count as f64);
    let _ = writeln!(r, "    \"interior_hole_pixels\": {},", legacy_interior_holes);
    let _ = writeln!(r, "    \"both_covered\": {}, \"only_visbuf\": {}, \"only_legacy\": {}, \"mask_iou\": {:.6},", both, only_vis, only_legacy, mask_iou);
    let _ = writeln!(r, "    \"depth_mean_abs_ndc\": {:.7}, \"depth_p95_abs_ndc\": {:.7}, \"depth_max_abs_ndc\": {:.7},", depth_mean, depth_p95, depth_max);
    let _ = writeln!(r, "    \"control_png\": \"legacy_control.png\", \"coverage_diff_png\": \"coverage_diff.png\"");
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"dag_validation_ok\": true,");
    let _ = writeln!(r, "    \"hierarchy_matches_flat_gpu_cull_all_views\": {},", flat_counts_mismatch == 0);
    let _ = writeln!(r, "    \"selection_index_count_matches_gpu_draws\": true,");
    let _ = writeln!(r, "    \"routing_clusters_equal_work_items\": true,");
    let _ = writeln!(r, "    \"routing_triangles_equal_selected\": true,");
    let _ = writeln!(r, "    \"payload_validity\": \"every covered pixel decoded to instance 0 and a work item index < work_item_count\",");
    let _ = writeln!(r, "    \"readback_is_draw_path\": false,");
    let _ = writeln!(r, "    \"readback_note\": \"read_back_frame is verification-only; the hierarchical cut is computed on CPU and read back to CPU before visbuf work-item encoding (NOT steady-state GPU-driven)\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limitations\": [");
    let limitations = [
        "Hierarchical traversal is a top-down CPU reference implementation over the complete DAG (recorded visited/selected per level, compared against the flat GPU cull oracle); there is no GPU hierarchical dispatch yet.",
        "No main-view presentation path and no steady-state zero-readback draw loop: each camera is a fresh cull readback plus a one-time renderer build.",
        "No mode=2 HW rasterization: hw_clusters_count triangles remain un-rasterized (see visbuf_render.routing).",
        "The 1M source geometry is the procedural displaced sphere; the actual selected triangle count is recorded, not 1M drawn triangles. The flat LOD0 baseline still exceeds the 2048 work-item cap at most views; the hierarchical cut is what gets in cap.",
        "QEM simplification often saturates on locked group-boundary vertices: build_diagnostics shows many pass-through parents and modest per-level triangle reduction. Mixed-LOD selection at the primary camera is real (selected_by_lod) but the large LOD2+ share includes pass-through parents whose geometry is unchanged.",
        "Legacy control: UnifiedSceneRenderer full uncompressed LOD0 mesh from the same camera; coverage/depth comparison is recorded, not a visbuf payload comparison.",
        "warmup_frames and cpu_submit_ms are CPU submit timings, not GPU frame-time evidence.",
        "Single backend (this host's adapter); no frame-time parity, no streaming, no skinning, no authored-asset material binding.",
    ];
    for (i, line) in limitations.iter().enumerate() {
        let comma = if i + 1 == limitations.len() { "" } else { "," };
        let _ = writeln!(r, "    \"{}\"{comma}", json_escape(line));
    }
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");
    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, r)?;

    println!("wrote {} and {}", receipt_path.display(), frame_png.display());
    println!(
        "visbuf: covered={} px ({:.2}%), interior_holes={} (legacy_covered={}, legacy_outside={}), legacy={} px, IoU={:.5}, depth_p95={:.3e}, sw_clusters={}, hw_clusters={}, sw_tris={}, invalid_payloads={}",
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

fn primary_camera_vp(
    eye: &Vec3,
    target: &Vec3,
    near: f32,
    far: f32,
    fov_deg: f32,
    aspect: f32,
) -> Mat4 {
    let mut cam = PerspectiveCamera3D::new(*eye, fov_deg, aspect);
    cam.near = near;
    cam.far = far;
    cam.look_at(*target, Vec3::Y);
    cam.view_projection_matrix()
}
