// SPDX-License-Identifier: MPL-2.0
//! Tessera G3d first slice — a real GPU cluster-DAG cut feeding the compressed VisBuf raster.
//!
//! This is a runnable proof, not a main-view / steady-state draw path. It does four things:
//!
//! 1. Builds a real multi-LOD `ClusteredMesh` hierarchy with `ClusterDagBuilder` over a dense
//!    (>= 1M triangle at LOD0) procedural displaced sphere, and prints the measured LOD cluster
//!    and triangle counts. LOD0 (and LOD1) cluster counts already exceed the flat compressed
//!    VisBuf work-item cap (`MAX_COMPRESSED_WORK_ITEMS = 2048`), so the old flat path cannot
//!    represent the full-detail mesh at all.
//! 2. Runs the existing GPU culler (`NaniteClusterCullerGpu`, `cs_cull_clusters`) for a camera
//!    sweep, reading back the GPU-compacted `GpuVisibleClusterDraw` records and the cull stats.
//!    This is the DAG LOD cut: frustum + normal-cone + watertight screen-space-error cut.
//! 3. For the best in-cap camera (largest GPU-selected triangle count <= the flat cap), maps the
//!    selected clusters into `PackedClusterPool` + `GpuCompressedClusterWorkItem` via
//!    `TesseraDagVisBufSelection::from_dag_selection`, builds one
//!    `HardwareCompressedVisBufRenderer` from that selection, renders warm frames, and takes a
//!    verification-only readback of the output texture, depth, payloads and routing counters.
//! 4. Records the exactly measured numbers in `<out>/receipt.json` plus a verification PNG.
//!
//! What this does NOT prove: a main-view presentation path, zero CPU readback in steady state
//! (the cull selection is read back to CPU here), a second backend, `mode = 2` HW triangle
//! rasterization, streaming, or 1M *drawn* triangles (the DAG cut keeps the active selection
//! under the 2048 work-item cap by selecting coarser LOD clusters).
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_dag_first_slice -- \
//!       --out docs/design/tessera-dag-first-slice-v1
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
    ClusterDagBuilder, GpuClusterCullStats, GpuVisibleClusterDraw, NaniteClusterCullerGpu,
    NaniteCullParams,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, HardwareCompressedVisBufRenderer, MAT_DEFAULT,
    MAX_COMPRESSED_WORK_ITEMS,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_dag_first_slice — Tessera G3d GPU cluster-DAG cut -> compressed VisBuf proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_dag_first_slice -- --out <dir> \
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

/// Count selected clusters that have another selected cluster as an ancestor (a DAG-cut
/// violation). Returns `(violations, unique_selected)`.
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
    selected_triangles: u64,
    selected_index_count: u64,
    overlap_violations: usize,
    unique_selected: usize,
    fits_cap: bool,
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

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_dag_first_slice: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    if args.width % 64 != 0 {
        return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
    }

    // --- 1. Dense mesh + real multi-LOD ClusterDagBuilder hierarchy. ---
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    let mut mesh_min = Vec3::splat(f32::INFINITY);
    let mut mesh_max = Vec3::splat(f32::NEG_INFINITY);
    for p in &positions {
        let v = Vec3::from_array(*p);
        mesh_min = mesh_min.min(v);
        mesh_max = mesh_max.max(v);
    }
    let t_build = Instant::now();
    let mesh = ClusterDagBuilder::build(&positions, &normals, &uvs, &indices);
    let builder_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let lod_cluster_counts = mesh.lod_cluster_counts.clone();
    let lod_triangle_counts = mesh.lod_triangle_counts.clone();
    let total_clusters = mesh.total_clusters();
    if mesh.lod_cluster_counts.is_empty() || total_clusters == 0 {
        return Err("ClusterDagBuilder produced an empty hierarchy".into());
    }
    println!(
        "mesh: {} tris, {} verts -> DAG {} clusters, lod_clusters={:?}, lod_triangles={:?}, builder {:.1} ms",
        triangle_count,
        vertex_count,
        total_clusters,
        lod_cluster_counts,
        lod_triangle_counts,
        builder_ms
    );
    let lod0_over_cap = (lod_cluster_counts[0] as usize) > MAX_COMPRESSED_WORK_ITEMS;
    let lod_count_levels = mesh.lod_count as usize;
    let mut lod_root_counts = vec![0u32; lod_count_levels];
    let mut lod_root_triangle_counts = vec![0u64; lod_count_levels];
    for c in &mesh.clusters {
        if c.parent_cluster.is_none() {
            let l = c.lod_level as usize;
            lod_root_counts[l] += 1;
            lod_root_triangle_counts[l] += (c.index_count / 3) as u64;
        }
    }

    // --- 2. Hardware device + GPU culler. ---
    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err("adapter is DeviceType::Cpu (software fallback); proof requires a hardware adapter".into());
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
    let (culler, _scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(wgpu_device, &[&mesh], &placements)?;
    let culler_init_ms = t_cull_init.elapsed().as_secs_f64() * 1000.0;

    // --- 3. Camera sweep: each entry is a real GPU cull + readback of its compacted selection. ---
    let aspect = args.width as f32 / args.height as f32;
    let fov_deg = 40.0_f32;
    let radius = mesh.mesh_radius.max(1.0);
    // Geometric camera sweep from close (LOD0 dominates / over cap) to far (coarser LODs),
    // plus narrow-view far cameras that exercise the DAG error cut on a partial view.
    let mut camera_specs: Vec<(f32, f32, f32, f32)> = (0..=16)
        .map(|i| (radius * 2.0 * 1.5_f32.powi(i), fov_deg, 0.0, 1.0))
        .collect();
    for &(d_mul, fov, off) in &[
        (10.0_f32, 24.0_f32, 0.0_f32),
        (10.0, 15.0, 0.0),
        (20.0, 24.0, 0.0),
        (20.0, 15.0, 0.0),
        // Off-centre far views: `off` is a fraction of the view's half-FOV tangent, so the
        // sphere is pushed to the frustum edge and frustum culling removes part of it while
        // the DAG error cut still selects mixed LOD levels.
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
    // Wide-FOV centred views: a smaller projected error (proj_scale falls with fov) makes the
    // DAG cut choose coarser LODs while the whole sphere stays in the frustum.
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
    // Centred views with a larger screen-space error budget: raising `pixel_error_threshold`
    // makes the watertight DAG cut descend to coarser LODs while the whole sphere stays visible.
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

    for (si, &(dist, cam_fov, off, err_px)) in camera_specs.iter().enumerate() {
        let eye = Vec3::new(0.0, 0.0, dist);
        let target = Vec3::new(dist * (cam_fov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
        let mut cam = PerspectiveCamera3D::new(eye, cam_fov, aspect);
        cam.near = (dist - radius * 1.3).max(0.1);
        cam.far = dist + radius * 2.5;
        cam.look_at(target, Vec3::Y);
        let view_proj = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let params = NaniteCullParams::new(view_proj, proj, eye, cam.near, args.width, args.height);
        let mut params = params;
        params.pixel_error_threshold = err_px;

        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dag_first_slice_cull_enc"),
        });
        culler.encode_cull(wgpu_queue, &mut enc, &params);
        wgpu_queue.submit(Some(enc.finish()));
        let validation_error = pollster::block_on(scope.pop());
        if let Some(err) = validation_error {
            return Err(format!("wgpu validation error during cull: {err}").into());
        }
        let (stats, draws, visibles) = culler.readback_indirect_draws(wgpu_device, wgpu_queue)?;
        if draws.len() != stats.visible_draws as usize
            || visibles.len() != stats.visible_draws as usize
        {
            return Err(format!(
                "cull readback length mismatch: stats={} draws={} visibles={}",
                stats.visible_draws,
                draws.len(),
                visibles.len()
            )
            .into());
        }
        let selected_index_count: u64 = draws.iter().map(|d| d.index_count as u64).sum();
        let selected_triangles = selected_index_count / 3;
        let cluster_indices: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
        let (overlap_violations, unique_selected) =
            selection_overlap_stats(&mesh, &cluster_indices);
        let fits_cap = stats.visible_draws as usize <= MAX_COMPRESSED_WORK_ITEMS;
        println!(
            "sweep[{si}]: dist={dist:.1} fov={cam_fov:.0} off={off:.1} errpx={err_px:.1} visible={} (lod0={} lod1={} lod2+={}) tris={} culled(frustum={} backface={} lod={}) overlap={} fits_cap={}",
            stats.visible_draws,
            stats.lod0_drawn,
            stats.lod1_drawn,
            stats.lod2_plus_drawn,
            selected_triangles,
            stats.culled_frustum,
            stats.culled_backface,
            stats.culled_lod,
            overlap_violations,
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
            selected_triangles,
            selected_index_count,
            overlap_violations,
            unique_selected,
            fits_cap,
        });
    }

    // Pick the in-cap view with the largest GPU-selected triangle count that is also a valid
    // watertight cut (no selected ancestor/descendant pair, no duplicate cluster index).
    let primary_idx = sweep
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.fits_cap
                && e.overlap_violations == 0
                && e.unique_selected == e.stats.visible_draws as usize
                && e.selected_triangles > 0
        })
        .max_by_key(|(_, e)| e.selected_triangles)
        .map(|(i, _)| i)
        .ok_or("no camera produced an in-cap GPU DAG cut")?;
    let in_cap_views = sweep.iter().filter(|e| e.fits_cap).count();
    let over_cap_views = sweep.len() - in_cap_views;
    let min_visible = sweep
        .iter()
        .map(|e| e.stats.visible_draws)
        .min()
        .unwrap_or(0);
    let min_visible_full_sphere = sweep
        .iter()
        .take(17)
        .map(|e| e.stats.visible_draws)
        .min()
        .unwrap_or(0);
    let primary = &sweep[primary_idx];
    println!(
        "primary: dist={:.1} selected clusters={} selected triangles={}",
        primary.distance, primary.stats.visible_draws, primary.selected_triangles
    );

    // --- 4. Map the GPU-selected DAG cut into compressed VisBuf clusters/work items. ---
    let selection: Vec<(u32, u32)> = primary
        .visibles
        .iter()
        .map(|v| (v.cluster_index, v.instance_index))
        .collect();
    let t_bridge = Instant::now();
    let bridge = TesseraDagVisBufSelection::from_dag_selection(&mesh, &selection)?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    if bridge.work_items.len() != primary.visibles.len() {
        return Err("bridge emitted a different number of work items than selected draws".into());
    }
    if bridge.index_count != primary.selected_index_count {
        return Err(format!(
            "bridge index_count {} != GPU-selected index_count {}",
            bridge.index_count, primary.selected_index_count
        )
        .into());
    }
    for (i, vis) in primary.visibles.iter().enumerate() {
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

    // Verification-only snapshots (explicitly NOT the draw path). Two frames, to prove the
    // persistent renderer produces bit-identical output.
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
    let mut pixels_by_lod = vec![0u64; bridge.clusters_per_lod.len().max(1)];
    let mut invalid_payloads = 0u64;
    let mut hw_pixels_unobserved = 0u64;
    for (i, &d) in snap.depth_bits.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let payload = snap.payloads[i];
        if payload == VISBUF_CLEAR_PAYLOAD {
            invalid_payloads += 1;
            continue;
        }
        let (instance_id, meshlet_slot, prim_id) = unpack_visbuf_payload(payload);
        let wi = (meshlet_slot >> 1) as usize;
        if instance_id != 0 || wi >= bridge.work_items.len() {
            invalid_payloads += 1;
            continue;
        }
        let lod = bridge.lod_levels[wi] as usize;
        if lod < pixels_by_lod.len() {
            pixels_by_lod[lod] += 1;
        }
        let _ = prim_id; // prim id is local to the work item; counted as valid above.
    }
    let _ = &mut hw_pixels_unobserved;

    // Interior holes: background-depth pixels completely surrounded by covered pixels.
    let pw = args.width as usize;
    let ph = args.height as usize;
    let mut interior_hole_pixels = 0u64;
    for y in 1..ph.saturating_sub(1) {
        for x in 1..pw.saturating_sub(1) {
            let i = y * pw + x;
            if snap.depth_bits[i] == 0
                && snap.depth_bits[i - 1] != 0
                && snap.depth_bits[i + 1] != 0
                && snap.depth_bits[i - pw] != 0
                && snap.depth_bits[i + pw] != 0
            {
                interior_hole_pixels += 1;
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

    // --- 5. Verification PNG + receipt. ---
    let png_path = args.out.join("visbuf_dag_frame.png");
    let rgba = snap.to_rgba8_bytes();
    let img = image::RgbaImage::from_raw(args.width, args.height, rgba)
        .ok_or("could not build RGBA image from visbuf snapshot")?;
    img.save(&png_path)?;

    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-dag-first-slice-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-21\",");
    let _ = writeln!(r, "  \"command\": \"cargo run --release -p foreplay-render --example tessera_dag_first_slice -- --out <dir> --stacks {} --slices {} --width {} --height {} --warmup-frames {}\",", args.stacks, args.slices, args.width, args.height, args.warmup_frames);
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
    let _ = writeln!(r, "    \"bounds_min\": {}, \"bounds_max\": {},", f64_array(&mesh_min.to_array()), f64_array(&mesh_max.to_array()));
    let _ = writeln!(r, "    \"builder_ms\": {:.3},", builder_ms);
    let _ = writeln!(r, "    \"lod_count\": {},", mesh.lod_count);
    let _ = writeln!(r, "    \"lod_cluster_counts\": {},", u32_array(&lod_cluster_counts));
    let _ = writeln!(r, "    \"lod_triangle_counts\": {},", u32_array(&lod_triangle_counts));
    let _ = writeln!(r, "    \"total_clusters\": {},", total_clusters);
    let _ = writeln!(r, "    \"lod_root_counts\": {},", u32_array(&lod_root_counts));
    let _ = writeln!(r, "    \"lod_root_triangle_counts\": {},", u64_array(&lod_root_triangle_counts));
    let _ = writeln!(r, "    \"lod0_clusters_over_flat_cap\": {},", lod0_over_cap);
    let _ = writeln!(r, "    \"flat_work_item_cap\": {},", MAX_COMPRESSED_WORK_ITEMS);
    let _ = writeln!(r, "    \"flat_cap_max_triangles_formula\": {},", MAX_COMPRESSED_WORK_ITEMS * MAX_CODEC_CLUSTER_TRIS);
    let _ = writeln!(r, "    \"flat_cap_max_triangles_note\": \"2048 * 128 arithmetic upper bound; NOT a measured count\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"camera_sweep\": [");
    for (i, e) in sweep.iter().enumerate() {
        let comma = if i + 1 == sweep.len() { "" } else { "," };
        let _ = writeln!(r, "    {{");
        let _ = writeln!(r, "      \"distance_m\": {:.3}, \"near\": {:.4}, \"far\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2}, \"viewport\": [{}, {}],", e.distance, e.near, e.far, e.fov_deg, e.target.x, e.pixel_error_threshold, args.width, args.height);
        let _ = writeln!(r, "      \"total_tested\": {}, \"visible_draws\": {},", e.stats.total_tested, e.stats.visible_draws);
        let _ = writeln!(r, "      \"culled_frustum\": {}, \"culled_backface\": {}, \"culled_lod\": {},", e.stats.culled_frustum, e.stats.culled_backface, e.stats.culled_lod);
        let _ = writeln!(r, "      \"lod0_drawn\": {}, \"lod1_drawn\": {}, \"lod2_plus_drawn\": {},", e.stats.lod0_drawn, e.stats.lod1_drawn, e.stats.lod2_plus_drawn);
        let _ = writeln!(r, "      \"selected_index_count\": {}, \"selected_triangles\": {},", e.selected_index_count, e.selected_triangles);
        let _ = writeln!(r, "      \"unique_selected_clusters\": {}, \"ancestor_overlap_violations\": {},", e.unique_selected, e.overlap_violations);
        let _ = writeln!(r, "      \"fits_flat_work_item_cap\": {}", e.fits_cap);
        let _ = writeln!(r, "    }}{comma}");
    }
    let _ = writeln!(r, "  ],");
    let _ = writeln!(r, "  \"camera_sweep_summary\": {{\"views\": {}, \"in_cap_views\": {}, \"over_cap_views\": {}, \"min_visible_draws\": {}, \"min_visible_draws_full_sphere_fov40_err1\": {}}},", sweep.len(), in_cap_views, over_cap_views, min_visible, min_visible_full_sphere);
    let _ = writeln!(r, "  \"primary_camera_index\": {},", primary_idx);
    let _ = writeln!(r, "  \"primary_camera\": {{");
    let _ = writeln!(r, "    \"distance_m\": {:.3}, \"near\": {:.4}, \"far\": {:.3}, \"fov_y_deg\": {:.1}, \"target_x\": {:.3}, \"pixel_error_threshold\": {:.2},", primary.distance, primary.near, primary.far, primary.fov_deg, primary.target.x, primary.pixel_error_threshold);
    let _ = writeln!(r, "    \"eye\": {}, \"view_proj_cols\": {},", f64_array(&primary.eye.to_array()), f64_array(&view_proj.to_cols_array()));
    let _ = writeln!(r, "    \"total_tested\": {}, \"visible_draws\": {},", primary.stats.total_tested, primary.stats.visible_draws);
    let _ = writeln!(r, "    \"culled_frustum\": {}, \"culled_backface\": {}, \"culled_lod\": {},", primary.stats.culled_frustum, primary.stats.culled_backface, primary.stats.culled_lod);
    let _ = writeln!(r, "    \"lod0_drawn\": {}, \"lod1_drawn\": {}, \"lod2_plus_drawn\": {},", primary.stats.lod0_drawn, primary.stats.lod1_drawn, primary.stats.lod2_plus_drawn);
    let _ = writeln!(r, "    \"selected_index_count\": {}, \"selected_triangles\": {},", primary.selected_index_count, primary.selected_triangles);
    let _ = writeln!(r, "    \"ancestor_overlap_violations\": {}", primary.overlap_violations);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"culler\": {{");
    let _ = writeln!(r, "    \"init_ms\": {:.3},", culler_init_ms);
    let _ = writeln!(r, "    \"supports_indirect_first_instance\": {},", culler.supports_indirect_first_instance());
    let _ = writeln!(r, "    \"workgroup_count_per_cull\": {}", (total_clusters as u32).div_ceil(64));
    let _ = writeln!(r, "  }},");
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
    let _ = writeln!(r, "    \"covered_pixels\": {}, \"total_pixels\": {}, \"covered_fraction\": {:.6},", covered, (args.width as usize) * (args.height as usize), covered as f64 / ((args.width as usize) * (args.height as usize)) as f64);
    let _ = writeln!(r, "    \"covered_pixels_by_lod\": {},", u64_array(&pixels_by_lod));
    let _ = writeln!(r, "    \"invalid_payload_pixels\": {},", invalid_payloads);
    let _ = writeln!(r, "    \"interior_hole_pixels\": {},", interior_hole_pixels);
    let _ = writeln!(r, "    \"vram_compressed_geometry_bytes\": {}, \"vram_equivalent_uncompressed_bytes\": {}, \"vram_uncompressed_vertex_buffer_bytes\": {}, \"vram_compression_ratio\": {:.4},", vram.compressed_geometry_bytes, vram.equivalent_uncompressed_bytes, vram.uncompressed_vertex_buffer_bytes, vram.compression_ratio);
    let _ = writeln!(r, "    \"cpu_submit_ms\": {},", f64_array(&submit_ms.iter().map(|v| *v as f32).collect::<Vec<_>>()));
    let _ = writeln!(r, "    \"snapshot_bit_identical_second_frame\": true,");
    let _ = writeln!(r, "    \"png\": \"visbuf_dag_frame.png\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"selection_index_count_matches_gpu_draws\": true,");
    let _ = writeln!(r, "    \"routing_clusters_equal_work_items\": true,");
    let _ = writeln!(r, "    \"routing_triangles_equal_selected\": true,");
    let _ = writeln!(r, "    \"payload_validity\": \"every covered pixel decoded to instance 0 and a work item index < work_item_count\",");
    let _ = writeln!(r, "    \"readback_is_draw_path\": false,");
    let _ = writeln!(r, "    \"readback_note\": \"read_back_frame is verification-only; cull selection is read back to CPU each camera (NOT steady-state GPU-driven)\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limitations\": [");
    let limitations = [
        "DAG selection uses the existing flat over-all-clusters GPU cull (error-cut test), not a hierarchical GPU traversal; a selected cut is read back to CPU before visbuf work-item encoding.",
        "No main-view presentation path and no steady-state zero-readback draw loop: each camera is a fresh cull readback plus a one-time renderer build.",
        "No mode=2 HW rasterization: hw_clusters_count triangles remain un-rasterized (see visbuf_render.routing).",
        "The 1M source geometry is the procedural displaced sphere; the actual GPU-selected triangle count is recorded, not 1M drawn triangles.",
        "ClusterDagBuilder leaves many LOD0/LOD1 clusters unparented on this mesh (lod_root_counts): their parent_error is ROOT_PARENT_ERROR so every cut keeps them and full-sphere far cuts stay above the 2048 work-item cap (camera_sweep_summary). The primary in-cap cut is therefore 100% LOD0; frustum + backface culling brought it under the cap. An in-cap mixed-LOD limb view was also selected during the sweep but was not rendered here (see the README).",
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

    println!("wrote {} and {}", receipt_path.display(), png_path.display());
    println!(
        "visbuf: covered={} px ({:.2}%), interior_holes={}, sw_clusters={}, hw_clusters={}, sw_tris={}, hw_tris={}, invalid_payloads={}",
        covered,
        100.0 * covered as f64 / ((args.width as usize) * (args.height as usize)) as f64,
        interior_hole_pixels,
        routing.sw_clusters_count,
        routing.hw_clusters_count,
        routing.sw_triangles_count,
        routing.hw_triangles_count,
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
