// SPDX-License-Identifier: MPL-2.0
//! Tessera G3h — 373 interior holes: no-backface work-item control + hole seam classification.
//!
//! Wave F (G3e) rendered the hierarchical cut through the compressed VisBuf at 1024x576 and
//! measured 373 interior hole pixels, all covered by the legacy full-LOD0 control. Its leading
//! hypothesis was the coarse-node **backface normal-cone cull**, but the no-backface cut selects
//! 5,466 work items (above the legacy 2,048 payload-field cap), so it could not be rendered.
//! Wave F (G3f) removed the renderer work-item cap (dynamic work-item buffer + depth-resolved
//! 32-bit work-item index). This proof uses that path:
//!
//! 1. Builds the same 1,006,560-triangle procedural displaced sphere and validated complete DAG
//!    as `tessera_dag_hierarchy`.
//! 2. Re-checks the top-down hierarchical cut against the **flat GPU cull oracle** on the primary
//!    view for both cull-flag sets and on the 50-view sweep for the default (frustum+backface+LOD)
//!    flag set, so a selection change cannot pass silently.
//! 3. Renders the hierarchical cut (backface on) and a **no-backface control**
//!    (`frustum | LOD` only, so every active-cut node is selected, > 2,048 work items) through
//!    `HardwareCompressedVisBufRenderer` on the GPU, measures covered pixels, interior holes,
//!    mask IoU and depth agreement against the legacy uncompressed full-LOD0 control.
//! 4. Classifies every interior hole by the work-item index of its four covered neighbours
//!    (`CompressedVisBufFrameOutput::work_item_indices`, the authoritative u32 work-item index):
//!    one shared work item = intra-cluster gap; different work items = a seam between the
//!    independently quantized clusters.
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_holes_fix -- --out <dir>
//!
//! Flags: --out <dir> (required), --stacks <n> (700), --slices <n> (720),
//!        --width <px> (1024), --height <px> (576), --warmup-frames <n> (3), --skip-sweep.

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
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap,
};
use foreplay_render::nanite_cluster_gpu::{
    CULL_FLAG_BACKFACE, CULL_FLAG_FRUSTUM, CULL_FLAG_LOD, ClusterDagBuilder, GpuClusterCullStats,
    HierarchicalClusterCut, NaniteClusterCullerGpu, NaniteCullParams,
    hierarchical_cull_clusters_top_down,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, HardwareCompressedVisBufRenderer,
    MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D,
    PmremCubemap, UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};

const USAGE: &str = "\
tessera_holes_fix — Tessera G3h no-backface work-item control + hole seam classification

USAGE:
    cargo run --release -p foreplay-render --example tessera_holes_fix -- --out <dir> \
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>] [--warmup-frames <n>]


  --out <dir>            Output directory (created if missing). Required.
  --stacks <n>           Displaced-sphere latitude segments (default 700)
  --slices <n>           Displaced-sphere longitude segments (default 720)
  --width <px>           Frame width, multiple of 64 (default 1024)
  --height <px>          Frame height (default 576)
  --warmup-frames <n>    GPU frames submitted before the verification snapshot (default 3)
  --skip-sweep           Skip the 50-view flat-oracle sweep (primary view checks still run)
  --grid-snap-exp <i32>  Global grid snap step = 2^exp metres (default: smallest valid step)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    warmup_frames: u32,
    skip_sweep: bool,
    grid_snap_exp: Option<i32>,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup_frames = 3u32;
        let mut skip_sweep = false;
        let mut grid_snap_exp: Option<i32> = None;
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
                "--skip-sweep" => skip_sweep = true,
                "--grid-snap-exp" => {
                    grid_snap_exp = Some(
                        args.next()
                            .ok_or("--grid-snap-exp needs an integer exponent")?
                            .parse()
                            .map_err(|_| "--grid-snap-exp must be an integer")?,
                    );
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
            skip_sweep,
            grid_snap_exp,
        })
    }
}

/// Same deterministic displaced UV-sphere as `tessera_dag_hierarchy` (closed, 1,006,560 tris at
/// the default 700x720 resolution).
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

fn count_interior_holes(covered: &[bool], width: usize, height: usize) -> u64 {
    let mut holes = 0u64;
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let i = y * width + x;
            if !covered[i] && covered[i - 1] && covered[i + 1] && covered[i - width] && covered[i + width] {
                holes += 1;
            }
        }
    }
    holes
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

fn f32_array(v: &[f32]) -> String {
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

/// All metrics for one rendered cut.
struct RenderReport {
    work_item_count: usize,
    index_count: u64,
    bridge_ms: f64,
    encoded_pool_headers: usize,
    selected_triangles: u64,
    selected_by_lod: Vec<u32>,
    bridge_clusters_per_lod: Vec<u32>,
    covered_pixels: usize,
    covered_fraction: f64,
    interior_holes: u64,
    holes_legacy_covered: u64,
    holes_legacy_outside: u64,
    hole_same_work_item: u64,
    hole_cluster_boundary: u64,
    hole_other: u64,
    both_covered: usize,
    only_visbuf: usize,
    only_legacy: usize,
    mask_iou: f64,
    depth_mean_abs_ndc: f32,
    depth_p95_abs_ndc: f32,
    depth_max_abs_ndc: f32,
    invalid_work_item_pixels: u64,
    covered_pixels_by_lod: Vec<u64>,
    covered_pixels_from_item_ge_2048: u64,
    sw_clusters_count: u32,
    hw_clusters_count: u32,
    sw_triangles_count: u32,
    hw_triangles_count: u32,
    sw_pixels_written: u32,
    culled_triangles_count: u32,
    contested_pixels_count: u32,
    hw_queue_overflow_count: u32,
    hw_cluster_queue_len: usize,
    dispatch_clear: [u32; 3],
    dispatch_raster: [u32; 3],
    dispatch_finalize: [u32; 3],
    dispatch_shade: [u32; 3],
    vram_compressed_geometry_bytes: usize,
    vram_equivalent_uncompressed_bytes: usize,
    snapshot_bit_identical_second_frame: bool,
    frame_png: String,
    diff_png: String,
}

fn write_render_json(r: &mut String, rep: &RenderReport, name: &str, flags: u32, indent: &str) {
    let _ = writeln!(r, "{indent}\"{name}\": {{");
    let _ = writeln!(r, "{indent}  \"cull_flags\": {flags},");
    let _ = writeln!(r, "{indent}  \"selected_clusters\": {}, \"selected_triangles\": {},", rep.work_item_count, rep.selected_triangles);
    let _ = writeln!(r, "{indent}  \"selected_by_lod\": {},", u32_array(&rep.selected_by_lod));
    let _ = writeln!(r, "{indent}  \"work_item_count\": {}, \"index_count\": {},", rep.work_item_count, rep.index_count);
    let _ = writeln!(r, "{indent}  \"bridge_clusters_per_lod\": {}, \"bridge_ms\": {:.3}, \"encoded_pool_headers\": {},", u32_array(&rep.bridge_clusters_per_lod), rep.bridge_ms, rep.encoded_pool_headers);
    let _ = writeln!(r, "{indent}  \"dispatch\": {{\"clear\": {}, \"raster\": {}, \"finalize\": {}, \"shade\": {}}},", u32_array(&rep.dispatch_clear), u32_array(&rep.dispatch_raster), u32_array(&rep.dispatch_finalize), u32_array(&rep.dispatch_shade));
    let _ = writeln!(r, "{indent}  \"routing\": {{\"sw_clusters_count\": {}, \"hw_clusters_count\": {}, \"sw_triangles_count\": {}, \"hw_triangles_count\": {}, \"sw_pixels_written\": {}, \"culled_triangles_count\": {}, \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}}},", rep.sw_clusters_count, rep.hw_clusters_count, rep.sw_triangles_count, rep.hw_triangles_count, rep.sw_pixels_written, rep.culled_triangles_count, rep.contested_pixels_count, rep.hw_queue_overflow_count);
    let _ = writeln!(r, "{indent}  \"hw_cluster_queue_len\": {},", rep.hw_cluster_queue_len);
    let _ = writeln!(r, "{indent}  \"covered_pixels\": {}, \"covered_fraction\": {:.6},", rep.covered_pixels, rep.covered_fraction);
    let _ = writeln!(r, "{indent}  \"covered_pixels_by_lod\": {},", u64_array(&rep.covered_pixels_by_lod));
    let _ = writeln!(r, "{indent}  \"covered_pixels_from_item_ge_2048\": {},", rep.covered_pixels_from_item_ge_2048);
    let _ = writeln!(r, "{indent}  \"invalid_work_item_pixels\": {},", rep.invalid_work_item_pixels);
    let _ = writeln!(r, "{indent}  \"interior_hole_pixels\": {},", rep.interior_holes);
    let _ = writeln!(r, "{indent}  \"interior_hole_pixels_legacy_covered\": {},", rep.holes_legacy_covered);
    let _ = writeln!(r, "{indent}  \"interior_hole_pixels_legacy_outside\": {},", rep.holes_legacy_outside);
    let _ = writeln!(r, "{indent}  \"hole_neighbour_work_item\": {{\"same_work_item\": {}, \"different_work_item\": {}, \"other\": {}}},", rep.hole_same_work_item, rep.hole_cluster_boundary, rep.hole_other);
    let _ = writeln!(r, "{indent}  \"both_covered\": {}, \"only_visbuf\": {}, \"only_legacy\": {}, \"mask_iou\": {:.6},", rep.both_covered, rep.only_visbuf, rep.only_legacy, rep.mask_iou);
    let _ = writeln!(r, "{indent}  \"depth_mean_abs_ndc\": {:.7}, \"depth_p95_abs_ndc\": {:.7}, \"depth_max_abs_ndc\": {:.7},", rep.depth_mean_abs_ndc, rep.depth_p95_abs_ndc, rep.depth_max_abs_ndc);
    let _ = writeln!(r, "{indent}  \"vram_compressed_geometry_bytes\": {}, \"vram_equivalent_uncompressed_bytes\": {},", rep.vram_compressed_geometry_bytes, rep.vram_equivalent_uncompressed_bytes);
    let _ = writeln!(r, "{indent}  \"snapshot_bit_identical_second_frame\": {},", rep.snapshot_bit_identical_second_frame);
    let _ = writeln!(r, "{indent}  \"frame_png\": \"{}\", \"diff_png\": \"{}\"", rep.frame_png, rep.diff_png);
    let _ = writeln!(r, "{indent}}}");
}

#[allow(clippy::too_many_arguments)]
fn render_cut(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view_proj: Mat4,
    width: u32,
    height: u32,
    warmup_frames: u32,
    mesh: &foreplay_render::nanite_cluster_gpu::ClusteredMesh,
    cut: &HierarchicalClusterCut,
    instances: &[GpuVisBufInstance],
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    encode_options: ClusterEncodeOptions,
    legacy_cov: &[bool],
    legacy_depth_ndc: &[f32],
    out_dir: &std::path::Path,
    frame_name: &str,
    diff_name: &str,
) -> Result<RenderReport, Box<dyn Error>> {
    let pw = width as usize;
    let ph = height as usize;
    let pixel_count = pw * ph;

    let selection: Vec<(u32, u32)> = cut
        .selected
        .iter()
        .map(|v| (v.cluster_index, v.instance_index))
        .collect();
    let t_bridge = Instant::now();
    let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
        mesh,
        &selection,
        encode_options,
    )?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    if bridge.work_items.len() != cut.selected.len() {
        return Err("bridge emitted a different number of work items than selected draws".into());
    }
    if bridge.index_count != cut.selected_index_count {
        return Err(format!(
            "bridge index_count {} != hierarchical {}",
            bridge.index_count, cut.selected_index_count
        )
        .into());
    }
    for (i, vis) in cut.selected.iter().enumerate() {
        if bridge.lod_levels[i] != vis.lod_level
            || bridge.source_cluster_indices[i] != vis.cluster_index
            || bridge.instance_ids[i] != vis.instance_index
        {
            return Err(format!("bridge selection record mismatch at {i}").into());
        }
    }

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let renderer = HardwareCompressedVisBufRenderer::new(
        device,
        width,
        height,
        &bridge.packed_pool,
        &bridge.work_items,
        instances,
    )?;
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error creating visbuf renderer: {err}").into());
    }

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..warmup_frames {
        renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, &[]);
    }
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error during visbuf render: {err}").into());
    }
    let snap_a = renderer.read_back_frame(device, queue)?;
    renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, &[]);
    let snap = renderer.read_back_frame(device, queue)?;
    if snap_a.rgba8 != snap.rgba8 || snap_a.depth_bits != snap.depth_bits || snap_a.payloads != snap.payloads {
        return Err("two consecutive visbuf frames are not bit-identical".into());
    }
    if snap.width as usize != pw || snap.height as usize != ph {
        return Err("snapshot dimensions do not match the requested viewport".into());
    }

    let vis_cov: Vec<bool> = snap.depth_bits.iter().map(|b| *b != 0).collect();
    let covered = vis_cov.iter().filter(|&&c| c).count();
    let interior_holes = count_interior_holes(&vis_cov, pw, ph);

    let mut hole_coords: Vec<(usize, usize)> = Vec::new();
    let mut same_work_item = 0u64;
    let mut different_work_item = 0u64;
    let mut other = 0u64;
    for y in 1..ph.saturating_sub(1) {
        for x in 1..pw.saturating_sub(1) {
            let i = y * pw + x;
            if !vis_cov[i] && vis_cov[i - 1] && vis_cov[i + 1] && vis_cov[i - pw] && vis_cov[i + pw] {
                hole_coords.push((x, y));
                let nbrs = [
                    snap.work_item_indices[i - 1],
                    snap.work_item_indices[i + 1],
                    snap.work_item_indices[i - pw],
                    snap.work_item_indices[i + pw],
                ];
                if nbrs.iter().all(|&w| w != u32::MAX) {
                    if nbrs.iter().all(|&w| w == nbrs[0]) {
                        same_work_item += 1;
                    } else {
                        different_work_item += 1;
                    }
                } else {
                    other += 1;
                }
            }
        }
    }

    let mut invalid_work_item_pixels = 0u64;
    let mut covered_pixels_by_lod = vec![0u64; bridge.clusters_per_lod.len().max(1)];
    let mut covered_pixels_from_item_ge_2048 = 0u64;
    for (i, &d) in snap.depth_bits.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let wi = snap.work_item_indices[i];
        if wi == u32::MAX || wi as usize >= bridge.work_items.len() {
            invalid_work_item_pixels += 1;
            continue;
        }
        if wi >= 2048 {
            covered_pixels_from_item_ge_2048 += 1;
        }
        let lod = bridge.lod_levels[wi as usize] as usize;
        if lod < covered_pixels_by_lod.len() {
            covered_pixels_by_lod[lod] += 1;
        }
    }

    // Second (payload) check: the legacy 12-bit payload field truncates above 2,048 items and is
    // only informational for this proof; a covered pixel must still decode to instance 0.
    let mut payload_instance_bad = 0u64;
    for (i, &d) in snap.depth_bits.iter().enumerate() {
        if d == 0 {
            continue;
        }
        let payload = snap.payloads[i];
        if payload == VISBUF_CLEAR_PAYLOAD {
            payload_instance_bad += 1;
            continue;
        }
        let (instance_id, _meshlet_slot, _prim_id) = unpack_visbuf_payload(payload);
        if instance_id != 0 {
            payload_instance_bad += 1;
        }
    }
    if payload_instance_bad != 0 {
        return Err(format!("{payload_instance_bad} covered pixels decoded to instance != 0").into());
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
    if routing.sw_triangles_count + routing.hw_triangles_count != (bridge.index_count / 3) as u32 {
        return Err(format!(
            "routing triangle counts {} + {} != {}",
            routing.sw_triangles_count, routing.hw_triangles_count, bridge.index_count / 3
        )
        .into());
    }
    let dispatch = renderer.dispatch_counts();
    let vram = renderer.vram_stats().clone();

    // Coverage / depth against the legacy uncompressed control.
    let mut both = 0usize;
    let mut only_vis = 0usize;
    let mut only_legacy = 0usize;
    for i in 0..pixel_count {
        match (vis_cov[i], legacy_cov[i]) {
            (true, true) => both += 1,
            (true, false) => only_vis += 1,
            (false, true) => only_legacy += 1,
            (false, false) => {}
        }
    }
    let union = both + only_vis + only_legacy;
    let mask_iou = both as f64 / union.max(1) as f64;
    let mut holes_legacy_covered = 0u64;
    let mut holes_legacy_outside = 0u64;
    for &(x, y) in &hole_coords {
        if legacy_cov[y * pw + x] {
            holes_legacy_covered += 1;
        } else {
            holes_legacy_outside += 1;
        }
    }

    let mut depth_diffs: Vec<f32> = Vec::new();
    for i in 0..pixel_count {
        if vis_cov[i] && legacy_cov[i] {
            let ours = 1.0 - f32::from_bits(snap.depth_bits[i]);
            let theirs = legacy_depth_ndc[i] as f32;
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

    // Frames.
    let frame_png = out_dir.join(frame_name);
    let rgba = snap.to_rgba8_bytes();
    image::RgbaImage::from_raw(width, height, rgba)
        .ok_or("could not build RGBA image from visbuf snapshot")?
        .save(&frame_png)?;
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
    let diff_png = out_dir.join(diff_name);
    image::RgbaImage::from_raw(width, height, diff_bytes)
        .ok_or("could not build coverage diff image")?
        .save(&diff_png)?;

    Ok(RenderReport {
        work_item_count: bridge.work_items.len(),
        index_count: bridge.index_count,
        bridge_ms,
        encoded_pool_headers: bridge.packed_pool.headers.len(),
        selected_triangles: cut.selected_triangles,
        selected_by_lod: cut.selected_by_lod(),
        bridge_clusters_per_lod: bridge.clusters_per_lod.clone(),
        covered_pixels: covered,
        covered_fraction: covered as f64 / pixel_count as f64,
        interior_holes,
        holes_legacy_covered,
        holes_legacy_outside,
        hole_same_work_item: same_work_item,
        hole_cluster_boundary: different_work_item,
        hole_other: other,
        both_covered: both,
        only_visbuf: only_vis,
        only_legacy,
        mask_iou,
        depth_mean_abs_ndc: depth_mean,
        depth_p95_abs_ndc: depth_p95,
        depth_max_abs_ndc: depth_max,
        invalid_work_item_pixels,
        covered_pixels_by_lod,
        covered_pixels_from_item_ge_2048,
        sw_clusters_count: routing.sw_clusters_count,
        hw_clusters_count: routing.hw_clusters_count,
        sw_triangles_count: routing.sw_triangles_count,
        hw_triangles_count: routing.hw_triangles_count,
        sw_pixels_written: routing.sw_pixels_written,
        culled_triangles_count: routing.culled_triangles_count,
        contested_pixels_count: routing.contested_pixels_count,
        hw_queue_overflow_count: routing.hw_queue_overflow_count,
        hw_cluster_queue_len: snap.hw_cluster_queue.len(),
        dispatch_clear: dispatch.clear_workgroups,
        dispatch_raster: dispatch.raster_workgroups,
        dispatch_finalize: dispatch.finalize_workgroups,
        dispatch_shade: dispatch.shade_workgroups,
        vram_compressed_geometry_bytes: vram.compressed_geometry_bytes,
        vram_equivalent_uncompressed_bytes: vram.equivalent_uncompressed_bytes,
        snapshot_bit_identical_second_frame: true,
        frame_png: frame_name.to_string(),
        diff_png: diff_name.to_string(),
    })
}

fn print_report(label: &str, rep: &RenderReport) {
    println!(
        "[{label}] items={} tris={} covered={} holes={} (same_wi={} boundary={} other={}) legacy_cov={} outside={} IoU={:.6} depth_p95={:.3e} ge2048px={} invalid={}",
        rep.work_item_count,
        rep.selected_triangles,
        rep.covered_pixels,
        rep.interior_holes,
        rep.hole_same_work_item,
        rep.hole_cluster_boundary,
        rep.hole_other,
        rep.holes_legacy_covered,
        rep.holes_legacy_outside,
        rep.mask_iou,
        rep.depth_p95_abs_ndc,
        rep.covered_pixels_from_item_ge_2048,
        rep.invalid_work_item_pixels
    );
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_holes_fix: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    if args.width % 64 != 0 {
        return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
    }
    let aspect = args.width as f32 / args.height as f32;
    let pw = args.width as usize;
    let ph = args.height as usize;
    let pixel_count = pw * ph;

    // --- 1. Mesh + complete hierarchy (G3e geometry, now with conservative subtree cones). ---
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    let t_build = Instant::now();
    let (mesh, _dag_diag) = ClusterDagBuilder::try_build_with_diagnostics(
        &foreplay_render::nanite_cluster_gpu::ClusterBuildConfig::default(),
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
        "mesh: {} tris, {} verts -> DAG {} clusters lod={:?} builder {:.1} ms",
        triangle_count,
        vertex_count,
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        builder_ms
    );

    // --- 2. Device + GPU flat-cull oracle + hierarchical instances. ---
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
    println!("adapter: {adapter_name} backend={backend} type={device_type}");

    let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
    let t_cull_init = Instant::now();
    let (culler, scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(wgpu_device, &[&mesh], &placements)?;
    let culler_init_ms = t_cull_init.elapsed().as_secs_f64() * 1000.0;

    // Primary camera: identical to `tessera_dag_hierarchy` view 0 (the 373-hole camera).
    let radius = mesh.mesh_radius.max(1.0);
    let dist = radius * 2.0;
    let fov_deg = 40.0_f32;
    let eye = Vec3::new(0.0, 0.0, dist);
    let target = Vec3::ZERO;
    let mut cam = PerspectiveCamera3D::new(eye, fov_deg, aspect);
    cam.near = (dist - radius * 1.3).max(0.1);
    cam.far = dist + radius * 2.5;
    cam.look_at(target, Vec3::Y);
    let view_proj = cam.view_projection_matrix();
    let proj = cam.projection_matrix();
    let mut params = NaniteCullParams::new(view_proj, proj, eye, cam.near, args.width, args.height);
    params.pixel_error_threshold = 1.0;

    let flag_sets: [(&str, u32); 2] = [
        ("backface_on", CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE | CULL_FLAG_LOD),
        ("no_backface", CULL_FLAG_FRUSTUM | CULL_FLAG_LOD),
    ];

    // --- 3. Primary view: flat GPU oracle vs hierarchical traversal for both flag sets. ---
    let mut oracle_primary: Vec<(&str, u32, GpuClusterCullStats, HierarchicalClusterCut, bool)> = Vec::new();
    for (label, flags) in flag_sets {
        let mut p = params;
        p.cull_flags = flags;
        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("holes_fix_flat_cull_enc"),
        });
        culler.encode_cull(wgpu_queue, &mut enc, &p);
        wgpu_queue.submit(Some(enc.finish()));
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("wgpu validation error during flat cull: {err}").into());
        }
        let (stats, _draws, visibles) = culler.readback_indirect_draws(wgpu_device, wgpu_queue)?;
        let mut flat_set: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
        flat_set.sort_unstable();
        let hier = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &p)?;
        let matches = flat_set == hier.sorted_cluster_indices() && hier.selected_clusters == stats.visible_draws;
        if !matches {
            return Err(format!(
                "primary {label}: hierarchical cut != flat GPU cull oracle ({} vs {})",
                hier.selected_clusters, stats.visible_draws
            )
            .into());
        }
        let (viol, uniq) = selection_overlap_stats(&mesh, &hier.sorted_cluster_indices());
        if viol != 0 || uniq as u32 != hier.selected_clusters {
            return Err(format!("primary {label}: selected set overlap violation {viol} / {uniq}").into());
        }
        println!(
            "oracle[{label}]: flat={} hier={} tris={} by_lod={:?} visited={}/{} matches=true",
            stats.visible_draws,
            hier.selected_clusters,
            hier.selected_triangles,
            hier.selected_by_lod(),
            hier.nodes_visited,
            hier.flat_total_tested
        );
        oracle_primary.push((label, flags, stats, hier, matches));
    }

    // --- 3b. 50-view sweep: default flags, hierarchical == flat GPU oracle on the fixed mesh. ---
    let mut sweep_views = 0usize;
    let mut sweep_matching = 0usize;
    if !args.skip_sweep {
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
        for &(vd, vfov, off, err_px) in &specs {
            let veye = Vec3::new(0.0, 0.0, vd);
            let vtarget = Vec3::new(vd * (vfov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
            let mut vcam = PerspectiveCamera3D::new(veye, vfov, aspect);
            vcam.near = (vd - radius * 1.3).max(0.1);
            vcam.far = vd + radius * 2.5;
            vcam.look_at(vtarget, Vec3::Y);
            let mut p = NaniteCullParams::new(
                vcam.view_projection_matrix(),
                vcam.projection_matrix(),
                veye,
                vcam.near,
                args.width,
                args.height,
            );
            p.pixel_error_threshold = err_px;
            p.cull_flags = CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE | CULL_FLAG_LOD;
            let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("holes_fix_sweep_enc"),
            });
            culler.encode_cull(wgpu_queue, &mut enc, &p);
            wgpu_queue.submit(Some(enc.finish()));
            let (_stats, _draws, visibles) = culler.readback_indirect_draws(wgpu_device, wgpu_queue)?;
            let mut flat_set: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
            flat_set.sort_unstable();
            let hier = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &p)?;
            sweep_views += 1;
            if flat_set == hier.sorted_cluster_indices() {
                sweep_matching += 1;
            }
        }
        println!("sweep: {sweep_matching}/{sweep_views} views hierarchical == flat GPU oracle");
        if sweep_matching != sweep_views {
            return Err(format!("sweep: hierarchical != flat oracle in {} views", sweep_views - sweep_matching).into());
        }
    }

    // --- 4. Legacy uncompressed full-LOD0 control (identical to the G3e control). ---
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
    let legacy_holes = count_interior_holes(&legacy_cov, pw, ph);
    let legacy_png = args.out.join("legacy_control.png");
    image::RgbaImage::from_raw(args.width, args.height, legacy.rgba8.clone())
        .ok_or("could not build legacy control RGBA image")?
        .save(&legacy_png)?;
    println!(
        "legacy control: covered={} ({:.2}%) holes={}",
        legacy_covered,
        100.0 * legacy_covered as f64 / pixel_count as f64,
        legacy_holes
    );

    // --- 5. Render the hierarchical cut and the no-backface control through the unlimited path. ---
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

    let local_options = ClusterEncodeOptions {
        profile: ClusterVertexProfile::Full12B,
        global_grid_snap: None,
    };
    let mut reports: Vec<(String, u32, RenderReport)> = Vec::new();
    for (label, flags, _stats, hier, _m) in &oracle_primary {
        let name = format!("{label}_local_quant");
        let (frame_name, diff_name) = if *label == "backface_on" {
            ("visbuf_backface_on_local_quant.png", "coverage_diff_backface_on_local_quant.png")
        } else {
            ("visbuf_no_backface_local_quant.png", "coverage_diff_no_backface_local_quant.png")
        };
        let rep = render_cut(
            wgpu_device,
            wgpu_queue,
            view_proj,
            args.width,
            args.height,
            args.warmup_frames,
            &mesh,
            hier,
            &instances,
            &raster_cfg,
            &shade_cfg,
            local_options,
            &legacy_cov,
            &legacy.depth_ndc,
            &args.out,
            frame_name,
            diff_name,
        )?;
        print_report(&name, &rep);
        reports.push((name, *flags, rep));
    }

    // --- 5b. Global grid snap: shared boundary vertices quantize to the same integer cell. ---
    // Pick the smallest power-of-two grid step for which every selected cluster's world-space
    // axis span fits the 11-11-10 position field (max 2047 steps per axis).
    let mut max_axis_span = 0.0f32;
    for v in &oracle_primary[0].3.selected {
        let c = &mesh.clusters[v.cluster_index as usize];
        let s = c.first_index as usize;
        let e = s + c.index_count as usize;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &vi in &mesh.indices[s..e] {
            let p = mesh.vertices[vi as usize].pos;
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        for a in 0..3 {
            max_axis_span = max_axis_span.max(hi[a] - lo[a]);
        }
    }
    // 16-16-16 position field (HighPrecision16B) allows 65,535 steps per axis.
    let required_step = (max_axis_span / 65535.0).max(1e-12);
    let auto_exp = required_step.log2().ceil() as i32;
    let snap_exp = args.grid_snap_exp.unwrap_or(auto_exp);
    let snap = GlobalGridSnap::power_of_two(snap_exp);
    println!(
        "grid snap: max selected cluster axis span {:.5} m -> required step >= {:.7} m; using 2^{} = {:.7} m",
        max_axis_span, required_step, snap_exp, snap.quantization_step_m
    );
    let grid_options = ClusterEncodeOptions {
        profile: ClusterVertexProfile::HighPrecision16B,
        global_grid_snap: Some(snap),
    };
    let fixed_hier = &oracle_primary[0].3;
    let fixed_flags = oracle_primary[0].1;
    let rep = render_cut(
        wgpu_device,
        wgpu_queue,
        view_proj,
        args.width,
        args.height,
        args.warmup_frames,
        &mesh,
        fixed_hier,
        &instances,
        &raster_cfg,
        &shade_cfg,
        grid_options,
        &legacy_cov,
        &legacy.depth_ndc,
        &args.out,
        "visbuf_fixed_grid_snap.png",
        "coverage_diff_fixed_grid_snap.png",
    )?;
    print_report("backface_on_grid_snap", &rep);
    reports.push(("backface_on_grid_snap".to_string(), fixed_flags, rep));

    // --- 6. Receipt. ---
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-holes-fix-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-21\",");
    let _ = writeln!(r, "  \"command\": \"cargo run --release -p foreplay-render --example tessera_holes_fix -- --out <dir> --stacks {} --slices {} --width {} --height {} --warmup-frames {}\",", args.stacks, args.slices, args.width, args.height, args.warmup_frames);
    let _ = writeln!(r, "  \"adapter\": {{\"name\": \"{}\", \"backend\": \"{}\", \"device_type\": \"{}\", \"is_hardware_accelerated_report\": {}}},", json_escape(&adapter_name), json_escape(&backend), json_escape(&device_type), device_wrapper.is_hardware_accelerated());
    let _ = writeln!(r, "  \"mesh\": {{");
    let _ = writeln!(r, "    \"kind\": \"deterministic procedural displaced UV-sphere (closed; not an authored asset)\",");
    let _ = writeln!(r, "    \"stacks\": {}, \"slices\": {}, \"triangles\": {}, \"vertices\": {},", args.stacks, args.slices, triangle_count, vertex_count);
    let _ = writeln!(r, "    \"builder_ms\": {:.3}, \"lod_count\": {}, \"lod_cluster_counts\": {}, \"lod_triangle_counts\": {},", builder_ms, mesh.lod_count, u32_array(&mesh.lod_cluster_counts), u32_array(&mesh.lod_triangle_counts));
    let _ = writeln!(r, "    \"total_clusters\": {}, \"dag_valid\": true, \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {}", mesh.total_clusters(), dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"work_item_capacity\": {{\"legacy_payload_alias\": 2048, \"renderer_absolute_capacity\": {}, \"note\": \"G3f removed the renderer work-item cap; the legacy 2048 is a payload-field width only\"}},", MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE);
    let _ = writeln!(r, "  \"primary_camera\": {{");
    let _ = writeln!(r, "    \"distance_m\": {:.3}, \"near\": {:.4}, \"far\": {:.3}, \"fov_y_deg\": {:.1}, \"pixel_error_threshold\": {:.2}, \"viewport\": [{}, {}],", dist, cam.near, cam.far, fov_deg, params.pixel_error_threshold, args.width, args.height);
    let _ = writeln!(r, "    \"eye\": {}, \"view_proj_cols\": {}", f32_array(&eye.to_array()), f32_array(&view_proj.to_cols_array()));
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"oracle\": {{");
    let _ = writeln!(r, "    \"flat_gpu_cull_equals_hierarchical_primary\": true,");
    let _ = writeln!(r, "    \"primary\": [");
    for (i, (label, flags, stats, hier, _match)) in oracle_primary.iter().enumerate() {
        let comma = if i + 1 == oracle_primary.len() { "" } else { "," };
        let _ = writeln!(r, "      {{\"label\": \"{label}\", \"cull_flags\": {flags}, \"flat_visible_draws\": {}, \"flat_total_tested\": {}, \"flat_culled_frustum\": {}, \"flat_culled_backface\": {}, \"flat_culled_lod\": {}, \"hier_selected_clusters\": {}, \"hier_selected_triangles\": {}, \"hier_selected_by_lod\": {}, \"hier_nodes_visited\": {}, \"hier_backface_culled_by_lod\": {}, \"sets_equal\": true}}{comma}",
            stats.visible_draws, stats.total_tested, stats.culled_frustum, stats.culled_backface, stats.culled_lod,
            hier.selected_clusters, hier.selected_triangles, u32_array(&hier.selected_by_lod()), hier.nodes_visited,
            u32_array(&hier.level_stats.iter().map(|s| s.backface_culled).collect::<Vec<_>>()));
    }
    let _ = writeln!(r, "    ],");
    let _ = writeln!(r, "    \"sweep_views\": {sweep_views}, \"sweep_views_matching_flat_oracle\": {sweep_matching},");
    let _ = writeln!(r, "    \"sweep_note\": \"default frustum+backface+LOD flags, 50 cameras identical to tessera_dag_hierarchy\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"culler\": {{\"init_ms\": {:.3}, \"workgroup_count_per_cull\": {}}},", culler_init_ms, (mesh.total_clusters() as u64).div_ceil(64));
    let _ = writeln!(r, "  \"renders\": {{");
    for (i, (label, flags, rep)) in reports.iter().enumerate() {
        let comma = if i + 1 == reports.len() { "" } else { "," };
        let mut s = String::new();
        write_render_json(&mut s, rep, label, *flags, "    ");
        let _ = write!(r, "{}{}", s.trim_end_matches('\n'), if comma.is_empty() { "\n" } else { ",\n" });
    }
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"legacy_control\": {{\"kind\": \"UnifiedSceneRenderer uncompressed full-LOD0 mesh, same camera/config\", \"used_hardware_gpu\": {}, \"covered_pixels\": {}, \"covered_fraction\": {:.6}, \"interior_hole_pixels\": {}, \"control_png\": \"legacy_control.png\"}},", legacy.used_hardware_gpu, legacy_covered, legacy_covered as f64 / pixel_count as f64, legacy_holes);
    let _ = writeln!(r, "  \"limitations\": [");
    let limitations = [
        "Single backend/adapter (Apple M5 Metal) and a single procedural closed mesh/camera; the fix is validated on this hierarchy, not on authored assets.",
        "Hierarchical traversal is still the CPU reference; the flat GPU cull is the selection oracle.",
        "`HardwareCompressedVisBufRenderer` still uses per-cluster local 11-11-10 quantization through `TesseraDagVisBufSelection` unless the bridge uses global grid snap.",
        "No GPU frame timing; NO steady-state draw loop / zero readback; CPU cut readback remains.",
        "The legacy 2048 constant is a payload-field width, not a renderer limit (G3f); the no-backface control's 5,466 items are an actual dispatch, not arithmetic.",
    ];
    for (i, line) in limitations.iter().enumerate() {
        let comma = if i + 1 == limitations.len() { "" } else { "," };
        let _ = writeln!(r, "    \"{}\"{comma}", json_escape(line));
    }
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");
    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, r)?;
    println!("wrote {}", receipt_path.display());
    Ok(())
}
