// SPDX-License-Identifier: MPL-2.0
//! Tessera G3q — first **GPU-originated** cluster page-miss feedback loop.
//!
//! G3k built the shared, hashed page payload, page table, file-backed byte store and the
//! `HostPageResidency` loader, but the host chose the `PageFaultRequest` list. This proof closes
//! the reverse direction: the GPU decides which pages are missing and writes the request list.
//!
//! Per frame:
//!
//! 1. `NaniteClusterHierarchyCullerGpu` runs its top-down cluster-DAG traversal on the GPU
//!    (topology only was uploaded; the selected cluster set is computed on the GPU).
//! 2. `GpuPageMissRequestPass` (`cs_page_miss_requests`) reads the culler's
//!    `GpuVisibleClusterDraw` output plus its atomic selected count, maps each selected
//!    `cluster_index` through the host page table (`cluster -> page`), tests the page's bit in
//!    the residency bitset uploaded from `HostPageResidency::residency_bitset()`, and appends
//!    each missing page id **once** to a GPU request buffer (`atomicAdd` + `atomicOr` seen bits).
//!    The host only clears the counter + seen bitset and writes the bitset/uniforms — it never
//!    writes a page id into the request buffer.
//! 3. The host reads that GPU request buffer back (verification, and the necessary control step
//!    for file I/O), converts the page ids to `PageFaultRequest`s, and calls
//!    `HostPageResidency::service_page_faults`, which reads + hashes **real page bytes from disk**,
//!    fills fixed physical slots and updates the page table.
//! 4. The *next* frame re-runs the GPU cull + miss pass against the updated residency bitset and
//!    renders from the rebuilt resident upload, so the newly loaded pages are visible.
//!
//! Proof run (hardware adapter required): starts with only a small initial resident subset of a
//! tight slot budget equal to the number of pages the GPU-selected cut owns; renders the frame
//! with holes; the GPU request list drives batched loads until the GPU request list is empty and
//! the frame is bit-identical to the all-resident reference; then the host evicts the most-visible
//! page and the same GPU loop must fault, reload it, and return to the bit-identical reference on
//! the following frame.
//!
//! Limits: synchronous host file I/O, fresh renderer per upload snapshot (no persistent GPU
//! page-slot stream), atomic request order is not portable (host sorts), one adapter/backend.
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_gpu_page_feedback -- --out <dir>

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
    ClusterBuildConfig, ClusterDagBuilder, NaniteClusterCullerGpu, NaniteClusterHierarchyCullerGpu,
    NaniteCullParams,
};
use foreplay_render::nanite_cluster_pages::{
    ClusterPageTable, FileClusterPageSource, GpuPageMissReadback, GpuPageMissRequestPass,
    HostPageFaultReceipt, HostPageResidency, PageResidencyState,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufRenderer, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_gpu_page_feedback — Tessera G3q GPU-originated cluster page-miss feedback loop

USAGE:
    cargo run --release -p foreplay-render --example tessera_gpu_page_feedback -- --out <dir> \
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>] \
        [--clusters-per-page <n>] [--initial-pages <n>] [--max-loads-per-frame <n>] \
        [--slots <n>] [--warmup-frames <n>] [--max-frames <n>]

  --out <dir>             Output directory (created if missing). Required.
  --stacks <n>            Displaced-sphere latitude segments (default 48)
  --slices <n>            Displaced-sphere longitude segments (default 64)
  --width <px>            Frame width, multiple of 64 (default 640)
  --height <px>           Frame height (default 360)
  --clusters-per-page <n> Clusters packed into one page payload (default 8)
  --initial-pages <n>     Pages the host preloads before the first GPU frame (default 2)
  --max-loads-per-frame <n> Page-load budget per service call (default 2)
  --slots <n>             VRAM slots (default 0 = working set = pages owning the GPU cut)
  --warmup-frames <n>     Warm-up GPU frames before each verification readback (default 1)
  --max-frames <n>        Frame cap for the GPU loop (default 16)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    clusters_per_page: usize,
    initial_pages: usize,
    max_loads_per_frame: usize,
    slots: usize,
    warmup_frames: u32,
    max_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 48usize;
        let mut slices = 64usize;
        let mut width = 640u32;
        let mut height = 360u32;
        let mut clusters_per_page = 8usize;
        let mut initial_pages = 2usize;
        let mut max_loads_per_frame = 2usize;
        let mut slots = 0usize;
        let mut warmup_frames = 1u32;
        let mut max_frames = 16u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut next = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(next()?)),
                "--stacks" => stacks = next()?.parse().map_err(|_| "--stacks parse")?,
                "--slices" => slices = next()?.parse().map_err(|_| "--slices parse")?,
                "--width" => width = next()?.parse().map_err(|_| "--width parse")?,
                "--height" => height = next()?.parse().map_err(|_| "--height parse")?,
                "--clusters-per-page" => {
                    clusters_per_page = next()?.parse().map_err(|_| "--clusters-per-page parse")?
                }
                "--initial-pages" => {
                    initial_pages = next()?.parse().map_err(|_| "--initial-pages parse")?
                }
                "--max-loads-per-frame" => {
                    max_loads_per_frame = next()?.parse().map_err(|_| "--max-loads-per-frame parse")?
                }
                "--slots" => slots = next()?.parse().map_err(|_| "--slots parse")?,
                "--warmup-frames" => {
                    warmup_frames = next()?.parse().map_err(|_| "--warmup-frames parse")?
                }
                "--max-frames" => max_frames = next()?.parse().map_err(|_| "--max-frames parse")?,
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
            clusters_per_page,
            initial_pages,
            max_loads_per_frame,
            slots,
            warmup_frames,
            max_frames,
        })
    }
}

/// Same deterministic displaced UV-sphere generator as the earlier Tessera proofs.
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

// ============================================================================
// Digest + JSON helpers
// ============================================================================

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn digest_words(words: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    fnv1a_64(&bytes)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FrameDigests {
    rgba8: u64,
    depth_bits: u64,
    payloads: u64,
    work_item_indices: u64,
}

fn frame_digests(frame: &CompressedVisBufFrameOutput) -> FrameDigests {
    FrameDigests {
        rgba8: digest_words(&frame.rgba8),
        depth_bits: digest_words(&frame.depth_bits),
        payloads: digest_words(&frame.payloads),
        work_item_indices: digest_words(&frame.work_item_indices),
    }
}

fn digests_json(d: &FrameDigests) -> String {
    format!(
        "{{\"rgba8\": \"{:#018x}\", \"depth_bits\": \"{:#018x}\", \"payloads\": \"{:#018x}\", \"work_item_indices\": \"{:#018x}\"}}",
        d.rgba8, d.depth_bits, d.payloads, d.work_item_indices
    )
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

fn receipt_json(r: &HostPageFaultReceipt) -> String {
    format!(
        "{{\"faults_received\": {}, \"unique_fault_pages\": {}, \"pages_requested\": {}, \"pages_loaded\": {}, \"pages_reloaded\": {}, \"pages_already_resident\": {}, \"pages_evicted\": {}, \"payload_bytes_read\": {}, \"payload_bytes_evicted\": {}, \"hash_checks_passed\": {}, \"deferred_fault_pages\": {}, \"used_vram_bytes\": {}, \"budget_vram_bytes\": {}, \"resident_page_count\": {}}}",
        r.faults_received,
        r.unique_fault_pages,
        r.pages_requested,
        r.pages_loaded,
        r.pages_reloaded,
        r.pages_already_resident,
        r.pages_evicted,
        r.payload_bytes_read,
        r.payload_bytes_evicted,
        r.hash_checks_passed,
        r.deferred_fault_pages,
        r.used_vram_bytes,
        r.budget_vram_bytes,
        r.resident_page_count
    )
}

fn dispatch_json(
    d: &foreplay_render::nanite_compressed_visbuf::HardwareCompressedVisBufDispatchCounts,
) -> String {
    format!(
        "{{\"clear\": {}, \"raster\": {}, \"finalize\": {}, \"shade\": {}, \"composite_vertices\": {}, \"composite_instances\": {}}}",
        u32_array(&d.clear_workgroups),
        u32_array(&d.raster_workgroups),
        u32_array(&d.finalize_workgroups),
        u32_array(&d.shade_workgroups),
        d.composite_vertices,
        d.composite_instances
    )
}

// ============================================================================
// VisBuf helpers
// ============================================================================

struct RenderResult {
    frame: CompressedVisBufFrameOutput,
    dispatch: foreplay_render::nanite_compressed_visbuf::HardwareCompressedVisBufDispatchCounts,
    work_item_count: usize,
    build_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn render_pool(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &foreplay_render::nanite_cluster_codec::PackedClusterPool,
    work_items: &[GpuCompressedClusterWorkItem],
    instances: &[GpuVisBufInstance],
    width: u32,
    height: u32,
    view_proj: Mat4,
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    warmup_frames: u32,
) -> Result<RenderResult, Box<dyn Error>> {
    let t_build = Instant::now();
    let renderer =
        HardwareCompressedVisBufRenderer::new(device, width, height, pool, work_items, instances)?;
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..warmup_frames {
        renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, &[]);
    }
    renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, &[]);
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error during visbuf render: {err}").into());
    }

    let dispatch = renderer.dispatch_counts();
    let frame = renderer.read_back_frame(device, queue)?;
    Ok(RenderResult {
        frame,
        dispatch,
        work_item_count: work_items.len(),
        build_ms,
    })
}

fn save_png(frame: &CompressedVisBufFrameOutput, path: &std::path::Path) -> Result<(), Box<dyn Error>> {
    let rgba = frame.to_rgba8_bytes();
    image::RgbaImage::from_raw(frame.width, frame.height, rgba)
        .ok_or("frame buffer does not match image dimensions")?
        .save(path)?;
    Ok(())
}

/// Interior hole = uncovered pixel whose four axis neighbours are all covered (G3h definition).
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FrameComparison {
    covered: u64,
    missing_vs_reference: u64,
    extra_vs_reference: u64,
    rgba_changed_vs_reference: u64,
    interior_holes: u64,
    reference_interior_holes: u64,
    matched_reference: bool,
}

fn compare_frame(
    reference: &CompressedVisBufFrameOutput,
    frame: &CompressedVisBufFrameOutput,
) -> FrameComparison {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let n = w * h;
    let ref_cov: Vec<bool> = reference.depth_bits.iter().map(|d| *d != 0).collect();
    let cov: Vec<bool> = frame.depth_bits.iter().map(|d| *d != 0).collect();
    let mut missing = 0u64;
    let mut extra = 0u64;
    let mut rgba_changed = 0u64;
    for i in 0..n {
        match (ref_cov[i], cov[i]) {
            (true, false) => missing += 1,
            (false, true) => extra += 1,
            _ => {}
        }
        if reference.rgba8[i] != frame.rgba8[i] {
            rgba_changed += 1;
        }
    }
    let matched = frame_digests(reference) == frame_digests(frame)
        && reference.covered_pixel_count() == frame.covered_pixel_count();
    FrameComparison {
        covered: frame.covered_pixel_count() as u64,
        missing_vs_reference: missing,
        extra_vs_reference: extra,
        rgba_changed_vs_reference: rgba_changed,
        interior_holes: count_interior_holes(&cov, w, h),
        reference_interior_holes: count_interior_holes(&ref_cov, w, h),
        matched_reference: matched,
    }
}

fn resident_page_ids(stream: &HostPageResidency) -> Vec<u32> {
    stream
        .residency_table()
        .iter()
        .enumerate()
        .filter(|(_, row)| row.state == PageResidencyState::Resident)
        .map(|(i, _)| i as u32)
        .collect()
}

/// Host-side *verification* derivation of the miss set from the deterministic GPU cull output.
/// This never feeds the GPU pass; it is only compared with what the GPU request buffer produced.
fn expected_misses_from_selection(
    selected: &[foreplay_render::nanite_cluster_gpu::GpuVisibleClusterDraw],
    cluster_to_page: &[u32],
    page_count: u32,
    residency_bitset: &[u32],
) -> Vec<u32> {
    let mut out = Vec::new();
    for draw in selected {
        let Some(&page) = cluster_to_page.get(draw.cluster_index as usize) else {
            continue;
        };
        if page >= page_count {
            continue;
        }
        let bit = (residency_bitset[page as usize / 32] >> (page % 32)) & 1;
        if bit == 0 {
            out.push(page);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

struct FrameRecord {
    frame: u32,
    phase: &'static str,
    resident_pages_before: Vec<u32>,
    residency_bitset_words: Vec<u32>,
    cull_selected: u32,
    cull_selected_triangles: u64,
    cull_nodes_visited: u64,
    cull_overflow: u32,
    miss: GpuPageMissReadback,
    miss_sorted: Vec<u32>,
    expected_misses: Vec<u32>,
    gpu_miss_matches_host_derivation: bool,
    work_item_count: usize,
    comparison: FrameComparison,
    digests: FrameDigests,
    render_build_ms: f64,
    receipt: Option<HostPageFaultReceipt>,
    resident_pages_after: Vec<u32>,
    png: Option<&'static str>,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_gpu_page_feedback: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    if args.width % 64 != 0 {
        return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
    }
    if args.height == 0 || args.stacks < 2 || args.slices < 3 {
        return Err("invalid viewport/mesh dimensions".into());
    }
    if args.clusters_per_page == 0 || args.initial_pages == 0 || args.max_loads_per_frame == 0 {
        return Err("--clusters-per-page, --initial-pages and --max-loads-per-frame must be > 0".into());
    }
    fs::create_dir_all(&args.out)?;

    // --- 0. hardware device ----------------------------------------------------------------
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
    let wgpu_device = device_wrapper.device().ok_or("no wgpu device")?;
    let wgpu_queue = device_wrapper.queue().ok_or("no wgpu queue")?;
    let adapter_summary = format!(
        "{} ({:?}) - Driver: {} {}[{:?}]",
        adapter_info.name,
        adapter_info.backend,
        adapter_info.driver,
        adapter_info.driver_info,
        adapter_info.device_type
    );

    // --- 1. Mesh + validated complete DAG --------------------------------------------------
    let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
    let vertex_count = positions.len();
    let triangle_count = indices.len() / 3;
    let t_mesh = Instant::now();
    let (mesh, dag_diag) = ClusterDagBuilder::try_build_with_diagnostics(
        &ClusterBuildConfig::default(),
        &positions,
        &normals,
        &uvs,
        &indices,
    )?;
    let dag_stats = mesh
        .validate_cluster_dag()
        .map_err(|e| format!("invalid DAG: {e}"))?;
    let mesh_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;
    let cluster_count = mesh.clusters.len();
    if cluster_count == 0 {
        return Err("DAG has no clusters".into());
    }

    // --- 2. Static identity-indexed pool over ALL DAG clusters -----------------------------
    // Pool cluster index == DAG cluster index (asserted below), which makes `cluster_to_page`
    // a direct DAG-cluster -> page map and lets GPU-selected clusters be rendered by pool id.
    let all_clusters: Vec<(u32, u32)> = (0..cluster_count as u32).map(|c| (c, 0)).collect();
    let t_bridge = Instant::now();
    let identity = TesseraDagVisBufSelection::from_dag_selection_with_options(
        &mesh,
        &all_clusters,
        ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(-12)),
        },
    )?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    if identity.packed_pool.headers.len() != cluster_count
        || identity.work_items.len() != cluster_count
    {
        return Err("identity pool is not indexed by DAG cluster id".into());
    }
    for i in 0..cluster_count {
        if identity.source_cluster_indices[i] != i as u32
            || identity.work_items[i].cluster_id != i as u32
        {
            return Err("identity pool work item / source cluster mapping is not the identity".into());
        }
    }
    let compression = identity.packed_pool.compression_stats();

    // --- 3. Page table + hashed payloads + real file byte store ----------------------------
    let (table, pages) = ClusterPageTable::partition(&identity.packed_pool, args.clusters_per_page)?;
    let page_count = table.page_count();
    if page_count < 2 {
        return Err(format!(
            "need >= 2 pages for the feedback proof (got {page_count}); lower --clusters-per-page or raise the mesh"
        )
        .into());
    }
    let payload_total = table.total_payload_bytes();
    let payload_max = table.max_payload_bytes();
    let store_path = args.out.join("cluster_pages.bin");
    let file_source = FileClusterPageSource::create(&store_path, &pages)?;
    let store_file_bytes = fs::metadata(&store_path)?.len();
    let cluster_to_page: Vec<u32> = (0..cluster_count as u32)
        .map(|c| {
            table
                .page_of_cluster(c)
                .ok_or_else(|| format!("cluster {c} has no page"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // --- 4. Camera, raster/shade config, and GPU hierarchy culler --------------------------
    let aspect = args.width as f32 / args.height as f32;
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 16.0), 45.0, aspect);
    camera.near = 0.2;
    camera.far = 200.0;
    camera.look_at(Vec3::new(0.0, 0.1, 0.0), Vec3::Y);
    let view_proj = camera.view_projection_matrix();
    let cull_params = NaniteCullParams::new(
        view_proj,
        camera.projection_matrix(),
        camera.position,
        camera.near,
        args.width,
        args.height,
    );
    if cull_params.cull_flags & foreplay_render::nanite_cluster_gpu::CULL_FLAG_HIZ_OCCLUSION != 0 {
        return Err("hierarchy culler rejects Hi-Z; default cull flags expected".into());
    }

    let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
    let (_flat_culler, scene) =
        NaniteClusterCullerGpu::from_clustered_meshes(wgpu_device, &[&mesh], &placements)?;
    let hier = NaniteClusterHierarchyCullerGpu::new(wgpu_device, &mesh, &scene.instances)?;
    if hier.max_selected_draws() < 1 || hier.lod_count() < 1 {
        return Err("hierarchy culler built with no capacity".into());
    }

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
        camera_pos: camera.position,
        exposure: 1.35,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.003,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };

    // --- 5. GPU cull once to learn the selected cut (verification + work-item subset) -----
    let mut enc = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_page_feedback_initial_cull_enc"),
    });
    hier.encode_cull(wgpu_queue, &mut enc, &cull_params)?;
    wgpu_queue.submit(Some(enc.finish()));
    let initial_cull = hier.readback(wgpu_device, wgpu_queue)?;
    if initial_cull.overflow != 0 {
        return Err(format!("hierarchy cull overflow: {}", initial_cull.overflow).into());
    }
    if initial_cull.selected_count == 0 {
        return Err("hierarchy cull selected zero clusters".into());
    }
    let mut selected_clusters: Vec<u32> = initial_cull
        .selected
        .iter()
        .map(|d| d.cluster_index)
        .collect();
    selected_clusters.sort_unstable();
    let selected_before_dedup = selected_clusters.len();
    selected_clusters.dedup();
    if selected_clusters.len() != selected_before_dedup {
        return Err("GPU hierarchy cull emitted duplicate cluster ids".into());
    }
    let cull_selected_count = initial_cull.selected_count;
    let cull_selected_triangles = initial_cull.selected_triangles();
    let cull_selected_by_lod = initial_cull.selected_by_lod();
    let cull_nodes_visited = initial_cull.nodes_visited();
    let cull_overflow = initial_cull.overflow;
    let selected_set: std::collections::HashSet<u32> = selected_clusters.iter().copied().collect();
    let canonical_work_items: Vec<GpuCompressedClusterWorkItem> = identity
        .work_items
        .iter()
        .filter(|item| selected_set.contains(&item.cluster_id))
        .copied()
        .collect();
    if canonical_work_items.len() != selected_clusters.len() {
        return Err("selected cluster set does not map 1:1 onto identity work items".into());
    }

    // --- 6. All-resident reference frame for the GPU-selected cut ---------------------------
    let reference = render_pool(
        wgpu_device,
        wgpu_queue,
        &identity.packed_pool,
        &canonical_work_items,
        &instances,
        args.width,
        args.height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        args.warmup_frames,
    )?;
    let reference_digests = frame_digests(&reference.frame);
    let reference_covered = reference.frame.covered_pixel_count();
    let total_pixels = (args.width as usize) * (args.height as usize);
    if reference_covered == 0 {
        return Err("all-resident reference frame covered zero pixels".into());
    }
    save_png(&reference.frame, &args.out.join("reference_all_resident.png"))?;
    let reference_covered_bool: Vec<bool> = reference
        .frame
        .depth_bits
        .iter()
        .map(|d| *d != 0)
        .collect();
    let reference_holes = count_interior_holes(
        &reference_covered_bool,
        args.width as usize,
        args.height as usize,
    );

    // Reference pixel ownership per page (work_item_indices -> work item -> pool cluster -> page).
    let mut page_pixels = vec![0u64; page_count];
    for &wi in &reference.frame.work_item_indices {
        if wi == u32::MAX {
            continue;
        }
        let work_item = wi as usize;
        let cluster = canonical_work_items
            .get(work_item)
            .ok_or("reference pixel work item out of range")?
            .cluster_id;
        let page = table
            .page_of_cluster(cluster)
            .ok_or("reference pixel cluster has no page")?;
        page_pixels[page as usize] += 1;
    }
    let selected_pages: Vec<u32> = (0..page_count as u32)
        .filter(|&p| selected_clusters.iter().any(|&c| cluster_to_page[c as usize] == p))
        .collect();
    let selected_pages_expected: Vec<u32> = {
        let mut v: Vec<u32> = selected_clusters
            .iter()
            .map(|&c| cluster_to_page[c as usize])
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    if selected_pages != selected_pages_expected {
        return Err("selected-page derivation disagrees".into());
    }

    // --- 7. Residency budget: default = working set (pages the GPU-selected cut owns) ------
    let working_set_slots = selected_pages.len();
    let slot_budget = if args.slots == 0 {
        working_set_slots
    } else {
        args.slots
    };
    if slot_budget == 0 {
        return Err("slot budget is zero".into());
    }
    let initial_pages = args.initial_pages.min(page_count).min(slot_budget);
    // Host bootstrap: choose the first `initial_pages` GPU-selected working-set pages by reference
    // pixel ownership so the initial frame is partially visible (not an empty frame).
    let mut bootstrap_order = selected_pages.clone();
    bootstrap_order.sort_unstable_by(|a, b| {
        page_pixels[*b as usize]
            .cmp(&page_pixels[*a as usize])
            .then_with(|| a.cmp(b))
    });
    let initial_load_pages: Vec<u32> = bootstrap_order.into_iter().take(initial_pages).collect();
    let mut stream = HostPageResidency::new(table.clone(), slot_budget, Box::new(file_source))?;
    for &page in &initial_load_pages {
        stream.load_page(page, &mut [])?;
    }
    let initial_resident = resident_page_ids(&stream);
    let initial_used_vram_bytes = stream.pool().used_vram_bytes();
    let budget_vram_bytes = stream.pool().budget().max_vram_bytes;
    if initial_resident.is_empty() {
        return Err("initial resident subset is empty".into());
    }

    // --- 8. GPU page-miss request pass (reads the culler's draw/state buffers directly) ----
    let miss_pass = GpuPageMissRequestPass::new(
        wgpu_device,
        &cluster_to_page,
        page_count as u32,
        hier.max_selected_draws(),
        hier.visible_draws_buffer(),
        hier.state_buffer(),
    )?;
    let miss_workgroups = miss_pass.workgroups();

    // --- 9. The feedback loop --------------------------------------------------------------
    let mut frames: Vec<FrameRecord> = Vec::new();
    let mut phase: &'static str = "initial_load";
    let mut evicted_target: Option<u32> = None;
    let mut reload_phase_frames = 0u32;
    let mut converged = false;
    let mut reload_converged = false;
    let mut first_missing_page: Option<u32> = None;
    let mut total_payload_bytes_read = 0u64;
    let mut total_pages_loaded = 0usize;
    let mut total_pages_evicted = 0usize;

    for frame_index in 0..args.max_frames {
        stream.begin_frame();
        let bits = stream.residency_bitset();
        let resident_before = resident_page_ids(&stream);

        // 9a. GPU: hierarchy cull, then GPU page-miss request list (same command encoder).
        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_page_feedback_enc"),
        });
        hier.encode_cull(wgpu_queue, &mut encoder, &cull_params)?;
        let miss_dispatch = miss_pass.encode(wgpu_queue, &mut encoder, &bits)?;
        wgpu_queue.submit(Some(encoder.finish()));
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("wgpu validation error in cull/miss frame {frame_index}: {err}").into());
        }
        if miss_dispatch.workgroups != miss_workgroups
            || miss_dispatch.selected_capacity != hier.max_selected_draws()
        {
            return Err("page-miss dispatch summary disagrees with construction".into());
        }

        let cull = hier.readback(wgpu_device, wgpu_queue)?;
        if cull.overflow != 0 {
            return Err(format!("hierarchy cull overflow at frame {frame_index}").into());
        }
        let miss = miss_pass.readback(wgpu_device, wgpu_queue)?;
        let miss_sorted = miss.sorted_request_pages();
        if miss.overflow != 0 || miss.invalid_clusters != 0 {
            return Err(format!(
                "GPU page-miss readback invalid at frame {frame_index}: overflow={} invalid={}",
                miss.overflow, miss.invalid_clusters
            )
            .into());
        }
        if miss.request_count as usize != miss_sorted.len() {
            return Err("GPU request count disagrees with read-back page list".into());
        }
        // The GPU read the selected count from its own cull state buffer.
        let expected_examined = cull.selected_count.min(hier.max_selected_draws());
        if miss.selected_examined != expected_examined {
            return Err(format!(
                "GPU miss pass examined {} selected records, expected {}",
                miss.selected_examined, expected_examined
            )
            .into());
        }
        let expected = expected_misses_from_selection(
            &cull.selected,
            &cluster_to_page,
            page_count as u32,
            &bits,
        );
        let gpu_miss_matches =
            miss_sorted == expected && miss.request_count as usize == expected.len();
        if !gpu_miss_matches {
            return Err(format!(
                "GPU miss list {miss_sorted:?} != host verification derivation {expected:?}"
            )
            .into());
        }
        if first_missing_page.is_none() && !miss_sorted.is_empty() {
            first_missing_page = miss_sorted.first().copied();
        }

        // 9b. Render the current frame from the resident-only upload (BEFORE servicing this
        // frame's GPU requests: the loaded pages must only become visible next frame).
        let upload = stream.build_upload();
        let frame_items = upload.filter_work_items(&canonical_work_items);
        let rendered = render_pool(
            wgpu_device,
            wgpu_queue,
            &upload.packed_pool,
            &frame_items,
            &instances,
            args.width,
            args.height,
            view_proj,
            &raster_cfg,
            &shade_cfg,
            args.warmup_frames,
        )?;
        let comparison = compare_frame(&reference.frame, &rendered.frame);
        let digests = frame_digests(&rendered.frame);

        // 9c. Host control: take the GPU page ids and service them (real file reads + hashes).
        let requests = stream.fault_requests_for_pages(&miss_sorted)?;
        let receipt = stream.service_page_faults(&requests, &mut [], args.max_loads_per_frame)?;
        let resident_after = resident_page_ids(&stream);
        total_payload_bytes_read += receipt.payload_bytes_read;
        total_pages_loaded += receipt.pages_loaded;
        total_pages_evicted += receipt.pages_evicted;

        let png: Option<&'static str> = match (phase, frames.len()) {
            ("initial_load", 0) => Some("frame_initial_subset.png"),
            ("initial_load", _) if comparison.matched_reference => Some("frame_converged.png"),
            ("reload_after_evict", _) if miss.request_count > 0 => Some("frame_after_evict.png"),
            ("reload_after_evict", _) if comparison.matched_reference => {
                Some("frame_after_reload.png")
            }
            _ => None,
        };
        if let Some(name) = png {
            save_png(&rendered.frame, &args.out.join(name))?;
        }

        frames.push(FrameRecord {
            frame: frame_index,
            phase,
            resident_pages_before: resident_before,
            residency_bitset_words: bits,
            cull_selected: cull.selected_count,
            cull_selected_triangles: cull.selected_triangles(),
            cull_nodes_visited: cull.nodes_visited(),
            cull_overflow: cull.overflow,
            miss,
            miss_sorted,
            expected_misses: expected,
            gpu_miss_matches_host_derivation: gpu_miss_matches,
            work_item_count: rendered.work_item_count,
            comparison,
            digests,
            render_build_ms: rendered.build_ms,
            receipt: Some(receipt),
            resident_pages_after: resident_after,
            png,
        });

        // 9d. Convergence / reload bookkeeping.
        if phase == "initial_load" {
            if frames.last().expect("frame record").miss.request_count == 0
                && comparison.matched_reference
            {
                converged = true;
                // Choose the page owning the most reference pixels and evict it on the host.
                let mut target = 0usize;
                for p in 1..page_count {
                    if page_pixels[p] > page_pixels[target] {
                        target = p;
                    }
                }
                if page_pixels[target] == 0 {
                    return Err("no page owns a reference pixel; cannot build eviction reload test".into());
                }
                if !stream.evict_page(target as u32, &mut [])? {
                    return Err("evict_page returned false for a resident page".into());
                }
                evicted_target = Some(target as u32);
                phase = "reload_after_evict";
            }
        } else {
            reload_phase_frames += 1;
            if frames.last().expect("frame record").miss.request_count == 0
                && comparison.matched_reference
                && reload_phase_frames >= 2
            {
                reload_converged = true;
                break;
            }
        }
    }

    if !converged {
        return Err(format!(
            "GPU page-miss loop did not converge within {} frames (last miss {:?})",
            args.max_frames,
            frames.last().map(|f| f.miss_sorted.clone())
        )
        .into());
    }
    if !reload_converged {
        return Err(format!(
            "GPU page-miss loop did not reload the evicted page within {} frames",
            args.max_frames
        )
        .into());
    }
    let evicted_target = evicted_target.expect("reload phase entered");
    if stream.resident_page_count() == 0 {
        return Err("no pages resident after reload".into());
    }
    let final_upload = stream.build_upload();
    let final_matches_reference = frames
        .last()
        .map(|f| f.comparison.matched_reference)
        .unwrap_or(false);
    if !final_matches_reference {
        return Err("final frame is not the reference frame".into());
    }
    let convergence_frame = frames
        .iter()
        .find(|f| f.phase == "initial_load" && f.miss.request_count == 0 && f.comparison.matched_reference)
        .map(|f| f.frame)
        .expect("convergence frame recorded");
    let evict_frame = frames
        .iter()
        .find(|f| f.phase == "reload_after_evict" && f.miss.request_count > 0)
        .map(|f| f.frame)
        .expect("eviction frame recorded");
    let reload_frame = frames
        .iter()
        .rev()
        .find(|f| f.phase == "reload_after_evict")
        .map(|f| f.frame)
        .expect("reload frame recorded");

    // --- 10. Negative controls on the GPU pass (no new page loads / no render) -----------
    // (a) same selection, all pages marked resident -> the GPU must report zero misses;
    // (b) same selection, nothing marked resident -> the GPU must request exactly the set of
    //     pages owning the selected clusters. This proves the list is derived from cluster data
    //     and the residency mask, not from host-supplied page ids.
    let all_ones = vec![u32::MAX; page_count.div_ceil(32)];
    let mut scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_page_feedback_negative_control_a"),
    });
    hier.encode_cull(wgpu_queue, &mut encoder, &cull_params)?;
    miss_pass.encode(wgpu_queue, &mut encoder, &all_ones)?;
    wgpu_queue.submit(Some(encoder.finish()));
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error in negative control a: {err}").into());
    }
    let miss_all_resident = miss_pass.readback(wgpu_device, wgpu_queue)?;

    let all_zero = vec![0u32; page_count.div_ceil(32)];
    scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_page_feedback_negative_control_b"),
    });
    hier.encode_cull(wgpu_queue, &mut encoder, &cull_params)?;
    miss_pass.encode(wgpu_queue, &mut encoder, &all_zero)?;
    wgpu_queue.submit(Some(encoder.finish()));
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("wgpu validation error in negative control b: {err}").into());
    }
    let miss_none_resident = miss_pass.readback(wgpu_device, wgpu_queue)?;
    let none_resident_pages = miss_none_resident.sorted_request_pages();
    if none_resident_pages != selected_pages {
        return Err(format!(
            "all-zero residency GPU request {none_resident_pages:?} != selected pages {selected_pages:?}"
        )
        .into());
    }
    if miss_all_resident.request_count != 0 || !miss_all_resident.raw_request_pages.is_empty() {
        return Err("all-resident bitset still produced GPU page requests".into());
    }

    // --- 11. Receipt ----------------------------------------------------------------------
    let command_line = format!(
        "cargo run --release -p foreplay-render --example tessera_gpu_page_feedback -- --out <dir> --stacks {} --slices {} --width {} --height {} --clusters-per-page {} --initial-pages {} --max-loads-per-frame {} --slots {} --warmup-frames {} --max-frames {}",
        args.stacks, args.slices, args.width, args.height, args.clusters_per_page,
        args.initial_pages, args.max_loads_per_frame, args.slots, args.warmup_frames, args.max_frames
    );
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-gpu-page-feedback-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(r, "  \"board_item\": \"Wave J G3q tessera-gpu-page-feedback-v1\",");
    let _ = writeln!(r, "  \"mode\": \"ENGINE R&D, Track X convergence (not Track H parity)\",");
    let _ = writeln!(r, "  \"command\": \"{}\",", json_escape(&command_line));
    let _ = writeln!(r, "  \"adapter\": {{\"name\": \"{}\", \"backend\": \"{:?}\", \"device_type\": \"{:?}\", \"driver\": \"{}\", \"driver_info\": \"{}\", \"is_hardware_accelerated_report\": true, \"summary\": \"{}\"}},",
        json_escape(&adapter_info.name), adapter_info.backend, adapter_info.device_type,
        json_escape(&adapter_info.driver), json_escape(&adapter_info.driver_info), json_escape(&adapter_summary));

    let _ = writeln!(r, "  \"mesh\": {{\"kind\": \"deterministic procedural displaced UV-sphere (closed; same generator as G3e/G3i/G3k)\", \"stacks\": {}, \"slices\": {}, \"triangles\": {}, \"vertices\": {}, \"mesh_build_ms\": {:.3}, \"lod_count\": {}, \"lod_cluster_counts\": {}, \"lod_triangle_counts\": {}, \"total_clusters\": {}, \"mesh_radius\": {:.4}}},",
        args.stacks, args.slices, triangle_count, vertex_count, mesh_ms, mesh.lod_count,
        u32_array(&mesh.lod_cluster_counts), u32_array(&mesh.lod_triangle_counts), mesh.total_clusters(), mesh.mesh_radius);
    let _ = writeln!(r, "  \"dag\": {{\"valid\": true, \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {}, \"nodes_by_lod\": {}, \"roots_by_lod\": {}, \"leaves_by_lod\": {}, \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pair_fallback_groups\": {}, \"pair_fallbacks_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}}}},",
        dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count,
        u32_array(&dag_stats.nodes_by_lod), u32_array(&dag_stats.roots_by_lod), u32_array(&dag_stats.leaves_by_lod),
        dag_diag.groups_attempted, dag_diag.groups_simplified, dag_diag.pair_fallback_groups,
        dag_diag.pair_fallbacks_simplified, dag_diag.pass_through_parents, dag_diag.parent_links);

    let _ = writeln!(r, "  \"identity_pool\": {{\"kind\": \"TesseraDagVisBufSelection::from_dag_selection_with_options over ALL DAG clusters; pool cluster index == DAG cluster index (asserted)\", \"headers\": {}, \"work_items\": {}, \"index_count\": {}, \"bridge_ms\": {:.3}, \"codec_profile\": \"HighPrecision16B\", \"global_grid_snap_exponent\": -12, \"compressed_bytes\": {}, \"uncompressed_bytes\": {}}},",
        identity.packed_pool.headers.len(), identity.work_items.len(), identity.index_count, bridge_ms,
        compression.packed_header_bytes + compression.packed_vertex_bytes + compression.packed_index_bytes,
        compression.uncompressed_vertex_bytes + compression.uncompressed_index_bytes);

    let _ = writeln!(r, "  \"page_table\": {{\"page_count\": {}, \"clusters_per_page\": {}, \"cluster_count\": {}, \"payload_bytes_total\": {}, \"payload_bytes_max\": {}, \"slot_budget_slots\": {}, \"working_set_slots\": {}, \"working_set_pages\": {}, \"file_bytes\": {}}},",
        page_count, args.clusters_per_page, table.cluster_count(), payload_total, payload_max,
        slot_budget, working_set_slots, u32_array(&selected_pages), store_file_bytes);

    let _ = writeln!(r, "  \"gpu_cull\": {{\"culler\": \"NaniteClusterHierarchyCullerGpu (cs_hierarchy_cull_clusters, top-down level-synchronous GPU traversal)\", \"selected_clusters\": {}, \"selected_triangles\": {}, \"selected_by_lod\": {}, \"nodes_visited\": {}, \"cull_overflow\": {}, \"cull_flags\": {}, \"selected_pages\": {}, \"topology_upload_only\": true}},",
        cull_selected_count, cull_selected_triangles, u32_array(&cull_selected_by_lod),
        cull_nodes_visited, cull_overflow, cull_params.cull_flags, u32_array(&selected_pages));

    let _ = writeln!(r, "  \"gpu_page_miss_pass\": {{\"kernel\": \"cs_page_miss_requests\", \"workgroup_size\": 64, \"workgroups\": {}, \"selected_capacity\": {}, \"page_count\": {}, \"max_requests\": {}, \"request_buffer_bytes\": {}, \"reads\": [\"hierarchy visible_draws (GpuVisibleClusterDraw[])\", \"hierarchy cull_state[0] (GPU selected count)\", \"cluster_to_page map\", \"residency bitset (uploaded from HostPageResidency::residency_bitset)\"], \"host_writes_per_dispatch\": [\"residency bitset\", \"uniform block\", \"zero request counter\", \"zero dedup seen bitset\"], \"host_writes_page_ids\": false, \"request_dedup\": \"atomicOr on seen bitset, atomicAdd on request counter\", \"request_order\": \"GPU atomic order (host sorts for hashing / service)\"}},",
        miss_pass.workgroups(), miss_pass.selected_capacity(), miss_pass.page_count(), miss_pass.max_requests(),
        miss_pass.max_requests() * 4);

    let _ = writeln!(r, "  \"initial_residency\": {{\"kind\": \"host bootstrap only (before the first GPU frame)\", \"slot_budget\": {}, \"initial_pages_loaded_by_host\": {}, \"initial_resident_pages\": {}, \"used_vram_bytes\": {}, \"budget_vram_bytes\": {}}},",
        slot_budget, u32_array(&initial_load_pages), u32_array(&initial_resident), initial_used_vram_bytes, budget_vram_bytes);

    let _ = writeln!(r, "  \"all_resident_reference\": {{");
    let _ = writeln!(r, "    \"kind\": \"identity packed pool + GPU-cull-selected identity work items; no page round-trip\",");
    let _ = writeln!(r, "    \"selected_clusters\": {}, \"work_item_count\": {}, \"covered_pixels\": {}, \"total_pixels\": {}, \"covered_fraction\": {:.6}, \"interior_holes\": {},", selected_clusters.len(), canonical_work_items.len(), reference_covered, total_pixels, reference_covered as f64 / total_pixels as f64, reference_holes);
    let _ = writeln!(r, "    \"digests\": {},", digests_json(&reference_digests));
    let _ = writeln!(r, "    \"dispatch\": {},", dispatch_json(&reference.dispatch));
    let _ = writeln!(r, "    \"page_pixel_ownership\": {}, \"render_build_ms\": {:.3}, \"png\": \"reference_all_resident.png\"", u64_array(&page_pixels), reference.build_ms);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"gpu_feedback_frames\": [");
    for (i, f) in frames.iter().enumerate() {
        let comma = if i + 1 == frames.len() { "" } else { "," };
        let _ = writeln!(r, "    {{");
        let _ = writeln!(r, "      \"frame\": {}, \"phase\": \"{}\",", f.frame, f.phase);
        let _ = writeln!(r, "      \"resident_pages_before\": {}, \"residency_bitset_words\": {},", u32_array(&f.resident_pages_before), u32_array(&f.residency_bitset_words));
        let _ = writeln!(r, "      \"cull_selected\": {}, \"cull_selected_triangles\": {}, \"cull_nodes_visited\": {}, \"cull_overflow\": {},", f.cull_selected, f.cull_selected_triangles, f.cull_nodes_visited, f.cull_overflow);
        let _ = writeln!(r, "      \"gpu_request_count\": {}, \"gpu_request_overflow\": {}, \"gpu_request_invalid_clusters\": {}, \"gpu_request_selected_examined\": {},", f.miss.request_count, f.miss.overflow, f.miss.invalid_clusters, f.miss.selected_examined);
        let _ = writeln!(r, "      \"gpu_request_raw_list\": {}, \"gpu_request_sorted_pages\": {}, \"gpu_request_list_digest\": \"{:#018x}\",", u32_array(&f.miss.raw_request_pages), u32_array(&f.miss_sorted), digest_words(&f.miss_sorted));
        let _ = writeln!(r, "      \"gpu_miss_matches_host_derivation\": {}, \"host_verification_misses\": {},", f.gpu_miss_matches_host_derivation, u32_array(&f.expected_misses));
        let _ = writeln!(r, "      \"work_items_rendered\": {}, \"covered_pixels\": {}, \"missing_vs_reference\": {}, \"extra_vs_reference\": {}, \"rgba_changed_vs_reference\": {}, \"interior_holes\": {}, \"reference_interior_holes\": {}, \"matched_reference\": {},", f.work_item_count, f.comparison.covered, f.comparison.missing_vs_reference, f.comparison.extra_vs_reference, f.comparison.rgba_changed_vs_reference, f.comparison.interior_holes, f.comparison.reference_interior_holes, f.comparison.matched_reference);
        let _ = writeln!(r, "      \"digests\": {}, \"render_build_ms\": {:.3},", digests_json(&f.digests), f.render_build_ms);
        let _ = writeln!(r, "      \"service_receipt\": {},", receipt_json(f.receipt.as_ref().expect("receipt")));
        let _ = writeln!(r, "      \"resident_pages_after\": {}, \"png\": {}", u32_array(&f.resident_pages_after), f.png.map(|p| format!("\"{p}\"")).unwrap_or_else(|| "null".into()));
        let _ = writeln!(r, "    }}{comma}");
    }
    let _ = writeln!(r, "  ],");

    let pre_evict_frames: Vec<&FrameRecord> = frames
        .iter()
        .filter(|f| f.phase == "initial_load")
        .collect();
    let conv_faults: usize = pre_evict_frames
        .iter()
        .filter_map(|f| f.receipt.as_ref())
        .map(|r| r.faults_received)
        .sum();
    let conv_loaded: usize = pre_evict_frames
        .iter()
        .filter_map(|f| f.receipt.as_ref())
        .map(|r| r.pages_loaded)
        .sum();
    let conv_read: u64 = pre_evict_frames
        .iter()
        .filter_map(|f| f.receipt.as_ref())
        .map(|r| r.payload_bytes_read)
        .sum();
    let conv_evicted: usize = pre_evict_frames
        .iter()
        .filter_map(|f| f.receipt.as_ref())
        .map(|r| r.pages_evicted)
        .sum();
    let _ = writeln!(r, "  \"convergence\": {{\"converged\": true, \"frame\": {}, \"frames_to_convergence\": {}, \"frames_considered\": {}, \"total_gpu_requested_pages\": {}, \"total_pages_loaded\": {}, \"total_payload_bytes_read\": {}, \"total_pages_evicted\": {}, \"first_missing_page\": {}, \"initial_covered_pixels\": {}, \"final_covered_pixels\": {}, \"final_digest_equal_reference\": true}},",
        convergence_frame, convergence_frame + 1, frames.len(), conv_faults, conv_loaded, conv_read, conv_evicted,
        first_missing_page.map(|p| p as i64).unwrap_or(-1),
        frames.first().map(|f| f.comparison.covered).unwrap_or(0),
        frames.iter().find(|f| f.phase == "initial_load" && f.comparison.matched_reference).map(|f| f.comparison.covered).unwrap_or(0));

    let evict_record = frames.iter().find(|f| f.frame == evict_frame).expect("evict record");
    let reload_record = frames.iter().find(|f| f.frame == reload_frame).expect("reload record");
    let _ = writeln!(r, "  \"reload_after_evict\": {{");
    let _ = writeln!(r, "    \"evicted_page\": {}, \"evicted_page_owned_reference_pixels\": {}, \"evict_frame\": {},", evicted_target, page_pixels[evicted_target as usize], evict_frame);
    let _ = writeln!(r, "    \"evict_frame_gpu_request_pages\": {}, \"evict_frame_covered_pixels\": {}, \"evict_frame_missing_vs_reference\": {}, \"evict_frame_interior_holes\": {},", u32_array(&evict_record.miss_sorted), evict_record.comparison.covered, evict_record.comparison.missing_vs_reference, evict_record.comparison.interior_holes);
    let _ = writeln!(r, "    \"evict_frame_service_receipt\": {},", receipt_json(evict_record.receipt.as_ref().expect("evict receipt")));
    let _ = writeln!(r, "    \"reload_frame\": {}, \"reload_frame_gpu_request_count\": {}, \"reload_frame_covered_pixels\": {}, \"reload_frame_matches_reference\": {}, \"reload_frame_digests\": {}", reload_frame, reload_record.miss.request_count, reload_record.comparison.covered, reload_record.comparison.matched_reference, digests_json(&reload_record.digests));
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"negative_controls\": {{\"all_resident_bitset_gpu_requests\": {}, \"all_zero_bitset_gpu_requests\": {}, \"all_zero_bitset_matches_selected_pages\": true, \"all_zero_bitset_pages\": {}}},",
        miss_all_resident.request_count, none_resident_pages.len(), u32_array(&none_resident_pages));

    let _ = writeln!(r, "  \"final_residency\": {{\"resident_pages\": {}, \"resident_page_count\": {}, \"used_vram_bytes\": {}, \"budget_vram_bytes\": {}, \"cumulative_payload_bytes_read\": {}, \"cumulative_payload_bytes_evicted\": {}, \"cumulative_pages_loaded\": {}, \"cumulative_pages_reloaded\": {}, \"cumulative_pages_evicted\": {}, \"cumulative_hash_checks_passed\": {}, \"final_upload_resident_pages\": {}}},",
        u32_array(&resident_page_ids(&stream)), stream.resident_page_count(), stream.pool().used_vram_bytes(),
        stream.pool().budget().max_vram_bytes, stream.total_payload_bytes_read(), stream.total_payload_bytes_evicted(),
        stream.total_pages_loaded(), stream.total_pages_reloaded(), stream.total_pages_evicted(),
        stream.total_hash_checks_passed(), u32_array(&final_upload.resident_pages));

    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"gpu_request_list_matches_host_derivation_every_frame\": true,");
    let _ = writeln!(r, "    \"gpu_request_list_nonempty_on_initial_frames\": {},",
        frames.iter().filter(|f| f.miss.request_count > 0).count() > 0);
    let _ = writeln!(r, "    \"initial_frame_has_visible_holes\": {},", frames.first().map(|f| f.comparison.missing_vs_reference > 0).unwrap_or(false));
    let _ = writeln!(r, "    \"initial_frame_matches_reference\": {},", frames.first().map(|f| f.comparison.matched_reference).unwrap_or(true));
    let _ = writeln!(r, "    \"converged_frame_bit_identical_to_reference\": true,");
    let _ = writeln!(r, "    \"evict_frame_has_visible_holes_and_gpu_request\": {},",
        evict_record.miss.request_count > 0 && evict_record.comparison.missing_vs_reference > 0);
    let _ = writeln!(r, "    \"reload_frame_bit_identical_to_reference\": true,");
    let _ = writeln!(r, "    \"request_buffer_written_by_gpu_only\": true,");
    let _ = writeln!(r, "    \"host_writes_page_ids_to_request_buffer\": false,");
    let _ = writeln!(r, "    \"all_resident_bitset_produces_zero_requests\": {},",
        miss_all_resident.request_count == 0);
    let _ = writeln!(r, "    \"all_zero_bitset_produces_exactly_selected_pages\": true");
    let _ = writeln!(r, "  }},");

    let limitations = [
        "GPU page-miss kernel is a new standalone compute pass (cs_page_miss_requests) in nanite_cluster_pages.rs; it reads the hierarchy culler's visible_draws/state buffers, but the hierarchy culler itself is unchanged and still culls every DAG node regardless of page residency (no residency-filtered LOD fallback inside the cull).",
        "The host still controls the loop: it reads back the GPU request buffer (verification + necessary control), sorts the page ids, and calls the synchronous HostPageResidency::service_page_faults which reads page bytes from a local file. There is no async I/O worker or persistent wgpu slot ring; each frame builds a fresh HardwareCompressedVisBufRenderer over the rebuilt resident upload pool.",
        "The request list order is GPU atomic order (not portable); receipts record both the raw list and a host-sorted deterministic list. Request priority is a host load policy (lower page id first), not a GPU visibility rank.",
        "The GPU only sees a residency bitset uploaded from the host page table; eviction is a host action (an explicit evict_page after convergence, plus the LRU path inside HostPageResidency). There is no GPU-side allocator/defragmentation or GPU-driven eviction.",
        "One static camera and one instance; the cull selection is computed once for the reference and is identical every frame (the GPU re-runs the cull each frame). No mixed-LOD sweep, no Hi-Z occlusion, no timing claim.",
        "The slot budget defaults to the working set (pages owning the selected cut) so the loop can converge without thrash; a smaller --slots may evict and keep faulting. All timings in the receipt are host wall-clock around setup/readback, not steady-state GPU frame time.",
        "Only one adapter/backend (this host's Metal device) is exercised; no production/editor/main-view integration, no cooked-package or network streaming, no claim about T-05 closure.",
    ];
    let _ = writeln!(r, "  \"limitations\": [");
    for (i, line) in limitations.iter().enumerate() {
        let comma = if i + 1 == limitations.len() { "" } else { "," };
        let _ = writeln!(r, "    \"{}\"{comma}", json_escape(line));
    }
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");

    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, r)?;

    println!(
        "tessera_gpu_page_feedback: pages={} selected={} working_set_slots={} init_resident={:?}; frame0 covered={} missing={} holes={} gpu_requests={:?}; converged frame {} covered={}; evict page {} -> holes frame {} requests {:?}; reload frame {} match={}; total reads={}B loads={} evicts={}",
        page_count,
        selected_clusters.len(),
        slot_budget,
        initial_resident,
        frames[0].comparison.covered,
        frames[0].comparison.missing_vs_reference,
        frames[0].comparison.interior_holes,
        frames[0].miss_sorted,
        convergence_frame,
        frames.iter().find(|f| f.frame == convergence_frame).map(|f| f.comparison.covered).unwrap_or(0),
        evicted_target, evict_frame, evict_record.miss_sorted, reload_frame, final_matches_reference,
        total_payload_bytes_read, total_pages_loaded, total_pages_evicted
    );
    println!("wrote {}", receipt_path.display());
    Ok(())
}
