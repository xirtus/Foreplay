// SPDX-License-Identifier: MPL-2.0
//! Tessera G3k — first real page-streaming slice.
//!
//! The existing `ResidentClusterPool::service_page_faults` only rewrote resident-slot integers.
//! This proof adds real hashed **page payload bytes**, a page table, and a host residency
//! manager that reads the payload from a real file store, verifies its hash, copies it into a
//! fixed physical slot, and rebuilds the compressed VisBuf upload pool from only the resident
//! slots. It then renders:
//!
//! 1. an **all-resident reference** frame straight from the full `TesseraDagVisBufSelection`
//!    pool (no paging at all);
//! 2. the same frame after a **cold fault load** through `HostPageResidency` (page bytes read
//!    from `cluster_pages.bin`, hashes verified, upload pool rebuilt from slot bytes) — the
//!    four frame buffers must be bit-identical to the reference;
//! 3. a frame **after evicting** the page that owned the most reference pixels — coverage and
//!    RGBA must change measurably (proves the eviction is visible, not integer-only);
//! 4. the frame after **reloading** that page through a `PageFaultRequest` — all four buffers
//!    must be bit-identical to the reference again;
//! 5. a **tight-budget LRU run** (2 slots over all pages) — page states, evictions and bytes
//!    moved are recorded, and the last-resident-pages frame is rendered.
//!
//! What this is not: no async I/O thread, no wgpu buffer streaming/reuse, no GPU-side allocation,
//! no GPU page-fault feedback loop, no DAG mixed-LOD cut (the selection is the full LOD0 leaf
//! level), no steady-state renderer (a fresh `HardwareCompressedVisBufRenderer` is built per
//! upload snapshot for the proof).
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_page_streaming -- --out <dir>

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap, PackedClusterPool,
};
use foreplay_render::nanite_cluster_gpu::{ClusterBuildConfig, ClusterDagBuilder};
use foreplay_render::nanite_cluster_pages::{
    ClusterPageTable, FileClusterPageSource, HostPageFaultReceipt, HostPageResidency,
    ResidentClusterUpload,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, CompressedVisBufVramStats,
    GpuCompressedClusterWorkItem, HardwareCompressedVisBufDispatchCounts,
    HardwareCompressedVisBufRenderer, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::nanite_virtual_stream::PageFaultRequest;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_page_streaming — Tessera G3k real cluster page payload + host residency + visible proof

USAGE:
    cargo run --release -p foreplay-render --example tessera_page_streaming -- --out <dir> \
        [--stacks <n>] [--slices <n>] [--width <px>] [--height <px>] \
        [--clusters-per-page <n>] [--slots <n>] [--warmup-frames <n>]

  --out <dir>             Output directory (created if missing). Required.
  --stacks <n>            Displaced-sphere latitude segments (default 48)
  --slices <n>            Displaced-sphere longitude segments (default 64)
  --width <px>            Frame width, multiple of 64 (default 640)
  --height <px>           Frame height (default 360)
  --clusters-per-page <n> Clusters packed into one page payload (default 4)
  --slots <n>             Slots for the tight-budget LRU run (default 2)
  --warmup-frames <n>     GPU frames before the verification readback (default 2)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    clusters_per_page: usize,
    slots: usize,
    warmup_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut stacks = 48usize;
        let mut slices = 64usize;
        let mut width = 640u32;
        let mut height = 360u32;
        let mut clusters_per_page = 4usize;
        let mut slots = 2usize;
        let mut warmup_frames = 2u32;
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
                "--clusters-per-page" => {
                    clusters_per_page = args
                        .next()
                        .ok_or("--clusters-per-page needs a number")?
                        .parse()
                        .map_err(|_| "--clusters-per-page must be a positive integer")?;
                }
                "--slots" => {
                    slots = args
                        .next()
                        .ok_or("--slots needs a number")?
                        .parse()
                        .map_err(|_| "--slots must be a positive integer")?;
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
            clusters_per_page,
            slots,
            warmup_frames,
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

fn dispatch_json(d: &HardwareCompressedVisBufDispatchCounts) -> String {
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

fn vram_json(v: &CompressedVisBufVramStats) -> String {
    format!(
        "{{\"compressed_geometry_bytes\": {}, \"equivalent_uncompressed_bytes\": {}, \"uncompressed_vertex_buffer_bytes\": {}, \"compression_ratio\": {:.4}}}",
        v.compressed_geometry_bytes,
        v.equivalent_uncompressed_bytes,
        v.uncompressed_vertex_buffer_bytes,
        v.compression_ratio
    )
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

fn routing_json(f: &CompressedVisBufFrameOutput) -> String {
    let r = f.routing_counters;
    format!(
        "{{\"sw_clusters_count\": {}, \"hw_clusters_count\": {}, \"sw_triangles_count\": {}, \"hw_triangles_count\": {}, \"sw_pixels_written\": {}, \"culled_triangles_count\": {}, \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}, \"hw_cluster_queue_len\": {}, \"hw_indirect_args\": [{}, {}, {}, {}]}}",
        r.sw_clusters_count,
        r.hw_clusters_count,
        r.sw_triangles_count,
        r.hw_triangles_count,
        r.sw_pixels_written,
        r.culled_triangles_count,
        r.contested_pixels_count,
        r.hw_queue_overflow_count,
        f.hw_cluster_queue.len(),
        f.hw_indirect_args.vertex_count,
        f.hw_indirect_args.instance_count,
        f.hw_indirect_args.first_vertex,
        f.hw_indirect_args.first_instance
    )
}

// ============================================================================
// VisBuf render helper (fresh persistent renderer per upload snapshot)
// ============================================================================

struct RenderResult {
    frame: CompressedVisBufFrameOutput,
    dispatch: HardwareCompressedVisBufDispatchCounts,
    work_item_count: usize,
    build_ms: f64,
    vram_stats: CompressedVisBufVramStats,
}

#[allow(clippy::too_many_arguments)]
fn render_pool(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &PackedClusterPool,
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
    let vram_stats = renderer.vram_stats().clone();
    let frame = renderer.read_back_frame(device, queue)?;
    let item_count = work_items.len();
    Ok(RenderResult {
        frame,
        dispatch,
        work_item_count: item_count,
        build_ms,
        vram_stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    upload: &ResidentClusterUpload,
    canonical_work_items: &[GpuCompressedClusterWorkItem],
    instances: &[GpuVisBufInstance],
    width: u32,
    height: u32,
    view_proj: Mat4,
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    warmup_frames: u32,
) -> Result<RenderResult, Box<dyn Error>> {
    let items = upload.filter_work_items(canonical_work_items);
    render_pool(
        device,
        queue,
        &upload.packed_pool,
        &items,
        instances,
        width,
        height,
        view_proj,
        raster_cfg,
        shade_cfg,
        warmup_frames,
    )
}

fn save_png(frame: &CompressedVisBufFrameOutput, path: &std::path::Path) -> Result<(), Box<dyn Error>> {
    let rgba = frame.to_rgba8_bytes();
    image::RgbaImage::from_raw(frame.width, frame.height, rgba)
        .ok_or("frame buffer does not match image dimensions")?
        .save(path)?;
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_page_streaming: {e}");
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
    if args.clusters_per_page == 0 || args.slots == 0 {
        return Err("--clusters-per-page and --slots must be > 0".into());
    }
    fs::create_dir_all(&args.out)?;

    // --- 0. hardware device ----------------------------------------------------------------
    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err("adapter is DeviceType::Cpu (software fallback); proof requires a hardware adapter".into());
    }
    let wgpu_device = device_wrapper.device().ok_or("no wgpu device")?;
    let wgpu_queue = device_wrapper.queue().ok_or("no wgpu queue")?;
    let adapter_summary = format!(
        "{} ({:?}) - Driver: {} {}[{:?}]",
        adapter_info.name, adapter_info.backend, adapter_info.driver, adapter_info.driver_info, adapter_info.device_type
    );

    // --- 1. Mesh + validated DAG + LOD0 leaf selection ------------------------------------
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

    let lod0_count = mesh.lod_cluster_counts.first().copied().unwrap_or(0) as usize;
    let mut selection: Vec<(u32, u32)> = (0..lod0_count as u32).map(|c| (c, 0)).collect();
    if lod0_count == 0 {
        return Err("no LOD0 clusters".into());
    }
    selection.sort_unstable();
    let t_bridge = Instant::now();
    let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
        &mesh,
        &selection,
        ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(-12)),
        },
    )?;
    let bridge_ms = t_bridge.elapsed().as_secs_f64() * 1000.0;
    let compression = bridge.packed_pool.compression_stats();

    // --- 2. Page payloads, page table, file byte store ------------------------------------
    let (table, pages) = ClusterPageTable::partition(&bridge.packed_pool, args.clusters_per_page)?;
    let page_count = table.page_count();
    if page_count < 2 {
        return Err(format!(
            "need >= 2 pages for evict/load proof (got {page_count}); lower --clusters-per-page or raise the mesh"
        )
        .into());
    }
    let payload_lens: Vec<u32> = table.entries().iter().map(|e| e.payload_bytes).collect();
    let payload_total = table.total_payload_bytes();
    let payload_max = table.max_payload_bytes();
    let uncompressed_total = table.total_uncompressed_bytes();

    let store_path = args.out.join("cluster_pages.bin");
    let file_source = FileClusterPageSource::create(&store_path, &pages)?;
    let store_file_bytes = fs::metadata(&store_path)?.len();

    // --- 3. All-resident reference straight from the bridge (no page round-trip) ----------
    let aspect = args.width as f32 / args.height as f32;
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 16.0), 45.0, aspect);
    camera.near = 0.2;
    camera.far = 200.0;
    camera.look_at(Vec3::new(0.0, 0.1, 0.0), Vec3::Y);
    let view_proj = camera.view_projection_matrix();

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

    let reference = render_pool(
        wgpu_device,
        wgpu_queue,
        &bridge.packed_pool,
        &bridge.work_items,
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

    // Validate the reference work-item index buffer before using it for page ownership.
    for &wi in &reference.frame.work_item_indices {
        if wi != u32::MAX && wi as usize >= bridge.work_items.len() {
            return Err("reference frame work_item_index out of range".into());
        }
    }

    // --- 4. Cold fault load through HostPageResidency with real file bytes ----------------
    let mut stream = HostPageResidency::new(table.clone(), page_count, Box::new(file_source))?;
    let all_faults: Vec<PageFaultRequest> = (0..page_count)
        .map(|pid| PageFaultRequest {
            page_id: pid as u32,
            cluster_id: table.entry(pid as u32).expect("page entry").cluster_ids[0],
            fallback_cluster_id: 0,
            priority_sse_fixed: (page_count - pid) as u32 * 1024,
        })
        .collect();
    let batch = page_count.div_ceil(2);
    let cold_a = stream.service_page_faults(&all_faults, &mut [], batch)?;
    if cold_a.deferred_fault_pages == 0 {
        return Err("cold load batch did not defer any requested pages".into());
    }
    let cold_b = stream.service_page_faults(&all_faults, &mut [], page_count)?;
    if stream.resident_page_count() != page_count {
        return Err("cold load did not make every page resident".into());
    }
    let cold_upload = stream.build_upload();
    let upload_equals_bridge = cold_upload.packed_pool.headers == bridge.packed_pool.headers
        && cold_upload.packed_pool.vertex_words == bridge.packed_pool.vertex_words
        && cold_upload.packed_pool.index_words == bridge.packed_pool.index_words;
    if !upload_equals_bridge {
        return Err("rebuilt upload pool differs from the original full pool".into());
    }
    let cold = render_upload(
        wgpu_device,
        wgpu_queue,
        &cold_upload,
        &bridge.work_items,
        &instances,
        args.width,
        args.height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        args.warmup_frames,
    )?;
    let cold_digests = frame_digests(&cold.frame);
    if cold_digests != reference_digests
        || cold.frame.covered_pixel_count() != reference_covered
    {
        return Err("cold fault-loaded frame is not bit-identical to the all-resident reference".into());
    }

    // --- 5. Page visibility: pick the page owning the most reference pixels ----------------
    let mut page_pixels = vec![0u64; page_count];
    for &wi in &reference.frame.work_item_indices {
        if wi == u32::MAX {
            continue;
        }
        let work_item = wi as usize;
        let canonical = bridge.source_cluster_indices[work_item];
        let page_id = table
            .page_of_cluster(canonical)
            .ok_or("reference pixel cluster has no page")?;
        page_pixels[page_id as usize] += 1;
    }
    let mut target_page = 0usize;
    for p in 1..page_count {
        if page_pixels[p] > page_pixels[target_page] {
            target_page = p;
        }
    }
    if page_pixels[target_page] == 0 {
        return Err("no page owns a reference pixel; cannot build a visible eviction test".into());
    }

    // --- 6. Evict the most-visible page, render the partial frame -------------------------
    stream.begin_frame();
    if !stream.evict_page(target_page as u32, &mut [])? {
        return Err("evict_page returned false for a resident page".into());
    }
    if stream.page_state(target_page as u32).is_none()
        || stream.residency_table()[target_page].state
            != foreplay_render::nanite_cluster_pages::PageResidencyState::Evicted
    {
        return Err("page state is not Evicted after eviction".into());
    }
    let evict_upload = stream.build_upload();
    if evict_upload.resident_pages.contains(&(target_page as u32)) {
        return Err("evicted page still present in the rebuilt upload".into());
    }
    let after_evict = render_upload(
        wgpu_device,
        wgpu_queue,
        &evict_upload,
        &bridge.work_items,
        &instances,
        args.width,
        args.height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        args.warmup_frames,
    )?;
    let after_evict_digests = frame_digests(&after_evict.frame);
    let after_evict_covered = after_evict.frame.covered_pixel_count();
    let mut only_reference = 0u64;
    let mut only_after_evict = 0u64;
    let mut rgba_diff_pixels = 0u64;
    for i in 0..total_pixels {
        let r = reference.frame.depth_bits[i] != 0;
        let e = after_evict.frame.depth_bits[i] != 0;
        match (r, e) {
            (true, true) => {}
            (true, false) => only_reference += 1,
            (false, true) => only_after_evict += 1,
            (false, false) => {}
        }
        if reference.frame.rgba8[i] != after_evict.frame.rgba8[i] {
            rgba_diff_pixels += 1;
        }
    }
    if after_evict_digests == reference_digests
        || after_evict_covered >= reference_covered
        || rgba_diff_pixels == 0
    {
        return Err(format!(
            "evicting page {target_page} did not produce a visible pixel change (covered {reference_covered} -> {after_evict_covered}, rgba diff {rgba_diff_pixels})"
        )
        .into());
    }
    save_png(&after_evict.frame, &args.out.join("frame_after_evict.png"))?;

    // --- 7. Reload the evicted page through a page fault -> bit-identical again -----------
    let reload_fault = PageFaultRequest {
        page_id: target_page as u32,
        cluster_id: table.entry(target_page as u32).expect("page entry").cluster_ids[0],
        fallback_cluster_id: 0,
        priority_sse_fixed: 1024,
    };
    let t_reload = Instant::now();
    let reload_receipt = stream.service_page_faults(&[reload_fault], &mut [], 1)?;
    let reload_service_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    if reload_receipt.pages_loaded != 1
        || reload_receipt.pages_reloaded != 1
        || reload_receipt.pages_evicted != 0
        || reload_receipt.payload_bytes_read != u64::from(payload_lens[target_page])
        || reload_receipt.hash_checks_passed != 1
    {
        return Err("reload fault receipt does not show one reloaded, hash-checked page".into());
    }
    let reload_upload = stream.build_upload();
    let reloaded = render_upload(
        wgpu_device,
        wgpu_queue,
        &reload_upload,
        &bridge.work_items,
        &instances,
        args.width,
        args.height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        args.warmup_frames,
    )?;
    let reloaded_digests = frame_digests(&reloaded.frame);
    let reloaded_exact = reloaded.frame.rgba8 == reference.frame.rgba8
        && reloaded.frame.depth_bits == reference.frame.depth_bits
        && reloaded.frame.payloads == reference.frame.payloads
        && reloaded.frame.work_item_indices == reference.frame.work_item_indices;
    if !reloaded_exact || reloaded_digests != reference_digests {
        return Err("reloaded frame is not bit-identical to the all-resident reference".into());
    }
    save_png(&reloaded.frame, &args.out.join("frame_after_reload.png"))?;

    // --- 8. Tight-budget LRU run: 2 slots over all pages -----------------------------------
    let tight_slots = args.slots.min(page_count - 1).max(1);
    let tight_source = FileClusterPageSource::open(&store_path, &payload_lens)?;
    let mut tight = HostPageResidency::new(table.clone(), tight_slots, Box::new(tight_source))?;
    let mut tight_loaded = 0usize;
    let mut tight_evicted = 0usize;
    let mut tight_bytes_read = 0u64;
    let mut tight_hash_checks = 0usize;
    let mut tight_receipts: Vec<HostPageFaultReceipt> = Vec::with_capacity(page_count);
    for pid in 0..page_count as u32 {
        let fault = PageFaultRequest {
            page_id: pid,
            cluster_id: table.entry(pid).expect("page entry").cluster_ids[0],
            fallback_cluster_id: 0,
            priority_sse_fixed: 1024,
        };
        let receipt = tight.service_page_faults(&[fault], &mut [], 1)?;
        tight_loaded += receipt.pages_loaded;
        tight_evicted += receipt.pages_evicted;
        tight_bytes_read += receipt.payload_bytes_read;
        tight_hash_checks += receipt.hash_checks_passed;
        tight_receipts.push(receipt);
    }
    let expected_evictions = page_count - tight_slots;
    if tight_loaded != page_count
        || tight_evicted != expected_evictions
        || tight.pool().total_evictions() as usize != expected_evictions
        || tight_bytes_read != payload_total
        || tight_hash_checks != page_count
    {
        return Err(format!(
            "tight-budget LRU accounting mismatch: loaded {tight_loaded}, evicted {tight_evicted} (expected {expected_evictions}), bytes {tight_bytes_read}, hashes {tight_hash_checks}"
        )
        .into());
    }
    let tight_upload = tight.build_upload();
    let expected_resident: Vec<u32> = ((page_count - tight_slots)..page_count)
        .map(|p| p as u32)
        .collect();
    if tight_upload.resident_pages != expected_resident {
        return Err(format!(
            "tight-budget LRU final resident pages {:?} != expected {:?}",
            tight_upload.resident_pages, expected_resident
        )
        .into());
    }
    let tight_frame = render_upload(
        wgpu_device,
        wgpu_queue,
        &tight_upload,
        &bridge.work_items,
        &instances,
        args.width,
        args.height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        args.warmup_frames,
    )?;
    let tight_digests = frame_digests(&tight_frame.frame);
    let tight_covered = tight_frame.frame.covered_pixel_count();
    if tight_covered >= reference_covered {
        return Err("tight-budget frame did not lose covered pixels".into());
    }
    save_png(&tight_frame.frame, &args.out.join("frame_tight_budget.png"))?;

    // --- 9. Receipt ------------------------------------------------------------------------
    let command_line = format!(
        "cargo run --release -p foreplay-render --example tessera_page_streaming -- --out <dir> --stacks {} --slices {} --width {} --height {} --clusters-per-page {} --slots {} --warmup-frames {}",
        args.stacks, args.slices, args.width, args.height, args.clusters_per_page, args.slots, args.warmup_frames
    );
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-page-streaming-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(r, "  \"board_item\": \"Wave H G3k tessera-page-streaming-v1\",");
    let _ = writeln!(r, "  \"mode\": \"ENGINE R&D, Track X convergence (not Track H parity)\",");
    let _ = writeln!(r, "  \"command\": \"{}\",", json_escape(&command_line));

    let _ = writeln!(r, "  \"adapter\": {{\"name\": \"{}\", \"backend\": \"{:?}\", \"device_type\": \"{:?}\", \"driver\": \"{}\", \"driver_info\": \"{}\", \"is_hardware_accelerated_report\": true, \"summary\": \"{}\"}},",
        json_escape(&adapter_info.name), adapter_info.backend, adapter_info.device_type,
        json_escape(&adapter_info.driver), json_escape(&adapter_info.driver_info), json_escape(&adapter_summary));

    let _ = writeln!(r, "  \"mesh\": {{\"kind\": \"deterministic procedural displaced UV-sphere (closed; same generator as G3e/G3i)\", \"stacks\": {}, \"slices\": {}, \"triangles\": {}, \"vertices\": {}, \"mesh_build_ms\": {:.3}, \"lod_count\": {}, \"lod_cluster_counts\": {}, \"lod_triangle_counts\": {}, \"total_clusters\": {}, \"mesh_radius\": {:.4}}},",
        args.stacks, args.slices, triangle_count, vertex_count, mesh_ms, mesh.lod_count,
        u32_array(&mesh.lod_cluster_counts), u32_array(&mesh.lod_triangle_counts), mesh.total_clusters(), mesh.mesh_radius);
    let _ = writeln!(r, "  \"dag\": {{\"valid\": true, \"cluster_count\": {}, \"edge_count\": {}, \"root_count\": {}, \"leaf_count\": {}, \"nodes_by_lod\": {}, \"roots_by_lod\": {}, \"leaves_by_lod\": {}, \"build_diagnostics\": {{\"groups_attempted\": {}, \"groups_simplified\": {}, \"pair_fallback_groups\": {}, \"pair_fallbacks_simplified\": {}, \"pass_through_parents\": {}, \"parent_links\": {}}}}},",
        dag_stats.cluster_count, dag_stats.edge_count, dag_stats.root_count, dag_stats.leaf_count,
        u32_array(&dag_stats.nodes_by_lod), u32_array(&dag_stats.roots_by_lod), u32_array(&dag_stats.leaves_by_lod),
        dag_diag.groups_attempted, dag_diag.groups_simplified, dag_diag.pair_fallback_groups, dag_diag.pair_fallbacks_simplified,
        dag_diag.pass_through_parents, dag_diag.parent_links);

    let _ = writeln!(r, "  \"lod0_selection\": {{\"kind\": \"complete LOD0 leaf level; no frustum/backface/LOD cut (same selection model as G3i)\", \"clusters\": {}, \"work_items\": {}, \"index_count\": {}, \"triangles\": {}, \"clusters_per_lod\": {}, \"bridge_ms\": {:.3}, \"codec_profile\": \"HighPrecision16B\", \"global_grid_snap_exponent\": -12}},",
        lod0_count, bridge.work_items.len(), bridge.index_count, bridge.index_count / 3,
        u32_array(&bridge.clusters_per_lod), bridge_ms);
    let _ = writeln!(r, "  \"codec\": {{\"pool_headers\": {}, \"vertex_words\": {}, \"index_words\": {}, \"packed_header_bytes\": {}, \"packed_vertex_bytes\": {}, \"packed_index_bytes\": {}, \"uncompressed_vertex_bytes\": {}, \"uncompressed_index_bytes\": {}, \"compression_ratio\": {:.4}}},",
        compression.cluster_count, bridge.packed_pool.vertex_words.len(), bridge.packed_pool.index_words.len(),
        compression.packed_header_bytes, compression.packed_vertex_bytes, compression.packed_index_bytes,
        compression.uncompressed_vertex_bytes, compression.uncompressed_index_bytes, compression.compression_ratio());

    let _ = writeln!(r, "  \"page_format\": {{\"magic\": \"TSPG\", \"version\": 1, \"header_bytes\": 64, \"content_hash\": \"FNV-1a 128 over first 32 header bytes + body\", \"body_order\": [\"cluster_count x QuantizedClusterHeader (page-local word offsets)\", \"vertex_word_count x u32 LE\", \"index_word_count x u32 LE\"], \"self_contained\": true}},");
    let _ = writeln!(r, "  \"page_table\": {{");
    let _ = writeln!(r, "    \"page_count\": {}, \"clusters_per_page\": {}, \"cluster_count\": {},", page_count, args.clusters_per_page, table.cluster_count());
    let _ = writeln!(r, "    \"payload_bytes_total\": {}, \"payload_bytes_max\": {}, \"uncompressed_bytes_total\": {}, \"compression_ratio\": {:.4},", payload_total, payload_max, uncompressed_total, uncompressed_total as f64 / payload_total.max(1) as f64);
    let _ = writeln!(r, "    \"pages\": [");
    for (i, entry) in table.entries().iter().enumerate() {
        let comma = if i + 1 == page_count { "" } else { "," };
        let _ = writeln!(r, "      {{\"page_id\": {}, \"cluster_ids\": {}, \"payload_bytes\": {}, \"content_hash\": \"{:032x}\", \"uncompressed_bytes\": {}}}{comma}",
            entry.page_id, u32_array(&entry.cluster_ids), entry.payload_bytes, entry.content_hash,
            entry.uncompressed_vertex_bytes + entry.uncompressed_index_bytes);
    }
    let _ = writeln!(r, "    ]");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"page_store\": {{\"path\": \"cluster_pages.bin\", \"file_bytes\": {}, \"flat_concatenation_of_pages\": true, \"uses_real_std_fs_io\": true}},",
        store_file_bytes);
    let _ = writeln!(r, "  \"residency_manager\": {{\"kind\": \"HostPageResidency: existing ResidentClusterPool slot/LRU accounting + per-page state table + parsed payload bytes per slot + rebuildable PackedClusterPool upload\", \"slot_size_bytes\": {}, \"page_table_pages\": {}, \"fixed_slot_capacity\": true}},",
        payload_max, page_count);

    let _ = writeln!(r, "  \"all_resident_reference\": {{");
    let _ = writeln!(r, "    \"kind\": \"direct HardwareCompressedVisBufRenderer over the full TesseraDagVisBufSelection pool; no page round-trip\",");
    let _ = writeln!(r, "    \"work_item_count\": {}, \"covered_pixels\": {}, \"total_pixels\": {}, \"covered_fraction\": {:.6},", reference.work_item_count, reference_covered, total_pixels, reference_covered as f64 / total_pixels as f64);
    let _ = writeln!(r, "    \"digests\": {},", digests_json(&reference_digests));
    let _ = writeln!(r, "    \"dispatch\": {},", dispatch_json(&reference.dispatch));
    let _ = writeln!(r, "    \"routing\": {},", routing_json(&reference.frame));
    let _ = writeln!(r, "    \"vram\": {},", vram_json(&reference.vram_stats));
    let _ = writeln!(r, "    \"renderer_build_ms\": {:.3}, \"png\": \"reference_all_resident.png\"", reference.build_ms);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"cold_fault_load\": {{");
    let _ = writeln!(r, "    \"receipt_a_deferred_batch\": {},", receipt_json(&cold_a));
    let _ = writeln!(r, "    \"receipt_b_completion\": {},", receipt_json(&cold_b));
    let _ = writeln!(r, "    \"pages_resident\": {}, \"upload_pool_equals_original_pool\": {}, \"upload_headers\": {}, \"upload_vertex_words\": {}, \"upload_index_words\": {},", stream.resident_page_count(), upload_equals_bridge, cold_upload.packed_pool.headers.len(), cold_upload.packed_pool.vertex_words.len(), cold_upload.packed_pool.index_words.len());
    let _ = writeln!(r, "    \"frame_digest_equal_to_reference\": {}, \"covered_pixels\": {}, \"digests\": {}, \"work_item_count\": {}", cold_digests == reference_digests, cold.frame.covered_pixel_count(), digests_json(&cold_digests), cold.work_item_count);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"eviction_visibility_test\": {{");
    let _ = writeln!(r, "    \"chosen_page\": {}, \"chosen_page_clusters\": {}, \"reference_pixels_owned_by_page\": {},", target_page, u32_array(&table.entry(target_page as u32).expect("page").cluster_ids), page_pixels[target_page]);
    let _ = writeln!(r, "    \"page_pixel_ownership_reference\": {},", u64_array(&page_pixels));
    let _ = writeln!(r, "    \"evicted\": true, \"state_after_evict\": \"Evicted\", \"resident_pages_after_evict\": {},", evict_upload.resident_pages.len());
    let _ = writeln!(r, "    \"frame\": {{\"covered_pixels\": {}, \"covered_delta_vs_reference\": {}, \"only_reference_covered\": {}, \"only_after_evict_covered\": {}, \"pixels_with_different_rgba\": {}, \"digests\": {}, \"digest_equal_to_reference\": {}, \"work_item_count\": {}}},", after_evict_covered, reference_covered as i64 - after_evict_covered as i64, only_reference, only_after_evict, rgba_diff_pixels, digests_json(&after_evict_digests), after_evict_digests == reference_digests, after_evict.work_item_count);
    let _ = writeln!(r, "    \"png\": \"frame_after_evict.png\"");
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"reload_equivalence\": {{");
    let _ = writeln!(r, "    \"fault_receipt\": {}, \"service_ms\": {:.4},", receipt_json(&reload_receipt), reload_service_ms);
    let _ = writeln!(r, "    \"state_after_reload\": \"Resident\", \"slot_after_reload\": {}, \"load_count\": {}, \"evict_count\": {},", stream.residency_table()[target_page].slot.unwrap_or(u32::MAX), stream.residency_table()[target_page].load_count, stream.residency_table()[target_page].evict_count);
    let _ = writeln!(r, "    \"rgba8_exact_reference\": {}, \"depth_bits_exact_reference\": {}, \"payloads_exact_reference\": {}, \"work_item_indices_exact_reference\": {},", reloaded.frame.rgba8 == reference.frame.rgba8, reloaded.frame.depth_bits == reference.frame.depth_bits, reloaded.frame.payloads == reference.frame.payloads, reloaded.frame.work_item_indices == reference.frame.work_item_indices);
    let _ = writeln!(r, "    \"covered_pixels\": {}, \"digests\": {}, \"digest_equal_to_reference\": {}, \"png\": \"frame_after_reload.png\"", reloaded.frame.covered_pixel_count(), digests_json(&reloaded_digests), reloaded_digests == reference_digests);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"manager_totals_after_reload\": {{\"payload_bytes_read\": {}, \"payload_bytes_evicted\": {}, \"pages_loaded\": {}, \"pages_reloaded\": {}, \"pages_evicted\": {}, \"hash_checks_passed\": {}, \"resident_page_count\": {}, \"used_vram_bytes\": {}, \"budget_vram_bytes\": {}}},",
        stream.total_payload_bytes_read(), stream.total_payload_bytes_evicted(), stream.total_pages_loaded(), stream.total_pages_reloaded(), stream.total_pages_evicted(), stream.total_hash_checks_passed(), stream.resident_page_count(), stream.pool().used_vram_bytes(), stream.pool().budget().max_vram_bytes);

    let mut tight_states = String::from("[");
    for i in 0..page_count {
        if i > 0 {
            tight_states.push_str(", ");
        }
        let row = &tight.residency_table()[i];
        let state = match row.state {
            foreplay_render::nanite_cluster_pages::PageResidencyState::Unloaded => "Unloaded",
            foreplay_render::nanite_cluster_pages::PageResidencyState::Requested => "Requested",
            foreplay_render::nanite_cluster_pages::PageResidencyState::Resident => "Resident",
            foreplay_render::nanite_cluster_pages::PageResidencyState::Evicted => "Evicted",
        };
        let _ = write!(tight_states, "{{\"page_id\": {i}, \"state\": \"{state}\", \"slot\": {}, \"load_count\": {}, \"evict_count\": {}}}", row.slot.map(|s| s as i64).unwrap_or(-1), row.load_count, row.evict_count);
    }
    tight_states.push(']');

    let _ = writeln!(r, "  \"tight_budget_lru\": {{");
    let _ = writeln!(r, "    \"max_slots\": {}, \"page_count\": {}, \"load_sequence\": \"one PageFaultRequest per page id ascending, max_pages_per_frame=1\",", tight_slots, page_count);
    let _ = writeln!(r, "    \"pages_loaded\": {}, \"pages_evicted\": {}, \"expected_evictions\": {}, \"payload_bytes_read\": {}, \"hash_checks_passed\": {}, \"used_vram_bytes\": {}, \"budget_vram_bytes\": {},", tight_loaded, tight_evicted, expected_evictions, tight_bytes_read, tight_hash_checks, tight.pool().used_vram_bytes(), tight.pool().budget().max_vram_bytes);
    let _ = writeln!(r, "    \"final_resident_pages\": {}, \"final_resident_payload_bytes\": {},", u32_array(&tight_upload.resident_pages), tight_upload.resident_payload_bytes);
    let _ = writeln!(r, "    \"residency_after\": {},", tight_states);
    let _ = writeln!(r, "    \"manager_totals\": {{\"payload_bytes_read\": {}, \"payload_bytes_evicted\": {}, \"pages_loaded\": {}, \"pages_reloaded\": {}, \"pages_evicted\": {}, \"hash_checks_passed\": {}}},", tight.total_payload_bytes_read(), tight.total_payload_bytes_evicted(), tight.total_pages_loaded(), tight.total_pages_reloaded(), tight.total_pages_evicted(), tight.total_hash_checks_passed());
    let _ = writeln!(r, "    \"frame\": {{\"covered_pixels\": {}, \"covered_delta_vs_reference\": {}, \"digests\": {}, \"work_item_count\": {}, \"png\": \"frame_tight_budget.png\"}}", tight_covered, reference_covered as i64 - tight_covered as i64, digests_json(&tight_digests), tight_frame.work_item_count);
    let _ = writeln!(r, "  }},");

    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"reference_covered_nonzero\": true,");
    let _ = writeln!(r, "    \"cold_upload_pool_equals_bridge_pool\": true,");
    let _ = writeln!(r, "    \"cold_frame_bit_identical_to_reference\": true,");
    let _ = writeln!(r, "    \"eviction_produces_visible_change\": true,");
    let _ = writeln!(r, "    \"reload_frame_bit_identical_to_reference\": true,");
    let _ = writeln!(r, "    \"tight_budget_had_lru_evictions\": true,");
    let _ = writeln!(r, "    \"tight_budget_final_resident_pages_expected\": true,");
    let _ = writeln!(r, "    \"readback_is_draw_path\": false,");
    let _ = writeln!(r, "    \"payload_hash_checks\": \"FNV-1a 128 verified on every load (see receipts hash_checks_passed)\"");
    let _ = writeln!(r, "  }},");

    let limitations = [
        "Residency and eviction decisions are driven by the host (CPU) loop; there is no GPU page-fault feedback queue consumer in this slice. PageFaultRequest is constructed by the proof, not read back from a GPU cull pass.",
        "The host manager reads page bytes synchronously from a local file and copies them into an in-memory physical-slot table. There is no async I/O worker, no cpu->gpu transfer queue, and no wgpu buffer reuse/streaming: each upload snapshot builds a fresh HardwareCompressedVisBufRenderer, which uploads the rebuilt PackedClusterPool once.",
        "There is no GPU-side allocator / defragmentation; a resident slot is a host-side parsed payload plus the existing ResidentClusterPool slot integer. Real VRAM stays the existing renderer's compressed geometry upload for the resident subset.",
        "The visible selection is the complete LOD0 leaf level (no frustum/LOD/backface cut, same selection model as the G3i proof) and the camera is static. No mixed-LOD DAG cut is exercised in this slice.",
        "Page payload compression is the existing quantized PackedClusterPool codec (HighPrecision16B + global grid snap); no extra entropy codec (zstd/lz4) is applied and no HTTP/network streaming exists.",
        "The eviction visibility check empirically removes the page owning the most reference pixels on this mesh/camera; that is a measured consequence of dropping real payload bytes, not a general guarantee that every page is visible.",
        "Only one backend/adapter (this host's Metal device) is exercised; no frame-time or steady-state allocation claim is made.",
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
        "tessera_page_streaming: pages={} payload={}B max={}B ({}x vs uncompressed); reference covered={}/{}; evicted page {} owned {} px -> covered {} ({} px rgba changed); reload exact={}; tight slots={} evicted={} covered={}",
        page_count,
        payload_total,
        payload_max,
        compression.compression_ratio(),
        reference_covered,
        total_pixels,
        target_page,
        page_pixels[target_page],
        after_evict_covered,
        rgba_diff_pixels,
        reloaded_exact,
        tight_slots,
        tight_evicted,
        tight_covered
    );
    println!("wrote {}", receipt_path.display());
    Ok(())
}
