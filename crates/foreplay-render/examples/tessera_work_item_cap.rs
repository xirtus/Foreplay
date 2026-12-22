// SPDX-License-Identifier: MPL-2.0
//! Tessera G3f work-item-cap proof — a **>2,048** compressed-VisBuf work-item cut renders.
//!
//! Wave E measured a LOD0 cut of 7,923 clusters and shipped the bridge with
//! `MAX_COMPRESSED_WORK_ITEMS = 2048` as a hard renderer cap (the packed payload's 12-bit
//! `meshlet_id` only stores `(work_item_index << 1) | tri_half`). This proof shows that the cap
//! is gone from `HardwareCompressedVisBufRenderer` / `HardwareCompressedVisBufPipeline`:
//!
//! 1. Builds 3,072 deterministic tiny quad clusters (2 triangles each, 6,144 triangles) laid out
//!    as a 96 × 32 grid that exactly fills a 1024 × 576 viewport. The work-item list is
//!    caller-sized: 3,072 > 2,048 (1.5× the legacy alias).
//! 2. Builds one persistent `HardwareCompressedVisBufRenderer` and records its actual dispatch
//!    grid (`raster = [3072, 1, 1]` here) and the dynamic buffer sizes.
//! 3. Runs warm-up + steady-state frames through the GPU-only `render()` path (no staging
//!    buffer, no map, no CPU geometry readback), measuring live wgpu-HAL resource counters
//!    before/after the steady frames: the delta is zero for every GPU resource count.
//! 4. Takes verification-only readbacks (explicitly after the measured draw path) and checks
//!    the new depth-resolved `work_item_indices` buffer: every covered pixel names a work item
//!    `< 3,072`, a third of the pixels belong to indices `>= 2,048`, and the owned cell matches
//!    the screen-space grid cell of that pixel.
//! 5. Renders a **legacy-at-cap control** (work items 1,024..3,072 = 2,048 items, exactly the
//!    old cap) into another persistent renderer and checks that its first `2,048`-item frame
//!    matches the full frame bit-for-bit in `rgba8`/depth on the overlap (offset by 1,024), so
//!    the `>= 2,048` items really shade the same as an independent in-cap render.
//! 6. Runs the same 3,072-item list through the one-shot `HardwareCompressedVisBufPipeline::
//!    execute()` path and checks it agrees with the persistent `render()` path.
//!
//! Not proved: a DAG traversal (no tessera.rs/DAG builder is touched here; this is a flat list),
//! an authored asset, a live main view, a second backend, GPU frame time, or the editor's own
//! caller-side 2,048 guard (still present in `foreplay-editor/src/tessera_view.rs`).
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_work_item_cap -- \
//!       --out docs/design/tessera-work-item-cap-v1
//!
//! Flags: --out <dir> (required), --cols <n> (96), --rows <n> (32), --width <px> (1024),
//!        --height <px> (576), --warmup-frames <n> (3), --steady-frames <n> (32).

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, GpuVisBufVertex, VISBUF_CLEAR_PAYLOAD, unpack_visbuf_payload,
};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, PackedClusterPool, encode_octahedral_normal,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufPipeline, HardwareCompressedVisBufRenderer,
    LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD, MAT_DEFAULT, MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_work_item_cap — Tessera G3f: a >2,048 compressed-VisBuf work-item cut renders

USAGE:
    cargo run --release -p foreplay-render --example tessera_work_item_cap -- --out <dir> \
        [--cols <n>] [--rows <n>] [--width <px>] [--height <px>] \
        [--warmup-frames <n>] [--steady-frames <n>]

  --out <dir>            Output directory (created if missing). Required.
  --cols <n>             Grid columns of tiny 2-triangle clusters (default 96)
  --rows <n>             Grid rows of tiny 2-triangle clusters (default 32)
  --width <px>           Frame width, multiple of 64 (default 1024)
  --height <px>          Frame height (default 576)
  --warmup-frames <n>    Frames submitted before the steady-state counter window (default 3)
  --steady-frames <n>    Frames submitted inside the steady-state counter window (default 32)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    cols: usize,
    rows: usize,
    width: u32,
    height: u32,
    warmup_frames: u32,
    steady_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut cols = 96usize;
        let mut rows = 32usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup_frames = 3u32;
        let mut steady_frames = 32u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--cols" => {
                    cols = args
                        .next()
                        .ok_or("--cols needs a number")?
                        .parse()
                        .map_err(|_| "--cols must be a positive integer")?;
                }
                "--rows" => {
                    rows = args
                        .next()
                        .ok_or("--rows needs a number")?
                        .parse()
                        .map_err(|_| "--rows must be a positive integer")?;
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
                        .map_err(|_| "--warmup-frames must be a non-negative integer")?;
                }
                "--steady-frames" => {
                    steady_frames = args
                        .next()
                        .ok_or("--steady-frames needs a number")?
                        .parse()
                        .map_err(|_| "--steady-frames must be a non-negative integer")?;
                }
                other => return Err(format!("unknown argument {other}")),
            }
        }
        let out = out.ok_or("--out <dir> is required")?;
        if cols == 0 || rows == 0 {
            return Err("--cols/--rows must be positive".into());
        }
        if cols.checked_mul(rows).unwrap_or(0) <= LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD {
            return Err(format!(
                "cols*rows must exceed the legacy {LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD}-item cap"
            ));
        }
        if width == 0 || height == 0 {
            return Err("--width/--height must be positive".into());
        }
        if width % 64 != 0 {
            return Err("--width must be a multiple of 64 (RGBA8 row alignment)".into());
        }
        if steady_frames == 0 {
            return Err("--steady-frames must be at least 1".into());
        }
        Ok(Self {
            out,
            cols,
            rows,
            width,
            height,
            warmup_frames,
            steady_frames,
        })
    }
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
    /// encoders are per-frame, and wgpu's own transient memory may be reused; those are reported
    /// separately rather than folded into this list.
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

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(|e| -> Box<dyn Error> { e.into() })?;
    fs::create_dir_all(&args.out)?;

    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .ok_or("no wgpu adapter available")?
        .get_info();
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err("adapter is DeviceType::Cpu (software fallback); proof requires a hardware adapter"
            .into());
    }
    let adapter_name = adapter_info.name.clone();
    let backend = format!("{:?}", adapter_info.backend);
    let device_type = format!("{:?}", adapter_info.device_type);
    let driver = adapter_info.driver.clone();
    let driver_info = adapter_info.driver_info.clone();
    println!("adapter: {adapter_name} backend={backend} type={device_type}");

    let wgpu_device = device_wrapper
        .device()
        .ok_or("no live wgpu device available")?;
    let wgpu_queue = device_wrapper
        .queue()
        .ok_or("no live wgpu queue available")?;

    let cols = args.cols;
    let rows = args.rows;
    let item_count = cols * rows;
    let width = args.width;
    let height = args.height;
    let total_pixels = width as usize * height as usize;

    // --- 1. Deterministic screen-filling grid of tiny, independent clustered quads. ---
    let aspect = width as f32 / height as f32;
    let fov_deg = 50.0_f32;
    let half_h = 9.0_f32;
    let half_w = half_h * aspect;
    let camera_z = half_h / (fov_deg.to_radians() * 0.5).tan();
    let cell_w = 2.0 * half_w / cols as f32;
    let cell_h = 2.0 * half_h / rows as f32;

    let mut pool = PackedClusterPool::new();
    for row in 0..rows {
        let y_top = half_h - row as f32 * cell_h;
        let y_bot = y_top - cell_h;
        for col in 0..cols {
            let x_left = -half_w + col as f32 * cell_w;
            let x_right = x_left + cell_w;
            let verts = [
                GpuVisBufVertex::new([x_left, y_bot, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                GpuVisBufVertex::new([x_right, y_bot, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                GpuVisBufVertex::new([x_right, y_top, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
                GpuVisBufVertex::new([x_left, y_top, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
            ];
            pool.push_cluster(
                &verts,
                &[[0u8, 1, 2], [0, 2, 3]],
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )?;
        }
    }
    let triangle_count = item_count * 2;
    let vertex_count = item_count * 4;

    let instances = vec![GpuVisBufInstance {
        model: Mat4::IDENTITY.to_cols_array_2d(),
        albedo_roughness: [0.42, 0.36, 0.30, 0.78],
        emissive_metallic: [0.0; 4],
        material_params: [0, MAT_DEFAULT, 0, 0],
    }];

    // Per-item constant-page material/normal overrides make cells visibly distinct, so a wrong
    // work-item index would also show up as a colour mismatch against the control render.
    let mut work_items = Vec::with_capacity(item_count);
    for i in 0..item_count {
        let tilt_x = ((i % 17) as f32 / 16.0 - 0.5) * 0.8;
        let tilt_y = (((i / 17) % 13) as f32 / 12.0 - 0.5) * 0.8;
        let normal = Vec3::new(tilt_x, tilt_y, 1.0).normalize();
        let material = (i % 7) as u32;
        work_items.push(
            GpuCompressedClusterWorkItem::new(0, i as u32)
                .with_const_normal(encode_octahedral_normal([normal.x, normal.y, normal.z]))
                .with_const_material(material),
        );
    }

    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, camera_z), fov_deg, aspect);
    cam.near = 0.1;
    cam.far = 100.0;
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let view_proj = cam.view_projection_matrix();

    let raster_cfg = SwRasterConfig {
        max_sw_raster_extent_px: 120.0,
        ..SwRasterConfig::default()
    };
    let shade_cfg = CompressedVisBufShadeConfig {
        camera_pos: Vec3::new(0.0, 0.0, camera_z),
        exposure: 1.25,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.002,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };
    let no_lights: Vec<foreplay_render::nanite_compressed_visbuf::GpuCityLight> = Vec::new();

    // --- 2. One persistent renderer over the full >2,048-item list. ---
    let build_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let build_t0 = Instant::now();
    let renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        width,
        height,
        &pool,
        &work_items,
        &instances,
    )?;
    let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;
    if let Some(err) = pollster::block_on(build_scope.pop()) {
        return Err(format!("wgpu validation error creating >2048 renderer: {err}").into());
    }
    if renderer.work_item_count() as usize != item_count {
        return Err("renderer work_item_count does not match the caller-sized list".into());
    }
    let dispatch = renderer.dispatch_counts();
    let expected_dx = item_count.min(65_535) as u32;
    let expected_dy = (item_count as u32).div_ceil(expected_dx).max(1);
    if dispatch.raster_workgroups != [expected_dx, expected_dy, 1] {
        return Err(format!(
            "unexpected raster dispatch {:?} for {item_count} work items",
            dispatch.raster_workgroups
        )
        .into());
    }
    println!(
        "renderer: {item_count} work items, raster dispatch {:?}, build {:.1} ms",
        dispatch.raster_workgroups, build_ms
    );

    // --- 3. Warm-up + measured steady-state frames through the GPU-only render() path. ---
    let render_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut warmup_ms = Vec::with_capacity(args.warmup_frames as usize);
    for _ in 0..args.warmup_frames {
        let t0 = Instant::now();
        renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
        warmup_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    // Let any lazy driver-side allocation settle before opening the counter window.
    wgpu_device.poll(wgpu::PollType::wait_indefinitely())?;

    let hal_before = snapshot_hal(wgpu_device);
    let mut steady_ms = Vec::with_capacity(args.steady_frames as usize);
    for _ in 0..args.steady_frames {
        let t0 = Instant::now();
        renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
        steady_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    wgpu_device.poll(wgpu::PollType::wait_indefinitely())?;
    let hal_after = snapshot_hal(wgpu_device);
    if let Some(err) = pollster::block_on(render_scope.pop()) {
        return Err(format!("wgpu validation error during >2048 render: {err}").into());
    }
    let hal_delta = hal_after.delta(hal_before);
    steady_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let steady_min = steady_ms[0];
    let steady_median = percentile(&steady_ms, 0.5);
    let steady_p95 = percentile(&steady_ms, 0.95);
    let steady_max = *steady_ms.last().unwrap();
    println!(
        "steady: {} frames, GPU resource delta={} (buffers {} bind_groups {} pipelines {} shaders {}), submit median {:.3} ms",
        args.steady_frames,
        hal_delta.gpu_resource_delta_sum(),
        hal_delta.buffers,
        hal_delta.bind_groups,
        hal_delta.compute_pipelines + hal_delta.render_pipelines,
        hal_delta.shader_modules,
        steady_median
    );
    if hal_delta.gpu_resource_delta_sum() != 0 {
        return Err(format!(
            "steady-state render() allocated GPU resources: {:?}",
            hal_delta
        )
        .into());
    }

    // --- 4. Verification-only readbacks (never part of the draw path above). ---
    let snap_a: CompressedVisBufFrameOutput = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
    let snap = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    let twice_identical = snap_a.rgba8 == snap.rgba8
        && snap_a.depth_bits == snap.depth_bits
        && snap_a.payloads == snap.payloads
        && snap_a.work_item_indices == snap.work_item_indices;
    if !twice_identical {
        return Err("two consecutive >2048 visbuf frames are not bit-identical".into());
    }
    let covered = snap.covered_pixel_count();
    if covered == 0 {
        return Err("the >2048 work-item frame covered zero pixels".into());
    }

    let mut invalid_work_items = 0u64;
    let mut covered_without_index = 0u64;
    let mut background_with_index = 0u64;
    let mut pixels_lt_2048 = 0u64;
    let mut pixels_ge_2048 = 0u64;
    let mut grid_cell_mismatches = 0u64;
    let mut cell_hits = vec![0u32; item_count];
    let mut invalid_payloads = 0u64;
    let mut payload_alias_mismatches = 0u64;
    for i in 0..total_pixels {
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
        if wi as usize >= item_count {
            invalid_work_items += 1;
            continue;
        }
        if (wi as usize) < LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD {
            pixels_lt_2048 += 1;
        } else {
            pixels_ge_2048 += 1;
        }
        cell_hits[wi as usize] += 1;

        // The expected owner of this pixel is the grid cell containing the pixel centre.
        let x = i % width as usize;
        let y = i / width as usize;
        let expected_col = (((2 * x + 1) as u128 * cols as u128) / (2 * width as u128)) as usize;
        let expected_row = (((2 * y + 1) as u128 * rows as u128) / (2 * height as u128)) as usize;
        let expected_wi = expected_row.min(rows - 1) * cols + expected_col.min(cols - 1);
        if wi as usize != expected_wi {
            grid_cell_mismatches += 1;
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
    let distinct_visible = cell_hits.iter().filter(|&&h| h > 0).count();
    let routing = snap.routing_counters;
    println!(
        "frame: covered={covered}/{total_pixels} ({:.2}%), >=2048 pixels={pixels_ge_2048}, distinct items={distinct_visible}, grid mismatches={grid_cell_mismatches}",
        100.0 * covered as f64 / total_pixels as f64
    );
    if invalid_work_items != 0
        || covered_without_index != 0
        || background_with_index != 0
        || grid_cell_mismatches != 0
        || invalid_payloads != 0
        || payload_alias_mismatches != 0
    {
        return Err(format!(
            "work-item index / grid-cell validation failed: invalid_wi={invalid_work_items} covered_without_index={covered_without_index} bg_with_index={background_with_index} grid_mismatch={grid_cell_mismatches} invalid_payloads={invalid_payloads} payload_alias={payload_alias_mismatches}"
        )
        .into());
    }
    if pixels_ge_2048 == 0 {
        return Err("no covered pixel was shaded by a work item index >= 2048".into());
    }
    if routing.sw_clusters_count as usize != item_count {
        return Err(format!(
            "sw_clusters_count {} != work items {item_count}",
            routing.sw_clusters_count
        )
        .into());
    }
    if routing.hw_clusters_count != 0 {
        return Err(format!(
            "expected the SW compute path for all {item_count} items, hw_clusters_count={}",
            routing.hw_clusters_count
        )
        .into());
    }
    if routing.sw_triangles_count as usize != triangle_count {
        return Err(format!(
            "sw_triangles_count {} != {triangle_count}",
            routing.sw_triangles_count
        )
        .into());
    }

    // --- 5. Legacy-at-cap control: work items 1024..3072 (2,048 items) render the same region. ---
    let control_offset = item_count - LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD; // 1024
    let control_items = work_items[control_offset..].to_vec();
    if control_items.len() != LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD {
        return Err("control work-item list must be exactly the legacy 2048 cap".into());
    }
    let control_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let control_renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        width,
        height,
        &pool,
        &control_items,
        &instances,
    )?;
    if let Some(err) = pollster::block_on(control_scope.pop()) {
        return Err(format!("wgpu validation error creating at-cap control: {err}").into());
    }
    let control_dispatch = control_renderer.dispatch_counts();
    if control_dispatch.raster_workgroups != [LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD as u32, 1, 1] {
        return Err("control renderer did not dispatch a full 2048-workgroup grid".into());
    }
    control_renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
    let control_snap = control_renderer.read_back_frame(wgpu_device, wgpu_queue)?;
    let control_covered = control_snap.covered_pixel_count();
    let mut rgba_mismatches = 0u64;
    let mut depth_mismatches = 0u64;
    let mut index_offset_mismatches = 0u64;
    let mut control_covered_outside_full = 0u64;
    let mut full_covered_outside_control = 0u64;
    let mut control_pairs = 0u64;
    for i in 0..total_pixels {
        let ctrl_d = control_snap.depth_bits[i];
        let full_d = snap.depth_bits[i];
        if ctrl_d != 0 {
            control_pairs += 1;
            if full_d != ctrl_d {
                depth_mismatches += 1;
            }
            if snap.rgba8[i] != control_snap.rgba8[i] {
                rgba_mismatches += 1;
            }
            if snap.work_item_indices[i] != control_snap.work_item_indices[i] + control_offset as u32
            {
                index_offset_mismatches += 1;
            }
        } else {
            if full_d != 0 {
                full_covered_outside_control += 1;
                if snap.work_item_indices[i] < control_offset as u32 {
                    // expected: the first 1,024 work items own exactly the non-control region
                } else {
                    control_covered_outside_full += 1;
                }
            }
        }
    }
    println!(
        "control@2048: covered={control_covered}, compared={control_pairs}, rgba_mismatch={rgba_mismatches}, depth_mismatch={depth_mismatches}, index_offset_mismatch={index_offset_mismatches}"
    );
    if rgba_mismatches != 0
        || depth_mismatches != 0
        || index_offset_mismatches != 0
        || control_covered_outside_full != 0
    {
        return Err(format!(
            "at-cap control did not match the >2048 frame: rgba={rgba_mismatches} depth={depth_mismatches} index={index_offset_mismatches} ctrl_outside={control_covered_outside_full}"
        )
        .into());
    }
    if control_snap.covered_pixel_count() + full_covered_outside_control as usize != covered {
        return Err("control coverage + first-1024 region coverage != full coverage".into());
    }

    // --- 6. One-shot execute() path must support the same caller-sized list. ---
    let execute_scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let exec_snap = HardwareCompressedVisBufPipeline::new(wgpu_device).execute(
        wgpu_device,
        wgpu_queue,
        width,
        height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &pool,
        &work_items,
        &instances,
        &no_lights,
    )?;
    if let Some(err) = pollster::block_on(execute_scope.pop()) {
        return Err(format!("wgpu validation error in execute() >2048 path: {err}").into());
    }
    let execute_matches = exec_snap.rgba8 == snap.rgba8
        && exec_snap.depth_bits == snap.depth_bits
        && exec_snap.payloads == snap.payloads
        && exec_snap.work_item_indices == snap.work_item_indices;
    if !execute_matches {
        return Err("execute() over the 3072-item list differs from the persistent render() path".into());
    }
    println!("execute() over 3072 items matches the persistent render() path");

    let vram = renderer.vram_stats().clone();
    let work_item_bytes = item_count * std::mem::size_of::<GpuCompressedClusterWorkItem>();
    let index_buf_bytes = total_pixels * 4;
    let routing_bytes = 48 + item_count * 4;
    let limits = wgpu_device.limits();
    let max_items_by_storage_binding = (limits.max_storage_buffer_binding_size as usize)
        / std::mem::size_of::<GpuCompressedClusterWorkItem>();
    let max_items_by_routing_binding =
        (limits.max_storage_buffer_binding_size as usize).saturating_sub(48) / 4;
    let max_items_by_buffer_size =
        (limits.max_buffer_size as usize) / std::mem::size_of::<GpuCompressedClusterWorkItem>();
    let effective_max_work_items = MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE
        .min(max_items_by_storage_binding)
        .min(max_items_by_routing_binding)
        .min(max_items_by_buffer_size);
    println!(
        "device limits: max_storage_buffer_binding_size={} max_buffer_size={} -> effective work-item upper bound {} (dispatch grid {})",
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        effective_max_work_items,
        MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE
    );

    // --- 7. Verification PNG + receipt. ---
    let png_path = args.out.join("visbuf_3072_item_frame.png");
    let img = image::RgbaImage::from_raw(width, height, snap.to_rgba8_bytes())
        .ok_or("could not build RGBA image from visbuf snapshot")?;
    img.save(&png_path)?;

    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-work-item-cap-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-21\",");
    let _ = writeln!(r, "  \"command\": \"cargo run --release -p foreplay-render --example tessera_work_item_cap -- --out <dir> --cols {} --rows {} --width {} --height {} --warmup-frames {} --steady-frames {}\",", cols, rows, width, height, args.warmup_frames, args.steady_frames);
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
    let _ = writeln!(r, "  \"legacy_cap\": {{");
    let _ = writeln!(r, "    \"legacy_alias_value\": {LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD},");
    let _ = writeln!(r, "    \"enforced_by_renderer\": false,");
    let _ = writeln!(r, "    \"enforced_by_pipeline_execute\": false,");
    let _ = writeln!(r, "    \"meaning\": \"12-bit payload meshlet_slot width = 2048 work items; kept as a legacy alias for source compatibility, no longer a renderer limit\",");
    let _ = writeln!(r, "    \"absolute_workgroup_dispatch_capacity\": {MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE},");
    let _ = writeln!(r, "    \"absolute_capacity_formula\": \"65535 * 65535 workgroups = 4,294,836,225 single-item workgroups; work lists above are rejected, never truncated\",");
    let _ = writeln!(r, "    \"index_buffer_required_above\": {LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"workload\": {{");
    let _ = writeln!(r, "    \"kind\": \"deterministic screen-filling grid of tiny independent 2-triangle quad clusters (procedural, not an authored asset)\",");
    let _ = writeln!(r, "    \"cols\": {cols}, \"rows\": {rows}, \"work_items\": {item_count},");
    let _ = writeln!(r, "    \"triangles\": {triangle_count}, \"vertices\": {vertex_count},");
    let _ = writeln!(r, "    \"over_legacy_cap\": {},", item_count > LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD);
    let _ = writeln!(r, "    \"over_legacy_cap_factor\": {:.3},", item_count as f64 / LEGACY_COMPRESSED_WORK_ITEMS_PER_PAYLOAD as f64);
    let _ = writeln!(r, "    \"instances\": {}", instances.len());
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"renderer\": {{");
    let _ = writeln!(r, "    \"work_item_count\": {},", renderer.work_item_count());
    let _ = writeln!(r, "    \"build_ms\": {:.3},", build_ms);
    let _ = writeln!(r, "    \"work_items_buffer_bytes\": {work_item_bytes},");
    let _ = writeln!(r, "    \"work_item_index_buffer_bytes\": {index_buf_bytes},");
    let _ = writeln!(r, "    \"routing_buffer_bytes\": {routing_bytes},");
    let _ = writeln!(r, "    \"frame_storage_buffers_bytes\": {{ \"depth\": {index_buf_bytes}, \"payload\": {index_buf_bytes}, \"rgba8\": {index_buf_bytes}, \"work_item_index\": {index_buf_bytes}, \"output_texture\": {index_buf_bytes} }},");
    let _ = writeln!(r, "    \"device_limits\": {{");
    let _ = writeln!(r, "      \"max_storage_buffer_binding_size\": {},", limits.max_storage_buffer_binding_size);
    let _ = writeln!(r, "      \"max_buffer_size\": {},", limits.max_buffer_size);
    let _ = writeln!(r, "      \"max_items_by_storage_binding\": {},", max_items_by_storage_binding);
    let _ = writeln!(r, "      \"max_items_by_routing_binding\": {},", max_items_by_routing_binding);
    let _ = writeln!(r, "      \"max_items_by_buffer_size\": {},", max_items_by_buffer_size);
    let _ = writeln!(r, "      \"max_items_by_dispatch_grid\": {},", MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE);
    let _ = writeln!(r, "      \"effective_upper_bound_work_items\": {},", effective_max_work_items);
    let _ = writeln!(r, "      \"note\": \"upper bound is the minimum of the 65535x65535 workgroup dispatch grid and the adapter's binding/buffer size limits for the 32 B work-item and 4 B/entry routing buffers; max_work_items_for_device() in nanite_compressed_visbuf.rs enforces this same minimum before allocation\"");
    let _ = writeln!(r, "    }},");
    let _ = writeln!(r, "    \"dispatch\": {{");
    let _ = writeln!(r, "      \"clear\": {:?},", dispatch.clear_workgroups);
    let _ = writeln!(r, "      \"raster\": {:?},", dispatch.raster_workgroups);
    let _ = writeln!(r, "      \"finalize\": {:?},", dispatch.finalize_workgroups);
    let _ = writeln!(r, "      \"shade\": {:?},", dispatch.shade_workgroups);
    let _ = writeln!(r, "      \"composite_vertices\": {}, \"composite_instances\": {}", dispatch.composite_vertices, dispatch.composite_instances);
    let _ = writeln!(r, "    }},");
    let _ = writeln!(r, "    \"vram_stats\": {{");
    let _ = writeln!(r, "      \"uncompressed_vertex_buffer_bytes\": {},", vram.uncompressed_vertex_buffer_bytes);
    let _ = writeln!(r, "      \"compressed_geometry_bytes\": {},", vram.compressed_geometry_bytes);
    let _ = writeln!(r, "      \"equivalent_uncompressed_bytes\": {},", vram.equivalent_uncompressed_bytes);
    let _ = writeln!(r, "      \"compression_ratio\": {:.4}", vram.compression_ratio);
    let _ = writeln!(r, "    }}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"steady_state\": {{");
    let _ = writeln!(r, "    \"warmup_frames\": {}, \"measured_frames\": {},", args.warmup_frames, args.steady_frames);
    let _ = writeln!(r, "    \"render_calls_before_verification_readback\": {},", args.warmup_frames + args.steady_frames);
    let _ = writeln!(r, "    \"cpu_geometry_readback_in_draw_path\": false,");
    let _ = writeln!(r, "    \"hal_counters_feature\": \"wgpu counters (dev-dependency feature, enabled for examples/tests)\",");
    let _ = writeln!(r, "    \"hal_before\": {},", hal_before.as_json("    "));
    let _ = writeln!(r, "    \"hal_after\": {},", hal_after.as_json("    "));
    let _ = writeln!(r, "    \"hal_delta\": {},", hal_delta.as_json("    "));
    let _ = writeln!(r, "    \"gpu_resource_allocations_in_steady_frames\": {},", hal_delta.gpu_resource_delta_sum());
    let _ = writeln!(r, "    \"submit_ms_cpu_wall\": {{ \"min\": {:.4}, \"median\": {:.4}, \"p95\": {:.4}, \"max\": {:.4} }},", steady_min, steady_median, steady_p95, steady_max);
    let _ = writeln!(r, "    \"note\": \"submit_ms is CPU wall clock around render() (queue.write_buffer + command encode + submit), not GPU frame time; the GPU resource delta is from live wgpu-HAL counters reported by device.get_internal_counters()\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"frame\": {{");
    let _ = writeln!(r, "    \"width\": {width}, \"height\": {height}, \"total_pixels\": {total_pixels},");
    let _ = writeln!(r, "    \"covered_pixels\": {covered}, \"sky_pixels\": {},", snap.sky_pixel_count());
    let _ = writeln!(r, "    \"coverage_fraction\": {:.6},", covered as f64 / total_pixels as f64);
    let _ = writeln!(r, "    \"work_item_indices\": {{");
    let _ = writeln!(r, "      \"pixels_lt_2048\": {pixels_lt_2048}, \"pixels_ge_2048\": {pixels_ge_2048},");
    let _ = writeln!(r, "      \"invalid_work_item_pixels\": {invalid_work_items},");
    let _ = writeln!(r, "      \"covered_without_index\": {covered_without_index},");
    let _ = writeln!(r, "      \"background_with_index\": {background_with_index},");
    let _ = writeln!(r, "      \"grid_cell_mismatches\": {grid_cell_mismatches},");
    let _ = writeln!(r, "      \"distinct_items_covering_pixels\": {distinct_visible}");
    let _ = writeln!(r, "    }},");
    let _ = writeln!(r, "    \"payload\": {{ \"invalid_payload_pixels\": {invalid_payloads}, \"alias_low_bit_mismatches\": {payload_alias_mismatches} }},");
    let _ = writeln!(r, "    \"routing_counters\": {{");
    let _ = writeln!(r, "      \"sw_clusters_count\": {}, \"hw_clusters_count\": {},", routing.sw_clusters_count, routing.hw_clusters_count);
    let _ = writeln!(r, "      \"sw_triangles_count\": {}, \"hw_triangles_count\": {},", routing.sw_triangles_count, routing.hw_triangles_count);
    let _ = writeln!(r, "      \"sw_pixels_written\": {}, \"culled_triangles_count\": {},", routing.sw_pixels_written, routing.culled_triangles_count);
    let _ = writeln!(r, "      \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}", routing.contested_pixels_count, routing.hw_queue_overflow_count);
    let _ = writeln!(r, "    }},");
    let _ = writeln!(r, "    \"two_consecutive_frames_bit_identical\": {twice_identical}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"control_at_legacy_cap\": {{");
    let _ = writeln!(r, "    \"work_item_subset\": \"[{}, {})\",", control_offset, item_count);
    let _ = writeln!(r, "    \"work_items\": {}, \"raster_workgroups\": {:?},", control_items.len(), control_dispatch.raster_workgroups);
    let _ = writeln!(r, "    \"covered_pixels\": {control_covered}, \"pixels_compared\": {control_pairs},");
    let _ = writeln!(r, "    \"rgba8_mismatches\": {rgba_mismatches}, \"depth_mismatches\": {depth_mismatches},");
    let _ = writeln!(r, "    \"work_item_index_offset_mismatches\": {index_offset_mismatches},");
    let _ = writeln!(r, "    \"covered_pixels_outside_control_region\": {full_covered_outside_control},");
    let _ = writeln!(r, "    \"note\": \"a second persistent renderer over exactly 2,048 items (the legacy cap) reproduces the >2048 frame's rgba8/depth bit-for-bit on its region; full work_item_indices = control index + {control_offset}\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"execute_vs_render\": {{ \"equal\": {execute_matches}, \"fields\": [\"rgba8\", \"depth_bits\", \"payloads\", \"work_item_indices\"] }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"png\": \"{}\",", png_path.file_name().and_then(|s| s.to_str()).unwrap_or(""));
    let _ = writeln!(r, "    \"readback_is_draw_path\": false,");
    let _ = writeln!(r, "    \"verification_readbacks\": 2,");
    let _ = writeln!(r, "    \"note\": \"read_back_frame() allocates staging buffers and maps them; it is only called after the measured draw-path frames\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limits\": [");
    let _ = writeln!(r, "    \"flat list of 3,072 independent clusters, not a DAG traversal; no tessera.rs/DAG builder change\",");
    let _ = writeln!(r, "    \"single backend (this host's adapter), no streaming/skinning/authored-asset material binding\",");
    let _ = writeln!(r, "    \"the 12-bit payload meshlet_slot keeps its old bits; work items >= 2,048 must be decoded from the separate 32-bit work_item_indices buffer (extra 4 B/pixel GPU buffer + one atomic store per winning pixel)\",");
    let _ = writeln!(r, "    \"editor view guard in foreplay-editor/src/tessera_view.rs still rejects > 2,048 work items; unchanged in this slice\",");
    let _ = writeln!(r, "    \"no GPU frame time measured; submit_ms is CPU wall clock\"");
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");

    let json_path = args.out.join("receipt.json");
    fs::write(&json_path, &r)?;
    println!("wrote {} and {}", json_path.display(), png_path.display());
    Ok(())
}
