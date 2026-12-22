// SPDX-License-Identifier: MPL-2.0
//! Tessera G3m — repeatable perf comparison: the 7,923-work-item compressed VisBuf LOD0 slice
//! against the legacy `UnifiedSceneRenderer` full-LOD0 control, same camera, same 1024×576.
//!
//! What is measured (per path, default protocol):
//!
//! * warm-up: `--warmup-frames` frames of each path (alternating order) before anything is
//!   recorded;
//! * CPU encode+submit wall: per frame, `Instant` around the public submit entry point only
//!   (`HardwareCompressedVisBufRenderer::render` / `UnifiedSceneRenderer::render_frame_zero_copy`).
//!   The GPU is drained (`device.poll(wait_indefinitely)`) **outside** the timer before every
//!   frame, so the queue is empty when the timer starts and `queue.submit` does not block on
//!   back-pressure. The wait after the frame is timed separately as "sync frame wall";
//! * sync frame wall: submit start → GPU completion (`device.poll(wait)`), including the CPU
//!   submit window and driver synchronisation. This is a wall-clock upper bound on the GPU
//!   work, not a GPU timestamp;
//! * pipelined throughput: a whole round of frames is submitted without an intermediate wait,
//!   then one `device.poll(wait)`; wall/frame is the steady-state throughput (CPU or GPU bound,
//!   whichever is slower);
//! * GPU timestamps (best effort, optional): a shared persistent timestamp query set with a
//!   disjoint 2-slot range per sample. On backends without `TIMESTAMP_QUERY_INSIDE_ENCODERS`
//!   (Apple Metal) each boundary is a **non-empty** marker compute pass
//!   (`beginning_of_pass_write_index` for begin, `end_of_pass_write_index` for end) around the
//!   frame's own submission. The query set is resolved twice only after the frame completed;
//!   both resolves must be bit-identical, every pair must be nonzero and ordered, the span
//!   must not exceed the synchronized wall of the same sample, and the samples must not all
//!   be identical. If any check fails the timestamps are reported `not_measured` (raw ticks
//!   retained) — an invalid timestamp is never turned into a timing number;
//! * coverage parity check (after all timing, excluded from every number): one verification
//!   readback of each path, mask IoU.
//!
//! What is NOT measured: readback overhead inside the timed window (there is none — the legacy
//! control uses `render_frame_zero_copy(..., None)` with `ZeroCopyGpuOnly`, and the visbuf
//! `render()` path has no staging/map; only the post-timing parity check reads back).
//! Legacy per-frame work includes repacking the CPU mesh and `queue.write_slice` of the
//! 505,421 vertices + 1,006,560 triangles, because that is what `UnifiedSceneRenderer` does per
//! frame with this API; visbuf geometry is uploaded once at renderer build time. This is a
//! submit-path comparison, not a full app-frame or presentation comparison.
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-tessera-perf-target \
//!     cargo run --release -p foreplay-render --example tessera_perf_comparison -- \
//!       --out docs/design/tessera-perf-comparison-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_scratch::map_and_wait_read_buffers;
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap,
};
use foreplay_render::nanite_cluster_gpu::{ClusterBuildConfig, ClusterDagBuilder};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufShadeConfig, GpuCityLight, HardwareCompressedVisBufRenderer, MAT_DEFAULT,
    max_work_items_for_device,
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
const GRID_SNAP_EXPONENT: i32 = -12;
const MARKER_WGSL: &str = "@compute @workgroup_size(1)\nfn main() {}\n";

const USAGE: &str = "\
tessera_perf_comparison — G3m repeatable VisBuf-vs-legacy benchmark (1024×576 default)

USAGE:
    cargo run --release -p foreplay-render --example tessera_perf_comparison -- --out <dir> \\
        [--width <px>] [--height <px>] [--warmup-frames <n>] [--rounds <n>] \\
        [--frames-per-round <n>] [--pipelined-frames <n>] [--gpu-samples <n>] \\
        [--gpu-runs <n>] [--no-gpu-timestamps] [--skip-parity]

  --out <dir>             Output directory for receipt.json (created if missing). Required.
  --width <px>            Frame width, multiple of 64 (default 1024)
  --height <px>           Frame height (default 576)
  --warmup-frames <n>     Warm-up frames per path, alternating order (default 4)
  --rounds <n>            Measurement rounds (default 5)
  --frames-per-round <n>  Synchronously-waited measured frames per path per round (default 8)
  --pipelined-frames <n>  Frames per path per pipelined-throughput round (default 8)
  --gpu-samples <n>       Samples per GPU timestamp probe run (default 8)
  --gpu-runs <n>          Independent GPU timestamp probe runs per path (default 2)
  --no-gpu-timestamps     Skip the timestamp probe entirely (recorded as not_measured)
  --skip-parity           Skip the post-timing coverage parity readback
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    warmup_frames: usize,
    rounds: usize,
    frames_per_round: usize,
    pipelined_frames: usize,
    gpu_samples: usize,
    gpu_runs: usize,
    gpu_timestamps: bool,
    parity: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut args = Self {
            out: PathBuf::new(),
            width: 1024,
            height: 576,
            warmup_frames: 4,
            rounds: 5,
            frames_per_round: 8,
            pipelined_frames: 8,
            gpu_samples: 8,
            gpu_runs: 2,
            gpu_timestamps: true,
            parity: true,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a path")?)),
                "--width" => args.width = parse_usize(&mut it, "--width")? as u32,
                "--height" => args.height = parse_usize(&mut it, "--height")? as u32,
                "--warmup-frames" => {
                    args.warmup_frames = parse_usize(&mut it, "--warmup-frames")?
                }
                "--rounds" => args.rounds = parse_usize(&mut it, "--rounds")?,
                "--frames-per-round" => {
                    args.frames_per_round = parse_usize(&mut it, "--frames-per-round")?
                }
                "--pipelined-frames" => {
                    args.pipelined_frames = parse_usize(&mut it, "--pipelined-frames")?
                }
                "--gpu-samples" => args.gpu_samples = parse_usize(&mut it, "--gpu-samples")?,
                "--gpu-runs" => args.gpu_runs = parse_usize(&mut it, "--gpu-runs")?,
                "--no-gpu-timestamps" => args.gpu_timestamps = false,
                "--skip-parity" => args.parity = false,
                other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
            }
        }
        args.out = out.ok_or_else(|| format!("--out is required\n\n{USAGE}"))?;
        if args.width % 64 != 0 {
            return Err("--width must be a multiple of 64 (aligned GPU texture copy)".into());
        }
        for (name, value) in [
            ("--warmup-frames", args.warmup_frames),
            ("--rounds", args.rounds),
            ("--frames-per-round", args.frames_per_round),
            ("--pipelined-frames", args.pipelined_frames),
            ("--gpu-samples", args.gpu_samples),
            ("--gpu-runs", args.gpu_runs),
        ] {
            if value == 0 {
                return Err(format!("{name} must be > 0"));
            }
        }
        Ok(args)
    }
}

fn parse_usize(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<usize, String> {
    it.next()
        .ok_or_else(|| format!("{flag} needs a number"))?
        .parse()
        .map_err(|_| format!("{flag} must be a positive integer"))
}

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

fn check_quads(width: usize, height: usize, covered: &[bool]) -> (u64, u64) {
    let mut holes = 0u64;
    let mut covered_count = 0u64;
    for &c in covered {
        if c {
            covered_count += 1;
        }
    }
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
    (covered_count, holes)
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

fn f64_array(v: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x:.6}");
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

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone, Debug, Default)]
struct Stats {
    n: usize,
    min: f64,
    median: f64,
    p95: f64,
    max: f64,
    mean: f64,
}

fn stats(v: &[f64]) -> Stats {
    if v.is_empty() {
        return Stats::default();
    }
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    Stats {
        n: sorted.len(),
        min: sorted[0],
        median: percentile(&sorted, 0.5),
        p95: percentile(&sorted, 0.95),
        max: *sorted.last().unwrap_or(&0.0),
        mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
    }
}

fn stats_json(s: &Stats) -> String {
    if s.n == 0 {
        return "null".to_string();
    }
    format!(
        "{{\"n\": {}, \"min\": {:.6}, \"median\": {:.6}, \"p95\": {:.6}, \"max\": {:.6}, \"mean\": {:.6}}}",
        s.n, s.min, s.median, s.p95, s.max, s.mean
    )
}

#[derive(Default)]
struct PathTimings {
    cpu_submit_ms: Vec<f64>,
    sync_frame_ms: Vec<f64>,
    pipelined_wall_per_frame_ms: Vec<f64>,
}

fn wait_idle(device: &wgpu::Device) -> Result<(), String> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("device.poll(wait_indefinitely) failed: {e:?}"))?;
    Ok(())
}

/// Per-sample result of one GPU timestamp probe run.
struct TimestampRun {
    status: &'static str,
    reason: String,
    method: &'static str,
    timestamp_query: bool,
    inside_encoders: bool,
    inside_passes: bool,
    timestamp_period_ns: f64,
    samples_planned: usize,
    samples_valid: usize,
    resolves_identical: bool,
    begin_ticks: Vec<u64>,
    end_ticks: Vec<u64>,
    samples_ms: Vec<f64>,
    sync_wall_ms: Vec<f64>,
    invalid: Vec<String>,
    stats: Option<Stats>,
}

struct TimestampProbe {
    queries: wgpu::QuerySet,
    marker_pipeline: Option<wgpu::ComputePipeline>,
    encoder_timestamps: bool,
    pass_internal: bool,
}

impl TimestampProbe {
    fn new(device: &wgpu::Device, count: u32) -> Result<Self, String> {
        let features = device.features();
        let encoder_timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let pass_internal = !encoder_timestamps
            && features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        // Without encoder-level timestamps, Metal requires pass-boundary timestamp writes.
        // A marker pass with zero work is dropped by Metal and reads back 0, so the marker
        // always dispatches one no-op invocation.
        let marker_pipeline = if encoder_timestamps {
            None
        } else {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tessera_perf_timestamp_marker_shader"),
                source: wgpu::ShaderSource::Wgsl(MARKER_WGSL.into()),
            });
            Some(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("tessera_perf_timestamp_marker_pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            )
        };
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("tessera_perf_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        Ok(Self {
            queries,
            marker_pipeline,
            encoder_timestamps,
            pass_internal,
        })
    }

    fn submit_marker(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        query: u32,
        is_end: bool,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_perf_timestamp_marker_encoder"),
        });
        if self.encoder_timestamps {
            encoder.write_timestamp(&self.queries, query);
            queue.submit(Some(encoder.finish()));
            return;
        }
        let timestamp_writes = if self.pass_internal {
            None
        } else {
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: (!is_end).then_some(query),
                end_of_pass_write_index: is_end.then_some(query),
            })
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tessera_perf_timestamp_marker_pass"),
                timestamp_writes,
            });
            if let Some(pipeline) = &self.marker_pipeline {
                pass.set_pipeline(pipeline);
            }
            if self.pass_internal {
                pass.write_timestamp(&self.queries, query);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
    }

    fn resolve_read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        count: u32,
    ) -> Result<Vec<u64>, String> {
        let size = u64::from(count) * std::mem::size_of::<u64>() as u64;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_perf_timestamp_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_perf_timestamp_staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_perf_timestamp_resolve_encoder"),
        });
        encoder.resolve_query_set(&self.queries, 0..count, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(device, &[&staging]).map_err(|e| e.to_string())?;
        let mut ticks = Vec::with_capacity(count as usize);
        {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            for chunk in view.chunks_exact(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(chunk);
                ticks.push(u64::from_le_bytes(b));
            }
        }
        staging.unmap();
        Ok(ticks)
    }
}

/// Measure one path with the GPU timestamp probe. `submit_frame` is the exact public submit
/// entry point used by the CPU timing rounds.
fn gpu_timestamp_probe<F>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: usize,
    mut submit_frame: F,
) -> TimestampRun
where
    F: FnMut() -> Result<(), String>,
{
    let features = device.features();
    let timestamp_query = features.contains(wgpu::Features::TIMESTAMP_QUERY);
    let inside_encoders = features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let inside_passes = features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    let timestamp_period_ns = f64::from(queue.get_timestamp_period());
    let method = if !timestamp_query {
        "none"
    } else if inside_encoders {
        "encoder_write_timestamp"
    } else if inside_passes {
        "pass_internal_write_timestamp"
    } else {
        "pass_boundary_marker_dispatch"
    };
    let mut run = TimestampRun {
        status: "not_measured",
        reason: String::new(),
        method,
        timestamp_query,
        inside_encoders,
        inside_passes,
        timestamp_period_ns,
        samples_planned: samples,
        samples_valid: 0,
        resolves_identical: false,
        begin_ticks: Vec::new(),
        end_ticks: Vec::new(),
        samples_ms: Vec::new(),
        sync_wall_ms: Vec::new(),
        invalid: Vec::new(),
        stats: None,
    };
    if !timestamp_query {
        run.reason = "TIMESTAMP_QUERY feature is not enabled on this device".into();
        return run;
    }
    let count = (samples * 2) as u32;
    let probe = match TimestampProbe::new(device, count) {
        Ok(p) => p,
        Err(e) => {
            run.reason = e;
            return run;
        }
    };
    let mut sync_wall_ms = Vec::with_capacity(samples);
    for i in 0..samples {
        let t0 = Instant::now();
        probe.submit_marker(device, queue, (i * 2) as u32, false);
        if let Err(e) = submit_frame() {
            run.reason = format!("frame submit failed at sample {i}: {e}");
            return run;
        }
        probe.submit_marker(device, queue, (i * 2 + 1) as u32, true);
        if let Err(e) = wait_idle(device) {
            run.reason = format!("completion wait failed at sample {i}: {e}");
            return run;
        }
        sync_wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    // Resolve only after every submitted sample has completed, then resolve the same shared
    // query set a second time and require a bit-identical result (staleness detection).
    let first = match probe.resolve_read(device, queue, count) {
        Ok(t) => t,
        Err(e) => {
            run.reason = format!("first resolve failed: {e}");
            return run;
        }
    };
    let second = match probe.resolve_read(device, queue, count) {
        Ok(t) => t,
        Err(e) => {
            run.reason = format!("second resolve failed: {e}");
            return run;
        }
    };
    run.sync_wall_ms = sync_wall_ms.clone();
    run.begin_ticks = first.iter().step_by(2).copied().collect();
    run.end_ticks = first.iter().skip(1).step_by(2).copied().collect();
    let resolves_identical = first == second;
    run.resolves_identical = resolves_identical;
    let mut all_ok = resolves_identical;
    let mut samples_ms = Vec::with_capacity(samples);
    let mut valid = 0usize;
    for i in 0..samples {
        let begin = first[i * 2];
        let end = first[i * 2 + 1];
        let mut reasons: Vec<&'static str> = Vec::new();
        if !resolves_identical {
            reasons.push("late_resolve_mismatch");
        }
        if begin == 0 {
            reasons.push("begin_zero");
        }
        if end < begin {
            reasons.push("end_before_begin");
        }
        if end == begin {
            reasons.push("zero_duration");
        }
        let ms = if end >= begin {
            (end - begin) as f64 * timestamp_period_ns / 1e6
        } else {
            0.0
        };
        if end >= begin && ms > sync_wall_ms[i] {
            reasons.push("span_exceeds_synchronized_wall");
        }
        if reasons.is_empty() {
            valid += 1;
            samples_ms.push(ms);
        } else {
            all_ok = false;
            run.invalid.push(format!(
                "sample {i}: {} (begin={begin} end={end} span_ms={ms:.6} sync_wall_ms={:.6})",
                reasons.join("+"),
                sync_wall_ms[i]
            ));
        }
    }
    run.samples_valid = valid;
    let distinct = {
        let mut v = samples_ms.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        v.dedup_by(|a, b| a.total_cmp(b) == std::cmp::Ordering::Equal);
        v.len()
    };
    if samples >= 2 && distinct < 2 {
        all_ok = false;
        run.invalid
            .push("all timestamp samples identical (possible stale samples)".into());
    }
    if all_ok && valid == samples {
        run.status = "measured";
        run.samples_ms = samples_ms;
        run.stats = Some(stats(&run.samples_ms));
    } else if run.reason.is_empty() {
        run.reason = format!(
            "{} of {} samples failed validation; timestamps are NOT used as timing numbers",
            samples - valid,
            samples
        );
    }
    run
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

fn loadavg() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unavailable".into())
}

#[allow(clippy::too_many_arguments)]
fn measure_visbuf_round(
    t: &mut PathTimings,
    frames: usize,
    renderer: &HardwareCompressedVisBufRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view_proj: Mat4,
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    lights: &[GpuCityLight],
) -> Result<(), String> {
    for _ in 0..frames {
        wait_idle(device)?;
        let t0 = Instant::now();
        renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, lights);
        let cpu = t0.elapsed().as_secs_f64() * 1000.0;
        wait_idle(device)?;
        let sync = t0.elapsed().as_secs_f64() * 1000.0;
        t.cpu_submit_ms.push(cpu);
        t.sync_frame_ms.push(sync);
    }
    Ok(())
}

fn measure_legacy_round(
    t: &mut PathTimings,
    frames: usize,
    unified: &mut UnifiedSceneRenderer,
    device: &WgpuRenderDevice,
    input: &UnifiedRenderFrameInput,
    wgpu_device: &wgpu::Device,
) -> Result<(), String> {
    for _ in 0..frames {
        wait_idle(wgpu_device)?;
        let t0 = Instant::now();
        let out = unified
            .render_frame_zero_copy(Some(device), input, None)
            .map_err(|e| format!("legacy zero-copy frame failed: {e}"))?;
        let cpu = t0.elapsed().as_secs_f64() * 1000.0;
        if !out.rgba8.is_empty() || !out.depth_ndc.is_empty() {
            return Err("legacy zero-copy frame unexpectedly performed a CPU readback".into());
        }
        wait_idle(wgpu_device)?;
        let sync = t0.elapsed().as_secs_f64() * 1000.0;
        t.cpu_submit_ms.push(cpu);
        t.sync_frame_ms.push(sync);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pipelined_visbuf_round(
    t: &mut PathTimings,
    frames: usize,
    renderer: &HardwareCompressedVisBufRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view_proj: Mat4,
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    lights: &[GpuCityLight],
) -> Result<(), String> {
    wait_idle(device)?;
    let t0 = Instant::now();
    for _ in 0..frames {
        renderer.render(device, queue, view_proj, raster_cfg, shade_cfg, lights);
    }
    wait_idle(device)?;
    let per_frame = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    t.pipelined_wall_per_frame_ms.push(per_frame);
    Ok(())
}

fn pipelined_legacy_round(
    t: &mut PathTimings,
    frames: usize,
    unified: &mut UnifiedSceneRenderer,
    device: &WgpuRenderDevice,
    input: &UnifiedRenderFrameInput,
    wgpu_device: &wgpu::Device,
) -> Result<(), String> {
    wait_idle(wgpu_device)?;
    let t0 = Instant::now();
    for _ in 0..frames {
        let _out = unified
            .render_frame_zero_copy(Some(device), input, None)
            .map_err(|e| format!("legacy zero-copy frame failed: {e}"))?;
    }
    wait_idle(wgpu_device)?;
    let per_frame = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    t.pipelined_wall_per_frame_ms.push(per_frame);
    Ok(())
}

fn write_timestamp_run(r: &mut String, run: &TimestampRun, indent: &str) {
    let _ = writeln!(r, "{indent}{{");
    let _ = writeln!(r, "{indent}  \"status\": \"{}\",", json_escape(run.status));
    let _ = writeln!(r, "{indent}  \"reason\": \"{}\",", json_escape(&run.reason));
    let _ = writeln!(r, "{indent}  \"method\": \"{}\",", run.method);
    let _ = writeln!(
        r,
        "{indent}  \"features\": {{\"timestamp_query\": {}, \"timestamp_query_inside_encoders\": {}, \"timestamp_query_inside_passes\": {}}},",
        run.timestamp_query, run.inside_encoders, run.inside_passes
    );
    let _ = writeln!(
        r,
        "{indent}  \"timestamp_period_ns\": {:.6},",
        run.timestamp_period_ns
    );
    let _ = writeln!(
        r,
        "{indent}  \"samples_planned\": {}, \"samples_valid\": {},",
        run.samples_planned, run.samples_valid
    );
    let _ = writeln!(
        r,
        "{indent}  \"resolves_identical\": {},",
        run.resolves_identical
    );
    let _ = writeln!(
        r,
        "{indent}  \"begin_ticks\": {},",
        u64_array(&run.begin_ticks)
    );
    let _ = writeln!(r, "{indent}  \"end_ticks\": {},", u64_array(&run.end_ticks));
    let _ = writeln!(
        r,
        "{indent}  \"samples_ms\": {},",
        f64_array(&run.samples_ms)
    );
    let _ = writeln!(
        r,
        "{indent}  \"sync_wall_ms\": {},",
        f64_array(&run.sync_wall_ms)
    );
    let _ = writeln!(
        r,
        "{indent}  \"stats\": {},",
        run.stats.as_ref().map_or("null".to_string(), stats_json)
    );
    let _ = writeln!(r, "{indent}  \"invalid\": [");
    for (i, line) in run.invalid.iter().enumerate() {
        let comma = if i + 1 < run.invalid.len() { "," } else { "" };
        let _ = writeln!(r, "{indent}    \"{}\"{}", json_escape(line), comma);
    }
    let _ = writeln!(r, "{indent}  ]");
    let _ = writeln!(r, "{indent}}}");
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera_perf_comparison: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;
    let load_start = loadavg();
    println!("host loadavg at start: {load_start}");
    let wall_start = Instant::now();

    // --- Scene: exact G3i full-LOD0 slice (same generator, same DAG, same bridge, same camera). ---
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
    let (mesh, _diag) = ClusterDagBuilder::try_build_with_diagnostics(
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
    let lod0_clusters = mesh.lod_cluster_counts[0] as usize;
    let lod0_triangles = mesh.lod_triangle_counts[0] as usize;
    if lod0_clusters != TARGET_LOD0_CLUSTERS || lod0_triangles != TARGET_LOD0_TRIANGLES {
        return Err(format!(
            "LOD0 is {lod0_clusters} clusters / {lod0_triangles} triangles, expected {TARGET_LOD0_CLUSTERS} / {TARGET_LOD0_TRIANGLES}"
        )
        .into());
    }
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
    if bridge.work_items.len() != TARGET_LOD0_CLUSTERS
        || bridge.index_count != TARGET_LOD0_INDEX_COUNT
        || bridge.lod_levels.iter().any(|&l| l != 0)
    {
        return Err("bridge output is not the expected 7,923-work-item / 1,006,560-triangle LOD0 cut".into());
    }
    println!(
        "scene: {triangle_count} tris / {vertex_count} verts -> DAG {} clusters (leaves {}) -> {} work items / {} tris, builder {:.1} ms, bridge {:.1} ms",
        mesh.total_clusters(),
        dag_stats.leaf_count,
        bridge.work_items.len(),
        bridge.index_count / 3,
        builder_ms,
        bridge_ms
    );

    let device_wrapper = WgpuRenderDevice::new_or_fallback();
    let adapter_info = device_wrapper
        .adapter()
        .map(|a| a.get_info())
        .ok_or("no wgpu adapter available")?;
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err(
            "adapter is DeviceType::Cpu (software fallback); benchmark requires a hardware adapter"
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
    let no_lights: Vec<GpuCityLight> = Vec::new();

    let max_work_items = max_work_items_for_device(wgpu_device);
    if bridge.work_items.len() > max_work_items {
        return Err(format!(
            "{} work items exceed this adapter's capacity {max_work_items}",
            bridge.work_items.len()
        )
        .into());
    }
    let t_renderer = Instant::now();
    let renderer = HardwareCompressedVisBufRenderer::new(
        wgpu_device,
        args.width,
        args.height,
        &bridge.packed_pool,
        &bridge.work_items,
        &instances,
    )?;
    let renderer_build_ms = t_renderer.elapsed().as_secs_f64() * 1000.0;
    let dispatch = renderer.dispatch_counts();
    if dispatch.raster_workgroups != [TARGET_LOD0_CLUSTERS as u32, 1, 1] {
        return Err(format!(
            "raster dispatch {:?} != expected [{}, 1, 1]",
            dispatch.raster_workgroups, TARGET_LOD0_CLUSTERS
        )
        .into());
    }
    let vram = renderer.vram_stats().clone();
    println!(
        "visbuf renderer: {} work items, raster {:?}, build {:.1} ms, compressed {} B",
        renderer.work_item_count(),
        dispatch.raster_workgroups,
        renderer_build_ms,
        vram.compressed_geometry_bytes
    );

    // --- Legacy full-LOD0 control: exact same mesh / camera / resolution as G3i §2.5. ---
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
    let t_legacy = Instant::now();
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
    let legacy_build_ms = t_legacy.elapsed().as_secs_f64() * 1000.0;
    println!(
        "legacy control: 1 draw item, {} verts, {} tris, build {:.1} ms",
        vertex_count, triangle_count, legacy_build_ms
    );

    // --- Warm-up: both paths, alternating order, never recorded. ---
    for w in 0..args.warmup_frames {
        if w % 2 == 0 {
            renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
            let out = unified
                .render_frame_zero_copy(Some(&device_wrapper), &input, None)
                .map_err(|e| format!("legacy warm-up frame failed: {e}"))?;
            if !out.rgba8.is_empty() || !out.depth_ndc.is_empty() {
                return Err("legacy zero-copy warm-up unexpectedly performed a CPU readback".into());
            }
        } else {
            let out = unified
                .render_frame_zero_copy(Some(&device_wrapper), &input, None)
                .map_err(|e| format!("legacy warm-up frame failed: {e}"))?;
            if !out.rgba8.is_empty() || !out.depth_ndc.is_empty() {
                return Err("legacy zero-copy warm-up unexpectedly performed a CPU readback".into());
            }
            renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
        }
    }
    wait_idle(wgpu_device)?;

    // --- Timed rounds: CPU submit wall and sync frame wall, alternating per round. ---
    let mut vis = PathTimings::default();
    let mut leg = PathTimings::default();
    let mut round_order: Vec<String> = Vec::with_capacity(args.rounds);
    for round in 0..args.rounds {
        let vis_first = round % 2 == 0;
        if vis_first {
            measure_visbuf_round(
                &mut vis,
                args.frames_per_round,
                &renderer,
                wgpu_device,
                wgpu_queue,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &no_lights,
            )?;
            measure_legacy_round(
                &mut leg,
                args.frames_per_round,
                &mut unified,
                &device_wrapper,
                &input,
                wgpu_device,
            )?;
        } else {
            measure_legacy_round(
                &mut leg,
                args.frames_per_round,
                &mut unified,
                &device_wrapper,
                &input,
                wgpu_device,
            )?;
            measure_visbuf_round(
                &mut vis,
                args.frames_per_round,
                &renderer,
                wgpu_device,
                wgpu_queue,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &no_lights,
            )?;
        }
        round_order.push(if vis_first {
            "visbuf_then_legacy".into()
        } else {
            "legacy_then_visbuf".into()
        });
    }
    wait_idle(wgpu_device)?;

    // --- Pipelined throughput rounds (no intermediate wait): steady-state wall/frame. ---
    let mut pipe_order: Vec<String> = Vec::with_capacity(args.rounds);
    for round in 0..args.rounds {
        let vis_first = round % 2 == 0;
        if vis_first {
            pipelined_visbuf_round(
                &mut vis,
                args.pipelined_frames,
                &renderer,
                wgpu_device,
                wgpu_queue,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &no_lights,
            )?;
            pipelined_legacy_round(
                &mut leg,
                args.pipelined_frames,
                &mut unified,
                &device_wrapper,
                &input,
                wgpu_device,
            )?;
        } else {
            pipelined_legacy_round(
                &mut leg,
                args.pipelined_frames,
                &mut unified,
                &device_wrapper,
                &input,
                wgpu_device,
            )?;
            pipelined_visbuf_round(
                &mut vis,
                args.pipelined_frames,
                &renderer,
                wgpu_device,
                wgpu_queue,
                view_proj,
                &raster_cfg,
                &shade_cfg,
                &no_lights,
            )?;
        }
        pipe_order.push(if vis_first {
            "visbuf_then_legacy".into()
        } else {
            "legacy_then_visbuf".into()
        });
    }
    wait_idle(wgpu_device)?;

    // --- GPU timestamp probes (separate phase, after all wall timing). ---
    let mut vis_ts_runs: Vec<TimestampRun> = Vec::new();
    let mut leg_ts_runs: Vec<TimestampRun> = Vec::new();
    let mut gpu_ts_skipped = false;
    if args.gpu_timestamps {
        for _ in 0..args.gpu_runs {
            vis_ts_runs.push(gpu_timestamp_probe(
                wgpu_device,
                wgpu_queue,
                args.gpu_samples,
                || {
                    renderer.render(
                        wgpu_device,
                        wgpu_queue,
                        view_proj,
                        &raster_cfg,
                        &shade_cfg,
                        &no_lights,
                    );
                    Ok(())
                },
            ));
        }
        for _ in 0..args.gpu_runs {
            leg_ts_runs.push(gpu_timestamp_probe(
                wgpu_device,
                wgpu_queue,
                args.gpu_samples,
                || {
                    let _out = unified
                        .render_frame_zero_copy(Some(&device_wrapper), &input, None)
                        .map_err(|e| format!("legacy frame failed: {e}"))?;
                    Ok(())
                },
            ));
        }
    } else {
        gpu_ts_skipped = true;
    }
    wait_idle(wgpu_device)?;

    // --- Post-timing coverage parity (verification-only readback, excluded from timings). ---
    let mut parity: Option<(u64, u64, u64, u64, u64, f64)> = None;
    if args.parity {
        renderer.render(wgpu_device, wgpu_queue, view_proj, &raster_cfg, &shade_cfg, &no_lights);
        let snap = renderer.read_back_frame(wgpu_device, wgpu_queue)?;
        let vis_cov: Vec<bool> = snap
            .work_item_indices
            .iter()
            .map(|&w| w != u32::MAX)
            .collect();
        let legacy_out = unified
            .capture_frame_with_blocking_readback(Some(&device_wrapper), &input)
            .map_err(|e| format!("legacy blocking parity capture failed: {e}"))?;
        if !legacy_out.used_hardware_gpu {
            return Err("legacy parity capture did not report hardware GPU use".into());
        }
        let legacy_cov: Vec<bool> = legacy_out
            .depth_ndc
            .iter()
            .map(|d| d.is_finite() && *d < 0.99999)
            .collect();
        let (vis_cov_count, vis_holes) =
            check_quads(args.width as usize, args.height as usize, &vis_cov);
        let (leg_cov_count, leg_holes) =
            check_quads(args.width as usize, args.height as usize, &legacy_cov);
        let mut both = 0u64;
        let mut only_vis = 0u64;
        let mut only_legacy = 0u64;
        for i in 0..vis_cov.len() {
            match (vis_cov[i], legacy_cov[i]) {
                (true, true) => both += 1,
                (true, false) => only_vis += 1,
                (false, true) => only_legacy += 1,
                (false, false) => {}
            }
        }
        let union = both + only_vis + only_legacy;
        let iou = both as f64 / union.max(1) as f64;
        parity = Some((
            vis_cov_count,
            leg_cov_count,
            vis_holes,
            leg_holes,
            both,
            iou,
        ));
        println!(
            "parity: visbuf covered {vis_cov_count} (holes {vis_holes}), legacy covered {leg_cov_count} (holes {leg_holes}), both {both}, IoU {iou:.6}"
        );
    }

    // --- Summary. ---
    let vis_cpu = stats(&vis.cpu_submit_ms);
    let leg_cpu = stats(&leg.cpu_submit_ms);
    let vis_sync = stats(&vis.sync_frame_ms);
    let leg_sync = stats(&leg.sync_frame_ms);
    let vis_pipe = stats(&vis.pipelined_wall_per_frame_ms);
    let leg_pipe = stats(&leg.pipelined_wall_per_frame_ms);

    let all_ts_valid = |runs: &[TimestampRun]| -> &'static str {
        if runs.is_empty() {
            "not_measured"
        } else if runs.iter().all(|r| r.status == "measured") {
            "measured"
        } else {
            "not_measured"
        }
    };
    let vis_ts_status = all_ts_valid(&vis_ts_runs);
    let leg_ts_status = all_ts_valid(&leg_ts_runs);
    let gpu_ts_status = if vis_ts_status == "measured" && leg_ts_status == "measured" {
        "measured"
    } else if vis_ts_status == "not_measured" && leg_ts_status == "not_measured" {
        "not_measured"
    } else {
        "partial"
    };

    println!(
        "visbuf CPU submit: median {:.3} ms, p95 {:.3} ms (n={}); sync frame: median {:.3} ms, p95 {:.3} ms; pipelined: median {:.3} ms/frame",
        vis_cpu.median, vis_cpu.p95, vis_cpu.n, vis_sync.median, vis_sync.p95, vis_pipe.median
    );
    println!(
        "legacy CPU submit: median {:.3} ms, p95 {:.3} ms (n={}); sync frame: median {:.3} ms, p95 {:.3} ms; pipelined: median {:.3} ms/frame",
        leg_cpu.median, leg_cpu.p95, leg_cpu.n, leg_sync.median, leg_sync.p95, leg_pipe.median
    );
    println!("gpu timestamps: visbuf={vis_ts_status} legacy={leg_ts_status} aggregate={gpu_ts_status}");

    let load_end = loadavg();
    let total_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    println!("host loadavg at end: {load_end}; total benchmark wall {:.1} ms", total_ms);

    // --- Receipt. ---
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-perf-comparison-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(r, "  \"board_item\": \"Wave H G3m tessera-perf-comparison-v1\",");
    let _ = writeln!(
        r,
        "  \"result_summary\": \"visbuf 7,923-work-item LOD0 slice vs legacy UnifiedSceneRenderer full-LOD0 control, same camera at {}x{}; readback excluded from timing; GPU timestamps: {}\",",
        args.width, args.height, gpu_ts_status
    );
    let _ = writeln!(
        r,
        "  \"command\": \"CARGO_TARGET_DIR=/tmp/foreplay-tessera-perf-target cargo run --release -p foreplay-render --example tessera_perf_comparison -- --out <dir> --width {} --height {} --warmup-frames {} --rounds {} --frames-per-round {} --pipelined-frames {} --gpu-samples {} --gpu-runs {}\",",
        args.width, args.height, args.warmup_frames, args.rounds, args.frames_per_round, args.pipelined_frames, args.gpu_samples, args.gpu_runs
    );
    let _ = writeln!(r, "  \"host\": {{");
    let _ = writeln!(r, "    \"loadavg_at_start\": \"{}\",", json_escape(&load_start));
    let _ = writeln!(r, "    \"loadavg_at_end\": \"{}\",", json_escape(&load_end));
    let _ = writeln!(r, "    \"total_benchmark_wall_ms\": {:.3}", total_ms);
    let _ = writeln!(r, "  }},");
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
    let _ = writeln!(r, "  \"resolution\": {{ \"width\": {}, \"height\": {} }},", args.width, args.height);
    let _ = writeln!(
        r,
        "  \"camera\": {{ \"fov_deg\": {:.3}, \"aspect\": {:.6}, \"eye\": [{:.6}, {:.6}, {:.6}], \"target\": [0.0, 0.0, 0.0], \"near\": {:.6}, \"far\": {:.6} }},",
        fov_deg, aspect, eye.x, eye.y, eye.z, cam.near, cam.far
    );
    let _ = writeln!(r, "  \"scene\": {{");
    let _ = writeln!(r, "    \"kind\": \"deterministic procedural displaced UV-sphere (stacks 700, slices 720, radius 5.0; identical generator to G3i)\",");
    let _ = writeln!(
        r,
        "    \"triangles\": {}, \"vertices\": {},",
        triangle_count, vertex_count
    );
    let _ = writeln!(
        r,
        "    \"dag_total_clusters\": {}, \"dag_leaf_count\": {}, \"lod0_clusters\": {}, \"lod0_triangles\": {},",
        mesh.total_clusters(), dag_stats.leaf_count, lod0_clusters, lod0_triangles
    );
    let _ = writeln!(
        r,
        "    \"build_ms\": {{ \"dag\": {:.3}, \"bridge\": {:.3}, \"visbuf_renderer\": {:.3}, \"legacy_renderer_input\": {:.3} }}",
        builder_ms, bridge_ms, renderer_build_ms, legacy_build_ms
    );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"visbuf\": {{");
    let _ = writeln!(r, "    \"kind\": \"HardwareCompressedVisBufRenderer over the complete LOD0 leaf level (no culling/LOD selection; all 7,923 work items LOD0)\",");
    let _ = writeln!(
        r,
        "    \"work_items\": {}, \"triangles\": {}, \"index_count\": {},",
        bridge.work_items.len(), bridge.index_count / 3, bridge.index_count
    );
    let _ = writeln!(
        r,
        "    \"raster_workgroups\": [{}, {}, {}],",
        dispatch.raster_workgroups[0], dispatch.raster_workgroups[1], dispatch.raster_workgroups[2]
    );
    let _ = writeln!(
        r,
        "    \"dispatch\": {{\"clear\": [{}, {}, {}], \"raster\": [{}, {}, {}], \"finalize\": [{}, {}, {}], \"shade\": [{}, {}, {}], \"composite_vertices\": {}, \"composite_instances\": {}}},",
        dispatch.clear_workgroups[0], dispatch.clear_workgroups[1], dispatch.clear_workgroups[2],
        dispatch.raster_workgroups[0], dispatch.raster_workgroups[1], dispatch.raster_workgroups[2],
        dispatch.finalize_workgroups[0], dispatch.finalize_workgroups[1], dispatch.finalize_workgroups[2],
        dispatch.shade_workgroups[0], dispatch.shade_workgroups[1], dispatch.shade_workgroups[2],
        dispatch.composite_vertices, dispatch.composite_instances
    );
    let _ = writeln!(
        r,
        "    \"vram_stats\": {{\"uncompressed_vertex_buffer_bytes\": {}, \"compressed_geometry_bytes\": {}, \"equivalent_uncompressed_bytes\": {}, \"compression_ratio\": {:.4} }},",
        vram.uncompressed_vertex_buffer_bytes,
        vram.compressed_geometry_bytes,
        vram.equivalent_uncompressed_bytes,
        vram.compression_ratio
    );
    let _ = writeln!(
        r,
        "    \"encoding\": \"HighPrecision16B (16-16-16) + GlobalGridSnap 2^-12 m (G3h shared-grid mode), post-bug\","
    );
    let _ = writeln!(r, "    \"max_work_items_for_device\": {}", max_work_items);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"legacy_control\": {{");
    let _ = writeln!(r, "    \"kind\": \"UnifiedSceneRenderer full-LOD0 mesh, one draw item, same camera/config as G3i §2.5 (hardware GPU)\",");
    let _ = writeln!(
        r,
        "    \"triangles\": {}, \"vertices\": {}, \"draw_items\": 1, \"cast_shadows\": false,",
        triangle_count, vertex_count
    );
    let _ = writeln!(r, "    \"call\": \"render_frame_zero_copy(Some(&device), &input, None) — ZeroCopyGpuOnly; no CPU readback in the timed path\",");
    let _ = writeln!(r, "    \"config\": \"default unified config with GI minimal_ambient / box-room PMREM, shadow layer resolution 512, SSGI/SSR/SSS/volumetric fog/decals/TAA disabled, clear black; one directional light 3.2; albedo [0.52,0.46,0.36,1.0], roughness 0.82, metallic 0.0\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"timing_protocol\": {{");
    let _ = writeln!(r, "    \"warmup_frames_per_path\": {},", args.warmup_frames);
    let _ = writeln!(r, "    \"rounds\": {}, \"frames_per_round\": {},", args.rounds, args.frames_per_round);
    let _ = writeln!(r, "    \"pipelined_frames_per_round\": {},", args.pipelined_frames);
    let _ = writeln!(r, "    \"cpu_submit_ms\": \"Instant around the public submit entry point only; device is drained with poll(wait) BEFORE the timer, so the queue is empty and submit does not block on back-pressure; uniform writes + command encoding + queue.submit included\",");
    let _ = writeln!(r, "    \"sync_frame_ms\": \"submit start to device.poll(wait) return (CPU submit + GPU execution + driver sync; wall-clock upper bound, not a GPU timestamp)\",");
    let _ = writeln!(r, "    \"pipelined_wall_per_frame_ms\": \"a whole round is submitted without intermediate waits then one poll(wait); wall/frame = steady-state throughput (CPU or GPU bound, whichever is slower)\",");
    let _ = writeln!(r, "    \"statistic\": \"nearest-rank on sorted samples: median = round((n-1)*0.5), p95 = round((n-1)*0.95)\",");
    let _ = writeln!(r, "    \"round_order\": [{}],", round_order.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(", "));
    let _ = writeln!(r, "    \"pipelined_round_order\": [{}],", pipe_order.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(", "));
    let _ = writeln!(r, "    \"readback\": \"excluded from all timed windows; visbuf render() has no staging/map, legacy control uses render_frame_zero_copy(None) and its zero-copy output buffers are asserted empty; verification readback (read_back_frame / capture_frame_with_blocking_readback) runs only after all timing\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"results\": {{");
    let _ = writeln!(r, "    \"visbuf\": {{");
    let _ = writeln!(r, "      \"cpu_submit_ms\": {},", stats_json(&vis_cpu));
    let _ = writeln!(r, "      \"sync_frame_ms\": {},", stats_json(&vis_sync));
    let _ = writeln!(r, "      \"pipelined_wall_per_frame_ms\": {},", stats_json(&vis_pipe));
    let _ = writeln!(r, "      \"cpu_submit_samples_ms\": {},", f64_array(&vis.cpu_submit_ms));
    let _ = writeln!(r, "      \"sync_frame_samples_ms\": {},", f64_array(&vis.sync_frame_ms));
    let _ = writeln!(r, "      \"pipelined_rounds_wall_per_frame_ms\": {}", f64_array(&vis.pipelined_wall_per_frame_ms));
    let _ = writeln!(r, "    }},");
    let _ = writeln!(r, "    \"legacy\": {{");
    let _ = writeln!(r, "      \"cpu_submit_ms\": {},", stats_json(&leg_cpu));
    let _ = writeln!(r, "      \"sync_frame_ms\": {},", stats_json(&leg_sync));
    let _ = writeln!(r, "      \"pipelined_wall_per_frame_ms\": {},", stats_json(&leg_pipe));
    let _ = writeln!(r, "      \"cpu_submit_samples_ms\": {},", f64_array(&leg.cpu_submit_ms));
    let _ = writeln!(r, "      \"sync_frame_samples_ms\": {},", f64_array(&leg.sync_frame_ms));
    let _ = writeln!(r, "      \"pipelined_rounds_wall_per_frame_ms\": {}", f64_array(&leg.pipelined_wall_per_frame_ms));
    let _ = writeln!(r, "    }}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"ratios\": {{");
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let _ = writeln!(r, "    \"legacy_over_visbuf_cpu_submit_median\": {:.4},", ratio(leg_cpu.median, vis_cpu.median));
    let _ = writeln!(r, "    \"legacy_over_visbuf_sync_frame_median\": {:.4},", ratio(leg_sync.median, vis_sync.median));
    let _ = writeln!(r, "    \"legacy_over_visbuf_pipelined_wall_median\": {:.4},", ratio(leg_pipe.median, vis_pipe.median));
    let _ = writeln!(r, "    \"note\": \"ratios are descriptive of this host/run; no statistical significance claim\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"gpu_timestamps\": {{");
    let _ = writeln!(r, "    \"status\": \"{}\",", gpu_ts_status);
    let _ = writeln!(r, "    \"skipped\": {},", gpu_ts_skipped);
    let _ = writeln!(r, "    \"samples_per_run\": {}, \"runs_per_path\": {},", args.gpu_samples, args.gpu_runs);
    let _ = writeln!(r, "    \"method\": \"persistent shared timestamp query set, disjoint 2-slot range per sample; around the frame's own submission: begin marker then frame submit then end marker; on Metal each marker is a non-empty compute pass using beginning_of_pass_write_index / end_of_pass_write_index; query set resolved twice only AFTER queue completion and both resolves must be bit-identical; pairs validated nonzero, end>=begin, nonzero duration, span<=synchronized wall, and not all identical; any failure => not_measured, never an invalid number\",");
    let _ = writeln!(r, "    \"caveats\": [\"Apple Metal pass-boundary timestamps on macOS 27 / Apple M5 have been observed stale/inverted in this repo (continuum-gpu-timing-v1); this probe validates but cannot prove absence of hardware-level staleness\", \"timestamp span includes two no-op marker dispatches and any queue gap between the three submissions of a sample\", \"samples are taken per frame sequentially with a poll(wait) after each sample; not an in-flight pipeline measurement\"],");
    let _ = writeln!(r, "    \"visbuf\": {{ \"status\": \"{}\", \"runs\": [", vis_ts_status);
    for (i, run) in vis_ts_runs.iter().enumerate() {
        write_timestamp_run(&mut r, run, "      ");
        if i + 1 < vis_ts_runs.len() { let _ = writeln!(r, "      ,"); } else { let _ = writeln!(r, ""); }
    }
    let _ = writeln!(r, "    ] }},");
    let _ = writeln!(r, "    \"legacy\": {{ \"status\": \"{}\", \"runs\": [", leg_ts_status);
    for (i, run) in leg_ts_runs.iter().enumerate() {
        write_timestamp_run(&mut r, run, "      ");
        if i + 1 < leg_ts_runs.len() { let _ = writeln!(r, "      ,"); } else { let _ = writeln!(r, ""); }
    }
    let _ = writeln!(r, "    ] }}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"coverage_parity\": ");
    match parity {
        Some((vis_cov_count, leg_cov_count, vis_holes, leg_holes, both, iou)) => {
            let _ = writeln!(r, "  {{ \"performed\": true, \"after_timing_excluded_from_all_timings\": true,");
            let _ = writeln!(r, "    \"visbuf_covered\": {vis_cov_count}, \"legacy_covered\": {leg_cov_count},");
            let _ = writeln!(r, "    \"visbuf_interior_holes\": {vis_holes}, \"legacy_interior_holes\": {leg_holes},");
            let _ = writeln!(r, "    \"both_covered\": {both}, \"mask_iou\": {iou:.6} }},");
        }
        None => {
            let _ = writeln!(r, "  {{ \"performed\": false }},");
        }
    }
    let _ = writeln!(r, "  \"interpretation\": [");
    let _ = writeln!(r, "    \"visbuf CPU submit covers uniform queue.write_buffer updates + one command encoder (clear/raster/finalize/shade compute passes + copy into the output texture) + submit; no readback, no geometry upload\",");
    let _ = writeln!(r, "    \"legacy CPU submit covers the unified renderer's per-frame CPU mesh packing and queue.write_slice of the full 505,421-vertex / 1,006,560-triangle mesh, plus all unified passes; it is what the legacy API does per frame with this input\",");
    let _ = writeln!(r, "    \"visbuf geometry is uploaded/encoded once at renderer build time; compressed geometry is uploaded once at renderer build (not part of per-frame cost)\",");
    let _ = writeln!(r, "    \"legacy control has no cast shadows, GI minimal ambient, SSGI/SSR/SSS/fog/decals/TAA disabled — i.e. it is the G3i control, not a full-quality production frame\",");
    let _ = writeln!(r, "    \"this is not a full app-frame, presentation, editor-ui or readback-inclusive comparison\"");
    let _ = writeln!(r, "  ],");
    let _ = writeln!(r, "  \"caveats\": [");
    let _ = writeln!(r, "    \"single backend / single host (Apple M5 Metal), single run; host load average is recorded and was not controlled — shared CI-style host contention biases especially the p95 tail\",");
    let _ = writeln!(r, "    \"warm-up frames are limited and GPU clocks/power state are not pinned\",");
    let _ = writeln!(r, "    \"samples are wall-clock (Instant) and include OS scheduling noise; p95 is nearest-rank from the sample count\",");
    let _ = writeln!(r, "    \"GPU timestamp numbers, if status=measured, are still validated only by the checks listed above (no independent hardware profiler)\",");
    let _ = writeln!(r, "    \"visbuf result covers the full LOD0 leaf cut only (no culling, no GPU hierarchy traversal); legacy renders the same triangles but through its standard unified pipeline\"");
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");

    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, &r)?;
    println!("wrote {}", receipt_path.display());
    Ok(())
}
