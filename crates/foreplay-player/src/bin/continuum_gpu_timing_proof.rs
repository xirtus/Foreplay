// SPDX-License-Identifier: MPL-2.0
//! Wave H G4g — unified render-encoder GPU timing proof on Metal (v2 workaround).
//!
//! Builds on Wave G G4f: the deterministic empty-marker-pass zero-sample bug is fixed (the
//! marker pass dispatches one no-op invocation and the end marker uses
//! `end_of_pass_write_index`). The 100k / 192px path was still NOT_MEASURED because Metal
//! pass-boundary timestamp samples went stale/inverted even after late re-resolves
//! (Mozilla bug 2088073).
//!
//! v2 implements the upstream-reported working pattern: a **persistent shared timestamp
//! query set** per renderer, a **disjoint range per profiled frame**, and resolving only
//! **after `Queue::on_submitted_work_done`** reports the frame's submissions complete.
//! Each frame's range is resolved twice independently and must match bit-for-bit; the
//! per-frame chain must be nondecreasing and cross-frame timestamps strictly increase.
//!
//! This binary measures the **unified render encoders** for the 100k indirect particle path
//! and the particle-off control across independent rounds:
//!
//!   1. `profile_frame_blocking_capture` (`BlockingCapture`, includes `surface_overlay`, the
//!      encoder that issues the two `draw_indirect` particle/ribbon draws) — `--frames` frame
//!      calls per round, first call is warmup;
//!   2. `profile_frame` (`ZeroCopyGpuOnly`, no pixel readback) — the other profile API;
//!   3. per-encoder p50/p95/max, encoder sum, device timeline span, query accounting
//!      (pooled shared query set / per-frame range / marker dispatches), per-round stability,
//!      the alive-count series and its correlation with `surface_overlay`.
//!
//! Trust gates: bit-identical double resolve, monotonic per frame, cross-frame timestamp
//! advance, strong alive-vs-overlay correlation, >=3 rounds with bounded p50/p95 spread.
//! A failed gate makes the receipt `status: fail` (the proof exits non-zero).
//!
//! Scope is GPU timestamps for the unified *command encoders*. The particle compute step
//! (`step_resident_timed`) is a separate submission and is not included here; uploads,
//! blocking readback gaps and presentation are not included either.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_gpu_timing_proof -- \
//!       --out docs/design/continuum-gpu-timing-v2

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Vec3};
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, RibbonTrailMesh,
};
use foreplay_render::unified_pipeline::UnifiedGpuProfileFrame;
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, PerspectiveCamera3D, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedRenderFrameOutput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.gpu-timing-receipt/v2";
const MANIFEST_SCHEMA: &str = "continuum.gpu-timing-manifest/v2";
const DT_SECONDS: f32 = 1.0 / 60.0;
const WARMUP_FRAMES: usize = 1;
const MAX_PROFILE_ATTEMPTS: u32 = 12;
/// Slots one frame owns in the shared query set (2 per encoder, max 5 encoders).
const EXPECTED_FRAME_SLOTS: u32 = 10;
/// Slots in the renderer's persistent shared query set (128 frame ranges x 10 slots).
const EXPECTED_QUERY_SET_CAPACITY: u32 = 1280;
/// Trust gate: pooled alive-count vs surface_overlay Pearson correlation.
const CORRELATION_GATE_R: f64 = 0.8;
const EXPECTED_OFF: [&str; 3] = [
    "geometry_shadows",
    "deferred_lighting",
    "hdr_resolve_and_tonemap",
];
const EXPECTED_ON: [&str; 4] = [
    "geometry_shadows",
    "deferred_lighting",
    "surface_overlay",
    "hdr_resolve_and_tonemap",
];
const ALL_COMMANDS: [&str; 4] = EXPECTED_ON;
const USAGE: &str = "\
continuum_gpu_timing_proof — unified render-encoder GPU timestamps on Metal

USAGE:
    continuum_gpu_timing_proof [--out <dir>] [--particles <n>] [--frames <n>]
                               [--size <n>] [--seed <u64>] [--rounds <n>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json + manifest.json
                     (default: docs/design/continuum-gpu-timing-v2)
  --particles <n>    Particle storage capacity (default 100000, must be >= 1000)
  --frames <n>       Blocking-capture profile calls per round, warmup included
                     (default 120, must be >= 30)
  --size <n>         Square unified frame size in pixels (default 192, must be >= 32)
  --seed <u64>       Deterministic SplitMix64 seed for the particle state (default 20261221)
  --rounds <n>       Independent measurement rounds (default 3, 1..=10)
  --repo-root <dir>  Repository root for the source-hash manifest (default: .)
";

// ------------------------------------------------------------------------------------------
// Deterministic 100k particle state — same seed recipe as the Wave E G4c spike.
// ------------------------------------------------------------------------------------------

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn build_scale_seed(n: usize, seed: u64) -> AdvancedParticleSimInput {
    let mut state = seed;
    let mut particles = Vec::with_capacity(n);
    for i in 0..n {
        if i % 10 == 0 {
            particles.push(AdvancedGpuParticle::dead());
            continue;
        }
        let x = lerp(-1.45, 1.45, unit(&mut state));
        let y = lerp(-0.15, 1.35, unit(&mut state));
        let z = lerp(-0.45, 0.55, unit(&mut state));
        let vx = (unit(&mut state) - 0.5) * 0.5;
        let vy = 0.08 + (unit(&mut state) - 0.5) * 0.35;
        let vz = (unit(&mut state) - 0.5) * 0.3;
        let lifetime = lerp(0.05, 1.95, unit(&mut state));
        let radius = lerp(0.012, 0.028, unit(&mut state));
        let brightness = lerp(0.55, 1.25, unit(&mut state));
        let color = [0.34 * brightness, 0.145 * brightness, 0.045 * brightness];
        let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;
        particles.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(vx, vy, vz),
            lifetime,
            color,
            radius,
            particle_seed,
            i % 8 == 0,
        ));
    }

    let mut sim = AdvancedParticleSimInput::new(particles, 2);
    sim.dt = DT_SECONDS;
    sim.gravity = Vec3::new(0.0, -0.35, 0.0);
    sim.damping = 0.08;
    sim.camera_pos = Vec3::new(0.0, 0.55, 3.6);
    sim.ribbon_mesh = RibbonTrailMesh {
        size: 0.05,
        sections: 1,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim.render_radius_scale = 0.16;
    sim
}

fn camera() -> PerspectiveCamera3D {
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.55, 3.6), 45.0, 1.0);
    camera.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
    camera
}

fn minimal_dark_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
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

fn frame_input(camera: PerspectiveCamera3D, size: u32) -> UnifiedRenderFrameInput {
    let mut input = UnifiedRenderFrameInput::new(size, size, camera);
    input.config = minimal_dark_config();
    // Same dim slab + key light scene as the Wave E G4c proof.
    input.draw_items.push(HardwareDrawItem3D::new_cube(
        2.6,
        Mat4::from_translation(Vec3::new(0.0, -1.15, 0.0))
            * Mat4::from_scale(Vec3::new(1.0, 0.12, 1.0)),
        [0.20, 0.22, 0.26, 1.0],
        0.7,
        0.0,
    ));
    input.lights.push(ClusteredLight3D::directional(
        [-0.4, -1.0, -0.35],
        [0.9, 0.95, 1.0],
        1.6,
        false,
    ));
    input
}

// ------------------------------------------------------------------------------------------
// Hashing / percentiles / JSON helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn hdr_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f))
}

fn r6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

/// Nearest-rank percentile on an already sorted slice: `sorted[ceil(p/100*n)-1]`.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn stats_json(values: &[f64]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    json!({
        "n": sorted.len(),
        "min": r6(sorted[0]),
        "p50": r6(percentile_sorted(&sorted, 50.0)),
        "p95": r6(percentile_sorted(&sorted, 95.0)),
        "max": r6(sorted[sorted.len() - 1]),
        "mean": r6(mean),
    })
}

fn stat_num(stats: &Value, key: &str) -> f64 {
    stats.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN)
}

fn pearson(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() != ys.len() || xs.len() < 3 {
        return None;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return None;
    }
    Some(sxy / (sxx * syy).sqrt())
}

// ------------------------------------------------------------------------------------------
// One profiled frame -> flat sample
// ------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ProfSample {
    names: Vec<&'static str>,
    times: Vec<f64>,
    span_ms: f64,
    timestamp_mode: &'static str,
    query_capacity: u32,
    queries_written: u32,
    marker_dispatches: u32,
    skipped_encoders: u32,
    resolve_retries: u32,
    query_set_capacity: u32,
    query_range_start: u32,
    resolves_bitwise_equal: bool,
    monotonic_per_frame: bool,
    raw_ticks: Vec<u64>,
}

impl ProfSample {
    fn from_profile(profile: &UnifiedGpuProfileFrame) -> Self {
        Self {
            names: profile.commands.iter().map(|c| c.name).collect(),
            times: profile.commands.iter().map(|c| c.elapsed_ms).collect(),
            span_ms: profile.gpu_timeline_span_ms,
            timestamp_mode: profile.timestamp_mode,
            query_capacity: profile.query_capacity,
            queries_written: profile.queries_written,
            marker_dispatches: profile.marker_dispatches,
            skipped_encoders: profile.skipped_encoders,
            resolve_retries: profile.resolve_retries,
            query_set_capacity: profile.query_set_capacity,
            query_range_start: profile.query_range_start,
            resolves_bitwise_equal: profile.resolves_bitwise_equal,
            monotonic_per_frame: profile.monotonic_per_frame,
            raw_ticks: profile.raw_ticks.clone(),
        }
    }

    fn time(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| *n == name)
            .map(|i| self.times[i])
    }

    fn encoder_sum(&self) -> f64 {
        self.times.iter().sum()
    }

    fn valid(&self) -> bool {
        self.times.iter().all(|t| t.is_finite() && *t >= 0.0)
            && self.span_ms.is_finite()
            && self.span_ms >= 0.0
            && self.times.len() == self.names.len()
    }
}

fn command_values(samples: &[ProfSample], name: &str) -> Vec<f64> {
    samples
        .iter()
        .filter_map(|s| s.time(name))
        .collect::<Vec<_>>()
}

/// One shared query set, disjoint per-frame ranges: every measured frame's range start is
/// slot-aligned, in bounds and used by no other measured frame of the same renderer.
fn pool_ranges_disjoint(samples: &[ProfSample]) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut ok = true;
    for s in samples {
        if s.query_set_capacity != EXPECTED_QUERY_SET_CAPACITY
            || s.query_capacity != EXPECTED_FRAME_SLOTS
            || s.query_range_start % EXPECTED_FRAME_SLOTS != 0
            || s.query_range_start + s.queries_written > s.query_set_capacity
            || !seen.insert(s.query_range_start)
        {
            ok = false;
        }
    }
    ok
}

/// Cross-frame staleness check: every timestamp word of each measured frame must be strictly
/// greater than the same word of the previous measured frame (a previous submission's stale
/// value cannot pass this).
fn timestamps_advance_between_frames(samples: &[ProfSample]) -> bool {
    samples.windows(2).all(|w| {
        w[0].raw_ticks.len() == w[1].raw_ticks.len()
            && w[0]
                .raw_ticks
                .iter()
                .zip(w[1].raw_ticks.iter())
                .all(|(prev, cur)| cur > prev)
    })
}

fn group_summary(samples: &[ProfSample]) -> Value {
    let mut stats = Map::new();
    for name in ALL_COMMANDS {
        let values = command_values(samples, name);
        if !values.is_empty() {
            stats.insert(name.to_string(), stats_json(&values));
        }
    }
    let sums: Vec<f64> = samples.iter().map(ProfSample::encoder_sum).collect();
    let spans: Vec<f64> = samples.iter().map(|s| s.span_ms).collect();
    let queries_total: u64 = samples.iter().map(|s| u64::from(s.queries_written)).sum();
    let markers_total: u64 = samples
        .iter()
        .map(|s| u64::from(s.marker_dispatches))
        .sum();
    let skipped_total: u64 = samples
        .iter()
        .map(|s| u64::from(s.skipped_encoders))
        .sum();
    let retries_total: u64 = samples
        .iter()
        .map(|s| u64::from(s.resolve_retries))
        .sum();
    let modes: Vec<&str> = {
        let mut v: Vec<&str> = samples.iter().map(|s| s.timestamp_mode).collect();
        v.dedup();
        v
    };
    let capacities: Vec<u32> = {
        let mut v: Vec<u32> = samples.iter().map(|s| s.query_capacity).collect();
        v.dedup();
        v
    };
    json!({
        "measured_frames": samples.len(),
        "commands": samples.first().map(|s| s.names.clone()).unwrap_or_default(),
        "command_stats_ms": Value::Object(stats),
        "encoder_sum_ms": stats_json(&sums),
        "gpu_timeline_span_ms": stats_json(&spans),
        "timestamp_mode": modes,
        "query_capacity_values": capacities,
        "queries_written_total": queries_total,
        "marker_dispatches_total": markers_total,
        "skipped_encoders_total": skipped_total,
        "resolve_retries_total": retries_total,
    })
}

// ------------------------------------------------------------------------------------------
// Checks
// ------------------------------------------------------------------------------------------

struct Checks {
    entries: Vec<(String, bool, String)>,
}

impl Checks {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn check(&mut self, name: &str, ok: bool, detail: impl Into<String>) {
        self.entries.push((name.to_string(), ok, detail.into()));
    }

    fn all_pass(&self) -> bool {
        self.entries.iter().all(|(_, ok, _)| *ok)
    }

    fn to_json(&self) -> Value {
        json!(
            self.entries
                .iter()
                .map(|(name, ok, detail)| json!({"name": name, "pass": ok, "detail": detail}))
                .collect::<Vec<_>>()
        )
    }
}

// ------------------------------------------------------------------------------------------
// Args
// ------------------------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    particles: usize,
    frames: usize,
    size: u32,
    seed: u64,
    rounds: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-gpu-timing-v2");
    let mut repo_root = PathBuf::from(".");
    let mut particles: usize = 100_000;
    let mut frames: usize = 120;
    let mut size: u32 = 192;
    let mut seed: u64 = 20_261_221;
    let mut rounds: usize = 3;

    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        let mut next = || -> Result<String, String> {
            i += 1;
            argv.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg {
            "--out" => out = PathBuf::from(next()?),
            "--repo-root" => repo_root = PathBuf::from(next()?),
            "--particles" => {
                particles = next()?.parse().map_err(|_| "--particles must be an integer")?
            }
            "--frames" => frames = next()?.parse().map_err(|_| "--frames must be an integer")?,
            "--size" => size = next()?.parse().map_err(|_| "--size must be an integer")?,
            "--seed" => seed = next()?.parse().map_err(|_| "--seed must be a u64")?,
            "--rounds" => rounds = next()?.parse().map_err(|_| "--rounds must be an integer")?,
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{USAGE}")),
        }
        i += 1;
    }

    if particles < 1000 {
        return Err("--particles must be >= 1000".into());
    }
    if frames < 30 {
        return Err("--frames must be >= 30".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    if !(1..=10).contains(&rounds) {
        return Err("--rounds must be 1..=10".into());
    }
    Ok(Args {
        out,
        repo_root,
        particles,
        frames,
        size,
        seed,
        rounds,
    })
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in ["receipt.json"] {
        let path = out_dir.join(name);
        if path.exists() {
            evidence.push(json!({
                "path": name,
                "sha256": sha256_file(&path)?,
                "bytes": fs::metadata(&path)?.len(),
            }));
        }
    }
    let mut sources = Vec::new();
    for name in [
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs",
    ] {
        let path = repo_root.join(name);
        sources.push(json!({
            "path": name,
            "sha256": sha256_file(&path)?,
            "bytes": fs::metadata(&path)?.len(),
        }));
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "generated_by": "continuum_gpu_timing_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "README.md is written after the proof run and is intentionally not listed here; every evidence file except manifest is listed with sha256 + bytes",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------
// main
// ------------------------------------------------------------------------------------------

fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_gpu_timing_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    fs::create_dir_all(&args.out)?;
    let out_dir = args.out.clone();

    let gpu = WgpuRenderDevice::new_or_fallback();
    let hardware = gpu.is_hardware_accelerated();
    let adapter_info = gpu.adapter().map(|a| {
        let info = a.get_info();
        json!({
            "name": info.name,
            "vendor": info.vendor,
            "device": info.device,
            "backend": format!("{:?}", info.backend),
            "device_type": format!("{:?}", info.device_type),
            "driver": info.driver,
            "driver_info": info.driver_info,
        })
    });
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Err("no wgpu device available (hardware-only proof)".into());
    };
    if !hardware {
        return Err("proof requires a hardware adapter".into());
    }
    let timestamp_query = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let timestamp_query_inside_encoders = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let timestamp_query_inside_passes = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    let expected_timestamp_mode = if timestamp_query_inside_encoders {
        "encoder_write_timestamp"
    } else if timestamp_query_inside_passes {
        "pass_internal_write_timestamp"
    } else {
        "pass_boundary_marker_dispatch"
    };
    let timestamp_period_ns = queue.get_timestamp_period();
    if !timestamp_query {
        return Err("device does not expose TIMESTAMP_QUERY".into());
    }
    eprintln!(
        "[timing] TIMESTAMP_QUERY={timestamp_query} INSIDE_ENCODERS={timestamp_query_inside_encoders} INSIDE_PASSES={timestamp_query_inside_passes} -> mode={expected_timestamp_mode} period_ns={timestamp_period_ns}"
    );

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        "WgpuRenderDevice::is_hardware_accelerated() == true",
    );
    checks.check(
        "timestamp_query_feature",
        timestamp_query,
        format!("TIMESTAMP_QUERY={timestamp_query} TIMESTAMP_QUERY_INSIDE_ENCODERS={timestamp_query_inside_encoders} TIMESTAMP_QUERY_INSIDE_PASSES={timestamp_query_inside_passes} timestamp_period_ns={timestamp_period_ns}"),
    );

    let seed = build_scale_seed(args.particles, args.seed);
    let expected_on_names: Vec<&'static str> = EXPECTED_ON.to_vec();
    let expected_off_names: Vec<&'static str> = EXPECTED_OFF.to_vec();

    // Pooled (across-round) accumulators.
    let mut pooled_off: Vec<Vec<f64>> = vec![Vec::new(); ALL_COMMANDS.len()];
    let mut pooled_on: Vec<Vec<f64>> = vec![Vec::new(); ALL_COMMANDS.len()];
    let mut pooled_off_sum = Vec::new();
    let mut pooled_on_sum = Vec::new();
    let mut pooled_off_span = Vec::new();
    let mut pooled_on_span = Vec::new();
    let mut pooled_on_alive_positive: Vec<Vec<f64>> = vec![Vec::new(); ALL_COMMANDS.len()];
    let mut pooled_on_alive_positive_sum = Vec::new();
    let mut pooled_queries_off = 0u64;
    let mut pooled_queries_on = 0u64;
    let mut pooled_markers_off = 0u64;
    let mut pooled_markers_on = 0u64;
    let mut pooled_skipped = 0u64;
    let mut all_samples_valid = true;
    let mut all_query_accounting_exact = true;
    let mut all_modes_match = true;
    let mut all_expected_names = true;
    let mut off_has_no_overlay = true;
    let mut on_has_overlay = true;
    let mut all_capacities_ok = true;
    let mut all_args_consistent = true;
    let mut pooled_alive: Vec<f64> = Vec::new();
    let mut pooled_overlay_for_corr: Vec<f64> = Vec::new();
    let mut total_frame_samples_off = 0usize;
    let mut total_frame_samples_on = 0usize;
    let mut round_rows: Vec<Value> = Vec::new();
    let mut on_surface_overlay_series: Vec<Value> = Vec::new();
    let mut round_surface_p50: Vec<f64> = Vec::new();
    let mut round_surface_p95: Vec<f64> = Vec::new();
    let mut round_on_sum_p50: Vec<f64> = Vec::new();
    let mut pix_checks: Vec<Value> = Vec::new();
    let mut failed_profile_attempts: u64 = 0;
    let mut total_attempt_retries: u64 = 0;
    let mut off_retried_frames: u64 = 0;
    let mut on_retried_frames: u64 = 0;
    let mut all_pool_ranges_disjoint = true;
    let mut all_resolves_bitwise_equal = true;
    let mut all_monotonic_per_frame = true;
    let mut all_cross_frame_timestamps_advance = true;
    let mut pooled_resolve_retries: u64 = 0;

    for round in 0..args.rounds {
        // ---------------- off control ----------------
        let off_input = frame_input(camera(), args.size);
        let mut off_renderer = UnifiedSceneRenderer::new(Some(&gpu));
        let mut off_samples: Vec<ProfSample> = Vec::new();
        let mut off_last_hdr = String::new();
        for i in 0..args.frames {
            let mut attempts = 0u32;
            let prof = loop {
                match off_renderer.profile_frame_blocking_capture(&gpu, &off_input) {
                    Ok(p) => break p,
                    Err(err) => {
                        attempts += 1;
                        failed_profile_attempts += 1;
                        eprintln!("[retry] round={round} kind=off frame={i} attempt={attempts} err={err}");
                        if attempts >= MAX_PROFILE_ATTEMPTS { return Err(err.into()); }
                    }
                }
            };
            if attempts > 0 { off_retried_frames += 1; total_attempt_retries += u64::from(attempts); }
            if !prof.frame.used_hardware_gpu {
                return Err("profile frame did not use the hardware GPU".into());
            }
            if i == args.frames - 1 {
                off_last_hdr = hdr_digest(&prof.frame);
            }
            let sample = ProfSample::from_profile(&prof);
            if !sample.valid() {
                all_samples_valid = false;
            }
            if i >= WARMUP_FRAMES {
                off_samples.push(sample);
            }
        }
        // An unprofiled frame on the same renderer: profiling must not change pixels.
        let off_unprofiled = off_renderer.render_frame(Some(&gpu), &off_input)?;
        let off_unprofiled_hdr = hdr_digest(&off_unprofiled);
        pix_checks.push(json!({
            "round": round,
            "kind": "off",
            "profiled_hdr_sha256": off_last_hdr,
            "unprofiled_hdr_sha256": off_unprofiled_hdr,
            "equal": off_last_hdr == off_unprofiled_hdr,
        }));

        // ---------------- 100k indirect particle path (on) ----------------
        let mut on_input = frame_input(camera(), args.size);
        on_input.particles = Some(seed.clone());
        let mut on_renderer = UnifiedSceneRenderer::new(Some(&gpu));
        let mut on_samples: Vec<ProfSample> = Vec::new();
        let mut on_sample_alive: Vec<u32> = Vec::new();
        let mut alive_series: Vec<u32> = Vec::with_capacity(args.frames);
        let mut on_last_hdr = String::new();
        for i in 0..args.frames {
            let mut attempts = 0u32;
            let prof = loop {
                match on_renderer.profile_frame_blocking_capture(&gpu, &on_input) {
                    Ok(p) => break p,
                    Err(err) => {
                        attempts += 1;
                        failed_profile_attempts += 1;
                        eprintln!("[retry] round={round} kind=on frame={i} attempt={attempts} err={err}");
                        if attempts >= MAX_PROFILE_ATTEMPTS { return Err(err.into()); }
                    }
                }
            };
            if attempts > 0 { on_retried_frames += 1; total_attempt_retries += u64::from(attempts); }
            if !prof.frame.used_hardware_gpu {
                return Err("profile frame did not use the hardware GPU".into());
            }
            let sample = ProfSample::from_profile(&prof);
            let rb = on_renderer
                .particle_compaction_readback(Some(&gpu))
                .expect("particle runner exists after an on-frame")
                .expect("compaction readback");
            if !rb.args_consistent() {
                all_args_consistent = false;
            }
            let alive = rb.alive_count();
            alive_series.push(alive);
            if i == args.frames - 1 {
                on_last_hdr = hdr_digest(&prof.frame);
            }
            if !sample.valid() {
                all_samples_valid = false;
            }
            if i >= WARMUP_FRAMES {
                on_samples.push(sample);
                on_sample_alive.push(alive);
            }
        }

        let alive_last = alive_series.last().copied().unwrap_or(0);
        let alive_positive = on_samples
            .iter()
            .zip(on_sample_alive.iter())
            .filter(|(_, a)| **a > 0)
            .map(|(s, _)| s.clone())
            .collect::<Vec<_>>();

        // ---------------- name / accounting / scope checks ----------------
        for s in &off_samples {
            if !s.valid() {
                all_samples_valid = false;
            }
            if s.names != expected_off_names {
                all_expected_names = false;
            }
            if s.time("surface_overlay").is_some() {
                off_has_no_overlay = false;
            }
            if s.queries_written != 2 * s.names.len() as u32 || s.skipped_encoders != 0 {
                all_query_accounting_exact = false;
            }
            if s.query_capacity < s.queries_written || s.query_capacity != 10 {
                all_capacities_ok = false;
            }
            if timestamp_query_inside_encoders {
                if s.timestamp_mode != "encoder_write_timestamp" || s.marker_dispatches != 0 {
                    all_modes_match = false;
                }
            } else if s.timestamp_mode != expected_timestamp_mode
                || s.marker_dispatches != s.queries_written
                || s.marker_dispatches == 0
            {
                all_modes_match = false;
            }
            pooled_queries_off += u64::from(s.queries_written);
            pooled_markers_off += u64::from(s.marker_dispatches);
            pooled_skipped += u64::from(s.skipped_encoders);
            if !s.resolves_bitwise_equal {
                all_resolves_bitwise_equal = false;
            }
            if !s.monotonic_per_frame {
                all_monotonic_per_frame = false;
            }
            pooled_resolve_retries += u64::from(s.resolve_retries);
        }
        for (s, alive) in on_samples.iter().zip(on_sample_alive.iter()) {
            if !s.valid() {
                all_samples_valid = false;
            }
            if s.names != expected_on_names {
                all_expected_names = false;
            }
            if s.time("surface_overlay").is_none() {
                on_has_overlay = false;
            }
            if s.queries_written != 2 * s.names.len() as u32 || s.skipped_encoders != 0 {
                all_query_accounting_exact = false;
            }
            if s.query_capacity < s.queries_written || s.query_capacity != 10 {
                all_capacities_ok = false;
            }
            if timestamp_query_inside_encoders {
                if s.timestamp_mode != "encoder_write_timestamp" || s.marker_dispatches != 0 {
                    all_modes_match = false;
                }
            } else if s.timestamp_mode != expected_timestamp_mode
                || s.marker_dispatches != s.queries_written
                || s.marker_dispatches == 0
            {
                all_modes_match = false;
            }
            pooled_queries_on += u64::from(s.queries_written);
            pooled_markers_on += u64::from(s.marker_dispatches);
            pooled_skipped += u64::from(s.skipped_encoders);
            if !s.resolves_bitwise_equal {
                all_resolves_bitwise_equal = false;
            }
            if !s.monotonic_per_frame {
                all_monotonic_per_frame = false;
            }
            pooled_resolve_retries += u64::from(s.resolve_retries);
            pooled_alive.push(f64::from(*alive));
            if let Some(overlay) = s.time("surface_overlay") {
                pooled_overlay_for_corr.push(overlay);
            }
        }

        all_pool_ranges_disjoint &=
            pool_ranges_disjoint(&off_samples) && pool_ranges_disjoint(&on_samples);
        all_cross_frame_timestamps_advance &= timestamps_advance_between_frames(&off_samples)
            && timestamps_advance_between_frames(&on_samples);

        for (idx, name) in ALL_COMMANDS.iter().enumerate() {
            pooled_off[idx].extend(command_values(&off_samples, name));
            pooled_on[idx].extend(command_values(&on_samples, name));
            pooled_on_alive_positive[idx].extend(command_values(&alive_positive, name));
        }
        pooled_off_sum.extend(off_samples.iter().map(ProfSample::encoder_sum));
        pooled_on_sum.extend(on_samples.iter().map(ProfSample::encoder_sum));
        pooled_off_span.extend(off_samples.iter().map(|s| s.span_ms));
        pooled_on_span.extend(on_samples.iter().map(|s| s.span_ms));
        pooled_on_alive_positive_sum.extend(alive_positive.iter().map(ProfSample::encoder_sum));
        total_frame_samples_off += off_samples.len();
        total_frame_samples_on += on_samples.len();

        // ---------------- per-round rows ----------------
        let off_summary = group_summary(&off_samples);
        let on_summary = group_summary(&on_samples);
        let on_surface = command_values(&on_samples, "surface_overlay");
        let on_surface_stats = stats_json(&on_surface);
        round_surface_p50.push(stat_num(&on_surface_stats, "p50"));
        round_surface_p95.push(stat_num(&on_surface_stats, "p95"));
        let on_sum_stats = on_summary["encoder_sum_ms"].clone();
        round_on_sum_p50.push(stat_num(&on_sum_stats, "p50"));
        let off_sum_stats = off_summary["encoder_sum_ms"].clone();
        let delta_p50 = stat_num(&on_sum_stats, "p50") - stat_num(&off_sum_stats, "p50");

        let per_command_series = |samples: &[ProfSample]| -> Value {
            let mut m = Map::new();
            for name in ALL_COMMANDS {
                let vals = command_values(samples, name);
                if !vals.is_empty() {
                    m.insert(
                        name.to_string(),
                        json!(vals.iter().map(|v| r6(*v)).collect::<Vec<_>>()),
                    );
                }
            }
            Value::Object(m)
        };
        let alive_measured: Vec<u32> = on_sample_alive.clone();
        let alive_positive_count = alive_positive.len();
        on_surface_overlay_series.push(json!(on_surface
            .iter()
            .map(|v| r6(*v))
            .collect::<Vec<_>>()));

        round_rows.push(json!({
            "round": round,
            "warmup_frames": WARMUP_FRAMES,
            "off": off_summary,
            "on": on_summary,
            "on_surface_overlay_ms": on_surface_stats,
            "on_alive_positive": {
                "frames": alive_positive_count,
                "command_stats_ms": {
                    "surface_overlay": stats_json(&command_values(&alive_positive, "surface_overlay")),
                },
            },
            "encoder_sum_delta_on_minus_off_p50_ms": r6(delta_p50),
            "alive_series_full": alive_series,
            "alive_measured": alive_measured,
            "alive_first_measured": alive_measured.first().copied(),
            "alive_last_measured": alive_measured.last().copied(),
            "alive_positive_source_frames": alive_positive_count,
            "final_on_hdr_sha256": on_last_hdr,
            "final_on_equals_off_unprofiled": on_last_hdr == off_unprofiled_hdr,
            "alive_reaches_zero": alive_last == 0,
            "measured_off_ms_by_command": per_command_series(&off_samples),
            "measured_on_ms_by_command": per_command_series(&on_samples),
            "measured_off_raw_ticks": off_samples.iter().map(|s| s.raw_ticks.clone()).collect::<Vec<_>>(),
            "measured_on_raw_ticks": on_samples.iter().map(|s| s.raw_ticks.clone()).collect::<Vec<_>>(),
            "measured_off_query_range_start": off_samples.iter().map(|s| s.query_range_start).collect::<Vec<_>>(),
            "measured_on_query_range_start": on_samples.iter().map(|s| s.query_range_start).collect::<Vec<_>>(),
        }));
    }

    // ---------------- non-blocking `profile_frame` sanity (other profile API) ----------
    let nb_frames = 12usize;
    let mut nb_input = frame_input(camera(), args.size);
    nb_input.particles = Some(seed.clone());
    let mut nb_renderer = UnifiedSceneRenderer::new(Some(&gpu));
    let mut nb_samples: Vec<ProfSample> = Vec::new();
    for i in 0..nb_frames {
        let prof = nb_renderer.profile_frame(&gpu, &nb_input)?;
        let sample = ProfSample::from_profile(&prof);
        if !sample.valid() {
            all_samples_valid = false;
        }
        if i >= WARMUP_FRAMES {
            nb_samples.push(sample);
        }
    }
    let nb_summary = group_summary(&nb_samples);
    let nb_has_no_overlay = nb_samples
        .iter()
        .all(|s| s.time("surface_overlay").is_none());
    let nb_modes_ok = nb_samples.iter().all(|s| {
        if timestamp_query_inside_encoders {
            s.timestamp_mode == "encoder_write_timestamp" && s.marker_dispatches == 0
        } else {
            s.timestamp_mode == expected_timestamp_mode
                && s.marker_dispatches == s.queries_written
        }
    });

    // ---------------- aggregate / stability ----------------
    let mut agg_off_stats = Map::new();
    let mut agg_on_stats = Map::new();
    let mut agg_on_alive_positive_stats = Map::new();
    for (idx, name) in ALL_COMMANDS.iter().enumerate() {
        if !pooled_off[idx].is_empty() {
            agg_off_stats.insert(name.to_string(), stats_json(&pooled_off[idx]));
        }
        if !pooled_on[idx].is_empty() {
            agg_on_stats.insert(name.to_string(), stats_json(&pooled_on[idx]));
        }
        if !pooled_on_alive_positive[idx].is_empty() {
            agg_on_alive_positive_stats
                .insert(name.to_string(), stats_json(&pooled_on_alive_positive[idx]));
        }
    }
    let p50_spread = {
        let min = round_surface_p50
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let max = round_surface_p50
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        if min.is_finite() && min > 0.0 {
            Some(r6(max / min))
        } else {
            None
        }
    };
    let p95_spread = {
        let min = round_surface_p95
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let max = round_surface_p95
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        if min.is_finite() && min > 0.0 {
            Some(r6(max / min))
        } else {
            None
        }
    };
    let correlation = pearson(&pooled_alive, &pooled_overlay_for_corr).map(r6);
    let correlation_gate = correlation
        .map(|r| r >= CORRELATION_GATE_R)
        .unwrap_or(false);
    let stability_gate = args.rounds >= 3
        && p50_spread.map(|s| s <= 2.0).unwrap_or(false)
        && p95_spread.map(|s| s <= 3.0).unwrap_or(false);

    let aggregate = json!({
        "percentile_method": "nearest-rank over the pooled sorted samples: p50=sorted[ceil(0.5*n)-1], p95=sorted[ceil(0.95*n)-1]",
        "rounds": args.rounds,
        "measured_frames_per_round": args.frames - WARMUP_FRAMES,
        "off": {
            "frames": total_frame_samples_off,
            "command_stats_ms": Value::Object(agg_off_stats),
            "encoder_sum_ms": stats_json(&pooled_off_sum),
            "gpu_timeline_span_ms": stats_json(&pooled_off_span),
        },
        "on": {
            "frames": total_frame_samples_on,
            "command_stats_ms": Value::Object(agg_on_stats),
            "encoder_sum_ms": stats_json(&pooled_on_sum),
            "gpu_timeline_span_ms": stats_json(&pooled_on_span),
            "alive_positive": {
                "frames": pooled_alive.iter().filter(|a| **a > 0.0).count(),
                "command_stats_ms": Value::Object(agg_on_alive_positive_stats),
                "encoder_sum_ms": stats_json(&pooled_on_alive_positive_sum),
            },
        },
        "on_surface_overlay_p50_per_round_ms": round_surface_p50.iter().map(|v| r6(*v)).collect::<Vec<_>>(),
        "on_surface_overlay_p95_per_round_ms": round_surface_p95.iter().map(|v| r6(*v)).collect::<Vec<_>>(),
        "on_encoder_sum_p50_per_round_ms": round_on_sum_p50.iter().map(|v| r6(*v)).collect::<Vec<_>>(),
        "p50_spread_max_over_min": p50_spread,
        "p95_spread_max_over_min": p95_spread,
        "alive_vs_surface_overlay_pearson_r": correlation,
        "alive_vs_surface_overlay_correlation_gate_r_ge": CORRELATION_GATE_R,
        "shared_query_pool_validation": {
            "query_set_capacity": EXPECTED_QUERY_SET_CAPACITY,
            "frame_range_slots": EXPECTED_FRAME_SLOTS,
            "frame_ranges": EXPECTED_QUERY_SET_CAPACITY / EXPECTED_FRAME_SLOTS,
            "ranges_disjoint_within_round": all_pool_ranges_disjoint,
            "resolves_bitwise_equal_all_frames": all_resolves_bitwise_equal,
            "monotonic_per_frame_all_frames": all_monotonic_per_frame,
            "cross_frame_timestamps_strictly_increase": all_cross_frame_timestamps_advance,
            "resolve_retries_total": pooled_resolve_retries,
            "method": "persistent shared query set per renderer; disjoint per-frame range; resolve only after Queue::on_submitted_work_done; each range resolved twice independently and required bit-identical; per-frame chain next_begin >= previous_end; consecutive frames strictly increase",
        },
        "stability_note": "spreads are across independent rounds with fresh renderers and a fresh 100k seed; in-round stability is the per-round p50/p95 above",
        "profile_retry_accounting": {
            "max_attempts_per_frame": MAX_PROFILE_ATTEMPTS,
            "failed_profile_attempts": failed_profile_attempts,
            "retried_frames_off": off_retried_frames,
            "retried_frames_on": on_retried_frames,
            "total_extra_attempts": total_attempt_retries,
            "note": "Apple Metal on this host intermittently returns incomplete/zero/stale pass-boundary counter samples at early resolve; the profiler retries the re-resolve after GPU completion, and the proof retries the whole profile frame when the query set is permanently bad. Only valid samples are counted.",
        },
    });

    let query_accounting = json!({
        "query_set_capacity": EXPECTED_QUERY_SET_CAPACITY,
        "shared_query_set": true,
        "frame_range_slots": EXPECTED_FRAME_SLOTS,
        "frame_ranges_in_pool": EXPECTED_QUERY_SET_CAPACITY / EXPECTED_FRAME_SLOTS,
        "queries_per_measured_frame": {"off": 6, "on": 8},
        "queries_written_total_off": pooled_queries_off,
        "queries_written_total_on": pooled_queries_on,
        "marker_dispatches_total_off": pooled_markers_off,
        "marker_dispatches_total_on": pooled_markers_on,
        "skipped_encoders_total": pooled_skipped,
        "timestamp_mode": expected_timestamp_mode,
        "marker_wgsl": "@compute @workgroup_size(1) fn main() {}",
        "marker_dispatch_workgroups": [1, 1, 1],
        "note": "every measured encoder writes 2 timestamp slots (begin, end) into this frame's disjoint range of the renderer's persistent shared query set (128 ranges x 10 slots). In marker mode each slot is a compute pass that dispatches one no-op compute thread; the begin slot is written via timestamp_writes.beginning_of_pass_write_index and the end slot via end_of_pass_write_index. Empty marker passes are dropped by Metal and read back 0 (the v1 failure); v2 avoids the stale/inverted slot pattern (Mozilla 2088073) with disjoint ranges + resolving only after Queue::on_submitted_work_done.",
    });

    // ---------------- checks ----------------
    checks.check(
        "blocking_profile_off_and_on_commands_recorded",
        total_frame_samples_off > 0
            && total_frame_samples_on > 0
            && on_has_overlay
            && off_has_no_overlay,
        format!(
            "off frames={total_frame_samples_off} on frames={total_frame_samples_on}; on has surface_overlay={on_has_overlay}; off has no surface_overlay={off_has_no_overlay}"
        ),
    );
    checks.check(
        "encoder_names_expected",
        all_expected_names,
        format!(
            "off expected {expected_off_names:?}, on expected {expected_on_names:?}"
        ),
    );
    checks.check(
        "all_samples_valid_finite_nonnegative",
        all_samples_valid,
        "every elapsed_ms and gpu_timeline_span_ms is finite and >= 0 (no zero/invalid timestamp accepted by resolve())",
    );
    checks.check(
        "timestamp_mode_matches_device_features",
        all_modes_match && nb_modes_ok,
        format!(
            "TIMESTAMP_QUERY_INSIDE_ENCODERS={timestamp_query_inside_encoders} TIMESTAMP_QUERY_INSIDE_PASSES={timestamp_query_inside_passes} -> mode={expected_timestamp_mode}"
        ),
    );
    checks.check(
        "query_accounting_exact",
        all_query_accounting_exact && all_capacities_ok && pooled_skipped == 0,
        format!(
            "capacity=10; off: {pooled_queries_off} slots / {pooled_markers_off} marker dispatches; on: {pooled_queries_on} slots / {pooled_markers_on} marker dispatches; skipped={pooled_skipped}"
        ),
    );
    checks.check(
        "shared_query_pool_disjoint_frame_ranges",
        all_pool_ranges_disjoint,
        format!(
            "one shared query set per renderer, capacity={EXPECTED_QUERY_SET_CAPACITY} slots = {} frame ranges x {EXPECTED_FRAME_SLOTS} slots; measured frame ranges are distinct, slot-aligned and in bounds",
            EXPECTED_QUERY_SET_CAPACITY / EXPECTED_FRAME_SLOTS
        ),
    );
    checks.check(
        "resolves_bitwise_equal_all_frames",
        all_resolves_bitwise_equal,
        "every measured frame's range was resolved twice independently after queue completion; both resolves matched bit-for-bit",
    );
    checks.check(
        "monotonic_per_frame_all_frames",
        all_monotonic_per_frame,
        "every frame's timestamp chain across its encoders is nondecreasing (next begin >= previous end)",
    );
    checks.check(
        "cross_frame_timestamps_strictly_increase",
        all_cross_frame_timestamps_advance,
        "every timestamp word of each measured frame is strictly greater than the same word of the previous measured frame",
    );
    checks.check(
        "no_metal_retries_needed",
        failed_profile_attempts == 0 && total_attempt_retries == 0 && pooled_resolve_retries == 0,
        format!(
            "failed_profile_attempts={failed_profile_attempts} extra_attempts={total_attempt_retries} resolve_retries={pooled_resolve_retries} (post-completion resolve path needed no retry)"
        ),
    );
    checks.check(
        "alive_count_reaches_zero_and_args_consistent",
        all_args_consistent
            && round_rows.iter().all(|r| r["alive_reaches_zero"].as_bool() == Some(true)),
        format!(
            "alive checkpoints across rounds: first step -> last step = {:?}",
            round_rows
                .iter()
                .map(|r| json!([r["alive_series_full"][0], r["alive_series_full"].as_array().map(|a| a.len()).unwrap_or(0), r["alive_last_measured"]]))
                .collect::<Vec<_>>()
        ),
    );
    let pixels_equal = pix_checks
        .iter()
        .all(|p| p["equal"].as_bool() == Some(true))
        && round_rows
            .iter()
            .all(|r| r["final_on_equals_off_unprofiled"].as_bool() == Some(true));
    checks.check(
        "profiled_capture_pixels_equal_unprofiled",
        pixels_equal,
        format!("{pix_checks:?}"),
    );
    checks.check(
        "non_blocking_profile_frame_also_records_valid_timestamps",
        nb_summary["measured_frames"].as_u64().unwrap_or(0) > 0 && nb_has_no_overlay && all_samples_valid,
        format!(
            "profile_frame (ZeroCopyGpuOnly) frames={} commands={:?} (no surface_overlay in this mode by design)",
            nb_summary["measured_frames"], nb_summary["commands"]
        ),
    );
    let overlay_p50 = aggregate["on"]["command_stats_ms"]["surface_overlay"]["p50"]
        .as_f64()
        .unwrap_or(f64::NAN);
    let off_sum_p50 = aggregate["off"]["encoder_sum_ms"]["p50"]
        .as_f64()
        .unwrap_or(f64::NAN);
    let on_sum_p50 = aggregate["on"]["encoder_sum_ms"]["p50"]
        .as_f64()
        .unwrap_or(f64::NAN);
    checks.check(
        "particle_path_has_measurable_surface_overlay_time",
        overlay_p50.is_finite() && overlay_p50 > 0.0,
        format!(
            "pooled p50 surface_overlay={overlay_p50} ms; encoder sum off={off_sum_p50} ms on={on_sum_p50} ms (sum difference is informational; see aggregate and alive correlation)"
        ),
    );

    checks.check(
        "alive_vs_surface_overlay_correlation_strong",
        correlation_gate,
        format!(
            "pooled Pearson r={correlation:?} over {} measured on frames; gate r >= {CORRELATION_GATE_R}",
            pooled_alive.len()
        ),
    );
    checks.check(
        "multi_round_stability_bounded_spread",
        stability_gate,
        format!(
            "rounds={} p50 spread max/min={p50_spread:?} (gate <= 2.0), p95 spread max/min={p95_spread:?} (gate <= 3.0)",
            args.rounds
        ),
    );

    // ---------------- receipt ----------------
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "G4g — persistent shared Metal timestamp query set (disjoint per-frame ranges, post-completion resolve) + 100k unified encoder timing",
        "status": if checks.all_pass() { "pass" } else { "fail" },
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "features": {
            "timestamp_query": timestamp_query,
            "timestamp_query_inside_encoders": timestamp_query_inside_encoders,
            "timestamp_query_inside_passes": timestamp_query_inside_passes,
            "timestamp_period_ns": timestamp_period_ns,
        },
        "config": {
            "particles": args.particles,
            "frames_per_round": args.frames,
            "warmup_frames": WARMUP_FRAMES,
            "measured_frames_per_round": args.frames - WARMUP_FRAMES,
            "rounds": args.rounds,
            "size_px": args.size,
            "seed": args.seed,
            "dt_seconds": DT_SECONDS,
            "trail_capacity": 2,
            "ribbon_sections": 1,
            "render_radius_scale": 0.16,
            "camera": "PerspectiveCamera3D at (0,0.55,3.6) looking at (0,0.2,0), 45 deg, near 1",
            "scene": "dim cube slab + one directional light + minimal ambient (same as Wave E G4c)",
            "profile_api": "UnifiedSceneRenderer::profile_frame_blocking_capture for the on/off series; profile_frame (ZeroCopyGpuOnly) for the non-blocking sanity check",
        },
        "fix": {
            "file": "crates/foreplay-render/src/unified_pipeline.rs",
            "root_cause": "Two Metal pass-boundary timestamp defects stacked on this host (macOS 27.0.1 / Apple M5): (1, fixed in v1) empty compute marker passes were dropped so samples read 0; (2, this v2) a pass's timestampWrites can hold the previous timed submission's values / invert / go stale even after a late re-resolve, because query slots are reused and resolved without a queue-completion barrier (Mozilla bug 2088073).",
            "v1_fix_retained": "no-op marker pipeline + dispatch_workgroups(1,1,1); end marker uses end_of_pass_write_index; skipped-encoder guard; typed validation errors with raw ticks.",
            "v2_workaround": "UnifiedEncoderTimestampPool (persistent per renderer): one shared timestamp query set of 128 disjoint frame ranges x 10 slots. Each profile call owns the next disjoint range (2 slots per encoder) and never shares a slot with another live frame. After the frame's submissions, resolve() first waits on Queue::on_submitted_work_done, then resolves that range twice independently and requires bit-identical words. It also requires nonzero begin, end >= begin, and a nondecreasing chain across the frame's encoders (next begin >= previous end); any failure is a typed error. A retry loop (up to 8) re-resolves after another completion wait without reusing slots. This is the upstream-reported working pattern for bug 2088073: shared query set + disjoint per-frame ranges + resolve only after queue completion.",
            "pre_fix_error": "Hardware execution error: Invalid GPU timestamps for geometry_shadows: begin=4617154140958791 end=4617154140570333 (8 late re-resolve attempts after GPU completion also failed)",
            "post_fix_status": "measured with the shared-pool workaround (the receipt fails if any trust check does not pass)",
            "references": [
                "https://bugzilla.mozilla.org/show_bug.cgi?id=2088073",
                "https://github.com/gfx-rs/wgpu/issues/9414",
            ],
        },
        "query_accounting": query_accounting,
        "aggregate": aggregate,
        "rounds": round_rows,
        "on_surface_overlay_ms_series_per_round": on_surface_overlay_series,
        "non_blocking_profile_frame": {
            "frames": nb_frames - WARMUP_FRAMES,
            "summary": nb_summary,
            "note": "profile_frame runs the ZeroCopyGpuOnly path: by current design the gdshader/particle surface overlay encoder only exists in BlockingCapture, so this mode has no surface_overlay; it proves the timestamp fix also works without pixel readback.",
        },
        "pixel_parity": pix_checks,
        "checks": checks.to_json(),
        "not_measured": [
            "presentation / swapchain / zero-copy viewport composition: not timed",
            "particle compute stages (step_resident_timed: step, sub-emitter, compaction, trail geometry): a separate submission, measured by the G4c runner proof, not included in these encoder spans",
            "uploads, GPU allocations, pipeline creation and queue.submit gaps between encoders: outside command-encoder timestamps (the gpu_timeline_span_ms includes them)",
            "the particle compute time inside a profile frame: the timestamps begin after step_resident was submitted; the profile spans do not include that submission's execution",
            "cross-backend comparison: Apple M5 / Metal only",
            "presentation-level FPS or a full wall-clock frame budget claim",
        ],
        "not_claimed": [
            "these are unified render-encoder GPU timestamps on one Apple M5 / Metal host, not a cross-backend or cross-GPU claim",
            "gpu_timeline_span_ms is a device timeline from the first measured geometry sample to the last tonemap sample; the blocking-capture path does CPU map-readbacks between encoder submissions, so the span includes device idle gaps and is not a pure GPU busy total",
            "surface_overlay includes the overlay render pass (both draw_indirect particle/ribbon draws) plus the overlay texture copy-out that is part of that encoder; it is not only the particle draw time",
            "marker mode adds one no-op compute dispatch per timestamp slot (2 per measured encoder); its cost is inside the span that starts at the marker, so the absolute numbers include marker overhead. This is a fixed per-encoder offset, not removed by the receipt",
            "the on-series is the documented Wave E G4c 100k seed (90,000 alive after the first step, decaying to 0 by step 120 because lifetimes are uniform in [0.05,1.95] s at dt=1/60 s); the distribution mixes alive counts, so alive-vs-overlay correlation is reported rather than a fixed-alive 100k steady-state claim",
            "no changes to gpu_particles_advanced.rs, no new spawn/burst, no Tessera/editor/IR/ContinuumWorld changes",
            "the v2 workaround does not fix the Metal driver; it avoids the affected pattern (reused slot / resolve before queue completion). One query set lives per renderer; its 128 frame ranges wrap after 128 profiled frames (each profile call blocks on its resolve first). The default 120-frame round never wraps.",
        ],
    });

    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    write_manifest(&out_dir, &args.repo_root)?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    println!(
        "pooled surface_overlay: p50={:.4} ms p95={:.4} ms; off encoder_sum p50={:.4} ms on encoder_sum p50={:.4} ms",
        overlay_p50,
        aggregate["on"]["command_stats_ms"]["surface_overlay"]["p95"]
            .as_f64()
            .unwrap_or(f64::NAN),
        off_sum_p50,
        on_sum_p50
    );
    println!(
        "query slots: off={} on={} (frame range 10 of shared query set {EXPECTED_QUERY_SET_CAPACITY}), marker dispatches off={} on={}, skipped={}",
        pooled_queries_off, pooled_queries_on, pooled_markers_off, pooled_markers_on, pooled_skipped
    );
    println!(
        "shared pool validation: disjoint_ranges={all_pool_ranges_disjoint} bitwise_equal={all_resolves_bitwise_equal} monotonic={all_monotonic_per_frame} cross_frame_advance={all_cross_frame_timestamps_advance} retries={pooled_resolve_retries}"
    );
    println!(
        "correlation r={correlation:?} (gate {correlation_gate}); p50_spread={p50_spread:?} p95_spread={p95_spread:?} (stability gate {stability_gate})"
    );

    if !checks.all_pass() {
        return Err("one or more checks failed".into());
    }
    Ok(())
}
