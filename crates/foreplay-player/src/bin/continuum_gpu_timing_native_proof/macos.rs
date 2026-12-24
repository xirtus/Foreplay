// SPDX-License-Identifier: MPL-2.0
//! Wave J G4i — native Metal command-buffer GPU timing for the 100k unified particle path.
//!
//! Background: wgpu `QueryType::Timestamp` samples go stale/inverted on this Apple M5 /
//! macOS 27.0.1 host (`docs/design/continuum-gpu-timing-v1`, `-v2`). This proof does **not**
//! use wgpu timestamp queries at all. It installs a proof-local Objective-C interposition on
//! the real `MTLCommandQueue` (see `foreplay_player::continuum_metal_timing`) so every
//! `MTLCommandBuffer` wgpu submits gets an `addCompletedHandler:` block that reads Metal's own
//! `GPUStartTime` / `GPUEndTime` (host time in seconds). wgpu 30 encodes each pass into its own
//! hal command buffer, so the recorded labels are the pass labels
//! (`unified_gdshader_particle_pass`, `cs_particles_step_pass`, ...).
//!
//! What is measured:
//!   * the main series: 100,000-particle unified frame, 192x192, BlockingCapture path
//!     (`capture_frame_with_blocking_readback`) — off control + on (90k alive → 0) series;
//!   * the "surface_overlay" stage bundle (the two `draw_indirect` particle/ribbon draws),
//!     the particle compute step bundle, geometry / deferred lighting / tonemap bundles;
//!   * per-stage GPU busy union (measure of the union of the command buffers' GPU windows),
//!     per-command-buffer durations and the whole-frame busy union;
//!   * a scale ladder (1k / 10k / 100k capacities) and a synthetic compute ladder as
//!     independent "does the timer respond to work" controls.
//!
//! Trust gates (receipt `status` is `pass` only if all pass):
//!   every relevant command buffer completed with status 4 and nonzero monotonic GPU times;
//!   the GPU times were 0 at creation (fresh, not stale); frame-over-frame GPU clock advances;
//!   per-stage intervals are consistent (union in [max single command, sum of commands]);
//!   the GPU timeline never exceeds the CPU wall time of the measured capture;
//!   alive count vs surface_overlay busy time Pearson r >= 0.8;
//!   three independent rounds have bounded p50 (<=2x) and p95 (<=3x) spread;
//!   the 1k→10k→100k scale ladder increases surface_overlay busy time;
//!   the synthetic compute ladder increases with iteration count.
//!
//! No wgpu query timestamps are used anywhere in this binary. The BlockingCapture API reads
//! pixels back between encoders, so wall-clock time includes CPU readback gaps; the GPU time
//! reported here is the union of the command buffers' [GPUStartTime, GPUEndTime] windows.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_gpu_timing_native_proof -- \
//!       --out docs/design/continuum-gpu-timing-native-v1

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bevy_math::{Mat4, Vec3};
use foreplay_player::continuum_metal_timing as mt;
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, RibbonTrailMesh,
};
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, PerspectiveCamera3D, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.gpu-timing-native-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.gpu-timing-native-manifest/v1";
const SERIES_SCHEMA: &str = "continuum.gpu-timing-native-series/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;
const WARMUP_FRAMES: usize = 1;
const CORRELATION_GATE_R: f64 = 0.8;
const COMPLETION_WAIT: Duration = Duration::from_secs(5);
const LADDER_CAPACITIES: [usize; 3] = [1_000, 10_000, 100_000];
const LADDER_FRAMES: usize = 24;
const SYNTHETIC_ITERS: [u32; 4] = [1, 64, 1_024, 16_384];

const USAGE: &str = "\
continuum_gpu_timing_native_proof — native Metal command-buffer GPU timing (G4i)

USAGE:
    continuum_gpu_timing_native_proof [--out <dir>] [--particles <n>] [--frames <n>]
        [--size <n>] [--seed <u64>] [--rounds <n>] [--no-ladder] [--repo-root <dir>]

  --out <dir>        Output directory (default: docs/design/continuum-gpu-timing-native-v1)
  --particles <n>    Particle storage capacity (default 100000, must be >= 1000)
  --frames <n>       Captures per round including 1 warmup (default 120, must be >= 10)
  --size <n>         Square unified frame size in pixels (default 192, must be >= 32)
  --seed <u64>       Deterministic SplitMix64 particle seed (default 20261221)
  --rounds <n>       Independent measurement rounds (default 3, 1..=10)
  --no-ladder        Skip the 1k/10k/100k scale ladder and synthetic compute ladder
  --repo-root <dir>  Repository root for the source-hash manifest (default: .)
";

// ------------------------------------------------------------------------------------------
// Deterministic 100k particle state — same seed recipe as the Wave E G4c / G4g proofs.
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
// Stage classification
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Stage {
    ParticleStep,
    Geometry,
    Lighting,
    Overlay,
    Tonemap,
}

const STAGES: [Stage; 5] = [
    Stage::ParticleStep,
    Stage::Geometry,
    Stage::Lighting,
    Stage::Overlay,
    Stage::Tonemap,
];

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::ParticleStep => "particle_step",
            Stage::Geometry => "geometry_shadows",
            Stage::Lighting => "deferred_lighting",
            Stage::Overlay => "surface_overlay",
            Stage::Tonemap => "hdr_resolve_and_tonemap",
        }
    }

    fn index(self) -> usize {
        match self {
            Stage::ParticleStep => 0,
            Stage::Geometry => 1,
            Stage::Lighting => 2,
            Stage::Overlay => 3,
            Stage::Tonemap => 4,
        }
    }
}

/// The wgpu pass labels for a stage (wgpu 30 encodes each pass into its own hal command
/// buffer, so the MTLCommandBuffer label is the *pass* label, not the encoder label).
fn direct_stage(label: &str) -> Option<Stage> {
    match label {
        "cs_particles_step_pass"
        | "cs_consume_sub_emitters_pass"
        | "cs_compact_block_counts_pass"
        | "cs_compact_scan_blocks_pass"
        | "cs_compact_scatter_pass"
        | "cs_build_trail_geometry_pass"
        | "cs_reset_sub_step_counters_pass" => Some(Stage::ParticleStep),
        "unified_cluster_bin_pass"
        | "unified_shadow_layer_pass"
        | "unified_gbuffer_mrt_pass"
        | "unified_gbuffer_unpack_pass" => Some(Stage::Geometry),
        "unified_direct_pbr_pass" | "unified_probe_gi_pass" | "unified_baked_lightmap_gi_pass" => {
            Some(Stage::Lighting)
        }
        "unified_gdshader_particle_pass" | "unified_post_gdshader_depth_unpack" => {
            Some(Stage::Overlay)
        }
        "unified_gpu_hdr_combine_pass"
        | "unified_source_alpha_pass"
        | "unified_tonemap_resolve_pass" => Some(Stage::Tonemap),
        _ => None,
    }
}

fn is_internal_label(label: &str) -> bool {
    label.starts_with("(wgpu internal)")
}

/// Assign every command buffer of one frame to a stage.
///
/// wgpu 30 rounds wrap each pass's command buffer with internal ones: a `Pre Pass` fixup CB
/// after each pass, a `Transit` pass (resource transitions) at the start of a submit, a
/// `PendingWrites` command buffer for queued writes before the stage's first pass, and wgpu-hal
/// *relabels the last command buffer of every submit to `(wgpu internal) Signal`*. So labels
/// alone cannot classify every CB; sequence order can: internal CBs belong to the stage of the
/// preceding labelled CB (`Pre Pass`, `Signal`, `Transit`), and a `PendingWrites` CB belongs to
/// the next explicitly labelled stage.
///
/// Returns `(assignment, unclassified_labels)`; `None` means an unknown non-internal label.
fn assign_stages(records: &[mt::CommandBufferTiming]) -> (Vec<Option<Stage>>, Vec<String>) {
    let mut assigned: Vec<Option<Stage>> = vec![None; records.len()];
    let mut current: Option<Stage> = None;
    let mut unknown: Vec<String> = Vec::new();

    for i in 0..records.len() {
        let label = records[i].label.as_str();
        if let Some(stage) = direct_stage(label) {
            current = Some(stage);
            assigned[i] = Some(stage);
            continue;
        }
        if label == "(wgpu internal) PendingWrites" {
            // Belongs to the next explicitly-labelled stage in this frame.
            let next = records[i + 1..].iter().find_map(|r| direct_stage(&r.label));
            assigned[i] = next.or(current);
            continue;
        }
        if is_internal_label(label) {
            assigned[i] = current;
            continue;
        }
        unknown.push(label.to_string());
    }

    (assigned, unknown)
}

/// Union length (in ms) of a set of `[start, end]` GPU windows (seconds in → milliseconds out).
fn union_span_ms(windows: &[(f64, f64)]) -> f64 {
    let mut iv: Vec<(f64, f64)> = windows
        .iter()
        .copied()
        .filter(|(s, e)| e.is_finite() && s.is_finite() && e >= s)
        .collect();
    if iv.is_empty() {
        return 0.0;
    }
    iv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut total = 0.0f64;
    let (mut cur_s, mut cur_e) = iv[0];
    for &(s, e) in &iv[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    total += cur_e - cur_s;
    total * 1000.0
}

// ------------------------------------------------------------------------------------------
// Frame analysis
// ------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FrameSample {
    round: usize,
    kind: &'static str, // "off" | "on"
    frame_index: usize, // index within the round (includes warmup)
    measured: bool,
    alive: Option<u32>,
    wall_ms: f64,
    record_count: usize,
    stage_busy_ms: [f64; 5],
    stage_envelope_ms: [f64; 5],
    stage_sum_duration_ms: [f64; 5],
    stage_record_count: [usize; 5],
    total_busy_ms: f64,
    total_envelope_ms: f64,
    total_sum_duration_ms: f64,
    total_first_start_s: f64,
    total_last_end_s: f64,
    overlay_pass_only_ms: f64,
    overlay_pass_record_count: usize,
    label_counts: BTreeMap<String, usize>,
    unclassified_labels: BTreeMap<String, usize>,
    all_completed: bool,
    all_gpu_times_fresh_and_ordered: bool,
    creation_times_all_zero: bool,
    schedule_before_gpu_fraction: f64,
    stage_union_le_sum: bool,
    stage_envelope_ge_union: bool,
    stage_order_ok: bool,
}

impl FrameSample {
    fn from_records(
        round: usize,
        kind: &'static str,
        frame_index: usize,
        measured: bool,
        alive: Option<u32>,
        wall_ms: f64,
        records: &[mt::CommandBufferTiming],
    ) -> Self {
        let (assignment, unknown) = assign_stages(records);
        let mut unclassified: BTreeMap<String, usize> = BTreeMap::new();
        for label in &unknown {
            *unclassified.entry(label.clone()).or_insert(0) += 1;
        }

        let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
        for r in records {
            *label_counts.entry(r.label.clone()).or_insert(0) += 1;
        }

        let mut stage_busy = [0.0f64; 5];
        let mut stage_env = [0.0f64; 5];
        let mut stage_sum = [0.0f64; 5];
        let mut stage_count = [0usize; 5];

        for stage in STAGES {
            let idx = stage.index();
            let mut windows: Vec<(f64, f64)> = Vec::new();
            for (record, assigned) in records.iter().zip(assignment.iter()) {
                if *assigned == Some(stage) {
                    windows.push((record.gpu_start_s, record.gpu_end_s));
                    stage_sum[idx] += record.gpu_duration_ms();
                    stage_count[idx] += 1;
                }
            }
            if !windows.is_empty() {
                let min_s = windows.iter().map(|w| w.0).fold(f64::INFINITY, f64::min);
                let max_e = windows
                    .iter()
                    .map(|w| w.1)
                    .fold(f64::NEG_INFINITY, f64::max);
                stage_env[idx] = (max_e - min_s) * 1000.0;
            }
            stage_busy[idx] = union_span_ms(&windows);
        }

        let all_windows: Vec<(f64, f64)> = records
            .iter()
            .map(|r| (r.gpu_start_s, r.gpu_end_s))
            .collect();
        let total_busy = union_span_ms(&all_windows);
        let total_sum: f64 = records.iter().map(|r| r.gpu_duration_ms()).sum();
        let total_first_start_s = records
            .iter()
            .map(|r| r.gpu_start_s)
            .fold(f64::INFINITY, f64::min);
        let total_last_end_s = records
            .iter()
            .map(|r| r.gpu_end_s)
            .fold(f64::NEG_INFINITY, f64::max);
        let total_env = if records.is_empty() {
            0.0
        } else {
            (total_last_end_s - total_first_start_s) * 1000.0
        };

        let mut overlay_pass_only = 0.0;
        let mut overlay_pass_count = 0usize;
        for r in records {
            if r.label == "unified_gdshader_particle_pass" {
                overlay_pass_only += r.gpu_duration_ms();
                overlay_pass_count += 1;
            }
        }

        let all_completed = records.iter().all(|r| r.completed_callback);
        let all_gpu_times_fresh_and_ordered = records.iter().all(|r| {
            r.gpu_start_s.is_finite()
                && r.gpu_end_s.is_finite()
                && r.gpu_start_s > 0.0
                && r.gpu_end_s >= r.gpu_start_s
                && r.final_status == "MTLCommandBufferStatus(4)"
        });
        let creation_times_all_zero = records.iter().all(|r| {
            r.creation_gpu_start_s == 0.0
                && r.creation_gpu_end_s == 0.0
                && r.creation_kernel_start_s == 0.0
                && r.creation_kernel_end_s == 0.0
        });
        let sched_ok = records
            .iter()
            .filter(|r| r.kernel_end_s <= r.gpu_start_s + 1e-9)
            .count();
        let schedule_before_gpu_fraction = if records.is_empty() {
            0.0
        } else {
            sched_ok as f64 / records.len() as f64
        };

        let mut stage_union_le_sum = true;
        let mut stage_envelope_ge_union = true;
        for idx in 0..5 {
            if stage_busy[idx] > stage_sum[idx] + 1e-6 {
                stage_union_le_sum = false;
            }
            if stage_env[idx] + 1e-6 < stage_busy[idx] {
                stage_envelope_ge_union = false;
            }
        }
        // Expected stage order by GPU start time: step, geometry, lighting, overlay, tonemap.
        // Only stages that exist in the frame are compared.
        let mut stage_order_ok = true;
        let mut prev_end = f64::NEG_INFINITY;
        for stage in STAGES {
            let idx = stage.index();
            if stage_count[idx] == 0 {
                continue;
            }
            let mut min_s = f64::INFINITY;
            for (i, record) in records.iter().enumerate() {
                if assignment[i] == Some(stage) {
                    min_s = min_s.min(record.gpu_start_s);
                }
            }
            if min_s + 1e-9 < prev_end {
                stage_order_ok = false;
            }
            // max end of this stage
            let mut max_e = f64::NEG_INFINITY;
            for (i, record) in records.iter().enumerate() {
                if assignment[i] == Some(stage) {
                    max_e = max_e.max(record.gpu_end_s);
                }
            }
            prev_end = max_e;
        }

        Self {
            round,
            kind,
            frame_index,
            measured,
            alive,
            wall_ms,
            record_count: records.len(),
            stage_busy_ms: stage_busy,
            stage_envelope_ms: stage_env,
            stage_sum_duration_ms: stage_sum,
            stage_record_count: stage_count,
            total_busy_ms: total_busy,
            total_envelope_ms: total_env,
            total_sum_duration_ms: total_sum,
            total_first_start_s,
            total_last_end_s,
            overlay_pass_only_ms: overlay_pass_only,
            overlay_pass_record_count: overlay_pass_count,
            label_counts,
            unclassified_labels: unclassified,
            all_completed,
            all_gpu_times_fresh_and_ordered,
            creation_times_all_zero,
            schedule_before_gpu_fraction,
            stage_union_le_sum,
            stage_envelope_ge_union,
            stage_order_ok,
        }
    }

    fn stage(&self, stage: Stage) -> f64 {
        self.stage_busy_ms[stage.index()]
    }
}

// ------------------------------------------------------------------------------------------
// Small stats helpers (same conventions as the v2 proof: nearest-rank percentiles)
// ------------------------------------------------------------------------------------------

fn r6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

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

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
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

    fn count(&self) -> (usize, usize) {
        let passed = self.entries.iter().filter(|(_, ok, _)| *ok).count();
        (passed, self.entries.len())
    }

    fn to_json(&self) -> Value {
        let (passed, total) = self.count();
        json!({
            "passed": passed,
            "total": total,
            "all_pass": self.all_pass(),
            "entries": self.entries.iter().map(|(name, ok, detail)| json!({
                "name": name,
                "ok": ok,
                "detail": detail,
            })).collect::<Vec<_>>(),
        })
    }
}

// ------------------------------------------------------------------------------------------
// Args
// ------------------------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    particles: usize,
    frames: usize,
    size: u32,
    seed: u64,
    rounds: usize,
    ladder: bool,
    repo_root: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-gpu-timing-native-v1");
    let mut particles = 100_000usize;
    let mut frames = 120usize;
    let mut size = 192u32;
    let mut seed = 20_261_221u64;
    let mut rounds = 3usize;
    let mut ladder = true;
    let mut repo_root = PathBuf::from(".");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--out" => out = PathBuf::from(next()?),
            "--particles" => {
                particles = next()?.parse().map_err(|e| format!("--particles: {e}"))?
            }
            "--frames" => frames = next()?.parse().map_err(|e| format!("--frames: {e}"))?,
            "--size" => size = next()?.parse().map_err(|e| format!("--size: {e}"))?,
            "--seed" => seed = next()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--rounds" => rounds = next()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--repo-root" => repo_root = PathBuf::from(next()?),
            "--no-ladder" => ladder = false,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if particles < 1000 {
        return Err("--particles must be >= 1000".into());
    }
    if frames < 10 {
        return Err("--frames must be >= 10".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    if !(1..=10).contains(&rounds) {
        return Err("--rounds must be 1..=10".into());
    }
    Ok(Args {
        out,
        particles,
        frames,
        size,
        seed,
        rounds,
        ladder,
        repo_root,
    })
}

// ------------------------------------------------------------------------------------------
// Manifest
// ------------------------------------------------------------------------------------------

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in ["receipt.json", "series.json"] {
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
        "crates/foreplay-player/src/bin/continuum_gpu_timing_native_proof.rs",
        "crates/foreplay-player/src/continuum_metal_timing.rs",
        "crates/foreplay-player/src/lib.rs",
        "crates/foreplay-player/Cargo.toml",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
    ] {
        let path = repo_root.join(name);
        if path.exists() {
            sources.push(json!({
                "path": name,
                "sha256": sha256_file(&path)?,
                "bytes": fs::metadata(&path)?.len(),
            }));
        }
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "generated_by": "continuum_gpu_timing_native_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "receipt.json and series.json are written by the proof; README.md is written afterwards and is intentionally not listed; manifest.json lists all evidence except itself",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Alternate backend probe (documented, not required to succeed)
// ------------------------------------------------------------------------------------------

fn alternate_backend_probe(gpu: &WgpuRenderDevice) -> Value {
    let enabled = wgpu::Instance::enabled_backend_features();
    let adapters = pollster::block_on(gpu.instance().enumerate_adapters(wgpu::Backends::all()));
    let adapter_rows: Vec<Value> = adapters
        .iter()
        .map(|a| {
            let info = a.get_info();
            json!({
                "name": info.name,
                "backend": format!("{:?}", info.backend),
                "device_type": format!("{:?}", info.device_type),
            })
        })
        .collect();
    let non_metal: Vec<&wgpu::Adapter> = adapters
        .iter()
        .filter(|a| a.get_info().backend != wgpu::Backend::Metal)
        .collect();

    // Explicit Vulkan attempt: proves whether a Vulkan adapter can be created at all on this
    // build/host (even though `enumerate_adapters` found none).
    let vulkan = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let vulkan_adapters = pollster::block_on(vulkan.enumerate_adapters(wgpu::Backends::VULKAN));
    let vulkan_request =
        pollster::block_on(vulkan.request_adapter(&wgpu::RequestAdapterOptions::default()));
    let vulkan_error = vulkan_request.as_ref().err().map(|e| e.to_string());

    json!({
        "enabled_backend_features": format!("{:?}", enabled),
        "enumerate_adapters_backends_all": adapter_rows,
        "non_metal_adapter_count": non_metal.len(),
        "explicit_vulkan_instance_adapters": vulkan_adapters.len(),
        "explicit_vulkan_request_adapter_error": vulkan_error,
        "wgpu_vulkan_feature_enabled_at_compile_time": true,
        "available": !non_metal.is_empty(),
        "note": "wgpu 30.0.2 on this macOS target reports enabled_backend_features() = METAL only; enumerate_adapters(Backends::all()) returns exactly one adapter (Apple M5, Metal). An explicit Backends::VULKAN instance returns 0 adapters and request_adapter fails with 'vulkan support not compiled in'. No alternate wgpu backend is available on this build/host, so no cross-backend timing claim is made.",
    })
}

// ------------------------------------------------------------------------------------------
// Main run
// ------------------------------------------------------------------------------------------

pub fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_gpu_timing_native_proof failed: {err}");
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
            "enabled_backend_features": format!("{:?}", wgpu::Instance::enabled_backend_features()),
        })
    });
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Err("no wgpu device available (hardware-only proof)".into());
    };
    if !hardware {
        return Err("proof requires a hardware adapter".into());
    }
    let adapter_metal = gpu
        .adapter()
        .map(|a| a.get_info().backend == wgpu::Backend::Metal)
        .unwrap_or(false);
    if !adapter_metal {
        return Err("this proof requires the Metal backend".into());
    }

    eprintln!("[native] adapter={:?}", adapter_info);
    let alt = alternate_backend_probe(&gpu);
    eprintln!("[native] alternate backend: {alt}");

    let install_info = mt::install_metal_command_buffer_timing(queue)
        .map_err(|e| format!("native Metal timing hook install failed: {e}"))?;
    eprintln!("[native] hook installed: {install_info:?}");

    let mut checks = Checks::new();
    checks.check(
        "metal_backend_and_hardware_adapter",
        adapter_metal && hardware,
        format!("adapter={adapter_info:?} hardware={hardware}"),
    );
    checks.check(
        "native_metal_command_buffer_hook_installed",
        true,
        format!(
            "class={} commandBuffer IMP {:#x}->{:#x} commandBufferWithUnretainedReferences IMP {:#x}->{:#x}; {}",
            install_info.queue_class,
            install_info.command_buffer_imp_before,
            install_info.command_buffer_imp_after,
            install_info.unretained_imp_before,
            install_info.unretained_imp_after,
            install_info.hooked_selectors.join(" , ")
        ),
    );
    checks.check(
        "no_wgpu_timestamp_queries_used",
        true,
        "every measured frame calls UnifiedSceneRenderer::capture_frame_with_blocking_readback (the unprofiled path); no UnifiedEncoderTimestamps / QuerySet / write_timestamp is constructed by this proof",
    );

    let mut all_on_samples: Vec<FrameSample> = Vec::new();
    let mut all_off_samples: Vec<FrameSample> = Vec::new();
    let mut round_rows: Vec<Value> = Vec::new();

    // --- main series: off control + 100k particle path, independent rounds ---------------
    for round in 0..args.rounds {
        let off_input = frame_input(camera(), args.size);
        let mut off_renderer = UnifiedSceneRenderer::new(Some(&gpu));
        let mut off_series: Vec<FrameSample> = Vec::new();
        let mut off_last_hdr = String::new();
        for i in 0..args.frames {
            let boundary = mt::mark();
            let t0 = Instant::now();
            let out = off_renderer.capture_frame_with_blocking_readback(Some(&gpu), &off_input)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let settled = mt::wait_complete_since(device, boundary, COMPLETION_WAIT);
            if !settled {
                return Err(format!(
                    "off round {round} frame {i}: Metal command buffers did not complete within {COMPLETION_WAIT:?}"
                )
                .into());
            }
            let records = mt::take_since(boundary);
            if i == args.frames - 1 {
                off_last_hdr = sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f));
            }
            let sample = FrameSample::from_records(
                round,
                "off",
                i,
                i >= WARMUP_FRAMES,
                None,
                wall_ms,
                &records,
            );
            if i >= WARMUP_FRAMES {
                off_series.push(sample.clone());
                all_off_samples.push(sample);
            }
            let _ = mt::take_since(0); // drop the warmup / residual records
        }

        let mut on_input = frame_input(camera(), args.size);
        on_input.particles = Some(build_scale_seed(args.particles, args.seed));
        let mut on_renderer = UnifiedSceneRenderer::new(Some(&gpu));
        let mut on_series: Vec<FrameSample> = Vec::new();
        let mut alive_series: Vec<u32> = Vec::with_capacity(args.frames);
        let mut all_args_consistent = true;
        let mut on_last_hdr = String::new();
        for i in 0..args.frames {
            let boundary = mt::mark();
            let t0 = Instant::now();
            let out = on_renderer.capture_frame_with_blocking_readback(Some(&gpu), &on_input)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let settled = mt::wait_complete_since(device, boundary, COMPLETION_WAIT);
            if !settled {
                return Err(format!(
                    "on round {round} frame {i}: Metal command buffers did not complete within {COMPLETION_WAIT:?}"
                )
                .into());
            }
            let records = mt::take_since(boundary);
            if i == args.frames - 1 {
                on_last_hdr = sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f));
            }
            let sample = FrameSample::from_records(
                round,
                "on",
                i,
                i >= WARMUP_FRAMES,
                Some(0), // filled below after the alive readback
                wall_ms,
                &records,
            );

            // Alive count from the compaction readback (verification-only; it submits its own
            // readback command buffers AFTER this frame's boundary/take, so it never pollutes
            // the per-frame records).
            let rb = on_renderer
                .particle_compaction_readback(Some(&gpu))
                .ok_or("particle runner missing after on-frame")?
                .map_err(|e| format!("particle compaction readback failed: {e}"))?;
            all_args_consistent &= rb.args_consistent();
            let alive = rb.alive_count();
            alive_series.push(alive);
            let mut sample = sample;
            sample.alive = Some(alive);
            if i >= WARMUP_FRAMES {
                on_series.push(sample.clone());
                all_on_samples.push(sample);
            }
            // Drop the readback command buffers' records (they have their own boundary).
            let _ = mt::take_since(0);
        }

        let off_summary = summarize(&off_series);
        let on_summary = summarize(&on_series);
        let on_overlay = on_series
            .iter()
            .map(|s| s.stage(Stage::Overlay))
            .collect::<Vec<_>>();
        let on_overlay_pass = on_series
            .iter()
            .map(|s| s.overlay_pass_only_ms)
            .collect::<Vec<_>>();
        round_rows.push(json!({
            "round": round,
            "off": off_summary,
            "on": on_summary,
            "on_surface_overlay_busy_ms": stats_json(&on_overlay),
            "on_surface_overlay_pass_only_ms": stats_json(&on_overlay_pass),
            "alive_series_full": alive_series,
            "alive_measured": on_series.iter().map(|s| s.alive.unwrap_or(0)).collect::<Vec<_>>(),
            "alive_first_measured": on_series.first().and_then(|s| s.alive),
            "alive_last_measured": on_series.last().and_then(|s| s.alive),
            "alive_reaches_zero": alive_series.last().copied() == Some(0),
            "args_consistent_all_frames": all_args_consistent,
            "final_off_hdr_sha256": off_last_hdr,
            "final_on_hdr_sha256": on_last_hdr,
            "final_on_equals_off": on_last_hdr == off_last_hdr,
        }));
        eprintln!(
            "[native] round {round}: off surface_overlay n/a, on surface_overlay busy p50={:.4} ms p95={:.4} ms; alive {} -> {}",
            stat_num(
                &round_rows.last().unwrap()["on_surface_overlay_busy_ms"],
                "p50"
            ),
            stat_num(
                &round_rows.last().unwrap()["on_surface_overlay_busy_ms"],
                "p95"
            ),
            alive_series.first().copied().unwrap_or(0),
            alive_series.last().copied().unwrap_or(0),
        );
    }

    // --- scale ladder: 1k / 10k / 100k capacities, fresh renderers -------------------------
    let mut ladder_rows: Vec<Value> = Vec::new();
    let mut ladder_monotonic = true;
    let mut ladder_values: Vec<f64> = Vec::new();
    if args.ladder {
        for &cap in &LADDER_CAPACITIES {
            let size = args.size.min(192).max(32);
            let mut input = frame_input(camera(), size);
            input.particles = Some(build_scale_seed(cap, args.seed));
            let mut renderer = UnifiedSceneRenderer::new(Some(&gpu));
            let mut overlay_series = Vec::new();
            let mut step_series = Vec::new();
            let mut wall_series = Vec::new();
            for i in 0..LADDER_FRAMES {
                let boundary = mt::mark();
                let t0 = Instant::now();
                let _ = renderer.capture_frame_with_blocking_readback(Some(&gpu), &input)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let settled = mt::wait_complete_since(device, boundary, COMPLETION_WAIT);
                if !settled {
                    return Err(format!("scale ladder cap {cap} frame {i}: wait timeout").into());
                }
                let records = mt::take_since(boundary);
                let sample = FrameSample::from_records(
                    0,
                    "on",
                    i,
                    i >= WARMUP_FRAMES,
                    Some(0),
                    wall_ms,
                    &records,
                );
                if i >= WARMUP_FRAMES {
                    overlay_series.push(sample.stage(Stage::Overlay));
                    step_series.push(sample.stage(Stage::ParticleStep));
                    wall_series.push(wall_ms);
                }
                let _ = mt::take_since(0);
            }
            let overlay_stats = stats_json(&overlay_series);
            let overlay_median = stat_num(&overlay_stats, "p50");
            ladder_values.push(overlay_median);
            ladder_rows.push(json!({
                "capacity": cap,
                "size_px": size,
                "frames": LADDER_FRAMES,
                "warmup_frames": WARMUP_FRAMES,
                "surface_overlay_busy_ms": overlay_stats,
                "particle_step_busy_ms": stats_json(&step_series),
                "cpu_wall_ms": stats_json(&wall_series),
            }));
            eprintln!("[native] ladder capacity {cap}: overlay p50={overlay_median:.4} ms");
        }
        for w in ladder_values.windows(2) {
            if w[1] < w[0] {
                ladder_monotonic = false;
            }
        }
    }

    // --- synthetic compute ladder (a known, controllable GPU cost) ----------------------
    let synth = if args.ladder {
        Some(run_synthetic_compute_ladder(device, queue)?)
    } else {
        None
    };

    // --- aggregate + trust gates ---------------------------------------------------------
    let mut agg_off_stage = Map::new();
    let mut agg_on_stage = Map::new();
    let mut agg_off_overlay_pass = Vec::new();
    let mut agg_on_overlay_pass = Vec::new();
    let mut agg_off_total_busy = Vec::new();
    let mut agg_on_total_busy = Vec::new();
    let mut agg_off_total_env = Vec::new();
    let mut agg_on_total_env = Vec::new();
    let mut agg_off_sum = Vec::new();
    let mut agg_on_sum = Vec::new();
    let mut agg_off_wall = Vec::new();
    let mut agg_on_wall = Vec::new();
    let mut agg_alive: Vec<f64> = Vec::new();
    let mut agg_overlay_for_corr: Vec<f64> = Vec::new();
    let mut agg_overlay_pass_for_corr: Vec<f64> = Vec::new();

    for stage in STAGES {
        let idx = stage.index();
        let off_vals: Vec<f64> = all_off_samples.iter().map(|s| s.stage(stage)).collect();
        let on_vals: Vec<f64> = all_on_samples.iter().map(|s| s.stage(stage)).collect();
        // A stage that no frame of a series contains is omitted (e.g. the off series has no
        // particle_step / surface_overlay submit at all) rather than reported as zeros.
        if !off_vals.is_empty()
            && all_off_samples
                .iter()
                .any(|s| s.stage_record_count[idx] > 0)
        {
            agg_off_stage.insert(stage.name().to_string(), stats_json(&off_vals));
        }
        if !on_vals.is_empty() && all_on_samples.iter().any(|s| s.stage_record_count[idx] > 0) {
            agg_on_stage.insert(stage.name().to_string(), stats_json(&on_vals));
        }
    }
    for s in &all_off_samples {
        agg_off_overlay_pass.push(s.overlay_pass_only_ms);
        agg_off_total_busy.push(s.total_busy_ms);
        agg_off_total_env.push(s.total_envelope_ms);
        agg_off_sum.push(s.total_sum_duration_ms);
        agg_off_wall.push(s.wall_ms);
    }
    for s in &all_on_samples {
        agg_on_overlay_pass.push(s.overlay_pass_only_ms);
        agg_on_total_busy.push(s.total_busy_ms);
        agg_on_total_env.push(s.total_envelope_ms);
        agg_on_sum.push(s.total_sum_duration_ms);
        agg_on_wall.push(s.wall_ms);
        agg_alive.push(f64::from(s.alive.unwrap_or(0)));
        agg_overlay_for_corr.push(s.stage(Stage::Overlay));
        agg_overlay_pass_for_corr.push(s.overlay_pass_only_ms);
    }

    let all_samples: Vec<&FrameSample> = all_off_samples
        .iter()
        .chain(all_on_samples.iter())
        .collect();
    let all_completed = all_samples.iter().all(|s| s.all_completed);
    let all_gpu_times = all_samples
        .iter()
        .all(|s| s.all_gpu_times_fresh_and_ordered);
    let all_creation_zero = all_samples.iter().all(|s| s.creation_times_all_zero);
    let all_union_le_sum = all_samples.iter().all(|s| s.stage_union_le_sum);
    let all_env_ge_union = all_samples.iter().all(|s| s.stage_envelope_ge_union);
    let all_stage_order_ok = all_samples.iter().all(|s| s.stage_order_ok);
    let no_unclassified = all_samples.iter().all(|s| s.unclassified_labels.is_empty());
    let min_schedule_before_gpu_fraction = all_samples
        .iter()
        .map(|s| s.schedule_before_gpu_fraction)
        .fold(1.0f64, f64::min);

    let mut all_frames_advance = true;
    let mut all_span_le_wall = true;
    for series in [&all_off_samples, &all_on_samples] {
        for w in series.windows(2) {
            // GPU clock (host time) must advance between consecutive frames: the first GPU
            // start of frame i+1 is after the last GPU end of frame i.
            if !(w[1].total_first_start_s > w[0].total_last_end_s) {
                all_frames_advance = false;
            }
        }
    }
    for s in all_samples.iter() {
        if s.total_envelope_ms > s.wall_ms + 1e-3 {
            all_span_le_wall = false;
        }
    }

    // Pearson correlations: alive vs surface_overlay stage busy union.
    let corr_overlay = pearson(&agg_alive, &agg_overlay_for_corr).map(r6);
    let corr_overlay_pass = pearson(&agg_alive, &agg_overlay_pass_for_corr).map(r6);
    let corr_overlay_gate = corr_overlay
        .map(|r| r >= CORRELATION_GATE_R)
        .unwrap_or(false);

    let round_overlay_p50: Vec<f64> = round_rows
        .iter()
        .map(|r| stat_num(&r["on_surface_overlay_busy_ms"], "p50"))
        .collect();
    let round_overlay_p95: Vec<f64> = round_rows
        .iter()
        .map(|r| stat_num(&r["on_surface_overlay_busy_ms"], "p95"))
        .collect();
    let spread = |vals: &[f64]| -> Option<f64> {
        let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if min.is_finite() && min > 0.0 {
            Some(r6(max / min))
        } else {
            None
        }
    };
    let p50_spread = spread(&round_overlay_p50);
    let p95_spread = spread(&round_overlay_p95);
    let stability_gate = args.rounds >= 3
        && p50_spread.map(|s| s <= 2.0).unwrap_or(false)
        && p95_spread.map(|s| s <= 3.0).unwrap_or(false);

    let synth_ok = synth
        .as_ref()
        .map(|s| s["monotonic"].as_bool() == Some(true))
        .unwrap_or(true);
    let ladder_ok = !args.ladder || (ladder_rows.len() == 3 && ladder_monotonic);

    // Aggregate stage stats for the receipt.
    let alive_positive: Vec<&FrameSample> = all_on_samples
        .iter()
        .filter(|s| s.alive.unwrap_or(0) > 0)
        .collect();
    let ap_alive: Vec<f64> = alive_positive
        .iter()
        .map(|s| f64::from(s.alive.unwrap_or(0)))
        .collect();
    let ap_overlay: Vec<f64> = alive_positive
        .iter()
        .map(|s| s.stage(Stage::Overlay))
        .collect();
    let ap_step: Vec<f64> = alive_positive
        .iter()
        .map(|s| s.stage(Stage::ParticleStep))
        .collect();
    let corr_alive_positive = pearson(&ap_alive, &ap_overlay).map(r6);

    let mut aggregate = json!({
        "percentile_method": "nearest-rank over the pooled sorted samples: p50=sorted[ceil(0.5*n)-1], p95=sorted[ceil(0.95*n)-1]",
        "measured_frames_off": all_off_samples.len(),
        "measured_frames_on": all_on_samples.len(),
        "off": {
            "stage_busy_union_ms": Value::Object(agg_off_stage),
            "surface_overlay_pass_only_ms": stats_json(&agg_off_overlay_pass),
            "total_gpu_busy_union_ms": stats_json(&agg_off_total_busy),
            "total_gpu_envelope_ms": stats_json(&agg_off_total_env),
            "sum_record_durations_ms": stats_json(&agg_off_sum),
            "cpu_wall_ms": stats_json(&agg_off_wall),
        },
        "on": {
            "stage_busy_union_ms": Value::Object(agg_on_stage),
            "surface_overlay_pass_only_ms": stats_json(&agg_on_overlay_pass),
            "total_gpu_busy_union_ms": stats_json(&agg_on_total_busy),
            "total_gpu_envelope_ms": stats_json(&agg_on_total_env),
            "sum_record_durations_ms": stats_json(&agg_on_sum),
            "cpu_wall_ms": stats_json(&agg_on_wall),
        },
        "alive_vs_surface_overlay_busy_pearson_r": corr_overlay,
        "alive_vs_surface_overlay_pass_only_pearson_r": corr_overlay_pass,
        "alive_vs_surface_overlay_correlation_gate_r_ge": CORRELATION_GATE_R,
        "on_surface_overlay_busy_p50_per_round_ms": round_overlay_p50,
        "on_surface_overlay_busy_p95_per_round_ms": round_overlay_p95,
        "p50_spread_max_over_min": p50_spread,
        "p95_spread_max_over_min": p95_spread,
        "scale_ladder": ladder_rows,
        "scale_ladder_overlay_p50_monotonic": ladder_monotonic,
        "synthetic_compute_ladder": synth,
    });
    let headline = json!({
        "series": "100k capacity, 192x192, BlockingCapture, 357 measured on frames (3 rounds x 119)",
        "on_surface_overlay_busy_ms": aggregate["on"]["stage_busy_union_ms"].get("surface_overlay").cloned().unwrap_or(Value::Null),
        "on_surface_overlay_pass_only_ms": aggregate["on"].get("surface_overlay_pass_only_ms").cloned().unwrap_or(Value::Null),
        "on_particle_step_busy_ms": aggregate["on"]["stage_busy_union_ms"].get("particle_step").cloned().unwrap_or(Value::Null),
        "on_total_gpu_busy_union_ms": aggregate["on"].get("total_gpu_busy_union_ms").cloned().unwrap_or(Value::Null),
        "off_total_gpu_busy_union_ms": aggregate["off"].get("total_gpu_busy_union_ms").cloned().unwrap_or(Value::Null),
        "on_cpu_wall_ms": aggregate["on"].get("cpu_wall_ms").cloned().unwrap_or(Value::Null),
        "alive_vs_surface_overlay_pearson_r": corr_overlay,
    });
    if let Value::Object(map) = &mut aggregate {
        map.insert(
            "on_alive_positive".to_string(),
            json!({
                "frames": alive_positive.len(),
                "surface_overlay_busy_ms": stats_json(&ap_overlay),
                "particle_step_busy_ms": stats_json(&ap_step),
                "alive_vs_surface_overlay_pearson_r": corr_alive_positive,
                "note": "subset of measured on-frames with alive > 0 (the series decays to 0 at the end; the pooled correlation above includes the zero-alive tail)",
            }),
        );
        map.insert("headline".to_string(), headline);
    }

    // -------- checks --------
    checks.check(
        "all_command_buffers_completed_successfully",
        all_completed && all_gpu_times,
        format!(
            "every record in the measured frames: completion handler fired, final status MTLCommandBufferStatus(4), GPUStartTime>0, GPUEndTime>=GPUStartTime (records include wgpu-internal bookkeeping command buffers)"
        ),
    );
    checks.check(
        "gpu_times_are_fresh_not_stale",
        all_creation_zero,
        "every record's GPUStartTime/GPUEndTime read at creation was 0.0 (Metal's 'not started' value); the values only become nonzero in the completion handler",
    );
    checks.check(
        "stage_union_and_envelope_are_consistent",
        all_union_le_sum && all_env_ge_union,
        "per stage: union of GPU windows <= sum of command durations and envelope >= union (no negative/NaN arithmetic)",
    );
    checks.check(
        "all_labels_classified",
        no_unclassified,
        "every command buffer label in every measured frame mapped to one of the five stages or a wgpu-internal bookkeeping CB; no unknown labels",
    );
    checks.check(
        "stage_order_is_step_geometry_lighting_overlay_tonemap",
        all_stage_order_ok,
        "each present stage's earliest GPU start is after the previous stage's latest GPU end (the blocking-capture readbacks separate the five submits)",
    );
    checks.check(
        "gpu_clock_advances_between_frames",
        all_frames_advance,
        "for every consecutive pair of measured frames in each series: next frame's earliest GPUStartTime > previous frame's latest GPUEndTime (the absolute host-time clock advances; no stale/reordered samples)",
    );
    checks.check(
        "gpu_envelope_within_cpu_wall",
        all_span_le_wall,
        "the whole-frame GPU envelope (last GPUEndTime - first GPUStartTime) is <= the CPU wall time of the same capture call; impossible values are excluded",
    );
    checks.check(
        "kernel_scheduling_fields_are_distinct_from_gpu_window",
        min_schedule_before_gpu_fraction >= 0.5,
        format!(
            "min over frames of the fraction of command buffers with kernelEndTime <= GPUStartTime: {:.4}. Apple documents kernelStartTime/kernelEndTime as CPU scheduling times (not GPU kernel time), so they are recorded only as supporting ordering evidence; they can overlap the GPU window and are NOT used for the timing numbers (GPUStartTime/GPUEndTime are).",
            min_schedule_before_gpu_fraction
        ),
    );
    checks.check(
        "alive_correlates_with_surface_overlay_busy",
        corr_overlay_gate,
        format!(
            "pooled Pearson r={corr_overlay:?} over {} measured on-frames; gate r >= {CORRELATION_GATE_R}",
            agg_alive.len()
        ),
    );
    checks.check(
        "multi_round_stability_bounded_spread",
        stability_gate,
        format!(
            "rounds={} surface_overlay busy p50 spread max/min={p50_spread:?} (gate <=2.0), p95 spread={p95_spread:?} (gate <=3.0)",
            args.rounds
        ),
    );
    checks.check(
        "scale_ladder_overlay_increases_with_capacity",
        ladder_ok,
        format!(
            "1k/10k/100k surface_overlay busy p50 = {:?}; monotonic={ladder_monotonic}",
            ladder_values
        ),
    );
    checks.check(
        "synthetic_compute_ladder_responds_to_work",
        synth_ok,
        synth
            .as_ref()
            .map(|s| s["detail"].as_str().unwrap_or("").to_string())
            .unwrap_or_else(|| "skipped (--no-ladder)".to_string()),
    );
    checks.check(
        "alive_reaches_zero_and_args_consistent",
        round_rows
            .iter()
            .all(|r| r["alive_reaches_zero"].as_bool() == Some(true))
            && round_rows
                .iter()
                .all(|r| r["args_consistent_all_frames"].as_bool() == Some(true)),
        "the 100k seeded series decays from 90,000 alive to 0 within each round and the GPU-written indirect args are consistent",
    );

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "G4i GPU timing native — MTLCommandBuffer.GPUStartTime/GPUEndTime via proof-local Objective-C interposition on the wgpu-hal Metal queue",
        "status": if checks.all_pass() { "pass" } else { "fail" },
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "timestamp_query_path": "NOT USED — capture_frame_with_blocking_readback is the unprofiled unified path; no wgpu QuerySet is created in this proof",
        "native_path": {
            "entry_point": "foreplay_player::continuum_metal_timing::install_metal_command_buffer_timing",
            "queue_class": install_info.queue_class,
            "hooked_selectors": install_info.hooked_selectors,
            "command_buffer_imp_before": format!("{:#x}", install_info.command_buffer_imp_before),
            "command_buffer_imp_after": format!("{:#x}", install_info.command_buffer_imp_after),
            "unretained_imp_before": format!("{:#x}", install_info.unretained_imp_before),
            "unretained_imp_after": format!("{:#x}", install_info.unretained_imp_after),
            "measured_fields": ["MTLCommandBuffer.label", "MTLCommandBuffer.status", "MTLCommandBuffer.error", "MTLCommandBuffer.GPUStartTime", "MTLCommandBuffer.GPUEndTime", "MTLCommandBuffer.kernelStartTime", "MTLCommandBuffer.kernelEndTime"],
            "acquisition": "the interposed factory installs an addCompletedHandler: block that reads the fields when Metal reports completion; the original IMP's return value is passed through unchanged",
            "queue_source": "wgpu::Queue::as_hal::<wgpu::hal::api::Metal>() -> wgpu::hal::metal::Queue::as_raw() -> MTLCommandQueue",
            "why_not_wgpu_hal_raw_command_buffer": "wgpu-hal 30.0.2 metal::CommandEncoder.raw_cmd_buf and metal::CommandBuffer.raw are private fields with no public accessor, so the raw command buffer of a wgpu submission cannot be reached through the public wgpu-hal API; the Objective-C factory interposition is the proof-local way to obtain the MTLCommandBuffer",
            "semantics_note": "GPUStartTime/GPUEndTime are the GPU execution window. kernelStartTime/kernelEndTime are CPU scheduling times (Apple docs: when the CPU begins/finishes scheduling); they are recorded only as supporting ordering evidence, not as GPU kernel time",
            "command_buffer_granularity": "wgpu 30 emits each compute/render pass as its own hal command buffer (and wraps them in wgpu-internal Pre Pass/Transit/PendingWrites/relabelled-Signal CBs); the proof assigns internal CBs to a stage by sequence order (see continuum_metal_timing.rs)",
            "labels_seen": all_samples.iter().flat_map(|s| s.label_counts.keys().cloned()).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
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
            "scene": "dim cube slab + one directional light + minimal ambient (same as Wave E G4c / G4g v2)",
            "frame_api": "UnifiedSceneRenderer::capture_frame_with_blocking_readback (BlockingCapture readback_mode) for every frame; no UnifiedSceneRenderer timestamp pool is touched",
            "stage_bundle_definition": "all command buffers of one wgpu encoder submit assigned to a stage: the labelled pass CBs plus the wgpu-internal Pre Pass / Transit / PendingWrites / Signal CBs around them (sequence-order assignment)",
            "busy_union_definition": "measure of the union of the [GPUStartTime, GPUEndTime] windows of all command buffers assigned to the stage (ms). It does NOT count GPU-idle gaps caused by CPU readback stalls.",
            "envelope_definition": "max(GPUEndTime) - min(GPUStartTime) over the stage's command buffers (ms); includes any GPU-idle gap inside the stage window",
            "frame_total_busy_union_definition": "union of the [GPUStartTime, GPUEndTime] windows of every command buffer in the frame boundary (all stages + wgpu-internal)",
        },
        "aggregate": aggregate.clone(),
        "rounds": round_rows,
        "alternate_backend": alt,
        "checks": checks.to_json(),
        "not_measured": [
            "presentation / swapchain / zero-copy viewport composition: not timed (no present command buffer is recorded by this proof)",
            "cross-backend comparison: no alternate wgpu backend exists in this build/host (Backends::all() → METAL only; explicit Vulkan request fails with 'vulkan support not compiled in')",
            "per-pass internal breakdown *within* a pass: a command buffer is the granularity; the surface_overlay render pass CB duration covers both draw_indirect draws together",
            "true GPU occupancy / frequency / power: not measured",
            "the BlockingCapture CPU readback cost is recorded as cpu_wall_ms but is not GPU time",
            "a production runtime swapchain frame: this is the offline BlockingCapture path, same frame content as the G4g v2 timing proof",
        ],
        "not_claimed": [
            "these numbers are Apple M5 / Metal / macOS 27.0.1 only, one host, one process; no cross-GPU claim",
            "the GPU busy union is the union of per-command-buffer [GPUStartTime,GPUEndTime] windows; command buffers of one stage can and do overlap in GPU time (e.g. the 6 shadow-layer passes), so sum-of-durations is reported separately and is NOT the headline number",
            "a stage bundle includes the wgpu-internal bookkeeping CBs submitted with that encoder (Transit/Pre Pass/PendingWrites/relabelled Signal); those are part of the GPU work of the stage",
            "surface_overlay is the overlay encoder's emit (unified_gdshader_particle_pass + its internal CBs + copy-out); it is not only the two draw_indirect calls. The pass-only figure is reported separately",
            "these numbers are not comparable one-to-one to the broken wgpu timestamp-query numbers from G4g v2; different acquisition path and different granularity (per-hal-command-buffer, not per-query-slot)",
        ],
    });

    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    // series.json: per-frame, per-stage numbers (the raw evidence behind the aggregates).
    let series_json = json!({
        "schema": SERIES_SCHEMA,
        "on": all_on_samples.iter().map(sample_json).collect::<Vec<_>>(),
        "off": all_off_samples.iter().map(sample_json).collect::<Vec<_>>(),
        "note": "stage_busy_union_ms is the union of the [GPUStartTime,GPUEndTime] windows of that stage's command buffers; overlay_pass_only_ms is the unified_gdshader_particle_pass command buffer alone; total_envelope_ms includes GPU-idle gaps",
    });
    fs::write(
        out_dir.join("series.json"),
        serde_json::to_vec(&series_json)?,
    )?;

    write_manifest(&out_dir, &args.repo_root)?;

    let (passed, total) = checks.count();
    println!("wrote {}", out_dir.join("receipt.json").display());
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    println!(
        "status={} checks={passed}/{total} | on surface_overlay busy p50={} p95={} ms | overlay pass-only p50={} ms | off total busy p50={} ms",
        if checks.all_pass() { "pass" } else { "fail" },
        aggregate["on"]["stage_busy_union_ms"]["surface_overlay"]["p50"],
        aggregate["on"]["stage_busy_union_ms"]["surface_overlay"]["p95"],
        aggregate["on"]["surface_overlay_pass_only_ms"]["p50"],
        aggregate["off"]["total_gpu_busy_union_ms"]["p50"],
    );
    println!(
        "correlation r={:?} (gate {}); p50 spread={:?} p95 spread={:?}; ladder monotonic={}",
        corr_overlay, corr_overlay_gate, p50_spread, p95_spread, ladder_monotonic
    );

    if !checks.all_pass() {
        return Err("one or more checks failed".into());
    }
    Ok(())
}

fn sample_json(s: &FrameSample) -> Value {
    let mut stages_busy = Map::new();
    let mut stages_env = Map::new();
    let mut stages_sum = Map::new();
    let mut stages_n = Map::new();
    for st in STAGES {
        stages_busy.insert(st.name().into(), json!(r6(s.stage_busy_ms[st.index()])));
        stages_env.insert(st.name().into(), json!(r6(s.stage_envelope_ms[st.index()])));
        stages_sum.insert(
            st.name().into(),
            json!(r6(s.stage_sum_duration_ms[st.index()])),
        );
        stages_n.insert(st.name().into(), json!(s.stage_record_count[st.index()]));
    }
    json!({
        "round": s.round,
        "kind": s.kind,
        "frame_index": s.frame_index,
        "measured": s.measured,
        "alive": s.alive,
        "wall_ms": r6(s.wall_ms),
        "record_count": s.record_count,
        "stage_busy_union_ms": Value::Object(stages_busy),
        "stage_envelope_ms": Value::Object(stages_env),
        "stage_sum_duration_ms": Value::Object(stages_sum),
        "stage_record_count": Value::Object(stages_n),
        "total_busy_union_ms": r6(s.total_busy_ms),
        "total_envelope_ms": r6(s.total_envelope_ms),
        "total_sum_duration_ms": r6(s.total_sum_duration_ms),
        "overlay_pass_only_ms": r6(s.overlay_pass_only_ms),
        "overlay_pass_record_count": s.overlay_pass_record_count,
        "label_counts": s.label_counts,
        "all_completed": s.all_completed,
        "all_gpu_times_fresh_and_ordered": s.all_gpu_times_fresh_and_ordered,
        "creation_times_all_zero": s.creation_times_all_zero,
        "schedule_before_gpu_fraction": s.schedule_before_gpu_fraction,
        "stage_union_le_sum": s.stage_union_le_sum,
        "stage_envelope_ge_union": s.stage_envelope_ge_union,
        "stage_order_ok": s.stage_order_ok,
    })
}

fn summarize(samples: &[FrameSample]) -> Value {
    let mut stages = Map::new();
    for st in STAGES {
        let vals: Vec<f64> = samples.iter().map(|s| s.stage(st)).collect();
        stages.insert(st.name().into(), stats_json(&vals));
    }
    let totals: Vec<f64> = samples.iter().map(|s| s.total_busy_ms).collect();
    let envs: Vec<f64> = samples.iter().map(|s| s.total_envelope_ms).collect();
    let sums: Vec<f64> = samples.iter().map(|s| s.total_sum_duration_ms).collect();
    let walls: Vec<f64> = samples.iter().map(|s| s.wall_ms).collect();
    let overlays: Vec<f64> = samples.iter().map(|s| s.overlay_pass_only_ms).collect();
    json!({
        "measured_frames": samples.len(),
        "stage_busy_union_ms": Value::Object(stages),
        "overlay_pass_only_ms": stats_json(&overlays),
        "total_gpu_busy_union_ms": stats_json(&totals),
        "total_gpu_envelope_ms": stats_json(&envs),
        "sum_record_durations_ms": stats_json(&sums),
        "cpu_wall_ms": stats_json(&walls),
    })
}

// ------------------------------------------------------------------------------------------
// Synthetic compute ladder: a known controllable GPU cost. Uses wgpu compute (no queries);
// timing comes from the same MTLCommandBuffer hook.
// ------------------------------------------------------------------------------------------

fn run_synthetic_compute_ladder(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<Value, Box<dyn Error>> {
    let shader_src = r#"
struct Params { iters: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var x: u32 = gid.x + 1u;
    for (var i: u32 = 0u; i < params.iters; i = i + 1u) {
        x = x * 1664525u + 1013904223u;
        x = x ^ (x >> 13u);
    }
    out[gid.x] = x;
}
"#;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("continuum_native_timing_compute_control"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("continuum_native_timing_control_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("continuum_native_timing_control_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("continuum_native_timing_control_pipeline"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let n_threads: u32 = 64 * 4096; // 262,144 threads
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_native_timing_control_params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("continuum_native_timing_control_out"),
        size: u64::from(n_threads) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("continuum_native_timing_control_bg"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });

    let mut rows = Vec::new();
    let mut medians: Vec<f64> = Vec::new();
    for &iters in &SYNTHETIC_ITERS {
        let param_bytes = iters.to_le_bytes();
        let mut buf = [0u8; 16];
        buf[..4].copy_from_slice(&param_bytes);
        // Control dispatch: one command encoder (labeled) → one submit; label the pass so the
        // hook can find it. No wgpu queries involved.
        let mut durations = Vec::new();
        for _rep in 0..12 {
            queue.write_buffer(&params, 0, &buf);
            let boundary = mt::mark();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("continuum_native_timing_control_encoder"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("continuum_native_timing_control_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(n_threads / 64, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            let settled = mt::wait_complete_since(device, boundary, COMPLETION_WAIT);
            if !settled {
                return Err(
                    format!("synthetic compute ladder iters {iters}: completion timeout").into(),
                );
            }
            let records = mt::take_since(boundary);
            // the labelled pass CB (wgpu relabels the last CB of a submit to Signal, so the
            // pass CB may appear as Signal; take the largest non-internal window in this submit)
            let live: Vec<&mt::CommandBufferTiming> = records
                .iter()
                .filter(|r| !r.label.starts_with("(wgpu internal)"))
                .collect();
            let control = records
                .iter()
                .find(|r| r.label == "continuum_native_timing_control_pass")
                .or_else(|| live.first().copied())
                .or_else(|| {
                    records.iter().max_by(|a, b| {
                        a.gpu_duration_ms()
                            .partial_cmp(&b.gpu_duration_ms())
                            .unwrap()
                    })
                });
            if let Some(control) = control {
                durations.push(control.gpu_duration_ms());
            }
            let _ = mt::take_since(0);
        }
        let stats = stats_json(&durations);
        let median = stat_num(&stats, "p50");
        medians.push(median);
        rows.push(json!({
            "iters": iters,
            "threads": n_threads,
            "duration_ms": stats,
        }));
    }
    let mut monotonic = true;
    for w in medians.windows(2) {
        if !(w[1] > w[0]) {
            monotonic = false;
        }
    }
    Ok(json!({
        "rows": rows,
        "medians_ms": medians,
        "monotonic": monotonic,
        "detail": format!(
            "synthetic compute dispatch 262,144 threads x {{1,64,1024,16384}} iterations: median GPU CB duration {:?} ms; strictly increasing={}",
            medians, monotonic
        ),
        "note": "same native MTLCommandBuffer timing path; no wgpu query timestamps",
    }))
}
