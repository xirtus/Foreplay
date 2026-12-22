// SPDX-License-Identifier: MPL-2.0
//! Wave M G4o — C-02 exact-recipe **native Metal per-command-buffer** sub-pass profile.
//!
//! The wgpu timestamp fallback (`step_resident_timed` / `ComputePassTimestampWrites`) is not
//! trustworthy on this Apple M5 / Metal host: the per-pass samples do not sum to the stage span
//! (the G4c indirect proof already warned that compaction reads 0.0 / outliers). This proof
//! instead uses the same native Metal `MTLCommandBuffer.GPUStartTime / GPUEndTime` interposition
//! as the exact-production timing proof and attributes each command buffer by its wgpu label.
//!
//! wgpu 30 encodes each compute pass into its own Metal command buffer, so the labels
//! `cs_particles_step_pass`, `cs_consume_sub_emitters_pass`, `cs_compact_block_counts_pass`,
//! `cs_compact_scan_blocks_pass`, `cs_compact_scatter_pass`, `cs_build_trail_geometry_pass`
//! (and the wgpu-internal bookkeeping ones) map to per-pass GPU windows.
//!
//! This proof calls `AdvancedParticlesGpuRunner::step_resident` directly with the exact
//! `ContinuumParticleProducer::frame_input` seed (100,000 particles, trail 8, sections 6, seed
//! 1337, radius scale 0.16). It is the same submit the unified renderer performs inside the
//! production `PlayerRuntime` path; the full-frame gate metric (surface overlay/tonemap etc.) is
//! measured separately by `continuum_c02_exact_timing_proof`.
//!
//! Usage:
//!   continuum_c02_sim_native_subpass_proof --out <dir> [--steps 24] [--rounds 3] [--repo-root .]

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy_math::Vec3;
use foreplay_player::continuum_metal_timing as mt;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_render::gpu_particles_advanced::AdvancedParticlesGpuRunner;
use foreplay_render::WgpuRenderDevice;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-sim-native-subpass-receipt/v1";
const RECIPE_PATH: &str =
    "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_JSON: &str = include_str!(
    "../../../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
);
const RENDER_RADIUS_SCALE: f32 = 0.16;
const CAMERA_POS: [f32; 3] = [0.0, 0.55, 3.6];
const FIRST_FRAME_INDEX: u32 = 4;
const WAIT: Duration = Duration::from_secs(5);

const USAGE: &str = "\
continuum_c02_sim_native_subpass_proof — exact C-02 recipe, native Metal per-CB sub-pass timing

USAGE:
    continuum_c02_sim_native_subpass_proof [--out <dir>] [--steps <n>] [--rounds <n>]
        [--repo-root <dir>]

  --out <dir>         Output directory (default: docs/design/continuum-c02-sim-optimization-v1)
  --steps <n>         Enabled steps per round (default 24, >= 1)
  --rounds <n>        Independent fresh runner rounds (default 3, 1..=10)
  --repo-root <dir>   Repository root for the source/recipe hashes (default: .)
";

const STAGE_LABELS: [&str; 7] = [
    "cs_particles_step_pass",
    "cs_consume_sub_emitters_pass",
    "cs_compact_block_counts_pass",
    "cs_compact_scan_blocks_pass",
    "cs_compact_scatter_pass",
    "cs_build_trail_geometry_pass",
    "cs_reset_sub_step_counters_pass",
];

struct Args {
    out: PathBuf,
    steps: usize,
    rounds: usize,
    repo_root: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-c02-sim-optimization-v1");
    let mut steps = 24usize;
    let mut rounds = 3usize;
    let mut repo_root = PathBuf::from(".");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value()?),
            "--steps" => steps = value()?.parse().map_err(|e| format!("--steps: {e}"))?,
            "--rounds" => rounds = value()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--repo-root" => repo_root = PathBuf::from(value()?),
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if steps == 0 {
        return Err("--steps must be >= 1".into());
    }
    if rounds == 0 || rounds > 10 {
        return Err("--rounds must be in 1..=10".into());
    }
    Ok(Args {
        out,
        steps,
        rounds,
        repo_root,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn r6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p * sorted.len() as f64).ceil() as isize - 1).max(0) as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn stats(samples: &[f64]) -> Value {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mean = if n == 0 {
        0.0
    } else {
        s.iter().sum::<f64>() / n as f64
    };
    json!({
        "n": n,
        "p50": r6(percentile(&s, 0.50)),
        "p95": r6(percentile(&s, 0.95)),
        "max": r6(s.last().copied().unwrap_or(0.0)),
        "min": r6(s.first().copied().unwrap_or(0.0)),
        "mean": r6(mean),
    })
}

fn union_span_ms(windows: &[(f64, f64)]) -> f64 {
    let mut w: Vec<(f64, f64)> = windows.to_vec();
    w.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total = 0.0;
    let mut cur: Option<(f64, f64)> = None;
    for (s, e) in w {
        if e < s {
            continue;
        }
        match cur {
            None => cur = Some((s, e)),
            Some((cs, ce)) => {
                if s <= ce {
                    cur = Some((cs, ce.max(e)));
                } else {
                    total += ce - cs;
                    cur = Some((s, e));
                }
            }
        }
    }
    if let Some((cs, ce)) = cur {
        total += ce - cs;
    }
    total * 1000.0
}

pub fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_c02_sim_native_subpass_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    fs::create_dir_all(&args.out)?;

    let recipe_on_disk = fs::read(args.repo_root.join(RECIPE_PATH))?;
    let recipe_sha = sha256_hex(RECIPE_JSON.as_bytes());
    let recipe_disk_sha = sha256_hex(&recipe_on_disk);
    if recipe_sha != recipe_disk_sha {
        return Err(
            format!("embedded recipe sha {recipe_sha} != on-disk {recipe_disk_sha}").into(),
        );
    }

    let gpu = WgpuRenderDevice::new_or_fallback();
    let hardware = gpu.is_hardware_accelerated();
    let adapter_info = gpu.adapter().map(|a| a.get_info());
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Err("no wgpu device available".into());
    };
    if !hardware {
        return Err("hardware adapter required for the native sub-pass profile".into());
    }
    let install = mt::install_metal_command_buffer_timing(queue)
        .map_err(|e| format!("install metal timing hook: {e}"))?;

    let mut label_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut bundle_samples: Vec<f64> = Vec::new();
    let mut per_step_label_counts: Vec<BTreeMap<String, usize>> = Vec::new();
    let mut rounds_out = Vec::new();
    let mut alive_series_per_round: Vec<Vec<u32>> = Vec::new();
    let mut all_completed = true;
    let mut missing_expected_labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut label_order: Vec<String> = Vec::new();
    let mut windows_diag: Vec<Value> = Vec::new();

    for round in 0..args.rounds {
        let mut producer = ContinuumParticleProducer::from_json_str(RECIPE_JSON)
            .map_err(|e| format!("producer: {e}"))?;
        producer
            .set_render_radius_scale(RENDER_RADIUS_SCALE)
            .map_err(|e| format!("radius scale: {e}"))?;
        producer.set_enabled(true);
        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut alive_series = Vec::new();
        let mut round_bundle: Vec<f64> = Vec::new();

        for step in 0..args.steps {
            let frame_index = FIRST_FRAME_INDEX + (round as u32) * 1_000_000 + step as u32;
            let input = producer
                .frame_input(Vec3::from_array(CAMERA_POS), frame_index)
                .ok_or("producer disabled?")?;
            let boundary = mt::mark();
            let wall = Instant::now();
            let _out = runner.step_resident(device, queue, &input)?;
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
            if !mt::wait_complete_since(device, boundary, WAIT) {
                return Err(
                    format!("round {round} step {step}: command buffers did not complete").into(),
                );
            }
            let records = mt::take_since(boundary);
            let mut windows = Vec::new();
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            if round == 0 && (step == 0 || step == 4 || step == 10 || step == 23) {
                let min_start = records
                    .iter()
                    .map(|r| r.gpu_start_s)
                    .fold(f64::INFINITY, f64::min);
                let seq: Vec<Value> = records
                    .iter()
                    .map(|r| {
                        json!({
                            "label": r.label,
                            "start_ms": r6((r.gpu_start_s - min_start) * 1000.0),
                            "end_ms": r6((r.gpu_end_s - min_start) * 1000.0),
                            "dur_ms": r6(r.gpu_duration_ms()),
                        })
                    })
                    .collect();
                windows_diag.push(json!({"step": step, "records": seq}));
            }
            for rec in &records {
                all_completed &= rec.is_completed();
                let label = if rec.label.is_empty() {
                    "(empty)".to_string()
                } else {
                    rec.label.clone()
                };
                *counts.entry(label.clone()).or_insert(0) += 1;
                label_samples
                    .entry(label.clone())
                    .or_default()
                    .push(rec.gpu_duration_ms());
                windows.push((rec.gpu_start_s, rec.gpu_end_s));
                if round == 0 && step == 0 && !label_order.contains(&label) {
                    label_order.push(label.clone());
                }
            }
            for expected in STAGE_LABELS {
                if !counts.contains_key(expected) {
                    *missing_expected_labels
                        .entry(expected.to_string())
                        .or_insert(0) += 1;
                }
            }
            let bundle = union_span_ms(&windows);
            bundle_samples.push(bundle);
            round_bundle.push(bundle);
            per_step_label_counts.push(counts);
            let _ = wall_ms;

            let rb = runner.read_compaction_state(device, queue)?;
            alive_series.push(rb.alive_count());
            // Readback command buffers are verification-only: drop their records so they never
            // leak into a later step's window.
            let _ = mt::take_since(0);
        }
        rounds_out.push(json!({
            "round": round,
            "steps": args.steps,
            "alive_first": alive_series.first().copied().unwrap_or(0),
            "alive_last": alive_series.last().copied().unwrap_or(0),
            "bundle_p50_ms": stats(&round_bundle)["p50"],
            "bundle_p95_ms": stats(&round_bundle)["p95"],
        }));
        alive_series_per_round.push(alive_series);
    }

    let alive_series_equal = alive_series_per_round.windows(2).all(|w| w[0] == w[1]);
    let alive_series = alive_series_per_round.first().cloned().unwrap_or_default();

    let mut by_label = Map::new();
    for (label, vals) in &label_samples {
        by_label.insert(label.clone(), stats(vals));
    }

    // Median per-label duration → share of the bundle p50.
    let median_of = |label: &str| {
        label_samples
            .get(label)
            .map(|v| stats(v)["p50"].as_f64().unwrap_or(0.0))
            .unwrap_or(0.0)
    };
    let mut shares = Map::new();
    let bundle_p50 = stats(&bundle_samples)["p50"].as_f64().unwrap_or(0.0);
    for label in STAGE_LABELS {
        shares.insert(
            label.to_string(),
            json!(if bundle_p50 > 0.0 {
                r6(median_of(label) / bundle_p50 * 100.0)
            } else {
                0.0
            }),
        );
    }

    let step1_counts = per_step_label_counts
        .first()
        .map(|m| json!(m))
        .unwrap_or(Value::Null);

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "status": if all_completed && alive_series_equal { "pass" } else { "fail" },
        "date": "2026-12-22",
        "board_item": "Wave M G4o — C-02 particle-step optimization / native per-CB sub-pass profile",
        "method": "native MTLCommandBuffer.GPUStartTime..GPUEndTime via continuum_metal_timing interposition; one wgpu command buffer per compute pass, attributed by wgpu label",
        "recipe": {
            "path": RECIPE_PATH,
            "sha256": recipe_sha,
            "particle_count": 100000,
            "trail_capacity": 8,
            "ribbon_sections": 6,
            "seed": 1337,
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "dt_seconds": 1.0 / 60.0,
        },
        "adapter": adapter_info.map(|i| json!({
            "name": i.name,
            "backend": format!("{:?}", i.backend),
            "device_type": format!("{:?}", i.device_type),
            "vendor": i.vendor,
            "device": i.device,
        })),
        "hardware_accelerated": hardware,
        "hook_installed": {
            "queue_class": install.queue_class,
            "hooked_selectors": install.hooked_selectors,
        },
        "steps_per_round": args.steps,
        "rounds": args.rounds,
        "total_samples": args.rounds * args.steps,
        "all_command_buffers_completed": all_completed,
        "alive_series_per_round_equal": alive_series_equal,
        "alive_series": alive_series,
        "rounds_out": rounds_out,
        "bundle_ms": stats(&bundle_samples),
        "bundle_samples_ms": bundle_samples,
        "by_label_ms": by_label,
        "label_share_percent_of_bundle_p50": shares,
        "step1_label_counts": step1_counts,
        "first_step_label_order": label_order,
        "window_diagnostics": windows_diag,
        "missing_expected_label_step_counts": missing_expected_labels,
        "limitations": [
            "GPU command-buffer windows of the particle-step submit only (no surface overlay / tonemap / presentation); not a frame claim.",
            "Per-buffer windows can overlap in GPU time when wgpu splits a submit across command buffers; the bundle figure is the union of all CB windows and equals the exact-production particle_step stage definition.",
            "The harness calls step_resident directly with the exact producer frame_input; the full PlayerRuntime gate is continuum_c02_exact_timing_proof.",
            "The per-step alive readback is verification-only and is drained before the next timed window.",
        ],
    });
    fs::write(
        args.out.join("native_subpass_profile.json"),
        serde_json::to_string_pretty(&receipt)?,
    )?;

    println!(
        "c02 native subpass profile: rounds={} steps={} samples={} all_completed={} alive_equal={}",
        args.rounds,
        args.steps,
        args.rounds * args.steps,
        all_completed,
        alive_series_equal
    );
    for (label, vals) in &label_samples {
        let s = stats(vals);
        println!(
            "  {:34} n={:4} p50={:>9.4} p95={:>9.4} max={:>9.4} mean={:>9.4}",
            label,
            s["n"],
            s["p50"].as_f64().unwrap_or(0.0),
            s["p95"].as_f64().unwrap_or(0.0),
            s["max"].as_f64().unwrap_or(0.0),
            s["mean"].as_f64().unwrap_or(0.0),
        );
    }
    println!(
        "  {:34} p50={:>9.4} p95={:>9.4} (union of all CB windows)",
        "PARTICLE_STEP_BUNDLE",
        bundle_p50,
        stats(&bundle_samples)["p95"].as_f64().unwrap_or(0.0)
    );
    if !missing_expected_labels.is_empty() {
        println!("  MISSING expected labels: {:?}", missing_expected_labels);
    }
    println!("first step labels: {:?}", label_order);
    Ok(())
}
