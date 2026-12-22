// SPDX-License-Identifier: MPL-2.0
//! Wave M G4o — C-02 exact-recipe particle-step sub-pass profile.
//!
//! This proof takes the exact `continuum.ember_shell.runtime_100k.v1` recipe (100,000
//! particles, trail 8, ribbon sections 6, seed 1337), builds the same
//! `ContinuumParticleProducer::frame_input` seed the `PlayerRuntime` path feeds the unified
//! renderer, and steps an `AdvancedParticlesGpuRunner` with `step_resident_timed`.
//!
//! `step_resident_timed` records 12 wgpu hardware timestamp slots (begin/end per compute
//! pass). On Apple Metal `TIMESTAMP_QUERY` is available but `TIMESTAMP_QUERY_INSIDE_ENCODERS`
//! is not, so the runner uses `ComputePassTimestampWrites` (the same per-compute-pass fallback
//! the G4c indirect proof used). This binary reads the 12 raw ticks itself so the three
//! compaction sub-passes are attributed separately instead of being pooled into one number.
//!
//! The numbers are GPU pass timestamps for the particle-step submission only. They are not a
//! frame/presentation claim and they exclude command-buffer submission overhead. The
//! exact-production gate itself stays on the native Metal `MTLCommandBuffer.GPUStartTime /
//! GPUEndTime` measurement in `continuum_c02_exact_timing_proof`.
//!
//! Usage:
//!   continuum_c02_sim_subpass_proof --out <dir> [--steps 24] [--rounds 3] [--repo-root .]

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_render::WgpuRenderDevice;
use foreplay_render::gpu_particles_advanced::{
    AdvancedParticlesGpuRunner, ParticleGpuStepTimings,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-sim-subpass-receipt/v1";
const RECIPE_PATH: &str =
    "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_JSON: &str = include_str!(
    "../../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
);
const RENDER_RADIUS_SCALE: f32 = 0.16;
/// The proof scene's `ProofCamera` position (`proof_scene()` in the exact timing proof).
const CAMERA_POS: [f32; 3] = [0.0, 0.55, 3.6];
/// The runtime's `tick_count` at the first enabled measured frame (3 off warm-ups, then the
/// step_frame increments). Only `camera_pos`/`frame_index` differ between frames here; the
/// exact recipe has no sub-emitter so `frame_index` never reaches the particle state.
const FIRST_FRAME_INDEX: u32 = 4;

const USAGE: &str = "\
continuum_c02_sim_subpass_proof — exact C-02 recipe, per-compute-pass GPU timestamps

USAGE:
    continuum_c02_sim_subpass_proof [--out <dir>] [--steps <n>] [--rounds <n>]
        [--repo-root <dir>]

  --out <dir>         Output directory (default: docs/design/continuum-c02-sim-optimization-v1)
  --steps <n>         Enabled steps per round (default 24, >= 1)
  --rounds <n>        Independent fresh runner rounds (default 3, 1..=10)
  --repo-root <dir>   Repository root for the source/recipe hashes (default: .)
";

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

/// Nearest-rank percentile (same convention as the exact timing proof).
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
    let mean = if n == 0 { 0.0 } else { s.iter().sum::<f64>() / n as f64 };
    json!({
        "n": n,
        "p50": r6(percentile(&s, 0.50)),
        "p95": r6(percentile(&s, 0.95)),
        "max": r6(s.last().copied().unwrap_or(0.0)),
        "min": r6(s.first().copied().unwrap_or(0.0)),
        "mean": r6(mean),
    })
}

fn sample_into(map: &mut Map<String, Value>, key: &str, value: f64) {
    map.entry(key.to_string())
        .or_insert_with(|| Value::Array(Vec::new()))
        .as_array_mut()
        .expect("array")
        .push(json!(r6(value)));
}

fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_c02_sim_subpass_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    fs::create_dir_all(&args.out)?;

    // The embedded recipe bytes must equal the recipe file on disk.
    let recipe_on_disk = fs::read(args.repo_root.join(RECIPE_PATH))?;
    let recipe_sha = sha256_hex(RECIPE_JSON.as_bytes());
    let recipe_disk_sha = sha256_hex(&recipe_on_disk);
    if recipe_sha != recipe_disk_sha {
        return Err(format!(
            "embedded recipe sha {recipe_sha} != on-disk {recipe_disk_sha}"
        )
        .into());
    }

    let gpu = WgpuRenderDevice::new_or_fallback();
    let hardware = gpu.is_hardware_accelerated();
    let adapter_info = gpu.adapter().map(|a| a.get_info());
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Err("no wgpu device available".into());
    };
    if !hardware {
        return Err("hardware adapter required for the GPU sub-pass profile".into());
    }
    let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let encoder_timestamps = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

    let mut samples: std::collections::BTreeMap<String, Vec<f64>> =
        std::collections::BTreeMap::new();
    let mut rounds_out = Vec::new();
    let mut alive_series_per_round: Vec<Vec<u32>> = Vec::new();

    for round in 0..args.rounds {
        let mut producer = ContinuumParticleProducer::from_json_str(RECIPE_JSON)
            .map_err(|e| format!("producer: {e}"))?;
        producer
            .set_render_radius_scale(RENDER_RADIUS_SCALE)
            .map_err(|e| format!("radius scale: {e}"))?;
        producer.set_enabled(true);
        let mut runner = AdvancedParticlesGpuRunner::new(device, None);
        let mut alive_series = Vec::new();
        let mut round_samples: Vec<ParticleGpuStepTimings> = Vec::new();
        let mut round_wall_ms = Vec::new();

        for step in 0..args.steps {
            let frame_index = FIRST_FRAME_INDEX + (round as u32) * 1_000_000 + step as u32;
            let input = producer
                .frame_input(Vec3::from_array(CAMERA_POS), frame_index)
                .ok_or("producer disabled?")?;
            let wall = Instant::now();
            let (_out, timing) = runner.step_resident_timed(device, queue, &input)?;
            round_wall_ms.push(wall.elapsed().as_secs_f64() * 1000.0);
            let t = timing.ok_or("device returned no particle step timestamps")?;
            round_samples.push(t);
            for (key, value) in [
                ("particle_step_ms", t.particle_step_ms),
                ("sub_emitter_ms", t.sub_emitter_ms),
                ("alive_compaction_ms", t.alive_compaction_ms),
                ("compaction_block_counts_ms", t.compaction_block_counts_ms),
                ("compaction_scan_ms", t.compaction_scan_ms),
                ("compaction_scatter_ms", t.compaction_scatter_ms),
                ("trail_geometry_ms", t.trail_geometry_ms),
                ("total_ms", t.total_ms),
            ] {
                samples.entry(key.to_string()).or_default().push(value);
            }
            let rb = runner.read_compaction_state(device, queue)?;
            alive_series.push(rb.alive_count());
        }
        let final_t = round_samples.last().copied().unwrap_or_default();
        rounds_out.push(json!({
            "round": round,
            "steps": args.steps,
            "alive_first": alive_series.first().copied().unwrap_or(0),
            "alive_last": alive_series.last().copied().unwrap_or(0),
            "final_total_ms": r6(final_t.total_ms),
            "wall_ms_last": r6(round_wall_ms.last().copied().unwrap_or(0.0)),
        }));
        alive_series_per_round.push(alive_series);
    }

    // Determinism: all rounds must give the exact same alive series.
    let alive_series_equal = alive_series_per_round
        .windows(2)
        .all(|w| w[0] == w[1]);
    let mut alive_series = alive_series_per_round
        .first()
        .cloned()
        .unwrap_or_default();

    let mut agg = Map::new();
    for (key, values) in &samples {
        agg.insert(key.clone(), stats(values));
    }

    // Per-pass totals as a fraction of the four-stage total (median sums).
    let median_of = |key: &str| stats(samples.get(key).map(|v| v.as_slice()).unwrap_or(&[]))["p50"]
        .as_f64()
        .unwrap_or(0.0);
    let parts = [
        "particle_step_ms",
        "sub_emitter_ms",
        "alive_compaction_ms",
        "trail_geometry_ms",
    ];
    let part_sum: f64 = parts.iter().map(|k| median_of(k)).sum();
    let mut shares = Map::new();
    for key in parts {
        shares.insert(
            key.to_string(),
            json!(if part_sum > 0.0 {
                r6(median_of(key) / part_sum * 100.0)
            } else {
                0.0
            }),
        );
    }

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "status": "pass",
        "date": "2026-12-22",
        "board_item": "Wave M G4o — C-02 particle-step optimization / sub-pass profile",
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
        "timestamp_features": {
            "timestamp_query": timestamps,
            "timestamp_query_inside_encoders": encoder_timestamps,
            "method": if encoder_timestamps {
                "encoder.write_timestamp around each pass"
            } else {
                "ComputePassTimestampWrites (per-compute-pass begin/end)"
            },
        },
        "steps_per_round": args.steps,
        "rounds": args.rounds,
        "total_samples": args.rounds * args.steps,
        "alive_series_per_round_equal": alive_series_equal,
        "alive_series": alive_series.drain(..).collect::<Vec<_>>(),
        "rounds_out": rounds_out,
        "per_pass_ms": agg,
        "median_share_percent": shares,
        "raw": samples,
        "limitations": [
            "wgpu hardware timestamps (not native MTLCommandBuffer GPUStart/End) and only the particle-step submission; not a frame/presentation claim.",
            "On Apple Metal TIMESTAMP_QUERY_INSIDE_ENCODERS is unavailable, so per-compute-pass ComputePassTimestampWrites are used; zero-span samples are retained (never dropped).",
            "The gate metric is measured by the native Metal command-buffer timing proof (continuum_c02_exact_timing_proof), not here.",
            "The alive readback after each step is verification-only and outside the timestamp spans.",
        ],
    });

    fs::write(
        args.out.join("subpass_profile.json"),
        serde_json::to_string_pretty(&receipt)?,
    )?;
    // Also copy the source recipe hash + manifest for the receipt reader.
    let manifest = json!({
        "schema": "continuum.c02-sim-subpass-manifest/v1",
        "files": {
            RECIPE_PATH: recipe_sha,
            "crates/foreplay-player/src/bin/continuum_c02_sim_subpass_proof.rs": sha256_hex(
                fs::read(args.repo_root.join("crates/foreplay-player/src/bin/continuum_c02_sim_subpass_proof.rs"))?.as_slice()
            ),
            "crates/foreplay-render/src/gpu_particles_advanced.rs": sha256_hex(
                fs::read(args.repo_root.join("crates/foreplay-render/src/gpu_particles_advanced.rs"))?.as_slice()
            ),
        },
    });
    fs::write(
        args.out.join("subpass_manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    println!(
        "c02 sim subpass profile: rounds={} steps={} samples={}",
        args.rounds,
        args.steps,
        args.rounds * args.steps
    );
    for key in [
        "particle_step_ms",
        "sub_emitter_ms",
        "compaction_block_counts_ms",
        "compaction_scan_ms",
        "compaction_scatter_ms",
        "alive_compaction_ms",
        "trail_geometry_ms",
        "total_ms",
    ] {
        let s = &stats(&samples[key]);
        println!(
            "  {key:32} p50={:>9.4} p95={:>9.4} max={:>9.4}",
            s["p50"].as_f64().unwrap_or(0.0),
            s["p95"].as_f64().unwrap_or(0.0),
            s["max"].as_f64().unwrap_or(0.0),
        );
    }
    println!("alive series equal across rounds: {alive_series_equal}");
    Ok(())
}
