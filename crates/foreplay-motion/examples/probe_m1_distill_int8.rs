// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Probe M1: Single-weight `FPINST03` -> per-row `i8` crowd distillation.
//!
//! Usage:
//!   cargo run --release -p foreplay-motion --example probe_m1_distill_int8 [weights_dir]
//!
//! Defaults `weights_dir` to `/tmp/instinct-open-weights`. Skips missing
//! checkpoints cleanly and reports:
//! - Weight footprint (`f32` dense vs `FlatMlp` padded vs `i8` weights vs total runtime bytes)
//! - Joint-rotation error (`mean_deg`, `max_deg`) for unconditioned + FiLM-folded presets
//! - Real single-thread CPU host timing for 10,000 agents (`1,250 × eval_batch8`)
//!   reported honestly alongside the `0.6 ms` GPU-equivalent target.

use bevy_math::{EulerRot, Quat, Vec3};
use core::hint::black_box;
use foreplay_motion::flow_engine::bus::StyleVector;
use foreplay_motion::flow_engine::distill_int8::{
    DistilledFilmBank, DistilledMlp8, DistilledScratch8, WGSL_WORKGROUP_SPEC,
    distill_from_flat_mlp, mean_joint_deg_error,
};
use foreplay_motion::flow_engine::flat_mlp::{FlatMlp, MlpBatch8Scratch};
use foreplay_motion::flow_engine::style_cond;
use foreplay_motion::instinct::{self, IN, OUT};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_WEIGHTS_DIR: &str = "/tmp/instinct-open-weights";
const CHECKPOINTS: [&str; 3] = [
    "instinct_open_100style_cmu.fpinst03",
    "instinct_open_v4_master.fpinst03",
    "instinct_open_v6_apex.fpinst03",
];
const NUM_POSES: usize = 64;
const BATCHES_FOR_10K: usize = 1_250; // 1,250 * 8 = 10,000 agents
const WARMUP_STEPS: usize = 4;
const TIMED_STEPS: usize = 25;
const KILL_MEAN_DEG: f32 = 1.5;
const GPU_TARGET_MS: f64 = 0.6;

fn next_u32(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn rand_range(state: &mut u32, lo: f32, hi: f32) -> f32 {
    let t = (next_u32(state) >> 8) as f32 / ((1u32 << 24) as f32);
    lo + (hi - lo) * t
}

/// Generates 64 deterministic, biomechanically plausible body-pose queries via
/// [`instinct::ask`].
fn deterministic_pose_inputs() -> Vec<[f32; IN]> {
    let mut seed = 0x51a7_2026_u32;
    let mut poses = Vec::with_capacity(NUM_POSES);
    for _ in 0..NUM_POSES {
        let hips_pos = Vec3::new(0.0, rand_range(&mut seed, 0.80, 1.02), 0.0);
        let hips_rot = Quat::from_euler(
            EulerRot::YXZ,
            rand_range(&mut seed, -0.45, 0.45),
            rand_range(&mut seed, -0.25, 0.35),
            rand_range(&mut seed, -0.20, 0.20),
        );
        let tips = [
            // LeftHand
            hips_pos
                + hips_rot
                    * Vec3::new(
                        rand_range(&mut seed, 0.16, 0.55),
                        rand_range(&mut seed, -0.20, 0.65),
                        rand_range(&mut seed, -0.25, 0.55),
                    ),
            // RightHand
            hips_pos
                + hips_rot
                    * Vec3::new(
                        rand_range(&mut seed, -0.55, -0.16),
                        rand_range(&mut seed, -0.20, 0.65),
                        rand_range(&mut seed, -0.25, 0.55),
                    ),
            // LeftFoot
            Vec3::new(
                rand_range(&mut seed, 0.06, 0.32),
                rand_range(&mut seed, 0.0, 0.22),
                rand_range(&mut seed, -0.45, 0.45),
            ),
            // RightFoot
            Vec3::new(
                rand_range(&mut seed, -0.32, -0.06),
                rand_range(&mut seed, 0.0, 0.22),
                rand_range(&mut seed, -0.45, 0.45),
            ),
            // Head
            hips_pos
                + hips_rot
                    * Vec3::new(
                        rand_range(&mut seed, -0.10, 0.10),
                        rand_range(&mut seed, 0.58, 0.76),
                        rand_range(&mut seed, -0.12, 0.18),
                    ),
        ];
        poses.push(instinct::ask((hips_pos, hips_rot), tips));
    }
    poses
}

fn percentile_ms(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let last = samples.len().saturating_sub(1);
    let idx = ((last as f64) * p).round() as usize;
    samples[idx.min(last)]
}

fn bench_distilled_10k_ms(distilled: &DistilledMlp8, poses: &[[f32; IN]]) -> (f64, f64, f64) {
    let mut scratch = DistilledScratch8::new();
    let mut batch_in = [[0.0f32; IN]; 8];
    let mut batch_out = [[0.0f32; OUT]; 8];
    let n_chunks = (poses.len() / 8).max(1);

    let mut run_step = || -> f32 {
        let mut sink = 0.0f32;
        for b in 0..BATCHES_FOR_10K {
            let start = (b % n_chunks) * 8;
            batch_in.copy_from_slice(&poses[start..start + 8]);
            distilled.eval_batch8_with_scratch(black_box(&batch_in), &mut scratch, &mut batch_out);
            let col = b % OUT;
            for lane in 0..8 {
                sink += black_box(batch_out[lane][col]);
            }
        }
        sink
    };

    for _ in 0..WARMUP_STEPS {
        black_box(run_step());
    }

    let mut times_ms = Vec::with_capacity(TIMED_STEPS);
    for _ in 0..TIMED_STEPS {
        let t0 = Instant::now();
        black_box(run_step());
        times_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let min_ms = percentile_ms(&mut times_ms, 0.0);
    let p50_ms = percentile_ms(&mut times_ms, 0.50);
    let p99_ms = percentile_ms(&mut times_ms, 0.99);
    (min_ms, p50_ms, p99_ms)
}

fn bench_flat_10k_ms(flat: &FlatMlp, poses: &[[f32; IN]]) -> (f64, f64, f64) {
    let mut scratch = MlpBatch8Scratch::new();
    let mut out0 = [0.0f32; OUT];
    let mut out1 = [0.0f32; OUT];
    let mut out2 = [0.0f32; OUT];
    let mut out3 = [0.0f32; OUT];
    let mut out4 = [0.0f32; OUT];
    let mut out5 = [0.0f32; OUT];
    let mut out6 = [0.0f32; OUT];
    let mut out7 = [0.0f32; OUT];
    let n_chunks = (poses.len() / 8).max(1);

    let mut run_step = || -> f32 {
        let mut sink = 0.0f32;
        for b in 0..BATCHES_FOR_10K {
            let start = (b % n_chunks) * 8;
            let ins: [&[f32]; 8] = [
                &poses[start],
                &poses[start + 1],
                &poses[start + 2],
                &poses[start + 3],
                &poses[start + 4],
                &poses[start + 5],
                &poses[start + 6],
                &poses[start + 7],
            ];
            let mut outs: [&mut [f32]; 8] = [
                &mut out0, &mut out1, &mut out2, &mut out3, &mut out4, &mut out5, &mut out6,
                &mut out7,
            ];
            flat.eval_batch8_into(black_box(&ins), &mut scratch, &mut outs);
            let col = b % OUT;
            for lane in 0..8 {
                sink += black_box(outs[lane][col]);
            }
        }
        sink
    };

    for _ in 0..WARMUP_STEPS {
        black_box(run_step());
    }

    let mut times_ms = Vec::with_capacity(TIMED_STEPS);
    for _ in 0..TIMED_STEPS {
        let t0 = Instant::now();
        black_box(run_step());
        times_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let min_ms = percentile_ms(&mut times_ms, 0.0);
    let p50_ms = percentile_ms(&mut times_ms, 0.50);
    let p99_ms = percentile_ms(&mut times_ms, 0.99);
    (min_ms, p50_ms, p99_ms)
}

fn evaluate_checkpoint(path: &Path, poses: &[[f32; IN]]) -> Result<bool, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read failed: {e}"))?;
    let flat = FlatMlp::from_bytes(&bytes).map_err(|e| format!("FPINST03 parse failed: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<checkpoint>");

    let adapter_state = match flat.adapters() {
        None => "none",
        Some(list) if list.iter().all(|a| a.is_identity()) => "identity (zero residual)",
        Some(_) => "trained/active",
    };

    println!("=== {name} ===");
    println!("  sizes={:?}  adapters={adapter_state}", flat.sizes);

    let presets: [(&str, Option<StyleVector>); 4] = [
        ("uncond", None),
        ("fatigue", Some(style_cond::fatigued())),
        ("superhero", Some(style_cond::superhero())),
        ("martial", Some(style_cond::martial_coiled())),
    ];

    let mut all_pass = true;
    let mut uncond_model: Option<DistilledMlp8> = None;
    let mut bank = DistilledFilmBank::new();

    for (label, style) in presets {
        let distilled = distill_from_flat_mlp(&flat, style.as_ref())
            .map_err(|e| format!("distill ({label}) failed: {e}"))?;
        let (mean_deg, max_deg) =
            mean_joint_deg_error(&flat, &distilled, poses, style.as_ref());
        let ok = mean_deg <= KILL_MEAN_DEG;
        if !ok {
            all_pass = false;
        }
        println!(
            "  [{label:<9}] mean_deg={mean_deg:>6.3}°  max_deg={max_deg:>6.3}°  gate({})={}",
            KILL_MEAN_DEG,
            if ok { "PASS" } else { "FAIL" }
        );
        if let Some(st) = style.as_ref()
            && flat.has_adapters()
        {
            bank.push_from_flat_mlp(&flat, label, st)
                .map_err(|e| format!("film bank push ({label}) failed: {e}"))?;
        }
        if label == "uncond" {
            uncond_model = Some(distilled);
        }
    }

    if let Some(uncond) = uncond_model {
        let f32_b = uncond.f32_weight_bytes;
        let f32_pad_b = uncond.f32_padded_weight_bytes;
        let i8_b = uncond.weight_bytes();
        let tot_b = uncond.total_bytes();
        println!(
            "  bytes: f32_dense={f32_b}  f32_tiled8={f32_pad_b}  i8_weights={i8_b} ({:.2}x)  total_runtime={tot_b} ({:.2}x)  film_bank_3={}",
            uncond.weight_compression_ratio(),
            uncond.compression_ratio(),
            bank.byte_size()
        );

        let (d_min, d_p50, d_p99) = bench_distilled_10k_ms(&uncond, poses);
        let (f_min, f_p50, f_p99) = bench_flat_10k_ms(&flat, poses);
        println!(
            "  10k-agent CPU (single-thread, 1250x eval_batch8): i8 min={d_min:.3}ms p50={d_p50:.3}ms p99={d_p99:.3}ms  |  f32 FlatMlp min={f_min:.3}ms p50={f_p50:.3}ms p99={f_p99:.3}ms"
        );
        println!(
            "  GPU target reference: {GPU_TARGET_MS:.1} ms (NOT MEASURED ON GPU — CPU host only; see WGSL_WORKGROUP_SPEC {} bytes metadata)",
            WGSL_WORKGROUP_SPEC.len()
        );
    }

    println!(
        "  CHECKPOINT VERDICT: {}\n",
        if all_pass { "PASS" } else { "FAIL" }
    );
    Ok(all_pass)
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_WEIGHTS_DIR));
    let poses = deterministic_pose_inputs();

    println!("Probe M1: FPINST03 -> int8 Crowd Distillation");
    println!("weights_dir: {}", dir.display());
    println!("poses={NUM_POSES}  10k_batches={BATCHES_FOR_10K}  timed_steps={TIMED_STEPS}\n");

    let mut tested = 0usize;
    let mut failed = 0usize;

    for file in CHECKPOINTS {
        let path = dir.join(file);
        if !path.is_file() {
            println!("SKIP: {} (not found)\n", path.display());
            continue;
        }
        tested += 1;
        match evaluate_checkpoint(&path, &poses) {
            Ok(true) => {}
            Ok(false) => failed += 1,
            Err(err) => {
                println!("ERROR: {} — {err}\n", path.display());
                failed += 1;
            }
        }
    }

    if tested == 0 {
        println!("KILL CRITERION VERDICT: SKIP (no FPINST03 checkpoints found in {})", dir.display());
    } else if failed == 0 {
        println!(
            "KILL CRITERION VERDICT: PASS ({tested}/{tested} checkpoints <= {KILL_MEAN_DEG}° mean joint error; GPU {GPU_TARGET_MS:.1} ms target remains CPU-only unmeasured)"
        );
    } else {
        println!(
            "KILL CRITERION VERDICT: FAIL ({failed}/{tested} checkpoints failed accuracy gate or load)"
        );
    }
}
