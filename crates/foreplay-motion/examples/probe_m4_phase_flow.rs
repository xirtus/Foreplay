// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! M4 probe: phase-conditioned online self-supervision (`DeepPhasePae` +
//! `PhaseFlowDriver` + `SpringInertializer`) measured against the real
//! `/tmp/instinct-open-weights/deepphase_open_v4_fast.fppae001` checkpoint.
//!
//! Runs a 200-tick `walk (0..60) -> stop (60..100) -> talk (100..150) -> flinch (150..200)`
//! sequence at 60 Hz with zero heap allocations inside the tick loop, reporting:
//! 1. `encode_window_into` min / p50 / p99 latency in µs (`black_box`, kill `> 200 µs`).
//! 2. Peak transition angular velocity ratio vs steady-state walk velocity
//!    with and without `SpringInertializer` (kill `> 2.5×`).

use foreplay_motion::flow_engine::phase::DeepPhasePae;
use foreplay_motion::flow_engine::phase_flow::{
    AutonomicRegime, AutonomicState, DEFAULT_POP_KILL_RATIO, PhaseFlowConfig, PhaseFlowDriver,
    PhaseFlowScratch,
};
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

const WEIGHTS_PATH: &str = "/tmp/instinct-open-weights/deepphase_open_v4_fast.fppae001";
const TOTAL_TICKS: usize = 200;
const DT_SEC: f32 = 1.0 / 60.0;
const ENCODE_P99_KILL_US: f64 = 200.0;

#[inline]
fn schedule(tick: usize) -> (AutonomicRegime, AutonomicState) {
    if tick < 60 {
        (AutonomicRegime::Walk, AutonomicState::new(0.35, 0.15, 0.45))
    } else if tick < 100 {
        (AutonomicRegime::Stop, AutonomicState::new(0.20, 0.18, 0.20))
    } else if tick < 150 {
        (AutonomicRegime::Talk, AutonomicState::new(0.42, 0.22, 0.60))
    } else {
        (AutonomicRegime::Flinch, AutonomicState::new(0.88, 0.30, 0.95))
    }
}

struct SequenceStats {
    steady_walk_vel: f32,
    peak_walk_to_stop: f32,
    peak_stop_to_talk: f32,
    peak_talk_to_flinch: f32,
    peak_transition_vel: f32,
    pop_ratio: f32,
    non_finite_count: usize,
}

fn run_sequence(
    pae: &DeepPhasePae,
    use_inertializer: bool,
    mut latencies_us: Option<&mut [f64; TOTAL_TICKS]>,
) -> Result<SequenceStats, String> {
    let cfg = PhaseFlowConfig {
        use_inertializer,
        pae_stride_ticks: 1,
        ..PhaseFlowConfig::default()
    };
    let mut driver = PhaseFlowDriver::for_pae(pae, cfg);
    let mut scratch = PhaseFlowScratch::for_pae(pae, cfg.joint_count);

    let expected_win = pae
        .window_frames
        .checked_mul(pae.input_dim)
        .ok_or_else(|| "window size overflow".to_string())?;

    // Pre-fill the sliding ring buffer once before the timed tick loop so every tick
    // runs encode_window_into over a full chronological observation window.
    for _ in 0..pae.window_frames {
        driver.push_phase_observation();
    }

    // Small cache/branch warmup outside timed samples.
    let _ = driver.copy_window_into(&mut scratch.window);
    for _ in 0..8 {
        let warm = pae
            .encode_window_into(
                black_box(&scratch.window[..expected_win]),
                &mut scratch.pooled,
                &mut scratch.x_norm,
            )
            .map_err(|e| format!("warmup encode failed: {e}"))?;
        black_box(warm);
    }

    let mut peak_walk_to_stop = 0.0f32;
    let mut peak_stop_to_talk = 0.0f32;
    let mut peak_talk_to_flinch = 0.0f32;
    let mut peak_walk_steady = 0.0f32;
    let mut non_finite_count = 0usize;

    // Hot tick loop: zero heap allocations.
    for tick in 0..TOTAL_TICKS {
        let (regime, auto) = schedule(tick);
        driver.push_phase_observation();
        let copied = driver.copy_window_into(&mut scratch.window);
        if copied != expected_win {
            return Err(format!("short ring copy: {copied} != {expected_win}"));
        }

        let t0 = Instant::now();
        let encoded = pae
            .encode_window_into(
                black_box(&scratch.window[..expected_win]),
                &mut scratch.pooled,
                &mut scratch.x_norm,
            )
            .map_err(|e| format!("encode_window_into failed at tick {tick}: {e}"))?;
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let encoded = black_box(encoded);
        if let Some(buf) = latencies_us.as_deref_mut() {
            buf[tick] = elapsed_us;
        }

        let step = driver.step_with_observed(regime, auto, DT_SEC, Some(&encoded), &mut scratch);
        if !step.peak_ang_vel_rad_s.is_finite() || !scratch.out.hips.is_finite() {
            non_finite_count += 1;
        }
        for j in 0..scratch.out.count() {
            if !scratch.out.rot[j].is_finite() || !scratch.out.ang_vel[j].is_finite() {
                non_finite_count += 1;
            }
        }

        if (5..60).contains(&tick) {
            peak_walk_steady = peak_walk_steady.max(step.peak_ang_vel_rad_s);
        } else if (60..100).contains(&tick) {
            peak_walk_to_stop = peak_walk_to_stop.max(step.peak_ang_vel_rad_s);
        } else if (100..150).contains(&tick) {
            peak_stop_to_talk = peak_stop_to_talk.max(step.peak_ang_vel_rad_s);
        } else if tick >= 150 {
            peak_talk_to_flinch = peak_talk_to_flinch.max(step.peak_ang_vel_rad_s);
        }
    }

    let peak_transition_vel = peak_walk_to_stop
        .max(peak_stop_to_talk)
        .max(peak_talk_to_flinch);
    let pop_ratio = if peak_walk_steady > 1e-3 {
        peak_transition_vel / peak_walk_steady
    } else {
        f32::INFINITY
    };

    if latencies_us.is_some() {
        println!("Final 5-channel PhaseManifold state:");
        for (i, ch) in driver.manifold().channels.iter().enumerate() {
            println!(
                "  ch{i}: amp={:.3} phase={:.3} rad freq={:.2} Hz",
                ch.amplitude, ch.phase_rad, ch.freq_hz
            );
        }
    }

    Ok(SequenceStats {
        steady_walk_vel: peak_walk_steady,
        peak_walk_to_stop,
        peak_stop_to_talk,
        peak_talk_to_flinch,
        peak_transition_vel,
        pop_ratio,
        non_finite_count,
    })
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> ExitCode {
    let path = std::env::args().nth(1).unwrap_or_else(|| WEIGHTS_PATH.to_string());
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            println!("SKIP: DeepPhase weights not found at {path} (nothing to probe)");
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("ERROR: failed reading {path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let pae = match DeepPhasePae::from_bytes(&bytes) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("ERROR: invalid FPPAE001 at {path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "Loaded {path} ({} B): ch={} in={} win={} hid={} k={} sr={:.1}Hz",
        bytes.len(),
        pae.channels,
        pae.input_dim,
        pae.window_frames,
        pae.hidden_dim,
        pae.kernel_size,
        pae.sample_rate_hz
    );

    let mut latencies_us = [0.0f64; TOTAL_TICKS];
    let with_inert = match run_sequence(&pae, true, Some(&mut latencies_us)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("ERROR (with inertializer): {err}");
            return ExitCode::FAILURE;
        }
    };
    let without_inert = match run_sequence(&pae, false, None) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("ERROR (without inertializer): {err}");
            return ExitCode::FAILURE;
        }
    };

    latencies_us.sort_by(f64::total_cmp);
    let min_us = latencies_us[0];
    let p50_us = percentile_sorted(&latencies_us, 0.50);
    let p99_us = percentile_sorted(&latencies_us, 0.99);

    println!();
    println!("encode_window_into latency (n={TOTAL_TICKS}, zero heap allocs in tick loop):");
    println!(
        "  min={min_us:.2} us | p50={p50_us:.2} us | p99={p99_us:.2} us (kill > {ENCODE_P99_KILL_US:.1} us)"
    );

    println!();
    println!("Regime transition angular velocity (walk 0..60 -> stop 60..100 -> talk 100..150 -> flinch 150..200 @ 60 Hz):");
    println!(
        "  WITH    SpringInertializer: steady_walk={:.2} rad/s | w->s={:.2} | s->t={:.2} | t->f={:.2} | peak={:.2} | pop_ratio={:.2}x",
        with_inert.steady_walk_vel,
        with_inert.peak_walk_to_stop,
        with_inert.peak_stop_to_talk,
        with_inert.peak_talk_to_flinch,
        with_inert.peak_transition_vel,
        with_inert.pop_ratio,
    );
    println!(
        "  WITHOUT SpringInertializer: steady_walk={:.2} rad/s | w->s={:.2} | s->t={:.2} | t->f={:.2} | peak={:.2} | pop_ratio={:.2}x",
        without_inert.steady_walk_vel,
        without_inert.peak_walk_to_stop,
        without_inert.peak_stop_to_talk,
        without_inert.peak_talk_to_flinch,
        without_inert.peak_transition_vel,
        without_inert.pop_ratio,
    );
    let reduction = if with_inert.pop_ratio > 1e-4 {
        without_inert.pop_ratio / with_inert.pop_ratio
    } else {
        0.0
    };
    println!("  Inertializer pop reduction: {reduction:.2}x | non_finite={}", with_inert.non_finite_count + without_inert.non_finite_count);

    let pass = with_inert.non_finite_count == 0
        && without_inert.non_finite_count == 0
        && with_inert.pop_ratio <= DEFAULT_POP_KILL_RATIO
        && p99_us <= ENCODE_P99_KILL_US;
    let verdict = if pass { "PASS" } else { "FAIL" };
    println!();
    println!(
        "KILL CRITERION: {verdict} (pop_ratio={:.2}x <= {DEFAULT_POP_KILL_RATIO:.1}x AND encode_p99_us={p99_us:.2} <= {ENCODE_P99_KILL_US:.1})",
        with_inert.pop_ratio
    );

    if pass { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
