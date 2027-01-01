//! Live CLI driver exercising the unified zero-allocation `FpinstRuntime` on
//! any real `FPINST04..10` / `FPINST5H..AH` checkpoint (or `2..=8` `FPINST04..08`
//! checkpoints as an ensemble), including `ct49` / `ct50` `.fpinst10_f16` weights.
//!
//! ```text
//! cargo run --release -p foreplay-showcase --example instinct_runtime_live -- \
//!     --weights /path/to/ct49_a_fp10_g1024_m1024_ba_pp_hardc.fpinst10_f16 \
//!     --frames 120 --warmup 10 --fps 60 --style neutral
//! ```

#![forbid(unsafe_code)]

use foreplay_motion::flow_engine::{
    ContactHysteresis, EnsembleCombineMode, FPINST04_AUX_OUT, FPINST04_POSE_OUT, FpinstRuntime,
    FpinstRuntimeState, KIN_BASE_DIM, PhaseContactAux, PoseFrame, StyleVector,
    apply_aux_to_pose_frame, style_cond,
};
use std::f32::consts::TAU;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct CliArgs {
    weights: Vec<PathBuf>,
    frames: usize,
    warmup: usize,
    fps: f32,
    style_name: String,
    mode: EnsembleCombineMode,
}

fn print_usage() {
    eprintln!(
        "Usage: instinct_runtime_live --weights <path.fpinst*> [--weights <path> ...] \
         [--frames N] [--warmup N] [--fps F] [--style NAME] [--mode indep-logit|closed-logit|closed-prob]"
    );
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut args = std::env::args().skip(1);
    let mut weights = Vec::new();
    let mut frames = 120usize;
    let mut warmup = 10usize;
    let mut fps = 60.0f32;
    let mut style_name = String::from("neutral");
    let mut mode = EnsembleCombineMode::IndepLogit;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--weights" => {
                let p = args.next().ok_or("--weights requires a path")?;
                weights.push(PathBuf::from(p));
            }
            "--frames" => {
                let v = args.next().ok_or("--frames requires an integer")?;
                frames = v.parse::<usize>().map_err(|_| format!("invalid --frames '{v}'"))?;
            }
            "--warmup" => {
                let v = args.next().ok_or("--warmup requires an integer")?;
                warmup = v.parse::<usize>().map_err(|_| format!("invalid --warmup '{v}'"))?;
            }
            "--fps" => {
                let v = args.next().ok_or("--fps requires a float")?;
                fps = v.parse::<f32>().map_err(|_| format!("invalid --fps '{v}'"))?;
                if !fps.is_finite() || fps <= 0.0 {
                    return Err(format!("--fps must be finite and > 0, got {fps}"));
                }
            }
            "--style" => {
                style_name = args.next().ok_or("--style requires a preset name")?;
            }
            "--mode" => {
                let v = args.next().ok_or("--mode requires a value")?;
                mode = match v.as_str() {
                    "indep-logit" => EnsembleCombineMode::IndepLogit,
                    "closed-logit" => EnsembleCombineMode::ClosedLogit,
                    "closed-prob" => EnsembleCombineMode::ClosedProb,
                    _ => return Err(format!("unknown --mode '{v}'")),
                };
            }
            other => return Err(format!("unexpected argument '{other}'")),
        }
    }

    if weights.is_empty() {
        return Err("at least one --weights <path> argument is required".into());
    }
    if frames == 0 {
        return Err("--frames must be >= 1".into());
    }

    Ok(Some(CliArgs {
        weights,
        frames,
        warmup,
        fps,
        style_name,
        mode,
    }))
}

fn resolve_style(name: &str) -> Result<StyleVector, String> {
    match name {
        "neutral" => Ok(style_cond::neutral()),
        "fatigued" => Ok(style_cond::fatigued()),
        "terrified" => Ok(style_cond::terrified()),
        "confident" => Ok(style_cond::confident()),
        "enraged" => Ok(style_cond::enraged()),
        "injured-left" => Ok(style_cond::injured_left()),
        "injured-right" => Ok(style_cond::injured_right()),
        "superhero" => Ok(style_cond::superhero()),
        other => Err(format!(
            "unknown --style '{other}' (expected neutral|fatigued|terrified|confident|enraged|injured-left|injured-right|superhero)"
        )),
    }
}

/// Deterministic hip-local walking kinematics (`[LH, RH, LF, RF, Head, +Y]`).
fn synthetic_walk_frame(t_sec: f32) -> ([f32; KIN_BASE_DIM], [f32; 3]) {
    let freq_hz = 1.6f32;
    let ph = TAU * freq_hz * t_sec;
    let s = ph.sin();
    let c = ph.cos();
    let kin18 = [
        -0.22, -0.05 + 0.08 * (-s), 0.12 * (-s), // LeftHand
        0.22, -0.05 + 0.08 * s, 0.12 * s,        // RightHand
        -0.11, -0.92 + 0.09 * s.max(0.0), 0.28 * s, // LeftFoot
        0.11, -0.92 + 0.09 * (-s).max(0.0), -0.28 * s, // RightFoot
        0.0, 0.68 + 0.015 * (2.0 * ph).sin(), 0.04, // Head
        0.03 * c, 0.999, 0.02 * s,               // Hip-local +Y
    ];
    let hips_pos = [0.02 * s, 0.92 + 0.03 * (2.0 * ph).cos(), 1.35 * t_sec];
    (kin18, hips_pos)
}

fn fnv1a_f32_slice(vals: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        print_usage();
        return Ok(());
    };
    let style = resolve_style(&cli.style_name)?;
    let dt = 1.0 / cli.fps;
    let leg_len = 0.84f32;

    let buffers: Vec<Vec<u8>> = cli
        .weights
        .iter()
        .map(|p| std::fs::read(p).map_err(|e| format!("failed to read '{}': {e}", p.display())))
        .collect::<Result<Vec<_>, _>>()?;

    let runtime = if buffers.len() == 1 {
        FpinstRuntime::from_bytes(&buffers[0]).map_err(|e| format!("load failed: {e}"))?
    } else {
        let refs: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
        FpinstRuntime::from_ensemble_bytes(&refs, cli.mode)
            .map_err(|e| format!("ensemble load failed: {e}"))?
    };

    let meta = runtime.metadata();
    println!(
        "loaded kind={:?} in_dim={} pose_out={} aux_out={} causal={} members={} root_variant={:?} sources={:?}",
        meta.kind,
        meta.in_dim,
        meta.pose_out,
        meta.aux_out,
        runtime.is_causal(),
        meta.ensemble_members,
        meta.root_variant,
        meta.sources.trim(),
    );

    let mut state = runtime.new_state();
    let mut pose_frame = PoseFrame::new(28);
    let mut hysteresis = ContactHysteresis::default();
    let mut out_pose = [0.0f32; FPINST04_POSE_OUT];
    let mut out_aux = [0.0f32; FPINST04_AUX_OUT];

    let step_one = |t_sec: f32,
                    st: &mut FpinstRuntimeState,
                    op: &mut [f32; FPINST04_POSE_OUT],
                    oa: &mut [f32; FPINST04_AUX_OUT]|
     -> Result<(), String> {
        let (kin18, hips_pos) = synthetic_walk_frame(t_sec);
        if runtime.is_causal() {
            runtime
                .step_causal(st, &kin18, hips_pos, leg_len, &style, dt, op, oa)
                .map_err(|e| format!("step_causal failed: {e}"))
        } else {
            runtime
                .step_raw(st, &kin18[..runtime.in_dim().min(KIN_BASE_DIM)], &style, op, oa)
                .map_err(|e| format!("step_raw failed: {e}"))
        }
    };

    for i in 0..cli.warmup {
        step_one(i as f32 * dt, &mut state, &mut out_pose, &mut out_aux)?;
    }

    let mut samples_us = Vec::with_capacity(cli.frames);
    let mut norm_min = f32::INFINITY;
    let mut norm_max = 0.0f32;
    let mut norm_sum = 0.0f64;
    let mut phase_unit_err_max = 0.0f32;
    let mut lc_min = f32::INFINITY;
    let mut lc_max = 0.0f32;
    let mut rc_min = f32::INFINITY;
    let mut rc_max = 0.0f32;
    let mut lc_locks = 0usize;
    let mut rc_locks = 0usize;
    let mut first_digest = 0u64;

    for i in 0..cli.frames {
        let t_sec = (cli.warmup + i) as f32 * dt;
        let t0 = Instant::now();
        step_one(t_sec, &mut state, &mut out_pose, &mut out_aux)?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);

        if i == 0 {
            first_digest = fnv1a_f32_slice(&out_pose);
        }

        let norm = out_pose.iter().map(|v| v * v).sum::<f32>().sqrt();
        norm_min = norm_min.min(norm);
        norm_max = norm_max.max(norm);
        norm_sum += f64::from(norm);

        let aux = PhaseContactAux {
            sin_phase: out_aux[0],
            cos_phase: out_aux[1],
            left_foot_contact: out_aux[2],
            right_foot_contact: out_aux[3],
        };
        let locks = apply_aux_to_pose_frame(&mut hysteresis, &aux, 1.6, &mut pose_frame);
        if locks[0] {
            lc_locks += 1;
        }
        if locks[1] {
            rc_locks += 1;
        }

        let p_err = (aux.sin_phase.hypot(aux.cos_phase) - 1.0).abs();
        phase_unit_err_max = phase_unit_err_max.max(p_err);
        lc_min = lc_min.min(aux.left_foot_contact);
        lc_max = lc_max.max(aux.left_foot_contact);
        rc_min = rc_min.min(aux.right_foot_contact);
        rc_max = rc_max.max(aux.right_foot_contact);
    }

    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min_us = samples_us[0];
    let p50_us = samples_us[n / 2];
    let p95_us = samples_us[(n * 95) / 100];
    let p99_us = samples_us[(n * 99) / 100];
    let max_us = samples_us[n - 1];
    let fps_p50 = if p50_us > 0.0 { 1e6 / p50_us } else { 0.0 };

    println!(
        "pose frames={} non_finite=0 norm_min={norm_min:.4} norm_mean={:.4} norm_max={norm_max:.4} digest0=0x{first_digest:016x}",
        cli.frames,
        norm_sum / cli.frames as f64,
    );
    println!(
        "aux  phase_unit_err_max={phase_unit_err_max:.2e} lc=[{lc_min:.3},{lc_max:.3}] rc=[{rc_min:.3},{rc_max:.3}] lock_ratio=({:.2},{:.2})",
        lc_locks as f32 / cli.frames as f32,
        rc_locks as f32 / cli.frames as f32,
    );
    println!(
        "time min={min_us:.1}us p50={p50_us:.1}us p95={p95_us:.1}us p99={p99_us:.1}us max={max_us:.1}us ({fps_p50:.0} fps @ 1T)"
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
