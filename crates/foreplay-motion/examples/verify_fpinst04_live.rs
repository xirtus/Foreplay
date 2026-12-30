// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Live pure-Rust verification and throughput benchmark for trained `FPINST04`
//! (`instinct_fpinst04_512_qat.fpinst04`) and `FPINST03`
//! (`instinct_suite5_512_qat.fpinst03`) weights through `FlowEngine`,
//! `ContactHysteresis`, and `FootLocks::solve`.

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use foreplay_motion::flow_engine::{
    ContactFlags, ContactHysteresis, EventSink, FPINST04_IN, FPINST04_POSE_OUT, FlatMlp,
    FlowBus, FlowEngine, FlowTransition, Fpinst04Model, MlpScratch, PoseFrame, StyleVector,
};
use foreplay_motion::ik::FootLocks;
use foreplay_motion::instinct::{IN, OUT, SkeletonJointMap};
use foreplay_motion::own;
use foreplay_motion::skeleton::{Globals, Rig};
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

const DEFAULT_FP04_PATH: &str = "/tmp/instinct-open-weights/instinct_fpinst04_512_qat.fpinst04";
const DEFAULT_FP03_PATH: &str = "/tmp/instinct-open-weights/instinct_suite5_512_qat.fpinst03";

fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

fn input_pose(t: f32) -> [f32; FPINST04_IN] {
    let s = t.sin();
    let c = t.cos();
    [
        0.22 + 0.10 * s,
        0.04 + 0.12 * c,
        0.16 + 0.18 * s, // LeftHand
        -0.22 - 0.10 * s,
        0.04 - 0.12 * c,
        0.16 - 0.18 * s, // RightHand
        0.10,
        -0.94 + 0.08 * s.max(0.0),
        0.22 * s, // LeftFoot
        -0.10,
        -0.94 + 0.08 * (-s).max(0.0),
        -0.22 * s, // RightFoot
        0.02 * c,
        0.72 + 0.03 * (2.0 * t).sin(),
        0.04 * c, // Head
        0.03 * c,
        0.999,
        0.02 * s, // Up
    ]
}

fn style_presets() -> [(&'static str, StyleVector); 4] {
    [
        ("uncond", StyleVector::default()),
        ("fatigue", StyleVector { fatigue: 1.0, ..Default::default() }),
        ("superhero", StyleVector { superhero_power: 1.0, ..Default::default() }),
        ("martial", StyleVector { martial_tension: 1.0, ..Default::default() }),
    ]
}

fn run() -> Result<(), String> {
    let fp04_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_FP04_PATH.to_owned());
    let fp03_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| DEFAULT_FP03_PATH.to_owned());

    let fp04_bytes =
        std::fs::read(&fp04_path).map_err(|e| format!("read {fp04_path}: {e}"))?;
    let fp03_bytes =
        std::fs::read(&fp03_path).map_err(|e| format!("read {fp03_path}: {e}"))?;

    let fp04 = Fpinst04Model::from_bytes(&fp04_bytes)
        .map_err(|e| format!("Fpinst04Model::from_bytes({fp04_path}): {e}"))?;
    let fp03 = FlatMlp::from_bytes(&fp03_bytes)
        .map_err(|e| format!("FlatMlp::from_bytes({fp03_path}): {e}"))?;

    if fp03.input_dim() != IN || fp03.output_dim() != OUT {
        return Err(format!(
            "unexpected FPINST03 dims: {}->{} (expected {IN}->{OUT})",
            fp03.input_dim(),
            fp03.output_dim()
        ));
    }
    if !fp04.mlp().has_adapters() {
        return Err("FPINST04 model missing FiLM adapters".into());
    }
    if !fp03.has_adapters() {
        return Err("FPINST03 model missing FiLM adapters".into());
    }

    println!(
        "Loaded FPINST04 OK: bytes={} sizes={:?} tile_pad_out={} adapters={} row_i8_layers={}",
        fp04_bytes.len(),
        fp04.mlp().sizes,
        fp04.tile_pad_out,
        fp04.mlp().has_adapters(),
        fp04.row_i8_scales.len(),
    );
    println!(
        "Loaded FPINST03 OK: bytes={} sizes={:?} adapters={}",
        fp03_bytes.len(),
        fp03.sizes,
        fp03.has_adapters(),
    );

    let mut scratch04 = MlpScratch::new();
    let mut scratch03 = MlpScratch::new();
    let styles = style_presets();
    let x0 = input_pose(0.0);
    let x1 = input_pose(1.57);
    let x2 = input_pose(3.14);

    // 1. Input sensitivity + unit-norm phase + zero NaN/Inf across FPINST04 and FPINST03.
    let (p0, a0) = fp04.eval_pose_and_aux(&x0, &styles[0].1, &mut scratch04);
    let (p1, a1) = fp04.eval_pose_and_aux(&x1, &styles[0].1, &mut scratch04);
    let (p2, a2) = fp04.eval_pose_and_aux(&x2, &styles[0].1, &mut scratch04);
    let mut y03_0 = [0.0f32; OUT];
    let mut y03_1 = [0.0f32; OUT];
    fp03.eval_into(&x0, &mut scratch03, &mut y03_0);
    fp03.eval_into(&x1, &mut scratch03, &mut y03_1);

    let mut max_unit_err = 0.0f32;
    for (label, pose, aux) in [("x0", &p0, &a0), ("x1", &p1, &a1), ("x2", &p2, &a2)] {
        if !pose.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite FPINST04 pose on {label}"));
        }
        if ![
            aux.sin_phase,
            aux.cos_phase,
            aux.left_foot_contact,
            aux.right_foot_contact,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(format!("non-finite FPINST04 aux on {label}"));
        }
        let unit_err = (aux.sin_phase.hypot(aux.cos_phase) - 1.0).abs();
        max_unit_err = max_unit_err.max(unit_err);
        if unit_err >= 1e-5 {
            return Err(format!("FPINST04 phase not unit norm on {label}: err={unit_err:.3e}"));
        }
        if !(0.0..=1.0).contains(&aux.left_foot_contact)
            || !(0.0..=1.0).contains(&aux.right_foot_contact)
        {
            return Err(format!("FPINST04 contact probability out of [0,1] on {label}: {aux:?}"));
        }
    }
    if !y03_0.iter().all(|v| v.is_finite()) || !y03_1.iter().all(|v| v.is_finite()) {
        return Err("non-finite FPINST03 output".into());
    }

    let fp04_in_l2_01 = l2_diff(&p0, &p1);
    let fp04_in_l2_02 = l2_diff(&p0, &p2);
    let fp04_aux_delta = (a0.sin_phase - a1.sin_phase).hypot(a0.cos_phase - a1.cos_phase)
        + (a0.left_foot_contact - a1.left_foot_contact).abs()
        + (a0.right_foot_contact - a1.right_foot_contact).abs();
    let fp03_in_l2_01 = l2_diff(&y03_0, &y03_1);
    let cross_pose_l2 = l2_diff(&p0[..FPINST04_POSE_OUT], &y03_0[..OUT]);
    println!(
        "Input sensitivity: fp04_l2(x0,x1)={fp04_in_l2_01:.4} fp04_l2(x0,x2)={fp04_in_l2_02:.4} aux_delta={fp04_aux_delta:.4} fp03_l2(x0,x1)={fp03_in_l2_01:.4} fp04_vs_fp03_l2={cross_pose_l2:.4}"
    );
    if fp04_in_l2_01 < 0.05 || fp04_in_l2_02 < 0.05 || fp03_in_l2_01 < 0.05 {
        return Err("flat pose response across distinct inputs".into());
    }
    if fp04_aux_delta < 1e-3 {
        return Err(format!("flat aux response across distinct inputs: {fp04_aux_delta}"));
    }

    // 2. FiLM style sensitivity (uncond, fatigue, superhero, martial) on both models.
    let mut y03_uncond = [0.0f32; OUT];
    fp03.eval_conditioned_into(&x0, &styles[0].1, &mut scratch03, &mut y03_uncond);
    for (name, style) in &styles[1..] {
        let (p_s, a_s) = fp04.eval_pose_and_aux(&x0, style, &mut scratch04);
        let mut y03_s = [0.0f32; OUT];
        fp03.eval_conditioned_into(&x0, style, &mut scratch03, &mut y03_s);
        let unit_err = (a_s.sin_phase.hypot(a_s.cos_phase) - 1.0).abs();
        max_unit_err = max_unit_err.max(unit_err);
        if unit_err >= 1e-5 {
            return Err(format!("FPINST04 phase not unit norm for {name}: err={unit_err:.3e}"));
        }
        if !p_s.iter().all(|v| v.is_finite()) || !y03_s.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite FiLM output for {name}"));
        }
        let d04 = l2_diff(&p_s, &p0);
        let d03 = l2_diff(&y03_s, &y03_uncond);
        println!(
            "  FiLM [{name:9}] fp04_l2={d04:.4} aux=({:+.3},{:+.3},L={:.3},R={:.3}) fp03_l2={d03:.4}",
            a_s.sin_phase, a_s.cos_phase, a_s.left_foot_contact, a_s.right_foot_contact
        );
        if d04 < 0.02 || d03 < 0.02 {
            return Err(format!("FiLM style {name} too flat: fp04_l2={d04:.4} fp03_l2={d03:.4}"));
        }
    }

    // 3. Verify chatter-free ContactHysteresis across deadband around real FPINST04 probabilities.
    let mut deadband_hyst = ContactHysteresis::default();
    let mut flips = 0u32;
    let init = deadband_hyst.update(0.82, 0.15);
    let mut prev = init;
    for k in 0..24 {
        let wobble = if k % 2 == 0 { 0.09 } else { -0.09 };
        let st = deadband_hyst.update(0.50 + wobble, 0.50 - wobble);
        if st != prev {
            flips += 1;
            prev = st;
        }
    }
    if flips != 0 {
        return Err(format!("ContactHysteresis chattered {flips} times inside deadband"));
    }
    let released = deadband_hyst.update(0.20, 0.85);
    if released != [false, true] {
        return Err(format!("ContactHysteresis did not swap cleanly: {released:?}"));
    }

    // 4. Full live pipeline: FlowEngine::step_fpinst04_aux + ContactHysteresis + FK + FootLocks::solve.
    let sk = own::skeleton();
    let rig = Rig::detect(&sk).ok_or_else(|| "Rig::detect failed on own::skeleton".to_owned())?;
    let joint_map = SkeletonJointMap::build(&sk);
    let mut engine = FlowEngine::new(sk.len());
    let mut hyst = ContactHysteresis::default();
    let mut foot_locks = FootLocks::default();
    let mut globals = Globals::default();
    let mut pose = PoseFrame::new(sk.len());
    pose.hips = Vec3::new(0.0, 0.94, 0.0);
    pose.contact = ContactFlags::LEFT_HAND;
    let bus = FlowBus::default();
    let mut events = EventSink::new();
    let dt = 1.0 / 60.0;
    let mut lock_transitions = [0u32; 2];
    let mut prev_locks = [false, false];
    let mut prev_contacts_seen = [0u32; 2];

    let steps = 180usize;
    for step in 0..steps {
        let t = step as f32 * dt * 6.0;
        let inp = input_pose(t);
        let style = styles[(step / 45) % styles.len()].1;
        if step == 90 {
            engine.arm_transition(FlowTransition {
                preserve_phase: true,
                ..FlowTransition::default()
            });
        }
        let (aux, locks) = engine.step_fpinst04_aux(
            &fp04,
            &inp,
            &style,
            1.4,
            dt,
            &joint_map,
            &mut scratch04,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        let unit_err = (aux.sin_phase.hypot(aux.cos_phase) - 1.0).abs();
        max_unit_err = max_unit_err.max(unit_err);
        if unit_err >= 1e-5 {
            return Err(format!("step {step}: phase norm err={unit_err:.3e}"));
        }
        if !pose.contact.contains(ContactFlags::LEFT_HAND) {
            return Err(format!("step {step}: non-foot LEFT_HAND flag lost"));
        }
        if !pose.phase.cycle.is_finite() || !(0.0..1.0).contains(&pose.phase.cycle) {
            return Err(format!("step {step}: invalid phase cycle {}", pose.phase.cycle));
        }

        sk.fk(pose.hips, &pose.rot[..sk.len()], &mut globals);
        foot_locks.solve(
            &sk,
            rig.legs,
            locks,
            &mut pose.rot[..sk.len()],
            pose.hips,
            &mut globals,
            dt,
        );

        for f in 0..2 {
            if locks[f] {
                prev_contacts_seen[f] += 1;
            }
            if step > 0 && locks[f] != prev_locks[f] {
                lock_transitions[f] += 1;
            }
        }
        prev_locks = locks;

        if !pose.rot[..sk.len()]
            .iter()
            .all(|q| q.is_finite() && (q.length() - 1.0).abs() < 1e-4)
        {
            return Err(format!("step {step}: non-finite or non-unit quat after FootLocks"));
        }
        if !globals.pos[..sk.len()].iter().all(|p| p.is_finite()) {
            return Err(format!("step {step}: non-finite FK position"));
        }
    }

    println!(
        "Live FlowEngine+FootLocks ({steps} steps): max_unit_err={max_unit_err:.3e} deadband_flips={flips} contact_frames={prev_contacts_seen:?} lock_transitions={lock_transitions:?}"
    );

    // 5. Release CPU throughput benchmark (steady-state cached FiLM style).
    let bench_style = StyleVector {
        confidence: 0.7,
        martial_tension: 0.5,
        ..Default::default()
    };
    let n_iters = 20_000usize;
    let mut acc = 0.0f32;
    for _ in 0..1_000 {
        let _ = FlowEngine::eval_fpinst04_into(
            &fp04,
            black_box(&x0),
            black_box(&bench_style),
            1.4,
            &joint_map,
            &mut scratch04,
            &mut hyst,
            &mut pose,
        );
        acc += pose.phase.cycle;
    }
    let t_eval = Instant::now();
    for _ in 0..n_iters {
        let _ = FlowEngine::eval_fpinst04_into(
            &fp04,
            black_box(&x0),
            black_box(&bench_style),
            1.4,
            &joint_map,
            &mut scratch04,
            &mut hyst,
            &mut pose,
        );
        acc += pose.phase.cycle;
    }
    let us_eval = t_eval.elapsed().as_secs_f64() * 1e6 / n_iters as f64;

    let t_full = Instant::now();
    for _ in 0..n_iters {
        let (_, locks) = engine.step_fpinst04_aux(
            &fp04,
            black_box(&x0),
            black_box(&bench_style),
            1.4,
            dt,
            &joint_map,
            &mut scratch04,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        sk.fk(pose.hips, &pose.rot[..sk.len()], &mut globals);
        foot_locks.solve(
            &sk,
            rig.legs,
            locks,
            &mut pose.rot[..sk.len()],
            pose.hips,
            &mut globals,
            dt,
        );
        acc += globals.pos[rig.legs[0].ankle].y;
    }
    let us_full = t_full.elapsed().as_secs_f64() * 1e6 / n_iters as f64;

    let t_03 = Instant::now();
    let mut out03 = [0.0f32; OUT];
    for _ in 0..n_iters {
        fp03.eval_conditioned_into(
            black_box(&x0),
            black_box(&bench_style),
            &mut scratch03,
            &mut out03,
        );
        acc += out03[0];
    }
    let us_03 = t_03.elapsed().as_secs_f64() * 1e6 / n_iters as f64;
    black_box(acc);

    println!(
        "Throughput (--release, {n_iters} iters, cached FiLM): fp03_eval={us_03:.2} us/agent | fp04_eval_decode_aux={us_eval:.2} us/agent | fp04_engine_fk_footlocks={us_full:.2} us/agent | style_cache_hits={} misses={}",
        scratch04.style_cache.hits(),
        scratch04.style_cache.misses(),
    );
    println!("VERDICT: PASS");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("FAIL: {msg}");
            ExitCode::FAILURE
        }
    }
}
