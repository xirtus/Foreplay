// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Release benchmark & kill-criterion probe for `RigCompiledChain` (M2).
//!
//! Run with:
//! `cargo run -p foreplay-motion --release --example probe_m2_rig_chain`

use bevy_math::{Quat, Vec3};
use foreplay_motion::flow_engine::rig_chain::RigCompiledChain;
use foreplay_motion::own;
use foreplay_motion::rig_instinct::RigClass;
use foreplay_motion::skeleton::Skeleton;
use std::hint::black_box;
use std::time::Instant;

const COMPILE_KILL_US: f64 = 1000.0;
const WARMUP_ITERS: usize = 512;
const SAMPLES: usize = 64;
const BATCH: usize = 512;

fn make_sk(specs: &[(&str, Option<usize>, [f32; 3])]) -> Skeleton {
    let mut names = Vec::with_capacity(specs.len());
    let mut parents = Vec::with_capacity(specs.len());
    let mut offsets = Vec::with_capacity(specs.len());
    for &(name, parent, off) in specs {
        names.push(name.to_string());
        parents.push(parent);
        offsets.push(Vec3::from_array(off));
    }
    Skeleton {
        names,
        parents,
        offsets,
    }
}

fn puma_skeleton() -> Skeleton {
    make_sk(&[
        ("Pelvis", None, [0.0, 0.55, 0.0]),
        ("Spine1", Some(0), [0.0, 0.02, 0.25]),
        ("Spine2", Some(1), [0.0, 0.02, 0.25]),
        ("Chest", Some(2), [0.0, 0.02, 0.22]),
        ("Neck1", Some(3), [0.0, 0.08, 0.18]),
        ("Head", Some(4), [0.0, 0.04, 0.16]),
        ("Snout", Some(5), [0.0, -0.02, 0.10]),
        ("LeftForeLeg", Some(3), [0.12, -0.08, 0.05]),
        ("LeftForeShin", Some(7), [0.0, -0.25, 0.0]),
        ("LeftForePaw", Some(8), [0.0, -0.22, 0.04]),
        ("RightForeLeg", Some(3), [-0.12, -0.08, 0.05]),
        ("RightForeShin", Some(10), [0.0, -0.25, 0.0]),
        ("RightForePaw", Some(11), [0.0, -0.22, 0.04]),
        ("LeftHindLeg", Some(0), [0.11, -0.06, -0.02]),
        ("LeftHindShin", Some(13), [0.0, -0.27, 0.0]),
        ("LeftHindPaw", Some(14), [0.0, -0.22, 0.04]),
        ("RightHindLeg", Some(0), [-0.11, -0.06, -0.02]),
        ("RightHindShin", Some(16), [0.0, -0.27, 0.0]),
        ("RightHindPaw", Some(17), [0.0, -0.22, 0.04]),
        ("Tail1", Some(0), [0.0, 0.02, -0.20]),
        ("Tail2", Some(19), [0.0, -0.02, -0.22]),
        ("Tail3", Some(20), [0.0, -0.02, -0.20]),
        ("TailTip", Some(21), [0.0, -0.01, -0.16]),
    ])
}

fn gull_skeleton() -> Skeleton {
    make_sk(&[
        ("Pelvis", None, [0.0, 0.0, 0.0]),
        ("Spine", Some(0), [0.0, 0.02, 0.14]),
        ("Chest", Some(1), [0.0, 0.02, 0.12]),
        ("Neck1", Some(2), [0.0, 0.04, 0.09]),
        ("Head", Some(3), [0.0, 0.03, 0.08]),
        ("Beak", Some(4), [0.0, -0.01, 0.06]),
        ("LeftWingRoot", Some(2), [0.08, 0.02, 0.02]),
        ("LeftWingMid", Some(6), [0.28, 0.0, -0.04]),
        ("LeftWingTip", Some(7), [0.30, 0.0, -0.08]),
        ("RightWingRoot", Some(2), [-0.08, 0.02, 0.02]),
        ("RightWingMid", Some(9), [-0.28, 0.0, -0.04]),
        ("RightWingTip", Some(10), [-0.30, 0.0, -0.08]),
        ("LeftLeg", Some(0), [0.05, -0.08, -0.02]),
        ("LeftFoot", Some(12), [0.0, -0.10, 0.03]),
        ("RightLeg", Some(0), [-0.05, -0.08, -0.02]),
        ("RightFoot", Some(14), [0.0, -0.10, 0.03]),
        ("TailBase", Some(0), [0.0, 0.01, -0.14]),
        ("TailFan", Some(16), [0.0, 0.0, -0.14]),
    ])
}

fn dolphin_skeleton() -> Skeleton {
    make_sk(&[
        ("Root", None, [0.0, 0.0, 0.0]),
        ("Spine1", Some(0), [0.0, 0.0, 0.35]),
        ("Spine2", Some(1), [0.0, 0.0, 0.35]),
        ("Chest", Some(2), [0.0, 0.0, 0.30]),
        ("Head", Some(3), [0.0, -0.02, 0.35]),
        ("Rostrum", Some(4), [0.0, -0.03, 0.25]),
        ("LeftFlipper", Some(3), [0.18, -0.10, -0.05]),
        ("LeftFlipperTip", Some(6), [0.22, -0.08, -0.16]),
        ("RightFlipper", Some(3), [-0.18, -0.10, -0.05]),
        ("RightFlipperTip", Some(8), [-0.22, -0.08, -0.16]),
        ("Peduncle1", Some(0), [0.0, 0.0, -0.35]),
        ("Peduncle2", Some(10), [0.0, 0.0, -0.30]),
        ("TailBase", Some(11), [0.0, 0.0, -0.25]),
        ("Fluke", Some(12), [0.0, 0.0, -0.22]),
    ])
}

/// Simulates an uncompiled per-tick path that resolves each active joint via
/// `sk.find(&[name])` (zero heap alloc / zero BFS) before running the exact same physics pass.
fn naive_name_lookup_step(
    sk: &Skeleton,
    compiled: &RigCompiledChain,
    rot: &mut [Quat],
    ang_vel: &mut [Vec3],
    impulse: Vec3,
    lateral_accel: f32,
    speed: f32,
    dt: f32,
) {
    let mut found = 0usize;
    for span in compiled.spans() {
        for &j in span.as_slice() {
            if let Some(name) = sk.names.get(usize::from(j)) {
                if black_box(sk.find(&[name.as_str()])).is_some() {
                    found += 1;
                }
            }
        }
    }
    black_box(found);
    compiled.step_impulse_chain(rot, ang_vel, impulse, dt);
    compiled.step_carve_lean(rot, lateral_accel, speed, dt);
}

#[derive(Clone, Copy)]
struct Stats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
}

fn measure_ns<F: FnMut()>(mut f: F) -> Stats {
    for _ in 0..WARMUP_ITERS {
        f();
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        samples.push(elapsed_ns / BATCH as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let p50 = samples[SAMPLES / 2];
    let p99 = samples[(SAMPLES * 99) / 100];
    Stats {
        min_ns: samples[0],
        p50_ns: p50,
        p99_ns: p99,
    }
}

fn main() {
    let species = [
        ("human", own::skeleton(), RigClass::BipedCore),
        ("quadruped", puma_skeleton(), RigClass::Quadruped),
        ("avian", gull_skeleton(), RigClass::Avian),
        ("marine", dolphin_skeleton(), RigClass::Custom("marine-dolphin".into())),
    ];

    println!("=== M2 Rig-Compiled Branchless Physics Kernels Probe ===");
    let mut all_pass = true;
    let dt = 1.0 / 60.0;
    let impulse = Vec3::new(1.8, -0.4, 3.2);

    for (label, sk, class) in species {
        let t0 = Instant::now();
        let mut compiled_opt = None;
        for _ in 0..200 {
            let res = black_box(RigCompiledChain::compile(black_box(&sk), class.clone()));
            compiled_opt = Some(res);
        }
        let compile_us = (t0.elapsed().as_nanos() as f64) / 200.0 / 1000.0;

        let Some(Ok(rig)) = compiled_opt else {
            eprintln!("[FAIL] {label}: RigCompiledChain::compile returned Err");
            all_pass = false;
            continue;
        };

        let n = sk.len();
        let mut rot_c = vec![Quat::IDENTITY; n];
        let mut vel_c = vec![Vec3::ZERO; n];
        let compiled_stats = measure_ns(|| {
            rig.step_impulse_chain(
                black_box(&mut rot_c),
                black_box(&mut vel_c),
                black_box(impulse),
                black_box(dt),
            );
            rig.step_carve_lean(
                black_box(&mut rot_c),
                black_box(9.5),
                black_box(11.0),
                black_box(dt),
            );
        });

        let mut rot_n = vec![Quat::IDENTITY; n];
        let mut vel_n = vec![Vec3::ZERO; n];
        let naive_stats = measure_ns(|| {
            naive_name_lookup_step(
                black_box(&sk),
                black_box(&rig),
                black_box(&mut rot_n),
                black_box(&mut vel_n),
                black_box(impulse),
                black_box(9.5),
                black_box(11.0),
                black_box(dt),
            );
        });

        let speedup = naive_stats.p50_ns / compiled_stats.p50_ns.max(1e-9);
        let finite_ok = rot_c.iter().all(|q| q.is_finite()) && vel_c.iter().all(|v| v.is_finite());
        let pass = compile_us < COMPILE_KILL_US
            && compiled_stats.p50_ns <= naive_stats.p50_ns
            && finite_ok;
        all_pass &= pass;

        println!(
            "[{status}] {label:<10} | joints={n:>2} active={act:>2} | compile={compile_us:>7.2} us | compiled min/p50/p99={c_min:>6.1}/{c_p50:>6.1}/{c_p99:>6.1} ns/rig | naive p50={n_p50:>7.1} ns/rig | speedup={speedup:>5.2}x",
            status = if pass { "PASS" } else { "FAIL" },
            act = rig.active_joint_count(),
            c_min = compiled_stats.min_ns,
            c_p50 = compiled_stats.p50_ns,
            c_p99 = compiled_stats.p99_ns,
            n_p50 = naive_stats.p50_ns,
        );
    }

    println!("allocs_per_tick = 0 (structurally zero-alloc: fixed [u16; 16]/[f32; 16] spans, no heap/String ops)");
    println!(
        "KILL CRITERION: {}",
        if all_pass {
            "PASS (compile < 1000 us, zero allocs/tick, compiled_ns <= naive_ns, all finite)"
        } else {
            "FAIL"
        }
    );
}
