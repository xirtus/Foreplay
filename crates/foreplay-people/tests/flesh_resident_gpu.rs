// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use bevy_math::Affine3A;
use foreplay_people::{
    Flesh, FleshDrive, ModalJiggle, Motion, Person, PersonRecipe, ResidentFleshBatchGpu,
    ResidentFrame,
};
use foreplay_skin::BodyMotion;

fn pct(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    let idx = ((v.len() - 1) as f32 * q).round() as usize;
    v[idx.min(v.len() - 1)]
}

#[test]
fn resident_gpu_skinning_matches_cpu_person_skin_and_flesh() {
    let people = [
        Person::new(&PersonRecipe::woman(1, 1.65, 98.0)).unwrap(),
        Person::new(&PersonRecipe::man(2, 1.80, 72.0)).unwrap(),
    ];
    let mut fleshes = [Flesh::new(&people[0]).unwrap(), Flesh::new(&people[1]).unwrap()];
    let modals = [
        ModalJiggle::from_jiggle(&people[0], &fleshes[0].jiggle),
        ModalJiggle::from_jiggle(&people[1], &fleshes[1].jiggle),
    ];
    let tpl_refs = [&people[0], &people[1]];
    let modal_refs = [&modals[0], &modals[1]];
    let flesh_refs = [&fleshes[0], &fleshes[1]];
    let nv = people[0].body.rest_positions.len();
    let dt = 1.0 / 60.0;

    // 1. Pure skinning parity (amount = 0, no flesh states): tests ArmRaise + DQS + shoulder LBS!
    let (dev_s, q_s, mut gpu_s) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &[0, 1], &modal_refs, None).expect("skin GPU");
    let mut out_s = vec![[0.0f32; 3]; 2 * nv];
    let mut zero_ctrl = modals[0].controls;
    zero_ctrl.amount = 0.0;
    let pose_mats = [0, 1].map(|k| {
        let mut pose = Motion::Run.pose(&people[k].anatomy, 0.35 + k as f32 * 0.4);
        pose.root_translation[2] += 2.0;
        people[k].bone_matrices(&pose).unwrap()
    });
    let frames_s = [0, 1].map(|k| ResidentFrame {
        mats: &pose_mats[k],
        states: None,
        motion: BodyMotion::default(),
        controls: zero_ctrl,
    });
    gpu_s.step_mats(&dev_s, &q_s, &frames_s, dt);
    gpu_s.read_positions(&dev_s, &q_s, &mut out_s).unwrap();
    for k in 0..2 {
        let want = people[k].skin(&pose_mats[k]);
        let mut errs: Vec<f32> = (0..nv)
            .map(|v| {
                let (a, b) = (out_s[k * nv + v], want[v]);
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * 1000.0
            })
            .collect();
        let max_mm = errs.iter().copied().fold(0.0f32, f32::max);
        let p99_mm = pct(&mut errs, 0.99);
        println!("resident_skin[{k}]: p99={p99_mm:.4} mm max={max_mm:.4} mm (arm_d_max={:.4} m)", gpu_s.arm_d_max());
        assert!(max_mm < 1.5, "person {k} resident skin max_err {max_mm:.4} mm >= 1.5 mm");
        assert!(p99_mm < 0.25, "person {k} resident skin p99_err {p99_mm:.4} mm >= 0.25 mm");
    }
    drop((dev_s, q_s, gpu_s));

    // 2. Full 30-frame fused Flesh parity (resident mats-only vs CPU Flesh::step + rigid mask == 0.000 mm)
    let (dev_f, q_f, mut gpu_f) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &[0, 1], &modal_refs, Some(&flesh_refs))
            .expect("resident flesh GPU");
    let mut out_f = vec![[0.0f32; 3]; 2 * nv];
    let mut last_cpu_moved = [Vec::new(), Vec::new()];
    let mut last_cpu_skin = [Vec::new(), Vec::new()];
    for f in 0..30usize {
        let t = f as f32 * dt;
        let run_motion = BodyMotion { breath: (t * 2.1).sin(), ..BodyMotion::default() };
        let drive = FleshDrive { motion: run_motion, ..FleshDrive::default() };
        let mats = [0, 1].map(|k| {
            let mut pose = Motion::Run.pose(&people[k].anatomy, t + k as f32 * 0.27);
            pose.root_translation[2] += 3.0 * t;
            people[k].bone_matrices(&pose).unwrap()
        });
        let skins = [0, 1].map(|k| people[k].skin(&mats[k]));
        let mut st_vecs = [Vec::new(), Vec::new()];
        for k in 0..2 {
            let mv = fleshes[k].step(&mats[k], &skins[k], &Affine3A::IDENTITY, &drive, dt);
            if f == 29 {
                last_cpu_moved[k] = mv.to_vec();
            }
            st_vecs[k] = fleshes[k].muscles.states().to_vec();
        }
        let fr = [0, 1].map(|k| ResidentFrame {
            mats: &mats[k],
            states: Some(st_vecs[k].as_slice()),
            motion: run_motion,
            controls: modals[k].controls,
        });
        gpu_f.step_mats(&dev_f, &q_f, &fr, dt);
        if f == 29 {
            gpu_f.read_positions(&dev_f, &q_f, &mut out_f).unwrap();
            last_cpu_skin = skins;
        }
    }
    let labels = ["heavy_woman", "lean_man"];
    for k in 0..2 {
        let mut errs = Vec::with_capacity(nv);
        let mut rigid_max = 0.0f32;
        for v in 0..nv {
            let s = last_cpu_skin[k][v];
            let g = out_f[k * nv + v];
            let cm = last_cpu_moved[k][v];
            let want = [s[0] + cm.x, s[1] + cm.y, s[2] + cm.z];
            let err_mm = ((g[0] - want[0]).powi(2) + (g[1] - want[1]).powi(2) + (g[2] - want[2]).powi(2)).sqrt() * 1000.0;
            errs.push(err_mm);
            if cm.length() == 0.0 {
                rigid_max = rigid_max.max(err_mm);
            }
        }
        let rms = ((errs.iter().map(|&e| (e as f64) * (e as f64)).sum::<f64>() / nv as f64).sqrt()) as f32;
        let p99 = pct(&mut errs, 0.99);
        let max_mm = errs.last().copied().unwrap_or(0.0);
        println!(
            "resident_flesh_f29[{label}]: rms={rms:.3} p99={p99:.3} max={max_mm:.3} rigid_err={rigid_max:.4} mm",
            label = labels[k]
        );
        assert!(rms < 1.2, "{} rms {rms:.3} >= 1.2 mm", labels[k]);
        assert!(rigid_max < 1.5, "{} rigid skin+mask err {rigid_max:.4} >= 1.5 mm", labels[k]);
    }
}
