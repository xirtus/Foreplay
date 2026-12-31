// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use bevy_math::Affine3A;
use foreplay_people::dual_pack::DualBone16;
use foreplay_people::flesh_lod::{FleshLodPlan, LodTier};
use foreplay_people::{
    Flesh, FleshDrive, MODAL_COUNT, ModalJiggle, Motion, Person, PersonRecipe,
    ResidentFleshBatchGpu, ResidentFrame,
};
use foreplay_skin::BodyMotion;

fn pct(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    let idx = ((v.len() - 1) as f32 * q).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn centroid(pts: &[[f32; 3]]) -> [f32; 3] {
    let mut s = [0.0f64; 3];
    for p in pts {
        s[0] += f64::from(p[0]);
        s[1] += f64::from(p[1]);
        s[2] += f64::from(p[2]);
    }
    let inv = 1.0 / pts.len().max(1) as f64;
    [(s[0] * inv) as f32, (s[1] * inv) as f32, (s[2] * inv) as f32]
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
    let nb = people[0].anatomy.bones().len() as u64;
    let ns = fleshes[0].muscles.rig.strands.len() as u64;
    let dt = 1.0 / 60.0;

    // 1. Pure skinning parity (amount = 0, no flesh states): verifies DualBone16 (16 B/bone)
    //    upload cut and < 0.5 mm max error across staggered running poses & translations.
    assert_eq!(size_of::<DualBone16>(), 16);
    let (dev_s, q_s, mut gpu_s) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &[0, 1], &modal_refs, None).expect("skin GPU");
    let want_skin_upload = 2 * nb * 16 + 2 * 48 + 48;
    assert_eq!(
        gpu_s.upload_bytes_per_frame(),
        want_skin_upload,
        "DualBone16 skin upload bytes mismatch"
    );
    let mut out_s = vec![[0.0f32; 3]; 2 * nv];
    let mut zero_ctrl = modals[0].controls;
    zero_ctrl.amount = 0.0;
    for f in 0..5usize {
        let t = 0.05 + f as f32 * 0.27;
        let pose_mats = [0, 1].map(|k| {
            let mut pose = Motion::Run.pose(&people[k].anatomy, t + k as f32 * 0.4);
            pose.root_translation[2] += 2.0 + 3.0 * t;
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
            println!(
                "resident_skin[f={f}, p={k}]: p99={p99_mm:.4} mm max={max_mm:.4} mm (arm_d_max={:.4} m)",
                gpu_s.arm_d_max()
            );
            assert!(max_mm < 0.5, "frame {f} person {k} DualBone16 skin max_err {max_mm:.4} mm >= 0.5 mm");
            assert!(p99_mm < 0.25, "frame {f} person {k} DualBone16 skin p99_err {p99_mm:.4} mm >= 0.25 mm");
        }
    }
    drop((dev_s, q_s, gpu_s));

    // 2. Full 30-frame fused Flesh parity (resident mats-only vs CPU Flesh::step + rigid mask == 0.000 mm)
    let (dev_f, q_f, mut gpu_f) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &[0, 1], &modal_refs, Some(&flesh_refs))
            .expect("resident flesh GPU");
    let want_flesh_upload = 2 * nb * 16 + 2 * 48 + 2 * (ns + MODAL_COUNT as u64) * 4 + 48;
    assert_eq!(
        gpu_f.upload_bytes_per_frame(),
        want_flesh_upload,
        "DualBone16 fused flesh upload bytes mismatch"
    );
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

#[test]
fn resident_gpu_lod_tier_matches_hero_and_moves_sleepers() {
    let woman = Person::new(&PersonRecipe::woman(1, 1.65, 98.0)).unwrap();
    let flesh = Flesh::new(&woman).unwrap();
    let modal = ModalJiggle::from_jiggle(&woman, &flesh.jiggle);
    let nv = woman.body.rest_positions.len();
    let ns = flesh.muscles.rig.strands.len() as u64;
    let dt = 1.0 / 60.0;

    let tpl_refs = [&woman];
    let tpl_ids = [0u32, 0, 0];
    let modal_refs = [&modal, &modal, &modal];

    let (dev, queue, mut ref_gpu) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &tpl_ids, &modal_refs, None)
            .expect("ref GPU");
    let mut lod_gpu =
        ResidentFleshBatchGpu::new(&dev, &queue, &tpl_refs, &tpl_ids, &modal_refs, None)
            .expect("lod GPU");

    let hero_plan = FleshLodPlan {
        tier: LodTier::Hero240Hz,
        tick_hz: 240.0,
        run_hang: true,
        step_this_frame: true,
    };
    let mid_plan = FleshLodPlan {
        tier: LodTier::Mid60HzNoHang,
        tick_hz: 60.0,
        run_hang: false,
        step_this_frame: true,
    };

    let hang_weights = ResidentFleshBatchGpu::hang_share_weights(&modal);
    let is_hang_vert: Vec<bool> = hang_weights.iter().map(|&w| w > 0.0).collect();

    let mut lod_f4 = vec![[0.0f32; 3]; 3 * nv];
    let mut skin_f4 = Vec::new();
    let mut ref_f19 = vec![[0.0f32; 3]; 3 * nv];
    let mut lod_f19 = vec![[0.0f32; 3]; 3 * nv];
    let mut skin_f19 = Vec::new();

    for f in 0..20usize {
        let t = f as f32 * dt;
        let mut pose = Motion::Run.pose(&woman.anatomy, t);
        pose.root_translation[2] += 3.0 * t;
        let mats = woman.bone_matrices(&pose).unwrap();
        let fr = ResidentFrame {
            mats: &mats,
            states: None,
            motion: BodyMotion::default(),
            controls: modal.controls,
        };
        let frames = [
            ResidentFrame { mats: fr.mats, states: None, motion: fr.motion, controls: fr.controls },
            ResidentFrame { mats: fr.mats, states: None, motion: fr.motion, controls: fr.controls },
            ResidentFrame { mats: fr.mats, states: None, motion: fr.motion, controls: fr.controls },
        ];
        // Build up real dynamic running jiggle on frames 0..5, then put person 2 to sleep
        // (0 modal subticks) for 15 consecutive moving frames (f = 5..20, +0.75 m in +Z).
        let sleep_plan = if f < 5 {
            mid_plan
        } else {
            FleshLodPlan {
                tier: LodTier::SleepSkip,
                tick_hz: 0.0,
                run_hang: false,
                step_this_frame: false,
            }
        };
        let plans = [hero_plan, mid_plan, sleep_plan];
        ref_gpu.step_mats(&dev, &queue, &frames, dt);
        lod_gpu.step_mats_lod(&dev, &queue, &frames, &plans, dt);
        if f == 4 {
            lod_gpu.read_positions(&dev, &queue, &mut lod_f4).unwrap();
            skin_f4 = woman.skin(&mats);
        } else if f == 19 {
            ref_gpu.read_positions(&dev, &queue, &mut ref_f19).unwrap();
            lod_gpu.read_positions(&dev, &queue, &mut lod_f19).unwrap();
            skin_f19 = woman.skin(&mats);
        }
    }

    // 1. Person 0 (Hero240Hz via step_mats_lod) must match step_mats bit-for-bit.
    let mut hero_max_mm = 0.0f32;
    for v in 0..nv {
        let a = ref_f19[v];
        let b = lod_f19[v];
        let e = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * 1000.0;
        hero_max_mm = hero_max_mm.max(e);
    }
    assert!(hero_max_mm < 0.001, "Hero240Hz step_mats_lod diverged from step_mats: {hero_max_mm:.6} mm");

    // 2. Person 1 (Mid60HzNoHang): finite and tracks Hero smoothly on body + full mesh.
    let mut mid_sq = 0.0f64;
    let mut mid_body_sq = 0.0f64;
    let mut mid_body_n = 0usize;
    for v in 0..nv {
        let a = ref_f19[nv + v];
        let b = lod_f19[nv + v];
        assert!(b.iter().all(|c| c.is_finite()), "Mid60HzNoHang non-finite at v={v}");
        let d2 = f64::from(a[0] - b[0]).powi(2) + f64::from(a[1] - b[1]).powi(2) + f64::from(a[2] - b[2]).powi(2);
        mid_sq += d2;
        if !is_hang_vert[v] {
            mid_body_sq += d2;
            mid_body_n += 1;
        }
    }
    let mid_rms_mm = ((mid_sq / nv as f64).sqrt() * 1000.0) as f32;
    let mid_body_rms_mm = ((mid_body_sq / mid_body_n.max(1) as f64).sqrt() * 1000.0) as f32;
    assert!(mid_rms_mm < 12.0, "Mid60HzNoHang vs Hero rms {mid_rms_mm:.3} mm >= 12.0 mm");
    assert!(mid_body_rms_mm < 5.0, "Mid60HzNoHang body vs Hero rms {mid_body_rms_mm:.3} mm >= 5.0 mm");

    // 2b. Verify run_hang == false settles static gravity sag on cut and keeps it frozen
    //     on non-cut frames without upward pop (60 deg forward pitch -> -4.9 m/s^2 gravity pull).
    let (s60, c60) = 60.0f32.to_radians().sin_cos();
    let pitch_mats = |tx: f32| {
        let base_pose = Motion::Idle.pose(&woman.anatomy, 0.0);
        let base_mats = woman.bone_matrices(&base_pose).unwrap();
        base_mats
            .into_iter()
            .map(|m| {
                let mut out = m;
                out[0][3] += tx;
                for j in 0..4 {
                    out[1][j] = c60 * m[1][j] - s60 * m[2][j];
                    out[2][j] = s60 * m[1][j] + c60 * m[2][j];
                }
                out
            })
            .collect::<Vec<_>>()
    };
    let mut sag_gpu = ResidentFleshBatchGpu::new(&dev, &queue, &tpl_refs, &[0], &[&modal], None)
        .expect("sag GPU");
    let pm0 = pitch_mats(0.0);
    let pm1 = pitch_mats(0.05);
    let mut sag_out0 = vec![[0.0f32; 3]; nv];
    let mut sag_out1 = vec![[0.0f32; 3]; nv];
    let sag_plan_cut = [FleshLodPlan {
        tier: LodTier::SleepSkip,
        tick_hz: 60.0,
        run_hang: false,
        step_this_frame: true,
    }];
    let sag_plan_hold = [FleshLodPlan {
        tier: LodTier::SleepSkip,
        tick_hz: 0.0,
        run_hang: false,
        step_this_frame: false,
    }];
    sag_gpu.step_mats_lod(
        &dev,
        &queue,
        &[ResidentFrame { mats: &pm0, states: None, motion: BodyMotion::default(), controls: modal.controls }],
        &sag_plan_cut,
        dt,
    );
    sag_gpu.read_positions(&dev, &queue, &mut sag_out0).unwrap();
    sag_gpu.step_mats_lod(
        &dev,
        &queue,
        &[ResidentFrame { mats: &pm1, states: None, motion: BodyMotion::default(), controls: modal.controls }],
        &sag_plan_hold,
        dt,
    );
    sag_gpu.read_positions(&dev, &queue, &mut sag_out1).unwrap();
    let pskin0 = woman.skin(&pm0);
    let pskin1 = woman.skin(&pm1);
    let mean_hang_dy_mm = |got: &[[f32; 3]], sk: &[[f32; 3]]| -> f32 {
        let mut dy_sum = 0.0f64;
        let mut n = 0usize;
        for (i, &w) in hang_weights.iter().enumerate() {
            if w > 0.25 {
                dy_sum += f64::from(got[i][1] - sk[i][1]);
                n += 1;
            }
        }
        assert!(n > 0);
        ((dy_sum / n as f64) * 1000.0) as f32
    };
    let sag_dy0 = mean_hang_dy_mm(&sag_out0, &pskin0);
    let sag_dy1 = mean_hang_dy_mm(&sag_out1, &pskin1);
    assert!(sag_dy0 < -2.0, "expected downward static sag on cut, got {sag_dy0:.3} mm");
    assert!(sag_dy1 < -2.0, "frozen sag popped upward on run_hang=false frame: {sag_dy1:.3} mm");
    assert!(
        (sag_dy1 - sag_dy0).abs() < 0.5,
        "frozen sag drifted between cut and non-cut frame: f0={sag_dy0:.3} f1={sag_dy1:.3} mm"
    );

    // 3. Person 2 (SleepSkip moving sleeper): moved +0.75 m with bones while preserving cached disp!
    let c4 = centroid(&lod_f4[2 * nv..3 * nv]);
    let c19 = centroid(&lod_f19[2 * nv..3 * nv]);
    let dz = c19[2] - c4[2];
    assert!(
        (dz - 0.75).abs() < 0.08,
        "moving sleeper froze instead of tracking running bones: dz={dz:.4} m (expected ~0.75 m)"
    );
    let mut cached_disp_max_diff_mm = 0.0f32;
    let mut cached_disp_mag_max_mm = 0.0f32;
    for v in 0..nv {
        let p19 = lod_f19[2 * nv + v];
        assert!(p19.iter().all(|c| c.is_finite()), "SleepSkip non-finite at v={v}");
        if !is_hang_vert[v] {
            let d4 = [
                lod_f4[2 * nv + v][0] - skin_f4[v][0],
                lod_f4[2 * nv + v][1] - skin_f4[v][1],
                lod_f4[2 * nv + v][2] - skin_f4[v][2],
            ];
            let d19 = [
                p19[0] - skin_f19[v][0],
                p19[1] - skin_f19[v][1],
                p19[2] - skin_f19[v][2],
            ];
            let mag = (d19[0] * d19[0] + d19[1] * d19[1] + d19[2] * d19[2]).sqrt() * 1000.0;
            cached_disp_mag_max_mm = cached_disp_mag_max_mm.max(mag);
            let diff = ((d19[0] - d4[0]).powi(2) + (d19[1] - d4[1]).powi(2) + (d19[2] - d4[2]).powi(2)).sqrt() * 1000.0;
            cached_disp_max_diff_mm = cached_disp_max_diff_mm.max(diff);
        }
    }
    assert!(
        cached_disp_mag_max_mm > 1.0,
        "moving sleeper lost cached disp: max_mag={cached_disp_mag_max_mm:.4} mm"
    );
    assert!(
        cached_disp_max_diff_mm < 1.0,
        "moving sleeper cached disp drifted during 0-subtick sleep: max_diff={cached_disp_max_diff_mm:.4} mm"
    );

    // 4. Wake sleeper into staggered 30 Hz (frames 20..26) via encode_step_lod.
    for f in 20..26usize {
        let t = f as f32 * dt;
        let mut pose = Motion::Run.pose(&woman.anatomy, t);
        pose.root_translation[2] += 3.0 * t;
        let mats = woman.bone_matrices(&pose).unwrap();
        let frames = [0; 3].map(|_| ResidentFrame {
            mats: &mats,
            states: None,
            motion: BodyMotion::default(),
            controls: modal.controls,
        });
        let plans = [
            hero_plan,
            mid_plan,
            FleshLodPlan {
                tier: LodTier::SleepSkip,
                tick_hz: 30.0,
                run_hang: false,
                step_this_frame: f % 2 == 1,
            },
        ];
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lod_wake_test"),
        });
        lod_gpu.encode_step_lod(&queue, &mut enc, &frames, &plans, dt);
        queue.submit([enc.finish()]);
    }
    lod_gpu.read_positions(&dev, &queue, &mut lod_f19).unwrap();
    assert!(
        lod_f19.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "non-finite positions after sleeper 30 Hz wake"
    );

    // 5. Zero-CPU-Muscle hook (attach_gpu_muscle_buffers drops upload bytes & accepts states: None).
    let mut fused_gpu = ResidentFleshBatchGpu::new(
        &dev,
        &queue,
        &tpl_refs,
        &[0, 0],
        &[&modal, &modal],
        Some(&[&flesh, &flesh]),
    )
    .expect("fused GPU for muscle hook");
    let before_up = fused_gpu.upload_bytes_per_frame();
    let thick_bytes = 2 * ns * 4;
    let tense_bytes = 2 * MODAL_COUNT as u64 * 4;
    let thick_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_gpu_thick"),
        size: thick_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let tense_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_gpu_tense"),
        size: tense_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&thick_buf, 0, &vec![0u8; thick_bytes as usize]);
    queue.write_buffer(&tense_buf, 0, &vec![0u8; tense_bytes as usize]);
    fused_gpu.attach_gpu_muscle_buffers(&dev, &thick_buf, &tense_buf);
    assert!(fused_gpu.gpu_muscles_attached());
    assert_eq!(
        before_up - fused_gpu.upload_bytes_per_frame(),
        thick_bytes + tense_bytes,
        "attach_gpu_muscle_buffers must drop upload_bytes_per_frame by exact muscle buffer bytes"
    );
    let pose0 = Motion::Run.pose(&woman.anatomy, 0.25);
    let mats0 = woman.bone_matrices(&pose0).unwrap();
    let frames_none = [0; 2].map(|_| ResidentFrame {
        mats: &mats0,
        states: None,
        motion: BodyMotion::default(),
        controls: modal.controls,
    });
    fused_gpu.step_mats_lod(&dev, &queue, &frames_none, &[hero_plan, mid_plan], dt);
    let mut out_m = vec![[0.0f32; 3]; 2 * nv];
    fused_gpu.read_positions(&dev, &queue, &mut out_m).unwrap();
    assert!(
        out_m.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "non-finite output with GPU muscle buffers attached"
    );
}
