// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]
#![forbid(unsafe_code)]

use bevy_math::{Affine3A, EulerRot, Mat3A, Quat, Vec3, Vec3A};
use foreplay_anatomy::pose::Affine;
use foreplay_people::flesh_lod::{FleshLodPlan, LodTier};
use foreplay_people::muscles_gpu::MuscleGpuFrame;
use foreplay_people::{
    Flesh, FleshDrive, Flex, Load, MUSCLE_GROUPS, ModalJiggle, Motion, MovingMusclesBatchGpu,
    Person, PersonRecipe, ResidentFleshBatchGpu, ResidentFrame,
};
use foreplay_skin::BodyMotion;

const HERO_PLAN: FleshLodPlan = FleshLodPlan {
    tier: LodTier::Hero240Hz,
    tick_hz: 240.0,
    run_hang: true,
    step_this_frame: true,
};

fn group_idx(name: &str) -> usize {
    MUSCLE_GROUPS.iter().position(|g| *g == name).expect("muscle group")
}

fn pct(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    let idx = ((v.len() - 1) as f32 * q).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn compose_place_affine(place: &Affine3A, m: &Affine) -> Affine {
    let c = |k: usize| Vec3A::new(m[0][k], m[1][k], m[2][k]);
    let local = Affine3A {
        matrix3: Mat3A::from_cols(c(0), c(1), c(2)),
        translation: c(3),
    };
    let world = *place * local;
    let (wm, wt) = (world.matrix3, world.translation);
    [0, 1, 2].map(|r| [wm.x_axis[r], wm.y_axis[r], wm.z_axis[r], wt[r]])
}

#[test]
fn gpu_pack_affine_to_dual16_matches_cpu_dual_pack_with_rotated_place() {
    let people = [
        Person::new(&PersonRecipe::woman(1, 1.65, 98.0)).unwrap(),
        Person::new(&PersonRecipe::man(2, 1.80, 72.0)).unwrap(),
    ];
    let fleshes = [
        Flesh::new(&people[0]).unwrap(),
        Flesh::new(&people[1]).unwrap(),
    ];
    let modals = [
        ModalJiggle::from_jiggle(&people[0], &fleshes[0].jiggle),
        ModalJiggle::from_jiggle(&people[1], &fleshes[1].jiggle),
    ];
    let tpl_refs = [&people[0], &people[1]];
    let flesh_refs = [&fleshes[0], &fleshes[1]];
    let modal_refs = [&modals[0], &modals[1]];
    let nv = people[0].body.rest_positions.len();
    assert_eq!(nv, 18_439, "expected MHR vertex count");
    let dt = 1.0_f32 / 60.0;

    let (device, queue, mut muscles_gpu) = MovingMusclesBatchGpu::new_headless(
        &tpl_refs,
        &[0, 1],
        &flesh_refs,
        Some(&modal_refs),
    )
    .expect("MovingMusclesBatchGpu::new_headless");

    let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Reference GPU path packs world-space DualBone16 on CPU via dual_pack::pack_dual16_rel_slice.
    let mut ref_gpu = ResidentFleshBatchGpu::new(&device, &queue, &tpl_refs, &[0, 1], &modal_refs, None)
        .expect("ref ResidentFleshBatchGpu");
    // Chained GPU path runs Pass 0 `res_pack_affines` reading shared BoneAffine + PersonReadCtrl.
    let mut chained_gpu =
        ResidentFleshBatchGpu::new(&device, &queue, &tpl_refs, &[0, 1], &modal_refs, None)
            .expect("chained ResidentFleshBatchGpu");
    chained_gpu.attach_gpu_affine_buffers(
        &device,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );
    assert!(chained_gpu.gpu_affines_attached());
    assert_eq!(chained_gpu.upload_bytes_per_frame_chained(), 2 * 48 + 48);

    let mut zero_ctrl = modals[0].controls;
    zero_ctrl.amount = 0.0;
    let drive = FleshDrive::default();
    let hero_plans = [HERO_PLAN, HERO_PLAN];
    let mut ref_out = vec![[0.0_f32; 3]; 2 * nv];
    let mut chained_out = vec![[0.0_f32; 3]; 2 * nv];

    for f in 0..5usize {
        let t = 0.07 + f as f32 * 0.23;
        let pose_mats = [0, 1].map(|k| {
            let pose = Motion::Run.pose(&people[k].anatomy, t + k as f32 * 0.41);
            people[k].bone_matrices(&pose).unwrap()
        });
        // Asymmetric 3D rotations (all 9 matrix3 entries distinct/non-zero) + >100 m world offsets
        // directly stress place_c0/c1/c2 column-major composition and authoritative root_t packing.
        let places = [
            Affine3A::from_rotation_translation(
                Quat::from_euler(EulerRot::YXZ, 1.15 + 0.25 * f as f32, 0.45, -0.35),
                Vec3::new(-42.5 + 1.2 * f as f32, 3.25, 118.75 - 2.5 * f as f32),
            ),
            Affine3A::from_rotation_translation(
                Quat::from_euler(EulerRot::YXZ, -2.05 - 0.20 * f as f32, -0.30, 0.50),
                Vec3::new(73.25, -1.75 + 0.4 * f as f32, -64.5 + 3.0 * f as f32),
            ),
        ];
        let world_mats = [0, 1].map(|k| {
            pose_mats[k]
                .iter()
                .map(|m| compose_place_affine(&places[k], m))
                .collect::<Vec<_>>()
        });

        let ref_frames = [0, 1].map(|k| ResidentFrame {
            mats: &world_mats[k],
            states: None,
            motion: BodyMotion::default(),
            controls: zero_ctrl,
        });
        ref_gpu.step_mats(&device, &queue, &ref_frames, dt);

        let m_frames = [0, 1].map(|k| MuscleGpuFrame {
            mats: &pose_mats[k],
            place: places[k],
            drive: &drive,
            reset: false,
        });
        let c_frames = [0, 1].map(|k| ResidentFrame {
            mats: &pose_mats[k],
            states: None,
            motion: BodyMotion::default(),
            controls: zero_ctrl,
        });
        muscles_gpu.prepare_frame(&queue, &m_frames, dt);
        chained_gpu.prepare_frame_from_gpu_affines(&queue, &c_frames, &hero_plans, dt);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pack_affine_parity_step"),
        });
        chained_gpu.encode_step_from_gpu_affines(&mut enc);
        queue.submit([enc.finish()]);

        ref_gpu.read_positions(&device, &queue, &mut ref_out).unwrap();
        chained_gpu.read_positions(&device, &queue, &mut chained_out).unwrap();

        for k in 0..2 {
            let cpu_local = people[k].skin(&pose_mats[k]);
            let mut pack_sq = 0.0_f64;
            let mut pack_max_mm = 0.0_f32;
            let mut world_errs = Vec::with_capacity(nv);

            for v in 0..nv {
                let got = chained_out[k * nv + v];
                let want_dual = ref_out[k * nv + v];
                assert!(
                    got.iter().all(|c| c.is_finite()),
                    "non-finite chained GPU vertex at f={f} p={k} v={v}: {got:?}"
                );
                let d_dual = ((got[0] - want_dual[0]).powi(2)
                    + (got[1] - want_dual[1]).powi(2)
                    + (got[2] - want_dual[2]).powi(2))
                .sqrt()
                    * 1000.0;
                pack_sq += f64::from(d_dual) * f64::from(d_dual);
                pack_max_mm = pack_max_mm.max(d_dual);

                let want_world = places[k].transform_point3(Vec3::from(cpu_local[v])).to_array();
                let d_world = ((got[0] - want_world[0]).powi(2)
                    + (got[1] - want_world[1]).powi(2)
                    + (got[2] - want_world[2]).powi(2))
                .sqrt()
                    * 1000.0;
                world_errs.push(d_world);
            }

            let pack_rms_mm = (pack_sq / nv as f64).sqrt() as f32;
            let world_p99_mm = pct(&mut world_errs, 0.99);
            let world_max_mm = world_errs.last().copied().unwrap_or(0.0);
            println!(
                "pack_affine_parity[f={f}, p={k}]: vs_cpu_dual16 rms={pack_rms_mm:.4} mm max={pack_max_mm:.4} mm | vs_exact_world p99={world_p99_mm:.4} mm max={world_max_mm:.4} mm"
            );
            assert!(
                pack_rms_mm < 0.05,
                "f={f} p={k} GPU Pass 0 vs CPU DualBone16 rms {pack_rms_mm:.4} mm >= 0.05 mm"
            );
            assert!(
                pack_max_mm < 0.25,
                "f={f} p={k} GPU Pass 0 vs CPU DualBone16 max {pack_max_mm:.4} mm >= 0.25 mm"
            );
            assert!(
                world_p99_mm < 0.25,
                "f={f} p={k} GPU Pass 0 vs exact world skin p99 {world_p99_mm:.4} mm >= 0.25 mm"
            );
            assert!(
                world_max_mm < 0.50,
                "f={f} p={k} GPU Pass 0 vs exact world skin max {world_max_mm:.4} mm >= 0.50 mm"
            );
        }
    }

    // Also exercise empty-mats fast path in prepare_frame_from_gpu_affines (arm_l_p = arm_r_p = 0).
    let empty_frames = [0, 1].map(|_| ResidentFrame {
        mats: &[],
        states: None,
        motion: BodyMotion::default(),
        controls: zero_ctrl,
    });
    chained_gpu.prepare_frame_from_gpu_affines(&queue, &empty_frames, &hero_plans, dt);
    let mut enc_empty = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pack_affine_empty_mats"),
    });
    chained_gpu.encode_step_from_gpu_affines(&mut enc_empty);
    queue.submit([enc_empty.finish()]);
    chained_gpu.read_positions(&device, &queue, &mut chained_out).unwrap();
    assert!(
        chained_out.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "non-finite output on empty-mats chained step"
    );

    let val_err = pollster::block_on(val_scope.pop());
    assert!(val_err.is_none(), "WebGPU validation error in Pass 0 pack test: {val_err:?}");
}

#[test]
fn chained_single_encoder_muscles_to_flesh_matches_cpu_30_frames() {
    let people = [
        Person::new(&PersonRecipe::woman(1, 1.65, 98.0)).unwrap(),
        Person::new(&PersonRecipe::man(2, 1.80, 72.0)).unwrap(),
    ];
    let mut fleshes = [
        Flesh::new(&people[0]).unwrap(),
        Flesh::new(&people[1]).unwrap(),
    ];
    let modals = [
        ModalJiggle::from_jiggle(&people[0], &fleshes[0].jiggle),
        ModalJiggle::from_jiggle(&people[1], &fleshes[1].jiggle),
    ];
    let tpl_refs = [&people[0], &people[1]];
    let flesh_refs = [&fleshes[0], &fleshes[1]];
    let modal_refs = [&modals[0], &modals[1]];
    let nv = people[0].body.rest_positions.len();
    let dt = 1.0_f32 / 60.0;

    let (device, queue, mut muscles_gpu) = MovingMusclesBatchGpu::new_headless(
        &tpl_refs,
        &[0, 1],
        &flesh_refs,
        Some(&modal_refs),
    )
    .expect("MovingMusclesBatchGpu::new_headless");

    let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut flesh_gpu = ResidentFleshBatchGpu::new(
        &device,
        &queue,
        &tpl_refs,
        &[0, 1],
        &modal_refs,
        Some(&flesh_refs),
    )
    .expect("ResidentFleshBatchGpu::new");

    flesh_gpu.attach_gpu_muscle_buffers(
        &device,
        muscles_gpu.thick_buffer(),
        muscles_gpu.tense_buffer(),
    );
    flesh_gpu.attach_gpu_affine_buffers(
        &device,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );

    assert!(flesh_gpu.gpu_muscles_attached());
    assert!(flesh_gpu.gpu_affines_attached());
    let n_people = u64::from(muscles_gpu.n_people());
    assert_eq!(
        flesh_gpu.upload_bytes_per_frame_chained(),
        n_people * 48 + 48,
        "chained upload_bytes_per_frame_chained mismatch"
    );

    let mut flex0 = Flex::default();
    flex0[group_idx("biceps")][0] = 0.65;
    flex0[group_idx("abs")][1] = 0.35;
    let mut flex1 = Flex::default();
    flex1[group_idx("quads")][1] = 0.25;
    flex1[group_idx("delts")][0] = 0.40;

    let hero_plans = [HERO_PLAN, HERO_PLAN];
    let mut gpu_out = vec![[0.0_f32; 3]; 2 * nv];
    let mut last_cpu_world = [Vec::new(), Vec::new()];
    let mut last_cpu_rigid = [Vec::new(), Vec::new()];

    for frame in 0..30usize {
        let t = frame as f32 * dt;
        let run_motion = BodyMotion { breath: (t * 2.1).sin(), ..BodyMotion::default() };
        let drives = [
            FleshDrive {
                load: Some(Load::default()),
                flex: flex0,
                motion: run_motion,
            },
            FleshDrive {
                load: Some(Load { hands: [4.0, 0.0], ..Load::default() }),
                flex: flex1,
                motion: run_motion,
            },
        ];
        let mats = [0, 1].map(|k| {
            let pose = Motion::Run.pose(&people[k].anatomy, t + k as f32 * 0.27);
            people[k].bone_matrices(&pose).unwrap()
        });
        let places = [0, 1].map(|k| {
            let rot = Quat::from_rotation_y(0.45 + k as f32 * 0.65);
            let pos = Vec3::new(10.0 * k as f32 - 4.0, 0.04 * (t * 6.0).sin(), 3.0 * t);
            Affine3A::from_rotation_translation(rot, pos)
        });

        let skins = [0, 1].map(|k| people[k].skin(&mats[k]));
        for k in 0..2 {
            let mv = fleshes[k].step(&mats[k], &skins[k], &places[k], &drives[k], dt);
            if frame == 29 {
                last_cpu_world[k] = skins[k]
                    .iter()
                    .zip(mv)
                    .map(|(&s, &d)| places[k].transform_point3(Vec3::from(s) + d).to_array())
                    .collect();
                last_cpu_rigid[k] = mv.iter().map(|d| d.length() == 0.0).collect();
            }
        }

        let m_frames = [0, 1].map(|k| MuscleGpuFrame {
            mats: &mats[k],
            place: places[k],
            drive: &drives[k],
            reset: false,
        });
        let f_frames = [0, 1].map(|k| ResidentFrame {
            mats: &mats[k],
            states: None,
            motion: run_motion,
            controls: modals[k].controls,
        });

        muscles_gpu.prepare_frame(&queue, &m_frames, dt);
        flesh_gpu.prepare_frame_from_gpu_affines(&queue, &f_frames, &hero_plans, dt);

        // ONE single CommandEncoder + ONE queue.submit() for MovingMuscles -> Pass 0 -> ResidentFlesh!
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("chained_muscles_to_flesh_single_encoder"),
        });
        muscles_gpu.encode_step(&mut enc);
        flesh_gpu.encode_step_from_gpu_affines(&mut enc);
        queue.submit([enc.finish()]);
    }

    flesh_gpu.read_positions(&device, &queue, &mut gpu_out).unwrap();

    let labels = ["heavy_woman", "lean_man"];
    let rms_limits = [1.2_f32, 0.8_f32];
    for k in 0..2 {
        let mut errs = Vec::with_capacity(nv);
        let mut rigid_max_mm = 0.0_f32;
        let mut rigid_count = 0usize;
        for v in 0..nv {
            let g = gpu_out[k * nv + v];
            assert!(
                g.iter().all(|c| c.is_finite()),
                "{} non-finite GPU output at v={v}: {g:?}",
                labels[k]
            );
            let want = last_cpu_world[k][v];
            let err_mm = ((g[0] - want[0]).powi(2)
                + (g[1] - want[1]).powi(2)
                + (g[2] - want[2]).powi(2))
            .sqrt()
                * 1000.0;
            errs.push(err_mm);
            if last_cpu_rigid[k][v] {
                rigid_max_mm = rigid_max_mm.max(err_mm);
                rigid_count += 1;
            }
        }
        assert!(rigid_count > 500, "{} expected rigid mask verts, got {rigid_count}", labels[k]);
        let rms_mm = (errs.iter().map(|&e| f64::from(e) * f64::from(e)).sum::<f64>() / nv as f64)
            .sqrt() as f32;
        let p99_mm = pct(&mut errs, 0.99);
        let max_mm = errs.last().copied().unwrap_or(0.0);
        println!(
            "chained_30f[{}]: rms={rms_mm:.3} mm p99={p99_mm:.3} mm max={max_mm:.3} mm rigid_max={rigid_max_mm:.4} mm (rigid_n={rigid_count})",
            labels[k]
        );
        assert!(
            rms_mm < rms_limits[k],
            "{} chained 30f rms {rms_mm:.3} mm >= {:.1} mm",
            labels[k],
            rms_limits[k]
        );
        assert!(
            rigid_max_mm < 0.25,
            "{} chained 30f rigid_max {rigid_max_mm:.4} mm >= 0.25 mm",
            labels[k]
        );
    }

    let val_err = pollster::block_on(val_scope.pop());
    assert!(
        val_err.is_none(),
        "WebGPU validation error in chained 30-frame pipeline: {val_err:?}"
    );
}
