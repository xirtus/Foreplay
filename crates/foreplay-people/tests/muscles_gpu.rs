// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use bevy_math::{Affine3A, Quat, Vec3};
use foreplay_people::muscles_gpu::MuscleGpuFrame;
use foreplay_people::{
    Flesh, FleshDrive, Flex, Load, MODAL_COUNT, MUSCLE_GROUPS, ModalJiggle, Motion,
    MovingMusclesBatchGpu, MuscleState, Person, PersonRecipe,
};

fn group_idx(name: &str) -> usize {
    MUSCLE_GROUPS.iter().position(|g| *g == name).expect("muscle group")
}

#[test]
fn moving_muscles_gpu_matches_cpu_running_with_load_flex_and_place() {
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
    let n_strands = fleshes[0].muscles.rig.strands.len();

    let (device, queue, mut gpu) = MovingMusclesBatchGpu::new_headless(
        &tpl_refs,
        &[0, 1],
        &flesh_refs,
        Some(&modal_refs),
    )
    .expect("MovingMusclesBatchGpu::new_headless");

    assert_eq!(gpu.n_people(), 2);
    assert_eq!(gpu.n_strands() as usize, n_strands);
    assert!(gpu.upload_bytes_per_frame() > 0);

    let mut flex0 = Flex::default();
    flex0[group_idx("biceps")][0] = 0.65;
    flex0[group_idx("abs")][1] = 0.35;
    let mut flex1 = Flex::default();
    flex1[group_idx("quads")][1] = 0.25;
    flex1[group_idx("delts")][0] = 0.40;

    let drives = [
        FleshDrive { load: Some(Load::default()), flex: flex0, ..FleshDrive::default() },
        FleshDrive {
            load: Some(Load { hands: [4.0, 0.0], ..Load::default() }),
            flex: flex1,
            ..FleshDrive::default()
        },
    ];

    let dt = 1.0_f32 / 60.0;
    let mut gpu_states = vec![MuscleState::default(); 2 * n_strands];
    let mut stretch_max_err = 0.0_f32;
    let mut effort_max_err = 0.0_f32;
    let mut thick_max_err = 0.0_f32;
    let mut max_effort_seen = 0.0_f32;
    let mut worst_stretch = (0usize, 0usize, 0usize, MuscleState::default(), MuscleState::default());

    for frame in 0..30usize {
        let t = frame as f32 * dt;
        let mats = [0, 1].map(|k| {
            let pose = Motion::Run.pose(&people[k].anatomy, t + k as f32 * 0.23);
            people[k].bone_matrices(&pose).unwrap()
        });
        let places = [0, 1].map(|k| {
            let rot = Quat::from_rotation_y(0.4 + k as f32 * 0.5);
            let pos = Vec3::new(10.0 * k as f32, 0.05 * (t * 6.0).sin(), 3.0 * t);
            Affine3A::from_rotation_translation(rot, pos)
        });

        let frames = [0, 1].map(|k| MuscleGpuFrame {
            mats: &mats[k],
            place: places[k],
            drive: &drives[k],
            reset: false,
        });
        gpu.step_mats(&device, &queue, &frames, dt);
        gpu.read_states(&device, &queue, &mut gpu_states).unwrap();

        for k in 0..2 {
            let cpu_st = fleshes[k].muscles.step(
                &people[k],
                &mats[k],
                &places[k],
                &drives[k].flex,
                drives[k].load.as_ref(),
                dt,
            );
            let base = k * n_strands;
            for s in 0..n_strands {
                let g = gpu_states[base + s];
                let c = cpu_st[s];
                assert!(
                    g.stretch.is_finite() && g.effort.is_finite() && g.thickness.is_finite(),
                    "non-finite GPU state on frame {frame} person {k} strand {s}: {g:?}"
                );
                let s_err = (g.stretch - c.stretch).abs();
                if s_err > stretch_max_err {
                    stretch_max_err = s_err;
                    worst_stretch = (k, frame, s, g, c);
                }
                effort_max_err = effort_max_err.max((g.effort - c.effort).abs());
                thick_max_err = thick_max_err.max((g.thickness - c.thickness).abs());
                max_effort_seen = max_effort_seen.max(g.effort);
            }
        }
    }

    let (wp, wf, ws, wg, wc) = worst_stretch;
    let worst_name = &fleshes[wp].muscles.rig.strands[ws].name;
    println!(
        "muscles_gpu 30f parity: stretch_max_err={stretch_max_err:.6} effort_max_err={effort_max_err:.6} thick_max_err={thick_max_err:.6} max_effort={max_effort_seen:.3} | worst_strand=({worst_name}, person={wp}, frame={wf}, gpu_stretch={:.6}, cpu_stretch={:.6}, gpu_effort={:.6}, cpu_effort={:.6})",
        wg.stretch, wc.stretch, wg.effort, wc.effort
    );
    assert!(max_effort_seen > 0.25, "expected non-trivial muscle activation, got {max_effort_seen}");
    assert!(
        stretch_max_err < 0.01,
        "stretch_max_err {stretch_max_err:.6} >= 0.01 on ({worst_name}, person={wp}, frame={wf}, gpu_stretch={:.6}, cpu_stretch={:.6}, gpu_effort={:.6}, cpu_effort={:.6})",
        wg.stretch, wc.stretch, wg.effort, wc.effort
    );
    assert!(effort_max_err < 0.02, "effort_max_err {effort_max_err:.6} >= 0.02");
    assert!(thick_max_err < 0.01, "thick_max_err {thick_max_err:.6} >= 0.01");

    // Verify thick_buffer() matches thickness - 1.0 exactly.
    let mut thick_out = vec![0.0_f32; 2 * n_strands];
    gpu.read_thick(&device, &queue, &mut thick_out).unwrap();
    let mut thick_buf_err = 0.0_f32;
    for (got, st) in thick_out.iter().zip(&gpu_states) {
        assert!(got.is_finite());
        thick_buf_err = thick_buf_err.max((*got - (st.thickness - 1.0)).abs());
    }
    assert!(thick_buf_err < 1e-5, "thick_buffer mismatch: {thick_buf_err:.6}");

    // Verify tense_buffer() matches PersonTensionMap projection exactly.
    let mut tense_out = vec![0.0_f32; 2 * MODAL_COUNT];
    gpu.read_tense(&device, &queue, &mut tense_out).unwrap();
    let mut tense_buf_err = 0.0_f32;
    let mut max_tense = 0.0_f32;
    for k in 0..2 {
        let want = gpu.project_tension_cpu(k, &gpu_states[k * n_strands..(k + 1) * n_strands]);
        for mi in 0..MODAL_COUNT {
            let got = tense_out[k * MODAL_COUNT + mi];
            assert!(got.is_finite());
            tense_buf_err = tense_buf_err.max((got - want[mi]).abs());
            max_tense = max_tense.max(got);
        }
    }
    assert!(max_tense > 0.05, "expected non-zero modal tension, got {max_tense}");
    assert!(tense_buf_err < 1e-5, "tense_buffer mismatch: {tense_buf_err:.6}");
}

#[test]
fn moving_muscles_gpu_handles_dt_zero_teleport_reset_and_load_variants() {
    let person = Person::new(&PersonRecipe::man(5, 1.78, 78.0)).unwrap();
    let mut flesh = Flesh::new(&person).unwrap();
    let n_strands = flesh.muscles.rig.strands.len();

    let (device, queue, mut gpu) = MovingMusclesBatchGpu::new_headless(
        &[&person],
        &[0],
        &[&flesh],
        None,
    )
    .expect("MovingMusclesBatchGpu::new_headless");

    let dt = 1.0_f32 / 60.0;
    let mut gpu_states = vec![MuscleState::default(); n_strands];
    let drive_floor = FleshDrive {
        load: Some(Load {
            hands: [-20.0, -20.0],
            feet: Some([0.3, 0.3]),
            brace: 0.15,
        }),
        ..FleshDrive::default()
    };

    // 1. Warm up 6 frames with negative hand load + explicit feet shares.
    let mut last_mats = Vec::new();
    let mut last_place = Affine3A::IDENTITY;
    for frame in 0..6usize {
        let t = frame as f32 * dt;
        last_mats = person.bone_matrices(&Motion::Run.pose(&person.anatomy, t)).unwrap();
        last_place = Affine3A::from_translation(Vec3::new(0.0, 0.0, 2.5 * t));
        flesh.muscles.step(&person, &last_mats, &last_place, &drive_floor.flex, drive_floor.load.as_ref(), dt);
        gpu.step_mats(
            &device,
            &queue,
            &[MuscleGpuFrame { mats: &last_mats, place: last_place, drive: &drive_floor, reset: false }],
            dt,
        );
    }
    gpu.read_states(&device, &queue, &mut gpu_states).unwrap();
    let before_zero_dt = gpu_states.clone();
    for (g, c) in gpu_states.iter().zip(flesh.muscles.states()) {
        assert!((g.effort - c.effort).abs() < 0.02, "floor load mismatch: {g:?} vs {c:?}");
    }

    // 2. dt == 0.0 must preserve state identically (matches flesh.rs keep_prev).
    gpu.step_mats(
        &device,
        &queue,
        &[MuscleGpuFrame { mats: &last_mats, place: last_place, drive: &drive_floor, reset: false }],
        0.0,
    );
    gpu.read_states(&device, &queue, &mut gpu_states).unwrap();
    assert_eq!(before_zero_dt, gpu_states, "dt == 0.0 altered GPU muscle state");

    // 3. Teleport > CUT * dt triggers fresh cut reset matching CPU.
    let cut_place = Affine3A::from_translation(Vec3::new(120.0, 0.0, 0.0));
    let cpu_cut = flesh.muscles.step(&person, &last_mats, &cut_place, &drive_floor.flex, drive_floor.load.as_ref(), dt);
    gpu.step_mats(
        &device,
        &queue,
        &[MuscleGpuFrame { mats: &last_mats, place: cut_place, drive: &drive_floor, reset: false }],
        dt,
    );
    gpu.read_states(&device, &queue, &mut gpu_states).unwrap();
    for (g, c) in gpu_states.iter().zip(cpu_cut) {
        assert!((g.effort - c.effort).abs() < 0.01, "cut mismatch: {g:?} vs {c:?}");
        assert!((g.thickness - c.thickness).abs() < 0.005, "cut thick mismatch: {g:?} vs {c:?}");
    }

    // 4. Weightless (load: None) + explicit reset matches CPU.
    let mut flex_only = Flex::default();
    flex_only[group_idx("pecs")][0] = 0.8;
    let drive_none = FleshDrive { load: None, flex: flex_only, ..FleshDrive::default() };
    flesh.muscles.reset();
    let cpu_none = flesh.muscles.step(&person, &last_mats, &cut_place, &drive_none.flex, None, dt);
    gpu.step_mats(
        &device,
        &queue,
        &[MuscleGpuFrame { mats: &last_mats, place: cut_place, drive: &drive_none, reset: true }],
        dt,
    );
    gpu.read_states(&device, &queue, &mut gpu_states).unwrap();
    for (g, c) in gpu_states.iter().zip(cpu_none) {
        assert!((g.stretch - c.stretch).abs() < 0.005, "weightless stretch mismatch: {g:?} vs {c:?}");
        assert!((g.effort - c.effort).abs() < 0.005, "weightless effort mismatch: {g:?} vs {c:?}");
        assert!((g.thickness - c.thickness).abs() < 0.005, "weightless thick mismatch: {g:?} vs {c:?}");
    }
}
