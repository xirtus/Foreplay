// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use foreplay_people::{
    Flesh, FleshDrive, Jiggle, JiggleDrive, Life, ModalFrame, ModalJiggle, ModalJiggleBatchGpu,
    Motion, Person, PersonRecipe,
};
use foreplay_skin::BodyMotion;
use bevy_math::Affine3A;
use std::time::Instant;

fn percentile(sorted: &[f32], q: f32) -> f32 {
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn make_diverse_people(count: usize) -> Vec<Person> {
    (0..count)
        .map(|i| {
            let woman = i % 2 == 0;
            let kg = 52.0 + ((i * 19) % 78) as f32;
            let h = if woman { 1.56 + ((i * 7) % 24) as f32 * 0.01 } else { 1.66 + ((i * 11) % 28) as f32 * 0.01 };
            let mut r = if woman {
                PersonRecipe::woman(i as u64, h, kg)
            } else {
                PersonRecipe::man(i as u64, h, kg)
            };
            r.variety = 0.25;
            if i % 5 == 0 {
                r.set_life(Life { age_years: 78.0, fitness: 0.3, ..Life::default() });
            }
            Person::new(&r).unwrap()
        })
        .collect()
}

#[test]
fn hundred_people_modal_gpu_parity_and_bench() {
    const N: usize = 100;
    let template_people = make_diverse_people(10);
    let n_verts = template_people[0].body.rest_positions.len();
    let template_modals: Vec<ModalJiggle> = template_people
        .iter()
        .map(|p| ModalJiggle::from_jiggle(p, &Jiggle::new(p).unwrap()))
        .collect();
    let people: Vec<&Person> = (0..N).map(|i| &template_people[i % 10]).collect();
    let mut cpu_modals: Vec<ModalJiggle> = (0..N).map(|i| template_modals[i % 10].clone()).collect();
    let refs: Vec<&ModalJiggle> = cpu_modals.iter().collect();

    let (device, queue, mut gpu) = ModalJiggleBatchGpu::new_headless(&refs).expect("headless modal GPU");
    let dt = 1.0 / 60.0;
    let mats_a: Vec<_> = (0..N)
        .map(|i| {
            let mut pose = Motion::Run.pose(&people[i].anatomy, i as f32 * 0.11);
            pose.root_translation[2] += (i as f32) * 0.05;
            people[i].bone_matrices(&pose).unwrap()
        })
        .collect();
    let skins_a: Vec<_> = (0..N).map(|i| people[i].skin(&mats_a[i])).collect();
    let mats_b: Vec<_> = (0..N)
        .map(|i| {
            let mut pose = Motion::Run.pose(&people[i].anatomy, i as f32 * 0.11 + dt);
            pose.root_translation[2] += (i as f32) * 0.05 + 3.0 * dt;
            people[i].bone_matrices(&pose).unwrap()
        })
        .collect();
    let skins_b: Vec<_> = (0..N).map(|i| people[i].skin(&mats_b[i])).collect();

    let frames_a: Vec<ModalFrame<'_>> = (0..N)
        .map(|i| ModalFrame { mats: &mats_a[i], skin: &skins_a[i], motion: BodyMotion::default(), controls: cpu_modals[i].controls })
        .collect();
    let frames_b: Vec<ModalFrame<'_>> = (0..N)
        .map(|i| ModalFrame { mats: &mats_b[i], skin: &skins_b[i], motion: BodyMotion::default(), controls: cpu_modals[i].controls })
        .collect();

    let mut cpu_flat = vec![[0.0f32; 3]; N * n_verts];
    let mut gpu_out = vec![[0.0f32; 3]; N * n_verts];
    let mut max_err = 0.0f32;
    let mut p99_err = 0.0f32;

    for f in 0..20usize {
        let (mats, skins, frames) = if f % 2 == 0 { (&mats_a, &skins_a, &frames_a) } else { (&mats_b, &skins_b, &frames_b) };
        for i in 0..N {
            let out = cpu_modals[i].step(&mats[i], &skins[i], &JiggleDrive::default(), dt);
            cpu_flat[i * n_verts..(i + 1) * n_verts].copy_from_slice(out);
        }
        gpu.step(&device, &queue, frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        let mut errs = Vec::with_capacity(cpu_flat.len());
        for (i, (a, b)) in cpu_flat.iter().zip(&gpu_out).enumerate() {
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(b[0].is_finite() && b[1].is_finite() && b[2].is_finite(), "non-finite {i}: {b:?}");
            max_err = max_err.max(d);
            errs.push(d);
        }
        errs.sort_by(f32::total_cmp);
        p99_err = p99_err.max(percentile(&errs, 0.99));
        assert!(max_err < 1.5e-3, "frame {f}: max_err={max_err:.6} p99={p99_err:.6}");
    }

    // 1. CPU 1-core modal benchmark
    let mut cpu_ms = Vec::new();
    for f in 0..20usize {
        let (mats, skins) = if f % 2 == 0 { (&mats_a, &skins_a) } else { (&mats_b, &skins_b) };
        let t0 = Instant::now();
        for i in 0..N {
            std::hint::black_box(cpu_modals[i].step(&mats[i], &skins[i], &JiggleDrive::default(), dt));
        }
        cpu_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    cpu_ms.sort_by(f32::total_cmp);

    // 2. GPU dispatch-only + hardware TIMESTAMP_QUERY
    gpu.prepare_uniforms(&queue, dt);
    for _ in 0..10 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu.encode_step(&mut enc);
        queue.submit([enc.finish()]);
        gpu.wait_idle(&device);
    }
    let mut disp_ms = Vec::new();
    let mut ts_ms = Vec::new();
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu.encode_step(&mut enc);
        queue.submit([enc.finish()]);
        gpu.wait_idle(&device);
        disp_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu.read_last_gpu_ms(&device, &queue) {
            ts_ms.push(ms);
        }
    }
    disp_ms.sort_by(f32::total_cmp);
    ts_ms.sort_by(f32::total_cmp);

    // 3. GPU host round-trip
    let mut rt_ms = Vec::new();
    for f in 0..20usize {
        let frames = if f % 2 == 0 { &frames_a } else { &frames_b };
        let t0 = Instant::now();
        gpu.step(&device, &queue, frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        rt_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    rt_ms.sort_by(f32::total_cmp);

    let ts_str = if ts_ms.is_empty() {
        "unavailable".to_string()
    } else {
        format!("p50={:.3} ms  p99={:.3} ms", percentile(&ts_ms, 0.5), percentile(&ts_ms, 0.99))
    };
    eprintln!(
        "[jiggle_modal_gpu] 100 PEOPLE ({} verts) | adapter: {}\n\
         parity vs CPU ModalJiggle (20f): max_err={:.3} mm, p99_err={:.3} mm\n\
         CPU 1-core modal:    p50={:.2} ms  p99={:.2} ms\n\
         GPU dispatch-only:   p50={:.3} ms  p99={:.3} ms\n\
         GPU TIMESTAMP_QUERY: {}\n\
         GPU host round-trip: p50={:.2} ms  p99={:.2} ms",
        N * n_verts,
        gpu.adapter_name(),
        max_err * 1000.0,
        p99_err * 1000.0,
        percentile(&cpu_ms, 0.5),
        percentile(&cpu_ms, 0.99),
        percentile(&disp_ms, 0.5),
        percentile(&disp_ms, 0.99),
        ts_str,
        percentile(&rt_ms, 0.5),
        percentile(&rt_ms, 0.99),
    );
}

fn stats_mm(errs_m: &mut [f32]) -> (f32, f32, f32) {
    let sum_sq: f64 = errs_m.iter().map(|&e| f64::from(e) * f64::from(e)).sum();
    let rms = ((sum_sq / errs_m.len().max(1) as f64).sqrt() * 1000.0) as f32;
    errs_m.sort_by(f32::total_cmp);
    let p99 = percentile(errs_m, 0.99) * 1000.0;
    let max = errs_m.last().copied().unwrap_or(0.0) * 1000.0;
    (rms, p99, max)
}

#[test]
fn fused_flesh_bulge_and_rigid_mask_parity() {
    let mut r_heavy = PersonRecipe::woman(2, 1.65, 98.0);
    r_heavy.variety = 0.25;
    let mut r_lean = PersonRecipe::man(5, 1.80, 72.0);
    r_lean.variety = 0.25;
    let people = [Person::new(&r_heavy).unwrap(), Person::new(&r_lean).unwrap()];
    let mut fleshes = [Flesh::new(&people[0]).unwrap(), Flesh::new(&people[1]).unwrap()];
    let modals = [
        ModalJiggle::from_jiggle(&people[0], &fleshes[0].jiggle),
        ModalJiggle::from_jiggle(&people[1], &fleshes[1].jiggle),
    ];
    let modal_refs = [&modals[0], &modals[1]];
    let n_verts = people[0].body.rest_positions.len();

    // Verify pure bulge parity (zero jiggle displacement via amount=0, air=0) vs MuscleRig::bulge * share.
    let (device_b, queue_b, mut gpu_b) = {
        let flesh_refs = [&fleshes[0], &fleshes[1]];
        ModalJiggleBatchGpu::new_headless_flesh(&modal_refs, &flesh_refs).expect("headless bulge GPU")
    };
    let dt = 1.0 / 60.0;
    let t_probe = 0.35f32;
    let mats_p: Vec<_> = people
        .iter()
        .map(|p| p.bone_matrices(&Motion::Run.pose(&p.anatomy, t_probe)).unwrap())
        .collect();
    let skins_p: Vec<_> = people.iter().zip(&mats_p).map(|(p, m)| p.skin(m)).collect();
    let mut cpu_bulge = Vec::with_capacity(2);
    let mut state_slices = Vec::with_capacity(2);
    for i in 0..2 {
        fleshes[i].muscles.step(&people[i], &mats_p[i], &Affine3A::IDENTITY, &Default::default(), Some(&Default::default()), dt);
        cpu_bulge.push(fleshes[i].muscles.rig.bulge(&mats_p[i], fleshes[i].muscles.states()));
        state_slices.push(fleshes[i].muscles.states().to_vec());
    }
    let st_refs = [state_slices[0].as_slice(), state_slices[1].as_slice()];
    let zero_ctrl = [0, 1].map(|i| {
        let mut c = modals[i].controls;
        c.amount = 0.0;
        c.breath = 0.0;
        c
    });
    let frames_b = [0, 1].map(|i| ModalFrame {
        mats: &mats_p[i],
        skin: &skins_p[i],
        motion: BodyMotion::default(),
        controls: zero_ctrl[i],
    });
    gpu_b.step_flesh(&device_b, &queue_b, &frames_b, &st_refs, dt);
    let mut gpu_b_out = vec![[0.0f32; 3]; 2 * n_verts];
    gpu_b.read_positions(&device_b, &queue_b, &mut gpu_b_out).expect("bulge readback");
    for (i, label) in ["heavy_woman", "lean_man"].iter().enumerate() {
        let rest = &people[i].body.rest_positions;
        let bones = &people[i].body.bones;
        let is_rigid_bone = |bi: usize| {
            people[i].anatomy.bone_name(bi).is_some_and(|n| {
                n.starts_with("skull")
                    || n.starts_with("mandible")
                    || n.starts_with("finger_")
                    || n.starts_with("metacarpal_")
                    || n.starts_with("carpal_")
                    || n.starts_with("toe_")
                    || n.starts_with("metatarsal_")
                    || n.starts_with("talus")
            })
        };
        let mut errs = Vec::with_capacity(n_verts);
        let mut rigid_max = 0.0f32;
        let mut foot_max = 0.0f32;
        let mut rigid_cnt = 0usize;
        for v in 0..n_verts {
            let s = skins_p[i][v];
            let g = gpu_b_out[i * n_verts + v];
            let gpu_d = [g[0] - s[0], g[1] - s[1], g[2] - s[2]];
            let gd_len = (gpu_d[0] * gpu_d[0] + gpu_d[1] * gpu_d[1] + gpu_d[2] * gpu_d[2]).sqrt();
            let c_off = cpu_bulge[i].offset[v];
            let is_foot = rest[v][1] < 0.03;
            let is_rigid = is_foot || (people[i].body.weights[v][0] > 0.99 && is_rigid_bone(bones[v][0] as usize));
            if is_foot {
                foot_max = foot_max.max(gd_len);
            }
            if is_rigid && c_off.length() == 0.0 {
                rigid_cnt += 1;
                rigid_max = rigid_max.max(gd_len);
            }
            // Only evaluate pure bulge on verts well outside rigid fade zones (where CPU bulge is unmodified).
            if is_foot {
                errs.push(gd_len);
            } else if !is_rigid {
                errs.push(((gpu_d[0] - c_off.x).powi(2) + (gpu_d[1] - c_off.y).powi(2) + (gpu_d[2] - c_off.z).powi(2)).sqrt());
            }
        }
        let (rms, p99, max) = stats_mm(&mut errs);
        eprintln!(
            "[bulge_parity] {label}: rms={rms:.3} mm, p99={p99:.3} mm, max={max:.3} mm, foot_max={:.6} mm, rigid_max={:.6} mm (n={rigid_cnt})",
            foot_max * 1000.0,
            rigid_max * 1000.0
        );
        assert!(rigid_cnt > 1000, "{label} expected >1000 rigid verts, got {rigid_cnt}");
        assert!(foot_max < 1e-6 && rigid_max < 1e-6, "{label} rigid bulge leak: foot={foot_max} rigid={rigid_max}");
        assert!(rms < 0.5 && p99 < 2.0, "{label} bulge parity too coarse: rms={rms:.3} p99={p99:.3} max={max:.3}");
    }

    // Reset and run 30 running frames comparing full fused GPU Flesh vs CPU Flesh::step().
    fleshes[0].reset();
    fleshes[1].reset();
    let (device, queue, mut gpu) = {
        let flesh_refs = [&fleshes[0], &fleshes[1]];
        ModalJiggleBatchGpu::new_headless_flesh(&modal_refs, &flesh_refs).expect("headless flesh GPU")
    };
    let mut gpu_out = vec![[0.0f32; 3]; 2 * n_verts];
    let mut errs_all = [Vec::new(), Vec::new()];
    let mut rigid_max = [0.0f32; 2];
    let mut rigid_cnt = [0usize; 2];

    for frame in 0..30usize {
        let t = frame as f32 * dt;
        let mats: Vec<_> = people
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut pose = Motion::Run.pose(&p.anatomy, t + i as f32 * 0.27);
                pose.root_translation[2] += 3.0 * t;
                p.bone_matrices(&pose).unwrap()
            })
            .collect();
        let skins: Vec<_> = people.iter().zip(&mats).map(|(p, m)| p.skin(m)).collect();
        let motion = BodyMotion { breath: (t * 2.1).sin(), ..BodyMotion::default() };
        let drive = FleshDrive { motion, ..FleshDrive::default() };
        let mut cpu_moved = Vec::with_capacity(2);
        let mut st_vecs = Vec::with_capacity(2);
        for i in 0..2 {
            let mv = fleshes[i].step(&mats[i], &skins[i], &Affine3A::IDENTITY, &drive, dt);
            cpu_moved.push(mv.to_vec());
            st_vecs.push(fleshes[i].muscles.states().to_vec());
        }
        let frames = [0, 1].map(|i| ModalFrame {
            mats: &mats[i],
            skin: &skins[i],
            motion,
            controls: modals[i].controls,
        });
        let st_r = [st_vecs[0].as_slice(), st_vecs[1].as_slice()];
        gpu.step_flesh(&device, &queue, &frames, &st_r, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("flesh readback");

        for i in 0..2 {
            let mut f_errs = Vec::with_capacity(n_verts);
            for v in 0..n_verts {
                let s = skins[i][v];
                let g = gpu_out[i * n_verts + v];
                assert!(g[0].is_finite() && g[1].is_finite() && g[2].is_finite(), "non-finite p{i} v{v}");
                let cm = cpu_moved[i][v];
                if cm.length() == 0.0 {
                    let gd = ((g[0] - s[0]).powi(2) + (g[1] - s[1]).powi(2) + (g[2] - s[2]).powi(2)).sqrt();
                    rigid_max[i] = rigid_max[i].max(gd);
                    if frame == 29 {
                        rigid_cnt[i] += 1;
                    }
                }
                let c = [s[0] + cm.x, s[1] + cm.y, s[2] + cm.z];
                f_errs.push(((g[0] - c[0]).powi(2) + (g[1] - c[1]).powi(2) + (g[2] - c[2]).powi(2)).sqrt());
            }
            if frame == 29 {
                errs_all[i] = f_errs;
            }
        }
    }

    for (i, label) in ["heavy_woman", "lean_man"].iter().enumerate() {
        let (rms, p99, max) = stats_mm(&mut errs_all[i]);
        eprintln!(
            "[flesh_parity] {label} (f29 vs Flesh::step): rms={rms:.3} mm, p99={p99:.3} mm, max={max:.3} mm, rigid_max={:.6} mm (n={})",
            rigid_max[i] * 1000.0,
            rigid_cnt[i]
        );
        assert!(rigid_cnt[i] > 2000, "{label} expected >2000 rigid verts, got {}", rigid_cnt[i]);
        assert!(rigid_max[i] < 1e-6, "{label} rigid hands/feet/head leaked: {} mm", rigid_max[i] * 1000.0);
        // Modal approximation vs full coupled per-vertex Jiggle stays tightly bounded.
        assert!(rms < 5.0 && max < 35.0, "{label} flesh parity exceeded bound: rms={rms:.3} p99={p99:.3} max={max:.3}");
    }
}
