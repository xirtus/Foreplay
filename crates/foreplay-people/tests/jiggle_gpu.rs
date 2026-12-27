// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use foreplay_people::{
    Jiggle, JiggleBatchGpu, JiggleDrive, JiggleFrame, Life, Motion, Person, PersonRecipe,
};
use foreplay_skin::BodyMotion;
use std::time::Instant;

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn diff_stats(cpu: &[[f32; 3]], gpu: &[[f32; 3]]) -> (f32, f32, f32, usize) {
    assert_eq!(cpu.len(), gpu.len());
    let mut errs = Vec::with_capacity(cpu.len());
    let mut max_err = 0.0f32;
    let mut worst_i = 0usize;
    let mut sum = 0.0f64;
    for (i, (a, b)) in cpu.iter().zip(gpu).enumerate() {
        let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        assert!(b[0].is_finite() && b[1].is_finite() && b[2].is_finite(), "non-finite GPU vertex {i}: {b:?}");
        if d > max_err {
            max_err = d;
            worst_i = i;
        }
        sum += f64::from(d);
        errs.push(d);
    }
    errs.sort_by(f32::total_cmp);
    (max_err, percentile(&errs, 0.99), (sum / cpu.len() as f64) as f32, worst_i)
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
fn parity_varied_crowd_and_edge_cases() {
    let people = make_diverse_people(6);
    let n_verts = people[0].body.rest_positions.len();
    let mut cpu_jiggles: Vec<Jiggle> = people.iter().map(|p| Jiggle::new(p).unwrap()).collect();

    // Exercise different controls: sports top, evened motion, tension, breath, slack.
    cpu_jiggles[0].wear(&vec![1.0; n_verts], 1.2);
    cpu_jiggles[1].controls.even = 0.02;
    cpu_jiggles[2].controls.firmness = 0.85;
    cpu_jiggles[3].controls.amount = 1.15;

    let refs: Vec<&Jiggle> = cpu_jiggles.iter().collect();
    let (device, queue, mut gpu) = JiggleBatchGpu::new_headless(&refs).expect("headless GPU");

    let tension_wave: Vec<f32> = (0..n_verts).map(|i| (i as f32 * 0.017).sin().abs()).collect();
    let mut gpu_out = vec![[0.0f32; 3]; people.len() * n_verts];

    let mut worst_overall = 0.0f32;
    let schedule: &[(f32, bool)] = &[
        (1.0 / 60.0, false),
        (1.0 / 60.0, false),
        (0.0, false), // dt == 0.0 on started body (must be a no-op)
        (1.0 / 50.0, false), // non-multiple of 1/240 -> carries `left`
        (1.0 / 50.0, false),
        (1.0 / 60.0, true), // mid-run cut/teleport on person 2 + reset on person 4
    ];

    let mut t = 0.0f32;
    for step_idx in 0..70usize {
        let (dt, do_cut) = if step_idx < 6 {
            schedule[step_idx]
        } else {
            (1.0 / 60.0, false)
        };
        t += dt;

        let mut mats_all = Vec::with_capacity(people.len());
        let mut skins_all = Vec::with_capacity(people.len());
        let mut cpu_flat = Vec::with_capacity(people.len() * n_verts);

        for (pi, p) in people.iter().enumerate() {
            let motion = match pi % 3 {
                0 => Motion::Run,
                1 => Motion::Walk,
                _ => Motion::Idle,
            };
            let mut pose = motion.pose(&p.anatomy, t + pi as f32 * 0.37);
            pose.root_translation[2] += if do_cut && pi == 2 { 80.0 } else { (pi as f32) * 0.4 + 2.2 * t };
            if do_cut && pi == 4 {
                cpu_jiggles[pi].reset();
                gpu.reset_person(&queue, pi);
            }
            let mats = p.bone_matrices(&pose).unwrap();
            let skin = p.skin(&mats);
            let motion_vitals = BodyMotion {
                breath: 0.4 + 0.5 * (t * 2.1 + pi as f32).sin(),
                ..BodyMotion::default()
            };
            let ten = if pi % 2 == 1 { Some(tension_wave.as_slice()) } else { None };
            let drive = JiggleDrive { tension: ten, motion: motion_vitals };
            let out = cpu_jiggles[pi].step(&mats, &skin, &drive, dt);
            cpu_flat.extend_from_slice(out);
            mats_all.push(mats);
            skins_all.push(skin);
        }

        let frames: Vec<JiggleFrame<'_>> = (0..people.len())
            .map(|pi| JiggleFrame {
                mats: &mats_all[pi],
                skin: &skins_all[pi],
                tension: if pi % 2 == 1 { Some(tension_wave.as_slice()) } else { None },
                motion: BodyMotion {
                    breath: 0.4 + 0.5 * (t * 2.1 + pi as f32).sin(),
                    ..BodyMotion::default()
                },
                controls: cpu_jiggles[pi].controls,
            })
            .collect();

        gpu.step(&device, &queue, &frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");

        let (max_e, p99_e, mean_e, worst_i) = diff_stats(&cpu_flat, &gpu_out);
        worst_overall = worst_overall.max(max_e);
        assert!(
            max_e < 2.5e-4,
            "step {step_idx} dt={dt} cut={do_cut}: max={max_e:.6} p99={p99_e:.6} mean={mean_e:.6} worst_person={} worst_vert={}",
            worst_i / n_verts,
            worst_i % n_verts
        );
    }

    // Exercise dynamic wear() update on person 0 after running.
    let cover = vec![1.0f32; n_verts];
    cpu_jiggles[0].wear(&cover, 2.0);
    gpu.wear_person(&queue, 0, &cpu_jiggles[0]);
    for _ in 0..10 {
        t += 1.0 / 60.0;
        let mut mats_all = Vec::new();
        let mut skins_all = Vec::new();
        let mut cpu_flat = Vec::new();
        for (pi, p) in people.iter().enumerate() {
            let mut pose = Motion::Run.pose(&p.anatomy, t + pi as f32 * 0.37);
            pose.root_translation[2] += 2.2 * t;
            let mats = p.bone_matrices(&pose).unwrap();
            let skin = p.skin(&mats);
            let out = cpu_jiggles[pi].step(&mats, &skin, &JiggleDrive::default(), 1.0 / 60.0);
            cpu_flat.extend_from_slice(out);
            mats_all.push(mats);
            skins_all.push(skin);
        }
        let frames: Vec<JiggleFrame<'_>> = (0..people.len())
            .map(|pi| JiggleFrame {
                mats: &mats_all[pi],
                skin: &skins_all[pi],
                tension: None,
                motion: BodyMotion::default(),
                controls: cpu_jiggles[pi].controls,
            })
            .collect();
        gpu.step(&device, &queue, &frames, 1.0 / 60.0);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        let (max_e, _, _, _) = diff_stats(&cpu_flat, &gpu_out);
        worst_overall = worst_overall.max(max_e);
        assert!(max_e < 2.5e-4, "post-wear max_err={max_e:.6}");
    }

    eprintln!("[jiggle_gpu] parity_varied_crowd_and_edge_cases PASS: worst_err = {:.6} m ({:.3} mm)", worst_overall, worst_overall * 1000.0);
}

#[test]
fn edge_cases_and_extreme_controls() {
    let people = make_diverse_people(2);
    let n_verts = people[0].body.rest_positions.len();
    let mut cpu_jiggles: Vec<Jiggle> = people.iter().map(|p| Jiggle::new(p).unwrap()).collect();

    // Edge-case schedule: unstarted dt=0.0, dt<1e-6, dt=0.001 (n_ticks=0), dt=1/60,
    // dt=1/30, dt=0.25 (60 ticks!), dt>0.25 cut, partial tension, extreme controls.
    cpu_jiggles[0].controls.slack = 3.5; // > 2.0 clamp
    cpu_jiggles[0].controls.firmness = -0.2; // <= 0.0 clamp
    cpu_jiggles[0].controls.amount = 0.0;
    cpu_jiggles[1].controls.slack = -1.0; // < 0.0 clamp
    cpu_jiggles[1].controls.even = -0.05; // < 0.0 clamp

    let refs: Vec<&Jiggle> = cpu_jiggles.iter().collect();
    let (device, queue, mut gpu) = JiggleBatchGpu::new_headless(&refs).expect("headless GPU");
    let mut gpu_out = vec![[0.0f32; 3]; 2 * n_verts];
    let partial_tension = vec![0.7f32; n_verts / 3];
    let dts = [0.0f32, 1e-7, 0.001, 1.0 / 60.0, 1.0 / 30.0, 0.25, 0.5, 1.0 / 60.0, 1.0 / 60.0];
    let mut t = 0.0f32;
    let mut worst = 0.0f32;
    for (step_idx, &dt) in dts.iter().enumerate() {
        t += dt.min(0.05);
        let mut mats_all = Vec::new();
        let mut skins_all = Vec::new();
        let mut cpu_flat = Vec::new();
        for (pi, p) in people.iter().enumerate() {
            let mats = p.bone_matrices(&Motion::Run.pose(&p.anatomy, t + pi as f32 * 0.2)).unwrap();
            let skin = p.skin(&mats);
            let ten = if pi == 1 && step_idx % 2 == 0 { Some(partial_tension.as_slice()) } else { None };
            let out = cpu_jiggles[pi].step(&mats, &skin, &JiggleDrive { tension: ten, ..JiggleDrive::default() }, dt);
            cpu_flat.extend_from_slice(out);
            mats_all.push(mats);
            skins_all.push(skin);
        }
        let frames: Vec<JiggleFrame<'_>> = (0..2)
            .map(|pi| JiggleFrame {
                mats: &mats_all[pi],
                skin: &skins_all[pi],
                tension: if pi == 1 && step_idx % 2 == 0 { Some(partial_tension.as_slice()) } else { None },
                motion: BodyMotion::default(),
                controls: cpu_jiggles[pi].controls,
            })
            .collect();
        gpu.step(&device, &queue, &frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        let (max_e, p99_e, _, worst_i) = diff_stats(&cpu_flat, &gpu_out);
        worst = worst.max(max_e);
        assert!(
            max_e < 4e-4,
            "edge step {step_idx} dt={dt}: max={max_e:.6} p99={p99_e:.6} p={} v={}",
            worst_i / n_verts,
            worst_i % n_verts
        );
    }
    eprintln!("[jiggle_gpu] edge_cases_and_validation_matrix PASS: worst_err = {:.6} m ({:.3} mm)", worst, worst * 1000.0);
}

#[test]
fn hundred_people_parity_and_bench() {
    const N: usize = 100;
    let template_people = make_diverse_people(10);
    let n_verts = template_people[0].body.rest_positions.len();
    let template_jiggles: Vec<Jiggle> = template_people.iter().map(|p| Jiggle::new(p).unwrap()).collect();

    // Build 100 people by cloning the 10 varied archetypes (real varied body shapes, fat, muscle, breasts, slack).
    let people: Vec<&Person> = (0..N).map(|i| &template_people[i % 10]).collect();
    let mut cpu_jiggles: Vec<Jiggle> = (0..N).map(|i| template_jiggles[i % 10].clone()).collect();
    let refs: Vec<&Jiggle> = cpu_jiggles.iter().collect();

    let (device, queue, mut gpu) = JiggleBatchGpu::new_headless(&refs).expect("headless GPU for 100 people");
    let info = {
        let inst = wgpu::Instance::default();
        pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map(|a| a.get_info())
        .ok()
    };

    // Precompute one frame of poses + skins for honest solver-only comparison.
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

    let mut gpu_out = vec![[0.0f32; 3]; N * n_verts];
    let mut cpu_flat = vec![[0.0f32; 3]; N * n_verts];

    let frames_a: Vec<JiggleFrame<'_>> = (0..N)
        .map(|i| JiggleFrame {
            mats: &mats_a[i],
            skin: &skins_a[i],
            tension: None,
            motion: BodyMotion::default(),
            controls: cpu_jiggles[i].controls,
        })
        .collect();
    let frames_b: Vec<JiggleFrame<'_>> = (0..N)
        .map(|i| JiggleFrame {
            mats: &mats_b[i],
            skin: &skins_b[i],
            tension: None,
            motion: BodyMotion::default(),
            controls: cpu_jiggles[i].controls,
        })
        .collect();

    // Warmup + parity over 20 frames (alternating motion poses so velocity/accel are live).
    let mut max_err_all = 0.0f32;
    let mut p99_err_all = 0.0f32;
    for f in 0..20usize {
        let (mats, skins, frames) = if f % 2 == 0 {
            (&mats_a, &skins_a, &frames_a)
        } else {
            (&mats_b, &skins_b, &frames_b)
        };
        for i in 0..N {
            let out = cpu_jiggles[i].step(&mats[i], &skins[i], &JiggleDrive::default(), dt);
            cpu_flat[i * n_verts..(i + 1) * n_verts].copy_from_slice(out);
        }
        gpu.step(&device, &queue, frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        let (max_e, p99_e, _, worst_i) = diff_stats(&cpu_flat, &gpu_out);
        max_err_all = max_err_all.max(max_e);
        p99_err_all = p99_err_all.max(p99_e);
        assert!(
            max_e < 3e-4,
            "100-person frame {f}: max_err={max_e:.6} p99={p99_e:.6} p={} v={}",
            worst_i / n_verts,
            worst_i % n_verts
        );
    }

    // Print active-fat diagnostics for bandwidth optimization.
    let mut active_by_fat = 0usize;
    for j in &cpu_jiggles {
        for &f in j.fat() {
            if f > 1e-4 {
                active_by_fat += 1;
            }
        }
    }
    eprintln!(
        "[jiggle_gpu] stats: fat>0.1mm={:.1}% ({} / {} verts)",
        100.0 * active_by_fat as f64 / (N * n_verts) as f64,
        active_by_fat,
        N * n_verts,
    );

    // 1. CPU 1-core benchmark (10 frames of 100 people).
    let mut cpu_ms = Vec::new();
    for f in 0..10usize {
        let (mats, skins) = if f % 2 == 0 { (&mats_a, &skins_a) } else { (&mats_b, &skins_b) };
        let t0 = Instant::now();
        for i in 0..N {
            std::hint::black_box(cpu_jiggles[i].step(&mats[i], &skins[i], &JiggleDrive::default(), dt));
        }
        cpu_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    cpu_ms.sort_by(f32::total_cmp);

    // 2. GPU dispatch-only benchmark (GPU-resident inputs, zero host upload/readback, 60 frames after warmup).
    let max_ticks = gpu.prepare_uniforms(&queue, dt);
    for _ in 0..10 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu.encode_step(&mut enc, max_ticks);
        queue.submit([enc.finish()]);
        gpu.wait_idle(&device);
    }
    let mut gpu_ts_ms = Vec::new();
    let mut gpu_dispatch_ms = Vec::new();
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu.encode_step(&mut enc, max_ticks);
        queue.submit([enc.finish()]);
        gpu.wait_idle(&device);
        gpu_dispatch_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu.read_last_gpu_ms(&device, &queue) {
            gpu_ts_ms.push(ms);
        }
    }
    gpu_dispatch_ms.sort_by(f32::total_cmp);
    gpu_ts_ms.sort_by(f32::total_cmp);

    // 3. GPU host round-trip benchmark (CPU upload + dispatch + readback, 20 frames).
    let mut gpu_rt_ms = Vec::new();
    for f in 0..20usize {
        let frames = if f % 2 == 0 { &frames_a } else { &frames_b };
        let t0 = Instant::now();
        gpu.step(&device, &queue, frames, dt);
        gpu.read_positions(&device, &queue, &mut gpu_out).expect("readback");
        gpu_rt_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    gpu_rt_ms.sort_by(f32::total_cmp);

    let cpu_p50 = percentile(&cpu_ms, 0.5);
    let cpu_p99 = percentile(&cpu_ms, 0.99);
    let disp_p50 = percentile(&gpu_dispatch_ms, 0.5);
    let disp_p99 = percentile(&gpu_dispatch_ms, 0.99);
    let rt_p50 = percentile(&gpu_rt_ms, 0.5);
    let rt_p99 = percentile(&gpu_rt_ms, 0.99);

    let ts_line = if gpu_ts_ms.is_empty() {
        "unavailable".to_string()
    } else {
        format!("p50={:.2} ms  p99={:.2} ms  ({:.1}x vs CPU)", percentile(&gpu_ts_ms, 0.5), percentile(&gpu_ts_ms, 0.99), cpu_p50 / percentile(&gpu_ts_ms, 0.5).max(1e-6))
    };
    eprintln!(
        "[jiggle_gpu] 100 PEOPLE ({} verts total) | adapter: {:?}\n\
         parity (20 frames, all {} verts): max_err={:.6} m ({:.3} mm), p99_err={:.6} m ({:.3} mm)\n\
         CPU 1-core:          p50={:.2} ms  p99={:.2} ms\n\
         GPU dispatch-only:   p50={:.2} ms  p99={:.2} ms  ({:.1}x vs CPU)\n\
         GPU TIMESTAMP_QUERY: {}\n\
         GPU host round-trip: p50={:.2} ms  p99={:.2} ms  ({:.1}x vs CPU)",
        N * n_verts,
        info.map(|i| format!("{} ({:?})", i.name, i.backend)),
        N * n_verts,
        max_err_all,
        max_err_all * 1000.0,
        p99_err_all,
        p99_err_all * 1000.0,
        cpu_p50,
        cpu_p99,
        disp_p50,
        disp_p99,
        cpu_p50 / disp_p50.max(1e-6),
        ts_line,
        rt_p50,
        rt_p99,
        cpu_p50 / rt_p50.max(1e-6),
    );
}
