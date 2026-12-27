// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]

use foreplay_people::{
    Jiggle, JiggleDrive, Life, ModalFrame, ModalJiggle, ModalJiggleBatchGpu, Motion, Person, PersonRecipe,
};
use foreplay_skin::BodyMotion;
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
