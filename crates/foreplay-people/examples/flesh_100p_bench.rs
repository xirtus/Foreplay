// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Factory benchmark & parity CLI for 100 full-`Flesh` people on GPU.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example flesh_100p_bench -- --json [--dump-errors path.csv] [--dump-svg path.svg]

#![forbid(unsafe_code)]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("flesh_100p_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    use bevy_math::Affine3A;
    use foreplay_people::dual_pack::DualBone16;
    use foreplay_people::flesh_lod::{
        FleshLodConfig, FleshLodInput, FleshLodState, LodTier, plan_crowd,
    };
    use foreplay_people::{
        Flesh, FleshDrive, JiggleDrive, Life, MODAL_COUNT, ModalFrame, ModalJiggle,
        ModalJiggleBatchGpu, Motion, Person, PersonRecipe, ResidentFleshBatchGpu, ResidentFrame,
    };
    use foreplay_skin::BodyMotion;
    use std::fmt::Write as _;
    use std::fs;
    use std::time::Instant;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut emit_json = false;
    let mut dump_csv: Option<String> = None;
    let mut dump_svg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => emit_json = true,
            "--dump-errors" | "--dump-csv" => {
                if let Some(p) = args.get(i + 1) {
                    dump_csv = Some(p.clone());
                    i += 1;
                } else {
                    eprintln!("missing path after {}", args[i]);
                    std::process::exit(2);
                }
            }
            "--dump-svg" => {
                if let Some(p) = args.get(i + 1) {
                    dump_svg = Some(p.clone());
                    i += 1;
                } else {
                    eprintln!("missing path after --dump-svg");
                    std::process::exit(2);
                }
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    const N_PEOPLE: usize = 100;
    const N_TEMPLATES: usize = 10;
    let dt = 1.0 / 60.0;

    let templates: Vec<Person> = (0..N_TEMPLATES)
        .map(|k| {
            let (woman, h, kg, age) = match k {
                0 => (true, 1.65, 98.0, 34.0),  // heavy woman (representative)
                1 => (false, 1.80, 72.0, 29.0), // lean man (representative)
                _ => {
                    let woman = k % 2 == 0;
                    let kg = 54.0 + ((k * 19) % 74) as f32;
                    let h = if woman {
                        1.56 + ((k * 7) % 24) as f32 * 0.01
                    } else {
                        1.66 + ((k * 11) % 28) as f32 * 0.01
                    };
                    let age = if k % 5 == 0 { 78.0 } else { 30.0 };
                    (woman, h, kg, age)
                }
            };
            let mut r = if woman {
                PersonRecipe::woman(k as u64, h, kg)
            } else {
                PersonRecipe::man(k as u64, h, kg)
            };
            r.variety = 0.25;
            if age > 40.0 {
                r.set_life(Life { age_years: age, fitness: 0.3, ..Life::default() });
            }
            Person::new(&r).expect("template person")
        })
        .collect();

    let t_build = Instant::now();
    let template_fleshes: Vec<Flesh> = templates.iter().map(|p| Flesh::new(p).expect("template flesh")).collect();
    let template_modals: Vec<ModalJiggle> = templates
        .iter()
        .zip(&template_fleshes)
        .map(|(p, f)| ModalJiggle::from_jiggle(p, &f.jiggle))
        .collect();
    let build_s = t_build.elapsed().as_secs_f32();
    let n_verts = templates[0].body.rest_positions.len();
    let n_bones = templates[0].anatomy.bones().len();
    let n_strands = template_fleshes[0].muscles.rig.strands.len();

    let people: Vec<&Person> = (0..N_PEOPLE).map(|k| &templates[k % N_TEMPLATES]).collect();
    let mut cpu_modals: Vec<ModalJiggle> = (0..N_PEOPLE).map(|k| template_modals[k % N_TEMPLATES].clone()).collect();
    let modal_refs: Vec<&ModalJiggle> = (0..N_PEOPLE).map(|k| &template_modals[k % N_TEMPLATES]).collect();
    let flesh_refs: Vec<&Flesh> = (0..N_PEOPLE).map(|k| &template_fleshes[k % N_TEMPLATES]).collect();

    // Prepare alternating running frames A/B for all 100 staggered people.
    let mats_a: Vec<_> = (0..N_PEOPLE)
        .map(|k| {
            let mut pose = Motion::Run.pose(&people[k].anatomy, k as f32 * 0.11);
            pose.root_translation[2] += k as f32 * 0.05;
            people[k].bone_matrices(&pose).unwrap()
        })
        .collect();
    let skins_a: Vec<_> = (0..N_PEOPLE).map(|k| people[k].skin(&mats_a[k])).collect();
    let mats_b: Vec<_> = (0..N_PEOPLE)
        .map(|k| {
            let mut pose = Motion::Run.pose(&people[k].anatomy, k as f32 * 0.11 + dt);
            pose.root_translation[2] += k as f32 * 0.05 + 3.0 * dt;
            people[k].bone_matrices(&pose).unwrap()
        })
        .collect();
    let skins_b: Vec<_> = (0..N_PEOPLE).map(|k| people[k].skin(&mats_b[k])).collect();
    let motion = BodyMotion { breath: 0.65, ..BodyMotion::default() };
    let frames_a: Vec<ModalFrame<'_>> = (0..N_PEOPLE)
        .map(|k| ModalFrame { mats: &mats_a[k], skin: &skins_a[k], motion, controls: cpu_modals[k].controls })
        .collect();
    let frames_b: Vec<ModalFrame<'_>> = (0..N_PEOPLE)
        .map(|k| ModalFrame { mats: &mats_b[k], skin: &skins_b[k], motion, controls: cpu_modals[k].controls })
        .collect();

    // Precompute muscle states for template 0..10 using Running frames.
    let mut rep_fleshes = [template_fleshes[0].clone(), template_fleshes[1].clone()];
    let mut state_bank_a = Vec::with_capacity(N_TEMPLATES);
    let mut state_bank_b = Vec::with_capacity(N_TEMPLATES);
    for t_idx in 0..N_TEMPLATES {
        let mut fm = template_fleshes[t_idx].clone();
        let sa = fm.muscles.step(&templates[t_idx], &mats_a[t_idx], &Affine3A::IDENTITY, &Default::default(), Some(&Default::default()), dt).to_vec();
        let sb = fm.muscles.step(&templates[t_idx], &mats_b[t_idx], &Affine3A::IDENTITY, &Default::default(), Some(&Default::default()), dt).to_vec();
        state_bank_a.push(sa);
        state_bank_b.push(sb);
    }
    let st_refs_a: Vec<&[_]> = (0..N_PEOPLE).map(|k| state_bank_a[k % N_TEMPLATES].as_slice()).collect();
    let st_refs_b: Vec<&[_]> = (0..N_PEOPLE).map(|k| state_bank_b[k % N_TEMPLATES].as_slice()).collect();

    let pct = |v: &mut Vec<f32>, q: f32| -> f32 {
        v.sort_by(f32::total_cmp);
        let idx = ((v.len() - 1) as f32 * q).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    // 1. Benchmark Jiggle-only ModalJiggleBatchGpu (100 people)
    let (dev_j, q_j, mut gpu_j) = ModalJiggleBatchGpu::new_headless(&modal_refs).expect("jiggle-only GPU");
    let adapter = gpu_j.adapter_name().to_string();
    let mut gpu_out = vec![[0.0f32; 3]; N_PEOPLE * n_verts];
    gpu_j.step(&dev_j, &q_j, &frames_a, dt);
    gpu_j.step(&dev_j, &q_j, &frames_b, dt);
    for _ in 0..10 {
        let mut enc = dev_j.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_j.encode_step(&mut enc);
        q_j.submit([enc.finish()]);
        gpu_j.wait_idle(&dev_j);
    }
    let mut j_disp = Vec::with_capacity(60);
    let mut j_ts = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = dev_j.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_j.encode_step(&mut enc);
        q_j.submit([enc.finish()]);
        gpu_j.wait_idle(&dev_j);
        j_disp.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu_j.read_last_gpu_ms(&dev_j, &q_j) {
            j_ts.push(ms);
        }
    }
    let mut j_rt = Vec::with_capacity(20);
    for f in 0..20usize {
        let fr = if f % 2 == 0 { &frames_a } else { &frames_b };
        let t0 = Instant::now();
        gpu_j.step(&dev_j, &q_j, fr, dt);
        gpu_j.read_positions(&dev_j, &q_j, &mut gpu_out).expect("jiggle readback");
        j_rt.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    let mut j_cpu = Vec::with_capacity(12);
    for f in 0..12usize {
        let (ms, sk) = if f % 2 == 0 { (&mats_a, &skins_a) } else { (&mats_b, &skins_b) };
        let t0 = Instant::now();
        for k in 0..N_PEOPLE {
            std::hint::black_box(cpu_modals[k].step(&ms[k], &sk[k], &JiggleDrive { tension: None, motion }, dt));
        }
        j_cpu.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    drop((dev_j, q_j, gpu_j));

    // 2. Benchmark Fused GPU Flesh (100 people: Muscles + Bulge + Tension + Share + Modal + Hang)
    let (dev_f, q_f, mut gpu_f) = ModalJiggleBatchGpu::new_headless_flesh(&modal_refs, &flesh_refs).expect("fused Flesh GPU");
    gpu_f.step_flesh(&dev_f, &q_f, &frames_a, &st_refs_a, dt);
    gpu_f.step_flesh(&dev_f, &q_f, &frames_b, &st_refs_b, dt);
    for _ in 0..10 {
        let mut enc = dev_f.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_f.encode_step(&mut enc);
        q_f.submit([enc.finish()]);
        gpu_f.wait_idle(&dev_f);
    }
    let mut f_disp = Vec::with_capacity(60);
    let mut f_ts = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = dev_f.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_f.encode_step(&mut enc);
        q_f.submit([enc.finish()]);
        gpu_f.wait_idle(&dev_f);
        f_disp.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu_f.read_last_gpu_ms(&dev_f, &q_f) {
            f_ts.push(ms);
        }
    }
    let mut f_rt = Vec::with_capacity(20);
    for f in 0..20usize {
        let (fr, st) = if f % 2 == 0 { (&frames_a, &st_refs_a) } else { (&frames_b, &st_refs_b) };
        let t0 = Instant::now();
        gpu_f.step_flesh(&dev_f, &q_f, fr, st, dt);
        gpu_f.read_positions(&dev_f, &q_f, &mut gpu_out).expect("flesh readback");
        f_rt.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    drop((dev_f, q_f, gpu_f));

    // 2b. Benchmark Zero-CPU-Skinning GPU-Resident Flesh (100 people, DualBone16 16 B/bone, all 240 Hz)
    let tpl_refs: Vec<&Person> = templates.iter().collect();
    let tpl_ids: Vec<u32> = (0..N_PEOPLE).map(|k| (k % N_TEMPLATES) as u32).collect();
    let r_frames_a: Vec<ResidentFrame<'_>> = (0..N_PEOPLE)
        .map(|k| ResidentFrame { mats: &mats_a[k], states: Some(st_refs_a[k]), motion, controls: cpu_modals[k].controls })
        .collect();
    let r_frames_b: Vec<ResidentFrame<'_>> = (0..N_PEOPLE)
        .map(|k| ResidentFrame { mats: &mats_b[k], states: Some(st_refs_b[k]), motion, controls: cpu_modals[k].controls })
        .collect();
    let (dev_r, q_r, mut gpu_r) =
        ResidentFleshBatchGpu::new_headless(&tpl_refs, &tpl_ids, &modal_refs, Some(&flesh_refs)).expect("resident Flesh GPU");
    let r_upload_bytes = gpu_r.upload_bytes_per_frame();
    let r_upload_bytes_gpu_muscles =
        r_upload_bytes.saturating_sub((N_PEOPLE * (n_strands + MODAL_COUNT) * 4) as u64);
    let r_vrest_bytes = gpu_r.vrest_bytes();
    gpu_r.step_mats(&dev_r, &q_r, &r_frames_a, dt);
    gpu_r.step_mats(&dev_r, &q_r, &r_frames_b, dt);
    gpu_r.wait_idle(&dev_r);
    for _ in 0..10 {
        let mut enc = dev_r.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_r.encode_step(&mut enc);
        q_r.submit([enc.finish()]);
        gpu_r.wait_idle(&dev_r);
    }
    let mut r_disp = Vec::with_capacity(60);
    let mut r_ts = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = dev_r.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_r.encode_step(&mut enc);
        q_r.submit([enc.finish()]);
        gpu_r.wait_idle(&dev_r);
        r_disp.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu_r.read_last_gpu_ms(&dev_r, &q_r) {
            r_ts.push(ms);
        }
    }
    // Real game-loop cost: pack DualBone16 + upload + encode + submit (zero CPU skin, zero readback).
    let mut r_submit = Vec::with_capacity(40);
    for f in 0..40usize {
        let fr = if f % 2 == 0 { &r_frames_a } else { &r_frames_b };
        let t0 = Instant::now();
        gpu_r.step_mats(&dev_r, &q_r, fr, dt);
        r_submit.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    gpu_r.wait_idle(&dev_r);

    // 2c. Realistic Crowd M4-LOD 100p (20 Hero + 30 Mid + 50 Far/Sleep) on the same DualBone16 GPU batch.
    let lod_cfg = FleshLodConfig::default();
    let crowd_inputs: Vec<FleshLodInput> = (0..N_PEOPLE)
        .map(|k| {
            if k < 20 {
                FleshLodInput { distance_m: 4.0 + k as f32 * 0.5, speed_mps: 3.0 }
            } else if k < 50 {
                FleshLodInput { distance_m: 16.0 + (k - 20) as f32 * 0.28, speed_mps: 1.4 }
            } else if k < 80 {
                FleshLodInput { distance_m: 28.0 + (k - 50) as f32 * 0.3, speed_mps: 0.02 }
            } else {
                FleshLodInput { distance_m: 44.0 + (k - 80) as f32 * 0.8, speed_mps: 1.2 }
            }
        })
        .collect();
    let mut crowd_states: Vec<FleshLodState> = (0..N_PEOPLE)
        .map(|k| {
            let tier = if k < 20 {
                LodTier::Hero240Hz
            } else if k < 50 {
                LodTier::Mid60HzNoHang
            } else {
                LodTier::SleepSkip
            };
            FleshLodState::new(tier)
        })
        .collect();
    let plans_f0 = plan_crowd(0, &crowd_inputs, &mut crowd_states, &lod_cfg);
    let plans_f1 = plan_crowd(1, &crowd_inputs, &mut crowd_states, &lod_cfg);
    gpu_r.step_mats_lod(&dev_r, &q_r, &r_frames_a, &plans_f0, dt);
    gpu_r.step_mats_lod(&dev_r, &q_r, &r_frames_b, &plans_f1, dt);
    gpu_r.wait_idle(&dev_r);
    for _ in 0..10 {
        let mut enc = dev_r.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_r.encode_step(&mut enc);
        q_r.submit([enc.finish()]);
        gpu_r.wait_idle(&dev_r);
    }
    let mut r_lod_disp = Vec::with_capacity(60);
    let mut r_lod_ts = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut enc = dev_r.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        gpu_r.encode_step(&mut enc);
        q_r.submit([enc.finish()]);
        gpu_r.wait_idle(&dev_r);
        r_lod_disp.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = gpu_r.read_last_gpu_ms(&dev_r, &q_r) {
            r_lod_ts.push(ms);
        }
    }
    let mut r_lod_submit = Vec::with_capacity(40);
    for f in 0..40usize {
        let fr = if f % 2 == 0 { &r_frames_a } else { &r_frames_b };
        let plans = plan_crowd((f + 2) as u64, &crowd_inputs, &mut crowd_states, &lod_cfg);
        let t0 = Instant::now();
        gpu_r.step_mats_lod(&dev_r, &q_r, fr, &plans, dt);
        r_lod_submit.push(t0.elapsed().as_secs_f32() * 1000.0);
    }
    gpu_r.wait_idle(&dev_r);
    drop((dev_r, q_r, gpu_r));

    // 3. Representative 30-frame running parity vs CPU Flesh::step() (heavy woman + lean man)
    //    Measures both legacy ModalJiggleBatchGpu and zero-CPU-skinning ResidentFleshBatchGpu (DualBone16).
    let rep_tpls = [&templates[0], &templates[1]];
    let rep_tpl_ids = [0u32, 1];
    let rep_modals = [&template_modals[0], &template_modals[1]];
    let rep_flesh_refs = [&template_fleshes[0], &template_fleshes[1]];
    let (dev_p, q_p, mut gpu_p) = ModalJiggleBatchGpu::new_headless_flesh(&rep_modals, &rep_flesh_refs).expect("parity GPU");
    let mut gpu_res_p = ResidentFleshBatchGpu::new(
        &dev_p,
        &q_p,
        &rep_tpls,
        &rep_tpl_ids,
        &rep_modals,
        Some(&rep_flesh_refs),
    )
    .expect("resident parity GPU");
    let mut rep_gpu_out = vec![[0.0f32; 3]; 2 * n_verts];
    let mut rep_res_out = vec![[0.0f32; 3]; 2 * n_verts];
    let mut last_skins = [Vec::new(), Vec::new()];
    let mut last_cpu_moved = [Vec::new(), Vec::new()];
    let mut cpu_flesh_1p_ms = Vec::with_capacity(30);
    for f in 0..30usize {
        let t = f as f32 * dt;
        let run_motion = BodyMotion { breath: (t * 2.1).sin(), ..BodyMotion::default() };
        let drive = FleshDrive { motion: run_motion, ..FleshDrive::default() };
        let mats = [0, 1].map(|k| {
            let mut pose = Motion::Run.pose(&templates[k].anatomy, t + k as f32 * 0.27);
            pose.root_translation[2] += 3.0 * t;
            templates[k].bone_matrices(&pose).unwrap()
        });
        let skins = [0, 1].map(|k| templates[k].skin(&mats[k]));
        let mut st_vecs = [Vec::new(), Vec::new()];
        for k in 0..2 {
            let t0 = Instant::now();
            let mv = rep_fleshes[k].step(&mats[k], &skins[k], &Affine3A::IDENTITY, &drive, dt);
            cpu_flesh_1p_ms.push(t0.elapsed().as_secs_f32() * 1000.0);
            if f == 29 {
                last_cpu_moved[k] = mv.to_vec();
            }
            st_vecs[k] = rep_fleshes[k].muscles.states().to_vec();
        }
        let fr = [0, 1].map(|k| ModalFrame { mats: &mats[k], skin: &skins[k], motion: run_motion, controls: rep_modals[k].controls });
        let st_r = [st_vecs[0].as_slice(), st_vecs[1].as_slice()];
        gpu_p.step_flesh(&dev_p, &q_p, &fr, &st_r, dt);
        let res_fr = [0, 1].map(|k| ResidentFrame {
            mats: &mats[k],
            states: Some(st_vecs[k].as_slice()),
            motion: run_motion,
            controls: rep_modals[k].controls,
        });
        gpu_res_p.step_mats(&dev_p, &q_p, &res_fr, dt);
        if f == 29 {
            gpu_p.read_positions(&dev_p, &q_p, &mut rep_gpu_out).expect("rep readback");
            gpu_res_p.read_positions(&dev_p, &q_p, &mut rep_res_out).expect("resident rep readback");
            last_skins = skins;
        }
    }
    let mut rep_stats = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); 2];
    let mut res_rep_stats = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); 2];
    let mut csv_buf = String::from("person,vert,x_m,y_m,z_m,cpu_flesh_mm,gpu_modal_flesh_mm,err_mm,rigid\n");
    let mut svg_pts: [Vec<(f32, f32, f32, f32, f32)>; 2] = [Vec::new(), Vec::new()];
    let labels = ["heavy_woman", "lean_man"];
    for k in 0..2 {
        let mut errs = Vec::with_capacity(n_verts);
        let mut rigid_max = 0.0f32;
        let mut res_errs = Vec::with_capacity(n_verts);
        let mut res_rigid_max = 0.0f32;
        for v in 0..n_verts {
            let s = last_skins[k][v];
            let g = rep_gpu_out[k * n_verts + v];
            let rg = rep_res_out[k * n_verts + v];
            let cm = last_cpu_moved[k][v];
            let gd = [g[0] - s[0], g[1] - s[1], g[2] - s[2]];
            let cpu_mm = cm.length() * 1000.0;
            let gpu_mm = (gd[0] * gd[0] + gd[1] * gd[1] + gd[2] * gd[2]).sqrt() * 1000.0;
            let err_m = ((gd[0] - cm.x).powi(2) + (gd[1] - cm.y).powi(2) + (gd[2] - cm.z).powi(2)).sqrt();
            let err_mm = err_m * 1000.0;
            errs.push(err_m);
            let want = [s[0] + cm.x, s[1] + cm.y, s[2] + cm.z];
            let res_err_m = ((rg[0] - want[0]).powi(2) + (rg[1] - want[1]).powi(2) + (rg[2] - want[2]).powi(2)).sqrt();
            let res_err_mm = res_err_m * 1000.0;
            res_errs.push(res_err_m);
            if cm.length() == 0.0 {
                rigid_max = rigid_max.max(gpu_mm);
                res_rigid_max = res_rigid_max.max(res_err_mm);
            }
            if dump_csv.is_some() {
                let _ = writeln!(
                    csv_buf,
                    "{},{v},{:.5},{:.5},{:.5},{cpu_mm:.4},{gpu_mm:.4},{err_mm:.4},{}",
                    labels[k],
                    s[0],
                    s[1],
                    s[2],
                    u8::from(cm.length() == 0.0)
                );
            }
            if dump_svg.is_some() && v % 3 == 0 {
                svg_pts[k].push((s[0], s[1], s[2], gpu_mm, err_mm));
            }
        }
        let sum_sq: f64 = errs.iter().map(|&e| f64::from(e) * f64::from(e)).sum();
        let rms_mm = ((sum_sq / n_verts as f64).sqrt() * 1000.0) as f32;
        let p99_mm = pct(&mut errs, 0.99) * 1000.0;
        let max_mm = errs.last().copied().unwrap_or(0.0) * 1000.0;
        rep_stats[k] = (rms_mm, p99_mm, max_mm, rigid_max);

        let res_sum_sq: f64 = res_errs.iter().map(|&e| f64::from(e) * f64::from(e)).sum();
        let res_rms_mm = ((res_sum_sq / n_verts as f64).sqrt() * 1000.0) as f32;
        let res_p99_mm = pct(&mut res_errs, 0.99) * 1000.0;
        let res_max_mm = res_errs.last().copied().unwrap_or(0.0) * 1000.0;
        res_rep_stats[k] = (res_rms_mm, res_p99_mm, res_max_mm, res_rigid_max);
    }

    if let Some(ref path) = dump_csv {
        fs::write(path, &csv_buf).expect("write csv dump");
        eprintln!("wrote CSV dump: {path} ({} rows)", 2 * n_verts);
    }
    if let Some(ref path) = dump_svg {
        let mut svg = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="960" height="460" viewBox="0 0 960 460" style="background:#0d1117;font-family:system-ui,sans-serif">"##,
        );
        let heat = |v: f32, hi: f32| -> String {
            let t = (v / hi).clamp(0.0, 1.0);
            let r = (30.0 + 225.0 * (t * 1.4).min(1.0)) as u8;
            let g = (100.0 + 140.0 * (1.0 - (t - 0.5).abs() * 2.0).max(0.0)) as u8;
            let b = (210.0 * (1.0 - t)) as u8;
            format!("#{r:02x}{g:02x}{b:02x}")
        };
        for (k, label) in labels.iter().enumerate() {
            let x_off_disp = 150.0 + k as f32 * 460.0;
            let x_off_err = 310.0 + k as f32 * 460.0;
            let _ = write!(
                svg,
                r##"<text x="{:.0}" y="28" fill="#e6edf3" font-size="14" font-weight="600" text-anchor="middle">{label}: disp (0-25mm) | err (0-10mm)</text>"##,
                230.0 + k as f32 * 460.0
            );
            for &(x, y, _z, gpu_mm, err_mm) in &svg_pts[k] {
                let sy = 420.0 - y * 200.0;
                let _ = write!(svg, r##"<circle cx="{:.1}" cy="{sy:.1}" r="1.4" fill="{}"/>"##, x_off_disp + x * 200.0, heat(gpu_mm, 25.0));
                let _ = write!(svg, r##"<circle cx="{:.1}" cy="{sy:.1}" r="1.4" fill="{}"/>"##, x_off_err + x * 200.0, heat(err_mm, 10.0));
            }
        }
        svg.push_str("</svg>");
        fs::write(path, &svg).expect("write svg dump");
        eprintln!("wrote SVG heatmap: {path}");
    }

    let fmt_opt_ms = |v: &mut Vec<f32>, q: f32| -> String {
        if v.is_empty() {
            "null".to_string()
        } else {
            let x = pct(v, q);
            if x.is_finite() { format!("{x:.3}") } else { "null".to_string() }
        }
    };
    let fmt_f32 = |x: f32, dp: usize| -> String {
        if x.is_finite() { format!("{x:.dp$}") } else { "null".to_string() }
    };
    let j_ts_p50 = fmt_opt_ms(&mut j_ts, 0.5);
    let j_ts_p99 = fmt_opt_ms(&mut j_ts, 0.99);
    let f_ts_p50 = fmt_opt_ms(&mut f_ts, 0.5);
    let f_ts_p99 = fmt_opt_ms(&mut f_ts, 0.99);
    let r_ts_p50 = fmt_opt_ms(&mut r_ts, 0.5);
    let r_ts_p99 = fmt_opt_ms(&mut r_ts, 0.99);
    let r_lod_ts_p50 = fmt_opt_ms(&mut r_lod_ts, 0.5);
    let r_lod_ts_p99 = fmt_opt_ms(&mut r_lod_ts, 0.99);
    let j_disp_p50 = fmt_f32(pct(&mut j_disp, 0.5), 3);
    let j_disp_p99 = fmt_f32(pct(&mut j_disp, 0.99), 3);
    let f_disp_p50 = fmt_f32(pct(&mut f_disp, 0.5), 3);
    let f_disp_p99 = fmt_f32(pct(&mut f_disp, 0.99), 3);
    let r_disp_p50 = fmt_f32(pct(&mut r_disp, 0.5), 3);
    let r_disp_p99 = fmt_f32(pct(&mut r_disp, 0.99), 3);
    let r_sub_p50 = fmt_f32(pct(&mut r_submit, 0.5), 3);
    let r_sub_p99 = fmt_f32(pct(&mut r_submit, 0.99), 3);
    let r_lod_disp_p50 = fmt_f32(pct(&mut r_lod_disp, 0.5), 3);
    let r_lod_disp_p99 = fmt_f32(pct(&mut r_lod_disp, 0.99), 3);
    let r_lod_sub_p50 = fmt_f32(pct(&mut r_lod_submit, 0.5), 3);
    let r_lod_sub_p99 = fmt_f32(pct(&mut r_lod_submit, 0.99), 3);
    let j_rt_p50 = fmt_f32(pct(&mut j_rt, 0.5), 3);
    let j_rt_p99 = fmt_f32(pct(&mut j_rt, 0.99), 3);
    let f_rt_p50 = fmt_f32(pct(&mut f_rt, 0.5), 3);
    let f_rt_p99 = fmt_f32(pct(&mut f_rt, 0.99), 3);
    let j_cpu_p50 = fmt_f32(pct(&mut j_cpu, 0.5), 2);
    let j_cpu_p99 = fmt_f32(pct(&mut j_cpu, 0.99), 2);
    let f_cpu_est = fmt_f32(pct(&mut cpu_flesh_1p_ms, 0.5) * N_PEOPLE as f32, 1);
    let esc_json = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out
    };
    let hardware_note = if adapter.contains("RTX") {
        format!("{adapter} (live RTX measurement)")
    } else {
        format!("{adapter}; RTX 3070 unmeasured until x17 #958")
    };
    let esc_adapter = esc_json(&adapter);
    let esc_hw = esc_json(&hardware_note);

    if emit_json {
        println!(
            "{{\n\
  \"adapter\": \"{esc_adapter}\",\n\
  \"hardware_note\": \"{esc_hw}\",\n\
  \"n_people\": {N_PEOPLE},\n\
  \"n_templates\": {N_TEMPLATES},\n\
  \"n_verts_per_person\": {n_verts},\n\
  \"total_verts\": {},\n\
  \"n_bones\": {n_bones},\n\
  \"n_strands\": {n_strands},\n\
  \"template_build_s\": {build_s:.2},\n\
  \"jiggle_only\": {{\n\
    \"timestamp_p50_ms\": {j_ts_p50},\n\
    \"timestamp_p99_ms\": {j_ts_p99},\n\
    \"dispatch_p50_ms\": {j_disp_p50},\n\
    \"dispatch_p99_ms\": {j_disp_p99},\n\
    \"roundtrip_p50_ms\": {j_rt_p50},\n\
    \"roundtrip_p99_ms\": {j_rt_p99},\n\
    \"cpu_1core_modal_p50_ms\": {j_cpu_p50},\n\
    \"cpu_1core_modal_p99_ms\": {j_cpu_p99},\n\
    \"reconstruct_bytes_per_vert\": 40\n\
  }},\n\
  \"fused_flesh\": {{\n\
    \"timestamp_p50_ms\": {f_ts_p50},\n\
    \"timestamp_p99_ms\": {f_ts_p99},\n\
    \"dispatch_p50_ms\": {f_disp_p50},\n\
    \"dispatch_p99_ms\": {f_disp_p99},\n\
    \"roundtrip_p50_ms\": {f_rt_p50},\n\
    \"roundtrip_p99_ms\": {f_rt_p99},\n\
    \"cpu_1core_flesh_est_p50_ms\": {f_cpu_est},\n\
    \"reconstruct_bytes_per_vert\": 56\n\
  }},\n\
  \"resident_mats_only\": {{\n\
    \"dual_bone_bytes\": {},\n\
    \"timestamp_p50_ms\": {r_ts_p50},\n\
    \"timestamp_p99_ms\": {r_ts_p99},\n\
    \"dispatch_p50_ms\": {r_disp_p50},\n\
    \"dispatch_p99_ms\": {r_disp_p99},\n\
    \"upload_submit_p50_ms\": {r_sub_p50},\n\
    \"upload_submit_p99_ms\": {r_sub_p99},\n\
    \"upload_bytes_per_frame\": {r_upload_bytes},\n\
    \"upload_bytes_per_frame_gpu_muscles\": {r_upload_bytes_gpu_muscles},\n\
    \"vrest_template_bytes\": {r_vrest_bytes}\n\
  }},\n\
  \"resident_m4_lod_crowd\": {{\n\
    \"hero_count\": 20,\n\
    \"mid_count\": 30,\n\
    \"far_sleep_count\": 50,\n\
    \"timestamp_p50_ms\": {r_lod_ts_p50},\n\
    \"timestamp_p99_ms\": {r_lod_ts_p99},\n\
    \"dispatch_p50_ms\": {r_lod_disp_p50},\n\
    \"dispatch_p99_ms\": {r_lod_disp_p99},\n\
    \"upload_submit_p50_ms\": {r_lod_sub_p50},\n\
    \"upload_submit_p99_ms\": {r_lod_sub_p99},\n\
    \"upload_bytes_per_frame\": {r_upload_bytes},\n\
    \"upload_bytes_per_frame_gpu_muscles\": {r_upload_bytes_gpu_muscles}\n\
  }},\n\
  \"parity_vs_cpu_flesh_f29\": {{\n\
    \"heavy_woman\": {{ \"rms_mm\": {:.3}, \"p99_mm\": {:.3}, \"max_mm\": {:.3}, \"rigid_max_mm\": {:.6} }},\n\
    \"lean_man\": {{ \"rms_mm\": {:.3}, \"p99_mm\": {:.3}, \"max_mm\": {:.3}, \"rigid_max_mm\": {:.6} }}\n\
  }},\n\
  \"resident_dual16_parity_f29\": {{\n\
    \"heavy_woman\": {{ \"rms_mm\": {:.3}, \"p99_mm\": {:.3}, \"max_mm\": {:.3}, \"rigid_max_mm\": {:.6} }},\n\
    \"lean_man\": {{ \"rms_mm\": {:.3}, \"p99_mm\": {:.3}, \"max_mm\": {:.3}, \"rigid_max_mm\": {:.6} }}\n\
  }}\n\
}}",
            N_PEOPLE * n_verts,
            size_of::<DualBone16>(),
            rep_stats[0].0,
            rep_stats[0].1,
            rep_stats[0].2,
            rep_stats[0].3,
            rep_stats[1].0,
            rep_stats[1].1,
            rep_stats[1].2,
            rep_stats[1].3,
            res_rep_stats[0].0,
            res_rep_stats[0].1,
            res_rep_stats[0].2,
            res_rep_stats[0].3,
            res_rep_stats[1].0,
            res_rep_stats[1].1,
            res_rep_stats[1].2,
            res_rep_stats[1].3,
        );
    } else {
        println!(
            "flesh_100p_bench | {adapter} | {hardware_note}\n\
             crowd: {N_PEOPLE} ppl ({} verts) | bones={n_bones} strands={n_strands}\n\
             jiggle-only (40 B/v): TS p50={j_ts_p50} ms  p99={j_ts_p99} ms | disp p50={j_disp_p50} ms | rt p50={j_rt_p50} ms\n\
             fused Flesh (56 B/v): TS p50={f_ts_p50} ms  p99={f_ts_p99} ms | disp p50={f_disp_p50} ms | rt p50={f_rt_p50} ms\n\
             resident 240Hz (16B): TS p50={r_ts_p50} ms  p99={r_ts_p99} ms | disp p50={r_disp_p50} ms | submit p50={r_sub_p50} ms | up={r_upload_bytes} B (gpu_m={r_upload_bytes_gpu_muscles} B) | vrest={:.2} MB\n\
             resident M4-LOD 100p: TS p50={r_lod_ts_p50} ms  p99={r_lod_ts_p99} ms | disp p50={r_lod_disp_p50} ms | submit p50={r_lod_sub_p50} ms | 20H/30M/50S | up={r_upload_bytes} B\n\
             parity heavy_woman:   rms={:.3} mm p99={:.3} mm max={:.3} mm rigid_max={:.6} mm\n\
             parity lean_man:      rms={:.3} mm p99={:.3} mm max={:.3} mm rigid_max={:.6} mm\n\
             res16  heavy_woman:   rms={:.3} mm p99={:.3} mm max={:.3} mm rigid_max={:.6} mm\n\
             res16  lean_man:      rms={:.3} mm p99={:.3} mm max={:.3} mm rigid_max={:.6} mm",
            N_PEOPLE * n_verts,
            r_vrest_bytes as f64 / (1024.0 * 1024.0),
            rep_stats[0].0,
            rep_stats[0].1,
            rep_stats[0].2,
            rep_stats[0].3,
            rep_stats[1].0,
            rep_stats[1].1,
            rep_stats[1].2,
            rep_stats[1].3,
            res_rep_stats[0].0,
            res_rep_stats[0].1,
            res_rep_stats[0].2,
            res_rep_stats[0].3,
            res_rep_stats[1].0,
            res_rep_stats[1].1,
            res_rep_stats[1].2,
            res_rep_stats[1].3,
        );
    }
}
