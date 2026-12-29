// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot M6 benchmark: Full zero-CPU GPU [`foreplay_people::MovingMusclesBatchGpu`]
//! (`100` people × `192` strands = `19,200` strands).
//!
//! Benchmarks the complete end-to-end GPU pipeline (`InnerRig::moves` + kneecap slerp +
//! `Strand::taut` + `MuscleRig::hold` 13-joint equilibrium + Hill `pace` + asymmetric
//! `RISE`/`FALL` activation + `Strand::shape` + `PersonTensionMap` 24-mode projection)
//! directly against CPU `MovingMuscles::step` over 30 running frames and 60 timed GPU frames.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example moonshot_m6_muscles_bench -- --json

#![forbid(unsafe_code)]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("moonshot_m6_muscles_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    use bevy_math::{Affine3A, Vec3};
    use foreplay_anatomy::pose::Affine;
    use foreplay_people::muscles_gpu::MuscleGpuFrame;
    use foreplay_people::{
        Flesh, FleshDrive, Flex, Load, ModalJiggle, Motion, MovingMusclesBatchGpu, MuscleState,
        Person, PersonRecipe,
    };
    use std::fmt::Write as _;
    use std::time::Instant;

    const N_PEOPLE: usize = 100;
    const PARITY_FRAMES: usize = 30;
    const WARMUP_FRAMES: usize = 10;
    const BENCH_FRAMES: usize = 60;

    fn pct(sorted: &[f32], q: f32) -> f32 {
        if sorted.is_empty() {
            return f32::NAN;
        }
        let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn fmt_opt_f32(v: f32, dp: usize) -> String {
        if v.is_finite() {
            format!("{v:.dp$}")
        } else {
            "null".to_string()
        }
    }

    fn esc_json(s: &str) -> String {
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
    }

    let emit_json = std::env::args().any(|a| a == "--json");
    let dt = 1.0_f32 / 60.0;

    let heavy_woman = Person::new(&PersonRecipe::woman(0, 1.65, 98.0)).expect("heavy_woman");
    let lean_man = Person::new(&PersonRecipe::man(1, 1.80, 72.0)).expect("lean_man");
    let mut cpu_flesh_w = Flesh::new(&heavy_woman).expect("flesh heavy_woman");
    let mut cpu_flesh_m = Flesh::new(&lean_man).expect("flesh lean_man");
    let modal_w = ModalJiggle::from_jiggle(&heavy_woman, &cpu_flesh_w.jiggle);
    let modal_m = ModalJiggle::from_jiggle(&lean_man, &cpu_flesh_m.jiggle);

    let n_strands = cpu_flesh_w.muscles.rig.strands.len();
    let n_bones = heavy_woman.anatomy.bones().len();
    assert_eq!(n_strands, cpu_flesh_m.muscles.rig.strands.len(), "strand count mismatch");

    let templates = [&heavy_woman, &lean_man];
    let template_ids: Vec<u32> = (0..N_PEOPLE).map(|p| (p % 2) as u32).collect();
    let fleshes: Vec<&Flesh> = (0..N_PEOPLE)
        .map(|p| if p % 2 == 0 { &cpu_flesh_w } else { &cpu_flesh_m })
        .collect();
    let modals: Vec<&ModalJiggle> = (0..N_PEOPLE)
        .map(|p| if p % 2 == 0 { &modal_w } else { &modal_m })
        .collect();

    let (device, queue, mut gpu) = MovingMusclesBatchGpu::new_headless(
        &templates,
        &template_ids,
        &fleshes,
        Some(&modals),
    )
    .expect("MovingMusclesBatchGpu::new_headless");

    let adapter_name = gpu.adapter_name().to_string();
    let hardware_note = if adapter_name.contains("RTX") {
        format!("{adapter_name} (live RTX measurement)")
    } else {
        format!("{adapter_name}; RTX 3070 unmeasured until x17 #958")
    };
    let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let upload_bytes_per_frame = gpu.upload_bytes_per_frame();

    // Precompute 30 running frames of posed bone matrices & placements for both subjects.
    let mut seq_mats: [Vec<Vec<Affine>>; 2] = [Vec::new(), Vec::new()];
    let mut seq_place: [Vec<Affine3A>; 2] = [Vec::new(), Vec::new()];
    for (si, person) in [&heavy_woman, &lean_man].into_iter().enumerate() {
        for frame in 0..PARITY_FRAMES {
            let t = frame as f32 * dt;
            let pose = Motion::Run.pose(&person.anatomy, t);
            let mats = person.bone_matrices(&pose).expect("bone_matrices");
            let place = Affine3A::from_translation(Vec3::new(0.0, 0.0, 3.0 * t));
            seq_mats[si].push(mats);
            seq_place[si].push(place);
        }
    }

    let drive = FleshDrive {
        load: Some(Load::default()),
        flex: Flex::default(),
        ..FleshDrive::default()
    };

    // --- 1. Full end-to-end parity & CPU reference timing over 30 consecutive running frames. ---
    let mut gpu_states = vec![MuscleState::default(); N_PEOPLE * n_strands];
    let mut stretch_max_err = 0.0_f32;
    let mut effort_max_err = 0.0_f32;
    let mut thick_max_err = 0.0_f32;
    let mut cpu_total_ms = 0.0_f64;
    let mut worst_stretch = (0usize, 0usize, 0usize, MuscleState::default(), MuscleState::default());

    for frame in 0..PARITY_FRAMES {
        let frames: Vec<MuscleGpuFrame<'_>> = (0..N_PEOPLE)
            .map(|p| {
                let si = p % 2;
                MuscleGpuFrame {
                    mats: &seq_mats[si][frame],
                    place: seq_place[si][frame],
                    drive: &drive,
                    reset: frame == 0,
                }
            })
            .collect();

        let t_cpu = Instant::now();
        let cpu_w = cpu_flesh_w.muscles.step(
            &heavy_woman,
            &seq_mats[0][frame],
            &seq_place[0][frame],
            &drive.flex,
            drive.load.as_ref(),
            dt,
        );
        let cpu_m = cpu_flesh_m.muscles.step(
            &lean_man,
            &seq_mats[1][frame],
            &seq_place[1][frame],
            &drive.flex,
            drive.load.as_ref(),
            dt,
        );
        cpu_total_ms += t_cpu.elapsed().as_secs_f64() * 1000.0;

        gpu.step_mats(&device, &queue, &frames, dt);
        gpu.read_states(&device, &queue, &mut gpu_states).expect("read_states");

        for (si, cpu_st) in [cpu_w, cpu_m].into_iter().enumerate() {
            let base = si * n_strands;
            for s in 0..n_strands {
                let g = gpu_states[base + s];
                let c = cpu_st[s];
                let s_err = (g.stretch - c.stretch).abs();
                if s_err > stretch_max_err {
                    stretch_max_err = s_err;
                    worst_stretch = (si, frame, s, g, c);
                }
                effort_max_err = effort_max_err.max((g.effort - c.effort).abs());
                thick_max_err = thick_max_err.max((g.thickness - c.thickness).abs());
            }
        }
    }

    let (w_si, w_frame, w_strand, w_gpu, w_cpu) = worst_stretch;
    let worst_strand_name = if w_si == 0 {
        &cpu_flesh_w.muscles.rig.strands[w_strand].name
    } else {
        &cpu_flesh_m.muscles.rig.strands[w_strand].name
    };

    // Average CPU cost for 100 people (scaled from 2 subjects across PARITY_FRAMES).
    let cpu_ms = ((cpu_total_ms / (PARITY_FRAMES as f64 * 2.0)) * N_PEOPLE as f64) as f32;

    // --- 2. GPU benchmark: 10 warmup + 60 timed frames across 100 people. ---
    let mut ts_ms: Vec<f32> = Vec::with_capacity(BENCH_FRAMES);
    let mut wall_ms: Vec<f32> = Vec::with_capacity(BENCH_FRAMES);

    for step in 0..(WARMUP_FRAMES + BENCH_FRAMES) {
        let frames: Vec<MuscleGpuFrame<'_>> = (0..N_PEOPLE)
            .map(|p| {
                let si = p % 2;
                let fi = (step + p) % PARITY_FRAMES;
                MuscleGpuFrame {
                    mats: &seq_mats[si][fi],
                    place: seq_place[si][fi],
                    drive: &drive,
                    reset: step == 0 || fi == 0,
                }
            })
            .collect();

        let t0 = Instant::now();
        gpu.step_mats(&device, &queue, &frames, dt);
        gpu.wait_idle(&device);
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let gpu_ms = gpu.read_last_gpu_ms(&device, &queue).unwrap_or(f32::NAN);

        if step >= WARMUP_FRAMES {
            wall_ms.push(elapsed_ms);
            if gpu_ms.is_finite() {
                ts_ms.push(gpu_ms);
            }
        }
    }

    ts_ms.sort_by(f32::total_cmp);
    wall_ms.sort_by(f32::total_cmp);
    let gpu_ts_p50_ms = pct(&ts_ms, 0.5);
    let gpu_ts_p99_ms = pct(&ts_ms, 0.99);
    let wall_p50_ms = pct(&wall_ms, 0.5);
    let wall_p99_ms = pct(&wall_ms, 0.99);
    let denom_ms = if gpu_ts_p50_ms.is_finite() && gpu_ts_p50_ms > 0.0 {
        gpu_ts_p50_ms
    } else {
        wall_p50_ms
    };
    let speedup_x = if denom_ms.is_finite() && denom_ms > 0.0 {
        cpu_ms / denom_ms
    } else {
        f32::NAN
    };
    let parity_ok = stretch_max_err < 0.01 && effort_max_err < 0.02 && thick_max_err < 0.01;
    let verdict = if parity_ok && gpu_ts_p50_ms.is_finite() && gpu_ts_p50_ms <= 1.0 {
        "GO"
    } else {
        "NO-GO"
    };

    if emit_json {
        println!(
            "{{\n\
  \"moonshot\": \"M6_MovingMusclesGpu\",\n\
  \"adapter\": \"{}\",\n\
  \"hardware_note\": \"{}\",\n\
  \"n_people\": {N_PEOPLE},\n\
  \"n_strands\": {n_strands},\n\
  \"total_strands\": {},\n\
  \"n_bones\": {n_bones},\n\
  \"parity_frames\": {PARITY_FRAMES},\n\
  \"warmup_frames\": {WARMUP_FRAMES},\n\
  \"bench_frames\": {BENCH_FRAMES},\n\
  \"read_at_equilibrium_included\": true,\n\
  \"timestamp_query_supported\": {has_ts},\n\
  \"upload_bytes_per_frame\": {upload_bytes_per_frame},\n\
  \"stretch_max_err\": {},\n\
  \"effort_max_err\": {},\n\
  \"thick_max_err\": {},\n\
  \"worst_strand\": {{\n\
    \"name\": \"{}\",\n\
    \"subject\": {w_si},\n\
    \"frame\": {w_frame},\n\
    \"gpu_stretch\": {},\n\
    \"cpu_stretch\": {},\n\
    \"gpu_effort\": {},\n\
    \"cpu_effort\": {}\n\
  }},\n\
  \"gpu_ts_p50_ms\": {},\n\
  \"gpu_ts_p99_ms\": {},\n\
  \"wall_p50_ms\": {},\n\
  \"wall_p99_ms\": {},\n\
  \"cpu_ms\": {},\n\
  \"speedup_x\": {},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            esc_json(&adapter_name),
            esc_json(&hardware_note),
            N_PEOPLE * n_strands,
            fmt_opt_f32(stretch_max_err, 6),
            fmt_opt_f32(effort_max_err, 6),
            fmt_opt_f32(thick_max_err, 6),
            esc_json(worst_strand_name),
            fmt_opt_f32(w_gpu.stretch, 6),
            fmt_opt_f32(w_cpu.stretch, 6),
            fmt_opt_f32(w_gpu.effort, 6),
            fmt_opt_f32(w_cpu.effort, 6),
            fmt_opt_f32(gpu_ts_p50_ms, 4),
            fmt_opt_f32(gpu_ts_p99_ms, 4),
            fmt_opt_f32(wall_p50_ms, 4),
            fmt_opt_f32(wall_p99_ms, 4),
            fmt_opt_f32(cpu_ms, 3),
            fmt_opt_f32(speedup_x, 2),
        );
    } else {
        println!(
            "moonshot_m6_muscles_bench | {adapter_name} | {hardware_note}\n\
             crowd: {N_PEOPLE} ppl x {n_strands} strands = {} strands\n\
             mode: full zero-CPU MovingMusclesBatchGpu (read_at + taut + hold + pace + RISE/FALL + PersonTensionMap)\n\
             parity ({PARITY_FRAMES} frames): stretch_max_err={stretch_max_err:.6}  effort_max_err={effort_max_err:.6}  thick_max_err={thick_max_err:.6}\n\
             worst_strand: ({worst_strand_name}, subject={w_si}, frame={w_frame}, gpu_stretch={:.6}, cpu_stretch={:.6}, gpu_effort={:.6}, cpu_effort={:.6})\n\
             timing ({BENCH_FRAMES} frames): gpu_ts_p50_ms={}  gpu_ts_p99_ms={}  wall_p50_ms={}  wall_p99_ms={}  cpu_ms={cpu_ms:.3}  speedup_x={}\n\
             upload_bytes_per_frame: {upload_bytes_per_frame} B\n\
             verdict: {verdict}",
            N_PEOPLE * n_strands,
            w_gpu.stretch,
            w_cpu.stretch,
            w_gpu.effort,
            w_cpu.effort,
            fmt_opt_f32(gpu_ts_p50_ms, 4),
            fmt_opt_f32(gpu_ts_p99_ms, 4),
            fmt_opt_f32(wall_p50_ms, 4),
            fmt_opt_f32(wall_p99_ms, 4),
            fmt_opt_f32(speedup_x, 2),
        );
    }
}
