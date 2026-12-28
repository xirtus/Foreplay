// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Benchmark comparing full `240 Hz` + `Hang` vs Moonshot M4 crowd flesh LOD across 100 people.
//!
//! Crowd composition (100 real `ModalJiggle` people, 60 frames at `dt = 1/60 s`):
//! - 10 near running (`3..12 m`, `3.0 m/s`) -> `Hero240Hz` (exact `240 Hz` + `Hang`)
//! - 30 mid walking (`16..24 m`, `1.4 m/s`) -> `Mid60HzNoHang` (`60 Hz`, no per-frame `Hang`)
//! - 60 far/slow (`40` at `28..38 m` slow idle + `20` at `42..55 m` slow idle) -> `SleepSkip`
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example moonshot_m4_sleep_bench [-- --json]

use foreplay_people::flesh_lod::{
    FleshLodConfig, FleshLodInput, FleshLodState, LodTier, ModalLodCache, plan_crowd,
    step_modal_lod,
};
use foreplay_people::{Jiggle, JiggleDrive, Life, ModalJiggle, Motion, Person, PersonRecipe};
use foreplay_skin::BodyMotion;
use std::time::Instant;

fn pct(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let idx = ((v.len() - 1) as f32 * q).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    const N_PEOPLE: usize = 100;
    const N_TEMPLATES: usize = 10;
    const N_FRAMES: usize = 60;
    let dt = 1.0 / 60.0;

    let templates: Vec<Person> = (0..N_TEMPLATES)
        .map(|k| {
            let woman = k % 2 == 0;
            let kg = 56.0 + ((k * 17) % 58) as f32;
            let h = if woman {
                1.58 + ((k * 5) % 20) as f32 * 0.01
            } else {
                1.68 + ((k * 7) % 24) as f32 * 0.01
            };
            let mut r = if woman {
                PersonRecipe::woman(k as u64 + 1, h, kg)
            } else {
                PersonRecipe::man(k as u64 + 1, h, kg)
            };
            r.variety = 0.25;
            if k % 5 == 0 {
                r.set_life(Life { age_years: 68.0, fitness: 0.4, ..Life::default() });
            }
            Person::new(&r).expect("template person")
        })
        .collect();

    let template_modals: Vec<ModalJiggle> = templates
        .iter()
        .map(|p| {
            let j = Jiggle::new(p).expect("template jiggle");
            ModalJiggle::from_jiggle(p, &j)
        })
        .collect();

    let people: Vec<&Person> = (0..N_PEOPLE).map(|k| &templates[k % N_TEMPLATES]).collect();
    let mut ref_modals: Vec<ModalJiggle> =
        (0..N_PEOPLE).map(|k| template_modals[k % N_TEMPLATES].clone()).collect();
    let mut lod_modals: Vec<ModalJiggle> = ref_modals.clone();
    let mut lod_caches: Vec<ModalLodCache> = vec![ModalLodCache::default(); N_PEOPLE];

    let cfg = FleshLodConfig::default();
    let inputs: Vec<FleshLodInput> = (0..N_PEOPLE)
        .map(|k| {
            if k < 10 {
                FleshLodInput { distance_m: 4.0 + k as f32 * 0.8, speed_mps: 3.0 }
            } else if k < 40 {
                FleshLodInput { distance_m: 16.0 + (k - 10) as f32 * 0.27, speed_mps: 1.4 }
            } else if k < 80 {
                FleshLodInput { distance_m: 28.0 + (k - 40) as f32 * 0.25, speed_mps: 0.02 }
            } else {
                FleshLodInput { distance_m: 42.0 + (k - 80) as f32 * 0.65, speed_mps: 0.02 }
            }
        })
        .collect();
    let mut lod_states: Vec<FleshLodState> = inputs
        .iter()
        .map(|inp| {
            let tier = if inp.distance_m < cfg.hero_dist_m && inp.speed_mps >= cfg.slow_speed_mps {
                LodTier::Hero240Hz
            } else if inp.distance_m <= cfg.mid_dist_m || inp.speed_mps >= cfg.slow_speed_mps {
                LodTier::Mid60HzNoHang
            } else {
                LodTier::SleepSkip
            };
            FleshLodState::new(tier)
        })
        .collect();

    // Precompute 60 frames of poses/mats/skins so timing measures only the flesh solver.
    let mut frames_mats = Vec::with_capacity(N_FRAMES);
    let mut frames_skins = Vec::with_capacity(N_FRAMES);
    for f in 0..N_FRAMES {
        let t = f as f32 * dt;
        let mut fm = Vec::with_capacity(N_PEOPLE);
        let mut fs = Vec::with_capacity(N_PEOPLE);
        for k in 0..N_PEOPLE {
            let phase = t + k as f32 * 0.07;
            let mut pose = if k < 10 {
                let mut p = Motion::Run.pose(&people[k].anatomy, phase);
                p.root_translation[2] += t * 3.0;
                p
            } else if k < 40 {
                let mut p = Motion::Walk.pose(&people[k].anatomy, phase);
                p.root_translation[2] += t * 1.4;
                p
            } else {
                Motion::Idle.pose(&people[k].anatomy, phase)
            };
            if k >= 40 {
                pose.root_translation[2] += t * 0.02;
            }
            let mats = people[k].bone_matrices(&pose).expect("bone mats");
            let skin = people[k].skin(&mats);
            fm.push(mats);
            fs.push(skin);
        }
        frames_mats.push(fm);
        frames_skins.push(fs);
    }

    let drive = JiggleDrive {
        tension: None,
        motion: BodyMotion { breath: 0.65, ..BodyMotion::default() },
    };

    // Baseline: full 240 Hz + Hang for all 100 people across 60 frames.
    let mut ref_outs = Vec::with_capacity(N_PEOPLE);
    let mut baseline_subticks: usize = 0;
    let t_base = Instant::now();
    for f in 0..N_FRAMES {
        for k in 0..N_PEOPLE {
            let out = ref_modals[k].step(&frames_mats[f][k], &frames_skins[f][k], &drive, dt);
            if f > 0 {
                baseline_subticks += 4;
            }
            if f + 1 == N_FRAMES {
                ref_outs.push(out.to_vec());
            }
        }
    }
    let baseline_ms = t_base.elapsed().as_secs_f32() * 1000.0;

    // Moonshot M4 LOD across the same 100 people and 60 frames.
    let mut lod_outs = Vec::with_capacity(N_PEOPLE);
    let mut lod_disps = Vec::with_capacity(N_PEOPLE);
    let mut lod_subticks: usize = 0;
    let t_lod = Instant::now();
    for f in 0..N_FRAMES {
        let plans = plan_crowd(f as u64, &inputs, &mut lod_states, &cfg);
        for k in 0..N_PEOPLE {
            let (out, ticks) = step_modal_lod(
                &mut lod_modals[k],
                &mut lod_caches[k],
                &frames_mats[f][k],
                &frames_skins[f][k],
                &drive,
                dt,
                plans[k],
            );
            lod_subticks += ticks;
            if f + 1 == N_FRAMES {
                lod_outs.push(out.to_vec());
                lod_disps.push(lod_caches[k].last_disp.clone());
            }
        }
    }
    let lod_ms = t_lod.elapsed().as_secs_f32() * 1000.0;

    // Measure final-frame accuracy per LOD band.
    let last_skins = &frames_skins[N_FRAMES - 1];
    let mut near_max_err_mm = 0.0_f32;
    let mut mid_errs = Vec::new();
    let mut far_errs = Vec::new();
    for k in 0..N_PEOPLE {
        let r = &ref_outs[k];
        let l = &lod_outs[k];
        let s = &last_skins[k];
        if k < 10 {
            for (&rv, &lv) in r.iter().zip(l.iter()) {
                near_max_err_mm = near_max_err_mm.max(dist3(rv, lv) * 1000.0);
            }
        } else if k < 40 {
            for (&rv, &lv) in r.iter().zip(l.iter()) {
                mid_errs.push(dist3(rv, lv) * 1000.0);
            }
        } else {
            // Compare cached flesh displacement relative to current posed skin (zero false root drift).
            let ld = &lod_disps[k];
            for ((&rv, &sv), &dv) in r.iter().zip(s.iter()).zip(ld.iter()) {
                let ref_disp = [rv[0] - sv[0], rv[1] - sv[1], rv[2] - sv[2]];
                far_errs.push(dist3(ref_disp, dv.to_array()) * 1000.0);
            }
        }
    }
    let mid_p99_err_mm = pct(&mut mid_errs, 0.99);
    let far_p99_err_mm = pct(&mut far_errs, 0.99);
    let speedup_x = baseline_ms / lod_ms.max(1e-6);

    let verdict = if speedup_x >= 2.0 && near_max_err_mm < 1e-4 && far_p99_err_mm < 0.5 {
        "GO"
    } else if near_max_err_mm < 1e-4 && speedup_x > 1.2 {
        "PARTIAL"
    } else {
        "NO_GO"
    };

    if emit_json {
        println!(
            "{{\"people\": {N_PEOPLE}, \"frames\": {N_FRAMES}, \"baseline_ms\": {baseline_ms:.2}, \"lod_ms\": {lod_ms:.2}, \"baseline_subticks\": {baseline_subticks}, \"lod_subticks\": {lod_subticks}, \"near_max_err_mm\": {near_max_err_mm:.4}, \"mid_p99_err_mm\": {mid_p99_err_mm:.3}, \"far_p99_err_mm\": {far_p99_err_mm:.3}, \"speedup_x\": {speedup_x:.2}, \"verdict\": \"{verdict}\"}}"
        );
    } else {
        println!("Moonshot M4 Sleep/LOD bench ({N_PEOPLE} ModalJiggle people x {N_FRAMES} frames):");
        println!("  baseline (240 Hz + Hang): {baseline_ms:8.2} ms  (subticks={baseline_subticks})");
        println!("  M4 LOD:                   {lod_ms:8.2} ms  (subticks={lod_subticks})");
        println!("  speedup:                  {speedup_x:8.2}x");
        println!("  near_max_err_mm:          {near_max_err_mm:8.4} mm (must be 0.0000)");
        println!("  mid_p99_err_mm:           {mid_p99_err_mm:8.3} mm");
        println!("  far_p99_err_mm:           {far_p99_err_mm:8.3} mm (target < 0.5)");
        println!("  verdict:                  {verdict}");
    }
}
