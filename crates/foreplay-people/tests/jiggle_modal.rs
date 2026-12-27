// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Falsification & parity tests for reduced-order [`ModalJiggle`] vs full-vertex [`Jiggle`].

use foreplay_people::{
    Jiggle, JiggleDrive, Life, ModalJiggle, Motion, MotionLibrary, Mover, Person, PersonRecipe, Style,
};
use foreplay_skin::BodyMotion;
use std::time::Instant;

fn person(woman: bool, kg: f32) -> Person {
    let r = if woman {
        PersonRecipe::woman(0, 1.66, kg)
    } else {
        PersonRecipe::man(0, 1.78, kg)
    };
    Person::new(&PersonRecipe { variety: 0.0, ..r }).unwrap()
}

fn len(v: &[f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn belly(p: &Person) -> usize {
    let rest = &p.body.rest_positions;
    let y = 0.61 * p.rest_height();
    (0..rest.len())
        .filter(|&i| rest[i][0].abs() < 0.02 && (rest[i][1] - y).abs() < 0.03)
        .max_by(|&a, &b| rest[a][2].total_cmp(&rest[b][2]))
        .unwrap()
}

fn film_modal(p: &Person, j: &mut ModalJiggle, motion: Motion, secs: f32, fps: f32, speed: f32) -> (Vec<[f32; 3]>, f32) {
    let (b, mut most) = (belly(p), 0.0f32);
    j.reset();
    for f in 0..=(secs * fps).round() as usize {
        let t = f as f32 / fps;
        let mut pose = motion.pose(&p.anatomy, t);
        pose.root_translation[2] += speed * t;
        let mats = p.bone_matrices(&pose).unwrap();
        j.step(&mats, &p.skin(&mats), &JiggleDrive::default(), 1.0 / fps);
        most = most.max(len(&j.offsets()[b]));
    }
    (j.offsets(), most)
}

#[test]
fn modal_passes_core_jiggle_physics_invariants() {
    // 1. Standing still < 0.2 mm
    let p_heavy = person(true, 100.0);
    let j_heavy = Jiggle::new(&p_heavy).unwrap();
    let mut m_heavy = ModalJiggle::from_jiggle(&p_heavy, &j_heavy);
    let mats = p_heavy.bone_matrices(&Motion::Idle.pose(&p_heavy.anatomy, 0.0)).unwrap();
    let skin = p_heavy.skin(&mats);
    for _ in 0..60 {
        m_heavy.step(&mats, &skin, &JiggleDrive::default(), 1.0 / 60.0);
    }
    let far = m_heavy.offsets().iter().map(len).fold(0.0, f32::max);
    assert!(far < 2e-4, "standing residual {far}");

    // 2. Heavy > lean amplitude and slower Hz
    for woman in [true, false] {
        let got: Vec<(f32, f32)> = [55.0, 85.0, 136.0]
            .iter()
            .map(|&kg| {
                let p = person(woman, kg);
                let j = Jiggle::new(&p).unwrap();
                let mut m = ModalJiggle::from_jiggle(&p, &j);
                (film_modal(&p, &mut m, Motion::Run, 2.0, 60.0, 0.0).1, m.frequency(belly(&p)))
            })
            .collect();
        eprintln!("[modal] woman={woman} belly amp/Hz: {got:?}");
        assert!(got[0].0 < got[1].0 && got[1].0 < got[2].0, "{got:?}");
        assert!(got[0].1 > got[1].1 && got[1].1 > got[2].1, "{got:?}");
        assert!((0.01..0.09).contains(&got[2].0) && (1.5..6.5).contains(&got[2].1), "{got:?}");
    }

    // 3. Frame rate & steady travel invariance
    let p120 = person(false, 120.0);
    let j120 = Jiggle::new(&p120).unwrap();
    let mut m120 = ModalJiggle::from_jiggle(&p120, &j120);
    let (base, _) = film_modal(&p120, &mut m120, Motion::Run, 1.5, 120.0, 0.0);
    for (fps, speed) in [(30.0, 0.0), (60.0, 0.0), (120.0, 8.0)] {
        let (o, _) = film_modal(&p120, &mut m120, Motion::Run, 1.5, fps, speed);
        let mut off: Vec<f32> =
            o.iter().zip(&base).map(|(a, b)| len(&std::array::from_fn(|k| a[k] - b[k]))).collect();
        off.sort_by(f32::total_cmp);
        let (typical, most) = (off[off.len() / 2], off[off.len() * 99 / 100]);
        eprintln!("[modal] {fps} fps {speed} m/s: p50={typical:.5} p99={most:.5}");
        assert!(typical < 0.001 && most < 0.004, "{fps} {speed}: {typical} {most}");
    }

    // 4. Tensed muscle and tight clothes hold still
    let p80 = person(false, 80.0);
    let n = p80.body.rest_positions.len();
    let j80 = Jiggle::new(&p80).unwrap();
    let mut m80 = ModalJiggle::from_jiggle(&p80, &j80);
    let shake = |m: &mut ModalJiggle, tension: f32| {
        let tension = vec![tension; n];
        let mats = p80.bone_matrices(&Motion::Idle.pose(&p80.anatomy, 0.0)).unwrap();
        let skin = p80.skin(&mats);
        m.reset();
        let mut sum = 0.0;
        for f in 0..60 {
            let up = 0.02 * (f as f32 * 0.4).sin();
            let moved: Vec<[f32; 3]> = skin.iter().map(|q| [q[0], q[1] + up, q[2]]).collect();
            m.step(&mats, &moved, &JiggleDrive { tension: Some(&tension), ..JiggleDrive::default() }, 1.0 / 60.0);
            sum += m.offsets().iter().map(len).sum::<f32>() / n as f32;
        }
        sum
    };
    let slack = shake(&mut m80, 0.0);
    let tense = shake(&mut m80, 1.0);
    m80.wear(&vec![1.0; n], 1.5);
    let held = shake(&mut m80, 0.0);
    eprintln!("[modal] slack={slack:.5} tense={tense:.5} held={held:.5}");
    assert!(tense < 0.7 * slack && held < 0.7 * slack);

    // 5. Stop swings and settles
    let p120w = person(true, 120.0);
    let j120w = Jiggle::new(&p120w).unwrap();
    let mut m120w = ModalJiggle::from_jiggle(&p120w, &j120w);
    let (b, mats) = (belly(&p120w), p120w.bone_matrices(&Motion::Idle.pose(&p120w.anatomy, 0.0)).unwrap());
    let skin = p120w.skin(&mats);
    let mut track = Vec::new();
    for f in 0..180 {
        let y = 2.0 * (0.5 - f as f32 / 60.0).max(0.0);
        let moved: Vec<[f32; 3]> = skin.iter().map(|q| [q[0], q[1] + y, q[2]]).collect();
        m120w.step(&mats, &moved, &JiggleDrive::default(), 1.0 / 60.0);
        track.push(m120w.offsets()[b][1]);
    }
    let low = track[30..60].iter().copied().fold(0.0, f32::min);
    let back = track[30..90].iter().copied().fold(0.0, f32::max);
    assert!(low < -0.01 && back > 0.05 * -low, "down {low}, back {back}");
    assert!(track[150..].iter().all(|y| y.abs() < 0.0005), "{:?}", &track[150..]);

    // 6. Age slack loosens flesh
    let p85 = person(true, 85.0);
    let j85 = Jiggle::new(&p85).unwrap();
    let mut m85 = ModalJiggle::from_jiggle(&p85, &j85);
    let (b85, mats85) = (belly(&p85), p85.bone_matrices(&Motion::Idle.pose(&p85.anatomy, 0.0)).unwrap());
    let skin85 = p85.skin(&mats85);
    let mut stop = |sl: f32| {
        m85.controls.slack = sl;
        m85.reset();
        let mut tr = Vec::new();
        for f in 0..150 {
            let y = 2.0 * (0.5 - f as f32 / 60.0).max(0.0);
            let moved: Vec<[f32; 3]> = skin85.iter().map(|q| [q[0], q[1] + y, q[2]]).collect();
            m85.step(&mats85, &moved, &JiggleDrive::default(), 1.0 / 60.0);
            tr.push(len(&m85.offsets()[b85]));
        }
        let most = tr[30..].iter().copied().fold(0.0, f32::max);
        let calm = tr.iter().rposition(|v| *v > 0.001).unwrap();
        (most, calm - 30, tr[149])
    };
    let (young, old) = (stop(0.0), stop(1.0));
    eprintln!("[modal] young={young:?} old={old:?}");
    assert!(old.0 > 1.15 * young.0 && old.0 < 2.5 * young.0);
    assert!(old.1 >= young.1 + 4 && old.2 < 0.001);

    // 7. Breath lifts chest & cut starts over
    let p75 = person(false, 75.0);
    let j75 = Jiggle::new(&p75).unwrap();
    let mut m75 = ModalJiggle::from_jiggle(&p75, &j75);
    let mats75 = p75.bone_matrices(&Motion::Idle.pose(&p75.anatomy, 0.0)).unwrap();
    let skin75 = p75.skin(&mats75);
    let motion = BodyMotion { breath: 1.0, ..BodyMotion::default() };
    let out = m75.step(&mats75, &skin75, &JiggleDrive { motion, ..JiggleDrive::default() }, 1.0 / 60.0).to_vec();
    let most = out.iter().zip(&skin75).map(|(a, b)| a[2] - b[2]).fold(0.0, f32::max);
    assert!((0.005..0.03).contains(&most), "breath {most}");
    let far_skin: Vec<[f32; 3]> = skin75.iter().map(|q| [q[0] + 50.0, q[1], q[2]]).collect();
    m75.step(&mats75, &far_skin, &JiggleDrive::default(), 1.0 / 60.0);
    assert!(m75.offsets().iter().map(len).fold(0.0, f32::max) < 2e-4);

    // 8. Breasts PMC6413842 treadmill ranges
    let pw = person(true, 64.0);
    let rest = &pw.body.rest_positions;
    let k = pw.rest_height() / 1.7;
    let chest = (0..rest.len())
        .filter(|&i| rest[i][2] > 0.0)
        .min_by(|&a, &b| {
            let d = |i: usize| (rest[i][0] / k - 0.09).powi(2) + (rest[i][1] / k - 1.22).powi(2);
            d(a).total_cmp(&d(b))
        })
        .unwrap();
    let library = MotionLibrary::own(&Style::relaxed());
    let jw = Jiggle::new(&pw).unwrap();
    let mut mw = ModalJiggle::from_jiggle(&pw, &jw);
    for (hold, speed, low, high) in
        [(0.0, 2.9, 40.0, 75.0), (1.0, 2.9, 14.0, 40.0), (0.0, 1.35, 9.0, 24.0), (1.0, 1.35, 5.0, 14.0)]
    {
        mw.wear(&vec![1.0; rest.len()], hold);
        mw.reset();
        let mut mover = Mover::new(&library, &pw, [0.0; 3], 0.0).unwrap();
        let (mut least, mut most, mut z, dt) = (1.0f32, -1.0f32, 0.0, 1.0 / 60.0);
        for f in 0..240 {
            z += speed * dt;
            mover.follow([0.0, 0.0, z], 0.0, [0.0, 0.0, speed], dt);
            let mats = pw.bone_matrices(&mover.pose(0.0)).unwrap();
            mw.step(&mats, &pw.skin(&mats), &JiggleDrive::default(), dt);
            if f > 90 {
                let y = mw.offsets()[chest][1];
                (least, most) = (least.min(y), most.max(y));
            }
        }
        let range = 1000.0 * (most - least);
        eprintln!("[modal] breasts support={hold} speed={speed}: {range:.1} mm");
        assert!((low..high).contains(&range), "support {hold}, {speed} m/s: {range} mm");
    }
}

#[test]
fn modal_vs_full_jiggle_accuracy_and_cpu_speedup() {
    let dt = 1.0 / 60.0;
    for (label, woman, kg) in [("lean_man_68", false, 68.0), ("heavy_woman_120", true, 120.0)] {
        let p = person(woman, kg);
        let mut full = Jiggle::new(&p).unwrap();
        let mut modal = ModalJiggle::from_jiggle(&p, &full);
        let mut sq_sum = 0.0f64;
        let mut count = 0usize;
        let mut errs = Vec::new();
        let mut full_s = 0.0f64;
        let mut modal_s = 0.0f64;

        for f in 0..90usize {
            let t = f as f32 * dt;
            let mut pose = Motion::Run.pose(&p.anatomy, t);
            pose.root_translation[2] += 2.6 * t;
            let mats = p.bone_matrices(&pose).unwrap();
            let skin = p.skin(&mats);

            let t0 = Instant::now();
            let fo = full.step(&mats, &skin, &JiggleDrive::default(), dt);
            full_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let mo = modal.step(&mats, &skin, &JiggleDrive::default(), dt);
            modal_s += t1.elapsed().as_secs_f64();

            if f >= 30 {
                for (a, b) in fo.iter().zip(mo) {
                    let d2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
                    let d = d2.sqrt();
                    sq_sum += f64::from(d2);
                    count += 1;
                    if f == 89 {
                        errs.push(d);
                    }
                }
            }
        }
        errs.sort_by(f32::total_cmp);
        let rms = (sq_sum / count as f64).sqrt() * 1000.0;
        let p99 = errs[errs.len() * 99 / 100] * 1000.0;
        let max_e = *errs.last().unwrap() * 1000.0;
        let full_ms = full_s / 90.0 * 1000.0;
        let modal_ms = modal_s / 90.0 * 1000.0;
        eprintln!(
            "[modal vs full] {label}: RMS={rms:.2} mm, p99={p99:.2} mm, max={max_e:.2} mm | CPU 1-core: full={full_ms:.2} ms vs modal={modal_ms:.2} ms ({:.1}x)",
            full_ms / modal_ms.max(1e-6),
        );
        // Falsification gate: RMS must stay < 5 mm across 60 live running frames!
        assert!(rms < 5.0, "{label}: RMS={rms:.2} mm exceeded 5 mm falsification gate");
    }
    let _ = Life::default();
}
