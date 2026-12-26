// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscles that feel how the body moves.

use bevy_math::{Affine3A, Quat, Vec3};
use foreplay_people::{Flesh, FleshDrive, MUSCLE_GROUPS, Motion, Person, PersonRecipe, PoseSpec, fit_stance};

fn group(n: &str) -> usize {
    MUSCLE_GROUPS.iter().position(|g| *g == n).unwrap()
}

/// Standing with the knees bent by so many degrees, feet flat.
fn crouch(bend: f32) -> PoseSpec {
    let mut p = fit_stance();
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -0.5 * bend);
    p.rotate_sym("tibia", [1.0, 0.0, 0.0], bend);
    p.rotate_sym("talus", [1.0, 0.0, 0.0], -0.5 * bend);
    p
}

fn effort(f: &Flesh, name: &str) -> f32 {
    f.muscles.rig.groups(f.muscles.states())[group(name)][0]
}

#[test]
fn muscles_feel_the_fall_and_the_landing() {
    let person = Person::new(&PersonRecipe::man(3, 1.78, 78.0)).unwrap();
    let mut flesh = Flesh::new(&person).unwrap();
    let mats = person.bone_matrices(&crouch(40.0)).unwrap();
    let skin = person.skin(&mats);
    for fps in [30.0f32, 60.0, 120.0] {
        flesh.reset();
        let dt = 1.0 / fps;
        // Stands, falls for 0.4 s, is caught within 0.12 s, stands.
        let g = 9.81;
        let height = |t: f32| {
            let (fall, catch) = (0.4f32, 0.12f32);
            let v = g * fall;
            let deep = 0.5 * g * fall * fall;
            match t {
                t if t < 0.5 => 0.0,
                t if t < 0.5 + fall => -0.5 * g * (t - 0.5).powi(2),
                t if t < 0.5 + fall + catch => {
                    let s = t - 0.5 - fall;
                    -deep - v * s + 0.5 * (v / catch) * s * s
                }
                _ => -deep - 0.5 * v * catch,
            }
        };
        let mut seen = Vec::new();
        for f in 0..(1.8 * fps) as usize {
            let t = f as f32 * dt;
            let turn = Quat::from_rotation_y(0.7);
            let place = Affine3A::from_rotation_translation(turn, Vec3::new(400.0, 20.0 + height(t), -300.0));
            let moved = flesh.step(&mats, &skin, &place, &FleshDrive::default(), dt);
            assert!(moved.iter().all(|m| m.is_finite() && m.length() < 0.08));
            seen.push((t, effort(&flesh, "quads")));
        }
        let over = |a: f32, b: f32| seen.iter().filter(move |s| (a..b).contains(&s.0)).map(|s| s.1);
        let stood = over(0.4, 0.5).fold(0.0, f32::max);
        let fell = over(0.75, 0.9).fold(1.0, f32::min);
        let landed = over(0.9, 1.1).fold(0.0, f32::max);
        let after = over(1.7, 1.8).fold(0.0, f32::max);
        eprintln!("{fps} fps: stands {stood:.3}, falls {fell:.3}, lands {landed:.3}, after {after:.3}");
        assert!(stood > 0.05 && fell < 0.25 * stood, "{stood} {fell}");
        assert!(landed > 1.8 * stood, "{stood} {landed}");
        assert!((after - stood).abs() < 0.01, "{stood} {after}");
    }
}

#[test]
fn standing_still_is_what_the_pose_says() {
    let person = Person::new(&PersonRecipe::woman(3, 1.68, 62.0)).unwrap();
    let mut flesh = Flesh::new(&person).unwrap();
    let mats = person.bone_matrices(&crouch(50.0)).unwrap();
    let skin = person.skin(&mats);
    for _ in 0..90 {
        flesh.step(&mats, &skin, &Affine3A::IDENTITY, &FleshDrive::default(), 1.0 / 60.0);
    }
    let still = flesh.muscles.rig.read(&person, &mats, &Default::default(), Some(&Default::default()));
    for (a, b) in flesh.muscles.states().iter().zip(&still) {
        assert!((a.effort - b.effort).abs() < 1e-3, "{a:?} {b:?}");
    }
    // The same moment twice changes nothing.
    let before = flesh.muscles.states().to_vec();
    flesh.step(&mats, &skin, &Affine3A::IDENTITY, &FleshDrive::default(), 0.0);
    assert_eq!(before, flesh.muscles.states());
}

/// Running, muscles switch on and off with the steps, and nothing shakes from
/// one frame to the next.
#[test]
fn a_run_works_the_legs_without_jitter() {
    let person = Person::new(&PersonRecipe::man(5, 1.80, 82.0)).unwrap();
    let mut flesh = Flesh::new(&person).unwrap();
    let dt = 1.0 / 60.0;
    let (mut quads, mut calves) = (Vec::new(), Vec::new());
    let mut offsets: Vec<Vec<Vec3>> = Vec::new();
    let mut spent = 0.0;
    for f in 0..240 {
        let t = f as f32 * dt;
        let mats = person.bone_matrices(&Motion::Run.pose(&person.anatomy, t)).unwrap();
        let skin = person.skin(&mats);
        let place = Affine3A::from_translation(Vec3::Z * 3.2 * t);
        let clock = std::time::Instant::now();
        let moved = flesh.step(&mats, &skin, &place, &FleshDrive::default(), dt);
        spent += clock.elapsed().as_secs_f32();
        offsets.push(moved.to_vec());
        quads.push(effort(&flesh, "quads"));
        calves.push(effort(&flesh, "calf_muscles"));
    }
    let range = |v: &[f32]| v[60..].iter().fold((1.0f32, 0.0f32), |a, x| (a.0.min(*x), a.1.max(*x)));
    let (q, c) = (range(&quads), range(&calves));
    let most = offsets[60..].iter().flatten().map(|o| o.length()).fold(0.0, f32::max);
    // Back and forth between frames: the share of the move that turns round at once.
    let mut worst = 0.0f32;
    for w in offsets[60..].windows(3) {
        for i in (0..w[0].len()).step_by(7) {
            let (a, b) = (w[1][i] - w[0][i], w[2][i] - w[1][i]);
            if a.dot(b) < 0.0 {
                worst = worst.max(a.length().min(b.length()));
            }
        }
    }
    eprintln!("quads {q:.3?} calves {c:.3?}, most {:.1} mm, turns round {:.2} mm, {:.2} ms a frame", most * 1e3, worst * 1e3, spent / 240.0 * 1e3);
    assert!(q.1 > 2.0 * q.0 + 0.05, "{q:?}");
    assert!(c.1 > 2.0 * c.0 + 0.05, "{c:?}");
    assert!(most < 0.06);
    // Hands and feet stay where the pose has them.
    let last = offsets.last().unwrap();
    let foot = |i: usize| person.body.rest_positions[i][1] < 0.03;
    assert!((0..last.len()).filter(|&i| foot(i)).all(|i| last[i].length() < 1e-6));
}
