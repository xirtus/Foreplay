// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::control::{Simulation, Wish};
use crate::database::{Database, Weights};
use crate::ik::two_bone;
use crate::inertia::{Inertializer, PoseVel};
use crate::runtime::{LoopBaseline, Matcher, Output};
use crate::skeleton::{Clip, Globals, Rig, mirror_clip};
use bevy_math::{Quat, Vec3};

/// A synthetic biped walking +Z: hips, two legs, legs swing sinusoidally.
fn synth_bvh(frames: usize, speed_cm_s: f32) -> String {
    let mut s = String::from(
        "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n\
JOINT LeftLeg\n{\nOFFSET 10 -5 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftShin\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftFoot\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT LeftToeBase\n{\nOFFSET 0 -5 12\nCHANNELS 3 Zrotation Yrotation Xrotation\nEnd Site\n{\nOFFSET 0 0 5\n}\n}\n}\n}\n}\n\
JOINT RightLeg\n{\nOFFSET -10 -5 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightShin\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightFoot\n{\nOFFSET 0 -45 0\nCHANNELS 3 Zrotation Yrotation Xrotation\nJOINT RightToeBase\n{\nOFFSET 0 -5 12\nCHANNELS 3 Zrotation Yrotation Xrotation\nEnd Site\n{\nOFFSET 0 0 5\n}\n}\n}\n}\n}\n}\nMOTION\n",
    );
    s += &format!("Frames: {frames}\nFrame Time: 0.033333\n");
    for f in 0..frames {
        let t = f as f32 / 30.0;
        let ph = t * std::f32::consts::TAU * 0.9;
        let z = speed_cm_s * t;
        s += &format!("0 100 {z} 0 0 0 ");
        for (side, off) in [(1.0, 0.0f32), (-1.0, std::f32::consts::PI)] {
            let _ = side;
            let hip = 20.0 * (ph + off).sin();
            let knee = 30.0 * (0.5 - 0.5 * (ph + off).cos());
            s += &format!("0 0 {} 0 0 {} 0 0 0 0 0 0 ", -hip, knee);
        }
        s += "\n";
    }
    s
}

fn db() -> Database {
    let (sk, walk) = crate::bvh::parse(&synth_bvh(120, 130.0), 0.01).unwrap();
    let (_, idle) = crate::bvh::parse(&synth_bvh(120, 0.0), 0.01).unwrap();
    Database::build(sk, &[("idle".into(), idle), ("walk".into(), walk)], Weights::default())
}

#[test]
fn bvh_reads_hierarchy_and_units() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(10, 100.0), 0.01).unwrap();
    assert_eq!(sk.len(), 9);
    assert_eq!(clip.len(), 10);
    assert!((clip.root[0].y - 1.0).abs() < 1e-5);
    assert_eq!(sk.parents[sk.find(&["LeftShin"]).unwrap()], sk.find(&["LeftLeg"]));
    assert!(Rig::detect(&sk).is_some());
}

#[test]
fn two_bone_reaches_target_and_keeps_lengths() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(1, 0.0), 0.01).unwrap();
    let rig = Rig::detect(&sk).unwrap();
    let mut rot = clip.rot[0].clone();
    let mut g = Globals::default();
    sk.fk(clip.root[0], &rot, &mut g);
    let leg = rig.legs[0];
    let target = g.pos[leg.ankle] + Vec3::new(0.05, 0.12, 0.15);
    two_bone(&sk, &mut rot, &mut g, clip.root[0], leg, target);
    assert!((g.pos[leg.ankle] - target).length() < 2e-3, "{:?} vs {target:?} knee {:?} hip {:?}", g.pos[leg.ankle], g.pos[leg.knee], g.pos[leg.hip]);
    assert!(((g.pos[leg.knee] - g.pos[leg.hip]).length() - 0.45).abs() < 1e-3);
}

#[test]
fn inertialization_starts_at_source_and_decays() {
    let n = 3;
    let src = PoseVel { rot: vec![Quat::from_rotation_x(0.5); n], hips: Vec3::Y, ang: vec![Vec3::ZERO; n], hips_vel: Vec3::ZERO };
    let dst = PoseVel { rot: vec![Quat::IDENTITY; n], hips: Vec3::ZERO, ang: vec![Vec3::ZERO; n], hips_vel: Vec3::ZERO };
    let mut i = Inertializer::new(n, 0.1);
    i.transition(&src, &dst);
    let mut p = dst.clone();
    i.apply(&mut p, 1.0 / 30.0);
    assert!(p.rot[0].angle_between(Quat::IDENTITY) > 0.4);
    for _ in 0..60 {
        p = dst.clone();
        i.apply(&mut p, 1.0 / 30.0);
    }
    assert!(p.rot[0].angle_between(Quat::IDENTITY) < 0.01);
    assert!(p.hips.length() < 0.01);
}

#[test]
fn spring_prediction_heads_for_the_wish() {
    let s = Simulation::new(Vec3::ZERO, 0.0);
    let w = Wish { velocity: Vec3::new(1.0, 0.0, 0.0), facing: None };
    let p = s.predict(&w);
    assert!(p[2].0.x > p[1].0.x && p[1].0.x > p[0].0.x && p[0].0.x > 0.0);
    assert!(p[2].1 > 1.2, "heading turns toward +X: {}", p[2].1);
}

#[test]
fn matcher_walks_when_asked_and_stands_when_not() {
    let db = db();
    let mut m = Matcher::new(&db, "idle", Vec3::ZERO, 0.0);
    let mut o = Output::default();
    let walk = Wish { velocity: Vec3::new(0.0, 0.0, 1.3), facing: None };
    for _ in 0..90 {
        m.step(&walk, &mut o);
    }
    assert!(o.pos.z > 1.5, "walked {}", o.pos.z);
    assert_eq!(o.clip, "walk");
    let z = o.pos.z;
    for _ in 0..90 {
        m.step(&Wish::default(), &mut o);
    }
    assert!(o.pos.z - z < 1.2);
    assert_eq!(o.clip, "idle");
}

#[test]
fn baseline_moves_with_the_simulation() {
    let db = db();
    let mut b = LoopBaseline::new(&db, "idle", "walk", "walk", Vec3::ZERO, 0.0);
    let mut o = Output::default();
    for _ in 0..60 {
        b.step(&Wish { velocity: Vec3::new(0.0, 0.0, 1.3), facing: None }, &mut o);
    }
    assert!((o.pos - o.sim_pos).length() < 1e-5);
    assert!(o.pos.z > 1.0);
}

#[test]
fn mirror_swaps_sides_and_reflects() {
    let (sk, clip) = crate::bvh::parse(&synth_bvh(5, 100.0), 0.01).unwrap();
    let m = mirror_clip(&sk, &clip);
    let (l, r) = (sk.find(&["LeftLeg"]).unwrap(), sk.find(&["RightLeg"]).unwrap());
    let q = clip.rot[3][r];
    assert!((m.rot[3][l].x - q.x).abs() < 1e-6 && (m.rot[3][l].y + q.y).abs() < 1e-6);
    let c2: Clip = mirror_clip(&sk, &m);
    assert!(c2.rot[3][l].angle_between(clip.rot[3][l]) < 1e-5);
}
