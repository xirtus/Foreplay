// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Handles of every thickness lie in the palm with the fingers round them,
//! measured on the skin that is drawn.

use bevy_math::Vec3;
use foreplay_anatomy::pose::{PoseSpec, Side};
use foreplay_people::grip::Hand;
use foreplay_people::{Person, PersonRecipe};

/// Room between the handle and the nearest skin of the palm, the thumb and
/// the four fingers, and how deep the deepest skin is in it. Metres.
fn gaps(person: &Person, side: Side, radius: f32, tilt: f32) -> ([f32; 6], f32) {
    let hold = Hand::new(person, side).unwrap().hold(radius, tilt);
    let mut spec = PoseSpec::rest();
    hold.close(&mut spec, 1.0);
    let mesh = person.mesh(&person.pose(&spec).unwrap());
    let asset = &person.anatomy;
    let letter = if side == Side::Left { "L" } else { "R" };
    let name = |i: u32| asset.bone_name(i as usize).unwrap_or_default();
    let carpal = (0..asset.bones().len()).find(|&i| name(i as u32) == format!("carpal_proximal.{letter}")).unwrap();
    let head = asset.bones()[carpal].head;
    let at = Vec3::new(head[0], head[1], head[2]) + hold.at;
    let used: std::collections::HashSet<u32> = mesh.indices.iter().copied().collect();
    let (mut near, mut deep) = ([f32::INFINITY; 6], 0.0f32);
    for (i, p) in mesh.positions.iter().enumerate() {
        let n = name(person.body.bones[mesh.source[i] as usize][0]);
        if !used.contains(&(i as u32)) || !n.ends_with(letter) {
            continue;
        }
        let stem = n.trim_end_matches(".L").trim_end_matches(".R");
        let part = match stem {
            "metacarpal_1" => 1,
            s if s.starts_with("finger_") => s[s.len() - 1..].parse().unwrap(),
            s if s.starts_with("carpal") || s.starts_with("metacarpal") => 0,
            _ => continue,
        };
        let room = (Vec3::from(*p) - at).reject_from_normalized(hold.along).length() - radius;
        near[part] = near[part].min(room);
        deep = deep.max(-room);
    }
    (near, deep)
}

fn people() -> Vec<Person> {
    [PersonRecipe::woman(3, 1.60, 55.0), PersonRecipe::man(5, 1.90, 95.0), PersonRecipe::man(8, 1.75, 70.0)].iter().map(|r| Person::new(r).unwrap()).collect()
}

#[test]
fn every_finger_touches_what_the_hand_holds() {
    for (who, person) in people().iter().enumerate() {
        for side in [Side::Left, Side::Right] {
            for (radius, tilt) in [(0.011, 0.0), (0.0175, 0.3), (0.0175, 0.5), (0.02, 0.0), (0.025, 0.2), (0.03, 0.0)] {
                let (near, deep) = gaps(person, side, radius, tilt);
                let what = format!("person {who}, {side:?} hand, radius {radius}, lean {tilt}: room {near:?}, {deep} deep");
                assert!(near[1..].iter().all(|v| *v < 0.001) && near[0] < 0.008, "{what}");
                assert!(deep < 0.004, "{what}");
            }
        }
    }
}

/// Glasses, bottles and cans: the thumb goes round the other side instead of
/// standing up along them.
#[test]
fn a_glass_is_held_all_round() {
    for (who, person) in people().iter().enumerate() {
        for side in [Side::Left, Side::Right] {
            for radius in [0.033, 0.036, 0.04] {
                let (near, deep) = gaps(person, side, radius, 0.0);
                let what = format!(
                    "person {who}, {side:?} hand, radius {radius}: room {near:?}, {deep} deep"
                );
                assert!(
                    near[1..].iter().all(|v| *v < 0.002) && near[0] < 0.008,
                    "{what}"
                );
                // The soft root of the thumb gives.
                assert!(deep < 0.007, "{what}");
            }
        }
    }
}

/// Where an arm is two centimetres too short the shoulder comes along; where it is long enough,
/// the shoulder stays.
#[test]
fn a_shoulder_comes_along_when_the_arm_is_too_short() {
    use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
    for person in people() {
        let sk = foreplay_motion::own::skeleton();
        let bones = foreplay_people::mover::body_bones(&person);
        let size = BodyDriver::new(&sk, &GENNY, bones.clone()).unwrap().leg_ratio;
        let sk = sk.scaled(size);
        let driver = BodyDriver::new(&sk, &GENNY, bones).unwrap();
        let stands = foreplay_motion::duo::Build::upright(&sk, size);
        for side in [0, 1] {
            let mut pose = BodyPose::default();
            driver.copy(&stands, 0.0, &mut pose);
            let (hand, shoulder) = (driver.hand(side), driver.shoulder(side, &pose));
            let turn = pose.world[hand];
            let ahead = Vec3::new(0.0, -0.3, 1.0).normalize();
            driver.reach(side, shoulder + ahead * 2.0, turn, &mut pose);
            let long = pose.pos[hand].distance(shoulder);
            for (far, moves) in [(long - 0.05, false), (long + 0.02, true)] {
                let wrist = shoulder + ahead * far;
                driver.reach(side, wrist, turn, &mut pose);
                assert_eq!(pose.pos[hand].distance(wrist) > 0.015, moves);
                driver.stretch(side, wrist, turn, &mut pose);
                let (left, came) = (pose.pos[hand].distance(wrist), driver.shoulder(side, &pose).distance(shoulder));
                assert!(left < 0.001, "side {side}: {left} m short");
                assert!(if moves { (0.015..0.06).contains(&came) } else { came < 0.001 }, "side {side}: the shoulder came {came} m");
            }
        }
    }
}

/// On crutches the palms are on the grips and the tips do not move, in every picture of a game that
/// has more of them than the motion.
#[test]
fn crutches_stand_and_are_held() {
    use foreplay_motion::reflex::Wits;
    use foreplay_people::mover::{MotionLibrary, Mover};
    let library = MotionLibrary::own(&foreplay_motion::own::Style::relaxed());
    for person in people() {
        let hands = [Side::Left, Side::Right].map(|s| Hand::new(&person, s).unwrap().hold(0.016, 0.25));
        let bones = foreplay_people::mover::body_bones(&person);
        let wrists = ["L", "R"].map(|s| bones.iter().position(|b| b.name == format!("carpal_proximal.{s}")).unwrap());
        let mut mover = Mover::new(&library, &person, [0.0; 3], 0.0).unwrap();
        let long = mover.on_crutches(&person, Some(Side::Left), 0.016).unwrap();
        assert!((0.65..1.1).contains(&long), "{long}");
        let (mut z, mut before) = (0.0, None);
        let mut seen = [[180.0_f32, 0.0_f32, 0.0, 0.0, 0.0]; 2];
        let arm = ["humerus", "ulna", "carpal_proximal"].map(|n| ["L", "R"].map(|s| bones.iter().position(|b| b.name == format!("{n}.{s}")).unwrap()));
        for i in 0..600 {
            let t = i as f32 / 60.0;
            let speed = if t > 1.0 { 0.65 } else { 0.0 };
            z += speed / 60.0;
            mover.follow_on([0.0, 0.0, z], 0.0, [0.0, 0.0, speed], 1.0 / 60.0, Wits::default(), &|_| 0.0);
            let now = mover.crutches().unwrap();
            let mats = person.bone_matrices(&mover.pose(0.0)).unwrap();
            for k in 0..2 {
                let c = now[k];
                assert!((c.grip.distance(c.tip) - long).abs() < 0.004);
                if let Some(was) = before.map(|b: [foreplay_motion::crutches::Crutch; 2]| b[k]).filter(|w| w.stands && c.stands) {
                    assert!(c.tip.distance(was.tip) < 0.002, "tip {k} moves at {t}");
                }
                let rest = bones[wrists[k]].head + hands[k].at;
                let palm = Vec3::from(foreplay_anatomy::pose::affine_point(&mats[wrists[k]], rest.to_array()));
                assert!(t < 0.8 || palm.distance(c.grip) < 0.008, "hand {k} is {} m off at {t}", palm.distance(c.grip));
                if t > 2.0 {
                    let [a, b, h] = arm.map(|j| Vec3::from(foreplay_anatomy::pose::affine_point(&mats[j[k]], bones[j[k]].head.to_array())));
                    let elbow = (b - a).angle_between(h - b).to_degrees();
                    let one = &mut seen[usize::from(c.stands)];
                    *one = [one[0].min(elbow), one[1].max(elbow), one[2] + elbow, one[3] + (b - h).angle_between(c.turn * Vec3::Y), one[4] + 1.0];
                }
            }
            before = Some(now);
        }
        // Pushing down on them with an elbow that is a little bent, along the cuff.
        let [_, _, sum, leans, many] = seen[1];
        assert!((15.0..40.0).contains(&(sum / many)) && (0.20..0.36).contains(&(leans / many)), "{seen:?}");
        assert!(mover.on_crutches(&person, None, 0.0).is_none() && mover.crutches().is_none());
    }
}
