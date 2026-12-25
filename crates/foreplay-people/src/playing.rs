// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real people playing basketball ([`foreplay_motion::hoops`]): palms are
//! where their own are, and the fingers spread over the ball.

use crate::motion::bend_fingers;
use crate::mover::Mover;
use crate::together::Partner;
use crate::{Person, PoseSpec, Side};
use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::affine_point;
use foreplay_motion::ball::{Ball, Hoop, RADIUS, Touch};
use foreplay_motion::hoops::{Hooper, Moving, Playing, Want};
use foreplay_motion::skeleton::Globals;

/// Somebody who plays basketball.
pub struct Player {
    pub hooper: Hooper,
    body: Partner,
    legs: Globals,
    now: Playing,
    fingers: [[[(usize, [f32; 3]); 3]; 5]; 2],
}

impl Player {
    /// `skill` from 0 to 1. `None` without leg or finger joints.
    #[must_use]
    pub fn new(person: &Person, skill: f32, seed: u32) -> Option<Self> {
        let body = Partner::new(person)?;
        Some(Self {
            hooper: Hooper::new(body.build.clone(), skill, seed),
            body,
            legs: Globals::default(),
            now: Playing::default(),
            fingers: [fingers(person, "L")?, fingers(person, "R")?],
        })
    }

    /// `dt` seconds later, at `at` with heading `yaw`: see [`Hooper::step`].
    /// `legs` walks or runs with them; it must have followed them already.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f32,
        (at, yaw, velocity): (Vec3, f32, Vec3),
        legs: Option<&Mover>,
        want: Want,
        ball: &mut Ball,
        ours: bool,
        hoop: Option<&Hoop>,
    ) -> Touch {
        let body = legs.map(|l| {
            l.carries(&self.body.build.sk, at.y, &mut self.legs);
            &self.legs
        });
        let m = Moving { at, yaw, velocity, body };
        self.hooper.step(dt, m, want, ball, ours, hoop, &mut self.now)
    }

    #[must_use]
    pub fn now(&self) -> &Playing {
        &self.now
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn from
    /// rest: for eyes, hair and hats that ride on the head.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        self.body.skull()
    }

    /// The pose for [`Person::pose`], in the world.
    ///
    /// Hands near the ball spread over it: each finger bends until it lies on
    /// it, and none goes in.
    pub fn pose(&mut self, person: &Person) -> PoseSpec {
        self.body.follow(&self.now.body);
        let mut spec = self.body.spec();
        let gaps = self.hooper.gaps();
        for (k, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            let c = self.now.fingers[k].curl;
            let mut bends = [0.6 * c, c, c, c, 1.1 * c];
            let near = (1.5 - gaps[k] / 0.04).clamp(0.0, 1.0);
            if near > 0.0 {
                let on = self.spread(person, &spec, k, side);
                bends = std::array::from_fn(|i| bends[i] + (on[i] - bends[i]) * near);
            }
            bend_fingers(&mut spec, side, bends);
        }
        spec
    }
}

impl Player {
    /// How far each finger bends to lie on the ball.
    fn spread(&self, person: &Person, spec: &PoseSpec, k: usize, side: Side) -> [f32; 5] {
        // Joints and tip, from the thumb on.
        let bones = &self.fingers[k];
        let mut best = [(f32::MAX, 0.0); 5];
        for n in 0..12 {
            let bend = -0.35 + 0.1 * n as f32;
            let mut now = spec.clone();
            bend_fingers(&mut now, side, [bend; 5]);
            let Ok(mats) = person.bone_matrices(&now) else {
                return [0.2; 5];
            };
            for (finger, best) in bones.iter().zip(&mut best) {
                let mut cost = 0.0;
                for (bone, p) in finger {
                    let p = Vec3::from(affine_point(&mats[*bone], *p));
                    let off = p.distance(self.now.ball) - RADIUS - FLESH;
                    cost += if off < 0.0 { -5.0 * off } else { off };
                }
                if cost < best.0 {
                    *best = (cost, bend);
                }
            }
        }
        best.map(|b| b.1)
    }
}

/// From the bones of a finger to its pad.
const FLESH: f32 = 0.009;

/// The last joints and the tip of every finger of a hand, at rest, with the
/// bones they go with.
fn fingers(person: &Person, side: &str) -> Option<[[(usize, [f32; 3]); 3]; 5]> {
    let a = &person.anatomy;
    let bone = |n: &str, f: usize| (0..a.bones().len()).find(|i| a.bone_name(*i) == Some(format!("finger_{n}_{f}.{side}").as_str()));
    let mut out = [[(0, [0.0; 3]); 3]; 5];
    for (f, out) in out.iter_mut().enumerate() {
        let (first, last) = (bone("proximal", f + 1)?, bone("distal", f + 1)?);
        let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
        let (root, joint) = (v(a.bones()[first].head), v(a.bones()[last].head));
        // The tip is the skin furthest along.
        let way = (joint - root).normalize_or(Vec3::X);
        let long = person.body.rest_positions.iter().zip(&person.body.bones).filter(|(_, b)| b[0] as usize == last).map(|(p, _)| (Vec3::from(*p) - joint).dot(way)).fold(0.0, f32::max);
        let tip = joint + way * (long - 0.008).max(0.0);
        *out = [(first, root.lerp(joint, 0.6).to_array()), (last, joint.to_array()), (last, tip.to_array())];
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mover::MotionLibrary;
    use foreplay_motion::hoops::Practice;
    use foreplay_motion::own::Style;

    /// On real bodies that walk by themselves the ball does not go into the
    /// hands that hold it, nor float off them, and the shots still fall.
    #[test]
    fn real_people_play() {
        let library = MotionLibrary::own(&Style::relaxed());
        let mut score = [0; 2];
        for n in [1, 2, 3, 4] {
            let person = Person::random(n).unwrap();
            let mut p = Player::new(&person, 0.9, n as u32).unwrap();
            let hoop = Hoop::new(Vec3::ZERO, 0.0);
            let mut go = Practice::new(Vec3::new(0.5, 0.0, 5.0), 3.1, n as u32);
            let mut legs = Mover::new(&library, &person, go.at.to_array(), go.yaw).unwrap();
            let mut ball = Ball::at(go.at + Vec3::new(0.0, 1.1, -0.35));
            p.hooper.give();
            let (mut deep, mut far, mut seen, mut slips) = (0.0f32, 0.0f32, 0, 0);
            for i in 0..60 * 40 {
                let dt = 1.0 / 60.0;
                let want = go.step(dt, &p.hooper, &ball, &hoop);
                legs.follow(go.at.to_array(), go.yaw, go.velocity.to_array(), dt);
                let touch = p.step(dt, (go.at, go.yaw, go.velocity), Some(&legs), want, &mut ball, true, Some(&hoop));
                score[0] += usize::from(p.now().shot);
                score[1] += usize::from(touch.contains(Touch::NET));
                if i % 11 == 0 && p.now().touches.contains(&true) {
                    let skin = person.pose(&p.pose(&person)).unwrap();
                    let gap = skin.iter().map(|q| Vec3::from(*q).distance(ball.at) - RADIUS).fold(f32::MAX, f32::min);
                    (deep, far, seen) = (deep.min(gap), far.max(gap), seen + 1);
                    slips += usize::from(!(-0.04..0.05).contains(&gap));
                }
            }
            println!("{n}: {deep:.3} deep, {far:.3} off, {slips} slips in {seen} looks");
            // In fast hands now and then a finger is late.
            assert!(slips * 20 <= seen && deep > -0.07 && far < 0.07, "{n}: {deep} {far} {slips}");
        }
        println!("{} of {}", score[1], score[0]);
        assert!(score[1] * 10 > score[0] * 6 && score[0] > 12, "{score:?}");
    }
}
