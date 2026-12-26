//! A dog or a cat stretches after it slept: first it bows, with its forefeet far out
//! ahead and its rump high, then it goes forward over them and its hind legs stay out behind.
//!
//! The two poses are read by eye from photographs of red foxes on iNaturalist
//! (observations 131290881 and 253168235). In lambs before birth, the only ones we found
//! timed, a whole stretch takes 5 to 10 s, and the yawn in it holds the mouth open for 2 or 3 s
//! (Fraser 1989, "The phenomenon of pandiculation in the kinetic behaviour of the sheep
//! fetus"). When each part begins and ends within that is a guess.

use super::{Joint, Walker, ease, flat};
use crate::plan::bone;
use bevy_math::{Quat, Vec3, vec3};

/// Seconds for all of it, and when, in seconds: the bow begins, is there, ends and is over.
const ALL: f32 = 6.4;
const BOWS: [f32; 4] = [0.5, 1.7, 3.0, 4.0];
/// The same for going forward with the hind legs behind, and when those step up again.
const TRAILS: [f32; 4] = [3.2, 4.4, 5.2, 6.4];
const STEPS_UP: f32 = 5.3;
/// How far ahead the forefeet go, in heights of the hip.
const REACH: f32 = 0.34;

/// Where it is in its stretch.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Stretch {
    /// Seconds into it, 0 for none.
    clock: f32,
    /// Goes to 0 when it has to break off.
    on: f32,
    /// How far the body has come over its forefeet, 0 to 1.
    over: f32,
}

fn bump(t: f32, [from, there, ends, gone]: [f32; 4]) -> f32 {
    ease(((t - from) / (there - from)).clamp(0.0, 1.0)) * ease(((gone - t) / (gone - ends)).clamp(0.0, 1.0))
}

impl Walker {
    /// Let it stretch once, where it stands. Only dogs and cats do, and only when they
    /// stand still: false otherwise. It breaks off when it is to go somewhere.
    pub fn stretch(&mut self) -> bool {
        let stands = self.speed < 0.05 * self.plan.hip && self.down() == 0.0 && self.sit.part == 0.0 && self.leap.is_none() && self.grip.is_none() && self.fall.is_none();
        if self.seat.is_none() || !stands || self.stretching() || self.rests || self.sits {
            return false;
        }
        self.stretch = Stretch { clock: f32::MIN_POSITIVE, on: 1.0, over: 0.0 };
        true
    }

    /// Whether it is in the middle of a stretch.
    pub fn stretching(&self) -> bool {
        self.stretch.clock > 0.0
    }

    pub(super) fn stretches(&mut self, dt: f32, goes: bool) {
        if !self.stretching() {
            return;
        }
        // It goes nowhere before its feet are under it again.
        let under = self.plan.legs.iter().zip(&self.feet).all(|(leg, f)| {
            let home = self.plan.bones[leg.foot].tail;
            let p = flat(self.yaw, home.x, home.z);
            f.air.is_none() && (f.toe.x - self.at.x - p.x).hypot(f.toe.z - self.at.z - p.y) < 0.07 * self.plan.hip
        });
        let s = &mut self.stretch;
        s.clock += dt;
        if goes || s.on < 1.0 {
            s.on = (s.on - 2.0 * dt).max(0.0);
        }
        if (s.clock >= ALL || s.on == 0.0) && under {
            *s = Stretch::default();
            return;
        }
        if s.on == 1.0 {
            // It goes over its forefeet, which stay where they are.
            let over = ease(((s.clock - TRAILS[0]) / (TRAILS[1] - TRAILS[0])).clamp(0.0, 1.0));
            let p = flat(self.yaw, 0.0, (over - s.over) * REACH * self.plan.hip);
            s.over = over;
            self.at += vec3(p.x, 0.0, p.y);
        }
    }

    /// How far it is down on its forelegs.
    pub(super) fn bows_down(&self) -> f32 {
        if self.stretching() { bump(self.stretch.clock, BOWS) * ease(self.stretch.on) } else { 0.0 }
    }

    /// How far its hind legs are out behind it.
    pub(super) fn trails_behind(&self) -> f32 {
        if self.stretching() { bump(self.stretch.clock, TRAILS) * ease(self.stretch.on) } else { 0.0 }
    }

    /// How far ahead of where they stand the fore and the hind feet belong now.
    pub(super) fn steps_out(&self) -> [f32; 2] {
        let s = self.stretch;
        if !self.stretching() || s.on < 1.0 {
            return [0.0; 2];
        }
        let far = REACH * self.plan.hip;
        [far * (1.0 - s.over), if s.clock < STEPS_UP { -far * s.over } else { 0.0 }]
    }

    /// How far the neck bends down for it, to keep the head level or a little up.
    pub(super) fn bends_back(&self) -> f32 {
        0.36 * self.trails_behind() - 0.50 * self.bows_down()
    }

    /// The trunk: down in front over forelegs that reach out, then up in front and ahead.
    pub(super) fn stretched(&self, pose: &mut [Joint]) {
        let (bow, trail) = (self.bows_down(), self.trails_behind());
        if bow == 0.0 && trail == 0.0 {
            return;
        }
        let (b, h) = (&self.plan.bones, self.plan.hip);
        let face = Quat::from_rotation_y(self.yaw);
        let mut about = |k: usize, joint: usize, angle: f32, goes: Vec3| {
            let mid = pose[k].1 + pose[k].0 * (b[joint].head - b[k].head);
            let turn = Quat::from_axis_angle(face * Vec3::X, angle);
            for k in [bone::LOIN, bone::PELVIS, bone::CHEST] {
                pose[k] = (turn * pose[k].0, mid + turn * (pose[k].1 - mid) + face * goes * h);
            }
        };
        // Round the hips, and round the top of the forelegs.
        about(bone::PELVIS, self.plan.legs[2].upper, 0.38 * bow, vec3(0.0, 0.0, -0.05) * bow);
        about(bone::CHEST, self.plan.legs[0].upper, -0.42 * trail, vec3(0.0, -0.06, 0.30) * trail);
        // The back is hollow in both.
        let hollow = Quat::from_axis_angle(face * Vec3::X, 0.16 * bow + 0.20 * trail);
        pose[bone::PELVIS].0 = hollow * pose[bone::PELVIS].0;
        let hollow = Quat::from_axis_angle(face * Vec3::X, -0.12 * bow - 0.10 * trail);
        pose[bone::CHEST].0 = hollow * pose[bone::CHEST].0;
    }
}
