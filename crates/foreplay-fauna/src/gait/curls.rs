//! Curled up asleep: how a fox, a wolf or a cat makes itself round.
//!
//! By eye, from photographs of sleeping red foxes and cats on iNaturalist
//! (observations 99270068, 108198141 and 19806750 are foxes, 231311759 a cat):
//! the nose comes round to the hind feet or the root of the tail, the back is the
//! outside of the ring, the rump lies over on the outer hip, the feet are inside,
//! and the tail goes on round the front to the face. How long it takes is a guess.

use super::{Joint, Walker, ease};
use crate::plan::bone;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Seconds to curl up, for a hip 0.62 m high. (A guess.)
const TAKES: f32 = 1.8;
/// Every bone of the back, from the loin: whose child it is, how far round it turns, how far
/// it lies over on its outer side, and how far its nose end points down if that is
/// set by the ring and not by how it lay before.
const RING: [(usize, usize, f32, f32, Option<f32>); 6] = [
    (bone::LOIN, bone::LOIN, 0.0, 0.40, None),
    (bone::PELVIS, bone::LOIN, -0.95, 0.60, None),
    (bone::CHEST, bone::LOIN, 0.85, 0.20, None),
    (bone::NECK, bone::CHEST, 1.65, 0.15, Some(0.45)),
    (bone::NAPE, bone::NECK, 2.30, 0.10, Some(0.45)),
    (bone::HEAD, bone::NAPE, 3.05, 0.10, Some(0.10)),
];

impl Walker {
    /// Let it curl up where it lies, or lie as before. Only dogs and the smaller cats do:
    /// false for all others. It uncurls by itself before it gets up.
    pub fn curl_up(&mut self, curls: bool) -> bool {
        // Lions and tigers sleep stretched out on their sides.
        self.curls = curls && self.seat.is_some() && !matches!(self.plan.name, "lion" | "lioness" | "tiger");
        self.curls == curls
    }

    /// 0 as it lay down, 1 curled up.
    pub fn curled(&self) -> f32 {
        self.ring.0
    }

    /// Put it down where it has been asleep for a while.
    pub fn asleep(&mut self) {
        self.settle();
        if self.curl_up(true) {
            self.ring = (1.0, 0.0);
        }
    }

    pub(super) fn curls(&mut self, dt: f32, hurry: f32) {
        let to = if self.curls && self.rests && self.rest.ends == [1.0; 2] { 1.0 } else { 0.0 };
        let (x, v) = &mut self.ring;
        if *x == to && *v == 0.0 {
            return;
        }
        // A spring that never swings past.
        let quick = 5.8 / TAKES * (0.62 / self.plan.hip).sqrt() * (1.0 + 1.5 * hurry * (1.0 - to));
        *v += ((to - *x) * quick * quick - 2.0 * quick * *v) * dt;
        *x += *v * dt;
        if (*x - to).abs() < 1e-3 && v.abs() < 1e-3 {
            (*x, *v) = (to, 0.0);
        }
    }

    /// How far its eyes are shut: curled up it sleeps, and it shuts them to lick and
    /// wipe its face. Only a face with lids that move shows it.
    pub(super) fn shuts(&self) -> f32 {
        let sleeps = ease(((self.ring.0 - 0.6) / 0.35).clamp(0.0, 1.0));
        // A little further than they are apart, for skin that gives.
        1.15 * sleeps.max(0.85 * ease(self.wash.up.part))
    }

    /// Which way round: 1 to its left, -1 to its right.
    fn round(&self) -> f32 {
        if self.plan.seed % 2 == 0 { 1.0 } else { -1.0 }
    }

    /// How far a leg turns with the end of the back it hangs from, and how far its feet go
    /// over to the inside.
    pub(super) fn folds_in(&self, front: bool) -> (f32, f32) {
        let part = self.ring.0;
        (RING[if front { 2 } else { 1 }].2 * self.round() * part, self.round() * part)
    }

    /// The back, the neck and the head of one that lies, bent into a ring.
    pub(super) fn rings(&self, pose: &mut [Joint]) {
        let (b, part, side) = (&self.plan.bones, self.ring.0, self.round());
        // The lowest flesh of a part of the trunk: where it is.
        let low = |pose: &[Joint], of: &[usize]| {
            let at = |k: usize, p: Vec3| pose[k].1 + pose[k].0 * (p - b[k].head);
            let flesh = self.plan.flesh.iter().filter(|f| of.contains(&f.bone));
            let balls = flesh.flat_map(|f| [at(f.bone, f.a) - Vec3::Y * f.ra, at(f.bone, f.b) - Vec3::Y * f.rb]);
            balls.min_by(|a, b| a.y.total_cmp(&b.y)).unwrap_or(self.at)
        };
        const TRUNK: [usize; 3] = [bone::LOIN, bone::PELVIS, bone::CHEST];
        let was = low(pose, &TRUNK).y;
        let face = Quat::from_rotation_y(self.yaw);
        for (k, up, round, over, down) in RING {
            let own = face.inverse() * pose[k].0;
            let bone = b[k].tail - b[k].head;
            let lies = match down {
                // Out of the slope it has as it stands.
                Some(down) => Quat::from_rotation_x(bone.y.atan2(bone.z) + down),
                None => own,
            };
            let lies = Quat::from_rotation_z(side * over) * lies;
            pose[k].0 = face * Quat::from_rotation_y(side * round * part) * own.slerp(lies, part);
            if k != up {
                pose[k].1 = pose[up].1 + pose[up].0 * (b[k].head - b[up].head);
            }
            if k == bone::CHEST {
                // It rolls over on the ground, and lies on it with both ends.
                let (fore, hind) = (low(pose, &[bone::CHEST]), low(pose, &[bone::PELVIS]));
                let way = hind - fore;
                let tips = Quat::from_axis_angle(way.with_y(0.0).cross(Vec3::Y).normalize_or(Vec3::X), -way.y.atan2(way.with_y(0.0).length()) * part);
                for k in TRUNK {
                    pose[k] = (tips * pose[k].0, fore + tips * (pose[k].1 - fore));
                }
                let sinks = was - low(pose, &TRUNK).y;
                for k in TRUNK {
                    pose[k].1.y += sinks;
                }
            }
        }
    }

    /// The tail goes on round, along the ground, to the face.
    pub(super) fn wraps(&self, pose: &mut [Joint], id: usize, step: usize, count: usize) {
        let (b, part) = (&self.plan.bones, ease(self.ring.0));
        let (turn, at) = pose[id];
        let bone = b[id].tail - b[id].head;
        let now = turn * bone;
        // How far round from straight behind it is to lie, seen from above, and how far
        // it is by now, which the bone before it says within half a turn.
        let on = |step: usize| {
            let on = if count == 0 { 1.35 } else { 0.35 + 1.75 * step as f32 / count as f32 };
            (RING[1].2 - on) * self.round()
        };
        let before = part * if step == 0 { RING[1].2 * self.round() } else { on(step - 1) };
        let from = now.x.atan2(now.z) - self.yaw - PI - before;
        let from = before + (from + PI).rem_euclid(TAU) - PI;
        let off = on(step) - from;
        let turn = Quat::from_rotation_y(off * part) * turn;
        pose[id].0 = self.laid(id, turn, at, part);
    }

    /// As it lies down its tail comes up behind it in time, and then lies on the ground.
    pub(super) fn trails(&self, pose: &mut [Joint], id: usize) {
        let (turn, at) = pose[id];
        pose[id].0 = self.laid(id, turn, at, ease((2.5 * self.down()).min(1.0)));
    }

    /// A bone of the tail that starts at `at`, `part` of the way down on the ground.
    fn laid(&self, id: usize, turn: Quat, at: Vec3, part: f32) -> Quat {
        let (b, h) = (self.plan.bones[id], self.plan.hip);
        let bone = b.tail - b.head;
        let long = bone.length();
        let face = Quat::from_rotation_y(self.yaw);
        let now = turn * bone;
        let thick = if self.plan.tail_bones().is_empty() { 0.10 } else { 0.045 };
        let floor = self.at.y - self.pitch.tan() * (at + now - self.at).dot(face * Vec3::Z) + thick * h;
        // It slopes no more than this on its way there.
        let high = now.y + ((floor - at.y).clamp(-0.6 * long, 0.6 * long) - now.y) * part;
        // One that hangs straight down goes out behind.
        let level = now.with_y(0.0) + face * Vec3::NEG_Z * 0.9 * long * part * (now.y / long).powi(2);
        let level = level.normalize_or(face * Vec3::NEG_Z) * (long * long - high * high).max(0.0).sqrt();
        Quat::from_rotation_arc(now / long, (level + Vec3::Y * high) / long) * turn
    }
}
