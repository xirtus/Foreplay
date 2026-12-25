// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Single fingers: where the joints of a hand are, and how each finger bends
//! so that its tip lies where it is to.
//!
//! Everything is in the hand's own axes from the wrist: X along the fingers
//! (left hand; the right hand's point to -X), Y out of the back of the hand,
//! Z along the knuckles to the thumb.

use bevy_math::{Quat, Vec3};

/// How a finger is bent, radians: aside towards the thumb, knuckle, middle
/// joint, end joint. For the thumb: under the palm, across it, and its last
/// two joints.
pub type Bend = [f32; 4];

/// Three joints and the pad at the end.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Finger {
    pub joints: [Vec3; 3],
    pub pad: Vec3,
}

/// One hand, thumb first.
#[derive(Clone, Debug, PartialEq)]
pub struct HandShape {
    /// 1 left, -1 right.
    pub side: f32,
    /// From the hand's own axes to those of the wrist joint at rest.
    pub own: Quat,
    pub fingers: [Finger; 5],
    /// How far each finger is bent already, in the joints above.
    pub rest: [Bend; 5],
}

/// What each joint allows.
const LEAST: [Bend; 2] = [[-0.70, -0.75, -0.25, -0.35], [-0.32, -0.40, 0.03, -0.10]];
const MOST: [Bend; 2] = [[1.25, 0.75, 1.10, 1.20], [0.32, 1.50, 1.75, 1.10]];

/// Where a fingertip is to be, seen from the wrist in the hand's own axes.
#[derive(Clone, Copy, Debug)]
pub struct Tip {
    pub at: Vec3,
    /// How it likes to be bent meanwhile.
    pub like: Bend,
}

impl HandShape {
    /// An average hand, `size` 1 for somebody of 1.75 m.
    #[must_use]
    pub fn plain(side: f32, size: f32) -> Self {
        // Knuckle ahead, out of the back, towards the thumb; three lengths.
        const HAND: [[f32; 6]; 4] = [
            [0.092, 0.0, 0.028, 0.043, 0.025, 0.021],
            [0.094, 0.002, 0.006, 0.047, 0.029, 0.022],
            [0.088, 0.0, -0.015, 0.043, 0.027, 0.022],
            [0.080, -0.004, -0.034, 0.034, 0.020, 0.020],
        ];
        let p = |x: f32, y: f32, z: f32| Vec3::new(x * side, y, z) * size;
        let mut fingers = [Finger {
            joints: [p(0.022, -0.012, 0.026), p(0.056, -0.022, 0.052), p(0.083, -0.026, 0.068)],
            pad: p(0.104, -0.034, 0.080),
        }; 5];
        for (f, [x, y, z, a, b, c]) in fingers[1..].iter_mut().zip(HAND) {
            f.joints = [p(x, y, z), p(x + a, y, z), p(x + a + b, y, z)];
            f.pad = p(x + a + b + c, y - 0.007, z);
        }
        Self { side, own: Quat::IDENTITY, fingers, rest: [[0.0; 4]; 5] }
    }

    /// Reads off how the four fingers lie bent in their joints, so that 0 is
    /// a straight finger. For measured hands.
    #[must_use]
    pub fn rested(mut self) -> Self {
        for (f, rest) in self.fingers.iter().zip(&mut self.rest).skip(1) {
            let down = |a: Vec3, b: Vec3| (a.y - b.y).atan2((b.x - a.x) * self.side);
            let [a, b, c] = f.joints;
            let (first, mid) = (down(a, b), down(b, c));
            // The end of a finger bends about as the joint before it.
            *rest = [0.0, first, mid - first, 0.6 * (mid - first)];
        }
        self
    }

    /// The turn of each bone of a finger against the one before it.
    #[must_use]
    pub fn turns(&self, finger: usize, b: Bend) -> [Quat; 3] {
        let (s, rest) = (self.side, self.rest[finger]);
        let b: Bend = std::array::from_fn(|i| b[i] - rest[i]);
        if finger == 0 {
            let bend = |a: f32| Quat::from_rotation_y(a * s);
            [Quat::from_rotation_x(b[0]) * bend(b[1]), bend(b[2]), bend(b[3])]
        } else {
            let bend = |a: f32| Quat::from_rotation_z(-a * s);
            [Quat::from_rotation_y(-b[0] * s) * bend(b[1]), bend(b[2]), bend(b[3])]
        }
    }

    /// Joints and pad of a bent finger.
    #[must_use]
    pub fn chain(&self, finger: usize, b: Bend) -> [Vec3; 4] {
        let f = &self.fingers[finger];
        let [a, m, e] = self.turns(finger, b);
        let (m, e) = (a * m, a * m * e);
        let second = f.joints[0] + a * (f.joints[1] - f.joints[0]);
        let third = second + m * (f.joints[2] - f.joints[1]);
        [f.joints[0], second, third, third + e * (f.pad - f.joints[2])]
    }

    #[must_use]
    pub fn pad(&self, finger: usize, b: Bend) -> Vec3 {
        self.chain(finger, b)[3]
    }

    /// Bends a finger until its pad is at `tip`, or as near as its joints
    /// allow. Always the same answer for the same question, and a little
    /// change of the question is a little change of the answer.
    #[must_use]
    pub fn reach(&self, finger: usize, tip: Tip) -> Bend {
        let (least, most) = (LEAST[finger.min(1)], MOST[finger.min(1)]);
        let to = tip.at - self.fingers[finger].joints[0];
        // The last two joints bend together, as tendons have it, and they
        // alone make the finger longer or shorter.
        let end = |mid: f32| (tip.like[3] + 0.55 * (mid - tip.like[2])).clamp(least[3], most[3]);
        let rest = self.rest[finger];
        let out = |mid: f32| self.pad(finger, [rest[0], rest[1], mid, end(mid)]) - self.fingers[finger].joints[0];
        let (mut a, mut b) = (least[2], most[2]);
        for _ in 0..18 {
            let mid = 0.5 * (a + b);
            if out(mid).length_squared() > to.length_squared() {
                a = mid;
            } else {
                b = mid;
            }
        }
        let mid = 0.5 * (a + b);
        // The first joint then aims it.
        let (v, s) = (out(mid), self.side);
        let to = to.normalize_or_zero() * v.length();
        let turn = |x: f32, y: f32| y.atan2(x);
        let near = |a: f32| (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        let (aside, knuckle) = if finger == 0 {
            // Across the palm first, then under it.
            let r = v.x.hypot(v.z);
            let across = turn(v.x * s, v.z) - (to.x * s / r).clamp(-1.0, 1.0).acos();
            let across = across + rest[1];
            let across = across.clamp(least[1], most[1]);
            let w = Quat::from_rotation_y((across - rest[1]) * s) * v;
            (rest[0] + near(turn(to.y, to.z) - turn(w.y, w.z)), across)
        } else {
            let r = v.x.hypot(v.y);
            let down = (-to.y / r).clamp(-1.0, 1.0).asin() - turn(v.x * s, -v.y);
            let down = (down + rest[1]).clamp(least[1], most[1]);
            let w = Quat::from_rotation_z((rest[1] - down) * s) * v;
            // Straight down there is no aside.
            let far = to.x * to.x + to.z * to.z;
            let aside = near(turn(to.x * s, to.z) - turn(w.x * s, w.z));
            (rest[0] + aside * far / (far + 2.5e-5), down)
        };
        [aside.clamp(least[0], most[0]), knuckle, mid, end(mid)]
    }

    /// Moves the wrist until the fingers reach what they are to reach, each
    /// as far as it matters (0..1); not at all when they do already.
    #[must_use]
    pub fn settle(&self, from: Vec3, turn: Quat, tips: &[Option<Tip>; 5], matters: &[f32; 5]) -> Vec3 {
        let back = turn.inverse();
        let mut wrist = from;
        for round in 0..20 {
            // Those that only have a say fall silent at the end.
            let last = crate::limbs::ease((round as f32 - 8.0) / 8.0);
            let weight = |f: usize| matters[f] * (1.0 - last * (1.0 - crate::limbs::ease(2.0 * matters[f] - 0.6)));
            let (mut off, mut all) = (Vec3::ZERO, 0.0);
            for (f, tip) in tips.iter().enumerate().filter(|t| matters[t.0] > 0.0) {
                if let Some(tip) = tip {
                    let at = back * (tip.at - wrist);
                    let missing = at - self.pad(f, self.reach(f, Tip { at, ..*tip }));
                    off += turn * missing * weight(f);
                    all += weight(f);
                }
            }
            if off.length() < 1e-4 && round > 14 {
                break;
            }
            wrist += off * (1.3 / all.max(1.0));
        }
        from.lerp(wrist, matters.iter().copied().fold(0.0, f32::max).min(1.0))
    }

    /// How far a finger is from getting there.
    #[must_use]
    pub fn short(&self, finger: usize, wrist: Vec3, turn: Quat, tip: &Tip) -> f32 {
        let at = turn.inverse() * (tip.at - wrist);
        self.pad(finger, self.reach(finger, Tip { at, ..*tip })).distance(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tips_get_there_and_do_not_jump() {
        for side in [1.0, -1.0] {
            let hand = HandShape::plain(side, 1.0);
            for f in 0..5 {
                let like = if f == 0 { [0.35, -0.10, 0.50, 0.55] } else { [0.0, 0.5, 0.7, 0.35] };
                let mid = hand.pad(f, like);
                let mut last: Option<Bend> = None;
                for i in 0..=200 {
                    let a = i as f32 * 0.0314;
                    let at = mid + Vec3::new(0.012 * a.cos(), 0.008 * (2.0 * a).sin(), 0.010 * a.sin());
                    let b = hand.reach(f, Tip { at, like });
                    let off = hand.pad(f, b).distance(at);
                    assert!(off < 0.0025, "finger {f}: {off:.4} m off");
                    if let Some(l) = last.replace(b) {
                        let jump = (0..4).map(|k| (b[k] - l[k]).abs()).fold(0.0, f32::max);
                        assert!(jump < 0.10, "finger {f} jumps {jump:.2}");
                    }
                }
            }
        }
    }
}
