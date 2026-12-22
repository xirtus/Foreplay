// SPDX-License-Identifier: MPL-2.0
//! Big Crush: a giant of our own, fourteen metres of plated hide with a glowing heart. It is a
//! list of thick bones, which are its picture and its push on the world at once.

use crate::wreck::{Limb, Wreck};
use bevy_math::{Quat, Vec2, Vec3};

/// What a bone is covered with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hide {
    #[default]
    Plates,
    Horn,
    Glow,
}

/// A round cone from `a` to `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bone {
    pub a: Vec3,
    pub b: Vec3,
    pub ra: f32,
    pub rb: f32,
    pub hide: Hide,
    /// Whether it pushes buildings about.
    pub solid: bool,
}

/// What the body is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Under the hips, on the ground.
    pub at: Vec3,
    /// Way it faces, radians from +X.
    pub heading: f32,
    /// Steps taken; whole numbers have both feet down.
    pub steps: f32,
    /// Right and left fists, relative to `at`: ahead, to its left, up.
    pub fists: [Vec3; 2],
    /// How far it bends forward, radians.
    pub bow: f32,
    /// How wide the jaw is open, 0 to 1.
    pub roar: f32,
}

/// Length of one step.
pub const STRIDE: f32 = 4.2;
const HANG: Vec3 = Vec3::new(1.4, 3.3, 2.0);

impl Default for Pose {
    fn default() -> Self {
        Self { at: Vec3::ZERO, heading: 0.0, steps: 0.0, fists: Self::hanging(0.0), bow: 0.35, roar: 0.0 }
    }
}

/// The joint between two bones of length `l`, bent towards `pole`; the end comes back within reach.
fn bend(from: Vec3, to: Vec3, l: [f32; 2], pole: Vec3) -> (Vec3, Vec3) {
    let reach = (to - from).length().clamp((l[0] - l[1]).abs() + 0.05, l[0] + l[1] - 0.02);
    let way = (to - from).normalize_or(Vec3::NEG_Z);
    let end = from + way * reach;
    let along = (l[0] * l[0] - l[1] * l[1] + reach * reach) / (2.0 * reach);
    let side = (pole - way * pole.dot(way)).normalize_or(Vec3::Y);
    (from + way * along + side * (l[0] * l[0] - along * along).max(0.0).sqrt(), end)
}

impl Pose {
    /// Fists swinging along with the steps.
    #[must_use]
    pub fn hanging(steps: f32) -> [Vec3; 2] {
        let s = (steps * std::f32::consts::PI).sin() * 1.3;
        [HANG * Vec3::new(1.0, -1.0, 1.0) + Vec3::X * s, HANG - Vec3::X * s]
    }

    /// The body in this pose, standing on `ground`. Bones keep their number and their length.
    #[must_use]
    pub fn bones(&self, ground: impl Fn(Vec2) -> f32) -> Vec<Bone> {
        let turn = Quat::from_rotation_z(self.heading);
        let world = |v: Vec3| self.at + turn * v;
        let mut out = Vec::with_capacity(40);
        let mut bone = |a: Vec3, b: Vec3, ra: f32, rb: f32, hide: Hide, solid: bool| out.push(Bone { a, b, ra, rb, hide, solid });
        // feet: each stands for one step and swings for the next
        let foot = |side: f32, shift: f32| {
            let s = self.steps + shift;
            let whole = (s * 0.5).floor();
            let t = (s * 0.5 - whole) * 2.0;
            let swing = (t - 1.0).clamp(0.0, 1.0);
            let ease = swing * swing * (3.0 - 2.0 * swing);
            let x = (whole * 2.0 + 0.5 + 2.0 * ease - s) * STRIDE;
            let p = world(Vec3::new(x, side * 1.55, 0.0));
            (Vec3::new(p.x, p.y, ground(p.truncate()) + (swing * std::f32::consts::PI).sin() * 1.3), swing)
        };
        let bob = (self.steps * std::f32::consts::TAU).cos() * 0.14;
        let sway = (self.steps * std::f32::consts::PI).sin();
        let hips = Vec3::new(0.0, sway * 0.25, 5.0 + bob - self.bow * 0.7);
        let lean = Quat::from_rotation_y(self.bow) * Quat::from_rotation_x(-sway * 0.05);
        let spine = |v: Vec3| world(hips + lean * v);
        let (pelvis, belly, chest) = (world(hips), spine(Vec3::new(0.25, 0.0, 1.9)), spine(Vec3::new(0.1, 0.0, 4.2)));
        bone(pelvis, belly, 1.45, 1.75, Hide::Plates, true);
        bone(belly, chest, 1.75, 2.0, Hide::Plates, true);
        bone(spine(Vec3::new(1.55, 0.0, 3.1)), spine(Vec3::new(1.5, 0.0, 3.5)), 0.62, 0.55, Hide::Glow, false);
        // a ridge of plates down the back
        for k in 0..5 {
            let z = 0.6 + k as f32 * 1.05;
            let tall = 1.0 + 0.5 * (k as f32 - 2.4).abs().mul_add(-0.5, 1.0);
            bone(spine(Vec3::new(-1.2, 0.0, z)), spine(Vec3::new(-2.3 - tall, 0.0, z + 1.0)), 0.62, 0.06, Hide::Horn, false);
        }
        // head low between the shoulders, with curled horns
        let nod = Quat::from_rotation_y(-self.bow * 0.75 - 0.25 * self.roar);
        let neck = Vec3::new(0.9, 0.0, 5.5);
        let head = |v: Vec3| spine(neck + nod * v);
        bone(chest, head(Vec3::ZERO), 1.35, 1.05, Hide::Plates, true);
        bone(head(Vec3::new(0.2, 0.0, 0.35)), head(Vec3::new(1.9, 0.0, 0.2)), 1.05, 0.62, Hide::Plates, true);
        let jaw = Quat::from_rotation_y(0.15 + 0.6 * self.roar);
        bone(head(Vec3::new(0.3, 0.0, -0.45)), head(Vec3::new(0.3, 0.0, -0.45) + jaw * Vec3::new(1.55, 0.0, 0.0)), 0.6, 0.42, Hide::Plates, false);
        for side in [-1.0, 1.0] {
            let h = |x: f32, y: f32, z: f32| head(Vec3::new(x, y * side, z));
            bone(h(1.25, 0.62, 0.72), h(1.38, 0.68, 0.70), 0.17, 0.15, Hide::Glow, false);
            let curl = [h(0.2, 0.75, 1.0), h(-0.7, 1.55, 1.55), h(-1.3, 2.25, 0.9), h(-0.8, 2.6, 0.0), h(0.3, 2.55, -0.25)];
            for (k, c) in curl.windows(2).enumerate() {
                let r = |k: usize| 0.46 - 0.1 * k as f32;
                bone(c[0], c[1], r(k), r(k + 1), Hide::Horn, false);
            }
        }
        for (side, shift, fist) in [(-1.0, 0.0, self.fists[0]), (1.0, 1.0, self.fists[1])] {
            // legs
            let hip = world(hips + Vec3::new(0.0, side * 1.15, -0.2));
            let (sole, swing) = foot(side, shift);
            let (knee, ankle) = bend(hip, sole + Vec3::Z * 0.75, [2.55, 2.45], turn * Vec3::new(1.0, side * 0.25, 0.0));
            bone(hip, knee, 1.2, 0.85, Hide::Plates, true);
            bone(knee, ankle, 0.85, 0.68, Hide::Plates, true);
            let toe = turn * Quat::from_rotation_y(0.5 * (swing * std::f32::consts::PI).sin()) * Vec3::new(1.35, side * 0.15, -0.25);
            bone(ankle, ankle + toe, 0.72, 0.52, Hide::Plates, true);
            // arms as long as it is tall
            let shoulder = spine(Vec3::new(0.2, side * 2.05, 4.3));
            let (elbow, wrist) = bend(shoulder, world(fist), [3.3, 3.4], turn * Vec3::new(-0.7, side * 0.9, 0.1));
            bone(shoulder, elbow, 1.15, 0.78, Hide::Plates, true);
            bone(elbow, wrist, 0.82, 0.92, Hide::Plates, true);
            let way = (wrist - elbow).normalize_or(Vec3::NEG_Z);
            bone(wrist, wrist + way * 0.75, 1.08, 0.98, Hide::Plates, true);
            bone(elbow, elbow - way * 1.1 + turn * Vec3::new(-0.4, 0.0, 0.2), 0.42, 0.05, Hide::Horn, false);
        }
        // tail
        let mut last = spine(Vec3::new(-0.7, 0.0, -0.1));
        for k in 0..4 {
            let t = k as f32;
            let sweep = (self.steps * std::f32::consts::PI - t * 0.7).sin() * 0.35;
            let way = turn * Vec3::new(-1.0, sweep, [-0.65, -0.55, -0.15, 0.15][k]).normalize();
            let next = last + way * 1.75;
            let r = |t: f32| 1.05 - 0.24 * t;
            bone(last, next, r(t), r(t + 1.0), Hide::Plates, true);
            last = next;
        }
        out
    }
}

/// The giant's bones as limbs in a [`Wreck`].
#[derive(Debug)]
pub struct Grip(Vec<usize>);

fn limbs(bones: &[Bone]) -> impl Iterator<Item = Limb> + '_ {
    bones.iter().filter(|b| b.solid).map(|b| Limb { a: b.a, b: b.b, radius: (b.ra + b.rb) * 0.5 })
}

impl Grip {
    pub fn new(w: &mut Wreck, bones: &[Bone]) -> Self {
        Self(limbs(bones).map(|l| w.add_limb(l)).collect())
    }

    pub fn follow(&self, w: &mut Wreck, bones: &[Bone]) {
        for (&n, l) in self.0.iter().zip(limbs(bones)) {
            w.move_limb(n, l.a, l.b);
        }
    }
}

fn ease(a: f32, b: f32, t: f32) -> f32 {
    let t = ((t - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A visit: it walks up to a building from its left side (-X), brings a fist down on the roof,
/// sweeps the other arm through what is left and walks on. `side` is where the left wall is, `y`
/// the line it walks on, `top` the ridge.
#[must_use]
pub fn visit(t: f32, side: f32, y: f32, top: f32) -> Pose {
    let start = side - 13.0;
    let walk = ease(0.0, 2.6, t) * 9.4 + ease(6.2, 9.4, t) * 9.0;
    let steps = walk / STRIDE;
    let mut p = Pose { at: Vec3::new(start + walk, y, 0.0), steps, fists: Pose::hanging(steps), ..Default::default() };
    let up = ease(2.2, 3.3, t);
    let down = ((t - 3.45) / 0.34).clamp(0.0, 1.0).powi(2);
    let back = ease(4.4, 5.4, t);
    let high = Vec3::new(1.5, -2.6, top + 4.5);
    let low = Vec3::new(6.9, -1.6, (top - 6.2).max(1.0));
    let own = p.fists[0];
    p.fists[0] = own.lerp(high, up).lerp(low, down).lerp(own, back);
    let wind = ease(4.2, 4.9, t);
    let through = ((t - 4.9) / 0.55).clamp(0.0, 1.0);
    let rest = ease(5.8, 6.8, t);
    let own = p.fists[1];
    let a = 2.2 - 2.6 * through * through * (3.0 - 2.0 * through);
    let round = Vec3::new(a.cos() * 6.2, a.sin() * 6.2, (top * 0.55).max(3.0));
    p.fists[1] = own.lerp(round, wind).lerp(own, rest);
    p.bow = 0.35 - 0.3 * up + 0.62 * down - 0.3 * back;
    p.roar = up * (1.0 - down * 0.6) * (1.0 - back) + ease(7.0, 7.6, t) * (1.0 - ease(8.6, 9.2, t));
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bones_keep_their_length() {
        let first = visit(0.0, 0.0, 0.0, 8.0).bones(|_| 0.0);
        for k in 0..200 {
            let now = visit(k as f32 * 0.05, 0.0, 0.0, 8.0).bones(|_| 0.0);
            assert_eq!(first.len(), now.len());
            for (i, (a, b)) in first.iter().zip(&now).enumerate().filter(|(_, (a, _))| a.solid) {
                let (la, lb) = ((a.b - a.a).length(), (b.b - b.a).length());
                // the neck gives a little with the nod
                assert!((la - lb).abs() < 0.02 * la.max(1.0), "bone {i} was {la} m, is {lb} m at step {k}");
            }
        }
    }
}
