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
    /// How far the shoulders are turned to the left of the hips, radians.
    pub twist: f32,
}

/// Length of one step.
pub const STRIDE: f32 = 4.2;
const HANG: Vec3 = Vec3::new(1.4, 3.5, 2.0);

impl Default for Pose {
    fn default() -> Self {
        Self { at: Vec3::ZERO, heading: 0.0, steps: 0.0, fists: Self::hanging(0.0), bow: 0.35, roar: 0.0, twist: 0.0 }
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

/// A muscle from `a` to `b`: thin where it is tied on, `r` thick in its belly, which lies `out`
/// from the straight line and a little nearer to `a`.
fn muscle(out: &mut Vec<Bone>, a: Vec3, b: Vec3, r: f32, off: Vec3) {
    let mid = a.lerp(b, 0.42) + off;
    let mut half = |a, b, ra, rb| out.push(Bone { a, b, ra, rb, hide: Hide::Plates, solid: false });
    half(a, mid, r * 0.45, r);
    half(mid, b, r, r * 0.30);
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
        let mut out = Vec::with_capacity(160);
        let mut flesh = Vec::with_capacity(90);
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
        // it falls onto each new foot and has to push itself up again
        let bob = -((self.steps - 0.09) * std::f32::consts::TAU).cos() * 0.24;
        let sway = (self.steps * std::f32::consts::PI).sin();
        let hips = Vec3::new(0.0, sway * 0.42, 5.0 + bob - self.bow * 0.7);
        let lean = Quat::from_rotation_z(self.twist) * Quat::from_rotation_y(self.bow) * Quat::from_rotation_x(-sway * 0.09);
        let spine = |v: Vec3| world(hips + lean * v);
        let (pelvis, belly, chest) = (world(hips), spine(Vec3::new(0.25, 0.0, 1.9)), spine(Vec3::new(0.1, 0.0, 4.2)));
        bone(pelvis, belly, 1.35, 1.35, Hide::Plates, true);
        bone(belly, chest, 1.35, 1.75, Hide::Plates, true);
        for side in [-1.0f32, 1.0] {
            let q = |x: f32, y: f32, z: f32| spine(Vec3::new(x, y * side, z));
            // chest, neck to shoulder, the broad back and the belly in bands
            muscle(&mut flesh, q(1.25, 0.25, 3.9), q(0.8, 2.1, 4.35), 0.78, spine(Vec3::X * 0.45) - spine(Vec3::ZERO));
            muscle(&mut flesh, q(0.3, 0.5, 5.7), q(0.0, 2.3, 4.7), 0.62, Vec3::Z * 0.25);
            muscle(&mut flesh, q(-0.5, 1.9, 4.0), q(-0.7, 0.6, 0.6), 0.85, spine(Vec3::new(-0.3, 0.55 * side, 0.0)) - spine(Vec3::ZERO));
            muscle(&mut flesh, q(0.4, 1.55, 3.2), q(0.7, 1.1, 0.2), 0.45, spine(Vec3::Y * 0.2 * side) - spine(Vec3::ZERO));
            for k in 0..3 {
                let z = 0.75 + 0.72 * k as f32;
                flesh.push(Bone { a: q(1.32, 0.22, z), b: q(1.18, 0.72, z + 0.05), ra: 0.36, rb: 0.28, hide: Hide::Plates, solid: false });
            }
            // the shoulder blade's edge
            muscle(&mut flesh, q(-1.45, 0.45, 3.4), q(-0.9, 1.9, 4.6), 0.45, Vec3::ZERO);
        }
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
            bone(hip, knee, 0.86, 0.56, Hide::Plates, true);
            bone(knee, ankle, 0.58, 0.42, Hide::Plates, true);
            let fore = turn * Vec3::X;
            let (thigh, shin) = ((knee - hip).normalize_or(Vec3::NEG_Z), (ankle - knee).normalize_or(Vec3::NEG_Z));
            let (front, back) = (fore - thigh * fore.dot(thigh), -(fore - shin * fore.dot(shin)));
            // a loaded leg is tense: it stands while the other one swings
            let tense = 1.0 + 0.16 * (1.0 - swing) + 0.22 * (1.0 - thigh.dot(shin));
            let wide = turn * Vec3::Y * side;
            muscle(&mut flesh, hip + front * 0.45 + wide * 0.35, knee + front * 0.35, 0.62 * tense, front * 0.22 + wide * 0.18);
            muscle(&mut flesh, hip + front * 0.35 - wide * 0.35, knee + front * 0.30 - wide * 0.15, 0.50 * tense, front * 0.15 - wide * 0.12);
            muscle(&mut flesh, hip - front * 0.65, knee - front * 0.35, 0.58, -front * 0.30);
            muscle(&mut flesh, hip - front * 0.5 + wide * 0.3 + Vec3::Z * 0.5, hip - front * 0.6 - Vec3::Z * 0.9, 0.85, -front * 0.25);
            muscle(&mut flesh, knee + back * 0.25, ankle + back * 0.35, 0.52 * tense, back * 0.36);
            flesh.push(Bone { a: knee + front * 0.42 + Vec3::Z * 0.2, b: knee + front * 0.38 - Vec3::Z * 0.3, ra: 0.34, rb: 0.24, hide: Hide::Horn, solid: false });
            // heel, three toes that spread under the weight, claws
            let roll = turn * Quat::from_rotation_y(0.7 * (swing * std::f32::consts::PI).sin());
            let toe = roll * Vec3::new(1.15, side * 0.1, -0.42);
            bone(ankle, ankle + toe, 0.55, 0.46, Hide::Plates, true);
            flesh.push(Bone { a: ankle, b: ankle + roll * Vec3::new(-0.55, 0.0, -0.45), ra: 0.45, rb: 0.33, hide: Hide::Plates, solid: false });
            for k in -1..=1 {
                let k = k as f32;
                let (a, b) = (ankle + roll * Vec3::new(0.85, k * 0.42, -0.42), ankle + roll * Vec3::new(1.75, k * (0.72 + 0.1 * (1.0 - swing)), -0.50));
                flesh.push(Bone { a, b, ra: 0.36, rb: 0.27, hide: Hide::Plates, solid: false });
                flesh.push(Bone { a: b, b: b + roll * Vec3::new(0.52, k * 0.14, -0.16), ra: 0.20, rb: 0.03, hide: Hide::Horn, solid: false });
            }
            // arms as long as it is tall
            let raised = ((fist.z - 6.0) / 5.0).clamp(0.0, 1.0);
            let shoulder = spine(Vec3::new(0.2, side * (2.05 - 0.25 * raised), 4.3 + 0.55 * raised));
            let (elbow, wrist) = bend(shoulder, world(fist), [3.3, 3.4], turn * Vec3::new(-0.7, side * 0.9, 0.1));
            bone(shoulder, elbow, 0.78, 0.52, Hide::Plates, true);
            bone(elbow, wrist, 0.56, 0.46, Hide::Plates, true);
            let way = (wrist - elbow).normalize_or(Vec3::NEG_Z);
            let upper = (elbow - shoulder).normalize_or(Vec3::NEG_Z);
            // which way the elbow folds, and how far
            let fold = (way - upper * way.dot(upper)).normalize_or(turn * Vec3::X);
            let flex = 0.5 - 0.5 * upper.dot(way);
            let across = upper.cross(fold);
            muscle(&mut flesh, shoulder + Vec3::Z * 0.35, shoulder + upper * 1.75 + across * 0.05, 0.92, Vec3::ZERO);
            muscle(&mut flesh, shoulder + upper * 0.6 + fold * 0.3, elbow + way * 0.35 + fold * 0.1, 0.46 + 0.30 * flex, fold * (0.38 + 0.2 * flex));
            muscle(&mut flesh, shoulder + upper * 0.4 - fold * 0.35, elbow - fold * 0.22, 0.60 - 0.14 * flex, -fold * 0.34);
            let roll = way.cross(across).normalize_or(fold);
            muscle(&mut flesh, elbow - upper * 0.5 + across * 0.35, wrist + across * 0.1, 0.52, across * 0.26);
            muscle(&mut flesh, elbow - across * 0.3, wrist - across * 0.1, 0.54, -across * 0.22 + roll * 0.12);
            // a fist: palm, four rolled fingers, a thumb across them
            bone(wrist, wrist + way * 0.75, 0.62, 0.78, Hide::Plates, true);
            for k in 0..4 {
                let y = (k as f32 - 1.5) * 0.44;
                let knuckle = wrist + way * 1.15 + across * y - roll * 0.35;
                let middle = knuckle + way * 0.38 + roll * 0.45;
                flesh.push(Bone { a: knuckle, b: middle, ra: 0.33, rb: 0.29, hide: Hide::Plates, solid: false });
                flesh.push(Bone { a: middle, b: middle - way * 0.45 + roll * 0.38, ra: 0.29, rb: 0.25, hide: Hide::Plates, solid: false });
                flesh.push(Bone { a: knuckle - way * 0.05 - roll * 0.12, b: knuckle + way * 0.10 - roll * 0.30, ra: 0.23, rb: 0.10, hide: Hide::Horn, solid: false });
            }
            let thumb = wrist + way * 0.55 + across * 0.75 + roll * 0.3;
            flesh.push(Bone { a: wrist + across * 0.4, b: thumb, ra: 0.36, rb: 0.32, hide: Hide::Plates, solid: false });
            flesh.push(Bone { a: thumb, b: thumb + way * 0.45 - across * 0.45 + roll * 0.45, ra: 0.32, rb: 0.24, hide: Hide::Plates, solid: false });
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
        out.extend(flesh);
        out
    }
}

/// The giant's bones as limbs in a [`Wreck`].
#[derive(Debug)]
pub struct Grip(Vec<usize>);

fn limbs(bones: &[Bone]) -> impl Iterator<Item = Limb> + '_ {
    bones.iter().filter(|b| b.solid).map(|b| Limb { a: b.a, b: b.b, radius: (b.ra + b.rb) * 0.62 })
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
    // it throws its weight from foot to foot, so it surges and slows
    let steps = walk / STRIDE;
    let steps = steps - 0.05 * ((steps - 0.2) * std::f32::consts::TAU).sin() - 0.05 * (0.2 * std::f32::consts::TAU).sin();
    let walk = steps * STRIDE;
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
    // shoulders lead the arms: they turn away first, then whip round
    p.twist = 0.10 * (steps * std::f32::consts::PI).sin() - 0.45 * up * (1.0 - down) + 0.35 * down * (1.0 - back) + 0.75 * wind * (1.0 - through) - 0.65 * through * (1.0 - rest);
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
