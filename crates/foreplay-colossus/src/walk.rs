// SPDX-License-Identifier: MPL-2.0
//! How a four-limbed giant walks: slowly, because of its size.
//!
//! Large animals walk at a speed of about a third of `sqrt(g * hip height)` (elephants: Froude
//! number 0.30 to 0.35, Ren and Hutchinson 2008), keep each foot down for about three quarters of
//! the stride and hardly bob. A planted foot never slides here: feet are placed on the world and
//! the body is carried over them.

use crate::skeleton::{Pose, Skeleton};
use crate::undertow::{Joints, Undertow};
use bevy_math::{Affine3A, Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Part of a stride that a foot is on the ground.
pub const DUTY: f32 = 0.72;
/// When in the stride each limb lands: left and right arm, left and right leg. Side after side,
/// hind foot first, as elephants and sea lions ashore do it.
const LANDS: [f32; 4] = [0.25, 0.75, 0.0, 0.5];

/// A walk along +X on `ground`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walk {
    /// Metres a second.
    pub speed: f32,
    /// Metres from one print of a foot to its next.
    pub stride: f32,
}

/// A foot that comes down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footfall {
    pub time: f32,
    pub at: Vec3,
    /// 0 and 1 arms, 2 and 3 legs.
    pub limb: usize,
}

impl Default for Walk {
    fn default() -> Self {
        Self::of_height(36.0, 36.0)
    }
}

/// How the body carries itself on top of its walk.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mood {
    /// Jaw open, 0 to 1.
    pub roar: f32,
    /// Head raised, radians.
    pub rear: f32,
    /// Head turned to its left, radians.
    pub glance: f32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Walk {
    /// The easy walk of an animal with shoulders `high` metres up.
    #[must_use]
    pub fn of_height(high: f32, stride: f32) -> Self {
        Self { speed: 0.33 * (9.81 * high.max(0.0)).sqrt(), stride }
    }

    /// Seconds for one stride.
    #[must_use]
    pub fn period(&self) -> f32 {
        self.stride / self.speed
    }

    /// Where limb `k` stands or swings at time `t`, seen from a limb whose rest is at `home`.
    /// Also how far through its swing it is, 0 while it stands, and how far through its stance.
    fn foot(&self, k: usize, home: Vec3, t: f32, ground: &impl Fn(f32, f32) -> f32) -> (Vec3, f32, f32) {
        let c = t / self.period() - LANDS[k];
        let (n, f) = (c.floor(), c - c.floor());
        let print = |n: f32| {
            let x = home.x + self.stride * (n + LANDS[k] + DUTY * 0.5);
            Vec3::new(x, ground(x, home.z), home.z)
        };
        if f < DUTY {
            return (print(n), 0.0, f / DUTY);
        }
        let s = (f - DUTY) / (1.0 - DUTY);
        let (a, b) = (print(n), print(n + 1.0));
        // peels off, hangs, and comes down hard
        let up = (PI * s.powf(0.80)).sin().max(0.0) * self.stride * 0.135;
        // hauled round in a slight arc outwards
        let out = (PI * s).sin() * self.stride * 0.05 * home.z.signum();
        (a.lerp(b, smooth(s)) + Vec3::new(0.0, up, out), s, 1.0)
    }

    /// Feet that come down from `from` to `to` seconds.
    #[must_use]
    pub fn footfalls(&self, u: &Undertow, from: f32, to: f32, ground: impl Fn(f32, f32) -> f32) -> Vec<Footfall> {
        let period = self.period();
        if !period.is_finite() || period <= 0.0 || !from.is_finite() || !to.is_finite() || to <= from {
            return Vec::new();
        }
        let homes = homes(&u.skeleton, &u.joints);
        let mut out = Vec::new();
        for (k, home) in homes.iter().enumerate() {
            let first = (from / period - LANDS[k]).ceil() as i32;
            let last = (to / period - LANDS[k]).ceil() as i32;
            for n in first..last {
                let time = (n as f32 + LANDS[k]) * period;
                let (at, _, _) = self.foot(k, *home, time + 1e-3, &ground);
                out.push(Footfall { time, at, limb: k });
            }
        }
        out.sort_by(|a, b| a.time.total_cmp(&b.time));
        out
    }

    /// The whole body at time `t`.
    #[must_use]
    pub fn pose(&self, u: &Undertow, t: f32, mood: Mood, ground: impl Fn(f32, f32) -> f32) -> Pose {
        let (s, j) = (&u.skeleton, &u.joints);
        let homes = homes(s, j);
        let c = t / self.period();
        let feet: [(Vec3, f32, f32); 4] = std::array::from_fn(|k| self.foot(k, homes[k], t, &ground));
        let mut p = Pose::rest(s);
        let x = self.stride * c;
        // weight comes down on a new foot: the body sinks after it and is pushed up again
        let sink = |k: usize| {
            let f = (c - LANDS[k]).rem_euclid(1.0) * self.period();
            -(f * 2.6).min(PI * 2.0).sin() * (-0.9 * f).exp()
        };
        let (front, rear) = (sink(0) + sink(1), sink(2) + sink(3));
        let level = 0.5 * (ground(x + 45.0, 0.0) + ground(x, 0.0));
        // the chest swings over the arm that carries it
        let lean = (TAU * (c - LANDS[0] - DUTY * 0.5)).cos();
        let hind = (TAU * (c - LANDS[2] - DUTY * 0.5)).cos();
        p.at = Vec3::new(x, level - 1.2 + 0.55 * rear, -1.3 * hind);
        let z = Quat::from_rotation_z;
        let y = Quat::from_rotation_y;
        let r = Quat::from_rotation_x;
        p.turn[j.hips] = r(0.045 * hind) * y(0.07 * (TAU * (c + 0.10)).sin()) * z(-0.012);
        for k in 0..3 {
            let lag = c - 0.05 * k as f32;
            p.turn[j.spine[k]] = y(-0.055 * (TAU * lag).cos()) * r(-0.035 * lean) * z(0.010 * front - 0.006 * rear + if k == 2 { 0.02 * (TAU * 2.0 * lag).sin() } else { 0.0 });
        }
        // the neck takes the sway out again, a little late; the head is heavy
        for k in 0..2 {
            p.turn[j.neck[k]] = y(0.075 * (TAU * (c - 0.12)).cos() + mood.glance * 0.3) * z(-0.030 * front + mood.rear * 0.36);
        }
        p.turn[j.head] = y(0.03 * (TAU * (c - 0.18)).cos() + mood.glance * 0.4) * r(0.05 * lean) * z(-0.03 * front + mood.rear * 0.20 + 0.10 * mood.roar);
        p.turn[j.jaw] = z(-0.05 - 0.55 * mood.roar - 0.02 * (front.max(0.0)));
        // the tail follows as a wave that runs to its tip
        for (k, tail) in j.tail.iter().enumerate() {
            let f = k as f32;
            p.turn[*tail] = y(0.085 * (TAU * (c - 0.10 - 0.085 * f)).sin()) * z(if k == 0 { 0.015 * rear } else { 0.0 });
        }
        let first = p.moves(s);
        for n in 0..2 {
            let a = &j.arm[n];
            // the blade slides under the hide after the hand
            let (hand, swing, stand) = feet[n];
            let reach = if swing > 0.0 { smooth(swing) * 2.0 - 1.0 } else { 1.0 - 2.0 * stand };
            let side = homes[n].z.signum();
            p.turn[a.blade] = z(0.13 * reach) * y(-0.05 * reach * side) * r(-0.06 * side * (swing * PI).sin());
            let at = first[s.joints[a.blade].parent.unwrap_or(0)] * joint(s, a.blade, p.turn[a.blade]);
            let roll = roll(swing, stand);
            let wrist = hand + Vec3::Y * (s.joints[a.hand].at.y + 3.4 * roll.max(0.0));
            limb(s, &mut p, &at, [a.upper, a.fore, a.hand], wrist, z(-roll));
            for f in &a.fingers {
                // fingers stay flat while the wrist lifts, and hang in the swing
                let hang = (PI * swing).sin();
                p.turn[f[0]] = z(roll * 0.95 - 0.35 * hang);
                p.turn[f[1]] = z(-0.45 * hang);
            }
            let l = &j.leg[n];
            let (foot, swing, stand) = feet[2 + n];
            let roll = self::roll(swing, stand);
            let ankle = foot + Vec3::Y * (s.joints[l.foot].at.y + 2.4 * roll.max(0.0));
            limb(s, &mut p, &first[j.hips], [l.thigh, l.shin, l.foot], ankle, z(-roll));
            for toe in l.toes {
                p.turn[toe] = z(roll * 0.95 - 0.35 * (PI * swing).sin());
            }
        }
        p
    }
}

/// How far the heel is off the ground, radians: it peels at the end of the stance and comes down
/// heel first.
fn roll(swing: f32, stand: f32) -> f32 {
    if swing > 0.0 { 0.75 * (1.0 - smooth(swing * 1.5)) - 0.16 * smooth((swing - 0.5) * 2.0) } else { 0.75 * smooth((stand - 0.72) / 0.28) - 0.16 * (1.0 - smooth(stand / 0.10)) }
}

fn homes(s: &Skeleton, j: &Joints) -> [Vec3; 4] {
    [j.arm[0].hand, j.arm[1].hand, j.leg[0].foot, j.leg[1].foot].map(|k| s.joints[k].at * Vec3::new(1.0, 0.0, 1.0))
}

fn joint(s: &Skeleton, k: usize, q: Quat) -> Affine3A {
    let at = s.joints[k].at;
    Affine3A::from_translation(at) * Affine3A::from_quat(q) * Affine3A::from_translation(-at)
}

/// Axes along `way`, with the third across the bend.
fn axes(way: Vec3, across: Vec3) -> Mat3 {
    let x = way.normalize_or(Vec3::NEG_Y);
    let z = (across - x * across.dot(x)).normalize_or(Vec3::Z);
    Mat3::from_cols(x, z.cross(x), z)
}

/// Bends a limb of two bones so that its end joint comes to `to`, folding the way it is folded at
/// rest, with the hand or foot turned by `lay` against the body at rest.
fn limb(s: &Skeleton, p: &mut Pose, carry: &Affine3A, k: [usize; 3], to: Vec3, lay: Quat) {
    let [a, b, c] = k.map(|k| s.joints[k].at);
    let from = carry.transform_point3(a);
    let turn = Quat::from_mat3a(&carry.matrix3);
    let (l1, l2) = ((b - a).length(), (c - b).length());
    let hi = (l1 + l2) * 0.999;
    if !hi.is_finite() || hi <= 0.0 {
        return;
    }
    let lo = ((l1 - l2).abs() + 0.1).min(hi);
    let gap = to - from;
    let far = gap.length().clamp(lo, hi);
    let way = gap.normalize_or(Vec3::NEG_Y);
    // the fold keeps to the side it has at rest, carried by the shoulder
    let rest_way = (c - a).normalize_or(Vec3::NEG_Y);
    let rest_side = (b - a) - rest_way * (b - a).dot(rest_way);
    let side = Quat::from_rotation_arc(turn * rest_way, way) * (turn * rest_side);
    let side = (side - way * side.dot(way)).normalize_or(Vec3::Z);
    let along = (l1 * l1 - l2 * l2 + far * far) / (2.0 * far);
    let elbow = from + way * along + side * (l1 * l1 - along * along).max(0.0).sqrt();
    let end = from + way * far;
    let (rest_across, across) = (rest_way.cross(rest_side), way.cross(side));
    let upper = Quat::from_mat3(&(axes(elbow - from, across) * axes(b - a, rest_across).transpose()));
    let fore = Quat::from_mat3(&(axes(end - elbow, across) * axes(c - b, rest_across).transpose()));
    p.turn[k[0]] = (turn.inverse() * upper).normalize();
    p.turn[k[1]] = (upper.inverse() * fore).normalize();
    p.turn[k[2]] = (fore.inverse() * lay).normalize();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrist(u: &Undertow, w: &Walk, t: f32, k: usize) -> Vec3 {
        let p = w.pose(u, t, Mood::default(), |_, _| 0.0);
        let m = p.moves(&u.skeleton);
        let j = [u.joints.arm[0].hand, u.joints.arm[1].hand, u.joints.leg[0].foot, u.joints.leg[1].foot][k];
        m[j].transform_point3(u.skeleton.joints[j].at)
    }

    #[test]
    fn standing_feet_do_not_slide_and_limbs_reach() {
        let (skeleton, joints) = Undertow::bones();
        let u = Undertow { skeleton, joints, parts: Vec::new() };
        let w = Walk::default();
        for (k, land) in LANDS.iter().enumerate() {
            let at = |f: f32| wrist(&u, &w, (3.0 + land + f) * w.period(), k);
            let first = at(0.12 * DUTY);
            for f in 1..60 {
                let now = at((0.12 + 0.58 * f as f32 / 60.0) * DUTY);
                assert!((now - first).length() < 0.02, "limb {k} slid {:?} at {f}", now - first);
            }
        }
    }

    #[test]
    fn nothing_jumps() {
        let (skeleton, joints) = Undertow::bones();
        let u = Undertow { skeleton, joints, parts: Vec::new() };
        let w = Walk::default();
        let at = |t: f32| {
            let m = w.pose(&u, t, Mood::default(), |_, _| 0.0).moves(&u.skeleton);
            u.skeleton.joints.iter().zip(&m).map(|(j, m)| m.transform_point3(j.at)).collect::<Vec<_>>()
        };
        let dt = 1.0 / 120.0;
        let mut worst = (0.0, String::new());
        for k in 0..1500 {
            let t = k as f32 * dt;
            for (i, (a, b)) in at(t).iter().zip(&at(t + dt)).enumerate() {
                let v = (*b - *a).length() / dt;
                if v > worst.0 {
                    worst = (v, format!("{} at {t:.2} s", u.skeleton.joints[i].name));
                }
            }
        }
        assert!(worst.0 < 60.0, "{:.0} m/s: {}", worst.0, worst.1);
    }

    #[test]
    fn a_hundred_metre_animal_takes_its_time() {
        let w = Walk::default();
        assert!((5.0..8.0).contains(&w.period()), "{} s a stride", w.period());
    }

    #[test]
    fn invalid_walk_parameters_do_not_panic_or_hang() {
        let neg = Walk::of_height(-5.0, 10.0);
        assert!(neg.speed.is_finite() && neg.speed == 0.0);
        let (skeleton, joints) = Undertow::bones();
        let u = Undertow { skeleton, joints, parts: Vec::new() };
        assert!(neg.footfalls(&u, 0.0, 10.0, |_, _| 0.0).is_empty());
        let w = Walk::default();
        assert!(w.footfalls(&u, f32::NAN, 10.0, |_, _| 0.0).is_empty());
        assert!(w.footfalls(&u, 0.0, f32::INFINITY, |_, _| 0.0).is_empty());
        assert!(w.footfalls(&u, 10.0, 5.0, |_, _| 0.0).is_empty());
    }
}
