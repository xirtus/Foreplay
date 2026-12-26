// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Getting up on two skis after a fall.
//!
//! As ski schools teach it: lie still a moment, bring both skis together under you and square to the
//! slope, so they do not run away; roll onto the hip that is up the hill; push off the snow with the
//! uphill hand, chest over the knees, until the weight is over the boots; stand up.
//!
//! The push from the hip to the feet is as filmed (see `WAY`). How long they lie and how fast the skis come round
//! before it is still a guess.

use crate::duo::{Build, Fingers};
use crate::limbs::{Aim, One, Trunk, basis};
use crate::own::{Style, Upper, smooth};
use crate::skeleton::Globals;
use crate::ski::{Pole, STACK, Ski, Skiing};
use crate::strides::{ANKLE, Carriage, Sole};
use bevy_math::{Mat3, Quat, Vec3};

/// When the skis lie right, when they sit on the hip, when they push, when they squat, when they stand.
const PARTS: [f32; 5] = [2.1, 2.5, 3.3, 3.9, 4.8];

/// A moment on the way: hips from between the boots (up the hill, over the snow, share of the size), bow of the back,
/// lean up the hill, how much the uphill hand is on the snow.
///
/// From sitting to standing it follows one filmed second, seen from the side, 60 pictures of it: they sit upright, 8
/// degrees back; the chest swings forward to 33 degrees in 0.7 s while the hips stay 0.55 m from the boots and
/// rise from 0.47 to 0.64 m over the ankles; only then do the hips come in over the boots, the chest still at 25 degrees.
const WAY: [(f32, [f32; 5]); 6] = [
    (2.1, [0.50, 0.17, 0.10, 0.30, 0.3]),
    (2.5, [0.50, 0.17, -0.10, 0.34, 1.0]),
    (2.95, [0.50, 0.36, 0.32, 0.22, 1.0]),
    (3.35, [0.44, 0.54, 0.58, 0.10, 0.9]),
    (3.9, [0.18, 0.67, 0.52, 0.00, 0.2]),
    (4.8, [-0.02, 0.80, 0.42, 0.00, 0.0]),
];

/// How fast hip, knee and ankle turn at most while they sort their skis out, radians per second. A guess.
const LEGS: [f32; 3] = [4.5, 7.0, 7.0];

/// Somebody who gets up.
#[derive(Clone)]
pub struct Rise {
    one: One,
    from: Skiing,
    /// Turns against the bone before, and the hips, as they lay.
    lay: Vec<Quat>,
    /// Between the boots when they stand, the way the skis point, and the side that is up the hill: 1 left.
    pub feet: Vec3,
    pub yaw: f32,
    pub uphill: f32,
    pub clock: f32,
    /// How high they have trodden it at the feet, by the hip and under the hand.
    level: Option<[f32; 3]>,
    /// How each joint of the legs was turned a step ago.
    turned: [Option<[Quat; 3]>; 2],
    style: Style,
}

fn way(t: f32) -> [f32; 5] {
    let i = WAY.partition_point(|k| k.0 <= t).clamp(1, WAY.len() - 1);
    let slope = |i: usize, c: usize| {
        if i == 0 || i == WAY.len() - 1 { 0.0 } else { (WAY[i + 1].1[c] - WAY[i - 1].1[c]) / (WAY[i + 1].0 - WAY[i - 1].0) }
    };
    let (a, b) = (WAY[i - 1], WAY[i]);
    let takes = b.0 - a.0;
    let x = ((t - a.0) / takes).clamp(0.0, 1.0);
    std::array::from_fn(|c| {
        let (x2, x3) = (x * x, x * x * x);
        a.1[c] * (2.0 * x3 - 3.0 * x2 + 1.0) + takes * slope(i - 1, c) * (x3 - 2.0 * x2 + x) + b.1[c] * (3.0 * x2 - 2.0 * x3) + takes * slope(i, c) * (x3 - x2)
    })
}

/// A leg to its ankle with the knee on the side of `front`. The knee is a hinge: thigh and shin turn about one axis,
/// also when the thigh itself points to the front.
pub(crate) fn bend(one: &One, leg: [usize; 3], ankle: Vec3, front: Vec3, g: &mut Globals) {
    let sk = &one.build.sk;
    let (a, b) = (sk.offsets[leg[1]].length(), sk.offsets[leg[2]].length());
    let to = ankle - g.pos[leg[0]];
    let d = to.length().clamp((a - b).abs() + 0.05, 0.995 * (a + b));
    let way = to.normalize_or(Vec3::NEG_Y);
    let side = front.reject_from_normalized(way).normalize_or(way.any_orthonormal_vector());
    let cos = ((a * a + d * d - b * b) / (2.0 * a * d)).clamp(-1.0, 1.0);
    let knee = way * (a * cos) + side * (a * (1.0 - cos * cos).sqrt());
    let axis = (-way).cross(side);
    let along = |bone: Vec3| Quat::from_mat3(&Mat3::from_cols(axis, -bone, axis.cross(-bone)));
    one.set(leg[0], along(knee.normalize()), g);
    one.set(leg[1], along((way * d - knee).normalize()), g);
}

impl Rise {
    /// From how they lie. `out` is the way out of the slope.
    #[must_use]
    pub fn new(build: &Build, lying: &Skiing, out: Vec3) -> Self {
        let mut one = One::new(build.clone());
        one.calm = true;
        let g = &lying.body;
        let hips = one.joints.trunk[0];
        let lay: Vec<Quat> = g.rot.iter().enumerate().map(|(j, q)| build.sk.parents[j].map_or(*q, |p| g.rot[p].inverse() * *q)).collect();
        // Skis go square to the fall line, whichever way is nearer.
        let down = Vec3::new(out.x, 0.0, out.z).normalize_or(Vec3::Z);
        let across = down.cross(Vec3::Y);
        let skis = [0, 1].map(|k| lying.skis[k].turn * Vec3::Z).iter().sum::<Vec3>() + g.rot[hips] * Vec3::Z * 0.5;
        let ahead = across * if skis.dot(across) < 0.0 { -1.0 } else { 1.0 };
        let left = Vec3::Y.cross(ahead);
        let uphill = if left.dot(down) < 0.0 { 1.0 } else { -1.0 };
        let feet = g.pos[hips] + down * (0.45 * build.size);
        Self { from: lying.clone(), feet, yaw: ahead.x.atan2(ahead.z), uphill, clock: 0.0, level: None, turned: one.joints.legs.map(|l| Some(l.map(|j| lay[j]))), style: Style::default(), lay, one }
    }

    #[must_use]
    pub fn done(&self) -> bool {
        self.clock >= PARTS[4]
    }

    /// Whether the skis are under them and bear them.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.clock >= PARTS[0]
    }

    /// From the soles to the hips' joint once they stand.
    #[must_use]
    pub fn legs(&self) -> f32 {
        WAY[WAY.len() - 1].1[1] * self.one.build.size
    }

    /// Hips and knees turn no further than they can, and no faster: the ski goes along with the boot.
    fn rein(&mut self, dt: f32, k: usize, g: &mut Globals) {
        let leg = self.one.joints.legs[k];
        let was = self.turned[k];
        let is = [0, 1, 2].map(|i| {
            let j = leg[i];
            let up = self.one.build.sk.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
            let own = up.inverse() * g.rot[j];
            let own = self.one.rules.rules[j].map_or(own, |r| r.ease(own));
            let own = was.map_or(own, |w| w[i].slerp(own, (LEGS[i] * dt / w[i].angle_between(own).max(1e-4)).min(1.0)).normalize());
            // On the way between two easy poses may lie a painful one, and some lie twisted at first.
            let own = self.one.rules.rules[j].map_or(own, |r| own.slerp(r.ease(own), (2.5 * self.clock).min(1.0)));
            self.one.set(j, up * own, g);
            own
        });
        self.turned[k] = Some(is);
    }

    /// `dt` seconds on. `snow` is how high it lies where they press it down.
    pub fn step(&mut self, dt: f32, out: Vec3, snow: impl Fn(f32, f32) -> f32, now: &mut Skiing) {
        self.clock += dt;
        let (t, size) = (self.clock, self.one.build.size);
        let ahead = Quat::from_rotation_y(self.yaw) * Vec3::Z;
        let left = out.cross(ahead).normalize_or(Vec3::X);
        let ahead = left.cross(out);
        let up = Vec3::Y.cross(ahead).with_y(0.0).normalize_or(Vec3::X) * self.uphill;
        // Both skis on one plane through the middle of the snow under them, which the caller treads flat; hip and
        // hand where it bears them.
        let over = |p: Vec3, q: Vec3| snow(q.x, q.z) + (out.x * (q.x - p.x) + out.z * (q.z - p.z)) / out.y;
        let feet = self.feet;
        let foot = (-4..=4).flat_map(|i| [-0.12, 0.12].map(|s| feet + ahead * (0.2 * i as f32) + left * s)).map(|q| over(feet, q)).sum::<f32>() / 18.0;
        let mean = |p: Vec3, r: f32| [Vec3::ZERO, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].iter().map(|o| over(p, p + *o * r)).sum::<f32>() / 5.0;
        let rest = [foot, mean(feet + up * (0.45 * size), 0.15), mean(feet + up * (0.85 * size) + ahead * (0.10 * size), 0.08)];
        let level = self.level.get_or_insert(rest);
        // Once they stand on it it is trodden, and stays.
        let trodden = usize::from(t >= PARTS[0]);
        level.iter_mut().zip(rest).skip(trodden).for_each(|(a, b)| *a += (b - *a) * (1.0 - (-5.0 * dt).exp()));
        let level = *level;
        self.feet.y = level[0];

        // Skis lie on their uphill edges, that one a little ahead and higher.
        let flat = Quat::from_mat3(&Mat3::from_cols(left, out, ahead));
        let tilt = Vec3::Y.dot(left).asin();
        let skis = [0, 1].map(|k: usize| {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let x = smooth(((t - 0.15 * k as f32) / (PARTS[0] - 0.15)).clamp(0.0, 1.0));
            let high = f32::from(u8::from(s == self.uphill));
            let at = self.feet + left * (0.10 * s * size) + ahead * ((high - 0.5) * 0.10 * size);
            let turn = flat * Quat::from_rotation_z(-0.8 * tilt);
            let was = self.from.skis[k];
            let over = was.at.lerp(at, x) + Vec3::Y * (0.22 * (std::f32::consts::PI * x).sin());
            Ski { at: over, turn: was.turn.slerp(turn, x) }
        });
        let soles = skis.map(|Ski { at, turn }| Sole { ankle: at + turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size), turn, toe: 0.0 });

        let [far, high, bow, lean, hand] = way(t);
        let spot = self.feet + up * (far * size);
        // By the hip they sit on the snow there; standing, they are over their boots.
        let sits = smooth(((far - 0.10) / 0.30).clamp(0.0, 1.0));
        let base = level[0] + (level[1] - level[0]) * sits;
        let hips = spot.with_y(base + high * size) - ahead * (0.20 * size * (1.0 - high / 0.8).clamp(0.0, 0.7));
        // The chest looks a little down the hill.
        let face = Quat::from_rotation_y(self.yaw - 0.35 * self.uphill);
        let turn = face * Quat::from_rotation_z(-0.8 * lean * self.uphill) * Quat::from_rotation_x(0.5 * bow);
        let breath = (t * 2.4).sin();
        let c = Carriage { hips, turn, upper: Upper::standing(&self.style, breath), w: 0.0, bend: Vec3::new(0.55 * bow, -0.5 * lean * self.uphill, 0.0), soles, knees: [0.05; 2], arms: [[0.25, 0.7, 0.7]; 2] };
        let g = &mut now.body;
        self.one.carry(&c, g);
        // Beside the skis the knees point up and along them.
        for (leg, sole) in self.one.joints.legs.iter().zip(&soles) {
            let knee = ahead * (1.0 - 0.45 * sits) + out * (0.75 * sits);
            bend(&self.one, *leg, sole.ankle, knee, g);
            self.one.set(leg[2], sole.turn, g);
        }
        let eyes = g.pos[self.one.joints.trunk[3]] + (ahead * 1.5 - up * 2.0 - Vec3::Y * 0.6);
        self.one.look(face, &Trunk { look: Vec3::ONE, ..Trunk::default() }, eyes, g);

        // The uphill hand on the snow beside the hip, with the pole under it.
        let k = usize::from(self.uphill < 0.0);
        if hand > 0.01 {
            let p = self.feet + up * (0.85 * size) + ahead * (0.10 * size);
            let p = p.with_y(level[2] + 0.035 * size);
            let s = if k == 0 { 1.0 } else { -1.0 };
            let turn = basis(Vec3::X * s, Vec3::NEG_Y, (up * 0.3 + ahead).normalize(), -out);
            let arm = self.one.joints.arms[k];
            let is = Aim { wrist: g.pos[arm[3]], turn: g.rot[arm[3]], pole: up + Vec3::Y * 0.3 - ahead * 0.6, palm: 0.0 };
            let aim = is.toward(Aim { wrist: p + Vec3::Y * 0.04 * size, turn, palm: 1.0, ..is }, smooth(hand));
            self.one.arm(k, aim, g);
        }

        // Out of how they lay, joint by joint; the legs are where the boots are by then.
        let w = smooth((t / PARTS[0]).clamp(0.0, 1.0));
        if w < 1.0 {
            let sk = &self.one.build.sk;
            let rot: Vec<Quat> = (0..sk.names.len()).map(|j| {
                let to = sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
                self.lay[j].slerp(to, w).normalize()
            }).collect();
            let root = self.from.body.pos[0].lerp(g.pos[0], w);
            let mut mixed = Globals::default();
            sk.fk(root, &rot, &mut mixed);
            // Never through the snow they lie on.
            let deep = (level[1] + 0.10 * size - root.y).max(0.0) * w;
            mixed.pos.iter_mut().for_each(|p| p.y += deep);
            let set = smooth((t / (0.9 * PARTS[0])).clamp(0.0, 1.0));
            for (leg, sole) in self.one.joints.legs.iter().zip(&soles) {
                // The knee stays on the side where it is; the foot comes to its ski.
                let [hip, knee, ankle] = leg.map(|j| mixed.pos[j]);
                let turn = mixed.rot[leg[2]].slerp(sole.turn, set);
                let old = (ankle - hip).normalize_or(Vec3::NEG_Y);
                let front = (knee - hip).reject_from_normalized(old) + mixed.rot[leg[0]] * Vec3::Z * 0.03 * size;
                // Feet that lay over the hips come round in front of them, not through them.
                let (from, to) = (ankle - hip, sole.ankle - hip);
                let round = smooth(((from.angle_between(to) - 1.0) / 1.2).clamp(0.0, 1.0)) * 4.0 * set * (1.0 - set);
                let before = mixed.rot[self.one.joints.trunk[0]] * Vec3::Z;
                let way = from.lerp(to, set) + before * (0.45 * size * round);
                let way = way.normalize_or(before) * way.length().max(0.30 * size * smooth((8.0 * set * (1.0 - set)).min(1.0)));
                bend(&self.one, *leg, hip + way, front, &mut mixed);
                self.one.set(leg[2], turn, &mut mixed);
            }
            for k in 0..2 {
                self.rein(dt, k, &mut mixed);
            }
            *g = mixed;
        } else {
            for k in 0..2 {
                self.rein(dt, k, g);
            }
        }

        for k in 0..2 {
            // A worn ski is where the foot really is.
            let foot = self.one.joints.legs[k][2];
            let turn = g.rot[foot];
            let at = g.pos[foot] - turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size);
            now.skis[k] = Ski { at: skis[k].at.lerp(at, 1.0), turn };
            // Poles hang from the hands, points behind, and lie on the snow when a hand does.
            let hand = self.one.joints.arms[k][3];
            let was = self.from.poles[k];
            let first = self.from.body.pos[self.one.joints.arms[k][3]];
            let palm = self.one.build.palms[k];
            let is = g.pos[hand] + g.rot[hand] * (palm.at + palm.faces.normalize() * crate::ski::GRIP);
            let long = was.tip.distance(was.top);
            let s = if k == 0 { 1.0 } else { -1.0 };
            let hang = (-ahead * 0.8 + left * (0.35 * s) - Vec3::Y * 0.45).normalize();
            let mut down = ((was.tip - was.top) / long.max(0.1)).lerp(hang, w).normalize_or(hang);
            let top = (is - down * (0.06 * size)).lerp(g.pos[hand] + was.top - first, 1.0 - w);
            for _ in 0..3 {
                let tip = top + down * long;
                let deep = snow(tip.x, tip.z) + 0.02 - tip.y;
                if deep > 0.0 {
                    down = (down * long + Vec3::Y * (deep * w)).normalize();
                }
            }
            now.poles[k] = Pole { top, tip: top + down * long, set: false };
            now.fingers[k] = Fingers { curl: 0.92, ..Fingers::default() };
        }
    }
}
