// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Getting up on two skis after a fall.
//!
//! As ski schools teach it: lie still a moment, bring both skis together under you and square to the
//! slope, so they do not run away; roll onto the hip that is up the hill; push off the snow with the
//! uphill hand, chest over the knees, until the weight is over the boots; stand up.
//!
//! When the skis lie the wrong way round or higher than they do, they first roll onto their back, take both skis up
//! into the air over them and turn there until the feet are down the hill, as filmed (see `BACK`).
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

/// On the back with the skis in the air: seconds, hip and knee bent by so many degrees, trunk off the snow.
///
/// Off one filmed fall in deep snow, 60 pictures a second. Somebody sits with the skis uphill and crossed, lies back in
/// 0.45 s with the thighs up and the knees square, sorts the skis out over the hips for a second, with the legs
/// nearly straight at the end, and swings them down one after the other in 0.3 s.
const BACK: [(f32, [f32; 3]); 4] = [(0.45, [112.0, 88.0, 16.0]), (0.90, [108.0, 82.0, 8.0]), (1.35, [102.0, 40.0, 8.0]), (1.60, [98.0, 30.0, 12.0])];

/// How fast hip, knee and ankle turn at most while they sort their skis out, radians per second. A guess.
const LEGS: [f32; 3] = [4.5, 7.0, 7.0];

/// They roll on their back.
#[derive(Clone, Copy)]
struct Roll {
    clock: f32,
    lasts: f32,
    /// From where the head lies to straight up the hill, about the way out of the slope.
    turns: f32,
    head: Vec3,
}

/// Somebody who gets up.
#[derive(Clone)]
pub struct Rise {
    roll: Option<Roll>,
    /// How much faster than from lying still the skis come down: they are in the air already.
    hurry: f32,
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
    /// How high the snow under their back lies.
    bed: Option<f32>,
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
        // Skis that lie across or up the hill cannot be drawn under them through the snow.
        let worst = [0, 1].map(|k| {
            let ski = &lying.skis[k];
            let wrong = (ski.turn * Vec3::Z).dot(ahead) < 0.35;
            let above = (ski.at - g.pos[hips]).dot(down) < 0.05 * build.size;
            wrong || above
        });
        let spine = (g.pos[one.joints.trunk[3]] - g.pos[hips]).reject_from_normalized(out);
        let head = spine.normalize_or((-down).reject_from_normalized(out).normalize_or(Vec3::X));
        let to = (-down).reject_from_normalized(out).normalize_or(head);
        let turns = head.cross(to).dot(out).atan2(head.dot(to));
        let roll = (worst != [false; 2]).then(|| Roll { clock: 0.0, lasts: BACK[3].0 + 0.45 * (turns.abs() - 0.8).max(0.0), turns, head });
        Self {
            hurry: 1.0,
            roll, from: lying.clone(), feet, yaw: ahead.x.atan2(ahead.z), uphill, clock: 0.0, level: None, bed: None, turned: one.joints.legs.map(|l| Some(l.map(|j| lay[j]))), style: Style::default(), lay, one }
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
            let own = self.one.rules.rules[j].map_or(own, |r| own.slerp(r.ease(own), (2.5 * (self.clock + self.roll.map_or(0.0, |r| r.clock))).max(self.hurry - 1.0 + 0.5 * f32::from(u8::from(self.hurry > 1.0))).min(1.0)));
            self.one.set(j, up * own, g);
            own
        });
        self.turned[k] = Some(is);
    }

    /// Whether they lie on their back with the skis in the air.
    #[must_use]
    pub fn rolls(&self) -> bool {
        self.roll.is_some()
    }

    /// On the back, skis up.
    fn on_back(&mut self, dt: f32, roll: Roll, out: Vec3, snow: &impl Fn(f32, f32) -> f32, now: &mut Skiing) {
        let (t, size) = (roll.clock, self.one.build.size);
        let share = t / roll.lasts;
        // The turn is done while the legs are drawn up, and the feet lead it.
        let spin = roll.turns * smooth(((share - 0.12) / 0.80).clamp(0.0, 1.0));
        let head = (Quat::from_axis_angle(out, spin) * roll.head).reject_from_normalized(out).normalize_or(roll.head);
        let key = |t: f32| {
            let t = t * BACK[3].0 / roll.lasts;
            let i = BACK.partition_point(|k| k.0 <= t).clamp(1, 3);
            let (a, b) = (BACK[i - 1], BACK[i]);
            let x = smooth(((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0));
            [0, 1, 2].map(|c| (a.1[c] + (b.1[c] - a.1[c]) * x).to_radians())
        };
        let off = key(t)[2];
        let spine = head * off.cos() + out * off.sin();
        let front = out * off.cos() - head * off.sin();
        let across = spine.cross(front);
        let turn = Quat::from_mat3(&Mat3::from_cols(across, spine, front));
        let lies = self.from.body.pos[0];
        let bed = [Vec3::ZERO, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].iter().map(|o| snow(lies.x + 0.15 * o.x, lies.z + 0.15 * o.z)).sum::<f32>() / 5.0;
        let bed = *self.bed.get_or_insert(bed);
        let hips = lies.with_y(bed + 0.12 * size);
        let soles = now.skis.map(|Ski { at, turn }| Sole { ankle: at, turn, toe: 0.0 });
        let c = Carriage { hips, turn, upper: Upper::standing(&self.style, (t * 2.4).sin()), w: 0.0, bend: Vec3::new(0.25, 0.0, 0.0), soles, knees: [0.05; 2], arms: [[0.25, 0.7, 0.7]; 2] };
        let mut g = Globals::default();
        self.one.carry(&c, &mut g);
        for (k, leg) in self.one.joints.legs.iter().enumerate() {
            let s = if k == 0 { 1.0 } else { -1.0 };
            // One after the other, and apart, so that the skis pass each other.
            let first = s * roll.turns >= 0.0;
            let [hip, knee, _] = key(t - if first { 0.0 } else { 0.12 });
            let wide = 0.16 * s;
            let along = |a: f32| (front * a.sin() - spine * a.cos()) * wide.cos() + across * wide.sin();
            let axis = |bone: Vec3, a: f32| {
                let z = (front * a.cos() + spine * a.sin()).reject_from_normalized(bone).normalize();
                Quat::from_mat3(&Mat3::from_cols((-bone).cross(z), -bone, z))
            };
            let (thigh, shin) = (along(hip), along(hip - knee));
            self.one.set(leg[0], axis(thigh, hip), &mut g);
            self.one.set(leg[1], axis(shin, hip - knee), &mut g);
            // A boot leans ahead by 12 degrees.
            self.one.set(leg[2], axis(shin, hip - knee) * Quat::from_rotation_x(-0.21), &mut g);
        }
        // Eyes on the skis, hands out on the snow.
        let feet = (g.pos[self.one.joints.legs[0][2]] + g.pos[self.one.joints.legs[1][2]]) * 0.5;
        self.one.look(turn, &Trunk { look: Vec3::ONE, ..Trunk::default() }, feet, &mut g);
        for (k, arm) in self.one.joints.arms.into_iter().enumerate() {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let p = g.pos[arm[1]] + across * (0.40 * s * size) - spine * (0.24 * size);
            let p = p.with_y((snow(p.x, p.z) + 0.07 * size).min(g.pos[arm[1]].y + 0.12 * size));
            let turn = basis(Vec3::X * s, Vec3::NEG_Y, (across * s - spine * 0.5).normalize(), -out);
            let is = Aim { wrist: g.pos[arm[3]], turn: g.rot[arm[3]], pole: across * s - spine * 0.6 + out * 0.2, palm: 0.0 };
            self.one.arm(k, Aim { wrist: p, turn, palm: 0.6, ..is }, &mut g);
            // No further than an arm goes easily.
            for j in arm {
                let up = self.one.build.sk.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
                let own = up.inverse() * g.rot[j];
                let own = self.one.rules.rules[j].map_or(own, |r| r.ease(own));
                self.one.set(j, up * own, &mut g);
            }
        }
        let w = smooth((t / 0.60).clamp(0.0, 1.0));
        let sk = &self.one.build.sk;
        let rot: Vec<Quat> = (0..sk.names.len()).map(|j| {
            let to = sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
            self.lay[j].slerp(to, w).normalize()
        }).collect();
        let own = |g: &Globals, j: usize| sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
        let arms = self.one.joints.arms.map(|arm| arm.map(|j| (j, own(&now.body, j))));
        sk.fk(lies.lerp(g.pos[0], w), &rot, &mut now.body);
        // Arms have no hurry there.
        for (j, was) in arms.into_iter().flatten() {
            let to = own(&now.body, j);
            let is = was.slerp(to, (6.0 * dt / was.angle_between(to).max(1e-4)).min(1.0)).normalize();
            let is = self.one.rules.rules[j].map_or(is, |r| is.slerp(r.ease(is), (4.0 * t).min(1.0)));
            let up = self.one.build.sk.parents[j].map_or(Quat::IDENTITY, |p| now.body.rot[p]);
            self.one.set(j, up * is, &mut now.body);
        }
        for k in 0..2 {
            self.rein(dt, k, &mut now.body);
        }
        self.wears(w, snow, now, |s| (-spine * 0.75 + across * (0.55 * s) + out * 0.05).normalize());
    }

    /// Skis on the boots and poles in the hands.
    fn wears(&self, w: f32, snow: &impl Fn(f32, f32) -> f32, now: &mut Skiing, hang: impl Fn(f32) -> Vec3) {
        let (g, size) = (&now.body, self.one.build.size);
        for k in 0..2 {
            // A worn ski is where the foot really is.
            let foot = self.one.joints.legs[k][2];
            let turn = g.rot[foot];
            now.skis[k] = Ski { at: g.pos[foot] - turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size), turn };
            // Poles hang from the hands, points behind, and lie on the snow when a hand does.
            let hand = self.one.joints.arms[k][3];
            let was = self.from.poles[k];
            let first = self.from.body.pos[hand];
            let palm = self.one.build.palms[k];
            let is = g.pos[hand] + g.rot[hand] * (palm.at + palm.faces.normalize() * crate::ski::GRIP);
            let long = was.tip.distance(was.top);
            let hang = hang(if k == 0 { 1.0 } else { -1.0 });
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

    /// `dt` seconds on. `snow` is how high it lies where they press it down.
    pub fn step(&mut self, dt: f32, out: Vec3, snow: impl Fn(f32, f32) -> f32, now: &mut Skiing) {
        if let Some(mut roll) = self.roll {
            roll.clock += dt;
            if roll.clock < roll.lasts {
                self.roll = Some(roll);
                self.on_back(dt, roll, out, &snow, now);
                return;
            }
            // From there on, as from any other way to lie.
            self.roll = None;
            self.hurry = 1.5;
            self.from = now.clone();
            let g = &now.body;
            self.lay = g.rot.iter().enumerate().map(|(j, q)| self.one.build.sk.parents[j].map_or(*q, |p| g.rot[p].inverse() * *q)).collect();
        }
        self.clock += dt * if self.clock < PARTS[0] { self.hurry } else { 1.0 };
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

        self.wears(w, &snow, now, |s| (-ahead * 0.8 + left * (0.35 * s) - Vec3::Y * 0.45).normalize());
    }
}
