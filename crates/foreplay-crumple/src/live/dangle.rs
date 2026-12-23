// SPDX-License-Identifier: MPL-2.0
//! Bumpers, wings, mirrors, lamps and exhausts that hang on by what is left of their bolts.
//!
//! After a crash [`Wreck::unzip`] looks for outer panels that have lost most of their joints. What
//! is left at the torn side lets go as well, and the panel hangs from the few joints farthest from
//! it: on a hinge when they lie in a row, on a knuckle of bent metal when they are in one spot. It
//! then swings by itself ([`Dangler::step`]) in the frame of the car, drags on the road, wears, and
//! in the end drops off.

use super::Wreck;
use crate::kit::Finish;
use bevy_math::{Mat3, Quat, Vec3};
use std::sync::Arc;

/// What may hang: words in the names of parts, and words that say it is a part of the frame after all.
const OUTER: [&str; 24] = [
    "bumper", "wing", "fender", "door", "hood", "bonnet", "lid", "tailgate", "hatch", "mirror", "liner", "headlamp", "lamp", "exhaust", "silencer", "muffler",
    "tail pipe", "tailpipe", "grille", "spoiler", "trim", "plate", "skirt", "undertray",
];
const FRAME: [&str; 8] = ["frame", "post", "rail", "bulkhead", "hinge", "floor", "crossmember", "tyre"];
/// Heavier things do not hang on a bolt or two (kg).
const HEAVY: f32 = 35.0;
/// With more than this share of its joints whole, a panel stays put.
const FIRM: f32 = 0.5;
/// The joints it goes on hanging from lie this near each other (m).
const CLUSTER: f32 = 0.3;
/// Torque with which one bent joint resists turning (N m), and the work of bending to and fro that
/// it takes before it cracks (J).
const HOLD: f32 = 3.0;
const TIRED: f32 = 90.0;
/// Work of scraping along the road that a kilogram of panel takes (J).
const WORN: f32 = 2200.0;
/// How far it can turn before it lies against what it hangs from (rad).
const FAR: f32 = 2.1;

/// One panel, and all that hangs on nothing but it.
#[derive(Clone, Debug)]
pub struct Dangler {
    /// Bodies and drawn parts that go with it; the panel itself first.
    pub bodies: Vec<u32>,
    pub parts: Vec<u32>,
    /// What it turns about, in the frame the car is drawn in.
    pub pivot: Vec3,
    /// Along the hinge, when there is one.
    pub hinge: Option<Vec3>,
    /// How it has turned since the crash, and how fast it turns now (rad/s), against the car.
    pub turn: Quat,
    pub spin: Vec3,
    pub mass: f32,
    /// Joints that still hold.
    pub joints: u32,
    /// 0 fresh from the crash, 1 when the last joint cracks.
    pub tired: f32,
    /// Bare metal, that throws sparks.
    metal: bool,
    /// Middle and inertia about the pivot, and the points that may touch the road, before it turned.
    middle: Vec3,
    inertia: Mat3,
    tips: Vec<Vec3>,
    /// Points of its own and of the car that were near each other, and how near they may come.
    against: Vec<(Vec3, Vec3, f32)>,
    /// Largest face, for the wind (m^2).
    face: f32,
    still: f32,
}

/// What the car does to a panel that hangs on it, all in the frame the car is drawn in.
#[derive(Clone, Copy, Debug)]
pub struct Ride {
    /// Gravity less the acceleration of the car at a point: `pull + turning x r` is left out.
    pub pull: Vec3,
    /// Speed of the car's origin and how fast it turns.
    pub speed: Vec3,
    pub spin: Vec3,
}

/// A place where a panel drags on the road.
#[derive(Clone, Copy, Debug)]
pub struct Drag {
    pub at: Vec3,
    /// Watts going into it.
    pub power: f32,
    pub sparks: bool,
}

impl Dangler {
    /// Where it is, against the car as drawn: turn, then move.
    #[must_use]
    pub fn place(&self) -> (Quat, Vec3) {
        (self.turn, self.pivot - self.turn * self.pivot)
    }

    /// Nothing but a knock will move it.
    #[must_use]
    pub fn asleep(&self) -> bool {
        self.still > 0.5
    }

    /// The lowest of its points along `up`, in the frame of the car.
    #[must_use]
    pub fn lowest(&self, up: Vec3) -> Vec3 {
        let (q, m) = self.place();
        self.tips.iter().map(|x| q * *x + m).min_by(|a, b| a.dot(up).total_cmp(&b.dot(up))).unwrap_or(self.pivot)
    }

    /// Swing for `dt` seconds. `road` says how deep a point is in the ground, and the ground's
    /// normal there. Returns the hardest scrape.
    pub fn step(&mut self, ride: &Ride, road: impl Fn(Vec3) -> Option<(f32, Vec3)>, dt: f32) -> Option<Drag> {
        let q = Mat3::from_quat(self.turn);
        let arm = q * (self.middle - self.pivot);
        let inertia = q * self.inertia * q.transpose();
        // a hinge only turns one way
        let light = match self.hinge {
            Some(h) => Mat3::from_cols(h * h.x, h * h.y, h * h.z) * (1.0 / h.dot(inertia * h)),
            None => inertia.inverse(),
        };
        let speed_at = |r: Vec3, spin: Vec3| ride.speed + ride.spin.cross(self.pivot + r) + spin.cross(r);
        let v = speed_at(arm, self.spin);
        let wind = v * (-0.7 * self.face * v.length());
        self.spin += light * arm.cross(ride.pull * self.mass + wind) * dt;
        // bent metal holds it back until something stronger comes
        let (w, hold) = (self.spin.length(), HOLD * self.joints as f32 * (1.0 - self.tired));
        if w > 1e-5 {
            let axis = self.spin / w;
            let slows = (axis.dot(light * axis) * hold * dt).min(w);
            self.spin -= axis * slows;
            self.tired += hold * (w - slows) * dt / (TIRED * self.joints as f32);
        }
        self.spin *= 1.0 - 0.6 * dt;
        // against the road
        let mut hardest: Option<Drag> = None;
        let mut touches = false;
        for x in &self.tips {
            let r = q * (*x - self.pivot);
            let Some((deep, n)) = road(self.pivot + r) else { continue };
            touches = true;
            let v = speed_at(r, self.spin);
            let give = |d: Vec3| r.cross(d).dot(light * r.cross(d)).max(0.02 / self.mass);
            // the car may press the joint itself into the road; that is the car's affair
            let j = ((deep * 12.0).min(1.5) - v.dot(n)).max(0.0) / give(n);
            let j = j.min(self.mass * 3.0);
            self.spin += light * r.cross(n * j);
            let slide = v - n * v.dot(n);
            let fast = slide.length();
            if fast > 0.05 && j > 0.0 {
                let t = slide / fast;
                let rub = (0.45 * j).min(fast / give(t));
                self.spin -= light * r.cross(t * rub);
                let work = rub * fast;
                self.tired += work / (WORN * self.mass);
                let power = work / dt;
                if fast > 2.0 && hardest.is_none_or(|h| h.power < power) {
                    hardest = Some(Drag { at: self.pivot + r, power, sparks: self.metal });
                }
            }
        }
        // against the car
        for (own, other, near) in &self.against {
            let r = q * (*own - self.pivot);
            let d = self.pivot + r - *other;
            let l = d.length();
            if l < *near && l > 1e-4 {
                let n = d / l;
                let toward = self.spin.cross(r).dot(n);
                let lever = r.cross(n);
                let give = lever.dot(light * lever);
                if give > 1e-4 {
                    self.spin += light * lever * (((near - l) * 8.0).min(1.0) - toward).max(0.0) / give;
                }
            }
        }
        self.spin = self.spin.clamp_length_max(40.0);
        let next = (Quat::from_scaled_axis(self.spin * dt) * self.turn).normalize();
        let angle = |q: Quat| 2.0 * q.w.abs().min(1.0).acos();
        if angle(next) > FAR && angle(next) > angle(self.turn) {
            self.spin *= -0.2;
        } else {
            self.turn = next;
        }
        let quiet = self.spin.length() < 0.03 && ride.speed.length() < 0.1 && ride.spin.length() < 0.02;
        self.still = if quiet { self.still + dt } else { 0.0 };
        if touches { hardest } else { None }
    }

    /// Its last joint has cracked, or it is worn through.
    #[must_use]
    pub fn done(&self) -> bool {
        self.tired >= 1.0
    }

    /// Something has hit it, or the car: look at it again.
    pub fn wake(&mut self) {
        self.still = 0.0;
    }
}

impl Wreck {
    fn joined(&self, j: usize) -> bool {
        self.long[self.pattern.joints[j].from as usize] >= 0.0
    }

    /// Where a joint is now, between the two bodies.
    fn joint_at(&self, j: usize) -> Vec3 {
        let p = &self.pattern;
        let r = p.joints[j].from as usize..p.joints[j].to as usize;
        let n = 2.0 * r.len() as f32;
        r.map(|k| self.at[p.struts[k].a as usize] + self.at[p.struts[k].b as usize]).sum::<Vec3>() / n
    }

    fn let_go(&mut self, j: usize) {
        let r = self.pattern.joints[j].from as usize..self.pattern.joints[j].to as usize;
        self.long[r].fill(-1.0);
        self.broken += 1;
    }

    /// Bodies the cabin still reaches with `out` gone.
    fn reached(&self, out: u32) -> Vec<bool> {
        let p = &self.pattern;
        let mut on = vec![false; p.bodies.len()];
        on[p.core_body as usize] = true;
        loop {
            let mut more = false;
            for (n, j) in p.joints.iter().enumerate() {
                let (a, b) = (j.a as usize, j.b as usize);
                if on[a] != on[b] && j.a != out && j.b != out && self.joined(n) {
                    (on[a], on[b]) = (true, true);
                    more = true;
                }
            }
            if !more {
                return on;
            }
        }
    }

    /// Outer panels that hang by a few joints from now on. Only while the car stands where it was
    /// drawn, after [`Wreck::settle`].
    pub fn unzip(&mut self) -> Vec<Dangler> {
        let p = Arc::clone(&self.pattern);
        let mut out: Vec<Dangler> = vec![];
        for k in 0..p.bodies.len() as u32 {
            let b = &p.bodies[k as usize];
            let is = |words: &[&str]| p.parts.iter().filter(|x| x.body == k).any(|x| words.iter().any(|w| x.name.contains(w)));
            if k == p.core_body || b.rolls || b.mass > HEAVY || self.loose[k as usize] || self.taken[k as usize] || self.gone[k as usize] || self.is_ajar(k) || !is(&OUTER) || is(&FRAME) {
                continue;
            }
            let own: Vec<usize> = (0..p.joints.len()).filter(|j| p.joints[*j].a == k || p.joints[*j].b == k).collect();
            let (whole, torn): (Vec<usize>, Vec<usize>) = own.iter().partition(|j| self.joined(**j));
            if whole.is_empty() || whole.len() as f32 > FIRM * own.len() as f32 {
                continue;
            }
            // with it goes what only it holds
            let (before, after) = (self.reached(u32::MAX), self.reached(k));
            let mut bodies = vec![k];
            bodies.extend((0..p.bodies.len() as u32).filter(|&n| n != k && before[n as usize] && !after[n as usize]));
            if bodies.iter().any(|n| p.bodies[*n as usize].rolls) || bodies.iter().map(|n| p.bodies[*n as usize].mass).sum::<f32>() > 1.5 * HEAVY {
                continue;
            }
            let ours = |n: u32| bodies.contains(&n);
            let holds: Vec<(usize, Vec3)> = whole.into_iter().filter(|j| ours(p.joints[*j].a) != ours(p.joints[*j].b)).map(|j| (j, self.joint_at(j))).collect();
            // it goes on tearing from the side that is torn
            let wound = torn.iter().map(|j| self.joint_at(*j)).sum::<Vec3>() / torn.len() as f32;
            let Some(best) = holds.iter().max_by(|a, b| a.1.distance(wound).total_cmp(&b.1.distance(wound))).map(|h| h.1) else { continue };
            let (stay, go): (Vec<_>, Vec<_>) = holds.into_iter().partition(|h| h.1.distance(best) < CLUSTER);
            go.iter().for_each(|h| self.let_go(h.0));
            let pivot = stay.iter().map(|h| h.1).sum::<Vec3>() / stay.len() as f32;
            let row = stay.iter().map(|h| h.1 - pivot).max_by(|a, b| a.length().total_cmp(&b.length())).unwrap_or_default();
            let way = row.normalize_or_zero();
            let straight = stay.iter().all(|h| (h.1 - pivot).reject_from(way.normalize_or(Vec3::X)).length() < 0.05);
            let hinge = (row.length() > 0.08 && straight).then_some(way);
            let nodes: Vec<usize> = bodies.iter().flat_map(|n| p.bodies[*n as usize].from as usize..p.bodies[*n as usize].to as usize).collect();
            let (mut mass, mut middle, mut inertia) = (0.0, Vec3::ZERO, Mat3::ZERO);
            let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
            for &i in &nodes {
                let (w, x) = (1.0 / p.weight[i], self.at[i]);
                let r = x - pivot;
                mass += w;
                middle += w * x;
                inertia += w * (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - Mat3::from_cols(r * r.x, r * r.y, r * r.z));
                (lo, hi) = (lo.min(x), hi.max(x));
            }
            let s = hi - lo;
            let tips: Vec<Vec3> = nodes.iter().map(|i| self.at[*i]).collect();
            let against = p.apart.iter().filter(|(a, b, _)| ours(p.body_of[*a as usize]) != ours(p.body_of[*b as usize])).filter_map(|&(a, b, near)| {
                let (a, b) = if ours(p.body_of[a as usize]) { (a, b) } else { (b, a) };
                let other = p.body_of[b as usize] as usize;
                let (x, y) = (self.at[a as usize], self.at[b as usize]);
                (!self.taken[other] && !self.gone[other] && !self.loose[other]).then(|| (x, y, near.min(0.9 * x.distance(y))))
            });
            let metal = p.parts.iter().filter(|x| x.body == k).any(|x| !matches!(x.finish, Finish::Moulded | Finish::Cladding | Finish::Rubber | Finish::Black | Finish::LampGlass | Finish::Glass));
            out.push(Dangler {
                parts: (0..p.parts.len() as u32).filter(|n| ours(p.parts[*n as usize].body)).collect(),
                pivot,
                hinge,
                turn: Quat::IDENTITY,
                spin: Vec3::ZERO,
                mass,
                joints: stay.len() as u32,
                tired: 0.0,
                metal: metal && !is(&["liner", "lamp", "foam", "cover"]),
                middle: middle / mass,
                inertia: inertia + Mat3::from_diagonal(Vec3::splat(0.002 * mass)),
                tips: super::spread(&tips, 0.12, 4, 28),
                against: against.collect(),
                face: (s.x * s.y).max(s.y * s.z).max(s.z * s.x) * 0.5,
                still: 0.0,
                bodies,
            });
        }
        // a mirror on a door that hangs hangs with the door
        let inner: Vec<bool> = out.iter().enumerate().map(|(n, d)| out.iter().enumerate().any(|(m, o)| m != n && o.bodies.contains(&d.bodies[0]) && (o.bodies.len(), m) > (d.bodies.len(), n))).collect();
        let mut n = 0;
        out.retain(|_| {
            n += 1;
            !inner[n - 1]
        });
        self.sort_out();
        out
    }

    /// Leave a panel where it hangs now: a new crash begins, or it comes off.
    pub fn leave(&mut self, d: &Dangler) {
        let p = Arc::clone(&self.pattern);
        let (q, m) = d.place();
        for &b in &d.bodies {
            for x in &mut self.at[p.bodies[b as usize].from as usize..p.bodies[b as usize].to as usize] {
                *x = q * *x + m;
            }
            self.turned[b as usize] = (q * self.turned[b as usize]).normalize();
        }
        let ours = |n: u32| d.bodies.contains(&n);
        for j in p.joints.iter().filter(|j| ours(j.a) != ours(j.b)) {
            for k in j.from as usize..j.to as usize {
                if self.long[k] >= 0.0 {
                    let s = &p.struts[k];
                    let l = self.at[s.a as usize].distance(self.at[s.b as usize]);
                    (self.long[k], self.rest[k]) = (l, l);
                }
            }
        }
        for (near, &(a, b, _)) in self.near.iter_mut().zip(&p.apart) {
            if ours(p.body_of[a as usize]) != ours(p.body_of[b as usize]) {
                *near = near.min(0.9 * self.at[a as usize].distance(self.at[b as usize]));
            }
        }
    }

    /// The last joints of a panel give way.
    pub fn drop_off(&mut self, d: &Dangler) {
        let p = Arc::clone(&self.pattern);
        let ours = |n: u32| d.bodies.contains(&n);
        for (n, j) in p.joints.iter().enumerate() {
            if ours(j.a) != ours(j.b) && self.joined(n) {
                self.let_go(n);
            }
        }
        self.sort_out();
    }
}
