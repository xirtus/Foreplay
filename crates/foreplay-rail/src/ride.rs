// SPDX-License-Identifier: MPL-2.0
//! Riding a train: how it runs from stop to stop, how the cars rock, and how people walk about
//! inside them while they move.
//!
//! [`Running`] is the train on its line, driven by itself or by hand. [`Plan`] is a car as
//! someone on foot meets it: a floor, what stands on it, and doors. [`Cars`] puts plans where the
//! cars are at this moment and answers in the world's own axes, so that whatever walks on land
//! can walk in a train: carry it along first ([`Cars::carry`]), then let it take its step.
//!
//! The same steps always give the same ride.

use crate::alignment::Alignment;
use crate::model::{Door, Model, Way, v};
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use std::sync::Arc;

/// What a train can do. Metres and seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pace {
    pub top: f32,
    /// Strongest pull and brake, m/s².
    pub pull: f32,
    pub brake: f32,
    /// How fast either may change, m/s³: this is what throws people off their feet.
    pub jerk: f32,
    /// Watts for each kilogram of the train.
    pub power: f32,
    /// Resistance: always there, with speed, with its square, m/s².
    pub drag: [f32; 3],
}

impl Pace {
    /// A four-cylinder engine with 300 tonnes behind it.
    #[must_use]
    pub const fn express() -> Self {
        Self { top: 25.0, pull: 0.38, brake: 0.65, jerk: 0.30, power: 3.0, drag: [0.015, 0.000_35, 0.000_035] }
    }

    /// An underground train with a motor on every axle.
    #[must_use]
    pub const fn metro() -> Self {
        Self { top: 20.0, pull: 1.1, brake: 1.3, jerk: 0.7, power: 9.0, drag: [0.015, 0.000_5, 0.000_08] }
    }

    fn drag(&self, speed: f32) -> f32 {
        self.drag[0] + self.drag[1] * speed + self.drag[2] * speed * speed
    }
}

/// A place to stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// Where the front of the train comes to stand, metres along the line.
    pub at: f32,
    /// Seconds from standing still to leaving.
    pub dwell: f32,
    /// Doors that may open, left and right.
    pub sides: [bool; 2],
}

/// Who drives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Driver {
    /// From stop to stop.
    Itself,
    /// Regulator 0..1 and brake 0..1.
    Hand { regulator: f32, brake: f32 },
}

/// A train on its way.
#[derive(Clone, Debug)]
pub struct Running {
    pub pace: Pace,
    /// In order along the line.
    pub stops: Vec<Stop>,
    /// Front of the train, metres along the line. It may be set at any time: a train can be moved
    /// to another place of the same line without anyone in it noticing.
    pub s: f32,
    pub speed: f32,
    /// What passengers feel, m/s².
    pub accel: f32,
    /// Pull above nothing, brake below, m/s².
    pub effort: f32,
    /// How far the doors of the left and right side are free to open, 0..1.
    pub doors: [f32; 2],
    /// Seconds still to stand, at a stop.
    pub wait: Option<f32>,
    /// The stop to come, or the one the train stands at.
    pub next: usize,
}

/// Seconds a door takes, and how long the train waits after the doors are shut.
const DOOR: f32 = 1.8;
const READY: f32 = 1.2;

impl Running {
    /// Standing at the first stop with the doors shut; at the start of the line without one.
    #[must_use]
    pub fn new(pace: Pace, stops: Vec<Stop>) -> Self {
        let first = stops.first().copied();
        Self { pace, stops, s: first.map_or(0.0, |f| f.at), speed: 0.0, accel: 0.0, effort: 0.0, doors: [0.0; 2], wait: first.map(|f| f.dwell), next: 0 }
    }

    /// Metres to the stop ahead.
    #[must_use]
    pub fn to_go(&self, line: &Alignment) -> Option<f32> {
        let d = self.stops.get(self.next)?.at - self.s;
        Some(if line.is_round() && d < -2.0 { d.rem_euclid(line.len()) } else { d })
    }

    /// Fastest that is comfortable at `s`: what leans out of the curve stays under a tenth of
    /// the weight.
    fn limit(&self, line: &Alignment, s: f32) -> f32 {
        const L: f32 = 12.0;
        let (a, b, c) = (line.point(s - L), line.point(s), line.point(s + L));
        let turn = ((b - a).cross(c - b).y / (L * L * L)).abs();
        let lean = line.up(s).with_y(0.0).length();
        (9.81 * (0.1 + lean) / turn.max(1e-5)).sqrt().min(self.pace.top)
    }

    /// One step of `dt` seconds.
    pub fn step(&mut self, line: &Alignment, driver: Driver, dt: f32) {
        let p = self.pace;
        let slope = (line.point(self.s + 1.0).y - line.point(self.s - 60.0).y) / 61.0;
        let held = 9.81 * slope + p.drag(self.speed);
        let by_hand = matches!(driver, Driver::Hand { .. });
        // what the driver wants of regulator and brake
        let want = match driver {
            Driver::Hand { regulator, brake } => if brake > 0.01 { -p.brake * brake.min(1.0) } else { p.pull * regulator.clamp(0.0, 1.0) },
            Driver::Itself if self.wait.is_some() => -p.brake * 0.3,
            Driver::Itself => {
                // never faster than what lets it slow down in time for the curves ahead
                let top = (0..=8).map(|k| { let d = 30.0 * k as f32; let l = self.limit(line, self.s + d); (l * l + 2.0 * 0.3 * p.brake * d).sqrt() }).fold(p.top, f32::min);
                let run = held + ((top - self.speed) * 0.5).clamp(-0.5 * p.brake, p.pull);
                match self.to_go(line) {
                    Some(d) => {
                        // the brake takes a while to bite: look that far ahead
                        let d = (d - self.speed * 0.35 * p.brake / p.jerk * 0.5).max(0.02);
                        let need = self.speed * self.speed / (2.0 * d);
                        if need > 0.62 * p.brake || (self.effort < -0.3 * p.brake && need > 0.4 * p.brake) { run.min(held - need) } else { run }
                    }
                    None => run,
                }
            }
        };
        let most = p.pull.min(p.power / self.speed.max(0.5));
        let want = want.clamp(-p.brake, most);
        self.effort += (want - self.effort).clamp(-p.jerk * dt, p.jerk * dt);
        self.effort = self.effort.min(most);
        let was = self.speed;
        let push = self.effort - held;
        self.speed = (self.speed + push * dt).clamp(0.0, p.top * 1.2);
        self.s += (was + self.speed) * 0.5 * dt;
        let felt = (self.speed - was) / dt;
        // the springs of the couplings take the edge off the last jolt
        self.accel += (felt - self.accel) * (1.0 - (-dt / 0.25).exp());
        if line.is_round() && self.s >= line.len() {
            self.s -= line.len();
        }

        let mut open = [false; 2];
        if !by_hand {
            match self.wait {
                None => if let Some(d) = self.to_go(line) && d < 0.25 && self.speed < 0.12 {
                    // home: what is left is less than anyone sees
                    self.speed = 0.0;
                    self.wait = self.stops.get(self.next).map(|s| s.dwell);
                },
                Some(t) => {
                    self.speed = 0.0;
                    let stop = self.stops[self.next];
                    if t > DOOR + READY { open = stop.sides; }
                    if t - dt > 0.0 {
                        self.wait = Some(t - dt);
                    } else {
                        self.wait = None;
                        self.next = (self.next + 1) % self.stops.len();
                    }
                }
            }
        } else {
            self.wait = None;
            // by hand it stands where it stands; the doors are free, and the next stop is the nearest ahead
            open = [self.speed < 0.05; 2];
            if let Some(k) = (0..self.stops.len()).min_by(|&a, &b| { let d = |k: usize| { let d = self.stops[k].at - self.s; if line.is_round() { d.rem_euclid(line.len()) } else if d < 0.0 { f32::MAX } else { d } }; d(a).total_cmp(&d(b)) }) {
                self.next = k;
            }
        }
        for (d, o) in self.doors.iter_mut().zip(open) {
            *d = (*d + if o { dt } else { -dt } / DOOR).clamp(0.0, 1.0);
        }
    }

    /// How far car `car` has rolled, risen and nodded on its springs, about a point at floor
    /// height. It comes from the place on the line, so that it is the same whenever a train passes
    /// there; the bogies stay on the rails.
    #[must_use]
    pub fn rock(&self, car: usize, behind: f32) -> Affine3A {
        rock(self.s - behind, self.speed, self.accel, car as u32)
    }
}

/// See [`Running::rock`].
#[must_use]
pub fn rock(s: f32, speed: f32, accel: f32, car: u32) -> Affine3A {
    let k = (speed / 20.0).min(1.3).powf(1.2);
    let own = car as f32 * 1.7;
    let wave = |long: f32, phase: f32| (std::f32::consts::TAU * s / long + phase + own).sin();
    // body on its springs: about one swing a second at speed, never quite regular
    let roll = 0.0052 * k * (wave(23.0, 0.0) + 0.6 * wave(37.3, 1.1) + 0.35 * wave(11.9, 2.3));
    let rise = 0.0055 * k * (wave(17.1, 0.7) + 0.5 * wave(12.2, 2.0));
    let nod = 0.0011 * k * (wave(19.3, 1.9) + 0.6 * wave(29.0, 0.3)) - 0.0035 * accel;
    let side = 0.0060 * k * (wave(27.7, 2.9) + 0.5 * wave(14.6, 0.9));
    let mid = v(0.0, 1.0, 0.0);
    Affine3A::from_translation(mid + v(side, rise, 0.0)) * Affine3A::from_quat(Quat::from_rotation_z(roll) * Quat::from_rotation_x(nod)) * Affine3A::from_translation(-mid)
}

/// Side of a cell of the plan.
const CELL: f32 = 0.03;

/// A car as someone on foot meets it. Seen from above: `x` left, `z` ahead.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub lo: Vec2,
    pub hi: Vec2,
    /// Height of the floor.
    pub floor: f32,
    /// Height and half width of the part of the roof one can stand on.
    pub roof: Option<[f32; 2]>,
    pub doors: Vec<Door>,
    across: usize,
    solid: Vec<bool>,
}

impl Plan {
    /// Keep the original cell mask and door frames. Neither can be recovered
    /// exactly from a simplified model.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(33 + 48 * self.doors.len() + self.solid.len());
        for f in [self.lo.x, self.lo.y, self.hi.x, self.hi.y, self.floor] {
            out.extend(f.to_le_bytes());
        }
        out.push(u8::from(self.roof.is_some()));
        if let Some(roof) = self.roof {
            out.extend(roof.into_iter().flat_map(f32::to_le_bytes));
        }
        out.extend((self.doors.len() as u32).to_le_bytes());
        for d in &self.doors {
            out.extend(d.bone.to_le_bytes());
            out.push(match d.way {
                Way::Side(left) => u8::from(left),
                Way::End(front) => 2 + u8::from(front),
                Way::Room => 4,
            });
            out.push(u8::from(d.both_ways));
            for f in [d.lo.x, d.lo.y, d.hi.x, d.hi.y, d.hinge.x, d.hinge.y, d.hinge.z, d.turn, d.slide.x, d.slide.y, d.slide.z] {
                out.extend(f.to_le_bytes());
            }
        }
        out.extend(self.solid.iter().copied().map(u8::from));
        out
    }

    /// Restores a complete plan, with the cell count checked before allocation.
    #[must_use]
    pub fn from_bytes(mut bytes: &[u8]) -> Option<Self> {
        fn take<const N: usize>(b: &mut &[u8]) -> Option<[u8; N]> {
            let (a, rest) = b.split_first_chunk()?;
            *b = rest;
            Some(*a)
        }
        let bit = |b: &mut &[u8]| match take::<1>(b)?[0] { 0 => Some(false), 1 => Some(true), _ => None };
        let number = |b: &mut &[u8]| {
            let f = f32::from_le_bytes(take(b)?);
            f.is_finite().then_some(f)
        };
        let pair = |b: &mut &[u8]| Some(Vec2::new(number(b)?, number(b)?));
        let triple = |b: &mut &[u8]| Some(Vec3::new(number(b)?, number(b)?, number(b)?));
        let (lo, hi, floor) = (pair(&mut bytes)?, pair(&mut bytes)?, number(&mut bytes)?);
        let roof = if bit(&mut bytes)? { Some(pair(&mut bytes)?.to_array()) } else { None };
        let mut doors = vec![];
        for _ in 0..u32::from_le_bytes(take(&mut bytes)?) {
            let bone = u16::from_le_bytes(take(&mut bytes)?);
            let way = match take::<1>(&mut bytes)?[0] {
                k @ 0..=1 => Way::Side(k == 1),
                k @ 2..=3 => Way::End(k == 3),
                4 => Way::Room,
                _ => return None,
            };
            doors.push(Door {
                bone, way, both_ways: bit(&mut bytes)?,
                lo: pair(&mut bytes)?, hi: pair(&mut bytes)?,
                hinge: triple(&mut bytes)?, turn: number(&mut bytes)?, slide: triple(&mut bytes)?,
            });
        }
        let n = ((hi - lo) / CELL).ceil();
        let across = n.x as usize;
        if bytes.is_empty() || across.checked_mul(n.y as usize)? != bytes.len() || bytes.iter().any(|v| *v > 1) {
            return None;
        }
        Some(Self { lo, hi, floor, roof, doors, across, solid: bytes.iter().map(|v| *v != 0).collect() })
    }

    /// An empty floor.
    #[must_use]
    pub fn new(lo: Vec2, hi: Vec2, floor: f32) -> Self {
        let n = ((hi - lo) / CELL).ceil();
        let across = n.x as usize;
        Self { lo, hi, floor, roof: None, doors: vec![], across, solid: vec![false; across * n.y as usize] }
    }

    /// Everything of the body of `model` that stands between shin and shoulder over the floor, and
    /// its doors. `keep` picks parts by name: leave out what gives way, such as curtains.
    #[must_use]
    pub fn of(model: &Model, lo: Vec2, hi: Vec2, floor: f32, keep: impl Fn(&str) -> bool) -> Self {
        let mut p = Self::new(lo, hi, floor);
        p.doors.clone_from(&model.doors);
        // lamps hang lower than a head, and are ducked
        let band = [floor + 0.25, floor + 1.45];
        for q in model.placed.iter().filter(|q| q.bone == 0) {
            let shape = &model.shapes[q.shape as usize];
            if !keep(&shape.name) {
                continue;
            }
            // whole pieces outside the band go quickly
            let reach = Vec3::from(q.at.matrix3.abs() * bevy_math::Vec3A::from(shape.half)).y;
            let y = q.at.translation.y;
            if y + reach < band[0] || y - reach > band[1] {
                continue;
            }
            let at: Vec<Vec3> = shape.mesh.points.iter().map(|p| q.at.transform_point3(*p)).collect();
            for t in &shape.mesh.tris {
                p.mark(t.map(|i| at[i as usize]), band);
            }
        }
        // the ways through stay free; shut doors are asked for one by one
        for d in p.doors.clone() {
            let m = (d.hi - d.lo).max_element() * 0.5 - 0.02;
            let (c, along) = ((d.lo + d.hi) * 0.5, d.hi.y - d.lo.y > d.hi.x - d.lo.x);
            let r = if along { Vec2::new(0.16, m) } else { Vec2::new(m, 0.16) };
            p.fill(c - r, c + r, false);
        }
        p
    }

    fn mark(&mut self, t: [Vec3; 3], band: [f32; 2]) {
        let (lo, hi) = (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]));
        if hi.y < band[0] || lo.y > band[1] {
            return;
        }
        let n = ((t[1] - t[0]).length().max((t[2] - t[0]).length()).max((t[2] - t[1]).length()) / (CELL * 0.7)).ceil().max(1.0) as usize;
        for i in 0..=n {
            for j in 0..=n - i {
                let (a, b) = (i as f32 / n as f32, j as f32 / n as f32);
                let q = t[0] + (t[1] - t[0]) * a + (t[2] - t[0]) * b;
                if q.y > band[0] && q.y < band[1] && let Some(k) = self.cell(Vec2::new(q.x, q.z)) {
                    self.solid[k] = true;
                }
            }
        }
    }

    fn cell(&self, p: Vec2) -> Option<usize> {
        let q = ((p - self.lo) / CELL).floor();
        (q.x >= 0.0 && q.y >= 0.0 && (q.x as usize) < self.across).then(|| q.y as usize * self.across + q.x as usize).filter(|k| *k < self.solid.len())
    }

    /// Makes a rectangle solid, or free.
    pub fn fill(&mut self, lo: Vec2, hi: Vec2, solid: bool) {
        let (nx, nz) = (self.across, self.solid.len() / self.across);
        for j in 0..nz {
            for i in 0..nx {
                let c = self.lo + (Vec2::new(i as f32, j as f32) + 0.5) * CELL;
                if c.cmpge(lo).all() && c.cmple(hi).all() {
                    self.solid[j * nx + i] = solid;
                }
            }
        }
    }

    /// Whether something stands here, doors aside.
    #[must_use]
    pub fn is_solid(&self, p: Vec2) -> bool {
        self.cell(p).is_some_and(|k| self.solid[k])
    }

    #[must_use]
    pub fn holds(&self, p: Vec2) -> bool {
        p.cmpge(self.lo).all() && p.cmple(self.hi).all()
    }

    /// Moves a body of radius `r` out of what it touches; `open` says how far each door is open.
    #[must_use]
    pub fn push_out(&self, p: Vec2, r: f32, open: &[f32]) -> Vec2 {
        let mut q = p;
        let shut: Vec<[Vec2; 2]> = self.doors.iter().enumerate().filter(|(i, _)| open.get(*i).is_none_or(|o| o.abs() < 0.6)).map(|(_, d)| [d.lo, d.hi]).collect();
        for _ in 0..6 {
            // deepest touch first
            let mut deep = (0.0f32, Vec2::ZERO);
            let mut touch = |lo: Vec2, hi: Vec2| {
                let near = q.clamp(lo, hi);
                let (d, away) = if near == q {
                    let c = (lo + hi) * 0.5;
                    let e = (hi - lo) * 0.5 - (q - c).abs();
                    if e.x < e.y { (-e.x, Vec2::X * (q.x - c.x).signum()) } else { (-e.y, Vec2::Y * (q.y - c.y).signum()) }
                } else {
                    let l = q.distance(near);
                    (l, (q - near) / l)
                };
                if r - d > deep.0 {
                    deep = (r - d, away);
                }
            };
            for [lo, hi] in &shut {
                touch(*lo, *hi);
            }
            let (a, b) = (((q - r - self.lo) / CELL).floor().max(Vec2::ZERO), ((q + r - self.lo) / CELL).floor());
            let nz = self.solid.len() / self.across;
            if b.cmpge(Vec2::ZERO).all() {
                for j in a.y as usize..=(b.y as usize).min(nz - 1) {
                    for i in a.x as usize..=(b.x as usize).min(self.across - 1) {
                        if self.solid[j * self.across + i] {
                            let c = self.lo + Vec2::new(i as f32, j as f32) * CELL;
                            touch(c, c + CELL);
                        }
                    }
                }
            }
            if deep.0 < 1e-4 {
                break;
            }
            q += deep.1 * (deep.0 + 1e-4);
        }
        q - p
    }

    /// Whether a body of radius `r` can walk from `a` to `b` with every door open.
    #[must_use]
    pub fn joined(&self, a: Vec2, b: Vec2, r: f32) -> bool {
        let nz = self.solid.len() / self.across;
        let open = vec![1.0; self.doors.len()];
        let mid = |k: usize| self.lo + (Vec2::new((k % self.across) as f32, (k / self.across) as f32) + 0.5) * CELL;
        let (Some(from), Some(to)) = (self.cell(a), self.cell(b)) else { return false };
        let mut seen = vec![false; self.solid.len()];
        let mut todo = vec![from];
        while let Some(k) = todo.pop() {
            if k == to {
                return true;
            }
            if std::mem::replace(&mut seen[k], true) || self.push_out(mid(k), r, &open) != Vec2::ZERO {
                continue;
            }
            let (i, j) = (k % self.across, k / self.across);
            todo.extend([(i > 0).then(|| k - 1), (i + 1 < self.across).then(|| k + 1), (j > 0).then(|| k - self.across), (j + 1 < nz).then(|| k + self.across)].into_iter().flatten());
        }
        false
    }
}

/// A car where it stands now.
#[derive(Clone, Debug)]
pub struct Car {
    pub plan: Arc<Plan>,
    pub at: Affine3A,
    /// How far each door is open, less than 0 when it swings the other way.
    pub open: Vec<f32>,
}

/// How far below or above the floor a foot still counts as standing in the car.
const STEP: f32 = 0.45;
/// Nobody is wider than this among furniture: one turns the shoulders.
const SLIM: f32 = 0.20;

/// The cars of a train for people on foot, in the world's axes.
#[derive(Clone, Debug, Default)]
pub struct Cars {
    pub cars: Vec<Car>,
}

impl Cars {
    #[must_use]
    pub fn new(plans: impl IntoIterator<Item = Arc<Plan>>) -> Self {
        Self { cars: plans.into_iter().map(|plan| Car { open: vec![0.0; plan.doors.len()], plan, at: Affine3A::IDENTITY }).collect() }
    }

    /// `p` as each car sees it, if it is over or under the car.
    fn seen(&self, p: Vec3) -> impl Iterator<Item = (usize, &Car, Vec3)> {
        self.cars.iter().enumerate().filter_map(move |(i, c)| {
            // far away is told without turning anything round
            let far = Vec3::from(c.at.translation) - p;
            if far.x * far.x + far.z * far.z > 15.0 * 15.0 {
                return None;
            }
            Some((i, c, c.at.inverse().transform_point3(p)))
        })
    }

    /// The car whose floor or roof carries feet at `p`.
    #[must_use]
    pub fn on(&self, p: Vec3) -> Option<usize> {
        self.seen(p).find(|(_, c, q)| {
            let f = Vec2::new(q.x, q.z);
            c.plan.holds(f) && ((q.y - c.plan.floor > -0.15 && q.y - c.plan.floor < 1.9 && !c.plan.is_solid(f)) || c.plan.roof.is_some_and(|r| q.x.abs() < r[1] && q.y > r[0] - 0.15 && q.y < r[0] + 2.5))
        }).map(|(i, ..)| i)
    }

    /// The floor or roof of a car at or below `p`.
    #[must_use]
    pub fn floor_below(&self, p: Vec3) -> Option<f32> {
        self.seen(p).filter_map(|(_, c, q)| {
            let f = Vec2::new(q.x, q.z);
            if !c.plan.holds(f) {
                return None;
            }
            let h = match c.plan.roof {
                Some([y, w]) if q.y >= y - 0.05 && q.x.abs() < w => y,
                _ if q.y >= c.plan.floor - 0.05 && !c.plan.is_solid(f) => c.plan.floor,
                _ => return None,
            };
            // straight down in the world to the leaning floor
            let up = c.at.matrix3.y_axis;
            Some(p.y - (q.y - h) / up.y.max(0.5))
        }).max_by(f32::total_cmp)
    }

    /// Moves a body of radius `r` with its feet at `p` out of the cars, across the ground.
    #[must_use]
    pub fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        for (_, c, q) in self.seen(p) {
            let f = Vec2::new(q.x, q.z);
            if q.y > c.plan.roof.map_or(3.6, |r| r[0]) - 0.1 {
                continue;
            }
            let push = if q.y > c.plan.floor - STEP {
                if !f.cmpge(c.plan.lo - r).all() || !f.cmple(c.plan.hi + r).all() {
                    continue;
                }
                c.plan.push_out(f, r.min(SLIM), &c.open)
            } else {
                // from the ballast the car is one long box
                let (lo, hi) = (c.plan.lo - r, c.plan.hi + r);
                if !f.cmpgt(lo).all() || !f.cmplt(hi).all() {
                    continue;
                }
                Vec2::new(if f.x > (lo.x + hi.x) * 0.5 { hi.x - f.x } else { lo.x - f.x }, 0.0)
            };
            let w = c.at.transform_vector3(v(push.x, 0.0, push.y));
            out += Vec2::new(w.x, w.z);
        }
        out
    }

    /// Puts the cars in their new places, and takes along feet at `p` that stand in car `on`:
    /// the new place of the feet and the turn of the car about the vertical.
    #[must_use]
    pub fn carry(from: &Affine3A, to: &Affine3A, p: Vec3) -> (Vec3, f32) {
        // in double precision, or a passenger creeps a metre in an hour of small steps
        let (from64, to64) = (bevy_math::DAffine3::from_mat3_translation(from.matrix3.as_dmat3(), from.translation.as_dvec3()), bevy_math::DAffine3::from_mat3_translation(to.matrix3.as_dmat3(), to.translation.as_dvec3()));
        let q = to64.transform_point3(from64.inverse().transform_point3(p.as_dvec3())).as_vec3();
        let (a, b) = (from.matrix3.z_axis, to.matrix3.z_axis);
        (q, (a.z * b.x - a.x * b.z).atan2(a.x * b.x + a.z * b.z))
    }

    /// Lets doors go: side doors when the train says so ([`Running::doors`]), the others for
    /// whoever comes near. `people` are feet in the world.
    pub fn work_doors(&mut self, sides: [f32; 2], people: &[Vec3], dt: f32) {
        let last = self.cars.len().saturating_sub(1);
        // a gangway needs a car behind it
        let next = |i: usize, ahead: bool| if ahead { i.checked_sub(1) } else { (i < last).then_some(i + 1) };
        let leads: Vec<Vec<bool>> = (0..self.cars.len()).map(|i| self.cars[i].plan.doors.iter().map(|d| match d.way {
            Way::End(ahead) => next(i, ahead).is_some_and(|k| self.cars[k].plan.doors.iter().any(|e| e.way == Way::End(!ahead))),
            _ => true,
        }).collect()).collect();
        for (c, leads) in self.cars.iter_mut().zip(leads) {
            let back = c.at.inverse();
            let near: Vec<Vec3> = people.iter().map(|p| back.transform_point3(*p)).filter(|q| q.z > c.plan.lo.y - 3.0 && q.z < c.plan.hi.y + 3.0 && q.x.abs() < 4.0 && (q.y - c.plan.floor).abs() < 1.5).collect();
            for ((d, open), leads) in c.plan.doors.iter().zip(&mut c.open).zip(leads) {
                let slides = d.slide != Vec3::ZERO;
                let mid = (d.lo + d.hi) * 0.5;
                let reach = match d.way { Way::Side(_) => 2.2, _ => 1.15 } + if open.abs() > 0.1 { 0.25 } else { 0.0 };
                let who = near.iter().map(|q| Vec2::new(q.x, q.z) - mid).filter(|q| q.length() < reach).min_by(|a, b| a.length().total_cmp(&b.length()));
                let free = leads && match d.way { Way::Side(left) => sides[usize::from(!left)] > 0.3, _ => true };
                if slides {
                    *open = match d.way { Way::Side(left) => sides[usize::from(!left)], _ => step(*open, f32::from(u8::from(free && who.is_some())), dt / 0.9) };
                    continue;
                }
                let want = match who {
                    Some(q) if free => {
                        // away from whoever comes; once moving it keeps its way
                        let across = if d.hi.x - d.lo.x > d.hi.y - d.lo.y { -q.y } else { q.x };
                        if d.both_ways { if open.abs() > 0.05 { open.signum() } else { -across.signum() * d.turn.signum() } } else { 1.0 }
                    }
                    _ => 0.0,
                };
                *open = step(*open, want, dt / 0.55);
            }
        }
    }
}

fn step(x: f32, to: f32, by: f32) -> f32 {
    x + (to - x).clamp(-by, by)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::{Stock, Train};
    use std::sync::LazyLock;

    /// The cars of the grand express, worked out once.
    static CARS: LazyLock<Vec<(Stock, Plan)>> = LazyLock::new(|| {
        std::thread::scope(|s| {
            let all = [Stock::Engine, Stock::Van("1"), Stock::Sleeping("2"), Stock::Dining, Stock::Saloon].map(|c| s.spawn(move || (c, c.plan(&c.build()).expect("a floor"))));
            all.map(|h| h.join().expect("a plan")).into()
        })
    });

    fn plan(s: Stock) -> &'static Plan {
        &CARS.iter().find(|c| c.0 == s).expect("in the list").1
    }

    #[test]
    fn finished_plans_restore_every_cell_and_door() {
        for (stock, plan) in CARS.iter() {
            let bytes = plan.to_bytes();
            let restored = Plan::from_bytes(&bytes).expect("a complete carriage");
            assert_eq!(&restored, plan, "{stock:?}");
            assert_eq!(restored.to_bytes(), bytes);
        }
    }

    #[test]
    fn one_can_walk_through_every_carriage_and_into_every_room() {
        let mut shut = vec![];
        for (s, p) in CARS.iter().filter(|c| c.0 != Stock::Engine) {
            let (a, b) = (Vec2::new(0.0, 10.2), Vec2::new(0.0, -10.2));
            assert!(p.joined(a, b, SLIM), "{s:?} is blocked from end to end");
            // in at each side door
            for x in [-1.1f32, 1.1] {
                for z in [-9.12f32, 9.12] {
                    assert!(p.joined(a, Vec2::new(x, z), SLIM), "{s:?}: no way to the door at {x} {z}");
                }
            }
            for d in p.doors.iter().filter(|d| d.way == Way::Room) {
                let c = (d.lo + d.hi) * 0.5;
                let n = if d.hi.x - d.lo.x > 0.3 { Vec2::Y } else { Vec2::X };
                for e in [-0.35f32, 0.35] {
                    if !p.joined(a, c + n * e, SLIM) { shut.push((*s, c, e)); }
                }
            }
        }
        assert!(shut.is_empty(), "doors that lead nowhere: {shut:?}");
    }

    #[test]
    fn walls_and_shut_doors_hold() {
        let p = plan(Stock::Dining);
        let shut = vec![0.0; p.doors.len()];
        for z in [-6.0f32, 0.0, 5.0] {
            assert!(!p.joined(Vec2::new(0.0, 9.1), Vec2::new(1.448, z), 0.05));
        }
        let d = p.doors.iter().find(|d| d.way == Way::Room).expect("a door");
        let c = (d.lo + d.hi) * 0.5;
        assert!(p.push_out(c + Vec2::Y * 0.1, SLIM, &shut).y > 0.09);
        assert_eq!(p.push_out(c + Vec2::Y * 0.1, SLIM, &vec![1.0; p.doors.len()]), Vec2::ZERO);
    }

    fn lap() -> Alignment {
        let keys: Vec<Vec3> = (0..24).map(|i| { let a = i as f32 / 24.0 * std::f32::consts::TAU; v(420.0 * a.sin(), 3.0 * a.cos(), 300.0 * a.cos()) }).collect();
        Alignment::around(&keys, 16.0)
    }

    #[test]
    fn it_stops_at_the_mark_and_never_jerks() {
        for pace in [Pace::express(), Pace::metro()] {
            let line = lap();
            let stops = vec![Stop { at: 200.0, dwell: 12.0, sides: [true, false] }, Stop { at: 1300.0, dwell: 12.0, sides: [false, true] }];
            let mut r = Running::new(pace, stops.clone());
            let dt = 1.0 / 120.0;
            let (mut seen, mut top, mut was) = (vec![], 0.0f32, r.effort);
            for _ in 0..120 * 900 {
                let waited = r.wait.is_some();
                r.step(&line, Driver::Itself, dt);
                assert!((r.effort - was).abs() <= pace.jerk * dt * 1.01 + 1e-5 || r.effort <= pace.power / r.speed.max(0.5) + 1e-4);
                was = r.effort;
                top = top.max(r.speed);
                if !waited && r.wait.is_some() {
                    let at = stops[r.next].at;
                    assert!((r.s - at).abs() < 0.3, "stopped {} m from the mark", r.s - at);
                    seen.push(r.next);
                }
                assert!(r.speed == 0.0 || r.doors.iter().all(|d| *d <= 0.0), "a door is open at {} m/s", r.speed);
                assert!(r.accel.abs() < pace.brake * 1.05, "{}", r.accel);
            }
            assert!(seen.len() >= 4 && seen.windows(2).all(|w| w[0] != w[1]), "{seen:?}");
            assert!(top > 14.0, "{top}");
        }
    }

    #[test]
    fn a_passenger_rides_a_lap_without_slipping() {
        let line = lap();
        let train = Train { stock: vec![Stock::Sleeping("2"), Stock::Dining] };
        let mut cars = Cars::new([plan(Stock::Sleeping("2")), plan(Stock::Dining)].map(|p| Arc::new(p.clone())));
        let mut r = Running::new(Pace::express(), vec![Stop { at: 60.0, dwell: 4.0, sides: [true; 2] }]);
        let place = |cars: &mut Cars, r: &Running| for (c, s) in cars.cars.iter_mut().zip(train.running(&line, r)) { c.at = s.at; };
        place(&mut cars, &r);
        let spot = v(0.0, 1.25, -9.1);
        let mut feet = cars.cars[1].at.transform_point3(spot);
        let dt = 1.0 / 120.0;
        for _ in 0..120 * 240 {
            let from = cars.cars[1].at;
            r.step(&line, Driver::Itself, dt);
            place(&mut cars, &r);
            feet = Cars::carry(&from, &cars.cars[1].at, feet).0;
            assert_eq!(cars.on(feet), Some(1), "{} at {}", cars.cars[1].at.inverse().transform_point3(feet), r.s);
            let floor = cars.floor_below(feet + Vec3::Y * 0.3).expect("a floor");
            assert!((floor - feet.y).abs() < 0.01, "{floor} {}", feet.y);
            feet.y = floor;
        }
        let q = cars.cars[1].at.inverse().transform_point3(feet);
        assert!(q.distance(spot) < 0.05, "slipped to {q}");
    }

    #[test]
    fn doors_open_for_who_comes_and_the_last_one_stays_shut() {
        let mut cars = Cars::new([plan(Stock::Dining), plan(Stock::Saloon)].map(|p| Arc::new(p.clone())));
        cars.cars[1].at = crate::model::shift(0.0, 0.0, -20.592);
        let end = |cars: &Cars, car: usize, ahead: bool| { let c = &cars.cars[car]; c.open[c.plan.doors.iter().position(|d| d.way == Way::End(ahead)).expect("an end door")] };
        for _ in 0..120 {
            cars.work_doors([0.0; 2], &[v(0.0, 1.25, -9.0), v(0.0, 1.25, 9.1), v(1.1, 1.25, -9.1)], 1.0 / 120.0);
        }
        assert_eq!((end(&cars, 0, false), end(&cars, 0, true)), (1.0, 0.0));
        let side = |c: &Car| c.plan.doors.iter().zip(&c.open).any(|(d, o)| matches!(d.way, Way::Side(_)) && *o != 0.0);
        assert!(!side(&cars.cars[0]), "a side door opened under way");
        for _ in 0..120 {
            cars.work_doors([1.0, 0.0], &[v(1.1, 1.25, -9.1)], 1.0 / 120.0);
        }
        assert!(side(&cars.cars[0]));
    }
}
