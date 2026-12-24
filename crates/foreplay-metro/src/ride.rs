// SPDX-License-Identifier: MPL-2.0
//! The trains: one on each track, running round and round between the two stations, and where
//! every part of them is at this moment.

use crate::draw::{Glow, Mover};
use crate::level::{Stock, Which};
use crate::line::Line;
use crate::pack::{Pack, Stretch};
use crate::rails::{WHEEL, WHEELBASE, ahead};
use crate::station::{StationSpec, TRACK};
use crate::walk::Floor;
use bevy_math::{Affine3A, Mat3, Mat3A, Vec2, Vec3};
use foreplay_rail::alignment::Alignment;
use foreplay_rail::model::{Door, Way};
use foreplay_rail::ride::{Cars, Driver, Pace, Plan, Running, Stop};
use std::sync::Arc;

/// Seconds at a platform.
const DWELL: f32 = 22.0;

/// Brightness of the lamps in a car, as in `level.wgsl`.
const LAMPS: f32 = 0.55;

/// Kinds of moving things, as in [`Pack::moving`].
const BODY: usize = 0;
const LEAF: usize = 1;
const TRUCK: usize = 3;
const AXLE: usize = 4;

/// A train on its own track.
#[derive(Clone, Debug)]
pub struct Train {
    pub run: Running,
    /// Its track, drawn the way it runs.
    way: Alignment,
    /// Distance along the middle of the line for every metre of the track.
    along: Vec<f32>,
    /// Which way it runs along the line, +1 or -1.
    pub heads: f32,
    /// Front of the train where it goes back to the beginning, and how far.
    leap: [f32; 2],
    /// How far the wheels have rolled.
    rolled: f32,
    /// Stations it calls at, half the length of a car, from car to car, and between trucks.
    calls: usize,
    half: f32,
    pitch: f32,
    trucks: f32,
}

impl Train {
    fn new(l: &Line, k: &Stock, back: bool) -> Self {
        let track = &l.tracks[usize::from(back)];
        let mut keys: Vec<Vec3> = (0..=(track.len() / 2.0) as usize).map(|i| track.point(i as f32 * 2.0)).collect();
        if back {
            keys.reverse();
        }
        let way = if back { Alignment::through(&keys, 9.0) } else { track.clone() };
        // follow the middle line beside the track
        let mut s = if back { l.way.len() } else { 0.0 };
        let heads = if back { -1.0 } else { 1.0 };
        let along: Vec<f32> = (0..=way.len() as usize).map(|i| {
            let p = way.point(i as f32);
            for d in [1.0, 0.1, 0.01] {
                while l.way.point(s + heads * d).distance_squared(p) < l.way.point(s).distance_squared(p) {
                    s += heads * d;
                }
            }
            s
        }).collect();
        let find = |s: f64| {
            let s = s as f32;
            let i = along.iter().position(|a| (a - s) * heads >= 0.0).unwrap_or(along.len() - 1).max(1);
            let (a, b) = (along[i - 1], along[i]);
            i as f32 - 1.0 + ((s - a) / (b - a)).clamp(0.0, 1.0)
        };
        let (pitch, length) = (k.pitch() as f32, k.length as f32);
        let half = (pitch * (k.cars as f32 - 1.0) + length) * 0.5;
        let order = if back { [1, 0] } else { [0, 1] };
        let round = order.map(|k| find(l.round[k]));
        let leap = [round[1] + half, round[1] - round[0]];
        let calls = l.stops.len();
        let mut stops: Vec<Stop> = order.iter().filter(|k| **k < calls).map(|k| Stop { at: find(l.stops[*k]) + half, dwell: DWELL, sides: [false, true] }).collect();
        // the first stop again, one round on
        stops.push(Stop { at: stops[0].at + leap[1], ..stops[0] });
        // on its way in when the game begins, so that nobody waits long for the first
        let mut run = Running::new(Pace { top: k.top as f32, ..Pace::metro() }, stops);
        (run.wait, run.speed) = (None, 11.0f32.min(k.top as f32));
        run.s -= if back { 60.0 } else { 175.0 };
        Self { run, way, along, heads, leap, rolled: 0.0, calls, half: length * 0.5, pitch, trucks: k.trucks as f32 }
    }

    fn step(&mut self, dt: f32) {
        let was = self.run.s;
        self.run.step(&self.way, Driver::Itself, dt);
        self.rolled = (self.rolled + self.run.s - was) % (std::f32::consts::TAU * WHEEL as f32);
        if self.run.s > self.leap[0] {
            self.run.s -= self.leap[1];
            if self.run.next == self.calls {
                self.run.next = 0;
            }
        }
    }

    /// Stations it calls at on its way round.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Middle of car `k`, along the track.
    fn middle(&self, k: usize) -> f32 {
        self.run.s - self.half - self.pitch * k as f32
    }

    /// Frame of car `k` in the world, in the axes of the railway kit: z ahead, x left.
    fn frame(&self, k: usize) -> Affine3A {
        let m = self.middle(k);
        world() * self.way.chord(m, self.trucks * 0.5) * self.run.rock(k, m)
    }

    /// Distance along the middle of the line.
    fn on_line(&self, s: f32) -> f32 {
        let i = (s.max(0.0) as usize).min(self.along.len() - 2);
        self.along[i] + (self.along[i + 1] - self.along[i]) * (s - i as f32)
    }
}

/// From the axes of the railway kit to ours.
fn world() -> Affine3A {
    Affine3A::from_mat3(ahead().as_mat3())
}

/// Both trains, for the eye and for people on foot.
#[derive(Clone, Debug)]
pub struct Trains {
    pub trains: Vec<Train>,
    /// Cars in each.
    pub many: usize,
    /// All cars, those of the first train first.
    pub cars: Cars,
    bore: Vec<Stretch>,
    round: Vec<bool>,
    slide: f32,
}

impl Trains {
    #[must_use]
    pub fn new(l: &Line, p: &Pack, which: Which) -> Self {
        let k = which.stock();
        let plan = Arc::new(plan(p, &k));
        let mut t = Self {
            trains: (0..which.trains()).map(|i| Train::new(l, &k, i == 1)).collect(),
            many: k.cars,
            cars: Cars::new(std::iter::repeat_n(plan, k.cars * which.trains())),
            bore: p.bore.clone(),
            round: p.volumes.iter().map(|v| v.round > 0.0).collect(),
            slide: k.slide as f32,
        };
        t.stand();
        t
    }

    fn stand(&mut self) {
        for (i, c) in self.cars.cars.iter_mut().enumerate() {
            c.at = self.trains[i / self.many].frame(i % self.many);
        }
    }

    /// One step of time. Takes along whoever stands at `feet` in a car: gives their new place and
    /// how far they have been turned about the upright.
    pub fn step(&mut self, feet: Vec3, dt: f32) -> Option<(usize, Vec3, f32)> {
        let on = self.cars.on(feet);
        let was = on.map(|k| self.cars.cars[k].at);
        self.trains.iter_mut().for_each(|t| t.step(dt));
        self.stand();
        for (i, c) in self.cars.cars.iter_mut().enumerate() {
            let d = self.trains[i / self.many].run.doors;
            for (o, door) in c.open.iter_mut().zip(&c.plan.doors) {
                *o = match door.way { Way::Side(left) => d[usize::from(!left)], _ => 0.0 };
            }
        }
        let (on, was) = (on?, was?);
        let (p, turn) = Cars::carry(&was, &self.cars.cars[on].at, feet);
        Some((on, p, turn))
    }

    /// Light a car passes through: volume behind and ahead of it, mirror picture, and where on
    /// its own x one gives way to the other.
    fn light(&self, t: &Train, s: f32, half: f32) -> ([u32; 4], f32) {
        let at = |x: f32| self.bore.partition_point(|b| b.from <= x).max(1) - 1;
        let here = t.on_line(s);
        let kind = |i: usize| self.round[self.bore[i].volume as usize];
        let ends = [at(here - half * t.heads), at(here + half * t.heads)];
        let mid = at(here);
        if kind(ends[0]) == kind(ends[1]) {
            let b = self.bore[mid];
            return ([b.volume, b.volume, b.mirror, 0], 1e9);
        }
        // the first stretch, going up the line, that is of the other kind
        let (lo, hi) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
        let k = (lo + 1..=hi).find(|i| kind(*i) != kind(lo)).unwrap_or(hi);
        let (a, b) = if t.heads > 0.0 { (k - 1, k) } else { (k, k - 1) };
        ([self.bore[a].volume, self.bore[b].volume, self.bore[mid].mirror, 0], (self.bore[k].from - here) * t.heads)
    }

    /// Everything to draw. `near` leaves out cars farther from there than `reach`.
    #[must_use]
    pub fn movers(&self, near: Vec3, reach: f32) -> Vec<(Mover, usize)> {
        // the first is the world itself
        let mut out = vec![(Mover::default(), 0)];
        // pieces of the car are laid with x ahead, z right
        let laid = Mat3A::from(ahead().transpose().as_mat3());
        for (i, c) in self.cars.cars.iter().enumerate() {
            if Vec3::from(c.at.translation).distance(near) > reach {
                continue;
            }
            let t = &self.trains[i / self.many];
            let m = t.middle(i % self.many);
            let (light, cut) = self.light(t, m, t.half + 0.02);
            let mut put = |at: Affine3A, light: [u32; 4], cut: f32, kind: usize| {
                let a = at.matrix3.transpose();
                let row = |r: Vec3, w: f32| [r.x, r.y, r.z, w];
                let o = at.translation;
                out.push((Mover { m: [row(a.x_axis.into(), o.x), row(a.y_axis.into(), o.y), row(a.z_axis.into(), o.z)], light, cut: [cut, 0.0, LAMPS, 0.0] }, kind));
            };
            let at = c.at * Affine3A { matrix3: laid, translation: Vec3::ZERO.into() };
            put(at, light, cut, BODY);
            for (yaw, open, cut) in [(0.0, t.run.doors[1], cut), (std::f32::consts::PI, t.run.doors[0], -cut)] {
                // turned half round, what was behind the cut lies ahead of it
                let light = if yaw > 0.0 { [light[1], light[0], light[2], 0] } else { light };
                for (k, h) in [-1.0, 1.0].into_iter().enumerate() {
                    let open = open * open * (3.0 - 2.0 * open);
                    put(at * Affine3A::from_rotation_y(yaw) * Affine3A::from_translation(Vec3::X * h * open * self.slide), light, cut, LEAF + k);
                }
            }
            for x in [-0.5, 0.5] {
                let s = m + t.trucks * x;
                let (light, cut) = self.light(t, s, 1.5);
                let truck = world() * t.way.chord(s, WHEELBASE * 0.5) * Affine3A { matrix3: laid, translation: Vec3::ZERO.into() };
                put(truck, light, cut, TRUCK);
                for a in [-0.5, 0.5] {
                    put(truck * Affine3A::from_translation(Vec3::new(WHEELBASE * a, WHEEL as f32, 0.0)) * Affine3A::from_rotation_z(-t.rolled / WHEEL as f32), light, cut, AXLE);
                }
            }
        }
        out
    }

    /// What the trains light up as they pass.
    #[must_use]
    pub fn glow(&self) -> Glow {
        let mut g = Glow::default();
        let row = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        for (i, c) in self.cars.cars.iter().enumerate() {
            let ahead = c.at.transform_vector3(Vec3::Z);
            g.cars[i * 2] = row(c.at.transform_point3(Vec3::Y * 2.35), 1.0);
            g.cars[i * 2 + 1] = row(ahead, 0.0);
            if i % self.many == 0 {
                let k = i / self.many * 2;
                g.heads[k] = row(c.at.transform_point3(Vec3::new(0.0, 1.0, self.trains[0].half + 0.22)), 38.0);
                g.heads[k + 1] = row(ahead, 0.0);
            }
        }
        g
    }

    /// Which train car `k` belongs to.
    #[must_use]
    pub fn train_of(&self, k: usize) -> &Train {
        &self.trains[k / self.many]
    }
}

/// The car's floor with what stands on it, taken from the car that is drawn.
fn plan(p: &Pack, s: &Stock) -> Plan {
    let floor = s.floor as f32;
    // out to the edge of the platform, so that nobody falls between
    let half = Vec2::new((StationSpec::default().edge() - TRACK) as f32 + 0.01, s.length as f32 * 0.5);
    let mut plan = Plan::new(-half, half, floor);
    let inside = Floor::new(p, p.grounds.len() - 1);
    let step = 0.05;
    let n = (half * 2.0 / step).ceil().as_uvec2();
    for i in 0..n.x {
        // left in the plan is -z in the car, ahead is +x
        let x = -half.x + (i as f32 + 0.5) * step;
        let solid = |k: u32| {
            let z = -half.y + (k as f32 + 0.5) * step;
            x.abs() > 1.50 || z.abs() > half.y - 0.12 || inside.solid(Vec3::new(z, 0.0, -x), floor + 0.25, floor + 1.45)
        };
        let mut from = None;
        for k in 0..=n.y {
            let full = k < n.y && solid(k);
            match from {
                None if full => from = Some(k),
                Some(a) if !full => {
                    let at = |k: u32| -half.y + k as f32 * step;
                    plan.fill(Vec2::new(x - step * 0.5, at(a)), Vec2::new(x + step * 0.5, at(k)), true);
                    from = None;
                }
                _ => {}
            }
        }
    }
    let wide = s.door_width as f32 * 0.5 - 0.03;
    for left in [true, false] {
        for z in &s.doors {
            let z = *z as f32;
            let x = if left { 1.0 } else { -1.0 };
            let (a, b) = (Vec2::new(x * 1.28, z - wide), Vec2::new(x * half.x, z + wide));
            plan.fill(a.min(b), a.max(b), false);
            let (a, b) = (Vec2::new(x * 1.42, z - wide), Vec2::new(x * 1.52, z + wide));
            plan.doors.push(Door { bone: 0, way: Way::Side(left), lo: a.min(b), hi: a.max(b), hinge: Vec3::ZERO, turn: 0.0, both_ways: false, slide: Vec3::Z * s.door_width as f32 * 0.5 });
        }
    }
    plan
}

/// Only the turn of a frame about the upright matters to a head that keeps its balance; this is
/// how far the car leans, softened.
#[must_use]
pub fn lean(at: &Affine3A) -> Vec3 {
    (Vec3::Y * 0.45 + Mat3::from(at.matrix3).y_axis * 0.55).normalize()
}
