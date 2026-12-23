// SPDX-License-Identifier: MPL-2.0
//! Buried in a storm: thrown down, under a heap of sand within seconds, and the work of getting out.
//!
//! The heap stands on the fine square of tracks ([`Marks`]). It is not even: on one side, away from
//! the wind, it is thin. Every shove lifts the body, the crust over it bulges and cracks into plates,
//! and between two shoves the sand trickles back. When the hands are through, the plates break out,
//! tumble down, break again and fall to sand.

use super::super::render::{ThingVertex, Things, kind};
use super::dust::Dust;
use super::ground::{Land, Marks};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::buried::{Act, RIM, climbed, seconds};
use std::f32::consts::{PI, TAU};

/// Height of the heap at its top, metres, and seconds until it is there.
const HEAP: f32 = 1.12;
const HEAPS: f32 = 3.4;
/// Seconds of air under it.
pub const AIR: f32 = 26.0;
/// Seconds between two shoves that both have all their strength.
const REST: f32 = 0.46;
/// Side of a plate of crust, metres.
const PLATE: f32 = 0.31;
/// How far the crust cracks round the body.
const BREAKS: f32 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Falling,
    Under,
    Climbing,
    Out,
    /// No air left.
    Lost,
}

/// A lump of crust: a flat piece with straight sides that flies, falls, breaks and crumbles.
#[derive(Clone, Debug)]
pub struct Slab {
    /// Its outline round its middle, in its own plane.
    ring: Vec<Vec2>,
    thick: f32,
    pub at: Vec3,
    by: Vec3,
    turn: Quat,
    spin: Vec3,
    /// 1 whole, 0 gone to sand.
    whole: f32,
    /// How often it may still break.
    parts: u8,
    lies: bool,
}

#[derive(Clone, Debug)]
pub struct Burial {
    pub stage: Stage,
    /// Seconds in this stage.
    pub t: f32,
    /// Where they went down, and the way they face, radians from +X towards +Z.
    pub from: [f32; 2],
    pub facing: f32,
    /// Height they kneel on.
    pub base: f32,
    /// The side where the heap is thin.
    pub thin: f32,
    /// How far up they are, 0 to 1, and the air that is left.
    pub up: f32,
    pub air: f32,
    /// The last shove, fading; its strength from 0 to 1.
    pub shove: f32,
    since: f32,
    /// Where in the loop of the work the body is.
    pub beat: f32,
    pub slabs: Vec<Slab>,
    seed: u32,
    heaped: f32,
}

fn chance(seed: u32, k: u32) -> f32 {
    let mut v = seed.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
    v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The middle of plate (`i`, `j`).
fn site(seed: u32, i: i32, j: i32) -> Vec2 {
    let k = (i.wrapping_mul(7919) ^ j.wrapping_mul(104_729)) as u32;
    Vec2::new(i as f32 + 0.5 * (j & 1) as f32 + 0.72 * (chance(seed, k) - 0.5), j as f32 * 0.87 + 0.72 * (chance(seed, k ^ 0x55aa) - 0.5)) * PLATE
}

/// Which plate a point is on, and how far the nearest crack is.
fn plate(seed: u32, p: Vec2) -> ([i32; 2], f32) {
    let j0 = (p.y / (PLATE * 0.87)).round() as i32;
    let i0 = (p.x / PLATE).round() as i32;
    let (mut best, mut next) = ((f32::MAX, [0; 2], Vec2::ZERO), (f32::MAX, Vec2::ZERO));
    for j in j0 - 2..=j0 + 2 {
        for i in i0 - 2..=i0 + 2 {
            let s = site(seed, i, j);
            let d = s.distance_squared(p);
            if d < best.0 {
                next = (best.0, best.2);
                best = (d, [i, j], s);
            } else if d < next.0 {
                next = (d, s);
            }
        }
    }
    let way = next.1 - best.2;
    (best.1, ((next.1 + best.2) * 0.5 - p).dot(way.normalize_or(Vec2::X)).max(0.0))
}

/// The outline of a plate, cut out between its neighbours.
fn outline(seed: u32, [i, j]: [i32; 2]) -> (Vec2, Vec<Vec2>) {
    let s = site(seed, i, j);
    let mut ring: Vec<Vec2> = (0..8).map(|k| Vec2::from_angle(k as f32 / 8.0 * TAU) * PLATE).collect();
    for b in j - 2..=j + 2 {
        for a in i - 2..=i + 2 {
            if [a, b] != [i, j] {
                let to = site(seed, a, b) - s;
                ring = cut(&ring, to.normalize_or(Vec2::X), to.length() * 0.5 - 0.004);
            }
        }
    }
    (s, ring)
}

/// What is left of an outline on the near side of a line.
fn cut(ring: &[Vec2], way: Vec2, at: f32) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(ring.len() + 1);
    for k in 0..ring.len() {
        let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
        let (u, v) = (a.dot(way) - at, b.dot(way) - at);
        if u <= 0.0 {
            out.push(a);
        }
        if (u <= 0.0) != (v <= 0.0) {
            out.push(a + (b - a) * (u / (u - v)));
        }
    }
    out
}

impl Burial {
    /// `toward` is where the wind blows to, radians.
    pub fn new(at: [f32; 2], facing: f32, base: f32, toward: f32, seed: u32) -> Self {
        Self { stage: Stage::Falling, t: 0.0, from: at, facing, base, thin: toward + 1.3 * (chance(seed, 3) - 0.5), up: 0.0, air: 1.0, shove: 0.0, since: 9.0, beat: 0.0, slabs: Vec::new(), seed, heaped: 0.0 }
    }

    /// They are down already: no need to fall first.
    pub fn lies(&mut self) {
        self.t = self.t.max(0.96 * seconds(Act::Fall));
    }

    /// How much of the heap lies on them, 0 to 1.
    pub fn covered(&self) -> f32 {
        match self.stage {
            Stage::Falling | Stage::Under => soft(self.heaped / HEAPS),
            _ => 0.0,
        }
    }

    /// One shove. `way` is where they push, if they push somewhere: it goes best where the sand is thin.
    pub fn heave(&mut self, way: Option<f32>) {
        if self.stage != Stage::Under || self.since < 0.12 {
            return;
        }
        let rested = soft(self.since / REST);
        let side = way.map_or(0.75, |w| 1.05 + 0.55 * (w - self.thin).cos());
        // the last of it is the heaviest: what trickled back lies loose on top
        self.up += 0.105 * rested * side * (0.75 + 0.25 * self.air);
        self.shove = rested;
        self.since = 0.0;
    }

    /// Which act of the body shows, and how far along: the act, its time from 0 to 1, and for the work
    /// under the sand how high they dig.
    pub fn act(&self) -> (Act, f32, f32) {
        match self.stage {
            Stage::Falling => (Act::Fall, (self.t / seconds(Act::Fall)).min(1.0), 0.0),
            Stage::Under | Stage::Lost => (Act::Dig, self.beat.fract(), soft(self.up * 1.15)),
            Stage::Climbing => (Act::Climb, (self.t / seconds(Act::Climb)).min(1.0), 1.0),
            Stage::Out => (Act::Climb, 1.0, 1.0),
        }
    }

    /// Where they are now: ahead of where they went down once they climb out.
    pub fn at(&self) -> [f32; 2] {
        let gone = match self.stage {
            Stage::Climbing | Stage::Out => RIM[1] * climbed(self.act().1),
            _ => 0.0,
        };
        [self.from[0] + self.facing.cos() * gone, self.from[1] + self.facing.sin() * gone]
    }

    /// Height under their knees and feet.
    pub fn floor(&self) -> f32 {
        self.base + if matches!(self.stage, Stage::Climbing | Stage::Out) { RIM[0] * climbed(self.act().1) } else { 0.0 }
    }

    /// How high the sand stands above `base` at a point beside the body.
    fn heap(&self, p: Vec2) -> f32 {
        let r = p.length();
        let k = |at: u32| chance(self.seed, at) * TAU;
        // a drift with a long tail downwind, where it is thin, and no flank steeper than sand lies
        let (s, c) = self.thin.sin_cos();
        let (tail, side) = (p.x * c + p.y * s, p.y * c - p.x * s);
        let far = (tail / if tail > 0.0 { 3.0 } else { 2.1 }).hypot(side / (2.3 + 0.2 * (tail * 1.7 + k(3)).sin())).min(1.0);
        let dome = 0.5 + 0.5 * (PI * far).cos();
        let lumps = 0.09 * (p.x * 2.3 + k(1)).sin() * (p.y * 1.9 + k(2)).cos() + 0.035 * (p.x * 5.3 - p.y * 4.1 + k(4)).sin();
        let whole = (HEAP - 0.10 * tail.clamp(-0.6, 0.6)) * dome + lumps * dome.sqrt() * (1.0 - far);
        let (id, edge) = if r < BREAKS + PLATE { plate(self.seed, p) } else { ([0; 2], 1.0) };
        let mid = site(self.seed, id[0], id[1]);
        let own = chance(self.seed, (id[0] * 31 + id[1]) as u32);
        match self.stage {
            Stage::Falling | Stage::Under | Stage::Lost => {
                let grown = soft(self.heaped / HEAPS);
                // it creeps up along the windward side first
                let mut h = whole * grown * (1.0 - (1.0 - grown) * 0.6 * soft(0.5 + tail));
                // the body under it lifts the crust, more with every shove
                h += (0.30 * self.up + 0.09 * self.shove) * (-(r / 0.62).powi(2)).exp() * grown;
                let open = soft((self.up - 0.10) / 0.75);
                if open > 0.0 && r < BREAKS + PLATE {
                    let near = soft((BREAKS * (0.35 + 0.65 * open) - mid.length()) / 0.3);
                    // plates tilt outwards and stand apart; the cracks are dark and deep
                    let tilt = (p - mid).dot(mid.normalize_or(Vec2::X)) * -0.50 * open + 0.11 * open * (own - 0.35);
                    h += near * (tilt - (0.05 + 0.20 * open) * soft(1.0 - edge / (0.045 + 0.04 * open)));
                }
                h
            }
            Stage::Climbing | Stage::Out => {
                // it has burst: a hollow with a rim of broken plates, which slumps to the height they
                // step out on
                let t = if self.stage == Stage::Out { 1.0 } else { soft(self.t / 1.8) };
                let ahead = Vec2::new(self.facing.cos(), self.facing.sin());
                let rim = 0.70 + (RIM[0] + 0.06 - 0.70) * t;
                let torn = if r < BREAKS + PLATE { (1.0 - 0.6 * t) * (0.16 * (own - 0.5) - 0.12 * soft(1.0 - edge / 0.06)) } else { 0.0 };
                let level = whole.min(rim + 0.35 * (r - 0.45).max(0.0)) + torn * soft((BREAKS + 0.1 - r) / 0.3);
                // whole plates are gone from the middle at first, then sand runs in and rounds it
                let gone = soft((0.44 - mid.length()) / 0.05) * (1.0 - t) + soft((0.52 - r) / 0.34) * t;
                let deep = 0.05 + (RIM[0] - 0.08) * soft((self.t - 1.1) / 1.2);
                let step = soft((p.dot(ahead) - 0.16) / 0.2) * soft(1.0 - (r - 0.42) / 0.5) * soft(self.t / 0.8);
                let h = (level + (deep - level) * if r < BREAKS + PLATE { gone } else { 0.0 }).max(0.0);
                h + (RIM[0] - h) * step
            }
        }
    }

    /// Goes on for `dt` seconds. What flies up goes into `dust`.
    pub fn step(&mut self, land: &Land, marks: &mut Marks, dust: &mut Vec<Dust>, dt: f32) {
        self.t += dt;
        self.since += dt;
        self.shove *= (-dt * 4.0).exp();
        match self.stage {
            Stage::Falling => {
                if self.t > 0.75 {
                    self.heaped += dt;
                }
                if self.t >= seconds(Act::Fall) {
                    (self.stage, self.t) = (Stage::Under, 0.0);
                }
            }
            Stage::Under => {
                self.heaped += dt;
                self.beat += dt / seconds(Act::Dig) * (0.30 + 1.5 * self.shove);
                self.air = (self.air - dt / AIR).max(0.0);
                // it trickles back
                self.up = (self.up - dt * 0.050).max(0.0);
                if self.up >= 1.0 {
                    self.burst(land, marks, dust);
                } else if self.air <= 0.0 {
                    (self.stage, self.t) = (Stage::Lost, 0.0);
                }
            }
            Stage::Climbing if self.t >= seconds(Act::Climb) => (self.stage, self.t) = (Stage::Out, 0.0),
            _ => {}
        }
        if self.stage != Stage::Out && !(self.stage == Stage::Climbing && self.t > 2.3) {
            // the square follows the shape, faster when it breaks
            let fast = 1.0 - (-dt * if self.stage == Stage::Climbing { 9.0 } else { 14.0 }).exp();
            let me = &*self;
            marks.shape(self.from, 3.2, |p, now| {
                let ground = land.height([me.from[0] + p.x, me.from[1] + p.y]);
                let h = me.heap(p);
                // over the body it stands on the height they kneel on, further out on the dune
                let to = (h + (me.base - ground) * soft(1.0 - (p.length() - 0.5) / 1.5)).max(0.0);
                let keep = soft((3.2 - p.length()) / 0.5);
                now + (to.max(now * (1.0 - me.covered().max(0.0))) - now) * fast * keep
            });
        }
        self.tumble(land, marks, dust, dt);
    }

    /// The hands are through: every plate over the body flies.
    fn burst(&mut self, land: &Land, marks: &Marks, dust: &mut Vec<Dust>) {
        let far = (BREAKS / PLATE).ceil() as i32 + 1;
        for j in -far..=far {
            for i in -far..=far {
                let (s, ring) = outline(self.seed, [i, j]);
                let r = s.length();
                if r > BREAKS || ring.len() < 3 {
                    continue;
                }
                let k = ((i * 131) ^ (j * 17)) as u32;
                let c = |q: u32| chance(self.seed ^ 77, k.wrapping_mul(8).wrapping_add(q));
                let out = s.normalize_or(Vec2::X);
                let p = [self.from[0] + s.x, self.from[1] + s.y];
                let hard = 1.0 - r / BREAKS;
                let along = Vec3::new(out.x, 0.0, out.y);
                self.slabs.push(Slab {
                    ring,
                    thick: 0.06 + 0.05 * c(0),
                    at: Vec3::new(p[0], land.height(p) + marks.height(p) - 0.02, p[1]),
                    by: along * (0.7 + 1.3 * hard + 0.8 * c(1)) + Vec3::Y * (0.9 + 2.3 * hard + 0.9 * c(2)),
                    turn: Quat::from_rotation_arc(Vec3::Y, (Vec3::Y - along * 0.35).normalize()),
                    spin: along.cross(Vec3::Y) * -(2.0 + 5.0 * c(3)) + Vec3::Y * (c(4) - 0.5) * 4.0,
                    whole: 1.0,
                    parts: 2,
                    lies: false,
                });
            }
        }
        // and clods between them
        for k in 0..46 {
            let c = |q: u32| chance(self.seed ^ 411, k * 16 + q);
            let (a, r) = (c(0) * TAU, 0.75 * c(1).sqrt());
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let size = 0.018 + 0.045 * c(2) * c(3);
            let p = [self.from[0] + out.x * r, self.from[1] + out.z * r];
            self.slabs.push(Slab {
                ring: (0..6).map(|i| Vec2::from_angle(i as f32 / 6.0 * TAU) * size * (0.7 + 0.6 * c(8 + i))).collect(),
                thick: size * 1.3,
                at: Vec3::new(p[0], land.height(p) + marks.height(p), p[1]),
                by: out * (0.6 + 2.4 * c(4)) + Vec3::Y * (1.0 + 3.2 * c(5)),
                turn: Quat::from_scaled_axis(out * 3.0 * c(6)),
                spin: out.cross(Vec3::Y) * -9.0 * c(7),
                whole: 1.0,
                parts: 0,
                lies: false,
            });
        }
        for k in 0..26 {
            let c = |q: u32| chance(self.seed ^ 191, k * 8 + q);
            let a = c(0) * TAU;
            dust.push(Dust { at: Vec3::new(self.from[0] + a.cos() * 0.4 * c(1), self.base + 0.8 + 0.4 * c(2), self.from[1] + a.sin() * 0.4 * c(1)), by: Vec3::new(a.cos() * 1.6 * c(3), 0.8 + 1.6 * c(4), a.sin() * 1.6 * c(3)), age: 0.0, last: 1.2 + 1.2 * c(5), wide: 0.5 + 0.5 * c(6), seed: c(7) });
        }
        (self.stage, self.t, self.up, self.shove) = (Stage::Climbing, 0.0, 1.0, 1.0);
    }

    /// Slabs fly, hit the slope, break in two, slide and fall to sand.
    fn tumble(&mut self, land: &Land, marks: &Marks, dust: &mut Vec<Dust>, dt: f32) {
        let mut fresh = Vec::new();
        for (n, s) in self.slabs.iter_mut().enumerate() {
            if !s.lies {
                s.by.y -= 9.81 * dt;
                s.at += s.by * dt;
                s.turn = (Quat::from_scaled_axis(s.spin * dt) * s.turn).normalize();
            }
            let p = [s.at.x, s.at.z];
            let ground = land.height(p) + if marks.holds(p) { marks.height(p) } else { 0.0 };
            if s.at.y < ground + s.thick * 0.3 {
                s.at.y = ground + s.thick * 0.3;
                let g = land.grade(p);
                let up = Vec3::new(-g[0], 1.0, -g[1]).normalize();
                let hit = -s.by.dot(up);
                if hit > 1.7 && s.parts > 0 {
                    // it breaks where it is longest
                    let k = (n as u32).wrapping_mul(97) ^ (s.at.x * 991.0) as i32 as u32;
                    let way = Vec2::from_angle(chance(self.seed, k) * PI);
                    let other = cut(&s.ring, -way, 0.012);
                    s.ring = cut(&s.ring, way, -0.012);
                    s.parts -= 1;
                    if other.len() >= 3 {
                        let side = s.turn * Vec3::new(way.x, 0.0, way.y);
                        fresh.push(Slab { ring: other, by: s.by * 0.3 + side * 0.5 + up * hit * 0.25, spin: s.spin * -0.6 + side * 3.0, ..s.clone() });
                        s.by -= side * 0.4;
                    }
                    dust.push(Dust { at: s.at, by: up * 0.5, age: 0.0, last: 0.9, wide: 0.25, seed: chance(self.seed, k ^ 5) });
                }
                s.by += up * hit.max(0.0) * 1.12;
                // sand brakes hard, and a steep flank lets them go on
                let flat = s.by - up * s.by.dot(up);
                s.by -= flat * (dt * 9.0).min(1.0);
                s.spin *= (-dt * 9.0).exp();
                s.by += Vec3::new(-g[0], 0.0, -g[1]) * dt * 3.0;
                // it comes to lie flat on the slope
                let top = s.turn * Vec3::Y;
                let to = if top.dot(up) < 0.0 { -up } else { up };
                s.turn = (Quat::IDENTITY.slerp(Quat::from_rotation_arc(top, to), (dt * 6.0).min(1.0)) * s.turn).normalize();
                s.whole -= dt * 0.16;
                s.lies = s.by.length() < 0.05;
            }
            if s.lies {
                s.whole -= dt * 0.10;
            }
        }
        self.slabs.append(&mut fresh);
        self.slabs.retain(|s| s.whole > 0.0 && s.ring.len() >= 3);
    }

    pub fn show(&self, t: &mut Things) {
        for s in &self.slabs {
            let size = s.whole.min(1.0).powf(0.45);
            let mid = s.ring.iter().sum::<Vec2>() / s.ring.len() as f32;
            let at = |p: Vec2, y: f32| s.at + s.turn * Vec3::new(p.x * size, y * size, p.y * size);
            let mut push = |p: Vec3, n: Vec3| {
                t.vertices.push(ThingVertex { pos: p.to_array(), normal: n.to_array(), uv: [0.0; 2], color: [1.0, 1.0, 1.0, 0.0], kind: [kind::SAND, 0.0, 0.0, 0.0] });
                t.vertices.len() as u32 - 1
            };
            let n = s.ring.len();
            // the top is worn round at its rim, the underside is a lump
            for (y, inner) in [(0.5, 0.80), (-0.5, 0.62)] {
                let up = s.turn * Vec3::Y * y * 2.0;
                let c = push(at(mid, y * s.thick * if y < 0.0 { 1.5 } else { 1.12 }), up);
                let rings: Vec<(u32, u32)> = s.ring.iter().map(|p| {
                    let out = s.turn * Vec3::new((*p - mid).x, 0.0, (*p - mid).y).normalize_or(Vec3::X);
                    (push(at(mid + (*p - mid) * inner, y * s.thick), (up + out * 0.35).normalize()), push(at(*p, y * s.thick * 0.35), (out + up * 0.35).normalize()))
                }).collect();
                for k in 0..n {
                    let ((a, b), (c2, d)) = (rings[k], rings[(k + 1) % n]);
                    let flip = |x: u32, z: u32| if y > 0.0 { [z, x] } else { [x, z] };
                    let [p, q] = flip(a, c2);
                    t.indices.extend([c, p, q]);
                    let [p, q] = flip(b, d);
                    let [u, v] = flip(a, c2);
                    t.indices.extend([u, p, q, u, q, v]);
                }
                if y < 0.0 {
                    // the broken side between top and underside
                    let first = rings[0].1 - (n as u32 * 2 + 1);
                    for k in 0..n as u32 {
                        let next = (k + 1) % n as u32;
                        let (a, b, c, d) = (first + 2 * k, first + 2 * next, rings[k as usize].1, rings[next as usize].1);
                        t.indices.extend([a, b, c, b, d, c]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Dunes;
    use super::*;

    fn flat() -> (Land, Marks) {
        let mut d = Dunes::new(64, 2.0);
        d.sand.fill(20.0);
        let mut m = Marks::new(512, 0.05);
        m.follow([60.0, 60.0], 0.0);
        (Land::new(d, vec![0.0; 64 * 64]), m)
    }

    fn play(every: f32, way: Option<f32>) -> (Burial, f32, f32) {
        let (land, mut marks) = flat();
        let mut dust = Vec::new();
        let mut b = Burial::new([60.0, 60.0], 0.4, 20.0, 0.0, 7);
        let (mut t, mut wait, mut most) = (0.0, 0.0, 0.0f32);
        while t < 60.0 && !matches!(b.stage, Stage::Out | Stage::Lost) {
            wait -= 1.0 / 60.0;
            if b.stage == Stage::Under && wait <= 0.0 {
                b.heave(way);
                wait = every;
            }
            b.step(&land, &mut marks, &mut dust, 1.0 / 60.0);
            if b.stage == Stage::Under {
                most = most.max(marks.height([60.0, 60.0]));
            }
            t += 1.0 / 60.0;
        }
        (b, t, most)
    }

    #[test]
    fn whoever_works_gets_out_and_whoever_does_not_stays() {
        let (b, t, deep) = play(0.5, Some(0.0));
        assert_eq!(b.stage, Stage::Out);
        assert!((6.0..16.0).contains(&t) && deep > 0.9, "{t} s, {deep} m deep");
        assert!((b.floor() - 20.0 - RIM[0]).abs() < 1e-3, "{} over the rim", b.floor() - 20.0 - RIM[0]);
        let slow = play(0.5, Some(b.thin + PI)).1;
        assert!(slow > t + 2.0, "{slow} against the thick side, {t} through the thin one");
        assert_eq!(play(4.0, None).0.stage, Stage::Lost);
    }

    #[test]
    fn hammering_is_no_better_than_a_steady_rhythm() {
        assert!(play(0.13, Some(0.0)).1 > play(0.48, Some(0.0)).1 - 1.0);
    }

    #[test]
    fn plates_fit_together_and_break_into_ever_smaller_ones() {
        let area = |r: &[Vec2]| (0..r.len()).map(|k| r[k].perp_dot(r[(k + 1) % r.len()])).sum::<f32>() * 0.5;
        let (mut all, mut count) = (0.0, 0);
        for j in -6..=6 {
            for i in -6..=6 {
                let (s, ring) = outline(3, [i, j]);
                all += area(&ring);
                count += 1;
                assert_eq!(plate(3, s).0, [i, j]);
                let (a, b) = (cut(&ring, Vec2::X, 0.0), cut(&ring, -Vec2::X, 0.0));
                assert!((area(&a) + area(&b) - area(&ring)).abs() < 1e-4);
            }
        }
        let each = all / count as f32 / (PLATE * PLATE * 0.87);
        assert!((0.80..1.0).contains(&each), "{each}");
    }
}
