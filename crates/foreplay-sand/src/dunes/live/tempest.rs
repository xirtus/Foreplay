// SPDX-License-Identifier: MPL-2.0
//! A tornado comes through a camp: tents tear loose, jars and bundles roll and fly, people lean into
//! the wind, run, are carried off, come down in the sand and get up again.
//!
//! All of it feels one wind ([`Air`]), so whatever stirs that wind moves everything here.

use super::super::Dunes;
use super::super::render::{ThingVertex, Things, Twister, kind};
use super::ground::Land;
use super::tent::Tent;
use super::{BRACES, CLIMBS, FALLS, RUNS, SWEEPS, WORKS, dust::Dust};
use bevy_math::{Quat, Vec3};
use foreplay_ground::{Air, Tornado, Wind};
use foreplay_motion::buried::{Act, RIM, climbed, seconds};
use foreplay_persona::robe::Sheet;
use foreplay_persona::robe::puppet::Puppet;
use std::f32::consts::{PI, TAU};

/// Seconds a tornado takes to come down from the sky, lasts, and takes to let go; and the calm after.
const FORMS: f32 = 5.0;
const LASTS: f32 = 78.0;
const FADES: f32 = 9.0;
const CALM: f32 = 26.0;
/// Radius of its fastest wind, metres, that wind, m/s, how high it stands, and its walk, m/s.
const CORE: f32 = 8.5;
const SPEED: f32 = 54.0;
const TALL: f32 = 160.0;
const WALK: f32 = 7.0;
/// Hips over the soles, metres: a body turns about them.
const HIPS: f32 = 0.95;
/// Wind that takes people off their feet, m/s.
pub const TAKES: f32 = 33.0;

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn off(a: f32, b: f32) -> f32 {
    (b - a + PI).rem_euclid(TAU) - PI
}

/// Something that the wind has, turning over as it goes.
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    /// Its middle.
    pub at: Vec3,
    pub by: Vec3,
    pub turn: Quat,
    pub spin: Vec3,
    /// Seconds in all, and seconds it has hardly moved.
    pub t: f32,
    pub still: f32,
    /// How far its middle stays off the ground, metres, and square metres of drag for each kilogram.
    pub round: f32,
    pub light: f32,
}

impl Flight {
    /// Goes on for `dt` seconds in the wind `air`.
    pub fn step(&mut self, air: Vec3, land: &Land, dt: f32) {
        self.t += dt;
        let past = air - self.by;
        let pull = past * (0.6 * self.light * past.length());
        self.by += (pull.clamp_length_max(60.0) - Vec3::Y * 9.81) * dt;
        // gusts have hold of one end more than the other
        let uneven = Vec3::new((self.t * 3.1).sin(), 0.35 * (self.t * 2.3 + 1.0).cos(), (self.t * 2.7 + 2.0).cos());
        self.spin += (Vec3::Y.cross(past) * 0.10 + uneven * past.length() * 0.10) * (self.light * 40.0).min(1.6) * dt;
        self.spin *= (-dt * 0.9).exp();
        self.spin = self.spin.clamp_length_max(6.5);
        self.at += self.by * dt;
        let floor = land.height([self.at.x, self.at.z]) + self.round;
        if self.at.y < floor {
            let g = land.grade([self.at.x, self.at.z]);
            let n = Vec3::new(-g[0], 1.0, -g[1]).normalize();
            self.at.y = floor;
            let into = self.by.dot(n).min(0.0);
            // sand swallows the blow; what is left slides and rolls
            self.by -= n * into * 1.12;
            let hold = (0.62 * 9.81 * dt + 0.5 * -into).min(self.by.length());
            self.by -= self.by.normalize_or_zero() * hold;
            let roll = n.cross(self.by) / self.round;
            self.spin += (roll.clamp_length_max(6.0) - self.spin) * (dt * 7.0).min(1.0);
        }
        self.turn = (Quat::from_scaled_axis(self.spin * dt) * self.turn).normalize();
        self.still = if self.by.length() < 0.8 && self.at.y < floor + 0.1 { self.still + dt } else { 0.0 };
    }
}

/// What someone in the camp is doing.
#[derive(Clone, Copy, Debug)]
enum Does {
    Stands,
    Runs,
    Flies(Flight),
    /// Lies in the sand; the seconds so far, and the turn they came down with.
    Lies(f32, Quat),
    Climbs(f32),
}

#[derive(Clone, Debug)]
struct Folk {
    puppet: Puppet,
    at: [f32; 2],
    facing: f32,
    speed: f32,
    beat: f32,
    does: Does,
    lean: Vec3,
    /// Height of the sand where they are.
    ground: f32,
    seed: f32,
    colors: [[f32; 3]; 2],
}

/// Which moments of a puppet make someone who walks, runs or braces.
pub fn gait(p: &Puppet, beat: f32, speed: f32, brace: f32, time: f32) -> [(usize, f32); 4] {
    let first = p.walk + FALLS + 3 * WORKS + CLIMBS;
    let of = |from: usize, n: usize, w: f32| {
        let u = beat.rem_euclid(1.0) * n as f32;
        [(from + u as usize % n, w * (1.0 - u.fract())), (from + (u as usize + 1) % n, w * u.fract())]
    };
    let goes = (speed * 1.8).min(1.0);
    let run = soft((speed - 2.1) / 0.7);
    if run > 0.0 {
        let ([a, b], [c, d]) = (of(0, p.walk, 1.0 - run), of(first + BRACES + SWEEPS, RUNS, run));
        return [a, b, c, d];
    }
    let still = (1.0 - goes) * (1.0 - brace);
    let [a, b] = of(0, p.walk, goes * (1.0 - brace));
    if still > brace { [a, b, (p.still(), still + brace), (0, 0.0)] } else { [a, b, (first + usize::from((time * 1.3).sin() > 0.0), brace + still), (0, 0.0)] }
}

/// Metres of a step and the next one, at a speed.
pub fn stride(speed: f32) -> f32 {
    1.4 + 1.1 * soft((speed - 2.1) / 0.7)
}

/// Which moments make someone in the air, `t` seconds after they lost the ground; they curl up as they come to rest.
pub fn flung(p: &Puppet, t: f32, curl: f32) -> [(usize, f32); 4] {
    let first = p.walk + FALLS + 3 * WORKS + CLIMBS + BRACES;
    let u = (t / seconds(Act::Swept)).fract() * SWEEPS as f32;
    [(first + u as usize % SWEEPS, (1.0 - curl) * (1.0 - u.fract())), (first + (u as usize + 1) % SWEEPS, (1.0 - curl) * u.fract()), (p.walk + FALLS - 1, curl), (0, 0.0)]
}

/// The body and clothes of someone, turned about a point of their own and put at a place.
pub fn show(t: &mut Things, p: &Puppet, [cloak, scarf]: [[f32; 3]; 2], turn: Quat, about: Vec3, at: Vec3) {
    let put = |v: Vec3| turn * (v - about) + at;
    let base = t.vertices.len() as u32;
    for (i, ((q, n), c)) in p.skin.iter().zip(&p.skin_normals).zip(&p.colors).enumerate() {
        t.vertices.push(ThingVertex { pos: put(*q).to_array(), normal: (turn * *n).to_array(), uv: p.on_body(i), color: [c[0], c[1], c[2], 0.0], kind: [kind::PERSON, 0.0, 0.0, 0.0] });
    }
    t.indices.extend(p.triangles.iter().flatten().map(|i| i + base));
    let mut cloth = |s: &Sheet, color: [f32; 3], seed: f32| {
        let base = t.vertices.len() as u32;
        for ((p, n), uv) in s.points.iter().zip(&s.normals).zip(&s.uv) {
            t.vertices.push(ThingVertex { pos: put(*p).to_array(), normal: (turn * *n).to_array(), uv: *uv, color: [color[0], color[1], color[2], 0.0], kind: [kind::CLOTH, 8.0, seed, 0.0] });
        }
        t.indices.extend(s.triangles.iter().flatten().map(|i| i + base));
    };
    cloth(&p.cloak_now, cloak, 0.13);
    cloth(&p.head_now, scarf, 0.53);
    let line: Vec<Vec3> = p.cord_now.iter().map(|p| put(*p)).collect();
    for up in [-0.0065, 0.0065] {
        super::tube(t, &line, turn * Vec3::Y * up, 0.0075, true, kind::DARK);
    }
}

/// Jars, bundles and baskets.
#[derive(Clone, Copy, Debug)]
struct Goods {
    what: usize,
    size: f32,
    seed: f32,
    flight: Flight,
    /// The wind has not had it yet.
    stands: bool,
}

/// Half the width of each at even steps from the bottom to the top, as a share of its height.
const SHAPES: [[f32; 9]; 3] = [
    [0.16, 0.30, 0.41, 0.45, 0.41, 0.28, 0.15, 0.13, 0.19],
    [0.40, 0.56, 0.61, 0.62, 0.60, 0.55, 0.42, 0.12, 0.20],
    [0.40, 0.45, 0.50, 0.53, 0.55, 0.55, 0.52, 0.46, 0.47],
];

impl Goods {
    fn show(&self, t: &mut Things) {
        let (n, m) = (9u32, 14u32);
        let base = t.vertices.len() as u32;
        let r = SHAPES[self.what];
        let look = [kind::CLAY, kind::CLOTH, kind::ROPE][self.what];
        for j in 0..n {
            let k = j as usize;
            let slope = (r[(k + 1).min(8)] - r[k.saturating_sub(1)]) / 0.25;
            for i in 0..=m {
                let a = i as f32 / m as f32 * TAU;
                // no two sides alike: pressed clay, stuffed cloth, bent cane
                let bulge = 1.0 + [0.012, 0.09, 0.03][self.what] * ((a * 2.0 + self.seed * 9.0).sin() + (a * 3.0 + j as f32 * 0.8).cos());
                let out = Vec3::new(a.cos(), 0.0, a.sin());
                let p = (out * r[k] * bulge + Vec3::Y * (j as f32 / 8.0 - 0.5)) * self.size;
                let nrm = (out - Vec3::Y * slope).normalize();
                t.vertices.push(ThingVertex { pos: (self.flight.turn * p + self.flight.at).to_array(), normal: (self.flight.turn * nrm).to_array(), uv: [a * r[3] * self.size, j as f32 / 8.0 * self.size], color: [0.34, 0.10 + 0.16 * self.seed, 0.05 + 0.10 * self.seed, 0.0], kind: [look, if self.what == 1 { 3.0 + (self.seed * 2.9).floor() } else { 0.0 }, self.seed, 0.0] });
            }
        }
        for j in 0..n - 1 {
            for i in 0..m {
                let a = base + j * (m + 1) + i;
                t.indices.extend([a, a + m + 1, a + 1, a + 1, a + m + 1, a + m + 2]);
            }
        }
    }
}

/// The camp and what comes over it.
#[derive(Clone, Debug)]
pub struct Tempest {
    pub camp: [f32; 2],
    pub tornado: Option<Tornado>,
    pub air: Air,
    /// Seconds of this tornado, or of the calm.
    since: f32,
    pub count: u32,
    tents: Vec<Tent>,
    folk: Vec<Folk>,
    goods: Vec<Goods>,
    /// It has been through the camp and goes after the player.
    past: bool,
}

/// The place for a camp near `p`: where the ground is most even, and from where to look at it.
pub fn site(d: &Dunes, p: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let h = |x: f32, z: f32| d.smooth_height(x, z);
    let mut best = (f32::MAX, p);
    for k in 0..29 * 29 {
        let c = [p[0] + (k % 29) as f32 * 4.0 - 56.0, p[1] + (k / 29) as f32 * 4.0 - 56.0];
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for a in 0..12 {
            let (s, e) = (a as f32 / 12.0 * TAU).sin_cos();
            for r in [6.0, 13.0] {
                let y = h(c[0] + r * e, c[1] + r * s);
                (lo, hi) = (lo.min(y), hi.max(y));
            }
        }
        if hi - lo < best.0 {
            best = (hi - lo, c);
        }
    }
    let c = best.1;
    // a little above it, with nothing in between
    let from = (0..36)
        .map(|k| {
            let (s, e) = (k as f32 / 36.0 * TAU).sin_cos();
            let at = |r: f32| h(c[0] + r * e, c[1] + r * s);
            let up = at(27.0) - h(c[0], c[1]);
            let hides = [8.0, 14.0, 20.0].iter().map(|&r| at(r) - h(c[0], c[1]) - (up + 1.0) * r / 27.0).fold(0.0f32, f32::max);
            (-(up - 3.0).abs() - 6.0 * hides, [c[0] + 27.0 * e, c[1] + 27.0 * s])
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(p, |b| b.1);
    (c, from)
}

impl Tempest {
    /// The camp, seen from `from`.
    pub fn new(camp: [f32; 2], from: [f32; 2], land: &Land, one: &Puppet) -> Self {
        let to = (from[1] - camp[1]).atan2(from[0] - camp[0]);
        let ground = |p: [f32; 2]| land.height(p);
        let on = |ahead: f32, side: f32| {
            let (s, c) = to.sin_cos();
            [camp[0] + c * ahead - s * side, camp[1] + s * ahead + c * side]
        };
        let tents = [(-5.5, -1.5, 0.12, 9.6, 5.6), (1.5, -11.5, 0.85, 7.2, 4.6), (0.5, 10.5, -0.75, 7.8, 4.8), (-13.0, 9.5, -0.2, 6.2, 4.2)]
            .iter()
            .enumerate()
            .map(|(k, &(a, b, turn, long, deep))| Tent::pitch(on(a, b), to + turn, long, deep, 3 + k as u32 * 7, &ground))
            .chain([(3.2, -0.5, 0.4), (2.0, -6.0, 1.7), (3.8, 6.0, 1.1)].iter().enumerate().map(|(k, &(a, b, turn))| Tent::rug(on(a, b), to + turn, 40 + k as u32, &ground)))
            .collect();
        let far = one.plain();
        let folk = [(6.0, -3.0, [0.30, 0.05, 0.035], [0.74, 0.70, 0.60]), (4.5, 4.0, [0.55, 0.50, 0.42], [0.06, 0.07, 0.12]), (0.5, -5.5, [0.09, 0.12, 0.05], [0.62, 0.40, 0.06]), (7.5, 8.5, [0.05, 0.05, 0.06], [0.50, 0.045, 0.03])]
            .iter()
            .enumerate()
            .map(|(k, &(a, b, cloak, scarf))| Folk { puppet: far.clone(), at: on(a, b), facing: to + PI + 0.5 * k as f32 - 0.8, speed: 0.0, beat: 0.2 * k as f32, does: Does::Stands, lean: Vec3::ZERO, ground: ground(on(a, b)), seed: (k as f32 * 0.37 + 0.1).fract(), colors: [cloak, scarf] })
            .collect();
        let goods = (0..13)
            .map(|k| {
                let seed = (k as f32 * 0.618).fract();
                let (what, a) = (k % 3, k as f32 * 2.4);
                let size = [0.46, 0.62, 0.40][what] * (0.8 + 0.4 * seed);
                let p = on(1.5 + 3.4 * a.sin(), -4.0 + (k as f32 - 6.0) * 1.35 + a.cos());
                Goods { what, size, seed, stands: true, flight: Flight { at: Vec3::new(p[0], land.height(p) + size * 0.47, p[1]), by: Vec3::ZERO, turn: Quat::from_rotation_y(a) * Quat::from_rotation_x(0.05), spin: Vec3::ZERO, t: 0.0, still: 0.0, round: size * 0.42, light: [0.022, 0.030, 0.055][what] } }
            })
            .collect();
        let air = Air { wind: Wind { velocity: [6.0, 1.0], gusts: 0.5, time: 0.0, drift: [0.0; 2] }, puffs: Vec::new(), blocks: Vec::new() };
        Self { camp, tornado: None, air, since: CALM - 4.0, count: 0, tents, folk, goods, past: false }
    }

    /// How much of its strength it has now, 0 to 1.
    pub fn strength(&self) -> f32 {
        if self.tornado.is_none() { 0.0 } else { soft(self.since / FORMS) * soft((FORMS + LASTS + FADES - self.since) / FADES) }
    }

    /// Velocity of the air at a place, m/s.
    pub fn wind(&self, p: Vec3) -> Vec3 {
        self.air.at(p.to_array()).into()
    }

    /// Where it digs, x and z, how wide and how hard, for [`super::Mill::scour`].
    pub fn digs(&self) -> [f32; 4] {
        self.tornado.map_or([0.0; 4], |t| [t.foot[0], t.foot[2], t.core, self.strength()])
    }

    /// Which way and how fast to get away from it, for someone who walks by themselves: they stand and
    /// stare until it comes close. `None` if there is nothing to run from.
    pub fn flee(&self, at: [f32; 2]) -> Option<(f32, f32)> {
        let t = self.tornado.as_ref()?;
        let d = [at[0] - t.foot[0], at[1] - t.foot[2]];
        let far = d[0].hypot(d[1]);
        if far > 120.0 {
            return None;
        }
        Some((aside(d, t.walk), if far < 46.0 { 3.4 } else { 0.0 }))
    }

    /// Metres from a place to the tornado, below 0 without one.
    pub fn far(&self, at: [f32; 2]) -> f32 {
        self.tornado.map_or(-1.0, |t| (at[0] - t.foot[0]).hypot(at[1] - t.foot[2]))
    }

    /// Whole ropes of the tents, 0 to 1.
    pub fn holds(&self) -> f32 {
        let ties: Vec<f32> = self.tents.iter().take(4).map(|t| t.holds).collect();
        ties.iter().sum::<f32>() / ties.len() as f32
    }

    /// `you` is where the player is.
    pub fn step(&mut self, land: &Land, you: [f32; 2], dust: &mut Vec<Dust>, time: f32, dt: f32) {
        self.since += dt;
        match &mut self.tornado {
            None if self.since > CALM => {
                // out of the desert behind the camp, or from upwind of the player later on
                let (to, far) = if self.count == 0 { (self.camp, 135.0) } else { (you, 170.0) };
                let a = if self.count == 0 { (to[1] - you[1]).atan2(to[0] - you[0]) + 0.28 } else { PI + 0.6 * (self.count as f32 * 2.1).sin() };
                let foot = [to[0] + a.cos() * far, to[1] + a.sin() * far];
                self.tornado = Some(Tornado { foot: [foot[0], land.height(foot), foot[1]], tall: TALL, core: CORE, speed: SPEED, walk: [-a.cos() * WALK, -a.sin() * WALK], time: 0.0 });
                (self.since, self.past) = (0.0, self.count > 0);
                self.count += 1;
            }
            Some(_) if self.since > FORMS + LASTS + FADES => (self.tornado, self.since) = (None, 0.0),
            _ => {}
        }
        let strong = self.strength();
        self.air.puffs.clear();
        if let Some(t) = &mut self.tornado {
            let to = if self.past { you } else { self.camp };
            let d = [to[0] - t.foot[0], to[1] - t.foot[2]];
            if !self.past && d[0].hypot(d[1]) < 6.0 {
                self.past = true;
            }
            // it turns slowly, and never goes straight
            let now = t.walk[1].atan2(t.walk[0]);
            let turn = off(now, d[1].atan2(d[0])).clamp(-0.20, 0.20) + 0.22 * (t.time * 0.31).sin();
            let a = now + turn * dt;
            let pace = WALK * (1.0 + 0.25 * (t.time * 0.23).sin());
            t.walk = [a.cos() * pace, a.sin() * pace];
            t.step(dt);
            t.foot[1] = land.height([t.foot[0], t.foot[2]]);
            t.speed = SPEED * strong;
            if strong > 0.02 {
                self.air.puffs = t.puffs(11);
            }
        }
        self.air.wind.advance(dt);
        let air = &self.air;
        let wind = |p: Vec3| Vec3::from(air.at(p.to_array()));
        let ground = |p: [f32; 2]| land.height(p);
        for t in &mut self.tents {
            t.step(&wind, &ground, dt);
        }
        for g in &mut self.goods {
            let w = wind(g.flight.at);
            if g.stands && w.length() < 15.0 + 8.0 * g.seed {
                g.flight.at.y = land.height([g.flight.at.x, g.flight.at.z]) + g.size * 0.47;
                continue;
            }
            g.stands = false;
            if g.flight.still < 1.0 || w.length() > 14.0 {
                g.flight.step(w, land, dt);
            }
        }
        let foot = self.tornado.map(|t| ([t.foot[0], t.foot[2]], t.walk));
        for f in &mut self.folk {
            f.step(&wind, land, foot, dust, time, dt);
        }
    }

    pub fn show(&self, t: &mut Things) {
        for x in &self.tents {
            x.show(t);
        }
        for g in &self.goods {
            g.show(t);
        }
        for f in &self.folk {
            f.show(t);
        }
    }

    /// For the drawing.
    pub fn twister(&self) -> Option<Twister> {
        let t = self.tornado.filter(|_| self.strength() > 0.01)?;
        let s = t.walk[0].hypot(t.walk[1]).max(0.1);
        let k = self.strength();
        let lean = 0.16 * t.tall;
        Some(Twister { foot: Vec3::new(t.foot[0], t.foot[1] + (1.0 - k) * 60.0, t.foot[2]), radius: t.core * (0.4 + 0.6 * k), height: t.tall, lean: [t.walk[0] / s * lean, t.walk[1] / s * lean], thick: 0.20 * k })
    }
}

/// The way out of a tornado's way, to the side they are on already; `d` is where they are, seen from it.
fn aside(d: [f32; 2], walk: [f32; 2]) -> f32 {
    let far = d[0].hypot(d[1]).max(0.1);
    let side = if d[0] * walk[1] - d[1] * walk[0] > 0.0 { -1.0 } else { 1.0 };
    (walk[0] * side + d[1] / far * 4.0).atan2(-walk[1] * side + d[0] / far * 4.0)
}

/// What the clothes of someone in the air feel, and which way they fall: a belt and two hands keep them down.
pub fn dressed(turn: Quat, felt: Vec3) -> (Vec3, Vec3) {
    let (w, d) = (turn.inverse() * felt, turn.inverse() * Vec3::NEG_Y);
    (w.with_y(w.y.min(2.0)), d.with_y(d.y.min(-0.45)).normalize())
}

/// How far someone leans against the wind `w`: over their feet, so that weight and wind balance.
pub fn lean(w: Vec3) -> Vec3 {
    let f = w.with_y(0.0);
    let push = 0.6 * 0.62 * f.length_squared() / 75.0 / 9.81;
    Vec3::Y.cross(-f.normalize_or_zero()) * push.atan().min(0.62)
}

impl Folk {
    fn step(&mut self, wind: &impl Fn(Vec3) -> Vec3, land: &Land, tornado: Option<([f32; 2], [f32; 2])>, dust: &mut Vec<Dust>, time: f32, dt: f32) {
        let here = Vec3::new(self.at[0], land.height(self.at), self.at[1]);
        let w = match self.does {
            Does::Flies(f) => wind(f.at),
            _ => wind(here + Vec3::Y * 1.1),
        };
        let speed = w.with_y(0.0).length();
        let mut felt = w;
        let mut turn = self.standing();
        let brace = soft((speed - 11.0) / 9.0);
        match &mut self.does {
            Does::Stands | Does::Runs => {
                let mut to = 0.0;
                if let Some((t, walk)) = tornado {
                    let d = [self.at[0] - t[0], self.at[1] - t[1]];
                    let far = d[0].hypot(d[1]);
                    let turn = if far < 74.0 - 22.0 * self.seed {
                        self.does = Does::Runs;
                        to = (3.9 - 0.6 * self.seed) * (1.0 - 0.75 * brace);
                        aside(d, walk)
                    } else {
                        if far > 110.0 {
                            self.does = Does::Stands;
                        }
                        // they look at it
                        (-d[1]).atan2(-d[0])
                    };
                    self.facing += off(self.facing, turn).clamp(-3.5 * dt, 3.5 * dt);
                }
                self.speed += (to - self.speed) * (dt * 3.0).min(1.0);
                let (s, c) = self.facing.sin_cos();
                // the wind shoves them along
                let slip = w * 0.10 * soft((speed - 14.0) / 16.0);
                self.at = [self.at[0] + (c * self.speed + slip.x) * dt, self.at[1] + (s * self.speed + slip.z) * dt];
                let was = self.beat;
                self.beat = (self.beat + self.speed * dt / stride(self.speed)).fract();
                if self.speed > 2.0 && (was < 0.5) != (self.beat < 0.5) {
                    dust.push(Dust { at: here + Vec3::Y * 0.05, by: Vec3::new(-c * 0.6, 0.5, -s * 0.6), age: 0.0, last: 0.9, wide: 0.22, seed: self.beat + self.seed });
                }
                if speed > TAKES {
                    let up = Vec3::Y * HIPS;
                    self.does = Does::Flies(Flight { at: here + up, by: Vec3::new(c * self.speed, 1.5, s * self.speed) + w * 0.12, turn, spin: Vec3::Y.cross(w) * 0.05, t: self.seed, still: 0.0, round: 0.34, light: 0.0125 });
                }
            }
            Does::Flies(f) => {
                f.step(w, land, dt);
                felt = w - f.by;
                turn = f.turn;
                self.at = [f.at.x, f.at.z];
                if f.still > 0.35 && speed < 18.0 {
                    let ahead = f.turn * Vec3::Z;
                    self.facing = ahead.z.atan2(ahead.x);
                    self.does = Does::Lies(0.0, f.turn);
                }
            }
            Does::Lies(t, _) => {
                *t += dt;
                self.speed = 0.0;
                if *t > 2.6 + 2.0 * self.seed && speed < 14.0 {
                    self.does = Does::Climbs(0.0);
                }
            }
            Does::Climbs(t) => {
                *t += dt;
                if *t >= seconds(Act::Climb) {
                    let (s, c) = self.facing.sin_cos();
                    self.at = [self.at[0] + c * RIM[1], self.at[1] + s * RIM[1]];
                    self.does = Does::Stands;
                }
            }
        }
        self.lean += (if matches!(self.does, Does::Stands | Does::Runs) { lean(w) } else { Vec3::ZERO } - self.lean) * (dt * 4.0).min(1.0);
        // what the clothes feel, in their own axes; a hand holds them together
        let own = turn.inverse() * (felt / (1.0 + felt.length() / 13.0));
        let (of, floor) = match self.does {
            Does::Stands | Does::Runs => (gait(&self.puppet, self.beat, self.speed, brace, time + self.seed * 9.0), 0.0),
            Does::Flies(f) => (flung(&self.puppet, f.t, soft(f.still * 2.0) * 0.6), -4.0),
            Does::Lies(t, _) => (flung(&self.puppet, self.seed, 0.6 + 0.4 * soft(t * 1.6)), 0.0),
            Does::Climbs(t) => {
                let u = t / seconds(Act::Climb) * (CLIMBS - 1) as f32;
                let first = self.puppet.walk + FALLS + 3 * WORKS;
                let k = (u as usize).min(CLIMBS - 2);
                // from lying curled up into the first of it
                let from = 1.0 - soft(t * 2.5);
                ([(first + k, (1.0 - from) * (1.0 - (u - k as f32))), (first + k + 1, (1.0 - from) * (u - k as f32)), (self.puppet.walk + FALLS - 1, from), (0, 0.0)], 0.0)
            }
        };
        let (own, down) = if matches!(self.does, Does::Flies(_)) { dressed(turn, turn * own) } else { (own, Vec3::NEG_Y) };
        self.puppet.down = down;
        self.puppet.tidy = match self.does {
            Does::Stands | Does::Runs => 0.6,
            Does::Flies(_) => 2.5,
            _ => 6.0,
        };
        self.puppet.play(of, own, floor, dt);
        self.ground = land.height(self.at);
    }

    fn standing(&self) -> Quat {
        Quat::from_scaled_axis(self.lean) * Quat::from_rotation_y(super::faces(self.facing))
    }

    fn show(&self, t: &mut Things) {
        let here = Vec3::new(self.at[0], self.ground, self.at[1]);
        let up = Quat::from_rotation_y(super::faces(self.facing));
        match self.does {
            Does::Stands | Does::Runs => show(t, &self.puppet, self.colors, self.standing(), Vec3::ZERO, here),
            Does::Flies(f) => show(t, &self.puppet, self.colors, f.turn, Vec3::Y * HIPS, f.at),
            Does::Lies(s, from) => {
                // they roll onto their knees, and the sand has closed round them
                let k = soft(s * 1.6);
                let low = HIPS * (1.0 - k);
                show(t, &self.puppet, self.colors, from.slerp(up, k), Vec3::Y * low, here + Vec3::Y * (0.34 * (1.0 - k) - 0.16 * k));
            }
            Does::Climbs(s) => {
                let gone = climbed(s / seconds(Act::Climb));
                let (z, x) = self.facing.sin_cos();
                show(t, &self.puppet, self.colors, up, Vec3::ZERO, here + Vec3::new(x, 0.0, z) * RIM[1] * gone + Vec3::Y * (RIM[0] * gone - RIM[0] + (RIM[0] - 0.16) * (1.0 - soft(s * 1.5))));
            }
        }
    }
}
