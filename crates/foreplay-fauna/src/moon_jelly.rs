//! A moon jelly for the game and for its portrait: a clear bell, one unit wide
//! in the plan, in layers that light goes straight through. Measured from CC0
//! photographs of *Aurelia aurita*.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::wing::Held;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// What a part of it is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Outer,
    Inner,
    Canal,
    Organ,
    Arm,
    Hair,
    Pouch,
    Lip,
    /// What drifts in the water round it.
    Speck,
}

#[must_use]
pub fn hash(x: f32, y: f32) -> f32 {
    ((x * 127.1 + y * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

#[must_use]
pub fn noise(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let w = f * f * (3.0 - 2.0 * f);
    let at = |a: f32, b: f32| hash(i.x + a, i.y + b);
    let low = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * w.x;
    let high = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * w.x;
    2.0 * (low + (high - low) * w.y) - 1.0
}

/// A place on the bell: `s` from the crown to the rim, `a` round it, `deep`
/// from the outer face to the inner.
#[must_use]
pub fn bell(s: f32, a: f32, deep: f32) -> Vec3 {
    let f = s * PI * 0.5;
    let (mut r, mut y) = (
        0.5 * f.sin().powf(0.94),
        0.315 * f.cos().max(0.0).powf(0.80),
    );
    // Thick at the crown, thin at the rim.
    let thick = 0.104 * (1.0 - s * s).powf(1.05) + 0.006;
    let out = vec2(f.sin(), f.cos() * 1.25).normalize();
    r -= out.x * thick * deep;
    y -= out.y * thick * deep;
    // Eight lobes: each hangs and swells between two notches.
    let rim = smooth(0.74, 1.0, s);
    let across = (a / (PI / 4.0)).rem_euclid(1.0) * 2.0 - 1.0;
    let lobe = 1.0 - across.abs().powf(2.6);
    let notch = across.abs().powi(24);
    r += rim * rim * (0.012 * lobe - 0.020 * notch) - 0.008 * smooth(0.90, 1.0, s);
    y -= rim * rim * (0.024 * lobe - 0.004);
    // Furrows run up from the notches.
    r -= 0.004 * smooth(0.45, 0.95, s) * across.abs().powi(12);
    // It is soft: no two sides are the same.
    let way = Vec2::from_angle(a);
    r *= 1.0 + s * (0.018 * noise(way * 1.3 + 4.0) + 0.007 * rim * noise(way * 5.0));
    y += s.powi(3) * (0.020 * noise(way * 1.1 - 7.0) + 0.004 * noise(way * 6.0) * rim);
    vec3(way.x * r, y, way.y * r)
}

/// Canals in the floor of the bell: straight ones, and ones that fork again
/// and again on their way to the ring at the rim. Each is handed to
/// `put` as a line from 0 to 1, with its thickness.
pub fn canals(mut luck: impl FnMut() -> f32, mut put: impl FnMut(&dyn Fn(f32) -> Vec3, f32)) {
    let on = |s: f32, a: f32| bell(s, a, 0.93);
    let mut run = |s0: f32, a0: f32, s1: f32, a1: f32, thick: f32| {
        let sway = (hash(a0, s1) - 0.5) * 0.05;
        put(
            &|t| {
                let a = a0 + (a1 - a0) * smooth(0.0, 0.75, t) + sway * (t * PI).sin() * t;
                on(s0 + (s1 - s0) * t, a + 0.004 * (t * 19.0 + a0 * 7.0).sin())
            },
            thick,
        );
    };
    for k in 0..8 {
        let a = k as f32 * PI / 4.0 + 0.10 * (luck() - 0.5);
        run(0.24, a, 0.985, a, 0.0015);
        // Between each two, one that forks.
        let mid = (k as f32 + 0.5) * PI / 4.0 + 0.08 * (luck() - 0.5);
        let mut tips = vec![(0.24f32, mid, 0.30f32)];
        for step in 0..4 {
            let mut next = Vec::new();
            for (s, a, wide) in tips {
                let end = (s + 0.13 + 0.09 * luck()).min(0.985);
                let thick = 0.0016 - 0.00022 * step as f32;
                if step > 0 && luck() < 0.22 {
                    run(s, a, end, a, thick);
                    next.push((end, a, wide));
                    continue;
                }
                for side in [-1.0, 1.0] {
                    let to = a + side * wide * 0.5 * (0.8 + 0.4 * luck());
                    run(s, a, end, to, thick);
                    next.push((end, to, wide * 0.52));
                }
            }
            tips = next;
        }
        for (s, a, _) in tips {
            run(s, a, 0.985, a, 0.0008);
        }
    }
}

/// The middle of one of its four organs, and its size.
fn organ(k: usize) -> (f32, Vec2, f32) {
    let k = k as f32;
    let a = (k + 0.5) * PI * 0.5 + 0.05 * (hash(k, 1.0) - 0.5);
    let size = 0.068 * (0.94 + 0.12 * hash(k, 2.0));
    (a, Vec2::from_angle(a) * 0.132, size)
}

/// Height of the bell's inner face over a place.
fn floor(p: Vec2) -> f32 {
    let s = (p.length() / 0.5).asin().max(0.0) / (PI * 0.5) * 1.02;
    bell(s, p.y.atan2(p.x), 1.0).y
}

/// Four horseshoes, open towards the middle, each a pleated ribbon: `u` along
/// it and `v` down.
#[must_use]
pub fn ribbon(k: usize, u: f32, v: f32) -> Vec3 {
    let (a, mid, size) = organ(k);
    let u = u.clamp(0.0, 1.0);
    // Round from one end to the other, the gap towards the middle.
    let b = a + PI + 0.62 + (TAU - 1.24) * u;
    let r = size
        * (1.0 + 0.06 * noise(vec2(u * 5.0, k as f32 * 3.0))
            - 0.12 * ((u * 2.0 - 1.0).abs()).powi(6));
    let p = mid + Vec2::from_angle(b) * r;
    let out = (p - mid).normalize();
    let pleat = (u * 190.0 + 9.0 * noise(vec2(u * 24.0, k as f32))).sin();
    let ends = smooth(0.0, 0.03, u) * smooth(1.0, 0.97, u);
    let hang = v * (0.019 + 0.006 * noise(vec2(u * 30.0, 9.0))) * ends;
    let q = p + out * (0.0055 * pleat * (0.35 + v) + 0.010 * (v - 0.5));
    vec3(q.x, floor(p) - 0.004 - hang, q.y)
}

/// The pouch it lines.
#[must_use]
pub fn pouch(k: usize, u: f32, v: f32) -> Vec3 {
    let (_, mid, size) = organ(k);
    let p = mid + Vec2::from_angle(u * TAU) * size * 1.12 * (v * PI * 0.5).sin();
    vec3(p.x, floor(mid) - 0.004 - 0.030 * (v * PI * 0.5).cos(), p.y)
}

fn arm_way(k: usize) -> (Vec2, f32) {
    let k = k as f32;
    let a = k * PI * 0.5 + 0.12 * (hash(k, 5.0) - 0.5);
    (Vec2::from_angle(a), k * 13.0)
}

/// The rib of one of the four arms round its mouth, from root to tip.
#[must_use]
pub fn rib(k: usize, v: f32) -> Vec3 {
    let (way, seed) = arm_way(k);
    let r = 0.012 + 0.34 * v.powf(0.85);
    let turn = 0.55 * noise(vec2(v * 1.6, seed)) * v;
    let p = Vec2::from_angle(turn).rotate(way) * r;
    let y = 0.165 - 0.045 * smooth(0.0, 0.10, v) - 0.08 * v - 0.13 * v * v;
    vec3(p.x, y + 0.02 * noise(vec2(v * 3.0, seed + 4.0)), p.y)
}

/// The wide frill on each side of it, `u` from rib to edge.
#[must_use]
pub fn frill(k: usize, side: f32, u: f32, v: f32) -> Vec3 {
    let (way, seed) = arm_way(k);
    let across = vec3(-way.y, 0.0, way.x);
    let u = u.clamp(0.0, 1.0);
    let wide = 0.128 * (v + 0.10).powf(0.45) * (1.0 - v).powf(0.70) + 0.004;
    let swing = 0.55 + 0.35 * noise(vec2(v * 4.0, seed + side));
    let out = (across * side * swing.cos() + Vec3::NEG_Y * swing.sin()).normalize();
    let lift = out.cross(vec3(way.x, -0.6, way.y).normalize()) * side;
    // More rim than rib: it has to fold, in broad waves with a fine frill.
    let one = (v * 25.0 + seed + 4.0 * noise(vec2(v * 5.0, seed + side))).sin();
    let two = (v * 83.0 + seed * 2.0 + side + 6.0 * noise(vec2(v * 13.0, seed))).sin();
    let three = (v * 260.0 + 9.0 * noise(vec2(v * 31.0, seed))).sin();
    rib(k, v)
        + out * wide * u
        + lift
            * (0.018 * one * u * u + 0.0050 * two * u.powi(3) + 0.0018 * three * u.powi(6))
            * (1.0 - 0.5 * v)
}

/// The tentacles that hang from its rim, so many of them, each a line from 0
/// to 1 at its angle.
pub fn hairs(
    count: usize,
    mut luck: impl FnMut() -> f32,
    mut put: impl FnMut(f32, &dyn Fn(f32) -> Vec3),
) {
    for k in 0..count {
        let a = (k as f32 + 0.7 * luck()) / count as f32 * TAU;
        let root = bell(0.998, a, 0.9);
        let way = Vec2::from_angle(a);
        let out = vec3(way.x, 0.0, way.y);
        let side = vec3(-way.y, 0.0, way.x);
        // Neighbours stream alike, as the same water holds them.
        let long = (0.27 + 0.10 * noise(way * 2.3 + 2.0)) * (0.62 + 0.45 * luck().sqrt());
        let flow = vec2(noise(way * 1.7), noise(way * 1.7 + 9.0));
        let own = vec2(luck() - 0.5, luck() - 0.5);
        let (turn, tight) = (luck() * TAU, 0.7 + 0.8 * luck());
        put(a, &|t| {
            let bow = out * (0.10 * (t * PI).sin() - 0.16 * t * t);
            let drift = (side * (0.30 * flow.x + 0.12 * own.x)
                + out * (0.24 * flow.y + 0.08 * own.y))
                * t
                * t;
            // Its end curls up.
            let curl = smooth(0.70, 1.0, t);
            let (s, c) = (curl * 3.6 * tight + turn).sin_cos();
            let round = (side * (s - turn.sin()) + Vec3::Y * (c - turn.cos())) * 0.055 * curl;
            root + (Vec3::NEG_Y * (t - 0.12 * curl) + bow + drift + round) * long
        });
    }
}

/// How much light a layer stops when seen straight on, and how it glows in the
/// light from above.
#[must_use]
pub fn glow(layer: Layer, u: f32, v: f32) -> (f32, Vec3) {
    let white = vec3(0.70, 0.89, 1.0);
    let way = Vec2::from_angle(u * TAU) * v;
    match layer {
        Layer::Outer => {
            // Warts of sting cells in rows on a clear skin.
            let q = vec2(u * 260.0 * v.max(0.12).sqrt(), v * 62.0);
            let cell = q.floor();
            let at = cell + 0.5 + 0.35 * (vec2(hash(cell.x, cell.y), hash(cell.y, cell.x)) - 0.5);
            let wart = smooth(0.24, 0.08, at.distance(q)) * 0.055;
            let rim = smooth(0.90, 1.0, v);
            (0.010 + wart + 0.030 * rim, white * 0.70)
        }
        Layer::Inner => {
            // Muscle runs round near the rim, and outward further in.
            let round = 0.5 + 0.5 * (v * 420.0 + 2.0 * noise(way * 9.0)).sin();
            let outward = 0.5 + 0.5 * (u * TAU * 150.0 + 2.0 * noise(way * 14.0)).sin();
            let k = smooth(0.45, 0.80, v);
            let cloud = 0.5 + 0.5 * noise(way * 5.0);
            (
                0.016 + 0.014 * (outward * (1.0 - k) + round * k) + 0.016 * cloud,
                white * 0.60,
            )
        }
        Layer::Canal => (
            0.055 + 0.05 * hash((u * 3.0).floor(), 2.0) * 0.5,
            white * 0.85,
        ),
        Layer::Lip => (0.17, white * 0.95),
        Layer::Organ => (0.24 + 0.20 * v, vec3(0.86, 0.30, 0.58) * (0.70 + 0.25 * v)),
        Layer::Pouch => (0.030, vec3(0.80, 0.72, 0.92) * 0.6),
        Layer::Arm => {
            let edge = smooth(0.72, 1.0, u);
            let grain = 0.5 + 0.5 * noise(vec2(u * 9.0, v * 120.0));
            (
                0.075 * (1.0 - 0.45 * v) * (0.5 + grain) + 0.075 * edge,
                white * 0.85,
            )
        }
        Layer::Hair => (0.24 * (1.0 - 0.7 * v), white * 0.75),
        Layer::Speck => (0.45, white * 0.55),
    }
}

/// Its width in metres; most are 10 to 30 cm.
const WIDE: f32 = 0.24;
/// Eight sides with three hinges each: high on the bell, near its rim, and
/// where its hairs hang.
const SIDES: usize = 8;
const RINGS: [f32; 3] = [0.40, 0.76, 1.0];
/// Where an arm bends.
const BENDS: [f32; 3] = [0.02, 0.36, 0.68];

fn hinge(ring: usize, side: usize) -> usize {
    1 + ring * SIDES + side % SIDES
}

/// The crown, the hinges ring by ring, then the bends of the four arms.
fn bones() -> Vec<Vec3> {
    let mut all = vec![vec3(0.0, 0.20, 0.0)];
    for s in RINGS {
        all.extend((0..SIDES).map(|k| bell(s, k as f32 * PI / 4.0, 0.5)));
    }
    for k in 0..4 {
        all.extend(BENDS.map(|v| rib(k, v)));
    }
    all.into_iter().map(|p| p * WIDE).collect()
}

/// Shares a place between the two sides next to it, and between a ring (none
/// is the crown) and the one further out.
fn shared(a: f32, ring: Option<usize>, next: usize, t: f32) -> Held {
    let k = a.rem_euclid(TAU) / (PI / 4.0);
    let (k, f) = (k as usize, smooth(0.0, 1.0, k.fract()));
    let (b0, b1) = ring.map_or((0, 0), |r| (hinge(r, k), hinge(r, k + 1)));
    (
        [b0, b1, hinge(next, k), hinge(next, k + 1)].map(|b| b as u8),
        [(1.0 - t) * (1.0 - f), (1.0 - t) * f, t * (1.0 - f), t * f],
    )
}

fn on_bell(p: Vec3) -> Held {
    let r = (p.x * p.x + p.z * p.z).sqrt();
    let s = (r / 0.5).min(1.0).powf(1.0 / 0.94).asin() / (PI * 0.5);
    let a = p.z.atan2(p.x);
    if s < 0.60 {
        shared(a, None, 0, smooth(0.22, 0.58, s))
    } else {
        shared(a, Some(0), 1, smooth(0.62, 0.90, s))
    }
}

fn on_arm(k: usize, v: f32) -> Held {
    let first = 1 + RINGS.len() * SIDES + k * BENDS.len();
    let at = |b: usize| (first + b) as u8;
    if v < 0.36 {
        let t = smooth(0.18, 0.52, v);
        ([at(0), at(1), 0, 0], [1.0 - t, t, 0.0, 0.0])
    } else {
        let (s, t) = (smooth(0.18, 0.52, v), smooth(0.50, 0.86, v));
        (
            [at(0), at(1), at(2), 0],
            [1.0 - s, s * (1.0 - t), s * t, 0.0],
        )
    }
}

/// The body of one for a game, in metres, and how much light each of its
/// vertices stops when seen straight on: draw it as clear layers over what is
/// behind, both sides.
#[derive(Clone, Debug)]
pub struct Clear {
    pub body: Body,
    pub stop: Vec<f32>,
}

impl Clear {
    fn sheet(
        &mut self,
        layer: Layer,
        nu: usize,
        nv: usize,
        at: impl Fn(f32, f32) -> Vec3,
        held: impl Fn(Vec3, f32, f32) -> Held,
    ) {
        let first = self.body.vertices.len() as u32;
        for j in 0..=nv {
            for i in 0..=nu {
                let (u, v) = (i as f32 / nu as f32, j as f32 / nv as f32);
                let (eu, ev) = (0.25 / nu as f32, 0.25 / nv as f32);
                let p = at(u, v);
                let du = at(u + eu, v) - at(u - eu, v);
                let dv = at(u, (v + ev).min(1.0)) - at(u, (v - ev).max(0.0));
                let (stop, colour) = glow(layer, u, v);
                let (bones, weights) = held(p, u, v);
                self.stop.push(stop);
                self.body.vertices.push(Vertex {
                    pos: p * WIDE,
                    normal: dv.cross(du).normalize_or(Vec3::Y),
                    colour,
                    rough: 0.2,
                    hair: -1.0,
                    grain: dv.normalize_or(Vec3::NEG_Y),
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
        }
        let row = nu as u32 + 1;
        for j in 0..nv as u32 {
            for i in 0..nu as u32 {
                let a = first + j * row + i;
                let faces = [a, a + 1, a + row, a + 1, a + row + 1, a + row];
                self.body.indices.extend(faces);
            }
        }
    }
}

/// Grows one.
#[must_use]
pub fn grow() -> Clear {
    let mut c = Clear {
        body: Body::default(),
        stop: Vec::new(),
    };
    let bell_held = |p: Vec3, _: f32, _: f32| on_bell(p);
    // From inside out, so that layers drawn in this order look right from
    // most sides.
    for k in 0..4 {
        for side in [-1.0f32, 1.0] {
            c.sheet(
                Layer::Arm,
                6,
                230,
                |u, v| frill(k, side, u, v),
                |_, _, v| on_arm(k, v),
            );
        }
        c.sheet(Layer::Organ, 260, 3, |u, v| ribbon(k, u, v), bell_held);
        c.sheet(Layer::Pouch, 24, 6, |u, v| pouch(k, u, v), bell_held);
    }
    c.sheet(
        Layer::Inner,
        128,
        30,
        |u, v| bell(v, u * TAU, 1.0),
        bell_held,
    );
    let mut turn = 0u32;
    let mut luck = || {
        turn += 1;
        hash(turn as f32 * 0.37, 3.0)
    };
    canals(&mut luck, |line, thick| {
        // Flat on the floor of the bell.
        let at = |u: f32, v: f32| {
            let p = line(v);
            let run = (line((v + 0.03).min(1.0)) - line((v - 0.03).max(0.0))).normalize_or(Vec3::X);
            p + run.cross(Vec3::Y).normalize_or(Vec3::X) * thick * (2.0 * u - 1.0)
        };
        c.sheet(Layer::Canal, 1, 6, at, bell_held);
    });
    c.sheet(
        Layer::Canal,
        128,
        1,
        |u, v| bell(0.978 + 0.012 * v, u * TAU, 0.93),
        bell_held,
    );
    c.sheet(
        Layer::Outer,
        128,
        30,
        |u, v| bell(v, u * TAU, 0.0),
        bell_held,
    );
    c.sheet(
        Layer::Lip,
        128,
        4,
        |u, v| {
            let way = Vec2::from_angle(u * TAU);
            let round = Vec2::from_angle(v * TAU) * 0.0026;
            bell(1.0, u * TAU, 0.5) + vec3(way.x * round.x, round.y, way.y * round.x)
        },
        bell_held,
    );
    for k in 0..SIDES {
        // Where each lobe ends sits a small organ of balance and light.
        let mid = bell(1.0, k as f32 * PI / 4.0, 0.5);
        c.sheet(
            Layer::Lip,
            8,
            5,
            |u, v| {
                let ((s, c), (t, h)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
                mid + vec3(t * c, h, t * s) * 0.0052
            },
            bell_held,
        );
    }
    hairs(520, &mut luck, |a, line| {
        let side = vec3(-a.sin(), 0.0, a.cos());
        let at = |u: f32, v: f32| line(v) + side * 0.0011 * (1.0 - 0.6 * v) * (2.0 * u - 1.0);
        c.sheet(Layer::Hair, 1, 12, at, |_, _, v| {
            shared(a, Some(1), 2, smooth(0.0, 0.5, v))
        });
    });
    c.body.rest = bones();
    c
}

/// One that swims: it draws its bell in, shoots a little on, and opens again.
#[derive(Clone, Debug)]
pub struct Pulse {
    /// The middle of its crown.
    pub at: Vec3,
    /// Its way up: the crown leads.
    pub turn: Quat,
    pub speed: f32,
    phase: f32,
    squeeze: f32,
    was: f32,
    trail: f32,
    time: f32,
    rest: Vec<Vec3>,
}

/// How far the bell is drawn in: fast in, slowly out, then a rest.
fn drawn(phase: f32) -> f32 {
    smooth(0.0, 0.30, phase) * smooth(0.86, 0.34, phase)
}

impl Pulse {
    #[must_use]
    pub fn new(at: Vec3, turn: Quat, time: f32) -> Self {
        let phase = time.fract();
        Self {
            at,
            turn,
            speed: 0.0,
            phase,
            squeeze: drawn(phase),
            was: drawn(phase),
            trail: 0.0,
            time,
            rest: bones(),
        }
    }

    /// On by `dt` seconds, slowly towards `place`.
    pub fn step(&mut self, dt: f32, place: Vec3) {
        self.time += dt;
        let off = place - self.at;
        let far = off.length();
        let near = smooth(0.05, 0.6, far);
        // Lazier where it wants to be.
        self.phase = (self.phase + dt * (0.28 + 0.20 * near)).fract();
        let goal = drawn(self.phase);
        self.was = self.squeeze;
        self.squeeze = goal;
        let fast = (self.squeeze - self.was) / dt.max(1e-4);
        // The jet when it closes, and a small push when its bell springs open.
        let push = 0.075 * fast.max(0.0) + 0.012 * (-fast).max(0.0);
        self.speed += (push - 0.9 * self.speed) * dt;
        let up = self.turn * Vec3::Y;
        // Its two sides close unevenly, and that turns it.
        let sway = vec3((self.time * 0.31).sin(), 0.0, (self.time * 0.23).cos()) * 0.35;
        let want = (off.normalize_or(Vec3::Y) * near + sway + Vec3::Y * 0.45).normalize_or(Vec3::Y);
        let bend = Quat::from_rotation_arc(up, want);
        let part = (0.55 * fast.max(0.0) * dt).min(1.0) + 0.05 * dt;
        self.turn = (Quat::IDENTITY.slerp(bend, part) * self.turn).normalize();
        // It is a little heavier than the water.
        self.at += (up * self.speed - Vec3::Y * 0.006) * dt;
        self.trail += (fast.clamp(-2.0, 4.0) - self.trail) * (1.0 - (-5.0 * dt).exp());
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let rest = &self.rest;
        let mut joints = vec![(self.turn, self.at)];
        // Each hinge swings about the way round the bell.
        let late = drawn((self.phase - 0.05).rem_euclid(1.0));
        let shut = [
            0.30 * self.squeeze + 0.02,
            0.62 * late - 0.06,
            -0.42 * self.trail - 0.25 * late,
        ];
        for ring in 0..RINGS.len() {
            for k in 0..SIDES {
                let a = k as f32 * PI / 4.0;
                let round = vec3(-a.sin(), 0.0, a.cos());
                let (from, bone) = (
                    if ring == 0 { 0 } else { hinge(ring - 1, k) },
                    hinge(ring, k),
                );
                let (up, start): (Quat, Vec3) = joints[from];
                let own = 1.0 + 0.07 * (self.time * 0.8 + 2.4 * k as f32).sin();
                joints.push((
                    (up * Quat::from_axis_angle(round, -shut[ring] * own)).normalize(),
                    start + up * (rest[bone] - rest[from]),
                ));
            }
        }
        for k in 0..4 {
            let way = arm_way(k).0;
            let round = vec3(-way.y, 0.0, way.x);
            let mut from = 0;
            for b in 0..BENDS.len() {
                let bone = 1 + RINGS.len() * SIDES + k * BENDS.len() + b;
                let (up, start) = joints[from];
                let wave = (self.time * 0.9 - 0.9 * b as f32 + 1.7 * k as f32).sin();
                let side = (self.time * 0.6 - 0.7 * b as f32 + 2.9 * k as f32).sin();
                // Streaming back while it shoots on, spreading while it rests.
                let bend = Quat::from_axis_angle(round, 0.09 * wave - 0.055 * self.trail.max(0.0))
                    * Quat::from_axis_angle(vec3(way.x, 0.0, way.y), 0.10 * side);
                joints.push((
                    (up * bend).normalize(),
                    start + up * (rest[bone] - rest[from]),
                ));
                from = bone;
            }
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_pulses_to_its_place() {
        let place = vec3(0.6, 1.2, -0.4);
        let mut one = Pulse::new(Vec3::ZERO, Quat::IDENTITY, 0.2);
        let mut near = f32::MAX;
        for _ in 0..60 * 180 {
            let was = one.pose().joints;
            one.step(1.0 / 60.0, place);
            for (a, b) in was.iter().zip(one.pose().joints) {
                assert!(b.1.is_finite() && a.1.distance(b.1) < 0.01, "it jumped");
            }
            near = near.min(one.at.distance(place));
        }
        assert!(near < 0.25, "{near} m from its place");
    }

    #[test]
    fn its_body_is_whole() {
        let c = grow();
        assert_eq!(c.stop.len(), c.body.vertices.len());
        assert!(c.stop.iter().all(|s| (0.0..=1.0).contains(s)));
        let pose = Pulse::new(Vec3::ZERO, Quat::IDENTITY, 0.0).pose();
        crate::swim::look_over(&c.body, &pose, 0.27);
        // Drawn in, its bell is narrower by a fifth or so.
        let wide = |phase: f32| {
            let one = Pulse::new(Vec3::ZERO, Quat::IDENTITY, phase);
            let far = c.body.posed(&one.pose()).into_iter().zip(&c.body.vertices);
            far.filter(|(_, v)| (1..9).contains(&v.bones[0]) && v.bones[2] >= 9)
                .map(|(p, _)| vec2(p.0.x, p.0.z).length())
                .fold(0.0, f32::max)
        };
        let part = wide(0.33) / wide(0.0);
        assert!((0.65..0.90).contains(&part), "{part}");
    }
}
