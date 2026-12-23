// SPDX-License-Identifier: MPL-2.0
//! Ground, plants and flags of the National Mall round the Washington landmarks. Started from
//! the classical example's land; the Mall's own grounds are at the end.
#![allow(dead_code)]

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, shifted, soft_box, tube};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::cell::Cell;
use std::f64::consts::TAU;

use crate::house::Scene;

pub mod mat {
    pub const SLATE: u32 = 2;
    pub const PAINTED: u32 = 3;
    pub const JOINERY: u32 = 4;
    pub const GLASS: u32 = 6;
    pub const IRON: u32 = 7;
    pub const LEAD: u32 = 8;
    pub const BRASS: u32 = 9;
    pub const CLAY: u32 = 10;
    pub const PAVING: u32 = 11;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const GRASS: u32 = 18;
    pub const GROUND: u32 = 19;
    pub const MARBLE: u32 = 20;
    pub const ROCK: u32 = 21;
    pub const WATER: u32 = 22;
    pub const SPRAY: u32 = 23;
    pub const LIMESTONE: u32 = 24;
    pub const BARK: u32 = 26;
    pub const FLOWER: u32 = 27;
    pub const FLAG: u32 = 28;
    pub const WHITE_MARBLE: u32 = 30;
    pub const VERDIGRIS: u32 = 31;
    pub const ASPHALT: u32 = 32;
    pub const GLAZED: u32 = 33;
}

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers.
pub struct Rng(Cell<u32>);
impl Rng {
    /// Same seed, same numbers.
    #[allow(dead_code)]
    pub fn new(seed: u32) -> Self {
        Self(Cell::new(seed))
    }
    fn next(&self) -> f64 {
        let x = self.0.get().wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.0.set(x);
        let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    }
    fn span(&self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

fn hash2(x: i64, y: i64) -> f64 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
fn noise(x: f64, y: f64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - i), s(y - j));
    let h = |a: i64, b: i64| hash2(i as i64 + a, j as i64 + b);
    let m = |a: f64, b: f64, t: f64| a + (b - a) * t;
    m(m(h(0, 0), h(1, 0), u), m(h(0, 1), h(1, 1), u), v)
}
fn fbm(x: f64, y: f64) -> f64 {
    0.5 * noise(x, y) + 0.25 * noise(x * 2.03 + 7.0, y * 2.03) + 0.15 * noise(x * 4.1, y * 4.1 + 3.0) + 0.1 * noise(x * 8.3, y * 8.3)
}
fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lod(m: &PieceMesh, min_px: f32) -> ScatterLod {
    ScatterLod {
        vertices: m.vertices.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.edge }).collect(),
        indices: m.indices.clone(),
        min_px,
    }
}
fn proto(s: &mut Scene, lods: Vec<ScatterLod>, material: u32, two_sided: bool) -> u32 {
    s.protos.push(ScatterPrototype { lods, material, two_sided });
    (s.protos.len() - 1) as u32
}
fn put(s: &mut Scene, proto: u32, at: DVec3, yaw: f64, k: DVec3, seed: f64, a: f64) {
    let (n, c) = yaw.sin_cos();
    let row = |x: f64, y: f64, z: f64, t: f64| [x as f32, y as f32, z as f32, t as f32];
    s.instances.push(ScatterInstance {
        m: [row(c * k.x, 0.0, n * k.z, at.x), row(0.0, k.y, 0.0, at.y), row(-n * k.x, 0.0, c * k.z, at.z)],
        proto,
        seed: (seed * 4e9) as u32,
        a: a as f32,
        sat: 0.0,
    });
}

/// Ground as a sheet, finer near `focus`. `a` picks the shader's kind of ground.
fn sheet(s: &mut Scene, half: f64, focus: [f64; 2], fine: f64, a: f64, h: &dyn Fn(f64, f64) -> f64) {
    let n = 640;
    let line = |f: f64| -> Vec<f64> {
        // steps grow away from the focus
        let k = (half * 2.0 / fine).ln().max(1.0) * 0.86;
        (0..=n).map(|i| { let t = 2.0 * f64::from(i) / f64::from(n) - 1.0; f + half * 1.2 * (k * t).sinh() / k.sinh() }).collect()
    };
    let (xs, zs) = (line(focus[0]), line(focus[1]));
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for &z in &zs {
        for &x in &xs {
            let e = 0.12;
            let y = h(x, z);
            let nr = v3(h(x - e, z) - h(x + e, z), 2.0 * e, h(x, z - e) - h(x, z + e)).normalize();
            v.push(ScatterVertex { pos: [x as f32, y as f32, z as f32], normal: nr.as_vec3().to_array(), uv: [x as f32, z as f32], aux: 0.0 });
        }
    }
    let w = n as u32 + 1;
    for j in 0..n as u32 {
        for i in 0..n as u32 {
            let q = j * w + i;
            idx.extend([q, q + w, q + 1, q + 1, q + w, q + w + 1]);
        }
    }
    let p = proto(s, vec![ScatterLod { vertices: v, indices: idx, min_px: 0.0 }], mat::GROUND, false);
    put(s, p, DVec3::ZERO, 0.0, DVec3::ONE, 0.5, a);
}

/// Ball of leaves of radius 1: `n` folded leaves of about `size`.
fn leaf_ball(r: &Rng, n: usize, size: f64) -> (Vec<ScatterVertex>, Vec<u32>) {
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let (a, y) = (r.span(0.0, TAU), r.span(-1.0, 1.0));
        let q = (1.0 - y * y).sqrt();
        let dir = v3(q * a.cos(), y, q * a.sin());
        let at = dir * r.next().powf(0.28) * (0.86 + 0.28 * r.next());
        let t = (dir.any_orthonormal_vector() * (r.next() - 0.5) + dir.cross(DVec3::Y) * (r.next() - 0.5) + dir * 0.35 - DVec3::Y * 0.25).normalize_or(DVec3::X);
        let side = t.cross(dir + v3(r.next() - 0.5, r.next() - 0.5, r.next() - 0.5)).normalize_or(DVec3::Z);
        let n = t.cross(side).normalize_or(DVec3::Y);
        let n = if n.dot(dir) < 0.0 { -n } else { n };
        let l = size * r.span(0.7, 1.3);
        let shade = (dir * 0.8 + n * 0.5 + DVec3::Y * 0.2).normalize();
        let b = v.len() as u32;
        let depth = at.length().min(1.0);
        for (p, u) in [(DVec3::ZERO, 0.0), (t * 0.5 * l + side * 0.30 * l + n * 0.05 * l, 0.5), (t * l, 1.0), (t * 0.5 * l - side * 0.30 * l + n * 0.05 * l, 0.5)] {
            v.push(ScatterVertex { pos: (at + p).as_vec3().to_array(), normal: shade.as_vec3().to_array(), uv: [u, depth as f32], aux: depth as f32 });
        }
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (v, idx)
}

pub struct Plants {
    clump: [u32; 3],
    box_: u32,
    bloom: u32,
    tuft: [u32; 3],
    trunk: u32,
}

impl Plants {
    pub fn new(s: &mut Scene) -> Self {
        let r = Rng(Cell::new(77));
        let ball = |s: &mut Scene, r: &Rng, n: usize, size: f64, m: u32| {
            let l = [(1, 1.0, 110.0), (3, 1.7, 38.0), (10, 3.0, 0.0)]
                .map(|(d, k, px)| { let (vertices, indices) = leaf_ball(r, n / d, size * k); ScatterLod { vertices, indices, min_px: px } });
            proto(s, l.into(), m, true)
        };
        let clump = [0; 3].map(|_| ball(s, &r, 1100, 0.125, mat::LEAF));
        let box_ = ball(s, &r, 2200, 0.095, mat::LEAF);
        let bloom = ball(s, &r, 60, 0.75, mat::FLOWER);
        let tuft = [0; 3].map(|_| {
            let blades = |r: &Rng, n: usize, w: f64| {
                let (mut v, mut idx) = (Vec::new(), Vec::new());
                for _ in 0..n {
                    let (x, z, a) = (r.span(-0.55, 0.55), r.span(-0.55, 0.55), r.span(0.0, TAU));
                    let h = r.span(0.035, 0.085);
                    let (d, lean) = (v3(a.cos(), 0.0, a.sin()), r.span(0.1, 0.8) * h);
                    let up = v3(d.z, 0.0, -d.x);
                    let b = v.len() as u32;
                    for (p, t) in [(d * -w, 0.0), (d * w, 0.0), (up * lean + DVec3::Y * h, 1.0)] {
                        let q = v3(x, -0.01, z) + p;
                        v.push(ScatterVertex { pos: q.as_vec3().to_array(), normal: (DVec3::Y + up * 0.35).normalize().as_vec3().to_array(), uv: [t, 0.0], aux: t });
                    }
                    idx.extend([b, b + 1, b + 2]);
                }
                (v, idx)
            };
            let l = [(900, 0.0035, 150.0), (260, 0.008, 60.0)].map(|(n, w, px)| { let (vertices, indices) = blades(&r, n, w); ScatterLod { vertices, indices, min_px: px } });
            proto(s, l.into(), mat::GRASS, true)
        });
        let mut wood = tube(&[v3(0.0, -0.5, 0.0), v3(0.05, 1.5, 0.0), v3(-0.05, 3.2, 0.06), v3(0.1, 5.2, 0.0)], 0.30, 12);
        for v in &mut wood.vertices {
            let t = (v.pos[1] / 6.0).clamp(0.0, 1.0);
            let k = 1.25 - 0.8 * t.sqrt();
            v.pos[0] *= k;
            v.pos[2] *= k;
        }
        for i in 0..7 {
            let a = TAU * f64::from(i) / 7.0 + 0.4 * f64::from(i % 3);
            let y = 2.6 + 0.35 * f64::from(i);
            let d = v3(a.cos(), 0.0, a.sin());
            join(&mut wood, &tube(&[v3(0.0, y, 0.0), d * 1.2 + v3(0.0, y + 1.0, 0.0), d * 2.6 + v3(0.0, y + 1.7, 0.0)], 0.085, 7));
        }
        let trunk = proto(s, vec![lod(&wood, 0.0)], mat::BARK, false);
        Self { clump, box_, bloom, tuft, trunk }
    }

    /// Broad tree `h` high with a crown `w` wide.
    pub fn tree(&self, s: &mut Scene, r: &Rng, at: DVec3, h: f64, w: f64, kind: f64) {
        let k = h / 11.0;
        put(s, self.trunk, at, r.span(0.0, TAU), v3(k * 1.1, k * 1.05, k * 1.1), r.next(), 0.0);
        let n = (46.0 + 2.2 * w) as usize;
        for i in 0..n {
            let t = (i as f64 + 0.5) / n as f64;
            let y = 1.0 - 1.75 * t;
            let q = (1.0 - y * y).max(0.0).sqrt();
            let a = i as f64 * 2.399_963 + r.span(-0.35, 0.35);
            let d = r.span(0.66, 1.05);
            let p = v3(q * a.cos() * w * 0.5 * d, h * 0.62 + y * h * 0.36 * d, q * a.sin() * w * 0.5 * d);
            let c = r.span(0.13, 0.21) * w;
            let id = self.clump[(r.next() * 2.99) as usize];
            put(s, id, at + p, r.span(0.0, TAU), v3(c, c * 0.72, c), r.next(), kind);
        }
    }
    pub fn bush(&self, s: &mut Scene, r: &Rng, at: DVec3, size: f64, kind: f64) {
        let y = size * r.span(0.8, 1.0);
        put(s, self.box_, at + DVec3::Y * y * 0.62, r.span(0.0, TAU), v3(size, y, size), r.next(), kind);
    }
}

fn grass(s: &mut Scene, p: &Plants, r: &Rng, eye: [f64; 2], look: DVec2, far: f64, h: &dyn Fn(f64, f64) -> f64, keep: &dyn Fn(f64, f64) -> bool) {
    let n = far.ceil() as i32;
    for i in -n..=n {
        for j in -n..=n {
            let (x, z) = (eye[0].floor() + f64::from(i), eye[1].floor() + f64::from(j));
            let d = v2(x - eye[0], z - eye[1]);
            let l = d.length();
            if l < 1.0 || l > far || d.dot(look) < 0.72 * l || !keep(x, z) {
                continue;
            }
            let id = p.tuft[(r.next() * 2.99) as usize];
            let e = 0.5;
            let turn = r.span(0.0, TAU);
            let y = h(x, z);
            put(s, id, v3(x, y, z), turn, DVec3::ONE, r.next(), 0.0);
            let i = s.instances.len() - 1;
            // lie on the slope
            let (gx, gz) = ((h(x + e, z) - h(x - e, z)) as f32, (h(x, z + e) - h(x, z - e)) as f32);
            let m = &mut s.instances[i].m;
            for c in 0..3 {
                m[1][c] += gx * m[0][c] + gz * m[2][c];
            }
        }
    }
}

/// Oval drive between the lawn and the south front; the shader draws the same line.
pub fn on_drive(x: f64, z: f64) -> bool {
    let q = (x / 33.0).hypot((z - 34.0) / 10.5);
    (0.70..1.12).contains(&q)
}

/// South lawn, falling away from the house, with drive, fountain and trees.
pub fn lawn(s: &mut Scene, eye: [f64; 2]) {
    let h = |x: f64, z: f64| -> f64 {
        let side = 2.95 * smooth(16.0, -12.0, z);
        let front = -2.6 * smooth(38.0, 92.0, z) - 0.25 * smooth(20.0, 40.0, z);
        let swell = (fbm(x * 0.035 + 9.0, z * 0.035) - 0.5) * 0.8 * smooth(36.0, 60.0, z.max(x.abs()));
        side + front + swell + 0.9 * smooth(30.0, 90.0, x.abs()) - 0.04
    };
    sheet(s, 420.0, [eye[0] + 4.0, eye[1] - 26.0], 0.22, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(5));
    let pool = v2(0.0, 52.0);
    let off = move |x: f64, z: f64| !on_drive(x, z) && v2(x, z).distance(pool) > 9.4;
    grass(s, &p, &r, eye, v2(0.21, -0.98), 46.0, &h, &off);
    flag(s, v3(0.0, 21.2, 0.0));
    fountain(s, &p, &r, v3(pool.x, h(pool.x, pool.y) + 0.02, pool.y));
    // low planting along the foot of the walls
    for side in [-1.0, 1.0] {
        let mut x = 13.2;
        while x < 25.4 {
            let q = r.span(0.55, 0.80);
            p.bush(s, &r, v3(side * x, -0.05, 14.35 + r.span(-0.1, 0.25)), q, 1.0);
            x += q * 1.25;
        }
        let mut x = 12.9;
        while x < 25.8 {
            p.bush(s, &r, v3(side * x, -0.08, 15.45 + r.span(-0.08, 0.08)), 0.36, 2.0);
            x += 0.44;
        }
        for (dx, z, q) in [(27.6, 14.2, 1.6), (29.2, 12.4, 2.0), (27.4, 10.2, 1.5), (30.4, 15.2, 1.2)] {
            p.bush(s, &r, v3(side * dx, h(side * dx, z), z), q, 1.0);
        }
        // the big trees that frame the front
        for (dx, z, hh, w) in [(35.0, 17.0, 13.0, 11.0), (45.0, 27.0, 16.5, 14.0), (52.0, 9.0, 19.0, 15.0), (41.0, -2.0, 17.0, 13.0), (63.0, 30.0, 18.0, 15.0), (57.0, 44.0, 15.0, 13.0), (72.0, 14.0, 21.0, 17.0), (82.0, 46.0, 18.0, 16.0)] {
            let x = side * (dx + r.span(-2.0, 2.0));
            let z = z + r.span(-2.0, 2.0);
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), hh * r.span(0.9, 1.1), w, if r.next() > 0.7 { 1.0 } else { 0.0 });
        }
    }
    // a belt of trees behind
    for i in 0..26 {
        let x = -120.0 + 9.6 * f64::from(i) + r.span(-3.0, 3.0);
        let z = r.span(-62.0, -38.0);
        p.tree(s, &r, v3(x, 2.6, z), r.span(14.0, 19.0), r.span(12.0, 16.0), 0.0);
    }
}

/// Staff on the ridge with a flag in a light wind.
fn flag(s: &mut Scene, at: DVec3) {
    let staff = lathe(&[v2(0.0, 0.0), v2(0.09, 0.0), v2(0.045, 7.6), v2(0.0, 7.6), v2(0.10, 7.66), v2(0.11, 7.74), v2(0.0, 7.84)], DVec3::ZERO, 14);
    let id = proto(s, vec![lod(&staff, 0.0)], mat::JOINERY, true);
    put(s, id, at, 0.0, DVec3::ONE, 0.5, 0.0);
    let (n, m) = (40u32, 20u32);
    let (l, w) = (3.45, 1.82);
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for j in 0..=m {
        for i in 0..=n {
            let (a, b) = (f64::from(i) / f64::from(n), f64::from(j) / f64::from(m));
            let wave = |a: f64| 0.24 * a.sqrt() * (a * 9.0 + b * 1.3).sin();
            let d = (wave(a + 0.01) - wave((a - 0.01).max(0.0))) / (0.02 * l);
            let p = v3(0.06 + a * l * 0.93, 7.45 - w + b * w - 0.42 * a * a - 0.05 * (a * 7.0).sin(), wave(a));
            v.push(ScatterVertex { pos: p.as_vec3().to_array(), normal: v3(-d, 0.0, 1.0).normalize().as_vec3().to_array(), uv: [a as f32, b as f32], aux: 0.0 });
        }
    }
    for j in 0..m {
        for i in 0..n {
            let q = j * (n + 1) + i;
            idx.extend([q, q + 1, q + n + 2, q, q + n + 2, q + n + 1]);
        }
    }
    let id = proto(s, vec![ScatterLod { vertices: v, indices: idx, min_px: 0.0 }], mat::FLAG, true);
    put(s, id, at, -0.35, DVec3::ONE, 0.5, 0.0);
}

fn fountain(s: &mut Scene, p: &Plants, r: &Rng, at: DVec3) {
    let ring = [v2(6.05, -0.4), v2(6.05, 0.26), v2(6.0, 0.30), v2(6.12, 0.34), v2(6.14, 0.42), v2(6.08, 0.46), v2(5.55, 0.46), v2(5.50, 0.42), v2(5.50, 0.10)];
    let rim = proto(s, vec![lod(&lathe(&ring, DVec3::ZERO, 120), 0.0)], mat::LIMESTONE, true);
    put(s, rim, at, 0.0, DVec3::ONE, 0.3, 1.0);
    let water = proto(s, vec![lod(&lathe(&[v2(5.55, 0.0), v2(0.0, 0.0)], DVec3::ZERO, 80), 0.0)], mat::WATER, true);
    put(s, water, at + DVec3::Y * 0.30, 0.0, DVec3::ONE, 0.3, 0.0);
    let drop = proto(s, vec![lod(&lathe(&[v2(0.0, -1.0), v2(0.8, -0.5), v2(0.95, 0.2), v2(0.5, 0.8), v2(0.0, 1.0)], DVec3::ZERO, 6), 0.0)], mat::SPRAY, true);
    // one tall jet and a ring of low ones falling inwards
    let g = 9.81;
    let jet = |s: &mut Scene, from: DVec3, dir: DVec3, up: f64, n: usize, size: f64| {
        let t1 = 2.0 * up / g;
        for i in 0..n {
            let t = t1 * (i as f64 + r.next()) / n as f64;
            let w = 0.02 + 0.10 * (t / t1).powi(2) * up / 5.0;
            let q = from + dir * t + DVec3::Y * (up * t - 0.5 * g * t * t) + v3(r.span(-w, w), r.span(-w, w), r.span(-w, w));
            let k = size * r.span(0.5, 1.4);
            let stretch = 1.0 + 0.45 * (up - g * t).abs() / 4.0;
            put(s, drop, q, 0.0, v3(k, k * stretch * 1.6, k), r.next(), t / t1);
        }
    };
    let c = at + DVec3::Y * 0.3;
    for i in 0..9 {
        let a = TAU * f64::from(i) / 9.0;
        jet(s, c, v3(a.cos(), 0.0, a.sin()) * 0.30, 8.4 + 0.3 * f64::from(i % 3), 1100, 0.013);
    }
    for i in 0..20 {
        let a = TAU * f64::from(i) / 20.0;
        let d = v3(a.cos(), 0.0, a.sin());
        jet(s, c + d * 4.9, d * -2.4, 4.9, 420, 0.011);
    }
    // a bed of red flowers with a clipped edge
    let mut a = 0.0;
    while a < TAU {
        for (rr, k, kind) in [(6.6, 0.13, 0.0), (6.85, 0.13, 0.0), (7.1, 0.13, 0.0), (7.35, 0.13, 0.0), (7.6, 0.13, 0.0), (7.85, 0.12, 1.0), (8.07, 0.12, 1.0)] {
            let q = a + r.span(0.0, 0.03);
            put(s, p.bloom, at + v3(rr * q.cos() + r.span(-0.08, 0.08), 0.16, rr * q.sin() + r.span(-0.08, 0.08)), r.span(0.0, 6.0), v3(k, k * 0.9, k), r.next(), kind);
        }
        a += 0.024;
    }
    let mut a = 0.0f64;
    while a < TAU {
        p.bush(s, r, at + v3(8.5 * a.cos(), -0.04, 8.5 * a.sin()), 0.27, 2.0);
        a += 0.040;
    }
}

/// The north side: drive under the portico, lawn and trees.
pub fn forecourt(s: &mut Scene, eye: [f64; 2]) {
    let h = |x: f64, z: f64| -> f64 { (fbm(x * 0.04, z * 0.04) - 0.5) * 0.6 * smooth(30.0, 60.0, z) - 2.9 * smooth(8.0, -14.0, z) * smooth(24.0, 27.0, x.abs()) - 0.9 * smooth(32.0, 70.0, z) };
    sheet(s, 420.0, [eye[0] + 4.0, eye[1] - 26.0], 0.22, 0.5, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(9));
    grass(s, &p, &r, eye, v2(0.24, -0.97), 40.0, &h, &|x, z| z > 28.0 || x.abs() > 28.0);
    for side in [-1.0, 1.0] {
        let mut x = 9.6;
        while x < 25.4 {
            let q = r.span(0.5, 0.75);
            p.bush(s, &r, v3(side * x, -0.05, 14.3), q, 1.0);
            x += q * 1.25;
        }
        for (dx, z, hh, w) in [(36.0, 15.0, 14.0, 12.0), (47.0, 26.0, 17.0, 14.0), (54.0, 6.0, 19.0, 15.0), (66.0, 30.0, 18.0, 15.0)] {
            p.tree(s, &r, v3(side * dx, h(side * dx, z) - 0.1, z), hh, w, 0.0);
        }
    }
    for i in 0..24 {
        let x = -110.0 + 9.6 * f64::from(i);
        let z = r.span(-60.0, -38.0);
        p.tree(s, &r, v3(x, -3.0, z), r.span(14.0, 18.0), 14.0, 0.0);
    }
}

/// Bare rock with ledges that the temple stands on.
pub fn rock(s: &mut Scene, half: [f64; 2], eye: [f64; 2]) {
    let h = move |x: f64, z: f64| -> f64 {
        let (dx, dz) = ((x.abs() - half[0] - 1.6).max(0.0), (z.abs() - half[1] - 2.4).max(0.0));
        let warp = 7.0 * (fbm(x * 0.05 + 3.0, z * 0.05) - 0.5);
        let d = (dx.hypot(dz) + warp * smooth(0.0, 9.0, dx.hypot(dz))).max(0.0);
        let mut y = -9.0 * smooth(0.5, 40.0, d) - 9.0 * smooth(34.0, 130.0, d);
        // ledges: the slope goes down in worn steps
        let q = y / 1.35 + (fbm(x * 0.13, z * 0.13 + 5.0) - 0.5) * 2.2;
        let step = (q.floor() + smooth(0.52, 0.86, q - q.floor())) * 1.35 - (q * 1.35 - y);
        let k = smooth(1.5, 7.0, d) * 0.85;
        y += (step - y) * k;
        // split blocks: the noise is cut into flat-topped steps
        let b = fbm(x * 0.24 + 0.10 * z, z * 0.30 - 0.08 * x) * 7.0;
        let cut = (b.floor() + smooth(0.70, 0.96, b - b.floor())) / 7.0 - 0.5;
        let ridge = 1.0 - (2.0 * fbm(x * 0.9 + 30.0, z * 0.9) - 1.0).abs();
        // rock breaks through the turf in places
        let bare = smooth(0.44, 0.60, fbm(x * 0.075 + 50.0, z * 0.075 + 3.0));
        y + cut * (0.10 + 2.6 * k * bare) + (fbm(x * 1.3 + 4.0, z * 1.3) - 0.5) * (0.06 + 0.30 * k * (0.3 + 0.7 * bare)) - 0.35 * k * bare * smooth(0.90, 1.0, ridge) - 0.55
    };
    sheet(s, 700.0, [eye[0] + 12.0, eye[1] - 24.0], 0.16, 1.0, &h);
    let r = Rng(Cell::new(31));
    let p = Plants::new(s);
    let stones: Vec<u32> = (0..6)
        .map(|k| {
            let mut m = soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), 0.10);
            // lumpy, cut faces
            let n = 14;
            let ball: Vec<DVec2> = (0..=n).map(|i| { let a = std::f64::consts::PI * (f64::from(i) / f64::from(n) - 0.5); v2(a.cos(), a.sin()) }).collect();
            let mut b = lathe(&ball, DVec3::ZERO, 22);
            let cuts: Vec<(DVec3, f64)> = (0..11).map(|_| (v3(r.span(-1.0, 1.0), r.span(-1.0, 1.0), r.span(-1.0, 1.0)).normalize_or(DVec3::Y), r.span(0.42, 0.72))).collect();
            for v in &mut b.vertices {
                let d = DVec3::from(v.pos.map(f64::from)).normalize_or(DVec3::Y);
                let l = cuts.iter().map(|(n, w)| w / d.dot(*n).max(1e-3)).fold(0.85, f64::min);
                let near = cuts.iter().min_by(|a, b| (a.1 / d.dot(a.0).max(1e-3)).total_cmp(&(b.1 / d.dot(b.0).max(1e-3)))).map_or(d, |c| c.0);
                v.pos = (d * l * (1.0 + 0.05 * noise(d.x * 5.0 + f64::from(k), d.y * 5.0 + d.z * 3.0))).as_vec3().to_array();
                v.normal = (near * 0.8 + d * 0.3).normalize().as_vec3().to_array();
            }
            m.vertices.clear();
            m.indices.clear();
            join(&mut m, &b);
            proto(s, vec![lod(&m, 0.0)], mat::ROCK, true)
        })
        .collect();
    for _ in 0..3600 {
        let (x, z) = (r.span(-75.0, 45.0), r.span(-20.0, 90.0));
        if x.abs() < half[0] + 0.6 && z.abs() < half[1] + 0.6 || v2(x - eye[0], z - eye[1]).length() < 4.0 {
            continue;
        }
        let far = ((x.abs() - half[0]).max(z.abs() - half[1])).max(0.0);
        let k = 0.05 + 0.95 * r.next().powi(7) * smooth(2.0, 12.0, far) + 0.12 * r.next();
        put(s, stones[(r.next() * 5.99) as usize], v3(x, h(x, z) + k * 0.12, z), r.span(0.0, TAU), v3(k * r.span(0.9, 1.6), k * r.span(0.6, 1.0), k), r.next(), 0.0);
    }
    // dry scrub in the cracks and a few olive trees lower down
    for _ in 0..9000 {
        let (x, z) = (r.span(-80.0, 48.0), r.span(-25.0, 88.0));
        if x.abs() < half[0] + 1.0 && z.abs() < half[1] + 1.0 || v2(x - eye[0], z - eye[1]).length() < 5.0 || fbm(x * 0.13 + 20.0, z * 0.13) < 0.40 + 0.14 * r.next() {
            continue;
        }
        let q = 0.07 + 0.36 * r.next().powi(2);
        p.bush(s, &r, v3(x, h(x, z) - 0.05, z), q, 3.0);
    }
    for (x, z, hh, w) in [(-58.0, 34.0, 5.5, 5.5), (-66.0, 22.0, 6.0, 6.5), (-52.0, 8.0, 6.2, 6.0), (31.0, 60.0, 6.0, 6.0), (42.0, 52.0, 6.5, 7.0), (38.0, 34.0, 6.0, 6.0), (-74.0, 44.0, 6.0, 6.0), (56.0, 58.0, 6.0, 6.5), (-62.0, -8.0, 6.0, 6.5)] {
        p.tree(s, &r, v3(x, h(x, z) - 0.2, z), hh, w, 3.0);
    }
}

/// Paved square for the Roman temple.
pub fn square(s: &mut Scene) {
    sheet(s, 300.0, [-6.0, 24.0], 0.3, 1.0, &|x, z| -0.35 + (fbm(x * 0.05, z * 0.05) - 0.5) * 0.2);
    let r = Rng(Cell::new(3));
    let slab: Vec<u32> = (0..4).map(|i| proto(s, vec![lod(&soft_box(v3(-0.5, -0.3, -0.5), v3(0.5, 0.0, 0.5), 0.006 + 0.003 * f64::from(i)), 0.0)], mat::PAVING, false)).collect();
    let mut z = -30.0;
    while z < 40.0 {
        let mut x = -34.0 - r.next();
        while x < 34.0 {
            let l = r.span(1.0, 1.9);
            put(s, slab[(r.next() * 3.99) as usize], v3(x + l * 0.5, r.span(-0.012, 0.008), z + 0.5), 0.0, v3(l - 0.012, 1.0, 0.988), r.next(), r.next());
            x += l;
        }
        z += 1.0;
    }
    let p = Plants::new(s);
    for i in 0..22 {
        let x = -84.0 + 8.0 * f64::from(i);
        let z = r.span(-52.0, -34.0);
        p.tree(s, &r, v3(x, -0.4, z), r.span(9.0, 13.0), 9.0, 3.0);
    }
    let _ = shifted;
}

/// Height of the knoll round the Washington Monument: the plaza at the top, the grass falling
/// away on every side to the level of the Mall about 4.5 m lower, never flat.
pub fn knoll_height(x: f64, z: f64) -> f64 {
    let r = x.hypot(z);
    let fall = -4.6 * smooth(19.0, 150.0, r) - 0.10 * smooth(10.0, 19.0, r);
    let swell = (fbm(x * 0.03 + 3.0, z * 0.03 - 4.0) - 0.5) * 0.9 * smooth(25.0, 70.0, r);
    let ripple = (fbm(x * 0.25, z * 0.25) - 0.5) * 0.06;
    fall + swell + ripple - 0.03
}

/// The knoll with its round granite plaza, the ring of fifty flags and trees far off.
pub fn knoll(s: &mut Scene, eye: [f64; 2], look: DVec2) {
    let h = knoll_height;
    sheet(s, 900.0, [eye[0] * 0.6, eye[1] * 0.6], 0.3, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(11));
    // plaza of granite setts in rings, each ring a little lower than the last
    let rings = 14;
    for i in 0..rings {
        let (r0, r1) = (13.0 + 0.6 * f64::from(i), 13.0 + 0.6 * f64::from(i + 1));
        let n = (TAU * r1 / 1.1).round() as usize;
        let y = h(r1, 0.0).max(h(r0, 0.0)) + 0.06;
        let sett = soft_box(v3(-0.29, -0.25, -0.53), v3(0.29, 0.0, 0.53), 0.02);
        let id = proto(s, vec![lod(&sett, 0.0)], mat::PAVING, false);
        for k in 0..n {
            let a = TAU * (k as f64 + 0.5 * f64::from(i % 2)) / n as f64;
            let at = v3((r0 + r1) * 0.5 * a.sin(), y - 0.02 * r.next(), (r0 + r1) * 0.5 * a.cos());
            put(s, id, at, a + std::f64::consts::FRAC_PI_2, v3(1.0, 1.0, (TAU * r1 / n as f64) / 1.1), r.next(), 0.0);
        }
    }
    // inner paving from the foot of the shaft to the rings
    let slab = soft_box(v3(-0.6, -0.3, -0.6), v3(0.6, 0.0, 0.6), 0.015);
    let id = proto(s, vec![lod(&slab, 0.0)], mat::PAVING, false);
    let mut x: f64 = -12.6;
    while x < 12.6 {
        let mut z: f64 = -12.6;
        while z < 12.6 {
            let q = x.hypot(z);
            if q < 13.2 && (x.abs() > 8.45 || z.abs() > 8.45) {
                put(s, id, v3(x + 0.6, 0.0, z + 0.6), 0.0, DVec3::ONE, r.next(), 0.0);
            }
            z += 1.2;
        }
        x += 1.2;
    }
    for i in 0..50 {
        let a = TAU * f64::from(i) / 50.0;
        let (x, z) = (a.sin() * 23.5, a.cos() * 23.5);
        flag(s, v3(x, h(x, z) + 0.1, z));
    }
    grass(s, &p, &r, eye, look, 60.0, &h, &|x, z| x.hypot(z) > 21.6);
    // elms along the Mall and a belt of trees far off
    for side in [-1.0, 1.0] {
        let mut x = 330.0;
        while x < 900.0 {
            for row in [0.0, 14.0] {
                let z = side * (75.0 + row) + r.span(-2.0, 2.0);
                let xx = x + r.span(-3.0, 3.0);
                p.tree(s, &r, v3(xx, h(xx, z) - 0.1, z), r.span(16.0, 21.0), r.span(14.0, 18.0), 0.0);
            }
            x += 13.0;
        }
    }
    for i in 0..40 {
        let a = TAU * f64::from(i) / 40.0 + r.span(-0.05, 0.05);
        let d = r.span(190.0, 260.0);
        let (x, z) = (a.sin() * d, a.cos() * d);
        if (x.abs() > 150.0 || z.abs() > 150.0) && (x + 120.0).hypot(z - 235.0) > 90.0 {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(14.0, 20.0), r.span(12.0, 16.0), 0.0);
        }
    }
}

/// Ground round the Lincoln Memorial: the circle road, lawns falling gently to the Reflecting
/// Pool (2,029 ft by 167 ft) east along +Z, rows of elms on both sides.
pub fn west_end_height(x: f64, z: f64) -> f64 {
    let pool = x.abs() < 25.45 && z > 66.0 && z < 66.0 + 618.0;
    let swell = (fbm(x * 0.02 + 5.0, z * 0.02) - 0.5) * 0.7 * smooth(40.0, 90.0, x.hypot(z));
    let ripple = (fbm(x * 0.3, z * 0.3) - 0.5) * 0.05;
    let fall = -0.5 * smooth(60.0, 160.0, z);
    if pool {
        -0.55 + fall
    } else {
        swell + ripple + fall - 0.02
    }
}

pub fn west_end(s: &mut Scene, eye: [f64; 2], look: DVec2) {
    let h = west_end_height;
    sheet(s, 900.0, [eye[0] * 0.7, eye[1] * 0.7], 0.3, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(23));
    // the pool: granite coping and still water
    let (z0, z1) = (66.0, 66.0 + 618.0);
    let water = proto(s, vec![lod(&soft_box(v3(-25.45, -0.02, z0), v3(25.45, 0.0, z1), 0.0), 0.0)], mat::WATER, false);
    put(s, water, v3(0.0, -0.32 - 0.5 * smooth(60.0, 160.0, 120.0), 0.0), 0.0, DVec3::ONE, 0.5, 0.0);
    let cope = soft_box(v3(-0.45, -0.45, -0.9), v3(0.45, 0.06, 0.9), 0.02);
    let cid = proto(s, vec![lod(&cope, 0.0)], mat::PAVING, false);
    let mut z = z0;
    while z < z1 {
        for x in [-25.9, 25.9] {
            put(s, cid, v3(x, h(x * 1.05, z) + 0.04, z + 0.9), 0.0, DVec3::ONE, r.next(), 0.0);
        }
        z += 1.8;
    }
    // circle road round the terrace
    let road = soft_box(v3(-0.5, -0.2, -1.0), v3(0.5, 0.0, 1.0), 0.004);
    let rid = proto(s, vec![lod(&road, 0.0)], mat::PAVING, false);
    let n = 560;
    for i in 0..n {
        let a = TAU * f64::from(i) / f64::from(n);
        for w in 0..9 {
            let rr = 56.0 + 1.0 * f64::from(w);
            let (x, z) = (a.sin() * rr, a.cos() * rr);
            put(s, rid, v3(x, h(x, z) + 0.01, z), a + std::f64::consts::FRAC_PI_2, v3(1.02, 1.0, rr * TAU / f64::from(n) / 2.0 + 0.01), r.next(), 0.0);
        }
    }
    grass(s, &p, &r, eye, look, 55.0, &h, &|x, z| { let q = x.hypot(z); (q < 55.5 || q > 65.5) && !(x.abs() < 26.5 && z > 65.0) && !(x.abs() < 41.0 && z.abs() < 30.0) && !(x.abs() < 20.0 && z > 28.0 && z < 65.0) });
    for side in [-1.0, 1.0] {
        let mut z = 90.0;
        while z < 700.0 {
            for row in [0.0, 12.0] {
                let x = side * (52.0 + row) + r.span(-1.5, 1.5);
                let zz = z + r.span(-2.0, 2.0);
                p.tree(s, &r, v3(x, h(x, zz) - 0.1, zz), r.span(15.0, 20.0), r.span(13.0, 17.0), 0.0);
            }
            z += 12.5;
        }
    }
    for i in 0..36 {
        let a = TAU * f64::from(i) / 36.0;
        let d = r.span(85.0, 140.0);
        let (x, z) = (a.sin() * d, a.cos() * d);
        if z < 40.0 {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(14.0, 21.0), r.span(12.0, 17.0), 0.0);
        }
    }
}

/// Liberty Island: lawn round the fort, a sea wall, the harbour all round.
pub fn island_height(x: f64, z: f64) -> f64 {
    // the island is longer than wide
    let r = (x / 1.25).hypot(z);
    let swell = (fbm(x * 0.03 + 1.0, z * 0.03) - 0.5) * 0.5 * smooth(70.0, 120.0, r);
    let ripple = (fbm(x * 0.3, z * 0.3) - 0.5) * 0.05;
    0.15 * smooth(60.0, 150.0, r) + swell + ripple - 4.5 * smooth(166.0, 172.0, r) - 0.03
}

pub fn island(s: &mut Scene, eye: [f64; 2], look: DVec2) {
    let h = island_height;
    sheet(s, 1600.0, [eye[0] * 0.5, eye[1] * 0.5], 0.3, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(31));
    let water = proto(s, vec![lod(&soft_box(v3(-3000.0, -0.05, -3000.0), v3(3000.0, 0.0, 3000.0), 0.0), 0.0)], mat::WATER, false);
    put(s, water, v3(0.0, -1.4, 0.0), 0.0, DVec3::ONE, 0.5, 0.0);
    // granite sea wall round the island
    let cope = soft_box(v3(-0.6, -2.2, -1.0), v3(0.6, 0.0, 1.0), 0.03);
    let cid = proto(s, vec![lod(&cope, 0.0)], mat::PAVING, false);
    let n = 560;
    for i in 0..n {
        let a = TAU * f64::from(i) / f64::from(n);
        let (x, z) = (a.sin() * 167.5 * 1.25, a.cos() * 167.5);
        put(s, cid, v3(x, 0.15, z), a, v3(1.0, 1.0, 1.3), r.next(), 0.0);
    }
    grass(s, &p, &r, eye, look, 50.0, &h, &|x, z| (x / 1.25).hypot(z) < 165.0 && x.hypot(z) > 66.0);
    for i in 0..70 {
        let a = TAU * f64::from(i) / 70.0 + r.span(-0.03, 0.03);
        let d = r.span(95.0, 150.0);
        let (x, z) = (a.sin() * d * 1.2, a.cos() * d);
        if (x - eye[0]).hypot(z - eye[1]) > 60.0 {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(9.0, 15.0), r.span(8.0, 13.0), 0.0);
        }
    }
}

/// First Street on Capitol Hill: the street in front of the Supreme Court, lawns and elms round
/// the building, gently rolling ground.
pub fn hill_street_height(x: f64, z: f64) -> f64 {
    let near = smooth(0.0, 25.0, (x.abs() - 50.0).max(z - 106.0).max(-60.0 - z));
    let swell = (fbm(x * 0.02 + 9.0, z * 0.02) - 0.5) * 0.8 * near;
    let ripple = (fbm(x * 0.3, z * 0.3) - 0.5) * 0.04;
    let street = z > 106.0 && z < 126.0;
    // the hill falls away west, towards the Capitol
    let fall = -0.012 * (z - 130.0).max(0.0);
    if street { -0.05 + fall * 0.0 } else { swell + ripple + fall - 0.02 }
}

pub fn hill_street(s: &mut Scene, eye: [f64; 2], look: DVec2) {
    let h = hill_street_height;
    sheet(s, 900.0, [eye[0] * 0.7, eye[1] * 0.7], 0.3, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(31));
    // the street: asphalt with kerbs of granite
    let road = soft_box(v3(-1.5, -0.2, -1.0), v3(1.5, 0.0, 1.0), 0.004);
    let rid = proto(s, vec![lod(&road, 0.0)], mat::ASPHALT, false);
    let mut x = -400.0;
    while x < 400.0 {
        let mut z = 107.0;
        while z < 126.0 {
            put(s, rid, v3(x, -0.05, z), 0.0, DVec3::ONE, r.next(), 0.0);
            z += 2.0;
        }
        x += 3.0;
    }
    let kerb = soft_box(v3(-0.9, -0.3, -0.15), v3(0.9, 0.12, 0.15), 0.02);
    let kid = proto(s, vec![lod(&kerb, 0.0)], mat::PAVING, false);
    let mut x = -400.0;
    while x < 400.0 {
        for z in [106.0, 126.0] {
            put(s, kid, v3(x, -0.05, z), 0.0, DVec3::ONE, r.next(), 0.0);
        }
        x += 1.8;
    }
    grass(s, &p, &r, eye, look, 55.0, &h, &|x, z| !(z > 105.0 && z < 127.0) && !(x.abs() < 49.0 && z > -62.0 && z < 106.0));
    // elms along the sides of the building and across the street
    for side in [-1.0, 1.0] {
        let mut z = -70.0;
        while z < 100.0 {
            let x = side * 60.0 + r.span(-1.5, 1.5);
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(15.0, 20.0), r.span(12.0, 16.0), 0.0);
            z += 13.0;
        }
    }
    let mut x = -300.0;
    while x < 300.0 {
        let z = 134.0 + r.span(-1.5, 1.5);
        if (x - eye[0]).abs() > 12.0 || (z - eye[1]).abs() > 12.0 {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(15.0, 21.0), r.span(12.0, 17.0), 0.0);
        }
        x += 14.0;
    }
}

/// The Tidal Basin's south shore: a paved plaza round the memorial, lawns, cherry trees along the
/// water, and the basin to the north.
pub fn basin_height(x: f64, z: f64) -> f64 {
    let r = x.hypot(z);
    let swell = (fbm(x * 0.02 + 3.0, z * 0.02) - 0.5) * 0.7 * smooth(45.0, 90.0, r);
    let ripple = (fbm(x * 0.3, z * 0.3) - 0.5) * 0.04;
    let shore = 78.0 + 6.0 * (fbm(x * 0.01, 2.0) - 0.5);
    swell + ripple - 2.2 * smooth(shore - 2.0, shore + 1.0, z) - 0.02
}

pub fn basin(s: &mut Scene, eye: [f64; 2], look: DVec2) {
    let h = basin_height;
    sheet(s, 1200.0, [eye[0] * 0.6, eye[1] * 0.6], 0.3, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(41));
    let water = proto(s, vec![lod(&soft_box(v3(-800.0, -0.02, 76.0), v3(800.0, 0.0, 900.0), 0.0), 0.0)], mat::WATER, false);
    put(s, water, v3(0.0, -1.2, 0.0), 0.0, DVec3::ONE, 0.5, 0.0);
    // a granite sea wall along the shore
    let cope = soft_box(v3(-0.9, -1.6, -0.45), v3(0.9, 0.08, 0.45), 0.02);
    let cid = proto(s, vec![lod(&cope, 0.0)], mat::PAVING, false);
    let mut x: f64 = -500.0;
    while x < 500.0 {
        put(s, cid, v3(x, 0.0, 76.0 + 6.0 * (fbm(x * 0.01, 2.0) - 0.5)), 0.0, DVec3::ONE, r.next(), 0.0);
        x += 1.8;
    }
    // plaza: setts in rings round the memorial
    let sett = soft_box(v3(-0.5, -0.2, -0.5), v3(0.5, 0.0, 0.5), 0.004);
    let sid = proto(s, vec![lod(&sett, 0.0)], mat::PAVING, false);
    let mut rr = 26.0;
    while rr < 40.0 {
        let n = (TAU * rr / 1.02) as i32;
        for i in 0..n {
            let a = TAU * f64::from(i) / f64::from(n);
            let (x, z) = (a.sin() * rr, a.cos() * rr);
            put(s, sid, v3(x, h(x, z) + 0.01, z), a, DVec3::ONE, r.next(), 0.0);
        }
        rr += 1.02;
    }
    grass(s, &p, &r, eye, look, 55.0, &h, &|x, z| x.hypot(z) > 40.5 && z < 74.0 && !(x.abs() < 16.0 && z > 0.0));
    // cherry trees along the shore and in groves behind the memorial
    let mut x: f64 = -260.0;
    while x < 260.0 {
        let z = 66.0 + r.span(-3.0, 3.0);
        if x.abs() > 22.0 {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(7.0, 9.5), r.span(8.0, 11.0), 0.0);
        }
        x += 9.0;
    }
    for i in 0..60 {
        let a = TAU * f64::from(i) / 60.0;
        let d = r.span(52.0, 120.0);
        let (x, z) = (a.sin() * d, a.cos() * d);
        if z < 40.0 && ((x - eye[0]).abs() > 14.0 || (z - eye[1]).abs() > 14.0) {
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(7.0, 10.0), r.span(8.0, 11.0), 0.0);
        }
    }
}
