// SPDX-License-Identifier: MPL-2.0
//! Squares, quays, trees and the river round the cathedral.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, soft_box, tube};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::cell::Cell;
use std::f64::consts::TAU;

use crate::house::Scene;

pub mod mat {
    pub const SLATE: u32 = 2;
    pub const LEAD: u32 = 8;
    pub const PAVING: u32 = 11;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const GRASS: u32 = 18;
    pub const GROUND: u32 = 19;
    /// Limestone; tint 1 for panels whose joints are drawn.
    pub const STONE: u32 = 20;
    pub const WATER: u32 = 22;
    pub const BARK: u32 = 26;
    pub const BOARDS: u32 = 32;
    pub const MARBLE: u32 = 33;
    pub const PLASTER: u32 = 35;
    pub const PANE: u32 = 40;
    pub const IRON: u32 = 41;
    pub const VERDIGRIS: u32 = 42;
    pub const IVY: u32 = 43;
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
        Self { clump, box_, tuft, trunk }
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


fn cube(s: &mut Scene, bevel: f64, m: u32) -> u32 {
    proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), bevel), 0.0)], m, false)
}

/// Island in the river: how far a place lies inside its quays.
fn island(x: f64, z: f64) -> f64 {
    // long rectangle with a round end in the east
    let (half, east) = (58.0, -112.0);
    let north = (x + 190.0).min(half - x);
    if z > east { north } else { half - x.hypot(z - east) }
}
/// Height of the square before the west front, with a shallow fall towards the doors.
pub fn height(x: f64, z: f64) -> f64 {
    let up = 0.55 * smooth(14.0, 70.0, z) + 0.9 * smooth(60.0, 150.0, z);
    let land = -0.62 + up + 0.05 * (fbm(x * 0.2, z * 0.2) - 0.5) + 0.35 * (fbm(x * 0.03 + 5.0, z * 0.03) - 0.5);
    let d = island(x, z);
    let bank = -9.0 + 0.9 * (fbm(x * 0.08, z * 0.08) - 0.5);
    // far bank rises again behind the river
    let far = -9.0 + 9.5 * smooth(-62.0, -66.0, d) + 5.0 * smooth(-90.0, -260.0, d);
    if d > -20.0 { bank + (land - bank) * smooth(-0.9, -0.15, d) } else { far }
}

fn water(s: &mut Scene) {
    let w = proto(s, vec![ScatterLod {
        vertices: [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|p| ScatterVertex { pos: [p[0], 0.0, p[1]], normal: [0.0, 1.0, 0.0], uv: p, aux: 0.0 }).to_vec(),
        indices: vec![0, 2, 1, 0, 3, 2],
        min_px: 0.0,
    }], mat::WATER, true);
    put(s, w, v3(0.0, -7.2, 0.0), 0.0, v3(600.0, 1.0, 600.0), 0.5, 0.0);
}

/// Quay wall of coursed stone along the island, with a coping and a towpath.
fn quay(s: &mut Scene, r: &Rng) {
    let block = cube(s, 0.018, mat::STONE);
    let mut line: Vec<DVec2> = (0..40).map(|i| v2(58.0, 100.0 - 5.3 * f64::from(i))).collect();
    line.extend((0..=60).map(|i| { let a = TAU * 0.5 * f64::from(i) / 60.0; v2(58.0 * a.cos(), -112.0 - 58.0 * a.sin()) }));
    for w in line.windows(2) {
        let (d, l) = ((w[1] - w[0]).normalize_or(DVec2::X), w[0].distance(w[1]));
        let yaw = (-d.y).atan2(d.x);
        let n = v2(-d.y, d.x) * -1.0;
        let k = (l / 1.6).round().max(1.0);
        for j in 0..12 {
            // half stones at the ends of every other course
            let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
            for i in 0..=k as u32 {
                let e = [f64::from(i) - shift, f64::from(i) + 1.0 - shift].map(|e| e.clamp(0.0, k) * l / k);
                if e[1] - e[0] < 0.1 {
                    continue;
                }
                let p = w[0] + d * (e[0] + e[1]) * 0.5 + n * (-0.10 - 0.030 * f64::from(j));
                put(s, block, v3(p.x, -7.6 + 0.62 * f64::from(j), p.y), yaw, v3(e[1] - e[0] + 0.03, 0.62, 1.0), r.next(), 2.0);
            }
        }
        let p = w[0] + d * l * 0.5 - n * 0.35;
        put(s, block, v3(p.x, -0.25, p.y), yaw, v3(l - 0.01, 0.95, 0.55), r.next(), 0.0);
        put(s, block, v3(p.x, 0.70, p.y), yaw, v3(l - 0.01, 0.18, 0.75), r.next(), 0.0);
    }
}

/// Tall town houses of pale stone with slate roofs in a row from `a` to `b`, facing right of the line.
fn houses(s: &mut Scene, r: &Rng, a: DVec2, b: DVec2, deep: f64) {
    let (wall, stone, dark, slate) = (cube(s, 0.004, mat::PLASTER), cube(s, 0.02, mat::PLASTER), cube(s, 0.0, mat::DARK), cube(s, 0.05, mat::SLATE));
    let (d, len) = ((b - a).normalize_or(DVec2::X), a.distance(b));
    let yaw = (-d.y).atan2(d.x);
    // out of the front, right of the walk seen from above
    let out = v2(d.y, -d.x) * -1.0;
    let mut x = 0.0;
    while x < len {
        let w = r.span(13.0, 21.0);
        let floors = 5;
        let (g, f) = (4.4, r.span(3.1, 3.5));
        let h = g + f * f64::from(floors);
        let mid = a + d * (x + w * 0.5);
        let y = height(mid.x, mid.y) - 0.6;
        let at = |u: f64, y0: f64, z: f64| { let p = mid + d * u + out * z; v3(p.x, y + y0, p.y) };
        let t = r.next();
        put(s, wall, at(0.0, 0.0, -deep * 0.5), yaw, v3(w - 0.05, h, deep), t, 1.0);
        for (y0, hh, o) in [(g - 0.3, 0.35, 0.25), (g + f * 3.0 - 0.15, 0.28, 0.55), (h - 0.2, 0.55, 0.60)] {
            put(s, stone, at(0.0, y0, o * 0.5 - 0.1), yaw, v3(w, hh, o + 0.2), r.next(), 0.0);
        }
        // mansard of three slopes
        for j in 0..7 {
            let k = f64::from(j);
            put(s, slate, at(0.0, h + 0.3 + 0.62 * k, -deep * 0.5), yaw, v3(w - 0.1, 0.64, deep - 0.35 - 0.42 * k - if j > 4 { 1.8 * (k - 4.0) } else { 0.0 }), r.next(), 0.0);
        }
        let n = (w / 2.6).floor();
        for i in 0..n as u32 {
            let u = w * ((f64::from(i) + 0.5) / n - 0.5);
            put(s, dark, at(u, 0.2, 0.0), yaw, v3(1.7, 3.5, 0.10), 0.5, 0.0);
            for k in 0..floors {
                let y0 = g + f * f64::from(k) + 0.35;
                let hh = f - 1.05;
                put(s, dark, at(u, y0, 0.0), yaw, v3(1.05, hh, 0.10), 0.5, 0.0);
                for e in [-1.0, 1.0] {
                    put(s, stone, at(u + e * 0.62, y0, 0.05), yaw, v3(0.18, hh + 0.05, 0.16), r.next(), 0.0);
                }
                put(s, stone, at(u, y0 + hh, 0.06), yaw, v3(1.45, 0.24, 0.24), r.next(), 0.0);
                put(s, stone, at(u, y0 - 0.14, 0.08), yaw, v3(1.45, 0.14, 0.28), r.next(), 0.0);
            }
            if i % 2 == 0 {
                put(s, stone, at(u, h + 0.5, -0.55), yaw, v3(1.35, 2.2, 1.0), r.next(), 0.0);
                put(s, dark, at(u, h + 0.8, 0.0), yaw, v3(0.85, 1.55, 0.10), 0.5, 0.0);
            }
        }
        for u in [-0.42, 0.42] {
            put(s, stone, at(u * w, h + 3.0, -deep * 0.5), yaw, v3(0.7, 3.8, 2.4), r.next(), 0.0);
        }
        x += w;
    }
}

fn lamps(s: &mut Scene, at: &[(f64, f64)]) {
    let mut m = tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 3.3, 0.0)], 0.055, 10);
    for (y, h, r) in [(0.0, 0.35, 0.17), (0.35, 0.5, 0.11), (3.25, 0.10, 0.14), (3.82, 0.10, 0.20), (3.92, 0.16, 0.10)] {
        join(&mut m, &tube(&[v3(0.0, y, 0.0), v3(0.0, y + h, 0.0)], r, 8));
    }
    for i in 0..4 {
        let a = TAU * (f64::from(i) + 0.5) / 4.0;
        join(&mut m, &tube(&[v3(a.cos() * 0.11, 3.32, a.sin() * 0.11), v3(a.cos() * 0.17, 3.84, a.sin() * 0.17)], 0.012, 5));
    }
    let p = proto(s, vec![lod(&m, 0.0)], mat::IRON, false);
    for &(x, z) in at {
        put(s, p, v3(x, height(x, z), z), 0.0, DVec3::ONE, 0.5, 0.0);
    }
}

fn kerbs(s: &mut Scene, r: &Rng) {
    // light bands in the paving mark the old streets; two steps before the doors
    let slab = cube(s, 0.015, mat::PAVING);
    for x in [-26.0, -13.0, 0.0, 13.0, 26.0] {
        let mut z = 7.4;
        while z < 118.0 {
            let l = r.span(1.0, 1.7);
            put(s, slab, v3(x, height(x, z + l * 0.5) - 0.185, z + l * 0.5), 0.0, v3(0.9, 0.2, l - 0.012), r.next(), 0.0);
            z += l;
        }
    }
    for (i, (z, y)) in [(4.9, -0.18), (5.45, -0.34), (6.0, -0.50)].into_iter().enumerate() {
        let mut x = -25.0;
        while x < 25.0 {
            let l = r.span(1.3, 2.1).min(25.0 - x).max(0.3);
            put(s, slab, v3(x + l * 0.5, y - 0.6, z - 2.0 - 0.2 * i as f64), 0.0, v3(l - 0.008, 0.6, 4.4 + 0.4 * i as f64), r.next(), 0.0);
            x += l;
        }
    }
}

/// The square in the west.
pub fn parvis(s: &mut Scene, eye: [f64; 2], town: bool) {
    sheet(s, 520.0, [eye[0], eye[1] - 18.0], 0.2, 0.0, &height);
    water(s);
    let r = Rng(Cell::new(31));
    quay(s, &r);
    kerbs(s, &r);
    let p = Plants::new(s);
    if town {
        houses(s, &r, v2(-50.0, 60.0), v2(-50.0, -120.0), 14.0);
    }
    // trees between the square and the river, clipped hedges in front of them
    for i in 0..9 {
        for (x, w) in [(39.0, 8.0), (49.0, 8.5)] {
            let z = 84.0 - 10.5 * f64::from(i) + r.span(-0.8, 0.8);
            let x = x + r.span(-0.7, 0.7);
            p.tree(s, &r, v3(x, height(x, z) - 0.1, z), r.span(10.0, 12.5), w * r.span(0.9, 1.1), 0.0);
        }
        let z = 80.0 - 10.5 * f64::from(i);
        if i < 6 && town {
            p.tree(s, &r, v3(-42.0, height(-42.0, z) - 0.1, z), r.span(8.5, 10.5), 7.0, 0.0);
        }
    }
    for i in 0..150 {
        let z = 78.0 - 0.52 * f64::from(i);
        if (z.rem_euclid(26.0)) > 3.0 {
            p.bush(s, &r, v3(34.0, height(34.0, z), z), 0.62, 2.0);
        }
    }
    far_trees(s, &p, &r, eye);
    lamps(s, &[(-31.0, 20.0), (-31.0, 44.0), (-31.0, 68.0), (31.0, 20.0), (31.0, 44.0), (31.0, 68.0)]);
    grass(s, &p, &r, eye, v2(0.3, -0.95), 60.0, &height, &|x, z| x > 34.8 && island(x, z) > 2.0);
}

fn far_trees(s: &mut Scene, p: &Plants, r: &Rng, eye: [f64; 2]) {
    for i in 0..230 {
        let a = TAU * f64::from(i) / 230.0;
        let q = r.span(142.0, 210.0);
        let (x, z) = (q * a.cos(), -100.0 + q * a.sin());
        if island(x, z) < -70.0 && clear(eye, v2(x, z), 40.0) {
            p.tree(s, r, v3(x, height(x, z) - 0.2, z), r.span(10.0, 16.0), r.span(9.0, 13.0), 0.0);
        }
    }
}

/// The garden and the quay in the east, seen over the river.
pub fn garden(s: &mut Scene, eye: [f64; 2]) {
    sheet(s, 520.0, [30.0, -160.0], 0.3, 1.0, &height);
    water(s);
    let r = Rng(Cell::new(71));
    quay(s, &r);
    let p = Plants::new(s);
    // low trees along the quay, open before the apse
    for i in 0..64 {
        let a = TAU * 0.5 * f64::from(i) / 64.0;
        let (x, z) = (52.0 * a.cos(), -112.0 - 52.0 * a.sin());
        if i % 4 == 0 && !(18..46).contains(&i) {
            p.tree(s, &r, v3(x, height(x, z) - 0.1, z), r.span(7.0, 9.5), r.span(6.5, 8.5), 0.0);
        }
        p.bush(s, &r, v3(x * 1.045, height(x, z), -112.0 + (z + 112.0) * 1.045), r.span(0.8, 1.2), 0.0);
    }
    for i in 0..13 {
        for x in [42.0, 51.0] {
            let z = -100.0 + 11.0 * f64::from(i);
            if (z + 67.0).abs() > 6.0 {
                p.tree(s, &r, v3(x + r.span(-0.8, 0.8), height(x, z) - 0.1, z), r.span(7.5, 10.5), r.span(6.5, 8.5), 0.0);
            }
        }
    }
    for _ in 0..260 {
        let (a, q) = (r.span(0.0, TAU * 0.5), r.span(28.0, 46.0));
        let (x, z) = (q * a.cos(), -110.0 - q * a.sin());
        p.bush(s, &r, v3(x, height(x, z), z), r.span(0.4, 1.0), if r.next() > 0.5 { 2.0 } else { 0.0 });
    }
    // ivy and shrubs in the wall
    for _ in 0..900 {
        let a = r.span(0.0, TAU * 0.5);
        let n = fbm(a * 9.0, 4.0);
        if n > 0.50 {
            let y = -0.2 - 5.5 * r.next().powf(1.4) * smooth(0.50, 0.70, n);
            p.bush(s, &r, v3(58.9 * a.cos(), y, -112.0 - 58.9 * a.sin()), r.span(0.35, 0.7), 1.0);
        }
    }
    houses(s, &r, v2(-70.0, 40.0), v2(-70.0, -150.0), 14.0);
    far_trees(s, &p, &r, eye);
}

/// Rows of rush chairs in the nave.
pub fn chairs(s: &mut Scene, z: [f64; 2]) {
    let mut m = PieceMesh::default();
    for (x, z, h) in [(-0.19, 0.18, 0.44), (0.19, 0.18, 0.44), (-0.19, -0.18, 0.90), (0.19, -0.18, 0.90)] {
        join(&mut m, &tube(&[v3(x, 0.0, z), v3(x, h, z)], 0.017, 7));
    }
    for y in [0.60, 0.72, 0.84] {
        join(&mut m, &soft_box(v3(-0.19, y, -0.190), v3(0.19, y + 0.05, -0.172), 0.004));
    }
    for (a, b) in [((-0.19, 0.18), (0.19, 0.18)), ((-0.19, -0.18), (0.19, -0.18)), ((-0.19, -0.18), (-0.19, 0.18)), ((0.19, -0.18), (0.19, 0.18))] {
        join(&mut m, &tube(&[v3(a.0, 0.20, a.1), v3(b.0, 0.20, b.1)], 0.010, 5));
    }
    join(&mut m, &soft_box(v3(-0.21, 0.42, -0.19), v3(0.21, 0.465, 0.21), 0.012));
    let p = proto(s, vec![lod(&m, 0.0)], mat::BOARDS, false);
    let r = Rng(Cell::new(5));
    let mut at = z[0];
    while at > z[1] {
        for i in 0..8 {
            for e in [-1.0, 1.0] {
                put(s, p, v3(e * (1.15 + 0.52 * f64::from(i)) + r.span(-0.02, 0.02), 0.0, at + r.span(-0.03, 0.03)), TAU * 0.5 + r.span(-0.05, 0.05), DVec3::ONE, r.next(), 0.0);
            }
        }
        at -= 0.95;
    }
}

fn clear(eye: [f64; 2], at: DVec2, d: f64) -> bool {
    v2(eye[0], eye[1]).distance(at) > d
}
