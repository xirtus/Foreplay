// SPDX-License-Identifier: MPL-2.0
//! Ground, streets, rivers, lawns and trees round the great domes.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, soft_box, tube};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::cell::Cell;
use std::f64::consts::TAU;

use crate::house::Scene;

pub mod mat {
    pub const LEAD: u32 = 8;
    pub const BRASS: u32 = 9;
    pub const CLAY: u32 = 10;
    pub const PAVING: u32 = 11;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const GRASS: u32 = 18;
    pub const GROUND: u32 = 19;
    pub const WATER: u32 = 22;
    pub const BARK: u32 = 26;
    pub const BRICK: u32 = 30;
    pub const PLASTER: u32 = 35;
    pub const PORTLAND: u32 = 36;
    pub const SANDSTONE: u32 = 37;
    pub const COPPER: u32 = 38;
    pub const GLASS: u32 = 39;
    /// White marble; tint 1 is green, 2 red.
    pub const TUSCAN: u32 = 40;
    pub const IRON: u32 = 41;
    pub const GRANITE: u32 = 42;
    pub const SLATE: u32 = 43;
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


fn clear(eye: [f64; 2], at: DVec2, d: f64) -> bool {
    v2(eye[0], eye[1]).distance(at) > d
}

/// Level water between two corners.
fn water(s: &mut Scene, lo: [f64; 2], hi: [f64; 2], y: f64) {
    let p = proto(s, vec![ScatterLod {
        vertices: [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]].map(|p| ScatterVertex { pos: [p[0] as f32, 0.0, p[1] as f32], normal: [0.0, 1.0, 0.0], uv: p.map(|x| x as f32), aux: 0.0 }).to_vec(),
        indices: vec![0, 2, 1, 0, 3, 2],
        min_px: 0.0,
    }], mat::WATER, true);
    put(s, p, v3(0.0, y, 0.0), 0.0, DVec3::ONE, 0.5, 0.0);
}

/// What town houses are put together from; all unit size, standing on their foot.
struct Kit {
    brick: u32,
    plaster: u32,
    stone: u32,
    dark: u32,
    roofs: [u32; 2],
    slab: u32,
}
impl Kit {
    fn new(s: &mut Scene) -> Self {
        let cube = |s: &mut Scene, b: f64, m: u32| proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), b), 0.0)], m, false);
        let (brick, plaster) = (cube(s, 0.002, mat::BRICK), cube(s, 0.002, mat::PLASTER));
        let (stone, dark, slab) = (cube(s, 0.02, mat::PORTLAND), cube(s, 0.0, mat::GLASS), cube(s, 0.02, mat::PAVING));
        // ridge along Z
        let g = plate(&[v2(-0.5, 0.0), v2(0.5, 0.0), v2(0.0, 1.0)], -0.5, 0.5, 0.0);
        let roofs = [mat::CLAY, mat::SLATE].map(|m| proto(s, vec![lod(&g, 0.0)], m, false));
        Self { brick, plaster, stone, dark, roofs, slab }
    }
    /// House on `at` with `w` along X and `d` along Z. `kind` 0 London, 1 Florence, 2 Berlin.
    #[allow(clippy::too_many_arguments)]
    fn house(&self, s: &mut Scene, r: &Rng, at: DVec3, w: f64, d: f64, h: f64, kind: u32, eye: [f64; 2]) {
        let brick = kind == 0 && r.next() > 0.35;
        let tone = 1.0 + (r.next() * 5.0).floor();
        let body = if brick { self.brick } else if kind == 1 { self.plaster } else { self.stone };
        put(s, body, at - DVec3::Y * 1.0, 0.0, v3(w, h + 1.0, d), r.next(), tone);
        let along = d > w;
        let (span, len) = if along { (w, d) } else { (d, w) };
        let rise = span * if kind == 1 { 0.17 } else { r.span(0.18, 0.34) };
        let e = if kind == 1 { 1.1 } else { -0.4 };
        put(s, self.roofs[usize::from(kind != 1)], at + DVec3::Y * h, if along { 0.0 } else { TAU * 0.25 }, v3(span + e, rise, len + e), r.next(), 0.0);
        put(s, if kind == 1 { self.plaster } else { self.stone }, at + DVec3::Y * (h - 0.35), 0.0, v3(w + 0.5, 0.4, d + 0.5), r.next(), 2.0);
        if kind != 1 {
            // parapet
            for (x, z, a, b) in [(0.5, 0.0, 0.35, d), (-0.5, 0.0, 0.35, d), (0.0, 0.5, w, 0.35), (0.0, -0.5, w, 0.35)] {
                put(s, body, at + v3(x * (w - 0.35), h, z * (d - 0.35)), 0.0, v3(a, 0.9, b), r.next(), tone);
            }
        }
        for _ in 0..2 + (r.next() * 2.5) as u32 {
            let (x, z) = (r.span(-0.36, 0.36) * w, r.span(-0.4, 0.4) * d);
            put(s, if kind == 1 { self.plaster } else { self.brick }, at + v3(x, h, z), 0.0, v3(0.8, rise + r.span(0.5, 1.6), if kind == 1 { 0.8 } else { 1.7 }), r.next(), 1.0);
        }
        // windows on the sides that the eye can see
        let floors = ((h - 1.0) / 3.6).floor().max(1.0);
        let fh = (h - 1.0) / floors;
        for (nx, nz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let to = v2(eye[0] - at.x - nx * w * 0.5, eye[1] - at.z - nz * d * 0.5);
            if to.x * nx + to.y * nz <= 0.0 {
                continue;
            }
            let l: f64 = if nx == 0.0 { w } else { d };
            let n = (l / 2.9).floor().max(1.0);
            for i in 0..n as usize {
                let u = l * ((i as f64 + 0.5) / n - 0.5);
                for f in 0..floors as usize {
                    let hh = if f == 0 { 2.4 } else { 1.95 - 0.14 * f as f64 };
                    let y = 0.7 + fh * f as f64;
                    let q = |out: f64, y: f64| at + v3(nx * (w * 0.5 + out) + nz.abs() * u, y, nz * (d * 0.5 + out) + nx.abs() * u);
                    let size = |a: f64, b: f64, c: f64| if nx == 0.0 { v3(a, b, c) } else { v3(c, b, a) };
                    put(s, self.dark, q(0.0, y), 0.0, size(1.15, hh, 0.05), r.next(), 0.0);
                    put(s, self.stone, q(0.03, y - 0.16), 0.0, size(1.6, 0.16, 0.26), r.next(), 0.0);
                    put(s, self.stone, q(0.03, y + hh), 0.0, size(1.5, 0.24, 0.16), r.next(), 0.0);
                    for e in [-0.63, 0.63] {
                        let mut p = q(0.02, y);
                        if nx == 0.0 { p.x += e } else { p.z += e }
                        if kind == 1 {
                            put(s, self.plaster, p + if nx == 0.0 { v3(e * 0.55, 0.0, 0.0) } else { v3(0.0, 0.0, e * 0.55) }, 0.0, size(0.55, hh, 0.09), r.next(), 0.0);
                        } else {
                            put(s, self.stone, p, 0.0, size(0.14, hh, 0.12), r.next(), 0.0);
                        }
                    }
                }
            }
        }
    }
}

/// Lamp post with a lantern.
fn lamps(s: &mut Scene, at: &[DVec3]) {
    let mut m = tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 4.4, 0.0)], 0.055, 10);
    join(&mut m, &lathe(&[v2(0.20, 0.0), v2(0.20, 0.35), v2(0.10, 0.6), v2(0.06, 1.0)], DVec3::ZERO, 14));
    for x in [-0.45, 0.45] {
        join(&mut m, &tube(&[v3(0.0, 4.0, 0.0), v3(x, 4.15, 0.0), v3(x, 4.35, 0.0)], 0.025, 6));
    }
    let p = proto(s, vec![lod(&m, 0.0)], mat::IRON, false);
    let mut g = PieceMesh::default();
    for (x, y) in [(-0.45, 4.35), (0.45, 4.35), (0.0, 4.4)] {
        join(&mut g, &lathe(&[v2(0.05, 0.0), v2(0.13, 0.30), v2(0.16, 0.42), v2(0.0, 0.58)], v3(x, y, 0.0), 8));
    }
    let q = proto(s, vec![lod(&g, 0.0)], mat::PAVING, false);
    for a in at {
        put(s, p, *a, 0.3, DVec3::ONE, 0.5, 0.0);
        put(s, q, *a, 0.3, DVec3::ONE, 0.5, 0.0);
    }
}

/// Height of the churchyard: Ludgate Hill falls to the west and towards the river.
fn hill(x: f64, z: f64) -> f64 {
    -0.02 - 2.6 * smooth(104.0, 190.0, z) - 13.5 * smooth(60.0, 285.0, x) + 0.05 * (fbm(x * 0.2, z * 0.2) - 0.5)
}

/// Churchyard with paving, trees at the sides and the street houses. `far` adds the river side.
pub fn london(s: &mut Scene, eye: [f64; 2], focus: [f64; 2], far: bool) {
    let river = [330.0, 545.0];
    let h = |x: f64, z: f64| if far && x > river[0] && x < river[1] { -19.0 } else { hill(x, z) };
    sheet(s, if far { 1500.0 } else { 900.0 }, focus, if far { 1.2 } else { 0.25 }, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(31));
    let k = Kit::new(s);
    let block = |x: f64, z: f64| -> bool {
        // room for the church and its yard, and the view up the hill
        (x.abs() < 62.0 && (-105.0..160.0).contains(&z)) || (x.abs() < 24.0 && z > 0.0)
    };
    let (x0, x1, zz) = if far { (-520.0, river[0] - 26.0, 620.0) } else { (-200.0, 200.0, 260.0) };
    let mut x = x0;
    while x < x1 {
        let w = r.span(13.0, 21.0);
        let mut z = -zz;
        while z < zz {
            let d = r.span(14.0, 27.0);
            let (cx, cz) = (x + w * 0.5, z + d * 0.5);
            let street = ((cx + 1000.0) / 47.0).fract() < 0.10 || ((cz + 1000.0) / 74.0).fract() < 0.10;
            let free = !block(cx - w * 0.6, cz - d * 0.6) && !block(cx + w * 0.6, cz + d * 0.6) && !block(cx - w * 0.6, cz + d * 0.6) && !block(cx + w * 0.6, cz - d * 0.6);
            if free && !street && clear(eye, v2(cx, cz), 26.0) {
                let hh = if far { r.span(9.0, 15.0) } else { r.span(12.0, 19.0) };
                k.house(s, &r, v3(cx, h(cx, cz) - 0.3, cz), w - 0.3, d - 0.3, hh, 0, eye);
            }
            z += d;
        }
        x += w;
    }
    // planes in the yard, along both sides
    for e in [-1.0, 1.0] {
        for i in 0..11 {
            let z = 58.0 - 14.0 * f64::from(i) + r.span(-2.0, 2.0);
            let x = e * r.span(50.0, 57.0);
            p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(9.5, 13.5), r.span(8.0, 11.0), 0.0);
        }
    }
    if far {
        water(s, [river[0], -1600.0], [river[1], 1600.0], -16.4);
        // embankment wall with its lamps and a row of planes
        for (e, side) in [(river[0], -1.0), (river[1], 1.0)] {
            let mut z = -520.0;
            while z < 520.0 {
                let y = if e < 400.0 { h(e - 2.0, z) } else { -13.3 };
                put(s, k.stone, v3(e, -19.0, z + 2.5), 0.0, v3(1.4, y + 20.0, 4.98), r.next(), 1.0);
                z += 5.0;
            }
            for i in 0..46 {
                let z = -480.0 + 21.0 * f64::from(i) + r.span(-3.0, 3.0);
                let x = e + side * r.span(9.0, 13.0);
                if clear(eye, v2(x, z), 45.0) && side < 0.0 {
                    p.tree(s, &r, v3(x, h(x, z) - 0.1, z), r.span(10.0, 14.0), r.span(9.0, 12.0), 0.0);
                }
            }
        }
    } else {
        // kerbs and flags before the steps, bollards, lamps
        for i in 0..36 {
            for j in 0..22 {
                let (x, z) = (-34.0 + 1.9 * (f64::from(i) + 0.5 * f64::from(j % 2)), 106.0 + 1.35 * f64::from(j));
                put(s, k.slab, v3(x, h(x, z) - 0.09, z), 0.0, v3(1.886, 0.12, 1.336), r.next(), 0.0);
            }
        }
        let post = proto(s, vec![lod(&lathe(&[v2(0.11, 0.0), v2(0.13, 0.08), v2(0.09, 0.14), v2(0.085, 0.75), v2(0.11, 0.80), v2(0.10, 0.88), v2(0.0, 0.98)], DVec3::ZERO, 14), 0.0)], mat::IRON, false);
        for i in 0..27 {
            let x = -33.0 + 2.5 * f64::from(i);
            put(s, post, v3(x, h(x, 136.5), 136.5), 0.0, DVec3::ONE, r.next(), 0.0);
        }
        lamps(s, &[-30.0, 30.0].map(|x| v3(x, h(x, 128.0), 128.0)));
        // the queen's monument, plinth and railing only
        put(s, k.stone, v3(0.0, -0.60, 118.0), 0.0, v3(5.6, 1.05, 5.6), r.next(), 0.0);
        put(s, k.stone, v3(0.0, 0.40, 118.0), 0.0, v3(4.4, 0.35, 4.4), r.next(), 0.0);
        put(s, k.stone, v3(0.0, 0.70, 118.0), 0.0, v3(2.4, 2.5, 2.4), r.next(), 0.0);
        put(s, k.stone, v3(0.0, 3.15, 118.0), 0.0, v3(2.8, 0.3, 2.8), r.next(), 0.0);
        let q = proto(s, vec![lod(&foreplay_polyamour::dome_kit::statue(3.6, 1), 0.0)], mat::PORTLAND, false);
        put(s, q, v3(0.0, 3.43, 118.0), 0.0, DVec3::ONE, 0.4, 0.0);
    }
}

/// Garden before the cathedral of Berlin: lawns between paths, limes, a basin, the river behind.
pub fn park(s: &mut Scene, eye: [f64; 2], zf: f64) {
    let bank = -44.0;
    let h = |x: f64, z: f64| if z < bank && z > bank - 62.0 { -6.0 } else { 0.10 * (fbm(x * 0.05, z * 0.05) - 0.5) + if lawn(x, z - zf) > 0.0 { 0.07 } else { 0.0 } };
    sheet(s, 900.0, [eye[0] * 0.6, eye[1] - 26.0], 0.2, 1.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(5));
    let k = Kit::new(s);
    water(s, [-900.0, bank - 62.0], [900.0, bank], -3.2);
    let mut x = -300.0;
    while x < 300.0 {
        put(s, k.stone, v3(x + 2.0, -6.5, bank), 0.0, v3(3.98, 7.4, 1.0), r.next(), 0.0);
        x += 4.0;
    }
    // stone edges of the lawns
    for e in [-1.0, 1.0] {
        for (x0, x1, z0, z1) in [(5.0, 42.0, 34.0, 62.0), (5.0, 42.0, 68.0, 128.0)] {
            for (a, b, c, d) in [(x0, x1, z0, z0), (x0, x1, z1, z1), (x0, x0, z0, z1), (x1, x1, z0, z1)] {
                let l: f64 = (b - a) + (d - c);
                let n = (l / 1.5).round();
                for i in 0..n as usize {
                    let t = (i as f64 + 0.5) / n;
                    let q = v3(e * (a + (b - a) * t), 0.0, zf + c + (d - c) * t);
                    let side = b > a;
                    put(s, k.slab, q - DVec3::Y * 0.14, 0.0, if side { v3(l / n - 0.01, 0.28, 0.22) } else { v3(0.22, 0.28, l / n - 0.01) }, r.next(), 0.0);
                }
            }
        }
        for i in 0..13 {
            for j in 0..2 {
                let (x, z) = (e * (50.0 + 8.0 * f64::from(j)), zf + 24.0 + 9.0 * f64::from(i));
                if clear(eye, v2(x, z), 13.0) {
                    p.tree(s, &r, v3(x + r.span(-0.5, 0.5), -0.1, z), r.span(10.0, 12.5), r.span(7.0, 8.5), 0.0);
                }
            }
        }
        for i in 0..9 {
            p.bush(s, &r, v3(e * (7.5 + 4.0 * f64::from(i)), 0.05, zf + 36.0), 0.62, 2.0);
        }
    }
    // round basin in the middle walk
    let basin = lathe(&[v2(5.2, 0.0), v2(5.2, 0.42), v2(5.1, 0.50), v2(4.7, 0.50), v2(4.6, 0.42), v2(4.6, 0.05)], DVec3::ZERO, 72);
    let b = proto(s, vec![lod(&basin, 0.0)], mat::GRANITE, true);
    put(s, b, v3(0.0, 0.0, zf + 65.0), 0.0, DVec3::ONE, 0.3, 0.0);
    let ring: Vec<DVec3> = (0..64).map(|i| { let a = TAU * f64::from(i) / 64.0; v3(a.sin() * 4.6, 0.0, a.cos() * 4.6) }).collect();
    let w = proto(s, vec![lod(&foreplay_polyamour::classical::lid(&ring, DVec3::Y), 0.0)], mat::WATER, true);
    put(s, w, v3(0.0, 0.33, zf + 65.0), 0.0, DVec3::ONE, 0.3, 0.0);
    let look = v2(-eye[0], zf - eye[1]).normalize_or(DVec2::Y);
    grass(s, &p, &r, eye, look, 55.0, &h, &|x, z| lawn(x, z - zf) > 0.0);
    lamps(s, &[(-3.6, 40.0), (3.6, 40.0), (-3.6, 92.0), (3.6, 92.0)].map(|q| v3(q.0, 0.0, zf + q.1)));
    // houses over the river and beyond the trees
    for (x0, x1, z0, z1) in [(-260.0, 260.0, bank - 120.0, bank - 74.0), (-300.0, -100.0, -30.0, 150.0), (100.0, 300.0, -30.0, 150.0)] {
        let mut x = x0;
        while x < x1 {
            let w = r.span(16.0, 26.0);
            let mut z = z0;
            while z < z1 {
                let d = r.span(16.0, 24.0);
                if clear(eye, v2(x + w * 0.5, z + d * 0.5), 34.0) {
                    k.house(s, &r, v3(x + w * 0.5, 0.0, z + d * 0.5), w - 0.4, d - 0.4, r.span(16.0, 21.0), 2, eye);
                }
                z += d;
            }
            x += w;
        }
    }
}
/// Positive on the lawns; `z` from the front of the cathedral.
fn lawn(x: f64, z: f64) -> f64 {
    let x = x.abs();
    let i = |lo: f64, hi: f64, v: f64| (v - lo).min(hi - v);
    i(5.1, 41.9, x).min(i(34.1, 61.9, z).max(i(68.1, 127.9, z)))
}

/// Town of red roofs with hills behind it.
pub fn florence(s: &mut Scene, eye: [f64; 2]) {
    let h = |x: f64, z: f64| {
        let d = (x * x + z * z).sqrt();
        -0.05 + 210.0 * smooth(620.0, 2300.0, d) * (0.35 + 0.9 * fbm(x * 0.0016 + 4.0, z * 0.0016)) + 14.0 * smooth(500.0, 900.0, d) * fbm(x * 0.008, z * 0.008)
    };
    sheet(s, 3200.0, [0.0, 0.0], 3.0, 2.0, &h);
    let r = Rng(Cell::new(15));
    let k = Kit::new(s);
    let mut x = -560.0;
    while x < 420.0 {
        let w = r.span(10.0, 18.0);
        let mut z = -560.0;
        while z < 330.0 {
            let d = r.span(11.0, 20.0);
            let (cx, cz) = (x + w * 0.5, z + d * 0.5);
            let yard = (cx.abs() < 36.0 && cz > -10.0 && cz < 150.0) || cx.hypot(cz) < 66.0;
            let street = ((cx + 1000.0) / 53.0).fract() < 0.11 || ((cz + 1000.0) / 61.0).fract() < 0.10;
            if !yard && !street && clear(eye, v2(cx, cz), 20.0) {
                let hh = r.span(12.0, 19.0) + 14.0 * r.next().powi(24);
                k.house(s, &r, v3(cx, h(cx, cz), cz), w - 0.1, d - 0.1, hh, 1, eye);
            }
            z += d;
        }
        x += w;
    }
    let p = Plants::new(s);
    for _ in 0..1500 {
        let a = r.span(0.0, TAU);
        let d = r.span(560.0, 1150.0);
        let (x, z) = (a.sin() * d, a.cos() * d);
        if v2(x - eye[0], z - eye[1]).dot(v2(-eye[0], -eye[1])) > 0.0 {
            p.bush(s, &r, v3(x, h(x, z) + 1.0, z), r.span(3.5, 7.0), if r.next() > 0.5 { 1.0 } else { 3.0 });
        }
    }
}
