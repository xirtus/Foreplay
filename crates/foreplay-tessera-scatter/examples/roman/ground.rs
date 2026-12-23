// SPDX-License-Identifier: MPL-2.0
//! Ground, plants, rocks and water round the Roman buildings.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, soft_box, tube};
use foreplay_people::Motion;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::cell::Cell;
use std::f64::consts::TAU;

use crate::house::Scene;

pub mod mat {
    pub const SLATE: u32 = 2;
    pub const LEAD: u32 = 8;
    pub const BRASS: u32 = 9;
    pub const CLAY: u32 = 10;
    pub const PAVING: u32 = 11;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const GRASS: u32 = 18;
    pub const GROUND: u32 = 19;
    pub const TRAVERTINE: u32 = 20;
    pub const ROCK: u32 = 21;
    pub const WATER: u32 = 22;
    pub const BARK: u32 = 26;
    pub const BRICK: u32 = 30;
    pub const RUBBLE: u32 = 31;
    pub const BOARDS: u32 = 32;
    /// Marble; the tint picks the kind.
    pub const MARBLE: u32 = 33;
    pub const CLOTH: u32 = 34;
    pub const PLASTER: u32 = 35;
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

/// Six kinds of broken stone about 1 m across.
fn boulders(s: &mut Scene, r: &Rng) -> Vec<u32> {
    (0..6)
        .map(|k| {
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
            proto(s, vec![lod(&b, 0.0)], mat::ROCK, true)
        })
        .collect()
}

/// Umbrella pine: a bare trunk under a flat, wide crown.
fn pine(s: &mut Scene, p: &Plants, r: &Rng, at: DVec3, h: f64, w: f64) {
    let k = h / 5.2;
    put(s, p.trunk, at - DVec3::Y * 0.2, r.span(0.0, TAU), v3(k * 0.62, k * 0.78, k * 0.62), r.next(), 0.0);
    let n = 70;
    for i in 0..n {
        let t = (f64::from(i) + 0.5) / f64::from(n);
        let q = t.sqrt();
        let a = f64::from(i) * 2.399_963 + r.span(-0.3, 0.3);
        let y = h * 0.94 + (1.0 - q * q) * h * 0.13 - r.next() * h * 0.05;
        let c = r.span(0.11, 0.17) * w;
        put(s, p.clump[(r.next() * 2.99) as usize], at + v3(q * a.cos() * w * 0.5, y, q * a.sin() * w * 0.5), r.span(0.0, TAU), v3(c, c * 0.55, c), r.next(), 1.0);
    }
}
fn cypress(s: &mut Scene, p: &Plants, r: &Rng, at: DVec3, h: f64) {
    for i in 0..26 {
        let t = (f64::from(i) + 0.5) / 26.0;
        let w = h * 0.075 * (1.0 - t).powf(0.55) * (0.35 + 0.65 * smooth(0.0, 0.18, t)) + 0.12;
        let a = f64::from(i) * 2.4;
        put(s, p.clump[i as usize % 3], at + v3(a.cos() * w * 0.35, t * h, a.sin() * w * 0.35), a, v3(w, h * 0.075, w), r.next(), 1.0);
    }
}
fn clear(eye: [f64; 2], at: DVec2, d: f64) -> bool {
    v2(eye[0], eye[1]).distance(at) > d
}

/// Height of the ground round the Colosseum.
pub fn games_height(half: &[f64; 2], x: f64, z: f64) -> f64 {
    let far = ((x / half[0]).hypot(z / half[1]) - 1.0) * half[1];
    let hill = 7.5 * smooth(28.0, 120.0, far) * smooth(-20.0, -120.0, x) + 9.0 * smooth(60.0, 200.0, far) * smooth(0.0, 90.0, z) + 6.0 * smooth(70.0, 200.0, far) * smooth(0.0, -90.0, z);
    -0.31 + hill + (fbm(x * 0.05 + 7.0, z * 0.05) - 0.5) * 1.4 * smooth(6.0, 40.0, far) + (fbm(x * 0.6, z * 0.6) - 0.5) * 0.10 * smooth(0.0, 6.0, far)
}

/// Forum side of the Colosseum: the valley floor with paving and dry lawns, higher ground to the
/// west, umbrella pines. `half` is the outer oval, `arena` the inner one, `deep` its cellar.
pub fn valley_of_the_games(s: &mut Scene, half: [f64; 2], arena: [f64; 2], deep: f64, eye: [f64; 2], focus: [f64; 2]) {
    let oval = |x: f64, z: f64, a: f64, b: f64| (x / a).hypot(z / b);
    let h = move |x: f64, z: f64| -> f64 {
        if oval(x, z, arena[0] + 0.7, arena[1] + 0.7) < 1.0 { -deep } else { games_height(&half, x, z) }
    };
    sheet(s, 900.0, focus, 0.35, 0.0, &h);
    let p = Plants::new(s);
    let r = Rng(Cell::new(12));
    let out = |x: f64, z: f64| oval(x, z, half[0], half[1]) > 1.0;
    // fallen blocks on the verge
    let stones = boulders(s, &r);
    for _ in 0..2600 {
        let (x, z) = (r.span(-190.0, 170.0), r.span(-150.0, 150.0));
        let far = (oval(x, z, half[0], half[1]) - 1.0) * half[1];
        if far < 2.5 || far > 70.0 || !clear(eye, v2(x, z), 6.0) || fbm(x * 0.06 + 3.0, z * 0.06) < 0.5 {
            continue;
        }
        let k = 0.12 + 1.0 * r.next().powi(5);
        put(s, stones[(r.next() * 5.99) as usize], v3(x, h(x, z) + k * 0.15, z), r.span(0.0, TAU), v3(k * r.span(0.9, 1.6), k * r.span(0.6, 1.0), k), r.next(), 1.0);
    }
    let drum = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.05), 0.0)], mat::TRAVERTINE, false);
    for _ in 0..70 {
        let a = r.span(0.0, TAU);
        let q = 1.0 + r.span(4.0, 26.0) / half[1];
        let (x, z) = (half[0] * q * a.sin(), half[1] * q * a.cos());
        if clear(eye, v2(x, z), 9.0) {
            put(s, drum, v3(x, h(x, z) - 0.1, z), r.span(0.0, TAU), v3(r.span(0.7, 2.2), r.span(0.4, 0.9), r.span(0.6, 1.2)), r.next(), 0.0);
        }
    }
    for (x, z, hh, w) in [(-147.0, -20.0, 14.0, 13.0), (-131.0, 34.0, 16.0, 15.0), (-118.0, 62.0, 15.0, 14.0), (-128.0, -112.0, 19.0, 16.0), (-96.0, -128.0, 16.0, 14.0), (-60.0, -138.0, 18.0, 16.0), (-24.0, -142.0, 17.0, 15.0), (-122.0, 92.0, 16.0, 14.0), (-104.0, 112.0, 19.0, 17.0), (-78.0, 122.0, 17.0, 14.0), (-44.0, 128.0, 18.0, 16.0), (-8.0, 134.0, 16.0, 14.0), (60.0, 130.0, 18.0, 16.0), (120.0, 90.0, 18.0, 16.0), (140.0, 20.0, 17.0, 15.0), (134.0, -60.0, 19.0, 16.0), (40.0, -140.0, 18.0, 16.0)] {
        pine(s, &p, &r, v3(x, h(x, z), z), hh, w);
    }
    for i in 0..90 {
        let a = TAU * f64::from(i) / 90.0 + r.span(-0.05, 0.05);
        let q = r.span(190.0, 300.0);
        let (x, z) = (q * 1.15 * a.sin(), q * a.cos());
        if clear(eye, v2(x, z), 60.0) {
            p.tree(s, &r, v3(x, h(x, z) - 0.2, z), r.span(10.0, 17.0), r.span(9.0, 14.0), 1.0);
        }
    }
    for _ in 0..1500 {
        let (x, z) = (r.span(-200.0, 180.0), r.span(-170.0, 170.0));
        let far = (oval(x, z, half[0], half[1]) - 1.0) * half[1];
        if out(x, z) && far > 12.0 && clear(eye, v2(x, z), 9.0) && fbm(x * 0.05 + 3.0, z * 0.05) > 0.54 {
            p.bush(s, &r, v3(x, h(x, z), z), r.span(0.3, 0.9), 3.0);
        }
    }
    let look = v2(focus[0] - eye[0], focus[1] - eye[1]).normalize_or(DVec2::X);
    if out(eye[0], eye[1]) {
        grass(s, &p, &r, eye, look, 46.0, &h, &|x, z| fbm(x * 0.05 + 3.0, z * 0.05) > 0.47);
    }
    // weeds in the ruin
    for _ in 0..500 {
        let a = r.span(0.0, TAU);
        let q = r.span(0.0, 1.0);
        let (x, z) = ((arena[0] * q) * a.sin(), (arena[1] * q) * a.cos());
        p.bush(s, &r, v3(x, -deep + 0.05, z), r.span(0.12, 0.4), 3.0);
    }
}

/// People standing about, for scale: `at` are places on the ground with a heading.
pub fn crowd(s: &mut Scene, at: &[(DVec3, f64)]) -> crate::render::Res<()> {
    let mut kinds = Vec::new();
    for (k, name) in ["Nova", "Kwame", "Yuki", "Finn", "Amara", "Luca"].into_iter().enumerate() {
        let p = cast_person(cast_member(name).ok_or("no such person")?)?;
        let fit = p.outfit;
        let mut pose = Motion::Idle.pose(&p.anatomy, Motion::Idle.period() * k as f32 / 6.0);
        pose.rotate("cervical_5", [1.0, 0.0, 0.0], -8.0);
        let mut skin = p.pose(&pose)?;
        let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
        skin.iter_mut().for_each(|v| v[1] -= low);
        let mesh = p.mesh(&skin);
        let code = |c: [f32; 3]| -> f32 {
            let off = |q: [f32; 3]| (0..3).map(|k| (c[k] - q[k]).abs()).sum::<f32>();
            [(0.0, p.skin_albedo()), (1.0, fit.hair_color), (2.0, fit.top), (3.0, fit.bottom), (4.0, fit.shoes)].into_iter().min_by(|a, b| off(a.1).total_cmp(&off(b.1))).map_or(0.0, |x| x.0)
        };
        let of: Vec<f32> = mesh.colors.iter().map(|&c| code(c)).collect();
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for t in mesh.indices.chunks_exact(3) {
            // one kind of cloth per triangle
            let cover = t.iter().map(|&i| of[i as usize]).fold(0.0f32, f32::max);
            for &i in t {
                indices.push(vertices.len() as u32);
                vertices.push(ScatterVertex { pos: mesh.positions[i as usize], normal: mesh.normals[i as usize], uv: [0.0; 2], aux: cover });
            }
        }
        kinds.push(proto(s, vec![ScatterLod { vertices, indices, min_px: 0.0 }], mat::CLOTH, true));
    }
    for (i, (p, yaw)) in at.iter().enumerate() {
        put(s, kinds[i % kinds.len()], *p, *yaw, DVec3::ONE, hash2(i as i64, 77), 0.0);
    }
    Ok(())
}
/// Small groups between two corners of a rectangle.
pub fn groups(lo: [f64; 2], hi: [f64; 2], n: usize, seed: u32, h: &dyn Fn(f64, f64) -> Option<f64>) -> Vec<(DVec3, f64)> {
    let r = Rng(Cell::new(seed));
    let mut out = Vec::new();
    while out.len() < n {
        let (x, z) = (r.span(lo[0], hi[0]), r.span(lo[1], hi[1]));
        for k in 0..1 + (r.next() * 3.2) as usize {
            let a = TAU * k as f64 / 3.0 + r.span(0.0, 1.0);
            let (x, z) = (x + a.cos() * 0.75, z + a.sin() * 0.75);
            if let Some(y) = h(x, z) {
                out.push((v3(x, y, z), if r.next() > 0.6 { r.span(0.0, TAU) } else { a + 3.1 + r.span(-0.5, 0.5) }));
            }
        }
        if out.is_empty() && r.next() > 0.999 {
            break;
        }
    }
    out
}

/// Height of the square before the porch: it falls towards the old building.
pub fn square_height(x: f64, z: f64) -> f64 {
    -0.62 + 1.9 * smooth(56.0, 120.0, z) + 0.05 * (fbm(x * 0.2, z * 0.2) - 0.5) + 0.25 * smooth(18.0, 40.0, x.abs()) - 0.10 * smooth(1.5, 0.0, ((x.abs() - 26.0).abs()).min(2.0))
}

/// Square with setts, a gutter of light stone and plastered houses on both sides.
pub fn piazza(s: &mut Scene, eye: [f64; 2]) {
    sheet(s, 400.0, [eye[0], eye[1] - 20.0], 0.2, 2.0, &square_height);
    let r = Rng(Cell::new(21));
    let unit = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.02), 0.0)], mat::PAVING, false);
    // bands of travertine in the setts
    for x in [-13.0f64, -4.4, 4.4, 13.0] {
        let mut z = 57.0;
        while z < 118.0 {
            let l = r.span(1.0, 1.6);
            put(s, unit, v3(x, square_height(x, z + l * 0.5) - 0.17, z + l * 0.5), 0.0, v3(0.55, 0.2, l - 0.012), r.next(), 0.0);
            z += l;
        }
    }
    let wall = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.002), 0.0)], mat::PLASTER, false);
    let stone = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.02), 0.0)], mat::TRAVERTINE, false);
    let dark = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.0), 0.0)], mat::DARK, false);
    let clay = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.02), 0.0)], mat::CLAY, false);
    let mut k = 0.0;
    for side in [-1.0, 1.0] {
        let mut z = -48.0;
        while z < 118.0 {
            let l = r.span(11.0, 17.0);
            let h = r.span(15.0, 21.0);
            // the houses keep clear of the round hall
            let x = side * if z < 44.0 { 43.0 } else { 31.0 };
            let y = -1.5;
            k += 1.0;
            let mid = z + l * 0.5;
            put(s, wall, v3(x + side * 6.0, y, mid), 0.0, v3(12.0, h + 1.5, l - 0.05), r.next(), 1.0 + k % 4.0);
            put(s, stone, v3(x + side * 5.8, h - 0.1, mid), 0.0, v3(12.9, 0.45, l + 0.1), r.next(), 1.0);
            put(s, stone, v3(x + side * 6.0, 4.6, mid), 0.0, v3(12.3, 0.30, l), r.next(), 1.0);
            // low roof of three steps of tiles
            for j in 0..7 {
                let t = f64::from(j);
                put(s, clay, v3(x + side * 6.0, h + 0.35 + 0.26 * t, mid), 0.0, v3(13.2 - 1.7 * t, 0.30, l + 0.05), r.next(), 0.0);
            }
            let n = (l / 3.1).floor();
            for i in 0..n as usize {
                let zz = z + l * (i as f64 + 0.5) / n;
                for f in 0..4 {
                    let (y0, hh) = (6.1 + 3.55 * f64::from(f), if f == 0 { 2.2 } else { 1.8 });
                    if y0 + hh > h - 0.7 {
                        continue;
                    }
                    put(s, dark, v3(x - side * 0.01, y0, zz), 0.0, v3(0.10, hh, 1.05), 0.5, 0.0);
                    put(s, stone, v3(x - side * 0.05, y0 + hh, zz), 0.0, v3(0.30, 0.22, 1.5), r.next(), 1.0);
                    put(s, stone, v3(x - side * 0.05, y0 - 0.16, zz), 0.0, v3(0.36, 0.16, 1.5), r.next(), 1.0);
                    for e in [-1.0, 1.0] {
                        put(s, wall, v3(x - side * 0.09, y0 + 0.03, zz + e * 0.80), 0.0, v3(0.07, hh - 0.06, 0.52), r.next(), 0.0);
                        put(s, stone, v3(x - side * 0.04, y0, zz + e * 0.58), 0.0, v3(0.22, hh, 0.13), r.next(), 1.0);
                    }
                }
                put(s, dark, v3(x - side * 0.01, y, zz), 0.0, v3(0.12, 4.2, 1.7), 0.5, 0.0);
                for e in [-1.0, 1.0] {
                    put(s, stone, v3(x - side * 0.05, y, zz + e * 0.95), 0.0, v3(0.26, 4.4, 0.24), r.next(), 1.0);
                }
            }
            z += l;
        }
    }
}

/// Bend of the river: how far the valley line lies to the side at `z`.
fn bend(z: f64) -> f64 {
    16.0 * (z * 0.016).sin() + 0.0014 * z * z * if z < 0.0 { -0.5 } else { 0.35 }
}

/// Valley of white rock with a river, seen from downstream. `line` is the ground under the bridge.
pub fn gorge(s: &mut Scene, line: &dyn Fn(f64) -> f64, eye: [f64; 2]) {
    let h = |x: f64, z: f64| -> f64 {
        let away = smooth(5.0, 26.0, z.abs());
        let u = x - bend(z) * away;
        let base = line(u);
        let dry = smooth(-0.6, 1.6, base);
        // beds of rock step up the sides
        let q = base / 3.1 + (fbm(x * 0.045, z * 0.045 + 5.0) - 0.5) * 2.0;
        let step = (q.floor() + smooth(0.45, 0.85, q - q.floor())) * 3.1 - (q * 3.1 - base);
        let k = smooth(3.0, 9.0, base) * (0.35 + 0.65 * smooth(4.0, 14.0, z.abs()));
        let slope = base + (step - base) * k;
        let swell = (fbm(x * 0.022 + 9.0, z * 0.022) - 0.5) * 16.0 * smooth(20.0, 90.0, z.abs()) * smooth(6.0, 24.0, base);
        slope + swell + dry * ((fbm(x * 0.35, z * 0.35) - 0.5) * 1.3 + (fbm(x * 1.4, z * 1.4) - 0.5) * 0.35)
    };
    sheet(s, 700.0, [eye[0] + 12.0, eye[1] - 30.0], 0.18, 1.0, &h);
    let water = proto(s, vec![ScatterLod {
        vertices: [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|p| ScatterVertex { pos: [p[0], 0.0, p[1]], normal: [0.0, 1.0, 0.0], uv: p, aux: 0.0 }).to_vec(),
        indices: vec![0, 2, 1, 0, 3, 2],
        min_px: 0.0,
    }], mat::WATER, true);
    put(s, water, v3(0.0, 0.0, 0.0), 0.0, v3(420.0, 1.0, 420.0), 0.5, 0.0);
    let r = Rng(Cell::new(44));
    let p = Plants::new(s);
    let stones = boulders(s, &r);
    for i in 0..9000 {
        let near = i % 2 == 0;
        let (x, z) = if near { (eye[0] + r.span(-40.0, 60.0), eye[1] + r.span(-75.0, 6.0)) } else { (r.span(-130.0, 170.0), r.span(-60.0, 130.0)) };
        let y = h(x, z);
        if !(-0.7..45.0).contains(&y) || v2(x - eye[0], z - eye[1]).length() < 3.5 || z.abs() < 4.5 {
            continue;
        }
        let k = 0.05 + 0.22 * r.next() + 1.9 * r.next().powi(12) + if y < 0.5 { 0.15 } else { 0.0 };
        put(s, stones[(r.next() * 5.99) as usize], v3(x, y + k * 0.10, z), r.span(0.0, TAU), v3(k * r.span(0.9, 1.6), k * r.span(0.5, 0.9), k), r.next(), 1.0);
    }
    for _ in 0..9000 {
        let (x, z) = (r.span(-190.0, 220.0), r.span(-190.0, 130.0));
        let y = h(x, z);
        if y < 2.2 || z.abs() < 5.5 || v2(x - eye[0], z - eye[1]).length() < 9.0 || fbm(x * 0.05 + 20.0, z * 0.05) < 0.36 + 0.12 * r.next() {
            continue;
        }
        let far = smooth(20.0, 90.0, z.abs());
        p.bush(s, &r, v3(x, y - 0.1, z), r.span(0.3, 1.1) + 1.3 * far * r.next(), if r.next() > 0.45 { 1.0 } else { 3.0 });
    }
    let mut n = 0;
    while n < 330 {
        let (x, z) = (r.span(-230.0, 270.0), r.span(-260.0, 120.0));
        let y = h(x, z);
        n += 1;
        if y < 3.0 || z.abs() < 11.0 || (z > 0.0 && x.abs() < 62.0) || v2(x - eye[0], z - eye[1]).length() < 24.0 {
            continue;
        }
        let hh = r.span(5.0, 10.5);
        p.tree(s, &r, v3(x, y - 0.2, z), hh, hh * r.span(0.75, 1.0), if r.next() > 0.6 { 3.0 } else { 1.0 });
    }
    grass(s, &p, &r, eye, v2(0.2, -0.98), 40.0, &h, &|x, z| h(x, z) > 1.3 && fbm(x * 0.16 + 3.0, z * 0.16) > 0.45);
}

/// Road through a gate at the origin, with verges, pines and cypresses.
pub fn via(s: &mut Scene, eye: [f64; 2]) {
    let h = |x: f64, z: f64| -> f64 {
        let side = smooth(9.0, 26.0, x.abs());
        -0.04 + side * 1.1 + 4.5 * smooth(30.0, 90.0, x.abs()) + (fbm(x * 0.07, z * 0.07) - 0.5) * 1.2 * side + (fbm(x * 0.5, z * 0.5) - 0.5) * 0.10 - 0.02 * z.max(0.0)
    };
    sheet(s, 500.0, [eye[0] + 6.0, eye[1] - 16.0], 0.14, 0.0, &h);
    let r = Rng(Cell::new(8));
    let p = Plants::new(s);
    // worn basalt slabs of the road, kerbs of travertine
    let slabs: Vec<u32> = (0..7)
        .map(|k| {
            let n = 5 + k % 3;
            let o: Vec<DVec2> = (0..n).map(|i| { let a = TAU * (f64::from(i) + r.span(-0.22, 0.22)) / f64::from(n); v2(a.cos(), a.sin()) * r.span(0.46, 0.60) }).collect();
            let rows: Vec<Vec<DVec3>> = [(1.0, -0.2), (1.0, -0.035), (0.95, -0.008), (0.80, 0.0)].iter().map(|(q, y)| o.iter().map(|p| v3(p.x * q, *y, -p.y * q)).collect()).collect();
            let mut m = foreplay_polyamour::classical::skin(&rows, true);
            join(&mut m, &foreplay_polyamour::classical::lid(&rows[3], DVec3::Y));
            proto(s, vec![lod(&m, 0.0)], mat::SLATE, false)
        })
        .collect();
    let mut z = -40.0;
    let mut row = 0;
    while z < 60.0 {
        let mut x = -8.2 + 0.4 * f64::from(row % 2);
        while x < 8.4 {
            let q = v3(x + r.span(-0.06, 0.06), h(x, z) + r.span(0.015, 0.045), z + r.span(-0.06, 0.06));
            put(s, slabs[(r.next() * 6.99) as usize], q, r.span(0.0, TAU), v3(1.0, 1.0, 1.0), r.next(), 0.0);
            x += 0.86;
        }
        z += 0.76;
        row += 1;
    }
    let kerb = proto(s, vec![lod(&soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.04), 0.0)], mat::TRAVERTINE, false);
    for e in [-1.0, 1.0] {
        let mut z: f64 = -40.0;
        while z < 60.0 {
            let l = r.span(0.9, 1.7);
            if z.abs() > 5.0 {
                put(s, kerb, v3(e * 14.4, h(14.4, z) - 0.25, z + l * 0.5), 0.0, v3(0.5, 0.5, l - 0.02), r.next(), 1.0);
            }
            z += l;
        }
    }
    let stones = boulders(s, &r);
    for _ in 0..500 {
        let (x, z) = (r.span(9.5, 40.0) * if r.next() > 0.5 { 1.0 } else { -1.0 }, r.span(-40.0, 50.0));
        if v2(x - eye[0], z - eye[1]).length() > 4.0 && (x.abs() > 14.0 || z.abs() > 6.0) {
            let k = 0.04 + 0.5 * r.next().powi(6);
            put(s, stones[(r.next() * 5.99) as usize], v3(x, h(x, z) + k * 0.1, z), r.span(0.0, TAU), v3(k * 1.3, k, k), r.next(), 1.0);
        }
    }
    for (x, z, hh, w) in [(-27.0, -14.0, 15.0, 13.0), (-36.0, -30.0, 17.0, 15.0), (29.0, -20.0, 16.0, 14.0), (40.0, -36.0, 17.0, 16.0), (-50.0, -8.0, 16.0, 14.0), (22.0, -46.0, 15.0, 13.0), (52.0, -10.0, 17.0, 15.0), (-20.0, -60.0, 16.0, 14.0)] {
        pine(s, &p, &r, v3(x, h(x, z), z), hh, w);
    }
    for (x, z, hh) in [(-20.5, -9.0, 9.0), (-23.0, -5.0, 10.5), (21.0, -8.0, 10.0), (24.0, -12.0, 11.5), (19.5, -20.0, 9.5), (-19.0, -22.0, 10.0)] {
        cypress(s, &p, &r, v3(x, h(x, z) - 0.2, z), hh);
    }
    for i in 0..60 {
        let x = -150.0 + 5.0 * f64::from(i) + r.span(-3.0, 3.0);
        let z = r.span(-150.0, -80.0);
        p.tree(s, &r, v3(x, h(x, z) - 0.2, z), r.span(9.0, 15.0), r.span(8.0, 12.0), 1.0);
    }
    for _ in 0..700 {
        let (x, z) = (r.span(15.5, 60.0) * if r.next() > 0.5 { 1.0 } else { -1.0 }, r.span(-60.0, 40.0));
        if fbm(x * 0.11, z * 0.11) > 0.46 && v2(x - eye[0], z - eye[1]).length() > 6.0 {
            p.bush(s, &r, v3(x, h(x, z), z), r.span(0.25, 0.8), 3.0);
        }
    }
    grass(s, &p, &r, eye, v2(0.25, -0.97), 44.0, &h, &|x, _| x.abs() > 14.9);
}
