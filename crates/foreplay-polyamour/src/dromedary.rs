// SPDX-License-Identifier: MPL-2.0
//! A dromedary, grown from its anatomy: rib cage, hump, sweeping neck and long legs melt into one
//! skin. It walks the way camels do, both legs of one side together, and can carry a saddle cloth
//! and packs.
//!
//! Metres, Y up, it looks along +Z and stands on y = 0.

pub mod ridden;

use bevy_math::{IVec3, Vec3};

/// What a corner of the mesh belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Fur,
    Eye,
    /// Saddle cloth and packs: woven, with cloth coordinates in metres.
    Woven,
    Rope,
    /// Painted wood of a saddle.
    Wood,
}

#[derive(Clone, Debug, Default)]
pub struct Camel {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Linear light. Only fur has its own.
    pub colors: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub parts: Vec<Part>,
    pub triangles: Vec<[u32; 3]>,
    /// Where a lead rope is tied under the chin.
    pub chin: Vec3,
    /// Where the next one's rope is tied, at the back of the saddle.
    pub back: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamelSpec {
    /// 0 to 1: where in the stride it is.
    pub stride: f32,
    /// 0 stands still, 1 walks out.
    pub walking: f32,
    pub loaded: bool,
    /// A racer's saddle in front of the hump, no packs. Goes before `loaded`.
    pub racing: bool,
    /// Another number, another coat and size.
    pub seed: u32,
    /// Side of the cells the skin is built from, metres.
    pub cell: f32,
}

impl Default for CamelSpec {
    fn default() -> Self {
        Self { stride: 0.0, walking: 0.0, loaded: true, racing: false, seed: 1, cell: 0.02 }
    }
}

/// Metres it goes in one stride.
pub const STRIDE: f32 = 2.3;

/// A bone with flesh on it: a cone between two balls, or a ball drawn out along the axes.
#[derive(Clone, Copy, Debug)]
enum Flesh {
    Limb { a: Vec3, b: Vec3, r: [f32; 2], melt: f32 },
    Ball { at: Vec3, r: Vec3, lean: f32, melt: f32 },
}

fn limb(p: Vec3, a: Vec3, b: Vec3, r: [f32; 2]) -> f32 {
    let (u, v) = (p - a, b - a);
    let t = (u.dot(v) / v.length_squared()).clamp(0.0, 1.0);
    (u - v * t).length() - (r[0] + (r[1] - r[0]) * t)
}

fn ball(p: Vec3, r: Vec3) -> f32 {
    let (k, l) = ((p / r).length(), (p / (r * r)).length());
    if l < 1e-6 { -r.min_element() } else { k * (k - 1.0) / l }
}

fn melt(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

impl Flesh {
    fn far(&self, p: Vec3) -> f32 {
        match self {
            Self::Limb { a, b, r, .. } => limb(p, *a, *b, *r),
            Self::Ball { at, r, lean, .. } => {
                let (s, c) = lean.sin_cos();
                let q = p - *at;
                ball(Vec3::new(q.x, q.y * c - q.z * s, q.y * s + q.z * c), *r)
            }
        }
    }
    fn melt(&self) -> f32 {
        match self {
            Self::Limb { melt, .. } | Self::Ball { melt, .. } => *melt,
        }
    }
}

fn skin(flesh: &[Flesh], p: Vec3) -> f32 {
    flesh.iter().fold(9.0, |d, f| melt(d, f.far(p), f.melt()))
}

fn unit(seed: u32, k: u32) -> f32 {
    let mut v = seed.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B);
    v = (v ^ (v >> 15)).wrapping_mul(0x2C1B_3C6D);
    v = (v ^ (v >> 12)).wrapping_mul(0x297A_2D39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

fn noise(p: Vec3) -> f32 {
    let (c, f) = (p.floor().as_ivec3(), p - p.floor());
    let f = f * f * (3.0 - 2.0 * f);
    let v = |x, y, z| unit((c.x + x) as u32 ^ ((c.y + y) as u32).wrapping_mul(7919), (c.z + z) as u32);
    let m = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x = |y, z| m(v(0, y, z), v(1, y, z), f.x);
    m(m(x(0, 0), x(1, 0), f.y), m(x(0, 1), x(1, 1), f.y), f.z)
}

/// Joints of one leg from the top down to the pad.
fn leg(front: bool, side: f32, phase: f32, walking: f32) -> [Vec3; 5] {
    let rest = if front {
        [[0.150, 1.50, 0.50], [0.165, 1.14, 0.38], [0.150, 0.69, 0.45], [0.150, 0.15, 0.43], [0.150, 0.03, 0.49]]
    } else {
        [[0.130, 1.56, -0.60], [0.170, 1.12, -0.42], [0.140, 0.68, -0.76], [0.140, 0.15, -0.67], [0.140, 0.03, -0.61]]
    };
    let j = rest.map(|p| Vec3::new(p[0] * side, p[1], p[2]));
    let a = phase * std::f32::consts::TAU;
    // on the ground it goes back evenly; in the air it folds and comes forward
    let swing = -0.29 * a.cos() * walking;
    let fold = (a.sin().max(0.0)).powf(1.3) * walking;
    let (upper, knee, foot) = if front { (swing - 0.30 * fold, 0.95 * fold, 0.70 * fold) } else { (swing - 0.38 * fold, 0.72 * fold, 0.55 * fold) };
    let turn = |v: Vec3, a: f32| {
        let (s, c) = a.sin_cos();
        Vec3::new(v.x, v.y * c - v.z * s, v.y * s + v.z * c)
    };
    // a positive turn takes the foot back
    let mut out = j;
    let first = if front { [upper, upper, upper + knee, upper + knee + foot] } else { [upper, upper - 0.25 * fold, upper + knee, upper + knee + foot] };
    for k in 0..4 {
        out[k + 1] = out[k] + turn(j[k + 1] - j[k], first[k]);
    }
    out
}

/// Builds one camel.
pub fn camel(spec: &CamelSpec) -> Camel {
    grown(spec).0
}

/// The camel, its flesh as it stood before the feet were put on the ground, what that took, and size.
fn grown(spec: &CamelSpec) -> (Camel, Vec<Flesh>, f32, f32) {
    let v = Vec3::new;
    let u = |k| unit(spec.seed, k);
    let mut f = vec![
        Flesh::Ball { at: v(0.0, 1.50, 0.14), r: v(0.285, 0.385, 0.62), lean: 0.05, melt: 0.10 },
        Flesh::Ball { at: v(0.0, 1.40, 0.50), r: v(0.215, 0.37, 0.29), lean: 0.0, melt: 0.14 },
        Flesh::Ball { at: v(0.0, 1.59, -0.34), r: v(0.245, 0.275, 0.42), lean: -0.10, melt: 0.14 },
        Flesh::Ball { at: v(0.0, 1.60, -0.62), r: v(0.205, 0.235, 0.28), lean: 0.25, melt: 0.12 },
        Flesh::Ball { at: v(0.0, 1.90, -0.06), r: v(0.150, 0.27, 0.36 + 0.05 * u(1)), lean: 0.0, melt: 0.16 },
        Flesh::Ball { at: v(0.0, 2.09 + 0.05 * u(2), -0.09), r: v(0.075, 0.10, 0.14), lean: 0.0, melt: 0.12 },
        Flesh::Ball { at: v(0.0, 1.76, 0.44), r: v(0.115, 0.15, 0.24), lean: 0.0, melt: 0.14 },
        Flesh::Ball { at: v(0.0, 1.035, 0.44), r: v(0.085, 0.045, 0.11), lean: 0.0, melt: 0.05 },
    ];
    let nod = 0.035 * (spec.stride * 2.0 * std::f32::consts::TAU).sin() * spec.walking;
    let neck = [(0.0, 1.55, 0.66, 0.185), (0.0, 1.41, 0.94, 0.138), (0.0, 1.42, 1.17, 0.112), (0.0, 1.60, 1.36, 0.096), (0.0, 1.86, 1.46, 0.086), (0.0, 2.09, 1.52, 0.080)];
    for (k, w) in neck.windows(2).enumerate() {
        let q = |i: usize, w: (f32, f32, f32, f32)| v(w.0, w.1 + nod * i as f32 / 5.0, w.2 + nod * 0.6 * i as f32 / 5.0);
        f.push(Flesh::Limb { a: q(k, w[0]), b: q(k + 1, w[1]), r: [w[0].3, w[1].3], melt: if k == 0 { 0.16 } else { 0.05 } });
    }
    let h = v(0.0, nod, nod * 0.6);
    f.extend([
        Flesh::Ball { at: h + v(0.0, 2.185, 1.60), r: v(0.080, 0.088, 0.125), lean: 0.35, melt: 0.06 },
        Flesh::Limb { a: h + v(0.0, 2.175, 1.67), b: h + v(0.0, 2.095, 1.925), r: [0.070, 0.047], melt: 0.05 },
        Flesh::Limb { a: h + v(0.0, 2.095, 1.66), b: h + v(0.0, 2.040, 1.900), r: [0.050, 0.030], melt: 0.04 },
        Flesh::Ball { at: h + v(0.0, 2.073, 1.955), r: v(0.043, 0.040, 0.045), lean: 0.3, melt: 0.035 },
        Flesh::Ball { at: h + v(0.0, 2.025, 1.925), r: v(0.033, 0.022, 0.040), lean: 0.2, melt: 0.020 },
    ]);
    let eyes = [-1.0, 1.0].map(|s| h + v(0.066 * s, 2.200, 1.685));
    for s in [-1.0, 1.0] {
        f.push(Flesh::Ball { at: h + v(0.056 * s, 2.228, 1.680), r: v(0.026, 0.020, 0.045), lean: 0.3, melt: 0.025 });
        f.push(Flesh::Limb { a: h + v(0.060 * s, 2.235, 1.545), b: h + v(0.098 * s, 2.315, 1.520), r: [0.022, 0.012], melt: 0.02 });
    }
    // both legs of a side go together, the hind foot a little earlier
    let mut lowest = f32::MAX;
    for (s, phase) in [(1.0, spec.stride), (-1.0, spec.stride + 0.5)] {
        for front in [true, false] {
            let j = leg(front, s, phase + if front { 0.0 } else { 0.06 }, spec.walking);
            let r = if front { [0.120, 0.078, 0.056, 0.034, 0.034] } else { [0.165, 0.102, 0.052, 0.033, 0.034] };
            for k in 0..3 {
                f.push(Flesh::Limb { a: j[k], b: j[k + 1], r: [r[k], if k == 2 { r[3] } else { r[k + 1] * 0.86 }], melt: [0.13, 0.05, 0.03][k] });
            }
            f.push(Flesh::Ball { at: j[2], r: Vec3::splat(r[2] * 1.12), lean: 0.0, melt: 0.03 });
            f.push(Flesh::Ball { at: j[3], r: Vec3::splat(0.043), lean: 0.0, melt: 0.03 });
            f.push(Flesh::Limb { a: j[3], b: j[4], r: [0.036, 0.040], melt: 0.03 });
            f.push(Flesh::Ball { at: j[4] + v(0.0, 0.004, 0.018), r: v(0.082, 0.036, 0.100), lean: 0.0, melt: 0.03 });
            lowest = lowest.min(j[4].y - 0.032);
        }
    }
    let sway = 0.05 * (spec.stride * std::f32::consts::TAU).sin() * spec.walking;
    f.push(Flesh::Limb { a: v(0.0, 1.62, -0.86), b: v(sway, 1.22, -0.955), r: [0.030, 0.016], melt: 0.05 });
    f.push(Flesh::Ball { at: v(sway, 1.10, -0.965), r: v(0.024, 0.13, 0.028), lean: 0.0, melt: 0.03 });

    let mut c = Camel { chin: h + v(0.0, 2.02, 1.80), back: v(0.0, 1.82, -0.52), ..Default::default() };
    let coat = [[0.46, 0.285, 0.145], [0.36, 0.205, 0.100], [0.56, 0.40, 0.245], [0.27, 0.150, 0.075]][(u(3) * 3.99) as usize];
    net(&mut c, v(-0.42, -0.08, -1.08), v(0.42, 2.44, 2.06), spec.cell, &|p| skin(&f, p));
    c.parts = vec![Part::Fur; c.points.len()];
    for (p, n) in c.points.iter().zip(&c.normals) {
        // darker wool on the hump, the crest of the neck and the tail; pale belly, legs and muzzle
        let wool = ((p.y - 1.80) / 0.25).clamp(0.0, 1.0) * ((0.75 - p.z) / 0.2).clamp(0.0, 1.0);
        let mane = ((p.z - 0.65) / 0.2).clamp(0.0, 1.0) * ((1.62 - p.z) / 0.1).clamp(0.0, 1.0);
        let low = ((1.25 - p.y) / 0.5).clamp(0.0, 1.0);
        let mottle = noise(*p * 9.0) * 0.6 + noise(*p * 31.0) * 0.4;
        let k = (1.0 - 0.38 * wool - 0.26 * mane * (0.5 - 0.5 * n.z) + 0.22 * low + 0.10 * (-n.y).max(0.0)) * (0.80 + 0.40 * mottle);
        let mut col = coat.map(|v| v * k);
        // dark nostrils and lips, bare pads and knees
        let q = *p - h;
        let slit = [-1.0f32, 1.0].iter().map(|s| (v((q.x - 0.026 * s) * 1.6, (q.y - 2.098) * 2.4, q.z - 1.958)).length()).fold(9.0, f32::min);
        let lips = ((q.y - 2.044 + (q.z - 1.9) * 0.25).abs() / 0.006).min(1.0).max(((1.86 - q.z) / 0.03).clamp(0.0, 1.0));
        let dark = ((slit - 0.014) / 0.008).clamp(0.0, 1.0) * (0.35 + 0.65 * lips) * ((p.y - 0.004) / 0.03).clamp(0.45, 1.0);
        col = col.map(|v| v * (0.12 + 0.88 * dark));
        c.colors.push(col);
        // round the chest, the rump and over the back the coat goes on without a stretch
        c.uv.push([p.z + p.x.abs(), p.y + 0.8 * p.x.abs()]);
    }
    for e in eyes {
        add_ball(&mut c, e, 0.0215, Part::Eye);
    }
    if spec.racing {
        ridden::saddle(&mut c, &f, spec);
    } else if spec.loaded {
        load(&mut c, &f, spec);
    }
    // whichever foot is lowest stands on the ground
    let size = 0.95 + 0.10 * u(4);
    c.points.iter_mut().chain([&mut c.chin, &mut c.back]).for_each(|p| *p = (*p - Vec3::Y * lowest) * size);
    (c, f, lowest, size)
}

/// Saddle cloth, two packs, a girth and a halter.
fn load(c: &mut Camel, f: &[Flesh], spec: &CamelSpec) {
    let v = Vec3::new;
    let from = c.points.len();
    // the cloth lies on the back like a second skin, a thumb thick, with a soft edge
    let body = &f[..8];
    net(c, v(-0.52, 1.15, -0.68), v(0.52, 2.40, 0.56), spec.cell, &|p| {
        let d = skin(body, p);
        let wave = 0.012 * (p.z * 21.0).sin() * (p.y * 9.0).cos() + 0.010 * (noise(p * 7.0) - 0.5);
        let shell = (d - 0.040 - wave).max(0.006 - d);
        let edge = (1.30 - p.y + 0.03 * (p.z * 5.0).cos()).max((p.z + 0.06).abs() - 0.46);
        shell.max(edge)
    });
    let edge = c.points.len();
    let pack = |p: Vec3, s: f32| {
        // stuffed bags: a box with round corners that bulges and hangs a little askew
        let q = p - v(0.415 * s, 1.50, -0.07 + 0.03 * s);
        let r = v(0.105, 0.235, 0.30) + 0.02 * v((q.y * 9.0).cos(), (q.z * 8.0).cos(), (q.y * 7.0).cos());
        let e = q.abs() - r + 0.09;
        e.max(Vec3::ZERO).length() + e.max_element().min(0.0) - 0.09 + 0.016 * noise(p * 11.0)
    };
    for s in [-1.0, 1.0] {
        net(c, v(0.415 * s - 0.20, 1.17, -0.46), v(0.415 * s + 0.20, 1.83, 0.32), spec.cell, &|p| pack(p, s));
    }
    for i in from..c.points.len() {
        let p = c.points[i];
        // cloth coordinates run along the back and round it
        let round = if i < edge { p.x.atan2(p.y - 1.45) * 0.45 } else { p.y };
        c.uv.push([p.z + 0.5, round + 1.0]);
        c.parts.push(Part::Woven);
        c.colors.push([0.3, 0.05, 0.04]);
    }
    straps(c, f);
}

/// The girth goes round the chest, the halter round the muzzle, both by feeling for the skin.
fn straps(c: &mut Camel, f: &[Flesh]) {
    let v = Vec3::new;
    let round = |mid: Vec3, tilt: f32, far: f32| -> Vec<Vec3> {
        (0..=40)
            .map(|k| {
                let (s, cs) = (k as f32 / 40.0 * std::f32::consts::TAU).sin_cos();
                let d = v(s, cs, -cs * tilt).normalize();
                let mut r = 0.02;
                while r < 0.8 && skin(f, mid + d * r) < far {
                    r += 0.004;
                }
                mid + d * r
            })
            .collect()
    };
    let head = c.chin - v(0.0, 2.02, 1.80);
    for line in [round(v(0.0, 1.45, 0.26), 0.0, 0.012), round(v(0.0, 1.55, -0.40), 0.0, 0.012), round(head + v(0.0, 2.10, 1.83), -0.2, 0.004), round(head + v(0.0, 2.14, 1.60), 0.9, 0.004)] {
        let thick = if line[0].z > 1.0 { 0.007 } else { 0.012 };
        rope(c, &line, thick);
    }
}

/// Adds a rope through some points.
pub fn rope(c: &mut Camel, line: &[Vec3], thick: f32) {
    let base = c.points.len() as u32;
    let mut run = 0.0;
    for (k, p) in line.iter().enumerate() {
        let along = (line[(k + 1).min(line.len() - 1)] - line[k.saturating_sub(1)]).normalize_or(Vec3::Z);
        let a = along.any_orthonormal_vector();
        let b = along.cross(a);
        run += p.distance(line[k.saturating_sub(1)]);
        for i in 0..6 {
            let (s, cs) = (i as f32 / 6.0 * std::f32::consts::TAU).sin_cos();
            let n = a * cs + b * s;
            c.points.push(*p + n * thick);
            c.normals.push(n);
            c.colors.push([0.4, 0.3, 0.2]);
            c.uv.push([i as f32 / 6.0 * 0.05, run]);
            c.parts.push(Part::Rope);
        }
    }
    for k in 0..line.len() as u32 - 1 {
        for i in 0..6 {
            let q = |k: u32, i: u32| base + k * 6 + i % 6;
            c.triangles.push([q(k, i), q(k, i + 1), q(k + 1, i)]);
            c.triangles.push([q(k, i + 1), q(k + 1, i + 1), q(k + 1, i)]);
        }
    }
}

fn add_ball(c: &mut Camel, at: Vec3, r: f32, part: Part) {
    let base = c.points.len() as u32;
    let (m, n) = (8, 12);
    for j in 0..=m {
        let (sj, cj) = (j as f32 / m as f32 * std::f32::consts::PI).sin_cos();
        for i in 0..n {
            let (s, cs) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
            let e = Vec3::new(sj * cs, cj, sj * s);
            c.points.push(at + e * r);
            c.normals.push(e);
            c.colors.push([0.02, 0.012, 0.008]);
            c.uv.push([0.0; 2]);
            c.parts.push(part);
        }
    }
    for j in 0..m as u32 {
        for i in 0..n as u32 {
            let q = |j: u32, i: u32| base + j * n as u32 + i % n as u32;
            c.triangles.push([q(j, i), q(j, i + 1), q(j + 1, i)]);
            c.triangles.push([q(j, i + 1), q(j + 1, i + 1), q(j + 1, i)]);
        }
    }
}

/// The surface where `far` is 0, as a net with one point in every cell that it crosses.
fn net(c: &mut Camel, lo: Vec3, hi: Vec3, cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync)) {
    let n = ((hi - lo) / cell).ceil().as_ivec3() + 1;
    let at = |p: IVec3| (p.x + n.x * (p.y + n.y * p.z)) as usize;
    let layer = (n.x * n.y) as usize;
    let mut d = vec![0.0f32; layer * n.z as usize];
    let each = (n.z as usize).div_ceil(std::thread::available_parallelism().map_or(1, |v| v.get()).min(8));
    std::thread::scope(|s| {
        for (k, part) in d.chunks_mut(each * layer).enumerate() {
            s.spawn(move || {
                for (i, v) in part.iter_mut().enumerate() {
                    let i = (i + k * each * layer) as i32;
                    *v = far(lo + IVec3::new(i % n.x, i / n.x % n.y, i / n.x / n.y).as_vec3() * cell);
                }
            });
        }
    });
    let mut id = vec![u32::MAX; d.len()];
    let corners: [IVec3; 8] = std::array::from_fn(|k| IVec3::new(k as i32 & 1, k as i32 >> 1 & 1, k as i32 >> 2));
    for z in 0..n.z - 1 {
        for y in 0..n.y - 1 {
            for x in 0..n.x - 1 {
                let p = IVec3::new(x, y, z);
                let v = corners.map(|k| d[at(p + k)]);
                if v.iter().all(|v| *v > 0.0) || v.iter().all(|v| *v <= 0.0) {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for bit in [1usize, 2, 4] {
                        let b = a | bit;
                        if b != a && (v[a] > 0.0) != (v[b] > 0.0) {
                            sum += corners[a].as_vec3().lerp(corners[b].as_vec3(), v[a] / (v[a] - v[b]));
                            count += 1.0;
                        }
                    }
                }
                let q = lo + (p.as_vec3() + sum / count) * cell;
                let e = cell * 0.4;
                let g = |a: Vec3| far(q + a * e) - far(q - a * e);
                id[at(p)] = c.points.len() as u32;
                c.points.push(q);
                c.normals.push(Vec3::new(g(Vec3::X), g(Vec3::Y), g(Vec3::Z)).normalize_or(Vec3::Y));
            }
        }
    }
    for z in 1..n.z - 1 {
        for y in 1..n.y - 1 {
            for x in 1..n.x - 1 {
                let p = IVec3::new(x, y, z);
                for (a, b, e) in [(IVec3::Y, IVec3::Z, IVec3::X), (IVec3::Z, IVec3::X, IVec3::Y), (IVec3::X, IVec3::Y, IVec3::Z)] {
                    let (s, t) = (d[at(p)], d[at(p + e)]);
                    if (s > 0.0) == (t > 0.0) {
                        continue;
                    }
                    let q = [p - a - b, p - b, p, p - a].map(|k| id[at(k)]);
                    if q.contains(&u32::MAX) {
                        continue;
                    }
                    let q = if s > 0.0 { [q[3], q[2], q[1], q[0]] } else { q };
                    c.triangles.push([q[0], q[1], q[2]]);
                    c.triangles.push([q[0], q[2], q[3]]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_has_a_camels_measures_and_stands_on_the_ground() {
        for k in 0..4 {
            let c = camel(&CamelSpec { stride: k as f32 / 4.0, walking: 1.0, cell: 0.04, ..Default::default() });
            let (lo, hi) = c.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
            assert!(lo.y.abs() < 0.03, "feet at {}", lo.y);
            // top of the head or the hump 2.1 to 2.6 m, nose to tail about three metres
            assert!((2.1..2.6).contains(&hi.y) && (2.6..3.4).contains(&(hi.z - lo.z)), "{lo} {hi}");
            assert!(c.triangles.iter().flatten().all(|&i| (i as usize) < c.points.len()));
            assert!([c.normals.len(), c.colors.len(), c.uv.len(), c.parts.len()].iter().all(|&n| n == c.points.len()));
        }
    }

    #[test]
    fn the_skin_is_closed_and_faces_out() {
        let c = camel(&CamelSpec { loaded: false, cell: 0.04, ..Default::default() });
        // the volume of a closed skin that faces out is positive: a camel weighs about half a ton
        let v: f32 = c.triangles.iter().map(|t| { let [a, b, d] = t.map(|i| c.points[i as usize]); a.dot(b.cross(d)) / 6.0 }).sum();
        assert!((0.35..0.75).contains(&v), "{v} m3");
    }
}
