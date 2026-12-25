// SPDX-License-Identifier: MPL-2.0
//! Ready-made plants and litter for a forest floor: moss, fallen leaves, ferns, wood sorrel, grass,
//! mushrooms, twigs and leafy sprays. Every mesh comes from the code below, no asset files.
//!
//! The material numbers of the meshes belong to [`UNDERGROWTH_WGSL`], whose
//! `undergrowth_colour(s: ScatterSurface) -> vec4f` answers for all of them.

use std::f32::consts::{PI, TAU};

use crate::{ScatterLod, ScatterPrototype, ScatterVertex};

/// Colours of the meshes here (rgb linear albedo, a = ambient occlusion), to call from a
/// `scatter_material`.
pub const UNDERGROWTH_WGSL: &str = include_str!("../shaders/undergrowth.wgsl");

/// Deterministic xorshift so the scene is identical on every machine.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

pub(crate) type V3 = [f32; 3];
pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn mul(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub(crate) fn norm(a: V3) -> V3 {
    mul(a, 1.0 / dot(a, a).sqrt().max(1e-12))
}

fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xff_ffff) as f32 / 16_777_215.0
}

/// Smooth value noise in [0, 1].
#[must_use]
pub fn noise(p: V3) -> f32 {
    let c = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - c[0], p[1] - c[1], p[2] - c[2]].map(|t| t * t * (3.0 - 2.0 * t));
    let (x, y, z) = (c[0] as i32, c[1] as i32, c[2] as i32);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |j: i32, k: i32| l(hash3(x, y + j, z + k), hash3(x + 1, y + j, z + k), f[0]);
    l(l(row(0, 0), row(1, 0), f[1]), l(row(0, 1), row(1, 1), f[1]), f[2])
}

#[derive(Default)]
pub(crate) struct Mesh {
    pub v: Vec<ScatterVertex>,
    pub i: Vec<u32>,
}

impl Mesh {
    pub fn vert(&mut self, pos: V3, normal: V3, uv: [f32; 2], aux: f32) -> u32 {
        self.v.push(ScatterVertex { pos, normal, uv, aux });
        self.v.len() as u32 - 1
    }
    /// Joins the last `nx + 1` by `ny + 1` vertices into a sheet.
    pub fn sheet(&mut self, base: u32, nx: u32, ny: u32, flip: bool) {
        for j in 0..ny {
            for i in 0..nx {
                let a = base + j * (nx + 1) + i;
                let (b, c, d) = (a + 1, a + nx + 1, a + nx + 2);
                if flip {
                    self.i.extend_from_slice(&[a, b, c, b, d, c]);
                } else {
                    self.i.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
        }
    }
    /// Area-weighted normals from the triangles, for vertices from `base` on.
    pub fn smooth_normals(&mut self, base: usize) {
        for v in &mut self.v[base..] {
            v.normal = [0.0; 3];
        }
        for t in self.i.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|k| k as usize);
            if a < base {
                continue;
            }
            let n = cross(sub(self.v[b].pos, self.v[a].pos), sub(self.v[c].pos, self.v[a].pos));
            for k in [a, b, c] {
                self.v[k].normal = add(self.v[k].normal, n);
            }
        }
        for v in &mut self.v[base..] {
            v.normal = norm(v.normal);
        }
    }
    pub fn lod(self, min_px: f32) -> ScatterLod {
        ScatterLod { vertices: self.v, indices: self.i, min_px }
    }
}

pub(crate) fn proto(lods: Vec<ScatterLod>, material: u32, two_sided: bool) -> ScatterPrototype {
    ScatterPrototype { lods, material, two_sided }
}

// ---- moss ----

/// Feather-moss: short stems with a fan of tiny leaves, `shoots` of them in a cushion 34 mm across.
#[must_use]
pub fn moss_lod(shoots: u32, leaves: u32, width: f32, seed: u64, min_px: f32) -> ScatterLod {
    let mut r = Rng::new(seed);
    let mut m = Mesh::default();
    for k in 0..shoots {
        let a = k as f32 * 2.399_963 + r.range(-0.3, 0.3);
        let rad = 0.017 * ((k as f32 + 0.5) / shoots as f32).sqrt();
        let dome = 1.0 - 0.55 * (rad / 0.017).powi(2);
        let (ca, sa) = (a.cos(), a.sin());
        let tall = 0.0125 * dome * r.range(0.75, 1.15);
        let lean = 0.35 + 0.8 * rad / 0.017;
        let root = [ca * rad, -0.002, sa * rad];
        let tip = add(root, [ca * lean * tall, tall, sa * lean * tall]);
        let stem = sub(tip, root);
        for l in 0..leaves {
            let t = (l as f32 + 0.6) / leaves as f32;
            let p = add(root, mul(stem, t));
            let b = a + l as f32 * 2.1 + r.range(-0.4, 0.4);
            let len = 0.0052 * (1.15 - 0.45 * t) * if leaves == 1 { 1.9 } else { 1.0 };
            let out = [b.cos() * len, len * (0.45 + 0.5 * t), b.sin() * len];
            let side = [-b.sin() * width, 0.0, b.cos() * width];
            let n = norm(add(norm([b.cos() * 0.5, 1.0, b.sin() * 0.5]), [ca * rad * 25.0, 0.0, sa * rad * 25.0]));
            let aux = (p[1] / 0.0125).clamp(0.0, 1.0);
            let i0 = m.vert(sub(p, side), n, [0.0, 0.0], aux * 0.8);
            m.vert(add(p, side), n, [1.0, 0.0], aux * 0.8);
            m.vert(add(p, out), n, [0.5, 1.0], (aux + 0.2).min(1.0));
            m.i.extend_from_slice(&[i0, i0 + 1, i0 + 2]);
        }
    }
    m.lod(min_px)
}

/// Moss cushion, about 4 cm across.
#[must_use]
pub fn moss_tuft() -> ScatterPrototype {
    proto(
        vec![
            moss_lod(46, 7, 0.0010, 11, 90.0),
            moss_lod(30, 3, 0.0019, 12, 34.0),
            moss_lod(16, 1, 0.0034, 13, 11.0),
            moss_lod(6, 1, 0.0062, 14, 3.5),
        ],
        1,
        true,
    )
}

// ---- fallen leaves ----

/// A fallen leaf of `len` metres with `lobes` waves down each side, 0 for a plain one; `curl` 0 lies
/// flat.
#[must_use]
pub fn leaf_lod(len: f32, lobes: f32, curl: f32, nx: u32, ny: u32, min_px: f32) -> ScatterLod {
    let mut m = Mesh::default();
    for j in 0..=ny {
        for i in 0..=nx {
            let (s, t) = (i as f32 / nx as f32 * 2.0 - 1.0, j as f32 / ny as f32);
            let body = (PI * t.powf(0.85)).sin().max(0.0).powf(0.8);
            let lobe = if lobes > 0.0 { 1.0 - 0.36 * (0.5 + 0.5 * (t * lobes * TAU).cos()) } else { 1.0 };
            let w = len * (0.30 * body * lobe + 0.012);
            let x = s * w;
            let z = (t - 0.5) * len - s.abs() * w * 0.25;
            let fold = 0.10 * len * s.abs().powf(1.6) * (0.4 + body);
            let y = curl * (fold + 0.30 * len * (t - 0.45).powi(2)) + 0.008 * len * (t * 17.0 + s * 3.0).sin() * s;
            m.vert([x, y + 0.001, z], [0.0, 1.0, 0.0], [s * 0.5 + 0.5, t], 0.55 + 0.45 * s.abs());
        }
    }
    m.sheet(0, nx, ny, false);
    m.smooth_normals(0);
    m.lod(min_px)
}

/// Fallen beech leaf, 5 cm.
#[must_use]
pub fn leaf() -> ScatterPrototype {
    let l = |nx, ny, px| leaf_lod(0.05, 0.0, 1.0, nx, ny, px);
    proto(vec![l(8, 14, 80.0), l(4, 6, 20.0), l(2, 2, 3.0)], 2, true)
}

/// Fallen oak leaf, 8 cm, lobed and more curled.
#[must_use]
pub fn oak_leaf() -> ScatterPrototype {
    let l = |nx, ny, px| leaf_lod(0.08, 4.0, 1.5, nx, ny, px);
    proto(vec![l(8, 34, 90.0), l(4, 17, 24.0), l(2, 5, 3.0)], 2, true)
}

// ---- plants ----

/// Fern: a rosette of arching fronds, up to half a metre long.
#[must_use]
pub fn fern_lod(seed: u64, fronds: u32, pinnae: u32, teeth: u32, min_px: f32) -> ScatterLod {
    let mut r = Rng::new(seed);
    let mut m = Mesh::default();
    for f in 0..fronds {
        let a = TAU * (f as f32 + r.range(-0.25, 0.25)) / fronds as f32;
        let (ca, sa) = (a.cos(), a.sin());
        let len = r.range(0.75, 1.0) * 0.5;
        let rise = r.range(0.95, 1.35);
        let side0 = [-sa, 0.0, ca];
        let twist = r.range(-0.25, 0.25);
        let at = |t: f32| {
            let out = len * (0.25 * t + 0.62 * t * t);
            [ca * out, len * (rise * t - 0.62 * rise * t * t * t), sa * out]
        };
        // rachis: a thin strip
        let n = pinnae.max(4) / 2;
        let base = m.v.len() as u32;
        for k in 0..=n {
            let t = k as f32 / n as f32;
            let w = 0.0022 * (1.0 - 0.8 * t);
            for s in [-1.0f32, 1.0] {
                m.vert(add(at(t), mul(side0, s * w)), [ca * 0.3, 0.95, sa * 0.3], [0.5, t], 0.15 + 0.4 * t);
            }
        }
        m.sheet(base, 1, n, false);
        for k in 0..pinnae {
            let t = 0.16 + 0.84 * (k as f32 + 0.5) / pinnae as f32;
            let p = at(t);
            let fwd = norm(sub(at((t + 0.02).min(1.02)), at(t - 0.02)));
            let shape = ((t - 0.10) / 0.22).min(1.0) * (1.0 - t).powf(0.75) * 1.25 + 0.03;
            let l = len * 0.36 * shape;
            let w = len * 0.86 / pinnae as f32 * 0.60;
            for s in [-1.0f32, 1.0] {
                let side = norm(add(mul(side0, s), add(mul(fwd, 0.38), [0.0, twist * s, 0.0])));
                let up = norm(cross(mul(fwd, s), side));
                let nrm = if up[1] < 0.0 { mul(up, -1.0) } else { up };
                let b = m.v.len() as u32;
                for q in 0..=teeth {
                    let u = q as f32 / teeth as f32;
                    let droop = -0.22 * l * u * u;
                    let c = add(add(p, mul(side, l * u)), [0.0, droop, 0.0]);
                    let saw = if teeth > 3 && q % 2 == 1 { 0.62 } else { 1.0 };
                    let hw = w * (1.0 - u).powf(0.55) * saw + 0.0004;
                    let tilt = add(nrm, mul(side, 0.25 * u));
                    for e in [-1.0f32, 1.0] {
                        m.vert(add(c, mul(fwd, e * hw)), norm(add(tilt, mul(fwd, e * 0.25))), [e * 0.5 + 0.5, u], 0.35 + 0.5 * t + 0.15 * u);
                    }
                }
                m.sheet(b, 1, teeth, false);
            }
        }
    }
    m.lod(min_px)
}

/// Fern, about 80 cm across.
#[must_use]
pub fn fern(seed: u64) -> ScatterPrototype {
    proto(
        vec![
            fern_lod(seed, 9, 30, 10, 420.0),
            fern_lod(seed, 9, 30, 4, 170.0),
            fern_lod(seed, 9, 18, 2, 60.0),
            fern_lod(seed, 7, 9, 1, 8.0),
        ],
        5,
        true,
    )
}

/// Wood sorrel: stalks with three heart-shaped leaflets each.
fn sorrel_lod(plants: u32, fine: bool, min_px: f32) -> ScatterLod {
    let mut r = Rng::new(77);
    let mut m = Mesh::default();
    for _ in 0..plants {
        let (a, rad) = (r.range(0.0, TAU), 0.035 * r.f().sqrt());
        let h = r.range(0.022, 0.045);
        let foot = [a.cos() * rad, -0.002, a.sin() * rad];
        let top = add(foot, [a.cos() * 0.35 * h, h, a.sin() * 0.35 * h]);
        if fine {
            for (dx, dz) in [(0.0005, 0.0), (0.0, 0.0005)] {
                let b = m.vert(sub(foot, [dx, 0.0, dz]), [dz * 2e3, 0.2, dx * 2e3], [0.5, 0.0], 0.1);
                m.vert(add(foot, [dx, 0.0, dz]), [dz * 2e3, 0.2, dx * 2e3], [0.5, 0.0], 0.1);
                m.vert(top, [dz * 2e3, 0.2, dx * 2e3], [0.5, 0.0], 0.5);
                m.i.extend_from_slice(&[b, b + 1, b + 2]);
            }
        }
        let size = r.range(0.010, 0.015);
        let turn = r.range(0.0, TAU);
        for k in 0..3 {
            let d = turn + k as f32 * TAU / 3.0;
            let out = [d.cos(), 0.0, d.sin()];
            let side = [-d.sin(), 0.0, d.cos()];
            // half a heart, mirrored; folded along the middle
            let half: &[(f32, f32)] = if fine {
                &[(0.0, 0.0), (0.35, 0.42), (0.72, 0.66), (1.0, 0.58), (1.08, 0.32), (0.94, 0.0)]
            } else {
                &[(0.0, 0.0), (0.85, 0.66), (0.98, 0.0)]
            };
            for s in [-1.0f32, 1.0] {
                let b = m.v.len() as u32;
                for (u, w) in half {
                    let y = 0.30 * w - 0.16 * u * u;
                    let p = add(top, mul(add(add(mul(out, *u), mul(side, s * w)), [0.0, y, 0.0]), size));
                    m.vert(p, norm(add([0.0, 1.0, 0.0], add(mul(side, -s * 0.35), mul(out, 0.2)))), [0.5 + 0.5 * s * w, *u], 0.7 + 0.3 * w);
                }
                for q in 1..half.len() as u32 - 1 {
                    m.i.extend_from_slice(&[b, b + q, b + q + 1]);
                }
            }
        }
    }
    m.lod(min_px)
}

/// A patch of wood sorrel, 8 cm across.
#[must_use]
pub fn sorrel() -> ScatterPrototype {
    proto(vec![sorrel_lod(11, true, 70.0), sorrel_lod(9, false, 12.0)], 6, true)
}

fn grass_lod(blades: u32, segs: u32, widen: f32, min_px: f32) -> ScatterLod {
    let mut r = Rng::new(5);
    let mut m = Mesh::default();
    for _ in 0..blades {
        let a = r.range(0.0, TAU);
        let (ca, sa) = (a.cos(), a.sin());
        let root = [ca * 0.008 * r.f(), -0.003, sa * 0.008 * r.f()];
        let (h, lean) = (r.range(0.05, 0.13), r.range(0.15, 0.95));
        let w = r.range(0.0009, 0.0015) * widen;
        let base = m.v.len() as u32;
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let c = add(root, [ca * lean * h * t * t, h * (t - 0.35 * lean * t * t * t), sa * lean * h * t * t]);
            let n = norm([-ca * lean * t, 1.0 - 0.5 * t, -sa * lean * t]);
            for s in [-1.0f32, 1.0] {
                let hw = w * (1.0 - t * t) + 0.0001;
                m.vert(add(c, [-sa * s * hw, 0.0, ca * s * hw]), norm(add(n, [-sa * s * 0.3, 0.0, ca * s * 0.3])), [s * 0.5 + 0.5, t], 0.2 + 0.8 * t);
            }
        }
        m.sheet(base, 1, segs, false);
    }
    m.lod(min_px)
}

/// A few blades of wood grass, up to 13 cm tall.
#[must_use]
pub fn grass() -> ScatterPrototype {
    proto(vec![grass_lod(13, 7, 1.0, 110.0), grass_lod(10, 3, 1.4, 30.0), grass_lod(6, 2, 2.4, 6.0)], 7, true)
}

/// Surface of revolution along a bent axis; `profile` is (radius, height, aux).
pub(crate) fn lathe(m: &mut Mesh, foot: V3, bend: [f32; 2], sides: u32, profile: &[(f32, f32, f32)]) {
    let base = m.v.len();
    let top = profile.last().map_or(1.0, |p| p.1).max(1e-4);
    for (j, (rad, y, aux)) in profile.iter().enumerate() {
        let k = (y / top).clamp(0.0, 1.2).powi(2) * top;
        for i in 0..=sides {
            let a = TAU * i as f32 / sides as f32;
            let p = add(foot, [bend[0] * k + rad * a.cos(), *y, bend[1] * k + rad * a.sin()]);
            m.vert(p, [a.cos(), 0.3, a.sin()], [i as f32 / sides as f32, j as f32 / profile.len() as f32], *aux);
        }
    }
    m.sheet(base as u32, sides, profile.len() as u32 - 1, false);
    m.smooth_normals(base);
    // close the seam
    let row = sides as usize + 1;
    for j in 0..profile.len() {
        let (a, b) = (base + j * row, base + j * row + sides as usize);
        let n = norm(add(m.v[a].normal, m.v[b].normal));
        m.v[a].normal = n;
        m.v[b].normal = n;
    }
}

/// A family of small orange mushrooms. `aux` below 1 is stalk, from 1 to 2 the cap.
#[must_use]
pub fn mushrooms() -> ScatterPrototype {
    let lod = |sides, rings, px| Mushrooms::default().lod(19, sides, rings, px);
    proto(vec![lod(28, 9, 110.0), lod(12, 4, 30.0), lod(6, 2, 5.0)], 8, true)
}

/// What a family of mushrooms looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mushrooms {
    pub count: u32,
    /// Metres to the rim of the cap.
    pub height: f32,
    /// Radius of a cap in metres.
    pub cap: f32,
    /// Height of the dome for its radius: 0.2 is a plate, 1.5 a bell.
    pub dome: f32,
    /// Radius of a stalk in metres.
    pub stalk: f32,
}

impl Default for Mushrooms {
    fn default() -> Self {
        Self { count: 6, height: 0.034, cap: 0.0125, dome: 0.75, stalk: 0.0017 }
    }
}

impl Mushrooms {
    /// Grows them. A seed is the same family whatever it looks like.
    #[must_use]
    pub fn lod(&self, seed: u64, sides: u32, rings: u32, min_px: f32) -> ScatterLod {
        let mut r = Rng::new(seed);
        let mut m = Mesh::default();
        // larger caps need more room between them
        let room = 0.012 * (self.cap / 0.0125).max(self.height / 0.034 * 0.6);
        for k in 0..self.count {
            let a = k as f32 * 2.4;
            let rad = room * (k as f32).sqrt();
            let s = r.range(0.55, 1.15) * if k == 0 { 1.25 } else { 1.0 };
            let (h, cap, stalk) = (self.height * s, self.cap * s, self.stalk / 0.0017 * s);
            let mut prof = vec![(0.0022 * stalk, -0.004, 0.1), (0.0017 * stalk, h * 0.5, 0.6), (0.0016 * stalk, h * 0.93, 0.9)];
            // gills, rim, then the dome up to the tip
            prof.push((cap * 0.9, h * 0.90, 1.0));
            for q in 0..=rings {
                let t = q as f32 / rings as f32;
                prof.push((cap * (t * PI * 0.5).cos().max(0.002), h * 0.90 + cap * self.dome * (t * PI * 0.5).sin() + 0.0005, 1.05 + 0.9 * t));
            }
            let bend = 0.4 * rad / 0.03 * (0.012 / room);
            lathe(&mut m, [a.cos() * rad, 0.0, a.sin() * rad], [a.cos() * bend, a.sin() * bend], sides, &prof);
        }
        m.lod(min_px)
    }
}

/// Twig: a bent tube, 14 cm.
#[must_use]
pub fn twig() -> ScatterPrototype {
    proto(vec![twig_lod(9, 24, 90.0), twig_lod(6, 8, 30.0), twig_lod(3, 2, 6.0)], 9, false)
}

/// One level of the twig, 14 cm along z.
#[must_use]
pub fn twig_lod(sides: u32, segs: u32, min_px: f32) -> ScatterLod {
    let mut m = Mesh::default();
    for j in 0..=segs {
        let t = j as f32 / segs as f32;
        let c = [0.006 * (t * 5.0).sin(), 0.003 + 0.006 * (PI * t).sin(), (t - 0.5) * 0.14];
        let r = 0.0026 * (1.0 - 0.45 * t) * (1.0 + 0.25 * (t * 40.0).sin().max(0.0).powi(6));
        for i in 0..=sides {
            let a = TAU * i as f32 / sides as f32;
            m.vert(add(c, [r * a.cos(), r * a.sin(), 0.0]), [a.cos(), a.sin(), 0.0], [i as f32 / sides as f32, t], (a.sin() * 0.5 + 0.5).max(0.3));
        }
    }
    m.sheet(0, sides, segs, false);
    m.lod(min_px)
}

/// A leafy twig cluster for the canopy and for bushes, 60 cm across.
#[must_use]
pub fn foliage() -> ScatterPrototype {
    let lod = |n: u32, size: f32, min_px: f32| {
        let mut r = Rng::new(41);
        let mut m = Mesh::default();
        for _ in 0..n {
            let (u, a) = (r.range(-1.0, 1.0), r.range(0.0, TAU));
            let s = (1.0f32 - u * u).sqrt() * r.f().powf(0.33) * 0.32;
            let c = [s * a.cos(), u * 0.16, s * a.sin()];
            let b = r.range(0.0, TAU);
            let out = norm([b.cos(), r.range(-0.6, 0.3), b.sin()]);
            let side = norm(cross(out, [0.0, 1.0, 0.0]));
            let n = norm(add(cross(side, out), [0.0, 0.2, 0.0]));
            let k = size * r.range(0.8, 1.2);
            let i0 = m.vert(c, n, [0.5, 0.0], 0.8);
            for (l, w) in [(0.45, 0.32), (1.0, 0.0), (0.45, -0.32)] {
                m.vert(add(c, add(mul(out, l * k), mul(side, w * k))), n, [0.5 + w, l], 1.0);
            }
            m.i.extend_from_slice(&[i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 3]);
        }
        m.lod(min_px)
    };
    proto(vec![lod(170, 0.065, 90.0), lod(60, 0.11, 6.0)], 11, true)
}

/// Object-to-world rows: `up` becomes the local y axis, turned by `yaw` around it.
#[must_use]
pub fn place(up: V3, yaw: f32, scale: f32, p: V3) -> [[f32; 4]; 3] {
    let h = if up[1].abs() > 0.99 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let a = norm(cross(h, up));
    let b = cross(up, a);
    let (c, s) = (yaw.cos(), yaw.sin());
    let x = add(mul(a, c), mul(b, s));
    let z = cross(x, up);
    let row = |k: usize| [x[k] * scale, up[k] * scale, z[k] * scale, p[k]];
    [row(0), row(1), row(2)]
}

