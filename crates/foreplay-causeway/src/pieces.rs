// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What lies and grows on a road, as real meshes for Tessera scatter: stones that broke out of
//! it, grass on the verge and in the cracks, fallen leaves and twigs, a tyre.
use crate::land::{Land, Tread};
use crate::road::{Class, LENGTH, REACH, Road};
use foreplay_lattice::util::{Rng, V3, clamp, fbm2, lerp, smooth, v3};
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use foreplay_soil::shapes::{self, Kind, LeafKind};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::f32::consts::{PI, TAU};

/// Material numbers beside foreplay-soil's own (0..7).
pub const CHIP: u32 = 20;
pub const GRASS: u32 = 21;
pub const RUBBER: u32 = 22;
/// Rock and earth of a cut ([`crate::bank`]).
pub const BANK: u32 = 23;

/// The meshes, and which are which.
#[derive(Debug)]
pub struct Things {
    pub all: Vec<ScatterPrototype>,
    pub chips: std::ops::Range<u32>,
    pub grass: std::ops::Range<u32>,
    pub leaves: std::ops::Range<u32>,
    pub twigs: std::ops::Range<u32>,
    /// Fallen blocks of bedded rock, in metres, foot at 0.
    pub blocks: std::ops::Range<u32>,
    /// Size of each block (m).
    pub block_size: Vec<V3>,
    pub tyre: u32,
    /// The bare rock of a piece of land, see [`Things::lay_open`].
    pub banks: std::ops::Range<u32>,
}

#[derive(Default)]
struct Mesh {
    v: Vec<ScatterVertex>,
    i: Vec<u32>,
}
impl Mesh {
    fn put(&mut self, p: V3, n: V3, uv: [f32; 2], aux: f32) -> u32 {
        self.v.push(ScatterVertex { pos: [p.x, p.y, p.z], normal: [n.x, n.y, n.z], uv, aux });
        self.v.len() as u32 - 1
    }
    /// A flat face, wound the way `n` points.
    fn face(&mut self, c: &[V3], n: V3, aux: f32) {
        let turned = (c[1] - c[0]).cross(c[2] - c[0]).dot(n) < 0.0;
        let k: Vec<u32> = c.iter().map(|&p| self.put(p, n, [0.0; 2], aux)).collect();
        for i in 1..c.len() - 1 {
            let (a, b) = if turned { (i + 1, i) } else { (i, i + 1) };
            self.i.extend([k[0], k[a], k[b]]);
        }
    }
    fn lod(self, min_px: f32) -> ScatterLod {
        ScatterLod { vertices: self.v, indices: self.i, min_px }
    }
}

/// Crushed stone: a ball split along planes, so it has flat broken faces and sharp corners.
/// Unit radius.
fn chip(seed: u32) -> ScatterPrototype {
    let mut r = Rng(seed.wrapping_mul(2_654_435_761) | 1);
    let squash = v3(1.0, 0.55 + 0.3 * r.f(), 0.68 + 0.25 * r.f());
    let cuts: Vec<(V3, f32)> = (0..11).map(|_| (r.dir(), 0.50 + 0.32 * r.f())).collect();
    let off = r.f() * 40.0;
    let at = |d: V3, fine: bool| -> V3 {
        let mut inv = 0.0f32;
        for (n, h) in &cuts {
            inv = inv.max(d.dot(*n) / h);
        }
        let mut k = 1.0 / inv.max(1.0);
        if fine {
            k *= 1.0 + 0.035 * fbm2(d.x * 4.0 + off + d.z * 3.0, d.y * 5.0 - off, 3);
        }
        let p = d * k;
        v3(p.x * squash.x, p.y * squash.y, p.z * squash.z)
    };
    let lods = [(22usize, 90.0f32), (9, 22.0), (4, 5.0), (2, 1.3)]
        .map(|(n, px)| {
            let mut m = Mesh::default();
            // the six sides of a cube, blown up to a ball
            for (u, v) in [(v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0)), (v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0)), (v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 0.0))] {
                for s in [1.0, -1.0] {
                    let w = u.cross(v) * s;
                    let dir = |a: usize, b: usize| {
                        let t = |k: usize| ((k as f32 / n as f32 * 2.0 - 1.0) * PI / 4.0).tan();
                        (w + u * t(a) + v * t(b)).norm()
                    };
                    let base = m.v.len() as u32;
                    for b in 0..=n {
                        for a in 0..=n {
                            let d = dir(a, b);
                            let e = 0.6 / n as f32;
                            let x = d.cross(v3(0.31, 0.87, 0.39)).norm();
                            let y = d.cross(x);
                            let g = |q: V3| at(q.norm(), n > 5);
                            let nn = (g(d + x * e) - g(d - x * e)).cross(g(d + y * e) - g(d - y * e)).norm();
                            m.put(g(d), nn, [0.0; 2], 0.0);
                        }
                    }
                    for b in 0..n as u32 {
                        for a in 0..n as u32 {
                            let k = base + b * (n as u32 + 1) + a;
                            let q = [k, k + 1, k + n as u32 + 2, k + n as u32 + 1];
                            let t = if s > 0.0 { [q[0], q[1], q[2], q[0], q[2], q[3]] } else { [q[0], q[2], q[1], q[0], q[3], q[2]] };
                            m.i.extend(t);
                        }
                    }
                }
            }
            m.lod(px)
        })
        .into();
    ScatterPrototype { lods, material: CHIP, two_sided: false }
}

/// A tuft of grass, about 1 high: blades that rise, arch and hang.
fn tuft(seed: u32, blades: usize, spread: f32) -> ScatterPrototype {
    let lods = [(1usize, 7usize, 1.0f32, 260.0f32), (2, 4, 1.6, 60.0), (5, 2, 3.2, 3.0)]
        .map(|(every, parts, wide, px)| {
            let mut m = Mesh::default();
            let mut r = Rng(seed.wrapping_mul(3_266_489_917) | 1);
            for b in 0..blades {
                let (a, far, tall) = (r.f() * TAU, spread * r.f().sqrt(), 0.45 + 0.55 * r.f());
                let (lean, droop) = (0.15 + 0.55 * r.f(), 0.2 + 1.1 * r.f() * r.f());
                let (turn, dead, half) = (r.s() * 0.9, r.f(), 0.010 + 0.007 * r.f());
                if b % every != 0 {
                    continue;
                }
                let foot = v3(a.cos(), 0.0, a.sin()) * (far * 0.35);
                let out = v3((a + turn).cos(), 0.0, (a + turn).sin());
                let side = v3(-out.z, 0.0, out.x);
                let line = |t: f32| foot + out * (tall * (lean * t + droop * 0.5 * t * t)) + v3(0.0, tall * (t - 0.42 * droop * t * t), 0.0);
                let base = m.v.len() as u32;
                for k in 0..=parts {
                    let t = k as f32 / parts as f32;
                    let along = (line(t + 0.02) - line(t - 0.02)).norm();
                    let n = side.cross(along).norm();
                    let w = half * wide * (1.0 - t.powi(3)) * (0.55 + 0.9 * t * (1.0 - 0.6 * t)).min(1.0);
                    for s in [-1.0, 1.0] {
                        // creased along its middle
                        m.put(line(t) + side * (w * s), (n + side * (0.45 * s)).norm(), [t, s], dead);
                    }
                    if k > 0 {
                        let q = base + 2 * k as u32;
                        m.i.extend([q - 2, q - 1, q + 1, q - 2, q + 1, q]);
                    }
                }
            }
            m.lod(px)
        })
        .into();
    ScatterPrototype { lods, material: GRASS, two_sided: true }
}

/// A car tyre and its rim, 1 in radius, its axle along x. `uv.x`: 0 rubber, 1 metal.
fn tyre() -> ScatterPrototype {
    let half = 0.33;
    // the outline from the bead over the shoulder to the middle of the tread
    let side = |s: f32| -> Vec<(f32, f32)> {
        [(0.10, 0.60), (0.27, 0.62), (0.31, 0.66), (0.355, 0.76), (0.355, 0.86), (0.33, 0.94), (0.29, 0.975), (0.24, 0.99), (0.0, 1.0)]
            .iter()
            .map(|&(x, r)| (x * s * half / 0.33, r))
            .collect()
    };
    let mut out = side(-1.0);
    let mut other = side(1.0);
    other.pop();
    other.reverse();
    out.extend(other);
    let make = |around: usize, across: usize, px: f32| {
        let mut m = Mesh::default();
        // resample the outline
        let mut len = vec![0.0f32];
        for w in out.windows(2) {
            len.push(len[len.len() - 1] + ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt());
        }
        let total = len[len.len() - 1];
        let point = |t: f32| {
            let d = t * total;
            let k = len.partition_point(|&l| l <= d).clamp(1, len.len() - 1);
            let f = clamp((d - len[k - 1]) / (len[k] - len[k - 1]), 0.0, 1.0);
            (lerp(out[k - 1].0, out[k].0, f), lerp(out[k - 1].1, out[k].1, f))
        };
        let at = |i: usize, j: usize| -> V3 {
            let (x, mut r) = point(j as f32 / across as f32);
            let a = i as f32 / around as f32 * TAU;
            // tread: three grooves round, and slanted cuts between blocks
            if r > 0.955 {
                let groove = [-0.13f32, 0.0, 0.13].iter().map(|g| smooth(0.020, 0.012, (x - g).abs())).fold(0.0, f32::max);
                let slant = (a * 36.0 / TAU + x.abs() * 3.4 + if x < 0.0 { 0.5 } else { 0.0 }).fract();
                let cut = smooth(0.13, 0.07, (slant - 0.5).abs()) * smooth(0.045, 0.06, x.abs());
                r -= 0.024 * groove.max(cut);
            }
            v3(x, r * a.sin(), r * a.cos())
        };
        for i in 0..=around {
            for j in 0..=across {
                let p = at(i, j);
                m.put(p, v3(0.0, 0.0, 0.0), [0.0, (p.y * p.y + p.z * p.z).sqrt()], 0.0);
            }
        }
        let w = across as u32 + 1;
        for i in 0..around as u32 {
            for j in 0..across as u32 {
                let k = i * w + j;
                m.i.extend([k, k + 1, k + w + 1, k, k + w + 1, k + w]);
            }
        }
        // smooth normals from the faces, pointing away from the ring's core
        let mut n = vec![V3::default(); m.v.len()];
        let q = |k: u32| {
            let p = m.v[k as usize].pos;
            v3(p[0], p[1], p[2])
        };
        let mut turned = false;
        for t in m.i.chunks_exact(3) {
            let f = (q(t[1]) - q(t[0])).cross(q(t[2]) - q(t[0]));
            for &k in t {
                n[k as usize] = n[k as usize] + f;
            }
        }
        let mid = (across / 2) as u32;
        if n[mid as usize].dot(q(mid)) < 0.0 {
            turned = true;
        }
        for (v, n) in m.v.iter_mut().zip(&n) {
            let n = n.norm() * if turned { -1.0 } else { 1.0 };
            v.normal = [n.x, n.y, n.z];
        }
        if turned {
            for t in m.i.chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        // rim: a dish and five spokes on each side
        for s in [-1.0f32, 1.0] {
            let nn = v3(s, 0.0, 0.0);
            let ring = |r0: f32, x0: f32, r1: f32, x1: f32, m: &mut Mesh| {
                for i in 0..48 {
                    let a = |k: usize| (k as f32 / 48.0) * TAU;
                    let c = |k: usize, r: f32, x: f32| v3(x * s, r * a(k).sin(), r * a(k).cos());
                    let quad = [c(i, r0, x0), c(i + 1, r0, x0), c(i + 1, r1, x1), c(i, r1, x1)];
                    let f = (quad[1] - quad[0]).cross(quad[3] - quad[0]).norm();
                    let f = if f.dot(nn) < 0.0 { f * -1.0 } else { f };
                    let from = m.v.len();
                    m.face(&quad, f, 0.0);
                    for v in &mut m.v[from..] {
                        v.uv = [1.0, 0.0];
                    }
                }
            };
            ring(0.63, 0.27, 0.57, 0.25, &mut m);
            ring(0.57, 0.25, 0.54, 0.10, &mut m);
            ring(0.17, 0.19, 0.0, 0.21, &mut m);
            for k in 0..5 {
                let a = k as f32 / 5.0 * TAU;
                let (dy, dz) = (v3(0.0, a.sin(), a.cos()), v3(0.0, a.cos(), -a.sin()));
                let c = |r: f32, w: f32, x: f32| dy * r + dz * w + v3(x * s, 0.0, 0.0);
                let from = m.v.len();
                m.face(&[c(0.12, -0.075, 0.20), c(0.12, 0.075, 0.20), c(0.57, 0.050, 0.235), c(0.57, -0.050, 0.235)], nn, 0.0);
                for w in [-1.0f32, 1.0] {
                    m.face(&[c(0.12, 0.075 * w, 0.20), c(0.57, 0.050 * w, 0.235), c(0.57, 0.050 * w, 0.12), c(0.12, 0.075 * w, 0.12)], dz * w, 0.0);
                }
                for v in &mut m.v[from..] {
                    v.uv = [1.0, 0.0];
                }
            }
        }
        m.lod(px)
    };
    ScatterPrototype { lods: vec![make(1080, 120, 500.0), make(240, 40, 2.0)], material: RUBBER, two_sided: true }
}

fn from_soil(p: &shapes::Prototype) -> ScatterPrototype {
    let px = [150.0, 45.0, 8.0, 2.0];
    let last = p.lods.len() - 1;
    ScatterPrototype {
        lods: p
            .lods
            .iter()
            .enumerate()
            .map(|(i, m)| ScatterLod {
                vertices: m.v.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.aux }).collect(),
                indices: m.i.clone(),
                min_px: if i == last { px[3] } else { px[i] },
            })
            .collect(),
        material: p.kind as u32,
        two_sided: p.two_sided,
    }
}

/// Rubble under a bank of sandstone: slabs to squat blocks (m).
const RUBBLE: [[f32; 3]; 5] = [[0.42, 0.14, 0.34], [0.34, 0.20, 0.30], [0.30, 0.10, 0.24], [0.36, 0.26, 0.28], [0.26, 0.17, 0.25]];

/// One RockForge block, cooked as a volume, and the size it came out at.
fn block(seed: u32, size: [f32; 3]) -> (ScatterPrototype, V3) {
    let mut spec = StoneSpec::new(Lithology::Sandstone, size.into(), u64::from(seed));
    // it fell not long ago: sharp, a few old corners
    spec.wear = 0.10 + 0.12 * (seed % 3) as f32;
    spec.buried = 0.0;
    spec.chips = 12;
    spec.cracks = 1 + seed % 2;
    spec.steps = 1 + seed % 3;
    spec.relief = 1.15;
    spec.bed = 0.05;
    spec.cells = 80;
    let r = quarry(&spec).expect("the sizes above are in range");
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &r.lods[0].vertices {
        for a in 0..3 {
            lo[a] = lo[a].min(v.pos[a]);
            hi[a] = hi[a].max(v.pos[a]);
        }
    }
    let px = [260.0, 80.0, 24.0, 6.0, 3.0];
    let last = r.lods.len().min(px.len()) - 1;
    let lods = r
        .lods
        .iter()
        .take(px.len())
        .enumerate()
        .map(|(i, l)| ScatterLod {
            vertices: l
                .vertices
                .iter()
                .map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: [Lithology::Sandstone as u32 as f32 + v.uv[0].min(0.99), v.uv[1]], aux: v.aux })
                .collect(),
            indices: l.indices.clone(),
            min_px: if i == last { 1.5 } else { px[i] },
        })
        .collect();
    (ScatterPrototype { lods, material: Kind::Stone as u32, two_sided: false }, v3(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
}

/// What fell off a bank and lies at its foot.
fn scatter_rubble(land: &Land, things: &Things, eye: [f32; 2], look: [f32; 2], clear: f32, seed: u32) -> Vec<ScatterInstance> {
    let mut g = Rng(seed.wrapping_mul(3_266_489_917) | 1);
    let ahead = look[1].atan2(look[0]);
    let kinds = things.blocks.end - things.blocks.start;
    let mut out = Vec::new();
    for _ in 0..60_000 {
        let (a, far) = (ahead + 1.15 * g.s(), 0.6 + 30.0 * g.f().powf(1.4));
        let (x, z) = (eye[0] + a.cos() * far, eye[1] + a.sin() * far);
        let (keep, big, which) = (g.f(), g.f(), g.u() % kinds);
        let p = land.plot(x, z);
        let s = land.slope(x, z);
        let l = s[0].hypot(s[1]);
        if l < 0.05 || p.bare > 0.15 || p.u.abs() < clear + 0.1 {
            continue;
        }
        if land.bare(x + s[0] / l * 0.6, z + s[1] / l * 0.6) < 0.5 || keep > 0.10 {
            continue;
        }
        let r = 0.03 + 0.19 * big.powi(4);
        let size = things.block_size[which as usize];
        let k = r * 2.0 / size.x;
        let mut i = place(things.blocks.start + which, g.u() & 0xffff, v3(x, land.height(x, z) - size.y * k * lerp(0.1, 0.4, g.f()), z), g.f() * TAU, g.f() * TAU, 0.6 * g.f(), v3(k, k, k));
        i.a = 0.02;
        out.push(i);
    }
    out
}

impl Things {
    #[must_use]
    pub fn grow(seed: u32) -> Things {
        let mut all = Vec::new();
        let mut put = |v: Vec<ScatterPrototype>| {
            let s = all.len() as u32;
            all.extend(v);
            s..all.len() as u32
        };
        let chips = put((0..14).map(|k| chip(seed * 31 + k)).collect());
        let grass = put((0..8).map(|k| tuft(seed * 57 + k, 26 + 6 * k as usize, 0.25 + 0.1 * k as f32)).collect());
        let kinds = [LeafKind::Birch, LeafKind::Beech, LeafKind::Oak, LeafKind::Maple];
        let leaves = put((0..12).map(|k| from_soil(&shapes::leaf(kinds[k as usize % 4], seed * 91 + k, 0.25 + 0.06 * k as f32))).collect());
        let twigs = put((0..4).map(|k| from_soil(&shapes::twig(seed * 17 + k))).collect());
        // seconds of work each, so side by side
        let cooked: Vec<_> = std::thread::scope(|t| {
            let jobs: Vec<_> = RUBBLE.iter().enumerate().map(|(k, &size)| t.spawn(move || block(seed * 13 + k as u32, size))).collect();
            jobs.into_iter().map(|j| j.join().expect("a block cooks")).collect()
        });
        let (rock, block_size): (Vec<_>, Vec<_>) = cooked.into_iter().unzip();
        let blocks = put(rock);
        let tyre = put(vec![tyre()]).start;
        Things { all, chips, grass, leaves, twigs, blocks, block_size, tyre, banks: 0..0 }
    }

    /// Cook the bare rock of `land` near `eye` ([`crate::bank::banks`]) and keep it with the other
    /// meshes, in place of what was there before. Make the [`crate::render::Renderer`] after this.
    pub fn lay_open(&mut self, land: &Land, eye: [f32; 2], look: [f32; 2]) {
        if !self.banks.is_empty() {
            self.all.truncate(self.banks.start as usize);
        }
        let start = self.all.len() as u32;
        self.all.extend(crate::bank::banks(land, eye, look, 70.0));
        self.banks = start..self.all.len() as u32;
    }
}

/// A piece at `at`, turned by `yaw` and leaning by `tip` toward `lean`, `size` in each axis.
#[must_use]
pub fn place(proto: u32, seed: u32, at: V3, yaw: f32, lean: f32, tip: f32, size: V3) -> ScatterInstance {
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let spin = [v3(cy, 0.0, -sy), v3(0.0, 1.0, 0.0), v3(sy, 0.0, cy)];
    // turn about the level axis across `lean`
    let k = v3(lean.sin(), 0.0, -lean.cos());
    let (c, s) = (tip.cos(), tip.sin());
    let turn = |v: V3| v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c));
    let ax = [turn(spin[0]) * size.x, turn(spin[1]) * size.y, turn(spin[2]) * size.z];
    ScatterInstance {
        m: [
            [ax[0].x, ax[1].x, ax[2].x, at.x],
            [ax[0].y, ax[1].y, ax[2].y, at.y],
            [ax[0].z, ax[1].z, ax[2].z, at.z],
        ],
        proto,
        seed,
        a: 0.0,
        sat: 0.0,
    }
}

/// What to put out along the road.
#[derive(Clone, Copy, Debug)]
pub struct Litter {
    /// From where to where along the road (m).
    pub span: [f32; 2],
    /// Fallen leaves a square metre at the edges.
    pub leaves: f32,
    /// How thick the verge grows, 0..1.
    pub grass: f32,
    /// Height of the verge (m).
    pub tall: f32,
    pub seed: u32,
}

/// Width of a street's pavement (m); a lawn follows.
pub const PAVED: f32 = 2.6;

/// Height of what one stands on, the kerb and pavement of a street included (as in
/// shaders/road_surface.wgsl).
#[must_use]
pub fn ground(road: &Road, x: f32, z: f32) -> f32 {
    let half = road.build.half;
    if road.build.class != Class::Street || x < half + 0.02 {
        return road.height(x, z);
    }
    let kerb = half + 0.30;
    if x > kerb { -0.022 * half + 0.150 + 0.012 * (x - kerb).min(PAVED) } else { -0.022 * half - 0.018 * smooth(half, kerb, x) }
}

/// Everything on the road: stones (they shade like the ground does) and thin things.
#[must_use]
pub fn scatter(road: &Road, things: &Things, l: &Litter) -> (Vec<ScatterInstance>, Vec<ScatterInstance>) {
    let b = &road.build;
    let mut g = Rng(l.seed.wrapping_mul(2_246_822_519) | 1);
    let pick = |r: &std::ops::Range<u32>, f: f32| r.start + ((f * (r.end - r.start) as f32) as u32).min(r.end - r.start - 1);
    let mut solid = Vec::new();
    // the worked-out stretch and its mirrored neighbours
    let first = (l.span[0] / LENGTH).floor() as i32;
    let last = (l.span[1] / LENGTH).floor() as i32;
    for tile in first..=last {
        for (k, s) in road.loose.iter().enumerate() {
            let z = tile as f32 * LENGTH + if tile.rem_euclid(2) == 0 { s.at[1] } else { LENGTH - s.at[1] };
            if z < l.span[0] || z > l.span[1] || s.at[0].abs() > REACH - 0.1 {
                continue;
            }
            let mut r = Rng((k as u32).wrapping_mul(747_796_405) ^ (tile as u32).wrapping_mul(97) | 1);
            r.f();
            let size = v3(s.r * (0.85 + 0.4 * r.f()), s.r, s.r * (0.85 + 0.4 * r.f()));
            // a little of it is in the dust
            let y = road.height(s.at[0], z) + s.r * lerp(0.18, 0.46, r.f());
            let mut i = place(pick(&things.chips, r.f()), r.u(), v3(s.at[0], y, z), r.f() * TAU, r.f() * TAU, 0.35 * r.f(), size);
            let earthy = if b.formed { 0.8 } else if b.class == Class::Dirt { 0.35 } else { 0.0 };
            i.a = clamp(road.at(s.at[0], z).dust + 0.25 * r.s() + earthy, 0.0, 1.0);
            solid.push(i);
        }
    }
    let mut thin = Vec::new();
    let long = l.span[1] - l.span[0];
    // grass: thick on the verge, single tufts where the shoulder begins
    let street = b.class == Class::Street;
    let wide = 46.0;
    let tufts = (2.0 * long * 1500.0 * l.grass) as usize;
    for _ in 0..tufts {
        let side = if g.f() < 0.5 { -1.0 } else { 1.0 };
        // thick by the road, thinner and broader far off, where nobody can tell
        let out = wide * g.f().powf(3.0);
        let z = l.span[0] + long * g.f().powf(1.6);
        let lawn = street && side > 0.0;
        let x = side * (b.half + 0.05 + out) + if lawn { 0.30 + PAVED } else { 0.0 };
        let green = if lawn { 1.0 } else { road.at(x.clamp(-REACH, REACH), z).green };
        let clump = fbm2(x * 1.7 + 9.0, z * 1.7, 3) * 0.5 + 0.5;
        let far = smooth(0.5, 2.2, out);
        let will = green * lerp(0.25 + 0.5 * clump, 1.0, far);
        if g.f() > will * will {
            continue;
        }
        let tall = l.tall * if lawn { 0.22 } else { lerp(0.35, 1.0, far) } * (0.45 + 0.75 * clump) * (0.6 + 0.6 * g.f());
        let y = if lawn { ground(road, x, z) } else { road.height(x.clamp(-REACH, REACH), z) } - 0.01;
        let w = tall.max(0.10) * (0.8 + 0.4 * g.f()) * (1.0 + 0.10 * out + 0.02 * z.max(0.0));
        let mut i = place(pick(&things.grass, g.f()), g.u(), v3(x, y, z), g.f() * TAU, g.f() * TAU, 0.12 * g.f(), v3(w, tall, w));
        i.a = clamp(0.35 + 0.5 * fbm2(x * 0.6, z * 0.6 + 5.0, 3) + 0.2 * g.s(), 0.0, 1.0);
        thin.push(i);
    }
    // the strip between two tracks, and weeds that found a crack
    if b.class == Class::Dirt {
        for _ in 0..(long * 420.0 * l.grass) as usize {
            let (x, z) = (g.s() * 0.62, l.span[0] + g.f() * long);
            let c = road.at(x, z);
            if g.f() > c.green * c.green * 1.4 {
                continue;
            }
            let tall = l.tall * 0.42 * (0.4 + 0.8 * g.f());
            let mut i = place(pick(&things.grass, g.f()), g.u(), v3(x, road.height(x, z) - 0.005, z), g.f() * TAU, g.f() * TAU, 0.3 * g.f(), v3(tall * 1.2, tall, tall * 1.2));
            i.a = clamp(0.45 + 0.4 * g.s(), 0.0, 1.0);
            thin.push(i);
        }
    } else {
        for (k, (c, sealed)) in road.cracks.iter().enumerate() {
            let mut r = Rng((k as u32).wrapping_mul(1_597_334_677) | 1);
            r.f();
            let (x, z) = (c.a[0], c.a[1]);
            let near_edge = smooth(1.1, 0.1, b.half - x.abs());
            if *sealed || c.open[0] < 0.002 || r.f() > 0.10 * near_edge + 0.006 || road.at(x, z).load > 0.4 {
                continue;
            }
            for z in [z, 2.0 * LENGTH - z] {
                if z > l.span[0] && z < l.span[1] {
                    let tall = 0.025 + 0.05 * r.f();
                    let mut i = place(pick(&things.grass, r.f()), r.u(), v3(x, road.height(x, z) - 0.008, z), r.f() * TAU, r.f() * TAU, 0.3 * r.f(), v3(tall * 1.1, tall, tall * 1.1));
                    i.a = 0.3;
                    thin.push(i);
                }
            }
        }
    }
    // leaves gather at the edges and against the kerb
    let n = (l.leaves * long * 2.0 * REACH) as usize;
    for k in 0..n {
        let side = if g.f() < 0.5 { -1.0 } else { 1.0 };
        let x = if g.f() < 0.72 {
            side * (b.half + if street && side > 0.0 { 0.20 - 0.28 * g.f().powi(2) } else { 0.25 + 0.5 * g.s() * g.f() })
        } else {
            g.s() * (REACH - 0.5)
        };
        let z = l.span[0] + g.f() * long;
        let len = 0.035 + 0.045 * g.f();
        let y = 0.003 + ground(road, x, z);
        let range = if k % 11 == 0 { &things.twigs } else { &things.leaves };
        let len = if k % 11 == 0 { len * 1.7 } else { len };
        let mut i = place(pick(range, g.f()), g.u(), v3(x, y, z), g.f() * TAU, g.f() * TAU, 0.25 * g.f(), v3(len, len, len));
        i.a = 0.55 * g.f();
        thin.push(i);
    }
    (solid, thin)
}

/// What grows and lies on the land around `eye` (road's frame), out to where nobody can tell: grass
/// where the land lets it, stones on loose ground, leaves. In the road's frame, like
/// [`scatter`], is what lies on the road itself; use [`Litter::grass`] 0 for that.
///
/// These stand in the world already; [`crate::render::Renderer::draw_placed`] takes them as they are.
/// `l.span[1]` is how far from the road's middle stones over 1 cm are cleared away.
#[must_use]
pub fn scatter_land(land: &Land, things: &Things, eye: [f32; 2], look: [f32; 2], l: &Litter) -> (Vec<ScatterInstance>, Vec<ScatterInstance>) {
    let mut g = Rng(l.seed.wrapping_mul(2_654_435_769) | 1);
    let pick = |r: &std::ops::Range<u32>, f: f32| r.start + ((f * (r.end - r.start) as f32) as u32).min(r.end - r.start - 1);
    let ahead = look[1].atan2(look[0]);
    let (mut solid, mut thin) = (Vec::new(), Vec::new());
    // evenly many at each distance: thick underfoot, thin far off
    for _ in 0..(300_000.0 * l.grass) as usize {
        let (a, out) = (ahead + 1.05 * g.s(), 0.35 + 75.0 * g.f().powf(1.15));
        let (x, z) = (eye[0] + a.cos() * out, eye[1] + a.sin() * out);
        let p = land.plot(x, z);
        let clump = fbm2(x * 1.3 + 9.0, z * 1.3, 3) * 0.5 + 0.5;
        let (keep, tall, dry, turn) = (g.f(), g.f(), g.s(), g.f());
        if keep > p.green * p.green * lerp(0.35, 1.0, clump) || p.bare > 0.3 {
            continue;
        }
        // shorter where it is trodden, stony or steep
        let tall = l.tall * p.green * (0.30 + 0.85 * clump) * (0.5 + 0.7 * tall);
        let w = tall.max(0.10) * (0.9 + 0.055 * out);
        // on a path it is short and pressed over the way the traffic goes
        let trod = p.trod.max(p.packed);
        let (w, tall) = (w * lerp(1.0, 0.7, trod), tall * lerp(1.0, 0.45, trod));
        let lean = if trod > 0.05 { land.heading(x, z) + 0.9 * g.s() + if g.f() < 0.4 { PI } else { 0.0 } } else { g.f() * TAU };
        let tip = lerp(0.15, 1.15, smooth(0.0, 0.4, trod)) * g.f().sqrt();
        let mut i = place(pick(&things.grass, g.f()), g.u(), v3(x, land.height(x, z) - 0.015, z), turn * TAU, lean, tip, v3(w, tall * (1.0 + 0.006 * out), w));
        i.a = clamp(0.46 + 0.9 * fbm2(x * 0.35, z * 0.35 + 5.0, 3) + 0.2 * dry, 0.0, 1.0);
        thin.push(i);
    }
    // stones that came out of the cuts and washed down the ditches
    for _ in 0..90_000 {
        let (a, out) = (ahead + 1.05 * g.s(), 0.35 + 32.0 * g.f().powf(1.3));
        let (x, z) = (eye[0] + a.cos() * out, eye[1] + a.sin() * out);
        let p = land.plot(x, z);
        let (keep, big) = (g.f(), g.f());
        if keep > 0.05 * (1.0 - p.green) + 0.45 * p.loose || p.water > p.h + 0.03 || p.bare > 0.15 {
            continue;
        }
        let r = 0.006 + 0.075 * big.powi(9);
        let swept = p.tread == Tread::Bike && p.trod > 0.3 && p.across.abs() < 0.7 * p.half;
        if (p.u.abs() < l.span[1] || swept) && r > 0.012 {
            continue;
        }
        let [fx, fz] = land.slope(x, z);
        let size = v3(r * (0.8 + 0.5 * g.f()), r * (0.7 + 0.3 * g.f()), r * (0.8 + 0.5 * g.f()));
        let mut i = place(pick(&things.chips, g.f()), g.u(), v3(x, land.height(x, z) + r * lerp(0.05, 0.35, g.f()), z), g.f() * TAU, (-fz).atan2(-fx), fx.hypot(fz).atan(), size);
        i.a = clamp(0.85 + 0.3 * g.s(), 0.0, 1.0);
        solid.push(i);
    }
    solid.extend(scatter_rubble(land, things, eye, look, l.span[1], l.seed));
    solid.extend(things.banks.clone().map(|proto| ScatterInstance {
        m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        proto,
        seed: 1,
        a: 0.0,
        sat: 0.0,
    }));
    for k in 0..(4000.0 * l.leaves) as usize {
        let (a, out) = (ahead + 1.05 * g.s(), 0.35 + 18.0 * g.f());
        let (x, z) = (eye[0] + a.cos() * out, eye[1] + a.sin() * out);
        let len = if k % 11 == 0 { 0.06 } else { 0.035 + 0.045 * g.f() };
        let range = if k % 11 == 0 { &things.twigs } else { &things.leaves };
        if land.plot(x, z).bare > 0.15 {
            continue;
        }
        let [fx, fz] = land.slope(x, z);
        let mut i = place(pick(range, g.f()), g.u(), v3(x, land.height(x, z) + 0.006, z), g.f() * TAU, (-fz).atan2(-fx), fx.hypot(fz).atan(), v3(len, len, len));
        i.a = 0.55 * g.f();
        thin.push(i);
    }
    (solid, thin)
}

/// A stone in the air, tumbling.
#[must_use]
pub fn stone_in_air(things: &Things, at: [f32; 3], r: f32, age: f32, slot: u32) -> ScatterInstance {
    let mut g = Rng(slot.wrapping_mul(747_796_405) | 1);
    g.f();
    let n = things.chips.end - things.chips.start;
    let proto = things.chips.start + g.u() % n;
    let spin = 14.0 + 40.0 * g.f();
    let mut i = place(proto, g.u(), v3(at[0], at[1], at[2]), g.f() * TAU, g.f() * TAU, age * spin, v3(r, r, r * 0.9));
    i.a = 0.4;
    i
}

/// The tyre with its middle at `at`, turned by `angle` about its axle (along x), a little dusty.
#[must_use]
pub fn tyre_at(things: &Things, at: [f32; 3], radius: f32, angle: f32) -> ScatterInstance {
    let (c, s) = (angle.cos() * radius, angle.sin() * radius);
    ScatterInstance {
        m: [[radius, 0.0, 0.0, at[0]], [0.0, c, -s, at[1]], [0.0, s, c, at[2]]],
        proto: things.tyre,
        seed: 1,
        a: 0.45,
        sat: 0.0,
    }
}
