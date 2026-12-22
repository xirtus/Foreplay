// SPDX-License-Identifier: MPL-2.0
//! The few meshes every part is drawn with, each filling the cube from -1 to 1 (Z up).

use crate::parts::Shape;
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
use std::f32::consts::TAU;

/// Below this many pixels a part is not drawn.
const TINY: f32 = 0.7;

#[derive(Default)]
struct Mesh(ScatterLod);

impl Mesh {
    fn point(&mut self, pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> u32 {
        self.0.vertices.push(ScatterVertex { pos, normal, uv, aux: 1.0 });
        self.0.vertices.len() as u32 - 1
    }

    /// Counter-clockwise corners seen from the normal's side.
    fn quad(&mut self, p: [[f32; 3]; 4], normal: [f32; 3]) {
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let i: Vec<u32> = p.into_iter().zip(uv).map(|(p, uv)| self.point(p, normal, uv)).collect();
        self.0.indices.extend([i[0], i[1], i[2], i[0], i[2], i[3]]);
    }

    /// A flat face with its own normal; `whole` 1 is a finished face, 0 a broken one.
    fn facet(&mut self, p: &[[f32; 3]], whole: f32) {
        let v = |a: usize| bevy_math::Vec3::from(p[a]);
        let mut n = (v(1) - v(0)).cross(v(2) - v(0));
        if p.len() > 3 {
            n += (v(2) - v(0)).cross(v(3) - v(0));
        }
        let n = n.normalize_or(bevy_math::Vec3::Z).into();
        let first = self.0.vertices.len() as u32;
        self.0.vertices.extend(p.iter().map(|&pos| ScatterVertex { pos, normal: n, uv: [0.5; 2], aux: whole }));
        for k in 1..p.len() as u32 - 1 {
            self.0.indices.extend([first, first + k, first + k + 1]);
        }
    }

    fn block(&mut self, lo: [f32; 3], hi: [f32; 3]) {
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for side in [lo, hi] {
                let up = side == hi;
                let at = |a: f32, b: f32| {
                    let mut p = [0.0; 3];
                    p[axis] = side[axis];
                    p[u] = a;
                    p[v] = b;
                    p
                };
                let mut n = [0.0; 3];
                n[axis] = if up { 1.0 } else { -1.0 };
                let mut q = [at(lo[u], lo[v]), at(hi[u], lo[v]), at(hi[u], hi[v]), at(lo[u], hi[v])];
                if !up {
                    q.reverse();
                }
                self.quad(q, n);
            }
        }
    }

    /// A closed skin of `across` by `up` cells wrapped around Z.
    fn wrap(&mut self, across: u32, up: u32, f: impl Fn(f32, f32) -> ([f32; 3], [f32; 3])) {
        let first = self.0.vertices.len() as u32;
        for j in 0..=up {
            for i in 0..=across {
                let (u, v) = (i as f32 / across as f32, j as f32 / up as f32);
                let (p, n) = f(u, v);
                self.point(p, n, [u, v]);
            }
        }
        for j in 0..up {
            for i in 0..across {
                let a = first + j * (across + 1) + i;
                let b = a + across + 1;
                self.0.indices.extend([a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }

    fn lod(mut self, min_px: f32) -> ScatterLod {
        self.0.min_px = min_px;
        self.0
    }
}

fn boxes(blocks: &[([f32; 3], [f32; 3])]) -> Vec<ScatterLod> {
    let mut m = Mesh::default();
    for b in blocks {
        m.block(b.0, b.1);
    }
    vec![m.lod(TINY)]
}

/// Rounds a direction to a ball with flat sides: power 2 is a ball, higher is boxier.
fn soft(u: f32, v: f32, power: f32) -> ([f32; 3], [f32; 3]) {
    let (st, ct) = (std::f32::consts::PI * v).sin_cos();
    let (sa, ca) = (TAU * u).sin_cos();
    let d = [st * ca, st * sa, -ct];
    let len = d.iter().map(|x| x.abs().powf(power)).sum::<f32>().powf(1.0 / power);
    let p = d.map(|x| x / len);
    let n = p.map(|x| x.signum() * x.abs().powf(power - 1.0));
    let l = n.iter().map(|x| x * x).sum::<f32>().sqrt();
    (p, n.map(|x| x / l))
}

fn cylinder(sides: u32) -> Mesh {
    let mut m = Mesh::default();
    m.wrap(sides, 1, |u, v| {
        let (s, c) = (TAU * u).sin_cos();
        ([c, s, 2.0 * v - 1.0], [c, s, 0.0])
    });
    for z in [-1.0, 1.0] {
        let mid = m.point([0.0, 0.0, z], [0.0, 0.0, z], [0.5, 0.5]);
        for i in 0..=sides {
            let (s, c) = (TAU * i as f32 / sides as f32).sin_cos();
            m.point([c, s, z], [0.0, 0.0, z], [0.5 + 0.5 * c, 0.5 + 0.5 * s]);
        }
        for i in 0..sides {
            let (a, b) = (mid + 1 + i, mid + 2 + i);
            m.0.indices.extend(if z > 0.0 { [mid, a, b] } else { [mid, b, a] });
        }
    }
    m
}

/// Arching stems with leaves on both sides.
fn foliage(stems: u32, leaves: u32) -> Mesh {
    let mut m = Mesh::default();
    let rnd = |i: u32, k: u32| crate::model::mix(u64::from(i) * 131 + u64::from(k)) as f32 / u64::MAX as f32;
    for s in 0..stems {
        let turn = TAU * (s as f32 * 0.618_034 + 0.1 * rnd(s, 1));
        let lean = 0.35 + 0.65 * rnd(s, 2);
        let tall = 0.75 + 0.25 * rnd(s, 3) - 0.35 * lean;
        for l in 0..leaves {
            let t = 0.25 + 0.75 * (l as f32 + 0.5) / leaves as f32;
            let out = 0.9 * lean * t * t;
            let root = [turn.cos() * out, turn.sin() * out, -1.0 + 2.0 * tall * t];
            let a = turn + if l % 2 == 0 { 1.1 } else { -1.1 } + 0.6 * (rnd(s * 64 + l, 4) - 0.5);
            let (len, wide) = (0.34 * (1.2 - 0.5 * t), 0.085);
            let droop = 0.15 - 0.45 * rnd(s * 64 + l, 5);
            let (sa, ca) = a.sin_cos();
            let along = |d: f32, w: f32, z: f32| {
                [
                    (root[0] + ca * d - sa * w).clamp(-1.0, 1.0),
                    (root[1] + sa * d + ca * w).clamp(-1.0, 1.0),
                    (root[2] + z).clamp(-1.0, 1.0),
                ]
            };
            let n = [-ca * droop, -sa * droop, 0.95];
            let i = [
                m.point(along(0.0, 0.0, 0.0), n, [0.5, 0.0]),
                m.point(along(len * 0.45, wide, droop * 0.12), n, [0.0, 0.5]),
                m.point(along(len, 0.0, droop * 0.45), n, [0.5, 1.0]),
                m.point(along(len * 0.45, -wide, droop * 0.12), n, [1.0, 0.5]),
            ];
            m.0.indices.extend([i[0], i[2], i[1], i[0], i[3], i[2]]);
        }
    }
    m
}

/// A stick snapped at its +X end, or at both: slivers of different length.
fn splinters(both: bool, seed: u32) -> Mesh {
    let mut m = Mesh::default();
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    let (ny, nz) = (5u32, 3u32);
    let cut = |k: u32, n: u32| -1.0 + 2.0 * k as f32 / n as f32;
    for y in 0..ny {
        for z in 0..nz {
            let i = y * nz + z;
            let (y0, y1, z0, z1) = (cut(y, ny), cut(y + 1, ny), cut(z, nz), cut(z + 1, nz));
            // long in the middle of a broken fibre bundle, short beside it
            let reach = 0.02 + 0.30 * rnd(i * 7 + 1).powi(2);
            let near = if both { 0.02 + 0.30 * rnd(i * 7 + 2).powi(2) } else { 0.0 };
            let corner = |k: u32, base: f32| base * (0.55 + 0.9 * rnd(i * 31 + k));
            let ys = [y0, y1, y1, y0];
            let zs = [z0, z0, z1, z1];
            let hi: Vec<[f32; 3]> = (0..4).map(|k| [1.0 - corner(k, reach), ys[k as usize], zs[k as usize]]).collect();
            let lo: Vec<[f32; 3]> = (0..4).map(|k| [-1.0 + if both { corner(k + 4, near) } else { 0.0 }, ys[k as usize], zs[k as usize]]).collect();
            m.facet(&[hi[0], hi[1], hi[2], hi[3]], 0.0);
            m.facet(&[lo[3], lo[2], lo[1], lo[0]], if both { 0.0 } else { 1.0 });
            let edge = [z == 0, y + 1 == ny, z + 1 == nz, y == 0];
            for k in 0..4 {
                let n = (k + 1) % 4;
                m.facet(&[lo[k], lo[n], hi[n], hi[k]], if edge[k] { 1.0 } else { 0.0 });
            }
        }
    }
    m
}

/// A sheet torn along some of its sides: bit 0 is +X, 1 is +Y, 2 is -X, 3 is -Y.
fn torn_sheet(sides: u32, seed: u32) -> Mesh {
    const STEPS: u32 = 11;
    let mut m = Mesh::default();
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    let mut ring: Vec<([f32; 2], f32)> = Vec::new();
    for side in 0..4u32 {
        let torn = sides >> side & 1 == 1;
        let before = sides >> ((side + 3) % 4) & 1 == 1;
        for i in 0..STEPS {
            if !torn && i > 0 {
                continue;
            }
            let t = -1.0 + 2.0 * i as f32 / STEPS as f32;
            // big bites with small teeth
            let slow = rnd(side * 100 + i / 3) * 0.5 + rnd(side * 100 + i / 3 + 1) * 0.5;
            let mut inset = if torn { 0.02 + 0.16 * slow + 0.13 * rnd(side * 100 + 50 + i) } else { 0.0 };
            if i == 0 && torn && !before {
                inset *= 0.6;
            }
            let along = if i == 0 && before { t + 0.10 * rnd(side + 900) + 0.03 } else { t };
            let along = if torn && i > 0 { along + 0.10 * (rnd(side * 100 + 70 + i) - 0.5) } else { along };
            let out = 1.0 - inset;
            let p = match side {
                0 => [out, along],
                1 => [-along, out],
                2 => [-out, -along],
                _ => [along, -out],
            };
            ring.push((p, if torn { 0.0 } else { 1.0 }));
        }
    }
    let n = ring.len();
    for z in [-1.0f32, 1.0] {
        let mid = m.point([0.0, 0.0, z], [0.0, 0.0, z], [0.5; 2]);
        for (p, _) in &ring {
            m.point([p[0], p[1], z], [0.0, 0.0, z], [0.5; 2]);
        }
        for i in 0..n as u32 {
            let (a, b) = (mid + 1 + i, mid + 1 + (i + 1) % n as u32);
            m.0.indices.extend(if z > 0.0 { [mid, a, b] } else { [mid, b, a] });
        }
    }
    for i in 0..n {
        let ((p, whole), (q, _)) = (ring[i], ring[(i + 1) % n]);
        m.facet(&[[p[0], p[1], -1.0], [q[0], q[1], -1.0], [q[0], q[1], 1.0], [p[0], p[1], 1.0]], whole);
    }
    m
}

/// A lump of concrete or brickwork with its edges knocked off.
fn chunk(seed: u32) -> Mesh {
    const N: i32 = 6;
    let mut m = Mesh::default();
    let at = |p: [i32; 3]| {
        let h = |k: u64| {
            let w = crate::model::Id::of(&[u64::from(seed), k, p[0] as u64, p[1] as u64, p[2] as u64]).0;
            w as f32 / u64::MAX as f32
        };
        let q = p.map(|x| x as f32 / N as f32 * 2.0 - 1.0);
        // how near an edge: two coordinates close to the outside
        let mut a = q.map(f32::abs);
        a.sort_by(f32::total_cmp);
        let edge = ((a[1] - 0.45) / 0.55).max(0.0);
        let pull = edge * (0.05 + 0.24 * h(1)) + edge * a[0] * 0.10;
        let v = [0, 1, 2].map(|k| q[k] * (1.0 - pull) + 0.05 * edge * (h(2 + k as u64) - 0.5));
        (v.map(|x| x.clamp(-1.0, 1.0)), edge)
    };
    for axis in 0..3 {
        for side in [0, N] {
            for i in 0..N {
                for j in 0..N {
                    let c = |a: i32, b: i32| {
                        let mut p = [0; 3];
                        p[axis] = side;
                        p[(axis + 1) % 3] = a;
                        p[(axis + 2) % 3] = b;
                        at(p)
                    };
                    let mut q = [c(i, j), c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)];
                    if side == 0 {
                        q.reverse();
                    }
                    let worn = q.iter().map(|x| x.1).fold(0.0, f32::max);
                    let whole = if worn > 0.05 { 0.0 } else { 1.0 };
                    m.facet(&[q[0].0, q[1].0, q[2].0], whole);
                    m.facet(&[q[0].0, q[2].0, q[3].0], whole);
                }
            }
        }
    }
    m
}

/// Prototype numbers of the broken shapes.
pub const STICK: u32 = 6;
pub const SHEET: u32 = STICK + 4;
pub const CHUNK: u32 = SHEET + 10;
/// Torn sides of the sheet shapes; every other pattern is one of these turned round.
pub const TORN: [u32; 5] = [0b0001, 0b0011, 0b0101, 0b0111, 0b1111];

fn broken() -> Vec<ScatterPrototype> {
    let mut all: Vec<Mesh> = Vec::new();
    for both in [false, true] {
        all.extend([splinters(both, 11), splinters(both, 12)]);
    }
    for sides in TORN {
        all.extend([torn_sheet(sides, 21), torn_sheet(sides, 22)]);
    }
    all.extend([chunk(31), chunk(32), chunk(33)]);
    let plain = |m: Mesh| {
        let mut far = Mesh::default();
        far.block([-0.93; 3], [0.93; 3]);
        ScatterPrototype { lods: vec![m.lod(16.0), far.lod(TINY)], material: 6, two_sided: false }
    };
    all.into_iter().map(plain).collect()
}

/// In the order of [`Shape`], then the broken shapes.
pub fn prototypes() -> Vec<ScatterPrototype> {
    const ALL: [Shape; 6] =
        [Shape::Box, Shape::Cushion, Shape::Cylinder, Shape::Ball, Shape::Foliage, Shape::IBeam];
    ALL.into_iter()
        .map(|shape| {
            let round = |power| {
                [(32, 16, 60.0), (16, 8, 14.0), (8, 4, TINY)]
                    .map(|(a, b, px)| {
                        let mut m = Mesh::default();
                        m.wrap(a, b, |u, v| soft(u, v, power));
                        m.lod(px)
                    })
                    .to_vec()
            };
            let lods = match shape {
                Shape::Box => boxes(&[([-1.0; 3], [1.0; 3])]),
                Shape::Cushion => round(7.0),
                Shape::Ball => round(2.0),
                Shape::Cylinder => vec![cylinder(28).lod(50.0), cylinder(10).lod(TINY)],
                Shape::Foliage => vec![foliage(14, 9).lod(40.0), foliage(7, 5).lod(TINY)],
                Shape::IBeam => boxes(&[
                    ([-1.0, -1.0, 0.90], [1.0; 3]),
                    ([-1.0; 3], [1.0, 1.0, -0.90]),
                    ([-1.0, -0.06, -0.90], [1.0, 0.06, 0.90]),
                ]),
            };
            ScatterPrototype { lods, material: shape as u32, two_sided: shape == Shape::Foliage }
        })
        .chain(broken())
        .collect()
}
