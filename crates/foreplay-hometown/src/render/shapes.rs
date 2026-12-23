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

/// A sheet torn along some of its sides: bit 0 is +X, 1 is +Y, 2 is -X, 3 is -Y. The layers of
/// the sheet part at different places, and sides that did not tear have lost their corners.
fn torn_sheet(sides: u32, seed: u32) -> Mesh {
    const STEPS: u32 = 22;
    const LAYERS: u32 = 3;
    let mut m = Mesh::default();
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    let smooth = |k: u32, x: f32| {
        let (i, f) = (x.floor(), x.fract());
        let f = f * f * (3.0 - 2.0 * f);
        rnd(k + i as u32) * (1.0 - f) + rnd(k + i as u32 + 1) * f
    };
    let ring = |layer: u32| -> Vec<([f32; 2], f32)> {
        let mut out = Vec::new();
        for side in 0..4u32 {
            let torn = sides >> side & 1 == 1;
            let next = sides >> ((side + 1) % 4) & 1 == 1;
            let before = sides >> ((side + 3) % 4) & 1 == 1;
            let k = side * 200;
            // whole sides keep their line but for a bite near each end
            let bite = [0.04 + 0.24 * rnd(k + 190).powi(2), 0.04 + 0.24 * rnd(k + 191).powi(2)];
            for i in 0..STEPS {
                let u = i as f32 / STEPS as f32;
                let along = -1.0 + 2.0 * u;
                let end = (1.0 - along.abs()).min(1.0);
                let inset = if torn {
                    // long bays, short teeth, and hairs that differ from layer to layer
                    let bay = smooth(k, u * 3.0);
                    let tooth = smooth(k + 20, u * 9.0);
                    0.01 + 0.34 * bay * bay + 0.15 * tooth + 0.09 * rnd(k + 60 + i + 40 * layer)
                } else {
                    let b = bite[usize::from(along > 0.0)];
                    let nick = (smooth(k + 100, u * 11.0) - 0.62).max(0.0) * 0.22;
                    (b - end).max(0.0) * (0.5 + 0.8 * rnd(k + 60 + i + 40 * layer)) + nick
                };
                let shift = if torn { 0.06 * (rnd(k + 150 + i) - 0.5) } else { 0.0 };
                let (mut lo, mut hi) = (0.0, 0.0);
                if before {
                    lo = 0.10 * smooth(k + 170, u);
                }
                if next {
                    hi = 0.10 * smooth(k + 171, u);
                }
                let t = (along + shift).clamp(-1.0 + lo, 1.0 - hi);
                let o = 1.0 - inset;
                let p = match side {
                    0 => [o, t],
                    1 => [-t, o],
                    2 => [-o, -t],
                    _ => [t, -o],
                };
                out.push((p, if torn || inset > 0.004 { 0.0 } else { 1.0 }));
            }
        }
        out
    };
    let rings: Vec<_> = (0..=LAYERS).map(ring).collect();
    let n = rings[0].len();
    let z_of = |l: u32| -1.0 + 2.0 * l as f32 / LAYERS as f32;
    for (z, r) in [(-1.0f32, &rings[0]), (1.0, &rings[LAYERS as usize])] {
        let mid = m.point([0.0, 0.0, z], [0.0, 0.0, z], [0.5; 2]);
        for (p, _) in r {
            m.point([p[0], p[1], z], [0.0, 0.0, z], [0.5; 2]);
        }
        for i in 0..n as u32 {
            let (a, b) = (mid + 1 + i, mid + 1 + (i + 1) % n as u32);
            m.0.indices.extend(if z > 0.0 { [mid, a, b] } else { [mid, b, a] });
        }
    }
    for l in 0..LAYERS {
        // steps between the layers, then the side of each
        let (low, high) = (&rings[l as usize], &rings[l as usize + 1]);
        for i in 0..n {
            let j = (i + 1) % n;
            let whole = low[i].1.min(high[i].1);
            let at = |r: &Vec<([f32; 2], f32)>, i: usize, z: f32| [r[i].0[0], r[i].0[1], z];
            m.facet(&[at(low, i, z_of(l)), at(low, j, z_of(l)), at(high, j, z_of(l + 1)), at(high, i, z_of(l + 1))], whole);
        }
    }
    m
}

/// A torn batt of glass wool, X along it, Z through it: bulging, ragged, fibres sticking out.
fn wool(seed: u32) -> Mesh {
    const N: [u32; 2] = [18, 10];
    // half size of the usual batt piece, to give fibres their length in metres
    const HALF: [f32; 3] = [0.60, 0.185, 0.064];
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    let mut m = Mesh::default();
    let point = |i: u32, j: u32, top: bool| -> [f32; 3] {
        let (x, y) = (-1.0 + 2.0 * i as f32 / N[0] as f32, -1.0 + 2.0 * j as f32 / N[1] as f32);
        let k = i * 64 + j * 2 + u32::from(top);
        let end = 1.0 - x.abs().powi(6);
        let side = 1.0 - y.abs().powi(4);
        let pull_x = if i == 0 || i == N[0] { 0.02 + 0.20 * rnd(j + 7000 + i) } else { 0.0 };
        let pull_y = if j == 0 || j == N[1] { 0.02 + 0.14 * rnd(i + 8000 + j) } else { 0.0 };
        let z = (0.22 + 0.62 * side * (0.35 + 0.65 * end)) * (0.72 + 0.4 * rnd(k)) + 0.05;
        [x * (1.0 - pull_x), y * (1.0 - pull_y), if top { z } else { -z }]
    };
    for top in [false, true] {
        for i in 0..N[0] {
            for j in 0..N[1] {
                let mut q = [point(i, j, top), point(i + 1, j, top), point(i + 1, j + 1, top), point(i, j + 1, top)];
                if !top {
                    q.reverse();
                }
                m.facet(&[q[0], q[1], q[2]], 0.0);
                m.facet(&[q[0], q[2], q[3]], 0.0);
            }
        }
    }
    let rim: Vec<(u32, u32)> = (0..N[0]).map(|i| (i, 0)).chain((0..N[1]).map(|j| (N[0], j))).chain((0..N[0]).map(|i| (N[0] - i, N[1]))).chain((0..N[1]).map(|j| (0, N[1] - j))).collect();
    for (k, &(i, j)) in rim.iter().enumerate() {
        let (p, q) = rim[(k + 1) % rim.len()];
        m.facet(&[point(i, j, false), point(p, q, false), point(p, q, true), point(i, j, true)], 0.0);
    }
    // tufts: fibres in bunches, most along the torn rim
    for t in 0..90u32 {
        let r = |k: u32| rnd(t * 40 + k + 20_000);
        let (i, j) = if t % 3 == 0 { ((r(0) * 17.9) as u32, (r(1) * 9.9) as u32) } else { rim[(r(0) * rim.len() as f32) as usize % rim.len()] };
        let root = point(i, j, r(2) > 0.5);
        let out = [root[0].powi(5) + 0.5 * (r(3) - 0.5), root[1].powi(3) + 0.5 * (r(4) - 0.5), root[2] + 0.4 * (r(5) - 0.5)];
        for f in 0..5u32 {
            let r = |k: u32| rnd(t * 400 + f * 16 + k + 60_000);
            let len = 0.018 + 0.05 * r(0) * r(1);
            let d: Vec<f32> = (0..3).map(|k| (out[k] + 0.9 * (r(2 + k as u32) - 0.5)) * len / HALF[k]).collect();
            let w: Vec<f32> = (0..3).map(|k| (r(5 + k as u32) - 0.5) * 0.004 / HALF[k]).collect();
            let c = |s: f32, w_: f32| [0, 1, 2].map(|k| (root[k] + d[k] * s + w[k] * w_ - if k == 2 { 0.10 * s * s } else { 0.0 }).clamp(-1.25, 1.25));
            m.facet(&[c(-0.1, -1.0), c(-0.1, 1.0), c(0.55, 0.7)], 0.0);
            m.facet(&[c(0.45, -0.7), c(0.45, 0.7), c(1.0, 0.0)], 0.0);
        }
    }
    m
}

/// What fire leaves of a stick along X: thinned, waisted, its ends burnt to points.
fn charred(seed: u32) -> Mesh {
    const N: [u32; 2] = [18, 12];
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    let lump = |k: u32, x: f32| {
        let f = x.fract();
        rnd(k + x as u32) * (1.0 - f) + rnd(k + x as u32 + 1) * f
    };
    let mut m = Mesh::default();
    let ends = [0.05 + 0.30 * rnd(1), 0.05 + 0.30 * rnd(2)];
    let at = |i: u32, j: u32| -> [f32; 3] {
        let u = i as f32 / N[0] as f32;
        let (s, c) = (TAU * (j % N[1]) as f32 / N[1] as f32).sin_cos();
        // nearly square, corners gone first
        let sq = (c.abs().powf(3.5) + s.abs().powf(3.5)).powf(-1.0 / 3.5);
        let tip = (u / ends[0]).min((1.0 - u) / ends[1]).clamp(0.0, 1.0).sqrt();
        let own = 0.62 + 0.34 * lump(100, u * 5.0) - 0.16 * rnd(300 + i * 16 + j % N[1]);
        let r = sq * own * (0.12 + 0.88 * tip);
        let x = -1.0 + 2.0 * u;
        [x + 0.03 * (rnd(900 + i * 16 + j % N[1]) - 0.5), c * r, s * r]
    };
    for i in 0..N[0] {
        for j in 0..N[1] {
            let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            m.facet(&[q[0], q[2], q[1]], 0.0);
            m.facet(&[q[0], q[3], q[2]], 0.0);
        }
    }
    for i in [0, N[0]] {
        let mut ring: Vec<[f32; 3]> = (0..N[1]).map(|j| at(i, j)).collect();
        if i == 0 {
            ring.reverse();
        }
        m.facet(&ring, 0.0);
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

/// A brick along X that fell: arrises rubbed, corners struck off, and with `snapped` only the part
/// on the -X side of a rough break.
fn fallen_brick(seed: u32, snapped: bool) -> Mesh {
    use bevy_math::Vec3;
    const N: [i32; 3] = [12, 7, 5];
    // half size of a brick, so that chips are as deep as they are wide
    const HALF: Vec3 = Vec3::new(0.1075, 0.05, 0.0325);
    let rnd = |k: u32| crate::model::mix(u64::from(seed) << 32 | u64::from(k)) as f32 / u64::MAX as f32;
    // where a blow took a piece: the way out and how far from the middle the cut lies, metres
    let cuts: Vec<(Vec3, f32)> = (0..5)
        .map(|c| {
            let r = |k: u32| rnd(c * 16 + k);
            let side = |k: u32| if r(k) < 0.5 { -1.0 } else { 1.0 };
            let corner = Vec3::new(side(0), side(1), side(2));
            // a corner, or half way along an edge
            let at = if c < 3 { corner } else { corner * Vec3::new(1.6 * r(6) - 0.8, 1.0, 1.0) };
            let out = (corner * Vec3::new(if c < 3 { 0.4 + r(3) } else { 0.15 }, 0.4 + r(4), 0.4 + r(5))).normalize();
            (out, out.dot(at * HALF) - 0.005 - 0.022 * r(7).powi(2))
        })
        .collect();
    let end = 0.35 * (rnd(200) - 0.5);
    let at = |p: [i32; 3]| -> ([f32; 3], bool) {
        let h = |k: u32| rnd(1000 + k + 8 * (p[0] + 20 * (p[1] + 20 * p[2])) as u32) - 0.5;
        let q = Vec3::new(p[0] as f32 / N[0] as f32, p[1] as f32 / N[1] as f32, p[2] as f32 / N[2] as f32) * 2.0 - Vec3::ONE;
        let mut v = q * HALF;
        // rubbed arrises
        let room = HALF - v.abs();
        let near = |a: f32, b: f32| (0.004 - a.max(b)).max(0.0);
        v -= v.signum() * Vec3::new(near(room.x, room.y.min(room.z)), near(room.y, room.x.min(room.z)), near(room.z, room.x.min(room.y))) * (0.55 + 0.4 * h(0));
        let mut hurt = false;
        if snapped {
            let to = HALF.x * (end + 0.22 * q.y * (rnd(201) - 0.5) + 0.25 * q.z * (rnd(202) - 0.5));
            // the whole brick's cells squeezed up to the break
            v.x = -HALF.x + (v.x + HALF.x) * (to + HALF.x) / (2.0 * HALF.x);
            if p[0] == N[0] {
                v.x += 0.016 * h(1);
                hurt = true;
            }
        }
        for (out, far) in &cuts {
            let over = out.dot(v) - far;
            if over > 0.0 {
                v -= *out * (over + 0.0035 * (h(2) + 0.5));
                hurt = true;
            }
        }
        ((v / HALF).clamp(-Vec3::ONE, Vec3::ONE).into(), hurt)
    };
    let mut m = Mesh::default();
    for axis in 0..3 {
        let (a1, a2) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [0, N[axis]] {
            for i in 0..N[a1] {
                for j in 0..N[a2] {
                    let c = |a: i32, b: i32| {
                        let mut p = [0; 3];
                        (p[axis], p[a1], p[a2]) = (side, a, b);
                        at(p)
                    };
                    let mut q = [c(i, j), c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)];
                    if side == 0 {
                        q.reverse();
                    }
                    for t in [[0, 1, 2], [0, 2, 3]] {
                        let whole = if t.iter().all(|&k: &usize| q[k].1) { 0.0 } else { 1.0 };
                        m.facet(&t.map(|k| q[k].0), whole);
                    }
                }
            }
        }
    }
    m
}

/// Prototype numbers of the broken shapes.
pub const STICK: u32 = 6;
pub const SHEET: u32 = STICK + 4;
pub const CHUNK: u32 = SHEET + 2 * TORN.len() as u32;
pub const WOOL: u32 = CHUNK + 3;
pub const CHAR: u32 = WOOL + 2;
pub const BRICK: u32 = CHAR + 3;
pub const BAT: u32 = BRICK + 4;
pub const COUNT: u32 = BAT + 3;
/// Torn sides of the sheet shapes; every other pattern is one of these turned round.
pub const TORN: [u32; 6] = [0b0000, 0b0001, 0b0011, 0b0101, 0b0111, 0b1111];

fn broken() -> Vec<ScatterPrototype> {
    let mut all: Vec<Mesh> = Vec::new();
    for both in [false, true] {
        all.extend([splinters(both, 11), splinters(both, 12)]);
    }
    for sides in TORN {
        all.extend([torn_sheet(sides, 21), torn_sheet(sides, 22)]);
    }
    all.extend([chunk(31), chunk(32), chunk(33)]);
    all.extend([wool(41), wool(42)]);
    all.extend([charred(51), charred(52), charred(53)]);
    all.extend((61..65).map(|s| fallen_brick(s, false)));
    all.extend((71..74).map(|s| fallen_brick(s, true)));
    let plain = |(k, m): (usize, Mesh)| {
        let mut far = Mesh::default();
        let end = if k as u32 + STICK >= BAT { 0.0 } else { 0.93 };
        far.block([-0.93; 3], [end, 0.93, 0.93]);
        ScatterPrototype { lods: vec![m.lod(16.0), far.lod(TINY)], material: 6, two_sided: (WOOL..CHAR).contains(&(k as u32 + STICK)) }
    };
    all.into_iter().enumerate().map(plain).collect()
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
