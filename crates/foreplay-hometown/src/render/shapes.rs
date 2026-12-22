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

/// In the order of [`Shape`].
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
        .collect()
}
