// SPDX-License-Identifier: MPL-2.0
//! Carved shapes in closed pieces (`foreplay-polyamour::giza_carve`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A statue is a field: below zero inside the stone, about as many metres as it is to the surface.
//! [`chunk`] cuts out the part of it that lies in a box and hands it back as one closed mesh: the
//! carved skin with smooth normals, and flat faces where the box cuts the stone. Neighbouring boxes
//! share those flat faces exactly, so the pieces of a statue touch without gaps.
//!
//! Method: marching tetrahedra (Doi and Koide 1991) on six tetrahedra a cube, which has no
//! ambiguous cases, with the box faces clipped by the same rule.

use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::soft_box;
use bevy_math::DVec3;
use std::collections::HashMap;

/// Depth at which the stone is probed to tell edges from faces.
const WORN: f64 = 0.10;

/// Cells along a side of the blocks that are sampled or skipped together.
const SKIP: usize = 4;

/// The part of the stone inside the box, or nothing. `f` may change by at most about 1.6 a metre,
/// or thin parts are missed. `cell` is the size of the finest detail.
pub fn chunk(
    f: &(dyn Fn(DVec3) -> f64 + Sync),
    lo: DVec3,
    hi: DVec3,
    cell: f64,
) -> Option<PieceMesh> {
    let size = hi - lo;
    let n = [size.x, size.y, size.z].map(|s| (s / cell).ceil().max(1.0) as usize);
    let step = DVec3::new(
        size.x / n[0] as f64,
        size.y / n[1] as f64,
        size.z / n[2] as f64,
    );
    let at = |i: [usize; 3]| {
        // the far faces are hit exactly
        let c =
            |k: usize, l: f64, h: f64, s: f64| if i[k] == n[k] { h } else { l + s * i[k] as f64 };
        DVec3::new(
            c(0, lo.x, hi.x, step.x),
            c(1, lo.y, hi.y, step.y),
            c(2, lo.z, hi.z, step.z),
        )
    };
    let id = |i: [usize; 3]| (i[2] * (n[1] + 1) + i[1]) * (n[0] + 1) + i[0];
    let mut v = vec![0.0_f64; (n[0] + 1) * (n[1] + 1) * (n[2] + 1)];
    // blocks far from the surface take the sign of their middle
    let blocks = n.map(|k| k / SKIP + 1);
    for bz in 0..blocks[2] {
        for by in 0..blocks[1] {
            for bx in 0..blocks[0] {
                let a = [bx * SKIP, by * SKIP, bz * SKIP];
                let b = [0, 1, 2].map(|k| (a[k] + SKIP - 1).min(n[k]));
                if (0..3).any(|k| a[k] > n[k]) {
                    continue;
                }
                let (p, q) = (at(a), at(b));
                let m = f((p + q) * 0.5);
                let far = m.abs() > 1.6 * ((q - p).length() * 0.5 + step.length());
                for z in a[2]..=b[2] {
                    for y in a[1]..=b[1] {
                        for x in a[0]..=b[0] {
                            let d = if far { m } else { f(at([x, y, z])) };
                            v[id([x, y, z])] = if d.abs() < 1e-7 { 1e-7 } else { d };
                        }
                    }
                }
            }
        }
    }
    if v.iter().all(|d| *d > 0.0) {
        return None;
    }
    if v.iter().all(|d| *d < 0.0) {
        return Some(soft_box(lo, hi, 0.0));
    }
    let mut out = Cutter {
        f,
        mesh: PieceMesh::default(),
        known: HashMap::new(),
        h: cell * 0.5,
    };
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let c: [[usize; 3]; 8] =
                    std::array::from_fn(|k| [x + (k & 1), y + (k >> 1 & 1), z + (k >> 2)]);
                let w = c.map(|i| v[id(i)]);
                if w.iter().all(|d| *d > 0.0) {
                    continue;
                }
                let whole = w.iter().all(|d| *d < 0.0);
                let edge = (0..3).any(|k| [x, y, z][k] == 0 || [x, y, z][k] + 1 == n[k]);
                if whole && !edge {
                    continue;
                }
                // six tetrahedra round the long diagonal; neighbours split their faces alike
                for t in [
                    [0, 1, 3, 7],
                    [0, 3, 2, 7],
                    [0, 2, 6, 7],
                    [0, 6, 4, 7],
                    [0, 4, 5, 7],
                    [0, 5, 1, 7],
                ] {
                    let q = t.map(|k| Corner {
                        id: id(c[k]) as u32,
                        p: at(c[k]),
                        d: w[k],
                    });
                    if !whole {
                        out.skin(&q);
                    }
                    if edge {
                        for skip in 0..4 {
                            let g: Vec<usize> = (0..4).filter(|k| *k != skip).collect();
                            for k in 0..3 {
                                let i = c[t[g[0]]][k];
                                if (i == 0 || i == n[k]) && g.iter().all(|j| c[t[*j]][k] == i) {
                                    let mut normal = DVec3::ZERO;
                                    normal[k] = if i == 0 { -1.0 } else { 1.0 };
                                    out.cap(
                                        [q[g[0]], q[g[1]], q[g[2]]],
                                        normal,
                                        (k * 2 + usize::from(i > 0)) as u32 + 1,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (!out.mesh.indices.is_empty()).then_some(out.mesh)
}

#[derive(Clone, Copy)]
struct Corner {
    id: u32,
    p: DVec3,
    d: f64,
}

struct Cutter<'a> {
    f: &'a (dyn Fn(DVec3) -> f64 + Sync),
    mesh: PieceMesh,
    /// Points on edges (or corners, twice the same) by the face they belong to, 0 for the skin.
    known: HashMap<(u32, u32, u32), u32>,
    h: f64,
}

impl Cutter<'_> {
    fn point(&mut self, a: Corner, b: Corner, face: u32, normal: Option<DVec3>) -> u32 {
        let (a, b) = if a.id < b.id { (a, b) } else { (b, a) };
        if let Some(i) = self.known.get(&(a.id, b.id, face)) {
            return *i;
        }
        // points keep a little off the corners, so that no triangle shrinks to nothing
        let t = if a.id == b.id {
            0.0
        } else {
            (a.d / (a.d - b.d)).clamp(0.03, 0.97)
        };
        let p = a.p + (b.p - a.p) * t;
        let mut worn = 0.0;
        let n = normal.unwrap_or_else(|| {
            let g = |e: DVec3| (self.f)(p + e * self.h) - (self.f)(p - e * self.h);
            let g = DVec3::new(g(DVec3::X), g(DVec3::Y), g(DVec3::Z)) / (2.0 * self.h);
            let n = g.normalize_or(DVec3::Y);
            // on an edge the stone below the skin is thinner than on a flat face
            worn = (1.0 + (self.f)(p - n * WORN) / (g.length().max(1e-6) * WORN)).clamp(0.0, 1.0);
            n
        });
        let i = self.mesh.vertices.len() as u32;
        let uv = if n.y.abs() > 0.7 {
            [p.x as f32, p.z as f32]
        } else {
            [(p.x + p.z) as f32, p.y as f32]
        };
        self.mesh.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv,
            edge: worn as f32,
        });
        self.known.insert((a.id, b.id, face), i);
        i
    }

    fn tri(&mut self, t: [u32; 3], out: DVec3) {
        let p = t.map(|i| DVec3::from(self.mesh.vertices[i as usize].pos.map(f64::from)));
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        self.mesh.indices.extend(if n.dot(out) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    }

    /// The carved skin inside one tetrahedron.
    fn skin(&mut self, q: &[Corner; 4]) {
        let inside: Vec<Corner> = q.iter().copied().filter(|c| c.d < 0.0).collect();
        let open: Vec<Corner> = q.iter().copied().filter(|c| c.d > 0.0).collect();
        if inside.is_empty() || open.is_empty() {
            return;
        }
        let mid = |c: &[Corner]| c.iter().map(|c| c.p).sum::<DVec3>() / c.len() as f64;
        let out = mid(&open) - mid(&inside);
        match (inside.len(), open.len()) {
            (2, 2) => {
                let e = [(0, 0), (0, 1), (1, 1), (1, 0)]
                    .map(|(i, o)| self.point(inside[i], open[o], 0, None));
                self.tri([e[0], e[1], e[2]], out);
                self.tri([e[0], e[2], e[3]], out);
            }
            _ => {
                let (one, rest) = if inside.len() == 1 {
                    (inside[0], &open)
                } else {
                    (open[0], &inside)
                };
                let e = [0, 1, 2].map(|i| self.point(one, rest[i], 0, None));
                self.tri(e, out);
            }
        }
    }

    /// The part of a triangle on the box that is stone.
    fn cap(&mut self, q: [Corner; 3], normal: DVec3, face: u32) {
        let mut ring = Vec::with_capacity(4);
        for k in 0..3 {
            let (a, b) = (q[k], q[(k + 1) % 3]);
            if a.d < 0.0 {
                ring.push(self.point(a, a, face, Some(normal)));
            }
            if (a.d < 0.0) != (b.d < 0.0) {
                ring.push(self.point(a, b, face, Some(normal)));
            }
        }
        for k in 1..ring.len().saturating_sub(1) {
            self.tri([ring[0], ring[k], ring[k + 1]], normal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::take_apart::solid_fault;

    fn volume(m: &PieceMesh) -> f64 {
        let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
        m.indices
            .chunks_exact(3)
            .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
            .sum()
    }

    #[test]
    fn a_ball_cut_in_eight_is_closed_and_whole() {
        let f = |p: DVec3| p.length() - 1.0;
        let mut whole = 0.0;
        for k in 0..8 {
            let c = |b: usize| {
                if k >> b & 1 == 0 {
                    [-1.3, 0.1]
                } else {
                    [0.1, 1.3]
                }
            };
            let (x, y, z) = (c(0), c(1), c(2));
            let m = chunk(
                &f,
                DVec3::new(x[0], y[0], z[0]),
                DVec3::new(x[1], y[1], z[1]),
                0.06,
            )
            .unwrap();
            let s = solid_fault(&m);
            assert_eq!((s.open_edges, s.lumps), (0, 1), "part {k}");
            whole += volume(&m);
        }
        let ball = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((whole / ball - 1.0).abs() < 0.01, "{whole}");
        assert!(chunk(&f, DVec3::splat(2.0), DVec3::splat(3.0), 0.1).is_none());
    }
}
