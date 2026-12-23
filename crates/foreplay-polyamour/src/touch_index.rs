// SPDX-License-Identifier: MPL-2.0
//! Rays against everything a building is made of (`foreplay-polyamour::touch_index`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A building is thousands of loose stones that only touch, so nothing on it can be followed from
//! triangle to triangle. What grows, hangs or settles on it feels its way with short rays instead.
//! The triangles lie in a grid of cells; a ray visits the cells it passes in order.

use crate::building_model::{BuildingModel, Stuff};
use bevy_math::{DVec3, IVec3};
use std::collections::HashMap;

/// Where a ray met a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch {
    /// Distance along the ray in metres.
    pub t: f64,
    pub at: DVec3,
    /// Unit normal on the side the ray came from.
    pub normal: DVec3,
    pub stuff: Stuff,
    /// Piece of the model it belongs to.
    pub piece: u32,
}

/// Triangles of a model in a grid.
#[derive(Clone, Debug, Default)]
pub struct TouchIndex {
    tris: Vec<([DVec3; 3], u32)>,
    stuff: Vec<Stuff>,
    cells: HashMap<IVec3, Vec<u32>>,
    size: f64,
    lo: DVec3,
    hi: DVec3,
}

impl TouchIndex {
    /// Takes the pieces of `m` that reach into the box from `lo` to `hi`, at a detail that shows
    /// parts of `size / 8`. `size` is the width of a cell.
    pub fn new(m: &BuildingModel, lo: DVec3, hi: DVec3, size: f64) -> Self {
        let mut s = Self {
            size: size.max(1e-3),
            lo,
            hi,
            ..Self::default()
        };
        for (k, (p, b)) in m.pieces.iter().zip(m.boxes()).enumerate() {
            let r = (0..3).map(|i| b.axes[i].abs() * b.half[i]).sum::<DVec3>();
            if (b.center + r).cmplt(lo).any() || (b.center - r).cmpgt(hi).any() {
                continue;
            }
            let shape = &m.shapes[p.shape as usize];
            let Some(l) = shape.lods.first() else {
                continue;
            };
            let at = |i: u32| {
                let q = l.mesh.vertices[i as usize].pos;
                DVec3::from([0, 1, 2].map(|r| {
                    f64::from(p.m[r][0] * q[0] + p.m[r][1] * q[1] + p.m[r][2] * q[2] + p.m[r][3])
                }))
            };
            for t in l.mesh.indices.chunks_exact(3) {
                s.add([at(t[0]), at(t[1]), at(t[2])], k as u32, shape.stuff);
            }
        }
        s
    }

    /// Adds a triangle by hand, for ground and other things that are no building.
    pub fn add(&mut self, q: [DVec3; 3], piece: u32, stuff: Stuff) {
        let (lo, hi) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
        if !(lo.is_finite() && hi.is_finite())
            || hi.cmplt(self.lo).any()
            || lo.cmpgt(self.hi).any()
            || (q[1] - q[0]).cross(q[2] - q[0]).length_squared() < 1e-20
        {
            return;
        }
        let id = self.tris.len() as u32;
        self.tris.push((q, piece));
        self.stuff.push(stuff);
        let (a, b) = (self.cell(lo.max(self.lo)), self.cell(hi.min(self.hi)));
        let n = (q[1] - q[0]).cross(q[2] - q[0]).normalize();
        let reach = self.size * 0.5 * n.abs().element_sum() + 1e-6;
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    let c = IVec3::new(x, y, z);
                    // large slanting triangles miss most cells of their box
                    let mid = (c.as_dvec3() + 0.5) * self.size;
                    if (mid - q[0]).dot(n).abs() <= reach {
                        self.cells.entry(c).or_default().push(id);
                    }
                }
            }
        }
    }

    fn cell(&self, p: DVec3) -> IVec3 {
        (p / self.size).floor().as_ivec3()
    }

    pub fn len(&self) -> usize {
        self.tris.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// First surface within `far` metres of `from` along the unit vector `dir`.
    pub fn ray(&self, from: DVec3, dir: DVec3, far: f64) -> Option<Touch> {
        if self.tris.is_empty()
            || !(from.is_finite() && dir.is_finite())
            || dir.length_squared() < 0.5
        {
            return None;
        }
        let mut c = self.cell(from);
        let step = dir.signum().as_ivec3();
        // way to the next wall of cells, and from wall to wall
        let mut next = [f64::INFINITY; 3];
        let mut each = [f64::INFINITY; 3];
        for i in 0..3 {
            if dir[i].abs() > 1e-12 {
                let wall = (f64::from(c[i]) + if dir[i] > 0.0 { 1.0 } else { 0.0 }) * self.size;
                next[i] = (wall - from[i]) / dir[i];
                each[i] = self.size / dir[i].abs();
            }
        }
        loop {
            let i = if next[0] <= next[1] && next[0] <= next[2] {
                0
            } else if next[1] <= next[2] {
                1
            } else {
                2
            };
            let end = next[i];
            let mut best: Option<(f64, u32)> = None;
            for &t in self.cells.get(&c).into_iter().flatten() {
                if let Some(d) = hit(from, dir, &self.tris[t as usize].0)
                    && d <= far
                    && d <= end + 1e-9
                    && best.is_none_or(|b| (d, t) < b)
                {
                    best = Some((d, t));
                }
            }
            if let Some((t, id)) = best {
                let (q, piece) = self.tris[id as usize];
                let n = (q[1] - q[0]).cross(q[2] - q[0]).normalize();
                return Some(Touch {
                    t,
                    at: from + dir * t,
                    normal: if n.dot(dir) > 0.0 { -n } else { n },
                    stuff: self.stuff[id as usize],
                    piece,
                });
            }
            if end.is_nan() || end > far {
                return None;
            }
            c[i] += step[i];
            next[i] += each[i];
        }
    }

    /// Share of the sky a point sees: `rays` directions round `up` in a cone, `far` metres long.
    pub fn open(&self, at: DVec3, up: DVec3, rays: u32, far: f64) -> f64 {
        let x = up.any_orthonormal_vector();
        let y = up.cross(x);
        let free = (0..rays)
            .filter(|i| {
                let t = (f64::from(*i) + 0.5) / f64::from(rays);
                let (r, a) = (t.sqrt() * 0.94, f64::from(*i) * 2.399_963_229_728_653);
                let d = up * (1.0 - r * r).sqrt() + (x * a.cos() + y * a.sin()) * r;
                self.ray(at, d, far).is_none()
            })
            .count();
        free as f64 / f64::from(rays.max(1))
    }
}

/// Distance to a triangle, from both sides.
fn hit(o: DVec3, d: DVec3, q: &[DVec3; 3]) -> Option<f64> {
    let (e, f) = (q[1] - q[0], q[2] - q[0]);
    let p = d.cross(f);
    let det = e.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let s = o - q[0];
    let u = s.dot(p) / det;
    let r = s.cross(e);
    let v = d.dot(r) / det;
    let t = f.dot(r) / det;
    const E: f64 = 1e-9;
    (u >= -E && v >= -E && u + v <= 1.0 + E && t > 1e-7).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_find_the_nearest_face_like_a_full_search() {
        let mut m = BuildingModel::default();
        let mut k = 7u32;
        let mut r = || {
            k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(k >> 8) / f64::from(1u32 << 24)
        };
        for _ in 0..60 {
            let a = DVec3::new(r(), r(), r()) * 6.0;
            m.block(
                a,
                a + DVec3::new(0.1 + r(), 0.1 + r(), 0.1 + r()),
                0.01,
                Stuff::Granite,
            );
        }
        let s = TouchIndex::new(&m, DVec3::splat(-1.0), DVec3::splat(9.0), 0.4);
        let mut met = 0;
        for _ in 0..4000 {
            let o = DVec3::new(r(), r(), r()) * 8.0 - 0.5;
            let d = (DVec3::new(r(), r(), r()) - 0.5).normalize_or(DVec3::Y);
            let slow = s
                .tris
                .iter()
                .filter_map(|t| hit(o, d, &t.0))
                .filter(|t| *t <= 5.0)
                .fold(f64::INFINITY, f64::min);
            match s.ray(o, d, 5.0) {
                Some(q) => {
                    met += 1;
                    assert!((q.t - slow).abs() < 1e-9 && q.normal.dot(d) < 0.0);
                }
                None => assert!(slow.is_infinite(), "missed one at {slow}"),
            }
        }
        assert!(met > 300);
        assert!(s.ray(DVec3::splat(f64::NAN), DVec3::X, 1.0).is_none());
        assert_eq!(s.open(DVec3::new(0.0, 50.0, 0.0), DVec3::Y, 32, 10.0), 1.0);
    }
}
