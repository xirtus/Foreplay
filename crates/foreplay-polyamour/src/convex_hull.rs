// SPDX-License-Identifier: MPL-2.0
//! Deterministic 3D convex hull in `f64` (quickhull, farthest point first).
//!
//! * Points are inserted in order of their distance outside the current hull, so stopping
//!   early at a vertex budget ([`ConvexHull::build_capped`]) keeps the points that matter most.
//! * Flat or near flat input is given a minimum thickness on request instead of failing
//!   (glass panes, sheet metal); lines and single points return `None`.
//! * Non-finite points are ignored.

use bevy_math::{DVec3, Vec3};

/// Closed triangle hull, outward winding.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull {
    pub points: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    /// Unit outward normal and offset (`n.dot(x) <= d` inside) per triangle.
    pub planes: Vec<(DVec3, f64)>,
}

struct Face {
    v: [u32; 3],
    /// Neighbour across the edge `v[i] -> v[i + 1]`.
    adj: [u32; 3],
    n: DVec3,
    d: f64,
    outside: Vec<u32>,
    far: Option<(f64, u32)>,
    alive: bool,
}

impl Face {
    fn new(v: [u32; 3], pts: &[DVec3]) -> Self {
        let (a, b, c) = (pts[v[0] as usize], pts[v[1] as usize], pts[v[2] as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        Self {
            v,
            adj: [u32::MAX; 3],
            n,
            d: n.dot((a + b + c) / 3.0),
            outside: Vec::new(),
            far: None,
            alive: true,
        }
    }
    fn offer(&mut self, p: u32, dist: f64) {
        self.outside.push(p);
        if self
            .far
            .is_none_or(|(d, q)| dist > d || (dist == d && p < q))
        {
            self.far = Some((dist, p));
        }
    }
}

/// Assign `p` to the first of `faces[from..]` that sees it farthest.
fn assign(faces: &mut [Face], candidates: &[u32], pts: &[DVec3], p: u32, eps: f64) {
    let x = pts[p as usize];
    let mut best: Option<(f64, u32)> = None;
    for &f in candidates {
        let dist = faces[f as usize].n.dot(x) - faces[f as usize].d;
        if dist > eps && best.is_none_or(|(d, _)| dist > d) {
            best = Some((dist, f));
        }
    }
    if let Some((dist, f)) = best {
        faces[f as usize].offer(p, dist);
    }
}

impl ConvexHull {
    /// Hull of all points. `min_thickness > 0` thickens flat input.
    #[must_use]
    pub fn build(points: &[DVec3], min_thickness: f64) -> Option<Self> {
        Self::build_capped(points, min_thickness, usize::MAX)
    }

    /// [`Self::build`] from single-precision points.
    #[must_use]
    pub fn from_vec3(points: &[Vec3], min_thickness: f64, max_vertices: usize) -> Option<Self> {
        let p: Vec<DVec3> = points.iter().map(|p| p.as_dvec3()).collect();
        Self::build_capped(&p, min_thickness, max_vertices)
    }

    /// Hull with at most `max_vertices` (floor 4) vertices, chosen farthest first.
    /// The capped hull lies inside the full one.
    #[must_use]
    pub fn build_capped(points: &[DVec3], min_thickness: f64, max_vertices: usize) -> Option<Self> {
        let mut pts: Vec<DVec3> = points.iter().copied().filter(|p| p.is_finite()).collect();
        // Sorting makes the result independent of input order.
        pts.sort_unstable_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        });
        pts.dedup();
        if pts.len() < 3 {
            return None;
        }
        let lo = pts.iter().copied().reduce(DVec3::min)?;
        let hi = pts.iter().copied().reduce(DVec3::max)?;
        let scale = (hi - lo).length();
        if scale < 1e-12 {
            return None;
        }
        let eps = scale * 1e-7;
        // Widest pair of axis extremes.
        let mut base = (0usize, 0usize, 0.0f64);
        for axis in 0..3 {
            let key = |i: &usize, j: &usize| pts[*i][axis].total_cmp(&pts[*j][axis]).then(j.cmp(i));
            let i = (0..pts.len()).min_by(key)?;
            let j = (0..pts.len()).max_by(key)?;
            let d = pts[i].distance(pts[j]);
            if d > base.2 {
                base = (i, j, d);
            }
        }
        let (i0, i1, _) = base;
        let dir = (pts[i1] - pts[i0]).normalize_or_zero();
        let far_by = |f: &dyn Fn(DVec3) -> f64| {
            let mut best = (0usize, -1.0f64);
            for (i, &p) in pts.iter().enumerate() {
                let d = f(p);
                if d > best.1 {
                    best = (i, d);
                }
            }
            best
        };
        let (i2, d2) = far_by(&|p| {
            let r = p - pts[i0];
            (r - dir * r.dot(dir)).length()
        });
        if d2 <= eps {
            return None; // a line
        }
        let n = (pts[i1] - pts[i0])
            .cross(pts[i2] - pts[i0])
            .normalize_or_zero();
        let (i3, d3) = far_by(&|p| (p - pts[i0]).dot(n).abs());
        let slab = min_thickness.max(0.0);
        if d3 <= eps.max(slab * 0.5) {
            if slab <= eps * 4.0 {
                return None; // flat, and no thickness was allowed
            }
            let half = n * (slab * 0.5);
            let thick: Vec<DVec3> = pts.iter().flat_map(|&p| [p - half, p + half]).collect();
            return Self::build_capped(&thick, 0.0, max_vertices);
        }
        let mut t = [i0 as u32, i1 as u32, i2 as u32, i3 as u32];
        if (pts[i3] - pts[i0]).dot(n) > 0.0 {
            t.swap(1, 2);
        }
        let mut faces: Vec<Face> = [
            [t[0], t[1], t[2]],
            [t[0], t[3], t[1]],
            [t[1], t[3], t[2]],
            [t[2], t[3], t[0]],
        ]
        .into_iter()
        .map(|v| Face::new(v, &pts))
        .collect();
        faces[0].adj = [1, 2, 3];
        faces[1].adj = [3, 2, 0];
        faces[2].adj = [1, 3, 0];
        faces[3].adj = [2, 1, 0];
        for p in 0..pts.len() as u32 {
            if !t.contains(&p) {
                assign(&mut faces, &[0, 1, 2, 3], &pts, p, eps);
            }
        }
        let cap = max_vertices.max(4);
        let mut used = 4usize;
        while used < cap {
            // Farthest point over all faces; ties by index.
            let mut pick: Option<(f64, u32, u32)> = None;
            for (fi, f) in faces.iter().enumerate() {
                if let (true, Some((d, p))) = (f.alive, f.far)
                    && pick.is_none_or(|(bd, bp, _)| d > bd || (d == bd && p < bp))
                {
                    pick = Some((d, p, fi as u32));
                }
            }
            let Some((_, p, seed)) = pick else { break };
            let x = pts[p as usize];
            // Flood the faces that see the point; collect the horizon in order.
            let mut visible = vec![seed];
            let mut horizon: Vec<(u32, u32, u32)> = Vec::new(); // (from, to, outer face)
            faces[seed as usize].alive = false;
            let mut head = 0;
            while head < visible.len() {
                let f = visible[head];
                head += 1;
                for e in 0..3 {
                    let g = faces[f as usize].adj[e];
                    let gf = &faces[g as usize];
                    if !gf.alive {
                        continue;
                    }
                    if gf.n.dot(x) - gf.d > eps * 0.01 {
                        faces[g as usize].alive = false;
                        visible.push(g);
                    } else {
                        let v = faces[f as usize].v;
                        horizon.push((v[e], v[(e + 1) % 3], g));
                    }
                }
            }
            // Chain the horizon; anything but one simple loop means numerical trouble.
            let mut chain = Vec::with_capacity(horizon.len());
            let mut cur = 0usize;
            for _ in 0..horizon.len() {
                chain.push(cur);
                let to = horizon[cur].1;
                match horizon.iter().position(|h| h.0 == to) {
                    Some(k) => cur = k,
                    None => break,
                }
            }
            let mut uniq = chain.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if horizon.len() < 3 || cur != 0 || uniq.len() != horizon.len() {
                for &f in &visible {
                    faces[f as usize].alive = true;
                }
                // Drop only this point and continue.
                let f = &mut faces[seed as usize];
                f.outside.retain(|&q| q != p);
                let (n, d) = (f.n, f.d);
                f.far = None;
                for &q in &f.outside {
                    let dist = n.dot(pts[q as usize]) - d;
                    if f.far
                        .is_none_or(|(bd, bq)| dist > bd || (dist == bd && q < bq))
                    {
                        f.far = Some((dist, q));
                    }
                }
                continue;
            }
            let first = faces.len() as u32;
            let m = chain.len() as u32;
            for (k, &h) in chain.iter().enumerate() {
                let (a, b, g) = horizon[h];
                let k = k as u32;
                let id = first + k;
                let mut nf = Face::new([a, b, p], &pts);
                nf.adj = [g, first + (k + 1) % m, first + (k + m - 1) % m];
                let gf = &mut faces[g as usize];
                for e in 0..3 {
                    if gf.v[e] == b && gf.v[(e + 1) % 3] == a {
                        gf.adj[e] = id;
                    }
                }
                faces.push(nf);
            }
            let fresh: Vec<u32> = (first..first + m).collect();
            for f in visible {
                let orphans = std::mem::take(&mut faces[f as usize].outside);
                for q in orphans {
                    if q != p {
                        assign(&mut faces, &fresh, &pts, q, eps);
                    }
                }
            }
            used += 1;
        }
        // Compact.
        let mut remap = vec![u32::MAX; pts.len()];
        let mut out = Self {
            points: Vec::new(),
            tris: Vec::new(),
            planes: Vec::new(),
        };
        for f in faces.iter().filter(|f| f.alive) {
            let tri = f.v.map(|v| {
                if remap[v as usize] == u32::MAX {
                    remap[v as usize] = out.points.len() as u32;
                    out.points.push(pts[v as usize]);
                }
                remap[v as usize]
            });
            out.tris.push(tri);
            out.planes.push((f.n, f.d));
        }
        (out.volume() > 0.0).then_some(out)
    }

    #[must_use]
    pub fn volume(&self) -> f64 {
        let o = self.points.first().copied().unwrap_or(DVec3::ZERO);
        self.tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| self.points[i as usize] - o);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    /// Largest plane distance: negative inside (depth), positive outside.
    #[must_use]
    pub fn plane_distance(&self, p: DVec3) -> f64 {
        self.planes
            .iter()
            .filter(|(n, _)| *n != DVec3::ZERO)
            .map(|(n, d)| n.dot(p) - d)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Exact distance from `p` to the solid hull, zero inside.
    #[must_use]
    pub fn distance_outside(&self, p: DVec3) -> f64 {
        if self.plane_distance(p) <= 0.0 {
            return 0.0;
        }
        self.tris
            .iter()
            .map(|t| closest_on_triangle(p, t.map(|i| self.points[i as usize])).distance(p))
            .fold(f64::INFINITY, f64::min)
    }

    #[must_use]
    pub fn support(&self, dir: DVec3) -> f64 {
        self.points
            .iter()
            .map(|p| p.dot(dir))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    #[must_use]
    pub fn bounds(&self) -> (DVec3, DVec3) {
        self.points
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| {
                (l.min(p), h.max(p))
            })
    }
}

/// Closest point of a triangle (Voronoi region walk; degenerate triangles allowed).
#[must_use]
pub fn closest_on_triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 - d6 > 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    let (e, f) = (d4 - d3, d5 - d6);
    if va <= 0.0 && e >= 0.0 && f >= 0.0 && e + f > 0.0 {
        return b + (c - b) * (e / (e + f));
    }
    let den = va + vb + vc;
    if den.abs() < 1e-300 {
        return a;
    }
    a + ab * (vb / den) + ac * (vc / den)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(s: &mut u64) -> f64 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*s >> 32) as f64) / 4_294_967_296.0 * 2.0 - 1.0
    }

    fn closed(h: &ConvexHull) -> bool {
        let mut e = std::collections::BTreeMap::new();
        for t in &h.tris {
            for k in 0..3 {
                *e.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        e.iter()
            .all(|(&(a, b), &n)| n == 1 && e.get(&(b, a)) == Some(&1))
    }

    #[test]
    fn hull_is_closed_contains_all_points_and_ignores_input_order() {
        let mut s = 5u64;
        for round in 0..60 {
            let n = 5 + round * 7;
            let mut p: Vec<DVec3> = (0..n)
                .map(|_| {
                    let v = DVec3::new(rnd(&mut s), rnd(&mut s), rnd(&mut s) * 0.1);
                    // Every third round snaps to a grid: many coplanar and duplicate points.
                    if round % 3 == 0 {
                        (v * 3.0).round() / 3.0
                    } else {
                        v
                    }
                })
                .collect();
            let Some(h) = ConvexHull::build(&p, 0.0) else {
                continue;
            };
            assert!(closed(&h), "round {round}");
            for &q in &p {
                assert!(h.distance_outside(q) < 1e-6, "round {round}");
            }
            p.reverse();
            assert_eq!(ConvexHull::build(&p, 0.0), Some(h));
        }
    }

    #[test]
    fn hull_of_a_dense_box_is_the_box() {
        let mut p = Vec::new();
        for i in 0..11 {
            for j in 0..11 {
                for k in 0..11 {
                    p.push(DVec3::new(f64::from(i), f64::from(j), f64::from(k)) * 0.1);
                }
            }
        }
        let h = ConvexHull::build(&p, 0.0).unwrap();
        assert!((h.volume() - 1.0).abs() < 1e-9);
        assert!(closed(&h));
        // Farthest first: the eight corners are enough.
        let c = ConvexHull::build_capped(&p, 0.0, 8).unwrap();
        assert!((c.volume() - 1.0).abs() < 1e-9, "{}", c.volume());
    }

    #[test]
    fn degenerate_input_is_thickened_or_refused() {
        let quad = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y];
        assert!(ConvexHull::build(&quad, 0.0).is_none());
        let h = ConvexHull::build(&quad, 0.01).unwrap();
        assert!((h.volume() - 0.01).abs() < 1e-9);
        assert!(ConvexHull::build(&[DVec3::ZERO, DVec3::X, DVec3::X * 2.0], 0.1).is_none());
        assert!(ConvexHull::build(&[], 0.1).is_none());
        assert!(ConvexHull::build(&[DVec3::NAN; 9], 0.1).is_none());
    }
}
