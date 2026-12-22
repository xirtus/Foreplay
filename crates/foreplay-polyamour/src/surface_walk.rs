// SPDX-License-Identifier: MPL-2.0
//! SurfaceWalker: curves that stay on a mesh (`foreplay-polyamour::surface_walk`, register T28).
//!
//! Licensed under `MPL-2.0`.
//!
//! Original Rust kernel inspired by the "Walk on Surface" feature described in public Houdini
//! 22 release notes (see `docs/design/polymour-overhaul/rea/surface-walk.md`); no SideFX text,
//! code or assets are reproduced.
//!
//! A walker lives *on* a triangle (fan-triangulated polygons): its state is a triangle and a
//! point inside it. Each step moves a fixed arc length along a straight line in the triangle
//! plane; when the line reaches an edge the walker crosses to the neighbouring triangle and the
//! direction is unfolded about the shared edge (a "straightest geodesic" step). Positions are
//! therefore on the mesh by construction, not projected back afterwards, and the step length is
//! exact surface distance. Field walks take midpoint (second-order) steps. After each step the direction is re-read from the field (constant
//! vector, point vector attribute or none for pure geodesics) and projected into the tangent
//! plane. Walks end at open boundaries, where the field vanishes, or at the step / length limit.
//!
//! Seeds are input points (snapped to the closest surface point) or an area-weighted scatter
//! from a `u64` seed, so a cook is bit-identical for the same inputs.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Direction source for the walk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WalkField {
    /// A world-space vector, projected into the tangent plane at every step.
    Constant([f32; 3]),
    /// A `Vec3` point attribute on the surface, interpolated barycentrically.
    PointAttr(String),
    /// Start along this vector, then keep going straight on the surface (geodesic).
    Geodesic([f32; 3]),
}

/// Where walks start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WalkSeeds {
    /// Area-weighted random surface points.
    Scatter { count: u32, seed: u64 },
    /// The points of input 1, snapped to the surface.
    Input,
    /// Explicit world positions, snapped to the surface.
    Points(Vec<[f32; 3]>),
}

/// Parameters of the `SurfaceWalk` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceWalkParams {
    pub field: WalkField,
    pub seeds: WalkSeeds,
    /// Surface distance per step.
    pub step_length: f32,
    pub max_steps: u32,
    /// Stop when the walked length exceeds this (0 = no limit).
    pub max_length: f32,
    /// Stop when the projected field is shorter than this.
    pub min_field: f32,
}

impl Default for SurfaceWalkParams {
    fn default() -> Self {
        Self {
            field: WalkField::Constant([1.0, 0.0, 0.0]),
            seeds: WalkSeeds::Scatter { count: 8, seed: 1 },
            step_length: 0.05,
            max_steps: 64,
            max_length: 0.0,
            min_field: 1e-4,
        }
    }
}

/// Why a walk ended (`walk_status` primitive attribute).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WalkStatus {
    Limit = 0,
    Boundary = 1,
    Stalled = 2,
}

#[derive(Clone, Copy, Debug)]
struct Tri {
    pts: [u32; 3],
    prim: u32,
}

/// Triangulated view of a mesh with edge adjacency.
#[derive(Debug)]
pub struct SurfaceMesh<'a> {
    geo: &'a GeoDetail,
    tris: Vec<Tri>,
    /// `neighbour[t][k]`: triangle across edge `k` (points `k`, `k + 1`), if manifold.
    neighbour: Vec<[Option<u32>; 3]>,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f32 {
    (splitmix(state) >> 40) as f32 / (1u64 << 24) as f32
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

impl<'a> SurfaceMesh<'a> {
    pub fn new(geo: &'a GeoDetail) -> Self {
        let mut tris = Vec::new();
        for (prim, kind) in geo.primitives.iter().enumerate() {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *kind
            {
                let pts: Vec<u32> = (0..vert_count as usize)
                    .map(|k| geo.vertex_point_ref(vert_start as usize + k))
                    .collect();
                for i in 1..pts.len().saturating_sub(1) {
                    tris.push(Tri {
                        pts: [pts[0], pts[i], pts[i + 1]],
                        prim: prim as u32,
                    });
                }
            }
        }
        let mut edges: BTreeMap<(u32, u32), Vec<(u32, usize)>> = BTreeMap::new();
        for (t, tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri.pts[k], tri.pts[(k + 1) % 3]);
                edges
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push((t as u32, k));
            }
        }
        let mut neighbour = vec![[None; 3]; tris.len()];
        for list in edges.values() {
            if list.len() == 2 {
                let (t0, k0) = list[0];
                let (t1, k1) = list[1];
                neighbour[t0 as usize][k0] = Some(t1);
                neighbour[t1 as usize][k1] = Some(t0);
            }
        }
        Self {
            geo,
            tris,
            neighbour,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    fn corners(&self, t: u32) -> [Vec3; 3] {
        let tri = self.tris[t as usize];
        tri.pts.map(|p| self.geo.point_position(p as usize))
    }

    fn normal(&self, t: u32) -> Vec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a).normalize_or_zero()
    }

    /// Closest surface point to `p`: (triangle, point, distance).
    pub fn closest(&self, p: Vec3) -> Option<(u32, Vec3, f32)> {
        let mut best: Option<(u32, Vec3, f32)> = None;
        for t in 0..self.tris.len() as u32 {
            let [a, b, c] = self.corners(t);
            let q = closest_point_on_triangle(p, a, b, c);
            let d = q.distance(p);
            if best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((t, q, d));
            }
        }
        best
    }

    /// Distance from `p` to the surface.
    pub fn distance(&self, p: Vec3) -> f32 {
        self.closest(p).map_or(f32::INFINITY, |b| b.2)
    }

    fn bary(&self, t: u32, p: Vec3) -> [f32; 3] {
        let [a, b, c] = self.corners(t);
        let v0 = b - a;
        let v1 = c - a;
        let v2 = p - a;
        let d00 = v0.dot(v0);
        let d01 = v0.dot(v1);
        let d11 = v1.dot(v1);
        let d20 = v2.dot(v0);
        let d21 = v2.dot(v1);
        let den = d00 * d11 - d01 * d01;
        if den.abs() < 1e-20 {
            return [1.0, 0.0, 0.0];
        }
        let v = (d11 * d20 - d01 * d21) / den;
        let w = (d00 * d21 - d01 * d20) / den;
        [1.0 - v - w, v, w]
    }

    /// Inward unit normal of edge `k` of triangle `t`, in the triangle plane.
    fn inward(&self, t: u32, k: usize) -> Vec3 {
        let c = self.corners(t);
        let (pi, pj, po) = (c[k], c[(k + 1) % 3], c[(k + 2) % 3]);
        let e = pj - pi;
        let m = self.normal(t).cross(e).normalize_or_zero();
        if m.dot(po - pi) < 0.0 { -m } else { m }
    }

    /// Moves `len` along the surface from `(t, pos)` in direction `dir` (tangent to `t`).
    /// Returns the new triangle, position, transported direction and whether a boundary
    /// stopped the move.
    fn advance(&self, mut t: u32, mut pos: Vec3, dir: Vec3, len: f32) -> (u32, Vec3, Vec3, bool) {
        let mut remaining = len;
        let n0 = self.normal(t);
        let mut dir = (dir - n0 * dir.dot(n0)).normalize_or_zero();
        if dir == Vec3::ZERO {
            return (t, pos, dir, false);
        }
        for _ in 0..4096 {
            let c = self.corners(t);
            let mut best: Option<(f32, usize)> = None;
            for k in 0..3 {
                let m = self.inward(t, k);
                let rate = dir.dot(m);
                if rate < -1e-7 {
                    let h = (pos - c[k]).dot(m).max(0.0);
                    let s = h / -rate;
                    if best.is_none_or(|(bs, _)| s < bs) {
                        best = Some((s, k));
                    }
                }
            }
            let Some((s, k)) = best else {
                pos += dir * remaining;
                return (t, pos, dir, false);
            };
            if s >= remaining {
                pos += dir * remaining;
                return (t, pos, dir, false);
            }
            pos += dir * s;
            remaining -= s;
            let Some(t2) = self.neighbour[t as usize][k] else {
                return (t, pos, dir, true);
            };
            // Unfold the direction about the shared edge into the next triangle's plane.
            let e = (c[(k + 1) % 3] - c[k]).normalize_or_zero();
            let out_old = -self.inward(t, k);
            let tri2 = self.tris[t2 as usize];
            let (a, b) = (
                self.tris[t as usize].pts[k],
                self.tris[t as usize].pts[(k + 1) % 3],
            );
            let k2 = (0..3)
                .find(|&j| {
                    let (x, y) = (tri2.pts[j], tri2.pts[(j + 1) % 3]);
                    (x == a && y == b) || (x == b && y == a)
                })
                .unwrap_or(0);
            let in_new = self.inward(t2, k2);
            let along = dir.dot(e);
            let across = dir.dot(out_old).max(1e-6);
            dir = (e * along + in_new * across).normalize_or_zero();
            t = t2;
        }
        (t, pos, dir, false)
    }

    fn field(&self, f: &WalkField, t: u32, p: Vec3, current: Vec3) -> Vec3 {
        let raw = match f {
            WalkField::Constant(v) => Vec3::from_array(*v),
            WalkField::Geodesic(_) => current,
            WalkField::PointAttr(name) => match self.geo.point_attrs.get(name) {
                Some(AttrColumn::Vec3(col)) => {
                    let w = self.bary(t, p);
                    let tri = self.tris[t as usize];
                    (0..3)
                        .map(|k| Vec3::from_array(col.get_or_default(tri.pts[k] as usize)) * w[k])
                        .sum()
                }
                _ => Vec3::ZERO,
            },
        };
        let n = self.normal(t);
        raw - n * raw.dot(n)
    }
}

/// One walked curve.
#[derive(Clone, Debug, PartialEq)]
pub struct Walk {
    pub points: Vec<Vec3>,
    pub tangents: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub prims: Vec<u32>,
    pub status: WalkStatus,
}

/// Walks from every seed. `seeds_geo` is input 1 (used by [`WalkSeeds::Input`]).
pub fn walk_surface(
    surface: &GeoDetail,
    seeds_geo: Option<&GeoDetail>,
    p: &SurfaceWalkParams,
) -> Vec<Walk> {
    let mesh = SurfaceMesh::new(surface);
    if mesh.triangle_count() == 0 {
        return Vec::new();
    }
    let starts: Vec<(u32, Vec3)> = match &p.seeds {
        WalkSeeds::Scatter { count, seed } => {
            let areas: Vec<f32> = (0..mesh.triangle_count() as u32)
                .map(|t| {
                    let [a, b, c] = mesh.corners(t);
                    (b - a).cross(c - a).length() * 0.5
                })
                .collect();
            let total: f32 = areas.iter().sum();
            let mut st = *seed;
            (0..*count)
                .map(|_| {
                    let mut x = unit(&mut st) * total;
                    let mut t = 0u32;
                    for (i, &a) in areas.iter().enumerate() {
                        t = i as u32;
                        if x < a {
                            break;
                        }
                        x -= a;
                    }
                    let (mut u, mut v) = (unit(&mut st), unit(&mut st));
                    if u + v > 1.0 {
                        u = 1.0 - u;
                        v = 1.0 - v;
                    }
                    let [a, b, c] = mesh.corners(t);
                    (t, a + (b - a) * u + (c - a) * v)
                })
                .collect()
        }
        WalkSeeds::Input => seeds_geo
            .map(|g| {
                (0..g.point_count)
                    .filter_map(|i| mesh.closest(g.point_position(i)).map(|(t, q, _)| (t, q)))
                    .collect()
            })
            .unwrap_or_default(),
        WalkSeeds::Points(v) => v
            .iter()
            .filter_map(|q| mesh.closest(Vec3::from_array(*q)).map(|(t, q, _)| (t, q)))
            .collect(),
    };
    let initial = match &p.field {
        WalkField::Geodesic(v) | WalkField::Constant(v) => Vec3::from_array(*v),
        WalkField::PointAttr(_) => Vec3::ZERO,
    };
    let step = p.step_length.max(1e-6);
    starts
        .into_iter()
        .map(|(mut t, mut pos)| {
            let mut dir = mesh.field(&p.field, t, pos, initial);
            let mut walk = Walk {
                points: vec![pos],
                tangents: Vec::new(),
                normals: vec![mesh.normal(t)],
                prims: vec![mesh.tris[t as usize].prim],
                status: WalkStatus::Limit,
            };
            let mut length = 0.0f32;
            for _ in 0..p.max_steps {
                if dir.length() < p.min_field {
                    walk.status = WalkStatus::Stalled;
                    break;
                }
                let len = if p.max_length > 0.0 {
                    step.min(p.max_length - length)
                } else {
                    step
                };
                if len <= 1e-7 {
                    break;
                }
                // Midpoint (second-order) step for fields: probe half a step ahead and walk
                // the full step along the field found there. Geodesics need no probe.
                let mut d = dir.normalize();
                if !matches!(p.field, WalkField::Geodesic(_)) {
                    let (tm, pm, dm, _) = mesh.advance(t, pos, d, 0.5 * len);
                    let mid = mesh.field(&p.field, tm, pm, dm);
                    if mid.length() >= p.min_field {
                        d = mid.normalize();
                    }
                }
                let (t2, pos2, dir2, boundary) = mesh.advance(t, pos, d, len);
                let moved = pos2.distance(pos);
                if moved > 1e-7 {
                    length += moved;
                    walk.points.push(pos2);
                    walk.normals.push(mesh.normal(t2));
                    walk.prims.push(mesh.tris[t2 as usize].prim);
                }
                t = t2;
                pos = pos2;
                if boundary {
                    walk.status = WalkStatus::Boundary;
                    break;
                }
                dir = mesh.field(&p.field, t, pos, dir2);
            }
            // Tangents by central difference of the walked points.
            walk.tangents = crate::section_loom::station_tangents(&walk.points, false);
            walk
        })
        .collect()
}

/// `SurfaceWalk` operator: one polyline per walk with point attributes `walk_tangent`,
/// `walk_normal`, `walk_side` (frame), `walk_dist` (surface arc length), `curveu`, `walk_id`
/// and `walk_prim` (surface primitive under the point), and primitive attributes `walk_id` and
/// `walk_status` ([`WalkStatus`] as I32). Walks with fewer than two points are dropped.
pub fn surface_walk(
    surface: &GeoDetail,
    seeds_geo: Option<&GeoDetail>,
    p: &SurfaceWalkParams,
) -> GeoDetail {
    let walks = walk_surface(surface, seeds_geo, p);
    let mut out = GeoDetail::new();
    for (name, ty) in [
        ("walk_tangent", AttrType::Vec3),
        ("walk_normal", AttrType::Vec3),
        ("walk_side", AttrType::Vec3),
        ("walk_dist", AttrType::F32),
        ("curveu", AttrType::F32),
        ("walk_id", AttrType::I32),
        ("walk_prim", AttrType::I32),
    ] {
        out.ensure_attr(AttrDomain::Point, name, ty, AttrInterpRule::Lerp);
    }
    out.set_attr_interp_rule(AttrDomain::Point, "walk_id", AttrInterpRule::CopyParent);
    out.set_attr_interp_rule(AttrDomain::Point, "walk_prim", AttrInterpRule::CopyParent);
    out.ensure_attr(
        AttrDomain::Primitive,
        "walk_id",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    out.ensure_attr(
        AttrDomain::Primitive,
        "walk_status",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    for (wi, w) in walks.iter().enumerate() {
        if w.points.len() < 2 {
            continue;
        }
        let total: f32 = w.points.windows(2).map(|s| s[0].distance(s[1])).sum();
        let mut dist = 0.0f32;
        let mut ids = Vec::with_capacity(w.points.len());
        for (k, &q) in w.points.iter().enumerate() {
            if k > 0 {
                dist += q.distance(w.points[k - 1]);
            }
            let i = out.add_point(q) as usize;
            let tan = w.tangents[k];
            let nrm = w.normals[k];
            let side = nrm.cross(tan).normalize_or_zero();
            let pa = &mut out.point_attrs;
            if let Some(AttrColumn::Vec3(c)) = pa.get_mut("walk_tangent") {
                c.set(i, tan.to_array());
            }
            if let Some(AttrColumn::Vec3(c)) = pa.get_mut("walk_normal") {
                c.set(i, nrm.to_array());
            }
            if let Some(AttrColumn::Vec3(c)) = pa.get_mut("walk_side") {
                c.set(i, side.to_array());
            }
            if let Some(AttrColumn::F32(c)) = pa.get_mut("walk_dist") {
                c.set(i, dist);
            }
            if let Some(AttrColumn::F32(c)) = pa.get_mut("curveu") {
                c.set(i, if total > 0.0 { dist / total } else { 0.0 });
            }
            if let Some(AttrColumn::I32(c)) = pa.get_mut("walk_id") {
                c.set(i, wi as i32);
            }
            if let Some(AttrColumn::I32(c)) = pa.get_mut("walk_prim") {
                c.set(i, w.prims[k] as i32);
            }
            ids.push(i as u32);
        }
        let prim = out.add_polyline(&ids);
        if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut("walk_id") {
            c.set(prim, wi as i32);
        }
        if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut("walk_status") {
            c.set(prim, w.status as i32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_grid;

    fn height_grid(h: impl Fn(f32, f32) -> f32) -> GeoDetail {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(2.0, 2.0, 24, 24));
        for i in 0..g.point_count {
            let p = g.point_position(i);
            g.set_point_position(i, Vec3::new(p.x, h(p.x, p.z), p.z));
        }
        g
    }

    fn walk(g: &GeoDetail, field: WalkField, seed: [f32; 3]) -> Vec<Walk> {
        walk_surface(
            g,
            None,
            &SurfaceWalkParams {
                field,
                seeds: WalkSeeds::Points(vec![seed]),
                step_length: 0.05,
                max_steps: 400,
                ..Default::default()
            },
        )
    }

    #[test]
    fn walker_stays_on_hill_with_exact_steps_and_ends_at_boundary() {
        let hill = height_grid(|x, z| 0.6 * (-(x * x + z * z) * 2.0).exp());
        let mesh = SurfaceMesh::new(&hill);
        let w = &walk(
            &hill,
            WalkField::Constant([1.0, 0.0, 0.0]),
            [-0.9, 0.0, -0.2],
        )[0];
        assert_eq!(w.status, WalkStatus::Boundary);
        assert!(w.points.len() > 20);
        for p in &w.points {
            assert!(
                mesh.distance(*p) < 1e-4,
                "off surface by {}",
                mesh.distance(*p)
            );
        }
        // Chords never exceed the step and are close to it (the surface folds a little).
        let n = w.points.len();
        for (i, s) in w.points.windows(2).enumerate() {
            let d = s[0].distance(s[1]);
            assert!(d <= 0.05 + 1e-5);
            if i + 2 < n {
                assert!(d > 0.045, "short step {d} at {i}");
            }
        }
        // It went over the hill (gained height) and finished at x = +1.
        assert!(w.points.iter().any(|p| p.y > 0.3));
        assert!((w.points[n - 1].x - 1.0).abs() < 1e-4);
        // Frames: tangent is tangent to the surface.
        for (t, nrm) in w.tangents.iter().zip(&w.normals) {
            assert!(t.dot(*nrm).abs() < 0.2);
        }
    }

    #[test]
    fn saddle_path_is_stable_and_fields_differ() {
        let saddle = height_grid(|x, z| 0.3 * (x * x - z * z));
        let a = &walk(
            &saddle,
            WalkField::Constant([1.0, 0.0, 0.0]),
            [-0.95, 0.0, 0.0],
        )[0];
        assert!(
            a.points.iter().all(|p| p.z.abs() < 0.02),
            "drifted off the saddle line"
        );
        let b = &walk(
            &saddle,
            WalkField::Constant([0.0, 0.0, 1.0]),
            [-0.95, 0.0, 0.0],
        )[0];
        assert_ne!(a.points, b.points);
        // Geodesic mode on a flat region is a straight line.
        let flat = height_grid(|_, _| 0.0);
        let g = &walk(
            &flat,
            WalkField::Geodesic([1.0, 0.0, 1.0]),
            [-0.9, 0.0, -0.9],
        )[0];
        for p in &g.points {
            assert!((p.x - p.z).abs() < 1e-4);
        }
    }

    #[test]
    fn vector_field_attr_seeded_scatter_is_deterministic_and_bounded() {
        let mut flat = height_grid(|_, _| 0.0);
        flat.ensure_attr(
            AttrDomain::Point,
            "flow",
            AttrType::Vec3,
            AttrInterpRule::Lerp,
        );
        for i in 0..flat.point_count {
            let p = flat.point_position(i);
            if let Some(AttrColumn::Vec3(c)) = flat.point_attrs.get_mut("flow") {
                c.set(i, [-p.z, 0.0, p.x]);
            }
        }
        let p = SurfaceWalkParams {
            field: WalkField::PointAttr("flow".into()),
            seeds: WalkSeeds::Scatter { count: 6, seed: 42 },
            step_length: 0.02,
            max_steps: 300,
            ..Default::default()
        };
        let a = surface_walk(&flat, None, &p);
        assert_eq!(a, surface_walk(&flat, None, &p));
        assert!(a.prim_count >= 5);
        // Circling walkers stop at the step limit and keep their radius roughly.
        let walks = walk_surface(&flat, None, &p);
        for w in &walks {
            assert!(w.points.len() <= 301);
            let r0 = w.points[0].length();
            if w.status == WalkStatus::Limit && r0 > 0.2 && r0 < 0.8 {
                for q in &w.points {
                    assert!((q.length() - r0).abs() < 0.1 * r0 + 0.02);
                }
            }
        }
        let other = surface_walk(
            &flat,
            None,
            &SurfaceWalkParams {
                seeds: WalkSeeds::Scatter { count: 6, seed: 43 },
                ..p.clone()
            },
        );
        assert_ne!(a, other);
    }
}
