// SPDX-License-Identifier: MPL-2.0
//! Generalised winding numbers for triangle soups (`foreplay-polyamour::winding`).
//!
//! The winding number of a point is the signed share of its view covered by the surface: about
//! `±1` inside, `0` outside, and a smooth in-between value near holes, so it classifies open and
//! self-intersecting meshes where counting ray hits fails. Queries walk a tree and replace every
//! far cluster of triangles by a second-order expansion of its dipole field, the idea published
//! in Barill, Dickson, Schmidt, Levin and Jacobson, "Fast Winding Numbers for Soups and Clouds"
//! (SIGGRAPH 2018). This is an independent implementation from the mathematics; no code was
//! copied.
//!
//! Triangles must be consistently oriented (see `orient_consistently`). Callers that accept
//! inside-out meshes should test `|w| > 0.5`.
//!
//! Licensed under `MPL-2.0`.

use crate::pathtracer::{BvhNodeView, SahBvh};
use bevy_math::{DVec3, Vec3};
use rayon::prelude::*;

/// A cluster is expanded when the query is further than `BETA` cluster radii from its centre.
const BETA: f64 = 2.0;

#[derive(Clone, Copy, Debug)]
struct Cluster {
    centre: DVec3,
    /// `(BETA * radius)^2`.
    far_sq: f64,
    /// Area vector (order 0).
    n: DVec3,
    /// Trace and symmetric quadratic form `[xx, yy, zz, xy, xz, yz]` of `Σ δ nᵀ` (order 1).
    trace: f64,
    quad: [f64; 6],
    /// Vector and cubic form `[xxx, yyy, zzz, xxy, xxz, yyx, yyz, zzx, zzy, xyz]` (order 2).
    lin2: DVec3,
    cubic: [f64; 10],
    view: BvhNodeView,
}

/// Winding-number queries over the triangles of a [`SahBvh`].
#[derive(Clone, Debug)]
pub struct WindingTree {
    clusters: Vec<Cluster>,
    tris: Vec<[DVec3; 3]>,
    open_edge_length: f64,
}

impl WindingTree {
    /// Builds the cluster expansions on the node layout of `bvh`.
    #[must_use]
    pub fn new(bvh: &SahBvh) -> Self {
        let tris: Vec<[DVec3; 3]> = (0..bvh.triangle_count())
            .map(|k| bvh.leaf_triangle(k).map(|p| p.as_dvec3()))
            .collect();
        let ranges = node_ranges(bvh);
        let clusters = ranges
            .par_iter()
            .enumerate()
            .map(|(i, &(a, b))| Cluster::new(&tris[a as usize..b as usize], bvh.node_view(i)))
            .collect();
        let open_edge_length = open_edge_length(&tris);
        Self {
            clusters,
            tris,
            open_edge_length,
        }
    }

    /// Every directed edge is cancelled by an opposite one (compared by exact position), so the
    /// winding number is an integer that only changes when crossing the surface.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.open_edge_length == 0.0
    }

    /// Upper bound of `|∇w|` at any point at least `distance` from the surface.
    ///
    /// The gradient depends on the uncancelled edges only (Biot-Savart form of the solid angle),
    /// hence `|∇w| <= length / (4 π distance²)`; zero for a closed mesh.
    #[must_use]
    pub fn gradient_bound(&self, distance: f64) -> f64 {
        if self.is_closed() {
            0.0
        } else {
            self.open_edge_length / (4.0 * std::f64::consts::PI * distance * distance)
        }
    }

    /// Winding number of `q` (tree approximation; the error is of the order of `0.01` at worst).
    #[must_use]
    pub fn winding(&self, q: Vec3) -> f64 {
        if self.clusters.is_empty() {
            return 0.0;
        }
        let q = q.as_dvec3();
        let mut dipoles = 0.0;
        let mut half_angles = 0.0;
        // The BVH is at most 28 levels deep and each level leaves one sibling on the stack.
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let c = &self.clusters[stack[top] as usize];
            let d = c.centre - q;
            let r2 = d.length_squared();
            if r2 > c.far_sq {
                dipoles += c.field(d, r2);
                continue;
            }
            match c.view {
                BvhNodeView::Leaf { first, count } => {
                    for t in &self.tris[first as usize..(first + count) as usize] {
                        half_angles += half_solid_angle(t, q);
                    }
                }
                BvhNodeView::Inner { left, right } => {
                    stack[top] = right;
                    stack[top + 1] = left;
                    top += 2;
                }
            }
        }
        (dipoles + 2.0 * half_angles) / (4.0 * std::f64::consts::PI)
    }

    /// Winding number by summing every triangle (the reference for [`Self::winding`]).
    #[must_use]
    pub fn winding_exact(&self, q: Vec3) -> f64 {
        let q = q.as_dvec3();
        self.tris
            .iter()
            .map(|t| half_solid_angle(t, q))
            .sum::<f64>()
            / (2.0 * std::f64::consts::PI)
    }
}

impl Cluster {
    fn new(tris: &[[DVec3; 3]], view: BvhNodeView) -> Self {
        let mut centre = DVec3::ZERO;
        let mut mean = DVec3::ZERO;
        let mut area = 0.0;
        for t in tris {
            let a = 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).length();
            let c = (t[0] + t[1] + t[2]) / 3.0;
            centre += c * a;
            mean += c;
            area += a;
        }
        centre = if area > 0.0 {
            centre / area
        } else {
            mean / tris.len().max(1) as f64
        };
        let mut out = Self {
            centre,
            far_sq: 0.0,
            n: DVec3::ZERO,
            trace: 0.0,
            quad: [0.0; 6],
            lin2: DVec3::ZERO,
            cubic: [0.0; 10],
            view,
        };
        let mut radius_sq = 0.0f64;
        for t in tris {
            let v = t.map(|p| p - centre);
            for p in v {
                radius_sq = radius_sq.max(p.length_squared());
            }
            let n = 0.5 * (t[1] - t[0]).cross(t[2] - t[0]);
            let s = v[0] + v[1] + v[2];
            let c = s / 3.0;
            // Mean of δδᵀ over the triangle.
            let m = |i: usize, j: usize| {
                (v[0][i] * v[0][j] + v[1][i] * v[1][j] + v[2][i] * v[2][j] + s[i] * s[j]) / 12.0
            };
            let (xx, yy, zz) = (m(0, 0), m(1, 1), m(2, 2));
            let (xy, xz, yz) = (m(0, 1), m(0, 2), m(1, 2));
            out.n += n;
            out.trace += c.dot(n);
            for (q, add) in out.quad.iter_mut().zip([
                c.x * n.x,
                c.y * n.y,
                c.z * n.z,
                c.x * n.y + c.y * n.x,
                c.x * n.z + c.z * n.x,
                c.y * n.z + c.z * n.y,
            ]) {
                *q += add;
            }
            let u = DVec3::new(
                n.x * xx + n.y * xy + n.z * xz,
                n.x * xy + n.y * yy + n.z * yz,
                n.x * xz + n.y * yz + n.z * zz,
            );
            out.lin2 += 2.0 * u + n * (xx + yy + zz);
            for (q, add) in out.cubic.iter_mut().zip([
                n.x * xx,
                n.y * yy,
                n.z * zz,
                n.y * xx + 2.0 * n.x * xy,
                n.z * xx + 2.0 * n.x * xz,
                n.x * yy + 2.0 * n.y * xy,
                n.z * yy + 2.0 * n.y * yz,
                n.x * zz + 2.0 * n.z * xz,
                n.y * zz + 2.0 * n.z * yz,
                2.0 * (n.x * yz + n.y * xz + n.z * xy),
            ]) {
                *q += add;
            }
        }
        out.far_sq = BETA * BETA * radius_sq;
        out
    }

    /// Solid angle of the cluster seen along `d = centre - query`, Taylor-expanded to order 2.
    #[inline]
    fn field(&self, d: DVec3, r2: f64) -> f64 {
        let i2 = 1.0 / r2;
        let i3 = i2 * i2.sqrt();
        let i5 = i3 * i2;
        let i7 = i5 * i2;
        let q = &self.quad;
        let c = &self.cubic;
        let (x, y, z) = (d.x, d.y, d.z);
        let quad =
            q[0] * x * x + q[1] * y * y + q[2] * z * z + q[3] * x * y + q[4] * x * z + q[5] * y * z;
        let cubic = x * x * (c[0] * x + c[3] * y + c[4] * z)
            + y * y * (c[1] * y + c[5] * x + c[6] * z)
            + z * z * (c[2] * z + c[7] * x + c[8] * y)
            + c[9] * x * y * z;
        (self.n.dot(d) + self.trace) * i3 - (3.0 * quad + 1.5 * self.lin2.dot(d)) * i5
            + 7.5 * cubic * i7
    }
}

/// Half the signed solid angle of `t` seen from `q` (Van Oosterom and Strackee).
#[inline]
fn half_solid_angle(t: &[DVec3; 3], q: DVec3) -> f64 {
    let [a, b, c] = t.map(|p| p - q);
    let (la, lb, lc) = (a.length(), b.length(), c.length());
    let det = a.dot(b.cross(c));
    if det == 0.0 {
        return 0.0; // in the triangle's plane: seen edge-on
    }
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    det.atan2(den)
}

/// Contiguous `[first, end)` triangle range under every node (children follow their parent).
fn node_ranges(bvh: &SahBvh) -> Vec<(u32, u32)> {
    let mut ranges = vec![(0, 0); bvh.node_count()];
    for i in (0..ranges.len()).rev() {
        ranges[i] = match bvh.node_view(i) {
            BvhNodeView::Leaf { first, count } => (first, first + count),
            BvhNodeView::Inner { left, right } => {
                (ranges[left as usize].0, ranges[right as usize].1)
            }
        };
    }
    ranges
}

type EdgeKey = ([u64; 3], [u64; 3]);

/// Every non-degenerate triangle edge as `(key, triangle, +1 or -1)`, sorted so that edges
/// joining the same two positions are adjacent. The sign tells the direction.
fn sorted_edges(tris: &[[DVec3; 3]]) -> Vec<(EdgeKey, u32, i32)> {
    // Adding zero folds -0.0 into 0.0 so that equal positions have equal bits.
    let key = |p: DVec3| (p + DVec3::ZERO).to_array().map(f64::to_bits);
    let mut edges: Vec<(EdgeKey, u32, i32)> = tris
        .par_iter()
        .enumerate()
        .flat_map_iter(|(ti, t)| {
            (0..3).filter_map(move |i| {
                let (a, b) = (key(t[i]), key(t[(i + 1) % 3]));
                match a.cmp(&b) {
                    std::cmp::Ordering::Less => Some(((a, b), ti as u32, 1)),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some(((b, a), ti as u32, -1)),
                }
            })
        })
        .collect();
    edges.par_sort_unstable();
    edges
}

/// Total length of directed edges not cancelled by an opposite edge.
fn open_edge_length(tris: &[[DVec3; 3]]) -> f64 {
    sorted_edges(tris)
        .chunk_by(|a, b| a.0 == b.0)
        .map(|run| {
            let net: i32 = run.iter().map(|e| e.2).sum();
            let p = |k: [u64; 3]| DVec3::from_array(k.map(f64::from_bits));
            if net == 0 {
                0.0
            } else {
                f64::from(net.abs()) * p(run[0].0.0).distance(p(run[0].0.1))
            }
        })
        .sum()
}

/// Turns triangles so that neighbours across every two-sided edge agree on which side is out.
///
/// Each connected patch keeps the orientation covering most of its area, so a consistent mesh is
/// left untouched. Edges shared by three or more triangles do not connect patches; a surface
/// with only one side (Moebius strip) keeps one seam.
pub(crate) fn orient_consistently(tris: &mut [[Vec3; 3]]) {
    let points: Vec<[DVec3; 3]> = tris.iter().map(|t| t.map(|p| p.as_dvec3())).collect();
    let edges = sorted_edges(&points);
    let pairs = || {
        edges
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|run| run.len() == 2 && run[0].1 != run[1].1)
            .map(|run| (run[0].1, run[1].1, run[0].2 == run[1].2))
    };
    if !pairs().any(|(_, _, disagree)| disagree) {
        return;
    }

    // Union-find storing whether a triangle is turned relative to its parent.
    let mut parent: Vec<(u32, bool)> = (0..tris.len() as u32).map(|i| (i, false)).collect();
    fn find(parent: &mut [(u32, bool)], i: u32) -> (u32, bool) {
        let mut root = i;
        let mut turned = false;
        while parent[root as usize].0 != root {
            turned ^= parent[root as usize].1;
            root = parent[root as usize].0;
        }
        let (mut at, mut rest) = (i, turned);
        while at != root {
            let (next, step) = parent[at as usize];
            parent[at as usize] = (root, rest);
            rest ^= step;
            at = next;
        }
        (root, turned)
    }
    for (a, b, disagree) in pairs() {
        let (ra, ta) = find(&mut parent, a);
        let (rb, tb) = find(&mut parent, b);
        if ra != rb {
            parent[ra.max(rb) as usize] = (ra.min(rb), ta ^ tb ^ disagree);
        }
    }
    // Per patch: area of the triangles agreeing with the root minus the area of the others.
    let mut balance = vec![0.0f64; tris.len()];
    let patch: Vec<(u32, bool)> = (0..tris.len() as u32)
        .map(|i| find(&mut parent, i))
        .collect();
    for (t, &(root, turned)) in points.iter().zip(&patch) {
        let area = (t[1] - t[0]).cross(t[2] - t[0]).length();
        balance[root as usize] += if turned { -area } else { area };
    }
    for (t, &(root, turned)) in tris.iter_mut().zip(&patch) {
        if turned != (balance[root as usize] < 0.0) {
            t.swap(1, 2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_cube, primitive_torus};

    fn probes() -> impl Iterator<Item = Vec3> {
        (0..4000).map(|i| {
            let h = |s: f32| ((i as f32 * s).sin() * 43758.547).fract() * 1.6;
            Vec3::new(h(12.9898), h(78.233), h(37.719))
        })
    }

    #[test]
    fn winding_tree_matches_the_exact_sum_on_closed_and_open_meshes() {
        let closed = primitive_torus(1.0, 0.4, 48, 24);
        let mut open = closed.clone();
        open.faces.truncate(open.faces.len() * 3 / 4);
        for (mesh, is_closed) in [(closed, true), (open, false)] {
            let tree = WindingTree::new(&SahBvh::build(&mesh.triangulate()));
            assert_eq!(tree.is_closed(), is_closed);
            for p in probes() {
                let (w, e) = (tree.winding(p), tree.winding_exact(p));
                assert!((w - e).abs() < 1e-2, "{p}: {w} vs {e}");
                if is_closed {
                    assert!((e - e.round()).abs() < 1e-6, "{p}: {e}");
                }
            }
        }
    }

    #[test]
    fn orientation_repair_turns_only_the_minority() {
        let mesh = primitive_cube(2.0).triangulate();
        let good: Vec<[Vec3; 3]> = mesh
            .indices
            .chunks(3)
            .map(|t| [0, 1, 2].map(|k| mesh.positions[t[k] as usize]))
            .collect();
        let mut same = good.clone();
        orient_consistently(&mut same);
        assert_eq!(same, good);
        for mask in 1u32..1 << 12 {
            if mask.count_ones() > 5 {
                continue;
            }
            let mut mixed = good.clone();
            for (i, t) in mixed.iter_mut().enumerate() {
                if mask >> i & 1 == 1 {
                    t.swap(1, 2);
                }
            }
            orient_consistently(&mut mixed);
            assert_eq!(mixed, good, "{mask:b}");
        }
    }

    #[test]
    fn winding_counts_overlaps_and_bounds_its_gradient() {
        let cube = primitive_cube(2.0).triangulate();
        let mut two = cube.clone();
        let base = two.positions.len() as u32;
        two.positions
            .extend(cube.positions.iter().map(|p| *p + Vec3::splat(0.5)));
        two.normals.extend_from_slice(&cube.normals);
        two.indices.extend(cube.indices.iter().map(|i| i + base));
        let tree = WindingTree::new(&SahBvh::build(&two));
        assert!((tree.winding(Vec3::splat(0.2)).abs() - 2.0).abs() < 1e-6);
        assert!((tree.winding(Vec3::splat(-0.8)).abs() - 1.0).abs() < 1e-6);
        assert!(tree.winding(Vec3::splat(3.0)).abs() < 1e-3);

        let mut open = cube;
        open.indices.truncate(open.indices.len() - 6);
        let bvh = SahBvh::build(&open);
        let tree = WindingTree::new(&bvh);
        for p in probes() {
            let d = bvh.closest_point(p, f32::INFINITY).unwrap().distance;
            if d < 0.05 {
                continue;
            }
            let h = 0.01;
            for axis in Vec3::AXES {
                let slope =
                    (tree.winding_exact(p + axis * h) - tree.winding_exact(p)).abs() / h as f64;
                assert!(slope <= tree.gradient_bound((d - h) as f64) * 1.001);
            }
        }
    }
}
