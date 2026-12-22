// SPDX-License-Identifier: MPL-2.0
//! Approximate convex decomposition, sphere packs, proxy choice and the proxy audit.
//!
//! **Decomposition.** A closed mesh is cut by planes (cut faces are capped) until every part
//! is close to its own hull, then neighbouring parts are merged again while the limit holds.
//! The general scheme (cut greedily, measure both ways, merge) follows published work on
//! approximate convex decomposition (Mamou and Ghorbel 2009; Wei et al. 2022).
//!
//! * *Concavity* is the largest distance from any point of the hull surface to the surface of
//!   the part it stands for: how thick the invisible collision layer can get. It sees a hole
//!   in a thin pane as well as a deep notch. The value is an upper bound found by branch and
//!   bound, not a sample, so a part reported below the limit is below it.
//! * Candidate planes are faces beside reflex edges, vertex levels on the axes and even slices;
//!   the plane that leaves the least total hull volume wins.
//! * The solid is taken as filled: a sealed inner cavity does not count.
//!
//! **Audit.** [`audit_proxy`] checks both directions for any proxy (also hand made ones):
//! render surface outside the proxy, and proxy surface with nothing behind it.

use std::collections::{BTreeMap, BinaryHeap};

use bevy_math::{DVec2, DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::convex_hull::{ConvexHull, closest_on_triangle};
use crate::fracture_asset::{ConvexProxy, FractureSet};
use crate::geo_carry::carry_detail;
use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind};

/// Why no proxy could be made. Every message says what to change.
#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum ConvexError {
    #[error("no polygons with area in the input; connect a mesh, not curves or points")]
    EmptyMesh,
    #[error("{name} = {value} is out of range; use {hint}")]
    BadParameter {
        name: String,
        value: f32,
        hint: String,
    },
    #[error("all geometry lies on one line; use a capsule or sphere proxy instead")]
    Degenerate,
}

/// Decomposition settings (scene units).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecomposeParams {
    /// Largest allowed distance from the hull surface to the real surface.
    pub max_concavity: f32,
    pub max_hulls: u32,
    /// Vertex budget per hull.
    pub max_vertices: u32,
    /// Thickness given to flat parts.
    pub min_thickness: f32,
    /// Merge parts back while the limit holds.
    pub merge: bool,
    /// Decompose every `fracture_piece_id` value on its own (when present).
    pub per_piece: bool,
}

impl Default for DecomposeParams {
    fn default() -> Self {
        Self {
            max_concavity: 0.05,
            max_hulls: 32,
            max_vertices: 32,
            min_thickness: 0.005,
            merge: true,
            per_piece: true,
        }
    }
}

impl DecomposeParams {
    fn check(&self) -> Result<(), ConvexError> {
        let bad = |name: &str, value: f32, hint: &str| {
            Err(ConvexError::BadParameter {
                name: name.into(),
                value,
                hint: hint.into(),
            })
        };
        if !(self.max_concavity.is_finite() && self.max_concavity > 0.0) {
            return bad(
                "max_concavity",
                self.max_concavity,
                "a length above 0, for example 0.02 for a chair",
            );
        }
        if self.max_hulls == 0 {
            return bad("max_hulls", 0.0, "1 or more");
        }
        if self.max_vertices < 4 {
            return bad("max_vertices", self.max_vertices as f32, "4 or more");
        }
        if !(self.min_thickness.is_finite() && self.min_thickness >= 0.0) {
            return bad("min_thickness", self.min_thickness, "0 or a small length");
        }
        Ok(())
    }
}

/// What the decomposition did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecomposeReport {
    pub hulls: u32,
    pub cuts: u32,
    pub merges: u32,
    /// Upper bound of the concavity over all parts.
    pub concavity: f32,
    /// `false` when `max_hulls` forced parts together or no useful cut was left.
    pub within_limit: bool,
    /// Largest distance a hull lost by its vertex budget.
    pub vertex_budget_error: f32,
    /// Sum of hull volumes, m^3.
    pub hull_volume: f32,
    /// Components without volume (lines, points) that were left out.
    pub skipped: u32,
}

// ------------------------------------------------------------------------------------------
// Distance to triangles
// ------------------------------------------------------------------------------------------

type Tri = [DVec3; 3];

struct TriTree {
    tris: Vec<Tri>,
    /// (min, max, first or left child, count; count 0 = inner node, right = left + 1).
    nodes: Vec<(DVec3, DVec3, u32, u32)>,
}

impl TriTree {
    fn new(mut tris: Vec<Tri>) -> Self {
        let mut nodes = vec![(DVec3::ZERO, DVec3::ZERO, 0, tris.len() as u32)];
        let mut stack = vec![(0usize, 0usize, tris.len())];
        while let Some((node, from, to)) = stack.pop() {
            let part = &mut tris[from..to];
            let (lo, hi) = part
                .iter()
                .flatten()
                .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| {
                    (l.min(p), h.max(p))
                });
            nodes[node] = (lo, hi, from as u32, (to - from) as u32);
            if part.len() <= 6 {
                continue;
            }
            let e = hi - lo;
            let axis = if e.x >= e.y && e.x >= e.z {
                0
            } else if e.y >= e.z {
                1
            } else {
                2
            };
            let mid = part.len() / 2;
            part.select_nth_unstable_by(mid, |a, b| {
                (a[0][axis] + a[1][axis] + a[2][axis])
                    .total_cmp(&(b[0][axis] + b[1][axis] + b[2][axis]))
            });
            let left = nodes.len();
            nodes.push((lo, hi, 0, 0));
            nodes.push((lo, hi, 0, 0));
            nodes[node].2 = left as u32;
            nodes[node].3 = 0;
            stack.push((left, from, from + mid));
            stack.push((left + 1, from + mid, to));
        }
        Self { tris, nodes }
    }

    /// Distance to the surface and the closest triangle.
    fn nearest(&self, p: DVec3) -> (f64, usize) {
        let box_d2 = |n: &(DVec3, DVec3, u32, u32)| p.distance_squared(p.clamp(n.0, n.1));
        let mut best = (f64::INFINITY, 0usize);
        if self.tris.is_empty() {
            return best;
        }
        let mut stack = vec![(0u32, box_d2(&self.nodes[0]))];
        while let Some((ni, d2)) = stack.pop() {
            if d2 >= best.0 {
                continue;
            }
            let n = &self.nodes[ni as usize];
            if n.3 > 0 {
                for t in n.2..n.2 + n.3 {
                    let d = closest_on_triangle(p, self.tris[t as usize]).distance_squared(p);
                    if d < best.0 {
                        best = (d, t as usize);
                    }
                }
            } else {
                let (l, r) = (n.2, n.2 + 1);
                let (dl, dr) = (
                    box_d2(&self.nodes[l as usize]),
                    box_d2(&self.nodes[r as usize]),
                );
                if dl <= dr {
                    stack.push((r, dr));
                    stack.push((l, dl));
                } else {
                    stack.push((l, dl));
                    stack.push((r, dr));
                }
            }
        }
        (best.0.sqrt(), best.1)
    }
}

struct Region(f64, u32, Tri);
impl PartialEq for Region {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Region {}
impl PartialOrd for Region {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Region {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(o.1.cmp(&self.1))
    }
}

/// Largest value of a distance field over triangles, by branch and bound.
///
/// `eval(tri, centroid)` returns `(value at the centroid, upper bound over the triangle)`.
/// Returns `(lower bound, upper bound, point of the lower bound)`; the gap is at most
/// `max(tol, 5 %)` unless the evaluation budget ends first.
fn max_over(
    regions: impl Iterator<Item = Tri>,
    tol: f64,
    budget: u32,
    eval: impl Fn(&Tri, DVec3) -> (f64, f64),
) -> (f64, f64, DVec3) {
    let mut heap = BinaryHeap::new();
    let (mut lower, mut at) = (0.0f64, DVec3::ZERO);
    let mut count = 0u32;
    let mut push = |heap: &mut BinaryHeap<Region>, t: Tri| {
        let c = (t[0] + t[1] + t[2]) / 3.0;
        let (v, ub) = eval(&t, c);
        count += 1;
        if v > lower {
            lower = v;
            at = c;
        }
        heap.push(Region(ub.max(v), count, t));
        (lower, count)
    };
    let mut state = (0.0, 0);
    for t in regions {
        state = push(&mut heap, t);
    }
    let mut upper = 0.0;
    while let Some(Region(ub, _, t)) = heap.pop() {
        upper = ub;
        if ub <= (state.0 * 1.05).max(state.0 + tol) || state.1 >= budget {
            break;
        }
        let l = [
            t[0].distance_squared(t[1]),
            t[1].distance_squared(t[2]),
            t[2].distance_squared(t[0]),
        ];
        let e = if l[0] >= l[1] && l[0] >= l[2] {
            0
        } else if l[1] >= l[2] {
            1
        } else {
            2
        };
        let (a, b, c) = (t[e], t[(e + 1) % 3], t[(e + 2) % 3]);
        let m = (a + b) * 0.5;
        push(&mut heap, [a, m, c]);
        state = push(&mut heap, [m, b, c]);
    }
    (lower, upper.max(lower), at)
}

/// Upper bound over `t` of a distance whose value and nearest convex element are known at the
/// centroid: 1-Lipschitz, and convex with respect to one fixed convex element.
fn region_bound(t: &Tri, c: DVec3, v: f64, to_elem: impl Fn(DVec3) -> f64) -> f64 {
    let r = t.iter().map(|p| p.distance(c)).fold(0.0, f64::max);
    let e = t.iter().map(|&p| to_elem(p)).fold(0.0, f64::max);
    (v + r).min(e)
}

// ------------------------------------------------------------------------------------------
// Solid parts
// ------------------------------------------------------------------------------------------

/// Welded triangle solid; also the cutting kernel of the fracture levels.
#[derive(Clone, Default)]
pub(crate) struct Part {
    pub(crate) pts: Vec<DVec3>,
    pub(crate) tris: Vec<[u32; 3]>,
    /// Origin of each triangle (free for the caller; cut faces get the tag of the cut).
    pub(crate) tags: Vec<u32>,
}

impl Part {
    pub(crate) fn tri(&self, t: &[u32; 3]) -> Tri {
        t.map(|i| self.pts[i as usize])
    }

    pub(crate) fn volume(&self) -> f64 {
        let o = self.pts.first().copied().unwrap_or(DVec3::ZERO);
        self.tris
            .iter()
            .map(|t| {
                let [a, b, c] = self.tri(t).map(|p| p - o);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    fn hull(&self, thickness: f64) -> Option<ConvexHull> {
        ConvexHull::build(&self.pts, thickness)
    }

    /// Split by shared vertices. Inward facing (cavity) shells stay with a shell around them.
    pub(crate) fn components(self) -> Vec<Part> {
        let mut root: Vec<u32> = (0..self.pts.len() as u32).collect();
        fn find(r: &mut [u32], mut i: u32) -> u32 {
            while r[i as usize] != i {
                r[i as usize] = r[r[i as usize] as usize];
                i = r[i as usize];
            }
            i
        }
        for t in &self.tris {
            for k in 1..3 {
                let (a, b) = (find(&mut root, t[0]), find(&mut root, t[k]));
                let (lo, hi) = (a.min(b), a.max(b));
                root[hi as usize] = lo;
            }
        }
        let mut groups: BTreeMap<u32, Vec<([u32; 3], u32)>> = BTreeMap::new();
        for (t, tag) in self.tris.iter().zip(&self.tags) {
            groups
                .entry(find(&mut root, t[0]))
                .or_default()
                .push((*t, *tag));
        }
        let mut parts: Vec<Part> = groups
            .into_values()
            .map(|tris| {
                let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
                let mut p = Part::default();
                for (t, tag) in tris {
                    p.tags.push(tag);
                    let t = t.map(|v| {
                        *remap.entry(v).or_insert_with(|| {
                            p.pts.push(self.pts[v as usize]);
                            p.pts.len() as u32 - 1
                        })
                    });
                    p.tris.push(t);
                }
                p
            })
            .collect();
        if parts.len() > 1 {
            let bounds = |p: &Part| {
                p.pts
                    .iter()
                    .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &q| {
                        (l.min(q), h.max(q))
                    })
            };
            let mut i = 0;
            while i < parts.len() {
                if parts[i].volume() < 0.0 {
                    let (lo, hi) = bounds(&parts[i]);
                    let host = (0..parts.len()).find(|&j| {
                        let (l, h) = bounds(&parts[j]);
                        j != i && l.cmple(lo).all() && h.cmpge(hi).all()
                    });
                    if let Some(j) = host {
                        let inner = parts[i].clone();
                        let base = parts[j].pts.len() as u32;
                        parts[j].pts.extend(inner.pts);
                        parts[j].tags.extend(inner.tags);
                        parts[j]
                            .tris
                            .extend(inner.tris.iter().map(|t| t.map(|v| v + base)));
                        parts.remove(i);
                        continue;
                    }
                }
                i += 1;
            }
        }
        parts
    }

    /// Triangulate every flat face anew and drop points in the middle of straight edges.
    /// Repeated cuts leave many slivers; the shape does not change. Faces are the triangles
    /// with one tag; a tag that is not flat stays as it is. If the result does not match the
    /// old volume, the part is returned unchanged.
    pub(crate) fn tidy(self, eps: f64) -> Part {
        let mut faces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, &tag) in self.tags.iter().enumerate() {
            faces.entry(tag).or_default().push(i);
        }
        let mut locked = vec![false; self.pts.len()];
        let mut out = Part::default();
        let mut keep: Vec<([u32; 3], u32)> = Vec::new();
        // Rim successor maps of the flat faces: (tag, normal, edges).
        let mut rims: Vec<(u32, DVec3, Vec<(u32, u32)>)> = Vec::new();
        for (&tag, tris) in &faces {
            let n: DVec3 = tris
                .iter()
                .map(|&i| {
                    let [a, b, c] = self.tri(&self.tris[i]);
                    (b - a).cross(c - a)
                })
                .sum::<DVec3>()
                .normalize_or_zero();
            let d = n.dot(self.pts[self.tris[tris[0]][0] as usize]);
            let mut pts = tris.iter().flat_map(|&i| self.tris[i]);
            if n == DVec3::ZERO || pts.any(|v| (n.dot(self.pts[v as usize]) - d).abs() > eps * 8.0)
            {
                for &i in tris {
                    keep.push((self.tris[i], tag));
                    self.tris[i].iter().for_each(|&v| locked[v as usize] = true);
                }
                continue;
            }
            let mut net: BTreeMap<(u32, u32), i32> = BTreeMap::new();
            for &i in tris {
                let t = self.tris[i];
                for e in 0..3 {
                    let (a, b) = (t[e], t[(e + 1) % 3]);
                    if a != b {
                        *net.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                    }
                }
            }
            let rim = net
                .into_iter()
                .filter(|(_, c)| *c != 0)
                .map(|((a, b), c)| if c > 0 { (a, b) } else { (b, a) })
                .collect();
            rims.push((tag, n, rim));
        }
        // A point goes when exactly two faces pass it, both straight.
        loop {
            let mut uses: BTreeMap<u32, Vec<(usize, u32, u32)>> = BTreeMap::new();
            for (f, (_, _, rim)) in rims.iter().enumerate() {
                let next: BTreeMap<u32, u32> = rim.iter().copied().collect();
                for &(a, v) in rim {
                    if let Some(&b) = next.get(&v) {
                        uses.entry(v).or_default().push((f, a, b));
                    }
                }
            }
            let mut touched = vec![false; self.pts.len()];
            let mut gone = 0;
            for (v, u) in uses {
                let [(f, a, b), (g, c, d)] = u[..] else {
                    continue;
                };
                if locked[v as usize] || f == g || (a, b) != (d, c) || a == b {
                    continue;
                }
                if [a, b, v].iter().any(|&x| touched[x as usize]) {
                    continue; // next round
                }
                let (p, q, x) = (
                    self.pts[a as usize],
                    self.pts[b as usize],
                    self.pts[v as usize],
                );
                let line = (q - p).normalize_or_zero();
                let r = x - p;
                let t = r.dot(line);
                if t <= 0.0 || t >= p.distance(q) || (r - line * t).length() > eps {
                    continue;
                }
                for (h, from, to) in [(f, a, b), (g, c, d)] {
                    let rim = &mut rims[h].2;
                    rim.retain(|e| e.0 != v && e.1 != v);
                    rim.push((from, to));
                }
                for x in [a, b, v] {
                    touched[x as usize] = true;
                }
                gone += 1;
            }
            if gone == 0 {
                break;
            }
        }
        for (tag, n, rim) in &rims {
            keep.extend(cap(rim, &self.pts, *n).into_iter().map(|t| (t, *tag)));
        }
        let mut remap = vec![u32::MAX; self.pts.len()];
        for (t, tag) in keep {
            out.tags.push(tag);
            out.tris.push(t.map(|v| {
                if remap[v as usize] == u32::MAX {
                    remap[v as usize] = out.pts.len() as u32;
                    out.pts.push(self.pts[v as usize]);
                }
                remap[v as usize]
            }));
        }
        let (old, new) = (self.volume(), out.volume());
        if (old - new).abs() <= old.abs() * 1e-7 && out.tris.len() <= self.tris.len() {
            out
        } else {
            self
        }
    }

    /// Cut by `n.x = d`: the part behind the plane and the part in front, both capped.
    pub(crate) fn cut(&self, n: DVec3, d: f64, eps: f64, cap_tag: u32) -> [Part; 2] {
        let s: Vec<f64> = self
            .pts
            .iter()
            .map(|p| {
                let v = n.dot(*p) - d;
                if v.abs() <= eps { 0.0 } else { v }
            })
            .collect();
        let mut pts = self.pts.clone();
        let mut on: Vec<bool> = s.iter().map(|v| *v == 0.0).collect();
        let mut split: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut side: [Vec<([u32; 3], u32)>; 2] = [Vec::new(), Vec::new()];
        for (t, &tag) in self.tris.iter().zip(&self.tags) {
            let v = t.map(|i| s[i as usize]);
            let (neg, pos) = (v.iter().any(|x| *x < 0.0), v.iter().any(|x| *x > 0.0));
            if !(neg && pos) {
                let front = if neg || pos {
                    pos
                } else {
                    // On the plane: the solid is behind the face.
                    let [a, b, c] = self.tri(t);
                    (b - a).cross(c - a).dot(n) < 0.0
                };
                side[usize::from(front)].push((*t, tag));
                continue;
            }
            let mut poly: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
            for k in 0..3 {
                let (i, j) = (t[k], t[(k + 1) % 3]);
                let (si, sj) = (v[k], v[(k + 1) % 3]);
                if si <= 0.0 {
                    poly[0].push(i);
                }
                if si >= 0.0 {
                    poly[1].push(i);
                }
                if si * sj < 0.0 {
                    let key = (i.min(j), i.max(j));
                    let id = *split.entry(key).or_insert_with(|| {
                        let (a, b) = (key.0 as usize, key.1 as usize);
                        let w = s[a] / (s[a] - s[b]);
                        pts.push(self.pts[a].lerp(self.pts[b], w));
                        on.push(true);
                        pts.len() as u32 - 1
                    });
                    poly[0].push(id);
                    poly[1].push(id);
                }
            }
            for (k, p) in poly.iter().enumerate() {
                for i in 2..p.len() {
                    side[k].push(([p[0], p[i - 1], p[i]], tag));
                }
            }
        }
        let mut k = 0;
        side.map(|mut tris| {
            let normal = if k == 0 { n } else { -n };
            k += 1;
            // Edges on the plane without a partner are the rim to close.
            let mut net: BTreeMap<(u32, u32), i32> = BTreeMap::new();
            for (t, _) in &tris {
                for e in 0..3 {
                    let (a, b) = (t[e], t[(e + 1) % 3]);
                    if a != b && on[a as usize] && on[b as usize] {
                        *net.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                    }
                }
            }
            let rim: Vec<(u32, u32)> = net
                .into_iter()
                .filter(|(_, c)| *c != 0)
                .map(|((a, b), c)| if c > 0 { (b, a) } else { (a, b) })
                .collect();
            tris.extend(cap(&rim, &pts, normal).into_iter().map(|t| (t, cap_tag)));
            // Keep only used points.
            let mut remap = vec![u32::MAX; pts.len()];
            let mut out = Part::default();
            for (t, tag) in tris {
                out.tags.push(tag);
                out.tris.push(t.map(|v| {
                    if remap[v as usize] == u32::MAX {
                        remap[v as usize] = out.pts.len() as u32;
                        out.pts.push(pts[v as usize]);
                    }
                    remap[v as usize]
                }));
            }
            out
        })
    }
}

/// Triangulate the region bounded by directed rim edges (solid on their left, seen against
/// `normal`). Open chains, which only dirty input gives, are dropped.
fn cap(rim: &[(u32, u32)], pts: &[DVec3], normal: DVec3) -> Vec<[u32; 3]> {
    let mut next: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(a, b) in rim {
        next.entry(a).or_default().push(b);
    }
    let u = normal.any_orthonormal_vector();
    let v = normal.cross(u);
    let p2 = |i: u32| DVec2::new(pts[i as usize].dot(u), pts[i as usize].dot(v));
    let area = |l: &[u32]| {
        let o = p2(l[0]);
        (0..l.len())
            .map(|i| (p2(l[i]) - o).perp_dot(p2(l[(i + 1) % l.len()]) - o))
            .sum::<f64>()
            * 0.5
    };
    let mut loops: Vec<(Vec<u32>, f64)> = Vec::new();
    let starts: Vec<u32> = next.keys().copied().collect();
    for s in starts {
        let mut path = vec![s];
        while let Some(&cur) = path.last() {
            let Some(to) = next.get_mut(&cur).and_then(Vec::pop) else {
                path.pop(); // dead end: open chain
                continue;
            };
            if let Some(k) = path.iter().position(|&x| x == to) {
                let l: Vec<u32> = path.drain(k + 1..).collect();
                let mut ring = vec![to];
                ring.extend(l);
                if ring.len() >= 3 {
                    let a = area(&ring);
                    if a != 0.0 {
                        loops.push((ring, a));
                    }
                }
            } else {
                path.push(to);
            }
        }
    }
    let inside = |q: DVec2, l: &[u32]| {
        let mut c = false;
        for i in 0..l.len() {
            let (a, b) = (p2(l[i]), p2(l[(i + 1) % l.len()]));
            if (a.y > q.y) != (b.y > q.y) && q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y) + a.x {
                c = !c;
            }
        }
        c
    };
    let (outer, holes): (Vec<_>, Vec<_>) = loops.into_iter().partition(|l| l.1 > 0.0);
    let mut faces: Vec<(Vec<u32>, f64, Vec<Vec<u32>>)> =
        outer.into_iter().map(|(l, a)| (l, a, Vec::new())).collect();
    for (h, _) in holes {
        let probe = (p2(h[0]) + p2(h[1])) * 0.5;
        if let Some(f) = faces
            .iter_mut()
            .filter(|f| inside(probe, &f.0))
            .min_by(|a, b| a.1.total_cmp(&b.1))
        {
            f.2.push(h);
        }
    }
    let mut out = Vec::new();
    for (mut ring, _, mut holes) in faces {
        // Join every hole to the ring by its shortest free bridge.
        while !holes.is_empty() {
            let mut pairs: Vec<(f64, usize, usize, usize)> = Vec::new();
            for (hi, h) in holes.iter().enumerate() {
                for (a, &x) in h.iter().enumerate() {
                    for (b, &y) in ring.iter().enumerate() {
                        pairs.push((p2(x).distance_squared(p2(y)), hi, a, b));
                    }
                }
            }
            pairs.sort_unstable_by(|x, y| {
                x.0.total_cmp(&y.0)
                    .then((x.1, x.2, x.3).cmp(&(y.1, y.2, y.3)))
            });
            let crosses = |x: u32, y: u32| {
                let (p, q) = (p2(x), p2(y));
                std::iter::once(&ring).chain(&holes).any(|l| {
                    (0..l.len()).any(|i| {
                        let (i, j) = (l[i], l[(i + 1) % l.len()]);
                        if [i, j].iter().any(|k| *k == x || *k == y) {
                            return false;
                        }
                        let (a, b) = (p2(i), p2(j));
                        (q - p).perp_dot(a - p) * (q - p).perp_dot(b - p) <= 0.0
                            && (b - a).perp_dot(p - a) * (b - a).perp_dot(q - a) <= 0.0
                    })
                })
            };
            let &(_, hi, a, b) = pairs
                .iter()
                .take(64)
                .find(|c| !crosses(holes[c.1][c.2], ring[c.3]))
                .unwrap_or(&pairs[0]);
            let h = holes.remove(hi);
            let mut merged = ring[..=b].to_vec();
            merged.extend(h[a..].iter().chain(&h[..=a]));
            merged.extend(&ring[b..]);
            ring = merged;
        }
        ear_clip(ring, &p2, &mut out);
    }
    out
}

fn ear_clip(mut ring: Vec<u32>, p2: &dyn Fn(u32) -> DVec2, out: &mut Vec<[u32; 3]>) {
    while ring.len() > 3 {
        let n = ring.len();
        let mut pick = None;
        let mut flattest = (f64::INFINITY, 0);
        for i in 0..n {
            let [x, y, z] = [ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]];
            let (a, b, c) = (p2(x), p2(y), p2(z));
            let ar = (b - a).perp_dot(c - a);
            if ar.abs() < flattest.0 {
                flattest = (ar.abs(), i);
            }
            if ar <= 0.0 {
                continue;
            }
            let blocked = ring.iter().any(|&q| {
                if q == x || q == y || q == z {
                    return false;
                }
                let p = p2(q);
                (b - a).perp_dot(p - a) >= 0.0
                    && (c - b).perp_dot(p - b) >= 0.0
                    && (a - c).perp_dot(p - c) >= 0.0
            });
            if !blocked {
                pick = Some(i);
                break;
            }
        }
        // Without an ear (collinear or touching rims) remove the flattest corner.
        let i = pick.unwrap_or(flattest.1);
        out.push([ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]]);
        ring.remove(i);
    }
    if let [a, b, c] = ring[..] {
        out.push([a, b, c]);
    }
}

/// Upper bound of the distance from the hull surface to the part surface.
fn concavity(hull: &ConvexHull, parts: &[&Part], tol: f64) -> f64 {
    hollow(hull, parts, tol, 20_000).1
}

/// `(lower bound, upper bound, hull point farthest from the parts)`.
fn hollow(hull: &ConvexHull, parts: &[&Part], tol: f64, budget: u32) -> (f64, f64, DVec3) {
    let vol: f64 = parts.iter().map(|p| p.volume()).sum();
    let hv = hull.volume();
    if parts.len() == 1 && vol > 0.0 && hv - vol <= hv * 1e-6 {
        return (0.0, 0.0, DVec3::ZERO);
    }
    let tree = TriTree::new(
        parts
            .iter()
            .flat_map(|p| p.tris.iter().map(|t| p.tri(t)))
            .collect(),
    );
    max_over(
        hull.tris.iter().map(|t| t.map(|i| hull.points[i as usize])),
        tol,
        budget,
        |t, c| {
            let (v, k) = tree.nearest(c);
            let elem = tree.tris[k];
            let ub = region_bound(t, c, v, |p| closest_on_triangle(p, elem).distance(p));
            (v, ub)
        },
    )
}

/// Candidate planes `(unit normal, offset)`.
fn candidates(part: &Part, limit: f64) -> Vec<(DVec3, f64)> {
    let (lo, hi) = part
        .pts
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| {
            (l.min(p), h.max(p))
        });
    let scale = (hi - lo).length();
    let mut out: Vec<(DVec3, f64)> = Vec::new();
    let mut add = |n: DVec3, d: f64| {
        let same = |(m, e): &(DVec3, f64)| {
            let c = m.dot(n);
            c.abs() > 1.0 - 1e-6 && (e * c.signum() - d).abs() < scale * 1e-4
        };
        if n != DVec3::ZERO && !out.iter().any(same) {
            out.push((n, d));
        }
    };
    // Faces beside reflex edges, longest edges first.
    let normal = |t: &[u32; 3]| {
        let [a, b, c] = part.tri(t);
        (b - a).cross(c - a).normalize_or_zero()
    };
    let mut edge: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut reflex: Vec<(f64, usize, usize)> = Vec::new();
    for (ti, t) in part.tris.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            let Some(&tj) = edge.get(&(b, a)) else {
                edge.insert((a, b), ti);
                continue;
            };
            let (n, m) = (normal(t), normal(&part.tris[tj]));
            let (pa, pb) = (part.pts[a as usize], part.pts[b as usize]);
            let tip = part.tris[tj]
                .iter()
                .map(|&v| (part.pts[v as usize] - pa).dot(n))
                .fold(0.0f64, |x, y| if y.abs() > x.abs() { y } else { x });
            if tip > scale * 1e-6 && n.dot(m) < 0.999 {
                reflex.push((pa.distance(pb) * (1.0 - n.dot(m)), ti, tj));
            }
        }
    }
    reflex.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    for &(_, a, b) in reflex.iter().take(24) {
        for t in [a, b] {
            let n = normal(&part.tris[t]);
            add(n, n.dot(part.pts[part.tris[t][0] as usize]));
        }
    }
    for (axis, unit) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
        let (l, h) = (lo[axis], hi[axis]);
        let margin = (limit * 0.25).min((h - l) * 0.02).max(scale * 1e-5);
        let mut levels: Vec<f64> = part.pts.iter().map(|p| p[axis]).collect();
        levels.sort_unstable_by(f64::total_cmp);
        levels.dedup_by(|a, b| (*a - *b).abs() < scale * 1e-4);
        if levels.len() <= 18 {
            for v in levels {
                if v > l + margin && v < h - margin {
                    add(unit, v);
                }
            }
        }
        for k in 1..8 {
            add(unit, l + (h - l) * f64::from(k) / 8.0);
        }
    }
    out
}

struct Built {
    part: Part,
    hull: ConvexHull,
    volume: f64,
    concavity: f64,
    /// No cut makes this part better.
    done: bool,
}

/// Decompose triangles (outward winding) into convex pieces.
///
/// # Errors
/// [`ConvexError`] for empty input, bad settings, or geometry on one line.
pub fn convex_decompose(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    params: &DecomposeParams,
) -> Result<(Vec<ConvexProxy>, DecomposeReport), ConvexError> {
    params.check()?;
    let limit = f64::from(params.max_concavity);
    let tol = limit * 0.1;
    // Weld equal positions so that components and rims are found on unwelded meshes too.
    let finite = positions.iter().filter(|p| p.is_finite());
    let (lo, hi) = finite.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), &p| {
        (l.min(p), h.max(p))
    });
    let scale = f64::from((hi - lo).length());
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ConvexError::EmptyMesh);
    }
    let cell = (scale * 1e-6).max(1e-9);
    let mut weld: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut whole = Part::default();
    for t in triangles {
        let Some(p) = t
            .iter()
            .map(|&i| positions.get(i as usize).filter(|p| p.is_finite()))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let ids: Vec<u32> = p
            .iter()
            .map(|p| {
                let q = (p.as_dvec3() / cell).round();
                *weld
                    .entry([q.x as i64, q.y as i64, q.z as i64])
                    .or_insert_with(|| {
                        whole.pts.push(p.as_dvec3());
                        whole.pts.len() as u32 - 1
                    })
            })
            .collect();
        if ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0] {
            whole.tris.push([ids[0], ids[1], ids[2]]);
            whole.tags.push(0);
        }
    }
    if whole.tris.is_empty() {
        return Err(ConvexError::EmptyMesh);
    }
    if whole.volume() < 0.0 {
        for t in &mut whole.tris {
            t.swap(1, 2);
        }
    }
    let mut report = DecomposeReport::default();
    let thickness = f64::from(params.min_thickness).max(scale * 1e-5);
    let build = |part: Part| -> Option<Built> {
        let hull = part.hull(thickness)?;
        let c = concavity(&hull, &[&part], tol);
        Some(Built {
            volume: hull.volume(),
            part,
            hull,
            concavity: c,
            done: false,
        })
    };
    let mut parts: Vec<Built> = Vec::new();
    for p in whole.components() {
        match build(p) {
            Some(b) => parts.push(b),
            None => report.skipped += 1,
        }
    }
    if parts.is_empty() {
        return Err(ConvexError::Degenerate);
    }
    let eps = scale * 1e-7;
    // Cut beyond the budget: merging afterwards finds better groups than stopping early.
    let ceiling = (params.max_hulls as usize * 3)
        .clamp(16, 400)
        .max(parts.len());
    while parts.len() < ceiling {
        let Some(w) = (0..parts.len())
            .filter(|&i| !parts[i].done && parts[i].concavity > limit)
            .max_by(|&a, &b| {
                parts[a]
                    .concavity
                    .total_cmp(&parts[b].concavity)
                    .then(b.cmp(&a))
            })
        else {
            break;
        };
        let whole = &parts[w];
        let (_, _, deepest) = hollow(&whole.hull, &[&whole.part], tol, 4000);
        let mut planes = candidates(&whole.part, limit);
        let (lo, hi) = whole.hull.bounds();
        for (axis, unit) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
            let margin = (hi - lo)[axis] * 0.02;
            if deepest[axis] > lo[axis] + margin && deepest[axis] < hi[axis] - margin {
                planes.push((unit, deepest[axis]));
            }
        }
        let hulls_of = |&(n, d): &(DVec3, f64)| -> Vec<(Part, ConvexHull)> {
            whole
                .part
                .cut(n, d, eps, 0)
                .into_iter()
                .flat_map(Part::components)
                .filter_map(|c| c.hull(thickness).map(|h| (c, h)))
                .collect()
        };
        let total: Vec<f64> = planes
            .par_iter()
            .map(|p| {
                let h = hulls_of(p);
                if h.len() < 2 {
                    return f64::INFINITY;
                }
                h.iter().map(|x| x.1.volume()).sum::<f64>() + whole.volume * 1e-3 * h.len() as f64
            })
            .collect();
        let mut order: Vec<usize> = (0..planes.len())
            .filter(|&i| total[i].is_finite())
            .collect();
        order.sort_by(|&a, &b| total[a].total_cmp(&total[b]).then(a.cmp(&b)));
        // Volume alone would peel a curved shell into thin rings that stay just as hollow, so
        // the best planes, and the best one of every main direction, are measured fully.
        let mut short: Vec<usize> = order.iter().copied().take(6).collect();
        for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
            let own = order.iter().find(|&&i| planes[i].0.dot(axis).abs() > 0.99);
            short.extend(
                own.filter(|i| !short.contains(i))
                    .copied()
                    .into_iter()
                    .collect::<Vec<_>>(),
            );
        }
        let solid = whole.part.volume();
        let waste = (whole.volume - solid).max(whole.volume * 1e-6);
        let scores: Vec<f64> = short
            .par_iter()
            .map(|&i| {
                let worst = hulls_of(&planes[i])
                    .iter()
                    .map(|(p, h)| hollow(h, &[p], whole.concavity * 0.03, 3000).0)
                    .fold(0.0, f64::max);
                // A ring stays as hollow after any one cut; cutting through the deepest spot is
                // what opens it, so planes far from there cost extra.
                let (n, d) = planes[i];
                let reach = (whole.hull.support(n) + whole.hull.support(-n)).max(1e-12);
                let miss = (n.dot(deepest) - d).abs() / reach;
                worst / whole.concavity + (total[i] - solid) / waste + miss
            })
            .collect();
        let best =
            (0..short.len()).min_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
        let Some(best) = best.map(|b| short[b]) else {
            parts[w].done = true;
            continue;
        };
        let (n, d) = planes[best];
        let old = parts.swap_remove(w);
        let fresh: Vec<Built> = old
            .part
            .cut(n, d, eps, 0)
            .into_iter()
            .flat_map(Part::components)
            .collect::<Vec<_>>()
            .into_par_iter()
            .filter_map(build)
            .collect();
        report.cuts += 1;
        parts.extend(fresh);
    }
    report.merges = merge_parts(&mut parts, params, limit, tol, thickness);

    let mut out = Vec::with_capacity(parts.len());
    parts.sort_by(|a, b| {
        let (p, q) = (a.hull.bounds().0, b.hull.bounds().0);
        p.x.total_cmp(&q.x)
            .then(p.y.total_cmp(&q.y))
            .then(p.z.total_cmp(&q.z))
            .then(a.volume.total_cmp(&b.volume))
    });
    report.within_limit = true;
    for b in &parts {
        let small = if b.hull.points.len() > params.max_vertices as usize {
            ConvexHull::build_capped(&b.hull.points, thickness, params.max_vertices as usize)
        } else {
            None
        };
        let lost = small.as_ref().map_or(0.0, |s| {
            b.hull
                .points
                .iter()
                .map(|&p| s.distance_outside(p))
                .fold(0.0, f64::max)
        });
        report.vertex_budget_error = report.vertex_budget_error.max(lost as f32);
        report.concavity = report.concavity.max(b.concavity as f32);
        report.within_limit &= b.concavity <= limit;
        report.hull_volume += b.volume as f32;
        out.push(proxy_from_hull(small.as_ref().unwrap_or(&b.hull)));
    }
    report.hulls = out.len() as u32;
    Ok((out, report))
}

fn proxy_from_hull(h: &ConvexHull) -> ConvexProxy {
    let (lo, hi) = h.bounds();
    ConvexProxy {
        points: h.points.iter().map(|p| p.as_vec3()).collect(),
        aabb_min: lo.as_vec3(),
        aabb_max: hi.as_vec3(),
    }
}

fn merge_parts(
    parts: &mut Vec<Built>,
    params: &DecomposeParams,
    limit: f64,
    tol: f64,
    thickness: f64,
) -> u32 {
    let cap = params.max_hulls as usize;
    // Pair -> (added volume, hull). Keys are stable ids, not positions.
    let mut ids: Vec<u32> = (0..parts.len() as u32).collect();
    let mut next = parts.len() as u32;
    let join = |a: &Built, b: &Built| -> Option<(f64, ConvexHull)> {
        let pts: Vec<DVec3> = a
            .hull
            .points
            .iter()
            .chain(&b.hull.points)
            .copied()
            .collect();
        let h = ConvexHull::build(&pts, thickness)?;
        Some((h.volume() - a.volume - b.volume, h))
    };
    let touching = |a: &Built, b: &Built| {
        let ((al, ah), (bl, bh)) = (a.hull.bounds(), b.hull.bounds());
        let g = DVec3::splat(limit);
        (al - g).cmple(bh).all() && (bl - g).cmple(ah).all()
    };
    let mut cache: BTreeMap<(u32, u32), (f64, f64)> = BTreeMap::new();
    let mut merges = 0;
    loop {
        let over = parts.len() > cap;
        if parts.len() < 2 || !(over || params.merge) {
            return merges;
        }
        let mut missing = Vec::new();
        for i in 0..parts.len() {
            for j in i + 1..parts.len() {
                if !cache.contains_key(&(ids[i], ids[j]))
                    && (over || touching(&parts[i], &parts[j]))
                {
                    missing.push((i, j));
                }
            }
        }
        let found: Vec<_> = missing
            .par_iter()
            .map(|&(i, j)| {
                let (a, b) = (&parts[i], &parts[j]);
                let Some((added, h)) = join(a, b) else {
                    return (f64::INFINITY, f64::INFINITY);
                };
                // The exact limit is only needed for pairs that could pass it.
                let c = if params.merge && touching(a, b) {
                    concavity(&h, &[&a.part, &b.part], tol)
                } else {
                    f64::INFINITY
                };
                (added, c)
            })
            .collect();
        for (&(i, j), v) in missing.iter().zip(found) {
            cache.insert((ids[i], ids[j]), v);
        }
        let mut best: Option<(bool, f64, usize, usize)> = None;
        for i in 0..parts.len() {
            for j in i + 1..parts.len() {
                let Some(&(added, c)) = cache.get(&(ids[i], ids[j])) else {
                    continue;
                };
                let ok = c <= limit;
                if (ok || over)
                    && best
                        .is_none_or(|(bok, badd, ..)| (ok && !bok) || (ok == bok && added < badd))
                {
                    best = Some((ok, added, i, j));
                }
            }
        }
        let Some((ok, _, i, j)) = best else {
            return merges;
        };
        let c = cache[&(ids[i], ids[j])].1;
        let Some((_, hull)) = join(&parts[i], &parts[j]) else {
            return merges;
        };
        let b = parts.remove(j);
        ids.remove(j);
        let a = &mut parts[i];
        let base = a.part.pts.len() as u32;
        a.part.pts.extend(b.part.pts);
        a.part.tags.extend(b.part.tags);
        a.part
            .tris
            .extend(b.part.tris.iter().map(|t| t.map(|v| v + base)));
        a.concavity = if ok {
            c
        } else {
            concavity(&hull, &[&a.part], tol)
        };
        a.volume = hull.volume();
        a.hull = hull;
        ids[i] = next;
        next += 1;
        // Order inside a key follows positions; ids of a merged part are always larger, so
        // move it to the end to keep `ids` sorted.
        let (p, id) = (parts.remove(i), ids.remove(i));
        parts.push(p);
        ids.push(id);
        merges += 1;
    }
}

// ------------------------------------------------------------------------------------------
// Spheres
// ------------------------------------------------------------------------------------------

/// Sphere of a sphere pack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphereProxy {
    pub center: Vec3,
    pub radius: f32,
}

/// Fill a closed mesh with at most `max_spheres` spheres that stay inside the surface.
/// `resolution` cells along the longest axis (4 to 64). Largest first.
///
/// # Errors
/// [`ConvexError`] for empty input or when no cell centre is inside (open or very thin mesh).
pub fn sphere_pack(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    resolution: u32,
    max_spheres: usize,
) -> Result<Vec<SphereProxy>, ConvexError> {
    let tris: Vec<Tri> = triangles
        .iter()
        .filter_map(|t| {
            let mut p = [DVec3::ZERO; 3];
            for (k, &i) in t.iter().enumerate() {
                p[k] = positions
                    .get(i as usize)
                    .filter(|p| p.is_finite())?
                    .as_dvec3();
            }
            Some(p)
        })
        .collect();
    let (lo, hi) = tris
        .iter()
        .flatten()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| {
            (l.min(p), h.max(p))
        });
    if tris.is_empty() || (hi - lo).max_element() <= 0.0 {
        return Err(ConvexError::EmptyMesh);
    }
    let tree = TriTree::new(tris);
    let h = (hi - lo).max_element() / f64::from(resolution.clamp(4, 64));
    let n = ((hi - lo) / h).ceil().max(DVec3::ONE);
    let (nx, ny, nz) = (n.x as u32, n.y as u32, n.z as u32);
    let origin = (lo + hi) * 0.5 - DVec3::new(n.x, n.y, n.z) * h * 0.5;
    let winding = |p: DVec3| -> f64 {
        tree.tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|q| q - p);
                let (la, lb, lc) = (a.length(), b.length(), c.length());
                let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
                a.dot(b.cross(c)).atan2(den) * 2.0
            })
            .sum::<f64>()
            / (4.0 * std::f64::consts::PI)
    };
    let mut cells: Vec<(DVec3, f64)> = (0..nx * ny * nz)
        .into_par_iter()
        .filter_map(|i| {
            let c = DVec3::new(
                f64::from(i % nx) + 0.5,
                f64::from(i / nx % ny) + 0.5,
                f64::from(i / (nx * ny)) + 0.5,
            );
            let p = origin + c * h;
            (winding(p).abs() > 0.5).then(|| (p, tree.nearest(p).0))
        })
        .collect();
    if cells.is_empty() {
        return Err(ConvexError::BadParameter {
            name: "resolution".into(),
            value: resolution as f32,
            hint: "more cells, or close the mesh and give thin sheets a hull proxy".into(),
        });
    }
    let mut out: Vec<SphereProxy> = Vec::new();
    while out.len() < max_spheres.max(1) {
        let Some(&(p, r)) = cells.iter().max_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then(b.0.x.total_cmp(&a.0.x))
                .then(b.0.y.total_cmp(&a.0.y))
                .then(b.0.z.total_cmp(&a.0.z))
        }) else {
            break;
        };
        if r <= 0.0 {
            break;
        }
        out.push(SphereProxy {
            center: p.as_vec3(),
            radius: r as f32,
        });
        // Cells already well covered are not used again.
        cells.retain(|c| c.0.distance(p) > r * 0.8);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------
// Audit
// ------------------------------------------------------------------------------------------

/// Proxy check of one piece.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProxyReport {
    /// Largest distance of render geometry outside the proxy.
    pub max_outside: f32,
    /// Where that happens.
    pub outside_at: Vec3,
    /// Largest distance from the proxy surface to render geometry (invisible collision).
    pub max_empty_gap: f32,
    pub gap_at: Vec3,
    pub hulls: u32,
    pub vertex_count: u32,
}

impl ProxyReport {
    /// Render geometry sticks out by more than `tolerance` (0.01 m is a good default).
    #[must_use]
    pub fn is_fault(&self, tolerance: f32) -> bool {
        self.max_outside > tolerance
    }
}

fn soup(polys: &[Vec<Vec3>]) -> Vec<Tri> {
    polys
        .iter()
        .flat_map(|p| (2..p.len()).map(|i| [p[0].as_dvec3(), p[i - 1].as_dvec3(), p[i].as_dvec3()]))
        .filter(|t| t.iter().all(|p| p.is_finite()))
        .collect()
}

/// Check render polygons against a proxy made of convex parts.
///
/// # Errors
/// [`ConvexError::EmptyMesh`] without polygons, [`ConvexError::Degenerate`] when no part of the
/// proxy has volume.
pub fn audit_proxy(polys: &[Vec<Vec3>], proxy: &[ConvexProxy]) -> Result<ProxyReport, ConvexError> {
    let tris = soup(polys);
    if tris.is_empty() {
        return Err(ConvexError::EmptyMesh);
    }
    let hulls: Vec<ConvexHull> = proxy
        .iter()
        .filter_map(|p| ConvexHull::from_vec3(&p.points, 0.0, usize::MAX))
        .collect();
    if hulls.is_empty() {
        return Err(ConvexError::Degenerate);
    }
    let tol = 5e-4;
    let nearest_hull = |p: DVec3| {
        let mut best = (f64::INFINITY, 0);
        for (i, h) in hulls.iter().enumerate() {
            // The plane distance is a lower bound and cheap.
            if h.plane_distance(p) < best.0 {
                let d = h.distance_outside(p);
                if d < best.0 {
                    best = (d, i);
                }
            }
            if best.0 <= 0.0 {
                break;
            }
        }
        best
    };
    let (outside, _, outside_at) = if hulls.len() == 1 {
        // Distance to a convex set is largest at a vertex.
        tris.iter()
            .flatten()
            .fold((0.0, 0.0, DVec3::ZERO), |best, &p| {
                let d = hulls[0].distance_outside(p);
                if d > best.0 { (d, d, p) } else { best }
            })
    } else {
        max_over(tris.iter().copied(), tol, 20_000, |t, c| {
            let (v, k) = nearest_hull(c);
            (v, region_bound(t, c, v, |p| hulls[k].distance_outside(p)))
        })
    };
    let tree = TriTree::new(tris);
    // Faces between two touching hulls are not a surface of the proxy.
    let buried = |own: usize, p: &[DVec3]| {
        hulls
            .iter()
            .enumerate()
            .any(|(i, h)| i != own && p.iter().all(|&q| h.plane_distance(q) <= 1e-5))
    };
    let mut gap = (0.0f64, DVec3::ZERO);
    for (i, h) in hulls.iter().enumerate() {
        let r = max_over(
            h.tris.iter().map(|t| t.map(|v| h.points[v as usize])),
            tol,
            20_000,
            |t, c| {
                if hulls.len() > 1 && buried(i, t) {
                    return (0.0, 0.0);
                }
                let (v, k) = tree.nearest(c);
                let elem = tree.tris[k];
                let ub = region_bound(t, c, v, |p| closest_on_triangle(p, elem).distance(p));
                let v = if hulls.len() > 1 && buried(i, &[c]) {
                    0.0
                } else {
                    v
                };
                (v, ub)
            },
        );
        if r.0 > gap.0 {
            gap = (r.0, r.2);
        }
    }
    Ok(ProxyReport {
        max_outside: outside as f32,
        outside_at: outside_at.as_vec3(),
        max_empty_gap: gap.0 as f32,
        gap_at: gap.1.as_vec3(),
        hulls: hulls.len() as u32,
        vertex_count: hulls.iter().map(|h| h.points.len() as u32).sum(),
    })
}

/// Audit every piece of a fracture set (compound proxy when it has one). Pieces whose proxy
/// has no volume give an error entry, which counts as a fault.
#[must_use]
pub fn audit_fracture_set(set: &FractureSet) -> Vec<Result<ProxyReport, ConvexError>> {
    set.pieces
        .par_iter()
        .map(|p| {
            let polys: Vec<Vec<Vec3>> = p.polygons.iter().map(|q| q.verts.clone()).collect();
            audit_proxy(&polys, p.collision_parts())
        })
        .collect()
}

/// Give every piece that one hull does not fit within the limit a compound proxy
/// ([`crate::fracture_asset::FracturePiece::compound`]). Returns how many pieces got one.
///
/// # Errors
/// Bad `params`. A piece without volume keeps its single proxy; [`audit_fracture_set`] names it.
pub fn fit_compounds(set: &mut FractureSet, params: &DecomposeParams) -> Result<u32, ConvexError> {
    params.check()?;
    Ok(set
        .pieces
        .par_iter_mut()
        .map(|p| {
            let mut points = Vec::new();
            let mut tris = Vec::new();
            for q in &p.polygons {
                let base = points.len() as u32;
                let corners: Vec<DVec3> = q.verts.iter().map(|v| v.as_dvec3()).collect();
                points.extend_from_slice(&q.verts);
                tris.extend(
                    triangulate_poly(&corners)
                        .into_iter()
                        .map(|t| t.map(|i| i + base)),
                );
            }
            p.compound = match convex_decompose(&points, &tris, params) {
                Ok((parts, _)) if parts.len() > 1 => parts,
                _ => Vec::new(),
            };
            u32::from(!p.compound.is_empty())
        })
        .sum())
}

// ------------------------------------------------------------------------------------------
// Proxy choice
// ------------------------------------------------------------------------------------------

/// Cheapest proxy that meets an error limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProxyShape {
    Sphere(SphereProxy),
    /// Axis-aligned box.
    Box {
        center: Vec3,
        half: Vec3,
    },
    Hull(ConvexProxy),
    Compound(Vec<ConvexProxy>),
}

/// Try sphere, box, one hull and then a compound; the first with an error of at most
/// `params.max_concavity` wins. The error is the larger of "sticks out" and "empty gap".
/// Call it once per level of detail with a wider limit for far levels.
///
/// # Errors
/// See [`convex_decompose`].
pub fn choose_proxy(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    params: &DecomposeParams,
) -> Result<(ProxyShape, f32), ConvexError> {
    params.check()?;
    let polys: Vec<Vec<Vec3>> = triangles
        .iter()
        .filter_map(|t| {
            t.iter()
                .map(|&i| positions.get(i as usize).copied())
                .collect()
        })
        .collect();
    let tris = soup(&polys);
    let (lo, hi) = tris
        .iter()
        .flatten()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| {
            (l.min(p), h.max(p))
        });
    if tris.is_empty() {
        return Err(ConvexError::EmptyMesh);
    }
    let limit = params.max_concavity;
    let (c, half) = (((lo + hi) * 0.5).as_vec3(), ((hi - lo) * 0.5).as_vec3());
    let error = |proxy: &[ConvexProxy]| {
        audit_proxy(&polys, proxy).map(|r| r.max_outside.max(r.max_empty_gap))
    };
    let r = half.max_element();
    if half.min_element() >= r - limit {
        // A fine sphere of points stands for the ball; its own sag is below 1 %.
        let ball: Vec<Vec3> = (0..400)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / 400.0;
                let a = i as f32 * 2.399_963_1;
                let s = (1.0 - y * y).sqrt();
                c + Vec3::new(a.cos() * s, y, a.sin() * s) * r
            })
            .collect();
        let e = error(&[ConvexProxy::from_points(&ball, 400)])?;
        if e <= limit {
            return Ok((
                ProxyShape::Sphere(SphereProxy {
                    center: c,
                    radius: r,
                }),
                e,
            ));
        }
    }
    if half.min_element() > 0.0 {
        let corners: Vec<Vec3> = (0..8)
            .map(|i| {
                let s = |b: i32| if i & b != 0 { 1.0 } else { -1.0 };
                c + half * Vec3::new(s(1), s(2), s(4))
            })
            .collect();
        let e = error(&[ConvexProxy::from_points(&corners, 8)])?;
        if e <= limit {
            return Ok((ProxyShape::Box { center: c, half }, e));
        }
    }
    let (mut parts, rep) = convex_decompose(positions, triangles, params)?;
    let e = rep.concavity.max(rep.vertex_budget_error);
    Ok(if parts.len() == 1 {
        (ProxyShape::Hull(parts.remove(0)), e)
    } else {
        (ProxyShape::Compound(parts), e)
    })
}

// ------------------------------------------------------------------------------------------
// Geometry operator
// ------------------------------------------------------------------------------------------

/// Corner triples of one planar polygon; concave outlines are handled.
pub(crate) fn triangulate_poly(p: &[DVec3]) -> Vec<[u32; 3]> {
    let n = p.len() as u32;
    if n < 3 {
        return Vec::new();
    }
    let mut normal = DVec3::ZERO;
    for k in 1..p.len() - 1 {
        normal += (p[k] - p[0]).cross(p[k + 1] - p[0]);
    }
    let normal = normal.normalize_or_zero();
    if n == 3 || normal == DVec3::ZERO {
        return (2..n).map(|k| [0, k - 1, k]).collect();
    }
    let u = normal.any_orthonormal_vector();
    let v = normal.cross(u);
    let mut out = Vec::new();
    ear_clip(
        (0..n).collect(),
        &|k| DVec2::new(p[k as usize].dot(u), p[k as usize].dot(v)),
        &mut out,
    );
    out
}

/// Triangles of all polygons of `geo`, grouped by `fracture_piece_id` when asked and present.
fn grouped(geo: &GeoDetail, per_piece: bool) -> BTreeMap<i32, Vec<[u32; 3]>> {
    let ids = match geo.prim_attrs.get("fracture_piece_id") {
        Some(AttrColumn::I32(c)) if per_piece => Some(c),
        _ => None,
    };
    let mut out: BTreeMap<i32, Vec<[u32; 3]>> = BTreeMap::new();
    let mesh = |vs: u32, n: u32, out: &mut Vec<[u32; 3]>| {
        let r = |k: u32| geo.vertex_point_ref((vs + k) as usize);
        let p: Vec<DVec3> = (0..n)
            .map(|k| geo.point_position(r(k) as usize).as_dvec3())
            .collect();
        out.extend(triangulate_poly(&p).into_iter().map(|t| t.map(r)));
    };
    for (pi, prim) in geo.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
            && vert_count >= 3
        {
            let id = ids.map_or(-1, |c| c.get_or_default(pi));
            mesh(vert_start, vert_count, out.entry(id).or_default());
        }
    }
    out
}

/// Replace `src` by its convex parts: closed hull meshes with `hull_id` (I32) per primitive.
/// `fracture_piece_id`, detail attributes and a per-hull `hull_concave` flag (limit missed)
/// are kept. Face and point data have no meaning on hull faces and are dropped.
///
/// # Errors
/// See [`convex_decompose`]. Pieces on one line are skipped unless all of them are.
pub fn convex_decompose_geo(
    src: &GeoDetail,
    params: &DecomposeParams,
) -> Result<(GeoDetail, DecomposeReport), ConvexError> {
    params.check()?;
    let positions: Vec<Vec3> = (0..src.point_count)
        .map(|i| src.point_position(i))
        .collect();
    let groups = grouped(src, params.per_piece);
    if groups.is_empty() {
        return Err(ConvexError::EmptyMesh);
    }
    let results: Vec<_> = groups
        .into_par_iter()
        .map(|(id, tris)| (id, convex_decompose(&positions, &tris, params)))
        .collect();
    let mut out = GeoDetail::new();
    for name in ["hull_id", "hull_concave"] {
        out.ensure_attr(
            AttrDomain::Primitive,
            name,
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
    }
    let mut total = DecomposeReport {
        within_limit: true,
        ..Default::default()
    };
    let mut last_error = None;
    for (piece, res) in results {
        let (hulls, rep) = match res {
            Ok(r) => r,
            Err(e) => {
                total.skipped += 1;
                last_error = Some(e);
                continue;
            }
        };
        for h in &hulls {
            let Some(hull) = ConvexHull::from_vec3(&h.points, 0.0, usize::MAX) else {
                continue;
            };
            let ids: Vec<u32> = hull
                .points
                .iter()
                .map(|p| out.add_point(p.as_vec3()))
                .collect();
            for t in &hull.tris {
                let p =
                    out.add_polygon(&t.map(|i| ids[i as usize]), &[[0.0; 2]; 3], None, 0, false);
                for (name, v) in [
                    ("hull_id", total.hulls as i32),
                    ("hull_concave", i32::from(!rep.within_limit)),
                    ("fracture_piece_id", piece),
                ] {
                    if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut(name) {
                        c.set(p, v);
                    }
                }
            }
            total.hulls += 1;
        }
        total.cuts += rep.cuts;
        total.merges += rep.merges;
        total.skipped += rep.skipped;
        total.concavity = total.concavity.max(rep.concavity);
        total.vertex_budget_error = total.vertex_budget_error.max(rep.vertex_budget_error);
        total.hull_volume += rep.hull_volume;
        total.within_limit &= rep.within_limit;
    }
    if total.hulls == 0 {
        return Err(last_error.unwrap_or(ConvexError::EmptyMesh));
    }
    carry_detail(&mut out, src);
    Ok((out, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fracture_asset::{FractureMaterial, FractureRecipe, box_geo};
    use crate::geo_carry::merge_geo;

    fn b(min: [f32; 3], max: [f32; 3]) -> GeoDetail {
        box_geo(min.into(), max.into())
    }

    fn mesh(geo: &GeoDetail) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let p = (0..geo.point_count)
            .map(|i| geo.point_position(i))
            .collect();
        (p, grouped(geo, false).remove(&-1).unwrap_or_default())
    }

    /// Chair 0.45 x 0.95 x 0.45 m: seat, four legs, back with two posts, top rail and a slat.
    fn chair_boxes() -> Vec<GeoDetail> {
        let mut v = vec![b([0.0, 0.43, 0.0], [0.45, 0.47, 0.45])];
        for x in [0.0, 0.41] {
            for z in [0.0, 0.41] {
                v.push(b([x, 0.0, z], [x + 0.04, 0.43, z + 0.04]));
            }
            v.push(b([x, 0.47, 0.41], [x + 0.04, 0.87, 0.45]));
        }
        v.push(b([0.0, 0.87, 0.41], [0.45, 0.95, 0.45]));
        v.push(b([0.04, 0.62, 0.42], [0.41, 0.68, 0.44]));
        v
    }

    /// One welded, closed chair surface on a voxel-free lattice of its own box planes.
    fn chair_welded() -> GeoDetail {
        lattice_union(&chair_boxes())
    }

    /// Exact union of axis boxes as one closed quad mesh: faces of filled lattice cells.
    fn lattice_union(boxes: &[GeoDetail]) -> GeoDetail {
        let bb: Vec<(Vec3, Vec3)> = boxes.iter().map(GeoDetail::bounding_box).collect();
        let mut g = [Vec::new(), Vec::new(), Vec::new()];
        for a in 0..3 {
            for (l, h) in &bb {
                g[a].extend([l[a], h[a]]);
            }
            g[a].sort_unstable_by(f32::total_cmp);
            g[a].dedup_by(|x, y| (*x - *y).abs() < 1e-5);
        }
        let n = [g[0].len() - 1, g[1].len() - 1, g[2].len() - 1];
        let filled = |i: [i32; 3]| {
            if (0..3).any(|a| i[a] < 0 || i[a] >= n[a] as i32) {
                return false;
            }
            let c = |a: usize| (g[a][i[a] as usize] + g[a][i[a] as usize + 1]) * 0.5;
            let c = Vec3::new(c(0), c(1), c(2));
            bb.iter()
                .any(|(l, h)| c.cmpgt(*l).all() && c.cmplt(*h).all())
        };
        let mut out = GeoDetail::new();
        let mut pts: BTreeMap<[usize; 3], u32> = BTreeMap::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    if !filled([i as i32, j as i32, k as i32]) {
                        continue;
                    }
                    for a in 0..3 {
                        for s in [0usize, 1] {
                            let mut nb = [i as i32, j as i32, k as i32];
                            nb[a] += if s == 1 { 1 } else { -1 };
                            if filled(nb) {
                                continue;
                            }
                            let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                            let mut q: Vec<u32> = [(0, 0), (1, 0), (1, 1), (0, 1)]
                                .iter()
                                .map(|&(du, dv)| {
                                    let mut c = [i, j, k];
                                    c[a] += s;
                                    c[u] += du;
                                    c[v] += dv;
                                    *pts.entry(c).or_insert_with(|| {
                                        out.add_point(Vec3::new(g[0][c[0]], g[1][c[1]], g[2][c[2]]))
                                    })
                                })
                                .collect();
                            if s == 0 {
                                q.reverse();
                            }
                            out.add_polygon(&q, &[[0.0; 2]; 4], None, 3, false);
                        }
                    }
                }
            }
        }
        out
    }

    fn params(c: f32, hulls: u32) -> DecomposeParams {
        DecomposeParams {
            max_concavity: c,
            max_hulls: hulls,
            ..Default::default()
        }
    }

    fn free_ball(hulls: &[ConvexProxy], c: Vec3, r: f64) -> bool {
        hulls.iter().all(|h| {
            ConvexHull::from_vec3(&h.points, 0.0, usize::MAX)
                .unwrap()
                .distance_outside(c.as_dvec3())
                > r
        })
    }

    #[test]
    fn chair_fits_the_limit_and_a_ball_passes_between_the_legs() {
        for (name, geo) in [
            ("welded", chair_welded()),
            (
                "loose boxes",
                merge_geo(&chair_boxes().iter().collect::<Vec<_>>()).0,
            ),
        ] {
            let (p, t) = mesh(&geo);
            let start = std::time::Instant::now();
            let (hulls, rep) = convex_decompose(&p, &t, &params(0.02, 24)).unwrap();
            eprintln!("{name}: {rep:?} in {:?}", start.elapsed());
            assert!(rep.within_limit && rep.concavity <= 0.02, "{name}: {rep:?}");
            assert!(hulls.len() <= 24 && hulls.len() >= 6);
            for i in 0..40 {
                let z = -0.2 + i as f32 * 0.02;
                assert!(
                    free_ball(&hulls, Vec3::new(0.225, 0.2, z), 0.05),
                    "{name} z {z}"
                );
                // Between the slat and the seat too.
                assert!(free_ball(&hulls, Vec3::new(0.225, 0.545, z + 0.1), 0.05));
            }
            // Audit of the whole compound agrees with the promise.
            let polys: Vec<Vec<Vec3>> = t
                .iter()
                .map(|t| t.iter().map(|&i| p[i as usize]).collect())
                .collect();
            let audit = audit_proxy(&polys, &hulls).unwrap();
            assert!(audit.max_outside < 1e-3, "{audit:?}");
            assert!(audit.max_empty_gap <= 0.021, "{audit:?}");
            // One hull is a fault in the other direction: a big empty gap.
            let one = audit_proxy(&polys, &[ConvexProxy::from_points(&p, 64)]).unwrap();
            assert!(one.max_empty_gap > 0.15, "{one:?}");
        }
    }

    #[test]
    fn convex_input_stays_one_hull_and_l_shape_gives_two() {
        let (p, t) = mesh(&b([0.0; 3], [1.0, 2.0, 3.0]));
        let (h, rep) = convex_decompose(&p, &t, &params(0.01, 8)).unwrap();
        assert_eq!((h.len(), rep.cuts, rep.concavity), (1, 0, 0.0));
        assert!((rep.hull_volume - 6.0).abs() < 1e-4);
        let l = lattice_union(&[b([0.0; 3], [2.0, 1.0, 1.0]), b([0.0; 3], [1.0, 2.0, 1.0])]);
        let (p, t) = mesh(&l);
        let (h, rep) = convex_decompose(&p, &t, &params(0.01, 8)).unwrap();
        assert_eq!(h.len(), 2, "{rep:?}");
        assert!((rep.hull_volume - 3.0).abs() < 1e-3);
        // Rotated: found from its own faces, not from the axes.
        let q = bevy_math::Quat::from_euler(bevy_math::EulerRot::XYZ, 0.4, 0.7, 0.2);
        let r: Vec<Vec3> = p.iter().map(|v| q * *v).collect();
        let (h, rep) = convex_decompose(&r, &t, &params(0.01, 8)).unwrap();
        assert_eq!(h.len(), 2, "{rep:?}");
        assert!((rep.hull_volume - 3.0).abs() < 1e-3);
    }

    /// Square tube along y: cut faces are rings, so holes in caps must work.
    #[test]
    fn tube_and_thin_pane_with_hole_stay_open() {
        let tube = |t: f32, h: f32| {
            let o = 1.0;
            lattice_union(&[
                b([0.0, 0.0, 0.0], [o, h, t]),
                b([0.0, 0.0, o - t], [o, h, o]),
                b([0.0, 0.0, 0.0], [t, h, o]),
                b([o - t, 0.0, 0.0], [o, h, o]),
            ])
        };
        for (geo, r) in [(tube(0.1, 2.0), 0.35), (tube(0.4, 0.006), 0.08)] {
            let (p, t) = mesh(&geo);
            let (h, rep) = convex_decompose(&p, &t, &params(0.02, 16)).unwrap();
            assert!(rep.within_limit, "{rep:?}");
            assert!(h.len() == 4, "{rep:?}");
            assert!(free_ball(&h, Vec3::new(0.5, 0.003, 0.5), r));
        }
    }

    #[test]
    fn curved_bowl_reaches_the_limit_and_budget_is_reported() {
        // Half shell of a sphere, radius 1 outside and 0.8 inside.
        let (nu, nv) = (16u32, 6u32);
        let mut p = Vec::new();
        for r in [1.0f32, 0.8] {
            for j in 0..=nv {
                let a = j as f32 / nv as f32 * std::f32::consts::FRAC_PI_2;
                for i in 0..nu {
                    let f = i as f32 / nu as f32 * std::f32::consts::TAU;
                    let s = a.sin();
                    p.push(Vec3::new(f.cos() * s, -a.cos(), f.sin() * s) * r);
                }
            }
        }
        let layer = (nv + 1) * nu;
        let mut t = Vec::new();
        for l in 0..2u32 {
            for j in 0..nv {
                for i in 0..nu {
                    let (k, m) = (l * layer + j * nu, (i + 1) % nu);
                    let q = [k + i, k + m, k + nu + m, k + nu + i];
                    let mut two = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]];
                    if l == 1 {
                        two.iter_mut().for_each(|t| t.swap(1, 2));
                    }
                    t.extend(two);
                }
            }
        }
        for i in 0..nu {
            let (m, o) = ((i + 1) % nu, nv * nu);
            let q = [o + i, o + m, layer + o + m, layer + o + i];
            t.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        }
        let (h, rep) = convex_decompose(&p, &t, &params(0.1, 64)).unwrap();
        eprintln!("bowl: {rep:?}");
        assert!(rep.within_limit, "{rep:?}");
        assert!(free_ball(&h, Vec3::new(0.0, -0.3, 0.0), 0.35));
        let (h, rep) = convex_decompose(&p, &t, &params(0.1, 3)).unwrap();
        assert_eq!(h.len(), 3);
        assert!(!rep.within_limit && rep.concavity > 0.1);
        // Same input, same answer.
        assert_eq!(convex_decompose(&p, &t, &params(0.1, 3)).unwrap().0, h);
    }

    #[test]
    fn bad_input_gives_errors_with_a_fix() {
        let (p, t) = mesh(&b([0.0; 3], [1.0; 3]));
        let e = convex_decompose(&p, &t, &params(0.0, 4)).unwrap_err();
        assert!(e.to_string().contains("0.02"), "{e}");
        assert!(convex_decompose(&p, &t, &params(f32::NAN, 4)).is_err());
        assert!(convex_decompose(&p, &t, &params(0.1, 0)).is_err());
        assert_eq!(
            convex_decompose(&[], &[], &params(0.1, 4)).unwrap_err(),
            ConvexError::EmptyMesh
        );
        let nan = vec![Vec3::NAN; 8];
        assert_eq!(
            convex_decompose(&nan, &t, &params(0.1, 4)).unwrap_err(),
            ConvexError::EmptyMesh
        );
        let line: Vec<Vec3> = (0..3).map(|i| Vec3::X * i as f32).collect();
        assert_eq!(
            convex_decompose(&line, &[[0, 1, 2]], &params(0.1, 4)).unwrap_err(),
            ConvexError::Degenerate
        );
        // A flat quad gets a thickness; an out of range index is ignored.
        let quad = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
        let (h, _) =
            convex_decompose(&quad, &[[0, 1, 2], [0, 2, 3], [0, 9, 1]], &params(0.1, 4)).unwrap();
        assert_eq!(h[0].points.len(), 8);
    }

    #[test]
    fn audit_has_no_false_flags_on_1000_cells_and_finds_every_planted_fault() {
        let geo = b([0.0; 3], [2.0, 2.0, 2.0]);
        let mut cells = 0;
        let mut planted = 0;
        for seed in 0..40 {
            let recipe = FractureRecipe {
                max_proxy_points: 64,
                ..FractureRecipe::new(
                    seed,
                    FractureMaterial::Concrete {
                        clusters: 13,
                        per_cluster: 2,
                        cluster_radius: 0.15,
                    },
                    seed,
                )
            };
            let mut set = FractureSet::build(&geo, &recipe);
            for r in audit_fracture_set(&set) {
                let r = r.unwrap();
                assert!(!r.is_fault(0.01), "false flag: {r:?}");
                cells += 1;
            }
            // Fault: pull the supporting vertex of one direction 3 cm or more inward.
            let mut faulty = Vec::new();
            for (i, p) in set
                .pieces
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| i % 3 == 0)
            {
                let (l, h) = (p.collider.aabb_min, p.collider.aabb_max);
                if (h - l).x > 0.1 {
                    let cut = h.x - 0.03;
                    for q in &mut p.collider.points {
                        q.x = q.x.min(cut);
                    }
                    faulty.push(i);
                }
            }
            for (i, r) in audit_fracture_set(&set).into_iter().enumerate() {
                let r = r.unwrap();
                assert_eq!(r.is_fault(0.01), faulty.contains(&i), "piece {i}: {r:?}");
                if r.is_fault(0.01) {
                    assert!((r.max_outside - 0.03).abs() < 2e-3, "{r:?}");
                }
            }
            planted += faulty.len();
        }
        eprintln!("{cells} cells, {planted} planted faults");
        assert!(cells >= 1000 && planted > 200);
    }

    #[test]
    fn proxy_choice_takes_the_cheapest_that_fits() {
        let (mut p, mut t) = (Vec::new(), Vec::new());
        for j in 0..=24u32 {
            for i in 0..48u32 {
                let (a, f) = (j as f32 / 24.0 * 3.141_592_7, i as f32 / 24.0 * 3.141_592_7);
                p.push(Vec3::new(a.sin() * f.cos(), a.cos(), a.sin() * f.sin()) * 0.5);
                if j < 24 {
                    let (k, m) = (j * 48, (i + 1) % 48);
                    t.push([k + i, k + m, k + 48 + m]);
                    t.push([k + i, k + 48 + m, k + 48 + i]);
                }
            }
        }
        assert!(matches!(
            choose_proxy(&p, &t, &params(0.03, 8)).unwrap().0,
            ProxyShape::Sphere(_)
        ));
        let (p, t) = mesh(&b([0.0; 3], [1.0, 2.0, 3.0]));
        let (s, e) = choose_proxy(&p, &t, &params(0.01, 8)).unwrap();
        assert!(matches!(s, ProxyShape::Box { .. }) && e < 1e-3);
        let (p, t) = mesh(&chair_welded());
        let near = choose_proxy(&p, &t, &params(0.02, 24)).unwrap().0;
        let far = choose_proxy(&p, &t, &params(0.6, 24)).unwrap().0;
        assert!(matches!(near, ProxyShape::Compound(_)));
        assert!(matches!(
            far,
            ProxyShape::Box { .. } | ProxyShape::Sphere(_)
        ));
        // Spheres stay inside and fill a good share of a cube.
        let (p, t) = mesh(&b([0.0; 3], [1.0; 3]));
        let s = sphere_pack(&p, &t, 16, 60).unwrap();
        assert!(s.len() <= 60 && s[0].radius > 0.45);
        for q in &s {
            let c = q.center;
            let room = c.min_element().min((Vec3::ONE - c).min_element());
            assert!(q.radius <= room + 1e-5);
        }
    }

    #[test]
    fn operator_keeps_piece_ids_and_detail_and_repeats_exactly() {
        let mut geo = chair_welded();
        geo.ensure_attr(
            AttrDomain::Detail,
            "author",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        let half = geo.prim_count / 2;
        if let Some(AttrColumn::I32(c)) = geo.prim_attrs.get_mut("fracture_piece_id") {
            for i in 0..geo.prim_count {
                c.set(i, if i < half { 4 } else { 9 });
            }
        }
        let (a, rep) = convex_decompose_geo(&geo, &params(0.05, 24)).unwrap();
        assert!(rep.hulls >= 2);
        let ids: std::collections::BTreeSet<i32> = match &a.prim_attrs["fracture_piece_id"] {
            AttrColumn::I32(c) => c.iter().collect(),
            _ => panic!(),
        };
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), [4, 9]);
        assert!(a.detail_attrs.contains_key("author"));
        assert!(a.prim_attrs.contains_key("hull_id"));
        let (c, _) = convex_decompose_geo(&geo, &params(0.05, 24)).unwrap();
        assert_eq!(a, c);
        assert!(convex_decompose_geo(&GeoDetail::new(), &params(0.05, 2)).is_err());
    }

    #[test]
    fn concave_pieces_get_a_compound_and_convex_ones_do_not() {
        let geo = lattice_union(&[b([0.0; 3], [2.0, 1.0, 1.0]), b([0.0; 3], [1.0, 2.0, 1.0])]);
        let recipe = FractureRecipe::new(1, FractureMaterial::concrete(), 1);
        // One piece keeps the inner corner, the other is the plain end of an arm.
        let sites = [Vec3::new(0.5, 0.5, 0.5), Vec3::new(2.5, 0.5, 0.5)];
        let mut set = FractureSet::build_with_sites(&geo, &recipe, &sites);
        assert_eq!(set.pieces.len(), 2);
        let gap = |s: &FractureSet| {
            audit_fracture_set(s)
                .into_iter()
                .map(|r| r.unwrap().max_empty_gap)
                .fold(0.0, f32::max)
        };
        assert!(gap(&set) > 0.2);
        assert_eq!(fit_compounds(&mut set, &params(0.02, 8)).unwrap(), 1);
        assert!(gap(&set) < 0.021, "{}", gap(&set));
        assert!(
            audit_fracture_set(&set)
                .iter()
                .all(|r| !r.as_ref().unwrap().is_fault(0.01))
        );
    }

    /// `cargo test --release -- --ignored --nocapture chair_timing`
    #[test]
    #[ignore = "timing, run in release"]
    fn chair_timing() {
        let (p, t) = mesh(&chair_welded());
        let start = std::time::Instant::now();
        let (h, rep) = convex_decompose(&p, &t, &params(0.02, 24)).unwrap();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "chair {} tris: {} hulls, {ms:.1} ms, {rep:?}",
            t.len(),
            h.len()
        );
        assert!(ms < 500.0);
    }
}
