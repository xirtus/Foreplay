// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Automatic UV seams.
//!
//! Every polygon starts as its own chart. Neighbouring charts are glued
//! together, cheapest pair first, where the cost asks for round charts whose
//! remaining seams sit on sharp and concave edges (the goals of Sander et al.
//! 2003 and of Julius, Kraevoy, Sheffer, *D-Charts*, 2005). Three rules make
//! the result usable:
//!
//! * **Charts are discs by construction.** Two charts are glued along one
//!   connected run of edges. A tube or a torus therefore keeps the seams it
//!   needs without a separate cutting step.
//! * **A chart has a curvature budget.** A point inside a chart cannot be
//!   flattened without stretch if the angles around it do not add up to 360
//!   degrees (Gauss-Bonnet). The missing angles inside a chart stay under
//!   [`AutoSeamParams::curvature_budget`].
//! * **Proof by doing.** The charts are flattened. A chart that stretches,
//!   flips or overlaps is taken apart and glued again under a smaller budget.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::f64::consts::{PI, TAU};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::uv_quality::{UvQuality, measure};
use crate::uv_seams::{
    StableEdgeId, UvFlattenOptions, UvFlattenResult, UvSeamError, UvSeamGraph, UvSeamMesh,
    flatten_seam_graph,
};

/// Settings of the seam search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoSeamParams {
    /// Edges that turn by more than this are always seams (degrees). 180
    /// turns the rule off.
    pub hard_angle_deg: f32,
    /// Curvature one chart may hold, in steradians. A closed ball has 12.57.
    /// Smaller values give more charts with less stretch.
    pub curvature_budget: f32,
    /// A chart is cut again unless this part of its area has a stretch in
    /// 0.8..1.25.
    pub min_good_area: f32,
}

impl Default for AutoSeamParams {
    fn default() -> Self {
        Self {
            hard_angle_deg: 66.0,
            curvature_budget: 3.0,
            min_good_area: 0.97,
        }
    }
}

/// Wishes of the caller, by stable point id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeamConstraints {
    pub must_cut: BTreeSet<StableEdgeId>,
    pub never_cut: BTreeSet<StableEdgeId>,
    /// Per point, 0 or more: how visible it is. Seams avoid high values.
    pub visibility: Vec<f32>,
}

/// Seams with the charts they give.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoSeams {
    pub graph: UvSeamGraph,
    pub flat: UvFlattenResult,
    /// Metres of seam. The open border of the mesh does not count.
    pub seam_length_m: f64,
    /// Charts that were taken apart because the first cut was not good.
    pub recut: u32,
    /// `never_cut` edges that had to be cut.
    pub never_cut_broken: u32,
}

/// Points with more missing angle than this never lie inside a chart.
const POINT_LIMIT: f64 = 0.9;
/// A common border shorter than this part of the narrower chart's width does
/// not join two charts. The width of a strip is twice its area over its
/// outline.
const NECK: f64 = 0.4;
const ROUNDS: i32 = 7;

struct Edge {
    id: StableEdgeId,
    /// Half-edges `3 * triangle + corner`.
    half: [usize; 2],
    len: f64,
    /// 0 = flat and hidden (glue early) .. about 1.5 = sharp and concave.
    keep_cut: f64,
    glueable: bool,
    diagonal: bool,
    never_cut: bool,
}

fn next(h: usize) -> usize {
    h / 3 * 3 + (h % 3 + 1) % 3
}

struct Topology {
    edges: Vec<Edge>,
    /// Edges around each point.
    around: Vec<Vec<u32>>,
    corner_point: Vec<u32>,
    corner_angle: Vec<f64>,
    tri_area: Vec<f64>,
    tri_edges: Vec<Vec<u32>>,
    border_len: Vec<f64>,
}

impl Topology {
    fn new(
        mesh: &UvSeamMesh,
        poly: &[u32],
        want: &SeamConstraints,
        params: &AutoSeamParams,
    ) -> Self {
        let p = |v: u32| mesh.positions[v as usize].map(f64::from);
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let n = mesh.triangles.len();
        let mut corner_angle = Vec::with_capacity(3 * n);
        let mut normal = Vec::with_capacity(n);
        let mut tri_area = Vec::with_capacity(n);
        let mut half: Vec<([u32; 2], usize)> = Vec::with_capacity(3 * n);
        // Polygon normals: a bent quad should not look sharp at its rim.
        let polys = poly.iter().max().map_or(0, |m| *m as usize + 1);
        let mut poly_normal = vec![[0.0f64; 3]; polys];
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let q = tri.map(p);
            let m = cross(sub(q[1], q[0]), sub(q[2], q[0]));
            tri_area.push(0.5 * dot(m, m).sqrt());
            for k in 0..3 {
                poly_normal[poly[t] as usize][k] += m[k];
                let (a, b) = (sub(q[(k + 1) % 3], q[k]), sub(q[(k + 2) % 3], q[k]));
                let c = cross(a, b);
                corner_angle.push(dot(c, c).sqrt().atan2(dot(a, b)));
                let (x, y) = (tri[k], tri[(k + 1) % 3]);
                half.push(([x.min(y), x.max(y)], 3 * t + k));
            }
        }
        for t in 0..n {
            let m = poly_normal[poly[t] as usize];
            let l = dot(m, m).sqrt();
            normal.push(if l > 0.0 { m.map(|x| x / l) } else { [0.0; 3] });
        }
        half.sort_unstable();
        let hard = f64::from(params.hard_angle_deg).to_radians();
        let vis = |v: u32| {
            let w = want.visibility.get(v as usize).copied().unwrap_or(0.0);
            if w.is_finite() {
                f64::from(w.max(0.0))
            } else {
                0.0
            }
        };
        let mut edges = Vec::with_capacity(half.len() / 2);
        let mut around = vec![Vec::new(); mesh.positions.len()];
        let mut tri_edges = vec![Vec::new(); n];
        let mut border_len = vec![0.0; n];
        for run in half.chunk_by(|a, b| a.0 == b.0) {
            let [a, b] = run[0].0;
            let e = sub(p(b), p(a));
            let len = dot(e, e).sqrt();
            if run.len() != 2 {
                for (_, h) in run {
                    border_len[h / 3] += len;
                }
                continue;
            }
            let (h, g) = (run[0].1, run[1].1);
            let (t, u) = (h / 3, g / 3);
            let diagonal = poly[t] == poly[u];
            let opposed = mesh.triangles[t][h % 3] != mesh.triangles[u][g % 3];
            let (nt, nu) = (normal[t], normal[u]);
            let c = cross(nt, nu);
            let mut angle = dot(c, c).sqrt().atan2(dot(nt, nu));
            if dot(nt, nt) == 0.0 || dot(nu, nu) == 0.0 {
                angle = 0.0;
            }
            let apex = p(mesh.triangles[u][(g % 3 + 2) % 3]);
            let concave = dot(sub(apex, p(a)), nt) > 0.0;
            let id = StableEdgeId::new(mesh.point_ids[a as usize], mesh.point_ids[b as usize]);
            let never_cut = want.never_cut.contains(&id);
            let index = edges.len() as u32;
            for v in [a, b] {
                around[v as usize].push(index);
            }
            tri_edges[t].push(index);
            tri_edges[u].push(index);
            edges.push(Edge {
                id,
                half: [h, g],
                len,
                keep_cut: angle / PI * if concave { 1.5 } else { 1.0 }
                    / (1.0 + 0.5 * (vis(a) + vis(b))),
                glueable: opposed
                    && (diagonal || never_cut || angle <= hard + 1e-6)
                    && !want.must_cut.contains(&id),
                diagonal,
                never_cut,
            });
        }
        Self {
            edges,
            around,
            corner_point: mesh.triangles.iter().flatten().copied().collect(),
            corner_angle,
            tri_area,
            tri_edges,
            border_len,
        }
    }
}

#[derive(Clone, Default)]
struct Patch {
    area: f64,
    outline: f64,
    curvature: f64,
    curvature_abs: f64,
    version: u32,
    near: BTreeSet<u32>,
}

#[derive(Default)]
struct Shared {
    len: f64,
    keep_cut: f64,
    never_cut: bool,
    edges: Vec<u32>,
}

/// Gluing state. Corner classes are the points of the cut surface.
struct Gluer<'a> {
    topo: &'a Topology,
    glued: Vec<bool>,
    corner: Vec<u32>,
    angle: Vec<f64>,
    /// Patch of each polygon, as a union-find.
    patch_of: Vec<u32>,
}

struct Limits {
    budget: f64,
    max_area: f64,
}

impl Limits {
    fn holds(&self, signed: f64, abs: f64) -> bool {
        signed.abs() + 0.25 * abs <= self.budget
    }
}

fn root(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

impl Gluer<'_> {
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (root(&mut self.corner, a), root(&mut self.corner, b));
        if a != b {
            let (lo, hi) = (a.min(b), a.max(b));
            self.corner[hi] = lo as u32;
            self.angle[lo] += self.angle[hi];
        }
    }
    fn glue(&mut self, e: u32) {
        let [h, g] = self.topo.edges[e as usize].half;
        self.join(h, next(g));
        self.join(next(h), g);
        self.glued[e as usize] = true;
    }

    /// Glues the polygons of `tris` into charts.
    fn run(&mut self, tris: &[usize], poly: &[u32], limits: &Limits) {
        let topo = self.topo;
        for &t in tris {
            for k in 0..3 {
                self.corner[3 * t + k] = (3 * t + k) as u32;
                self.angle[3 * t + k] = topo.corner_angle[3 * t + k];
            }
            self.patch_of[poly[t] as usize] = poly[t];
            for &e in &topo.tri_edges[t] {
                self.glued[e as usize] = false;
            }
        }
        if limits.budget < 0.0 {
            return;
        }
        let inside: BTreeSet<usize> = if tris.len() == topo.tri_area.len() {
            BTreeSet::new()
        } else {
            tris.iter().copied().collect()
        };
        let all = inside.is_empty();
        let mut patches: HashMap<u32, Patch> = HashMap::new();
        let mut shared: HashMap<(u32, u32), Shared> = HashMap::new();
        let mut total = 0.0;
        for &t in tris {
            total += topo.tri_area[t];
            let p = patches.entry(poly[t]).or_default();
            p.area += topo.tri_area[t];
            p.outline += topo.border_len[t];
            for &e in &topo.tri_edges[t] {
                let edge = &topo.edges[e as usize];
                if edge.diagonal {
                    if edge.half[0] / 3 == t && edge.glueable {
                        self.glue(e);
                    }
                    continue;
                }
                p.outline += edge.len;
                let (a, b) = (edge.half[0] / 3, edge.half[1] / 3);
                if t != a || !edge.glueable || !(all || inside.contains(&b)) {
                    continue;
                }
                let key = (poly[a].min(poly[b]), poly[a].max(poly[b]));
                let s = shared.entry(key).or_default();
                s.len += edge.len;
                s.keep_cut += edge.len * edge.keep_cut;
                s.never_cut |= edge.never_cut;
                s.edges.push(e);
            }
        }
        let mut keys: Vec<(u32, u32)> = shared.keys().copied().collect();
        keys.sort_unstable();
        for (a, b) in &keys {
            for (x, y) in [(a, b), (b, a)] {
                if let Some(p) = patches.get_mut(x) {
                    p.near.insert(*y);
                }
            }
        }
        // Rounded, so that equal shapes at different places take equal turns.
        let cost = |a: &Patch, b: &Patch, s: &Shared| {
            if s.never_cut {
                return 0;
            }
            let area = (a.area + b.area).max(1e-300);
            let outline = (a.outline + b.outline - 2.0 * s.len).max(0.0);
            let round = outline / (4.0 * PI * area).sqrt();
            let sharp = 1.0 + 4.0 * s.keep_cut / s.len.max(1e-300);
            let size = (area / total.max(1e-300)).clamp(1e-12, 1.0).powf(0.2);
            (round * sharp * size * 1e4).round().min(1e15) as u64
        };
        let mut heap = BinaryHeap::new();
        for k in keys {
            let c = cost(&patches[&k.0], &patches[&k.1], &shared[&k]);
            heap.push(Reverse((c, k.0, k.1, 0, 0)));
        }
        let width = |p: &Patch| 2.0 * p.area / p.outline.max(1e-300);
        while let Some(Reverse((_, a, b, va, vb))) = heap.pop() {
            let (Some(pa), Some(pb)) = (patches.get(&a), patches.get(&b)) else {
                continue;
            };
            if pa.version != va || pb.version != vb {
                continue;
            }
            let s = &shared[&(a, b)];
            if pa.area + pb.area > limits.max_area && !s.never_cut {
                continue;
            }
            let Some((run, k, kabs, len)) = self.best_run(s, a, poly) else {
                continue;
            };
            let (k, kabs) = (
                pa.curvature + pb.curvature + k,
                pa.curvature_abs + pb.curvature_abs + kabs,
            );
            if !s.never_cut && (!limits.holds(k, kabs) || len < NECK * width(pa).min(width(pb))) {
                continue;
            }
            // Keep the patch with more neighbours, move the other into it.
            let (into, from) = if pa.near.len() >= pb.near.len() {
                (a, b)
            } else {
                (b, a)
            };
            let Some(gone) = patches.remove(&from) else {
                continue;
            };
            let Some(keep) = patches.get_mut(&into) else {
                continue;
            };
            keep.area += gone.area;
            keep.outline += gone.outline - 2.0 * len;
            keep.curvature = k;
            keep.curvature_abs = kabs;
            keep.version += 1;
            keep.near.remove(&from);
            shared.remove(&(a, b));
            for e in &run {
                self.glue(*e);
            }
            self.patch_of[from as usize] = into;
            let near: Vec<u32> = gone.near.into_iter().filter(|n| *n != into).collect();
            for n in &near {
                let Some(moved) = shared.remove(&(from.min(*n), from.max(*n))) else {
                    continue;
                };
                let to = shared.entry((into.min(*n), into.max(*n))).or_default();
                to.len += moved.len;
                to.keep_cut += moved.keep_cut;
                to.never_cut |= moved.never_cut;
                to.edges.extend(moved.edges);
                if let Some(p) = patches.get_mut(n) {
                    p.near.remove(&from);
                    p.near.insert(into);
                }
            }
            if let Some(keep) = patches.get_mut(&into) {
                keep.near.extend(near);
                self.zip(&run, into, keep, poly, limits);
            }
            let keep = &patches[&into];
            for n in &keep.near {
                let key = (into.min(*n), into.max(*n));
                let (x, y) = (&patches[&key.0], &patches[&key.1]);
                heap.push(Reverse((
                    cost(x, y, &shared[&key]),
                    key.0,
                    key.1,
                    x.version,
                    y.version,
                )));
            }
        }
    }

    /// The longest run of common edges that can be glued without making a
    /// hole: `(edges, curvature, |curvature|, length)`.
    fn best_run(&mut self, s: &Shared, a: u32, poly: &[u32]) -> Option<(Vec<u32>, f64, f64, f64)> {
        let topo = self.topo;
        let mut ends: Vec<((usize, usize), usize)> = Vec::with_capacity(2 * s.edges.len());
        for (i, &e) in s.edges.iter().enumerate() {
            let [mut h, mut g] = topo.edges[e as usize].half;
            if root(&mut self.patch_of, poly[h / 3] as usize) != a as usize {
                std::mem::swap(&mut h, &mut g);
            }
            for (x, y) in [(h, next(g)), (next(h), g)] {
                let key = (root(&mut self.corner, x), root(&mut self.corner, y));
                ends.push((key, i));
            }
        }
        ends.sort_unstable();
        // Links between consecutive edges, with the missing angle there.
        let mut links: Vec<Vec<(usize, f64)>> = vec![Vec::new(); s.edges.len()];
        for run in ends.chunk_by(|x, y| x.0 == y.0) {
            if let [((x, y), i), (_, j)] = run {
                let missing = TAU - self.angle[*x] - self.angle[*y];
                if i != j && missing.abs() <= POINT_LIMIT {
                    links[*i].push((*j, missing));
                    links[*j].push((*i, missing));
                }
            }
        }
        let mut seen = vec![false; s.edges.len()];
        let mut best: Option<(Vec<u32>, f64, f64, f64)> = None;
        // Open runs start at an end; what is left are closed loops, which are
        // opened at the edge that is best kept as a seam.
        let mut starts: Vec<usize> = (0..s.edges.len()).filter(|i| links[*i].len() < 2).collect();
        let open = starts.len();
        let mut rest: Vec<usize> = (0..s.edges.len())
            .filter(|i| links[*i].len() == 2)
            .collect();
        rest.sort_by(|x, y| {
            let k = |i: &usize| topo.edges[s.edges[*i] as usize].keep_cut;
            k(y).total_cmp(&k(x)).then(x.cmp(y))
        });
        starts.extend(rest);
        for (n, start) in starts.into_iter().enumerate() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let (mut run, mut k, mut kabs, mut len) = (Vec::new(), 0.0, 0.0, 0.0);
            let mut at = start;
            if n < open {
                run.push(s.edges[at]);
                len += topo.edges[s.edges[at] as usize].len;
            } else {
                match links[start].first() {
                    Some((first, _)) if !seen[*first] => {
                        at = *first;
                        seen[at] = true;
                        run.push(s.edges[at]);
                        len += topo.edges[s.edges[at] as usize].len;
                    }
                    _ => continue,
                }
            }
            while let Some((to, missing)) = links[at].iter().find(|l| !seen[l.0]).copied() {
                seen[to] = true;
                run.push(s.edges[to]);
                k += missing;
                kabs += missing.abs();
                len += topo.edges[s.edges[to] as usize].len;
                at = to;
            }
            if best.as_ref().is_none_or(|b| len > b.3) {
                best = Some((run, k, kabs, len));
            }
        }
        best
    }

    /// Closes slits that start at a point both of whose sides are now one.
    fn zip(&mut self, run: &[u32], patch: u32, p: &mut Patch, poly: &[u32], limits: &Limits) {
        let topo = self.topo;
        let mut todo: Vec<u32> = run
            .iter()
            .flat_map(|e| topo.edges[*e as usize].half)
            .map(|h| topo.corner_point[h])
            .collect();
        todo.sort_unstable();
        todo.dedup();
        while let Some(v) = todo.pop() {
            for &e in &topo.around[v as usize] {
                let edge = &topo.edges[e as usize];
                let [h, g] = edge.half;
                if self.glued[e as usize]
                    || !edge.glueable
                    || root(&mut self.patch_of, poly[h / 3] as usize) != patch as usize
                    || root(&mut self.patch_of, poly[g / 3] as usize) != patch as usize
                {
                    continue;
                }
                let r = [h, next(g), next(h), g].map(|c| root(&mut self.corner, c));
                let at = match (r[0] == r[1], r[2] == r[3]) {
                    (true, false) => r[0],
                    (false, true) => r[2],
                    _ => continue,
                };
                let missing = TAU - self.angle[at];
                let (k, kabs) = (p.curvature + missing, p.curvature_abs + missing.abs());
                if missing.abs() > POINT_LIMIT || !limits.holds(k, kabs) {
                    continue;
                }
                self.glue(e);
                p.curvature = k;
                p.curvature_abs = kabs;
                p.outline -= 2.0 * edge.len;
                todo.push(topo.corner_point[h]);
                todo.push(topo.corner_point[g]);
            }
        }
    }
}

fn is_good(q: &UvQuality, params: &AutoSeamParams) -> bool {
    q.flipped == 0
        && q.overlap <= 1e-6
        && q.good_area_fraction >= f64::from(params.min_good_area)
        && q.angle_mean <= 1.6
}

/// Quality of every chart, by chart id.
pub(crate) fn chart_quality(
    mesh: &UvSeamMesh,
    flat: &UvFlattenResult,
) -> Vec<(u32, Vec<usize>, UvQuality)> {
    let mut members: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (t, c) in flat.face_chart.iter().enumerate() {
        members.entry(*c).or_default().push(t);
    }
    let members: Vec<_> = members.into_iter().collect();
    members
        .into_par_iter()
        .map(|(id, tris)| {
            let world: Vec<_> = tris
                .iter()
                .map(|t| mesh.triangles[*t].map(|v| mesh.positions[v as usize].map(f64::from)))
                .collect();
            let uv: Vec<_> = tris
                .iter()
                .map(|t| [0, 1, 2].map(|k| flat.corner_uvs_m[3 * t + k].map(f64::from)))
                .collect();
            let q = measure(&world, &uv);
            (id, tris, q)
        })
        .collect()
}

/// Finds seams for `mesh`. `poly[t]` is the polygon that triangle `t` belongs
/// to; seams follow polygon edges only.
pub fn propose_seams(
    mesh: &UvSeamMesh,
    poly: &[u32],
    want: &SeamConstraints,
    params: &AutoSeamParams,
    options: &UvFlattenOptions,
) -> Result<AutoSeams, UvSeamError> {
    if poly.len() != mesh.triangles.len() {
        return Err(UvSeamError::BadMesh);
    }
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for &v in tri {
            if v as usize >= mesh.positions.len() || mesh.point_ids.len() != mesh.positions.len() {
                return Err(UvSeamError::IndexOutOfBounds {
                    triangle: t,
                    vertex: v,
                });
            }
        }
    }
    let topo = Topology::new(mesh, poly, want, params);
    let corners = 3 * mesh.triangles.len();
    let polys = poly.iter().max().map_or(0, |m| *m as usize + 1);
    let mut gluer = Gluer {
        topo: &topo,
        glued: vec![false; topo.edges.len()],
        corner: (0..corners as u32).collect(),
        angle: topo.corner_angle.clone(),
        patch_of: (0..polys as u32).collect(),
    };
    let all: Vec<usize> = (0..mesh.triangles.len()).collect();
    let budget = f64::from(params.curvature_budget).max(0.0);
    gluer.run(
        &all,
        poly,
        &Limits {
            budget,
            max_area: f64::INFINITY,
        },
    );
    let graph_of = |glued: &[bool]| UvSeamGraph {
        seams: topo
            .edges
            .iter()
            .zip(glued)
            .filter(|(_, g)| !**g)
            .map(|(e, _)| e.id)
            .collect(),
        pins: Vec::new(),
    };
    let mut graph = graph_of(&gluer.glued);
    let mut flat = flatten_seam_graph(mesh, &graph, None, options)?;
    let mut recut = 0;
    for round in 1..=ROUNDS {
        let mut any = false;
        for (_, tris, q) in chart_quality(mesh, &flat) {
            let single = tris.iter().all(|t| poly[*t] == poly[tris[0]]);
            if is_good(&q, params) || (single && (q.flipped == 0 || round < ROUNDS)) {
                continue;
            }
            any = true;
            recut += 1;
            let area: f64 = tris.iter().map(|t| topo.tri_area[*t]).sum();
            let limits = Limits {
                budget: match round {
                    ROUNDS => -1.0,
                    _ if round == ROUNDS - 1 => 0.0,
                    _ => budget * 0.5f64.powi(round),
                },
                max_area: if round == ROUNDS - 1 { 0.0 } else { 0.7 * area },
            };
            gluer.run(&tris, poly, &limits);
        }
        if !any {
            break;
        }
        graph = graph_of(&gluer.glued);
        flat = flatten_seam_graph(mesh, &graph, Some(&flat.charts), options)?;
    }

    // A slit whose two sides landed on each other is no seam at all: drop it.
    let exact: BTreeSet<u32> = flat
        .charts
        .charts
        .iter()
        .filter(|c| c.distortion.angle_max < 1.001 && c.distortion.area_max < 1.001)
        .map(|c| c.id)
        .collect();
    let mut closed = false;
    for (i, e) in topo.edges.iter().enumerate() {
        let [h, g] = e.half;
        let chart = flat.face_chart[h / 3];
        if gluer.glued[i]
            || !e.glueable
            || chart != flat.face_chart[g / 3]
            || !exact.contains(&chart)
        {
            continue;
        }
        let near = |a: usize, b: usize| {
            let (p, q) = (flat.corner_uvs_m[a], flat.corner_uvs_m[b]);
            f64::from((p[0] - q[0]).abs().max((p[1] - q[1]).abs())) <= 1e-4 * e.len
        };
        if near(h, next(g)) && near(next(h), g) {
            gluer.glued[i] = true;
            closed = true;
        }
    }
    if closed {
        let better = graph_of(&gluer.glued);
        let r = flatten_seam_graph(mesh, &better, Some(&flat.charts), options)?;
        let sound = r
            .charts
            .charts
            .iter()
            .all(|c| !exact.contains(&c.id) || c.distortion.angle_max < 1.001);
        if sound {
            graph = better;
            flat = r;
        }
    }
    // Start the ids again from zero: they name charts, not rounds.
    let remap: BTreeMap<u32, u32> = flat
        .charts
        .charts
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id, i as u32))
        .collect();
    for c in &mut flat.charts.charts {
        c.id = remap[&c.id];
    }
    for c in &mut flat.face_chart {
        *c = remap[c];
    }
    flat.charts.next_id = remap.len() as u32;
    flat.events.clear();
    flat.reused.clear();
    flat.solved = (0..remap.len() as u32).collect();

    let cut = |e: &&Edge| graph.seams.contains(&e.id);
    Ok(AutoSeams {
        seam_length_m: topo.edges.iter().filter(cut).fold(0.0, |s, e| s + e.len),
        never_cut_broken: topo
            .edges
            .iter()
            .filter(|e| e.never_cut)
            .filter(cut)
            .count() as u32,
        graph,
        flat,
        recut,
    })
}
