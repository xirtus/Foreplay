// SPDX-License-Identifier: MPL-2.0
//! Isotropic, curvature-adaptive and quad-dominant surface remeshing
//! (`foreplay-polyamour::remesh`).
//!
//! Licensed under `MPL-2.0`. Original Rust implementation; no third-party mesher code.
//!
//! Algorithm outline (published research, re-derived here):
//! * Edge split / collapse / valence flip / tangential relaxation toward a per-vertex target
//!   length field, with re-projection onto the input after every pass (the classic
//!   "incremental isotropic remeshing" loop from the geometry-processing literature).
//! * Adaptive sizing from a curvature/tolerance rule `L = sqrt(6·ε·r − 3·ε²)` with a
//!   gradation clamp, so flat regions get long edges and tight curvature short ones.
//! * Feature edges (dihedral above the feature angle, boundaries, hard-edge groups) are
//!   constrained: feature vertices only slide along feature lines, corners never move.
//! * Quad-dominant output: a smoothed 4-RoSy orientation field (constrained to feature lines)
//!   drives a greedy, deterministic pairing of triangles into field-aligned quads, followed by
//!   a quad-graph Laplacian relaxation projected back to the input.
//! * Optional mirror symmetry: the input is clipped by the symmetry plane, half is remeshed
//!   with the cut as a constrained boundary, then mirrored and welded on the plane.
//!
//! Determinism: no iteration over hash containers drives an output, candidates are processed in
//! sorted order, Jacobi (not Gauss–Seidel) updates are used, and positions are quantised to a
//! grid derived from the target edge length after every projection.

use crate::geo_detail::{AttrColumn, AttrDomain, GeoDetail, GeoPrimKind, GroupDomain};
use crate::semantic_tags::TAG_SHARP_CREASE;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

// ---------------------------------------------------------------------------------------------
// Deterministic hashing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FxHasher {
    h: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, v: u64) {
        self.h = (self.h.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.add(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
    fn finish(&self) -> u64 {
        self.h
    }
}

pub(crate) type FxBuild = BuildHasherDefault<FxHasher>;
pub(crate) type FxMap<K, V> = HashMap<K, V, FxBuild>;
type FxSet<K> = HashSet<K, FxBuild>;

#[inline]
fn ek(a: u32, b: u32) -> u64 {
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    (u64::from(x) << 32) | u64::from(y)
}

#[inline]
fn ek_split(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, k as u32)
}

// ---------------------------------------------------------------------------------------------
// Public spec / report
// ---------------------------------------------------------------------------------------------

/// Mirror-symmetry plane through the origin (`X` means the plane `x = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RemeshAxis {
    X,
    Y,
    Z,
}

impl RemeshAxis {
    fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Output topology of [`remesh_geo`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RemeshTopology {
    /// Near-equilateral triangles.
    #[default]
    Triangles,
    /// Field-aligned quads with a small fraction of triangles.
    QuadDominant,
}

/// Parameters of the remesh operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RemeshSpec {
    /// Target edge length in metres (uniform mode) / reference length (adaptive mode).
    pub target_edge_m: f32,
    /// `0` = uniform; `1` = fully curvature-adaptive (edges in `[0.25, 4] × target`).
    pub adaptive: f32,
    /// Dihedral angle (degrees) above which an input edge is a preserved feature.
    pub feature_angle_deg: f32,
    /// Optional mirror plane; output is exactly symmetric about it.
    pub symmetry_axis: Option<RemeshAxis>,
    /// Triangles or quad-dominant output.
    #[serde(default)]
    pub topology: RemeshTopology,
    /// Number of split/collapse/flip/relax passes.
    #[serde(default = "default_iterations")]
    pub iterations: u32,
    /// Optional input edge group whose edges are preserved as hard features
    /// (the `sharp_crease` group is always honoured).
    #[serde(default)]
    pub hard_edge_group: Option<String>,
    /// Optional chordal error bound (metres). When set, sizing is fully curvature-adaptive
    /// with `L = sqrt(6·ε·r − 3·ε²)` clamped to `[0.25, 4] × target_edge_m`, so the
    /// sagitta of every edge stays ≤ ¾ε on smooth regions.
    #[serde(default)]
    pub error_bound_m: Option<f32>,
}

fn default_iterations() -> u32 {
    6
}

impl Default for RemeshSpec {
    fn default() -> Self {
        Self {
            target_edge_m: 0.1,
            adaptive: 0.0,
            feature_angle_deg: 30.0,
            symmetry_axis: None,
            topology: RemeshTopology::Triangles,
            iterations: default_iterations(),
            hard_edge_group: None,
            error_bound_m: None,
        }
    }
}

/// Quality / provenance receipt produced by every remesh.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RemeshReport {
    pub input_triangles: usize,
    pub output_points: usize,
    pub output_triangles: usize,
    pub output_quads: usize,
    /// Quads / all output polygons.
    pub quad_fraction: f32,
    pub mean_edge_m: f32,
    /// Standard deviation / mean of output edge lengths.
    pub edge_length_cv: f32,
    /// Fraction of edges in `[0.5, 1.5] × local target` (uniform: `× target_edge_m`).
    pub edges_within_tolerance: f32,
    /// Max distance from output samples (vertices, edge midpoints, face centroids) to the input.
    pub hausdorff_out_to_in_m: f32,
    /// Max distance from input samples (vertices, face centroids) to the output.
    pub hausdorff_in_to_out_m: f32,
    pub input_feature_edges: usize,
    pub output_feature_edges: usize,
    pub closed_input: bool,
    pub closed_output: bool,
    /// Every edge has ≤2 faces and every directed edge occurs once.
    pub manifold_output: bool,
    pub min_triangle_angle_deg: f32,
    /// Input content that the remesher did not carry over (packed prims, polylines, …).
    pub unclaimed: Vec<String>,
}

/// Raw result of [`remesh_triangles`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RemeshMesh {
    pub positions: Vec<Vec3>,
    /// Triangles (3 indices) and quads (4 indices), counter-clockwise.
    pub polygons: Vec<Vec<u32>>,
    /// Canonical feature edges of the output.
    pub feature_edges: Vec<[u32; 2]>,
    pub report: RemeshReport,
}

// ---------------------------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------------------------

#[inline]
fn safe_div(a: f32, b: f32) -> f32 {
    if b.abs() < 1e-30 { 0.0 } else { a / b }
}

/// Closest point on triangle `abc` to `p`, with barycentric weights.
fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = safe_div(d1, d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = safe_div(d2, d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = safe_div(d4 - d3, (d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = safe_div(1.0, va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

#[inline]
fn closest_on_seg(p: Vec3, a: Vec3, b: Vec3) -> (Vec3, f32) {
    let d = b - a;
    let t = safe_div((p - a).dot(d), d.length_squared()).clamp(0.0, 1.0);
    (a + d * t, t)
}

#[inline]
fn tri_cross(pos: &[Vec3], t: [u32; 3]) -> Vec3 {
    let a = pos[t[0] as usize];
    (pos[t[1] as usize] - a).cross(pos[t[2] as usize] - a)
}

#[inline]
fn quantise(p: Vec3, q: f32) -> Vec3 {
    (p / q).round() * q
}

// ---------------------------------------------------------------------------------------------
// Static AABB tree with nearest-primitive queries
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    start: u32,
    count: u32,
    right: u32,
}

#[derive(Debug, Clone, Default)]
struct Bvh {
    nodes: Vec<BvhNode>,
    items: Vec<u32>,
}

impl Bvh {
    fn build(boxes: &[(Vec3, Vec3)]) -> Self {
        let mut items: Vec<u32> = (0..boxes.len() as u32).collect();
        let cents: Vec<Vec3> = boxes.iter().map(|(a, b)| (*a + *b) * 0.5).collect();
        let mut nodes = Vec::with_capacity(boxes.len() / 2 + 1);
        if !boxes.is_empty() {
            Self::rec(&mut nodes, &mut items, 0, boxes.len(), boxes, &cents);
        }
        Self { nodes, items }
    }

    fn rec(
        nodes: &mut Vec<BvhNode>,
        items: &mut [u32],
        start: usize,
        end: usize,
        boxes: &[(Vec3, Vec3)],
        cents: &[Vec3],
    ) -> u32 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        let mut cmn = mn;
        let mut cmx = mx;
        for &i in &items[start..end] {
            let (a, b) = boxes[i as usize];
            mn = mn.min(a);
            mx = mx.max(b);
            cmn = cmn.min(cents[i as usize]);
            cmx = cmx.max(cents[i as usize]);
        }
        let idx = nodes.len();
        nodes.push(BvhNode {
            min: mn,
            max: mx,
            start: start as u32,
            count: (end - start) as u32,
            right: 0,
        });
        let ext = cmx - cmn;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        if end - start <= 4 || ext[axis] <= 0.0 {
            return idx as u32;
        }
        let mid = (start + end) / 2;
        items[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            cents[a as usize][axis]
                .total_cmp(&cents[b as usize][axis])
                .then(a.cmp(&b))
        });
        nodes[idx].count = 0;
        Self::rec(nodes, items, start, mid, boxes, cents);
        let r = Self::rec(nodes, items, mid, end, boxes, cents);
        nodes[idx].right = r;
        idx as u32
    }

    #[inline]
    fn box_d2(n: &BvhNode, p: Vec3) -> f32 {
        let d = (n.min - p).max(p - n.max).max(Vec3::ZERO);
        d.length_squared()
    }

    /// Returns `(item, squared distance)` minimising `dist2(item)`.
    fn nearest(&self, p: Vec3, mut dist2: impl FnMut(u32) -> f32) -> Option<(u32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best = (u32::MAX, f32::INFINITY);
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(n) = stack.pop() {
            let node = self.nodes[n as usize];
            if Self::box_d2(&node, p) >= best.1 {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for &i in &self.items[s..s + node.count as usize] {
                    let d = dist2(i);
                    if d < best.1 {
                        best = (i, d);
                    }
                }
            } else {
                let l = n + 1;
                let r = node.right;
                let dl = Self::box_d2(&self.nodes[l as usize], p);
                let dr = Self::box_d2(&self.nodes[r as usize], p);
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        (best.0 != u32::MAX).then_some(best)
    }
}

/// Triangle soup with a nearest-point query.
#[derive(Debug, Clone, Default)]
pub(crate) struct TriQuery {
    pos: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    bvh: Bvh,
}

impl TriQuery {
    pub(crate) fn new(pos: Vec<Vec3>, tris: Vec<[u32; 3]>) -> Self {
        let boxes: Vec<(Vec3, Vec3)> = tris
            .iter()
            .map(|t| {
                let a = pos[t[0] as usize];
                let b = pos[t[1] as usize];
                let c = pos[t[2] as usize];
                (a.min(b).min(c), a.max(b).max(c))
            })
            .collect();
        let bvh = Bvh::build(&boxes);
        Self { pos, tris, bvh }
    }

    pub(crate) fn triangles(&self) -> Vec<[Vec3; 3]> {
        self.tris
            .iter()
            .map(|t| t.map(|v| self.pos[v as usize]))
            .collect()
    }

    /// `(closest point, triangle, barycentrics, distance)`.
    pub(crate) fn closest(&self, p: Vec3) -> Option<(Vec3, u32, [f32; 3], f32)> {
        let (t, d2) = self.bvh.nearest(p, |i| {
            let t = self.tris[i as usize];
            let (c, _) = closest_on_tri(
                p,
                self.pos[t[0] as usize],
                self.pos[t[1] as usize],
                self.pos[t[2] as usize],
            );
            c.distance_squared(p)
        })?;
        let tri = self.tris[t as usize];
        let (c, bary) = closest_on_tri(
            p,
            self.pos[tri[0] as usize],
            self.pos[tri[1] as usize],
            self.pos[tri[2] as usize],
        );
        Some((c, t, bary, d2.sqrt()))
    }
}

/// Segment soup with a nearest-point query.
#[derive(Debug, Clone, Default)]
struct SegQuery {
    a: Vec<Vec3>,
    b: Vec<Vec3>,
    /// Payload per segment (e.g. endpoint vertex ids).
    ends: Vec<[u32; 2]>,
    bvh: Bvh,
}

impl SegQuery {
    fn new(a: Vec<Vec3>, b: Vec<Vec3>, ends: Vec<[u32; 2]>) -> Self {
        let boxes: Vec<(Vec3, Vec3)> = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x.min(*y), x.max(*y)))
            .collect();
        let bvh = Bvh::build(&boxes);
        Self { a, b, ends, bvh }
    }

    fn closest(&self, p: Vec3) -> Option<(Vec3, u32, f32, f32)> {
        let (s, d2) = self.bvh.nearest(p, |i| {
            closest_on_seg(p, self.a[i as usize], self.b[i as usize])
                .0
                .distance_squared(p)
        })?;
        let (c, t) = closest_on_seg(p, self.a[s as usize], self.b[s as usize]);
        Some((c, s, t, d2.sqrt()))
    }
}

// ---------------------------------------------------------------------------------------------
// Feature detection and sizing on the reference surface
// ---------------------------------------------------------------------------------------------

const F_FEAT: u8 = 1;
const F_CORNER: u8 = 2;
const F_BOUND: u8 = 4;

/// Sorted `(edge key, triangle)` incidence list.
fn edge_incidence(tris: &[[u32; 3]]) -> Vec<(u64, u32)> {
    let mut v = Vec::with_capacity(tris.len() * 3);
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            v.push((ek(t[k], t[(k + 1) % 3]), ti as u32));
        }
    }
    v.sort_unstable();
    v
}

struct Features {
    edges: FxSet<u64>,
    flags: Vec<u8>,
    boundary_edges: usize,
}

fn detect_features(pos: &[Vec3], tris: &[[u32; 3]], cos_feat: f32, hard: &FxSet<u64>) -> Features {
    let inc = edge_incidence(tris);
    let mut edges = FxSet::default();
    let mut flags = vec![0u8; pos.len()];
    let mut boundary_edges = 0;
    let mut i = 0;
    while i < inc.len() {
        let mut j = i;
        while j < inc.len() && inc[j].0 == inc[i].0 {
            j += 1;
        }
        let key = inc[i].0;
        let (a, b) = ek_split(key);
        let feature = match j - i {
            1 => {
                boundary_edges += 1;
                flags[a as usize] |= F_BOUND;
                flags[b as usize] |= F_BOUND;
                true
            }
            2 => {
                let n1 = tri_cross(pos, tris[inc[i].1 as usize]).normalize_or_zero();
                let n2 = tri_cross(pos, tris[inc[i + 1].1 as usize]).normalize_or_zero();
                n1.dot(n2) < cos_feat || hard.contains(&key)
            }
            _ => true,
        };
        if feature {
            edges.insert(key);
        }
        i = j;
    }
    // Corners: feature degree != 2, or a sharp turn along a feature line.
    let mut fn_list: Vec<Vec<u32>> = vec![Vec::new(); pos.len()];
    let mut sorted: Vec<u64> = edges.iter().copied().collect();
    sorted.sort_unstable();
    for k in sorted {
        let (a, b) = ek_split(k);
        fn_list[a as usize].push(b);
        fn_list[b as usize].push(a);
    }
    for (v, nb) in fn_list.iter().enumerate() {
        if nb.is_empty() {
            continue;
        }
        flags[v] |= F_FEAT;
        let corner = if nb.len() == 2 {
            let p = pos[v];
            let d1 = (pos[nb[0] as usize] - p).normalize_or_zero();
            let d2 = (pos[nb[1] as usize] - p).normalize_or_zero();
            d1.dot(d2) > -cos_feat
        } else {
            true
        };
        if corner {
            flags[v] |= F_CORNER;
        }
    }
    Features {
        edges,
        flags,
        boundary_edges,
    }
}

/// The surface being remeshed, with its constraint structures.
struct Reference {
    tq: TriQuery,
    seg: SegQuery,
    size: Vec<f32>,
}

impl Reference {
    /// Projects `p` onto the surface (or the feature network) and samples the size field.
    fn project(&self, p: Vec3, feature: bool) -> (Vec3, f32) {
        if feature && !self.seg.a.is_empty() {
            if let Some((c, s, t, _)) = self.seg.closest(p) {
                let e = self.seg.ends[s as usize];
                let sz = self.size[e[0] as usize] * (1.0 - t) + self.size[e[1] as usize] * t;
                return (c, sz);
            }
        }
        match self.tq.closest(p) {
            Some((c, t, bary, _)) => {
                let tri = self.tq.tris[t as usize];
                let sz = bary[0] * self.size[tri[0] as usize]
                    + bary[1] * self.size[tri[1] as usize]
                    + bary[2] * self.size[tri[2] as usize];
                (c, sz)
            }
            None => (p, self.size.first().copied().unwrap_or(1.0)),
        }
    }
}

fn vertex_normals(pos: &[Vec3], tris: &[[u32; 3]], alive: Option<&[bool]>) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; pos.len()];
    for (ti, &t) in tris.iter().enumerate() {
        if alive.is_some_and(|a| !a[ti]) {
            continue;
        }
        let c = tri_cross(pos, t);
        for &v in &t {
            n[v as usize] += c;
        }
    }
    for x in &mut n {
        *x = x.normalize_or_zero();
    }
    n
}

/// Per-vertex target edge length from curvature (`adaptive > 0`) or uniform.
fn size_field(pos: &[Vec3], tris: &[[u32; 3]], feat: &FxSet<u64>, spec: &RemeshSpec) -> Vec<f32> {
    let t = spec.target_edge_m.max(1e-6);
    let a = if spec.error_bound_m.is_some() {
        1.0
    } else {
        spec.adaptive.clamp(0.0, 1.0)
    };
    if a <= 0.0 {
        return vec![t; pos.len()];
    }
    let normals = vertex_normals(pos, tris, None);
    let mut kappa = vec![0.0f32; pos.len()];
    for &tri in tris {
        for k in 0..3 {
            let (i, j) = (tri[k] as usize, tri[(k + 1) % 3] as usize);
            if feat.contains(&ek(i as u32, j as u32)) {
                continue;
            }
            let d = pos[j] - pos[i];
            let l2 = d.length_squared().max(1e-20);
            kappa[i] = kappa[i].max((2.0 * normals[i].dot(d) / l2).abs());
            kappa[j] = kappa[j].max((2.0 * normals[j].dot(-d) / l2).abs());
        }
    }
    let eps = spec.error_bound_m.map_or(0.02 * t, |e| e.max(1e-7));
    let lmin = t * (1.0 - 0.75 * a);
    let lmax = t * (1.0 + 3.0 * a);
    let mut size: Vec<f32> = kappa
        .iter()
        .map(|&k| {
            if k <= 1e-9 {
                return lmax;
            }
            let r = 1.0 / k;
            let s = 6.0 * eps * r - 3.0 * eps * eps;
            if s <= 0.0 {
                lmin
            } else {
                s.sqrt().clamp(lmin, lmax)
            }
        })
        .collect();
    // Gradation: neighbouring sizes may differ by at most 0.5 × their distance.
    for _ in 0..4 {
        let prev = size.clone();
        for &tri in tris {
            for k in 0..3 {
                let (i, j) = (tri[k] as usize, tri[(k + 1) % 3] as usize);
                let d = pos[i].distance(pos[j]);
                size[i] = size[i].min(prev[j] + 0.5 * d);
                size[j] = size[j].min(prev[i] + 0.5 * d);
            }
        }
    }
    size
}

// ---------------------------------------------------------------------------------------------
// Working mesh
// ---------------------------------------------------------------------------------------------

struct Wm {
    pos: Vec<Vec3>,
    size: Vec<f32>,
    flag: Vec<u8>,
    tris: Vec<[u32; 3]>,
    tdead: Vec<bool>,
    vt: Vec<Vec<u32>>,
    feat: FxSet<u64>,
    quant: f32,
}

impl Wm {
    #[cfg(test)]
    fn debug_check(&self, stage: &str, it: u32) {
        if std::env::var("REMESH_DEBUG").is_err() {
            return;
        }
        let mut d: Vec<(u32, u32)> = Vec::new();
        for (ti, t) in self.tris.iter().enumerate() {
            if self.tdead[ti] {
                continue;
            }
            for k in 0..3 {
                d.push((t[k], t[(k + 1) % 3]));
            }
        }
        d.sort_unstable();
        let dup = d.windows(2).filter(|w| w[0] == w[1]).count();
        let over = self.edges().iter().filter(|e| e.2 > 2).count();
        let open = self.edges().iter().filter(|e| e.2 == 1).count();
        println!("{stage} it{it}: dup_directed={dup} over={over} open={open}");
    }

    fn rebuild_vt(&mut self) {
        self.vt = vec![Vec::new(); self.pos.len()];
        for (ti, t) in self.tris.iter().enumerate() {
            if self.tdead[ti] {
                continue;
            }
            for &v in t {
                self.vt[v as usize].push(ti as u32);
            }
        }
    }

    /// Drops dead triangles and unreferenced vertices.
    fn compact(&mut self) {
        let mut used = vec![false; self.pos.len()];
        let mut tris = Vec::with_capacity(self.tris.len());
        for (ti, t) in self.tris.iter().enumerate() {
            if !self.tdead[ti] {
                tris.push(*t);
                for &v in t {
                    used[v as usize] = true;
                }
            }
        }
        let mut remap = vec![u32::MAX; self.pos.len()];
        let mut pos = Vec::new();
        let mut size = Vec::new();
        let mut flag = Vec::new();
        for v in 0..self.pos.len() {
            if used[v] {
                remap[v] = pos.len() as u32;
                pos.push(self.pos[v]);
                size.push(self.size[v]);
                flag.push(self.flag[v]);
            }
        }
        for t in &mut tris {
            for v in t.iter_mut() {
                *v = remap[*v as usize];
            }
        }
        let mut feat = FxSet::default();
        for &k in &self.feat {
            let (a, b) = ek_split(k);
            let (ra, rb) = (remap[a as usize], remap[b as usize]);
            if ra != u32::MAX && rb != u32::MAX {
                feat.insert(ek(ra, rb));
            }
        }
        self.tdead = vec![false; tris.len()];
        self.tris = tris;
        self.pos = pos;
        self.size = size;
        self.flag = flag;
        self.feat = feat;
        self.rebuild_vt();
    }

    /// Sorted unique edges with their incident triangle count.
    fn edges(&self) -> Vec<(u32, u32, u32)> {
        let mut v: Vec<u64> = Vec::with_capacity(self.tris.len() * 3);
        for (ti, t) in self.tris.iter().enumerate() {
            if self.tdead[ti] {
                continue;
            }
            for k in 0..3 {
                v.push(ek(t[k], t[(k + 1) % 3]));
            }
        }
        v.sort_unstable();
        let mut out = Vec::with_capacity(v.len() / 2 + 1);
        let mut i = 0;
        while i < v.len() {
            let mut j = i;
            while j < v.len() && v[j] == v[i] {
                j += 1;
            }
            let (a, b) = ek_split(v[i]);
            out.push((a, b, (j - i) as u32));
            i = j;
        }
        out
    }

    fn shared_tris(&self, a: u32, b: u32) -> Vec<u32> {
        self.vt[a as usize]
            .iter()
            .copied()
            .filter(|&t| !self.tdead[t as usize] && self.tris[t as usize].contains(&b))
            .collect()
    }

    fn neighbors(&self, v: u32) -> Vec<u32> {
        let mut n: Vec<u32> = Vec::with_capacity(8);
        for &t in &self.vt[v as usize] {
            if self.tdead[t as usize] {
                continue;
            }
            for &x in &self.tris[t as usize] {
                if x != v {
                    n.push(x);
                }
            }
        }
        n.sort_unstable();
        n.dedup();
        n
    }

    fn third(t: [u32; 3], a: u32, b: u32) -> u32 {
        t.iter().copied().find(|&x| x != a && x != b).unwrap_or(a)
    }

    fn has_directed(t: [u32; 3], a: u32, b: u32) -> bool {
        (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b)
    }

    #[inline]
    fn target(&self, a: u32, b: u32) -> f32 {
        0.5 * (self.size[a as usize] + self.size[b as usize])
    }

    fn project_vertex(&mut self, r: &Reference, v: usize) {
        if self.flag[v] & F_CORNER != 0 {
            return;
        }
        let (p, s) = r.project(self.pos[v], self.flag[v] & F_FEAT != 0);
        self.pos[v] = quantise(p, self.quant);
        self.size[v] = s;
    }

    // ---- split -------------------------------------------------------------------------------

    fn split_long_edges(&mut self, r: &Reference) -> usize {
        let edges = self.edges();
        let mut mid: FxMap<u64, u32> = FxMap::default();
        for &(a, b, cnt) in &edges {
            let l = self.pos[a as usize].distance(self.pos[b as usize]);
            if l <= self.target(a, b) * (4.0 / 3.0) {
                continue;
            }
            let key = ek(a, b);
            let m = self.pos.len() as u32;
            let is_feat = self.feat.contains(&key);
            let mut fl = if is_feat { F_FEAT } else { 0 };
            if cnt == 1 {
                fl |= F_BOUND;
            }
            self.pos
                .push((self.pos[a as usize] + self.pos[b as usize]) * 0.5);
            self.size.push(self.target(a, b));
            self.flag.push(fl);
            mid.insert(key, m);
            if is_feat {
                self.feat.remove(&key);
                self.feat.insert(ek(a, m));
                self.feat.insert(ek(m, b));
            }
            self.project_vertex(r, m as usize);
        }
        if mid.is_empty() {
            return 0;
        }
        let mut out: Vec<[u32; 3]> = Vec::with_capacity(self.tris.len() * 2);
        for (ti, &t) in self.tris.iter().enumerate() {
            if self.tdead[ti] {
                continue;
            }
            let m = [
                mid.get(&ek(t[0], t[1])).copied(),
                mid.get(&ek(t[1], t[2])).copied(),
                mid.get(&ek(t[2], t[0])).copied(),
            ];
            let cnt = m.iter().filter(|x| x.is_some()).count();
            match cnt {
                0 => out.push(t),
                1 => {
                    let k = (0..3).find(|&k| m[k].is_some()).unwrap_or(0);
                    let (v0, v1, v2) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                    let mm = m[k].unwrap_or(v0);
                    out.push([v0, mm, v2]);
                    out.push([mm, v1, v2]);
                }
                2 => {
                    // rotate so the unsplit edge is (v2, v0)
                    let k = (0..3).find(|&k| m[(k + 2) % 3].is_none()).unwrap_or(0);
                    let (v0, v1, v2) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                    let m0 = m[k].unwrap_or(v0);
                    let m1 = m[(k + 1) % 3].unwrap_or(v1);
                    out.push([m0, v1, m1]);
                    let d_a = self.pos[v0 as usize].distance_squared(self.pos[m1 as usize]);
                    let d_b = self.pos[m0 as usize].distance_squared(self.pos[v2 as usize]);
                    if d_a <= d_b {
                        out.push([v0, m0, m1]);
                        out.push([v0, m1, v2]);
                    } else {
                        out.push([v0, m0, v2]);
                        out.push([m0, m1, v2]);
                    }
                }
                _ => {
                    let (m0, m1, m2) = (
                        m[0].unwrap_or(t[0]),
                        m[1].unwrap_or(t[1]),
                        m[2].unwrap_or(t[2]),
                    );
                    out.push([t[0], m0, m2]);
                    out.push([m0, t[1], m1]);
                    out.push([m2, m1, t[2]]);
                    out.push([m0, m1, m2]);
                }
            }
        }
        self.tdead = vec![false; out.len()];
        self.tris = out;
        self.rebuild_vt();
        mid.len()
    }

    // ---- collapse ----------------------------------------------------------------------------

    fn collapse_short_edges(&mut self, r: &Reference) -> usize {
        let mut cand: Vec<(f32, u32, u32)> = self
            .edges()
            .into_iter()
            .filter_map(|(a, b, _)| {
                let l = self.pos[a as usize].distance(self.pos[b as usize]);
                (l < self.target(a, b) * 0.8).then_some((l, a, b))
            })
            .collect();
        cand.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let mut vdead = vec![false; self.pos.len()];
        let mut done = 0;
        for (_, a, b) in cand {
            if vdead[a as usize] || vdead[b as usize] {
                continue;
            }
            if self.try_collapse(r, a, b) {
                vdead[b as usize] = self.vt[b as usize].is_empty();
                vdead[a as usize] = self.vt[a as usize].is_empty();
                done += 1;
            }
        }
        if done > 0 {
            self.compact();
        }
        done
    }

    fn try_collapse(&mut self, r: &Reference, a: u32, b: u32) -> bool {
        let shared = self.shared_tris(a, b);
        if shared.is_empty() || shared.len() > 2 {
            return false;
        }
        let l = self.pos[a as usize].distance(self.pos[b as usize]);
        let hi = self.target(a, b) * (4.0 / 3.0);
        if l >= self.target(a, b) * 0.8 {
            return false;
        }
        let key = ek(a, b);
        let edge_feat = self.feat.contains(&key);
        let can_remove = |rm: u32| -> bool {
            let f = self.flag[rm as usize];
            if f & F_CORNER != 0 {
                return false;
            }
            if f & F_FEAT != 0 { edge_feat } else { true }
        };
        let (rm, keep) = if can_remove(b) {
            (b, a)
        } else if can_remove(a) {
            (a, b)
        } else {
            return false;
        };
        // boundary-vertex removal only along a boundary edge
        if self.flag[rm as usize] & F_BOUND != 0 && shared.len() != 1 {
            return false;
        }
        // link condition
        let na = self.neighbors(a);
        let nb = self.neighbors(b);
        let mut common: Vec<u32> = na
            .iter()
            .copied()
            .filter(|x| nb.binary_search(x).is_ok())
            .collect();
        common.sort_unstable();
        let mut opp: Vec<u32> = shared
            .iter()
            .map(|&t| Self::third(self.tris[t as usize], a, b))
            .collect();
        opp.sort_unstable();
        opp.dedup();
        if common != opp {
            return false;
        }
        for &o in &opp {
            let ob = self.flag[o as usize] & F_BOUND != 0;
            if self.vt[o as usize].len() <= if ob { 1 } else { 3 } {
                return false;
            }
        }
        // new position
        let kf = self.flag[keep as usize];
        let rf = self.flag[rm as usize];
        let new_pos = if kf & (F_FEAT | F_CORNER) != 0 || rf & F_FEAT != 0 {
            self.pos[keep as usize]
        } else {
            let mid = (self.pos[a as usize] + self.pos[b as usize]) * 0.5;
            quantise(r.project(mid, false).0, self.quant)
        };
        // no long edges, no flipped/degenerate faces
        let nrm = if rm == a { &na } else { &nb };
        let nkeep = if rm == a { &nb } else { &na };
        for &x in nrm.iter().chain(nkeep.iter()) {
            if x == a || x == b {
                continue;
            }
            if new_pos.distance(self.pos[x as usize]) > hi {
                return false;
            }
        }
        let mut touched: Vec<u32> = self.vt[a as usize]
            .iter()
            .chain(self.vt[b as usize].iter())
            .copied()
            .filter(|&t| !self.tdead[t as usize] && !shared.contains(&t))
            .collect();
        touched.sort_unstable();
        touched.dedup();
        for &t in &touched {
            let tri = self.tris[t as usize];
            let old_n = tri_cross(&self.pos, tri);
            let p: Vec<Vec3> = tri
                .iter()
                .map(|&v| {
                    if v == a || v == b {
                        new_pos
                    } else {
                        self.pos[v as usize]
                    }
                })
                .collect();
            let new_n = (p[1] - p[0]).cross(p[2] - p[0]);
            let la = new_n.length();
            if la < 1e-12 || old_n.length() < 1e-20 {
                if la < 1e-12 {
                    return false;
                }
                continue;
            }
            if new_n.dot(old_n) / (la * old_n.length()) < 0.5 {
                return false;
            }
        }
        // apply
        for &t in &shared {
            self.tdead[t as usize] = true;
        }
        let rm_tris = std::mem::take(&mut self.vt[rm as usize]);
        for t in rm_tris {
            if self.tdead[t as usize] {
                continue;
            }
            for v in self.tris[t as usize].iter_mut() {
                if *v == rm {
                    *v = keep;
                }
            }
            self.vt[keep as usize].push(t);
        }
        for v in [a, b].iter().chain(opp.iter()) {
            let dead = &self.tdead;
            self.vt[*v as usize].retain(|&t| !dead[t as usize]);
        }
        self.pos[keep as usize] = new_pos;
        self.feat.remove(&key);
        for &x in nrm {
            let k = ek(rm, x);
            if self.feat.remove(&k) && x != keep {
                self.feat.insert(ek(keep, x));
            }
        }
        true
    }

    // ---- flip --------------------------------------------------------------------------------

    fn flip_edges(&mut self) -> usize {
        let edges = self.edges();
        let mut done = 0;
        let val = |m: &Wm, v: u32| -> i32 {
            let n = m.vt[v as usize].len() as i32;
            if m.flag[v as usize] & F_BOUND != 0 {
                n + 1
            } else {
                n
            }
        };
        let tgt = |m: &Wm, v: u32| -> i32 {
            if m.flag[v as usize] & F_BOUND != 0 {
                4
            } else {
                6
            }
        };
        for (a, b, cnt) in edges {
            if cnt != 2 || self.feat.contains(&ek(a, b)) {
                continue;
            }
            let sh = self.shared_tris(a, b);
            if sh.len() != 2 {
                continue;
            }
            let (t1, t2) = if Self::has_directed(self.tris[sh[0] as usize], a, b) {
                (sh[0], sh[1])
            } else {
                (sh[1], sh[0])
            };
            if !Self::has_directed(self.tris[t1 as usize], a, b)
                || !Self::has_directed(self.tris[t2 as usize], b, a)
            {
                continue;
            }
            let c = Self::third(self.tris[t1 as usize], a, b);
            let d = Self::third(self.tris[t2 as usize], a, b);
            if c == d || !self.shared_tris(c, d).is_empty() || self.neighbors(c).contains(&d) {
                continue;
            }
            let before = (val(self, a) - tgt(self, a)).abs()
                + (val(self, b) - tgt(self, b)).abs()
                + (val(self, c) - tgt(self, c)).abs()
                + (val(self, d) - tgt(self, d)).abs();
            let after = (val(self, a) - 1 - tgt(self, a)).abs()
                + (val(self, b) - 1 - tgt(self, b)).abs()
                + (val(self, c) + 1 - tgt(self, c)).abs()
                + (val(self, d) + 1 - tgt(self, d)).abs();
            if after >= before {
                continue;
            }
            let n1 = tri_cross(&self.pos, self.tris[t1 as usize]).normalize_or_zero();
            let n2 = tri_cross(&self.pos, self.tris[t2 as usize]).normalize_or_zero();
            if n1.dot(n2) < 0.7 {
                continue;
            }
            let navg = (n1 + n2).normalize_or_zero();
            let nt1 = [c, a, d];
            let nt2 = [d, b, c];
            let m1 = tri_cross(&self.pos, nt1);
            let m2 = tri_cross(&self.pos, nt2);
            if m1.length() < 1e-12 || m2.length() < 1e-12 {
                continue;
            }
            if m1.normalize().dot(navg) < 0.5 || m2.normalize().dot(navg) < 0.5 {
                continue;
            }
            self.tris[t1 as usize] = nt1;
            self.tris[t2 as usize] = nt2;
            self.vt[a as usize].retain(|&t| t != t2);
            self.vt[b as usize].retain(|&t| t != t1);
            self.vt[c as usize].push(t2);
            self.vt[d as usize].push(t1);
            done += 1;
        }
        done
    }

    // ---- relax -------------------------------------------------------------------------------

    fn relax(&mut self, r: &Reference, lambda: f32) {
        let normals = vertex_normals(&self.pos, &self.tris, Some(&self.tdead));
        let nbrs: Vec<Vec<u32>> = (0..self.pos.len() as u32)
            .map(|v| self.neighbors(v))
            .collect();
        let newp = relax_positions(
            &self.pos,
            &self.flag,
            &nbrs,
            &self.feat,
            &normals,
            Some(&self.size),
            lambda,
        );
        self.pos = newp;
        for v in 0..self.pos.len() {
            if !self.vt[v].is_empty() {
                self.project_vertex(r, v);
            }
        }
    }
}

/// Jacobi tangential relaxation; feature vertices slide along their feature line, corners stay.
fn relax_positions(
    pos: &[Vec3],
    flag: &[u8],
    nbrs: &[Vec<u32>],
    feat: &FxSet<u64>,
    normals: &[Vec3],
    size: Option<&[f32]>,
    lambda: f32,
) -> Vec<Vec3> {
    let mut out = pos.to_vec();
    for v in 0..pos.len() {
        let f = flag[v];
        if f & F_CORNER != 0 || nbrs[v].is_empty() {
            continue;
        }
        let p = pos[v];
        if f & F_FEAT != 0 {
            let fn_: Vec<u32> = nbrs[v]
                .iter()
                .copied()
                .filter(|&j| feat.contains(&ek(v as u32, j)))
                .collect();
            if fn_.len() != 2 {
                continue;
            }
            let c = (pos[fn_[0] as usize] + pos[fn_[1] as usize]) * 0.5;
            out[v] = p + (c - p) * lambda;
        } else {
            let mut c = Vec3::ZERO;
            let mut w = 0.0;
            for &j in &nbrs[v] {
                let wj = size.map_or(1.0, |s| s[j as usize] * s[j as usize]);
                c += pos[j as usize] * wj;
                w += wj;
            }
            let c = c / w.max(1e-30);
            let n = normals[v];
            let d = c - p;
            out[v] = p + (d - n * n.dot(d)) * lambda;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Quad-dominant conversion
// ---------------------------------------------------------------------------------------------

/// Rotates `u` (already in the tangent plane of `n`) to the 4-RoSy representative closest to `r`.
#[inline]
fn rosy4_match(u: Vec3, n: Vec3, r: Vec3) -> Vec3 {
    let w = n.cross(u);
    let cands = [u, w, -u, -w];
    let mut best = cands[0];
    let mut bd = f32::NEG_INFINITY;
    for c in cands {
        let d = c.dot(r);
        if d > bd {
            bd = d;
            best = c;
        }
    }
    best
}

fn orientation_field(m: &Wm, normals: &[Vec3], iterations: usize) -> Vec<Vec3> {
    let n = m.pos.len();
    let mut fixed = vec![false; n];
    let mut u = vec![Vec3::ZERO; n];
    let nbrs: Vec<Vec<u32>> = (0..n as u32).map(|v| m.neighbors(v)).collect();
    for v in 0..n {
        let nv = normals[v];
        let mut dir = Vec3::ZERO;
        if m.flag[v] & F_FEAT != 0 {
            if let Some(&j) = nbrs[v].iter().find(|&&j| m.feat.contains(&ek(v as u32, j))) {
                dir = m.pos[j as usize] - m.pos[v];
                fixed[v] = m.flag[v] & F_CORNER == 0;
            }
        }
        if dir.length_squared() < 1e-20 {
            let ax = if nv.x.abs() <= nv.y.abs() && nv.x.abs() <= nv.z.abs() {
                Vec3::X
            } else if nv.y.abs() <= nv.z.abs() {
                Vec3::Y
            } else {
                Vec3::Z
            };
            dir = ax;
        }
        u[v] = (dir - nv * nv.dot(dir)).normalize_or(nv.any_orthonormal_vector());
    }
    for _ in 0..iterations {
        let prev = u.clone();
        for v in 0..n {
            if fixed[v] || nbrs[v].is_empty() {
                continue;
            }
            let nv = normals[v];
            let mut acc = prev[v];
            for &j in &nbrs[v] {
                let uj = prev[j as usize];
                let uj = (uj - nv * nv.dot(uj)).normalize_or_zero();
                if uj == Vec3::ZERO {
                    continue;
                }
                acc += rosy4_match(uj, nv, acc.normalize_or(prev[v]));
            }
            let t = (acc - nv * nv.dot(acc)).normalize_or_zero();
            if t != Vec3::ZERO {
                u[v] = t;
            }
        }
    }
    u
}

/// Greedy field-aligned pairing of triangles into quads. Returns polygons.
fn pair_into_quads(m: &Wm, field: &[Vec3], normals: &[Vec3]) -> Vec<Vec<u32>> {
    let mut cand: Vec<(f32, u32, u32, [u32; 4])> = Vec::new();
    for (a, b, cnt) in m.edges() {
        if cnt != 2 || m.feat.contains(&ek(a, b)) {
            continue;
        }
        let sh = m.shared_tris(a, b);
        if sh.len() != 2 {
            continue;
        }
        let (t1, t2) = if Wm::has_directed(m.tris[sh[0] as usize], a, b) {
            (sh[0], sh[1])
        } else {
            (sh[1], sh[0])
        };
        if !Wm::has_directed(m.tris[t2 as usize], b, a) {
            continue;
        }
        let c = Wm::third(m.tris[t1 as usize], a, b);
        let d = Wm::third(m.tris[t2 as usize], a, b);
        let quad = [a, d, b, c];
        let p: Vec<Vec3> = quad.iter().map(|&v| m.pos[v as usize]).collect();
        let n1 = tri_cross(&m.pos, m.tris[t1 as usize]).normalize_or_zero();
        let n2 = tri_cross(&m.pos, m.tris[t2 as usize]).normalize_or_zero();
        if n1.dot(n2) < 0.7 {
            continue;
        }
        let nq = (n1 + n2).normalize_or_zero();
        // corner angles
        let mut shape = 0.0;
        let mut convex = true;
        for k in 0..4 {
            let prev = p[(k + 3) % 4] - p[k];
            let next = p[(k + 1) % 4] - p[k];
            let cosang = prev.normalize_or_zero().dot(next.normalize_or_zero());
            shape += cosang.abs();
            if next.cross(prev).dot(nq) <= 0.0 || cosang < -0.87 {
                convex = false;
            }
        }
        if !convex {
            continue;
        }
        // alignment to the 4-RoSy field (averaged in the quad frame)
        let mut fu = Vec3::ZERO;
        let r0 = (field[a as usize] - nq * nq.dot(field[a as usize])).normalize_or_zero();
        for &v in &quad {
            let f = (field[v as usize] - nq * nq.dot(field[v as usize])).normalize_or_zero();
            if f != Vec3::ZERO && r0 != Vec3::ZERO {
                fu += rosy4_match(f, nq, r0);
            }
        }
        let fu = fu.normalize_or(r0);
        let fw = nq.cross(fu);
        let mut align = 0.0;
        for k in 0..4 {
            let e = (p[(k + 1) % 4] - p[k]).normalize_or_zero();
            align += 1.0 - e.dot(fu).abs().max(e.dot(fw).abs());
        }
        let _ = normals;
        let score = shape + 2.0 * align;
        cand.push((score, t1, t2, quad));
    }
    cand.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut used = vec![false; m.tris.len()];
    let mut polys = Vec::new();
    for (score, t1, t2, quad) in cand {
        if score > 3.5 || used[t1 as usize] || used[t2 as usize] {
            continue;
        }
        used[t1 as usize] = true;
        used[t2 as usize] = true;
        polys.push(quad.to_vec());
    }
    for (ti, t) in m.tris.iter().enumerate() {
        if !used[ti] && !m.tdead[ti] {
            polys.push(t.to_vec());
        }
    }
    polys
}

fn poly_neighbors(n: usize, polys: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n];
    for p in polys {
        for k in 0..p.len() {
            let (a, b) = (p[k], p[(k + 1) % p.len()]);
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
    }
    for x in &mut nb {
        x.sort_unstable();
        x.dedup();
    }
    nb
}

fn poly_vertex_normals(pos: &[Vec3], polys: &[Vec<u32>]) -> Vec<Vec3> {
    let mut nrm = vec![Vec3::ZERO; pos.len()];
    for p in polys {
        let fnrm = newell(pos, p);
        for &v in p {
            nrm[v as usize] += fnrm;
        }
    }
    nrm.iter().map(|n| n.normalize_or_zero()).collect()
}

fn newell(pos: &[Vec3], p: &[u32]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for k in 0..p.len() {
        let a = pos[p[k] as usize];
        let b = pos[p[(k + 1) % p.len()] as usize];
        n += Vec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    n
}

// ---------------------------------------------------------------------------------------------
// Symmetry
// ---------------------------------------------------------------------------------------------

/// Clips `tris` to the half-space `coord(axis) >= 0`, sharing cut vertices across edges.
fn clip_half(pos: &mut Vec<Vec3>, tris: &[[u32; 3]], axis: usize, eps: f32) -> Vec<[u32; 3]> {
    for p in pos.iter_mut() {
        if p[axis].abs() <= eps {
            p[axis] = 0.0;
        }
    }
    let mut cut: FxMap<u64, u32> = FxMap::default();
    let mut out = Vec::with_capacity(tris.len() / 2 + 8);
    for &t in tris {
        let s: [f32; 3] = [
            pos[t[0] as usize][axis],
            pos[t[1] as usize][axis],
            pos[t[2] as usize][axis],
        ];
        if s.iter().all(|&x| x >= 0.0) {
            out.push(t);
            continue;
        }
        if s.iter().all(|&x| x <= 0.0) {
            continue;
        }
        let mut poly: Vec<u32> = Vec::with_capacity(4);
        for k in 0..3 {
            let (i, j) = (t[k], t[(k + 1) % 3]);
            let (si, sj) = (s[k], s[(k + 1) % 3]);
            if si >= 0.0 {
                poly.push(i);
            }
            if (si > 0.0 && sj < 0.0) || (si < 0.0 && sj > 0.0) {
                let key = ek(i, j);
                let v = *cut.entry(key).or_insert_with(|| {
                    // canonical direction for bit-identical shared vertices
                    let (lo, hi) = ek_split(key);
                    let (pl, ph) = (pos[lo as usize], pos[hi as usize]);
                    let tt = pl[axis] / (pl[axis] - ph[axis]);
                    let mut q = pl + (ph - pl) * tt;
                    q[axis] = 0.0;
                    pos.push(q);
                    (pos.len() - 1) as u32
                });
                poly.push(v);
            }
        }
        for k in 1..poly.len().saturating_sub(1) {
            out.push([poly[0], poly[k], poly[k + 1]]);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Core entry point on raw triangles
// ---------------------------------------------------------------------------------------------

/// Remeshes an indexed triangle mesh. `hard_edges` are vertex-index pairs forced as features.
pub fn remesh_triangles(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    hard_edges: &[[u32; 2]],
    spec: &RemeshSpec,
) -> RemeshMesh {
    let target = spec.target_edge_m.max(1e-5);
    let cos_feat = spec.feature_angle_deg.clamp(0.0, 180.0).to_radians().cos();

    // Weld exact duplicates and drop degenerate triangles.
    let mut weld: FxMap<[u32; 3], u32> = FxMap::default();
    let mut remap = Vec::with_capacity(positions.len());
    let mut pos: Vec<Vec3> = Vec::new();
    for p in positions {
        let key = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        let id = *weld.entry(key).or_insert_with(|| {
            pos.push(*p);
            (pos.len() - 1) as u32
        });
        remap.push(id);
    }
    let orig_pos = pos.clone();
    let mut tris: Vec<[u32; 3]> = triangles
        .iter()
        .map(|t| {
            [
                remap[t[0] as usize],
                remap[t[1] as usize],
                remap[t[2] as usize],
            ]
        })
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .collect();
    let orig_tris = tris.clone();
    let mut hard: FxSet<u64> = hard_edges
        .iter()
        .map(|e| ek(remap[e[0] as usize], remap[e[1] as usize]))
        .collect();

    if let Some(axis) = spec.symmetry_axis {
        let ax = axis.index();
        tris = clip_half(&mut pos, &tris, ax, target * 1e-4);
        // hard edges with both ends on the kept side survive; cut ones are dropped
        hard.retain(|&k| {
            let (a, b) = ek_split(k);
            pos[a as usize][ax] >= 0.0 && pos[b as usize][ax] >= 0.0
        });
    }

    let input_feat = detect_features(&orig_pos, &orig_tris, cos_feat, &hard);
    let feats = detect_features(&pos, &tris, cos_feat, &hard);
    let size = size_field(&pos, &tris, &feats.edges, spec);

    let mut seg_keys: Vec<u64> = feats.edges.iter().copied().collect();
    seg_keys.sort_unstable();
    let seg = SegQuery::new(
        seg_keys
            .iter()
            .map(|&k| pos[ek_split(k).0 as usize])
            .collect(),
        seg_keys
            .iter()
            .map(|&k| pos[ek_split(k).1 as usize])
            .collect(),
        seg_keys
            .iter()
            .map(|&k| [ek_split(k).0, ek_split(k).1])
            .collect(),
    );
    let reference = Reference {
        tq: TriQuery::new(pos.clone(), tris.clone()),
        seg,
        size: size.clone(),
    };

    let mut m = Wm {
        pos: pos.clone(),
        size,
        flag: feats.flags.clone(),
        tdead: vec![false; tris.len()],
        tris: tris.clone(),
        vt: Vec::new(),
        feat: feats.edges.clone(),
        quant: target / 4096.0,
    };
    m.compact();

    for _it in 0..spec.iterations.max(1) {
        m.split_long_edges(&reference);
        #[cfg(test)]
        m.debug_check("split", _it);
        m.collapse_short_edges(&reference);
        #[cfg(test)]
        m.debug_check("collapse", _it);
        m.flip_edges();
        #[cfg(test)]
        m.debug_check("flip", _it);
        m.relax(&reference, 0.6);
    }
    m.compact();

    let mut polys: Vec<Vec<u32>> = m.tris.iter().map(|t| t.to_vec()).collect();
    if spec.topology == RemeshTopology::QuadDominant {
        let normals = vertex_normals(&m.pos, &m.tris, None);
        let field = orientation_field(&m, &normals, 24);
        polys = pair_into_quads(&m, &field, &normals);
        for _ in 0..3 {
            let nb = poly_neighbors(m.pos.len(), &polys);
            let nr = poly_vertex_normals(&m.pos, &polys);
            m.pos = relax_positions(&m.pos, &m.flag, &nb, &m.feat, &nr, None, 0.5);
            for v in 0..m.pos.len() {
                m.project_vertex(&reference, v);
            }
        }
    }

    let mut out_pos = m.pos.clone();
    let mut feat_out: Vec<[u32; 2]> = {
        let mut v: Vec<u64> = m.feat.iter().copied().collect();
        v.sort_unstable();
        v.into_iter()
            .map(|k| {
                let (a, b) = ek_split(k);
                [a, b]
            })
            .collect()
    };

    if let Some(axis) = spec.symmetry_axis {
        let ax = axis.index();
        let tol = target * 1e-3;
        let n = out_pos.len();
        let mut mirror = vec![0u32; n];
        let mut on_plane = vec![false; n];
        for v in 0..n {
            if out_pos[v][ax].abs() <= tol {
                out_pos[v][ax] = 0.0;
                on_plane[v] = true;
                mirror[v] = v as u32;
            } else {
                let mut q = out_pos[v];
                q[ax] = -q[ax];
                mirror[v] = out_pos.len() as u32;
                out_pos.push(q);
            }
        }
        let half = polys.len();
        for i in 0..half {
            let p: Vec<u32> = polys[i].iter().rev().map(|&v| mirror[v as usize]).collect();
            polys.push(p);
        }
        let mut fset: Vec<[u32; 2]> = Vec::new();
        for &[a, b] in &feat_out {
            let cut_edge = on_plane[a as usize] && on_plane[b as usize];
            if cut_edge {
                continue; // the cut seam becomes interior after mirroring
            }
            fset.push([a, b]);
            let (ma, mb) = (mirror[a as usize], mirror[b as usize]);
            fset.push([ma.min(mb), ma.max(mb)]);
        }
        fset.sort_unstable();
        fset.dedup();
        feat_out = fset;
    }

    let report = measure(
        &orig_pos,
        &orig_tris,
        &out_pos,
        &polys,
        spec,
        input_feat.edges.len(),
        feat_out.len(),
        input_feat.boundary_edges == 0,
        &reference,
    );
    RemeshMesh {
        positions: out_pos,
        polygons: polys,
        feature_edges: feat_out,
        report,
    }
}

#[allow(clippy::too_many_arguments)]
fn measure(
    in_pos: &[Vec3],
    in_tris: &[[u32; 3]],
    out_pos: &[Vec3],
    polys: &[Vec<u32>],
    spec: &RemeshSpec,
    input_feature_edges: usize,
    output_feature_edges: usize,
    closed_input: bool,
    reference: &Reference,
) -> RemeshReport {
    let mut rep = RemeshReport {
        input_triangles: in_tris.len(),
        output_points: out_pos.len(),
        input_feature_edges,
        output_feature_edges,
        closed_input,
        ..Default::default()
    };
    // edges
    let mut directed: Vec<(u32, u32)> = Vec::new();
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    for p in polys {
        if p.len() == 4 {
            rep.output_quads += 1;
        } else {
            rep.output_triangles += 1;
        }
        for k in 0..p.len() {
            directed.push((p[k], p[(k + 1) % p.len()]));
        }
        for k in 1..p.len() - 1 {
            out_tris.push([p[0], p[k], p[k + 1]]);
        }
    }
    let npoly = polys.len().max(1);
    rep.quad_fraction = rep.output_quads as f32 / npoly as f32;
    directed.sort_unstable();
    let dir_unique = directed.windows(2).all(|w| w[0] != w[1]);
    let mut und: Vec<u64> = directed.iter().map(|&(a, b)| ek(a, b)).collect();
    und.sort_unstable();
    let mut closed = true;
    let mut manifold = dir_unique;
    let mut lens = Vec::new();
    let mut within = 0usize;
    let mut i = 0;
    while i < und.len() {
        let mut j = i;
        while j < und.len() && und[j] == und[i] {
            j += 1;
        }
        match j - i {
            1 => closed = false,
            2 => {}
            _ => manifold = false,
        }
        let (a, b) = ek_split(und[i]);
        let (pa, pb) = (out_pos[a as usize], out_pos[b as usize]);
        let l = pa.distance(pb);
        lens.push(l);
        let local = if spec.adaptive > 0.0 || spec.error_bound_m.is_some() {
            0.5 * (reference.project(pa, false).1 + reference.project(pb, false).1)
        } else {
            spec.target_edge_m
        };
        if l >= 0.5 * local && l <= 1.5 * local {
            within += 1;
        }
        i = j;
    }
    rep.closed_output = closed;
    rep.manifold_output = manifold;
    if !lens.is_empty() {
        let n = lens.len() as f32;
        let mean = lens.iter().sum::<f32>() / n;
        let var = lens.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / n;
        rep.mean_edge_m = mean;
        rep.edge_length_cv = var.sqrt() / mean.max(1e-30);
        rep.edges_within_tolerance = within as f32 / n;
    }
    // min angle
    let mut min_ang = 180.0f32;
    for t in &out_tris {
        for k in 0..3 {
            let p = out_pos[t[k] as usize];
            let e1 = (out_pos[t[(k + 1) % 3] as usize] - p).normalize_or_zero();
            let e2 = (out_pos[t[(k + 2) % 3] as usize] - p).normalize_or_zero();
            min_ang = min_ang.min(e1.dot(e2).clamp(-1.0, 1.0).acos().to_degrees());
        }
    }
    rep.min_triangle_angle_deg = if out_tris.is_empty() { 0.0 } else { min_ang };
    // Hausdorff (sampled both ways) against the full input
    let input = TriQuery::new(in_pos.to_vec(), in_tris.to_vec());
    let mut h1: f32 = 0.0;
    for t in &out_tris {
        let (a, b, c) = (
            out_pos[t[0] as usize],
            out_pos[t[1] as usize],
            out_pos[t[2] as usize],
        );
        for s in [
            a,
            (a + b) * 0.5,
            (b + c) * 0.5,
            (c + a) * 0.5,
            (a + b + c) / 3.0,
        ] {
            if let Some((_, _, _, d)) = input.closest(s) {
                h1 = h1.max(d);
            }
        }
    }
    let output = TriQuery::new(out_pos.to_vec(), out_tris);
    let mut h2: f32 = 0.0;
    for t in in_tris {
        let (a, b, c) = (
            in_pos[t[0] as usize],
            in_pos[t[1] as usize],
            in_pos[t[2] as usize],
        );
        for s in [a, (a + b + c) / 3.0] {
            if let Some((_, _, _, d)) = output.closest(s) {
                h2 = h2.max(d);
            }
        }
    }
    rep.hausdorff_out_to_in_m = h1;
    rep.hausdorff_in_to_out_m = h2;
    rep
}

// ---------------------------------------------------------------------------------------------
// GeoDetail front end with attribute / group transfer
// ---------------------------------------------------------------------------------------------

struct GeoTris {
    pos: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    /// Source primitive per triangle.
    prim: Vec<u32>,
    /// Source vertex (face-corner) indices per triangle corner.
    verts: Vec<[u32; 3]>,
}

fn geo_triangles(geo: &GeoDetail) -> GeoTris {
    let mut out = GeoTris {
        pos: (0..geo.point_count)
            .map(|p| geo.point_position(p))
            .collect(),
        tris: Vec::new(),
        prim: Vec::new(),
        verts: Vec::new(),
    };
    for (pi, prim) in geo.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            let vs = vert_start as usize;
            for k in 1..(vert_count as usize).saturating_sub(1) {
                let cv = [vs, vs + k, vs + k + 1];
                out.tris.push(cv.map(|v| geo.vertex_point_ref(v)));
                out.verts.push(cv.map(|v| v as u32));
                out.prim.push(pi as u32);
            }
        }
    }
    out
}

/// Remeshes all polygon primitives of `src`, transferring point / vertex / primitive
/// attributes (closest-point barycentric sampling) and point / primitive / edge groups.
pub fn remesh_geo(src: &GeoDetail, spec: &RemeshSpec) -> (GeoDetail, RemeshReport) {
    let gt = geo_triangles(src);
    // hard edges from groups
    let mut hard: Vec<[u32; 2]> = Vec::new();
    for name in [
        Some(TAG_SHARP_CREASE.to_string()),
        spec.hard_edge_group.clone(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(g) = src.edge_groups.get(&name) {
            for e in g.iter_set_bits() {
                if let Some(&pair) = src.edge_table.get(e) {
                    hard.push(pair);
                }
            }
        }
    }
    let rm = remesh_triangles(&gt.pos, &gt.tris, &hard, spec);
    let mut report = rm.report.clone();

    let mut dst = GeoDetail::new();
    dst.interner = src.interner.clone();
    dst.detail_attrs = src.detail_attrs.clone();
    for (k, v) in &src.attr_interp_rules {
        dst.attr_interp_rules.insert(k.clone(), *v);
    }
    for p in &rm.positions {
        dst.add_point(*p);
    }
    // face-corner normals: average of incident faces within the feature angle
    let cos_feat = spec.feature_angle_deg.to_radians().cos();
    let face_n: Vec<Vec3> = rm
        .polygons
        .iter()
        .map(|p| newell(&rm.positions, p).normalize_or_zero())
        .collect();
    let mut pf: Vec<Vec<u32>> = vec![Vec::new(); rm.positions.len()];
    for (fi, p) in rm.polygons.iter().enumerate() {
        for &v in p {
            pf[v as usize].push(fi as u32);
        }
    }
    for (fi, p) in rm.polygons.iter().enumerate() {
        let nrm: Vec<Vec3> = p
            .iter()
            .map(|&v| {
                let mut acc = Vec3::ZERO;
                for &g in &pf[v as usize] {
                    if face_n[g as usize].dot(face_n[fi]) >= cos_feat {
                        acc += face_n[g as usize];
                    }
                }
                acc.normalize_or(face_n[fi])
            })
            .collect();
        dst.add_polygon(p, &[], Some(&nrm), 0, true);
    }

    // attribute transfer against the original (unclipped) input
    let input = TriQuery::new(gt.pos.clone(), gt.tris.clone());
    if !gt.tris.is_empty() {
        let samples: Vec<(u32, [f32; 3])> = rm
            .positions
            .iter()
            .map(|&p| {
                input
                    .closest(p)
                    .map_or((0, [1.0, 0.0, 0.0]), |(_, t, b, _)| (t, b))
            })
            .collect();
        // point attributes
        for (name, col) in &src.point_attrs {
            if name == "P" {
                continue;
            }
            let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
            let mut out = AttrColumn::new_default(col.kind(), dst.point_count);
            for (pi, &(t, b)) in samples.iter().enumerate() {
                let tri = gt.tris[t as usize];
                let idx = tri.map(|v| v as usize);
                if let Some(v) = col.interpolate_barycentric(idx, b, rule, &src.interner) {
                    out.set_value(pi, v);
                }
            }
            dst.point_attrs.insert(name.clone(), out);
        }
        // point groups by dominant source point
        for (name, g) in &src.point_groups {
            for (pi, &(t, b)) in samples.iter().enumerate() {
                let tri = gt.tris[t as usize];
                let k = if b[1] > b[0] && b[1] >= b[2] {
                    1
                } else if b[2] > b[0] {
                    2
                } else {
                    0
                };
                if g.contains(tri[k] as usize) {
                    dst.set_group_member(GroupDomain::Point, name, pi, true);
                }
            }
        }
        // per-face samples: centroid gives source prim; corners pulled 2% toward centroid
        let mut prim_src = Vec::with_capacity(rm.polygons.len());
        let mut corner_samples: Vec<(u32, [f32; 3])> = Vec::with_capacity(dst.vertex_count);
        for p in &rm.polygons {
            let c = p.iter().map(|&v| rm.positions[v as usize]).sum::<Vec3>() / p.len() as f32;
            let (_, t, _, _) = input.closest(c).unwrap_or((c, 0, [1.0, 0.0, 0.0], 0.0));
            prim_src.push(gt.prim[t as usize]);
            for &v in p {
                let q = rm.positions[v as usize].lerp(c, 0.02);
                let s = input
                    .closest(q)
                    .map_or((t, [1.0, 0.0, 0.0]), |(_, tt, b, _)| (tt, b));
                corner_samples.push(s);
            }
        }
        for (name, col) in &src.vertex_attrs {
            if name == "point_ref" || name == "N" || name == "tangent" {
                continue;
            }
            let rule = src.get_attr_interp_rule(AttrDomain::Vertex, name);
            let mut out = AttrColumn::new_default(col.kind(), dst.vertex_count);
            for (vi, &(t, b)) in corner_samples.iter().enumerate() {
                let idx = gt.verts[t as usize].map(|v| v as usize);
                if let Some(v) = col.interpolate_barycentric(idx, b, rule, &src.interner) {
                    out.set_value(vi, v);
                }
            }
            dst.vertex_attrs.insert(name.clone(), out);
        }
        for (name, col) in &src.prim_attrs {
            let mut out = AttrColumn::new_default(col.kind(), dst.prim_count);
            for (fi, &sp) in prim_src.iter().enumerate() {
                out.copy_from(fi, col, sp as usize);
            }
            dst.prim_attrs.insert(name.clone(), out);
        }
        for (name, g) in &src.prim_groups {
            for (fi, &sp) in prim_src.iter().enumerate() {
                if g.contains(sp as usize) {
                    dst.set_group_member(GroupDomain::Prim, name, fi, true);
                }
            }
        }
    }
    dst.rebuild_edge_table();
    // edge groups: output edge belongs if both endpoints and midpoint lie on group edges
    let tol = spec.target_edge_m * 0.01 + 1e-6;
    for (name, g) in &src.edge_groups {
        let pairs: Vec<[u32; 2]> = g
            .iter_set_bits()
            .filter_map(|e| src.edge_table.get(e).copied())
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let sq = SegQuery::new(
            pairs
                .iter()
                .map(|e| src.point_position(e[0] as usize))
                .collect(),
            pairs
                .iter()
                .map(|e| src.point_position(e[1] as usize))
                .collect(),
            pairs.clone(),
        );
        let on = |p: Vec3| sq.closest(p).is_some_and(|(_, _, _, d)| d <= tol);
        let table = dst.edge_table.clone();
        for (ei, e) in table.iter().enumerate() {
            let (a, b) = (rm.positions[e[0] as usize], rm.positions[e[1] as usize]);
            if on(a) && on(b) && on((a + b) * 0.5) {
                dst.set_group_member(GroupDomain::Edge, name, ei, true);
            }
        }
    }
    // feature edges of the output as an edge group for downstream nodes
    for e in &rm.feature_edges {
        if let Some(&ei) = dst.edge_index_map.get(&[e[0].min(e[1]), e[0].max(e[1])]) {
            dst.set_group_member(GroupDomain::Edge, "remesh_feature", ei, true);
        }
    }

    let mut unclaimed = Vec::new();
    let polylines = src
        .primitives
        .iter()
        .filter(|p| matches!(p, GeoPrimKind::Polyline { .. }))
        .count();
    if polylines > 0 {
        unclaimed.push(format!("{polylines} polyline primitive(s)"));
    }
    if !src.packed_payloads.is_empty() {
        unclaimed.push(format!("{} packed primitive(s)", src.packed_payloads.len()));
    }
    if !src.vdb_volumes.is_empty() {
        unclaimed.push(format!("{} VDB primitive(s)", src.vdb_volumes.len()));
    }
    if !src.loose_edges.is_empty() {
        unclaimed.push(format!("{} loose edge(s)", src.loose_edges.len()));
    }
    report.unclaimed = unclaimed;
    (dst, report)
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::geo_detail::AttrInterpRule;
    use crate::primitives::primitive_ico_sphere;

    pub(crate) fn mesh_tris(m: &crate::mesh::PolyMesh) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut tris = Vec::new();
        for f in &m.faces {
            for k in 1..f.verts.len() - 1 {
                tris.push([f.verts[0], f.verts[k], f.verts[k + 1]]);
            }
        }
        (m.positions.clone(), tris)
    }

    /// Box `[-1,1]^3` with every edge chamfered by `c` (6 + 12 + 8 faces), outward CCW.
    pub(crate) fn chamfered_box(c: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let s = 1.0 - c;
        let mut pos = Vec::new();
        for &sx in &[-1.0f32, 1.0] {
            for &sy in &[-1.0f32, 1.0] {
                for &sz in &[-1.0f32, 1.0] {
                    pos.push(Vec3::new(sx, sy * s, sz * s));
                    pos.push(Vec3::new(sx * s, sy, sz * s));
                    pos.push(Vec3::new(sx * s, sy * s, sz));
                }
            }
        }
        // faces = groups of points sharing a supporting plane n·p = h (convex hull planes)
        let mut planes: Vec<Vec3> = Vec::new();
        for ax in 0..3 {
            for &sg in &[-1.0f32, 1.0] {
                let mut n = Vec3::ZERO;
                n[ax] = sg;
                planes.push(n);
            }
        }
        for ax in 0..3 {
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            for &su in &[-1.0f32, 1.0] {
                for &sv in &[-1.0f32, 1.0] {
                    let mut n = Vec3::ZERO;
                    n[u] = su;
                    n[v] = sv;
                    planes.push(n.normalize());
                }
            }
        }
        for &sx in &[-1.0f32, 1.0] {
            for &sy in &[-1.0f32, 1.0] {
                for &sz in &[-1.0f32, 1.0] {
                    planes.push(Vec3::new(sx, sy, sz).normalize());
                }
            }
        }
        let mut tris = Vec::new();
        for n in planes {
            let h = pos
                .iter()
                .map(|p| p.dot(n))
                .fold(f32::NEG_INFINITY, f32::max);
            let mut face: Vec<u32> = (0..pos.len() as u32)
                .filter(|&i| (pos[i as usize].dot(n) - h).abs() < 1e-5)
                .collect();
            let cen = face.iter().map(|&i| pos[i as usize]).sum::<Vec3>() / face.len() as f32;
            let bu = n.any_orthonormal_vector();
            let bv = n.cross(bu);
            face.sort_by(|&a, &b| {
                let da = pos[a as usize] - cen;
                let db = pos[b as usize] - cen;
                da.dot(bv)
                    .atan2(da.dot(bu))
                    .total_cmp(&db.dot(bv).atan2(db.dot(bu)))
            });
            for k in 1..face.len() - 1 {
                tris.push([face[0], face[k], face[k + 1]]);
            }
        }
        (pos, tris)
    }

    fn sphere_input() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        mesh_tris(&primitive_ico_sphere(1.0, 3))
    }

    #[test]
    fn remesh_sphere_edge_length_histogram() {
        let (p, t) = sphere_input();
        let spec = RemeshSpec {
            target_edge_m: 0.1,
            ..Default::default()
        };
        let r = remesh_triangles(&p, &t, &[], &spec);
        let rep = &r.report;
        assert!(
            (rep.mean_edge_m - 0.1).abs() < 0.012,
            "mean {}",
            rep.mean_edge_m
        );
        assert!(
            rep.edges_within_tolerance > 0.97,
            "within {}",
            rep.edges_within_tolerance
        );
        assert!(rep.edge_length_cv < 0.2, "cv {}", rep.edge_length_cv);
        assert!(rep.closed_output && rep.manifold_output);
        assert!(
            rep.hausdorff_out_to_in_m < 0.01,
            "h1 {}",
            rep.hausdorff_out_to_in_m
        );
        assert!(
            rep.hausdorff_in_to_out_m < 0.01,
            "h2 {}",
            rep.hausdorff_in_to_out_m
        );
        assert!(
            rep.min_triangle_angle_deg > 15.0,
            "min angle {}",
            rep.min_triangle_angle_deg
        );
    }

    #[test]
    fn remesh_beveled_box_preserves_features() {
        let (p, t) = chamfered_box(0.3);
        let spec = RemeshSpec {
            target_edge_m: 0.08,
            ..Default::default()
        };
        let r = remesh_triangles(&p, &t, &[], &spec);
        let rep = &r.report;
        assert!(rep.closed_output && rep.manifold_output, "{rep:?}");
        assert!(
            rep.edges_within_tolerance > 0.9,
            "within {}",
            rep.edges_within_tolerance
        );
        assert!(
            rep.hausdorff_out_to_in_m < 1e-3,
            "h1 {}",
            rep.hausdorff_out_to_in_m
        );
        assert!(
            rep.hausdorff_in_to_out_m < 1e-3,
            "h2 {}",
            rep.hausdorff_in_to_out_m
        );
        // every input corner survives exactly
        for q in &p {
            assert!(
                r.positions.iter().any(|x| x.distance(*q) < 1e-5),
                "lost corner {q}"
            );
        }
        // feature network: output feature edges lie on input feature segments and keep
        // the 45°/35° dihedral (the two adjacent faces keep distinct normals)
        let inc = edge_incidence(
            &r.polygons
                .iter()
                .map(|p| [p[0], p[1], p[2]])
                .collect::<Vec<_>>(),
        );
        let mut sharp = 0;
        for e in &r.feature_edges {
            let k = ek(e[0], e[1]);
            let fs: Vec<u32> = inc.iter().filter(|x| x.0 == k).map(|x| x.1).collect();
            if fs.len() == 2 {
                let n1 = tri_cross(
                    &r.positions,
                    [
                        r.polygons[fs[0] as usize][0],
                        r.polygons[fs[0] as usize][1],
                        r.polygons[fs[0] as usize][2],
                    ],
                )
                .normalize();
                let n2 = tri_cross(
                    &r.positions,
                    [
                        r.polygons[fs[1] as usize][0],
                        r.polygons[fs[1] as usize][1],
                        r.polygons[fs[1] as usize][2],
                    ],
                )
                .normalize();
                let ang = n1.dot(n2).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(ang > 34.0, "feature dihedral collapsed to {ang}");
                sharp += 1;
            }
        }
        // 24 chamfer-to-face edges of length 2(1-c) + 24 corner-triangle edges of length c·√2
        let feat_len: f32 = r
            .feature_edges
            .iter()
            .map(|e| r.positions[e[0] as usize].distance(r.positions[e[1] as usize]))
            .sum();
        let expected = 24.0 * 2.0 * 0.7 + 24.0 * 0.3 * 2f32.sqrt();
        assert!(
            (feat_len - expected).abs() < 1e-3,
            "feature length {feat_len} vs {expected}"
        );
        assert!(sharp > 0);
    }

    #[test]
    fn remesh_is_bit_identical_on_repeat() {
        let (p, t) = chamfered_box(0.25);
        let spec = RemeshSpec {
            target_edge_m: 0.1,
            adaptive: 0.5,
            topology: RemeshTopology::QuadDominant,
            ..Default::default()
        };
        let a = remesh_triangles(&p, &t, &[], &spec);
        let b = remesh_triangles(&p, &t, &[], &spec);
        assert_eq!(a.polygons, b.polygons);
        let bits = |m: &RemeshMesh| {
            m.positions
                .iter()
                .flat_map(|v| v.to_array().map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn remesh_adaptive_refines_curvature() {
        // flat-ish ellipsoid: strongly curved rim, flat caps
        // (the UV-sphere primitive has inconsistently wound caps, so use the icosphere)
        let (mut p, t) = mesh_tris(&primitive_ico_sphere(1.0, 4));
        for q in &mut p {
            q.y *= 0.25;
        }
        let uni = remesh_triangles(
            &p,
            &t,
            &[],
            &RemeshSpec {
                target_edge_m: 0.1,
                feature_angle_deg: 80.0,
                ..Default::default()
            },
        );
        let ada = remesh_triangles(
            &p,
            &t,
            &[],
            &RemeshSpec {
                target_edge_m: 0.1,
                adaptive: 1.0,
                feature_angle_deg: 80.0,
                ..Default::default()
            },
        );
        assert!(
            ada.report.closed_output && ada.report.manifold_output,
            "{:?}",
            ada.report
        );
        // rim edges (|y| small) are shorter than cap edges in adaptive mode
        let mean = |m: &RemeshMesh, rim: bool| {
            let mut s = 0.0;
            let mut n = 0.0;
            for p in &m.polygons {
                for k in 0..p.len() {
                    let (a, b) = (
                        m.positions[p[k] as usize],
                        m.positions[p[(k + 1) % p.len()] as usize],
                    );
                    let mid = (a + b) * 0.5;
                    if (mid.y.abs() < 0.05) == rim && (rim || mid.y.abs() > 0.2) {
                        s += a.distance(b);
                        n += 1.0;
                    }
                }
            }
            s / n
        };
        assert!(
            mean(&ada, true) < 0.75 * mean(&ada, false),
            "rim {} cap {}",
            mean(&ada, true),
            mean(&ada, false)
        );
        assert!(ada.report.hausdorff_in_to_out_m <= uni.report.hausdorff_in_to_out_m * 1.5);
    }

    #[test]
    fn remesh_quad_dominant_sphere() {
        let (p, t) = sphere_input();
        let spec = RemeshSpec {
            target_edge_m: 0.1,
            topology: RemeshTopology::QuadDominant,
            ..Default::default()
        };
        let r = remesh_triangles(&p, &t, &[], &spec);
        assert!(
            r.report.quad_fraction > 0.75,
            "quad fraction {}",
            r.report.quad_fraction
        );
        assert!(r.report.closed_output && r.report.manifold_output);
        assert!(r.report.hausdorff_out_to_in_m < 0.01);
    }

    #[test]
    fn remesh_quad_dominant_box_aligns_to_features() {
        let (p, t) = chamfered_box(0.3);
        let spec = RemeshSpec {
            target_edge_m: 0.1,
            topology: RemeshTopology::QuadDominant,
            ..Default::default()
        };
        let r = remesh_triangles(&p, &t, &[], &spec);
        assert!(
            r.report.quad_fraction > 0.7,
            "quad fraction {}",
            r.report.quad_fraction
        );
        assert!(r.report.closed_output && r.report.manifold_output);
    }

    #[test]
    fn remesh_symmetry_is_exact() {
        let (mut p, t) = sphere_input();
        for q in &mut p {
            q.y *= 0.7;
            q.x += 0.05 * q.y; // break native symmetry of the input tessellation
        }
        let spec = RemeshSpec {
            target_edge_m: 0.12,
            symmetry_axis: Some(RemeshAxis::Z),
            ..Default::default()
        };
        let r = remesh_triangles(&p, &t, &[], &spec);
        assert!(
            r.report.closed_output && r.report.manifold_output,
            "{:?}",
            r.report
        );
        let mut keys: Vec<[i64; 3]> = r
            .positions
            .iter()
            .map(|v| {
                [
                    (v.x * 1e5).round() as i64,
                    (v.y * 1e5).round() as i64,
                    (v.z * 1e5).round() as i64,
                ]
            })
            .collect();
        keys.sort_unstable();
        for v in &r.positions {
            let m = [
                (v.x * 1e5).round() as i64,
                (v.y * 1e5).round() as i64,
                (-v.z * 1e5).round() as i64,
            ];
            assert!(keys.binary_search(&m).is_ok(), "no mirror for {v}");
        }
    }

    #[test]
    fn remesh_geo_transfers_attributes_and_groups() {
        let mut geo = GeoDetail::from_polymesh(&primitive_ico_sphere(1.0, 2));
        geo.ensure_attr(
            AttrDomain::Point,
            "heat",
            crate::geo_detail::AttrType::F32,
            AttrInterpRule::Lerp,
        );
        for i in 0..geo.point_count {
            let y = geo.point_position(i).y;
            if let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("heat") {
                c.set(i, y);
            }
        }
        for pi in 0..geo.prim_count {
            let first = match geo.primitives[pi] {
                GeoPrimKind::Polygon { vert_start, .. } => {
                    geo.point_position(geo.vertex_point_ref(vert_start as usize) as usize)
                }
                _ => Vec3::ZERO,
            };
            if first.x > 0.0 {
                geo.set_group_member(GroupDomain::Prim, "east", pi, true);
            }
            if let Some(AttrColumn::U32(c)) = geo.prim_attrs.get_mut("material_id") {
                c.set(pi, if first.x > 0.0 { 7 } else { 3 });
            }
        }
        let (out, rep) = remesh_geo(
            &geo,
            &RemeshSpec {
                target_edge_m: 0.15,
                ..Default::default()
            },
        );
        assert!(rep.closed_output);
        let Some(AttrColumn::F32(heat)) = out.point_attrs.get("heat") else {
            panic!("heat missing")
        };
        for i in 0..out.point_count {
            let y = out.point_position(i).y;
            assert!(
                (heat.get_or_default(i) - y).abs() < 0.02,
                "heat {} vs y {}",
                heat.get_or_default(i),
                y
            );
        }
        let g = out.prim_groups.get("east").expect("group transferred");
        let Some(AttrColumn::U32(mat)) = out.prim_attrs.get("material_id") else {
            panic!()
        };
        let mut agree = 0;
        for pi in 0..out.prim_count {
            if g.contains(pi) == (mat.get_or_default(pi) == 7) {
                agree += 1;
            }
        }
        assert_eq!(agree, out.prim_count);
        assert!(g.count_ones() > out.prim_count / 4 && g.count_ones() < out.prim_count * 3 / 4);
    }

    #[test]
    fn remesh_sop_node_cooks_in_dag() {
        use crate::sop_dag::{SopCache, SopDag, SopOp, SopPrimitiveKind};
        use crate::wrangle_vm::WrangleEvalContext;
        let mut dag = SopDag::new();
        let cube = dag.add_node(
            "cube",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0; 3],
                segments: 1,
                rings: 1,
            },
        );
        let rm = dag.add_node(
            "remesh",
            SopOp::Remesh {
                spec: RemeshSpec {
                    target_edge_m: 0.25,
                    topology: RemeshTopology::QuadDominant,
                    ..Default::default()
                },
            },
        );
        dag.connect(cube, 0, rm, 0).unwrap();
        dag.set_display_node(rm).unwrap();
        let mut cache = SopCache::new();
        let geo = dag
            .cook(&mut cache, &[], &WrangleEvalContext::default())
            .unwrap();
        assert!(geo.prim_count > 100, "prims {}", geo.prim_count);
        let feat = geo
            .edge_groups
            .get("remesh_feature")
            .expect("feature group");
        // 12 cube edges of length 2 at target 0.25 -> 8 segments each
        assert_eq!(feat.count_ones(), 96);
        let (mn, mx) = geo.bounding_box();
        assert!(
            (mn + Vec3::ONE).abs().max_element() < 1e-4
                && (mx - Vec3::ONE).abs().max_element() < 1e-4
        );
    }

    /// `cargo test -p foreplay-polyamour --release --lib remesh_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn remesh_bench_50k() {
        let (p0, t0) = mesh_tris(&primitive_ico_sphere(1.0, 5));
        // 82k-triangle irregular input: densify, then jitter tangentially
        let dense = remesh_triangles(
            &p0,
            &t0,
            &[],
            &RemeshSpec {
                target_edge_m: 0.0175,
                ..Default::default()
            },
        );
        let p: Vec<Vec3> = dense
            .positions
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let j = ((i as f32 * 12.9898).sin() * 43758.547).fract() * 0.006;
                (*v + v.any_orthonormal_vector() * j).normalize()
            })
            .collect();
        let t: Vec<[u32; 3]> = dense.polygons.iter().map(|q| [q[0], q[1], q[2]]).collect();
        let n_in = t.len();
        for (target, topo) in [
            (0.022, RemeshTopology::Triangles),
            (0.022, RemeshTopology::QuadDominant),
            (0.03, RemeshTopology::Triangles),
        ] {
            let spec = RemeshSpec {
                target_edge_m: target,
                topology: topo,
                ..Default::default()
            };
            let t0 = std::time::Instant::now();
            let r = remesh_triangles(&p, &t, &[], &spec);
            let dt = t0.elapsed();
            println!(
                "remesh in={} tris target={} {:?}: out tris={} quads={} in {:.3}s (within={:.3}, h={:.5}, min_angle={:.1})",
                n_in,
                target,
                topo,
                r.report.output_triangles,
                r.report.output_quads,
                dt.as_secs_f64(),
                r.report.edges_within_tolerance,
                r.report.hausdorff_out_to_in_m,
                r.report.min_triangle_angle_deg
            );
        }
    }
}
