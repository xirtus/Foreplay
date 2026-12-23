// SPDX-License-Identifier: MPL-2.0
//! Polymour modelling SOP kernels (`foreplay-polyamour::sop_modeling`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Original Rust implementations of the hard-surface modelling operators that the Polymour
//! overhaul register calls T01 (PolyBevel), T02 (PolyExtrude), T11 (bridge / fill) and T17
//! (subdivide with creases). Behaviour was studied only from public SideFX manual pages; no
//! SideFX text, code or assets are reproduced. See `docs/design/polymour-overhaul/rea/`.
//!
//! Every kernel works on [`GeoDetail`] polygon primitives and shares one output builder
//! ([`emit`]) with these real-time guarantees:
//!
//! * **Stable ids.** Surviving source primitives keep their primitive index; surviving source
//!   points keep their relative order. New elements are appended. Every kernel returns a
//!   [`TopoDelta`] listing created (with parent), removed, remapped and modified points and
//!   primitives.
//! * **Attribute policy.** Every point, vertex and primitive attribute of the input survives.
//!   New points and vertices are weighted blends of source elements (floats blend, integers /
//!   strings copy their dominant parent, `OrBitmask` / `Max` combine), new primitives copy
//!   their parent primitive. Groups follow parents; edge groups follow the source edge an
//!   output edge lies on.
//! * **Determinism.** Only ordered containers and fixed iteration orders are used, so a
//!   repeat cook is bit-identical.
//! * **Normals.** Vertex `N` of every touched primitive is recomputed (flat or smooth from the
//!   primitive's `smooth` flag); untouched primitives keep their authored normals.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain, PagedColumn,
};
use crate::topo_delta::{TopoDelta, TopoDomain};
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// Delta + diagnostics
// ---------------------------------------------------------------------------------------------

/// Per-element bookkeeping produced by [`emit`]; converted to the crate-wide
/// [`TopoDelta`] at the public kernel boundary ([`EmitDelta::into_topo_delta`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct EmitDelta {
    /// For every output point, the dominant source point it was derived from.
    point_parent: Vec<u32>,
    /// Output points that did not exist in the source (new ids).
    points_created: Vec<u32>,
    /// Output points that are source points but moved or were re-derived.
    points_modified: Vec<u32>,
    /// Source point index -> output point index (`None` = removed).
    point_remap: Vec<Option<u32>>,
    /// For every output primitive, its parent source primitive.
    prim_parent: Vec<u32>,
    /// Output primitives that are new.
    prims_created: Vec<u32>,
    /// Output primitives that kept their source id but changed topology or position.
    prims_modified: Vec<u32>,
    /// Source primitive index -> output primitive that kept its id (`None` = removed).
    prim_remap: Vec<Option<u32>>,
}

impl EmitDelta {
    /// Chains `self` (source -> mid) with `next` (mid -> output) into source -> output.
    fn then(self, next: EmitDelta) -> EmitDelta {
        let compose = |remap: &[Option<u32>], next_remap: &[Option<u32>]| -> Vec<Option<u32>> {
            remap
                .iter()
                .map(|m| m.and_then(|m| next_remap.get(m as usize).copied().flatten()))
                .collect()
        };
        let parent = |first: &[u32], second: &[u32]| -> Vec<u32> {
            second
                .iter()
                .map(|&p| first.get(p as usize).copied().unwrap_or(p))
                .collect()
        };
        // An output element is "created" unless it is the image of a source element.
        let point_remap = compose(&self.point_remap, &next.point_remap);
        let prim_remap = compose(&self.prim_remap, &next.prim_remap);
        let survivors =
            |remap: &[Option<u32>]| -> BTreeSet<u32> { remap.iter().flatten().copied().collect() };
        let (pt_surv, prim_surv) = (survivors(&point_remap), survivors(&prim_remap));
        let created = |len: usize, surv: &BTreeSet<u32>| -> Vec<u32> {
            (0..len as u32).filter(|i| !surv.contains(i)).collect()
        };
        // A survivor is modified if any pass modified it (mid ids follow `next`'s remap).
        let modified =
            |first: &[u32], next_remap: &[Option<u32>], second: &[u32], surv: &BTreeSet<u32>| {
                let mut v: Vec<u32> = first
                    .iter()
                    .filter_map(|&m| next_remap.get(m as usize).copied().flatten())
                    .chain(second.iter().copied())
                    .filter(|i| surv.contains(i))
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            };
        let points_modified = modified(
            &self.points_modified,
            &next.point_remap,
            &next.points_modified,
            &pt_surv,
        );
        let prims_modified = modified(
            &self.prims_modified,
            &next.prim_remap,
            &next.prims_modified,
            &prim_surv,
        );
        EmitDelta {
            points_created: created(next.point_parent.len(), &pt_surv),
            prims_created: created(next.prim_parent.len(), &prim_surv),
            point_parent: parent(&self.point_parent, &next.point_parent),
            prim_parent: parent(&self.prim_parent, &next.prim_parent),
            points_modified,
            prims_modified,
            point_remap,
            prim_remap,
        }
    }

    /// Point and primitive changes as a [`TopoDelta`]. Vertices and edges are rebuilt for every
    /// touched primitive and are not tracked individually; key face-varying data on
    /// `(primitive, corner)` instead.
    fn into_topo_delta(self) -> TopoDelta {
        let mut delta = TopoDelta::identity();
        for (domain, remap, created, parents, modified) in [
            (
                TopoDomain::Point,
                &self.point_remap,
                &self.points_created,
                &self.point_parent,
                &self.points_modified,
            ),
            (
                TopoDomain::Primitive,
                &self.prim_remap,
                &self.prims_created,
                &self.prim_parent,
                &self.prims_modified,
            ),
        ] {
            for (old, new) in remap.iter().enumerate() {
                match new {
                    Some(n) => delta.push_remapped(domain, old as u32, *n),
                    None => delta.push_removed(domain, old as u32),
                }
            }
            for &n in created {
                delta.push_created(domain, n, parents.get(n as usize).copied());
            }
            for &n in modified {
                delta.push_modified(domain, n);
            }
        }
        delta.normalize();
        delta
    }
}

/// Watertightness / manifoldness summary of polygon primitives.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifoldReport {
    pub polygons: usize,
    pub edges: usize,
    /// Edges used by exactly one polygon.
    pub boundary_edges: usize,
    /// Edges used by more than two polygons.
    pub non_manifold_edges: usize,
    /// Directed edges used twice (inconsistent winding).
    pub inconsistent_edges: usize,
    /// Polygons with fewer than 3 distinct points or ~zero area.
    pub degenerate_polygons: usize,
    /// Points referenced by no primitive.
    pub orphan_points: usize,
}

impl ManifoldReport {
    /// Closed, 2-manifold and consistently oriented.
    pub fn is_watertight(&self) -> bool {
        self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.inconsistent_edges == 0
            && self.degenerate_polygons == 0
    }
}

/// Computes a [`ManifoldReport`] over the polygon primitives of `geo`.
pub fn manifold_report(geo: &GeoDetail) -> ManifoldReport {
    let polys = collect_polys(geo);
    let mut directed: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut undirected: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut report = ManifoldReport {
        polygons: polys.len(),
        ..Default::default()
    };
    let mut used = vec![false; geo.point_count];
    for poly in &polys {
        let distinct: BTreeSet<u32> = poly.pts.iter().copied().collect();
        let area = newell(geo, &poly.pts).length() * 0.5;
        if distinct.len() < 3 || distinct.len() != poly.pts.len() || area < 1e-10 {
            report.degenerate_polygons += 1;
        }
        let n = poly.pts.len();
        for i in 0..n {
            let a = poly.pts[i];
            let b = poly.pts[(i + 1) % n];
            if let Some(u) = used.get_mut(a as usize) {
                *u = true;
            }
            *directed.entry((a, b)).or_default() += 1;
            *undirected.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    for prim in &geo.primitives {
        if let GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        } = *prim
        {
            for k in 0..vert_count as usize {
                let p = geo.vertex_point_ref(vert_start as usize + k) as usize;
                if let Some(u) = used.get_mut(p) {
                    *u = true;
                }
            }
        }
    }
    report.edges = undirected.len();
    report.boundary_edges = undirected.values().filter(|&&c| c == 1).count();
    report.non_manifold_edges = undirected.values().filter(|&&c| c > 2).count();
    report.inconsistent_edges = directed.values().filter(|&&c| c > 1).count();
    report.orphan_points = used.iter().filter(|u| !**u).count();
    report
}

// ---------------------------------------------------------------------------------------------
// Source topology helpers
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Poly {
    pub(crate) prim: u32,
    pub(crate) vstart: u32,
    pub(crate) pts: Vec<u32>,
}

impl Poly {
    pub(crate) fn vtx(&self, corner: usize) -> u32 {
        self.vstart + corner as u32
    }
    pub(crate) fn prev(&self, corner: usize) -> usize {
        (corner + self.pts.len() - 1) % self.pts.len()
    }
    pub(crate) fn next(&self, corner: usize) -> usize {
        (corner + 1) % self.pts.len()
    }
}

pub(crate) fn collect_polys(geo: &GeoDetail) -> Vec<Poly> {
    let mut out = Vec::with_capacity(geo.primitives.len());
    let refs = geo.point_refs();
    let point_ref = |v: usize| refs.get(v).copied().unwrap_or(0);
    for (prim, kind) in geo.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *kind
        {
            let pts = (0..vert_count as usize)
                .map(|k| point_ref(vert_start as usize + k))
                .collect();
            out.push(Poly {
                prim: prim as u32,
                vstart: vert_start,
                pts,
            });
        }
    }
    out
}

/// Unnormalised Newell normal (length = 2 * area).
pub(crate) fn newell(geo: &GeoDetail, pts: &[u32]) -> Vec3 {
    newell_pos(
        &pts.iter()
            .map(|&p| geo.point_position(p as usize))
            .collect::<Vec<_>>(),
    )
}

pub(crate) fn newell_pos(pos: &[Vec3]) -> Vec3 {
    let n = pos.len();
    let mut nrm = Vec3::ZERO;
    for i in 0..n {
        let a = pos[i];
        let b = pos[(i + 1) % n];
        nrm.x += (a.y - b.y) * (a.z + b.z);
        nrm.y += (a.z - b.z) * (a.x + b.x);
        nrm.z += (a.x - b.x) * (a.y + b.y);
    }
    nrm
}

/// Directed half-edge `(from, to)` -> list of `(poly index, corner index of from)`, sorted by
/// edge. One row per `from` point.
#[derive(Clone, Debug)]
pub(crate) struct HalfEdges {
    start: Vec<u32>,
    to: Vec<u32>,
    uses: Vec<(usize, usize)>,
    edges: usize,
}

impl HalfEdges {
    /// Range of the uses of `(a, b)`.
    fn span(&self, a: u32, b: u32) -> Option<std::ops::Range<usize>> {
        let s = *self.start.get(a as usize)? as usize;
        let e = *self.start.get(a as usize + 1)? as usize;
        let row = &self.to[s..e];
        let i = if row.len() > 16 {
            row.partition_point(|&t| t < b)
        } else {
            row.iter().position(|&t| t >= b)?
        };
        if row.get(i) != Some(&b) {
            return None;
        }
        let n = row[i..].iter().take_while(|&&t| t == b).count();
        Some(s + i..s + i + n)
    }

    pub(crate) fn get(&self, e: &(u32, u32)) -> Option<&[(usize, usize)]> {
        self.span(e.0, e.1).map(|r| &self.uses[r])
    }

    pub(crate) fn contains_key(&self, e: &(u32, u32)) -> bool {
        self.span(e.0, e.1).is_some()
    }

    /// Number of the first use of `(a, b)`, below [`Self::slots`]. A dense key for tables.
    pub(crate) fn slot(&self, a: u32, b: u32) -> Option<usize> {
        self.span(a, b).map(|r| r.start)
    }

    pub(crate) fn slots(&self) -> usize {
        self.uses.len()
    }

    /// Number of different half-edges.
    pub(crate) fn len(&self) -> usize {
        self.edges
    }

    /// Edges with their uses, rising.
    pub(crate) fn iter(&self) -> impl Iterator<Item = ((u32, u32), &[(usize, usize)])> + '_ {
        let mut a = 0;
        let mut i = 0;
        std::iter::from_fn(move || {
            let &b = self.to.get(i)?;
            while self.start[a + 1] as usize <= i {
                a += 1;
            }
            let end = self.start[a + 1] as usize;
            let from = i;
            while i < end && self.to[i] == b {
                i += 1;
            }
            Some(((a as u32, b), &self.uses[from..i]))
        })
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.iter().map(|e| e.0)
    }
}

pub(crate) fn half_edges(polys: &[Poly]) -> HalfEdges {
    let points = polys
        .iter()
        .flat_map(|p| &p.pts)
        .max()
        .map_or(0, |m| *m as usize + 1);
    let corners: usize = polys.iter().map(|p| p.pts.len()).sum();
    let mut start = vec![0u32; points + 1];
    for &p in polys.iter().flat_map(|p| &p.pts) {
        start[p as usize + 1] += 1;
    }
    for i in 0..points {
        start[i + 1] += start[i];
    }
    let mut at = start.clone();
    let mut all = vec![(0u32, (0usize, 0usize)); corners];
    for (pi, poly) in polys.iter().enumerate() {
        for c in 0..poly.pts.len() {
            let k = &mut at[poly.pts[c] as usize];
            all[*k as usize] = (poly.pts[poly.next(c)], (pi, c));
            *k += 1;
        }
    }
    let mut edges = 0;
    for w in start.windows(2) {
        // `(poly, corner)` rises already, so a plain sort keeps the order of the uses
        let row = &mut all[w[0] as usize..w[1] as usize];
        row.sort_unstable();
        edges += row.chunk_by(|x, y| x.0 == y.0).count();
    }
    let (to, uses) = all.into_iter().unzip();
    HalfEdges {
        start,
        to,
        uses,
        edges,
    }
}

pub(crate) fn single(he: &HalfEdges, a: u32, b: u32) -> Option<(usize, usize)> {
    match he.get(&(a, b)) {
        Some(v) if v.len() == 1 => Some(v[0]),
        _ => None,
    }
}

/// An edge is manifold when it has exactly one half-edge in each direction.
pub(crate) fn is_manifold_edge(he: &HalfEdges, a: u32, b: u32) -> bool {
    single(he, a, b).is_some() && single(he, b, a).is_some()
}

/// Corners of each point: point -> sorted list of `(poly, corner)`.
pub(crate) fn point_corners(polys: &[Poly], point_count: usize) -> Vec<Vec<(usize, usize)>> {
    let mut out = vec![Vec::new(); point_count];
    for (pi, poly) in polys.iter().enumerate() {
        for (c, &p) in poly.pts.iter().enumerate() {
            if let Some(slot) = out.get_mut(p as usize) {
                slot.push((pi, c));
            }
        }
    }
    out
}

/// Closed, consistently oriented fan of corners around `v`, ordered so that corner `k+1`'s
/// incoming edge is corner `k`'s outgoing edge. `None` for boundary / non-manifold points.
fn closed_fan(
    polys: &[Poly],
    he: &HalfEdges,
    corners: &[(usize, usize)],
    v: u32,
) -> Option<Vec<(usize, usize)>> {
    let &start = corners.first()?;
    let mut fan = vec![start];
    let mut cur = start;
    loop {
        let poly = &polys[cur.0];
        let b = poly.pts[poly.next(cur.1)];
        if !is_manifold_edge(he, v, b) {
            return None;
        }
        let (g, j) = single(he, b, v)?;
        let next = (g, polys[g].next(j));
        if next == start {
            break;
        }
        if fan.len() > corners.len() {
            return None;
        }
        fan.push(next);
        cur = next;
    }
    (fan.len() == corners.len()).then_some(fan)
}

/// Boundary half-edges `(a, b)` of polygon primitives (no opposite half-edge) traced into
/// loops in deterministic order. Each loop lists points in the order the faces use them.
fn boundary_loops(polys: &[Poly], he: &HalfEdges) -> Vec<Vec<(u32, usize, usize)>> {
    let mut next_of: BTreeMap<u32, Vec<(u32, usize, usize)>> = BTreeMap::new();
    for ((a, b), uses) in he.iter() {
        if uses.len() == 1 && !he.contains_key(&(b, a)) {
            next_of
                .entry(a)
                .or_default()
                .push((b, uses[0].0, uses[0].1));
        }
    }
    let _ = polys;
    let mut used: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut loops = Vec::new();
    let starts: Vec<(u32, u32, usize, usize)> = next_of
        .iter()
        .flat_map(|(&a, outs)| outs.iter().map(move |&(b, p, c)| (a, b, p, c)))
        .collect();
    for (a0, b0, p0, c0) in starts {
        if used.contains(&(a0, b0)) {
            continue;
        }
        let mut lp = vec![(a0, p0, c0)];
        used.insert((a0, b0));
        let mut cur = b0;
        let mut closed = false;
        for _ in 0..he.len() {
            if cur == a0 {
                closed = true;
                break;
            }
            let Some(outs) = next_of.get(&cur) else { break };
            let Some(&(nb, p, c)) = outs.iter().find(|(nb, _, _)| !used.contains(&(cur, *nb)))
            else {
                break;
            };
            used.insert((cur, nb));
            lp.push((cur, p, c));
            cur = nb;
        }
        if closed && lp.len() >= 3 {
            loops.push(lp);
        }
    }
    loops
}

fn group_points(geo: &GeoDetail, name: &Option<String>) -> Option<BTreeSet<u32>> {
    let name = name.as_ref()?;
    Some(
        geo.point_groups
            .get(name)
            .map(|g| g.iter_set_bits().map(|i| i as u32).collect())
            .unwrap_or_default(),
    )
}

pub(crate) fn group_prims(geo: &GeoDetail, name: &Option<String>) -> Option<BTreeSet<u32>> {
    let name = name.as_ref()?;
    Some(
        geo.prim_groups
            .get(name)
            .map(|g| g.iter_set_bits().map(|i| i as u32).collect())
            .unwrap_or_default(),
    )
}

pub(crate) fn point_f32(geo: &GeoDetail, name: &str, pt: u32) -> Option<f32> {
    match geo.point_attrs.get(name)? {
        AttrColumn::F32(c) => c.get(pt as usize),
        AttrColumn::I32(c) => c.get(pt as usize).map(|v| v as f32),
        AttrColumn::U32(c) => c.get(pt as usize).map(|v| v as f32),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Output builder
// ---------------------------------------------------------------------------------------------

/// Weights of a [`Blend`]. Up to four stay in place, so most blends need no allocation.
#[derive(Clone)]
pub(crate) enum Weights {
    Few([(u32, f32); 4], u8),
    Many(Vec<(u32, f32)>),
}

impl std::ops::Deref for Weights {
    type Target = [(u32, f32)];
    fn deref(&self) -> &[(u32, f32)] {
        match self {
            Self::Few(w, n) => &w[..*n as usize],
            Self::Many(w) => w,
        }
    }
}

impl std::fmt::Debug for Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl PartialEq for Weights {
    fn eq(&self, o: &Self) -> bool {
        **self == **o
    }
}

impl FromIterator<(u32, f32)> for Weights {
    fn from_iter<I: IntoIterator<Item = (u32, f32)>>(it: I) -> Self {
        let mut few = [(0, 0.0); 4];
        let mut it = it.into_iter();
        let mut n = 0;
        while let Some(x) = it.next() {
            if n == few.len() {
                let mut many = few.to_vec();
                many.push(x);
                many.extend(it);
                return Self::Many(many);
            }
            few[n] = x;
            n += 1;
        }
        Self::Few(few, n as u8)
    }
}

/// Weighted combination of source elements with an explicit dominant parent.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Blend {
    pub(crate) dom: u32,
    pub(crate) w: Weights,
}

impl Blend {
    pub(crate) fn one(i: u32) -> Self {
        Self {
            dom: i,
            w: Weights::Few([(i, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)], 1),
        }
    }

    pub(crate) fn from_map(dom: u32, map: &BTreeMap<u32, f64>) -> Self {
        let total: f64 = map.values().sum();
        let norm = if total.abs() > 1e-12 { total } else { 1.0 };
        Self {
            dom,
            w: map
                .iter()
                .filter(|(_, w)| w.abs() > 1e-12)
                .map(|(&i, &w)| (i, (w / norm) as f32))
                .collect(),
        }
    }

    /// Same result as [`Self::from_map`] on the summed weights, without building a map.
    fn from_sorted(dom: u32, w: &[(u32, f64)]) -> Self {
        let total: f64 = w.iter().map(|x| x.1).sum();
        let norm = if total.abs() > 1e-12 { total } else { 1.0 };
        Self {
            dom,
            w: w.iter()
                .filter(|(_, w)| w.abs() > 1e-12)
                .map(|&(i, w)| (i, (w / norm) as f32))
                .collect(),
        }
    }

    pub(crate) fn weighted(dom: u32, items: &[(u32, f32)]) -> Self {
        Self::sum(dom, items.iter().copied())
    }

    /// Adds up the weights per source element and scales them to one.
    pub(crate) fn sum(dom: u32, items: impl Iterator<Item = (u32, f32)>) -> Self {
        let mut few = [(0u32, 0.0f64); 16];
        let mut many: Vec<(u32, f64)> = Vec::new();
        let mut n = 0;
        for (i, w) in items {
            if many.is_empty() {
                let k = few[..n].partition_point(|x| x.0 < i);
                if k < n && few[k].0 == i {
                    few[k].1 += w as f64;
                    continue;
                }
                if n < few.len() {
                    few.copy_within(k..n, k + 1);
                    few[k] = (i, w as f64);
                    n += 1;
                    continue;
                }
                many = few.to_vec();
            }
            match many.binary_search_by_key(&i, |x| x.0) {
                Ok(k) => many[k].1 += w as f64,
                Err(k) => many.insert(k, (i, w as f64)),
            }
        }
        Self::from_sorted(dom, if many.is_empty() { &few[..n] } else { &many })
    }

    pub(crate) fn lerp(a: &Blend, b: &Blend, t: f32) -> Blend {
        Self::sum(
            if t < 0.5 { a.dom } else { b.dom },
            a.w.iter()
                .map(|&(i, w)| (i, w * (1.0 - t)))
                .chain(b.w.iter().map(|&(i, w)| (i, w * t))),
        )
    }
}

/// Which source element an output point lies on (drives edge-group inheritance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Carrier {
    Point(u32),
    Edge(u32, u32),
    Free,
}

#[derive(Clone, Debug)]
pub(crate) struct NewPt {
    pub(crate) blend: Blend,
    pub(crate) pos: Option<Vec3>,
    pub(crate) carrier: Carrier,
    /// Unchanged source point (identity).
    pub(crate) original: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct NewPoly {
    /// `None` = pass a non-polygon source primitive through unchanged.
    pub(crate) pts: Option<Vec<u32>>,
    pub(crate) vtx: Vec<Blend>,
    pub(crate) uv_override: Option<Vec<[f32; 2]>>,
    pub(crate) src_prim: u32,
    pub(crate) inherit_groups: bool,
    pub(crate) touched: bool,
    /// Primitive keeps the id of `src_prim` (as opposed to being a new primitive).
    pub(crate) keeps_id: bool,
    pub(crate) tags: Vec<Arc<str>>,
}

pub(crate) struct Build<'a> {
    pub(crate) src: &'a GeoDetail,
    pub(crate) pts: Vec<NewPt>,
    pub(crate) polys: Vec<NewPoly>,
    /// Named output edge groups as point pairs in builder point ids.
    pub(crate) edge_tags: Vec<(Arc<str>, u32, u32)>,
    /// Group names seen so far; all users of one name share it.
    names: Vec<Arc<str>>,
}

impl<'a> Build<'a> {
    /// Identity build: every source point and primitive passes through.
    pub(crate) fn identity(src: &'a GeoDetail) -> Self {
        let pts = (0..src.point_count as u32)
            .map(|i| NewPt {
                blend: Blend::one(i),
                pos: None,
                carrier: Carrier::Point(i),
                original: true,
            })
            .collect();
        let refs = src.point_refs();
        let mut polys = Vec::with_capacity(src.prim_count);
        for (prim, kind) in src.primitives.iter().enumerate() {
            let pts = if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *kind
            {
                Some(
                    (0..vert_count as usize)
                        .map(|k| refs.get(vert_start as usize + k).copied().unwrap_or(0))
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            let vtx = match *kind {
                GeoPrimKind::Polygon {
                    vert_start,
                    vert_count,
                } => (0..vert_count)
                    .map(|k| Blend::one(vert_start + k))
                    .collect(),
                _ => Vec::new(),
            };
            polys.push(NewPoly {
                pts,
                vtx,
                uv_override: None,
                src_prim: prim as u32,
                inherit_groups: true,
                touched: false,
                keeps_id: true,
                tags: Vec::new(),
            });
        }
        Self {
            src,
            pts,
            polys,
            edge_tags: Vec::new(),
            names: Vec::new(),
        }
    }

    pub(crate) fn add_pt(&mut self, blend: Blend, pos: Option<Vec3>, carrier: Carrier) -> u32 {
        self.pts.push(NewPt {
            blend,
            pos,
            carrier,
            original: false,
        });
        (self.pts.len() - 1) as u32
    }

    /// Shared copy of a group name.
    pub(crate) fn name(&mut self, name: &str) -> Arc<str> {
        if let Some(n) = self.names.iter().find(|n| ***n == *name) {
            return n.clone();
        }
        self.names.push(name.into());
        self.names[self.names.len() - 1].clone()
    }

    pub(crate) fn pos(&self, pt: u32) -> Vec3 {
        self.pos_of(&self.pts[pt as usize])
    }

    pub(crate) fn pos_of(&self, p: &NewPt) -> Vec3 {
        p.pos.unwrap_or_else(|| blend_pos(self.src, &p.blend))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_poly(
        &mut self,
        pts: Vec<u32>,
        vtx: Vec<Blend>,
        src_prim: u32,
        tag: Option<&str>,
    ) -> usize {
        let tags = tag.map(|t| vec![self.name(t)]).unwrap_or_default();
        self.polys.push(NewPoly {
            pts: Some(pts),
            vtx,
            uv_override: None,
            src_prim,
            inherit_groups: false,
            touched: true,
            keeps_id: false,
            tags,
        });
        self.polys.len() - 1
    }

    /// Tags every edge of a polygon carrying `tag` that is shared with a polygon that does not.
    pub(crate) fn tag_border_edges(&mut self, poly_tags: &[&str], edge_tag: &str) {
        // (start point -> end point, tagged) in polygon order; the last user of an edge wins
        let points = self.pts.len();
        let mut start = vec![0u32; points + 1];
        for &p in self.polys.iter().filter_map(|p| p.pts.as_ref()).flatten() {
            start[p as usize + 1] += 1;
        }
        for i in 0..points {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut row = vec![(0u32, false); start[points] as usize];
        for poly in &self.polys {
            let Some(pts) = &poly.pts else { continue };
            let tagged = poly.tags.iter().any(|t| poly_tags.contains(&&**t));
            let n = pts.len();
            for i in 0..n {
                let k = &mut fill[pts[i] as usize];
                row[*k as usize] = (pts[(i + 1) % n], tagged);
                *k += 1;
            }
        }
        let of = |p: u32| start[p as usize] as usize..start[p as usize + 1] as usize;
        let last = |a: u32, b: u32| row[of(a)].iter().rev().find(|r| r.0 == b).map(|r| r.1);
        let tag = self.name(edge_tag);
        let mut out: Vec<(Arc<str>, u32, u32)> = Vec::new();
        let mut ends: Vec<u32> = Vec::new();
        for a in 0..points as u32 {
            ends.clear();
            ends.extend(row[of(a)].iter().map(|r| r.0));
            ends.sort_unstable();
            ends.dedup();
            for &b in &ends {
                if last(a, b) == Some(true) && last(b, a) == Some(false) {
                    let (x, y) = (a.min(b), a.max(b));
                    if out.last().is_none_or(|o| (o.1, o.2) != (x, y)) {
                        out.push((tag.clone(), x, y));
                    }
                }
            }
        }
        self.edge_tags.extend(out);
    }
}

fn blend_pos(src: &GeoDetail, b: &Blend) -> Vec3 {
    b.w.iter()
        .map(|&(i, w)| src.point_position(i as usize) * w)
        .sum()
}

/// Writes the blend `get(i)` of `src` into `dst[i]` for every element, honouring the
/// attribute's interp rule.
fn blend_column<'b>(
    dst: &mut AttrColumn,
    src: &AttrColumn,
    rule: AttrInterpRule,
    get: impl Fn(usize) -> Option<&'b Blend> + Sync,
) {
    let linear = !matches!(rule, AttrInterpRule::CopyParent);
    macro_rules! float_blend {
        ($d:expr, $s:expr, $zero:expr, $n:expr, $post:expr) => {{
            let post: fn(&mut _) = $post;
            $d.set_each(|i| {
                let mut acc = $zero;
                let mut any = false;
                for &(i, w) in get(i)?.w.iter() {
                    if let Some(v) = $s.get(i as usize) {
                        any = true;
                        for k in 0..$n {
                            acc[k] += v[k] * w;
                        }
                    }
                }
                any.then(|| {
                    post(&mut acc);
                    acc
                })
            });
        }};
    }
    match (dst, src) {
        (AttrColumn::F32(d), AttrColumn::F32(s)) if linear => {
            if matches!(rule, AttrInterpRule::Max) {
                d.set_each(|i| {
                    let v = get(i)?
                        .w
                        .iter()
                        .filter_map(|&(i, _)| s.get(i as usize))
                        .fold(f32::NEG_INFINITY, f32::max);
                    v.is_finite().then_some(v)
                });
            } else {
                d.set_each(|i| {
                    let b = get(i)?;
                    Some(
                        b.w.iter()
                            .map(|&(i, w)| s.get_or_default(i as usize) * w)
                            .sum(),
                    )
                });
            }
        }
        (AttrColumn::Vec2(d), AttrColumn::Vec2(s)) if linear => {
            float_blend!(d, s, [0.0f32; 2], 2, |_a: &mut [f32; 2]| {})
        }
        (AttrColumn::Vec3(d), AttrColumn::Vec3(s)) if linear => {
            if matches!(rule, AttrInterpRule::RecomputeNormal) {
                float_blend!(d, s, [0.0f32; 3], 3, |a: &mut [f32; 3]| {
                    *a = Vec3::from_array(*a).normalize_or(Vec3::Y).to_array()
                })
            } else {
                float_blend!(d, s, [0.0f32; 3], 3, |_a: &mut [f32; 3]| {})
            }
        }
        (AttrColumn::Vec4(d), AttrColumn::Vec4(s)) if linear => {
            if matches!(rule, AttrInterpRule::RecomputeNormal) {
                float_blend!(d, s, [0.0f32; 4], 4, |a: &mut [f32; 4]| {
                    let xyz = Vec3::new(a[0], a[1], a[2]).normalize_or(Vec3::X);
                    *a = [xyz.x, xyz.y, xyz.z, if a[3] >= 0.0 { 1.0 } else { -1.0 }];
                })
            } else {
                float_blend!(d, s, [0.0f32; 4], 4, |_a: &mut [f32; 4]| {})
            }
        }
        (AttrColumn::I32(d), AttrColumn::I32(s))
            if matches!(rule, AttrInterpRule::OrBitmask | AttrInterpRule::Max) =>
        {
            d.set_each(|i| {
                let vals = get(i)?.w.iter().filter_map(|&(i, _)| s.get(i as usize));
                Some(if matches!(rule, AttrInterpRule::OrBitmask) {
                    vals.fold(0, |a, x| a | x)
                } else {
                    vals.fold(i32::MIN, i32::max)
                })
            });
        }
        (AttrColumn::U32(d), AttrColumn::U32(s))
            if matches!(rule, AttrInterpRule::OrBitmask | AttrInterpRule::Max) =>
        {
            d.set_each(|i| {
                let vals = get(i)?.w.iter().filter_map(|&(i, _)| s.get(i as usize));
                Some(if matches!(rule, AttrInterpRule::OrBitmask) {
                    vals.fold(0, |a, x| a | x)
                } else {
                    vals.fold(0, u32::max)
                })
            });
        }
        (d, s) => copy_column(d, s, |i| get(i).map(|b| b.dom as usize)),
    }
}

/// `dst[i] = src[from(i)]` for every element that has a source.
fn copy_column(
    dst: &mut AttrColumn,
    src: &AttrColumn,
    from: impl Fn(usize) -> Option<usize> + Sync,
) {
    macro_rules! copy {
        ($($kind:ident),*) => {
            match (dst, src) {
                $((AttrColumn::$kind(d), AttrColumn::$kind(s)) => {
                    d.set_each(|i| s.get(from(i)?));
                })*
                _ => {}
            }
        };
    }
    copy!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4, InternedStr);
}

fn mark(group: &mut GeoGroup, idx: usize) {
    group.set(idx, true);
}

/// [`emit`] plus conversion of its bookkeeping to a [`TopoDelta`].
pub(crate) fn emit_topo(build: Build<'_>) -> (GeoDetail, TopoDelta) {
    let (geo, delta) = emit(&build);
    (geo, delta.into_topo_delta())
}

/// Output of a build, kept so that a later build of the same source with the same topology only
/// has to write its point and vertex values. The result is the same bit for bit.
#[derive(Clone, Debug)]
pub(crate) struct Emitted {
    pts: Vec<NewPt>,
    polys: Vec<NewPoly>,
    edge_tags: Vec<(Arc<str>, u32, u32)>,
    geo: GeoDetail,
    delta: TopoDelta,
}

impl Emitted {
    pub(crate) fn new(build: Build<'_>) -> Self {
        let (geo, delta) = emit_topo_ref(&build);
        Self {
            pts: build.pts,
            polys: build.polys,
            edge_tags: build.edge_tags,
            geo,
            delta,
        }
    }

    pub(crate) fn output(&self) -> (GeoDetail, TopoDelta) {
        (self.geo.clone(), self.delta.clone())
    }

    /// Whether groups, edges and numbering of `build` would come out the same.
    fn fits(&self, build: &Build<'_>) -> bool {
        self.pts.len() == build.pts.len()
            && self.polys.len() == build.polys.len()
            && self.edge_tags == build.edge_tags
            && self.pts.iter().zip(&build.pts).all(|(a, b)| {
                a.blend.dom == b.blend.dom
                    && a.carrier == b.carrier
                    && a.original == b.original
                    && !(a.original && (a.pos != b.pos || a.blend != b.blend))
            })
            && self.polys.iter().zip(&build.polys).all(|(a, b)| {
                a.pts == b.pts
                    && a.src_prim == b.src_prim
                    && a.inherit_groups == b.inherit_groups
                    && a.touched == b.touched
                    && a.keeps_id == b.keeps_id
                    && a.tags == b.tags
            })
            // curves and packed parts take the long way
            && self.polys.iter().all(|p| p.pts.is_some())
    }

    /// Output of `build`, or `None` when its topology differs.
    pub(crate) fn again(&self, build: &Build<'_>) -> Option<(GeoDetail, TopoDelta)> {
        if !self.fits(build) {
            return None;
        }
        let (_, kept) = live_points(build);
        let mut out = self.geo.clone();
        for col in out.point_attrs.values_mut() {
            reset_column(col);
        }
        for (name, col) in out.vertex_attrs.iter_mut() {
            if name != "point_ref" {
                reset_column(col);
            }
        }
        start_vertices(&mut out);
        write_points(&mut out, build, &kept);
        let mut corners = Vec::with_capacity(build.polys.len());
        let mut touched = Vec::new();
        for (prim, poly) in build.polys.iter().enumerate() {
            if let GeoPrimKind::Polygon { vert_start, .. } = out.primitives[prim] {
                corners.push((vert_start as usize, poly));
            }
            if poly.touched {
                touched.push(prim);
            }
        }
        write_vertices(&mut out, build.src, &corners);
        recompute_normals(&mut out, &touched);
        Some((out, self.delta.clone()))
    }
}

pub(crate) fn emit_topo_ref(build: &Build<'_>) -> (GeoDetail, TopoDelta) {
    let (geo, delta) = emit(build);
    (geo, delta.into_topo_delta())
}

/// Every value back to the default of the column.
fn reset_column(col: &mut AttrColumn) {
    macro_rules! reset {
        ($($kind:ident),*) => {
            match col {
                $(AttrColumn::$kind(c) => *c = PagedColumn::new(c.len, c.default_value),)*
            }
        };
    }
    reset!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4, InternedStr);
}

/// Materialises a [`Build`] into a new [`GeoDetail`] plus its [`EmitDelta`].
fn emit(build: &Build<'_>) -> (GeoDetail, EmitDelta) {
    let src = build.src;
    let mut out = GeoDetail::new();
    out.interner = src.interner.clone();
    out.attr_interp_rules = src.attr_interp_rules.clone();
    for domain in [
        AttrDomain::Point,
        AttrDomain::Vertex,
        AttrDomain::Primitive,
        AttrDomain::Detail,
    ] {
        for (name, col) in src.domain_attrs(domain) {
            let rule = src.get_attr_interp_rule(domain, name);
            out.ensure_attr(domain, name, col.kind(), rule);
        }
    }
    for (name, col) in &src.detail_attrs {
        if let Some(dst) = out.detail_attrs.get_mut(name) {
            dst.copy_from(0, col, 0);
        }
    }

    let (remap, kept) = live_points(build);

    write_points(&mut out, build, &kept);

    // ---- primitives ----
    let vertex_attr_names: Vec<String> = out
        .vertex_attrs
        .keys()
        .filter(|n| n.as_str() != "point_ref")
        .cloned()
        .collect();
    let mut touched_prims = Vec::new();
    // vertex weights are written per column after the topology exists
    let mut corners: Vec<(usize, &NewPoly)> = Vec::with_capacity(build.polys.len());
    let plain = build.polys.iter().all(|p| p.pts.is_some());
    if plain {
        add_polygons(&mut out, &build.polys, &remap);
        for (prim, poly) in build.polys.iter().enumerate() {
            if let GeoPrimKind::Polygon { vert_start, .. } = out.primitives[prim] {
                corners.push((vert_start as usize, poly));
            }
            if poly.touched {
                touched_prims.push(prim);
            }
        }
    }
    for poly in build.polys.iter().filter(|_| !plain) {
        match &poly.pts {
            Some(pts) => {
                let mapped: Vec<u32> = pts
                    .iter()
                    .map(|&p| remap[p as usize].expect("referenced point kept"))
                    .collect();
                let dummy = vec![Vec3::Y; mapped.len()];
                let prim = out.add_polygon(&mapped, &[], Some(&dummy), 0, false);
                let vstart = match out.primitives[prim] {
                    GeoPrimKind::Polygon { vert_start, .. } => vert_start as usize,
                    _ => unreachable!(),
                };
                corners.push((vstart, poly));
                if poly.touched {
                    touched_prims.push(prim);
                }
            }
            None => match src.primitives[poly.src_prim as usize] {
                GeoPrimKind::Polyline {
                    vert_start,
                    vert_count,
                } => {
                    let mapped: Vec<u32> = (0..vert_count as usize)
                        .map(|k| {
                            remap[src.vertex_point_ref(vert_start as usize + k) as usize]
                                .unwrap_or(0)
                        })
                        .collect();
                    let prim = out.add_polyline(&mapped);
                    if let GeoPrimKind::Polyline { vert_start: ov, .. } = out.primitives[prim] {
                        for k in 0..vert_count as usize {
                            for name in &vertex_attr_names {
                                let (Some(scol), Some(dcol)) =
                                    (src.vertex_attrs.get(name), out.vertex_attrs.get_mut(name))
                                else {
                                    continue;
                                };
                                dcol.copy_from(ov as usize + k, scol, vert_start as usize + k);
                            }
                        }
                    }
                }
                GeoPrimKind::Packed { packed_idx, .. } => {
                    if let Some(payload) = src.packed_payloads.get(packed_idx as usize) {
                        // Its point is an ordinary source point and is already kept.
                        out.push_packed_primitive(payload.clone());
                    }
                }
                GeoPrimKind::Vdb { volume_idx } => {
                    if let Some(vol) = src.vdb_volumes.get(volume_idx as usize) {
                        out.add_vdb_primitive(vol.clone());
                    }
                }
                GeoPrimKind::Polygon { .. } => unreachable!(),
            },
        }
    }
    write_vertices(&mut out, src, &corners);
    // every entry of `build.polys` makes one primitive, in order
    for (name, scol) in &src.prim_attrs {
        if let Some(dcol) = out.prim_attrs.get_mut(name) {
            copy_column(dcol, scol, |i| {
                build.polys.get(i).map(|p| p.src_prim as usize)
            });
        }
    }
    out.loose_edges = src
        .loose_edges
        .iter()
        .filter_map(|e| {
            Some([
                remap.get(e[0] as usize).copied().flatten()?,
                remap.get(e[1] as usize).copied().flatten()?,
            ])
        })
        .collect();

    recompute_normals(&mut out, &touched_prims);

    // ---- groups ----
    for (name, g) in &src.point_groups {
        let mut ng = GeoGroup::new(GroupDomain::Point, out.point_count);
        for (oi, &bi) in kept.iter().enumerate() {
            if g.contains(build.pts[bi].blend.dom as usize) {
                mark(&mut ng, oi);
            }
        }
        out.point_groups.insert(name.clone(), ng);
    }
    for (name, g) in &src.prim_groups {
        let mut ng = GeoGroup::new(GroupDomain::Prim, out.prim_count);
        for (oi, poly) in build.polys.iter().enumerate() {
            if poly.inherit_groups && g.contains(poly.src_prim as usize) {
                mark(&mut ng, oi);
            }
        }
        out.prim_groups.insert(name.clone(), ng);
    }
    let tagged = build
        .polys
        .iter()
        .enumerate()
        .flat_map(|(oi, p)| p.tags.iter().map(move |t| (t, oi)));
    fill_groups(
        &mut out.prim_groups,
        GroupDomain::Prim,
        out.prim_count,
        tagged,
    );
    for g in out.prim_groups.values_mut() {
        g.resize(out.prim_count);
    }

    out.edge_groups.clear();
    let rows = out.rebuild_edge_rows();
    let src_edge_sets: BTreeMap<&String, BTreeSet<[u32; 2]>> = src
        .edge_groups
        .iter()
        .map(|(name, g)| {
            (
                name,
                g.iter_set_bits()
                    .filter_map(|i| src.edge_table.get(i).copied())
                    .collect(),
            )
        })
        .collect();
    if !src_edge_sets.is_empty() {
        let carriers: Vec<Carrier> = kept.iter().map(|&bi| build.pts[bi].carrier).collect();
        let edges = out.edge_table.clone();
        for (name, set) in &src_edge_sets {
            let mut ng = GeoGroup::new(GroupDomain::Edge, edges.len());
            for (ei, e) in edges.iter().enumerate() {
                if let Some(se) = source_edge(carriers[e[0] as usize], carriers[e[1] as usize])
                    && set.contains(&se)
                {
                    mark(&mut ng, ei);
                }
            }
            out.edge_groups.insert((*name).clone(), ng);
        }
    }
    let mut tagged: Vec<(&Arc<str>, usize)> = Vec::with_capacity(build.edge_tags.len());
    for (name, a, b) in &build.edge_tags {
        if let (Some(a), Some(b)) = (remap[*a as usize], remap[*b as usize]) {
            let idx = rows.find(a, b).unwrap_or_else(|| out.intern_edge(a, b));
            tagged.push((name, idx));
        }
    }
    fill_groups(
        &mut out.edge_groups,
        GroupDomain::Edge,
        out.edge_table.len(),
        tagged.into_iter(),
    );
    let edge_len = out.edge_table.len();
    for g in out.edge_groups.values_mut() {
        g.resize(edge_len);
    }

    // ---- delta ----
    let mut delta = EmitDelta {
        point_remap: remap[..src.point_count.min(remap.len())].to_vec(),
        prim_remap: vec![None; src.prim_count],
        ..Default::default()
    };
    for (oi, &bi) in kept.iter().enumerate() {
        let np = &build.pts[bi];
        delta.point_parent.push(np.blend.dom);
        if !(np.original && bi < src.point_count) {
            delta.points_created.push(oi as u32);
        } else if np.pos.is_some() || np.blend != Blend::one(bi as u32) {
            delta.points_modified.push(oi as u32);
        }
    }
    for (oi, poly) in build.polys.iter().enumerate() {
        delta.prim_parent.push(poly.src_prim);
        if poly.keeps_id {
            if let Some(slot) = delta.prim_remap.get_mut(poly.src_prim as usize) {
                *slot = Some(oi as u32);
            }
            if poly.touched {
                delta.prims_modified.push(oi as u32);
            }
        } else {
            delta.prims_created.push(oi as u32);
        }
    }
    (out, delta)
}

/// New number of every point and the list of points that stay. Source points that lost every
/// reference go.
fn live_points(build: &Build<'_>) -> (Vec<Option<u32>>, Vec<usize>) {
    let src = build.src;
    let mut src_used = vec![false; src.point_count];
    for prim in &src.primitives {
        match *prim {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            }
            | GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => {
                for k in 0..vert_count as usize {
                    let p = src.vertex_point_ref(vert_start as usize + k) as usize;
                    if p < src_used.len() {
                        src_used[p] = true;
                    }
                }
            }
            _ => {}
        }
    }
    let mut out_used = vec![false; build.pts.len()];
    for poly in &build.polys {
        if let Some(pts) = &poly.pts {
            for &p in pts {
                out_used[p as usize] = true;
            }
        }
    }
    // polylines keep their points
    for poly in &build.polys {
        if poly.pts.is_none()
            && let Some(GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            }) = src.primitives.get(poly.src_prim as usize).copied()
        {
            for k in 0..vert_count as usize {
                out_used[src.vertex_point_ref(vert_start as usize + k) as usize] = true;
            }
        }
    }
    let mut remap: Vec<Option<u32>> = vec![None; build.pts.len()];
    let mut kept: Vec<usize> = Vec::new();
    for (i, pt) in build.pts.iter().enumerate() {
        let keep = if pt.original && i < src.point_count {
            out_used[i] || !src_used[i]
        } else {
            out_used[i]
        };
        if keep {
            remap[i] = Some(kept.len() as u32);
            kept.push(i);
        }
    }
    (remap, kept)
}

fn write_points(out: &mut GeoDetail, build: &Build<'_>, kept: &[usize]) {
    let src = build.src;
    let point_attr_names: Vec<String> = out.point_attrs.keys().cloned().collect();
    out.point_count = kept.len();
    for col in out.point_attrs.values_mut() {
        col.resize(kept.len());
    }
    for name in &point_attr_names {
        let (Some(scol), Some(dcol)) = (src.point_attrs.get(name), out.point_attrs.get_mut(name))
        else {
            continue;
        };
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        let rule = if name == "P" {
            AttrInterpRule::Lerp
        } else {
            rule
        };
        blend_column(dcol, scol, rule, |i| Some(&build.pts[kept[i]].blend));
    }
    if let Some(AttrColumn::Vec3(c)) = out.point_attrs.get_mut("P") {
        c.set_each(|i| build.pts[kept[i]].pos.map(|p| p.to_array()));
    }
}

fn write_vertices(out: &mut GeoDetail, src: &GeoDetail, corners: &[(usize, &NewPoly)]) {
    let vertex_attr_names: Vec<String> = out
        .vertex_attrs
        .keys()
        .filter(|n| n.as_str() != "point_ref")
        .cloned()
        .collect();
    let mut vertex_blend: Vec<Option<&Blend>> = vec![None; out.vertex_count];
    for (vstart, poly) in corners {
        for (slot, b) in vertex_blend[*vstart..].iter_mut().zip(&poly.vtx) {
            *slot = Some(b);
        }
    }
    for name in &vertex_attr_names {
        let (Some(scol), Some(dcol)) = (src.vertex_attrs.get(name), out.vertex_attrs.get_mut(name))
        else {
            continue;
        };
        let rule = src.get_attr_interp_rule(AttrDomain::Vertex, name);
        blend_column(dcol, scol, rule, |i| vertex_blend[i]);
    }
    if let Some(AttrColumn::Vec2(c)) = out.vertex_attrs.get_mut("uv0") {
        for (vstart, poly) in corners {
            for (k, uv) in poly.uv_override.iter().flatten().enumerate() {
                c.set(vstart + k, *uv);
            }
        }
    }
}

/// Values of vertices that no blend writes.
fn start_vertices(out: &mut GeoDetail) {
    if let Some(AttrColumn::Vec2(c)) = out.vertex_attrs.get_mut("uv0") {
        c.set_each(|_| Some([0.0; 2]));
    }
    if let Some(AttrColumn::Vec3(c)) = out.vertex_attrs.get_mut("N") {
        c.set_each(|_| Some(Vec3::Y.to_array()));
    }
}

/// Appends all polygons of a build at once.
fn add_polygons(out: &mut GeoDetail, polys: &[NewPoly], remap: &[Option<u32>]) {
    let mut refs: Vec<u32> = Vec::new();
    for poly in polys {
        let pts = poly.pts.as_deref().unwrap_or(&[]);
        out.primitives.push(GeoPrimKind::Polygon {
            vert_start: refs.len() as u32,
            vert_count: pts.len() as u32,
        });
        refs.extend(
            pts.iter()
                .map(|&p| remap[p as usize].expect("referenced point kept")),
        );
    }
    out.vertex_count = refs.len();
    out.prim_count = polys.len();
    for col in out.vertex_attrs.values_mut() {
        col.resize(refs.len());
    }
    for col in out.prim_attrs.values_mut() {
        col.resize(polys.len());
    }
    if let Some(AttrColumn::U32(c)) = out.vertex_attrs.get_mut("point_ref") {
        c.set_each(|i| Some(refs[i]));
    }
    start_vertices(out);
    for name in ["material_id", "smooth"] {
        if let Some(AttrColumn::U32(c)) = out.prim_attrs.get_mut(name) {
            c.set_each(|_| Some(0));
        }
    }
    if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut("fracture_piece_id") {
        c.set_each(|_| Some(-1));
    }
}

/// Adds elements to groups by name, making the groups that are missing.
fn fill_groups<'t>(
    groups: &mut BTreeMap<String, GeoGroup>,
    domain: GroupDomain,
    len: usize,
    members: impl Iterator<Item = (&'t Arc<str>, usize)>,
) {
    // a handful of names, each shared by many members
    let mut open: Vec<(&Arc<str>, GeoGroup)> = Vec::new();
    for (name, idx) in members {
        let k = open
            .iter()
            .position(|o| Arc::ptr_eq(o.0, name) || o.0 == name)
            .unwrap_or_else(|| {
                open.push((name, GeoGroup::new(domain, len)));
                open.len() - 1
            });
        open[k].1.set(idx, true);
    }
    for (name, g) in open {
        groups
            .entry(name.to_string())
            .or_insert_with(|| GeoGroup::new(domain, len))
            .union_with(&g);
    }
}

fn source_edge(a: Carrier, b: Carrier) -> Option<[u32; 2]> {
    let canon = |x: u32, y: u32| [x.min(y), x.max(y)];
    match (a, b) {
        (Carrier::Point(x), Carrier::Point(y)) if x != y => Some(canon(x, y)),
        (Carrier::Point(p), Carrier::Edge(x, y)) | (Carrier::Edge(x, y), Carrier::Point(p))
            if p == x || p == y =>
        {
            Some(canon(x, y))
        }
        (Carrier::Edge(a0, a1), Carrier::Edge(b0, b1)) if canon(a0, a1) == canon(b0, b1) => {
            Some(canon(a0, a1))
        }
        _ => None,
    }
}

/// Recomputes vertex `N` for `prims`: flat face normal, or the area-weighted average of the
/// normals of all smooth polygons sharing the point when the primitive is smooth.
pub fn recompute_normals(geo: &mut GeoDetail, prims: &[usize]) {
    if prims.is_empty() {
        return;
    }
    let refs = geo.point_refs();
    let pos: Vec<[f32; 3]> = match geo.point_attrs.get("P") {
        Some(AttrColumn::Vec3(c)) => c.to_vec(),
        _ => Vec::new(),
    };
    let smooth: Option<Vec<u32>> = match geo.prim_attrs.get("smooth") {
        Some(AttrColumn::U32(c)) if !(c.is_all_constant() && c.get_or_default(0) == 0) => {
            Some(c.to_vec())
        }
        _ => None,
    };
    let smooth_of = |prim: usize| {
        smooth
            .as_ref()
            .is_some_and(|c| c.get(prim).copied().unwrap_or(0) != 0)
    };
    let at = |p: u32| Vec3::from_array(pos.get(p as usize).copied().unwrap_or([0.0; 3]));
    let newell_of = |first: usize, n: usize| {
        let mut nrm = Vec3::ZERO;
        for i in 0..n {
            let a = at(refs[first + i]);
            let b = at(refs[first + (i + 1) % n]);
            nrm.x += (a.y - b.y) * (a.z + b.z);
            nrm.y += (a.z - b.z) * (a.x + b.x);
            nrm.z += (a.x - b.x) * (a.y + b.y);
        }
        nrm
    };
    let mut point_n = Vec::new();
    if smooth.is_some() {
        point_n = vec![Vec3::ZERO; geo.point_count];
        for (prim, kind) in geo.primitives.iter().enumerate() {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *kind
                && smooth_of(prim)
            {
                let (first, n) = (vert_start as usize, vert_count as usize);
                let nrm = newell_of(first, n);
                for &p in &refs[first..first + n] {
                    point_n[p as usize] += nrm;
                }
            }
        }
    }
    let mut want = vec![false; geo.primitives.len()];
    for &p in prims {
        if let Some(w) = want.get_mut(p) {
            *w = true;
        }
    }
    let Some(AttrColumn::Vec3(c)) = geo.vertex_attrs.get_mut("N") else {
        return;
    };
    let mut new_n: Vec<Option<[f32; 3]>> = vec![None; refs.len()];
    for (prim, kind) in geo.primitives.iter().enumerate() {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *kind
        else {
            continue;
        };
        if !want[prim] {
            continue;
        }
        let (first, n) = (vert_start as usize, vert_count as usize);
        let fnrm = newell_of(first, n).normalize_or(Vec3::Y);
        let smooth = smooth_of(prim);
        for v in first..first + n {
            let n = if smooth {
                point_n[refs[v] as usize].normalize_or(fnrm)
            } else {
                fnrm
            };
            new_n[v] = Some(n.to_array());
        }
    }
    c.set_each(|i| new_n[i]);
}

// ---------------------------------------------------------------------------------------------
// T01 PolyBevel
// ---------------------------------------------------------------------------------------------

/// Which elements a [`PolyBevelParams`] bevels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BevelSelection {
    /// Edge group by name (`None` = every eligible edge).
    Edges(Option<String>),
    /// Point group by name (`None` = every eligible point): corner (vertex) bevel.
    Points(Option<String>),
}

/// Cross-section of the generated fillet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BevelShape {
    /// Cut back the adjacent faces only; the fillet is left open (tagged boundary).
    None,
    /// Straight rows between the two cut lines.
    Chamfer,
    /// Quarter-arc rows (elliptic for non-right angles), bent by `convexity`.
    Round,
}

/// Parameters for [`poly_bevel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyBevelParams {
    pub selection: BevelSelection,
    /// Offset of each cut line from the original edge, measured inside the adjacent faces.
    pub distance: f32,
    /// Optional numeric point attribute multiplying `distance` per point (e.g. `pscale`).
    pub distance_scale_attr: Option<String>,
    pub shape: BevelShape,
    /// Rows across the fillet (>= 1).
    pub divisions: u32,
    /// Round only: 1 = arc, 0 = flat, negative = concave.
    pub convexity: f32,
    /// Stop offsets before they cross neighbours: each slide / inset is limited to
    /// `clamp_fraction` of the edge it travels along.
    pub clamp_overlap: bool,
    pub clamp_fraction: f32,
    /// Skip edges whose dihedral turn is below this angle (degrees). `None` disables.
    pub ignore_flat_angle_deg: Option<f32>,
    pub corner_group: String,
    pub edge_face_group: String,
    pub boundary_edge_group: String,
}

impl Default for PolyBevelParams {
    fn default() -> Self {
        Self {
            selection: BevelSelection::Edges(None),
            distance: 0.1,
            distance_scale_attr: None,
            shape: BevelShape::Chamfer,
            divisions: 1,
            convexity: 1.0,
            clamp_overlap: true,
            clamp_fraction: 0.5,
            ignore_flat_angle_deg: Some(1.0),
            corner_group: "bevel_corner".into(),
            edge_face_group: "bevel_edge".into(),
            boundary_edge_group: "bevel_boundary".into(),
        }
    }
}

/// One output corner entry: builder point plus its face-varying (vertex) blend.
type CornerPt = (u32, Blend);

/// Bevels edges or corners of a polygon mesh.
///
/// Edges must be 2-manifold with closed fans at both endpoints; others are skipped and counted
/// in the returned diagnostics (`skipped`).
pub fn poly_bevel(
    src: &GeoDetail,
    params: &PolyBevelParams,
) -> Result<(GeoDetail, TopoDelta), String> {
    let polys = collect_polys(src);
    let he = half_edges(&polys);
    let corners = point_corners(&polys, src.point_count);
    let mut fans: BTreeMap<u32, Option<Vec<(usize, usize)>>> = BTreeMap::new();
    let mut fan_of = |v: u32| -> Option<Vec<(usize, usize)>> {
        fans.entry(v)
            .or_insert_with(|| closed_fan(&polys, &he, &corners[v as usize], v))
            .clone()
    };
    let flat_cos = params
        .ignore_flat_angle_deg
        .map(|deg| deg.to_radians().cos());
    let face_normal = |pi: usize| newell(src, &polys[pi].pts).normalize_or(Vec3::Y);

    // ---- selection ----
    let mut bevel_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut bevel_points: BTreeSet<u32> = BTreeSet::new();
    match &params.selection {
        BevelSelection::Edges(group) => {
            let candidates: Vec<[u32; 2]> = match group {
                Some(name) => src
                    .edge_groups
                    .get(name)
                    .map(|g| {
                        g.iter_set_bits()
                            .filter_map(|i| src.edge_table.get(i).copied())
                            .collect()
                    })
                    .unwrap_or_default(),
                None => he
                    .keys()
                    .filter(|(a, b)| a < b)
                    .map(|(a, b)| [a, b])
                    .collect(),
            };
            for [a, b] in candidates {
                let (a, b) = (a.min(b), a.max(b));
                if a == b || !is_manifold_edge(&he, a, b) {
                    continue;
                }
                if fan_of(a).is_none() || fan_of(b).is_none() {
                    continue;
                }
                if let Some(c) = flat_cos {
                    let fa = single(&he, a, b).map(|x| x.0).unwrap_or(0);
                    let fb = single(&he, b, a).map(|x| x.0).unwrap_or(0);
                    if face_normal(fa).dot(face_normal(fb)) >= c {
                        continue;
                    }
                }
                bevel_edges.insert((a, b));
            }
        }
        BevelSelection::Points(group) => {
            let pts: Vec<u32> = match group_points(src, group) {
                Some(set) => set.into_iter().collect(),
                None => (0..src.point_count as u32).collect(),
            };
            for p in pts {
                if (p as usize) < src.point_count
                    && !corners[p as usize].is_empty()
                    && fan_of(p).is_some()
                {
                    bevel_points.insert(p);
                }
            }
        }
    }
    let is_b = |a: u32, b: u32| bevel_edges.contains(&(a.min(b), a.max(b)));
    let mut affected: BTreeSet<u32> = bevel_points.clone();
    for &(a, b) in &bevel_edges {
        affected.insert(a);
        affected.insert(b);
    }

    let mut build = Build::identity(src);
    if affected.is_empty() || params.distance <= 0.0 {
        return Ok(emit_topo(build));
    }
    let clamp = |t: f32, len: f32| {
        if params.clamp_overlap {
            t.min(len * params.clamp_fraction.clamp(0.0, 1.0))
        } else {
            t
        }
    };

    // corner_seq[(poly, corner)] = replacement points
    let mut corner_seq: BTreeMap<(usize, usize), Vec<CornerPt>> = BTreeMap::new();
    let mut fan_cache: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();

    for &v in &affected {
        let fan = fan_of(v).expect("affected points have closed fans");
        let pv = src.point_position(v as usize);
        let d = params.distance
            * params
                .distance_scale_attr
                .as_deref()
                .and_then(|a| point_f32(src, a, v))
                .unwrap_or(1.0);
        let vertex_mode = bevel_points.contains(&v);
        // incoming neighbour a_k and outgoing neighbour b_k of each fan corner
        let nb: Vec<(u32, u32)> = fan
            .iter()
            .map(|&(pi, c)| {
                let p = &polys[pi];
                (p.pts[p.prev(c)], p.pts[p.next(c)])
            })
            .collect();
        let dir = |x: u32| (src.point_position(x as usize) - pv).normalize_or(Vec3::X);
        let len = |x: u32| (src.point_position(x as usize) - pv).length();

        // slide distances on non-bevelled edges, keyed by the far point
        let mut slide_acc: BTreeMap<u32, (f32, u32)> = BTreeMap::new();
        for &(a, b) in &nb {
            if vertex_mode {
                slide_acc.insert(a, (d, 1));
                slide_acc.insert(b, (d, 1));
                continue;
            }
            let (ba, bb) = (is_b(v, a), is_b(v, b));
            if ba != bb {
                let sin = dir(a).cross(dir(b)).length().max(0.05);
                let other = if ba { b } else { a };
                let e = slide_acc.entry(other).or_insert((0.0, 0));
                e.0 += d / sin;
                e.1 += 1;
            }
        }
        let mut slide_pt: BTreeMap<u32, (u32, f32)> = BTreeMap::new();
        for (&far, &(sum, cnt)) in &slide_acc {
            let l = len(far).max(1e-9);
            let t = clamp(sum / cnt as f32, l);
            let blend = Blend::weighted(v, &[(v, 1.0 - t / l), (far, t / l)]);
            let id = build.add_pt(blend, None, Carrier::Edge(v, far));
            slide_pt.insert(far, (id, t / l));
        }

        for (k, &(pi, c)) in fan.iter().enumerate() {
            let poly = &polys[pi];
            let (a, b) = nb[k];
            let vv = poly.vtx(c);
            let va = poly.vtx(poly.prev(c));
            let vb = poly.vtx(poly.next(c));
            let edge_vblend =
                |far_v: u32, f: f32| Blend::weighted(vv, &[(vv, 1.0 - f), (far_v, f)]);
            let seq: Vec<CornerPt> = if !vertex_mode && is_b(v, a) && is_b(v, b) {
                let sin = dir(a).cross(dir(b)).length().max(0.05);
                let la = len(a).max(1e-9);
                let lb = len(b).max(1e-9);
                let fa = clamp(d / sin, la) / la;
                let fb = clamp(d / sin, lb) / lb;
                let w0 = 1.0 - fa - fb;
                let blend = Blend::weighted(v, &[(v, w0), (a, fa), (b, fb)]);
                let q = build.add_pt(blend, None, Carrier::Free);
                vec![(q, Blend::weighted(vv, &[(vv, w0), (va, fa), (vb, fb)]))]
            } else if !vertex_mode && is_b(v, a) {
                let (s, f) = slide_pt[&b];
                vec![(s, edge_vblend(vb, f))]
            } else if !vertex_mode && is_b(v, b) {
                let (s, f) = slide_pt[&a];
                vec![(s, edge_vblend(va, f))]
            } else {
                let first = slide_pt
                    .get(&a)
                    .map(|&(s, f)| (s, edge_vblend(va, f)))
                    .unwrap_or((v, Blend::one(vv)));
                let last = slide_pt
                    .get(&b)
                    .map(|&(s, f)| (s, edge_vblend(vb, f)))
                    .unwrap_or((v, Blend::one(vv)));
                if first.0 == last.0 {
                    vec![first]
                } else {
                    vec![first, last]
                }
            };
            corner_seq.insert((pi, c), seq);
        }
        fan_cache.insert(v, fan);
    }

    // ---- profiles: canonical at x for edge (x, y): from the face holding x->y to the face
    // holding y->x ----
    let rows = params.divisions.max(1) as usize;
    let mut profiles: BTreeMap<(u32, u32), Vec<CornerPt>> = BTreeMap::new();
    if params.shape != BevelShape::None {
        for &(e0, e1) in &bevel_edges {
            for (x, y) in [(e0, e1), (e1, e0)] {
                let (fo, co) = single(&he, x, y).expect("manifold");
                let (fi, ci_from_y) = single(&he, y, x).expect("manifold");
                let ci = polys[fi].next(ci_from_y);
                let a = corner_seq[&(fo, co)].last().cloned().expect("seq");
                let b = corner_seq[&(fi, ci)].first().cloned().expect("seq");
                let pa = build.pos(a.0);
                let pb = build.pos(b.0);
                let px = src.point_position(x as usize);
                let center = pa + pb - px;
                // two bevelled edges meeting at x between the same cut points share one
                // fillet curve (no zero-area corner patch)
                let shared = profiles.iter().find_map(|(&(px0, _), prof)| {
                    if px0 != x {
                        return None;
                    }
                    let (pa0, pb0) = (prof[0].0, prof[prof.len() - 1].0);
                    if pa0 == b.0 && pb0 == a.0 {
                        let mut r = prof.clone();
                        r.reverse();
                        Some(r)
                    } else if pa0 == a.0 && pb0 == b.0 {
                        Some(prof.clone())
                    } else {
                        None
                    }
                });
                if let Some(prof) = shared {
                    profiles.insert((x, y), prof);
                    continue;
                }
                let mut prof = vec![a.clone()];
                for k in 1..rows {
                    let t = k as f32 / rows as f32;
                    let line = pa.lerp(pb, t);
                    let pos = match params.shape {
                        BevelShape::Round => {
                            let ang = t * std::f32::consts::FRAC_PI_2;
                            let arc =
                                center + (pa - center) * ang.cos() + (pb - center) * ang.sin();
                            line + (arc - line) * params.convexity.clamp(-1.0, 1.0)
                        }
                        _ => line,
                    };
                    let pt = build.add_pt(Blend::one(x), Some(pos), Carrier::Free);
                    prof.push((pt, Blend::lerp(&a.1, &b.1, t)));
                }
                prof.push(b.clone());
                profiles.insert((x, y), prof);
            }
        }
    }

    // ---- rewrite original faces ----
    for (pi, poly) in polys.iter().enumerate() {
        if !poly.pts.iter().any(|p| affected.contains(p)) {
            continue;
        }
        let mut pts = Vec::new();
        let mut vtx = Vec::new();
        for c in 0..poly.pts.len() {
            match corner_seq.get(&(pi, c)) {
                Some(seq) => {
                    for (p, b) in seq {
                        pts.push(*p);
                        vtx.push(b.clone());
                    }
                }
                None => {
                    pts.push(poly.pts[c]);
                    vtx.push(Blend::one(poly.vtx(c)));
                }
            }
        }
        dedup_cyclic(&mut pts, &mut vtx);
        let slot = &mut build.polys[poly.prim as usize];
        slot.pts = Some(pts);
        slot.vtx = vtx;
        slot.touched = true;
    }

    if params.shape != BevelShape::None {
        // ---- edge strips ----
        for &(v, w) in &bevel_edges {
            let (fa, _) = single(&he, v, w).expect("manifold");
            let pv = &profiles[&(v, w)];
            let mut pw = profiles[&(w, v)].clone();
            pw.reverse();
            for k in 0..rows {
                let quad = [&pw[k], &pv[k], &pv[k + 1], &pw[k + 1]];
                let pts: Vec<u32> = quad.iter().map(|c| c.0).collect();
                let vtx: Vec<Blend> = quad.iter().map(|c| c.1.clone()).collect();
                let (mut pts, mut vtx) = (pts, vtx);
                dedup_cyclic(&mut pts, &mut vtx);
                if pts.len() >= 3 {
                    build.add_poly(
                        pts,
                        vtx,
                        polys[fa].prim,
                        Some(params.edge_face_group.as_str()),
                    );
                }
            }
        }
    }
    // ---- corner patches ----
    if params.shape != BevelShape::None || !bevel_points.is_empty() {
        for (&v, fan) in &fan_cache {
            let mut pts = Vec::new();
            let mut vtx = Vec::new();
            for &(pi, c) in fan {
                for (p, b) in &corner_seq[&(pi, c)] {
                    pts.push(*p);
                    vtx.push(b.clone());
                }
                let b_next = polys[pi].pts[polys[pi].next(c)];
                if let Some(prof) = profiles.get(&(v, b_next)) {
                    for (p, b) in &prof[1..prof.len() - 1] {
                        pts.push(*p);
                        vtx.push(b.clone());
                    }
                }
            }
            dedup_cyclic(&mut pts, &mut vtx);
            let n = pts.len();
            let directed: BTreeSet<(u32, u32)> =
                (0..n).map(|i| (pts[i], pts[(i + 1) % n])).collect();
            let folded = directed.iter().all(|&(a, b)| directed.contains(&(b, a)));
            if n >= 3 && !folded {
                pts.reverse();
                vtx.reverse();
                let src_prim = fan.iter().map(|&(pi, _)| polys[pi].prim).min().unwrap_or(0);
                build.add_poly(pts, vtx, src_prim, Some(params.corner_group.as_str()));
            }
        }
    }
    let tags = [
        params.edge_face_group.as_str(),
        params.corner_group.as_str(),
    ];
    build.tag_border_edges(&tags, &params.boundary_edge_group);
    if params.shape == BevelShape::None {
        // open fillet: tag the cut lines (edges with no opposite)
        let mut owner: BTreeSet<(u32, u32)> = BTreeSet::new();
        for p in &build.polys {
            if let Some(pts) = &p.pts {
                for i in 0..pts.len() {
                    owner.insert((pts[i], pts[(i + 1) % pts.len()]));
                }
            }
        }
        let name = build.name(&params.boundary_edge_group);
        let extra: Vec<_> = owner
            .iter()
            .filter(|(a, b)| {
                !owner.contains(&(*b, *a))
                    && (*a as usize >= src.point_count || *b as usize >= src.point_count)
            })
            .map(|&(a, b)| (name.clone(), a.min(b), a.max(b)))
            .collect();
        build.edge_tags.extend(extra);
    }
    Ok(emit_topo(build))
}

pub(crate) fn dedup_cyclic(pts: &mut Vec<u32>, vtx: &mut Vec<Blend>) {
    if pts.len() < 2 || (0..pts.len()).all(|i| pts[i] != pts[(i + 1) % pts.len()]) {
        return;
    }
    let mut i = 0;
    while pts.len() > 1 && i < pts.len() {
        let j = (i + 1) % pts.len();
        if pts[i] == pts[j] {
            pts.remove(j);
            vtx.remove(j);
            if j < i {
                i = i.saturating_sub(1);
            }
        } else {
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// T02 PolyExtrude
// ---------------------------------------------------------------------------------------------

/// How selected faces are grouped before extrusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrudeMode {
    /// Each face is extruded on its own (shared edges get walls).
    Individual,
    /// Edge-connected faces move together as one region; only region borders get walls.
    Connected,
}

/// Parameters for [`poly_extrude`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyExtrudeParams {
    /// Primitive group to extrude (`None` = all polygons).
    pub group: Option<String>,
    pub mode: ExtrudeMode,
    pub distance: f32,
    /// Moves front border points inwards inside their faces (negative grows).
    pub inset: f32,
    /// Keep inset from pinching: limited to 49 % of the shortest adjacent border edge.
    pub limit_inset: bool,
    /// Rotation of the front about the region axis, degrees.
    pub twist_deg: f32,
    /// Uniform scale of the front about the region centre.
    pub front_scale: f32,
    pub divisions: u32,
    /// true: each point moves along its own averaged region normal (local frame);
    /// false: the whole region moves along the region's mean normal.
    pub point_normals: bool,
    pub output_back: bool,
    pub front_group: String,
    pub side_group: String,
    pub back_group: String,
}

impl Default for PolyExtrudeParams {
    fn default() -> Self {
        Self {
            group: None,
            mode: ExtrudeMode::Connected,
            distance: 0.25,
            inset: 0.0,
            limit_inset: true,
            twist_deg: 0.0,
            front_scale: 1.0,
            divisions: 1,
            point_normals: false,
            output_back: false,
            front_group: "extrude_front".into(),
            side_group: "extrude_side".into(),
            back_group: "extrude_back".into(),
        }
    }
}

/// Extrudes selected polygons. Front faces keep their primitive ids and face-varying
/// attributes; side walls are new primitives copying their face's primitive attributes.
pub fn poly_extrude(
    src: &GeoDetail,
    params: &PolyExtrudeParams,
) -> Result<(GeoDetail, TopoDelta), String> {
    let polys = collect_polys(src);
    let sel_prims = group_prims(src, &params.group);
    let selected: Vec<usize> = polys
        .iter()
        .enumerate()
        .filter(|(_, p)| p.pts.len() >= 3)
        .filter(|(_, p)| sel_prims.as_ref().is_none_or(|s| s.contains(&p.prim)))
        .map(|(i, _)| i)
        .collect();
    let mut build = Build::identity(src);
    if selected.is_empty() {
        return Ok(emit_topo(build));
    }
    let sel_set: BTreeSet<usize> = selected.iter().copied().collect();

    // ---- regions (union-find over shared edges in Connected mode) ----
    let mut parent: BTreeMap<usize, usize> = selected.iter().map(|&i| (i, i)).collect();
    fn find(parent: &mut BTreeMap<usize, usize>, x: usize) -> usize {
        let mut r = x;
        while parent[&r] != r {
            r = parent[&r];
        }
        let mut c = x;
        while parent[&c] != r {
            let n = parent[&c];
            parent.insert(c, r);
            c = n;
        }
        r
    }
    let he = half_edges(&polys);
    if params.mode == ExtrudeMode::Connected {
        for &pi in &selected {
            let p = &polys[pi];
            for c in 0..p.pts.len() {
                let (a, b) = (p.pts[c], p.pts[p.next(c)]);
                if let Some(uses) = he.get(&(b, a)) {
                    for &(q, _) in uses {
                        if sel_set.contains(&q) {
                            let (ra, rb) = (find(&mut parent, pi), find(&mut parent, q));
                            if ra != rb {
                                parent.insert(ra.max(rb), ra.min(rb));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut regions: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &pi in &selected {
        let r = find(&mut parent, pi);
        regions.entry(r).or_default().push(pi);
    }

    let rows = params.divisions.max(1) as usize;
    let twist = params.twist_deg.to_radians();
    for faces in regions.values() {
        let fset: BTreeSet<usize> = faces.iter().copied().collect();
        let mut rpts: BTreeSet<u32> = BTreeSet::new();
        let mut area_n = Vec3::ZERO;
        let mut pnorm: BTreeMap<u32, Vec3> = BTreeMap::new();
        for &pi in faces {
            let n = newell(src, &polys[pi].pts);
            area_n += n;
            for &p in &polys[pi].pts {
                rpts.insert(p);
                *pnorm.entry(p).or_insert(Vec3::ZERO) += n;
            }
        }
        let region_n = area_n.normalize_or(Vec3::Y);
        let centre = rpts
            .iter()
            .map(|&p| src.point_position(p as usize))
            .sum::<Vec3>()
            / rpts.len() as f32;
        // boundary half-edges of the region: (a, b, face, corner of a)
        let mut border: Vec<(u32, u32, usize, usize)> = Vec::new();
        let mut border_in: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
        let mut border_out: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
        for &pi in faces {
            let p = &polys[pi];
            for c in 0..p.pts.len() {
                let (a, b) = (p.pts[c], p.pts[p.next(c)]);
                let interior = he
                    .get(&(b, a))
                    .is_some_and(|u| u.iter().any(|(q, _)| fset.contains(q)));
                if !interior {
                    border.push((a, b, pi, c));
                    border_out.entry(a).or_insert((b, pi));
                    border_in.entry(b).or_insert((a, pi));
                }
            }
        }
        // inset offsets of border points
        let mut inset_off: BTreeMap<u32, Vec3> = BTreeMap::new();
        if params.inset != 0.0 {
            for (&p, &(next, f_out)) in &border_out {
                let Some(&(prev, f_in)) = border_in.get(&p) else {
                    continue;
                };
                let pp = src.point_position(p as usize);
                let n_in = newell(src, &polys[f_in].pts).normalize_or(region_n);
                let n_out = newell(src, &polys[f_out].pts).normalize_or(region_n);
                let e_in = pp - src.point_position(prev as usize);
                let e_out = src.point_position(next as usize) - pp;
                let perp1 = n_in.cross(e_in).normalize_or(Vec3::ZERO);
                let perp2 = n_out.cross(e_out).normalize_or(Vec3::ZERO);
                let m = (perp1 + perp2).normalize_or(perp1);
                let scale = 1.0 / m.dot(perp1).max(0.2);
                let mut amount = params.inset * scale;
                if params.limit_inset {
                    let lim = 0.49 * e_in.length().min(e_out.length()) * scale;
                    amount = amount.clamp(-lim * 4.0, lim);
                }
                inset_off.insert(p, m * amount);
            }
        }
        // rings r_k(p), k = 1..=rows
        let mut ring: BTreeMap<(u32, usize), u32> = BTreeMap::new();
        for &p in &rpts {
            let base = src.point_position(p as usize);
            let dirn = if params.point_normals {
                pnorm[&p].normalize_or(region_n)
            } else {
                region_n
            };
            for k in 1..=rows {
                let t = k as f32 / rows as f32;
                let inset = inset_off.get(&p).copied().unwrap_or(Vec3::ZERO) * t;
                let local = base + inset - centre;
                let rot = Quat::from_axis_angle(region_n, twist * t);
                let s = 1.0 + (params.front_scale - 1.0) * t;
                let pos = centre + rot * (local * s) + dirn * params.distance * t;
                let id = build.add_pt(Blend::one(p), Some(pos), Carrier::Free);
                ring.insert((p, k), id);
            }
        }
        let r = |p: u32, k: usize| if k == 0 { p } else { ring[&(p, k)] };
        // back copies (before the fronts are rewritten)
        if params.output_back {
            for &pi in faces {
                let poly = &polys[pi];
                let mut pts = poly.pts.clone();
                let mut vtx: Vec<Blend> = (0..pts.len()).map(|c| Blend::one(poly.vtx(c))).collect();
                pts.reverse();
                vtx.reverse();
                build.add_poly(pts, vtx, poly.prim, Some(params.back_group.as_str()));
            }
        }
        // fronts keep their ids
        for &pi in faces {
            let poly = &polys[pi];
            let slot = &mut build.polys[poly.prim as usize];
            slot.pts = Some(poly.pts.iter().map(|&p| r(p, rows)).collect());
            slot.touched = true;
            slot.tags.push(params.front_group.as_str().into());
        }
        // side walls
        for &(a, b, pi, c) in &border {
            let poly = &polys[pi];
            let (va, vb) = (poly.vtx(c), poly.vtx(poly.next(c)));
            for k in 0..rows {
                let pts = vec![r(a, k), r(b, k), r(b, k + 1), r(a, k + 1)];
                let vtx = vec![
                    Blend::one(va),
                    Blend::one(vb),
                    Blend::one(vb),
                    Blend::one(va),
                ];
                let (t0, t1) = (k as f32 / rows as f32, (k + 1) as f32 / rows as f32);
                let idx = build.add_poly(pts, vtx, poly.prim, Some(params.side_group.as_str()));
                build.polys[idx].uv_override =
                    Some(vec![[0.0, t0], [1.0, t0], [1.0, t1], [0.0, t1]]);
            }
        }
    }
    Ok(emit_topo(build))
}

// ---------------------------------------------------------------------------------------------
// T11 Fill holes / bridge loops
// ---------------------------------------------------------------------------------------------

/// Cap construction for [`poly_fill`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FillMode {
    /// One polygon per hole (n-gon caps are additionally tagged `ngon_group`).
    Ngon,
    /// A centre point fanned to every border edge.
    TriangleFan,
}

/// Parameters for [`poly_fill`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyFillParams {
    pub mode: FillMode,
    /// Only fill loops whose points all belong to this point group.
    pub point_group: Option<String>,
    /// Skip loops longer than this (0 = no limit).
    pub max_loop_points: usize,
    pub cap_group: String,
    pub ngon_group: String,
}

impl Default for PolyFillParams {
    fn default() -> Self {
        Self {
            mode: FillMode::Ngon,
            point_group: None,
            max_loop_points: 0,
            cap_group: "fill_cap".into(),
            ngon_group: "fill_ngon".into(),
        }
    }
}

/// Closes open boundary loops with outward-consistent caps.
pub fn poly_fill(
    src: &GeoDetail,
    params: &PolyFillParams,
) -> Result<(GeoDetail, TopoDelta), String> {
    let polys = collect_polys(src);
    let he = half_edges(&polys);
    let filter = group_points(src, &params.point_group);
    let mut build = Build::identity(src);
    for lp in boundary_loops(&polys, &he) {
        if params.max_loop_points > 0 && lp.len() > params.max_loop_points {
            continue;
        }
        if let Some(f) = &filter
            && !lp.iter().all(|(p, _, _)| f.contains(p))
        {
            continue;
        }
        let src_prim = polys[lp[0].1].prim;
        // loop entries in face order; the cap runs the other way
        let ring: Vec<(u32, Blend)> = lp
            .iter()
            .map(|&(p, pi, c)| (p, Blend::one(polys[pi].vtx(c))))
            .collect();
        match params.mode {
            FillMode::Ngon => {
                let mut pts: Vec<u32> = ring.iter().map(|r| r.0).collect();
                let mut vtx: Vec<Blend> = ring.iter().map(|r| r.1.clone()).collect();
                pts.reverse();
                vtx.reverse();
                let n = pts.len();
                let idx = build.add_poly(pts, vtx, src_prim, Some(params.cap_group.as_str()));
                if n > 4 {
                    build.polys[idx]
                        .tags
                        .push(params.ngon_group.as_str().into());
                }
            }
            FillMode::TriangleFan => {
                let w = 1.0 / ring.len() as f32;
                let pb = Blend::weighted(
                    ring[0].0,
                    &ring.iter().map(|r| (r.0, w)).collect::<Vec<_>>(),
                );
                let vb = Blend::weighted(
                    ring[0].1.dom,
                    &ring.iter().map(|r| (r.1.dom, w)).collect::<Vec<_>>(),
                );
                let c = build.add_pt(pb, None, Carrier::Free);
                for i in 0..ring.len() {
                    let j = (i + 1) % ring.len();
                    build.add_poly(
                        vec![c, ring[j].0, ring[i].0],
                        vec![vb.clone(), ring[j].1.clone(), ring[i].1.clone()],
                        src_prim,
                        Some(params.cap_group.as_str()),
                    );
                }
            }
        }
    }
    Ok(emit_topo(build))
}

/// Parameters for [`poly_bridge`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyBridgeParams {
    /// Point group selecting the source boundary loop (`None` = first boundary loop).
    pub loop_a: Option<String>,
    /// Point group selecting the destination loop (`None` = second boundary loop).
    pub loop_b: Option<String>,
    pub divisions: u32,
    /// Extra rotation of the pairing (added to the best-fit shift).
    pub pair_shift: i32,
    pub bridge_group: String,
}

impl Default for PolyBridgeParams {
    fn default() -> Self {
        Self {
            loop_a: None,
            loop_b: None,
            divisions: 1,
            pair_shift: 0,
            bridge_group: "bridge".into(),
        }
    }
}

/// Bridges two open boundary loops of equal point count with a band of quads.
pub fn poly_bridge(
    src: &GeoDetail,
    params: &PolyBridgeParams,
) -> Result<(GeoDetail, TopoDelta), String> {
    let polys = collect_polys(src);
    let he = half_edges(&polys);
    let loops = boundary_loops(&polys, &he);
    let pick = |name: &Option<String>, skip: Option<usize>| -> Option<usize> {
        match group_points(src, name) {
            Some(set) => loops
                .iter()
                .enumerate()
                .find(|(i, lp)| Some(*i) != skip && lp.iter().all(|(p, _, _)| set.contains(p)))
                .map(|(i, _)| i),
            None => (0..loops.len()).find(|i| Some(*i) != skip),
        }
    };
    let ia = pick(&params.loop_a, None).ok_or("bridge: source loop not found")?;
    let ib = pick(&params.loop_b, Some(ia)).ok_or("bridge: destination loop not found")?;
    let (la, lb) = (&loops[ia], &loops[ib]);
    let n = la.len();
    if lb.len() != n {
        return Err(format!(
            "bridge: loop sizes differ ({} vs {}); resample one loop first",
            n,
            lb.len()
        ));
    }
    let pos = |p: u32| src.point_position(p as usize);
    let bidx = |shift: usize, i: usize| (shift + n - (i % n)) % n;
    let best = (0..n)
        .min_by(|&s0, &s1| {
            let cost = |s: usize| -> f32 {
                (0..n)
                    .map(|i| (pos(la[i].0) - pos(lb[bidx(s, i)].0)).length_squared())
                    .sum()
            };
            cost(s0).total_cmp(&cost(s1))
        })
        .unwrap_or(0);
    let shift = (best as i64 + params.pair_shift as i64).rem_euclid(n as i64) as usize;
    let rows = params.divisions.max(1) as usize;
    let vblend = |e: &(u32, usize, usize)| Blend::one(polys[e.1].vtx(e.2));
    let src_prim = polys[la[0].1].prim;
    let mut build = Build::identity(src);
    // rings[k][i]: k = 0 is loop A, k = rows is loop B
    let mut rings: Vec<Vec<(u32, Blend)>> = Vec::with_capacity(rows + 1);
    rings.push(la.iter().map(|e| (e.0, vblend(e))).collect());
    for k in 1..rows {
        let t = k as f32 / rows as f32;
        let row = (0..n)
            .map(|i| {
                let a = &la[i];
                let b = &lb[bidx(shift, i)];
                let pb = Blend::lerp(&Blend::one(a.0), &Blend::one(b.0), t);
                let id = build.add_pt(pb, None, Carrier::Free);
                (id, Blend::lerp(&vblend(a), &vblend(b), t))
            })
            .collect();
        rings.push(row);
    }
    rings.push(
        (0..n)
            .map(|i| {
                let b = &lb[bidx(shift, i)];
                (b.0, vblend(b))
            })
            .collect(),
    );
    for k in 0..rows {
        for i in 0..n {
            let j = (i + 1) % n;
            let quad = [
                &rings[k][j],
                &rings[k][i],
                &rings[k + 1][i],
                &rings[k + 1][j],
            ];
            build.add_poly(
                quad.iter().map(|q| q.0).collect(),
                quad.iter().map(|q| q.1.clone()).collect(),
                src_prim,
                Some(params.bridge_group.as_str()),
            );
        }
    }
    Ok(emit_topo(build))
}

// ---------------------------------------------------------------------------------------------
// T17 Subdivide with creases
// ---------------------------------------------------------------------------------------------

/// Subdivision scheme for [`subdivide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubdivScheme {
    CatmullClark,
    /// Split topology only; positions stay on the cage.
    Bilinear,
}

/// How open borders are treated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubdivBoundary {
    /// Border edges behave as infinitely sharp creases.
    EdgeOnly,
    /// As `EdgeOnly`, and border points with only two edges stay pinned.
    EdgeAndCorner,
}

/// Parameters for [`subdivide`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubdivideParams {
    pub levels: u32,
    pub scheme: SubdivScheme,
    pub boundary: SubdivBoundary,
    /// Edge group creased with `crease_weight` at the first level.
    pub crease_group: Option<String>,
    pub crease_weight: f32,
    /// Vertex F32 attribute holding the crease of the edge leaving each polygon corner.
    /// Shared edges take the maximum; written back for children (weight - 1 per level).
    pub crease_attr: String,
}

impl Default for SubdivideParams {
    fn default() -> Self {
        Self {
            levels: 1,
            scheme: SubdivScheme::CatmullClark,
            boundary: SubdivBoundary::EdgeOnly,
            crease_group: None,
            crease_weight: 0.0,
            crease_attr: "creaseweight".into(),
        }
    }
}

/// Catmull-Clark (or bilinear) subdivision with semi-sharp creases.
///
/// Source points keep their indices (moved to their limit-rule position); edge points then
/// face points are appended. The first child of every polygon keeps the polygon's id.
pub fn subdivide(
    src: &GeoDetail,
    params: &SubdivideParams,
) -> Result<(GeoDetail, TopoDelta), String> {
    if params.levels > 6 {
        return Err("subdivide: more than 6 levels requested".into());
    }
    let mut cur = src.clone();
    let mut total: Option<EmitDelta> = None;
    for level in 0..params.levels {
        let group = if level == 0 {
            params.crease_group.as_ref()
        } else {
            None
        };
        let (next, delta) = subdivide_once(&cur, params, group)?;
        total = Some(match total {
            None => delta,
            Some(t) => t.then(delta),
        });
        cur = next;
    }
    Ok((
        cur,
        total.map(EmitDelta::into_topo_delta).unwrap_or_default(),
    ))
}

fn subdivide_once(
    src: &GeoDetail,
    params: &SubdivideParams,
    crease_group: Option<&String>,
) -> Result<(GeoDetail, EmitDelta), String> {
    let polys = collect_polys(src);
    let he = half_edges(&polys);
    let canon = |a: u32, b: u32| (a.min(b), a.max(b));

    // ---- edge table with crease sharpness ----
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (pi, p) in polys.iter().enumerate() {
        for c in 0..p.pts.len() {
            edge_faces
                .entry(canon(p.pts[c], p.pts[p.next(c)]))
                .or_default()
                .push(pi);
        }
    }
    let mut sharp: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    if let Some(AttrColumn::F32(col)) = src.vertex_attrs.get(&params.crease_attr) {
        for p in &polys {
            for c in 0..p.pts.len() {
                let s = col.get_or_default(p.vtx(c) as usize);
                if s > 0.0 {
                    let e = sharp
                        .entry(canon(p.pts[c], p.pts[p.next(c)]))
                        .or_insert(0.0);
                    *e = e.max(s);
                }
            }
        }
    }
    if let Some(name) = crease_group
        && let Some(g) = src.edge_groups.get(name)
        && params.crease_weight > 0.0
    {
        for i in g.iter_set_bits() {
            if let Some(e) = src.edge_table.get(i) {
                let s = sharp.entry(canon(e[0], e[1])).or_insert(0.0);
                *s = s.max(params.crease_weight);
            }
        }
    }
    let edge_sharp = |e: (u32, u32)| -> f32 {
        let faces = edge_faces.get(&e).map(|f| f.len()).unwrap_or(0);
        if faces != 2 || !is_manifold_edge(&he, e.0, e.1) {
            f32::INFINITY
        } else {
            sharp.get(&e).copied().unwrap_or(0.0)
        }
    };
    let bilinear = params.scheme == SubdivScheme::Bilinear;

    let mut build = Build::identity(src);
    // face points (as blends over source points)
    let face_blend: Vec<BTreeMap<u32, f64>> = polys
        .iter()
        .map(|p| {
            let w = 1.0 / p.pts.len() as f64;
            let mut m = BTreeMap::new();
            for &q in &p.pts {
                *m.entry(q).or_insert(0.0) += w;
            }
            m
        })
        .collect();
    let add_into = |dst: &mut BTreeMap<u32, f64>, src_m: &BTreeMap<u32, f64>, s: f64| {
        for (&k, &w) in src_m {
            *dst.entry(k).or_insert(0.0) += w * s;
        }
    };
    let mid = |a: u32, b: u32| -> BTreeMap<u32, f64> {
        let mut m = BTreeMap::new();
        *m.entry(a).or_insert(0.0) += 0.5;
        *m.entry(b).or_insert(0.0) += 0.5;
        m
    };
    let lerp_maps = |a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>, t: f64| {
        let mut m = BTreeMap::new();
        add_into(&mut m, a, 1.0 - t);
        add_into(&mut m, b, t);
        m
    };

    // ---- vertex points (in place: keep source ids) ----
    let mut nbrs: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut vfaces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for &(a, b) in edge_faces.keys() {
        nbrs.entry(a).or_default().insert(b);
        nbrs.entry(b).or_default().insert(a);
    }
    for (pi, p) in polys.iter().enumerate() {
        for &q in &p.pts {
            vfaces.entry(q).or_default().push(pi);
        }
    }
    if !bilinear {
        for (&v, ns) in &nbrs {
            let faces = &vfaces[&v];
            let creased: Vec<(u32, f32)> = ns
                .iter()
                .map(|&u| (u, edge_sharp(canon(v, u))))
                .filter(|(_, s)| *s > 0.0)
                .collect();
            let n = ns.len() as f64;
            let mut smooth = BTreeMap::new();
            let boundary = creased.iter().any(|(_, s)| s.is_infinite());
            if !boundary && faces.len() == ns.len() && n >= 3.0 {
                // (Q + 2R + (n-3)S) / n
                for &f in faces {
                    add_into(&mut smooth, &face_blend[f], 1.0 / (n * n));
                }
                for &u in ns {
                    add_into(&mut smooth, &mid(v, u), 2.0 / (n * n));
                }
                *smooth.entry(v).or_insert(0.0) += (n - 3.0) / n;
            } else {
                smooth.insert(v, 1.0);
            }
            let corner_pin =
                params.boundary == SubdivBoundary::EdgeAndCorner && boundary && ns.len() == 2;
            let sharp_map = if creased.len() == 2 && !corner_pin {
                let mut m = BTreeMap::new();
                m.insert(v, 0.75);
                *m.entry(creased[0].0).or_insert(0.0) += 0.125;
                *m.entry(creased[1].0).or_insert(0.0) += 0.125;
                Some(m)
            } else if creased.len() > 2 || corner_pin {
                Some(BTreeMap::from([(v, 1.0)]))
            } else {
                None
            };
            let map = match sharp_map {
                Some(sm) => {
                    let vs = creased.iter().map(|(_, s)| s.min(1.0)).sum::<f32>()
                        / creased.len().max(1) as f32;
                    let vs = if corner_pin { 1.0 } else { vs };
                    if vs >= 1.0 {
                        sm
                    } else {
                        lerp_maps(&smooth, &sm, vs as f64)
                    }
                }
                None => smooth,
            };
            build.pts[v as usize].blend = Blend::from_map(v, &map);
        }
    }

    // ---- edge points ----
    let mut edge_pt: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for (&(a, b), faces) in &edge_faces {
        let m = mid(a, b);
        let s = edge_sharp((a, b));
        let map = if bilinear || faces.len() != 2 || s >= 1.0 {
            m
        } else {
            let mut smooth = BTreeMap::new();
            add_into(&mut smooth, &m, 0.5);
            add_into(&mut smooth, &face_blend[faces[0]], 0.25);
            add_into(&mut smooth, &face_blend[faces[1]], 0.25);
            if s > 0.0 {
                lerp_maps(&smooth, &m, s as f64)
            } else {
                smooth
            }
        };
        let id = build.add_pt(Blend::from_map(a, &map), None, Carrier::Edge(a, b));
        edge_pt.insert((a, b), id);
    }
    // ---- face points + children ----
    let mut child_crease: Vec<(usize, [f32; 4])> = Vec::new();
    for (pi, p) in polys.iter().enumerate() {
        let fp = build.add_pt(
            Blend::from_map(p.pts[0], &face_blend[pi]),
            None,
            Carrier::Free,
        );
        let n = p.pts.len();
        let fw = 1.0 / n as f32;
        let face_vtx = Blend::weighted(
            p.vtx(0),
            &(0..n).map(|c| (p.vtx(c), fw)).collect::<Vec<_>>(),
        );
        for c in 0..n {
            let (prev, next) = (p.prev(c), p.next(c));
            let v = p.pts[c];
            let e_next = edge_pt[&canon(v, p.pts[next])];
            let e_prev = edge_pt[&canon(p.pts[prev], v)];
            let pts = vec![v, e_next, fp, e_prev];
            let vtx = vec![
                Blend::one(p.vtx(c)),
                Blend::weighted(p.vtx(c), &[(p.vtx(c), 0.5), (p.vtx(next), 0.5)]),
                face_vtx.clone(),
                Blend::weighted(p.vtx(c), &[(p.vtx(c), 0.5), (p.vtx(prev), 0.5)]),
            ];
            let sn = sharp.get(&canon(v, p.pts[next])).copied().unwrap_or(0.0);
            let sp = sharp.get(&canon(p.pts[prev], v)).copied().unwrap_or(0.0);
            let creases = [(sn - 1.0).max(0.0), 0.0, 0.0, (sp - 1.0).max(0.0)];
            let idx = if c == 0 {
                let slot = &mut build.polys[p.prim as usize];
                slot.pts = Some(pts);
                slot.vtx = vtx;
                slot.touched = true;
                p.prim as usize
            } else {
                let idx = build.add_poly(pts, vtx, p.prim, None);
                build.polys[idx].inherit_groups = true;
                idx
            };
            child_crease.push((idx, creases));
        }
    }
    let had_crease = !sharp.is_empty() || src.vertex_attrs.contains_key(&params.crease_attr);
    let (mut out, delta) = emit(&build);
    if had_crease {
        out.ensure_attr(
            AttrDomain::Vertex,
            &params.crease_attr,
            AttrType::F32,
            AttrInterpRule::CopyParent,
        );
        let starts: Vec<usize> = child_crease
            .iter()
            .map(|(prim, _)| match out.primitives[*prim] {
                GeoPrimKind::Polygon { vert_start, .. } => vert_start as usize,
                _ => 0,
            })
            .collect();
        if let Some(AttrColumn::F32(col)) = out.vertex_attrs.get_mut(&params.crease_attr) {
            for ((_, cr), start) in child_crease.iter().zip(starts) {
                for (k, s) in cr.iter().enumerate() {
                    col.set(start + k, *s);
                }
            }
        }
    }
    Ok((out, delta))
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_cube, primitive_cylinder, primitive_grid};

    /// Unit cube with labels: point attr `label`, per-face material ids, prim group `top`,
    /// edge group `rim` (the four top edges) and point group `top_pts`.
    fn labelled_cube() -> GeoDetail {
        let mut geo = GeoDetail::from_polymesh(&primitive_cube(1.0));
        geo.ensure_attr(
            AttrDomain::Point,
            "label",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        geo.ensure_attr(
            AttrDomain::Point,
            "Cd",
            AttrType::Vec3,
            AttrInterpRule::Lerp,
        );
        for p in 0..geo.point_count {
            let pos = geo.point_position(p);
            if let Some(AttrColumn::I32(c)) = geo.point_attrs.get_mut("label") {
                c.set(p, 100 + p as i32);
            }
            if let Some(AttrColumn::Vec3(c)) = geo.point_attrs.get_mut("Cd") {
                c.set(p, (pos + 0.5).to_array());
            }
            if pos.y > 0.0 {
                geo.set_group_member(GroupDomain::Point, "top_pts", p, true);
            }
        }
        if let Some(AttrColumn::U32(c)) = geo.prim_attrs.get_mut("material_id") {
            for p in 0..geo.prim_count {
                c.set(p, p as u32 + 1);
            }
        }
        // prim 2 is +Y in primitive_cube
        geo.set_group_member(GroupDomain::Prim, "top", 2, true);
        geo.rebuild_edge_table();
        let top: Vec<usize> = geo
            .edge_table
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                geo.point_position(e[0] as usize).y > 0.0
                    && geo.point_position(e[1] as usize).y > 0.0
            })
            .map(|(i, _)| i)
            .collect();
        for i in top {
            geo.set_group_member(GroupDomain::Edge, "rim", i, true);
        }
        geo
    }

    fn volume(geo: &GeoDetail) -> f32 {
        let mut v = 0.0;
        for p in collect_polys(geo) {
            let pos: Vec<Vec3> = p
                .pts
                .iter()
                .map(|&q| geo.point_position(q as usize))
                .collect();
            for i in 1..pos.len() - 1 {
                v += pos[0].dot(pos[i].cross(pos[i + 1])) / 6.0;
            }
        }
        v
    }

    fn assert_watertight(geo: &GeoDetail, what: &str) {
        let r = manifold_report(geo);
        assert!(r.is_watertight(), "{what} not watertight: {r:?}");
        assert_eq!(r.orphan_points, 0, "{what} has orphans: {r:?}");
    }

    fn group_count(geo: &GeoDetail, dom: GroupDomain, name: &str) -> usize {
        match dom {
            GroupDomain::Point => geo.point_groups.get(name).map(|g| g.count_ones()),
            GroupDomain::Edge => geo.edge_groups.get(name).map(|g| g.count_ones()),
            GroupDomain::Prim => geo.prim_groups.get(name).map(|g| g.count_ones()),
        }
        .unwrap_or(0)
    }

    #[test]
    fn manifold_report_cube_and_open_grid() {
        let cube = labelled_cube();
        assert_watertight(&cube, "cube");
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 2, 2));
        let r = manifold_report(&grid);
        assert!(r.boundary_edges > 0);
        assert!(!r.is_watertight());
    }

    #[test]
    fn bevel_rim_chamfer_is_watertight_with_analytic_volume() {
        let cube = labelled_cube();
        let d = 0.1;
        let params = PolyBevelParams {
            selection: BevelSelection::Edges(Some("rim".into())),
            distance: d,
            ..Default::default()
        };
        let (out, delta) = poly_bevel(&cube, &params).unwrap();
        assert_watertight(&out, "bevel rim");
        // 6 faces + 4 strips, no corner patches (2 bevelled edges meet a plain edge)
        assert_eq!(out.prim_count, 10);
        assert_eq!(group_count(&out, GroupDomain::Prim, "bevel_edge"), 4);
        assert_eq!(group_count(&out, GroupDomain::Prim, "bevel_corner"), 0);
        // each chamfer removes a prism of cross-section d^2/2 along the rim (4 edges, length 1)
        // minus corner overlap; the closed form for a mitred rim is 4*(d^2/2)*1 - 4*(d^3/3)
        let expect = 1.0 - (4.0 * (d * d / 2.0) - 4.0 * (d * d * d / 3.0));
        assert!((volume(&out) - expect).abs() < 1e-4, "vol {}", volume(&out));
        // the top face keeps its id, its group and material
        assert!(out.prim_groups["top"].contains(2));
        assert_eq!(group_count(&out, GroupDomain::Prim, "top"), 1);
        let prims = delta.domain(TopoDomain::Primitive).unwrap();
        assert!(prims.modified.contains(&2));
        assert!(prims.removed.is_empty());
        // top corners consumed, labels copied from their parents
        assert_eq!(delta.domain(TopoDomain::Point).unwrap().removed.len(), 4);
        for oi in 0..out.point_count {
            let parent = delta
                .source_of(TopoDomain::Point, oi as u32)
                .expect("every bevel point has a parent");
            let label = match &out.point_attrs["label"] {
                AttrColumn::I32(c) => c.get_or_default(oi),
                _ => unreachable!(),
            };
            assert_eq!(label, 100 + parent as i32);
        }
        assert!(group_count(&out, GroupDomain::Edge, "bevel_boundary") >= 8);
        // the rim group follows to the cut lines (strip borders lie on old faces, not old edges)
        // the 4 consumed top corners are replaced by 4 inset + 4 slide points
        assert_eq!(out.point_groups["top_pts"].count_ones(), 8);
    }

    #[test]
    fn bevel_all_edges_round_and_chamfer_divisions() {
        let cube = labelled_cube();
        for (shape, divs) in [
            (BevelShape::Chamfer, 1),
            (BevelShape::Chamfer, 2),
            (BevelShape::Round, 1),
            (BevelShape::Round, 2),
            (BevelShape::Round, 4),
        ] {
            let params = PolyBevelParams {
                selection: BevelSelection::Edges(None),
                distance: 0.1,
                shape,
                divisions: divs,
                ..Default::default()
            };
            let (out, _) = poly_bevel(&cube, &params).unwrap();
            assert_watertight(&out, &format!("{shape:?}/{divs}"));
            assert_eq!(group_count(&out, GroupDomain::Prim, "bevel_corner"), 8);
            assert_eq!(
                group_count(&out, GroupDomain::Prim, "bevel_edge"),
                12 * divs as usize
            );
            assert!(volume(&out) < 1.0 && volume(&out) > 0.9);
        }
        // round with more rows approaches the rounded-box volume: 1 - 12*(1 - pi/4) r^2 * (1-2r)
        // - 8 * corner deficit; check that round removes less than chamfer
        let vol = |shape, divs| {
            let p = PolyBevelParams {
                distance: 0.1,
                shape,
                divisions: divs,
                ..Default::default()
            };
            volume(&poly_bevel(&cube, &p).unwrap().0)
        };
        assert!(vol(BevelShape::Round, 4) > vol(BevelShape::Chamfer, 1));
        // edge-strip area of a single straight chamfer: 12 edges * (1 - 2d) * d*sqrt(2)
    }

    #[test]
    fn bevel_points_clamp_and_scale_attribute() {
        let mut cube = labelled_cube();
        cube.ensure_attr(
            AttrDomain::Point,
            "pscale",
            AttrType::F32,
            AttrInterpRule::Lerp,
        );
        if let Some(AttrColumn::F32(c)) = cube.point_attrs.get_mut("pscale") {
            for p in 0..cube.point_count {
                c.set(p, if p == 6 { 2.0 } else { 1.0 });
            }
        }
        let params = PolyBevelParams {
            selection: BevelSelection::Points(Some("top_pts".into())),
            distance: 0.1,
            distance_scale_attr: Some("pscale".into()),
            ..Default::default()
        };
        let (out, _) = poly_bevel(&cube, &params).unwrap();
        assert_watertight(&out, "vertex bevel");
        assert_eq!(group_count(&out, GroupDomain::Prim, "bevel_corner"), 4);
        // clamp: an enormous distance never crosses the edge midpoint
        let params = PolyBevelParams {
            selection: BevelSelection::Edges(None),
            distance: 5.0,
            ..Default::default()
        };
        let (out, _) = poly_bevel(&cube, &params).unwrap();
        let (mn, mx) = out.bounding_box();
        assert!(mn.cmpge(Vec3::splat(-0.5001)).all() && mx.cmple(Vec3::splat(0.5001)).all());
        // ignore flat edges: a subdivided grid face has no creases to bevel
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 3, 3));
        let (flat, d) = poly_bevel(&grid, &PolyBevelParams::default()).unwrap();
        assert_eq!(flat.prim_count, grid.prim_count);
        assert!(
            d.domain(TopoDomain::Primitive)
                .is_none_or(|p| p.created.is_empty())
        );
    }

    #[test]
    fn bevel_none_shape_leaves_tagged_open_fillet() {
        let cube = labelled_cube();
        let params = PolyBevelParams {
            selection: BevelSelection::Edges(Some("rim".into())),
            shape: BevelShape::None,
            ..Default::default()
        };
        let (out, _) = poly_bevel(&cube, &params).unwrap();
        let r = manifold_report(&out);
        assert!(r.boundary_edges > 0);
        assert_eq!(
            r.boundary_edges,
            group_count(&out, GroupDomain::Edge, "bevel_boundary")
        );
    }

    #[test]
    fn extrude_top_face_volume_groups_and_ids() {
        let cube = labelled_cube();
        let params = PolyExtrudeParams {
            group: Some("top".into()),
            distance: 0.5,
            divisions: 2,
            ..Default::default()
        };
        let (out, delta) = poly_extrude(&cube, &params).unwrap();
        assert_watertight(&out, "extrude");
        assert!((volume(&out) - 1.5).abs() < 1e-5);
        assert_eq!(group_count(&out, GroupDomain::Prim, "extrude_side"), 8);
        assert!(out.prim_groups["extrude_front"].contains(2));
        assert!(out.prim_groups["top"].contains(2));
        assert_eq!(group_count(&out, GroupDomain::Prim, "top"), 1);
        assert!((out.bounding_box().1.y - 1.0).abs() < 1e-6);
        let created = &delta.domain(TopoDomain::Primitive).unwrap().created;
        assert_eq!(created.len(), 8);
        assert!(created.iter().all(|c| c.parent == Some(2)));
        // walls inherit the face's material
        if let AttrColumn::U32(c) = &out.prim_attrs["material_id"] {
            for p in created {
                assert_eq!(c.get_or_default(p.new as usize), 3);
            }
        }
        // inset + twist + scale + back
        let params = PolyExtrudeParams {
            group: Some("top".into()),
            distance: 0.3,
            inset: 0.1,
            twist_deg: 30.0,
            front_scale: 0.5,
            ..Default::default()
        };
        let (out, _) = poly_extrude(&cube, &params).unwrap();
        assert_watertight(&out, "extrude inset/twist");
        let (mn, mx) = out.bounding_box();
        assert!(mx.y > 0.79 && mx.y < 0.81 && mn.y > -0.51);
    }

    #[test]
    fn extrude_individual_vs_connected_and_point_normals() {
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 2, 2));
        let con = poly_extrude(
            &grid,
            &PolyExtrudeParams {
                mode: ExtrudeMode::Connected,
                ..Default::default()
            },
        )
        .unwrap()
        .0;
        let ind = poly_extrude(
            &grid,
            &PolyExtrudeParams {
                mode: ExtrudeMode::Individual,
                ..Default::default()
            },
        )
        .unwrap()
        .0;
        let faces = grid.prim_count;
        // connected: walls only on the outer border; individual: 4 walls per face
        assert_eq!(
            group_count(&ind, GroupDomain::Prim, "extrude_side"),
            4 * faces
        );
        assert!(group_count(&con, GroupDomain::Prim, "extrude_side") < 4 * faces);
        // closed cube extruded as one region along point normals inflates without walls
        let cube = labelled_cube();
        let (out, _) = poly_extrude(
            &cube,
            &PolyExtrudeParams {
                point_normals: true,
                distance: 0.1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_watertight(&out, "inflate");
        assert_eq!(out.prim_count, 6);
        assert!(volume(&out) > 1.0);
    }

    #[test]
    fn fill_and_bridge_close_open_tubes() {
        // open cylinder: delete caps by building from the side quads only
        let cyl = GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 8));
        let polys = collect_polys(&cyl);
        let mut b = Build::identity(&cyl);
        let side_count = polys.iter().filter(|p| p.pts.len() == 4).count();
        b.polys
            .retain(|p| p.pts.as_ref().is_some_and(|q| q.len() == 4));
        let (tube, _) = emit(&b);
        assert_eq!(tube.prim_count, side_count);
        assert_eq!(manifold_report(&tube).boundary_edges, 16);
        for mode in [FillMode::Ngon, FillMode::TriangleFan] {
            let (filled, _) = poly_fill(
                &tube,
                &PolyFillParams {
                    mode,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_watertight(&filled, "fill");
            assert!(volume(&filled) > 0.0);
            if mode == FillMode::Ngon {
                assert_eq!(group_count(&filled, GroupDomain::Prim, "fill_ngon"), 2);
            }
        }
        // bridging the two rims of the tube gives a closed torus-like solid
        let (bridged, _) = poly_bridge(
            &tube,
            &PolyBridgeParams {
                divisions: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let r = manifold_report(&bridged);
        assert_eq!(r.boundary_edges, 0, "{r:?}");
        assert_eq!(r.inconsistent_edges, 0, "{r:?}");
        assert_eq!(group_count(&bridged, GroupDomain::Prim, "bridge"), 24);
        // mismatched loops fail with a diagnostic
        let mut mesh = primitive_grid(1.0, 1.0, 1, 1);
        let other = primitive_grid(1.0, 1.0, 2, 1);
        let base = mesh.positions.len() as u32;
        for p in &other.positions {
            mesh.add_vertex(*p + Vec3::Y);
        }
        for f in &other.faces {
            mesh.add_face(
                f.verts.iter().map(|v| v + base).collect(),
                f.uvs.clone(),
                f.smooth,
                f.material_slot,
            );
        }
        let g = GeoDetail::from_polymesh(&mesh);
        let err = poly_bridge(&g, &PolyBridgeParams::default()).unwrap_err();
        assert!(err.contains("loop sizes differ"), "{err}");
    }

    #[test]
    fn subdivide_cube_matches_catmull_clark_and_creases_sharpen() {
        let cube = labelled_cube();
        let (out, _) = subdivide(&cube, &SubdivideParams::default()).unwrap();
        assert_watertight(&out, "cc1");
        assert_eq!(out.prim_count, 24);
        // source corner (+,+,+) is point 6 and stays point 6 at 5/18
        let p = out.point_position(6);
        assert!((p - Vec3::splat(5.0 / 18.0)).length() < 1e-6, "{p}");
        // groups: the top face's 4 children are in `top`
        assert_eq!(group_count(&out, GroupDomain::Prim, "top"), 4);
        // crease weight grows sharpness monotonically
        let corner = |w: f32| {
            let params = SubdivideParams {
                levels: 2,
                crease_group: Some("rim".into()),
                crease_weight: w,
                ..Default::default()
            };
            subdivide(&cube, &params).unwrap().0.point_position(6).y
        };
        let (c0, c1, c2, c3) = (corner(0.0), corner(0.5), corner(1.0), corner(2.0));
        assert!(c0 < c1 && c1 < c2 && c2 < c3, "{c0} {c1} {c2} {c3}");
        // infinitely sharp everywhere keeps the cube
        let mut sharp = cube.clone();
        sharp.ensure_attr(
            AttrDomain::Vertex,
            "creaseweight",
            AttrType::F32,
            AttrInterpRule::CopyParent,
        );
        if let Some(AttrColumn::F32(c)) = sharp.vertex_attrs.get_mut("creaseweight") {
            for v in 0..sharp.vertex_count {
                c.set(v, 10.0);
            }
        }
        let (s, _) = subdivide(
            &sharp,
            &SubdivideParams {
                levels: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((volume(&s) - 1.0).abs() < 1e-5);
        // open grid stays bounded; corner pinning keeps the corners
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 2, 2));
        let (g, _) = subdivide(
            &grid,
            &SubdivideParams {
                levels: 3,
                boundary: SubdivBoundary::EdgeAndCorner,
                ..Default::default()
            },
        )
        .unwrap();
        let (gmn, gmx) = g.bounding_box();
        let (smn, smx) = grid.bounding_box();
        assert!((gmn - smn).length() < 1e-5 && (gmx - smx).length() < 1e-5);
        // volume converges: level 3 and 4 within 1 %
        let v = |l| {
            volume(
                &subdivide(
                    &cube,
                    &SubdivideParams {
                        levels: l,
                        ..Default::default()
                    },
                )
                .unwrap()
                .0,
            )
        };
        let (v2, v3, v4) = (v(2), v(3), v(4));
        assert!(v2 > v3 && v3 > v4, "{v2} {v3} {v4}");
        assert!(
            (v3 - v4) < 0.5 * (v2 - v3) && (v3 - v4) / v4 < 0.02,
            "{v2} {v3} {v4}"
        );
    }

    #[test]
    fn fixture_cube_bevel_extrude_subdivide_is_stable_and_deterministic() {
        let run = || {
            let cube = labelled_cube();
            let (a, _) = poly_bevel(
                &cube,
                &PolyBevelParams {
                    selection: BevelSelection::Edges(Some("rim".into())),
                    distance: 0.1,
                    shape: BevelShape::Round,
                    divisions: 2,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_watertight(&a, "fixture bevel");
            let (b, _) = poly_extrude(
                &a,
                &PolyExtrudeParams {
                    group: Some("top".into()),
                    distance: 0.25,
                    inset: 0.1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_watertight(&b, "fixture extrude");
            let (c, _) = subdivide(
                &b,
                &SubdivideParams {
                    levels: 2,
                    crease_group: Some("bevel_boundary".into()),
                    crease_weight: 1.0,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_watertight(&c, "fixture subdivide");
            c
        };
        let first = run();
        let second = run();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        // attributes and groups survive the whole chain
        for name in ["label", "Cd", "P"] {
            assert_eq!(first.point_attrs[name].len(), first.point_count, "{name}");
        }
        if let AttrColumn::I32(c) = &first.point_attrs["label"] {
            assert!((0..first.point_count).all(|p| (100..108).contains(&c.get_or_default(p))));
        }
        for g in ["top", "bevel_edge", "extrude_front", "extrude_side"] {
            assert!(group_count(&first, GroupDomain::Prim, g) > 0, "{g}");
        }
        assert!(group_count(&first, GroupDomain::Point, "top_pts") > 0);
        assert!(
            group_count(&first, GroupDomain::Edge, "rim") == 0
                || first.edge_groups.contains_key("rim")
        );
        if let AttrColumn::U32(c) = &first.prim_attrs["material_id"] {
            assert!((0..first.prim_count).all(|p| (1..=6).contains(&c.get_or_default(p))));
        }
    }

    #[test]
    fn sop_dag_chain_cooks_bit_identical_and_reuses_cache() {
        use crate::sop_dag::{SopCache, SopDag, SopOp};
        use crate::wrangle_vm::WrangleEvalContext;
        use std::sync::Arc;
        let mut dag = SopDag::new();
        let input = dag.add_node("cube", SopOp::InputPort { port_index: 0 });
        let bevel = dag.add_node(
            "bevel",
            SopOp::PolyBevel(PolyBevelParams {
                selection: BevelSelection::Edges(Some("rim".into())),
                shape: BevelShape::Round,
                divisions: 3,
                ..Default::default()
            }),
        );
        let extrude = dag.add_node(
            "extrude",
            SopOp::PolyExtrude(PolyExtrudeParams {
                group: Some("top".into()),
                inset: 0.05,
                twist_deg: 15.0,
                ..Default::default()
            }),
        );
        let subd = dag.add_node("subd", SopOp::Subdivide(SubdivideParams::default()));
        dag.connect(input, 0, bevel, 0).unwrap();
        dag.connect(bevel, 0, extrude, 0).unwrap();
        dag.connect(extrude, 0, subd, 0).unwrap();
        dag.set_display_node(subd).unwrap();
        let inputs = vec![Arc::new(labelled_cube())];
        let ctx = WrangleEvalContext::default();
        let mut cache_a = SopCache::new();
        let mut cache_b = SopCache::new();
        let (a, rep_a) = dag
            .cook_node_with_report(subd, &mut cache_a, &inputs, &ctx)
            .unwrap();
        let (b, _) = dag
            .cook_node_with_report(subd, &mut cache_b, &inputs, &ctx)
            .unwrap();
        assert_eq!(rep_a.cooked_nodes, 4);
        // every modelling node reports its topology delta, in cook order
        let ids: Vec<_> = rep_a.topo_deltas.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![bevel, extrude, subd]);
        assert!(rep_a.topo_deltas.iter().all(|(_, d)| !d.is_identity()));
        assert_eq!(
            serde_json::to_vec(&*a).unwrap(),
            serde_json::to_vec(&*b).unwrap()
        );
        assert_watertight(&a, "dag chain");
        // warm recook is a pure cache hit
        let (_, warm) = dag
            .cook_node_with_report(subd, &mut cache_a, &inputs, &ctx)
            .unwrap();
        assert_eq!(warm.cooked_nodes, 0);
        assert!(warm.topo_deltas.is_empty());
        // a bridge with mismatched loops surfaces a modelling error
        let bridge = dag.add_node("bridge", SopOp::PolyBridge(PolyBridgeParams::default()));
        dag.connect(input, 0, bridge, 0).unwrap();
        let err = dag
            .cook_node_with_report(bridge, &mut SopCache::new(), &inputs, &ctx)
            .unwrap_err();
        assert!(matches!(err, crate::sop_dag::SopError::Modeling { .. }));
    }

    #[test]
    fn subdivide_two_levels_composes_topo_delta_to_source_ids() {
        let cube = labelled_cube();
        let params = SubdivideParams {
            levels: 2,
            ..Default::default()
        };
        let (out, delta) = subdivide(&cube, &params).unwrap();
        assert_eq!(out.prim_count, 6 * 16);
        let prims = delta.domain(TopoDomain::Primitive).unwrap();
        // the first child of every face keeps the face id through both levels
        assert!(prims.removed.is_empty() && prims.remapped.is_empty());
        assert_eq!(prims.created.len(), 6 * 16 - 6);
        assert!(
            prims
                .created
                .iter()
                .all(|c| c.parent.is_some_and(|p| p < 6))
        );
        assert_eq!(prims.modified, (0..6).collect::<Vec<u32>>());
        let points = delta.domain(TopoDomain::Point).unwrap();
        assert!(points.removed.is_empty());
        assert_eq!(points.created.len(), out.point_count - 8);
        assert!(
            points
                .created
                .iter()
                .all(|c| c.parent.is_some_and(|p| p < 8))
        );
        // cage points move to their limit position
        assert_eq!(points.modified, (0..8).collect::<Vec<u32>>());
        for p in 0..8 {
            assert_eq!(delta.map_old(TopoDomain::Point, p), Some(p));
            assert_eq!(delta.source_of(TopoDomain::Point, p), Some(p));
        }
    }
}
