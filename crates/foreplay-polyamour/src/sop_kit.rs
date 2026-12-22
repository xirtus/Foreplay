// SPDX-License-Identifier: MPL-2.0
//! Shared building blocks of the attribute, clean-up, fit and instancing operators
//! (`foreplay-polyamour::sop_kit`): typed errors, name patterns, fast column gathers, subset
//! rebuilds, deterministic nearest queries and cook reports.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain, PagedColumn,
};
use crate::remesh::{Bvh, closest_on_tri};
use crate::selection_raycast::canonical_edge;
use bevy_math::Vec3;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Detail attribute that holds the JSON report of the last reporting operator.
pub const REPORT_ATTR: &str = "sop_report";

/// Longest list of element ids kept in a report (the counts are always complete).
pub const REPORT_ID_LIMIT: usize = 64;

/// Why a request could not be carried out. Every message says how to fix the call.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OpError {
    #[error("{domain:?} attribute '{name}' does not exist; available: {available}. Fix: {fix}")]
    MissingAttr {
        domain: AttrDomain,
        name: String,
        available: String,
        fix: String,
    },
    #[error("{domain:?} group '{name}' does not exist; available: {available}")]
    MissingGroup {
        domain: GroupDomain,
        name: String,
        available: String,
    },
    #[error("attribute '{name}' has type {found:?}, which {what} cannot use. Fix: {fix}")]
    WrongType {
        name: String,
        found: AttrType,
        what: String,
        fix: String,
    },
    #[error("parameter '{param}' is invalid: {why}. Fix: {fix}")]
    BadParam {
        param: String,
        why: String,
        fix: String,
    },
    #[error("input {port} is unusable: {why}. Fix: {fix}")]
    BadInput {
        port: usize,
        why: String,
        fix: String,
    },
}

pub(crate) fn bad_param(param: &str, why: impl Into<String>, fix: impl Into<String>) -> OpError {
    OpError::BadParam {
        param: param.into(),
        why: why.into(),
        fix: fix.into(),
    }
}

pub(crate) fn finite(param: &str, values: &[f32]) -> Result<(), OpError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(bad_param(param, "it is not finite", "pass a finite number"))
    }
}

fn listing<'a>(names: impl Iterator<Item = &'a String>) -> String {
    let all: Vec<&str> = names.map(String::as_str).take(24).collect();
    if all.is_empty() {
        "none".into()
    } else {
        all.join(", ")
    }
}

/// Attribute lookup with a typed error that names what exists and where else it was found.
pub(crate) fn attr<'a>(
    geo: &'a GeoDetail,
    domain: AttrDomain,
    name: &str,
) -> Result<&'a AttrColumn, OpError> {
    geo.domain_attrs(domain).get(name).ok_or_else(|| {
        let other = [
            AttrDomain::Point,
            AttrDomain::Vertex,
            AttrDomain::Primitive,
            AttrDomain::Detail,
        ]
        .into_iter()
        .find(|d| *d != domain && geo.domain_attrs(*d).contains_key(name));
        OpError::MissingAttr {
            domain,
            name: name.into(),
            available: listing(geo.domain_attrs(domain).keys()),
            fix: match other {
                Some(d) => format!("it exists on {d:?}; use that class or promote it first"),
                None => "check the spelling or create it upstream".into(),
            },
        }
    })
}

pub(crate) fn group<'a>(
    geo: &'a GeoDetail,
    domain: GroupDomain,
    name: &str,
) -> Result<&'a GeoGroup, OpError> {
    let map = match domain {
        GroupDomain::Point => &geo.point_groups,
        GroupDomain::Edge => &geo.edge_groups,
        GroupDomain::Prim => &geo.prim_groups,
    };
    map.get(name).ok_or_else(|| OpError::MissingGroup {
        domain,
        name: name.into(),
        available: listing(map.keys()),
    })
}

/// Members of an optional group; everything when no group is named.
pub(crate) fn mask(
    geo: &GeoDetail,
    domain: GroupDomain,
    name: Option<&str>,
    len: usize,
) -> Result<Vec<bool>, OpError> {
    match name {
        None => Ok(vec![true; len]),
        Some(n) => {
            let g = group(geo, domain, n)?;
            Ok((0..len).map(|i| g.contains(i)).collect())
        }
    }
}

/// Stores `report` as text in the [`REPORT_ATTR`] detail attribute.
pub(crate) fn write_report<R: Serialize>(geo: &mut GeoDetail, report: &R) {
    let text = serde_json::to_string(report).unwrap_or_default();
    let id = geo.interner.intern(&text);
    geo.detail_attrs.insert(
        REPORT_ATTR.into(),
        AttrColumn::InternedStr(PagedColumn::from_vec(vec![id; geo.detail_count], 0)),
    );
    geo.set_attr_interp_rule(AttrDomain::Detail, REPORT_ATTR, AttrInterpRule::CopyParent);
}

/// The JSON report the last reporting operator left on `geo`.
#[must_use]
pub fn read_report(geo: &GeoDetail) -> Option<serde_json::Value> {
    match geo
        .detail_attrs
        .get(REPORT_ATTR)?
        .get_value(0, &geo.interner)?
    {
        AttrValue::InternedStr(_, s) => serde_json::from_str(&s).ok(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Name patterns
// ---------------------------------------------------------------------------------------------

/// `*` matches any run, `?` one character.
fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    let mut back: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            back = Some((p, t));
            p += 1;
        } else if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == text[t]) {
            p += 1;
            t += 1;
        } else if let Some((bp, bt)) = back {
            p = bp + 1;
            t = bt + 1;
            back = Some((bp, bt + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|c| *c == b'*')
}

/// Matches a list of name patterns in order; `^pattern` removes what earlier ones added.
pub(crate) fn matches_any(patterns: &[String], name: &str) -> bool {
    let mut hit = patterns.first().is_some_and(|p| p.starts_with('^'));
    for p in patterns {
        match p.strip_prefix('^') {
            Some(p) => hit &= !glob(p.as_bytes(), name.as_bytes()),
            None => hit |= glob(p.as_bytes(), name.as_bytes()),
        }
    }
    hit
}

pub(crate) fn is_pattern(p: &str) -> bool {
    p.starts_with('^') || p.contains(['*', '?'])
}

// ---------------------------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------------------------

/// `src[idx[i]]` for every `i`. Out-of-range indices read the default.
pub(crate) fn gather(src: &AttrColumn, idx: &[u32]) -> AttrColumn {
    macro_rules! go {
        ($($v:ident),*) => {
            match src {
                $(AttrColumn::$v(c) => {
                    AttrColumn::$v(if c.is_all_constant() && !c.is_empty()
                        && idx.iter().all(|&i| (i as usize) < c.len())
                    {
                        let mut out = PagedColumn::new(idx.len(), c.default_value.clone());
                        out.fill_constant(c.get_or_default(0));
                        out
                    } else {
                        let flat = c.to_vec();
                        let d = c.default_value;
                        let vals: Vec<_> = idx.par_iter().with_min_len(4096)
                            .map(|&i| flat.get(i as usize).copied().unwrap_or(d)).collect();
                        PagedColumn::from_vec(vals, d)
                    })
                })*
            }
        };
    }
    go!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4, InternedStr)
}

pub(crate) fn positions(geo: &GeoDetail) -> Vec<Vec3> {
    let mut p: Vec<Vec3> = match geo.point_attrs.get("P") {
        Some(AttrColumn::Vec3(c)) => c.to_vec().into_iter().map(Vec3::from_array).collect(),
        _ => Vec::new(),
    };
    p.resize(geo.point_count, Vec3::ZERO);
    p
}

pub(crate) fn set_positions(geo: &mut GeoDetail, p: &[Vec3]) {
    let v = p.iter().map(|p| p.to_array()).collect();
    geo.point_attrs.insert(
        "P".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(v, [0.0; 3])),
    );
}

pub(crate) fn point_refs(geo: &GeoDetail) -> Vec<u32> {
    let mut r = match geo.vertex_attrs.get("point_ref") {
        Some(AttrColumn::U32(c)) => c.to_vec(),
        _ => Vec::new(),
    };
    r.resize(geo.vertex_count, 0);
    r
}

/// Vertex range of a polygon or polyline.
pub(crate) fn prim_range(prim: &GeoPrimKind) -> std::ops::Range<usize> {
    match *prim {
        GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        }
        | GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        } => vert_start as usize..(vert_start as usize + vert_count as usize),
        _ => 0..0,
    }
}

/// Numeric value of element `i` (integers convert).
pub(crate) fn number(col: &AttrColumn, i: usize) -> Option<f64> {
    match col {
        AttrColumn::F32(c) => c.get(i).map(f64::from),
        AttrColumn::I32(c) => c.get(i).map(f64::from),
        AttrColumn::U32(c) => c.get(i).map(f64::from),
        _ => None,
    }
}

/// Every element as a number, or a typed error for vector and text attributes.
pub(crate) fn numbers(
    geo: &GeoDetail,
    domain: AttrDomain,
    name: &str,
    what: &str,
) -> Result<Vec<f32>, OpError> {
    let col = attr(geo, domain, name)?;
    if !matches!(col.kind(), AttrType::F32 | AttrType::I32 | AttrType::U32) {
        return Err(OpError::WrongType {
            name: name.into(),
            found: col.kind(),
            what: what.into(),
            fix: "use a float or integer attribute".into(),
        });
    }
    Ok((0..geo.domain_len(domain))
        .map(|i| number(col, i).unwrap_or(0.0) as f32)
        .collect())
}

/// Sortable identity of an element value: integers and text compare as such, floats by bits.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Key {
    Int(i64),
    Text(String),
    Bits(Vec<u32>),
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Key::Int(i) => write!(f, "{i}"),
            Key::Text(s) => f.write_str(s),
            Key::Bits(b) => {
                let v: Vec<String> = b.iter().map(|b| f32::from_bits(*b).to_string()).collect();
                f.write_str(&v.join(","))
            }
        }
    }
}

pub(crate) fn key_of(geo: &GeoDetail, col: &AttrColumn, i: usize) -> Key {
    // `+ 0.0` folds negative zero into zero.
    let bits = |v: &[f32]| Key::Bits(v.iter().map(|x| (x + 0.0).to_bits()).collect());
    match col.get_value(i, &geo.interner) {
        Some(AttrValue::I32(v)) => Key::Int(v.into()),
        Some(AttrValue::U32(v)) => Key::Int(v.into()),
        Some(AttrValue::InternedStr(_, s)) => Key::Text(s),
        Some(AttrValue::F32(v)) => bits(&[v]),
        Some(AttrValue::Vec2(v)) => bits(&v),
        Some(AttrValue::Vec3(v)) => bits(&v),
        Some(AttrValue::Vec4(v) | AttrValue::Quat(v)) => bits(&v),
        Some(AttrValue::Mat4(v)) => bits(&v),
        None => Key::Int(0),
    }
}

/// Numbers the distinct values of a column in sorted order: `(id per element, sorted keys)`.
pub(crate) fn classes(geo: &GeoDetail, col: &AttrColumn, len: usize) -> (Vec<u32>, Vec<Key>) {
    if let AttrColumn::InternedStr(c) = col {
        // Text repeats a lot: rank the interner once.
        let ids: Vec<u32> = (0..len).map(|i| c.get_or_default(i)).collect();
        let used: BTreeSet<u32> = ids.iter().copied().collect();
        let sorted: BTreeSet<&str> = used.iter().map(|&i| geo.interner.resolve(i)).collect();
        let rank: BTreeMap<&str, u32> = sorted
            .iter()
            .enumerate()
            .map(|(r, s)| (*s, r as u32))
            .collect();
        let of: BTreeMap<u32, u32> = used
            .iter()
            .map(|&i| (i, rank[geo.interner.resolve(i)]))
            .collect();
        return (
            ids.iter().map(|i| of[i]).collect(),
            sorted.into_iter().map(|s| Key::Text(s.into())).collect(),
        );
    }
    let keys: Vec<Key> = (0..len).map(|i| key_of(geo, col, i)).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    sorted.dedup();
    (
        keys.iter()
            .map(|k| sorted.binary_search(k).unwrap_or(0) as u32)
            .collect(),
        sorted,
    )
}

// ---------------------------------------------------------------------------------------------
// Union-find
// ---------------------------------------------------------------------------------------------

/// Union-find whose representative is always the lowest member.
pub(crate) struct Sets(pub(crate) Vec<u32>);

impl Sets {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }
    pub(crate) fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let up = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = up;
            i = up;
        }
        i
    }
    pub(crate) fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

// ---------------------------------------------------------------------------------------------
// Edges
// ---------------------------------------------------------------------------------------------

/// One use of an edge by a polygon corner: the edge runs from corner `v` to corner `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct EdgeUse {
    pub(crate) key: u64,
    pub(crate) v: u32,
    pub(crate) w: u32,
    pub(crate) prim: u32,
}

impl EdgeUse {
    pub(crate) fn edge(&self) -> [u32; 2] {
        [(self.key >> 32) as u32, self.key as u32]
    }
}

pub(crate) fn edge_key(a: u32, b: u32) -> u64 {
    let [a, b] = canonical_edge(a, b);
    (u64::from(a) << 32) | u64::from(b)
}

/// Every polygon edge use, sorted by edge (uses of one edge are contiguous).
pub(crate) fn edge_uses(geo: &GeoDetail, refs: &[u32]) -> Vec<EdgeUse> {
    let mut uses = Vec::with_capacity(refs.len());
    for (prim, kind) in geo.primitives.iter().enumerate() {
        if !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let r = prim_range(kind);
        for v in r.clone() {
            let w = if v + 1 == r.end { r.start } else { v + 1 };
            if refs[v] != refs[w] {
                uses.push(EdgeUse {
                    key: edge_key(refs[v], refs[w]),
                    v: v as u32,
                    w: w as u32,
                    prim: prim as u32,
                });
            }
        }
    }
    uses.par_sort_unstable();
    uses
}

fn split_key(k: u64) -> [u32; 2] {
    [(k >> 32) as u32, k as u32]
}

/// Edge keys of a run of primitives, one per polygon corner, in corner order. Corners past the
/// end of `refs` count as point 0.
fn corner_edges<'a>(prims: &'a [GeoPrimKind], refs: &'a [u32]) -> impl Iterator<Item = u64> + 'a {
    let at = |v: usize| refs.get(v).copied().unwrap_or(0);
    prims
        .iter()
        .filter(|kind| matches!(kind, GeoPrimKind::Polygon { .. }))
        .flat_map(move |kind| {
            let r = prim_range(kind);
            r.clone().map(move |v| {
                let w = if v + 1 == r.end { r.start } else { v + 1 };
                edge_key(at(v), at(w))
            })
        })
}

/// Distinct keys as `(key, place of first use)`, sorted by key.
fn first_uses(keys: impl Iterator<Item = u64>) -> Vec<(u64, u32)> {
    let mut seq: Vec<(u64, u32)> = keys.zip(0u32..).collect();
    seq.par_sort_unstable();
    seq.dedup_by_key(|e| e.0);
    seq
}

/// Turns the places of first use into ranks (0, 1, 2, ...).
fn rank_places(seq: &mut [(u64, u32)]) {
    let top = seq.iter().map(|e| e.1 as usize + 1).max().unwrap_or(0);
    let mut rank = vec![0u32; top];
    for e in &*seq {
        rank[e.1 as usize] = 1;
    }
    let mut next = 0;
    for r in &mut rank {
        next += std::mem::replace(r, next);
    }
    for e in seq {
        e.1 = rank[e.1 as usize];
    }
}

/// Fills the edge table and its index from every polygon edge, then the loose edges, in order
/// of first use. `refs` holds the point of every vertex. Edge groups are not touched.
pub(crate) fn build_edge_table(geo: &mut GeoDetail, refs: &[u32]) {
    let loose = geo.loose_edges.iter().map(|e| edge_key(e[0], e[1]));
    let mut seq = first_uses(corner_edges(&geo.primitives, refs).chain(loose));
    rank_places(&mut seq);
    geo.edge_table = vec![[0; 2]; seq.len()];
    for &(k, i) in &seq {
        geo.edge_table[i as usize] = split_key(k);
    }
    geo.edge_index_map = seq
        .iter()
        .map(|&(k, i)| (split_key(k), i as usize))
        .collect();
}

/// [`build_edge_table`] for a geometry made of independent runs: run `i` owns the primitives
/// from `runs[i].0`, the points from `runs[i].1` and the loose edges from `runs[i].2`. Returns
/// false, with nothing changed, when an edge leaves the points of its run.
pub(crate) fn build_edge_table_in_runs(
    geo: &mut GeoDetail,
    refs: &[u32],
    runs: &[[usize; 3]],
) -> bool {
    struct Run {
        /// Edges sorted by key, with their place in the output table.
        edges: Vec<(u64, u32)>,
        /// How many of them come from polygons.
        polygon: u32,
    }
    let ends = [geo.primitives.len(), geo.point_count, geo.loose_edges.len()];
    let built: Option<Vec<Run>> = runs
        .par_iter()
        .with_min_len(16)
        .enumerate()
        .map(|(i, start)| {
            let end = runs.get(i + 1).unwrap_or(&ends);
            let own = start[1] as u32..end[1] as u32;
            let loose = &geo.loose_edges[start[2]..end[2]];
            let mut inside = true;
            let mut corners = 0;
            let keys = corner_edges(&geo.primitives[start[0]..end[0]], refs)
                .inspect(|_| corners += 1)
                .chain(loose.iter().map(|e| edge_key(e[0], e[1])))
                .inspect(|k| inside &= split_key(*k).iter().all(|p| own.contains(p)));
            let mut edges = first_uses(keys);
            let polygon = edges.iter().filter(|e| e.1 < corners).count() as u32;
            rank_places(&mut edges);
            inside.then_some(Run { edges, polygon })
        })
        .collect();
    let Some(mut built) = built else {
        return false;
    };
    // The table lists the polygon edges of all runs first, then the loose ones.
    let polygons: u32 = built.iter().map(|r| r.polygon).sum();
    let (mut p, mut l) = (0, polygons);
    for run in &mut built {
        for e in &mut run.edges {
            e.1 = if e.1 < run.polygon {
                e.1 + p
            } else {
                e.1 - run.polygon + l
            };
        }
        p += run.polygon;
        l += run.edges.len() as u32 - run.polygon;
    }
    geo.edge_table = vec![[0; 2]; l as usize];
    for &(k, i) in built.iter().flat_map(|r| &r.edges) {
        geo.edge_table[i as usize] = split_key(k);
    }
    // Runs follow each other in point order, so the keys are already sorted.
    geo.edge_index_map = built
        .iter()
        .flat_map(|r| &r.edges)
        .map(|&(k, i)| (split_key(k), i as usize))
        .collect();
    true
}

// ---------------------------------------------------------------------------------------------
// Rebuild from element lists
// ---------------------------------------------------------------------------------------------

/// Output geometry written as lists of source elements. Sources may repeat (instancing) or be
/// left out (removal); every attribute and group follows its source element.
#[derive(Default)]
pub(crate) struct Selection {
    /// Source point of every output point.
    pub(crate) points: Vec<u32>,
    /// Source primitive and output corner count (0 for packed and volume primitives).
    pub(crate) prims: Vec<(u32, u32)>,
    /// Source vertex of every output corner, in primitive order.
    pub(crate) verts: Vec<u32>,
    /// Output point of every output corner.
    pub(crate) refs: Vec<u32>,
    /// Loose edges between output points, with the source edge they stand for.
    pub(crate) loose: Vec<([u32; 2], [u32; 2])>,
}

impl Selection {
    pub(crate) fn build(&self, src: &GeoDetail) -> GeoDetail {
        let mut out = GeoDetail {
            point_count: self.points.len(),
            vertex_count: self.verts.len(),
            prim_count: self.prims.len(),
            detail_count: src.detail_count,
            detail_attrs: src.detail_attrs.clone(),
            attr_interp_rules: src.attr_interp_rules.clone(),
            interner: src.interner.clone(),
            loose_edges: self.loose.iter().map(|l| l.0).collect(),
            ..GeoDetail::new()
        };
        let prim_src: Vec<u32> = self.prims.iter().map(|p| p.0).collect();
        let take = |map: &BTreeMap<String, AttrColumn>, idx: &[u32]| {
            map.iter()
                .map(|(k, c)| (k.clone(), gather(c, idx)))
                .collect::<BTreeMap<_, _>>()
        };
        out.point_attrs = take(&src.point_attrs, &self.points);
        out.vertex_attrs = take(&src.vertex_attrs, &self.verts);
        out.prim_attrs = take(&src.prim_attrs, &prim_src);
        out.vertex_attrs.insert(
            "point_ref".into(),
            AttrColumn::U32(PagedColumn::from_vec(self.refs.clone(), 0)),
        );
        let mut start = 0u32;
        out.primitives.reserve(self.prims.len());
        for &(p, n) in &self.prims {
            out.primitives.push(match src.primitives[p as usize] {
                GeoPrimKind::Polygon { .. } => GeoPrimKind::Polygon {
                    vert_start: start,
                    vert_count: n,
                },
                GeoPrimKind::Polyline { .. } => GeoPrimKind::Polyline {
                    vert_start: start,
                    vert_count: n,
                },
                GeoPrimKind::Packed { kind, packed_idx } => {
                    let idx = out.packed_payloads.len() as u32;
                    if let Some(pay) = src.packed_payloads.get(packed_idx as usize) {
                        out.packed_payloads.push(pay.clone());
                    }
                    GeoPrimKind::Packed {
                        kind,
                        packed_idx: idx,
                    }
                }
                GeoPrimKind::Vdb { volume_idx } => {
                    let idx = out.vdb_volumes.len() as u32;
                    if let Some(vol) = src.vdb_volumes.get(volume_idx as usize) {
                        out.vdb_volumes.push(vol.clone());
                    }
                    GeoPrimKind::Vdb { volume_idx: idx }
                }
            });
            start += n;
        }
        let pick = |g: &GeoGroup, domain: GroupDomain, idx: &[u32]| {
            let mut o = GeoGroup::new(domain, idx.len());
            for (i, &s) in idx.iter().enumerate() {
                if g.contains(s as usize) {
                    o.set(i, true);
                }
            }
            o
        };
        for (n, g) in &src.point_groups {
            let g = pick(g, GroupDomain::Point, &self.points);
            out.point_groups.insert(n.clone(), g);
        }
        for (n, g) in &src.prim_groups {
            let g = pick(g, GroupDomain::Prim, &prim_src);
            out.prim_groups.insert(n.clone(), g);
        }
        build_edge_table(&mut out, &self.refs);
        if src.edge_groups.is_empty() {
            return out;
        }
        // An output edge inherits the groups of the source edges it was made from.
        let old = point_refs(src);
        let mut from: Vec<(u64, usize)> = Vec::with_capacity(self.verts.len());
        for kind in &out.primitives {
            if !matches!(kind, GeoPrimKind::Polygon { .. }) {
                continue;
            }
            let r = prim_range(kind);
            for v in r.clone() {
                let w = if v + 1 == r.end { r.start } else { v + 1 };
                let source = edge_key(old[self.verts[v] as usize], old[self.verts[w] as usize]);
                let edge = canonical_edge(self.refs[v], self.refs[w]);
                if let Some(&e) = out.edge_index_map.get(&edge) {
                    from.push((source, e));
                }
            }
        }
        for (new, source) in &self.loose {
            if let Some(&e) = out.edge_index_map.get(&canonical_edge(new[0], new[1])) {
                from.push((edge_key(source[0], source[1]), e));
            }
        }
        for (n, g) in &src.edge_groups {
            let tagged: std::collections::HashSet<u64> = g
                .iter_set_bits()
                .filter_map(|i| src.edge_table.get(i))
                .map(|e| edge_key(e[0], e[1]))
                .collect();
            let mut o = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
            for (s, e) in &from {
                if tagged.contains(s) {
                    o.set(*e, true);
                }
            }
            out.edge_groups.insert(n.clone(), o);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Nearest queries
// ---------------------------------------------------------------------------------------------

/// Box tree whose nearest query breaks distance ties by the lowest item id.
pub(crate) struct Nearest {
    bvh: Bvh,
}

impl Nearest {
    pub(crate) fn new(boxes: &[(Vec3, Vec3)]) -> Self {
        Self {
            bvh: Bvh::build(boxes),
        }
    }

    /// Closest item with `dist2(item) <= limit`. `dist2` may return infinity to veto an item.
    pub(crate) fn closest(
        &self,
        p: Vec3,
        limit: f32,
        mut dist2: impl FnMut(u32) -> f32,
    ) -> Option<(u32, f32)> {
        let nodes = &self.bvh.nodes;
        if nodes.is_empty() || !p.is_finite() {
            return None;
        }
        let mut best = (u32::MAX, limit);
        let mut stack = [(0u32, 0.0f32); 96];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let (n, d) = stack[sp];
            if d > best.1 {
                continue;
            }
            let node = &nodes[n as usize];
            if node.count > 0 {
                let s = node.start as usize;
                for &i in &self.bvh.items[s..s + node.count as usize] {
                    let d = dist2(i);
                    if d < best.1 || (d == best.1 && i < best.0 && d.is_finite()) {
                        best = (i, d);
                    }
                }
            } else {
                let (l, r) = (n + 1, node.right);
                let dl = Bvh::box_d2(&nodes[l as usize], p);
                let dr = Bvh::box_d2(&nodes[r as usize], p);
                let pair = if dl <= dr {
                    [(r, dr), (l, dl)]
                } else {
                    [(l, dl), (r, dr)]
                };
                for e in pair {
                    if e.1 <= best.1 && sp < stack.len() {
                        stack[sp] = e;
                        sp += 1;
                    }
                }
            }
        }
        (best.0 != u32::MAX).then_some(best)
    }

    /// Calls `hit` for every item whose box is within `sqrt(r2)` of `p` (any order).
    pub(crate) fn within(&self, p: Vec3, r2: f32, mut hit: impl FnMut(u32)) {
        if self.bvh.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0u32];
        while let Some(n) = stack.pop() {
            let node = &self.bvh.nodes[n as usize];
            if Bvh::box_d2(node, p) > r2 {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for &i in &self.bvh.items[s..s + node.count as usize] {
                    hit(i);
                }
            } else {
                stack.push(node.right);
                stack.push(n + 1);
            }
        }
    }
}

/// Points as a nearest query; non-finite points are never found.
pub(crate) struct PointCloud {
    ids: Vec<u32>,
    pub(crate) pos: Vec<Vec3>,
    tree: Nearest,
}

impl PointCloud {
    pub(crate) fn new(pos: Vec<Vec3>) -> Self {
        let ids: Vec<u32> = (0..pos.len() as u32)
            .filter(|&i| pos[i as usize].is_finite())
            .collect();
        let boxes: Vec<_> = ids
            .iter()
            .map(|&i| (pos[i as usize], pos[i as usize]))
            .collect();
        Self {
            tree: Nearest::new(&boxes),
            ids,
            pos,
        }
    }

    pub(crate) fn closest(&self, p: Vec3) -> Option<(u32, f32)> {
        let (k, d) = self.tree.closest(p, f32::INFINITY, |k| {
            self.pos[self.ids[k as usize] as usize].distance_squared(p)
        })?;
        Some((self.ids[k as usize], d))
    }

    /// `(squared distance, point)` of every point within `r2`, sorted.
    pub(crate) fn within(&self, p: Vec3, r2: f32) -> Vec<(f32, usize)> {
        let mut v = Vec::new();
        self.tree.within(p, r2, |k| {
            let i = self.ids[k as usize] as usize;
            let d2 = p.distance_squared(self.pos[i]);
            if d2 <= r2 {
                v.push((d2, i));
            }
        });
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v
    }
}

/// A located point on a triangulated surface.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub(crate) tri: u32,
    pub(crate) bary: [f32; 3],
    pub(crate) pos: Vec3,
    pub(crate) d2: f32,
}

/// Polygons of a geometry as triangles that remember their corners and primitive.
pub(crate) struct Surface {
    pub(crate) corners: Vec<[Vec3; 3]>,
    /// Vertex (corner) ids of each triangle.
    pub(crate) verts: Vec<[u32; 3]>,
    pub(crate) prim: Vec<u32>,
    tree: Option<Nearest>,
}

impl Surface {
    /// Triangles of every polygon in `keep`; triangles with non-finite corners are skipped.
    pub(crate) fn new(geo: &GeoDetail, keep: impl Fn(usize) -> bool) -> Self {
        let pos = positions(geo);
        let refs = point_refs(geo);
        let mut s = Self {
            corners: Vec::new(),
            verts: Vec::new(),
            prim: Vec::new(),
            tree: None,
        };
        for (prim, kind) in geo.primitives.iter().enumerate() {
            if !matches!(kind, GeoPrimKind::Polygon { .. }) || !keep(prim) {
                continue;
            }
            let r = prim_range(kind);
            if r.len() < 3 {
                continue;
            }
            let at = |k: usize| {
                pos.get(refs[r.start + k] as usize)
                    .copied()
                    .unwrap_or(Vec3::NAN)
            };
            let mut push = |t: [usize; 3]| {
                let c = t.map(&at);
                if c.iter().all(|p| p.is_finite()) {
                    s.corners.push(c);
                    s.verts.push(t.map(|k| (r.start + k) as u32));
                    s.prim.push(prim as u32);
                }
            };
            if r.len() == 3 {
                push([0, 1, 2]);
            } else {
                let local: Vec<Vec3> = (0..r.len()).map(at).collect();
                if local.iter().any(|p| !p.is_finite()) {
                    continue;
                }
                let n = crate::sop_modeling::newell_pos(&local).normalize_or(Vec3::Y);
                let ids: Vec<u32> = (0..r.len() as u32).collect();
                for t in crate::mesh::PolyMesh::ear_clip_polygon(&ids, &local, n) {
                    push(t);
                }
            }
        }
        s
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.corners.is_empty()
    }

    /// Builds the search tree needed by [`Self::closest`].
    pub(crate) fn index(&mut self) {
        let boxes: Vec<_> = self
            .corners
            .par_iter()
            .with_min_len(4096)
            .map(|[a, b, c]| (a.min(*b).min(*c), a.max(*b).max(*c)))
            .collect();
        self.tree = Some(Nearest::new(&boxes));
    }

    /// Closest surface point, looking no further than triangle `known`.
    pub(crate) fn closest_from(&self, p: Vec3, known: u32) -> Option<Hit> {
        let dist2 = |i: u32| {
            let [a, b, c] = self.corners[i as usize];
            closest_on_tri(p, a, b, c).0.distance_squared(p)
        };
        let limit = dist2(known);
        let limit = if limit.is_finite() {
            limit
        } else {
            f32::INFINITY
        };
        let (tri, d2) = self.tree.as_ref()?.closest(p, limit, dist2)?;
        let [a, b, c] = self.corners[tri as usize];
        let (pos, bary) = closest_on_tri(p, a, b, c);
        Some(Hit { tri, bary, pos, d2 })
    }

    /// Closest surface point among triangles accepted by `keep`.
    pub(crate) fn closest(&self, p: Vec3, keep: impl Fn(u32) -> bool) -> Option<Hit> {
        let (tri, d2) = self.tree.as_ref()?.closest(p, f32::INFINITY, |i| {
            if !keep(i) {
                return f32::INFINITY;
            }
            let [a, b, c] = self.corners[i as usize];
            closest_on_tri(p, a, b, c).0.distance_squared(p)
        })?;
        let [a, b, c] = self.corners[tri as usize];
        let (pos, bary) = closest_on_tri(p, a, b, c);
        Some(Hit { tri, bary, pos, d2 })
    }
}

// ---------------------------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------------------------

/// SplitMix64 finaliser over two words: a stateless random number per `(seed, id)`.
pub(crate) fn hash2(seed: u64, id: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(id.wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform number in `[0, 1)` from a hash.
pub(crate) fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}
