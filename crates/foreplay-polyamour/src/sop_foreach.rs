// SPDX-License-Identifier: MPL-2.0
//! Loops over pieces and iterations (`SopOp::ForEach`).
//!
//! The operator holds a sub-graph (the *body*) and says what each of the body's
//! `SopOp::InputPort { port_index }` nodes receives ([`LoopPort`]): the current piece, the last
//! result, one of the operator's own inputs, or a small metadata record.
//!
//! * **Pieces** are split by an attribute in one pass. A point used by
//!   several pieces is copied into each. Integer ids run in
//!   ascending order, text ids in order of first appearance; negative or empty ids form one
//!   piece of their own, last. Points and volumes that belong to no piece bypass the body and
//!   follow the merged result.
//! * **Order.** Results are merged in iteration order, so the output does not depend on threads.
//! * **Parallel** whenever an iteration does not need the previous one (no [`LoopPort::LastResult`]
//!   in use and no stop test). There is nothing to switch on.
//! * **Cache.** Every iteration is stored in the cook cache under the contents of what the body
//!   really reads, so an edit to one piece cooks one body. The index and value count only if
//!   the body reads them. Body nodes that depend on no iteration data cook once per loop.
//! * **Metadata** is a geometry with detail attributes `index`, `count`, `value` and `name`.
//!   Wrangles in the body can also read `ch("loop_index")`, `ch("loop_count")` and
//!   `ch("loop_value")`.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_carry::{blank_like, merge_geo, write_range};
use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain,
};
use crate::geo_fingerprint::content_hash;
use crate::sop_dag::{CookReport, MerkleHash, SopCache, SopDag, SopError, SopNodeId, SopOp};
use crate::sop_manifest::CarriedData;
use crate::sop_trace::TraceClock;
use crate::wrangle_vm::WrangleEvalContext;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Input ports of the operator: the geometry looped over and three constant inputs.
pub const FOREACH_INPUTS: usize = 4;

/// Iterations handled between two looks at the limits.
const CHUNK: usize = 1024;

/// What a body input receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopPort {
    /// The current piece (the whole input 0 in a [`LoopOver::Count`] loop).
    Piece,
    /// The result of the previous iteration; before the first one, [`ForEachParams::start`].
    LastResult,
    /// The operator's input `n`, untouched, the same in every iteration.
    Input(usize),
    /// Iteration record (see the module docs).
    Metadata,
}

/// What the loop runs over.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LoopOver {
    /// One iteration per distinct value of an integer or text attribute (point or primitive).
    /// In the point domain a primitive goes with its first point.
    Pieces { domain: AttrDomain, attr: String },
    /// One iteration per point (alone, without primitives) or per primitive.
    Elements { domain: AttrDomain },
    /// A fixed number of iterations; the value is `start + index * step`.
    Count { count: u32, start: f32, step: f32 },
}

/// What a stop test measures on the last result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LoopMeasure {
    Points,
    Prims,
    /// First component of a detail attribute.
    Detail(String),
}

/// Ends the loop when the measure is above (or below) `value`. Tested before every iteration,
/// so a loop may run zero times.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopStop {
    pub measure: LoopMeasure,
    pub above: bool,
    pub value: f64,
}

/// What comes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopGather {
    Merge,
    Last,
}

/// What [`LoopPort::LastResult`] holds in the first iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopStart {
    Input,
    Empty,
}

/// What a failing body does to the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopOnError {
    /// The operator fails with the first failing iteration.
    Stop,
    /// The iteration yields its piece (or the last result) unchanged; the report lists it.
    KeepSource,
}

/// Limits; exceeding one is an error that names the iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopLimits {
    pub iterations: u32,
    /// Points plus primitives over all results.
    pub elements: u64,
    pub milliseconds: Option<u64>,
}

impl Default for LoopLimits {
    fn default() -> Self {
        Self {
            iterations: 1_000_000,
            elements: 200_000_000,
            milliseconds: None,
        }
    }
}

/// Settings of `SopOp::ForEach`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForEachParams {
    /// Graph cooked in every iteration; its display node is the result.
    pub body: SopDag,
    /// `ports[i]` feeds the body's `InputPort { port_index: i }`.
    pub ports: Vec<LoopPort>,
    pub over: LoopOver,
    pub stop: Option<LoopStop>,
    pub gather: LoopGather,
    pub start: LoopStart,
    pub on_error: LoopOnError,
    /// Runs only this iteration (for debugging a body).
    pub only: Option<u32>,
    pub limits: LoopLimits,
}

impl ForEachParams {
    fn new(body: SopDag, ports: Vec<LoopPort>, over: LoopOver, gather: LoopGather) -> Self {
        Self {
            body,
            ports,
            over,
            stop: None,
            gather,
            start: LoopStart::Input,
            on_error: LoopOnError::Stop,
            only: None,
            limits: LoopLimits::default(),
        }
    }

    /// One body cook per value of `attr`, merged. Body port 0 is the piece, port 1 the metadata.
    #[must_use]
    pub fn pieces(body: SopDag, domain: AttrDomain, attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::new(
            body,
            vec![LoopPort::Piece, LoopPort::Metadata],
            LoopOver::Pieces { domain, attr },
            LoopGather::Merge,
        )
    }

    /// `count` rounds, each on the last result. Body port 0 is the last result, port 1 the
    /// metadata, port 2 the original input.
    #[must_use]
    pub fn feedback(body: SopDag, count: u32) -> Self {
        Self::new(
            body,
            vec![LoopPort::LastResult, LoopPort::Metadata, LoopPort::Input(0)],
            LoopOver::Count {
                count,
                start: 0.0,
                step: 1.0,
            },
            LoopGather::Last,
        )
    }

    /// Whether the body holds a wrangle, whose time and parameters then belong to the cache key.
    pub(crate) fn uses_wrangle(&self) -> bool {
        self.body_nodes().iter().any(|&id| match self.op(id) {
            Some(SopOp::AttrWrangle { .. }) => true,
            Some(SopOp::ForEach(p)) => p.uses_wrangle(),
            _ => false,
        })
    }

    fn op(&self, id: SopNodeId) -> Option<&SopOp> {
        self.body.get_node(id).map(|n| &n.op)
    }

    /// Body nodes that the display node depends on.
    fn body_nodes(&self) -> BTreeSet<SopNodeId> {
        let mut seen = BTreeSet::new();
        let mut open: Vec<SopNodeId> = self.body.display_node().into_iter().collect();
        while let Some(id) = open.pop() {
            if seen.insert(id) {
                open.extend(self.body.upstream_inputs(id));
            }
        }
        seen
    }

    /// Custom data of each operator input that every path through the body keeps.
    pub(crate) fn carries(&self) -> Vec<Vec<CarriedData>> {
        fn walk(
            p: &ForEachParams,
            id: SopNodeId,
            memo: &mut BTreeMap<SopNodeId, Vec<Vec<CarriedData>>>,
        ) -> Vec<Vec<CarriedData>> {
            if let Some(known) = memo.get(&id) {
                return known.clone();
            }
            let mut out = vec![Vec::new(); FOREACH_INPUTS];
            match p.op(id) {
                Some(SopOp::InputPort { port_index }) => {
                    let port = match p.ports.get(*port_index) {
                        Some(LoopPort::Piece | LoopPort::LastResult) => Some(0),
                        Some(LoopPort::Input(n)) => Some(*n),
                        _ => None,
                    };
                    if let Some(set) = port.and_then(|n| out.get_mut(n)) {
                        *set = crate::sop_manifest::carry_everything();
                    }
                }
                Some(op) => {
                    let carries = op.manifest().carries;
                    for (k, up) in p.body.upstream_inputs(id).into_iter().enumerate() {
                        let Some(kept) = carries.get(k).or(carries.last()) else {
                            continue;
                        };
                        for (to, from) in out.iter_mut().zip(walk(p, up, memo)) {
                            for c in from {
                                if kept.contains(&c) && !to.contains(&c) {
                                    to.push(c);
                                }
                            }
                        }
                    }
                }
                None => {}
            }
            memo.insert(id, out.clone());
            out
        }
        let mut out = match self.body.display_node() {
            Some(id) => walk(self, id, &mut BTreeMap::new()),
            None => vec![Vec::new(); FOREACH_INPUTS],
        };
        // Whole-geometry data follows input 0 through every operator.
        let detail = CarriedData::Attrs(AttrDomain::Detail);
        if !out[0].contains(&detail) {
            out[0].push(detail);
        }
        for set in &mut out {
            set.sort_unstable();
        }
        out
    }
}

/// One iteration in a [`LoopReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopIteration {
    pub index: u32,
    /// Piece id, element index or loop value as text.
    pub value: String,
    pub points: usize,
    pub prims: usize,
    pub cached: bool,
    /// Time in the body; 0 when cached.
    pub nanos: u64,
    pub error: Option<String>,
}

/// What a loop did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopReport {
    pub iterations: Vec<LoopIteration>,
    pub cooked: usize,
    pub cached: usize,
    pub failed: usize,
    /// Body nodes that ran, over all iterations.
    pub body_nodes: usize,
    /// Index at which the stop test ended the loop.
    pub stopped_at: Option<u32>,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Splitting
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum LoopValue {
    Number(f32),
    Id(i64),
    Text(String),
}

impl LoopValue {
    fn number(&self, index: u32) -> f32 {
        match self {
            LoopValue::Number(v) => *v,
            LoopValue::Id(v) => *v as f32,
            LoopValue::Text(_) => index as f32,
        }
    }
    fn text(&self) -> String {
        match self {
            LoopValue::Number(v) => v.to_string(),
            LoopValue::Id(v) => v.to_string(),
            LoopValue::Text(s) => s.clone(),
        }
    }
}

/// Lists of elements per piece in one array.
#[derive(Default)]
struct Lists {
    starts: Vec<usize>,
    items: Vec<u32>,
}

const NONE: u32 = u32::MAX;

impl Lists {
    /// Counting sort of `0..owner.len()` by owner; elements owned by `NONE` are left out.
    fn new(owner: &[u32], pieces: usize) -> Self {
        let mut starts = vec![0usize; pieces + 1];
        for &o in owner.iter().filter(|&&o| o != NONE) {
            starts[o as usize + 1] += 1;
        }
        for i in 0..pieces {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut items = vec![0u32; starts[pieces]];
        for (e, &o) in owner.iter().enumerate().filter(|(_, o)| **o != NONE) {
            items[next[o as usize]] = e as u32;
            next[o as usize] += 1;
        }
        Self { starts, items }
    }

    fn of(&self, piece: usize) -> &[u32] {
        match self.starts.get(piece..piece + 2) {
            Some(&[a, b]) => &self.items[a..b],
            _ => &[],
        }
    }
}

struct Split {
    values: Vec<LoopValue>,
    prims: Lists,
    points: Lists,
    loose: Lists,
    /// Everything that belongs to no piece.
    rest: Option<GeoDetail>,
}

fn vertex_range(prim: &GeoPrimKind) -> std::ops::Range<usize> {
    match *prim {
        GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        }
        | GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        } => vert_start as usize..vert_start as usize + vert_count as usize,
        _ => 0..0,
    }
}

fn domain_name(d: AttrDomain) -> &'static str {
    match d {
        AttrDomain::Point => "point",
        AttrDomain::Vertex => "vertex",
        AttrDomain::Primitive => "primitive",
        AttrDomain::Detail => "detail",
    }
}

/// Piece number of every element of `domain`, with the value of each piece.
fn piece_owners(
    geo: &GeoDetail,
    domain: AttrDomain,
    attr: &str,
) -> Result<(Vec<u32>, Vec<LoopValue>), String> {
    let n = geo.domain_len(domain);
    if n == 0 {
        // Nothing to split is no error, whatever attributes exist.
        return Ok((Vec::new(), Vec::new()));
    }
    let columns = geo.domain_attrs(domain);
    let usable = || -> String {
        let names: Vec<&str> = columns
            .iter()
            .filter(|(_, c)| {
                matches!(
                    c.kind(),
                    AttrType::I32 | AttrType::U32 | AttrType::InternedStr
                )
            })
            .map(|(name, _)| name.as_str())
            .collect();
        if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        }
    };
    let Some(col) = columns.get(attr) else {
        return Err(format!(
            "no {} attribute '{attr}' to split by; add a Connectivity node before the loop or \
             use one of: {}",
            domain_name(domain),
            usable()
        ));
    };
    if let AttrColumn::InternedStr(c) = col {
        let mut piece_of = BTreeMap::new();
        let mut values = Vec::new();
        let mut unnamed = false;
        let mut owner: Vec<u32> = (0..n)
            .map(|i| {
                let text = geo.interner.resolve(c.get_or_default(i));
                if text.is_empty() {
                    unnamed = true;
                    return NONE;
                }
                *piece_of.entry(text).or_insert_with(|| {
                    values.push(LoopValue::Text(text.to_string()));
                    values.len() as u32 - 1
                })
            })
            .collect();
        if unnamed {
            let last = values.len() as u32;
            values.push(LoopValue::Text(String::new()));
            owner
                .iter_mut()
                .filter(|o| **o == NONE)
                .for_each(|o| *o = last);
        }
        return Ok((owner, values));
    }
    let ids: Vec<i64> = match col {
        AttrColumn::I32(c) => (0..n).map(|i| i64::from(c.get_or_default(i))).collect(),
        AttrColumn::U32(c) => (0..n).map(|i| i64::from(c.get_or_default(i))).collect(),
        _ => {
            return Err(format!(
                "attribute '{attr}' is {:?}; pieces need an integer or text attribute, such as: {}",
                col.kind(),
                usable()
            ));
        }
    };
    let top = ids.iter().copied().max().unwrap_or(-1);
    let (mut owner, mut values) = if top < 4 * n as i64 + 64 {
        // Ids are dense enough for a table.
        let mut table = vec![NONE; (top + 1).max(0) as usize];
        ids.iter()
            .filter(|&&id| id >= 0)
            .for_each(|&id| table[id as usize] = 0);
        let mut values = Vec::new();
        for (id, t) in table.iter_mut().enumerate().filter(|(_, t)| **t == 0) {
            *t = values.len() as u32;
            values.push(LoopValue::Id(id as i64));
        }
        let owner: Vec<u32> = ids
            .iter()
            .map(|&id| if id < 0 { NONE } else { table[id as usize] })
            .collect();
        (owner, values)
    } else {
        let mut sorted: Vec<i64> = ids.iter().copied().filter(|&id| id >= 0).collect();
        sorted.sort_unstable();
        sorted.dedup();
        let owner = ids
            .iter()
            .map(|id| sorted.binary_search(id).map_or(NONE, |k| k as u32))
            .collect();
        (owner, sorted.into_iter().map(LoopValue::Id).collect())
    };
    if owner.contains(&NONE) {
        let last = values.len() as u32;
        values.push(LoopValue::Id(-1));
        owner
            .iter_mut()
            .filter(|o| **o == NONE)
            .for_each(|o| *o = last);
    }
    Ok((owner, values))
}

fn split(geo: &GeoDetail, over: &LoopOver) -> Result<Split, String> {
    let (domain, owner, values) = match over {
        LoopOver::Pieces { domain, attr } => {
            if !matches!(domain, AttrDomain::Point | AttrDomain::Primitive) {
                return Err(format!(
                    "cannot split by a {} attribute; use the point or primitive domain",
                    domain_name(*domain)
                ));
            }
            let (owner, values) = piece_owners(geo, *domain, attr)?;
            (*domain, owner, values)
        }
        LoopOver::Elements { domain } => {
            if !matches!(domain, AttrDomain::Point | AttrDomain::Primitive) {
                return Err(format!(
                    "cannot loop over {} elements; use points or primitives",
                    domain_name(*domain)
                ));
            }
            let n = geo.domain_len(*domain) as u32;
            let values = (0..n).map(|i| LoopValue::Id(i64::from(i))).collect();
            (*domain, (0..n).collect(), values)
        }
        LoopOver::Count { .. } => unreachable!("count loops are not split"),
    };
    let pieces = values.len();
    if *over
        == (LoopOver::Elements {
            domain: AttrDomain::Point,
        })
    {
        return Ok(Split {
            values,
            prims: Lists::default(),
            points: Lists::new(&owner, pieces),
            loose: Lists::default(),
            rest: None,
        });
    }

    let by_point = domain == AttrDomain::Point;
    let refs = crate::sop_kit::point_refs(geo);
    let point_of = |v: usize| refs.get(v).copied().unwrap_or(0) as usize;
    let mut prim_owner = Vec::new();
    let mut point_owner = Vec::new();
    if by_point {
        prim_owner = geo
            .primitives
            .iter()
            .map(|p| {
                let r = vertex_range(p);
                if r.is_empty() {
                    return NONE;
                }
                let first = point_of(r.start);
                owner.get(first).copied().unwrap_or(NONE)
            })
            .collect();
        point_owner = owner;
    } else {
        prim_owner.extend_from_slice(&owner);
    }
    // First piece that holds each point.
    let mut holder = if by_point {
        point_owner.clone()
    } else {
        let mut holder = vec![NONE; geo.point_count];
        for (prim, &o) in geo.primitives.iter().zip(&prim_owner) {
            for v in vertex_range(prim) {
                if let Some(h) = holder.get_mut(point_of(v))
                    && *h == NONE
                {
                    *h = o;
                }
            }
        }
        holder
    };
    let loose_owner: Vec<u32> = geo
        .loose_edges
        .iter()
        .map(|e| holder.get(e[0] as usize).copied().unwrap_or(NONE))
        .collect();
    for (e, &o) in geo.loose_edges.iter().zip(&loose_owner) {
        if let Some(h) = holder.get_mut(e[1] as usize)
            && *h == NONE
        {
            *h = o;
        }
    }

    let left = |owner: &[u32]| -> Vec<u32> {
        (0..owner.len() as u32)
            .filter(|&i| owner[i as usize] == NONE)
            .collect()
    };
    let (rest_points, rest_prims, rest_loose) =
        (left(&holder), left(&prim_owner), left(&loose_owner));
    let mut volume_used = vec![false; geo.vdb_volumes.len()];
    for p in &geo.primitives {
        if let GeoPrimKind::Vdb { volume_idx } = p
            && let Some(u) = volume_used.get_mut(*volume_idx as usize)
        {
            *u = true;
        }
    }
    let rest = (!rest_points.is_empty()
        || !rest_prims.is_empty()
        || !rest_loose.is_empty()
        || volume_used.contains(&false))
    .then(|| {
        let mut rest = extract(geo, &rest_prims, &rest_points, &rest_loose);
        for (v, _) in geo.vdb_volumes.iter().zip(&volume_used).filter(|v| !v.1) {
            rest.vdb_volumes.push(Arc::clone(v));
        }
        rest
    });
    Ok(Split {
        values,
        prims: Lists::new(&prim_owner, pieces),
        points: Lists::new(&point_owner, pieces),
        loose: Lists::new(&loose_owner, pieces),
        rest,
    })
}

/// Copies elements out of one geometry, with the points they use, attributes and groups
/// included. Element order is kept. Pieces hold the text they use first, so their text ids do
/// not depend on their neighbours.
struct Extractor<'a> {
    geo: &'a GeoDetail,
    refs: Vec<u32>,
    /// Empty geometry with every column, rule and detail value of the source.
    blank: GeoDetail,
}

impl<'a> Extractor<'a> {
    fn new(geo: &'a GeoDetail) -> Self {
        let mut blank = GeoDetail::new();
        blank.detail_count = geo.detail_count;
        blank.attr_interp_rules.clone_from(&geo.attr_interp_rules);
        for domain in [AttrDomain::Point, AttrDomain::Vertex, AttrDomain::Primitive] {
            for (name, src) in geo.domain_attrs(domain) {
                // `insert` replaces the empty canonical columns.
                blank
                    .domain_attrs_mut(domain)
                    .insert(name.clone(), blank_like(src, 0));
            }
        }
        Self {
            geo,
            refs: crate::sop_kit::point_refs(geo),
            blank,
        }
    }

    /// Hash of what all pieces have in common.
    fn schema_hash(&self) -> MerkleHash {
        let mut all = self.blank.clone();
        self.finish_detail(&mut all);
        let edges = u8::from(!self.geo.edge_table.is_empty());
        content_hash(&all).combine(&MerkleHash::from_bytes(&[edges]))
    }

    fn finish_detail(&self, out: &mut GeoDetail) {
        if self.geo.detail_attrs.is_empty() {
            return;
        }
        let text = self.geo.interner.remap_into(&mut out.interner);
        for (name, src) in &self.geo.detail_attrs {
            let mut col = blank_like(src, src.len());
            write_range(&mut col, 0, src, src.len(), &text);
            match out.detail_attrs.get_mut(name) {
                Some(old) => *old = col,
                None => {
                    out.detail_attrs.insert(name.clone(), col);
                }
            }
        }
    }

    /// The listed elements. The edge table is left to [`Self::finish_edges`].
    fn elements(&self, prims: &[u32], points: &[u32], loose: &[u32]) -> (GeoDetail, Vec<u32>) {
        let geo = self.geo;
        let mut out = self.blank.clone();
        let mut verts: Vec<u32> = Vec::new();
        out.primitives.reserve_exact(prims.len());
        for &p in prims {
            let mut prim = geo.primitives[p as usize];
            let range = vertex_range(&prim);
            match &mut prim {
                GeoPrimKind::Polygon { vert_start, .. }
                | GeoPrimKind::Polyline { vert_start, .. } => {
                    *vert_start = verts.len() as u32;
                }
                GeoPrimKind::Packed { packed_idx, .. } => {
                    if let Some(payload) = geo.packed_payloads.get(*packed_idx as usize) {
                        *packed_idx = out.packed_payloads.len() as u32;
                        out.packed_payloads.push(payload.clone());
                    }
                }
                GeoPrimKind::Vdb { volume_idx } => {
                    if let Some(vol) = geo.vdb_volumes.get(*volume_idx as usize) {
                        *volume_idx = out.vdb_volumes.len() as u32;
                        out.vdb_volumes.push(Arc::clone(vol));
                    }
                }
            }
            out.primitives.push(prim);
            verts.extend(range.map(|v| v as u32));
        }
        let point_of = |v: u32| self.refs.get(v as usize).copied().unwrap_or(0);
        let mut pts: Vec<u32> = points.to_vec();
        pts.extend(verts.iter().map(|&v| point_of(v)));
        pts.extend(loose.iter().flat_map(|&e| geo.loose_edges[e as usize]));
        pts.sort_unstable();
        pts.dedup();
        let local = |p: u32| pts.binary_search(&p).map_or(0, |i| i as u32);
        out.loose_edges = loose
            .iter()
            .map(|&e| geo.loose_edges[e as usize].map(local))
            .collect();
        let refs: Vec<u32> = verts.iter().map(|&v| local(point_of(v))).collect();
        self.fill(&mut out, &pts, &verts, prims, &refs);
        (out, pts)
    }

    /// Attributes and groups of `out` from the source elements in the lists; `refs` holds the
    /// point of every vertex.
    fn fill(&self, out: &mut GeoDetail, pts: &[u32], verts: &[u32], prims: &[u32], refs: &[u32]) {
        let geo = self.geo;
        out.point_count = pts.len();
        out.vertex_count = verts.len();
        out.prim_count = prims.len();

        for (domain, items) in [
            (AttrDomain::Point, pts),
            (AttrDomain::Vertex, verts),
            (AttrDomain::Primitive, prims),
        ] {
            let n = items.len();
            let from = geo.domain_attrs(domain);
            let GeoDetail {
                point_attrs,
                vertex_attrs,
                prim_attrs,
                interner,
                ..
            } = &mut *out;
            let to = match domain {
                AttrDomain::Point => point_attrs,
                AttrDomain::Vertex => vertex_attrs,
                _ => prim_attrs,
            };
            for (name, dst) in to {
                dst.resize(n);
                match (&mut *dst, from.get(name)) {
                    (AttrColumn::InternedStr(d), Some(AttrColumn::InternedStr(s))) => {
                        for (i, &e) in items.iter().enumerate() {
                            let text = geo.interner.resolve(s.get_or_default(e as usize));
                            d.set(i, interner.intern(text));
                        }
                    }
                    (AttrColumn::U32(d), Some(AttrColumn::U32(_)))
                        if domain == AttrDomain::Vertex && name == "point_ref" =>
                    {
                        d.write_run(0, n, |i| refs[i]);
                    }
                    (_, Some(src)) => dst.copy_run(0, src, n, |i| items[i] as usize),
                    _ => {}
                }
            }
        }
        self.finish_detail(out);

        for (from, to, domain, items) in [
            (
                &geo.point_groups,
                &mut out.point_groups,
                GroupDomain::Point,
                pts,
            ),
            (
                &geo.prim_groups,
                &mut out.prim_groups,
                GroupDomain::Prim,
                prims,
            ),
        ] {
            for (name, src) in from {
                let mut g = GeoGroup::new(domain, items.len());
                for (i, _) in items
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| src.contains(**e as usize))
                {
                    g.set(i, true);
                }
                to.insert(name.clone(), g);
            }
        }
    }

    /// Whether [`Self::all`] can stand in for the merge of the pieces.
    fn joins(&self) -> bool {
        let geo = self.geo;
        let plain = GeoDetail::new();
        geo.edge_groups.is_empty()
            && geo.vdb_volumes.is_empty()
            && geo.primitives.iter().all(|p| match p {
                GeoPrimKind::Packed { packed_idx, .. } => {
                    (*packed_idx as usize) < geo.packed_payloads.len()
                }
                GeoPrimKind::Vdb { .. } => false,
                _ => true,
            })
            // Columns of an unusual type are renamed by the merge.
            && [AttrDomain::Point, AttrDomain::Vertex, AttrDomain::Primitive]
                .into_iter()
                .all(|d| {
                    plain.domain_attrs(d).iter().all(|(name, c)| {
                        let own = geo.domain_attrs(d).get(name);
                        own.is_none_or(|o| o.kind() == c.kind())
                    })
                })
    }

    /// All pieces one after the other in one geometry without an edge table, as if every piece
    /// had been extracted and the pieces merged, and the points and primitives of each.
    fn all(&self, s: &Split) -> (GeoDetail, Vec<[usize; 2]>) {
        #[derive(Default)]
        struct Run {
            pts: Vec<u32>,
            verts: Vec<u32>,
            /// Point of every vertex, and loose edges, counted from the first point of the run.
            refs: Vec<u32>,
            loose: Vec<[u32; 2]>,
            sizes: Vec<[usize; 2]>,
        }
        const RUN: usize = 1024;
        let geo = self.geo;
        let count = s.values.len();
        let point_of = |v: usize| self.refs.get(v).copied().unwrap_or(0);
        let runs: Vec<Run> = (0..count.div_ceil(RUN))
            .into_par_iter()
            .map(|k| {
                let mut r = Run::default();
                for piece in k * RUN..((k + 1) * RUN).min(count) {
                    let (first, vert) = (r.pts.len(), r.verts.len());
                    let (prims, loose) = (s.prims.of(piece), s.loose.of(piece));
                    r.pts.extend(s.points.of(piece));
                    for &p in prims {
                        let range = vertex_range(&geo.primitives[p as usize]);
                        r.pts.extend(range.clone().map(point_of));
                        r.verts.extend(range.map(|v| v as u32));
                    }
                    r.pts
                        .extend(loose.iter().flat_map(|&e| geo.loose_edges[e as usize]));
                    r.pts[first..].sort_unstable();
                    let mut end = first;
                    for i in first..r.pts.len() {
                        if end == first || r.pts[end - 1] != r.pts[i] {
                            r.pts[end] = r.pts[i];
                            end += 1;
                        }
                    }
                    r.pts.truncate(end);
                    let own = &r.pts[first..];
                    let local = |p: u32| (first + own.binary_search(&p).unwrap_or(0)) as u32;
                    r.refs
                        .extend(r.verts[vert..].iter().map(|&v| local(point_of(v as usize))));
                    r.loose.extend(
                        loose
                            .iter()
                            .map(|&e| geo.loose_edges[e as usize].map(local)),
                    );
                    r.sizes.push([end - first, prims.len()]);
                }
                r
            })
            .collect();
        let mut all = Run::default();
        for r in runs {
            let base = all.pts.len() as u32;
            all.pts.extend(r.pts);
            all.verts.extend(r.verts);
            all.refs.extend(r.refs.iter().map(|p| p + base));
            all.loose
                .extend(r.loose.iter().map(|e| e.map(|p| p + base)));
            all.sizes.extend(r.sizes);
        }
        let prims = &s.prims.items;
        let mut out = self.blank.clone();
        let mut next = 0;
        out.primitives.reserve_exact(prims.len());
        for &p in prims {
            let mut prim = geo.primitives[p as usize];
            match &mut prim {
                GeoPrimKind::Polygon {
                    vert_start,
                    vert_count,
                }
                | GeoPrimKind::Polyline {
                    vert_start,
                    vert_count,
                } => {
                    *vert_start = next;
                    next += *vert_count;
                }
                GeoPrimKind::Packed { packed_idx, .. } => {
                    let payload = geo.packed_payloads[*packed_idx as usize].clone();
                    *packed_idx = out.packed_payloads.len() as u32;
                    out.packed_payloads.push(payload);
                }
                GeoPrimKind::Vdb { .. } => {}
            }
            out.primitives.push(prim);
        }
        out.loose_edges = all.loose;

        // Text is numbered by first use, piece by piece. Detail values bring all the text there
        // is, right after the first piece.
        let texts = [
            (AttrDomain::Point, &all.pts, 0),
            (AttrDomain::Vertex, &all.verts, 1),
            (AttrDomain::Primitive, prims, 2),
        ]
        .map(|(d, items, k)| {
            let cols: Vec<_> = geo
                .domain_attrs(d)
                .values()
                .filter_map(|c| match c {
                    AttrColumn::InternedStr(c) => Some(c),
                    _ => None,
                })
                .collect();
            (cols, items, k)
        });
        if texts.iter().any(|t| !t.0.is_empty()) {
            let mut at = [0usize; 3];
            for size in &all.sizes {
                let first = at[2];
                let corners: usize = prims[first..first + size[1]]
                    .iter()
                    .map(|&p| vertex_range(&geo.primitives[p as usize]).len())
                    .sum();
                let len = [size[0], corners, size[1]];
                for (cols, items, k) in &texts {
                    for c in cols {
                        for &e in &items[at[*k]..at[*k] + len[*k]] {
                            let id = c.get_or_default(e as usize);
                            out.interner.intern(geo.interner.resolve(id));
                        }
                    }
                }
                (0..3).for_each(|k| at[k] += len[k]);
                if !geo.detail_attrs.is_empty() {
                    geo.interner.remap_into(&mut out.interner);
                    break;
                }
            }
        }
        self.fill(&mut out, &all.pts, &all.verts, prims, &all.refs);
        (out, all.sizes)
    }

    /// Edge table and edge groups; `pts` are the source points of the piece.
    fn finish_edges(&self, out: &mut GeoDetail, pts: &[u32]) {
        let geo = self.geo;
        if geo.edge_table.is_empty() {
            return;
        }
        out.rebuild_edge_table();
        for (name, src) in &geo.edge_groups {
            let mut g = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
            for (i, e) in out.edge_table.iter().enumerate() {
                let (a, b) = (pts[e[0] as usize], pts[e[1] as usize]);
                if geo
                    .edge_index_map
                    .get(&[a.min(b), a.max(b)])
                    .is_some_and(|&k| src.contains(k))
                {
                    g.set(i, true);
                }
            }
            out.edge_groups.insert(name.clone(), g);
        }
    }
}

fn extract(geo: &GeoDetail, prims: &[u32], points: &[u32], loose: &[u32]) -> GeoDetail {
    let from = Extractor::new(geo);
    let (mut out, pts) = from.elements(prims, points, loose);
    from.finish_edges(&mut out, &pts);
    out
}

// ---------------------------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------------------------

fn metadata(index: u32, count: u32, value: &LoopValue) -> GeoDetail {
    let mut g = GeoDetail::new();
    let name = g.interner.intern(&value.text());
    for (key, kind, v) in [
        ("index", AttrType::I32, AttrValue::I32(index as i32)),
        ("count", AttrType::I32, AttrValue::I32(count as i32)),
        ("value", AttrType::F32, AttrValue::F32(value.number(index))),
    ] {
        g.ensure_attr(AttrDomain::Detail, key, kind, AttrInterpRule::CopyParent);
        if let Some(col) = g.detail_attrs.get_mut(key) {
            col.set_value(0, v);
        }
    }
    g.ensure_attr(
        AttrDomain::Detail,
        "name",
        AttrType::InternedStr,
        AttrInterpRule::CopyParent,
    );
    if let Some(AttrColumn::InternedStr(c)) = g.detail_attrs.get_mut("name") {
        c.set(0, name);
    }
    g
}

/// What the body reads, worked out once per cook.
struct Body<'a> {
    p: &'a ForEachParams,
    display: SopNodeId,
    reads_piece: bool,
    reads_last: bool,
    reads_meta: bool,
    passes: bool,
    /// Geometry per body port; varying ports hold an empty stand-in.
    fixed: Vec<Arc<GeoDetail>>,
    /// Holds the results of body nodes that are the same in every iteration.
    warm: SopCache,
    key: MerkleHash,
    ctx: &'a WrangleEvalContext,
}

enum Failure {
    Body(String),
    Time,
}

struct Turn {
    result: Result<Arc<GeoDetail>, Failure>,
    nodes: usize,
    nanos: u64,
}

impl<'a> Body<'a> {
    fn new(
        node: SopNodeId,
        p: &'a ForEachParams,
        inputs: &[Option<Arc<GeoDetail>>],
        ctx: &'a WrangleEvalContext,
        cache: &mut SopCache,
    ) -> Result<Self, SopError> {
        let fail = |msg: String| SopError::Modeling {
            node,
            msg: format!("ForEach: {msg}"),
        };
        let Some(display) = p.body.display_node() else {
            return Err(fail(
                "the body has no display node; call set_display_node on the node that holds the \
                 result"
                    .into(),
            ));
        };
        let nodes = p.body_nodes();
        let empty = Arc::new(GeoDetail::new());
        let mut body = Self {
            p,
            display,
            reads_piece: false,
            reads_last: false,
            reads_meta: false,
            passes: false,
            fixed: vec![empty; p.ports.len()],
            warm: SopCache::new(),
            key: MerkleHash::from_bytes(b"foreach-iteration-1")
                .combine(&MerkleHash::from_bytes(format!("{:?}", p.ports).as_bytes()))
                .combine(&p.body.node_merkle_hash_with_ctx(display, &[], ctx)?),
            ctx,
        };
        let mut varying = BTreeSet::new();
        for &id in &nodes {
            match p.op(id) {
                Some(SopOp::InputPort { port_index }) => match p.ports.get(*port_index) {
                    None => {
                        return Err(fail(format!(
                            "the body reads port {port_index}, but only {} ports are bound; add \
                             an entry to `ports`",
                            p.ports.len()
                        )));
                    }
                    Some(LoopPort::Input(n)) => {
                        let Some(geo) = inputs.get(*n).cloned().flatten() else {
                            return Err(SopError::MissingInput { node, port: *n });
                        };
                        let hash = cache.geo_hash(&geo);
                        body.warm.geo_hash(&geo);
                        let port = MerkleHash([*port_index as u64, 0, 0, 0]);
                        body.key = body.key.combine(&port).combine(&hash);
                        body.fixed[*port_index] = geo;
                    }
                    Some(port) => {
                        match port {
                            LoopPort::Piece => body.reads_piece = true,
                            LoopPort::LastResult => body.reads_last = true,
                            _ => body.reads_meta = true,
                        }
                        varying.insert(id);
                    }
                },
                Some(SopOp::AttrWrangle { code, .. }) if code.contains("loop_") => {
                    body.reads_meta = true;
                    varying.insert(id);
                }
                _ => {}
            }
        }
        // Everything downstream of a varying node varies.
        loop {
            let before = varying.len();
            for &id in &nodes {
                if p.body
                    .upstream_inputs(id)
                    .iter()
                    .any(|up| varying.contains(up))
                {
                    varying.insert(id);
                }
            }
            if varying.len() == before {
                break;
            }
        }
        // Fixed nodes read by varying ones cook once, here.
        let fixed_heads: BTreeSet<SopNodeId> = varying
            .iter()
            .flat_map(|&id| p.body.upstream_inputs(id))
            .filter(|up| !varying.contains(up))
            .filter(|up| !matches!(p.op(*up), Some(SopOp::InputPort { .. })))
            .collect();
        for id in fixed_heads {
            let mut report = CookReport::default();
            p.body
                .cook_node_into_report(id, &mut body.warm, &body.fixed, ctx, &mut report)
                .map_err(|e| fail(format!("in the body: {e}")))?;
        }
        body.passes = body.passes_piece();
        Ok(body)
    }

    fn turn_key(
        &self,
        piece: Option<MerkleHash>,
        last: Option<MerkleHash>,
        index: u32,
        count: u32,
        value: &LoopValue,
    ) -> MerkleHash {
        let mut key = self.key;
        for h in [piece, last].into_iter().flatten() {
            key = key.combine(&h);
        }
        if self.reads_meta {
            let text = format!("{index} {count} {value:?}");
            key = key.combine(&MerkleHash::from_bytes(text.as_bytes()));
        }
        key
    }

    /// Whether the body hands its piece on as it is.
    fn passes_piece(&self) -> bool {
        let node = self.p.body.get_node(self.display);
        node.is_some_and(|n| {
            !n.flags.bypass
                && !n.flags.lock
                && matches!(&n.op, SopOp::InputPort { port_index }
                    if self.p.ports.get(*port_index) == Some(&LoopPort::Piece))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        piece: &Arc<GeoDetail>,
        piece_hash: Option<MerkleHash>,
        last: &Arc<GeoDetail>,
        index: u32,
        count: u32,
        value: &LoopValue,
        clock: &TraceClock,
    ) -> Turn {
        let begun = clock.elapsed_ns();
        if let Some(ms) = self.p.limits.milliseconds
            && begun > ms.saturating_mul(1_000_000)
        {
            return Turn {
                result: Err(Failure::Time),
                nodes: 0,
                nanos: 0,
            };
        }
        if self.passes {
            return Turn {
                result: Ok(Arc::clone(piece)),
                nodes: 1,
                nanos: clock.elapsed_ns().saturating_sub(begun),
            };
        }
        let mut warm = self.warm.clone();
        if let Some(hash) = piece_hash {
            warm.remember_hash(piece, hash);
        }
        let mut ports = self.fixed.clone();
        for (slot, port) in ports.iter_mut().zip(&self.p.ports) {
            match port {
                LoopPort::Piece => *slot = Arc::clone(piece),
                LoopPort::LastResult => *slot = Arc::clone(last),
                LoopPort::Metadata if self.reads_meta => {
                    *slot = Arc::new(metadata(index, count, value));
                }
                _ => {}
            }
        }
        let mut own_ctx = None;
        if self.reads_meta {
            let mut ctx = self.ctx.clone();
            for (name, v) in [
                ("loop_index", index as f32),
                ("loop_count", count as f32),
                ("loop_value", value.number(index)),
            ] {
                ctx.params.insert(name.into(), v);
            }
            own_ctx = Some(ctx);
        }
        let mut report = CookReport::default();
        let result = self
            .p
            .body
            .cook_node_into_report(
                self.display,
                &mut warm,
                &ports,
                own_ctx.as_ref().unwrap_or(self.ctx),
                &mut report,
            )
            .map_err(|e| Failure::Body(e.to_string()));
        Turn {
            result,
            nodes: report.cooked_nodes,
            nanos: clock.elapsed_ns().saturating_sub(begun),
        }
    }
}

fn should_stop(stop: &LoopStop, geo: &GeoDetail) -> Result<bool, String> {
    let measured = match &stop.measure {
        LoopMeasure::Points => geo.point_count as f64,
        LoopMeasure::Prims => geo.prim_count as f64,
        LoopMeasure::Detail(name) => match geo
            .detail_attrs
            .get(name)
            .and_then(|c| c.get_value(0, &geo.interner))
        {
            Some(AttrValue::F32(v)) => f64::from(v),
            Some(AttrValue::I32(v)) => f64::from(v),
            Some(AttrValue::U32(v)) => f64::from(v),
            _ => {
                return Err(format!(
                    "the stop test needs a numeric detail attribute '{name}' on the last result; \
                     write it in the body and on input 0"
                ));
            }
        },
    };
    Ok(if stop.above {
        measured > stop.value
    } else {
        measured < stop.value
    })
}

/// Runs the loop. Iteration results go to and come from `cache`.
pub(crate) fn cook_foreach(
    node: SopNodeId,
    p: &ForEachParams,
    inputs: &[Option<Arc<GeoDetail>>],
    ctx: &WrangleEvalContext,
    cache: &mut SopCache,
) -> Result<(GeoDetail, LoopReport), SopError> {
    let fail = |msg: String| SopError::Modeling {
        node,
        msg: format!("ForEach: {msg}"),
    };
    let Some(source) = inputs.first().cloned().flatten() else {
        return Err(SopError::MissingInput { node, port: 0 });
    };
    let mut phases = crate::phase_clock::Phases::start("loop");
    let clock = TraceClock::now();
    let body = Body::new(node, p, inputs, ctx, cache)?;
    let mut split_up = None;
    let count = match p.over {
        LoopOver::Count { count, .. } => count as usize,
        _ => {
            let s = split(&source, &p.over).map_err(fail)?;
            let n = s.values.len();
            split_up = Some(s);
            n
        }
    };
    if count > p.limits.iterations as usize {
        return Err(fail(format!(
            "{count} iterations exceed the limit of {}; raise limits.iterations or use fewer \
             pieces",
            p.limits.iterations
        )));
    }
    let order: Vec<u32> = match p.only {
        Some(i) if (i as usize) < count => vec![i],
        Some(i) => {
            return Err(fail(format!(
                "`only` is {i}, but the loop has {count} iterations (0 to {})",
                count.saturating_sub(1)
            )));
        }
        None => (0..count as u32).collect(),
    };
    phases.lap("split");
    let count = count as u32;
    let value_of = |i: u32| match (&split_up, &p.over) {
        (Some(s), _) => s.values[i as usize].clone(),
        (None, LoopOver::Count { start, step, .. }) => LoopValue::Number(start + step * i as f32),
        _ => LoopValue::Id(i64::from(i)),
    };
    let nothing = Arc::new(GeoDetail::new());
    let held = Arc::clone(&source);
    let from = split_up.as_ref().map(|s| (s, Extractor::new(&held)));
    let schema = from
        .as_ref()
        .filter(|_| body.reads_piece)
        .map(|(_, e)| e.schema_hash());
    // With edge groups a piece is not described before its edges are done.
    let edges_first = !source.edge_groups.is_empty();
    // A piece nobody looks at is not built.
    let wants_piece = body.reads_piece || p.on_error == LoopOnError::KeepSource;

    let mut last = match p.start {
        LoopStart::Input => Arc::clone(&source),
        LoopStart::Empty => Arc::new(GeoDetail::new()),
    };
    let sequential = body.reads_last || p.stop.is_some();
    let mut report = LoopReport::default();
    let mut results: Vec<Arc<GeoDetail>> = Vec::new();
    struct Job {
        index: u32,
        value: LoopValue,
        piece: Arc<GeoDetail>,
        piece_hash: Option<MerkleHash>,
        /// Source points of a piece whose edge table is still to be built.
        open_edges: Option<Vec<u32>>,
        key: MerkleHash,
    }
    let mut elements = 0u64;
    let too_many = |elements: u64, i: u32| {
        fail(format!(
            "{elements} elements after iteration {i} (value {}) exceed the limit of {}; raise \
             limits.elements or make the body produce less",
            value_of(i).text(),
            p.limits.elements
        ))
    };
    // A body that hands its piece on only reorders the input, which one pass over all pieces
    // does. Such pieces are not worth a place in the cache.
    if let Some((s, e)) = &from
        && body.passes
        && !sequential
        && count > 0
        && p.gather == LoopGather::Merge
        && p.only.is_none()
        && p.limits.milliseconds.is_none()
        && e.joins()
    {
        let (all, sizes) = e.all(s);
        phases.lap("gather");
        for (i, [points, prims]) in (0u32..).zip(sizes) {
            elements += (points + prims) as u64;
            if elements > p.limits.elements {
                return Err(too_many(elements, i));
            }
            report.iterations.push(LoopIteration {
                index: i,
                value: s.values[i as usize].text(),
                points,
                prims,
                cached: false,
                nanos: 0,
                error: None,
            });
        }
        report.cooked = count as usize;
        report.body_nodes = count as usize;
        let parts: Vec<&GeoDetail> = std::iter::once(&all).chain(&s.rest).collect();
        let merged = merge_geo(&parts).0;
        phases.lap("merge");
        return Ok((merged, report));
    }
    let mut ran = false;
    for chunk in order.chunks(if sequential { 1 } else { CHUNK }) {
        if let Some(stop) = &p.stop
            && should_stop(stop, &last).map_err(fail)?
        {
            report.stopped_at = Some(chunk[0]);
            break;
        }
        let whole_hash = (split_up.is_none() && body.reads_piece).then(|| cache.geo_hash(&source));
        let last_hash = body.reads_last.then(|| cache.geo_hash(&last));
        let jobs: Vec<Job> = chunk
            .par_iter()
            .with_min_len(4)
            .map(|&index| {
                let value = value_of(index);
                let (mut piece, mut piece_hash, mut open_edges) =
                    (Arc::clone(&nothing), whole_hash, None);
                match &from {
                    None => piece = Arc::clone(&source),
                    Some((s, e)) if wants_piece => {
                        let k = index as usize;
                        let (mut geo, pts) =
                            e.elements(s.prims.of(k), s.points.of(k), s.loose.of(k));
                        if edges_first {
                            e.finish_edges(&mut geo, &pts);
                        } else {
                            open_edges = Some(pts);
                        }
                        piece_hash =
                            schema.map(|schema| crate::geo_fingerprint::piece_hash(&geo, schema));
                        piece = Arc::new(geo);
                    }
                    Some(_) => {}
                }
                let key = body.turn_key(piece_hash, last_hash, index, count, &value);
                Job {
                    index,
                    value,
                    piece,
                    piece_hash,
                    open_edges,
                    key,
                }
            })
            .collect();
        let known: Vec<Option<Arc<GeoDetail>>> = jobs.iter().map(|j| cache.get(&j.key)).collect();
        let turns: Vec<(Job, Option<Turn>)> = jobs
            .into_par_iter()
            .zip(&known)
            .with_min_len(if body.passes { 64 } else { 1 })
            .with_max_len(if body.passes { CHUNK } else { 16 })
            .map(|(mut job, known)| {
                if known.is_some() {
                    return (job, None);
                }
                if let (Some(pts), Some((_, e))) = (job.open_edges.take(), &from) {
                    e.finish_edges(Arc::make_mut(&mut job.piece), &pts);
                }
                let turn = body.run(
                    &job.piece,
                    job.piece_hash,
                    &last,
                    job.index,
                    count,
                    &job.value,
                    &clock,
                );
                (job, Some(turn))
            })
            .collect();
        for ((job, turn), known) in turns.into_iter().zip(known) {
            let Job {
                index: i,
                value,
                piece,
                key,
                ..
            } = job;
            let cached = known.is_some();
            let mut error = None;
            let mut nanos = 0;
            let geo = match (known, turn) {
                (Some(geo), _) => geo,
                (None, Some(turn)) => {
                    report.body_nodes += turn.nodes;
                    nanos = turn.nanos;
                    match turn.result {
                        Ok(geo) => {
                            cache.insert(key, Arc::clone(&geo));
                            geo
                        }
                        Err(Failure::Time) => {
                            return Err(fail(format!(
                                "the time limit of {} ms ran out before iteration {i} of {count} \
                                 (value {}); raise limits.milliseconds",
                                p.limits.milliseconds.unwrap_or(0),
                                value.text()
                            )));
                        }
                        Err(Failure::Body(e)) if p.on_error == LoopOnError::KeepSource => {
                            error = Some(e);
                            if body.reads_last {
                                Arc::clone(&last)
                            } else {
                                piece
                            }
                        }
                        Err(Failure::Body(e)) => {
                            return Err(fail(format!(
                                "iteration {i} (value {}) failed: {e}. Set on_error to \
                                 KeepSource to pass such pieces through",
                                value.text()
                            )));
                        }
                    }
                }
                (None, None) => unreachable!("an uncached iteration always runs"),
            };
            elements += (geo.point_count + geo.prim_count) as u64;
            if elements > p.limits.elements {
                return Err(too_many(elements, i));
            }
            match (&error, cached) {
                (Some(_), _) => report.failed += 1,
                (None, true) => report.cached += 1,
                (None, false) => report.cooked += 1,
            }
            report.iterations.push(LoopIteration {
                index: i,
                value: value.text(),
                points: geo.point_count,
                prims: geo.prim_count,
                cached,
                nanos,
                error,
            });
            ran = true;
            if p.gather == LoopGather::Merge {
                results.push(Arc::clone(&geo));
            }
            last = geo;
        }
    }
    if !ran {
        // Zero iterations change nothing.
        return Ok((Arc::unwrap_or_clone(source), report));
    }
    if p.gather == LoopGather::Last {
        return Ok((Arc::unwrap_or_clone(last), report));
    }
    phases.lap("bodies");
    drop(from);
    let rest = split_up
        .and_then(|s| s.rest)
        .filter(|_| p.only.is_none())
        .map(Arc::new);
    let parts: Vec<&GeoDetail> = results.iter().chain(&rest).map(Arc::as_ref).collect();
    let (merged, _) = merge_geo(&parts);
    phases.lap("merge");
    for domain in [
        AttrDomain::Point,
        AttrDomain::Vertex,
        AttrDomain::Primitive,
        AttrDomain::Detail,
    ] {
        for name in merged.domain_attrs(domain).keys() {
            // Canonical columns are on every part, so this rarely looks far.
            if !parts
                .iter()
                .any(|g| g.domain_attrs(domain).contains_key(name))
            {
                report.warnings.push(format!(
                    "{} attribute '{name}' was split off because iterations disagree on its type",
                    domain_name(domain)
                ));
            }
        }
    }
    Ok((merged, report))
}
