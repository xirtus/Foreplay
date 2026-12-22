// SPDX-License-Identifier: MPL-2.0
//! Cook tracing, node info and attribute-writer provenance (`foreplay-polyamour::sop_trace`).
//!
//! * [`CookTrace`] — opt-in per-node events emitted while a [`SopDag`] cooks: node, cache key,
//!   outcome (cooked / cache hit / locked / bypassed / fused), inclusive and self wall time,
//!   approximate bytes and element counts in and out. Tracing is off unless the caller asks for
//!   it via [`SopDag::cook_node_with_trace`]; an untraced cook only pays one `Option` check per
//!   node.
//! * [`AttrWriterIndex`] — which node last wrote each attribute reaching a node, derived from
//!   [`crate::sop_manifest::SopOpManifest`] reads/writes and topology effects (no cook needed).
//! * [`NodeInfo`] — a one-call diagnostic report for a node: its contract, wiring, cache state,
//!   element counts, attributes with type and writer, groups, attribute changes relative to its
//!   first input, and the trace event of the cook that produced it.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrType, GeoDetail};
use crate::sop_dag::{CookReport, MerkleHash, SopCache, SopDag, SopError, SopNodeId};
use crate::sop_manifest::{AttrName, SopOpManifest};
use crate::wrangle_vm::WrangleEvalContext;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Timing (no clock on bare wasm32)
// ---------------------------------------------------------------------------

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TraceClock(std::time::Instant);
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl TraceClock {
    pub(crate) fn now() -> Self {
        Self(std::time::Instant::now())
    }
    pub(crate) fn elapsed_ns(&self) -> u64 {
        self.0.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
}
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TraceClock;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
impl TraceClock {
    pub(crate) fn now() -> Self {
        Self
    }
    pub(crate) fn elapsed_ns(&self) -> u64 {
        0
    }
}

// ---------------------------------------------------------------------------
// Trace events
// ---------------------------------------------------------------------------

/// How a node produced its output during one cook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CookOutcome {
    /// The operator ran.
    Cooked,
    /// Output came from the Merkle cache; upstream nodes were not visited.
    CacheHit,
    /// Output is the node's locked snapshot.
    Locked,
    /// Bypass flag set: output is input 0.
    Bypassed,
    /// The node was the tail of a fused element-wise chain of `chain_len` nodes.
    Fused { chain_len: usize },
}

/// Element counts of a geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementCounts {
    pub points: usize,
    pub vertices: usize,
    pub prims: usize,
}

impl ElementCounts {
    pub fn of(geo: &GeoDetail) -> Self {
        Self {
            points: geo.point_count,
            vertices: geo.vertex_count,
            prims: geo.prim_count,
        }
    }
    fn add(&mut self, o: &Self) {
        self.points += o.points;
        self.vertices += o.vertices;
        self.prims += o.prims;
    }
}

/// One node's record in a [`CookTrace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookTraceEvent {
    pub node: SopNodeId,
    pub name: String,
    pub kind: String,
    /// The node's Merkle cache key for this cook.
    pub cache_key: MerkleHash,
    pub outcome: CookOutcome,
    /// Depth below the cooked target (target = 0).
    pub depth: u32,
    /// Wall time including upstream evaluation, nanoseconds.
    pub wall_ns_inclusive: u64,
    /// Wall time spent in this node only, nanoseconds.
    pub wall_ns_self: u64,
    /// Approximate bytes of the inputs visited in this cook (0 on a cache hit: not visited).
    pub bytes_in: usize,
    /// Approximate bytes of the output geometry.
    pub bytes_out: usize,
    pub counts_in: ElementCounts,
    pub counts_out: ElementCounts,
}

/// Per-node events of one cook, in completion order (inputs before consumers).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookTrace {
    pub events: Vec<CookTraceEvent>,
    #[serde(skip)]
    frames: Vec<TraceFrame>,
    #[serde(skip)]
    pending_outcome: Option<CookOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TraceFrame {
    first_event: usize,
}

impl CookTrace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cache_hits(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e.outcome, CookOutcome::CacheHit | CookOutcome::Locked))
            .count()
    }

    pub fn cooked(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e.outcome, CookOutcome::Cooked | CookOutcome::Fused { .. }))
            .count()
    }

    /// Latest event for `node` (a node appears once per cook unless it is shared and cached).
    pub fn event_for(&self, node: SopNodeId) -> Option<&CookTraceEvent> {
        self.events.iter().rev().find(|e| e.node == node)
    }

    /// Sum of self times: equals the target's inclusive time up to clock granularity.
    pub fn total_self_ns(&self) -> u64 {
        self.events.iter().map(|e| e.wall_ns_self).sum()
    }

    pub(crate) fn mark(&mut self, outcome: CookOutcome) {
        self.pending_outcome = Some(outcome);
    }

    pub(crate) fn begin(&mut self) {
        self.frames.push(TraceFrame {
            first_event: self.events.len(),
        });
        self.pending_outcome = None;
    }

    /// Closes the innermost frame (called after the node's evaluation returned `Ok`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn end(
        &mut self,
        node: SopNodeId,
        name: &str,
        kind: &str,
        cache_key: MerkleHash,
        inclusive_ns: u64,
        output: &GeoDetail,
    ) {
        let Some(frame) = self.frames.pop() else {
            return;
        };
        let depth = self.frames.len() as u32;
        let mut child_ns = 0u64;
        let mut bytes_in = 0usize;
        let mut counts_in = ElementCounts::default();
        for e in &self.events[frame.first_event..] {
            if e.depth == depth + 1 {
                child_ns += e.wall_ns_inclusive;
                bytes_in += e.bytes_out;
                counts_in.add(&e.counts_out);
            }
        }
        let outcome = self.pending_outcome.take().unwrap_or(CookOutcome::Cooked);
        self.events.push(CookTraceEvent {
            node,
            name: name.to_string(),
            kind: kind.to_string(),
            cache_key,
            outcome,
            depth,
            wall_ns_inclusive: inclusive_ns,
            wall_ns_self: inclusive_ns.saturating_sub(child_ns),
            bytes_in,
            bytes_out: approx_geo_bytes(output),
            counts_in,
            counts_out: ElementCounts::of(output),
        });
    }

    /// Drops an open frame after an error so later events keep correct depths.
    pub(crate) fn abort(&mut self) {
        self.frames.pop();
        self.pending_outcome = None;
    }
}

fn attr_type_bytes(kind: AttrType) -> usize {
    match kind {
        AttrType::F32 | AttrType::I32 | AttrType::U32 | AttrType::InternedStr => 4,
        AttrType::Vec2 => 8,
        AttrType::Vec3 => 12,
        AttrType::Vec4 | AttrType::Quat => 16,
        AttrType::Mat4 => 64,
    }
}

fn column_bytes(col: &AttrColumn) -> usize {
    col.len() * attr_type_bytes(col.kind())
}

/// Approximate resident size of a geometry: attribute columns (dense estimate), primitive
/// records, edges, groups and VDB bricks. Cheap (O(columns)), intended for trace display.
pub fn approx_geo_bytes(geo: &GeoDetail) -> usize {
    let attrs: usize = [
        &geo.point_attrs,
        &geo.vertex_attrs,
        &geo.prim_attrs,
        &geo.detail_attrs,
    ]
    .iter()
    .flat_map(|m| m.values())
    .map(column_bytes)
    .sum();
    let groups: usize = geo
        .point_groups
        .values()
        .chain(geo.prim_groups.values())
        .chain(geo.edge_groups.values())
        .map(|g| g.words.len() * 8)
        .sum();
    let vdb: usize = geo
        .vdb_volumes
        .iter()
        .map(|v| v.brick_count * 512 * 4)
        .sum();
    attrs
        + groups
        + vdb
        + geo.primitives.len() * std::mem::size_of::<crate::geo_detail::GeoPrimKind>()
        + geo.edge_table.len() * 8
        + geo.loose_edges.len() * 8
}

// ---------------------------------------------------------------------------
// Attribute writer index
// ---------------------------------------------------------------------------

/// Which node last wrote each attribute reaching a node (from manifests, no cook needed).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrWriterIndex {
    /// Explicitly named writes.
    pub named: BTreeMap<(AttrDomain, String), SopNodeId>,
    /// The latest node that may have written *any* attribute of a domain (wrangle, input).
    pub wildcard: BTreeMap<AttrDomain, SopNodeId>,
}

impl AttrWriterIndex {
    /// The node that last wrote `name` on `domain`, if known.
    pub fn writer_of(&self, domain: AttrDomain, name: &str) -> Option<SopNodeId> {
        self.named
            .get(&(domain, name.to_string()))
            .or_else(|| self.wildcard.get(&domain))
            .copied()
    }

    fn inherit(&mut self, other: &AttrWriterIndex) {
        // Earlier ports win on conflicts: input 0 is the primary stream (as in Merge order).
        for (k, v) in &other.named {
            self.named.entry(k.clone()).or_insert(*v);
        }
        for (k, v) in &other.wildcard {
            self.wildcard.entry(*k).or_insert(*v);
        }
    }

    fn apply(&mut self, node: SopNodeId, manifest: &SopOpManifest) {
        for w in &manifest.writes {
            match &w.name {
                AttrName::Named(n) => {
                    self.named.insert((w.domain, n.clone()), node);
                }
                AttrName::Any => {
                    // A wildcard write shadows every earlier writer on that domain.
                    self.named.retain(|(d, _), _| *d != w.domain);
                    self.wildcard.insert(w.domain, node);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Node info
// ---------------------------------------------------------------------------

/// One attribute as reported by [`NodeInfo`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeAttrInfo {
    pub domain: AttrDomain,
    pub name: String,
    pub kind: AttrType,
    /// All pages constant (cheap to store and to visualise as one value).
    pub constant: bool,
    pub writer: Option<SopNodeId>,
}

/// Attribute differences between a node's first input and its output.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrDiff {
    pub added: Vec<(AttrDomain, String)>,
    pub removed: Vec<(AttrDomain, String)>,
    /// Present on both sides but with different values or type.
    pub changed: Vec<(AttrDomain, String)>,
}

/// Diagnostic report for one node (see module docs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeInfo {
    pub node: SopNodeId,
    pub name: String,
    pub manifest: SopOpManifest,
    pub bypass: bool,
    pub locked: bool,
    pub display: bool,
    /// Upstream nodes in port order.
    pub inputs: Vec<SopNodeId>,
    pub cache_key: MerkleHash,
    /// Whether the cache already held this node's output before the info cook.
    pub was_cached: bool,
    pub counts: ElementCounts,
    pub approx_bytes: usize,
    pub attributes: Vec<NodeAttrInfo>,
    /// Fraction of listed attributes with a known writer (1.0 when there are none).
    pub writer_coverage: f32,
    pub point_groups: Vec<String>,
    pub prim_groups: Vec<String>,
    pub edge_groups: Vec<String>,
    pub vdb_volumes: Vec<String>,
    pub attr_diff_vs_input0: Option<AttrDiff>,
    /// The trace event of the cook used to build this report.
    pub trace: Option<CookTraceEvent>,
}

impl NodeInfo {
    /// Plain-text rendering for logs, MCP answers and the editor tooltip.
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "{} ({}) #{} key={:016x}",
            self.name, self.manifest.kind, self.node.index, self.cache_key.0[0]
        );
        let _ = writeln!(
            s,
            "points {}  vertices {}  prims {}  ~{} B  topology {:?}  halo {:?}  cost {:?}",
            self.counts.points,
            self.counts.vertices,
            self.counts.prims,
            self.approx_bytes,
            self.manifest.topology,
            self.manifest.halo,
            self.manifest.cost
        );
        if let Some(t) = &self.trace {
            let _ = writeln!(
                s,
                "cook {:?}  self {:.3} ms  total {:.3} ms",
                t.outcome,
                t.wall_ns_self as f64 / 1e6,
                t.wall_ns_inclusive as f64 / 1e6
            );
        }
        for a in &self.attributes {
            let _ = writeln!(
                s,
                "  {:?} {} : {:?}{}  <- {}",
                a.domain,
                a.name,
                a.kind,
                if a.constant { " (const)" } else { "" },
                a.writer
                    .map(|w| format!("#{}", w.index))
                    .unwrap_or_else(|| "?".into())
            );
        }
        s
    }
}

fn list_attrs(geo: &GeoDetail) -> Vec<(AttrDomain, &String, &AttrColumn)> {
    let mut v = Vec::new();
    for (d, m) in [
        (AttrDomain::Point, &geo.point_attrs),
        (AttrDomain::Vertex, &geo.vertex_attrs),
        (AttrDomain::Primitive, &geo.prim_attrs),
        (AttrDomain::Detail, &geo.detail_attrs),
    ] {
        for (name, col) in m {
            v.push((d, name, col));
        }
    }
    v
}

fn attr_diff(before: &GeoDetail, after: &GeoDetail) -> AttrDiff {
    let b: BTreeMap<_, _> = list_attrs(before)
        .into_iter()
        .map(|(d, n, c)| ((d, n.clone()), c))
        .collect();
    let a: BTreeMap<_, _> = list_attrs(after)
        .into_iter()
        .map(|(d, n, c)| ((d, n.clone()), c))
        .collect();
    let mut diff = AttrDiff::default();
    for (k, col) in &a {
        match b.get(k) {
            None => diff.added.push(k.clone()),
            Some(old) if old != col => diff.changed.push(k.clone()),
            _ => {}
        }
    }
    for k in b.keys() {
        if !a.contains_key(k) {
            diff.removed.push(k.clone());
        }
    }
    diff
}

impl SopDag {
    /// Cooks `target` with tracing enabled; returns geometry, report and the per-node trace.
    pub fn cook_node_with_trace(
        &self,
        target: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<(Arc<GeoDetail>, CookReport, CookTrace), SopError> {
        let mut report = CookReport {
            trace: Some(CookTrace::new()),
            ..Default::default()
        };
        let geo = self.cook_node_into_report(target, cache, external_inputs, ctx, &mut report)?;
        let trace = report.trace.take().unwrap_or_default();
        Ok((geo, report, trace))
    }

    /// Attribute writer index for the geometry reaching `target` (manifest based).
    pub fn attr_writer_index(&self, target: SopNodeId) -> Result<AttrWriterIndex, SopError> {
        let mut memo = BTreeMap::new();
        self.writer_index_rec(target, &mut memo, &mut BTreeSet::new())
    }

    fn writer_index_rec(
        &self,
        id: SopNodeId,
        memo: &mut BTreeMap<SopNodeId, AttrWriterIndex>,
        visiting: &mut BTreeSet<SopNodeId>,
    ) -> Result<AttrWriterIndex, SopError> {
        if let Some(i) = memo.get(&id) {
            return Ok(i.clone());
        }
        let node = self.get_node(id).ok_or(SopError::NodeNotFound(id))?;
        if !visiting.insert(id) {
            return Ok(AttrWriterIndex::default());
        }
        let mut idx = AttrWriterIndex::default();
        let manifest = node.op.manifest();
        if node.flags.lock && node.locked_geo.is_some() {
            // A locked snapshot is authored by this node, whatever its upstream did.
            for d in [
                AttrDomain::Point,
                AttrDomain::Vertex,
                AttrDomain::Primitive,
                AttrDomain::Detail,
            ] {
                idx.wildcard.insert(d, id);
            }
        } else {
            // Generators with inputs (scatter, copy) still carry some input values through,
            // so every node inherits; attributes absent from the output are never looked up.
            for up in self.upstream_inputs(id) {
                let ui = self.writer_index_rec(up, memo, visiting)?;
                idx.inherit(&ui);
                if node.flags.bypass {
                    break;
                }
            }
            if !node.flags.bypass {
                idx.apply(id, &manifest);
            }
        }
        visiting.remove(&id);
        memo.insert(id, idx.clone());
        Ok(idx)
    }

    /// Builds a [`NodeInfo`] report by cooking `node` with tracing (cheap when cached).
    pub fn node_info(
        &self,
        node: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<NodeInfo, SopError> {
        let n = self.get_node(node).ok_or(SopError::NodeNotFound(node))?;
        let cache_key = self.node_cache_key(node, cache, external_inputs, ctx)?;
        let was_cached = cache.get(&cache_key).is_some();
        let (geo, _report, trace) = self.cook_node_with_trace(node, cache, external_inputs, ctx)?;
        let writers = self.attr_writer_index(node)?;
        let inputs = self.upstream_inputs(node);

        let attributes: Vec<NodeAttrInfo> = list_attrs(&geo)
            .into_iter()
            .map(|(d, name, col)| NodeAttrInfo {
                domain: d,
                name: name.clone(),
                kind: col.kind(),
                constant: col.is_all_constant(),
                writer: writers.writer_of(d, name),
            })
            .collect();
        let writer_coverage = if attributes.is_empty() {
            1.0
        } else {
            attributes.iter().filter(|a| a.writer.is_some()).count() as f32
                / attributes.len() as f32
        };
        let attr_diff_vs_input0 = match inputs.first() {
            Some(&up) => {
                let (g0, _, _) = self.cook_node_with_trace(up, cache, external_inputs, ctx)?;
                Some(attr_diff(&g0, &geo))
            }
            None => None,
        };
        Ok(NodeInfo {
            node,
            name: n.name.clone(),
            manifest: n.op.manifest(),
            bypass: n.flags.bypass,
            locked: n.flags.lock,
            display: n.flags.display,
            inputs,
            cache_key,
            was_cached,
            counts: ElementCounts::of(&geo),
            approx_bytes: approx_geo_bytes(&geo),
            attributes,
            writer_coverage,
            point_groups: geo.point_groups.keys().cloned().collect(),
            prim_groups: geo.prim_groups.keys().cloned().collect(),
            edge_groups: geo.edge_groups.keys().cloned().collect(),
            vdb_volumes: geo.vdb_volumes.iter().map(|v| v.name.clone()).collect(),
            attr_diff_vs_input0,
            trace: trace.event_for(node).cloned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop_dag::{SopOp, SopPrimitiveKind};
    use crate::sop_topology_ops::ConnectivityBy;

    fn chain() -> (SopDag, [SopNodeId; 4]) {
        let mut dag = SopDag::new();
        let grid = dag.add_node(
            "grid",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Grid,
                size: [2.0, 1.0, 2.0],
                segments: 8,
                rings: 8,
            },
        );
        let lift = dag.add_node(
            "lift",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + 0.5; @height = @P.y;".into(),
            },
        );
        let uv = dag.add_node(
            "uv",
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.01,
                mode: Default::default(),
            },
        );
        let conn = dag.add_node(
            "conn",
            SopOp::Connectivity {
                class_attr: "class".into(),
                by: ConnectivityBy::Prims,
                use_uv_islands: false,
            },
        );
        dag.connect(grid, 0, lift, 0).unwrap();
        dag.connect(lift, 0, uv, 0).unwrap();
        dag.connect(uv, 0, conn, 0).unwrap();
        dag.set_display_node(conn).unwrap();
        (dag, [grid, lift, uv, conn])
    }

    #[test]
    fn trace_reports_cooks_then_cache_hit_on_repeat() {
        let (dag, [grid, lift, uv, conn]) = chain();
        let ctx = WrangleEvalContext::default();
        let mut cache = SopCache::new();

        let (geo, report, trace) = dag
            .cook_node_with_trace(conn, &mut cache, &[], &ctx)
            .unwrap();
        assert!(report.trace.is_none(), "trace is moved out of the report");
        let order: Vec<_> = trace.events.iter().map(|e| e.node).collect();
        assert_eq!(order, vec![grid, lift, uv, conn], "inputs complete first");
        assert_eq!(trace.cooked(), 4);
        assert_eq!(trace.cache_hits(), 0);
        let tail = trace.event_for(conn).unwrap();
        assert_eq!(tail.depth, 0);
        assert_eq!(tail.kind, "Connectivity");
        assert_eq!(tail.counts_out, ElementCounts::of(&geo));
        assert_eq!(tail.counts_in, trace.event_for(uv).unwrap().counts_out);
        assert_eq!(tail.bytes_in, trace.event_for(uv).unwrap().bytes_out);
        assert!(tail.bytes_out > tail.bytes_in, "class column adds bytes");
        assert_eq!(tail.cache_key, dag.node_merkle_hash(conn, &[]).unwrap());
        // Self times reconcile with the host-measured inclusive time of the target.
        assert_eq!(trace.total_self_ns(), tail.wall_ns_inclusive);

        // Repeated cook: one event, a cache hit with the same key; geometry identical.
        let (geo2, report2, trace2) = dag
            .cook_node_with_trace(conn, &mut cache, &[], &ctx)
            .unwrap();
        assert_eq!(geo2, geo);
        assert_eq!(report2.cache_hits, 1);
        assert_eq!(trace2.events.len(), 1);
        assert_eq!(trace2.events[0].outcome, CookOutcome::CacheHit);
        assert_eq!(trace2.events[0].cache_key, tail.cache_key);

        // Untraced cook still works and carries no trace.
        let (_, plain) = dag
            .cook_node_with_report(conn, &mut cache, &[], &ctx)
            .unwrap();
        assert!(plain.trace.is_none());

        // Trace is deterministic apart from wall times.
        let strip = |t: &CookTrace| {
            t.events
                .iter()
                .map(|e| (e.node, e.cache_key, e.outcome, e.bytes_out, e.counts_out))
                .collect::<Vec<_>>()
        };
        let (_, _, t3) = dag
            .cook_node_with_trace(conn, &mut SopCache::new(), &[], &ctx)
            .unwrap();
        assert_eq!(strip(&t3), strip(&trace));
    }

    #[test]
    fn trace_marks_fused_and_bypassed_nodes() {
        let mut dag = SopDag::new();
        let grid = dag.add_node(
            "grid",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Grid,
                size: [1.0; 3],
                segments: 3,
                rings: 3,
            },
        );
        let a = dag.add_node(
            "a",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.x = @P.x + 1.0;".into(),
            },
        );
        let b = dag.add_node(
            "b",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.z = @P.z * 2.0;".into(),
            },
        );
        let skip = dag.add_node(
            "skip",
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.0,
                mode: Default::default(),
            },
        );
        dag.connect(grid, 0, a, 0).unwrap();
        dag.connect(a, 0, b, 0).unwrap();
        dag.connect(b, 0, skip, 0).unwrap();
        dag.set_bypass(skip, true).unwrap();
        let ctx = WrangleEvalContext::default();
        let (_, report, trace) = dag
            .cook_node_with_trace(skip, &mut SopCache::new(), &[], &ctx)
            .unwrap();
        assert_eq!(report.fused_chains, 1);
        assert_eq!(
            trace.event_for(b).unwrap().outcome,
            CookOutcome::Fused { chain_len: 2 }
        );
        assert!(
            trace.event_for(a).is_none(),
            "fused interior nodes do not cook alone"
        );
        assert_eq!(
            trace.event_for(skip).unwrap().outcome,
            CookOutcome::Bypassed
        );
        assert_eq!(trace.event_for(grid).unwrap().outcome, CookOutcome::Cooked);
    }

    #[test]
    fn node_info_reports_writers_diff_and_cache_state() {
        let (dag, [grid, lift, uv, conn]) = chain();
        let ctx = WrangleEvalContext::default();
        let mut cache = SopCache::new();

        let idx = dag.attr_writer_index(conn).unwrap();
        assert_eq!(idx.writer_of(AttrDomain::Primitive, "class"), Some(conn));
        assert_eq!(idx.writer_of(AttrDomain::Point, "P"), Some(lift));
        assert_eq!(idx.writer_of(AttrDomain::Point, "height"), Some(lift));
        assert_eq!(idx.writer_of(AttrDomain::Vertex, "uv0"), Some(uv));
        assert_eq!(
            idx.writer_of(AttrDomain::Primitive, "material_id"),
            Some(grid)
        );

        let info = dag.node_info(conn, &mut cache, &[], &ctx).unwrap();
        assert!(!info.was_cached);
        assert_eq!(info.manifest.kind, "Connectivity");
        assert_eq!(info.inputs, vec![uv]);
        let missing: Vec<_> = info
            .attributes
            .iter()
            .filter(|a| a.writer.is_none())
            .map(|a| (a.domain, a.name.clone()))
            .collect();
        assert!(
            info.writer_coverage >= 0.95,
            "coverage {} missing {missing:?}",
            info.writer_coverage
        );
        let diff = info.attr_diff_vs_input0.as_ref().unwrap();
        assert!(
            diff.added
                .contains(&(AttrDomain::Primitive, "class".to_string()))
        );
        assert!(
            diff.added
                .contains(&(AttrDomain::Detail, "class_count".to_string()))
        );
        assert!(diff.removed.is_empty());
        assert_eq!(info.trace.as_ref().unwrap().outcome, CookOutcome::Cooked);
        assert!(info.to_text().contains("class : I32"));

        let again = dag.node_info(conn, &mut cache, &[], &ctx).unwrap();
        assert!(again.was_cached);
        assert_eq!(again.trace.as_ref().unwrap().outcome, CookOutcome::CacheHit);
        assert_eq!(again.attributes, info.attributes);

        // Wrangle node: P changed and `height` added relative to its input.
        let li = dag.node_info(lift, &mut cache, &[], &ctx).unwrap();
        let d = li.attr_diff_vs_input0.unwrap();
        assert!(d.changed.contains(&(AttrDomain::Point, "P".to_string())));
        assert!(d.added.contains(&(AttrDomain::Point, "height".to_string())));
    }
}
