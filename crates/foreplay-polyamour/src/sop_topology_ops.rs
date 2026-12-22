// SPDX-License-Identifier: MPL-2.0
//! Connectivity classes and shortest paths over mesh adjacency
//! (`foreplay-polyamour::sop_topology_ops`).
//!
//! Backs [`crate::sop_dag::SopOp::Connectivity`] and [`crate::sop_dag::SopOp::FindShortestPath`].
//! Both are original implementations (union-find and Dijkstra) written for deterministic,
//! worker-order-independent output:
//!
//! * connectivity class ids are numbered in order of each piece's lowest element index, so the
//!   same input always yields the same ids, whatever order adjacency is visited in;
//! * shortest path ties are broken by (cost, then smaller predecessor index), so equal-cost
//!   routes on a grid always resolve to the same path.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind, GroupDomain,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use thiserror::Error;

/// Element type classified by [`connectivity_classes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConnectivityBy {
    /// Points connected through polygon edges, polyline segments and loose edges.
    Points,
    /// Primitives connected through shared points (or shared point + matching UV).
    Prims,
}

/// Edge weight used by [`find_shortest_path`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PathCost {
    /// Euclidean edge length.
    EdgeLength,
    /// `length_weight * length + mean(attr[a], attr[b])` from an `F32` point attribute.
    /// A negative or non-finite attribute value at either end blocks the edge (an obstacle).
    PointAttr { name: String, length_weight: f32 },
}

// ---------------------------------------------------------------------------
// Union-find
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }
    /// Union keeps the smaller index as root so the structure is order independent.
    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi as usize] = lo;
        }
    }
    /// Dense class ids ordered by each class's lowest member index.
    fn dense_classes(&mut self) -> (Vec<i32>, usize) {
        let n = self.parent.len();
        let mut root_class: BTreeMap<u32, i32> = BTreeMap::new();
        let mut out = Vec::with_capacity(n);
        for i in 0..n as u32 {
            let r = self.find(i);
            let next = root_class.len() as i32;
            out.push(*root_class.entry(r).or_insert(next));
        }
        (out, root_class.len())
    }
}

fn prim_vertex_range(prim: &GeoPrimKind) -> Option<(usize, usize)> {
    match *prim {
        GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        }
        | GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        } => Some((vert_start as usize, vert_count as usize)),
        _ => None,
    }
}

/// Deterministic connectivity classes. Returns `(class per element, class count)`.
///
/// With `use_uv_islands` (prims only) two primitives join only where they share a point *and*
/// the shared corners carry the same `uv0`, so UV seams split a piece into its UV islands.
/// Packed and VDB primitives are always their own class.
pub fn connectivity_classes(
    geo: &GeoDetail,
    by: ConnectivityBy,
    use_uv_islands: bool,
) -> (Vec<i32>, usize) {
    match by {
        ConnectivityBy::Points => {
            let mut uf = UnionFind::new(geo.point_count);
            for [a, b] in point_edges(geo) {
                uf.union(a, b);
            }
            uf.dense_classes()
        }
        ConnectivityBy::Prims => {
            let mut uf = UnionFind::new(geo.prim_count);
            let uv = match geo.vertex_attrs.get("uv0") {
                Some(AttrColumn::Vec2(c)) if use_uv_islands => Some(c),
                _ => None,
            };
            // Key: (point, optional quantised uv) -> first prim seen with that key.
            let mut first: BTreeMap<(u32, Option<[i32; 2]>), u32> = BTreeMap::new();
            for (pi, prim) in geo.primitives.iter().enumerate() {
                let Some((start, count)) = prim_vertex_range(prim) else {
                    continue;
                };
                for v in start..start + count {
                    let pt = geo.vertex_point_ref(v);
                    let key_uv = uv.map(|c| {
                        let t = c.get_or_default(v);
                        // Quantise to 1e-5 so float noise does not split an island.
                        [(t[0] * 1e5).round() as i32, (t[1] * 1e5).round() as i32]
                    });
                    match first.get(&(pt, key_uv)) {
                        Some(&other) => uf.union(other, pi as u32),
                        None => {
                            first.insert((pt, key_uv), pi as u32);
                        }
                    }
                }
            }
            uf.dense_classes()
        }
    }
}

/// Writes connectivity classes onto `geo` as an `I32` attribute plus a `<attr>_count` detail.
pub fn apply_connectivity(
    geo: &mut GeoDetail,
    class_attr: &str,
    by: ConnectivityBy,
    use_uv_islands: bool,
) -> usize {
    let (classes, count) = connectivity_classes(geo, by, use_uv_islands);
    let domain = match by {
        ConnectivityBy::Points => AttrDomain::Point,
        ConnectivityBy::Prims => AttrDomain::Primitive,
    };
    // Replace any existing column of another type so the result type is always I32.
    if geo
        .domain_attrs(domain)
        .get(class_attr)
        .is_some_and(|c| c.kind() != AttrType::I32)
    {
        geo.domain_attrs_mut(domain).remove(class_attr);
    }
    geo.ensure_attr(
        domain,
        class_attr,
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    if let Some(AttrColumn::I32(col)) = geo.domain_attrs_mut(domain).get_mut(class_attr) {
        for (i, c) in classes.iter().enumerate() {
            col.set(i, *c);
        }
    }
    let count_name = format!("{class_attr}_count");
    geo.ensure_attr(
        AttrDomain::Detail,
        &count_name,
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    if let Some(AttrColumn::I32(col)) = geo.detail_attrs.get_mut(&count_name) {
        col.set(0, count as i32);
    }
    count
}

// ---------------------------------------------------------------------------
// Shortest path
// ---------------------------------------------------------------------------

/// Unique undirected point edges (polygon rings, polyline segments, loose edges), sorted.
pub fn point_edges(geo: &GeoDetail) -> BTreeSet<[u32; 2]> {
    let mut edges = BTreeSet::new();
    let mut add = |a: u32, b: u32| {
        if a != b && (a as usize) < geo.point_count && (b as usize) < geo.point_count {
            edges.insert(if a < b { [a, b] } else { [b, a] });
        }
    };
    for prim in &geo.primitives {
        match *prim {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } => {
                let (s, c) = (vert_start as usize, vert_count as usize);
                for i in 0..c {
                    add(
                        geo.vertex_point_ref(s + i),
                        geo.vertex_point_ref(s + (i + 1) % c),
                    );
                }
            }
            GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => {
                let (s, c) = (vert_start as usize, vert_count as usize);
                for i in 1..c {
                    add(geo.vertex_point_ref(s + i - 1), geo.vertex_point_ref(s + i));
                }
            }
            _ => {}
        }
    }
    for e in &geo.loose_edges {
        add(e[0], e[1]);
    }
    edges
}

/// Why a path could not be produced.
#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum PathError {
    #[error("point {0} is not in the geometry")]
    InvalidEndpoint(u32),
    #[error("cost attribute '{0}' is missing or not F32")]
    MissingCostAttr(String),
    #[error("no path from point {start} to point {end}")]
    Unreachable { start: u32, end: u32 },
}

impl PathError {
    /// Numeric status written to the `path_status` detail attribute.
    pub fn status_code(&self) -> i32 {
        match self {
            PathError::Unreachable { .. } => 1,
            PathError::InvalidEndpoint(_) => 2,
            PathError::MissingCostAttr(_) => 3,
        }
    }
}

/// A found path: input point indices in order from start to end, with accumulated cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortestPath {
    pub points: Vec<u32>,
    /// Accumulated cost at each path point (`cumulative_cost[0] == 0`).
    pub cumulative_cost: Vec<f64>,
    pub total_cost: f64,
}

#[derive(PartialEq)]
struct HeapItem {
    cost: f64,
    point: u32,
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on (cost, point index).
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.point.cmp(&self.point))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Lowest-cost path between two points along mesh edges (Dijkstra, f64 accumulation).
///
/// Ties are broken deterministically: among equal-cost predecessors the smaller point index
/// wins, so the result does not depend on adjacency or worker order.
pub fn find_shortest_path(
    geo: &GeoDetail,
    start: u32,
    end: u32,
    cost: &PathCost,
) -> Result<ShortestPath, PathError> {
    let n = geo.point_count;
    for p in [start, end] {
        if p as usize >= n {
            return Err(PathError::InvalidEndpoint(p));
        }
    }
    let attr = match cost {
        PathCost::EdgeLength => None,
        PathCost::PointAttr {
            name,
            length_weight,
        } => match geo.point_attrs.get(name) {
            Some(AttrColumn::F32(c)) => Some((c, *length_weight as f64)),
            _ => return Err(PathError::MissingCostAttr(name.clone())),
        },
    };
    let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for [a, b] in point_edges(geo) {
        let len = (geo.point_position(a as usize) - geo.point_position(b as usize)).length() as f64;
        let w = match attr {
            None => len,
            Some((col, lw)) => {
                let (ca, cb) = (
                    col.get_or_default(a as usize) as f64,
                    col.get_or_default(b as usize) as f64,
                );
                if !(ca.is_finite() && cb.is_finite()) || ca < 0.0 || cb < 0.0 {
                    continue; // obstacle
                }
                lw * len + 0.5 * (ca + cb)
            }
        };
        if !w.is_finite() || w < 0.0 {
            continue;
        }
        adj[a as usize].push((b, w));
        adj[b as usize].push((a, w));
    }

    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![u32::MAX; n];
    let mut done = vec![false; n];
    let mut heap = BinaryHeap::new();
    dist[start as usize] = 0.0;
    heap.push(HeapItem {
        cost: 0.0,
        point: start,
    });
    while let Some(HeapItem { cost: d, point: u }) = heap.pop() {
        if done[u as usize] {
            continue;
        }
        done[u as usize] = true;
        if u == end {
            break;
        }
        for &(v, w) in &adj[u as usize] {
            if done[v as usize] {
                continue;
            }
            let nd = d + w;
            let cur = dist[v as usize];
            if nd < cur || (nd == cur && u < prev[v as usize]) {
                dist[v as usize] = nd;
                prev[v as usize] = u;
                heap.push(HeapItem { cost: nd, point: v });
            }
        }
    }
    if !dist[end as usize].is_finite() {
        return Err(PathError::Unreachable { start, end });
    }
    let mut points = vec![end];
    let mut cur = end;
    while cur != start {
        cur = prev[cur as usize];
        points.push(cur);
    }
    points.reverse();
    let cumulative_cost = points.iter().map(|&p| dist[p as usize]).collect();
    Ok(ShortestPath {
        points,
        cumulative_cost,
        total_cost: dist[end as usize],
    })
}

/// Copies point attributes and groups of the visited points onto the path (authored
/// `source_point` / `path_cost` stay).
fn carry_path_points(out: &mut GeoDetail, src: &GeoDetail, points: &[u32]) {
    out.interner = src.interner.clone();
    for (name, col) in &src.point_attrs {
        if out.point_attrs.contains_key(name) {
            continue;
        }
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        out.ensure_attr(AttrDomain::Point, name, col.kind(), rule);
        if let Some(dst) = out.point_attrs.get_mut(name) {
            for (i, &p) in points.iter().enumerate() {
                dst.copy_from(i, col, p as usize);
            }
        }
    }
    for (name, grp) in &src.point_groups {
        for (i, &p) in points.iter().enumerate() {
            out.set_group_member(GroupDomain::Point, name, i, grp.contains(p as usize));
        }
    }
}

/// Builds the operator output: a single polyline whose points carry `source_point` (input
/// point index) and `path_cost`, plus `path_cost` / `path_status` detail attributes. Other
/// point attributes and groups follow their points.
///
/// On failure the output has no primitives, `path_status` holds
/// [`PathError::status_code`] and `path_cost` is `-1`.
pub fn shortest_path_geometry(geo: &GeoDetail, start: u32, end: u32, cost: &PathCost) -> GeoDetail {
    let mut out = GeoDetail::new();
    out.ensure_attr(
        AttrDomain::Point,
        "source_point",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "path_cost",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    for (name, kind) in [("path_cost", AttrType::F32), ("path_status", AttrType::I32)] {
        out.ensure_attr(AttrDomain::Detail, name, kind, AttrInterpRule::CopyParent);
    }
    let (status, total) = match find_shortest_path(geo, start, end, cost) {
        Ok(path) => {
            let mut ids = Vec::with_capacity(path.points.len());
            for (i, &src) in path.points.iter().enumerate() {
                let id = out.add_point(geo.point_position(src as usize));
                if let Some(AttrColumn::I32(c)) = out.point_attrs.get_mut("source_point") {
                    c.set(id as usize, src as i32);
                }
                if let Some(AttrColumn::F32(c)) = out.point_attrs.get_mut("path_cost") {
                    c.set(id as usize, path.cumulative_cost[i] as f32);
                }
                ids.push(id);
            }
            out.add_polyline(&ids);
            carry_path_points(&mut out, geo, &path.points);
            (0, path.total_cost as f32)
        }
        Err(e) => (e.status_code(), -1.0),
    };
    if let Some(AttrColumn::F32(c)) = out.detail_attrs.get_mut("path_cost") {
        c.set(0, total);
    }
    if let Some(AttrColumn::I32(c)) = out.detail_attrs.get_mut("path_status") {
        c.set(0, status);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop_dag::{SopCache, SopDag, SopOp, SopPrimitiveKind};
    use crate::wrangle_vm::WrangleEvalContext;
    use bevy_math::Vec3;
    use std::sync::Arc;

    /// `n x n` points on a unit grid (index = y * n + x) with quads; `reverse` lists the quads in
    /// the opposite order to change adjacency discovery order without changing point ids.
    fn grid(n: u32, reverse: bool) -> GeoDetail {
        let mut g = GeoDetail::new();
        for y in 0..n {
            for x in 0..n {
                g.add_point(Vec3::new(x as f32, y as f32, 0.0));
            }
        }
        let mut quads = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = y * n + x;
                quads.push([i, i + 1, i + n + 1, i + n]);
            }
        }
        if reverse {
            quads.reverse();
        }
        for q in quads {
            g.add_polygon(&q, &[], None, 0, false);
        }
        g
    }

    fn set_cost(g: &mut GeoDetail, f: impl Fn(u32, u32) -> f32, n: u32) {
        g.ensure_attr(
            AttrDomain::Point,
            "cost",
            AttrType::F32,
            AttrInterpRule::Lerp,
        );
        if let Some(AttrColumn::F32(c)) = g.point_attrs.get_mut("cost") {
            for y in 0..n {
                for x in 0..n {
                    c.set((y * n + x) as usize, f(x, y));
                }
            }
        }
    }

    #[test]
    fn connectivity_classes_are_deterministic_and_follow_topology() {
        // Three cubes merged: prim and point classes are 0,1,2 in input order.
        let mut dag = SopDag::new();
        let mut parts = Vec::new();
        for i in 0..3 {
            let c = dag.add_node(
                format!("cube{i}"),
                SopOp::PrimitiveGen {
                    kind: SopPrimitiveKind::Cube,
                    size: [1.0; 3],
                    segments: 2,
                    rings: 2,
                },
            );
            let t = dag.add_node(
                format!("move{i}"),
                SopOp::Transform {
                    translate: [i as f32 * 3.0, 0.0, 0.0],
                    rotate_deg: [0.0, 10.0, 0.0],
                    scale: [1.0; 3],
                },
            );
            dag.connect(c, 0, t, 0).unwrap();
            parts.push(t);
        }
        let merge = dag.add_node("merge", SopOp::Merge);
        for p in &parts {
            dag.connect(*p, 0, merge, 0).unwrap();
        }
        let conn = dag.add_node(
            "conn",
            SopOp::Connectivity {
                class_attr: "piece".into(),
                by: ConnectivityBy::Prims,
                use_uv_islands: false,
            },
        );
        dag.connect(merge, 0, conn, 0).unwrap();
        dag.set_display_node(conn).unwrap();
        let ctx = WrangleEvalContext::default();
        let a = dag.cook(&mut SopCache::new(), &[], &ctx).unwrap();
        let b = dag.cook(&mut SopCache::new(), &[], &ctx).unwrap();
        assert_eq!(a, b);
        let Some(AttrColumn::I32(col)) = a.prim_attrs.get("piece") else {
            panic!("class attribute missing");
        };
        let per = a.prim_count / 3;
        let v = col.to_vec();
        assert_eq!(&v[..per], vec![0; per].as_slice());
        assert_eq!(&v[per..2 * per], vec![1; per].as_slice());
        assert_eq!(&v[2 * per..], vec![2; per].as_slice());
        assert!(
            matches!(a.detail_attrs.get("piece_count"), Some(AttrColumn::I32(c)) if c.get(0) == Some(3))
        );
        let (pts, count) = connectivity_classes(&a, ConnectivityBy::Points, false);
        assert_eq!(count, 3);
        assert_eq!(pts[0], 0);
        assert_eq!(*pts.last().unwrap(), 2);
        // No vertex duplication: counts unchanged by the operator.
        let merged = dag
            .cook_node_with_report(merge, &mut SopCache::new(), &[], &ctx)
            .unwrap()
            .0;
        assert_eq!(
            (merged.point_count, merged.vertex_count, merged.prim_count),
            (a.point_count, a.vertex_count, a.prim_count)
        );
    }

    #[test]
    fn connectivity_splits_on_cut_edge_and_uv_seam() {
        // Two quads sharing edge (1,4): one piece. Re-point the second quad -> two pieces.
        let build = |share: bool, uv_seam: bool| {
            let mut g = GeoDetail::new();
            for p in [
                [0., 0.],
                [1., 0.],
                [2., 0.],
                [0., 1.],
                [1., 1.],
                [2., 1.],
                [1., 0.],
                [1., 1.],
            ] {
                g.add_point(Vec3::new(p[0], p[1], 0.0));
            }
            let uv_a = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]];
            g.add_polygon(&[0, 1, 4, 3], &uv_a, None, 0, false);
            let right = if share { [1, 2, 5, 4] } else { [6, 2, 5, 7] };
            let uv_b = if uv_seam {
                [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]
            } else {
                [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
            };
            g.add_polygon(&right, &uv_b, None, 0, false);
            g
        };
        assert_eq!(
            connectivity_classes(&build(true, false), ConnectivityBy::Prims, false).1,
            1
        );
        assert_eq!(
            connectivity_classes(&build(false, false), ConnectivityBy::Prims, false).1,
            2
        );
        // UV islands: same points, different UVs on the shared edge.
        let seam = build(true, true);
        assert_eq!(
            connectivity_classes(&seam, ConnectivityBy::Prims, false).1,
            1
        );
        assert_eq!(
            connectivity_classes(&seam, ConnectivityBy::Prims, true),
            (vec![0, 1], 2)
        );
        assert_eq!(
            connectivity_classes(&build(true, false), ConnectivityBy::Prims, true).1,
            1
        );
        // Points mode: unused points 6 and 7 are their own classes, numbered after the mesh.
        let (pc, n) = connectivity_classes(&build(true, false), ConnectivityBy::Points, false);
        assert_eq!(n, 3);
        assert_eq!(pc, vec![0, 0, 0, 0, 0, 0, 1, 2]);
    }

    #[test]
    fn shortest_path_grid_obstacle_cost_and_order_independence() {
        let n = 5;
        let g = grid(n, false);
        // Straight row: analytic length 4, starts and ends at the requested points.
        let p = find_shortest_path(&g, 0, 4, &PathCost::EdgeLength).unwrap();
        assert_eq!(p.points, vec![0, 1, 2, 3, 4]);
        assert!((p.total_cost - 4.0).abs() < 1e-9);
        // Corner to corner: Manhattan 8; many ties, resolved identically for reversed adjacency.
        let d = find_shortest_path(&g, 0, 24, &PathCost::EdgeLength).unwrap();
        assert!((d.total_cost - 8.0).abs() < 1e-9);
        let d_rev = find_shortest_path(&grid(n, true), 0, 24, &PathCost::EdgeLength).unwrap();
        assert_eq!(d, d_rev);
        assert_eq!((d.points[0], *d.points.last().unwrap()), (0, 24));

        // Wall at x == 2 for y < 4: detour over the top, length 12, never touches the wall.
        let mut walled = grid(n, false);
        set_cost(
            &mut walled,
            |x, y| if x == 2 && y < 4 { -1.0 } else { 0.0 },
            n,
        );
        let cost = PathCost::PointAttr {
            name: "cost".into(),
            length_weight: 1.0,
        };
        let w = find_shortest_path(&walled, 0, 4, &cost).unwrap();
        assert!((w.total_cost - 12.0).abs() < 1e-9);
        assert!(w.points.iter().all(|&i| !(i % n == 2 && i / n < 4)));

        // Full wall: typed unreachable result, and the operator writes status 1, no prims.
        let mut sealed = grid(n, false);
        set_cost(&mut sealed, |x, _| if x == 2 { -1.0 } else { 0.0 }, n);
        assert_eq!(
            find_shortest_path(&sealed, 0, 4, &cost),
            Err(PathError::Unreachable { start: 0, end: 4 })
        );
        let out = shortest_path_geometry(&sealed, 0, 4, &cost);
        assert_eq!(out.prim_count, 0);
        assert!(
            matches!(out.detail_attrs.get("path_status"), Some(AttrColumn::I32(c)) if c.get(0) == Some(1))
        );
        assert_eq!(
            find_shortest_path(&g, 0, 99, &PathCost::EdgeLength),
            Err(PathError::InvalidEndpoint(99))
        );

        // A second metric: expensive bottom row pushes the path up, so the metrics differ.
        let mut pricey = grid(n, false);
        set_cost(&mut pricey, |_, y| if y == 0 { 10.0 } else { 0.0 }, n);
        let alt = find_shortest_path(&pricey, 0, 4, &cost).unwrap();
        assert_ne!(alt.points, p.points);
        assert!(alt.points[1..alt.points.len() - 1].iter().all(|&i| i >= n));
    }

    #[test]
    fn find_shortest_path_operator_outputs_polyline_with_source_refs() {
        let mut dag = SopDag::new();
        let input = dag.add_node("grid", SopOp::InputPort { port_index: 0 });
        let path = dag.add_node(
            "path",
            SopOp::FindShortestPath {
                start_point: 0,
                end_point: 24,
                cost: PathCost::EdgeLength,
            },
        );
        dag.connect(input, 0, path, 0).unwrap();
        dag.set_display_node(path).unwrap();
        let ext = [Arc::new(grid(5, false))];
        let ctx = WrangleEvalContext::default();
        let out = dag.cook(&mut SopCache::new(), &ext, &ctx).unwrap();
        assert_eq!(out.prim_count, 1);
        assert!(matches!(
            out.primitives[0],
            GeoPrimKind::Polyline { vert_count: 9, .. }
        ));
        let Some(AttrColumn::I32(src)) = out.point_attrs.get("source_point") else {
            panic!("source_point missing");
        };
        let src = src.to_vec();
        assert_eq!((src[0], src[8]), (0, 24));
        for (i, s) in src.iter().enumerate() {
            assert_eq!(out.point_position(i), ext[0].point_position(*s as usize));
        }
        assert!(
            matches!(out.detail_attrs.get("path_cost"), Some(AttrColumn::F32(c)) if c.get(0) == Some(8.0))
        );
        // Round-trip through JSON keeps the operator and its output identical.
        let json = serde_json::to_string(&dag).unwrap();
        let back: SopDag = serde_json::from_str(&json).unwrap();
        assert_eq!(back.cook(&mut SopCache::new(), &ext, &ctx).unwrap(), out);
    }
}
