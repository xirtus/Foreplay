// SPDX-License-Identifier: MPL-2.0
//! Spatial queries, field sampling and geometry-building runtime for [`crate::wrangle_vm`]
//! (`foreplay-polyamour::wrangle_geo`). Register row T14.
//!
//! The VM's pure scalar subset stays where it is (CPU chunk evaluator == WGSL emitter). This
//! module holds the CPU-only half:
//!
//! * [`PointGrid`]: a uniform hash grid over a frozen snapshot of the input points. Every query
//!   returns ids sorted by `(distance², id)`, so the order is a pure function of the input and
//!   never depends on chunking, worker count or insertion order.
//! * [`SurfaceIndex`]: closest point on the input polygons (prim id, fan triangle, barycentric
//!   `(u, v)`, position) over the shared [`SahBvh`].
//! * [`DenseField`]: a host-supplied scalar grid (SDF or density) sampled trilinearly; VDB
//!   attachments on the geometry are found by name as a fallback.
//! * [`GeoCmd`] log + [`apply_geo_cmds`]: deferred, ordered geometry edits (add point / prim,
//!   set an attribute on another element, remove point / prim) with budgets, typed errors and a
//!   [`TopoDelta`] for the whole cook.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoGroup, GeoPrimKind, GroupDomain,
};
use crate::mesh::TriangulatedMesh;
use crate::pathtracer::SahBvh;
use crate::topo_delta::{TopoDelta, TopoDomain};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Largest capacity of a wrangle array value (compile-time bound).
pub const MAX_ARRAY_CAP: usize = 32;

/// Limits on what one wrangle cook may do. Exceeding one is a typed error, never a panic.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrangleBudget {
    pub max_new_points: usize,
    pub max_new_prims: usize,
    pub max_removals: usize,
    pub max_attr_writes: usize,
    /// Largest vertex count of a primitive built by `add_prim`.
    pub max_prim_verts: usize,
    /// Loop iterations one element may run, over all its loops.
    #[serde(default = "default_loop_steps")]
    pub max_loop_steps: usize,
}

fn default_loop_steps() -> usize {
    10_000
}

impl Default for WrangleBudget {
    fn default() -> Self {
        Self {
            max_new_points: 1 << 20,
            max_new_prims: 1 << 20,
            max_removals: 1 << 22,
            max_attr_writes: 1 << 22,
            max_prim_verts: 8,
            max_loop_steps: default_loop_steps(),
        }
    }
}

/// Dense scalar grid sampled with clamp-to-edge trilinear interpolation. Voxel `(i, j, k)` sits
/// at `origin + voxel * (i, j, k)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenseField {
    pub origin: [f32; 3],
    pub voxel: f32,
    pub dims: [u32; 3],
    pub data: Vec<f32>,
}

impl DenseField {
    /// Builds a field by evaluating `f` at every voxel centre.
    pub fn from_fn(origin: [f32; 3], voxel: f32, dims: [u32; 3], f: impl Fn(Vec3) -> f32) -> Self {
        let mut data = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let p =
                        Vec3::from_array(origin) + Vec3::new(i as f32, j as f32, k as f32) * voxel;
                    data.push(f(p));
                }
            }
        }
        Self {
            origin,
            voxel,
            dims,
            data,
        }
    }

    fn at(&self, i: i64, j: i64, k: i64) -> f32 {
        let c = |v: i64, d: u32| v.clamp(0, i64::from(d) - 1) as usize;
        let (i, j, k) = (c(i, self.dims[0]), c(j, self.dims[1]), c(k, self.dims[2]));
        self.data
            .get((k * self.dims[1] as usize + j) * self.dims[0] as usize + i)
            .copied()
            .unwrap_or(0.0)
    }

    /// Trilinear sample (pure function of the grid and `p`).
    pub fn sample(&self, p: Vec3) -> f32 {
        if self.dims.contains(&0) || self.voxel <= 0.0 {
            return 0.0;
        }
        let g = (p - Vec3::from_array(self.origin)) / self.voxel;
        let b = g.floor();
        let f = g - b;
        let (i, j, k) = (b.x as i64, b.y as i64, b.z as i64);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c00 = lerp(self.at(i, j, k), self.at(i + 1, j, k), f.x);
        let c10 = lerp(self.at(i, j + 1, k), self.at(i + 1, j + 1, k), f.x);
        let c01 = lerp(self.at(i, j, k + 1), self.at(i + 1, j, k + 1), f.x);
        let c11 = lerp(self.at(i, j + 1, k + 1), self.at(i + 1, j + 1, k + 1), f.x);
        lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z)
    }
}

/// Host-supplied runtime inputs for [`crate::wrangle_vm::CompiledWrangle::execute_with`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WrangleRuntime {
    pub budget: WrangleBudget,
    /// Fields addressed by name from `field_sample("name", p)`.
    pub fields: BTreeMap<String, DenseField>,
}

/// What a cook did beyond element-wise attribute stores.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WrangleReport {
    pub added_points: usize,
    pub added_prims: usize,
    pub removed_points: usize,
    pub removed_prims: usize,
    pub attr_writes: usize,
    /// Writes to an element/attribute already written earlier in this cook (last one wins).
    pub write_conflicts: usize,
    /// Ops skipped because they named `-1` or a handle whose creating op did not run.
    pub skipped_invalid: usize,
    /// Attributes the program reads that the input does not have (they read as 0).
    #[serde(default)]
    pub missing_attrs: Vec<String>,
    /// Reads by an element id outside the input (`-1` means "none" and is not counted). Both
    /// sides of a branch are evaluated, so this is an upper bound.
    #[serde(default)]
    pub bad_index_reads: usize,
    /// Input → output element map for the cook (identity when topology did not change).
    pub delta: TopoDelta,
}

// ---------------------------------------------------------------------------
// Point grid
// ---------------------------------------------------------------------------

/// Uniform hash grid over a frozen point set.
#[derive(Clone, Debug)]
pub struct PointGrid {
    pts: Vec<Vec3>,
    origin: Vec3,
    cell: f32,
    dims: [i64; 3],
    /// Cell start offsets into `ids` (len = cells + 1).
    starts: Vec<u32>,
    ids: Vec<u32>,
}

impl PointGrid {
    pub fn build(pts: Vec<Vec3>) -> Self {
        let n = pts.len().max(1);
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for p in &pts {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if pts.is_empty() {
            lo = Vec3::ZERO;
            hi = Vec3::ZERO;
        }
        let ext = (hi - lo).max(Vec3::splat(1e-6));
        let vol = ext.x * ext.y * ext.z;
        // About two points per cell, bounded to keep the table small.
        let mut cell = (vol * 2.0 / n as f32)
            .cbrt()
            .max(ext.max_element() / 256.0)
            .max(1e-6);
        if !cell.is_finite() {
            cell = 1.0;
        }
        let dims = [
            ((ext.x / cell).floor() as i64 + 1).max(1),
            ((ext.y / cell).floor() as i64 + 1).max(1),
            ((ext.z / cell).floor() as i64 + 1).max(1),
        ];
        let cells = (dims[0] * dims[1] * dims[2]) as usize;
        let key = |p: Vec3| -> usize {
            let c = ((p - lo) / cell).floor();
            let (x, y, z) = (
                (c.x as i64).clamp(0, dims[0] - 1),
                (c.y as i64).clamp(0, dims[1] - 1),
                (c.z as i64).clamp(0, dims[2] - 1),
            );
            ((z * dims[1] + y) * dims[0] + x) as usize
        };
        let mut counts = vec![0u32; cells + 1];
        for p in &pts {
            counts[key(*p) + 1] += 1;
        }
        for i in 1..counts.len() {
            counts[i] += counts[i - 1];
        }
        let mut fill = counts.clone();
        let mut ids = vec![0u32; pts.len()];
        for (i, p) in pts.iter().enumerate() {
            let k = key(*p);
            ids[fill[k] as usize] = i as u32;
            fill[k] += 1;
        }
        Self {
            pts,
            origin: lo,
            cell,
            dims,
            starts: counts,
            ids,
        }
    }

    pub fn len(&self) -> usize {
        self.pts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    fn cell_coord(&self, p: Vec3) -> [i64; 3] {
        let c = ((p - self.origin) / self.cell).floor();
        [c.x as i64, c.y as i64, c.z as i64]
    }

    fn visit_box(&self, lo: [i64; 3], hi: [i64; 3], mut f: impl FnMut(u32)) {
        let lo = [lo[0].max(0), lo[1].max(0), lo[2].max(0)];
        let hi = [
            hi[0].min(self.dims[0] - 1),
            hi[1].min(self.dims[1] - 1),
            hi[2].min(self.dims[2] - 1),
        ];
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let c = ((z * self.dims[1] + y) * self.dims[0] + x) as usize;
                    for &id in &self.ids[self.starts[c] as usize..self.starts[c + 1] as usize] {
                        f(id);
                    }
                }
            }
        }
    }

    /// Up to `cap` point ids within `radius` of `p`, nearest first, ties by lower id.
    pub fn near(&self, p: Vec3, radius: f32, cap: usize) -> Vec<u32> {
        if self.pts.is_empty() || !(radius >= 0.0) || !p.is_finite() {
            return Vec::new();
        }
        let r2 = radius * radius;
        let r = Vec3::splat(radius);
        let (lo, hi) = (self.cell_coord(p - r), self.cell_coord(p + r));
        let mut hits: Vec<(u32, u32)> = Vec::new();
        self.visit_box(lo, hi, |id| {
            let d2 = self.pts[id as usize].distance_squared(p);
            if d2 <= r2 {
                hits.push((d2.to_bits(), id));
            }
        });
        hits.sort_unstable();
        hits.truncate(cap);
        hits.into_iter().map(|h| h.1).collect()
    }

    /// The `k` nearest point ids (fewer if the set is smaller), nearest first, ties by id.
    pub fn knn(&self, p: Vec3, k: usize) -> Vec<u32> {
        if self.pts.is_empty() || k == 0 || !p.is_finite() {
            return Vec::new();
        }
        let c = self.cell_coord(p);
        let max_ring = self.dims.iter().copied().max().unwrap_or(1)
            + c.iter().map(|v| v.abs()).max().unwrap_or(0)
            + 1;
        let mut hits: Vec<(u32, u32)> = Vec::new();
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut ring = 0i64;
        loop {
            // Visit every cell within Chebyshev distance `ring` (already-seen points skipped).
            let (lo, hi) = (
                [c[0] - ring, c[1] - ring, c[2] - ring],
                [c[0] + ring, c[1] + ring, c[2] + ring],
            );
            self.visit_box(lo, hi, |id| {
                if seen.insert(id) {
                    hits.push((self.pts[id as usize].distance_squared(p).to_bits(), id));
                }
            });
            hits.sort_unstable();
            // Everything outside this shell is farther than `ring * cell` away.
            let safe = (ring as f32 * self.cell).powi(2);
            if hits.len() >= k && f32::from_bits(hits[k - 1].0) <= safe {
                break;
            }
            if ring > max_ring {
                break;
            }
            ring += 1;
        }
        hits.truncate(k);
        hits.into_iter().map(|h| h.1).collect()
    }
}

// ---------------------------------------------------------------------------
// Surface index
// ---------------------------------------------------------------------------

/// Closest-surface result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfHit {
    pub distance: f32,
    pub prim: u32,
    /// Fan triangle inside the polygon (`0..vert_count - 2`).
    pub fan: u32,
    /// Barycentric weights of fan corners 1 and 2 (corner 0 gets `1 - u - v`).
    pub u: f32,
    pub v: f32,
    pub position: Vec3,
}

/// BVH over the polygons of a frozen geometry snapshot.
#[derive(Clone, Debug)]
pub struct SurfaceIndex {
    bvh: SahBvh,
    tri_prim: Vec<u32>,
    tri_fan: Vec<u32>,
}

impl SurfaceIndex {
    pub fn build(geo: &GeoDetail) -> Self {
        let mut mesh = TriangulatedMesh::default();
        let (mut tri_prim, mut tri_fan) = (Vec::new(), Vec::new());
        for (prim, kind) in geo.primitives.iter().enumerate() {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *kind
            {
                let vs = vert_start as usize;
                for k in 1..(vert_count as usize).saturating_sub(1) {
                    for c in [0, k, k + 1] {
                        mesh.positions
                            .push(geo.point_position(geo.vertex_point_ref(vs + c) as usize));
                        mesh.normals.push(Vec3::Z);
                        mesh.indices.push(mesh.positions.len() as u32 - 1);
                    }
                    tri_prim.push(prim as u32);
                    tri_fan.push(k as u32 - 1);
                }
            }
        }
        Self {
            bvh: SahBvh::build(&mesh),
            tri_prim,
            tri_fan,
        }
    }

    pub fn closest(&self, p: Vec3, max_dist: f32) -> Option<SurfHit> {
        if !p.is_finite() {
            return None;
        }
        let max_dist = if max_dist > 0.0 {
            max_dist
        } else {
            f32::INFINITY
        };
        let h = self.bvh.closest_point(p, max_dist)?;
        let t = h.triangle as usize;
        Some(SurfHit {
            distance: h.distance,
            prim: self.tri_prim[t],
            fan: self.tri_fan[t],
            u: h.barycentric[1],
            v: h.barycentric[2],
            position: h.position,
        })
    }
}

// ---------------------------------------------------------------------------
// Geometry command log
// ---------------------------------------------------------------------------

/// One deferred geometry edit. Element ids are final (handles were resolved by the VM).
#[derive(Clone, Debug, PartialEq)]
pub enum GeoCmd {
    AddPoint {
        pos: Vec3,
    },
    AddPrim {
        points: Vec<u32>,
        closed: bool,
    },
    SetAttr {
        domain: AttrDomain,
        name: String,
        elem: u32,
        values: Vec<f32>,
    },
    RemovePoint(u32),
    RemovePrim(u32),
}

fn attr_type_for_lanes(n: usize) -> AttrType {
    match n {
        0 | 1 => AttrType::F32,
        2 => AttrType::Vec2,
        3 => AttrType::Vec3,
        _ => AttrType::Vec4,
    }
}

fn write_lane(
    geo: &mut GeoDetail,
    domain: AttrDomain,
    name: &str,
    idx: usize,
    lane: usize,
    val: f32,
) {
    let Some(col) = geo.domain_attrs_mut(domain).get_mut(name) else {
        return;
    };
    match col {
        AttrColumn::F32(c) if lane == 0 => c.set(idx, val),
        AttrColumn::I32(c) if lane == 0 => c.set(idx, val.round() as i32),
        AttrColumn::U32(c) if lane == 0 => c.set(idx, val.round().max(0.0) as u32),
        AttrColumn::Vec2(c) if lane < 2 => {
            let mut v = c.get_or_default(idx);
            v[lane] = val;
            c.set(idx, v);
        }
        AttrColumn::Vec3(c) if lane < 3 => {
            let mut v = c.get_or_default(idx);
            v[lane] = val;
            c.set(idx, v);
        }
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) if lane < 4 => {
            let mut v = c.get_or_default(idx);
            v[lane] = val;
            c.set(idx, v);
        }
        _ => {}
    }
}

/// Applies `cmds` in order: adds first (their ids were assigned in log order), then attribute
/// writes (last write wins), then removals with compaction. `report` is filled in.
pub fn apply_geo_cmds(geo: &mut GeoDetail, cmds: &[GeoCmd], report: &mut WrangleReport) {
    let (n_pts0, n_prims0, n_verts0) = (geo.point_count, geo.prim_count, geo.vertex_count);
    for c in cmds {
        match c {
            GeoCmd::AddPoint { pos } => {
                geo.add_point(*pos);
                report.added_points += 1;
            }
            GeoCmd::AddPrim { points, closed } => {
                if *closed {
                    geo.add_polygon(points, &[], None, 0, false);
                } else {
                    geo.add_polyline(points);
                }
                report.added_prims += 1;
            }
            _ => {}
        }
    }
    let mut written: BTreeSet<(AttrDomain, String, u32)> = BTreeSet::new();
    for c in cmds {
        if let GeoCmd::SetAttr {
            domain,
            name,
            elem,
            values,
        } = c
        {
            if !geo.domain_attrs(*domain).contains_key(name) {
                geo.ensure_attr(
                    *domain,
                    name,
                    attr_type_for_lanes(values.len()),
                    AttrInterpRule::Lerp,
                );
            }
            for (lane, v) in values.iter().enumerate() {
                write_lane(geo, *domain, name, *elem as usize, lane, *v);
            }
            if !written.insert((*domain, name.clone(), *elem)) {
                report.write_conflicts += 1;
            }
            report.attr_writes += 1;
        }
    }
    let rm_pts: BTreeSet<u32> = cmds
        .iter()
        .filter_map(|c| {
            if let GeoCmd::RemovePoint(p) = c {
                Some(*p)
            } else {
                None
            }
        })
        .collect();
    let rm_prims: BTreeSet<u32> = cmds
        .iter()
        .filter_map(|c| {
            if let GeoCmd::RemovePrim(p) = c {
                Some(*p)
            } else {
                None
            }
        })
        .collect();
    let identity = |n: usize| (0..n as u32).map(Some).collect::<Vec<_>>();
    let (pt_map, prim_map, vert_map) = if rm_pts.is_empty() && rm_prims.is_empty() {
        (
            identity(geo.point_count),
            identity(geo.prim_count),
            identity(geo.vertex_count),
        )
    } else {
        compact_geo(geo, &rm_pts, &rm_prims)
    };
    report.removed_points = pt_map.iter().filter(|m| m.is_none()).count();
    report.removed_prims = prim_map.iter().filter(|m| m.is_none()).count();
    let mut delta = TopoDelta::identity();
    delta.add_index_map(TopoDomain::Point, &pt_map[..n_pts0], geo.point_count as u32);
    delta.add_index_map(
        TopoDomain::Primitive,
        &prim_map[..n_prims0],
        geo.prim_count as u32,
    );
    delta.add_index_map(
        TopoDomain::Vertex,
        &vert_map[..n_verts0],
        geo.vertex_count as u32,
    );
    // Points/prims written by `set_*_attr` keep identity but changed in place.
    for (d, _, e) in &written {
        let (td, map) = match d {
            AttrDomain::Point => (TopoDomain::Point, &pt_map),
            AttrDomain::Primitive => (TopoDomain::Primitive, &prim_map),
            _ => continue,
        };
        if let Some(Some(new)) = map.get(*e as usize)
            && (*e as usize)
                < if td == TopoDomain::Point {
                    n_pts0
                } else {
                    n_prims0
                }
        {
            delta.push_modified(td, *new);
        }
    }
    delta.normalize();
    report.delta = delta;
}

type IndexMap = Vec<Option<u32>>;

/// Removes points (and every primitive that uses one) and primitives, renumbering survivors in
/// order. Returns `old -> new` maps for points, primitives and vertices.
pub fn compact_geo(
    geo: &mut GeoDetail,
    rm_pts: &BTreeSet<u32>,
    rm_prims: &BTreeSet<u32>,
) -> (IndexMap, IndexMap, IndexMap) {
    let mut pt_map: IndexMap = vec![None; geo.point_count];
    let mut next = 0u32;
    for (i, m) in pt_map.iter_mut().enumerate() {
        if !rm_pts.contains(&(i as u32)) {
            *m = Some(next);
            next += 1;
        }
    }
    let new_pts = next as usize;
    let mut prim_map: IndexMap = vec![None; geo.prim_count];
    let mut vert_map: IndexMap = vec![None; geo.vertex_count];
    let mut new_prims: Vec<GeoPrimKind> = Vec::new();
    let mut kept_prims: Vec<usize> = Vec::new();
    let mut kept_verts: Vec<usize> = Vec::new();
    for (pi, kind) in geo.primitives.iter().enumerate() {
        let range = match *kind {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            }
            | GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => Some(vert_start as usize..(vert_start + vert_count) as usize),
            _ => None,
        };
        let uses_removed = range.clone().is_some_and(|r| {
            r.into_iter()
                .any(|v| pt_map[geo.vertex_point_ref(v) as usize].is_none())
        });
        if rm_prims.contains(&(pi as u32)) || uses_removed {
            continue;
        }
        prim_map[pi] = Some(new_prims.len() as u32);
        kept_prims.push(pi);
        let new_kind = match (*kind, range) {
            (GeoPrimKind::Polygon { vert_count, .. }, Some(r)) => {
                let vs = kept_verts.len() as u32;
                kept_verts.extend(r);
                GeoPrimKind::Polygon {
                    vert_start: vs,
                    vert_count,
                }
            }
            (GeoPrimKind::Polyline { vert_count, .. }, Some(r)) => {
                let vs = kept_verts.len() as u32;
                kept_verts.extend(r);
                GeoPrimKind::Polyline {
                    vert_start: vs,
                    vert_count,
                }
            }
            (k, _) => k,
        };
        new_prims.push(new_kind);
    }
    for (new, &old) in kept_verts.iter().enumerate() {
        vert_map[old] = Some(new as u32);
    }
    let kept_pts: Vec<usize> = (0..geo.point_count)
        .filter(|&i| pt_map[i].is_some())
        .collect();

    let remap_cols = |cols: &mut BTreeMap<String, AttrColumn>, kept: &[usize]| {
        for col in cols.values_mut() {
            let mut out = AttrColumn::new_default(col.kind(), kept.len());
            for (new, &old) in kept.iter().enumerate() {
                out.copy_from(new, col, old);
            }
            *col = out;
        }
    };
    remap_cols(&mut geo.point_attrs, &kept_pts);
    remap_cols(&mut geo.vertex_attrs, &kept_verts);
    remap_cols(&mut geo.prim_attrs, &kept_prims);
    if let Some(AttrColumn::U32(c)) = geo.vertex_attrs.get_mut("point_ref") {
        for v in 0..kept_verts.len() {
            let old = c.get_or_default(v);
            c.set(v, pt_map[old as usize].unwrap_or(0));
        }
    }
    let remap_groups =
        |groups: &mut BTreeMap<String, GeoGroup>, kept: &[usize], dom: GroupDomain| {
            for g in groups.values_mut() {
                let mut ng = GeoGroup::new(dom, kept.len());
                for (new, &old) in kept.iter().enumerate() {
                    if g.contains(old) {
                        ng.set(new, true);
                    }
                }
                *g = ng;
            }
        };
    remap_groups(&mut geo.point_groups, &kept_pts, GroupDomain::Point);
    remap_groups(&mut geo.prim_groups, &kept_prims, GroupDomain::Prim);
    // Edges: remap endpoints, drop edges that lost an endpoint, then re-intern.
    let remap_edge = |e: [u32; 2]| -> Option<[u32; 2]> {
        Some([
            pt_map.get(e[0] as usize).copied().flatten()?,
            pt_map.get(e[1] as usize).copied().flatten()?,
        ])
    };
    let had_edges = !geo.edge_table.is_empty();
    let old_edges = std::mem::take(&mut geo.edge_table);
    let mut edge_groups = std::mem::take(&mut geo.edge_groups);
    let mut kept_edges = Vec::new();
    let mut kept_edge_old = Vec::new();
    for (i, e) in old_edges.iter().enumerate() {
        if let Some(n) = remap_edge(*e) {
            kept_edges.push(n);
            kept_edge_old.push(i);
        }
    }
    for g in edge_groups.values_mut() {
        let mut ng = GeoGroup::new(GroupDomain::Edge, kept_edges.len());
        for (new, &old) in kept_edge_old.iter().enumerate() {
            if g.contains(old) {
                ng.set(new, true);
            }
        }
        *g = ng;
    }
    geo.loose_edges = geo
        .loose_edges
        .iter()
        .filter_map(|e| remap_edge(*e))
        .collect();
    geo.edge_table = kept_edges;
    geo.edge_index_map.clear();
    geo.edge_groups = edge_groups;
    geo.primitives = new_prims;
    geo.point_count = new_pts;
    geo.vertex_count = kept_verts.len();
    geo.prim_count = kept_prims.len();
    if had_edges {
        geo.rebuild_edge_table();
    }
    (pt_map, prim_map, vert_map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_near(pts: &[Vec3], p: Vec3, r: f32, cap: usize) -> Vec<u32> {
        let mut v: Vec<(u32, u32)> = pts
            .iter()
            .enumerate()
            .filter(|(_, q)| q.distance_squared(p) <= r * r)
            .map(|(i, q)| (q.distance_squared(p).to_bits(), i as u32))
            .collect();
        v.sort_unstable();
        v.truncate(cap);
        v.into_iter().map(|x| x.1).collect()
    }

    fn cloud(n: usize) -> Vec<Vec3> {
        let mut s = 0x1234_5678u32;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / 16_777_216.0
        };
        let mut v: Vec<Vec3> = (0..n)
            .map(|_| Vec3::new(r(), r() * 0.5, r() * 2.0))
            .collect();
        // Exact duplicates and lattice ties exercise the id tie-break.
        v.push(v[3]);
        v.extend((0..27).map(|i| {
            Vec3::new(
                (i % 3) as f32 * 0.1,
                ((i / 3) % 3) as f32 * 0.1,
                (i / 9) as f32 * 0.1,
            )
        }));
        v
    }

    #[test]
    fn grid_queries_match_brute_force_with_stable_ties() {
        let pts = cloud(800);
        let g = PointGrid::build(pts.clone());
        for (i, q) in pts.iter().enumerate().step_by(7) {
            let p = *q + Vec3::new(0.013, -0.007, 0.02) * (i % 3) as f32;
            for (r, cap) in [(0.05, 32), (0.2, 8), (0.0, 4), (1.0, 32)] {
                assert_eq!(g.near(p, r, cap), brute_near(&pts, p, r, cap));
            }
            for k in [1usize, 5, 17] {
                assert_eq!(g.knn(p, k), brute_near(&pts, p, f32::INFINITY, k));
            }
        }
        // Lattice centre: six equidistant neighbours come back in id order.
        let c = Vec3::new(0.1, 0.1, 0.1);
        let ids = g.near(c, 0.1 + 1e-6, 7);
        assert_eq!(ids.len(), 7);
        assert_eq!(ids, brute_near(&pts, c, 0.1 + 1e-6, 7));
    }

    #[test]
    fn dense_field_trilinear_is_exact_on_linear_functions() {
        let f = DenseField::from_fn([-1.0, -1.0, -1.0], 0.25, [9, 9, 9], |p| {
            2.0 * p.x - p.y + 0.5 * p.z + 1.0
        });
        for p in [Vec3::new(0.1, 0.33, -0.7), Vec3::new(0.9, -0.9, 0.0)] {
            let want = 2.0 * p.x - p.y + 0.5 * p.z + 1.0;
            assert!((f.sample(p) - want).abs() < 1e-5);
        }
    }
}
