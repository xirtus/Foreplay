// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! The UV chain on [`GeoDetail`]: seams, flatten, layout, and all in one.
//!
//! | Node | Reads | Writes |
//! |---|---|---|
//! | `AutoSeam` | points | seam edge group, `uv_chart` |
//! | `UvFlatten` | seam edge group | `uv0` in metres, `uv_chart` |
//! | `UvLayout` | `uv0`, `uv_chart` if present | `uv0` and `uv1` in 0..1 |
//! | `AutoUv` | points | all of the above |
//!
//! Every node returns a [`UvReport`] and leaves its numbers as `uv_*` detail
//! attributes, so a caller can judge the result without looking at it.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoGroup, GeoPrimKind, GroupDomain,
};
use crate::uv_autoseam::{AutoSeamParams, AutoSeams, SeamConstraints, propose_seams};
use crate::uv_layout::{UvLayoutError, UvPackSpec, layout_charts};
use crate::uv_quality::{UvQuality, measure};
use crate::uv_raster_pack::{PackChart, PackRequest, Spot, pack};
use crate::uv_seams::{
    ChartDistortion, ChartProvenance, StableEdgeId, UvChart, UvChartSet, UvFlattenOptions,
    UvFlattenResult, UvPin, UvSeamError, UvSeamGraph, UvSeamMesh, flatten_seam_graph,
};

/// Default name of the seam edge group.
pub const SEAM_GROUP: &str = "uv_seam";
/// Primitive attribute with the chart id, -1 for faces without UVs.
pub const CHART_ATTR: &str = "uv_chart";
/// Primitive group of the faces that found no place on the map.
pub const UNPLACED_GROUP: &str = "uv_unplaced";
/// Detail attributes with the numbers of the last UV node.
pub const REPORT_ATTRS: &[&str] = &[
    "uv_charts",
    "uv_flipped",
    "uv_skipped",
    "uv_unplaced",
    "uv_seam_length",
    "uv_overlap",
    "uv_good_area",
    "uv_stretch_max",
    "uv_fill",
    "uv_px_per_m",
];

/// Settings of the `AutoSeam` node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoSeamNode {
    pub seams: AutoSeamParams,
    /// Edge group that must be cut.
    pub must_cut: Option<String>,
    /// Edge group that should stay whole.
    pub never_cut: Option<String>,
    /// Point attribute (F32), 0 or more: seams avoid high values.
    pub visibility_attr: Option<String>,
    /// Edge group to write.
    pub seam_group: String,
}

impl Default for AutoSeamNode {
    fn default() -> Self {
        Self {
            seams: AutoSeamParams::default(),
            must_cut: None,
            never_cut: None,
            visibility_attr: None,
            seam_group: SEAM_GROUP.into(),
        }
    }
}

/// Holds a point at a UV position, in metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointPin {
    pub point: u32,
    pub uv_m: [f32; 2],
    /// Needed when the point lies on a seam: a face of the wanted chart.
    #[serde(default)]
    pub prim: Option<u32>,
}

/// Settings of the `UvFlatten` node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvFlattenNode {
    pub seam_group: String,
    pub pins: Vec<PointPin>,
    pub options: UvFlattenOptions,
}

impl Default for UvFlattenNode {
    fn default() -> Self {
        Self {
            seam_group: SEAM_GROUP.into(),
            pins: Vec::new(),
            options: UvFlattenOptions::isometric(),
        }
    }
}

/// How charts are packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvPackMethod {
    /// By shape: charts may sit in holes and hollows of other charts.
    #[default]
    Shapes,
    /// By bounding box ([`crate::uv_layout`]). Needs `px_per_m`.
    Boxes,
}

/// Settings of the `UvLayout` node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvLayoutNode {
    /// Side of the texture map the UVs are meant for.
    pub map_px: u32,
    /// Smallest distance between two charts, in texels of that map.
    pub gap_px: u32,
    /// Smallest distance to the border of the map.
    pub border_px: u32,
    /// Orientations tried per chart over a full turn.
    pub rotations: u32,
    /// Maps to fill, laid out as UDIM tiles (ten per row).
    pub pages: u32,
    /// Fixed density, or `None` for the largest that fits.
    pub px_per_m: Option<f64>,
    /// Give all charts the same density first.
    pub equal_density: bool,
    /// Identical charts, also mirrored ones, share one place.
    pub stack: bool,
    pub method: UvPackMethod,
}

impl Default for UvLayoutNode {
    fn default() -> Self {
        Self {
            map_px: 2048,
            gap_px: 8,
            border_px: 4,
            rotations: 4,
            pages: 1,
            px_per_m: None,
            equal_density: true,
            stack: false,
            method: UvPackMethod::Shapes,
        }
    }
}

/// Settings of the one-call `AutoUv`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoUvCharts {
    pub seams: AutoSeamParams,
    pub layout: UvLayoutNode,
}

/// What `AutoUv` makes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoUvMode {
    /// Seams, flatten and layout: few charts at one density.
    Charts(AutoUvCharts),
    /// Every polygon stretched into its own cell of a square grid. No
    /// density, and every edge is a seam; only for previews.
    PerFaceCells,
}

impl Default for AutoUvMode {
    fn default() -> Self {
        Self::Charts(AutoUvCharts::default())
    }
}

/// Why a face has no UVs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvSkipReason {
    /// Fewer than three different points.
    TooFewPoints,
    /// A point is NaN, infinite or missing.
    BadPosition,
    ZeroArea,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UvSkippedFace {
    pub prim: u32,
    pub reason: UvSkipReason,
}

/// A chart that uses the place of another one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UvStacked {
    pub chart: u32,
    pub onto: u32,
    pub mirrored: bool,
}

/// What a UV node did, in numbers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvReport {
    pub charts: u32,
    /// Seam length in metres; the open border of the mesh does not count.
    pub seam_length_m: f64,
    /// Charts cut again because the first try stretched or overlapped.
    pub recut: u32,
    pub never_cut_broken: u32,
    /// Flips, overlap and stretch. Stacked charts are left out.
    pub quality: UvQuality,
    /// Highest over lowest density of the charts.
    pub density_spread: f64,
    pub px_per_m: f64,
    /// Part of the maps covered by charts.
    pub fill: f64,
    pub stacked: Vec<UvStacked>,
    /// Charts that did not fit at the fixed density.
    pub unplaced: Vec<u32>,
    pub skipped: Vec<UvSkippedFace>,
}

#[derive(Clone, Debug, PartialEq, Error)]
pub enum UvChainError {
    #[error("edge group `{0}` does not exist; run AutoSeam first or name an existing edge group")]
    NoEdgeGroup(String),
    #[error("point attribute `{0}` does not exist or is not F32")]
    NoVisibility(String),
    #[error("{0}")]
    BadSetting(&'static str),
    #[error("no `uv0` to lay out; run UvFlatten or AutoUv first")]
    NoUvs,
    #[error(
        "{charts} charts with a gap of {gap_px} px do not fit a {map_px} px map; use a larger map, a smaller gap or more pages"
    )]
    DoesNotFit {
        charts: usize,
        gap_px: u32,
        map_px: u32,
    },
    #[error("pin on primitive {0}: this face has no UVs or does not exist")]
    BadPin(u32),
    #[error(transparent)]
    Flatten(#[from] UvSeamError),
    #[error(transparent)]
    Boxes(#[from] UvLayoutError),
}

/// Triangles of the usable polygons of a [`GeoDetail`].
struct Source {
    mesh: UvSeamMesh,
    /// Index into `polys` per triangle.
    tri_poly: Vec<u32>,
    /// Geometry vertex per triangle corner.
    tri_vertex: Vec<[u32; 3]>,
    /// `(primitive, first vertex, vertex count)`.
    polys: Vec<(u32, u32, u32)>,
    skipped: Vec<UvSkippedFace>,
}

impl Source {
    fn new(geo: &GeoDetail) -> Self {
        let mut ok = vec![true; geo.point_count];
        let positions: Vec<[f32; 3]> = (0..geo.point_count)
            .map(|i| {
                let p = geo.point_position(i);
                ok[i] = p.is_finite() && p.abs().max_element() < 1e15;
                if ok[i] { p.to_array() } else { [0.0; 3] }
            })
            .collect();
        let (mut tris, mut tri_poly, mut tri_vertex) = (Vec::new(), Vec::new(), Vec::new());
        let (mut polys, mut skipped) = (Vec::new(), Vec::new());
        for (i, prim) in geo.primitives.iter().enumerate() {
            let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *prim
            else {
                continue;
            };
            let ring: Vec<(u32, u32)> = (vert_start..vert_start + vert_count)
                .map(|v| (v, geo.vertex_point_ref(v as usize)))
                .collect();
            let mut skip = |reason| {
                skipped.push(UvSkippedFace {
                    prim: i as u32,
                    reason,
                });
            };
            if ring
                .iter()
                .any(|(_, p)| !ok.get(*p as usize).copied().unwrap_or(false))
            {
                skip(UvSkipReason::BadPosition);
                continue;
            }
            // Repeated points in a row are one corner.
            let mut clean: Vec<(u32, u32)> = Vec::with_capacity(ring.len());
            for c in ring {
                if clean.last().is_none_or(|l| l.1 != c.1) {
                    clean.push(c);
                }
            }
            while clean.len() > 1 && clean[0].1 == clean[clean.len() - 1].1 {
                clean.pop();
            }
            if clean.len() < 3 {
                skip(UvSkipReason::TooFewPoints);
                continue;
            }
            let pts: Vec<[f64; 3]> = clean
                .iter()
                .map(|(_, p)| positions[*p as usize].map(f64::from))
                .collect();
            let Some(cut) = triangulate(&pts) else {
                skip(UvSkipReason::ZeroArea);
                continue;
            };
            for t in cut {
                tris.push(t.map(|k| clean[k].1));
                tri_vertex.push(t.map(|k| clean[k].0));
                tri_poly.push(polys.len() as u32);
            }
            polys.push((i as u32, vert_start, vert_count));
        }
        Self {
            mesh: UvSeamMesh::with_index_ids(positions, tris),
            tri_poly,
            tri_vertex,
            polys,
            skipped,
        }
    }

    fn is_empty(&self) -> bool {
        self.polys.is_empty()
    }

    fn world(&self) -> Vec<[[f64; 3]; 3]> {
        self.mesh
            .triangles
            .iter()
            .map(|t| t.map(|v| self.mesh.positions[v as usize].map(f64::from)))
            .collect()
    }

    /// Spreads per-triangle corner UVs to geometry vertices.
    fn to_vertices(&self, geo: &GeoDetail, corner: &[[f32; 2]]) -> Vec<Option<[f32; 2]>> {
        let mut out = vec![None; geo.vertex_count];
        for (t, v) in self.tri_vertex.iter().enumerate() {
            for k in 0..3 {
                out[v[k] as usize] = Some(corner[3 * t + k]);
            }
        }
        // Corners that repeat the point before them.
        for &(_, start, count) in &self.polys {
            for v in start..start + count {
                if out[v as usize].is_none() {
                    let p = geo.vertex_point_ref(v as usize);
                    out[v as usize] = (start..start + count)
                        .find(|w| {
                            geo.vertex_point_ref(*w as usize) == p && out[*w as usize].is_some()
                        })
                        .and_then(|w| out[w as usize]);
                }
            }
        }
        out
    }
}

/// Ear clipping; `None` for a polygon without area.
fn triangulate(p: &[[f64; 3]]) -> Option<Vec<[usize; 3]>> {
    let n = p.len();
    let mut normal = [0.0; 3];
    let mut size = 0.0f64;
    for i in 0..n {
        let a = [0, 1, 2].map(|k| p[i][k] - p[0][k]);
        let b = [0, 1, 2].map(|k| p[(i + 1) % n][k] - p[0][k]);
        for k in 0..3 {
            normal[k] += a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
            size = size.max(a[k].abs());
        }
    }
    let l = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !(l > 1e-9 * size * size) {
        return None;
    }
    if n == 3 {
        return Some(vec![[0, 1, 2]]);
    }
    let axis = (0..3).reduce(|a, b| {
        if normal[b].abs() > normal[a].abs() {
            b
        } else {
            a
        }
    })?;
    let s = normal[axis].signum();
    let q: Vec<[f64; 2]> = p
        .iter()
        .map(|v| [v[(axis + 1) % 3] * s, v[(axis + 2) % 3]])
        .collect();
    let cross = |a: usize, b: usize, c: usize| {
        (q[b][0] - q[a][0]) * (q[c][1] - q[a][1]) - (q[c][0] - q[a][0]) * (q[b][1] - q[a][1])
    };
    if n == 4 {
        // Convex quads take the shorter diagonal, others the valid one.
        let d = |a: usize, b: usize| (0..3).map(|k| (p[a][k] - p[b][k]).powi(2)).sum::<f64>();
        let first = cross(0, 1, 2).min(cross(0, 2, 3));
        let second = cross(1, 2, 3).min(cross(1, 3, 0));
        let use_first = if first > 0.0 && second > 0.0 {
            d(0, 2) <= d(1, 3) * (1.0 + 1e-5)
        } else {
            first >= second
        };
        return Some(if use_first {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[1, 2, 3], [1, 3, 0]]
        });
    }
    let mut ring: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    while ring.len() > 3 {
        let m = ring.len();
        let at = |i: usize| ring[i % m];
        // The ear with the best shape, so fans of slivers are avoided.
        let mut best: Option<(f64, usize)> = None;
        for i in 0..m {
            let (a, b, c) = (at(i), at(i + 1), at(i + 2));
            let area = cross(a, b, c);
            if area <= 0.0 {
                continue;
            }
            let blocked = ring.iter().any(|&v| {
                v != a
                    && v != b
                    && v != c
                    && cross(a, b, v) >= 0.0
                    && cross(b, c, v) >= 0.0
                    && cross(c, a, v) >= 0.0
            });
            if blocked {
                continue;
            }
            let e = |x: usize, y: usize| (q[x][0] - q[y][0]).powi(2) + (q[x][1] - q[y][1]).powi(2);
            let shape = area / (e(a, b) + e(b, c) + e(c, a));
            if best.is_none_or(|b| shape > b.0 * (1.0 + 1e-6)) {
                best = Some((shape, (i + 1) % m));
            }
        }
        // No ear left (self-crossing outline): take corners as they come.
        let i = best.map_or(1, |b| b.1);
        out.push([ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]]);
        ring.remove(i);
    }
    out.push([ring[0], ring[1], ring[2]]);
    Some(out)
}

fn edge_set(
    geo: &GeoDetail,
    name: &str,
) -> Result<std::collections::BTreeSet<StableEdgeId>, UvChainError> {
    let g = geo
        .edge_groups
        .get(name)
        .ok_or_else(|| UvChainError::NoEdgeGroup(name.into()))?;
    Ok(g.iter_set_bits()
        .filter_map(|i| geo.edge_table.get(i))
        .map(|e| StableEdgeId::new(u64::from(e[0]), u64::from(e[1])))
        .collect())
}

fn write_seams(geo: &mut GeoDetail, name: &str, seams: &UvSeamGraph) {
    if geo.edge_table.is_empty() {
        geo.rebuild_edge_table();
    }
    let ids: Vec<usize> = seams
        .seams
        .iter()
        .map(|e| geo.intern_edge(e.a as u32, e.b as u32))
        .collect();
    let mut g = GeoGroup::new(GroupDomain::Edge, geo.edge_table.len());
    for i in ids {
        g.set(i, true);
    }
    geo.edge_groups.insert(name.into(), g);
}

/// Column of the wanted type; one of another type under that name goes.
fn fresh(
    geo: &mut GeoDetail,
    domain: AttrDomain,
    name: &str,
    kind: AttrType,
    rule: AttrInterpRule,
) {
    if geo
        .domain_attrs(domain)
        .get(name)
        .is_some_and(|c| c.kind() != kind)
    {
        geo.domain_attrs_mut(domain).remove(name);
    }
    geo.ensure_attr(domain, name, kind, rule);
}

fn write_charts(geo: &mut GeoDetail, src: &Source, face_chart: &[u32]) {
    fresh(
        geo,
        AttrDomain::Primitive,
        CHART_ATTR,
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    if let Some(AttrColumn::I32(c)) = geo.prim_attrs.get_mut(CHART_ATTR) {
        c.fill_constant(-1);
        for (t, p) in src.tri_poly.iter().enumerate() {
            c.set(src.polys[*p as usize].0 as usize, face_chart[t] as i32);
        }
    }
}

fn write_uv(geo: &mut GeoDetail, name: &str, uv: &[Option<[f32; 2]>]) {
    fresh(
        geo,
        AttrDomain::Vertex,
        name,
        AttrType::Vec2,
        AttrInterpRule::Lerp,
    );
    if let Some(AttrColumn::Vec2(c)) = geo.vertex_attrs.get_mut(name) {
        for (i, v) in uv.iter().enumerate() {
            c.set(i, v.unwrap_or([0.0; 2]));
        }
    }
}

fn write_report(geo: &mut GeoDetail, r: &UvReport) {
    let ints = [
        ("uv_charts", r.charts),
        ("uv_flipped", r.quality.flipped),
        ("uv_skipped", r.skipped.len() as u32),
        ("uv_unplaced", r.unplaced.len() as u32),
    ];
    for (name, v) in ints {
        fresh(
            geo,
            AttrDomain::Detail,
            name,
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        if let Some(AttrColumn::I32(c)) = geo.detail_attrs.get_mut(name) {
            c.set(0, v as i32);
        }
    }
    let floats = [
        ("uv_seam_length", r.seam_length_m),
        ("uv_overlap", r.quality.overlap),
        ("uv_good_area", r.quality.good_area_fraction),
        ("uv_stretch_max", r.quality.area_max),
        ("uv_fill", r.fill),
        ("uv_px_per_m", r.px_per_m),
    ];
    for (name, v) in floats {
        fresh(
            geo,
            AttrDomain::Detail,
            name,
            AttrType::F32,
            AttrInterpRule::CopyParent,
        );
        if let Some(AttrColumn::F32(c)) = geo.detail_attrs.get_mut(name) {
            c.set(0, v as f32);
        }
    }
}

fn uv_tris(corner: &[[f32; 2]]) -> Vec<[[f64; 2]; 3]> {
    corner
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]].map(|p| p.map(f64::from)))
        .collect()
}

/// Highest over lowest texel density of the charts in `keep`.
fn density_spread(
    world: &[[[f64; 3]; 3]],
    uv: &[[[f64; 2]; 3]],
    chart: &[u32],
    keep: &[bool],
) -> f64 {
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (t, c) in chart.iter().enumerate() {
        if keep[t] {
            let one = measure(&world[t..=t], &uv[t..=t]);
            let s = sums.entry(*c).or_default();
            s.0 += one.uv_area;
            s.1 += one.world_area;
        }
    }
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for (u, w) in sums.values() {
        if *w > 0.0 {
            lo = lo.min((u / w).sqrt());
            hi = hi.max((u / w).sqrt());
        }
    }
    if lo > 0.0 && lo.is_finite() {
        hi / lo
    } else {
        1.0
    }
}

fn find_seams(geo: &GeoDetail, src: &Source, n: &AutoSeamNode) -> Result<AutoSeams, UvChainError> {
    let p = &n.seams;
    if !(p.hard_angle_deg >= 0.0) || !(p.curvature_budget >= 0.0) || !(p.min_good_area >= 0.0) {
        return Err(UvChainError::BadSetting(
            "hard_angle_deg, curvature_budget and min_good_area must be 0 or more",
        ));
    }
    let set = |g: &Option<String>| {
        g.as_ref()
            .map_or(Ok(Default::default()), |g| edge_set(geo, g))
    };
    let want = SeamConstraints {
        must_cut: set(&n.must_cut)?,
        never_cut: set(&n.never_cut)?,
        visibility: match &n.visibility_attr {
            None => Vec::new(),
            Some(a) => match geo.point_attrs.get(a) {
                Some(AttrColumn::F32(c)) => c.to_vec(),
                _ => return Err(UvChainError::NoVisibility(a.clone())),
            },
        },
    };
    Ok(propose_seams(
        &src.mesh,
        &src.tri_poly,
        &want,
        p,
        &UvFlattenOptions::isometric(),
    )?)
}

fn seam_report(src: &Source, s: &AutoSeams) -> UvReport {
    let world = src.world();
    let mut r = flat_report(src, &world, &s.flat);
    r.seam_length_m = s.seam_length_m;
    r.recut = s.recut;
    r.never_cut_broken = s.never_cut_broken;
    r
}

/// Quality of charts that are not placed yet.
fn flat_report(src: &Source, world: &[[[f64; 3]; 3]], flat: &UvFlattenResult) -> UvReport {
    let spread = spread_charts(flat);
    let uv = uv_tris(&spread);
    UvReport {
        charts: flat.charts.charts.len() as u32,
        quality: measure(world, &uv),
        density_spread: density_spread(world, &uv, &flat.face_chart, &vec![true; uv.len()]),
        skipped: src.skipped.clone(),
        ..UvReport::default()
    }
}

/// Chart UVs in metres, side by side along U so that they do not overlap.
/// Pinned charts keep their place.
fn spread_charts(flat: &UvFlattenResult) -> Vec<[f32; 2]> {
    let mut at = 0.0f32;
    let mut shift: BTreeMap<u32, f32> = BTreeMap::new();
    for c in &flat.charts.charts {
        let (lo, hi) = c.bounds_m();
        shift.insert(c.id, at - lo[0]);
        at += (hi[0] - lo[0]) * 1.05;
    }
    flat.corner_uvs_m
        .iter()
        .enumerate()
        .map(|(i, uv)| [uv[0] + shift[&flat.face_chart[i / 3]], uv[1]])
        .collect()
}

/// `AutoSeam`: writes the seam edge group and `uv_chart`.
pub fn auto_seam(geo: &mut GeoDetail, n: &AutoSeamNode) -> Result<UvReport, UvChainError> {
    let src = Source::new(geo);
    if src.is_empty() {
        let r = UvReport {
            skipped: src.skipped,
            ..UvReport::default()
        };
        write_report(geo, &r);
        return Ok(r);
    }
    let s = find_seams(geo, &src, n)?;
    let r = seam_report(&src, &s);
    write_seams(geo, &n.seam_group, &s.graph);
    write_charts(geo, &src, &s.flat.face_chart);
    write_report(geo, &r);
    Ok(r)
}

/// `UvFlatten`: cuts at the seam group and writes `uv0` in metres.
pub fn uv_flatten(geo: &mut GeoDetail, n: &UvFlattenNode) -> Result<UvReport, UvChainError> {
    let src = Source::new(geo);
    if src.is_empty() {
        let r = UvReport {
            skipped: src.skipped,
            ..UvReport::default()
        };
        write_report(geo, &r);
        return Ok(r);
    }
    let mut graph = UvSeamGraph {
        seams: edge_set(geo, &n.seam_group)?,
        pins: Vec::new(),
    };
    for pin in &n.pins {
        let face = match pin.prim {
            None => None,
            Some(p) => Some(
                src.tri_poly
                    .iter()
                    .zip(&src.mesh.triangles)
                    .position(|(q, t)| src.polys[*q as usize].0 == p && t.contains(&pin.point))
                    .ok_or(UvChainError::BadPin(p))? as u64,
            ),
        };
        graph.pins.push(UvPin {
            point: u64::from(pin.point),
            uv_m: pin.uv_m,
            face,
        });
    }
    let flat = flatten_seam_graph(&src.mesh, &graph, None, &n.options)?;
    let world = src.world();
    let mut r = flat_report(&src, &world, &flat);
    let mut two = HashMap::new();
    for t in &src.mesh.triangles {
        for k in 0..3 {
            let e = StableEdgeId::new(u64::from(t[k]), u64::from(t[(k + 1) % 3]));
            *two.entry(e).or_insert(0u32) += 1;
        }
    }
    for e in &graph.seams {
        if two.get(e) == Some(&2) {
            let p = |v: u64| geo.point_position(v as usize);
            r.seam_length_m += f64::from(p(e.a).distance(p(e.b)));
        }
    }
    let corner = if n.pins.is_empty() {
        spread_charts(&flat)
    } else {
        flat.corner_uvs_m.clone()
    };
    let uv = src.to_vertices(geo, &corner);
    write_uv(geo, "uv0", &uv);
    write_charts(geo, &src, &flat.face_chart);
    write_report(geo, &r);
    Ok(r)
}

/// `UvLayout`: places the charts of `uv0` on the map.
pub fn uv_layout(geo: &mut GeoDetail, n: &UvLayoutNode) -> Result<UvReport, UvChainError> {
    let src = Source::new(geo);
    let Some(AttrColumn::Vec2(uv0)) = geo.vertex_attrs.get("uv0") else {
        return Err(UvChainError::NoUvs);
    };
    let corner: Vec<[f32; 2]> = src
        .tri_vertex
        .iter()
        .flatten()
        .map(|v| uv0.get_or_default(*v as usize))
        .map(|p| {
            if p[0].is_finite() && p[1].is_finite() {
                p
            } else {
                [0.0; 2]
            }
        })
        .collect();
    if !src.is_empty() && corner.iter().all(|p| *p == corner[0]) {
        return Err(UvChainError::NoUvs);
    }
    let face_chart = charts_of(geo, &src, &corner);
    let r = place(geo, &src, corner, &face_chart, n)?;
    write_charts(geo, &src, &face_chart);
    write_report(geo, &r);
    Ok(r)
}

/// `AutoUv` with charts: seams, flatten and layout in one call.
pub fn auto_uv(geo: &mut GeoDetail, p: &AutoUvCharts) -> Result<UvReport, UvChainError> {
    let mut clock = crate::phase_clock::Phases::start("auto uv");
    let src = Source::new(geo);
    if src.is_empty() {
        let r = UvReport {
            skipped: src.skipped,
            ..UvReport::default()
        };
        write_report(geo, &r);
        return Ok(r);
    }
    clock.lap("read");
    let node = AutoSeamNode {
        seams: p.seams.clone(),
        ..AutoSeamNode::default()
    };
    let s = find_seams(geo, &src, &node)?;
    clock.lap("seams");
    let mut r = place(
        geo,
        &src,
        s.flat.corner_uvs_m.clone(),
        &s.flat.face_chart,
        &p.layout,
    )?;
    clock.lap("place");
    r.seam_length_m = s.seam_length_m;
    r.recut = s.recut;
    write_seams(geo, SEAM_GROUP, &s.graph);
    write_charts(geo, &src, &s.flat.face_chart);
    write_report(geo, &r);
    clock.lap("write");
    Ok(r)
}

/// Chart per triangle: `uv_chart` if the geometry has it, else the faces that
/// share an edge with equal UVs.
fn charts_of(geo: &GeoDetail, src: &Source, corner: &[[f32; 2]]) -> Vec<u32> {
    if let Some(AttrColumn::I32(c)) = geo.prim_attrs.get(CHART_ATTR) {
        let ids: Vec<i32> = src
            .tri_poly
            .iter()
            .map(|p| c.get_or_default(src.polys[*p as usize].0 as usize))
            .collect();
        if ids.iter().all(|i| *i >= 0) {
            return ids.into_iter().map(|i| i as u32).collect();
        }
    }
    let n = src.mesh.triangles.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn root(p: &mut [u32], mut x: usize) -> usize {
        while p[x] as usize != x {
            p[x] = p[p[x] as usize];
            x = p[x] as usize;
        }
        x
    }
    let mut first: HashMap<(u32, [u32; 2], u32, [u32; 2]), usize> = HashMap::new();
    for (t, tri) in src.mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let l = (k + 1) % 3;
            let a = (tri[k], corner[3 * t + k].map(f32::to_bits));
            let b = (tri[l], corner[3 * t + l].map(f32::to_bits));
            let (a, b) = if a.0 < b.0 { (a, b) } else { (b, a) };
            let o = *first.entry((a.0, a.1, b.0, b.1)).or_insert(t);
            let (x, y) = (root(&mut parent, o), root(&mut parent, t));
            parent[x.max(y)] = x.min(y) as u32;
        }
    }
    let mut ids: BTreeMap<usize, u32> = BTreeMap::new();
    (0..n)
        .map(|t| {
            let r = root(&mut parent, t);
            let next = ids.len() as u32;
            *ids.entry(r).or_insert(next)
        })
        .collect()
}

/// Packs charts given in metres and writes `uv0`, `uv1` and the group of
/// faces without a place.
fn place(
    geo: &mut GeoDetail,
    src: &Source,
    mut corner: Vec<[f32; 2]>,
    face_chart: &[u32],
    n: &UvLayoutNode,
) -> Result<UvReport, UvChainError> {
    if n.map_px == 0 || n.map_px > 65_536 || n.pages == 0 || n.pages > 100 {
        return Err(UvChainError::BadSetting(
            "map_px must be in 1..=65536 and pages in 1..=100",
        ));
    }
    if n.rotations == 0 || n.rotations > 64 {
        return Err(UvChainError::BadSetting("rotations must be in 1..=64"));
    }
    if n.gap_px.max(n.border_px) >= n.map_px / 2 {
        return Err(UvChainError::BadSetting(
            "gap_px and border_px must be under half of map_px",
        ));
    }
    if n.px_per_m.is_some_and(|d| !(d.is_finite() && d > 0.0)) {
        return Err(UvChainError::BadSetting("px_per_m must be above 0"));
    }
    let world = src.world();
    let mut members: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (t, c) in face_chart.iter().enumerate() {
        members.entry(*c).or_default().push(t);
    }
    if n.equal_density {
        for tris in members.values() {
            let w: Vec<_> = tris.iter().map(|t| world[*t]).collect();
            let u: Vec<_> = tris
                .iter()
                .map(|t| [0, 1, 2].map(|k| corner[3 * t + k].map(f64::from)))
                .collect();
            let area = |u: &[[[f64; 2]; 3]]| crate::uv_quality::measure_areas(&w, u);
            let (wa, ua) = area(&u);
            let s = if ua > 0.0 {
                (wa / ua).sqrt() as f32
            } else {
                1.0
            };
            if (s - 1.0).abs() > 1e-5 {
                for t in tris {
                    for c in &mut corner[3 * t..3 * t + 3] {
                        *c = [c[0] * s, c[1] * s];
                    }
                }
            }
        }
    }
    let stacked = if n.stack {
        find_stacks(geo, src, &corner, &members)
    } else {
        Vec::new()
    };
    let users: BTreeMap<u32, usize> = stacked
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0.chart, i))
        .collect();
    let placed: Vec<u32> = members
        .keys()
        .copied()
        .filter(|c| !users.contains_key(c))
        .collect();
    let mut clock = crate::phase_clock::Phases::start("place");
    let mut out = vec![[0.0f32; 2]; corner.len()];
    let mut unplaced = Vec::new();
    let res = f64::from(n.map_px);
    let px_per_m;
    match n.method {
        UvPackMethod::Shapes => {
            let charts: Vec<PackChart> = placed
                .iter()
                .map(|c| PackChart {
                    tris: members[c]
                        .iter()
                        .map(|t| [0, 1, 2].map(|k| corner[3 * t + k].map(f64::from)))
                        .collect(),
                })
                .collect();
            let p = pack(
                &charts,
                &PackRequest {
                    resolution: n.map_px,
                    gap_px: n.gap_px,
                    border_px: n.border_px,
                    rotations: n.rotations,
                    pages: n.pages,
                    px_per_m: n.px_per_m,
                },
            )
            .ok_or(UvChainError::DoesNotFit {
                charts: charts.len(),
                gap_px: n.gap_px,
                map_px: n.map_px,
            })?;
            px_per_m = p.px_per_m;
            for (c, spot) in placed.iter().zip(&p.spots) {
                let Some(spot) = spot else {
                    unplaced.push(*c);
                    continue;
                };
                for t in &members[c] {
                    for i in 3 * t..3 * t + 3 {
                        out[i] = to_uv(spot, corner[i], p.px_per_m, res);
                    }
                }
            }
        }
        UvPackMethod::Boxes => {
            let Some(d) = n.px_per_m else {
                return Err(UvChainError::BadSetting(
                    "packing by boxes needs px_per_m; set it or use method `shapes`",
                ));
            };
            px_per_m = d;
            let flat = box_input(src, &corner, face_chart, &members, &placed);
            let spec = UvPackSpec {
                resolution: n.map_px,
                margin_px: n.gap_px.div_ceil(2).max(n.border_px),
                target_density_px_per_m: d,
                tile_grid: [n.pages.min(10) as u16, n.pages.div_ceil(10) as u16],
                ..UvPackSpec::default()
            };
            let l = layout_charts(&flat.0, &spec, None)?;
            for (i, t) in flat.1.iter().enumerate() {
                out[3 * t..3 * t + 3].copy_from_slice(&l.corner_uvs[3 * i..3 * i + 3]);
            }
        }
    }
    clock.lap("pack");
    // Stacked charts copy the corners of their twin, polygon by polygon.
    let mut uv = src.to_vertices(geo, &out);
    for (s, pairs) in &stacked {
        if unplaced.contains(&s.onto) {
            unplaced.push(s.chart);
        }
        for (v, w) in pairs {
            uv[*v as usize] = uv[*w as usize];
        }
    }
    unplaced.sort_unstable();
    let keep: Vec<bool> = face_chart
        .iter()
        .map(|c| !users.contains_key(c) && !unplaced.contains(c))
        .collect();
    let pick = |v: &[[[f64; 2]; 3]]| -> Vec<[[f64; 2]; 3]> {
        v.iter().zip(&keep).filter(|k| *k.1).map(|k| *k.0).collect()
    };
    let all = uv_tris(&out);
    let shown: Vec<_> = world
        .iter()
        .zip(&keep)
        .filter(|k| *k.1)
        .map(|k| *k.0)
        .collect();
    let quality = measure(&shown, &pick(&all));
    clock.lap("quality");
    let r = UvReport {
        charts: members.len() as u32,
        fill: quality.uv_area / f64::from(n.pages),
        density_spread: density_spread(&world, &all, face_chart, &keep),
        quality,
        px_per_m,
        stacked: stacked.into_iter().map(|s| s.0).collect(),
        unplaced,
        skipped: src.skipped.clone(),
        ..UvReport::default()
    };
    write_uv(geo, "uv0", &uv);
    write_uv(geo, "uv1", &uv);
    let mut g = GeoGroup::new(GroupDomain::Prim, geo.prim_count);
    for (t, c) in face_chart.iter().enumerate() {
        if r.unplaced.binary_search(c).is_ok() {
            g.set(src.polys[src.tri_poly[t] as usize].0 as usize, true);
        }
    }
    if r.unplaced.is_empty() {
        geo.prim_groups.remove(UNPLACED_GROUP);
    } else {
        geo.prim_groups.insert(UNPLACED_GROUP.into(), g);
    }
    Ok(r)
}

fn to_uv(s: &Spot, p: [f32; 2], px_per_m: f64, res: f64) -> [f32; 2] {
    let q = s.apply(p.map(f64::from), px_per_m);
    [
        (f64::from(s.page % 10) + q[0] / res) as f32,
        (f64::from(s.page / 10) + q[1] / res) as f32,
    ]
}

/// The placed charts as input of [`layout_charts`], and their triangles.
fn box_input(
    src: &Source,
    corner: &[[f32; 2]],
    face_chart: &[u32],
    members: &BTreeMap<u32, Vec<usize>>,
    placed: &[u32],
) -> (UvFlattenResult, Vec<usize>) {
    let world = src.world();
    let mut tris = Vec::new();
    let mut charts = Vec::new();
    for c in placed {
        let t = &members[c];
        tris.extend(t.iter().copied());
        let uv: Vec<[f32; 2]> = t
            .iter()
            .flat_map(|t| corner[3 * t..3 * t + 3].to_vec())
            .collect();
        let w: Vec<_> = t.iter().map(|t| world[*t]).collect();
        let (wa, ua) = crate::uv_quality::measure_areas(&w, &uv_tris(&uv));
        charts.push(UvChart {
            id: *c,
            faces: t.iter().map(|t| *t as u64).collect(),
            corner_uvs_m: uv,
            content_digest: 0,
            distortion: ChartDistortion {
                world_area_m2: wa as f32,
                uv_area_m2: ua as f32,
                ..ChartDistortion::default()
            },
            solver_islands: 1,
            pin_residual_m: 0.0,
            provenance: ChartProvenance::Solved,
        });
    }
    let flat = UvFlattenResult {
        face_chart: tris.iter().map(|t| face_chart[*t]).collect(),
        corner_uvs_m: tris
            .iter()
            .flat_map(|t| corner[3 * t..3 * t + 3].to_vec())
            .collect(),
        charts: UvChartSet {
            next_id: placed.iter().max().map_or(0, |m| m + 1),
            charts,
        },
        solved: Vec::new(),
        reused: Vec::new(),
        events: Vec::new(),
        stale_seams: Vec::new(),
        non_manifold_edges: Vec::new(),
    };
    (flat, tris)
}

type Stack = (UvStacked, Vec<(u32, u32)>);

/// Charts with the same faces in the same order as an earlier chart, with the
/// vertex pairs `(user, source)`. Copies made by a graph keep that order.
fn find_stacks(
    geo: &GeoDetail,
    src: &Source,
    corner: &[[f32; 2]],
    members: &BTreeMap<u32, Vec<usize>>,
) -> Vec<Stack> {
    let uv = src.to_vertices(geo, corner);
    let faces: BTreeMap<u32, Vec<(u32, u32)>> = members
        .iter()
        .map(|(c, tris)| {
            let mut p: Vec<u32> = tris.iter().map(|t| src.tri_poly[*t]).collect();
            p.dedup();
            let ring = |p: u32| (src.polys[p as usize].1, src.polys[p as usize].2);
            (*c, p.into_iter().map(ring).collect())
        })
        .collect();
    let dist = |a: u32, b: u32| {
        let p = |v: u32| geo.point_position(geo.vertex_point_ref(v as usize) as usize);
        p(a).distance(p(b))
    };
    let mut leaders: HashMap<Vec<u32>, Vec<u32>> = HashMap::new();
    let mut out = Vec::new();
    for (c, rings) in &faces {
        let key: Vec<u32> = rings.iter().map(|r| r.1).collect();
        let list = leaders.entry(key).or_default();
        let mut found = None;
        'leader: for lead in list.iter() {
            let theirs = &faces[lead];
            // Same order; reversed; reversed but starting at the same corner.
            'way: for way in 0..3u32 {
                let mut pairs = Vec::new();
                for (&(s, m), &(t, _)) in rings.iter().zip(theirs) {
                    let to = |i: u32| match way {
                        0 => t + i % m,
                        1 => t + (2 * m - 1 - i) % m,
                        _ => t + (2 * m - i) % m,
                    };
                    for i in 0..m {
                        for step in 1..=2 {
                            let (a, b) = (
                                dist(s + i, s + (i + step) % m),
                                dist(to(i), to((i + step) % m)),
                            );
                            if (a - b).abs() > 1e-4 * a.max(b) {
                                continue 'way;
                            }
                        }
                        pairs.push((s + i, to(i)));
                    }
                }
                // Corners that were one UV point must stay one.
                let mut map: HashMap<(u32, [u32; 2]), [f32; 2]> = HashMap::new();
                for (v, w) in &pairs {
                    let (Some(a), Some(b)) = (uv[*v as usize], uv[*w as usize]) else {
                        continue;
                    };
                    let key = (geo.vertex_point_ref(*v as usize), a.map(f32::to_bits));
                    if *map.entry(key).or_insert(b) != b {
                        continue 'way;
                    }
                }
                found = Some((
                    UvStacked {
                        chart: *c,
                        onto: *lead,
                        mirrored: way > 0,
                    },
                    pairs,
                ));
                break 'leader;
            }
        }
        match found {
            Some(f) => out.push(f),
            None => list.push(*c),
        }
    }
    out
}
