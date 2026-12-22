#![forbid(unsafe_code)]
//! UV seam graph with persistent charts over the pinned `foil-core` solver.
//!
//! [`crate::uv_atlas`] unwraps a whole mesh in one call and reports
//! diagnostic island ids that change whenever anything changes. This module
//! is the iterative-authoring layer on top of the same solver:
//!
//! * **Seams and pins are data**, keyed by stable point / face ids that the
//!   caller keeps across recooks ([`UvSeamGraph`]). A seam is an undirected
//!   pair of stable point ids ([`StableEdgeId`]), so it survives re-indexing.
//! * **Charts are the connected components** of faces across non-seam
//!   manifold edges. Chart ids are persistent: a recook matches the new
//!   components to the previous [`UvChartSet`] by face-id overlap. A chart
//!   that splits keeps its id on the larger piece and reports
//!   [`ChartEvent::Split`]; merges, creations and removals are reported too.
//! * **Local re-solve:** each chart has a content digest (its faces, their
//!   points and positions, its seams and pins, the solver options). A chart
//!   whose id and digest are unchanged reuses its previous chart-space UVs
//!   bit-for-bit; only touched charts go back to foil.
//! * **Chart space is metres.** foil's per-chart output is rescaled so the
//!   chart's UV area equals its world area; texel density is then a pure
//!   layout decision ([`crate::uv_layout`]).
//! * **Pins** hold a point at a chart-space position: one pin translates the
//!   chart, two or more fit a rigid rotation + translation (no scale, so
//!   density is preserved) and report the residual.
//! * **Per-chart distortion:** angle (singular-value ratio) and area
//!   distortion percentiles, flipped faces and signed-area consistency.
//!
//! foil remains the flattening solver; every chart is solved as one locked
//! face group so foil does not re-segment it. If foil still has to cut a
//! chart (for example a closed surface with no seam), the report says so in
//! [`UvChart::solver_islands`] instead of hiding it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use foil_core::{MeshInput, UnwrapConfig, unwrap_and_pack};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Undirected edge between two stable point ids, stored with `a <= b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StableEdgeId {
    pub a: u64,
    pub b: u64,
}

impl StableEdgeId {
    pub fn new(p: u64, q: u64) -> Self {
        Self {
            a: p.min(q),
            b: p.max(q),
        }
    }
}

/// Triangle mesh with caller-owned stable ids.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvSeamMesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// One stable id per position (unique).
    pub point_ids: Vec<u64>,
    /// One stable id per triangle (unique).
    pub face_ids: Vec<u64>,
}

impl UvSeamMesh {
    /// Mesh whose stable ids are its indices (handy for fixtures).
    pub fn with_index_ids(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        let point_ids = (0..positions.len() as u64).collect();
        let face_ids = (0..triangles.len() as u64).collect();
        Self {
            positions,
            triangles,
            point_ids,
            face_ids,
        }
    }
}

/// Holds `point` at `uv_m` (chart-space metres) in the chart containing it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvPin {
    pub point: u64,
    pub uv_m: [f32; 2],
    /// Disambiguates a point on a seam (shared by several charts): the pin
    /// applies to the chart containing this face.
    #[serde(default)]
    pub face: Option<u64>,
}

/// Authored seams and pins.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvSeamGraph {
    pub seams: BTreeSet<StableEdgeId>,
    pub pins: Vec<UvPin>,
}

impl UvSeamGraph {
    pub fn add_seam(&mut self, p: u64, q: u64) {
        self.seams.insert(StableEdgeId::new(p, q));
    }
}

/// Which solver flattens a chart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvChartSolver {
    /// foil: angle preserving, cuts a chart itself when it has to.
    #[default]
    Conformal,
    /// [`crate::uv_isometric`]: exact on developable charts, else least
    /// stretch without flips. Falls back to foil for a chart that is not a
    /// disc (see [`UvChart::solver_islands`]).
    Isometric,
}

/// Solver controls for per-chart solves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvFlattenOptions {
    pub sd_limit: f64,
    pub rays_per_edge: u32,
    pub max_split_depth: u32,
    pub fast_mode: bool,
    pub solver: UvChartSolver,
    /// Descent steps of the isometric solver.
    pub iterations: u32,
}

impl Default for UvFlattenOptions {
    fn default() -> Self {
        Self {
            sd_limit: 4.2,
            rays_per_edge: 8,
            max_split_depth: 4,
            fast_mode: true,
            solver: UvChartSolver::Conformal,
            iterations: 20,
        }
    }
}

impl UvFlattenOptions {
    /// Least-stretch solving, the choice of the graph nodes.
    pub fn isometric() -> Self {
        Self {
            solver: UvChartSolver::Isometric,
            ..Self::default()
        }
    }
}

/// Per-chart distortion summary. `angle_*` is `sigma_max / sigma_min` of the
/// 3D -> UV map (1 = conformal); `area_*` is `max(r, 1/r)` of the per-face
/// area ratio relative to the chart's mean (1 = equiareal).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChartDistortion {
    pub angle_p50: f32,
    pub angle_p95: f32,
    pub angle_max: f32,
    pub area_p95: f32,
    pub area_max: f32,
    pub flipped_faces: u32,
    /// Every face has the same UV winding sign.
    pub signed_area_consistent: bool,
    pub world_area_m2: f32,
    pub uv_area_m2: f32,
}

/// Where a chart's current UVs came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartProvenance {
    /// foil solved this chart in this cook.
    Solved,
    /// Reused bit-identically from the previous chart set.
    Reused,
}

/// One persistent chart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvChart {
    pub id: u32,
    /// Stable face ids, ascending.
    pub faces: Vec<u64>,
    /// Chart-space UVs in metres, 3 per face in `faces` order and in each
    /// triangle's corner order.
    pub corner_uvs_m: Vec<[f32; 2]>,
    pub content_digest: u64,
    pub distortion: ChartDistortion,
    /// UV islands foil produced for this chart (1 unless foil had to cut).
    pub solver_islands: u32,
    /// Largest distance between a pin and its target after the rigid fit.
    pub pin_residual_m: f32,
    pub provenance: ChartProvenance,
}

impl UvChart {
    /// Chart-space bounding box `(min, max)` in metres.
    pub fn bounds_m(&self) -> ([f32; 2], [f32; 2]) {
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for uv in &self.corner_uvs_m {
            for k in 0..2 {
                lo[k] = lo[k].min(uv[k]);
                hi[k] = hi[k].max(uv[k]);
            }
        }
        (lo, hi)
    }
}

/// Identity events between two cooks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartEvent {
    Created {
        id: u32,
    },
    /// `from` lost faces to the new chart `into`.
    Split {
        from: u32,
        into: u32,
    },
    /// `from` no longer exists; its faces now belong to `into`.
    Merged {
        from: u32,
        into: u32,
    },
    Removed {
        id: u32,
    },
}

/// The persistent chart set, input to the next recook.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvChartSet {
    /// Ascending by id.
    pub charts: Vec<UvChart>,
    pub next_id: u32,
}

impl UvChartSet {
    pub fn chart(&self, id: u32) -> Option<&UvChart> {
        self.charts.iter().find(|c| c.id == id)
    }
}

/// Result of [`flatten_seam_graph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvFlattenResult {
    pub charts: UvChartSet,
    /// Persistent chart id per input triangle.
    pub face_chart: Vec<u32>,
    /// Chart-space UV (metres) per input triangle corner.
    pub corner_uvs_m: Vec<[f32; 2]>,
    pub solved: Vec<u32>,
    pub reused: Vec<u32>,
    pub events: Vec<ChartEvent>,
    /// Seams that name no edge of the current mesh (kept, not an error).
    pub stale_seams: Vec<StableEdgeId>,
    /// Edges with more than two faces; treated as seams.
    pub non_manifold_edges: Vec<StableEdgeId>,
}

impl UvFlattenResult {
    /// Gate helper: largest angle-distortion p95 over all charts.
    pub fn worst_angle_p95(&self) -> f32 {
        self.charts
            .charts
            .iter()
            .map(|c| c.distortion.angle_p95)
            .fold(1.0, f32::max)
    }
}

/// Typed failures.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum UvSeamError {
    #[error("mesh is empty or its id arrays do not match positions/triangles")]
    BadMesh,
    #[error("duplicate stable {what} id {id}")]
    DuplicateId { what: &'static str, id: u64 },
    #[error("triangle {triangle} references vertex {vertex} outside the mesh")]
    IndexOutOfBounds { triangle: usize, vertex: u32 },
    #[error("position {vertex} is not finite")]
    NonFinite { vertex: usize },
    #[error("pin on point {point} names no point of the mesh")]
    UnknownPinPoint { point: u64 },
    #[error("pin on point {point} is ambiguous: it lies in charts {charts:?}; set `face`")]
    AmbiguousPin { point: u64, charts: Vec<u32> },
    #[error("pin on point {point} names face {face}, which does not contain that point")]
    PinFaceMismatch { point: u64, face: u64 },
    #[error("foil failed on chart {chart}: {detail}")]
    Solver { chart: u32, detail: String },
}

/// Cooks the seam graph into persistent charts, re-solving only charts whose
/// content changed relative to `previous`.
pub fn flatten_seam_graph(
    mesh: &UvSeamMesh,
    graph: &UvSeamGraph,
    previous: Option<&UvChartSet>,
    options: &UvFlattenOptions,
) -> Result<UvFlattenResult, UvSeamError> {
    let mut clock = crate::phase_clock::Phases::start("flatten");
    validate_mesh(mesh)?;
    let tri_count = mesh.triangles.len();

    // Edge -> faces adjacency by stable ids.
    let (edges, stale_seams) = EdgeTable::new(mesh, &graph.seams);
    let non_manifold_edges: Vec<StableEdgeId> = (0..edges.ids.len())
        .filter(|e| edges.faces_of(*e).len() > 2)
        .map(|e| edges.ids[e])
        .collect();

    // Components across non-seam manifold edges.
    let mut uf = UnionFind::new(tri_count);
    for e in 0..edges.ids.len() {
        if let ([a, b], false) = (edges.faces_of(e), edges.seam[e]) {
            uf.union(*a as usize, *b as usize);
        }
    }
    // A component is named by its first face, so they come in the order of their names.
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut comp_of = vec![usize::MAX; tri_count];
    for f in 0..tri_count {
        let root = uf.find(f);
        if comp_of[root] == usize::MAX {
            comp_of[root] = comps.len();
            comps.push(Vec::new());
        }
        comps[comp_of[root]].push(f);
    }
    // Each component's face list sorted by stable face id.
    let mut components: Vec<Vec<usize>> = comps
        .into_iter()
        .map(|mut fs| {
            fs.sort_by_key(|&f| mesh.face_ids[f]);
            fs
        })
        .collect();
    components.sort_by_key(|fs| mesh.face_ids[fs[0]]);

    clock.lap("components");
    // Persistent identity.
    let (ids, mut next_id, events) = assign_ids(mesh, &components, previous);

    let mut face_chart = vec![0u32; tri_count];
    for (ci, fs) in components.iter().enumerate() {
        for &f in fs {
            face_chart[f] = ids[ci];
        }
    }

    // Pins resolved to charts.
    let point_index = IdIndex::new(&mesh.point_ids);
    let face_index = IdIndex::new(if graph.pins.is_empty() {
        &[]
    } else {
        &mesh.face_ids
    });
    let mut point_charts: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let ask = graph.pins.iter().any(|p| p.face.is_none());
    for (f, tri) in mesh.triangles.iter().enumerate().filter(|_| ask) {
        for &v in tri {
            point_charts
                .entry(v as usize)
                .or_default()
                .insert(face_chart[f]);
        }
    }
    let mut chart_pins: BTreeMap<u32, Vec<(usize, [f32; 2])>> = BTreeMap::new();
    for pin in &graph.pins {
        let v = point_index
            .get(pin.point)
            .ok_or(UvSeamError::UnknownPinPoint { point: pin.point })?;
        let chart = match pin.face {
            Some(face) => {
                let f = face_index.get(face).ok_or(UvSeamError::PinFaceMismatch {
                    point: pin.point,
                    face,
                })?;
                if !mesh.triangles[f].contains(&(v as u32)) {
                    return Err(UvSeamError::PinFaceMismatch {
                        point: pin.point,
                        face,
                    });
                }
                face_chart[f]
            }
            None => {
                let charts = point_charts.get(&v).cloned().unwrap_or_default();
                if charts.len() != 1 {
                    return Err(UvSeamError::AmbiguousPin {
                        point: pin.point,
                        charts: charts.into_iter().collect(),
                    });
                }
                *charts.iter().next().unwrap_or(&0)
            }
        };
        chart_pins.entry(chart).or_default().push((v, pin.uv_m));
    }

    clock.lap("ids and pins");
    let opt_digest = options_digest(options);
    let mut charts = Vec::with_capacity(components.len());
    let mut solved = Vec::new();
    let mut reused = Vec::new();
    let mut jobs = Vec::new();
    let pins_of = |ci: usize| {
        chart_pins
            .get(&ids[ci])
            .map(Vec::as_slice)
            .unwrap_or_default()
    };
    let described: Vec<(Vec<StableEdgeId>, u64)> = components
        .par_iter()
        .enumerate()
        .map(|(ci, fs)| {
            let seams = chart_internal_seams(fs, &edges, &face_chart);
            let digest = chart_digest(mesh, fs, &seams, pins_of(ci), opt_digest);
            (seams, digest)
        })
        .collect();
    for ((ci, fs), (internal_seams, digest)) in components.iter().enumerate().zip(described) {
        let id = ids[ci];
        let pins = pins_of(ci);
        if let Some(prev) = previous.and_then(|p| p.chart(id))
            && prev.content_digest == digest
        {
            let mut c = prev.clone();
            c.provenance = ChartProvenance::Reused;
            reused.push(id);
            charts.push(c);
            continue;
        }
        solved.push(id);
        jobs.push((id, fs, internal_seams, pins, digest));
    }
    clock.lap("digests");
    // Charts are independent; collecting keeps the order, so the result does
    // not depend on the thread count.
    let fresh: Vec<Result<UvChart, UvSeamError>> = jobs
        .par_iter()
        .map(|(id, fs, seams, pins, digest)| {
            solve_chart(mesh, *id, fs, seams, pins, &point_index, options, *digest)
        })
        .collect();
    clock.lap("solve");
    for chart in fresh {
        charts.push(chart?);
    }
    charts.sort_by_key(|c| c.id);
    next_id = next_id.max(charts.iter().map(|c| c.id + 1).max().unwrap_or(0));

    // Scatter chart UVs back to input order.
    let mut corner_uvs_m = vec![[0.0f32; 2]; tri_count * 3];
    let chart_by_id: BTreeMap<u32, &UvChart> = charts.iter().map(|c| (c.id, c)).collect();
    for (ci, fs) in components.iter().enumerate() {
        let chart = chart_by_id[&ids[ci]];
        for (k, &f) in fs.iter().enumerate() {
            corner_uvs_m[3 * f..3 * f + 3].copy_from_slice(&chart.corner_uvs_m[3 * k..3 * k + 3]);
        }
    }

    Ok(UvFlattenResult {
        charts: UvChartSet { charts, next_id },
        face_chart,
        corner_uvs_m,
        solved,
        reused,
        events,
        stale_seams,
        non_manifold_edges,
    })
}

fn validate_mesh(mesh: &UvSeamMesh) -> Result<(), UvSeamError> {
    if mesh.positions.is_empty()
        || mesh.triangles.is_empty()
        || mesh.point_ids.len() != mesh.positions.len()
        || mesh.face_ids.len() != mesh.triangles.len()
    {
        return Err(UvSeamError::BadMesh);
    }
    for (what, ids) in [("point", &mesh.point_ids), ("face", &mesh.face_ids)] {
        // Ids that only rise cannot repeat.
        if ids.is_sorted_by(|a, b| a < b) {
            continue;
        }
        let mut seen = HashSet::with_capacity(ids.len());
        if let Some(&id) = ids.iter().find(|id| !seen.insert(**id)) {
            return Err(UvSeamError::DuplicateId { what, id });
        }
    }
    for (i, p) in mesh.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(UvSeamError::NonFinite { vertex: i });
        }
    }
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for &v in tri {
            if v as usize >= mesh.positions.len() {
                return Err(UvSeamError::IndexOutOfBounds {
                    triangle: t,
                    vertex: v,
                });
            }
        }
    }
    Ok(())
}

/// Matches components to previous charts by face-id overlap.
fn assign_ids(
    mesh: &UvSeamMesh,
    components: &[Vec<usize>],
    previous: Option<&UvChartSet>,
) -> (Vec<u32>, u32, Vec<ChartEvent>) {
    let mut events = Vec::new();
    let mut ids = vec![u32::MAX; components.len()];
    let mut next_id = previous.map_or(0, |p| p.next_id);
    // Previous chart of every face, by face id. A chart later in the list wins.
    let mut before: Vec<(u64, usize, u32)> = previous
        .map(|p| {
            p.charts
                .iter()
                .enumerate()
                .flat_map(|(k, c)| c.faces.iter().map(move |&f| (f, k, c.id)))
                .collect()
        })
        .unwrap_or_default();
    before.par_sort_unstable();
    let chart_before = |f: u64| {
        let end = before.partition_point(|b| b.0 <= f);
        let b = before.get(end.wrapping_sub(1))?;
        (b.0 == f).then_some(b.2)
    };
    // ((component, prev id), shared faces)
    let mut pairs: Vec<((usize, u32), usize)> = components
        .par_iter()
        .enumerate()
        .flat_map_iter(|(ci, fs)| {
            let mut was: Vec<u32> = if before.is_empty() {
                Vec::new()
            } else {
                fs.iter()
                    .filter_map(|&f| chart_before(mesh.face_ids[f]))
                    .collect()
            };
            was.sort_unstable();
            let runs: Vec<_> = was
                .chunk_by(|a, b| a == b)
                .map(|run| ((ci, run[0]), run.len()))
                .collect();
            runs
        })
        .collect();
    // Largest overlap first; ties by previous id, then component order.
    pairs.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(a.0.1.cmp(&b.0.1))
            .then(a.0.0.cmp(&b.0.0))
    });
    let mut taken_prev = BTreeSet::new();
    for ((ci, pid), _) in &pairs {
        if ids[*ci] == u32::MAX && !taken_prev.contains(pid) {
            ids[*ci] = *pid;
            taken_prev.insert(*pid);
        }
    }
    for (ci, slot) in ids.iter_mut().enumerate() {
        if *slot != u32::MAX {
            continue;
        }
        let id = next_id;
        next_id += 1;
        *slot = id;
        // Largest previous source of this component's faces, if any.
        let source = pairs
            .iter()
            .find(|((c, _), _)| *c == ci)
            .map(|((_, pid), _)| *pid);
        events.push(match source {
            Some(from) => ChartEvent::Split { from, into: id },
            None => ChartEvent::Created { id },
        });
    }
    if let Some(prev) = previous {
        for c in &prev.charts {
            if taken_prev.contains(&c.id) {
                continue;
            }
            let into = pairs
                .iter()
                .find(|((_, pid), _)| *pid == c.id)
                .map(|((ci, _), _)| ids[*ci]);
            events.push(match into {
                Some(into) => ChartEvent::Merged { from: c.id, into },
                None => ChartEvent::Removed { id: c.id },
            });
        }
    }
    (ids, next_id, events)
}

/// Edges of a mesh, sorted by id.
struct EdgeTable {
    ids: Vec<StableEdgeId>,
    /// Faces of edge `e` are `faces[start[e]..start[e + 1]]`, in rising order.
    start: Vec<u32>,
    faces: Vec<u32>,
    /// Edge of every half-edge `3 * face + corner`.
    of_half: Vec<u32>,
    seam: Vec<bool>,
}

impl EdgeTable {
    /// Also returns the seams that name no edge.
    fn new(mesh: &UvSeamMesh, seams: &BTreeSet<StableEdgeId>) -> (Self, Vec<StableEdgeId>) {
        let mut uses: Vec<(StableEdgeId, u32)> = mesh
            .triangles
            .par_iter()
            .with_min_len(4096)
            .enumerate()
            .flat_map_iter(|(f, tri)| {
                let p = tri.map(|v| mesh.point_ids[v as usize]);
                (0..3).map(move |c| {
                    let e = StableEdgeId::new(p[c], p[(c + 1) % 3]);
                    (e, (3 * f + c) as u32)
                })
            })
            .collect();
        uses.par_sort_unstable();
        let mut t = Self {
            ids: Vec::with_capacity(uses.len() / 2),
            start: Vec::with_capacity(uses.len() / 2 + 1),
            faces: uses.iter().map(|u| u.1 / 3).collect(),
            of_half: vec![0; uses.len()],
            seam: Vec::with_capacity(uses.len() / 2),
        };
        let mut stale = Vec::new();
        let mut left = seams.iter().copied().peekable();
        for (k, (id, half)) in uses.iter().enumerate() {
            if t.ids.last() != Some(id) {
                while let Some(old) = left.next_if(|s| s < id) {
                    stale.push(old);
                }
                t.seam.push(left.next_if_eq(id).is_some());
                t.ids.push(*id);
                t.start.push(k as u32);
            }
            t.of_half[*half as usize] = t.ids.len() as u32 - 1;
        }
        t.start.push(uses.len() as u32);
        stale.extend(left);
        (t, stale)
    }

    fn faces_of(&self, e: usize) -> &[u32] {
        &self.faces[self.start[e] as usize..self.start[e + 1] as usize]
    }
}

/// Position of an id in a list without repeats.
struct IdIndex<'a> {
    ids: &'a [u64],
    /// Positions by rising id; empty when the list rises already.
    order: Vec<u32>,
}

impl<'a> IdIndex<'a> {
    fn new(ids: &'a [u64]) -> Self {
        let mut order = Vec::new();
        if !ids.is_sorted() {
            order = (0..ids.len() as u32).collect();
            order.sort_unstable_by_key(|i| ids[*i as usize]);
        }
        Self { ids, order }
    }

    fn get(&self, id: u64) -> Option<usize> {
        if self.order.is_empty() {
            return self.ids.binary_search(&id).ok();
        }
        self.order
            .binary_search_by_key(&id, |i| self.ids[*i as usize])
            .ok()
            .map(|k| self.order[k] as usize)
    }
}

fn chart_internal_seams(
    faces: &[usize],
    edges: &EdgeTable,
    face_chart: &[u32],
) -> Vec<StableEdgeId> {
    let chart = face_chart[faces[0]];
    let mut out: Vec<u32> = faces
        .iter()
        .flat_map(|f| edges.of_half[3 * f..3 * f + 3].iter().copied())
        .filter(|&e| {
            let fs = edges.faces_of(e as usize);
            edges.seam[e as usize]
                && fs.len() == 2
                && fs.iter().all(|&g| face_chart[g as usize] == chart)
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out.into_iter().map(|e| edges.ids[e as usize]).collect()
}

fn chart_digest(
    mesh: &UvSeamMesh,
    faces: &[usize],
    seams: &[StableEdgeId],
    pins: &[(usize, [f32; 2])],
    opt_digest: u64,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    fnv_u64(&mut h, opt_digest);
    fnv_u64(&mut h, faces.len() as u64);
    for &f in faces {
        fnv_u64(&mut h, mesh.face_ids[f]);
        for &v in &mesh.triangles[f] {
            fnv_u64(&mut h, mesh.point_ids[v as usize]);
            for c in mesh.positions[v as usize] {
                fnv_u64(&mut h, u64::from(c.to_bits()));
            }
        }
    }
    fnv_u64(&mut h, seams.len() as u64);
    for s in seams {
        fnv_u64(&mut h, s.a);
        fnv_u64(&mut h, s.b);
    }
    let mut pins: Vec<(u64, [u32; 2])> = pins
        .iter()
        .map(|(v, uv)| (mesh.point_ids[*v], [uv[0].to_bits(), uv[1].to_bits()]))
        .collect();
    pins.sort_unstable();
    fnv_u64(&mut h, pins.len() as u64);
    for (p, uv) in pins {
        fnv_u64(&mut h, p);
        fnv_u64(&mut h, u64::from(uv[0]));
        fnv_u64(&mut h, u64::from(uv[1]));
    }
    h
}

fn options_digest(o: &UvFlattenOptions) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    fnv_u64(&mut h, o.sd_limit.to_bits());
    fnv_u64(&mut h, u64::from(o.rays_per_edge));
    fnv_u64(&mut h, u64::from(o.max_split_depth));
    fnv_u64(&mut h, u64::from(o.fast_mode));
    // Bump when the chart solve pipeline changes.
    fnv_u64(&mut h, 1);
    if o.solver == UvChartSolver::Isometric {
        fnv_u64(&mut h, 2);
        fnv_u64(&mut h, u64::from(o.iterations));
    }
    h
}

/// Welds the corners of a chart across its uncut edges and flattens it.
fn solve_isometric(
    positions: &[[f64; 3]],
    tris: &[[usize; 3]],
    cuts: &[[usize; 2]],
    iterations: u32,
) -> Option<Vec<[f64; 2]>> {
    let cuts: BTreeSet<[usize; 2]> = cuts
        .iter()
        .map(|c| [c[0].min(c[1]), c[0].max(c[1])])
        .collect();
    let mut half: Vec<([usize; 2], usize)> = Vec::with_capacity(tris.len() * 3);
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            half.push(([a.min(b), a.max(b)], 3 * f + k));
        }
    }
    half.sort_unstable();
    let next = |h: usize| h / 3 * 3 + (h % 3 + 1) % 3;
    let mut weld = UnionFind::new(tris.len() * 3);
    for run in half.chunk_by(|a, b| a.0 == b.0) {
        if let [(e, h), (_, g)] = run
            && !cuts.contains(e)
        {
            if tris[h / 3][h % 3] == tris[g / 3][g % 3] {
                // Opposite windings: no orientation for this chart.
                return None;
            }
            weld.union(*h, next(*g));
            weld.union(next(*h), *g);
        }
    }
    let mut dense = vec![usize::MAX; tris.len() * 3];
    let mut count = 0;
    let cut_tris: Vec<[usize; 3]> = (0..tris.len())
        .map(|f| {
            [0, 1, 2].map(|k| {
                let r = weld.find(3 * f + k);
                if dense[r] == usize::MAX {
                    dense[r] = count;
                    count += 1;
                }
                dense[r]
            })
        })
        .collect();
    let corners: Vec<[f64; 3]> = tris.iter().flatten().map(|v| positions[*v]).collect();
    let chart = crate::uv_isometric::IsoChart {
        corners: &corners,
        tris: &cut_tris,
        vertex_count: count,
    };
    let r = crate::uv_isometric::flatten_isometric(&chart, iterations)?;
    Some(cut_tris.iter().flatten().map(|v| r.uv[*v]).collect())
}

/// foil solve of one chart: corner UVs and the number of islands it made.
fn solve_conformal(
    input: &MeshInput,
    options: &UvFlattenOptions,
    id: u32,
) -> Result<(Vec<[f64; 2]>, u32), UvSeamError> {
    let tris = &input.faces;
    let config = UnwrapConfig {
        margin_px: 2,
        resolution: 1024,
        sd_limit: options.sd_limit,
        rays_per_edge: options.rays_per_edge as usize,
        max_split_depth: options.max_split_depth as usize,
        fast_mode: options.fast_mode,
        weld_positions: false,
    };
    let (out, _) = unwrap_and_pack(input, &config)
        .map_err(|detail| UvSeamError::Solver { chart: id, detail })?;
    if out.face_uvs.len() != tris.len() {
        return Err(UvSeamError::Solver {
            chart: id,
            detail: format!(
                "foil returned {} faces for {}",
                out.face_uvs.len(),
                tris.len()
            ),
        });
    }
    // Islands in foil's output (faces sharing a UV index).
    let mut islands = UnionFind::new(out.uvs.len().max(1));
    for fu in &out.face_uvs {
        islands.union(fu[0], fu[1]);
        islands.union(fu[0], fu[2]);
    }
    let solver_islands = out
        .face_uvs
        .iter()
        .map(|fu| islands.find(fu[0]))
        .collect::<BTreeSet<_>>()
        .len() as u32;

    let mut uv: Vec<[f64; 2]> = Vec::with_capacity(tris.len() * 3);
    for fu in &out.face_uvs {
        for &i in fu {
            let p = out.uvs.get(i).copied().ok_or_else(|| UvSeamError::Solver {
                chart: id,
                detail: format!("UV index {i} out of range"),
            })?;
            uv.push(p);
        }
    }
    Ok((uv, solver_islands))
}

#[allow(clippy::too_many_arguments)]
fn solve_chart(
    mesh: &UvSeamMesh,
    id: u32,
    faces: &[usize],
    internal_seams: &[StableEdgeId],
    pins: &[(usize, [f32; 2])],
    point_index: &IdIndex,
    options: &UvFlattenOptions,
    digest: u64,
) -> Result<UvChart, UvSeamError> {
    // Local sub-mesh.
    let mut local: HashMap<u32, usize> = HashMap::with_capacity(faces.len());
    let mut positions = Vec::new();
    let mut tris = Vec::with_capacity(faces.len());
    for &f in faces {
        let tri = mesh.triangles[f].map(|v| {
            *local.entry(v).or_insert_with(|| {
                positions.push(mesh.positions[v as usize].map(f64::from));
                positions.len() - 1
            })
        });
        tris.push(tri);
    }
    let forced_seams: Vec<[usize; 2]> = internal_seams
        .iter()
        .filter_map(|s| {
            let a = *local.get(&(point_index.get(s.a)? as u32))?;
            let b = *local.get(&(point_index.get(s.b)? as u32))?;
            Some([a, b])
        })
        .collect();
    let iso = (options.solver == UvChartSolver::Isometric)
        .then(|| solve_isometric(&positions, &tris, &forced_seams, options.iterations))
        .flatten();
    let input = MeshInput {
        positions,
        faces: tris.clone(),
        forced_seams,
        // One locked group: foil must not re-segment an authored chart.
        face_groups: vec![0; tris.len()],
    };
    let (mut uv, solver_islands) = match iso {
        Some(uv) => (uv, 1),
        None => solve_conformal(&input, options, id)?,
    };
    // Rescale to metres: UV area == world area.
    let mut world = 0.0;
    let mut uv_area = 0.0;
    for (k, t) in tris.iter().enumerate() {
        world += world_area(
            input.positions[t[0]],
            input.positions[t[1]],
            input.positions[t[2]],
        );
        uv_area += signed_area(uv[3 * k], uv[3 * k + 1], uv[3 * k + 2]).abs();
    }
    let scale = if uv_area > 0.0 {
        (world / uv_area).sqrt()
    } else {
        1.0
    };
    for p in &mut uv {
        p[0] *= scale;
        p[1] *= scale;
    }

    // Placement in chart space: pins, else bbox min at the origin.
    let mut pin_residual = 0.0f64;
    if pins.is_empty() {
        let mut lo = [f64::INFINITY; 2];
        for p in &uv {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
        }
        for p in &mut uv {
            p[0] -= lo[0];
            p[1] -= lo[1];
        }
    } else {
        // Source position of each pinned point: first corner that uses it.
        let mut src = Vec::with_capacity(pins.len());
        let mut dst = Vec::with_capacity(pins.len());
        for (v, target) in pins {
            let lv = local[&(*v as u32)];
            let corner = tris.iter().flatten().position(|&x| x == lv).unwrap_or(0);
            src.push(uv[corner]);
            dst.push([f64::from(target[0]), f64::from(target[1])]);
        }
        let (rot, tr) = rigid_fit(&src, &dst);
        let apply = |p: [f64; 2]| {
            [
                rot.0 * p[0] - rot.1 * p[1] + tr[0],
                rot.1 * p[0] + rot.0 * p[1] + tr[1],
            ]
        };
        for p in &mut uv {
            *p = apply(*p);
        }
        for (s, d) in src.iter().zip(&dst) {
            let q = apply(*s);
            pin_residual = pin_residual.max(((q[0] - d[0]).powi(2) + (q[1] - d[1]).powi(2)).sqrt());
        }
    }
    let corner_uvs_m: Vec<[f32; 2]> = uv.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
    let distortion = measure_distortion(&input.positions, &tris, &corner_uvs_m);
    Ok(UvChart {
        id,
        faces: faces.iter().map(|&f| mesh.face_ids[f]).collect(),
        corner_uvs_m,
        content_digest: digest,
        distortion,
        solver_islands,
        pin_residual_m: pin_residual as f32,
        provenance: ChartProvenance::Solved,
    })
}

/// Least-squares rigid 2D fit; returns `((cos, sin), translation)`.
fn rigid_fit(src: &[[f64; 2]], dst: &[[f64; 2]]) -> ((f64, f64), [f64; 2]) {
    let n = src.len() as f64;
    let cs = src
        .iter()
        .fold([0.0; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
    let cd = dst
        .iter()
        .fold([0.0; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
    let (mut dot, mut cross) = (0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        let (sx, sy) = (s[0] - cs[0], s[1] - cs[1]);
        let (dx, dy) = (d[0] - cd[0], d[1] - cd[1]);
        dot += sx * dx + sy * dy;
        cross += sx * dy - sy * dx;
    }
    let theta = if src.len() < 2 || (dot == 0.0 && cross == 0.0) {
        0.0
    } else {
        cross.atan2(dot)
    };
    let (s, c) = theta.sin_cos();
    let tr = [
        cd[0] - (c * cs[0] - s * cs[1]),
        cd[1] - (s * cs[0] + c * cs[1]),
    ];
    ((c, s), tr)
}

fn measure_distortion(
    positions: &[[f64; 3]],
    tris: &[[usize; 3]],
    uv: &[[f32; 2]],
) -> ChartDistortion {
    let mut angle = Vec::with_capacity(tris.len());
    let mut ratios = Vec::with_capacity(tris.len());
    let mut signs = (0u32, 0u32);
    let mut world_total = 0.0;
    let mut uv_total = 0.0;
    for (k, t) in tris.iter().enumerate() {
        let (a, b, c) = (positions[t[0]], positions[t[1]], positions[t[2]]);
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let l1 = norm(e1);
        let n = cross3(e1, e2);
        let area2 = norm(n);
        let u = uv.get(3 * k..3 * k + 3).map(|s| {
            s.iter()
                .map(|p| [f64::from(p[0]), f64::from(p[1])])
                .collect::<Vec<_>>()
        });
        let Some(u) = u else { continue };
        let sa = signed_area(u[0], u[1], u[2]);
        if sa > 0.0 {
            signs.0 += 1;
        } else {
            signs.1 += 1;
        }
        world_total += area2 * 0.5;
        uv_total += sa.abs();
        if l1 <= 0.0 || area2 <= 0.0 {
            continue;
        }
        // Local 2D frame of the 3D triangle.
        let x = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
        let nn = [n[0] / area2, n[1] / area2, n[2] / area2];
        let y = cross3(nn, x);
        let p1 = [l1, 0.0];
        let p2 = [dot(e2, x), dot(e2, y)];
        let q1 = [u[1][0] - u[0][0], u[1][1] - u[0][1]];
        let q2 = [u[2][0] - u[0][0], u[2][1] - u[0][1]];
        // J * [p1 p2] = [q1 q2]  =>  J = Q * P^-1
        let det_p = p1[0] * p2[1] - p2[0] * p1[1];
        let inv = [
            [p2[1] / det_p, -p2[0] / det_p],
            [-p1[1] / det_p, p1[0] / det_p],
        ];
        let j = [
            [
                q1[0] * inv[0][0] + q2[0] * inv[1][0],
                q1[0] * inv[0][1] + q2[0] * inv[1][1],
            ],
            [
                q1[1] * inv[0][0] + q2[1] * inv[1][0],
                q1[1] * inv[0][1] + q2[1] * inv[1][1],
            ],
        ];
        let (s1, s2) = singular_values_2x2(j);
        angle.push(if s2 > 0.0 { s1 / s2 } else { f64::INFINITY });
        ratios.push(s1 * s2);
    }
    let mean_ratio = if world_total > 0.0 {
        uv_total / world_total
    } else {
        1.0
    };
    let mut area: Vec<f64> = ratios
        .iter()
        .map(|r| {
            let r = r / mean_ratio;
            if r > 0.0 {
                r.max(1.0 / r)
            } else {
                f64::INFINITY
            }
        })
        .collect();
    angle.sort_by(f64::total_cmp);
    area.sort_by(f64::total_cmp);
    let pct = |v: &[f64], q: f64| -> f32 {
        if v.is_empty() {
            return 1.0;
        }
        let i = ((v.len() as f64 - 1.0) * q).round() as usize;
        v[i] as f32
    };
    let flipped = signs.0.min(signs.1);
    ChartDistortion {
        angle_p50: pct(&angle, 0.5),
        angle_p95: pct(&angle, 0.95),
        angle_max: pct(&angle, 1.0),
        area_p95: pct(&area, 0.95),
        area_max: pct(&area, 1.0),
        flipped_faces: flipped,
        signed_area_consistent: flipped == 0,
        world_area_m2: world_total as f32,
        uv_area_m2: uv_total as f32,
    }
}

fn singular_values_2x2(m: [[f64; 2]; 2]) -> (f64, f64) {
    let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]);
    let s = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let disc = (s * s - 4.0 * det * det).max(0.0).sqrt();
    let s1 = ((s + disc) * 0.5).sqrt();
    let s2 = ((s - disc) * 0.5).max(0.0).sqrt();
    (s1, s2)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn world_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    0.5 * norm(cross3(sub(b, a), sub(c, a)))
}
fn signed_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

fn fnv_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            self.0[hi] = lo;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `n x n` quad grid of `size` metres in z = 0, ids = indices. Grid
    /// point `(x, y)` has id `y * (n + 1) + x`; quad `(x, y)` has faces
    /// `2 * (y * n + x)` and `+1`.
    pub(crate) fn grid(n: u32, size: f32) -> UvSeamMesh {
        let s = n + 1;
        let mut positions = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                positions.push([x as f32 * size / n as f32, y as f32 * size / n as f32, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let a = y * s + x;
                tris.push([a, a + 1, a + s + 1]);
                tris.push([a, a + s + 1, a + s]);
            }
        }
        UvSeamMesh::with_index_ids(positions, tris)
    }

    /// Seam along the vertical grid line `x = col`.
    pub(crate) fn vertical_seam(g: &mut UvSeamGraph, n: u32, col: u32) {
        for y in 0..n {
            g.add_seam(
                u64::from(y * (n + 1) + col),
                u64::from((y + 1) * (n + 1) + col),
            );
        }
    }

    fn opts() -> UvFlattenOptions {
        UvFlattenOptions::default()
    }

    #[test]
    fn uv_seams_split_grid_into_two_persistent_charts() {
        let mesh = grid(4, 2.0);
        let mut g = UvSeamGraph::default();
        vertical_seam(&mut g, 4, 1);
        let r = flatten_seam_graph(&mesh, &g, None, &opts()).unwrap();
        assert_eq!(r.charts.charts.len(), 2);
        assert_eq!(r.events.len(), 2);
        assert!(
            r.events
                .iter()
                .all(|e| matches!(e, ChartEvent::Created { .. }))
        );
        for c in &r.charts.charts {
            assert_eq!(c.solver_islands, 1);
            assert!(c.distortion.signed_area_consistent);
            assert!(
                c.distortion.angle_p95 < 1.05,
                "flat chart is near-conformal: {:?}",
                c.distortion
            );
            assert!((c.distortion.uv_area_m2 - c.distortion.world_area_m2).abs() < 1e-3);
        }
        // Chart areas: 1 column (0.5 m x 2 m) and 3 columns.
        let areas: Vec<f32> = r
            .charts
            .charts
            .iter()
            .map(|c| c.distortion.world_area_m2)
            .collect();
        assert!(
            areas.iter().any(|a| (a - 1.0).abs() < 1e-4)
                && areas.iter().any(|a| (a - 3.0).abs() < 1e-4)
        );
        // Same input, previous set: everything reused, identical output.
        let again = flatten_seam_graph(&mesh, &g, Some(&r.charts), &opts()).unwrap();
        assert!(again.solved.is_empty());
        assert_eq!(again.reused.len(), 2);
        assert_eq!(again.corner_uvs_m, r.corner_uvs_m);
        assert!(again.events.is_empty());
    }

    #[test]
    fn uv_seams_edit_outside_chart_keeps_id_and_bits() {
        let mesh = grid(4, 2.0);
        let mut g = UvSeamGraph::default();
        vertical_seam(&mut g, 4, 1);
        let first = flatten_seam_graph(&mesh, &g, None, &opts()).unwrap();
        // Move an interior point of the right chart up in z.
        let mut edited = mesh.clone();
        let moved = (2 * 5 + 3) as usize; // (x=3, y=2)
        edited.positions[moved][2] = 0.4;
        let second = flatten_seam_graph(&edited, &g, Some(&first.charts), &opts()).unwrap();
        let left = first.face_chart[0];
        let right = first.face_chart[2 * 3];
        assert_ne!(left, right);
        assert_eq!(second.face_chart, first.face_chart, "ids persist");
        assert_eq!(second.reused, vec![left]);
        assert_eq!(second.solved, vec![right]);
        assert_eq!(
            second.charts.chart(left),
            first
                .charts
                .chart(left)
                .map(|c| UvChart {
                    provenance: ChartProvenance::Reused,
                    ..c.clone()
                })
                .as_ref()
        );
        for f in 0..mesh.triangles.len() {
            if first.face_chart[f] == left {
                assert_eq!(
                    second.corner_uvs_m[3 * f..3 * f + 3],
                    first.corner_uvs_m[3 * f..3 * f + 3]
                );
            }
        }
        let bumped = second.charts.chart(right).unwrap();
        assert!(bumped.distortion.signed_area_consistent);
    }

    #[test]
    fn uv_seams_split_and_merge_report_events() {
        let mesh = grid(4, 2.0);
        let mut g = UvSeamGraph::default();
        vertical_seam(&mut g, 4, 1);
        let first = flatten_seam_graph(&mesh, &g, None, &opts()).unwrap();
        let right = first.face_chart[6];
        // Cut the right chart again at x = 3: it splits, larger part keeps id.
        let mut g2 = g.clone();
        vertical_seam(&mut g2, 4, 3);
        let split = flatten_seam_graph(&mesh, &g2, Some(&first.charts), &opts()).unwrap();
        assert_eq!(split.charts.charts.len(), 3);
        assert_eq!(split.face_chart[2], right, "two-column part keeps the id");
        let new_id = split.face_chart[2 * 3];
        assert!(split.events.contains(&ChartEvent::Split {
            from: right,
            into: new_id
        }));
        assert_eq!(split.reused, vec![first.face_chart[0]]);
        // Remove the first seam: left merges into the middle part.
        let mut g3 = UvSeamGraph::default();
        vertical_seam(&mut g3, 4, 3);
        let merged = flatten_seam_graph(&mesh, &g3, Some(&split.charts), &opts()).unwrap();
        assert_eq!(merged.charts.charts.len(), 2);
        let left = first.face_chart[0];
        assert!(
            merged.events.contains(&ChartEvent::Merged {
                from: left,
                into: right
            }),
            "{:?}",
            merged.events
        );
        assert_eq!(merged.reused, vec![new_id]);
        // A seam on a deleted edge is reported stale, not an error.
        let mut g4 = g3.clone();
        g4.add_seam(1000, 1001);
        let stale = flatten_seam_graph(&mesh, &g4, Some(&merged.charts), &opts()).unwrap();
        assert_eq!(stale.stale_seams, vec![StableEdgeId::new(1000, 1001)]);
    }

    #[test]
    fn uv_seams_pins_hold_and_disambiguate() {
        let mesh = grid(4, 2.0);
        let mut g = UvSeamGraph::default();
        vertical_seam(&mut g, 4, 1);
        // Point (1,0) lies on the seam: ambiguous without a face.
        g.pins.push(UvPin {
            point: 1,
            uv_m: [5.0, 5.0],
            face: None,
        });
        assert!(matches!(
            flatten_seam_graph(&mesh, &g, None, &opts()),
            Err(UvSeamError::AmbiguousPin { .. })
        ));
        g.pins[0].face = Some(2); // quad (1,0), right chart
        g.pins.push(UvPin {
            point: 4,
            uv_m: [5.0, 6.5],
            face: None,
        }); // (4,0), 1.5 m away
        let r = flatten_seam_graph(&mesh, &g, None, &opts()).unwrap();
        let right = r.face_chart[2];
        let c = r.charts.chart(right).unwrap();
        assert!(
            c.pin_residual_m < 1e-3,
            "rigid fit of an isometric chart is exact: {}",
            c.pin_residual_m
        );
        // The pinned corner of face 2 (point 1 is its first corner).
        let uv = r.corner_uvs_m[3 * 2];
        assert!(
            (uv[0] - 5.0).abs() < 1e-3 && (uv[1] - 5.0).abs() < 1e-3,
            "{uv:?}"
        );
        // Unknown pin point.
        let mut bad = g.clone();
        bad.pins.push(UvPin {
            point: 999,
            uv_m: [0.0; 2],
            face: None,
        });
        assert_eq!(
            flatten_seam_graph(&mesh, &bad, None, &opts()),
            Err(UvSeamError::UnknownPinPoint { point: 999 })
        );
    }

    #[test]
    fn uv_seams_reports_curved_distortion_and_roundtrips() {
        // Bend the grid into a half cylinder: developable, so low distortion.
        let mut mesh = grid(6, 3.0);
        for p in &mut mesh.positions {
            let t = p[0] / 3.0 * std::f32::consts::PI;
            *p = [t.cos(), p[1], t.sin()];
        }
        let r = flatten_seam_graph(&mesh, &UvSeamGraph::default(), None, &opts()).unwrap();
        assert_eq!(r.charts.charts.len(), 1);
        let d = &r.charts.charts[0].distortion;
        assert!(d.signed_area_consistent && d.flipped_faces == 0);
        assert!(d.angle_p95 < 1.25 && d.area_p95 < 1.25, "{d:?}");
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(serde_json::from_str::<UvFlattenResult>(&json).unwrap(), r);
    }
}
