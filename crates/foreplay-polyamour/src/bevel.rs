// SPDX-License-Identifier: MPL-2.0
//! Edge bevel with gridded corners and collision events (`foreplay-polyamour::bevel`).
//!
//! Licensed under `MPL-2.0`.
//!
//! How it works:
//!
//! 1. Every face with a bevelled edge gets an offset front: a corner between two bevelled edges
//!    moves along the meeting point of the two offset lines, a corner next to one bevelled edge
//!    slides along its other edge. All of these move linearly with the width.
//! 2. [`crate::offset_events::grow`] finds the collisions and freezes the points involved.
//! 3. Strips fill the edges. A corner with three or more strips gets a quad grid (the layout of
//!    a subdivided n-gon), put on the rolling-ball sphere when the strips share one. A strip
//!    that ends on an open border or in the middle of the surface closes there.
//!
//! Attributes follow the rules of [`crate::sop_modeling`]. A strip along a UV seam takes its
//! texture coordinates from one side only.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrPage, AttrType, GeoDetail, GeoPrimKind, PAGE_SIZE,
    PagedColumn,
};
use crate::offset_events::{Front, FrontEventKind, Growth, StopPolicy, grow};
use crate::sop_modeling::{
    Blend, Build, Carrier, Emitted, HalfEdges, NewPoly, NewPt, Poly, collect_polys, dedup_cyclic,
    emit_topo, half_edges, newell_pos, point_corners, point_f32, single,
};
use crate::topo_delta::TopoDelta;
use bevy_math::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Cross-section of the new strips.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum BevelProfile {
    /// Cut back only; the gap stays open.
    Open,
    /// Straight.
    Chamfer,
    /// Rolling-ball arc.
    #[default]
    Round,
    /// Keeps the old silhouette and adds support loops beside the edge. Needs an even number of
    /// segments so that one row stays on the old edge.
    Support,
    /// Evenly spaced heights: 0.5 lies on the straight chamfer, 1 reaches the old edge, 0 is the
    /// same distance inside.
    Ramp(Vec<f32>),
}

/// Parameters of [`bevel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BevelParams {
    /// Edge group. `None` selects by `min_angle_deg`.
    pub edge_group: Option<String>,
    /// Used without an edge group: bevel edges whose faces turn by at least this angle.
    pub min_angle_deg: f32,
    /// Cut-back inside the faces, metres. `None` = 1 percent of the bounding box diagonal.
    pub width: Option<f32>,
    /// Numeric point attribute that multiplies the width.
    pub width_attr: Option<String>,
    pub profile: BevelProfile,
    pub segments: u32,
    /// Round only: 1 = arc out, 0 = flat, -1 = arc in.
    pub convexity: f32,
    /// Mirror an uneven ramp.
    pub flip_profile: bool,
    /// What stops when offset points meet.
    pub stop: StopPolicy,
    /// Large faces keep their own normals and the strips blend between them.
    pub harden_normals: bool,
    pub corner_group: String,
    pub strip_group: String,
    pub border_edge_group: String,
}

impl Default for BevelParams {
    fn default() -> Self {
        Self {
            edge_group: None,
            min_angle_deg: 30.0,
            width: None,
            width_attr: None,
            profile: BevelProfile::Round,
            segments: 2,
            convexity: 1.0,
            flip_profile: false,
            stop: StopPolicy::Pair,
            harden_normals: true,
            corner_group: "bevel_corner".into(),
            strip_group: "bevel_edge".into(),
            border_edge_group: "bevel_boundary".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, thiserror::Error, Serialize, Deserialize)]
pub enum BevelError {
    #[error(
        "bevel width {0} is not usable; give a finite width of 0 or more, or leave it empty for 1 percent of the object size"
    )]
    BadWidth(f32),
    #[error(
        "edge group '{name}' does not exist; use one of {available:?} or clear the field to select by angle"
    )]
    MissingEdgeGroup {
        name: String,
        available: Vec<String>,
    },
    #[error("point {0} has a position that is not a finite number; clean the geometry first")]
    NotFinite(u32),
}

/// Why a selected edge was left alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BevelSkip {
    /// Only one face uses the edge.
    OpenEdge,
    /// Three or more faces use the edge, or two that disagree on winding.
    NonManifoldEdge,
    /// An end point touches several separate face fans.
    NonManifoldPoint,
    ZeroLength,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BevelStop {
    pub kind: FrontEventKind,
    /// Width at which it happened.
    pub width: f32,
    /// Source points that stopped.
    pub points: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BevelReport {
    /// Width asked for, metres.
    pub width: f32,
    pub beveled_edges: usize,
    /// Source edges (point pairs) left alone, with the reason.
    pub skipped: Vec<([u32; 2], BevelSkip)>,
    /// Largest width with no collision anywhere. `None` = no limit found.
    pub safe_width: Option<f32>,
    pub stops: Vec<BevelStop>,
    /// Points that end at less than the full width.
    pub stopped_points: usize,
    /// Faces that shrank to nothing and were removed.
    pub closed_faces: usize,
    /// Support profile with an odd segment count was built as a chamfer.
    pub support_needs_even_segments: bool,
}

/// Table over number pairs that is only looked up, never walked, so its order does not matter.
pub(crate) type PairMap<T> = HashMap<(u32, u32), T, BuildHasherDefault<PairHash>>;

#[derive(Clone, Default)]
pub(crate) struct PairHash(u64);

impl Hasher for PairHash {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u32(u32::from(*b));
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.0 = (self.0.rotate_left(29) ^ u64::from(v)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

fn key(corner: (usize, usize)) -> (u32, u32) {
    (corner.0 as u32, corner.1 as u32)
}

/// What one face corner turns into.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ent {
    Stay,
    Slide(u32),
    Inset(DVec3),
}

/// A placed corner point: builder point, weights on its face's corners, and that corner.
#[derive(Clone, Debug)]
struct Placed {
    pt: u32,
    vtx: Blend,
    normal: DVec3,
}

/// One side of a corner patch.
#[derive(Clone)]
struct Side {
    pts: Vec<u32>,
    curve: Curve,
}

#[derive(Clone, Copy)]
struct Curve {
    p0: DVec3,
    k: DVec3,
    p2: DVec3,
    /// Turn between the two faces, radians. 0 = straight side.
    turn: f64,
    flip: bool,
    straight: bool,
    /// Direction in which the surface leaves the corner across this side.
    out: DVec3,
}

struct Shape<'a> {
    profile: &'a BevelProfile,
    convexity: f64,
}

impl Curve {
    fn center(&self) -> DVec3 {
        let th = self.turn;
        let c = 1.0 / (th * 0.5).tan();
        self.p0 + ((self.p2 - self.k) - (self.k - self.p0) * th.cos()) / th.sin() * c
    }

    fn arc(&self, t: f64) -> DVec3 {
        let th = self.turn;
        let (a, b) = if th < 1e-3 {
            (2.0 * t - t * t, t * t)
        } else {
            let c = 1.0 / (th * 0.5).tan();
            let (s, co) = (t * th).sin_cos();
            (
                c * s - c * (1.0 - co) * th.cos() / th.sin(),
                c * (1.0 - co) / th.sin(),
            )
        };
        self.p0 + (self.k - self.p0) * a + (self.p2 - self.k) * b
    }

    fn eval(&self, t: f64, sh: &Shape) -> DVec3 {
        let line = self.p0.lerp(self.p2, t);
        if self.straight {
            return line;
        }
        match sh.profile {
            BevelProfile::Round => line + (self.arc(t) - line) * sh.convexity,
            BevelProfile::Support => {
                if t <= 0.5 {
                    self.p0.lerp(self.k, 2.0 * t)
                } else {
                    self.k.lerp(self.p2, 2.0 * t - 1.0)
                }
            }
            BevelProfile::Ramp(h) if !h.is_empty() && t > 0.0 && t < 1.0 => {
                let t = if self.flip { 1.0 - t } else { t };
                let x = t * (h.len() - 1) as f64;
                let i = (x as usize).min(h.len() - 1);
                let j = (i + 1).min(h.len() - 1);
                let v = h[i] as f64 + (h[j] as f64 - h[i] as f64) * (x - i as f64);
                line + (self.k - (self.p0 + self.p2) * 0.5) * (2.0 * v - 1.0)
            }
            _ => line,
        }
    }
}

fn slerp(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    let ang = a.angle_between(b);
    if !(ang > 1e-6 && ang < 3.1) {
        return a.lerp(b, t).normalize_or(a);
    }
    ((a * ((1.0 - t) * ang).sin() + b * (t * ang).sin()) / ang.sin()).normalize_or(a)
}

struct Mesh<'a> {
    polys: &'a [Poly],
    he: &'a HalfEdges,
    pos: &'a [DVec3],
    normal: &'a [DVec3],
    uv: Option<&'a PagedColumn<[f32; 2]>>,
    vn: Option<&'a PagedColumn<[f32; 3]>>,
    smooth: &'a [bool],
}

/// Up to three weighted corners of a face.
pub(crate) struct CornerWeights([(usize, f64); 3], usize);

impl std::ops::Deref for CornerWeights {
    type Target = [(usize, f64)];
    fn deref(&self) -> &[(usize, f64)] {
        &self.0[..self.1]
    }
}

/// One value per face corner, rows by face.
#[derive(Clone, Debug)]
struct Corners<T> {
    first: Vec<u32>,
    at: Vec<T>,
}

impl<T: Clone> Corners<T> {
    fn new(polys: &[Poly], value: T) -> Self {
        let mut first = Vec::with_capacity(polys.len());
        let mut n = 0;
        for p in polys {
            first.push(n);
            n += p.pts.len() as u32;
        }
        Self {
            first,
            at: vec![value; n as usize],
        }
    }
    fn slot(&self, k: (usize, usize)) -> usize {
        self.first[k.0] as usize + k.1
    }
}

impl<T> std::ops::Index<(usize, usize)> for Corners<T>
where
    T: Clone,
{
    type Output = T;
    fn index(&self, k: (usize, usize)) -> &T {
        &self.at[self.slot(k)]
    }
}

impl<T: Clone> std::ops::IndexMut<(usize, usize)> for Corners<T> {
    fn index_mut(&mut self, k: (usize, usize)) -> &mut T {
        let i = self.slot(k);
        &mut self.at[i]
    }
}

/// Placed points of all face corners, one after the other. An untouched corner has none.
struct PlacedCorners {
    span: Corners<(u32, u32)>,
    all: Vec<Placed>,
}

impl std::ops::Index<(usize, usize)> for PlacedCorners {
    type Output = [Placed];
    fn index(&self, k: (usize, usize)) -> &[Placed] {
        let (a, b) = self.span[k];
        &self.all[a as usize..b as usize]
    }
}

/// Weights on the corners of a face (as corner numbers) that place corner `c` plus `offset`.
pub(crate) fn corner_weights(
    pts: &[u32],
    pos: &[DVec3],
    n: DVec3,
    c: usize,
    offset: DVec3,
) -> CornerWeights {
    let at = |k: usize| pos[pts[k] as usize];
    let o = at(c);
    let len = pts.len();
    let (a, b) = ((c + 1) % len, (c + len - 1) % len);
    let mut best = (a, b);
    let (x, y) = (at(a) - o, at(b) - o);
    if x.cross(y).length() < 0.05 * x.length() * y.length() {
        // straight or folded corner: use the corner farthest from the outgoing edge
        let far = (0..len).filter(|&k| k != c && k != a).max_by(|&i, &j| {
            let h = |k: usize| x.cross(at(k) - o).length();
            h(i).total_cmp(&h(j))
        });
        if let Some(f) = far {
            best = (a, f);
        }
    }
    let (x, y) = (at(best.0) - o, at(best.1) - o);
    let det = x.cross(y).dot(n);
    if det.abs() < 1e-30 {
        return CornerWeights([(c, 1.0), (0, 0.0), (0, 0.0)], 1);
    }
    let s = offset.cross(y).dot(n) / det;
    let t = x.cross(offset).dot(n) / det;
    CornerWeights([(c, 1.0 - s - t), (best.0, s), (best.1, t)], 3)
}

impl Mesh<'_> {
    /// Corners around `v`, each one's outgoing edge being the next one's incoming edge, and
    /// whether the fan is closed. `None` when `v` is not a manifold point.
    fn fan(&self, corners: &[(usize, usize)], v: u32) -> Option<(Vec<(usize, usize)>, bool)> {
        let start = *corners.first()?;
        let across = |a: u32, b: u32| -> Option<Option<(usize, usize)>> {
            // face on the other side of half-edge a -> b
            if self.he.get(&(a, b)).map(<[_]>::len) != Some(1) {
                return None;
            }
            match self.he.get(&(b, a)) {
                None => Some(None),
                Some(u) if u.len() == 1 => Some(Some(u[0])),
                _ => None,
            }
        };
        let mut fan = vec![start];
        let mut cur = start;
        loop {
            let p = &self.polys[cur.0];
            let Some((g, j)) = across(v, p.pts[p.next(cur.1)])? else {
                break;
            };
            cur = (g, self.polys[g].next(j));
            if cur == start {
                return (fan.len() == corners.len()).then_some((fan, true));
            }
            if fan.len() > corners.len() {
                return None;
            }
            fan.push(cur);
        }
        let mut back = Vec::new();
        cur = start;
        loop {
            let p = &self.polys[cur.0];
            let Some(o) = across(p.pts[p.prev(cur.1)], v)? else {
                break;
            };
            cur = o;
            if back.len() > corners.len() {
                return None;
            }
            back.push(cur);
        }
        back.reverse();
        back.extend(fan);
        (back.len() == corners.len()).then_some((back, false))
    }

    fn weights(&self, pi: usize, c: usize, offset: DVec3) -> CornerWeights {
        corner_weights(&self.polys[pi].pts, self.pos, self.normal[pi], c, offset)
    }

    fn vtx_blend(&self, pi: usize, c: usize, offset: DVec3) -> Blend {
        let p = &self.polys[pi];
        let w = self.weights(pi, c, offset);
        Blend::sum(p.vtx(c), w.iter().map(|&(k, w)| (p.vtx(k), w as f32)))
    }

    /// Shading normal of a face corner: the authored one on smooth faces, else the face normal.
    fn corner_normal(&self, pi: usize, c: usize) -> DVec3 {
        let p = &self.polys[pi];
        if self.smooth[pi]
            && let Some(n) = self.vn.and_then(|n| n.get(p.vtx(c) as usize))
        {
            let n = Vec3::from_array(n).as_dvec3();
            if n.is_finite() && n.length_squared() > 0.25 {
                return n.normalize();
            }
        }
        self.normal[pi]
    }

    fn is_seam(&self, a: u32, b: u32) -> bool {
        let (Some(uv), Some((f, c)), Some((g, d))) =
            (self.uv, single(self.he, a, b), single(self.he, b, a))
        else {
            return false;
        };
        let (p, q) = (&self.polys[f], &self.polys[g]);
        let get = |p: &Poly, k: usize| uv.get_or_default(p.vtx(k) as usize);
        let far =
            |x: [f32; 2], y: [f32; 2]| (x[0] - y[0]).abs() > 1e-6 || (x[1] - y[1]).abs() > 1e-6;
        far(get(p, c), get(q, q.next(d))) || far(get(p, p.next(c)), get(q, d))
    }
}

/// Corners around a point in order, and whether they close.
type Fan = (Vec<(usize, usize)>, bool);

/// The part of a bevel that does not depend on the width: which edges, and which way every
/// corner moves.
#[derive(Clone, Debug)]
pub(crate) struct BevelPlan {
    polys: Vec<Poly>,
    he: HalfEdges,
    pos: Vec<DVec3>,
    normal: Vec<DVec3>,
    smooth: Vec<bool>,
    /// Width when none is given.
    default_width: f64,
    skipped: Vec<([u32; 2], BevelSkip)>,
    /// Bevelled edges, rising. `marked` has them by half-edge slot, both ways.
    edges: Vec<(u32, u32)>,
    marked: Vec<bool>,
    /// Clean fans of the points of these edges, by point.
    fans: Vec<(u32, Fan)>,
    slide: PairMap<f64>,
    ents: Corners<([Ent; 2], u8)>,
    /// Faces with a moving corner.
    touched: Vec<usize>,
}

/// Bevels edges. See the module description for the method.
pub fn bevel(
    src: &GeoDetail,
    params: &BevelParams,
) -> Result<(GeoDetail, TopoDelta, BevelReport), BevelError> {
    let mut clock = crate::phase_clock::Phases::start("bevel");
    let plan = BevelPlan::new(src, params)?;
    clock.lap("plan");
    let out = plan.cook(src, params, &mut None, false);
    clock.lap("cook");
    out
}

fn check_width(params: &BevelParams) -> Result<(), BevelError> {
    match params.width {
        Some(w) if !w.is_finite() || w < 0.0 => Err(BevelError::BadWidth(w)),
        _ => Ok(()),
    }
}

/// A bevel that was cooked once and can be cooked again at another width without looking at the
/// source topology again. Gives exactly what [`bevel`] gives.
#[derive(Clone, Debug)]
pub(crate) struct BevelMemo {
    params: BevelParams,
    plan: Arc<BevelPlan>,
    last: Option<Arc<Emitted>>,
}

impl BevelMemo {
    pub(crate) fn new(src: &GeoDetail, params: &BevelParams) -> Result<Self, BevelError> {
        Ok(Self {
            params: params.clone(),
            plan: Arc::new(BevelPlan::new(src, params)?),
            last: None,
        })
    }

    /// Whether only the width differs.
    pub(crate) fn fits(&self, params: &BevelParams) -> bool {
        BevelParams {
            width: self.params.width,
            ..params.clone()
        } == self.params
    }

    /// `src` must have the content that [`Self::new`] saw.
    pub(crate) fn cook(
        &mut self,
        src: &GeoDetail,
        params: &BevelParams,
    ) -> Result<(GeoDetail, TopoDelta, BevelReport), BevelError> {
        self.plan.cook(src, params, &mut self.last, true)
    }
}

impl BevelPlan {
    fn mesh<'a>(&'a self, src: &'a GeoDetail) -> Mesh<'a> {
        mesh_of(
            src,
            &self.polys,
            &self.he,
            &self.pos,
            &self.normal,
            &self.smooth,
        )
    }

    fn new(src: &GeoDetail, params: &BevelParams) -> Result<Self, BevelError> {
        let mut skipped = Vec::new();
        let polys = collect_polys(src);
        let he = half_edges(&polys);
        let pos: Vec<DVec3> = (0..src.point_count)
            .map(|i| src.point_position(i).as_dvec3())
            .collect();
        let mut ring: Vec<Vec3> = Vec::new();
        let normal: Vec<DVec3> = polys
            .iter()
            .map(|p| {
                ring.clear();
                ring.extend(p.pts.iter().map(|&i| pos[i as usize].as_vec3()));
                newell_pos(&ring).as_dvec3().normalize_or(DVec3::Y)
            })
            .collect();
        let smooth = match src.prim_attrs.get("smooth") {
            Some(AttrColumn::U32(c)) => polys
                .iter()
                .map(|p| c.get_or_default(p.prim as usize) != 0)
                .collect(),
            _ => vec![false; polys.len()],
        };
        let mesh = mesh_of(src, &polys, &he, &pos, &normal, &smooth);
        let (lo, hi) = mesh
            .polys
            .iter()
            .flat_map(|p| &p.pts)
            .map(|&p| mesh.pos[p as usize])
            .fold((DVec3::MAX, DVec3::MIN), |(l, h), p| (l.min(p), h.max(p)));
        if let Some(p) = mesh
            .polys
            .iter()
            .flat_map(|p| &p.pts)
            .find(|&&p| !mesh.pos[p as usize].is_finite())
        {
            return Err(BevelError::NotFinite(*p));
        }
        check_width(params)?;
        let default_width = if mesh.polys.is_empty() {
            0.0
        } else {
            0.01 * (hi - lo).length()
        };
        // ---- selection ----
        let candidates: Vec<(u32, u32)> = match &params.edge_group {
            Some(name) => {
                let g = src
                    .edge_groups
                    .get(name)
                    .ok_or_else(|| BevelError::MissingEdgeGroup {
                        name: name.clone(),
                        available: src.edge_groups.keys().cloned().collect(),
                    })?;
                let mut v: Vec<(u32, u32)> = g
                    .iter_set_bits()
                    .filter_map(|i| src.edge_table.get(i))
                    .map(|e| (e[0].min(e[1]), e[0].max(e[1])))
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
            None => {
                let cos = (params.min_angle_deg as f64).to_radians().cos();
                mesh.he
                    .keys()
                    .filter(|(a, b)| a < b && mesh.he.contains_key(&(*b, *a)))
                    .filter(|&(a, b)| {
                        match (single(mesh.he, a, b), single(mesh.he, b, a)) {
                            (Some(f), Some(g)) => {
                                mesh.normal[f.0].dot(mesh.normal[g.0]) <= cos + 1e-9
                            }
                            _ => true, // reported below
                        }
                    })
                    .collect()
            }
        };
        let corners = point_corners(mesh.polys, src.point_count);
        // per point: not looked at, or its fan if it has a clean one
        let mut fan_of: Vec<Option<Option<Fan>>> = vec![None; src.point_count];
        // candidates come sorted, so this list is sorted too
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut marked = vec![false; mesh.he.slots()];
        let mut is_end = vec![false; src.point_count];
        for (a, b) in candidates {
            let count = |x, y| mesh.he.get(&(x, y)).map_or(0, <[_]>::len);
            let why = match (count(a, b), count(b, a)) {
                (1, 1) => None,
                (1, 0) | (0, 1) => Some(BevelSkip::OpenEdge),
                (0, 0) => continue, // belongs to a curve
                _ => Some(BevelSkip::NonManifoldEdge),
            };
            let why = why.or_else(|| {
                (mesh.pos[a as usize].distance(mesh.pos[b as usize]) <= 1e-12)
                    .then_some(BevelSkip::ZeroLength)
            });
            let why = why.or_else(|| {
                let mut ok = |v: u32| {
                    fan_of[v as usize]
                        .get_or_insert_with(|| mesh.fan(&corners[v as usize], v))
                        .is_some()
                };
                (!(ok(a) && ok(b))).then_some(BevelSkip::NonManifoldPoint)
            });
            match why {
                Some(w) => skipped.push(([a, b], w)),
                None => {
                    edges.push((a, b));
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some(s) = mesh.he.slot(x, y) {
                            marked[s] = true;
                        }
                        is_end[x as usize] = true;
                    }
                }
            }
        }
        let is_b = |a: u32, b: u32| {
            // a border edge has a half-edge in one direction only and is never bevelled
            mesh.he.slot(a, b).is_some_and(|s| marked[s])
        };
        let fans: Vec<(u32, Fan)> = fan_of
            .into_iter()
            .enumerate()
            .filter(|(v, _)| is_end[*v])
            .filter_map(|(v, f)| Some((v as u32, f??)))
            .collect();

        // ---- unit motions ----
        let mut slide: PairMap<f64> = PairMap::default();
        let mut ents: Corners<([Ent; 2], u8)> = Corners::new(mesh.polys, ([Ent::Stay; 2], 0));
        let mut touched = vec![false; mesh.polys.len()];
        let mut acc: Vec<(u32, f64, f64)> = Vec::new();
        for (v, (fan, _)) in &fans {
            let v = *v;
            let o = mesh.pos[v as usize];
            let scale = params
                .width_attr
                .as_deref()
                .and_then(|a| point_f32(src, a, v))
                .map_or(1.0, |s| {
                    if s.is_finite() {
                        s.max(0.0) as f64
                    } else {
                        0.0
                    }
                });
            let dir = |x: u32| (mesh.pos[x as usize] - o).normalize_or_zero();
            acc.clear();
            for pass in 0..2 {
                for &(pi, c) in fan {
                    let p = &mesh.polys[pi];
                    let (a, b) = (p.pts[p.prev(c)], p.pts[p.next(c)]);
                    let (ea, eb) = (is_b(v, a), is_b(v, b));
                    let n = mesh.normal[pi];
                    let (da, db) = (dir(a), dir(b));
                    let (na, nb) = (n.cross(-da), n.cross(db));
                    let sin = db.cross(da).dot(n);
                    // the offset line meets the plain edge in front of the corner
                    let slides = ea != eb && sin > if da.dot(db) < 0.0 { 0.2 } else { 0.02 };
                    let plain = if ea { b } else { a };
                    if pass == 0 {
                        if slides {
                            let k = acc.iter().position(|e| e.0 == plain).unwrap_or_else(|| {
                                acc.push((plain, 0.0, 0.0));
                                acc.len() - 1
                            });
                            acc[k].1 += scale / sin;
                            acc[k].2 += 1.0;
                        }
                        continue;
                    }
                    let along = |far: u32| {
                        if slide.contains_key(&(v, far)) {
                            Ent::Slide(far)
                        } else {
                            Ent::Stay
                        }
                    };
                    let one = |e: Ent| ([e, Ent::Stay], 1);
                    let list = match (ea, eb) {
                        (true, true) => {
                            one(Ent::Inset((na + nb) / (1.0 + na.dot(nb)).max(1e-4) * scale))
                        }
                        (true, false) if slides => one(Ent::Slide(b)),
                        (false, true) if slides => one(Ent::Slide(a)),
                        (true, false) => ([Ent::Inset(na * scale), along(b)], 2),
                        (false, true) => ([along(a), Ent::Inset(nb * scale)], 2),
                        _ => {
                            let (x, y) = (along(a), along(b));
                            if x == y { one(x) } else { ([x, y], 2) }
                        }
                    };
                    ents[(pi, c)] = list;
                    touched[pi] = true;
                }
                if pass == 0 {
                    for &(far, sum, cnt) in &acc {
                        slide.insert((v, far), sum / cnt);
                    }
                }
            }
        }
        let touched: Vec<usize> = (0..touched.len()).filter(|&i| touched[i]).collect();
        Ok(Self {
            default_width,
            skipped,
            edges,
            marked,
            fans,
            slide,
            ents,
            touched,
            polys,
            he,
            pos,
            normal,
            smooth,
        })
    }

    /// Bevels at one width. With `keep`, `last` takes the output and a later call starts from it.
    fn cook(
        &self,
        src: &GeoDetail,
        params: &BevelParams,
        last: &mut Option<Arc<Emitted>>,
        keep: bool,
    ) -> Result<(GeoDetail, TopoDelta, BevelReport), BevelError> {
        check_width(params)?;
        let mut clock = crate::phase_clock::Phases::start("bevel cook");
        let width = params.width.map_or(self.default_width, |w| w as f64);
        let mesh = self.mesh(src);
        let Self {
            edges,
            marked,
            fans,
            slide,
            ents,
            touched,
            ..
        } = self;
        let mut report = BevelReport {
            width: width as f32,
            skipped: self.skipped.clone(),
            beveled_edges: edges.len(),
            ..Default::default()
        };
        let mut build = Build::identity(src);
        if edges.is_empty() || width == 0.0 {
            let (mut geo, delta) = emit_topo(build);
            write_detail(&mut geo, &report);
            return Ok((geo, delta, report));
        }
        let is_b = |a: u32, b: u32| mesh.he.slot(a, b).is_some_and(|s| marked[s]);
        let velocity = |v: u32, e: &Ent| match *e {
            Ent::Stay => DVec3::ZERO,
            Ent::Slide(far) => {
                (mesh.pos[far as usize] - mesh.pos[v as usize]).normalize_or_zero()
                    * slide[&(v, far)]
            }
            Ent::Inset(w) => w,
        };

        // ---- collisions ----
        let list_of = |k: (usize, usize)| {
            let (list, n) = &ents[k];
            &list[..*n as usize]
        };
        let fronts: Vec<Front> = touched
            .par_iter()
            .with_min_len(FEW)
            .map(|&pi| {
                let p = &mesh.polys[pi];
                let mut f = Front {
                    normal: mesh.normal[pi],
                    ..Default::default()
                };
                for (c, &v) in p.pts.iter().enumerate() {
                    let list = list_of((pi, c));
                    for e in if list.is_empty() {
                        &[Ent::Stay][..]
                    } else {
                        list
                    } {
                        f.pos.push(mesh.pos[v as usize]);
                        f.vel.push(velocity(v, e));
                        f.key.push(v);
                    }
                }
                f
            })
            .collect();
        let growth: Growth = grow(&fronts, width, params.stop);
        report.safe_width = growth.first_event.map(|w| w as f32);
        report.stopped_points = growth.frozen.len();
        report.stops = growth
            .events
            .iter()
            .map(|e| BevelStop {
                kind: e.kind,
                width: e.at as f32,
                points: e.owners.clone(),
            })
            .collect();

        clock.lap("grow");
        // ---- place the corner points ----
        let mut slide_pt: PairMap<u32> = PairMap::default();
        let mut placed = PlacedCorners {
            span: Corners::new(mesh.polys, (0, 0)),
            all: Vec::with_capacity(4 * fans.len()),
        };
        let corners_of = touched
            .iter()
            .flat_map(|&pi| (0..mesh.polys[pi].pts.len()).map(move |c| (pi, c)));
        for (pi, c) in corners_of {
            let list = list_of((pi, c));
            if list.is_empty() {
                continue;
            }
            let from = placed.all.len() as u32;
            let v = mesh.polys[pi].pts[c];
            let d = growth.reached(v, width);
            let o = mesh.pos[v as usize];
            let nrm = mesh.corner_normal(pi, c);
            for e in list {
                let off = velocity(v, e) * d;
                let at = Some((o + off).as_vec3());
                let (pt, vtx) = match *e {
                    Ent::Stay => (v, Blend::one(mesh.polys[pi].vtx(c))),
                    Ent::Slide(far) => {
                        let pt = *slide_pt.entry((v, far)).or_insert_with(|| {
                            let len = mesh.pos[far as usize].distance(o).max(1e-300);
                            let f = (off.length() / len) as f32;
                            build.add_pt(
                                Blend::weighted(v, &[(v, 1.0 - f), (far, f)]),
                                at,
                                Carrier::Edge(v, far),
                            )
                        });
                        (pt, mesh.vtx_blend(pi, c, off))
                    }
                    Ent::Inset(_) => {
                        let w = mesh.weights(pi, c, off);
                        let p = &mesh.polys[pi];
                        let each = |k: usize| (w[k].0, w[k].1 as f32);
                        let pt = Blend::sum(v, (0..w.len()).map(each).map(|(k, w)| (p.pts[k], w)));
                        let vtx = (0..w.len()).map(each).map(|(k, w)| (p.vtx(k), w));
                        (
                            build.add_pt(pt, at, Carrier::Free),
                            Blend::sum(p.vtx(c), vtx),
                        )
                    }
                };
                placed.all.push(Placed {
                    pt,
                    vtx,
                    normal: nrm,
                });
            }
            placed.span[(pi, c)] = (from, placed.all.len() as u32);
        }

        clock.lap("place");
        // ---- profiles ----
        let mut n = params.segments.clamp(1, 64) as usize;
        let mut kind = params.profile.clone();
        if kind == BevelProfile::Support && n % 2 == 1 {
            report.support_needs_even_segments = true;
            kind = BevelProfile::Chamfer;
        }
        if kind == BevelProfile::Open {
            n = 1;
        }
        let shape = Shape {
            profile: &kind,
            convexity: params.convexity.clamp(-1.0, 1.0) as f64,
        };
        let open = kind == BevelProfile::Open;
        // profile of edge (x, y) at x, from the face with half-edge x -> y to the other face
        let mut profiles: Vec<Option<Side>> = vec![None; mesh.he.slots()];
        let slot_of = |x: u32, y: u32| mesh.he.slot(x, y).expect("bevelled edge");
        let mut patches: Vec<Patch> = Vec::new();
        // extra points between the two entries of a face corner
        let mut inserts: PairMap<Vec<u32>> = PairMap::default();
        if !open {
            // Runs of points work side by side. Each numbers its new points from `base`; joining
            // the runs in order moves those numbers up.
            let base = build.pts.len() as u32;
            let one = |ctx: &mut CornerCtx, (v, (fan, closed)): &(u32, Fan)| {
                let v = *v;
                ctx.v = v;
                let o = mesh.pos[v as usize];
                // profiles in fan order
                let m = fan.len();
                let mut at: Vec<usize> = Vec::new(); // corner before each profile
                for (k, &(pi, c)) in fan.iter().enumerate() {
                    let p = &mesh.polys[pi];
                    if is_b(v, p.pts[p.next(c)]) {
                        at.push(k);
                    }
                }
                let ends_of = |k: usize| {
                    let a = placed[fan[k]].last().expect("entry");
                    let b = placed[fan[(k + 1) % m]].first().expect("entry");
                    (a, b)
                };
                // two strips that share both cut points meet in one mitred curve
                let mitre = at.len() == 2 && {
                    let ((a0, b0), (a1, b1)) = (ends_of(at[0]), ends_of(at[1]));
                    a0.pt == b1.pt && b0.pt == a1.pt
                };
                let mut sides: Vec<Side> = Vec::new();
                for (s, &k) in at.iter().enumerate() {
                    let (pi, c) = fan[k];
                    let p = &mesh.polys[pi];
                    let y = p.pts[p.next(c)];
                    let (a, b) = ends_of(k);
                    let (pa, pb) = (ctx.pos(a.pt), ctx.pos(b.pt));
                    if mitre && s == 1 {
                        let mut rev = sides[0].clone();
                        rev.pts.reverse();
                        std::mem::swap(&mut rev.curve.p0, &mut rev.curve.p2);
                        ctx.profiles.push((slot_of(v, y), rev.clone()));
                        sides.push(rev);
                        continue;
                    }
                    let u = (mesh.pos[y as usize] - o).normalize_or_zero();
                    let ctrl = if mitre {
                        o
                    } else {
                        o + u * 0.5 * ((pa - o).dot(u) + (pb - o).dot(u))
                    };
                    let turn = mesh.normal[pi]
                        .angle_between(mesh.normal[fan[(k + 1) % m].0])
                        .min(3.0);
                    let curve = Curve {
                        p0: pa,
                        k: ctrl,
                        p2: pb,
                        turn,
                        flip: (v > y) != params.flip_profile,
                        straight: false,
                        out: u,
                    };
                    let side = ctx.side(curve, a, b);
                    ctx.profiles.push((slot_of(v, y), side.clone()));
                    sides.push(side);
                }
                ctx.corner(fan, *closed, &at, &sides, &placed, mitre);
            };
            let runs: Vec<CornerCtx> = fans
                .par_chunks(FEW)
                .map(|run| {
                    let mut ctx = CornerCtx {
                        mesh: &mesh,
                        build: &build,
                        shape: &shape,
                        n,
                        v: 0,
                        base,
                        new: Vec::new(),
                        patches: Vec::new(),
                        inserts: Vec::new(),
                        profiles: Vec::new(),
                    };
                    for fan in run {
                        one(&mut ctx, fan);
                    }
                    ctx
                })
                .collect();
            let runs: Vec<_> = runs
                .into_iter()
                .map(|c| (c.new, c.patches, c.inserts, c.profiles))
                .collect();
            for (new, new_patches, new_inserts, new_profiles) in runs {
                let up = build.pts.len() as u32 - base;
                let shift = |p: &mut u32| {
                    if *p >= base {
                        *p += up;
                    }
                };
                build.pts.extend(new);
                patches.extend(new_patches.into_iter().map(|mut p| {
                    p.corners.iter_mut().for_each(|c| shift(&mut c.0));
                    p
                }));
                for (at, mut pts) in new_inserts {
                    pts.iter_mut().for_each(shift);
                    inserts.insert(at, pts);
                }
                for (at, mut side) in new_profiles {
                    side.pts.iter_mut().for_each(shift);
                    profiles[at] = Some(side);
                }
            }
        }

        clock.lap("profiles");
        // ---- rewrite the source faces ----
        let mut normals: Vec<Option<Vec<DVec3>>> = vec![None; build.polys.len()];
        let rewrite = |&pi: &usize| {
            let poly = &mesh.polys[pi];
            let mut pts = Vec::with_capacity(poly.pts.len() + 4);
            let mut vtx = Vec::with_capacity(poly.pts.len() + 4);
            let mut nrm = Vec::with_capacity(poly.pts.len() + 4);
            for c in 0..poly.pts.len() {
                let row = &placed[(pi, c)];
                if row.is_empty() {
                    pts.push(poly.pts[c]);
                    vtx.push(Blend::one(poly.vtx(c)));
                    nrm.push(mesh.corner_normal(pi, c));
                    continue;
                }
                for (k, e) in row.iter().enumerate() {
                    pts.push(e.pt);
                    vtx.push(e.vtx.clone());
                    nrm.push(e.normal);
                    if k == 0
                        && row.len() == 2
                        && let Some(extra) = inserts.get(&key((pi, c)))
                    {
                        let o = mesh.pos[poly.pts[c] as usize];
                        for &q in extra {
                            pts.push(q);
                            let off = build.pos(q).as_dvec3() - o;
                            vtx.push(mesh.vtx_blend(pi, c, off));
                            nrm.push(e.normal);
                        }
                    }
                }
            }
            (poly.prim as usize, pts, vtx, nrm)
        };
        let faces: Vec<_> = touched
            .par_iter()
            .with_min_len(FEW)
            .map(rewrite)
            .collect();
        for (prim, pts, vtx, nrm) in faces {
            let slot = &mut build.polys[prim];
            slot.pts = Some(pts);
            normals[prim] = Some(nrm);
            slot.vtx = vtx;
            slot.touched = true;
        }

        // ---- strips ----
        if !open {
            let strip = |&(v, w): &(u32, u32)| {
                let (fa, ca) = single(mesh.he, v, w).expect("manifold");
                let (fb, cb) = single(mesh.he, w, v).expect("manifold");
                let seam = mesh.is_seam(v, w);
                // (points from face a to face b, blend and normal at each side)
                let end = |x: u32, ka: (usize, usize), kb: (usize, usize), rev: bool| {
                    let far = if x == v { w } else { v };
                    let side = profiles[slot_of(x, far)].as_ref().expect("profile");
                    let last = side.pts.len() - 1;
                    let ra = &placed[ka];
                    let rb = &placed[kb];
                    // at v the face a entry is the last of its corner, at w the first
                    let (a, b) = if rev {
                        (&ra[0], &rb[rb.len() - 1])
                    } else {
                        (&ra[ra.len() - 1], &rb[0])
                    };
                    let to = if seam {
                        mesh.vtx_blend(ka.0, ka.1, side.curve.k - mesh.pos[x as usize])
                    } else {
                        b.vtx.clone()
                    };
                    let row: Vec<(u32, Blend, DVec3)> = (0..=last)
                        .map(|k| {
                            let t = k as f64 / n as f64;
                            (
                                side.pts[if rev { last - k } else { k }],
                                Blend::lerp(&a.vtx, &to, t as f32),
                                slerp(a.normal, b.normal, t),
                            )
                        })
                        .collect();
                    row
                };
                let pa = &mesh.polys[fa];
                let pb = &mesh.polys[fb];
                let rv = end(v, (fa, ca), (fb, pb.next(cb)), false);
                let rw = end(w, (fa, pa.next(ca)), (fb, cb), true);
                let prim = pa.prim;
                (0..n).map(move |k| Patch {
                    corners: [&rw[k], &rv[k], &rv[k + 1], &rw[k + 1]]
                        .map(Clone::clone)
                        .to_vec(),
                    prim,
                    strip: true,
                })
            };
            let strips: Vec<Patch> = edges
                .par_iter()
                .with_min_len(FEW)
                .flat_map_iter(strip)
                .collect();
            patches.extend(strips);
        }
        build.polys.reserve(patches.len());
        normals.reserve(patches.len());
        let split = |p: Patch| {
            let len = p.corners.len();
            let mut pts = Vec::with_capacity(len);
            let mut vtx = Vec::with_capacity(len);
            let mut nrm = Vec::with_capacity(len);
            for (q, b, n) in p.corners {
                pts.push(q);
                vtx.push(b);
                nrm.push(n);
            }
            if (0..len).any(|i| pts[i] == pts[(i + 1) % len]) {
                let mut keep: Vec<Blend> = (0..len as u32).map(Blend::one).collect();
                dedup_cyclic(&mut pts.clone(), &mut keep);
                dedup_cyclic(&mut pts, &mut vtx);
                nrm = keep.iter().map(|b| nrm[b.dom as usize]).collect();
            }
            (pts, vtx, nrm, p.prim, p.strip)
        };
        let faces: Vec<_> = patches
            .into_par_iter()
            .with_min_len(FEW)
            .map(split)
            .collect();
        for (pts, vtx, nrm, prim, strip) in faces {
            if pts.len() < 3 {
                continue;
            }
            let tag = if strip {
                &params.strip_group
            } else {
                &params.corner_group
            };
            build.add_poly(pts, vtx, prim, Some(tag.as_str()));
            normals.push(Some(nrm));
        }

        clock.lap("polygons");
        // ---- close faces that met exactly ----
        if !growth.events.is_empty() {
            report.closed_faces = weld_stops(&mut build, &mut normals, src.point_count, width);
        }
        let tags = [params.strip_group.as_str(), params.corner_group.as_str()];
        build.tag_border_edges(&tags, &params.border_edge_group);
        if open {
            tag_open_edges(&mut build, src.point_count, &params.border_edge_group);
        }
        let again = last.as_ref().and_then(|l| l.again(&build));
        let (mut geo, delta) = match again {
            Some(out) => out,
            None if keep => {
                let done = Emitted::new(build);
                let out = done.output();
                *last = Some(Arc::new(done));
                out
            }
            None => emit_topo(build),
        };
        clock.lap("emit");
        if params.harden_normals
            && let Some(AttrColumn::Vec3(c)) = geo.vertex_attrs.get_mut("N")
        {
            for (prim, nrm) in normals.iter().enumerate() {
                if let (Some(nrm), GeoPrimKind::Polygon { vert_start, .. }) =
                    (nrm, geo.primitives[prim])
                {
                    for (k, n) in nrm.iter().enumerate() {
                        c.set(vert_start as usize + k, n.as_vec3().to_array());
                    }
                }
            }
        }
        write_detail(&mut geo, &report);
        Ok((geo, delta, report))
    }
}

fn mesh_of<'a>(
    src: &'a GeoDetail,
    polys: &'a [Poly],
    he: &'a HalfEdges,
    pos: &'a [DVec3],
    normal: &'a [DVec3],
    smooth: &'a [bool],
) -> Mesh<'a> {
    Mesh {
        polys,
        he,
        pos,
        normal,
        smooth,
        uv: match src.vertex_attrs.get("uv0") {
            Some(AttrColumn::Vec2(c)) => Some(c),
            _ => None,
        },
        vn: match src.vertex_attrs.get("N") {
            Some(AttrColumn::Vec3(c)) => Some(c),
            _ => None,
        },
    }
}

/// Numbers an agent or a graph can read without the report: `bevel_safe_width` (0 = no limit)
/// and `bevel_skipped`.
fn write_detail(geo: &mut GeoDetail, r: &BevelReport) {
    for (name, v) in [
        ("bevel_safe_width", r.safe_width.unwrap_or(0.0)),
        ("bevel_skipped", r.skipped.len() as f32),
    ] {
        geo.ensure_attr(
            AttrDomain::Detail,
            name,
            AttrType::F32,
            AttrInterpRule::CopyParent,
        );
        if let Some(AttrColumn::F32(c)) = geo.detail_attrs.get_mut(name) {
            c.set(0, v);
        }
    }
}

fn tag_open_edges(build: &mut Build<'_>, source_points: usize, name: &str) {
    let mut used: BTreeSet<(u32, u32)> = BTreeSet::new();
    for pts in build.polys.iter().filter_map(|p| p.pts.as_ref()) {
        for i in 0..pts.len() {
            used.insert((pts[i], pts[(i + 1) % pts.len()]));
        }
    }
    let new = |p: u32| p as usize >= source_points;
    let tag = build.name(name);
    let extra: Vec<_> = used
        .iter()
        .filter(|(a, b)| !used.contains(&(*b, *a)) && new(*a) && new(*b))
        .map(|&(a, b)| (tag.clone(), a.min(b), a.max(b)))
        .collect();
    build.edge_tags.extend(extra);
}

/// Joins new points that ended at the same place and removes faces that closed up. Keeps the
/// unjoined mesh when joining would use an edge twice in one direction.
fn weld_stops(
    build: &mut Build<'_>,
    normals: &mut Vec<Option<Vec<DVec3>>>,
    source_points: usize,
    width: f64,
) -> usize {
    let eps = (1e-4 * width) as f32;
    let mut order: Vec<u32> = (source_points as u32..build.pts.len() as u32).collect();
    let at: Vec<Vec3> = (0..build.pts.len() as u32).map(|p| build.pos(p)).collect();
    order.sort_by(|&a, &b| {
        at[a as usize]
            .x
            .total_cmp(&at[b as usize].x)
            .then(a.cmp(&b))
    });
    let mut to: Vec<u32> = (0..build.pts.len() as u32).collect();
    for (i, &p) in order.iter().enumerate() {
        if to[p as usize] != p {
            continue;
        }
        for &q in order[i + 1..]
            .iter()
            .take_while(|&&q| at[q as usize].x - at[p as usize].x <= eps)
        {
            if to[q as usize] == q && at[p as usize].distance(at[q as usize]) <= eps {
                to[q as usize] = p;
            }
        }
    }
    let twice = |polys: &[NewPoly]| {
        let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut n = 0;
        for pts in polys.iter().filter_map(|p| p.pts.as_ref()) {
            for i in 0..pts.len() {
                n += usize::from(!seen.insert((pts[i], pts[(i + 1) % pts.len()])));
            }
        }
        n
    };
    let mut polys = Vec::with_capacity(build.polys.len());
    let mut nrms = Vec::with_capacity(build.polys.len());
    let mut closed = 0;
    for (poly, nrm) in build.polys.iter().zip(normals.iter()) {
        let mut poly = poly.clone();
        let mut nrm = nrm.clone();
        if let (Some(pts), true) = (&mut poly.pts, nrm.is_some()) {
            for p in pts.iter_mut() {
                *p = to[*p as usize];
            }
            let mut idx: Vec<Blend> = (0..pts.len() as u32).map(Blend::one).collect();
            loop {
                let before = pts.len();
                dedup_cyclic(pts, &mut idx);
                // drop needles a, b, a
                if pts.len() >= 3
                    && let Some(i) = (0..pts.len()).find(|&i| pts[i] == pts[(i + 2) % pts.len()])
                {
                    let k = (i + 1) % pts.len();
                    pts.remove(k);
                    idx.remove(k);
                }
                if pts.len() == before {
                    break;
                }
            }
            if pts.len() < 3 {
                closed += 1;
                continue;
            }
            poly.vtx = idx
                .iter()
                .map(|b| poly.vtx[b.dom as usize].clone())
                .collect();
            nrm = nrm.map(|n| idx.iter().map(|b| n[b.dom as usize]).collect());
        }
        polys.push(poly);
        nrms.push(nrm);
    }
    if twice(&polys) > twice(&build.polys) {
        return 0;
    }
    build.polys = polys;
    *normals = nrms;
    closed
}

/// True when all strips roll on one ball, which then gives the exact corner.
fn one_sphere(sides: &[Side]) -> bool {
    let ball = |c: &Curve| {
        let o = c.center();
        (o, c.p0.distance(o), c.p2.distance(o))
    };
    if sides
        .iter()
        .any(|s| s.curve.straight || s.curve.turn < 1e-3)
    {
        return false;
    }
    let (o, r, _) = ball(&sides[0].curve);
    sides.iter().all(|s| {
        let (c, a, b) = ball(&s.curve);
        c.distance(o) < 1e-3 * r && (a - r).abs() < 1e-3 * r && (b - r).abs() < 1e-3 * r
    })
}

/// Smooth fill between the strips: least bending with the border points fixed and the slope of
/// each strip continued into the patch (one row of helper points beyond every side). Solved by
/// conjugate gradients on the squared graph Laplacian.
fn fair_patch(
    sides: &[Side],
    shape: &Shape,
    links: &BTreeSet<(u32, u32)>,
    start: &BTreeMap<u32, DVec3>,
    step: f64,
) -> Vec<(u32, DVec3)> {
    let ids: Vec<u32> = start.keys().copied().collect();
    let free = ids.len();
    let mut row: BTreeMap<u32, usize> = ids.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let mut fixed: Vec<DVec3> = Vec::new(); // border positions
    let mut ghost: Vec<DVec3> = Vec::new(); // helper points summed per border point
    let mut ghosts: Vec<f64> = Vec::new();
    for s in sides {
        let n = s.pts.len() - 1;
        for (k, &p) in s.pts.iter().enumerate() {
            let at = s.curve.eval(k as f64 / n as f64, shape);
            let i = *row.entry(p).or_insert_with(|| {
                fixed.push(at);
                ghost.push(DVec3::ZERO);
                ghosts.push(0.0);
                free + fixed.len() - 1
            });
            if i >= free {
                ghost[i - free] += at + s.curve.out * step;
                ghosts[i - free] += 1.0;
            }
        }
    }
    let total = free + fixed.len();
    let mut near: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (a, b) in links {
        if let (Some(&a), Some(&b)) = (row.get(a), row.get(b)) {
            near[a].push(b);
            near[b].push(a);
        }
    }
    let degree = |i: usize| near[i].len() as f64 + if i < free { 0.0 } else { ghosts[i - free] };
    // Laplacian of a full vector, with or without the constant helper part
    let lap = |x: &[DVec3], helpers: bool| -> Vec<DVec3> {
        (0..total)
            .map(|i| {
                let mut s = near[i].iter().map(|&j| x[j]).sum::<DVec3>();
                if helpers && i >= free {
                    s += ghost[i - free];
                }
                s - x[i] * degree(i)
            })
            .collect()
    };
    let mut x: Vec<DVec3> = ids.iter().map(|p| start[p]).chain(fixed).collect();
    let normal = |y: &[DVec3]| -> Vec<DVec3> {
        let mut z = lap(y, false);
        for v in &mut z[free..] {
            *v = DVec3::ZERO;
        }
        z
    };
    let mut r: Vec<DVec3> = normal(&lap(&x, true)).iter().map(|v| -*v).collect();
    let mut d = r.clone();
    let dot = |a: &[DVec3], b: &[DVec3]| a.iter().zip(b).map(|(p, q)| p.dot(*q)).sum::<f64>();
    let mut rr = dot(&r, &r);
    let goal = rr * 1e-16;
    for _ in 0..(3 * free).min(400) {
        if rr <= goal || rr <= 0.0 {
            break;
        }
        let q = normal(&lap(&d, false));
        let dq = dot(&d, &q);
        if dq <= 0.0 {
            break;
        }
        let a = rr / dq;
        for i in 0..free {
            x[i] += d[i] * a;
            r[i] -= q[i] * a;
        }
        let next = dot(&r, &r);
        let b = next / rr;
        rr = next;
        for i in 0..free {
            d[i] = r[i] + d[i] * b;
        }
    }
    ids.into_iter().zip(x).collect()
}

/// Faces and edges one thread takes at least.
const FEW: usize = 256;

/// A new face: `(point, vertex weights, normal)` per corner.
struct Patch {
    corners: Vec<(u32, Blend, DVec3)>,
    prim: u32,
    strip: bool,
}

struct CornerCtx<'a> {
    mesh: &'a Mesh<'a>,
    build: &'a Build<'a>,
    shape: &'a Shape<'a>,
    n: usize,
    v: u32,
    /// Points made here are numbered from `base`, the length of `build.pts`.
    base: u32,
    new: Vec<NewPt>,
    patches: Vec<Patch>,
    inserts: Vec<((u32, u32), Vec<u32>)>,
    /// Half-edge slot and its profile.
    profiles: Vec<(usize, Side)>,
}

impl CornerCtx<'_> {
    fn pt(&self, p: u32) -> &NewPt {
        match p.checked_sub(self.base) {
            Some(k) => &self.new[k as usize],
            None => &self.build.pts[p as usize],
        }
    }

    fn pos(&self, p: u32) -> DVec3 {
        self.build.pos_of(self.pt(p)).as_dvec3()
    }

    fn add_pt(&mut self, blend: Blend, pos: Vec3) -> u32 {
        self.new.push(NewPt {
            blend,
            pos: Some(pos),
            carrier: Carrier::Free,
            original: false,
        });
        self.base + self.new.len() as u32 - 1
    }

    fn mix(&self, items: &[(f64, &Blend)]) -> Blend {
        let all = items
            .iter()
            .flat_map(|(w, b)| b.w.iter().map(move |&(i, x)| (i, x * *w as f32)));
        Blend::sum(self.v, all)
    }

    /// Points along a side, ends included.
    fn side(&mut self, curve: Curve, a: &Placed, b: &Placed) -> Side {
        let mut pts = vec![a.pt];
        for k in 1..self.n {
            if a.pt == b.pt {
                pts.push(a.pt);
                continue;
            }
            let t = k as f64 / self.n as f64;
            let (ba, bb) = (
                self.pt(a.pt).blend.clone(),
                self.pt(b.pt).blend.clone(),
            );
            let blend = self.mix(&[(1.0 - t, &ba), (t, &bb)]);
            let at = curve.eval(t, self.shape).as_vec3();
            pts.push(self.add_pt(blend, at));
        }
        pts.push(b.pt);
        Side { pts, curve }
    }

    /// Adds a face given in fan order (which runs opposite to the surface winding).
    fn face(&mut self, mut corners: Vec<(u32, Blend, DVec3)>, prim: u32) {
        corners.reverse();
        self.patches.push(Patch {
            corners,
            prim,
            strip: false,
        });
    }

    /// Fills what the strips leave open at this point.
    fn corner(
        &mut self,
        fan: &[(usize, usize)],
        closed: bool,
        at: &[usize],
        sides: &[Side],
        placed: &PlacedCorners,
        mitre: bool,
    ) {
        if mitre || at.is_empty() {
            return;
        }
        let m = fan.len();
        let owner = (0..m)
            .min_by_key(|&k| self.mesh.polys[fan[k].0].prim)
            .expect("fan is not empty");
        let prim = self.mesh.polys[fan[owner].0].prim;
        let seam = fan.iter().any(|&(pi, c)| {
            let p = &self.mesh.polys[pi];
            self.mesh.is_seam(self.v, p.pts[p.next(c)])
        });
        // ---- chains of corner points between consecutive profiles ----
        #[derive(Clone)]
        struct Chain {
            pts: Vec<Placed>,
            /// The face corner that owns the single straight gap of a two-point chain.
            gap: Option<(usize, usize)>,
        }
        let mut chains: Vec<Chain> = Vec::new();
        for (s, &k) in at.iter().enumerate() {
            let stop = at[(s + 1) % at.len()];
            let mut ch = Chain {
                pts: Vec::new(),
                gap: None,
            };
            let mut j = (k + 1) % m;
            loop {
                for (e, q) in placed[fan[j]].iter().enumerate() {
                    if ch.pts.last().is_none_or(|l| l.pt != q.pt) {
                        if e == 1 {
                            ch.gap = Some(fan[j]);
                        }
                        ch.pts.push(q.clone());
                    }
                }
                if j == stop {
                    break;
                }
                if !closed && j == m - 1 {
                    ch.gap = None; // the step over the border
                }
                j = (j + 1) % m;
            }
            // a closed two-point chain over the border has no face beside it
            if !closed && s == at.len() - 1 && ch.pts.len() == 2 {
                let over_border = placed[fan[m - 1]].last().map(|p| p.pt) == Some(ch.pts[0].pt);
                if over_border {
                    ch.gap = None;
                }
            }
            chains.push(ch);
        }
        let own = |this: &Self, p: u32, b: Blend| -> Blend {
            if seam {
                let (pi, c) = fan[owner];
                let off = this.pos(p) - this.mesh.pos[this.v as usize];
                this.mesh.vtx_blend(pi, c, off)
            } else {
                b
            }
        };
        let n = self.n;
        if sides.len() == 1 {
            let (side, chain) = (&sides[0], &chains[0]);
            // chain runs from the profile's end back to its start
            let (b, a) = (&chain.pts[0], chain.pts.last().expect("chain"));
            if chain.pts.len() < 2 {
                return;
            }
            if chain.pts.len() == 2 {
                if let Some(f) = chain.gap {
                    let mut mid = side.pts[1..n].to_vec();
                    mid.reverse();
                    self.inserts.push((key(f), mid));
                }
                return;
            }
            let row: Vec<(u32, Blend, DVec3)> = side
                .pts
                .iter()
                .enumerate()
                .map(|(k, &p)| {
                    let t = k as f64 / n as f64;
                    let w = self.mix_vtx(&[(1.0 - t, &a.vtx), (t, &b.vtx)]);
                    (p, own(self, p, w), slerp(a.normal, b.normal, t))
                })
                .collect();
            let corner = |this: &Self, q: &Placed| (q.pt, own(this, q.pt, q.vtx.clone()), q.normal);
            let apex = corner(self, &chain.pts[1]);
            for k in 0..n {
                self.face(vec![row[k].clone(), row[k + 1].clone(), apex.clone()], prim);
            }
            if chain.pts.len() > 3 {
                let rest = chain.pts[1..].iter().map(|q| corner(self, q)).collect();
                self.face(rest, prim);
            }
            return;
        }
        if sides.len() == 2 {
            let (c0, c1) = (&chains[0], &chains[1]);
            // side 0 runs from the end of chain 1 to the start of chain 0
            let row = |this: &Self, s: &Side, a: &Placed, b: &Placed| -> Vec<_> {
                s.pts
                    .iter()
                    .enumerate()
                    .map(|(k, &p)| {
                        let t = k as f64 / n as f64;
                        let w = this.mix_vtx(&[(1.0 - t, &a.vtx), (t, &b.vtx)]);
                        (p, own(this, p, w), slerp(a.normal, b.normal, t))
                    })
                    .collect::<Vec<_>>()
            };
            let last = |c: &Chain| c.pts[c.pts.len() - 1].clone();
            let r0 = row(self, &sides[0], &last(c1), &c0.pts[0]);
            let r1 = row(self, &sides[1], &last(c0), &c1.pts[0]);
            for k in 0..n {
                let cell = vec![
                    r0[k].clone(),
                    r0[k + 1].clone(),
                    r1[n - k - 1].clone(),
                    r1[n - k].clone(),
                ];
                self.face(cell, prim);
            }
            for c in [c0, c1] {
                if c.pts.len() > 2 {
                    let f = c
                        .pts
                        .iter()
                        .map(|q| (q.pt, own(self, q.pt, q.vtx.clone()), q.normal))
                        .collect();
                    self.face(f, prim);
                }
            }
            return;
        }
        // ---- three or more strips: n-sided grid ----
        let mut all: Vec<Side> = Vec::new();
        let mut corner: Vec<Placed> = Vec::new(); // start corner of each side
        for (s, side) in sides.iter().enumerate() {
            let before = &chains[(s + sides.len() - 1) % sides.len()];
            corner.push(before.pts[before.pts.len() - 1].clone());
            all.push(side.clone());
            let ch = &chains[s];
            if ch.pts.len() < 2 {
                continue;
            }
            let (a, b) = (ch.pts[0].clone(), ch.pts[ch.pts.len() - 1].clone());
            let (pa, pb) = (self.pos(a.pt), self.pos(b.pt));
            let line = Curve {
                p0: pa,
                k: (pa + pb) * 0.5,
                p2: pb,
                turn: 0.0,
                flip: false,
                straight: true,
                out: self.chord_out(pa, pb, a.normal, &corner),
            };
            let filler = self.side(line, &a, &b);
            if ch.pts.len() == 2 {
                if let Some(f) = ch.gap {
                    self.inserts.push((key(f), filler.pts[1..n].to_vec()));
                }
            } else {
                let mut f: Vec<_> = ch
                    .pts
                    .iter()
                    .map(|q| (q.pt, own(self, q.pt, q.vtx.clone()), q.normal))
                    .collect();
                for k in (1..n).rev() {
                    let t = k as f64 / n as f64;
                    let w = self.mix_vtx(&[(1.0 - t, &a.vtx), (t, &b.vtx)]);
                    f.push((filler.pts[k], own(self, filler.pts[k], w), a.normal));
                }
                self.face(f, prim);
            }
            corner.push(a);
            all.push(filler);
        }
        self.grid(&all, &corner, prim, seam, &own);
    }

    /// Direction across a straight patch side, inside the face and away from the patch.
    fn chord_out(&self, a: DVec3, b: DVec3, face: DVec3, corner: &[Placed]) -> DVec3 {
        let d = face.cross(b - a).normalize_or_zero();
        let inner = corner.iter().map(|c| self.pos(c.pt)).sum::<DVec3>() / corner.len() as f64;
        if d.dot(inner - a) > 0.0 { -d } else { d }
    }

    fn mix_vtx(&self, items: &[(f64, &Blend)]) -> Blend {
        let w = items
            .iter()
            .flat_map(|(f, b)| b.w.iter().map(move |&(i, x)| (i, x * *f as f32)));
        let dom = items
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0, |i| i.1.dom);
        Blend::sum(dom, w)
    }

    /// Quad grid over an n-sided hole. `corner[i]` is where side `i` starts.
    fn grid(
        &mut self,
        sides: &[Side],
        corner: &[Placed],
        prim: u32,
        seam: bool,
        own: &dyn Fn(&Self, u32, Blend) -> Blend,
    ) {
        let (ns, n) = (sides.len(), self.n);
        let half = n as f64 * 0.5;
        let m = n / 2;
        let flat = Shape {
            profile: &BevelProfile::Chamfer,
            convexity: 0.0,
        };
        let rolling = matches!(self.shape.profile, BevelProfile::Round);
        let shape = Shape {
            profile: self.shape.profile,
            convexity: if rolling { 1.0 } else { self.shape.convexity },
        };
        let mids: Vec<DVec3> = sides.iter().map(|s| s.curve.eval(0.5, &shape)).collect();
        let flat_mids: Vec<DVec3> = sides.iter().map(|s| s.curve.eval(0.5, &flat)).collect();
        let mean = |v: &[DVec3]| v.iter().sum::<DVec3>() / v.len() as f64;
        let nrm_mid: Vec<DVec3> = (0..ns)
            .map(|i| slerp(corner[i].normal, corner[(i + 1) % ns].normal, 0.5))
            .collect();
        let nrm_c = mean(&nrm_mid);
        let center = if matches!(self.shape.profile, BevelProfile::Support) {
            self.mesh.pos[self.v as usize]
        } else {
            mean(&mids)
        };
        let flat_center = mean(&flat_mids);
        // Bilinearly blended patch: outer sides are curves, inner sides straight rays.
        let coons = |i: usize, u: f64, w: f64, sh: &Shape, mid: &[DVec3], c: DVec3| -> DVec3 {
            let j = (i + ns - 1) % ns;
            let lo = sides[i].curve.eval(u * 0.5, sh);
            let le = sides[j].curve.eval(1.0 - w * 0.5, sh);
            let hi = mid[j].lerp(c, u);
            let ri = mid[i].lerp(c, w);
            let q = sides[i].curve.p0;
            let bil = (q * (1.0 - u) + mid[i] * u) * (1.0 - w) + (mid[j] * (1.0 - u) + c * u) * w;
            lo * (1.0 - w) + hi * w + le * (1.0 - u) + ri * u - bil
        };
        let place = |i: usize, u: f64, w: f64| -> DVec3 {
            let p = coons(i, u, w, &shape, &mids, center);
            if !rolling {
                return p;
            }
            // pull towards the rolling-ball sphere of each side, nearest side strongest
            let j = (i + ns - 1) % ns;
            let (mut sum, mut tot) = (DVec3::ZERO, 0.0);
            for (k, s) in sides.iter().enumerate() {
                let dist = if k == i {
                    w
                } else if k == j {
                    u
                } else {
                    1.0
                };
                let wt = 1.0 / (dist * dist).max(1e-12);
                let q = if s.curve.straight || s.curve.turn < 1e-3 {
                    p
                } else {
                    let c = s.curve.center();
                    let r = 0.5 * (s.curve.p0.distance(c) + s.curve.p2.distance(c));
                    c + (p - c).normalize_or_zero() * r
                };
                sum += q * wt;
                tot += wt;
            }
            let round = sum / tot;
            let base = coons(i, u, w, &flat, &flat_mids, flat_center);
            base + (round - base) * self.shape.convexity
        };
        // weights and normal at (u, w) of wedge i
        let vtx: Vec<Blend> = corner.iter().map(|c| c.vtx.clone()).collect();
        let info = |this: &Self, p: u32, i: usize, u: f64, w: f64| -> (u32, Blend, DVec3) {
            let j = (i + ns - 1) % ns;
            let k = (i + 1) % ns;
            let (a, b, c, d) = ((1.0 - u) * (1.0 - w), u * (1.0 - w), (1.0 - u) * w, u * w);
            let mut wt = vec![d / ns as f64; ns];
            wt[i] += a + 0.5 * (b + c);
            wt[k] += 0.5 * b;
            wt[j] += 0.5 * c;
            let items: Vec<(f64, &Blend)> = wt.iter().copied().zip(&vtx).collect();
            // along a seam the owner face decides, so the mix would be thrown away
            let blend = if seam {
                vtx[i].clone()
            } else {
                this.mix_vtx(&items)
            };
            let lo = slerp(corner[i].normal, corner[k].normal, u * 0.5);
            let le = slerp(corner[j].normal, corner[i].normal, 1.0 - w * 0.5);
            let hi = nrm_mid[j].lerp(nrm_c, u);
            let ri = nrm_mid[i].lerp(nrm_c, w);
            let bil = (corner[i].normal * (1.0 - u) + nrm_mid[i] * u) * (1.0 - w)
                + (nrm_mid[j] * (1.0 - u) + nrm_c * u) * w;
            let nn = lo * (1.0 - w) + hi * w + le * (1.0 - u) + ri * u - bil;
            (p, own(this, p, blend), nn.normalize_or(corner[i].normal))
        };
        // ---- points: wedge i, s steps along side i, t steps back along side i - 1 ----
        let cell = |i: usize, s: usize, t: usize| (i * (m + 1) + s) * (m + 1) + t;
        let mut id = vec![0u32; ns * (m + 1) * (m + 1)];
        for i in 0..ns {
            let j = (i + ns - 1) % ns;
            for s in 0..=m {
                for t in 0..=m {
                    let p = if t == 0 {
                        sides[i].pts[s]
                    } else if s == 0 {
                        sides[j].pts[n - t]
                    } else if n % 2 == 0 && s == m && t == m && i > 0 {
                        id[cell(0, m, m)]
                    } else if n % 2 == 0 && t == m && i > 0 {
                        // shared ray with the previous wedge
                        id[cell(j, m, s)]
                    } else if n % 2 == 0 && s == m && i == ns - 1 {
                        id[cell(0, t, m)]
                    } else {
                        let (u, w) = (s as f64 / half, t as f64 / half);
                        let at = place(i, u, w).as_vec3();
                        let blends: Vec<Blend> = corner
                            .iter()
                            .map(|c| self.pt(c.pt).blend.clone())
                            .collect();
                        let k = (i + 1) % ns;
                        let mut wt = vec![u * w / ns as f64; ns];
                        wt[i] += (1.0 - u) * (1.0 - w) + 0.5 * (u * (1.0 - w) + (1.0 - u) * w);
                        wt[k] += 0.5 * u * (1.0 - w);
                        wt[j] += 0.5 * (1.0 - u) * w;
                        let items: Vec<_> = wt.iter().copied().zip(&blends).collect();
                        let blend = self.mix(&items);
                        self.add_pt(blend, at)
                    };
                    id[cell(i, s, t)] = p;
                }
            }
        }
        if rolling && n >= 2 && !one_sphere(sides) {
            let mut base: BTreeMap<u32, DVec3> = BTreeMap::new();
            for (k, &p) in id.iter().enumerate() {
                let (i, s, t) = (k / (m + 1) / (m + 1), k / (m + 1) % (m + 1), k % (m + 1));
                if s > 0 && t > 0 {
                    let (u, w) = (s as f64 / half, t as f64 / half);
                    base.entry(p)
                        .or_insert_with(|| coons(i, u, w, &flat, &flat_mids, flat_center));
                }
            }
            let start: BTreeMap<u32, DVec3> = base.keys().map(|&p| (p, self.pos(p))).collect();
            let reach = mids.iter().map(|q| q.distance(center)).sum::<f64>() / ns as f64;
            let mut links: BTreeSet<(u32, u32)> = BTreeSet::new();
            let mut link = |a: u32, b: u32| {
                links.insert((a.min(b), a.max(b)));
            };
            for i in 0..ns {
                for s in 0..=m {
                    for t in 0..=m {
                        if s < m {
                            link(id[cell(i, s, t)], id[cell(i, s + 1, t)]);
                        }
                        if t < m {
                            link(id[cell(i, s, t)], id[cell(i, s, t + 1)]);
                        }
                    }
                }
                if n % 2 == 1 {
                    for t in 0..=m {
                        link(id[cell(i, m, t)], id[cell((i + 1) % ns, t, m)]);
                    }
                }
            }
            let fair = fair_patch(sides, &shape, &links, &start, reach / half);
            for (p, q) in fair {
                let b = base[&p];
                // inner points are always made here
                let k = (p - self.base) as usize;
                self.new[k].pos = Some((b + (q - b) * self.shape.convexity).as_vec3());
            }
        }
        let c = |this: &Self, i: usize, s: usize, t: usize| {
            info(this, id[cell(i, s, t)], i, s as f64 / half, t as f64 / half)
        };
        for i in 0..ns {
            let k = (i + 1) % ns;
            for s in 0..m {
                for t in 0..m {
                    // fan order: along the side first
                    let f = vec![
                        c(self, i, s, t),
                        c(self, i, s + 1, t),
                        c(self, i, s + 1, t + 1),
                        c(self, i, s, t + 1),
                    ];
                    self.face(f, prim);
                }
            }
            if n % 2 == 1 {
                for t in 0..m {
                    let f = vec![
                        c(self, i, m, t),
                        c(self, k, t, m),
                        c(self, k, t + 1, m),
                        c(self, i, m, t + 1),
                    ];
                    self.face(f, prim);
                }
            }
        }
        if n % 2 == 1 {
            let f = (0..ns).map(|i| c(self, i, m, m)).collect();
            self.face(f, prim);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Width slider
// ---------------------------------------------------------------------------------------------

/// Re-uses the topology of a bevel while its width changes.
///
/// Until the first collision every new point and every blended attribute moves linearly with
/// the width, so two cooks fix all of them.
#[derive(Clone, Debug)]
pub struct BevelSlider {
    low: GeoDetail,
    high: GeoDetail,
    w_low: f64,
    w_high: f64,
    /// Largest width this slider can show.
    pub max_width: f32,
}

impl BevelSlider {
    /// `None` when nothing would be bevelled.
    pub fn new(src: &GeoDetail, params: &BevelParams) -> Result<Option<Self>, BevelError> {
        let (_, _, r) = bevel(src, params)?;
        if r.beveled_edges == 0 || r.width <= 0.0 {
            return Ok(None);
        }
        let max = r.safe_width.unwrap_or(r.width * 4.0) as f64;
        let cook = |w: f64| {
            let p = BevelParams {
                width: Some(w as f32),
                ..params.clone()
            };
            bevel(src, &p).map(|r| r.0)
        };
        let (w_low, w_high) = (max * 0.25, max * 0.75);
        let (low, high) = (cook(w_low)?, cook(w_high)?);
        if low.point_count != high.point_count || low.vertex_count != high.vertex_count {
            return Ok(None);
        }
        Ok(Some(Self {
            low,
            high,
            w_low: w_low as f32 as f64,
            w_high: w_high as f32 as f64,
            max_width: max as f32,
        }))
    }

    /// Geometry at `width`, or `None` beyond [`Self::max_width`], where a full cook is needed.
    pub fn at(&self, width: f32) -> Option<GeoDetail> {
        if !(width > 0.0 && width < self.max_width) {
            return None;
        }
        let s = ((width as f64 - self.w_low) / (self.w_high - self.w_low)) as f32;
        let mut out = self.high.clone();
        for domain in [AttrDomain::Point, AttrDomain::Vertex] {
            let rules: BTreeMap<String, AttrInterpRule> = out
                .domain_attrs(domain)
                .keys()
                .map(|k| (k.clone(), out.get_attr_interp_rule(domain, k)))
                .collect();
            for (name, col) in out.domain_attrs_mut(domain).iter_mut() {
                if name != "P"
                    && !matches!(
                        rules[name],
                        AttrInterpRule::Lerp | AttrInterpRule::Barycentric
                    )
                {
                    continue;
                }
                let low = &self.low.domain_attrs(domain)[name];
                match (col, low) {
                    (AttrColumn::F32(d), AttrColumn::F32(l)) => {
                        for i in 0..d.len {
                            let (x, y) = (d.get_or_default(i), l.get_or_default(i));
                            d.set(i, y + (x - y) * s);
                        }
                    }
                    (AttrColumn::Vec2(d), AttrColumn::Vec2(l)) => mix(d, l, s),
                    (AttrColumn::Vec3(d), AttrColumn::Vec3(l)) => mix(d, l, s),
                    (AttrColumn::Vec4(d), AttrColumn::Vec4(l)) => mix(d, l, s),
                    _ => {}
                }
            }
        }
        Some(out)
    }
}

/// `d = l + (d - l) * s` for every element, page by page.
fn mix<const N: usize>(d: &mut PagedColumn<[f32; N]>, l: &PagedColumn<[f32; N]>, s: f32) {
    let f = |x: &mut [f32; N], y: &[f32; N]| {
        for k in 0..N {
            x[k] = y[k] + (x[k] - y[k]) * s;
        }
    };
    let len = d.len;
    for (pi, (dp, lp)) in d.pages.iter_mut().zip(&l.pages).enumerate() {
        if let (AttrPage::Constant(x), AttrPage::Constant(y)) = (&mut *dp, lp) {
            f(x, y);
            continue;
        }
        if let AttrPage::Constant(x) = dp {
            let n = (len - pi * PAGE_SIZE).min(PAGE_SIZE);
            *dp = AttrPage::Dense(Arc::new(vec![*x; n]));
        }
        if let AttrPage::Dense(v) = dp {
            for (i, x) in Arc::make_mut(v).iter_mut().enumerate() {
                match lp {
                    AttrPage::Constant(y) => f(x, y),
                    AttrPage::Dense(w) => {
                        if let Some(y) = w.get(i) {
                            f(x, y);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::GroupDomain;
    use crate::geo_fingerprint::content_hash as hash_geometry;
    use crate::primitives::{primitive_cube, primitive_cylinder, primitive_grid};
    use crate::sop_dag::{SopCache, SopDag, SopOp};
    use crate::sop_modeling::{SubdivideParams, manifold_report, subdivide};
    use crate::wrangle_vm::WrangleEvalContext;

    fn cube() -> GeoDetail {
        let mut g = GeoDetail::from_polymesh(&primitive_cube(1.0));
        g.rebuild_edge_table();
        g
    }

    fn pts_of(g: &GeoDetail, p: &Poly) -> Vec<Vec3> {
        p.pts
            .iter()
            .map(|&q| g.point_position(q as usize))
            .collect()
    }

    fn volume(g: &GeoDetail) -> f32 {
        collect_polys(g)
            .iter()
            .map(|p| {
                let q = pts_of(g, p);
                (1..q.len() - 1)
                    .map(|i| q[0].dot(q[i].cross(q[i + 1])) / 6.0)
                    .sum::<f32>()
            })
            .sum()
    }

    fn group(g: &GeoDetail, name: &str) -> usize {
        g.prim_groups.get(name).map_or(0, |g| g.count_ones())
    }

    fn cook(g: &GeoDetail, p: &BevelParams) -> (GeoDetail, BevelReport) {
        let (out, _, r) = bevel(g, p).unwrap();
        let again = bevel(g, p).unwrap().0;
        assert_eq!(hash_geometry(&out), hash_geometry(&again), "repeat cook");
        (out, r)
    }

    fn with(width: f32, segments: u32) -> BevelParams {
        BevelParams {
            width: Some(width),
            segments,
            ..Default::default()
        }
    }

    fn pick(g: &mut GeoDetail, f: impl Fn(Vec3, Vec3) -> bool) {
        g.rebuild_edge_table();
        let hit: Vec<usize> = g
            .edge_table
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                f(
                    g.point_position(e[0] as usize),
                    g.point_position(e[1] as usize),
                )
            })
            .map(|(i, _)| i)
            .collect();
        assert!(!hit.is_empty());
        for i in hit {
            g.set_group_member(GroupDomain::Edge, "sel", i, true);
        }
    }

    fn sel(width: f32, segments: u32) -> BevelParams {
        BevelParams {
            edge_group: Some("sel".into()),
            ..with(width, segments)
        }
    }

    fn watertight(g: &GeoDetail, what: &str) {
        let r = manifold_report(g);
        assert!(r.is_watertight() && r.orphan_points == 0, "{what}: {r:?}");
    }

    #[test]
    fn rounded_cube_has_quad_corners_on_the_sphere() {
        let (out, r) = cook(&cube(), &with(0.1, 4));
        assert_eq!((out.prim_count, out.point_count), (150, 152));
        assert_eq!(
            (group(&out, "bevel_edge"), group(&out, "bevel_corner")),
            (48, 96)
        );
        watertight(&out, "cube");
        assert_eq!(r.beveled_edges, 12);
        assert!((r.safe_width.unwrap() - 0.5).abs() < 1e-6);
        let polys = collect_polys(&out);
        assert!(polys.iter().all(|p| p.pts.len() == 4));
        let mut worst = 0.0f32;
        for p in &polys {
            if out.prim_groups["bevel_corner"].contains(p.prim as usize) {
                for q in pts_of(&out, p) {
                    let c = q.signum() * 0.4;
                    worst = worst.max((q.distance(c) - 0.1).abs());
                }
            }
        }
        assert!(worst < 1e-4, "corner points off the sphere by {worst}");
        // rounded box volume from below; odd rows give one centre polygon per corner
        let (r, t) = (0.1f32, 0.8f32);
        let pi = std::f32::consts::PI;
        let exact = t * t * t + 6.0 * t * t * r + 3.0 * pi * r * r * t + 4.0 / 3.0 * pi * r * r * r;
        assert!((volume(&cook(&cube(), &with(0.1, 16)).0) - exact).abs() < 2e-4);
        let (odd, _) = cook(&cube(), &with(0.1, 3));
        watertight(&odd, "odd");
        assert_eq!(group(&odd, "bevel_corner"), 8 * (3 * 2 + 1));
        let (one, _) = cook(&cube(), &with(0.1, 1));
        assert_eq!(group(&one, "bevel_corner"), 8);
        watertight(&one, "one row");
    }

    fn slab(h: f32) -> GeoDetail {
        let mut g = cube();
        for p in 0..g.point_count {
            let q = g.point_position(p);
            g.set_point_position(p, Vec3::new(q.x, q.y * h, q.z));
        }
        g
    }

    /// Faces turned against the source solid: the normal must point away from the centre.
    fn inverted(g: &GeoDetail) -> usize {
        collect_polys(g)
            .iter()
            .filter(|p| {
                let q = pts_of(g, p);
                let c = q.iter().sum::<Vec3>() / q.len() as f32;
                newell_pos(&q).dot(c) < -1e-9
            })
            .count()
    }

    #[test]
    fn slab_stops_at_half_its_height() {
        let g = slab(0.1);
        for n in [1, 2, 3, 4] {
            let (out, r) = cook(&g, &with(0.08, n));
            assert_eq!(inverted(&out), 0);
            assert!((r.safe_width.unwrap() - 0.05).abs() < 1e-6);
            assert!((r.stops[0].width - 0.05).abs() < 1e-6);
            assert_eq!(r.stops[0].kind, FrontEventKind::EdgeCollapse);
            assert_eq!((r.stopped_points, r.closed_faces >= 4), (8, true));
            watertight(&out, "slab");
            // every strip is exactly 0.05 wide on the big faces
            for p in collect_polys(&out).iter().filter(|p| p.prim < 6) {
                for q in pts_of(&out, p) {
                    if (q.y.abs() - 0.05).abs() < 1e-6 {
                        assert!((q.x.abs() - 0.45).abs() < 1e-5 && (q.z.abs() - 0.45).abs() < 1e-5);
                    }
                }
            }
        }
        // a width far beyond the object closes a cube into a ball of radius 0.5
        let (ball, _) = cook(&cube(), &with(9.0, 4));
        watertight(&ball, "ball");
        for p in 0..ball.point_count {
            assert!((ball.point_position(p).length() - 0.5).abs() < 1e-5);
        }
        let all = BevelParams {
            stop: StopPolicy::All,
            ..with(0.08, 2)
        };
        assert_eq!(cook(&g, &all).1.stopped_points, 8);
    }

    #[test]
    fn fold_is_bevelled_to_both_borders() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 4));
        for p in 0..g.point_count {
            let q = g.point_position(p);
            if q.z > 1e-6 {
                g.set_point_position(p, Vec3::new(q.x, q.y + q.z, 0.0));
            }
        }
        g.rebuild_edge_table();
        let before = manifold_report(&g);
        for n in [1, 2, 3] {
            let (out, r) = cook(&g, &with(0.05, n));
            assert_eq!((r.beveled_edges, r.skipped.len()), (4, 0));
            let m = manifold_report(&out);
            assert_eq!((m.non_manifold_edges, m.inconsistent_edges), (0, 0));
            assert_eq!(group(&out, "bevel_edge"), 4 * n as usize);
            assert_eq!(group(&out, "bevel_corner"), 0);
            assert_eq!(m.boundary_edges, before.boundary_edges + 2 * n as usize);
            // one closed border loop
            let polys = collect_polys(&out);
            let he = half_edges(&polys);
            let next: BTreeMap<u32, u32> = he
                .keys()
                .filter(|(a, b)| !he.contains_key(&(*b, *a)))
                .map(|(a, b)| (b, a))
                .collect();
            let start = *next.keys().next().unwrap();
            let (mut c, mut k) = (next[&start], 1);
            while c != start {
                c = next[&c];
                k += 1;
            }
            assert_eq!((k, next.len()), (m.boundary_edges, m.boundary_edges));
        }
    }

    #[test]
    fn hardened_normals_keep_the_big_faces_flat() {
        let (out, _) = cook(
            &cube(),
            &BevelParams {
                profile: BevelProfile::Chamfer,
                ..with(0.1, 1)
            },
        );
        let Some(AttrColumn::Vec3(nc)) = out.vertex_attrs.get("N") else {
            panic!("no normals")
        };
        for p in collect_polys(&out) {
            let f = newell_pos(&pts_of(&out, &p)).normalize();
            for k in 0..p.pts.len() {
                let n = Vec3::from_array(nc.get_or_default(p.vtx(k) as usize));
                if p.prim < 6 {
                    assert!(n.distance(f) < 1e-6);
                } else {
                    // strips take the normal of the big face they touch
                    assert!((n.abs().max_element() - 1.0).abs() < 1e-6);
                }
            }
        }
        // round: normals equal the sphere and cylinder normals
        let (out, _) = cook(&cube(), &with(0.1, 4));
        let Some(AttrColumn::Vec3(nc)) = out.vertex_attrs.get("N") else {
            panic!("no normals")
        };
        for p in collect_polys(&out) {
            for (k, q) in pts_of(&out, &p).iter().enumerate() {
                let n = Vec3::from_array(nc.get_or_default(p.vtx(k) as usize));
                let e = (*q - q.clamp(Vec3::splat(-0.4), Vec3::splat(0.4))).normalize();
                assert!(n.dot(e) > 0.995, "{n} vs {e}");
            }
        }
    }

    #[test]
    fn support_loops_keep_the_silhouette_and_the_corner() {
        let p = BevelParams {
            profile: BevelProfile::Support,
            ..with(0.02, 2)
        };
        let (out, r) = cook(&cube(), &p);
        watertight(&out, "support");
        assert!(!r.support_needs_even_segments);
        assert!((volume(&out) - 1.0).abs() < 1e-5, "{}", volume(&out));
        let two = SubdivideParams {
            levels: 2,
            ..Default::default()
        };
        let (sub, _) = subdivide(&out, &two).unwrap();
        let near = (0..sub.point_count)
            .map(|i| sub.point_position(i).distance(Vec3::splat(0.5)))
            .fold(f32::MAX, f32::min);
        assert!(near < 0.02, "corner moved {near}");
        let odd = BevelParams { segments: 3, ..p };
        assert!(cook(&cube(), &odd).1.support_needs_even_segments);
    }

    #[test]
    fn strips_never_mix_uv_islands() {
        // every cube face is its own full-square island; shift them apart to tell them apart
        let mut g = cube();
        if let Some(AttrColumn::Vec2(c)) = g.vertex_attrs.get_mut("uv0") {
            for v in 0..24 {
                let q = c.get_or_default(v);
                c.set(v, [q[0] + 10.0 * (v / 4) as f32, q[1]]);
            }
        }
        for n in [1, 2, 3, 4] {
            let (out, _) = cook(&g, &with(0.1, n));
            let Some(AttrColumn::Vec2(c)) = out.vertex_attrs.get("uv0") else {
                panic!("no uv")
            };
            for p in collect_polys(&out) {
                let uv: Vec<[f32; 2]> = (0..p.pts.len())
                    .map(|k| c.get_or_default(p.vtx(k) as usize))
                    .collect();
                let island = (uv[0][0] / 10.0 + 0.01).floor();
                for q in &uv {
                    let u = q[0] - 10.0 * island;
                    assert!(
                        (-1e-4..=1.0001).contains(&u) && (-1e-4..=1.0001).contains(&q[1]),
                        "corner outside its island: {uv:?}"
                    );
                    if p.prim < 6 {
                        assert!(
                            (0.0999..=0.9001).contains(&u) && (0.0999..=0.9001).contains(&q[1])
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn single_edges_plain_ends_and_flat_edges() {
        // one cube edge: its arc is let into the end faces, nothing else is needed
        let mut g = cube();
        pick(&mut g, |a, b| a.x + b.x > 0.9 && a.y + b.y > 0.9);
        let (out, _) = cook(&g, &sel(0.1, 4));
        watertight(&out, "one edge");
        assert_eq!((out.prim_count, group(&out, "bevel_corner")), (10, 0));
        // three edges at one corner
        let mut g = cube();
        pick(&mut g, |a, b| {
            a.min(b).x + a.max(b).x > 0.9 && a.min_element() + b.min_element() > -0.1
        });
        for n in 1..=5 {
            watertight(&cook(&g, &sel(0.1, n)).0, "three edges");
        }
        // two edges at one corner, and a rim
        let mut g = cube();
        pick(&mut g, |a, b| {
            a.y + b.y > 0.9 && (a.x + b.x > 0.9 || a.z + b.z > 0.9)
        });
        for n in 1..=4 {
            let (out, _) = cook(&g, &sel(0.1, n));
            watertight(&out, "two edges");
            assert_eq!(inverted(&out), 0);
        }
        // part of a flat grid: every way a strip can end or meet on a border
        for pattern in 0..60u32 {
            let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 4));
            g.rebuild_edge_table();
            let mut r = crate::offset_events::tests::Rng(pattern as u64 * 131 + 7);
            for i in 0..g.edge_table.len() {
                if r.f() < 0.4 {
                    g.set_group_member(GroupDomain::Edge, "sel", i, true);
                }
            }
            for n in 1..=4 {
                let (out, rep) = cook(&g, &sel(0.05, n));
                let m = manifold_report(&out);
                assert_eq!(
                    (m.non_manifold_edges, m.inconsistent_edges),
                    (0, 0),
                    "{pattern}/{n}"
                );
                assert!(rep.skipped.iter().all(|s| s.1 == BevelSkip::OpenEdge));
                // still a flat unit square with one border
                let area: f32 = collect_polys(&out)
                    .iter()
                    .map(|p| {
                        let a = newell_pos(&pts_of(&out, p)).y * 0.5; // the grid faces up
                        assert!(
                            a > -1e-6,
                            "{pattern}/{n}: face {} turned over: {:?}",
                            p.prim,
                            pts_of(&out, p)
                        );
                        a
                    })
                    .sum();
                assert!((area - 1.0).abs() < 1e-3, "{pattern}/{n}: area {area}");
                assert_eq!(m.orphan_points, 0);
            }
        }
    }

    /// Largest turn between neighbouring faces, degrees.
    fn roughest_edge(g: &GeoDetail) -> f32 {
        let polys = collect_polys(g);
        let n: Vec<Vec3> = polys
            .iter()
            .map(|p| newell_pos(&pts_of(g, p)).normalize())
            .collect();
        let he = half_edges(&polys);
        he.iter()
            .filter_map(|((a, b), u)| he.get(&(b, a)).map(|w| n[u[0].0].dot(n[w[0].0])))
            .map(|c| c.clamp(-1.0, 1.0).acos().to_degrees())
            .fold(0.0, f32::max)
    }

    #[test]
    fn uneven_corners_stay_smooth() {
        // a sheared, tapered box has eight different corners
        let mut g = cube();
        for p in 0..8 {
            let q = g.point_position(p);
            let k = 1.0 + 0.35 * q.y;
            g.set_point_position(p, Vec3::new(q.x * k + 0.3 * q.y, q.y, q.z * k - 0.2 * q.x));
        }
        let before = roughest_edge(&g);
        for (n, limit) in [(4, 40.0), (8, 22.0), (12, 16.0)] {
            let (out, _) = cook(&g, &with(0.12, n));
            watertight(&out, "uneven");
            let r = roughest_edge(&out);
            assert!(
                r < limit,
                "{n} rows: {r} deg between faces (source {before})"
            );
        }
    }

    #[test]
    fn cylinder_and_reflex_corners() {
        let g = GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 24));
        for n in 1..=4 {
            let (out, r) = cook(&g, &with(0.05, n));
            watertight(&out, "cylinder");
            assert_eq!(r.beveled_edges, 48);
            assert_eq!(group(&out, "bevel_edge"), 48 * n as usize);
            assert_eq!(group(&out, "bevel_corner"), 0);
        }
        // L-shaped prism with n-gon caps
        let l = [(0., 0.), (2., 0.), (2., 1.), (1., 1.), (1., 2.), (0., 2.)];
        let mut g = GeoDetail::new();
        for y in [0.0, 1.0] {
            for (x, z) in l {
                g.add_point(Vec3::new(x, y, z));
            }
        }
        g.add_polygon(&[0, 1, 2, 3, 4, 5], &[], None, 0, false);
        g.add_polygon(&[11, 10, 9, 8, 7, 6], &[], None, 0, false);
        for i in 0..6u32 {
            let j = (i + 1) % 6;
            g.add_polygon(&[i, i + 6, j + 6, j], &[], None, 0, false);
        }
        g.rebuild_edge_table();
        assert!((volume(&g) - 3.0).abs() < 1e-5);
        // two convex edges and one concave edge meet at the inner corners
        let rough = [4, 8, 16].map(|n| roughest_edge(&cook(&g, &with(0.1, n)).0));
        assert!(rough[1] < 30.0 && rough[2] < 21.0, "{rough:?}");
        for n in 1..=5 {
            let (out, r) = cook(&g, &with(0.1, n));
            watertight(&out, "L");
            assert_eq!(r.beveled_edges, 18);
            assert!(volume(&out) < 3.0 && volume(&out) > 2.8, "{}", volume(&out));
            // far too wide still closes
            let (out, r) = cook(&g, &with(3.0, n));
            assert!((r.safe_width.unwrap() - 0.5).abs() < 1e-6);
            let m = manifold_report(&out);
            assert_eq!((m.boundary_edges, m.inconsistent_edges), (0, 0));
        }
    }

    #[test]
    fn bad_input_gives_reasons_not_panics() {
        let empty = GeoDetail::new();
        assert_eq!(cook(&empty, &BevelParams::default()).0.prim_count, 0);
        let e = bevel(&cube(), &sel(0.1, 1)).unwrap_err();
        assert!(e.to_string().contains("does not exist"));
        assert_eq!(
            bevel(&cube(), &with(-1.0, 1)).unwrap_err(),
            BevelError::BadWidth(-1.0)
        );
        assert!(bevel(&cube(), &with(f32::NAN, 1)).is_err());
        let mut nan = cube();
        nan.set_point_position(3, Vec3::NAN);
        assert_eq!(
            bevel(&nan, &with(0.1, 1)).unwrap_err(),
            BevelError::NotFinite(3)
        );
        // three faces on one edge
        let mut g = GeoDetail::new();
        for p in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_Y] {
            g.add_point(p);
        }
        for t in [[0, 1, 2], [1, 0, 3], [0, 1, 4]] {
            g.add_polygon(&t, &[], None, 0, false);
        }
        pick(&mut g, |_, _| true);
        let (out, r) = cook(&g, &sel(0.1, 2));
        assert_eq!(out.prim_count, 3);
        assert!(r.skipped.contains(&([0, 1], BevelSkip::NonManifoldEdge)));
        assert_eq!(r.skipped.len(), 7);
        // zero-size faces
        let mut flat = cube();
        for p in 0..8 {
            flat.set_point_position(p, Vec3::ONE);
        }
        pick(&mut flat, |_, _| true);
        assert_eq!(cook(&flat, &sel(0.1, 2)).1.skipped.len(), 12);
        // default width: 1 percent of the diagonal
        let (_, r) = cook(&cube(), &BevelParams::default());
        assert!((r.width - 0.01 * 3f32.sqrt()).abs() < 1e-7);
        // every profile is watertight on the cube
        for profile in [
            BevelProfile::Chamfer,
            BevelProfile::Support,
            BevelProfile::Ramp(vec![0.5, 1.0, 0.2, 0.5]),
        ] {
            for n in 1..=5 {
                let p = BevelParams {
                    profile: profile.clone(),
                    ..with(0.1, n)
                };
                watertight(&cook(&cube(), &p).0, "profile");
            }
        }
        let open = BevelParams {
            profile: BevelProfile::Open,
            ..with(0.1, 1)
        };
        let out = cook(&cube(), &open).0;
        assert_eq!(
            (
                out.prim_count,
                out.edge_groups["bevel_boundary"].count_ones()
            ),
            (6, 24)
        );
    }

    #[test]
    fn slider_matches_a_full_cook() {
        let g = cube();
        let s = BevelSlider::new(&g, &with(0.1, 4)).unwrap().unwrap();
        assert!((s.max_width - 0.5).abs() < 1e-6);
        for w in [0.03, 0.2, 0.45] {
            let (a, b) = (s.at(w).unwrap(), cook(&g, &with(w, 4)).0);
            assert_eq!(a.primitives, b.primitives);
            for p in 0..a.point_count {
                assert!(a.point_position(p).distance(b.point_position(p)) < 1e-6);
            }
            let uv = |g: &GeoDetail| match &g.vertex_attrs["uv0"] {
                AttrColumn::Vec2(c) => c.to_vec(),
                _ => unreachable!(),
            };
            for (x, y) in uv(&a).iter().zip(uv(&b)) {
                assert!((x[0] - y[0]).abs() < 1e-5 && (x[1] - y[1]).abs() < 1e-5);
            }
        }
        assert!(s.at(0.6).is_none());
    }

    /// Dragging the width in a graph starts from the last cook and still gives exactly the
    /// geometry and changes of a cold cook, on both sides of the first collision.
    #[test]
    fn width_drag_in_a_graph_is_a_cold_cook_bit_for_bit() {
        let mut lumpy = cook_subdivided();
        for i in 0..lumpy.point_count {
            let p = lumpy.point_position(i);
            lumpy.set_point_position(i, p + Vec3::new(0.05 * (9.0 * p.y).sin(), 0.0, 0.0));
        }
        lumpy.rebuild_edge_table();
        for (src, segments) in [(cube(), 3), (lumpy, 2), (slab(0.2), 4)] {
            let input = Arc::new(src);
            let mut dag = SopDag::new();
            let port = dag.add_node("in", SopOp::InputPort { port_index: 0 });
            let node = dag.add_node("bevel", SopOp::Bevel(with(0.02, segments)));
            dag.connect(port, 0, node, 0).unwrap();
            dag.set_display_node(node).unwrap();
            let ctx = WrangleEvalContext::default();
            let mut warm = SopCache::new();
            for (k, w) in [0.02, 0.021, 0.03, 0.25, 0.022, 0.0, 0.02]
                .into_iter()
                .enumerate()
            {
                let mut p = with(w, segments);
                p.min_angle_deg = 5.0;
                dag.get_node_mut(node).unwrap().op = SopOp::Bevel(p);
                let ext = [Arc::clone(&input)];
                let (a, ra) = dag
                    .cook_node_with_report(node, &mut warm, &ext, &ctx)
                    .unwrap();
                let (b, rb) = dag
                    .cook_node_with_report(node, &mut SopCache::new(), &ext, &ctx)
                    .unwrap();
                assert_eq!(hash_geometry(&a), hash_geometry(&b), "width {w}");
                if k < 6 {
                    assert_eq!(ra.topo_deltas, rb.topo_deltas, "width {w}");
                    assert_eq!(warm.bevel_reuses, k as u64);
                }
            }
            // another input or another setting starts over
            let before = warm.bevel_reuses;
            dag.get_node_mut(node).unwrap().op = SopOp::Bevel(with(0.02, segments + 1));
            dag.cook(&mut warm, &[Arc::clone(&input)], &ctx).unwrap();
            let mut other = (*input).clone();
            other.set_point_position(0, Vec3::splat(-0.6));
            dag.cook(&mut warm, &[Arc::new(other)], &ctx).unwrap();
            assert_eq!(warm.bevel_reuses, before);
        }
    }

    fn cook_subdivided() -> GeoDetail {
        subdivide(&cube(), &SubdivideParams::default()).unwrap().0
    }

    #[test]
    #[ignore = "timing; run in release"]
    fn timing_ten_thousand_edges() {
        // 834 separate cubes = 10,008 edges
        let mut mesh = crate::mesh::PolyMesh::new();
        for i in 0..834 {
            let c = primitive_cube(1.0);
            let base = mesh.positions.len() as u32;
            let at = Vec3::new((i % 30) as f32 * 2.0, 0.0, (i / 30) as f32 * 2.0);
            for v in &c.positions {
                mesh.add_vertex(*v + at);
            }
            for f in &c.faces {
                let idx: Vec<u32> = f.verts.iter().map(|k| k + base).collect();
                mesh.add_face(idx, f.uvs.clone(), false, 0);
            }
        }
        let g = GeoDetail::from_polymesh(&mesh);
        let p = with(0.1, 2);
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let (_, _, r) = bevel(&g, &p).unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(r.beveled_edges, 10_008);
        }
        let s = BevelSlider::new(&g, &p).unwrap().unwrap();
        let mut drag = f64::MAX;
        for k in 0..10 {
            let t = std::time::Instant::now();
            let out = s.at(0.1 + k as f32 * 0.01).unwrap();
            drag = drag.min(t.elapsed().as_secs_f64() * 1e3);
            assert!(out.point_count > 0);
        }
        println!("bevel 10k edges, 2 rows: {best:.1} ms; width drag: {drag:.2} ms");
    }
}
