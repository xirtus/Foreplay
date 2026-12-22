// SPDX-License-Identifier: MPL-2.0
//! Face and open-edge extrude with a safe inset (`foreplay-polyamour::extrude`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The inset moves every border edge of an island by the same amount inside the surface. The
//! collision events of [`crate::offset_events`] say when that stops being a simple outline. The
//! island then stops just before the event, or its outline merges and carries on as a straight
//! skeleton. Carried to the end with a slope this gives a roof over the island.
//!
//! Attributes follow the rules of [`crate::sop_modeling`]. Fronts keep their primitive number.

use crate::bevel::corner_weights;
use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail};
use crate::offset_events::{
    Front, OffsetError, StopPolicy, find_crossing, grow, propagate, signed_area, weld_nodes,
};
use crate::sop_modeling::{
    Blend, Build, Carrier, HalfEdges, Poly, collect_polys, emit_topo, half_edges, newell_pos,
};
use crate::topo_delta::TopoDelta;
use bevy_math::{DMat3, DQuat, DVec2, DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Stop this fraction short of a collision so that no front edge has zero length.
const SHORT: f64 = 1.0 - 1e-3;

/// What is extruded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrudeWhat {
    /// Faces, moving together where they share an edge.
    #[default]
    Islands,
    /// Every face alone.
    EachFace,
    /// Open border edges, growing outwards in the surface.
    EdgesInSurface,
    /// Open border edges, moving along the surface normal.
    EdgesAlongNormal,
}

/// Direction of face extrudes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrudeDirection {
    /// The mean normal of the island.
    #[default]
    IslandNormal,
    /// Each point along its own mean normal.
    PointNormals,
    /// Each face moves by exactly `distance`: even walls on bent sheets.
    EvenThickness,
}

/// What happens when the inset outline meets itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum InsetMode {
    /// Each island stops just before its first collision.
    #[default]
    Stop,
    /// All islands stop with the first one.
    StopTogether,
    /// Edges vanish and the outline splits, up to the full inset. Flat islands only.
    Merge,
    /// Hip roof over each flat island. `inset` and `distance` are not used.
    Roof {
        slope_deg: f32,
        /// Cut flat at this height. 0 = up to the ridge.
        max_height: f32,
    },
    /// No collision test.
    Unlimited,
}

/// Texture coordinates of the new side faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SideUv {
    /// Same texels per metre as the face the side belongs to, running on around the border.
    #[default]
    Density,
    /// Each side fills the unit square.
    Unit,
}

/// Parameters of [`extrude`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtrudeParams {
    pub what: ExtrudeWhat,
    /// Primitive group for faces, edge group for edges. `None` = all.
    pub group: Option<String>,
    /// Edge group that separates islands.
    pub split_edge_group: Option<String>,
    pub direction: ExtrudeDirection,
    /// Metres. Negative pushes in.
    pub distance: f32,
    /// Metres inside the surface. Negative widens the front.
    pub inset: f32,
    pub twist_deg: f32,
    pub scale: f32,
    pub divisions: u32,
    /// Numeric primitive attributes that multiply the settings above, averaged per island.
    pub distance_attr: Option<String>,
    pub inset_attr: Option<String>,
    pub twist_attr: Option<String>,
    pub scale_attr: Option<String>,
    pub inset_mode: InsetMode,
    pub side_uv: SideUv,
    /// Hard shading edges along both rims.
    pub cusp_rims: bool,
    /// Sides that meet at less than this angle shade smoothly into each other.
    pub cusp_angle_deg: f32,
    pub output_back: bool,
    pub front_group: String,
    pub side_group: String,
    pub back_group: String,
    pub front_rim_group: String,
    pub back_rim_group: String,
}

impl Default for ExtrudeParams {
    fn default() -> Self {
        Self {
            what: ExtrudeWhat::Islands,
            group: None,
            split_edge_group: None,
            direction: ExtrudeDirection::IslandNormal,
            distance: 0.1,
            inset: 0.0,
            twist_deg: 0.0,
            scale: 1.0,
            divisions: 1,
            distance_attr: None,
            inset_attr: None,
            twist_attr: None,
            scale_attr: None,
            inset_mode: InsetMode::Stop,
            side_uv: SideUv::Density,
            cusp_rims: true,
            cusp_angle_deg: 30.0,
            output_back: false,
            front_group: "extrude_front".into(),
            side_group: "extrude_side".into(),
            back_group: "extrude_back".into(),
            front_rim_group: "extrude_front_rim".into(),
            back_rim_group: "extrude_back_rim".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, thiserror::Error, Serialize, Deserialize)]
pub enum ExtrudeError {
    #[error("setting '{0}' is not a finite number; give a plain number")]
    BadNumber(String),
    #[error("roof slope {0} deg is not usable; give more than 0 and less than 90")]
    BadSlope(f32),
    #[error(
        "{domain} group '{name}' does not exist; use one of {available:?} or clear the field for all"
    )]
    MissingGroup {
        domain: String,
        name: String,
        available: Vec<String>,
    },
    #[error(
        "face attribute '{name}' is missing or not a number; use one of {available:?} or clear the field"
    )]
    MissingAttribute {
        name: String,
        available: Vec<String>,
    },
    #[error("point {0} has a position that is not a finite number; clean the geometry first")]
    NotFinite(u32),
    #[error("island at face {prim}: {source}")]
    Outline { prim: u32, source: OffsetError },
}

/// Why something was left alone or built in a simpler way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrudeSkip {
    /// Edge mode: two faces use this edge. Only open border edges can be extruded.
    EdgeNotOpen,
    /// The face has no area.
    ZeroArea,
    /// Merge and roof need a flat island; this one was extruded with `Stop` instead.
    NotFlat,
    /// The island has no border, so there is nothing to inset or roof over.
    NoBorder,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IslandReport {
    /// Lowest source primitive of the island.
    pub prim: u32,
    pub faces: usize,
    /// Inset at the first collision. `None` = not computed (no inset) or no limit.
    pub freeze_inset: Option<f32>,
    pub inset: f32,
    pub distance: f32,
    pub stopped: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtrudeReport {
    pub islands: Vec<IslandReport>,
    /// Source primitives with the reason.
    pub skipped_faces: Vec<(u32, ExtrudeSkip)>,
    /// Source edges (point pairs) with the reason.
    pub skipped_edges: Vec<([u32; 2], ExtrudeSkip)>,
    pub extruded_edges: usize,
    /// Smallest `freeze_inset` of all islands.
    pub safe_inset: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Other,
    Front,
    Side,
    Back,
}

struct Work<'a> {
    src: &'a GeoDetail,
    polys: Vec<Poly>,
    he: HalfEdges,
    pos: Vec<DVec3>,
    normal: Vec<DVec3>,
    /// Texture units per metre of each face (0 = no usable texture area).
    density: Vec<f64>,
    split: BTreeSet<(u32, u32)>,
}

impl Work<'_> {
    fn at(&self, pi: usize, c: usize) -> DVec3 {
        self.pos[self.polys[pi].pts[c] as usize]
    }

    /// The face across the edge that leaves corner `c`, as (face, corner of the edge's end).
    fn across(&self, pi: usize, c: usize) -> Option<(usize, usize)> {
        let p = &self.polys[pi];
        let (a, b) = (p.pts[c], p.pts[p.next(c)]);
        if self.split.contains(&(a.min(b), a.max(b))) || self.he.get(&(a, b))?.len() != 1 {
            return None;
        }
        match self.he.get(&(b, a)) {
            Some(u) if u.len() == 1 => Some(u[0]),
            _ => None,
        }
    }

    fn vtx(&self, pi: usize, c: usize, offset: DVec3) -> Blend {
        let p = &self.polys[pi];
        let w = corner_weights(&p.pts, &self.pos, self.normal[pi], c, offset);
        Blend::sum(p.vtx(c), w.iter().map(|&(k, w)| (p.vtx(k), w as f32)))
    }

    fn number(&self, name: &Option<String>) -> Result<Option<Vec<f64>>, ExtrudeError> {
        let Some(name) = name else { return Ok(None) };
        let n = self.src.prim_count;
        let v: Vec<f64> = match self.src.prim_attrs.get(name) {
            Some(AttrColumn::F32(c)) => (0..n).map(|i| c.get_or_default(i) as f64).collect(),
            Some(AttrColumn::I32(c)) => (0..n).map(|i| c.get_or_default(i) as f64).collect(),
            Some(AttrColumn::U32(c)) => (0..n).map(|i| c.get_or_default(i) as f64).collect(),
            _ => {
                return Err(ExtrudeError::MissingAttribute {
                    name: name.clone(),
                    available: self
                        .src
                        .prim_attrs
                        .iter()
                        .filter(|(_, c)| {
                            matches!(
                                c,
                                AttrColumn::F32(_) | AttrColumn::I32(_) | AttrColumn::U32(_)
                            )
                        })
                        .map(|(k, _)| k.clone())
                        .collect(),
                });
            }
        };
        Ok(Some(
            v.iter()
                .map(|x| if x.is_finite() { *x } else { 0.0 })
                .collect(),
        ))
    }
}

/// Meeting speed of two unit offsets.
fn miter(a: DVec3, b: DVec3) -> DVec3 {
    (a + b) / (1.0 + a.dot(b)).max(1e-4)
}

/// Extrudes faces or open edges. See the module description.
pub fn extrude(
    src: &GeoDetail,
    params: &ExtrudeParams,
) -> Result<(GeoDetail, TopoDelta, ExtrudeReport), ExtrudeError> {
    for (name, v) in [
        ("distance", params.distance),
        ("inset", params.inset),
        ("twist_deg", params.twist_deg),
        ("scale", params.scale),
        ("cusp_angle_deg", params.cusp_angle_deg),
    ] {
        if !v.is_finite() {
            return Err(ExtrudeError::BadNumber(name.into()));
        }
    }
    if let InsetMode::Roof {
        slope_deg,
        max_height,
    } = params.inset_mode
    {
        if !(slope_deg > 0.01 && slope_deg < 89.99) {
            return Err(ExtrudeError::BadSlope(slope_deg));
        }
        if !max_height.is_finite() {
            return Err(ExtrudeError::BadNumber("max_height".into()));
        }
    }
    let mut clock = crate::phase_clock::Phases::start("extrude");
    let polys = collect_polys(src);
    let pos: Vec<DVec3> = (0..src.point_count)
        .map(|i| src.point_position(i).as_dvec3())
        .collect();
    if let Some(p) = polys
        .iter()
        .flat_map(|p| &p.pts)
        .find(|&&p| !pos[p as usize].is_finite())
    {
        return Err(ExtrudeError::NotFinite(*p));
    }
    let edge_set = |name: &str| -> Result<BTreeSet<(u32, u32)>, ExtrudeError> {
        let g = src
            .edge_groups
            .get(name)
            .ok_or_else(|| ExtrudeError::MissingGroup {
                domain: "edge".into(),
                name: name.into(),
                available: src.edge_groups.keys().cloned().collect(),
            })?;
        Ok(g.iter_set_bits()
            .filter_map(|i| src.edge_table.get(i))
            .map(|e| (e[0].min(e[1]), e[0].max(e[1])))
            .collect())
    };
    let uv = match src.vertex_attrs.get("uv0") {
        Some(AttrColumn::Vec2(c)) => Some(c),
        _ => None,
    };
    let mut normal = Vec::with_capacity(polys.len());
    let mut density = Vec::with_capacity(polys.len());
    let mut area = Vec::with_capacity(polys.len());
    for p in &polys {
        let q: Vec<Vec3> = p.pts.iter().map(|&i| pos[i as usize].as_vec3()).collect();
        let n = newell_pos(&q).as_dvec3();
        let a = n.length() * 0.5;
        let t: Vec<DVec2> = (0..p.pts.len())
            .map(|k| {
                let c = uv.map_or([0.0; 2], |u| u.get_or_default(p.vtx(k) as usize));
                DVec2::new(c[0] as f64, c[1] as f64)
            })
            .collect();
        let ta = if t.len() < 3 {
            0.0
        } else {
            signed_area(&t).abs()
        };
        density.push(if a > 0.0 && ta.is_finite() {
            (ta / a).sqrt()
        } else {
            0.0
        });
        normal.push(n.normalize_or(DVec3::Y));
        area.push(n);
    }
    let w = Work {
        he: half_edges(&polys),
        split: match &params.split_edge_group {
            Some(g) => edge_set(g)?,
            None => BTreeSet::new(),
        },
        src,
        polys,
        pos,
        normal,
        density,
    };
    clock.lap("read");
    let mut report = ExtrudeReport::default();
    let mut job = Job {
        w: &w,
        params,
        rows: params.divisions.clamp(1, 1024) as usize,
        build: Build::identity(src),
        class: vec![Class::Other; src.prim_count],
        dead: BTreeSet::new(),
    };
    match params.what {
        ExtrudeWhat::Islands | ExtrudeWhat::EachFace => job.faces(&area, &mut report)?,
        _ => {
            let set = params.group.as_deref().map(edge_set).transpose()?;
            job.edges(set, &mut report)?;
        }
    }
    clock.lap("faces");
    let Job {
        mut build,
        mut class,
        dead,
        ..
    } = job;
    if !dead.is_empty() {
        let keep = |i: usize| !dead.contains(&i);
        let mut i = 0;
        build.polys.retain(|_| {
            i += 1;
            keep(i - 1)
        });
        i = 0;
        class.retain(|_| {
            i += 1;
            keep(i - 1)
        });
    }
    let (mut geo, delta) = emit_topo(build);
    clock.lap("emit");
    if params.cusp_rims {
        cusp_normals(&mut geo, &class, params.cusp_angle_deg);
    }
    clock.lap("normals");
    report.safe_inset = report
        .islands
        .iter()
        .filter_map(|i| i.freeze_inset)
        .min_by(f32::total_cmp);
    let skipped = report.skipped_faces.len() + report.skipped_edges.len();
    for (name, v) in [
        ("extrude_safe_inset", report.safe_inset.unwrap_or(0.0)),
        ("extrude_skipped", skipped as f32),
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
    Ok((geo, delta, report))
}

/// Shades fronts, sides and backs separately, so both rims stay hard.
fn cusp_normals(geo: &mut GeoDetail, class: &[Class], angle_deg: f32) {
    let polys = collect_polys(geo);
    let cos = (angle_deg.clamp(0.0, 180.0) as f64).to_radians().cos() - 1e-9;
    let smooth: Vec<bool> = match geo.prim_attrs.get("smooth") {
        Some(AttrColumn::U32(c)) => (0..geo.prim_count)
            .map(|i| c.get_or_default(i) != 0)
            .collect(),
        _ => vec![false; geo.prim_count],
    };
    let pos: Vec<Vec3> = (0..geo.point_count)
        .map(|i| geo.point_position(i))
        .collect();
    // (normal, unit normal) of every shaded face
    let nrm: Vec<(DVec3, DVec3)> = polys
        .par_iter()
        .map(|p| {
            if class[p.prim as usize] == Class::Other {
                return (DVec3::ZERO, DVec3::ZERO);
            }
            let q: Vec<Vec3> = p.pts.iter().map(|&i| pos[i as usize]).collect();
            let n = newell_pos(&q).as_dvec3();
            (n, n.normalize_or_zero())
        })
        .collect();
    // sides around each point, in face order; only sides and smooth faces look at neighbours
    let mut start = vec![0u32; geo.point_count + 1];
    let shaded = || {
        polys
            .iter()
            .enumerate()
            .filter(|(_, p)| class[p.prim as usize] != Class::Other)
    };
    for &q in shaded().flat_map(|(_, p)| &p.pts) {
        start[q as usize + 1] += 1;
    }
    for i in 0..geo.point_count {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut at = vec![0u32; start[geo.point_count] as usize];
    for (pi, p) in shaded() {
        for &q in &p.pts {
            at[fill[q as usize] as usize] = pi as u32;
            fill[q as usize] += 1;
        }
    }
    let face_of: Vec<(u32, u32)> = {
        let mut v = vec![(u32::MAX, 0); geo.vertex_count];
        for (pi, p) in shaded() {
            for k in 0..p.pts.len() {
                v[p.vtx(k) as usize] = (pi as u32, k as u32);
            }
        }
        v
    };
    let Some(AttrColumn::Vec3(c)) = geo.vertex_attrs.get_mut("N") else {
        return;
    };
    c.set_each(|v| {
        let (pi, k) = face_of[v];
        let p = polys.get(pi as usize)?;
        let cl = class[p.prim as usize];
        let own = nrm[pi as usize].0.normalize_or(DVec3::Y);
        let n = if cl != Class::Side && !smooth[p.prim as usize] {
            own
        } else {
            let q = p.pts[k as usize] as usize;
            at[start[q] as usize..start[q + 1] as usize]
                .iter()
                .map(|&o| (o as usize, nrm[o as usize]))
                .filter(|(o, n)| class[polys[*o].prim as usize] == cl && n.1.dot(own) >= cos)
                .map(|(_, n)| n.0)
                .sum::<DVec3>()
                .normalize_or(own)
        };
        Some(n.as_vec3().to_array())
    });
}

struct Job<'a> {
    w: &'a Work<'a>,
    params: &'a ExtrudeParams,
    rows: usize,
    build: Build<'a>,
    /// Role of every entry of `build.polys`.
    class: Vec<Class>,
    /// Entries of `build.polys` to drop.
    dead: BTreeSet<usize>,
}

/// One group of faces that moves as a unit.
struct Island {
    faces: Vec<usize>,
    /// Border loops as (face, corner where the border edge starts), inside on the left.
    loops: Vec<Vec<(usize, usize)>>,
    /// Point copy used by each face corner: (index into `faces`, corner) flattened by `first`.
    sheet: Vec<usize>,
    first: Vec<usize>,
    sheets: usize,
    normal: DVec3,
    center: DVec3,
    flat: bool,
    /// Plane axes; `x` cross `y` = `normal`.
    x: DVec3,
    y: DVec3,
    /// Inset speed of each sheet, metres per metre of inset.
    vel: Vec<DVec3>,
    distance: f64,
    inset: f64,
    twist: f64,
    scale: f64,
    freeze: Option<f64>,
}

impl Island {
    fn sheet_of(&self, face_slot: usize, c: usize) -> usize {
        self.sheet[self.first[face_slot] + c]
    }
}

fn find(up: &mut [usize], mut i: usize) -> usize {
    while up[i] != i {
        up[i] = up[up[i]];
        i = up[i];
    }
    i
}

fn unite(up: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(up, a), find(up, b));
    up[a.max(b)] = a.min(b);
}

impl Job<'_> {
    fn push(&mut self, pts: Vec<u32>, vtx: Vec<Blend>, prim: u32, class: Class) -> usize {
        let tag = match class {
            Class::Front => &self.params.front_group,
            Class::Back => &self.params.back_group,
            _ => &self.params.side_group,
        };
        self.class.push(class);
        self.build.add_poly(pts, vtx, prim, Some(tag.as_str()))
    }

    fn rim(&mut self, front: bool, a: u32, b: u32) {
        let name = if front {
            &self.params.front_rim_group
        } else {
            &self.params.back_rim_group
        };
        let name = self.build.name(name);
        self.build.edge_tags.push((name, a.min(b), a.max(b)));
    }

    fn faces(&mut self, area: &[DVec3], report: &mut ExtrudeReport) -> Result<(), ExtrudeError> {
        let mut clock = crate::phase_clock::Phases::start("extrude faces");
        let (w, params) = (self.w, self.params);
        let picked = match &params.group {
            Some(name) => {
                Some(
                    w.src
                        .prim_groups
                        .get(name)
                        .ok_or_else(|| ExtrudeError::MissingGroup {
                            domain: "primitive".into(),
                            name: name.clone(),
                            available: w.src.prim_groups.keys().cloned().collect(),
                        })?,
                )
            }
            None => None,
        };
        let mult = [
            w.number(&params.distance_attr)?,
            w.number(&params.inset_attr)?,
            w.number(&params.twist_attr)?,
            w.number(&params.scale_attr)?,
        ];
        // ---- islands ----
        let mut sel = vec![false; w.polys.len()];
        for (i, p) in w.polys.iter().enumerate() {
            if picked.is_some_and(|g| !g.contains(p.prim as usize)) {
                continue;
            }
            if p.pts.len() < 3 || area[i].length_squared() <= 0.0 {
                report.skipped_faces.push((p.prim, ExtrudeSkip::ZeroArea));
                continue;
            }
            sel[i] = true;
        }
        let mut up: Vec<usize> = (0..w.polys.len()).collect();
        if params.what == ExtrudeWhat::Islands {
            for i in 0..w.polys.len() {
                if !sel[i] {
                    continue;
                }
                for c in 0..w.polys[i].pts.len() {
                    if let Some((q, _)) = w.across(i, c)
                        && sel[q]
                    {
                        unite(&mut up, i, q);
                    }
                }
            }
        }
        // The root of a group is its first face, so groups come in the order of their roots.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group_of = vec![usize::MAX; w.polys.len()];
        for i in 0..w.polys.len() {
            if sel[i] {
                let r = find(&mut up, i);
                if group_of[r] == usize::MAX {
                    group_of[r] = groups.len();
                    groups.push(Vec::new());
                }
                groups[group_of[r]].push(i);
            }
        }
        let job = &*self;
        let mut islands: Vec<Island> = groups
            .into_par_iter()
            .with_min_len(64)
            .map(|f| job.island(f, area, &mult))
            .collect();
        clock.lap("islands");
        // ---- limits ----
        let roof = matches!(params.inset_mode, InsetMode::Roof { .. });
        if params.inset_mode != InsetMode::Unlimited && !roof {
            islands.par_iter_mut().with_min_len(64).for_each(|is| {
                if is.inset != 0.0 && !is.loops.is_empty() {
                    is.freeze = job.first_collision(is);
                }
            });
        }
        clock.lap("collisions");
        let common = match params.inset_mode {
            InsetMode::StopTogether => islands
                .iter()
                .filter_map(|i| i.freeze)
                .min_by(f64::total_cmp),
            _ => None,
        };
        for is in &islands {
            let prim = w.polys[is.faces[0]].prim;
            let carry = roof || params.inset_mode == InsetMode::Merge;
            let mut rep = IslandReport {
                prim,
                faces: is.faces.len(),
                freeze_inset: is.freeze.map(|f| f as f32),
                inset: is.inset as f32,
                distance: is.distance as f32,
                stopped: false,
            };
            if carry && is.flat && !is.loops.is_empty() && (roof || is.inset > 0.0) {
                self.merge(is)
                    .map_err(|source| ExtrudeError::Outline { prim, source })?;
                report.islands.push(rep);
                continue;
            }
            if carry && is.loops.is_empty() {
                report.skipped_faces.push((prim, ExtrudeSkip::NoBorder));
            } else if carry && !is.flat {
                report.skipped_faces.push((prim, ExtrudeSkip::NotFlat));
            }
            if roof {
                continue;
            }
            let limit = common.or(is.freeze).unwrap_or(f64::INFINITY);
            let mut inset = is.inset;
            if inset.abs() >= limit * SHORT {
                inset = inset.signum() * limit * SHORT;
                rep.stopped = true;
                rep.inset = inset as f32;
            }
            self.lift(is, inset);
            report.islands.push(rep);
        }
        clock.lap("lift");
        Ok(())
    }

    fn island(&self, faces: Vec<usize>, area: &[DVec3], mult: &[Option<Vec<f64>>; 4]) -> Island {
        let (w, params) = (self.w, self.params);
        let alone = params.what == ExtrudeWhat::EachFace;
        // `faces` rises, so a binary search finds a face's slot
        let slot = |pi: usize| faces.binary_search(&pi).ok();
        let inner = |pi: usize, c: usize| -> Option<(usize, usize)> {
            if alone {
                return None;
            }
            let (q, j) = w.across(pi, c)?;
            slot(q)?;
            Some((q, j))
        };
        let mut first = Vec::with_capacity(faces.len());
        let mut corners = 0;
        for &pi in &faces {
            first.push(corners);
            corners += w.polys[pi].pts.len();
        }
        let mut up: Vec<usize> = (0..corners).collect();
        let mut border: Vec<(usize, usize)> = Vec::new();
        for (s, &pi) in faces.iter().enumerate() {
            let p = &w.polys[pi];
            for c in 0..p.pts.len() {
                match inner(pi, c) {
                    Some((q, j)) => {
                        let t = slot(q).expect("inner face");
                        unite(&mut up, first[s] + c, first[t] + w.polys[q].next(j));
                        unite(&mut up, first[s] + p.next(c), first[t] + j);
                    }
                    None => border.push((pi, c)),
                }
            }
        }
        let mut name = vec![usize::MAX; corners];
        let mut sheets = 0;
        let sheet: Vec<usize> = (0..corners)
            .map(|i| {
                let r = find(&mut up, i);
                if name[r] == usize::MAX {
                    name[r] = sheets;
                    sheets += 1;
                }
                name[r]
            })
            .collect();
        // ---- border loops ----
        let mut loops = Vec::new();
        let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(border.len());
        for &start in &border {
            if seen.contains(&start) {
                continue;
            }
            let mut lp = Vec::new();
            let mut cur = start;
            while seen.insert(cur) {
                lp.push(cur);
                let mut at = (cur.0, w.polys[cur.0].next(cur.1));
                let mut guard = 0;
                while let Some((q, j)) = inner(at.0, at.1) {
                    at = (q, w.polys[q].next(j));
                    guard += 1;
                    if guard > corners {
                        break;
                    }
                }
                cur = at;
            }
            loops.push(lp);
        }
        // ---- frame ----
        let normal = faces
            .iter()
            .map(|&f| area[f])
            .sum::<DVec3>()
            .normalize_or(DVec3::Y);
        let mut pts: Vec<u32> = faces
            .iter()
            .flat_map(|&f| &w.polys[f].pts)
            .copied()
            .collect();
        pts.sort_unstable();
        pts.dedup();
        let center = pts.iter().map(|&p| w.pos[p as usize]).sum::<DVec3>() / pts.len() as f64;
        let size = pts
            .iter()
            .map(|&p| w.pos[p as usize].distance(center))
            .fold(0.0, f64::max);
        let flat = pts
            .iter()
            .all(|&p| (w.pos[p as usize] - center).dot(normal).abs() <= 1e-5 * size)
            && faces.iter().all(|&f| w.normal[f].dot(normal) > 0.999);
        let x = loops
            .first()
            .and_then(|l| l.first())
            .map(|&(pi, c)| w.at(pi, w.polys[pi].next(c)) - w.at(pi, c))
            .map(|d| (d - normal * d.dot(normal)).normalize_or_zero())
            .filter(|d| *d != DVec3::ZERO)
            .unwrap_or_else(|| normal.any_orthonormal_vector());
        let mut is = Island {
            loops,
            sheet,
            first,
            sheets,
            normal,
            center,
            flat,
            x,
            y: normal.cross(x),
            vel: vec![DVec3::ZERO; sheets],
            distance: params.distance as f64,
            inset: params.inset as f64,
            twist: (params.twist_deg as f64).to_radians(),
            scale: params.scale as f64,
            freeze: None,
            faces,
        };
        for (m, v) in mult.iter().zip([
            &mut is.distance,
            &mut is.inset,
            &mut is.twist,
            &mut is.scale,
        ]) {
            if let Some(m) = m {
                let sum: f64 = is.faces.iter().map(|&f| m[w.polys[f].prim as usize]).sum();
                *v *= sum / is.faces.len() as f64;
            }
        }
        // ---- inset speed of border corners ----
        for lp in &is.loops {
            let n = lp.len();
            let inward: Vec<DVec3> = lp
                .iter()
                .map(|&(pi, c)| {
                    let d = w.at(pi, w.polys[pi].next(c)) - w.at(pi, c);
                    let up = if is.flat { is.normal } else { w.normal[pi] };
                    up.cross(d).normalize_or_zero()
                })
                .collect();
            for i in 0..n {
                let (pi, c) = lp[i];
                let s = is.faces.binary_search(&pi).expect("island face");
                let sheet = is.sheet[is.first[s] + c];
                is.vel[sheet] = miter(inward[(i + n - 1) % n], inward[i]);
            }
        }
        is
    }

    fn flat_loops(&self, is: &Island) -> Vec<Vec<DVec2>> {
        is.loops
            .iter()
            .map(|l| {
                l.iter()
                    .map(|&(pi, c)| {
                        let d = self.w.at(pi, c) - is.center;
                        DVec2::new(d.dot(is.x), d.dot(is.y))
                    })
                    .collect()
            })
            .collect()
    }

    /// Inset (as a positive amount) at which the front stops being simple.
    fn first_collision(&self, is: &Island) -> Option<f64> {
        let w = self.w;
        let sign = is.inset.signum();
        let mut best = f64::INFINITY;
        if is.flat {
            let mut loops = self.flat_loops(is);
            if sign < 0.0 {
                for l in &mut loops {
                    l.reverse();
                }
            }
            let speeds: Vec<Vec<f64>> = loops.iter().map(|l| vec![1.0; l.len()]).collect();
            match propagate(&loops, &speeds, f64::INFINITY, true) {
                Ok(f) => best = f.event_times.first().copied().unwrap_or(best),
                // growing outwards for ever is fine; a broken outline must not move at all
                Err(OffsetError::NeverCloses) => {}
                Err(_) => best = 0.0,
            }
        } else {
            let mut key = 0;
            for l in &is.loops {
                let mut f = Front {
                    normal: is.normal * sign,
                    ..Default::default()
                };
                for &(pi, c) in l {
                    let s = is.faces.binary_search(&pi).expect("island face");
                    f.pos.push(w.at(pi, c));
                    f.vel.push(is.vel[is.sheet_of(s, c)] * sign);
                    f.key.push(key);
                    key += 1;
                }
                if sign < 0.0 {
                    f.pos.reverse();
                    f.vel.reverse();
                    f.key.reverse();
                }
                if let Some(t) = grow(&[f], f64::INFINITY, StopPolicy::All).first_event {
                    best = best.min(t);
                }
            }
        }
        if is.faces.len() > 1 {
            // inner points stay, so a moving border may turn a face over before it meets itself
            for (s, &pi) in is.faces.iter().enumerate() {
                let n = w.polys[pi].pts.len();
                let v = |c: usize| is.vel[is.sheet_of(s, c)] * sign;
                for c in 0..n {
                    let (a, b) = ((c + 1) % n, (c + n - 1) % n);
                    let (p, q) = (w.at(pi, a) - w.at(pi, c), w.at(pi, b) - w.at(pi, c));
                    let (dp, dq) = (v(a) - v(c), v(b) - v(c));
                    let nn = w.normal[pi];
                    // area(t) = k0 + k1 t + k2 t^2
                    let k0 = p.cross(q).dot(nn);
                    let k1 = (p.cross(dq) + dp.cross(q)).dot(nn);
                    let k2 = dp.cross(dq).dot(nn);
                    if k0 <= 1e-12 * p.length() * q.length() {
                        continue;
                    }
                    let mut hit = |t: f64| {
                        if t > 0.0 && t < best {
                            best = t;
                        }
                    };
                    if k2.abs() < 1e-14 {
                        hit(-k0 / k1);
                    } else {
                        let disc = k1 * k1 - 4.0 * k2 * k0;
                        if disc >= 0.0 {
                            let r = disc.sqrt();
                            hit((-k1 - r) / (2.0 * k2));
                            hit((-k1 + r) / (2.0 * k2));
                        }
                    }
                }
            }
        }
        best.is_finite().then_some(best)
    }

    /// Direction in which each sheet moves per metre of distance.
    fn heading(&self, is: &Island) -> Vec<DVec3> {
        let w = self.w;
        if self.params.direction == ExtrudeDirection::IslandNormal {
            return vec![is.normal; is.sheets];
        }
        let mut around: Vec<Vec<DVec3>> = vec![Vec::new(); is.sheets];
        for (s, &pi) in is.faces.iter().enumerate() {
            for c in 0..w.polys[pi].pts.len() {
                around[is.sheet_of(s, c)].push(w.normal[pi]);
            }
        }
        around
            .iter()
            .map(|ns| {
                let mean = ns.iter().sum::<DVec3>().normalize_or(is.normal);
                if self.params.direction == ExtrudeDirection::PointNormals {
                    return mean;
                }
                // least squares for "every face moves by 1", kept near the mean normal
                const KEEP: f64 = 1e-9;
                let mut m = DMat3::from_diagonal(DVec3::splat(KEEP));
                let mut r = mean * KEEP;
                for n in ns {
                    m += DMat3::from_cols(*n * n.x, *n * n.y, *n * n.z);
                    r += *n;
                }
                let v = m.inverse() * r;
                if v.is_finite() && v.length() < 10.0 {
                    v
                } else {
                    mean
                }
            })
            .collect()
    }

    /// Plain extrude of one island: front, walls and optional back.
    fn lift(&mut self, is: &Island, inset: f64) {
        let w = self.w;
        let rows = self.rows;
        let mut base = vec![0u32; is.sheets];
        for (s, &pi) in is.faces.iter().enumerate() {
            for (c, &p) in w.polys[pi].pts.iter().enumerate() {
                base[is.sheet_of(s, c)] = p;
            }
        }
        let head = self.heading(is);
        let mut ring = vec![0u32; is.sheets * (rows + 1)];
        for sh in 0..is.sheets {
            ring[sh] = base[sh];
            let o = w.pos[base[sh] as usize];
            for k in 1..=rows {
                let t = k as f64 / rows as f64;
                let local = o + is.vel[sh] * inset * t - is.center;
                let turned = if is.twist == 0.0 {
                    local
                } else {
                    DQuat::from_axis_angle(is.normal, is.twist * t) * local
                };
                let size = 1.0 + (is.scale - 1.0) * t;
                let at = is.center + turned * size + head[sh] * is.distance * t;
                ring[k * is.sheets + sh] =
                    self.build
                        .add_pt(Blend::one(base[sh]), Some(at.as_vec3()), Carrier::Free);
            }
        }
        let r = |sh: usize, k: usize| ring[k * is.sheets + sh];
        for (s, &pi) in is.faces.iter().enumerate() {
            let poly = &w.polys[pi];
            let n = poly.pts.len();
            if self.params.output_back {
                let pts = poly.pts.iter().rev().copied().collect();
                let vtx = (0..n).rev().map(|c| Blend::one(poly.vtx(c))).collect();
                self.push(pts, vtx, poly.prim, Class::Back);
            }
            let moves = inset != 0.0;
            let front = self.build.name(&self.params.front_group);
            let slot = &mut self.build.polys[poly.prim as usize];
            slot.pts = Some((0..n).map(|c| r(is.sheet_of(s, c), rows)).collect());
            if moves {
                // the front shrinks inside its texture too
                slot.vtx = (0..n)
                    .map(|c| w.vtx(pi, c, is.vel[is.sheet_of(s, c)] * inset))
                    .collect();
            }
            slot.touched = true;
            slot.tags.push(front.clone());
            self.class[poly.prim as usize] = Class::Front;
        }
        for lp in &is.loops {
            let mut run = 0.0;
            for &(pi, c) in lp {
                let poly = &w.polys[pi];
                let s = is.faces.binary_search(&pi).expect("island face");
                let (sa, sb) = (is.sheet_of(s, c), is.sheet_of(s, poly.next(c)));
                let (va, vb) = (Blend::one(poly.vtx(c)), Blend::one(poly.vtx(poly.next(c))));
                let mut flatten = Unroll::new(self.uv_scale(pi), run);
                for k in 0..rows {
                    let pts = vec![r(sa, k), r(sb, k), r(sb, k + 1), r(sa, k + 1)];
                    let vtx = vec![va.clone(), vb.clone(), vb.clone(), va.clone()];
                    let at: Vec<DVec3> =
                        pts.iter().map(|&p| self.build.pos(p).as_dvec3()).collect();
                    let uv = match self.params.side_uv {
                        SideUv::Density => flatten.quad(&at),
                        SideUv::Unit => {
                            let (a, b) = (k as f32 / rows as f32, (k + 1) as f32 / rows as f32);
                            vec![[0.0, a], [1.0, a], [1.0, b], [0.0, b]]
                        }
                    };
                    let i = self.push(pts, vtx, poly.prim, Class::Side);
                    self.build.polys[i].uv_override = Some(uv);
                }
                run += w.at(pi, c).distance(w.at(pi, poly.next(c)));
                self.rim(false, r(sa, 0), r(sb, 0));
                self.rim(true, r(sa, rows), r(sb, rows));
            }
        }
    }

    /// Texture units per metre for sides of face `pi` (1 when the face has no texture area).
    fn uv_scale(&self, pi: usize) -> f64 {
        let d = self.w.density[pi];
        if d > 0.0 { d } else { 1.0 }
    }

    /// Inset with merging outline, or a roof, over one flat island.
    fn merge(&mut self, is: &Island) -> Result<(), OffsetError> {
        let w = self.w;
        let loops = self.flat_loops(is);
        let size = loops
            .iter()
            .flatten()
            .fold(0.0f64, |m, p| m.max(p.length()));
        if let Some((a, b)) = find_crossing(&loops, 1e-7 * size) {
            return Err(OffsetError::SelfIntersection { a, b });
        }
        let (t_max, rise) = match self.params.inset_mode {
            InsetMode::Roof {
                slope_deg,
                max_height,
            } => {
                let k = (slope_deg as f64).to_radians().tan();
                let t = if max_height > 0.0 {
                    max_height as f64 / k
                } else {
                    f64::INFINITY
                };
                (t, k)
            }
            _ => (is.inset, is.distance / is.inset),
        };
        let speeds: Vec<Vec<f64>> = loops.iter().map(|l| vec![1.0; l.len()]).collect();
        let wf = propagate(&loops, &speeds, t_max, false)?;
        let ids = weld_nodes(&wf, 1e-6 * size);
        let src_edge: Vec<(usize, usize)> = is.loops.iter().flatten().copied().collect();
        // ---- points ----
        let mut point: BTreeMap<usize, u32> = BTreeMap::new();
        for f in &wf.faces {
            let (pi, c) = src_edge[f.edge];
            let p = &w.polys[pi];
            point.insert(ids[f.nodes[0]], p.pts[c]);
            point.insert(ids[f.nodes[1]], p.pts[p.next(c)]);
        }
        let place = |n: usize| {
            let q = wf.nodes[n];
            is.center + is.x * q.pos.x + is.y * q.pos.y + is.normal * (q.time * rise)
        };
        // position along the source edge, 0..1, of a node on its face
        let along = |edge: usize, n: usize| -> f64 {
            let (pi, c) = src_edge[edge];
            let (a, b) = (w.at(pi, c), w.at(pi, w.polys[pi].next(c)));
            ((place(n) - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0)
        };
        for f in &wf.faces {
            let (pi, c) = src_edge[f.edge];
            let p = &w.polys[pi];
            for &n in &f.nodes {
                let n = ids[n];
                if point.contains_key(&n) {
                    continue;
                }
                let s = along(f.edge, n) as f32;
                let (a, b) = (p.pts[c], p.pts[p.next(c)]);
                let dom = if s < 0.5 { a } else { b };
                let blend = Blend::weighted(dom, &[(a, 1.0 - s), (b, s)]);
                let id = self
                    .build
                    .add_pt(blend, Some(place(n).as_vec3()), Carrier::Free);
                point.insert(n, id);
            }
        }
        let ring = |nodes: &mut dyn Iterator<Item = usize>| -> Vec<usize> {
            let mut v: Vec<usize> = Vec::new();
            for n in nodes {
                if v.last() != Some(&ids[n]) {
                    v.push(ids[n]);
                }
            }
            while v.len() > 1 && v.first() == v.last() {
                v.pop();
            }
            v
        };
        // ---- sides ----
        let mut run = vec![0.0; src_edge.len()];
        let mut e = 0;
        for lp in &is.loops {
            let mut sum = 0.0;
            for &(pi, c) in lp {
                run[e] = sum;
                sum += w.at(pi, c).distance(w.at(pi, w.polys[pi].next(c)));
                e += 1;
            }
        }
        for f in &wf.faces {
            let nodes = ring(&mut f.nodes.iter().copied());
            if nodes.len() < 3 {
                continue;
            }
            let (pi, c) = src_edge[f.edge];
            let p = &w.polys[pi];
            let (va, vb) = (p.vtx(c), p.vtx(p.next(c)));
            let (a, b) = (w.at(pi, c), w.at(pi, p.next(c)));
            let dir = (b - a).normalize_or_zero();
            let len = a.distance(b).max(1e-300);
            let scale = self.uv_scale(pi);
            let mut vtx = Vec::new();
            let mut uv = Vec::new();
            for &n in &nodes {
                let s = along(f.edge, n) as f32;
                let dom = if s < 0.5 { va } else { vb };
                vtx.push(Blend::weighted(dom, &[(va, 1.0 - s), (vb, s)]));
                let d = place(n) - a;
                let (u, v) = (d.dot(dir), (d - dir * d.dot(dir)).length());
                uv.push(match self.params.side_uv {
                    SideUv::Density => [((run[f.edge] + u) * scale) as f32, (v * scale) as f32],
                    SideUv::Unit => [(u / len) as f32, (v / len) as f32],
                });
            }
            let pts: Vec<u32> = nodes.iter().map(|n| point[n]).collect();
            self.rim(false, pts[0], pts[1]);
            let i = self.push(pts, vtx, p.prim, Class::Side);
            self.build.polys[i].uv_override = Some(uv);
        }
        // ---- what is left of the front ----
        let mut outer: Vec<Vec<(usize, usize)>> = Vec::new(); // (node, source edge)
        let mut holes = Vec::new();
        for f in &wf.fronts {
            let mut v: Vec<(usize, usize)> = Vec::new();
            for q in f {
                if v.last().map(|l| l.0) != Some(ids[q.node]) {
                    v.push((ids[q.node], q.edge));
                }
            }
            while v.len() > 1 && v[0].0 == v[v.len() - 1].0 {
                v.pop();
            }
            if v.len() < 3 {
                continue;
            }
            for i in 0..v.len() {
                let (a, b) = (v[i].0, v[(i + 1) % v.len()].0);
                self.rim(true, point[&a], point[&b]);
            }
            let area = signed_area(&v.iter().map(|q| wf.nodes[q.0].pos).collect::<Vec<_>>());
            if area > 0.0 {
                outer.push(v);
            } else {
                holes.push(v);
            }
        }
        let xy = |v: &[(usize, usize)]| v.iter().map(|q| wf.nodes[q.0].pos).collect::<Vec<_>>();
        bridge_holes(&mut outer, holes, &xy);
        if self.params.output_back {
            for &pi in &is.faces {
                let p = &w.polys[pi];
                let pts = p.pts.iter().rev().copied().collect();
                let vtx = (0..p.pts.len())
                    .rev()
                    .map(|c| Blend::one(p.vtx(c)))
                    .collect();
                self.push(pts, vtx, p.prim, Class::Back);
            }
        }
        for (k, f) in outer.iter().enumerate() {
            let pts: Vec<u32> = f.iter().map(|q| point[&q.0]).collect();
            let vtx: Vec<Blend> = f
                .iter()
                .map(|&(n, e)| {
                    let (pi, c) = src_edge[e];
                    let q = wf.nodes[n].pos;
                    let at = is.center + is.x * q.x + is.y * q.y;
                    w.vtx(pi, c, at - w.at(pi, c))
                })
                .collect();
            let prim = w.polys[is.faces[0]].prim;
            if k == 0 {
                let front = self.build.name(&self.params.front_group);
                let slot = &mut self.build.polys[prim as usize];
                slot.pts = Some(pts);
                slot.vtx = vtx;
                slot.touched = true;
                slot.tags.push(front.clone());
                self.class[prim as usize] = Class::Front;
            } else {
                self.push(pts, vtx, prim, Class::Front);
            }
        }
        for (k, &pi) in is.faces.iter().enumerate() {
            if k > 0 || outer.is_empty() {
                self.dead.insert(w.polys[pi].prim as usize);
            }
        }
        Ok(())
    }

    /// Extrudes open border edges.
    fn edges(
        &mut self,
        set: Option<BTreeSet<(u32, u32)>>,
        report: &mut ExtrudeReport,
    ) -> Result<(), ExtrudeError> {
        let (w, params) = (self.w, self.params);
        let mult = w.number(&params.distance_attr)?;
        let mut open: Vec<(usize, usize)> = Vec::new();
        for ((a, b), users) in w.he.iter() {
            let key = (a.min(b), a.max(b));
            if set.as_ref().is_some_and(|s| !s.contains(&key)) {
                continue;
            }
            if users.len() == 1 && !w.he.contains_key(&(b, a)) {
                open.push(users[0]);
            } else if set.is_some()
                && report.skipped_edges.last().map(|e| e.0) != Some([key.0, key.1])
                && a == key.0
            {
                report
                    .skipped_edges
                    .push(([a, b], ExtrudeSkip::EdgeNotOpen));
            }
        }
        report.extruded_edges = open.len();
        let along_normal = params.what == ExtrudeWhat::EdgesAlongNormal;
        let start = |e: (usize, usize)| w.polys[e.0].pts[e.1];
        let stop = |e: (usize, usize)| w.polys[e.0].pts[w.polys[e.0].next(e.1)];
        let heading = |e: (usize, usize)| {
            let d = w.pos[stop(e) as usize] - w.pos[start(e) as usize];
            if along_normal {
                w.normal[e.0]
            } else {
                -w.normal[e.0].cross(d).normalize_or_zero()
            }
        };
        let amount = |e: (usize, usize)| {
            let m = mult.as_ref().map_or(1.0, |m| m[w.polys[e.0].prim as usize]);
            params.distance as f64 * m
        };
        // ---- chains ----
        let mut from: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut into: BTreeMap<u32, usize> = BTreeMap::new();
        for (i, &e) in open.iter().enumerate() {
            from.entry(start(e)).or_default().push(i);
            *into.entry(stop(e)).or_default() += 1;
        }
        // open chains start where nothing arrives, so visit those starts first
        let mut order: Vec<usize> = (0..open.len()).collect();
        order.sort_by_key(|&i| (into.contains_key(&start(open[i])), i));
        let mut used = vec![false; open.len()];
        for first in order {
            if used[first] {
                continue;
            }
            let mut chain = vec![first];
            used[first] = true;
            loop {
                let end = stop(open[chain[chain.len() - 1]]);
                let next = from
                    .get(&end)
                    .and_then(|v| v.iter().copied().find(|&i| !used[i]));
                let Some(n) = next else { break };
                used[n] = true;
                chain.push(n);
            }
            let m = chain.len();
            let closed = m > 2 && stop(open[chain[m - 1]]) == start(open[chain[0]]);
            // points of the chain with their motion
            let count = if closed { m } else { m + 1 };
            let (mut at, mut vel, mut src) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..count {
                let out = (i < m).then(|| open[chain[i]]);
                let inn = if i > 0 {
                    Some(open[chain[i - 1]])
                } else {
                    closed.then(|| open[chain[m - 1]])
                };
                let p = out.map(start).or(inn.map(stop)).expect("chain point");
                let v = match (inn, out) {
                    (Some(a), Some(b)) => {
                        miter(heading(a), heading(b)) * 0.5 * (amount(a) + amount(b))
                    }
                    (Some(a), None) | (None, Some(a)) => heading(a) * amount(a),
                    (None, None) => DVec3::ZERO,
                };
                src.push(p);
                at.push(w.pos[p as usize]);
                vel.push(v);
            }
            // ---- stop before the new border meets itself ----
            let mut t = 1.0f64;
            if params.inset_mode != InsetMode::Unlimited && !along_normal {
                let hit = if closed {
                    let normal = chain
                        .iter()
                        .map(|&i| w.normal[open[i].0])
                        .sum::<DVec3>()
                        .normalize_or(DVec3::Y);
                    let f = Front {
                        pos: at.iter().rev().copied().collect(),
                        vel: vel.iter().rev().copied().collect(),
                        key: (0..m as u32).collect(),
                        normal,
                    };
                    grow(&[f], 1.0, StopPolicy::All).first_event
                } else {
                    (0..m)
                        .filter_map(|i| {
                            let d = at[i + 1] - at[i];
                            let rate = (vel[i + 1] - vel[i]).dot(d.normalize_or_zero());
                            (rate < 0.0).then(|| d.length() / -rate)
                        })
                        .min_by(f64::total_cmp)
                };
                if let Some(h) = hit
                    && h * SHORT < t
                {
                    t = h * SHORT;
                }
                if hit.is_some() {
                    report.islands.push(IslandReport {
                        prim: w.polys[open[first].0].prim,
                        faces: m,
                        freeze_inset: hit.map(|h| (h * params.distance.abs() as f64) as f32),
                        inset: 0.0,
                        distance: (t * params.distance as f64) as f32,
                        stopped: t < 1.0,
                    });
                }
            }
            let rows = self.rows;
            let ring: Vec<Vec<u32>> = (0..=rows)
                .map(|k| {
                    let s = t * k as f64 / rows as f64;
                    (0..count)
                        .map(|i| {
                            if k == 0 {
                                return src[i];
                            }
                            let q = (at[i] + vel[i] * s).as_vec3();
                            self.build
                                .add_pt(Blend::one(src[i]), Some(q), Carrier::Free)
                        })
                        .collect()
                })
                .collect();
            for i in 0..m {
                let j = (i + 1) % count;
                let (pi, c) = open[chain[i]];
                let poly = &w.polys[pi];
                // continue the texture of the face beside the edge
                let out = if along_normal {
                    let d = at[j] - at[i];
                    -w.normal[pi].cross(d).normalize_or_zero() * amount((pi, c))
                } else {
                    DVec3::ZERO
                };
                let tex = |corner: usize, q: usize, k: usize| {
                    let v = if along_normal { out } else { vel[q] };
                    w.vtx(pi, corner, v * (t * k as f64 / rows as f64))
                };
                let e = poly.next(c);
                for k in 0..rows {
                    let pts = vec![ring[k][j], ring[k][i], ring[k + 1][i], ring[k + 1][j]];
                    let vtx = vec![
                        tex(e, j, k),
                        tex(c, i, k),
                        tex(c, i, k + 1),
                        tex(e, j, k + 1),
                    ];
                    self.push(pts, vtx, poly.prim, Class::Side);
                }
                self.rim(false, ring[0][i], ring[0][j]);
                self.rim(true, ring[rows][i], ring[rows][j]);
            }
        }
        Ok(())
    }
}

/// Lays a column of wall quads flat without stretching.
struct Unroll {
    scale: f64,
    a: DVec2,
    b: DVec2,
    started: bool,
}

impl Unroll {
    fn new(scale: f64, start: f64) -> Self {
        Self {
            scale,
            a: DVec2::new(start, 0.0),
            b: DVec2::ZERO,
            started: false,
        }
    }

    /// `q` = lower start, lower end, upper end, upper start.
    fn quad(&mut self, q: &[DVec3]) -> Vec<[f32; 2]> {
        let d = q[1] - q[0];
        if !self.started {
            self.b = self.a + DVec2::X * d.length();
            self.started = true;
        }
        let x3 = d.normalize_or_zero();
        let x2 = (self.b - self.a).normalize_or(DVec2::X);
        let y2 = x2.perp();
        let step = |from: DVec3, to: DVec3, o: DVec2| {
            let e = to - from;
            let u = e.dot(x3);
            o + x2 * u + y2 * (e - x3 * u).length()
        };
        let (na, nb) = (step(q[0], q[3], self.a), step(q[1], q[2], self.b));
        let s = |p: DVec2| [(p.x * self.scale) as f32, (p.y * self.scale) as f32];
        let out = vec![s(self.a), s(self.b), s(nb), s(na)];
        (self.a, self.b) = (na, nb);
        out
    }
}

/// Cuts each hole into the outline around it with a pair of coincident edges.
#[allow(clippy::type_complexity)]
fn bridge_holes(
    outer: &mut [Vec<(usize, usize)>],
    mut holes: Vec<Vec<(usize, usize)>>,
    xy: &dyn Fn(&[(usize, usize)]) -> Vec<DVec2>,
) {
    let blocked = |a: DVec2, b: DVec2, loops: &[Vec<DVec2>]| {
        let mut all = loops.to_vec();
        all.push(vec![a, b, (a + b) * 0.5]);
        let last = all.len() - 1;
        // only crossings with the bridge matter; loops themselves are simple
        find_crossing(&all, 1e-12).is_some_and(|(p, q)| p.0 == last || q.0 == last)
    };
    while !holes.is_empty() {
        let mut loops: Vec<Vec<DVec2>> = outer.iter().map(|l| xy(l)).collect();
        let n_outer = loops.len();
        loops.extend(holes.iter().map(|h| xy(h)));
        let mut pairs = Vec::new();
        for (o, ol) in loops[..n_outer].iter().enumerate() {
            for (h, hl) in loops[n_outer..].iter().enumerate() {
                for (i, p) in ol.iter().enumerate() {
                    for (j, q) in hl.iter().enumerate() {
                        pairs.push((p.distance_squared(*q), o, i, h, j));
                    }
                }
            }
        }
        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then((a.1, a.2, a.3, a.4).cmp(&(b.1, b.2, b.3, b.4)))
        });
        let pick = pairs
            .iter()
            .find(|&&(_, o, i, h, j)| !blocked(loops[o][i], loops[n_outer + h][j], &loops))
            .or(pairs.first());
        let Some(&(_, o, i, h, j)) = pick else { return };
        let hole = holes.remove(h);
        let mut cut = vec![outer[o][i]];
        cut.extend(hole[j..].iter().chain(&hole[..=j]).copied());
        let at = i;
        outer[o].splice(at..at, cut);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::GroupDomain;
    use crate::geo_fingerprint::content_hash;
    use crate::offset_events::tests::random_polygon;
    use crate::primitives::{primitive_cube, primitive_grid};
    use crate::sop_modeling::manifold_report;

    fn sheet(outline: &[DVec2]) -> GeoDetail {
        let mut g = GeoDetail::new();
        let mut ids = Vec::new();
        for p in outline {
            // counter-clockwise outline facing +Y
            ids.push(g.add_point(Vec3::new(p.y as f32, 0.0, p.x as f32)));
        }
        let uv: Vec<[f32; 2]> = outline.iter().map(|p| [p.x as f32, p.y as f32]).collect();
        g.add_polygon(&ids, &uv, None, 0, false);
        g.rebuild_edge_table();
        g
    }

    fn rect(a: f64, b: f64) -> GeoDetail {
        sheet(&[
            DVec2::ZERO,
            DVec2::new(a, 0.0),
            DVec2::new(a, b),
            DVec2::new(0.0, b),
        ])
    }

    fn cook(g: &GeoDetail, p: &ExtrudeParams) -> (GeoDetail, ExtrudeReport) {
        let (out, _, r) = extrude(g, p).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(content_hash(&out), content_hash(&extrude(g, p).unwrap().0));
        (out, r)
    }

    fn members(g: &GeoDetail, name: &str) -> Vec<usize> {
        g.prim_groups
            .get(name)
            .map(|g| g.iter_set_bits().collect())
            .unwrap_or_default()
    }

    fn ring(g: &GeoDetail, prim: usize) -> Vec<Vec3> {
        let p = &collect_polys(g)[prim];
        p.pts
            .iter()
            .map(|&q| g.point_position(q as usize))
            .collect()
    }

    fn plan(r: &[Vec3]) -> Vec<DVec2> {
        r.iter()
            .map(|p| DVec2::new(p.z as f64, p.x as f64))
            .collect()
    }

    fn clean(g: &GeoDetail, what: &str) {
        let m = manifold_report(g);
        assert_eq!(
            (m.non_manifold_edges, m.inconsistent_edges, m.orphan_points),
            (0, 0, 0),
            "{what}"
        );
    }

    #[test]
    fn narrow_rectangle_insets_exactly_and_freezes_at_its_middle() {
        let g = rect(1.0, 0.2);
        let p = ExtrudeParams {
            distance: 0.0,
            inset: 0.09,
            ..Default::default()
        };
        let (out, r) = cook(&g, &p);
        clean(&out, "rect");
        let f = plan(&ring(&out, members(&out, "extrude_front")[0]));
        let (lo, hi) = f
            .iter()
            .fold((f[0], f[0]), |(l, h), q| (l.min(*q), h.max(*q)));
        assert!((hi - lo - DVec2::new(0.82, 0.02)).abs().max_element() < 1e-7);
        assert!((r.islands[0].freeze_inset.unwrap() - 0.1).abs() < 1e-7);
        assert!(!r.islands[0].stopped);
        let (_, r) = cook(&g, &ExtrudeParams { inset: 5.0, ..p });
        assert!(r.islands[0].stopped && (r.islands[0].inset - 0.0999).abs() < 1e-6);
    }

    #[test]
    fn spike_front_stays_simple_far_past_its_in_radius() {
        // isosceles, 10 deg apex, height 1
        let h = 5f64.to_radians().tan();
        let g = sheet(&[
            DVec2::new(-h, 0.0),
            DVec2::new(h, 0.0),
            DVec2::new(0.0, 1.0),
        ]);
        let side = (h * h + 1.0).sqrt();
        let radius = 2.0 * h / (2.0 * h + 2.0 * side);
        for k in 0..=20 {
            let p = ExtrudeParams {
                inset: (radius * k as f64 * 0.5) as f32,
                ..Default::default()
            };
            let (out, r) = cook(&g, &p);
            let f = plan(&ring(&out, members(&out, "extrude_front")[0]));
            assert_eq!(find_crossing(std::slice::from_ref(&f), 0.0), None);
            assert!(signed_area(&f) > 0.0);
            if k > 0 {
                assert!((r.safe_inset.unwrap() as f64 - radius).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn thousand_random_fronts_never_cross() {
        for seed in 1..=1000u64 {
            let poly = random_polygon(seed);
            let g = sheet(&poly);
            for mode in [InsetMode::Stop, InsetMode::Merge] {
                for inset in [0.05, 0.3, 2.0] {
                    let p = ExtrudeParams {
                        inset,
                        inset_mode: mode,
                        ..Default::default()
                    };
                    let (out, r) = extrude(&g, &p).map(|x| (x.0, x.2)).unwrap();
                    clean(&out, "random");
                    let fronts: Vec<Vec<DVec2>> = members(&out, "extrude_front")
                        .iter()
                        .map(|&f| plan(&ring(&out, f)))
                        .collect();
                    let eps = 1e-6; // f32 positions
                    assert_eq!(find_crossing(&fronts, eps), None, "{seed} {mode:?} {inset}");
                    assert!(fronts.iter().all(|f| signed_area(f) > -1e-7));
                    if mode == InsetMode::Stop {
                        assert_eq!(fronts.len(), 1);
                        assert_eq!(r.islands[0].stopped, inset == 2.0 || r.islands[0].stopped);
                    }
                    if inset == 2.0 && mode == InsetMode::Merge {
                        assert!(fronts.is_empty());
                    }
                }
                // widening may also collide in a notch
                let p = ExtrudeParams {
                    inset: -0.3,
                    ..Default::default()
                };
                let out = extrude(&g, &p).unwrap().0;
                let f = plan(&ring(&out, members(&out, "extrude_front")[0]));
                assert_eq!(find_crossing(&[f], 1e-6), None, "{seed} outwards");
            }
        }
    }

    #[test]
    fn l_roof_planes_have_the_exact_slope_and_close_the_plan() {
        let l = [(0., 0.), (8., 0.), (8., 4.), (4., 4.), (4., 10.), (0., 10.)];
        let g = sheet(&l.map(|(x, y)| DVec2::new(x, y)));
        let p = ExtrudeParams {
            inset_mode: InsetMode::Roof {
                slope_deg: 45.0,
                max_height: 0.0,
            },
            output_back: true,
            ..Default::default()
        };
        let (out, _) = cook(&g, &p);
        assert!(manifold_report(&out).is_watertight());
        let sides = members(&out, "extrude_side");
        assert_eq!((sides.len(), members(&out, "extrude_front").len()), (6, 0));
        for s in sides {
            let n = newell_pos(&ring(&out, s)).as_dvec3().normalize();
            assert!((n.y.acos().to_degrees() - 45.0).abs() < 0.01);
        }
        assert!((out.bounding_box().1.y - 2.0).abs() < 1e-5);
        // cut flat
        let (flat, _) = cook(
            &g,
            &ExtrudeParams {
                inset_mode: InsetMode::Roof {
                    slope_deg: 45.0,
                    max_height: 1.0,
                },
                ..p.clone()
            },
        );
        assert!(manifold_report(&flat).is_watertight());
        assert_eq!(members(&flat, "extrude_front"), vec![0]);
        // a 3 x 3 face ring with a courtyard, merged as one island
        let mut ring3 = GeoDetail::from_polymesh(&primitive_grid(3.0, 3.0, 3, 3));
        for f in 0..9 {
            ring3.set_group_member(GroupDomain::Prim, "ring", f, f != 4);
        }
        let (yard, _) = cook(
            &ring3,
            &ExtrudeParams {
                group: Some("ring".into()),
                output_back: false,
                ..p
            },
        );
        clean(&yard, "courtyard");
        assert_eq!(members(&yard, "extrude_side").len(), 16);
        let merged = cook(
            &ring3,
            &ExtrudeParams {
                group: Some("ring".into()),
                inset: 0.25,
                inset_mode: InsetMode::Merge,
                ..Default::default()
            },
        )
        .0;
        let f = members(&merged, "extrude_front");
        assert_eq!(f.len(), 1);
        let a = newell_pos(&ring(&merged, f[0])).length() * 0.5;
        assert!((a - (2.5 * 2.5 - 1.5 * 1.5)).abs() < 1e-5, "{a}");
    }

    #[test]
    fn heights_follow_a_face_attribute() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 10, 10));
        for (name, v) in [("h", 0.01f32), ("twist", 0.0)] {
            g.ensure_attr(
                AttrDomain::Primitive,
                name,
                AttrType::F32,
                AttrInterpRule::CopyParent,
            );
            if let Some(AttrColumn::F32(c)) = g.prim_attrs.get_mut(name) {
                for i in 0..100 {
                    c.set(i, i as f32 * v);
                }
            }
        }
        let p = ExtrudeParams {
            what: ExtrudeWhat::EachFace,
            distance: 1.0,
            distance_attr: Some("h".into()),
            twist_attr: Some("twist".into()),
            twist_deg: 45.0,
            ..Default::default()
        };
        let (out, _) = cook(&g, &p);
        let up = newell_pos(&ring(&g, 0)).normalize().y;
        for i in 0..100 {
            for q in ring(&out, i) {
                assert!((q.y * up - i as f32 / 100.0).abs() < 1e-6);
            }
        }
        let e = extrude(
            &g,
            &ExtrudeParams {
                inset_attr: Some("nope".into()),
                ..p
            },
        )
        .unwrap_err();
        assert!(e.to_string().contains("\"h\""), "{e}");
    }

    #[test]
    fn sides_keep_the_texel_density_and_run_on() {
        // 2 m square with 1 texture unit over 2 m: 0.5 units per metre, 512 px/m at 1024 px
        let mut g = rect(2.0, 2.0);
        if let Some(AttrColumn::Vec2(c)) = g.vertex_attrs.get_mut("uv0") {
            for v in 0..4 {
                let q = c.get_or_default(v);
                c.set(v, [q[0] * 0.5, q[1] * 0.5]);
            }
        }
        for (inset, mode) in [
            (0.0, InsetMode::Stop),
            (0.3, InsetMode::Stop),
            (0.3, InsetMode::Merge),
        ] {
            let p = ExtrudeParams {
                distance: 0.7,
                inset,
                inset_mode: mode,
                divisions: 3,
                ..Default::default()
            };
            let (out, _) = cook(&g, &p);
            let Some(AttrColumn::Vec2(c)) = out.vertex_attrs.get("uv0") else {
                panic!("no uv")
            };
            for poly in collect_polys(&out) {
                let uv: Vec<DVec2> = (0..poly.pts.len())
                    .map(|k| c.get_or_default(poly.vtx(k) as usize))
                    .map(|t| DVec2::new(t[0] as f64, t[1] as f64))
                    .collect();
                let r = ring(&out, poly.prim as usize);
                let a = newell_pos(&r).length() as f64 * 0.5;
                let px = 1024.0 * (signed_area(&uv).abs() / a).sqrt();
                assert!((px - 512.0).abs() < 5.12, "{px} px/m");
            }
        }
    }

    #[test]
    fn open_box_rim_grows_upwards() {
        let mut g = GeoDetail::from_polymesh(&primitive_cube(1.0));
        // drop the top face
        let mut b = Build::identity(&g);
        b.polys.remove(2);
        g = emit_topo(b).0;
        let p = ExtrudeParams {
            what: ExtrudeWhat::EdgesInSurface,
            distance: 0.1,
            ..Default::default()
        };
        let (out, r) = cook(&g, &p);
        clean(&out, "rim");
        assert_eq!((r.extruded_edges, out.prim_count), (4, 9));
        assert!((out.bounding_box().1.y - 0.6).abs() < 1e-6);
        assert_eq!(manifold_report(&out).boundary_edges, 4);
        assert_eq!(out.edge_groups["extrude_front_rim"].count_ones(), 4);
        for f in members(&out, "extrude_side") {
            let q = ring(&out, f);
            let c = q.iter().sum::<Vec3>() / 4.0;
            assert!(newell_pos(&q).dot(c * Vec3::new(1.0, 0.0, 1.0)) > 0.0);
        }
        // flat sheet: grows by the same width on all four sides
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 3, 3));
        let (out, _) = cook(&grid, &p);
        clean(&out, "sheet");
        let (lo, hi) = out.bounding_box();
        assert!((hi - lo - Vec3::new(1.2, 0.0, 1.2)).length() < 1e-6);
        let (fin, _) = cook(
            &grid,
            &ExtrudeParams {
                what: ExtrudeWhat::EdgesAlongNormal,
                divisions: 2,
                ..p.clone()
            },
        );
        clean(&fin, "fin");
        assert_eq!(members(&fin, "extrude_side").len(), 24);
        // a border growing into a 1 m hole stops before it meets itself
        let mut frame = GeoDetail::from_polymesh(&primitive_grid(3.0, 3.0, 3, 3));
        let mut b = Build::identity(&frame);
        b.polys.remove(4);
        frame = emit_topo(b).0;
        frame.rebuild_edge_table();
        for i in 0..frame.edge_table.len() {
            let e = frame.edge_table[i].map(|p| frame.point_position(p as usize));
            if e.iter().all(|q| q.abs().max_element() < 0.6) {
                frame.set_group_member(GroupDomain::Edge, "hole", i, true);
            }
        }
        let (_, r) = cook(
            &frame,
            &ExtrudeParams {
                group: Some("hole".into()),
                distance: 0.8,
                ..p
            },
        );
        assert_eq!(r.extruded_edges, 4);
        assert!((r.safe_inset.unwrap() - 0.5).abs() < 1e-6 && r.islands[0].stopped);
    }

    #[test]
    fn walls_are_even_on_a_bent_sheet_and_rims_are_hard() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 4));
        for p in 0..g.point_count {
            let q = g.point_position(p);
            if q.z > 1e-6 {
                g.set_point_position(p, Vec3::new(q.x, q.y + q.z, 0.0));
            }
        }
        let p = ExtrudeParams {
            direction: ExtrudeDirection::EvenThickness,
            distance: 0.05,
            output_back: true,
            ..Default::default()
        };
        let (out, _) = cook(&g, &p);
        assert!(manifold_report(&out).is_watertight());
        for f in 0..g.prim_count {
            let (a, b) = (ring(&g, f), ring(&out, f));
            let n = newell_pos(&a).normalize();
            for q in b {
                assert!(((q - a[0]).dot(n) - 0.05).abs() < 1e-6);
            }
        }
        let Some(AttrColumn::Vec3(c)) = out.vertex_attrs.get("N") else {
            panic!("no normals")
        };
        for poly in collect_polys(&out) {
            let n = newell_pos(&ring(&out, poly.prim as usize)).normalize();
            for k in 0..poly.pts.len() {
                let m = Vec3::from_array(c.get_or_default(poly.vtx(k) as usize));
                assert!(m.dot(n) > 0.99);
            }
        }
        assert_eq!(out.edge_groups["extrude_front_rim"].count_ones(), 16);
        assert_eq!(out.edge_groups["extrude_back_rim"].count_ones(), 16);
    }

    #[test]
    fn split_edges_make_islands_and_bad_input_is_explained() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 4));
        g.rebuild_edge_table();
        for i in 0..g.edge_table.len() {
            let e = g.edge_table[i].map(|p| g.point_position(p as usize));
            if e.iter().all(|q| q.x.abs() < 1e-6) {
                g.set_group_member(GroupDomain::Edge, "cut", i, true);
            }
        }
        let p = ExtrudeParams {
            split_edge_group: Some("cut".into()),
            inset: 0.05,
            ..Default::default()
        };
        let (out, r) = cook(&g, &p);
        clean(&out, "split");
        assert_eq!(r.islands.len(), 2);
        assert_eq!(members(&out, "extrude_side").len(), 24);
        // the inner points of a 2 x 4 island stay, so the first cell limits the inset
        assert!((r.safe_inset.unwrap() - 0.25).abs() < 1e-6);
        let err = |p: ExtrudeParams| extrude(&g, &p).unwrap_err();
        assert!(matches!(
            err(ExtrudeParams {
                inset: f32::NAN,
                ..Default::default()
            }),
            ExtrudeError::BadNumber(_)
        ));
        assert!(matches!(
            err(ExtrudeParams {
                group: Some("x".into()),
                ..Default::default()
            }),
            ExtrudeError::MissingGroup { .. }
        ));
        let mut bad = g.clone();
        bad.set_point_position(0, Vec3::NAN);
        assert_eq!(extrude(&bad, &p).unwrap_err(), ExtrudeError::NotFinite(0));
        assert_eq!(
            cook(&GeoDetail::new(), &ExtrudeParams::default())
                .0
                .prim_count,
            0
        );
        // zero-area face and closed solid
        let flat = sheet(&[DVec2::ZERO, DVec2::X, DVec2::X * 2.0]);
        assert_eq!(
            cook(&flat, &p_plain()).1.skipped_faces,
            vec![(0, ExtrudeSkip::ZeroArea)]
        );
        let cube = GeoDetail::from_polymesh(&primitive_cube(1.0));
        let roof = ExtrudeParams {
            inset_mode: InsetMode::Roof {
                slope_deg: 30.0,
                max_height: 0.0,
            },
            ..Default::default()
        };
        assert_eq!(
            cook(&cube, &roof).1.skipped_faces,
            vec![(0, ExtrudeSkip::NoBorder)]
        );
        // each cube face gets its own pyramid
        let each = ExtrudeParams {
            what: ExtrudeWhat::EachFace,
            ..roof
        };
        let (out, _) = cook(&cube, &each);
        assert!(manifold_report(&out).is_watertight());
        assert_eq!(out.prim_count, 24);
    }

    fn p_plain() -> ExtrudeParams {
        ExtrudeParams::default()
    }

    #[test]
    #[ignore = "timing; run in release"]
    fn timing_ten_thousand_faces() {
        let g = GeoDetail::from_polymesh(&primitive_grid(100.0, 100.0, 100, 100));
        for what in [ExtrudeWhat::EachFace, ExtrudeWhat::Islands] {
            let p = ExtrudeParams {
                what,
                inset: 0.1,
                ..Default::default()
            };
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let out = extrude(&g, &p).unwrap().0;
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
                assert!(out.prim_count >= 10_000);
            }
            println!("extrude 10k faces {what:?}: {best:.1} ms");
        }
    }
}
