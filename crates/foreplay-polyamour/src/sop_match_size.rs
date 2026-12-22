// SPDX-License-Identifier: MPL-2.0
//! Fit and align a geometry to a box, and undo it (`foreplay-polyamour::sop_match_size`).
//!
//! The source is measured, scaled about its centre, measured again and moved so that the chosen
//! anchors agree. The total matrix can be stored on the detail class in double precision (two
//! single-precision parts), so a fit far from the origin restores exactly.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, GeoDetail, GroupDomain, PackedGeoPayload, PagedColumn,
};
use crate::instance_attrs::{payload_matrix, transform_geo};
use crate::sop_kit::{OpError, Surface, attr, bad_param, finite, group, positions};
use bevy_math::{DMat4, DVec2, DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// What the source is fitted to when no second input is wired.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitBox {
    pub center: [f32; 3],
    pub size: [f32; 3],
}

impl Default for FitBox {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            size: [1.0; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitAnchor {
    Min,
    Center,
    Max,
}

/// Placement along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitAxis {
    /// Off leaves the axis where scaling about the centre put it.
    pub align: bool,
    pub source: FitAnchor,
    /// `None`: same as `source`.
    pub target: Option<FitAnchor>,
    pub offset: f32,
}

impl Default for FitAxis {
    fn default() -> Self {
        Self {
            align: true,
            source: FitAnchor::Center,
            target: None,
            offset: 0.0,
        }
    }
}

/// The ratio that drives a uniform scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitBy {
    X,
    Y,
    Z,
    /// Smallest ratio: fits inside.
    #[default]
    Smallest,
    /// Largest ratio: covers the box.
    Largest,
    Perimeter,
    Area,
    Volume,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitScale {
    #[default]
    Off,
    PerAxis([bool; 3]),
    Uniform(FitBy),
}

/// Parameters of [`fit_align`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitAlignParams {
    /// Target box; a wired second input wins.
    pub reference: FitBox,
    pub scale: FitScale,
    pub axes: [FitAxis; 3],
    /// Shrinks the target box on every side before fitting.
    pub padding: f32,
    /// Point group of the source that is measured (all of it still moves).
    pub source_group: Option<String>,
    /// Point group of the second input that is measured.
    pub target_group: Option<String>,
    /// After aligning, slide along this direction until the first contact with the faces of
    /// the second input, e.g. `[0, -1, 0]` to rest on the ground.
    pub rest_direction: Option<[f32; 3]>,
    /// Detail attribute that keeps the total matrix for [`restore_fit`].
    pub store_attr: Option<String>,
    /// Further Vec3 attributes that turn and scale with the geometry.
    pub vector_attrs: Vec<String>,
}

impl Default for FitAlignParams {
    fn default() -> Self {
        Self {
            reference: FitBox::default(),
            scale: FitScale::Off,
            axes: [FitAxis::default(); 3],
            padding: 0.0,
            source_group: None,
            target_group: None,
            rest_direction: None,
            store_attr: Some("fit_transform".into()),
            vector_attrs: Vec::new(),
        }
    }
}

impl FitAlignParams {
    fn axis(source: FitAnchor, target: FitAnchor, offset: f32) -> FitAxis {
        FitAxis {
            align: true,
            source,
            target: Some(target),
            offset,
        }
    }

    /// Base on the plane `y = 0`, centred over the origin.
    #[must_use]
    pub fn on_ground() -> Self {
        let mut p = Self {
            reference: FitBox {
                size: [0.0; 3],
                ..Default::default()
            },
            ..Default::default()
        };
        p.axes[1] = Self::axis(FitAnchor::Min, FitAnchor::Center, 0.0);
        p
    }

    /// Centred on, and standing on top of, the second input.
    #[must_use]
    pub fn on_top_of() -> Self {
        let mut p = Self::default();
        p.axes[1] = Self::axis(FitAnchor::Min, FitAnchor::Max, 0.0);
        p
    }

    /// Next to the second input on the positive side of `axis` (0, 1, 2), bases level.
    #[must_use]
    pub fn beside(axis: usize, gap: f32) -> Self {
        let mut p = Self::default();
        p.axes[1] = Self::axis(FitAnchor::Min, FitAnchor::Min, 0.0);
        p.axes[axis.min(2)] = Self::axis(FitAnchor::Min, FitAnchor::Max, gap);
        p
    }

    /// Scaled uniformly to fit inside the target with a margin.
    #[must_use]
    pub fn inside(padding: f32) -> Self {
        Self {
            scale: FitScale::Uniform(FitBy::Smallest),
            padding,
            ..Default::default()
        }
    }
}

/// An axis-aligned box in double precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Bounds {
    fn new(b: (DVec3, DVec3)) -> Self {
        Self {
            min: b.0.to_array(),
            max: b.1.to_array(),
        }
    }
    #[must_use]
    pub fn size(&self) -> [f64; 3] {
        std::array::from_fn(|k| self.max[k] - self.min[k])
    }
    fn anchor(&self, k: usize, a: FitAnchor) -> f64 {
        match a {
            FitAnchor::Min => self.min[k],
            FitAnchor::Center => (self.min[k] + self.max[k]) * 0.5,
            FitAnchor::Max => self.max[k],
        }
    }
}

/// What [`fit_align`] measured and did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FitReport {
    pub source: Bounds,
    pub target: Bounds,
    pub result: Bounds,
    pub scale: [f64; 3],
    /// Total matrix, column by column.
    pub matrix: Vec<f64>,
    /// Distance slid by `rest_direction`.
    pub rest_distance: Option<f64>,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------------------------

type Span = (DVec3, DVec3);
const EMPTY: Span = (DVec3::INFINITY, DVec3::NEG_INFINITY);

fn grow(a: Span, p: DVec3) -> Span {
    (a.0.min(p), a.1.max(p))
}

fn span(points: &[Vec3]) -> Span {
    points
        .iter()
        .filter(|p| p.is_finite())
        .fold(EMPTY, |b, p| grow(b, p.as_dvec3()))
}

fn finite_span(s: Span) -> Option<Span> {
    (s.0.is_finite() && s.1.is_finite()).then_some(s)
}

/// Points of a packed item's content, nested items included.
fn content(geo: &GeoDetail, depth: usize) -> Vec<Vec3> {
    let mut out = own_points(geo);
    if depth < 8 {
        for pay in &geo.packed_payloads {
            if let Some(g) = &pay.geo {
                let m = payload_matrix(pay);
                let inner = content(g, depth + 1);
                out.extend(
                    inner
                        .into_iter()
                        .map(|p| m.transform_point3(p.as_dvec3()).as_vec3()),
                );
            }
        }
    }
    out
}

/// Points that carry geometry: the anchor points of packed items do not count.
fn own_points(geo: &GeoDetail) -> Vec<Vec3> {
    let pos = positions(geo);
    if geo.packed_payloads.is_empty() {
        return pos;
    }
    let mut used = vec![false; pos.len()];
    for p in crate::sop_kit::point_refs(geo) {
        if let Some(u) = used.get_mut(p as usize) {
            *u = true;
        }
    }
    pos.into_iter()
        .zip(used)
        .filter_map(|(p, u)| u.then_some(p))
        .collect()
}

/// True bounds: packed items count with their transformed content, which is never copied.
/// `None` when there is nothing finite to measure.
#[must_use]
pub fn exact_bounds(geo: &GeoDetail) -> Option<Bounds> {
    let mut best = span(&own_points(geo));
    // Points and local box of every distinct shared content.
    type Shared = (Vec<Vec3>, Span);
    let mut shared: HashMap<usize, Shared> = HashMap::new();
    let mut last = None;
    for pay in &geo.packed_payloads {
        if let Some(g) = &pay.geo {
            // Runs of one content are looked up once.
            if last.replace(Arc::as_ptr(g)) == Some(Arc::as_ptr(g)) {
                continue;
            }
            shared.entry(Arc::as_ptr(g) as usize).or_insert_with(|| {
                let p = content(g, 0);
                let s = span(&p);
                (p, s)
            });
        }
    }
    let of = |pay: &PackedGeoPayload| {
        pay.geo
            .as_ref()
            .map(|g| &shared[&(Arc::as_ptr(g) as usize)])
    };
    // The transformed local box contains the content, so only items whose box reaches past
    // what is already known need their points.
    let loose = |pay: &PackedGeoPayload, s: &Span| -> Span {
        let m = payload_matrix(pay);
        let (c, h) = ((s.0 + s.1) * 0.5, (s.1 - s.0) * 0.5);
        let c = m.transform_point3(c);
        let r = m.x_axis.truncate().abs() * h.x
            + m.y_axis.truncate().abs() * h.y
            + m.z_axis.truncate().abs() * h.z;
        (c - r, c + r)
    };
    let hold = |a: Span, b: Span| (a.0.min(b.0), a.1.max(b.1));
    let out = geo
        .packed_payloads
        .par_chunks(4096)
        .map(|items| {
            let mut b = EMPTY;
            let add = |b: Span, p: &PackedGeoPayload, s: &Shared| {
                let m = payload_matrix(p);
                s.0.iter()
                    .filter(|q| q.is_finite())
                    .fold(b, |b, q| grow(b, m.transform_point3(q.as_dvec3())))
            };
            // A ball round every item needs no matrix. The outermost balls first: they make
            // most of the others pass the test.
            let mut last: Option<(*const GeoDetail, Option<(&Shared, f64)>)> = None;
            let mut todo: Vec<(&PackedGeoPayload, &Shared, DVec3, f64)> =
                Vec::with_capacity(items.len());
            for p in items {
                let Some(g) = &p.geo else { continue };
                let at = Arc::as_ptr(g);
                let known = match last {
                    Some((old, known)) if old == at => known,
                    _ => of(p).filter(|s| finite_span(s.1).is_some()).map(|s| {
                        let far = s.1.0.abs().max(s.1.1.abs()).length();
                        (s, far * (1.0 + 1e-6))
                    }),
                };
                last = Some((at, known));
                let Some((s, far)) = known else { continue };
                let size = f64::from(Vec3::from_array(p.scale).abs().max_element());
                let c = Vec3::from_array(p.position).as_dvec3();
                todo.push((p, s, c, far * size));
            }
            let mut first = [(f64::NEG_INFINITY, usize::MAX); 6];
            for (i, (_, _, c, r)) in todo.iter().enumerate() {
                for k in 0..3 {
                    for (f, v) in [(2 * k, r - c[k]), (2 * k + 1, r + c[k])] {
                        if v > first[f].0 && v.is_finite() {
                            first[f] = (v, i);
                        }
                    }
                }
            }
            let fits = |p: &PackedGeoPayload, s: &Shared| finite_span(loose(p, &s.1));
            for (_, i) in first {
                if let Some((p, s, ..)) = todo.get(i)
                    && fits(p, s).is_some()
                {
                    b = add(b, p, s);
                }
            }
            for (p, s, c, r) in todo {
                if (c - r).cmpge(b.0).all() && (c + r).cmple(b.1).all() {
                    continue;
                }
                match fits(p, s) {
                    Some(l) if !(l.0.cmpge(b.0).all() && l.1.cmple(b.1).all()) => b = add(b, p, s),
                    _ => {}
                }
            }
            b
        })
        .reduce(|| EMPTY, hold);
    best = hold(best, out);
    finite_span(best).map(Bounds::new)
}

fn measured(geo: &GeoDetail, name: Option<&str>, port: usize) -> Result<Option<Bounds>, OpError> {
    let Some(name) = name else {
        return Ok(exact_bounds(geo));
    };
    let g = group(geo, GroupDomain::Point, name)?;
    let pos = positions(geo);
    let s = pos
        .iter()
        .enumerate()
        .filter(|(i, p)| g.contains(*i) && p.is_finite())
        .fold(EMPTY, |b, (_, p)| grow(b, p.as_dvec3()));
    match finite_span(s) {
        Some(s) => Ok(Some(Bounds::new(s))),
        None => Err(OpError::BadInput {
            port,
            why: format!("point group '{name}' is empty"),
            fix: "pick a group with points, or leave the group out".into(),
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Rest on
// ---------------------------------------------------------------------------------------------

/// How far `a` can move along unit `dir` until it first touches `b`. Negative when it has to
/// back out. `None` when they never meet.
fn contact(a: &Surface, b: &Surface, dir: DVec3) -> Option<f64> {
    let u = dir.any_orthonormal_vector();
    let v = dir.cross(u);
    // Triangles seen along `dir`: 2D corners plus depth.
    type Flat = [(DVec2, f64); 3];
    let flat = |s: &Surface| -> Vec<Flat> {
        s.corners
            .iter()
            .map(|c| {
                c.map(|p| {
                    let p = p.as_dvec3();
                    (DVec2::new(p.dot(u), p.dot(v)), p.dot(dir))
                })
            })
            .collect()
    };
    let (fa, fb) = (flat(a), flat(b));
    let boxed = |f: &Flat| {
        let lo = f[0].0.min(f[1].0).min(f[2].0);
        let hi = f[0].0.max(f[1].0).max(f[2].0);
        // Outward rounding keeps the exact tests below in charge.
        let lo = lo.as_vec2() - lo.as_vec2().abs() * 1e-6 - 1e-12;
        let hi = hi.as_vec2() + hi.as_vec2().abs() * 1e-6 + 1e-12;
        (lo.extend(0.0), hi.extend(0.0))
    };
    let tree = crate::remesh::Bvh::build(&fb.iter().map(boxed).collect::<Vec<_>>());
    if tree.nodes.is_empty() {
        return None;
    }
    let cross = |a: DVec2, b: DVec2| a.perp_dot(b);
    // Depth of triangle `t` at `q`, when `q` lies in it.
    let depth_at = |t: &Flat, q: DVec2| -> Option<f64> {
        let area = cross(t[1].0 - t[0].0, t[2].0 - t[0].0);
        if area == 0.0 {
            return None;
        }
        let w1 = cross(q - t[0].0, t[2].0 - t[0].0) / area;
        let w2 = cross(t[1].0 - t[0].0, q - t[0].0) / area;
        let w0 = 1.0 - w1 - w2;
        let e = -1e-9;
        (w0 >= e && w1 >= e && w2 >= e).then(|| w0 * t[0].1 + w1 * t[1].1 + w2 * t[2].1)
    };
    let gap = |x: &Flat, y: &Flat| -> f64 {
        let mut best = f64::INFINITY;
        for (q, d) in x {
            if let Some(h) = depth_at(y, *q) {
                best = best.min(h - d);
            }
        }
        for (q, d) in y {
            if let Some(h) = depth_at(x, *q) {
                best = best.min(d - h);
            }
        }
        for i in 0..3 {
            let (p0, p1) = (x[i], x[(i + 1) % 3]);
            for j in 0..3 {
                let (q0, q1) = (y[j], y[(j + 1) % 3]);
                let (r, s) = (p1.0 - p0.0, q1.0 - q0.0);
                let den = cross(r, s);
                if den == 0.0 {
                    continue;
                }
                let t = cross(q0.0 - p0.0, s) / den;
                let w = cross(q0.0 - p0.0, r) / den;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&w) {
                    let da = p0.1 + (p1.1 - p0.1) * t;
                    let db = q0.1 + (q1.1 - q0.1) * w;
                    best = best.min(db - da);
                }
            }
        }
        best
    };
    let best = fa
        .par_iter()
        .map(|x| {
            let (lo, hi) = boxed(x);
            let mut best = f64::INFINITY;
            let mut stack = vec![0u32];
            while let Some(n) = stack.pop() {
                let node = &tree.nodes[n as usize];
                if node.min.cmpgt(hi).any() || node.max.cmplt(lo).any() {
                    continue;
                }
                if node.count > 0 {
                    let s = node.start as usize;
                    for &i in &tree.items[s..s + node.count as usize] {
                        best = best.min(gap(x, &fb[i as usize]));
                    }
                } else {
                    stack.push(node.right);
                    stack.push(n + 1);
                }
            }
            best
        })
        .reduce(|| f64::INFINITY, f64::min);
    best.is_finite().then_some(best)
}

// ---------------------------------------------------------------------------------------------
// Fit and restore
// ---------------------------------------------------------------------------------------------

/// Scale that brings `from` to `to`; degenerate sizes give 1 and a warning.
fn factors(mode: FitScale, from: [f64; 3], to: [f64; 3], warnings: &mut Vec<String>) -> [f64; 3] {
    // Sizes below rounding of the whole box count as flat.
    let reach = from.iter().fold(0.0f64, |a, b| a.max(*b));
    let flat = |s: f64| s <= reach * 1e-9 || s == 0.0;
    let axis = ["X", "Y", "Z"];
    let mut one = |k: usize| {
        if flat(from[k]) {
            warnings.push(format!("source has no size on {}; kept factor 1", axis[k]));
            1.0
        } else if to[k] <= 0.0 {
            warnings.push(format!("target has no size on {}; kept factor 1", axis[k]));
            1.0
        } else {
            to[k] / from[k]
        }
    };
    let by = match mode {
        FitScale::Off => return [1.0; 3],
        FitScale::PerAxis(on) => {
            return std::array::from_fn(|k| if on[k] { one(k) } else { 1.0 });
        }
        FitScale::Uniform(by) => by,
    };
    let ratio = |f: fn([f64; 3]) -> f64| f(to) / f(from);
    let f = match by {
        FitBy::X => one(0),
        FitBy::Y => one(1),
        FitBy::Z => one(2),
        // Flat axes do not decide.
        FitBy::Smallest | FitBy::Largest => {
            let r = (0..3).filter(|&k| !flat(from[k])).map(|k| to[k] / from[k]);
            if by == FitBy::Smallest {
                r.fold(f64::INFINITY, f64::min)
            } else {
                r.fold(f64::NEG_INFINITY, f64::max)
            }
        }
        FitBy::Perimeter => ratio(|s| s[0] + s[1] + s[2]),
        FitBy::Area => ratio(|s| s[0] * s[1] + s[1] * s[2] + s[2] * s[0]).sqrt(),
        FitBy::Volume => ratio(|s| s[0] * s[1] * s[2]).cbrt(),
    };
    if f.is_finite() && f > 0.0 {
        [f; 3]
    } else {
        warnings.push(format!(
            "no usable {by:?} ratio between the two boxes; kept factor 1"
        ));
        [1.0; 3]
    }
}

/// Names of the two halves of a stored matrix.
fn low_part(name: &str) -> String {
    format!("{name}_low")
}

fn store(geo: &mut GeoDetail, name: &str, m: DMat4) {
    let m = m.to_cols_array();
    let hi = m.map(|x| x as f32);
    let lo = std::array::from_fn(|k| (m[k] - f64::from(hi[k])) as f32);
    let identity = DMat4::IDENTITY.as_mat4().to_cols_array();
    for (name, v, d) in [
        (name.to_string(), hi, identity),
        (low_part(name), lo, [0.0; 16]),
    ] {
        let col = PagedColumn::from_vec(vec![v; geo.detail_count], d);
        geo.detail_attrs.insert(name.clone(), AttrColumn::Mat4(col));
        geo.set_attr_interp_rule(AttrDomain::Detail, &name, AttrInterpRule::CopyParent);
    }
}

fn load(geo: &GeoDetail, name: &str) -> Result<DMat4, OpError> {
    let AttrColumn::Mat4(c) = attr(geo, AttrDomain::Detail, name)? else {
        return Err(OpError::WrongType {
            name: name.into(),
            found: geo.detail_attrs[name].kind(),
            what: "a restore".into(),
            fix: "name the attribute that the fit stored its matrix in".into(),
        });
    };
    let mut m = c.get_or_default(0).map(f64::from);
    if let Some(AttrColumn::Mat4(lo)) = geo.detail_attrs.get(&low_part(name)) {
        for (m, l) in m.iter_mut().zip(lo.get_or_default(0)) {
            *m += f64::from(l);
        }
    }
    Ok(DMat4::from_cols_array(&m))
}

/// Fits `geo` to the reference box, or to the bounds of `target`.
pub fn fit_align(
    geo: &mut GeoDetail,
    target: Option<&GeoDetail>,
    params: &FitAlignParams,
) -> Result<FitReport, OpError> {
    let r = &params.reference;
    finite("reference", &[r.center, r.size].concat())?;
    finite("padding", &[params.padding])?;
    finite("axes.offset", &params.axes.map(|a| a.offset))?;
    let mut report = FitReport {
        scale: [1.0; 3],
        ..Default::default()
    };
    let box_of = |r: &FitBox| {
        let c = Vec3::from_array(r.center).as_dvec3();
        let h = Vec3::from_array(r.size).as_dvec3().abs() * 0.5;
        Bounds::new((c - h, c + h))
    };
    let to = match target {
        Some(t) => measured(t, params.target_group.as_deref(), 1)?,
        None if params.target_group.is_some() => {
            return Err(OpError::BadInput {
                port: 1,
                why: "target_group needs a second input".into(),
                fix: "wire the target geometry, or leave target_group out".into(),
            });
        }
        None => Some(box_of(r)),
    };
    let mut clock = crate::phase_clock::Phases::start("fit");
    let from = measured(geo, params.source_group.as_deref(), 0)?;
    clock.lap("measure");
    let mut m = DMat4::IDENTITY;
    match (from, to) {
        (None, _) => report
            .warnings
            .push("the source is empty; passed through".into()),
        (_, None) => report
            .warnings
            .push("the target is empty; passed through".into()),
        (Some(from), Some(mut to)) => {
            report.source = from;
            for k in 0..3 {
                let c = to.anchor(k, FitAnchor::Center);
                let h = ((to.max[k] - to.min[k]) * 0.5 - f64::from(params.padding)).max(0.0);
                (to.min[k], to.max[k]) = (c - h, c + h);
            }
            report.target = to;
            let s = factors(params.scale, from.size(), to.size(), &mut report.warnings);
            report.scale = s;
            // Bounds scale with the points, so the second measurement is exact arithmetic.
            let c: [f64; 3] = std::array::from_fn(|k| from.anchor(k, FitAnchor::Center));
            let scaled = Bounds {
                min: std::array::from_fn(|k| c[k] + (from.min[k] - c[k]) * s[k]),
                max: std::array::from_fn(|k| c[k] + (from.max[k] - c[k]) * s[k]),
            };
            let shift: [f64; 3] = std::array::from_fn(|k| {
                let a = params.axes[k];
                if a.align {
                    to.anchor(k, a.target.unwrap_or(a.source)) + f64::from(a.offset)
                        - scaled.anchor(k, a.source)
                } else {
                    0.0
                }
            });
            m = DMat4::from_translation(DVec3::from_array(c) + DVec3::from_array(shift))
                * DMat4::from_scale(DVec3::from_array(s))
                * DMat4::from_translation(-DVec3::from_array(c));
        }
    }
    if let Some(d) = params.rest_direction {
        let dir = Vec3::from_array(d).as_dvec3();
        let Some(target) = target else {
            return Err(OpError::BadInput {
                port: 1,
                why: "rest_direction needs something to rest on".into(),
                fix: "wire the ground geometry as the second input".into(),
            });
        };
        if !dir.is_finite() || dir.length_squared() < 1e-12 {
            return Err(bad_param(
                "rest_direction",
                "it has no length",
                "use [0, -1, 0]",
            ));
        }
        let dir = dir.normalize();
        let mut moved = geo.clone();
        transform_geo(&mut moved, m, &[]);
        let (a, b) = (
            Surface::new(&moved, |_| true),
            Surface::new(target, |_| true),
        );
        if a.is_empty() || b.is_empty() {
            return Err(OpError::BadInput {
                port: usize::from(!a.is_empty()),
                why: "contact needs polygons on both inputs".into(),
                fix: "unpack or convert the input to polygons first".into(),
            });
        }
        match contact(&a, &b, dir) {
            Some(t) => {
                m = DMat4::from_translation(dir * t) * m;
                report.rest_distance = Some(t);
            }
            None => report
                .warnings
                .push("nothing lies along rest_direction; not moved".into()),
        }
    }
    let sheared = transform_geo(geo, m, &params.vector_attrs);
    clock.lap("transform");
    if sheared > 0 {
        report.warnings.push(format!(
            "{sheared} rotated packed items cannot take a per-axis scale exactly; \
             realise them first or scale uniformly"
        ));
    }
    if !geo.vdb_volumes.is_empty() && m != DMat4::IDENTITY {
        report
            .warnings
            .push("volumes were not moved; convert them to polygons first".into());
    }
    if let Some(name) = params.store_attr.as_deref().filter(|n| !n.is_empty()) {
        // Several fits in a row are undone together by one restore.
        let total = load(geo, name).map_or(m, |old| m * old);
        store(geo, name, total);
    }
    report.matrix = m.to_cols_array().to_vec();
    report.result = exact_bounds(geo).unwrap_or_default();
    clock.lap("measure result");
    if params.scale == FitScale::Off
        && let Some(hint) = unit_hint(&report.source)
    {
        report.warnings.push(hint);
    }
    Ok(report)
}

/// A guess at a wrong import unit. Never applied, only said.
fn unit_hint(b: &Bounds) -> Option<String> {
    let s = b.size().into_iter().fold(0.0, f64::max);
    (s >= 50.0 && s <= 1000.0).then(|| {
        format!(
            "the source is {s:.1} units large; if it is a prop modelled in centimetres, scale it by 0.01"
        )
    })
}

/// Parameters of [`restore_fit`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RestoreFitParams {
    pub attr: String,
    /// Remove the stored matrix afterwards.
    pub remove: bool,
    pub vector_attrs: Vec<String>,
}

impl Default for RestoreFitParams {
    fn default() -> Self {
        Self {
            attr: "fit_transform".into(),
            remove: true,
            vector_attrs: Vec::new(),
        }
    }
}

/// Applies the inverse of the matrix a fit stored.
pub fn restore_fit(geo: &mut GeoDetail, params: &RestoreFitParams) -> Result<(), OpError> {
    let m = load(geo, &params.attr)?;
    let inv = m.inverse();
    if !inv.is_finite() || m.determinant() == 0.0 {
        return Err(bad_param(
            "attr",
            format!("the matrix in '{}' cannot be inverted", params.attr),
            "store the transform of a fit with a non-zero scale",
        ));
    }
    transform_geo(geo, inv, &params.vector_attrs);
    if params.remove {
        geo.detail_attrs.remove(&params.attr);
        geo.detail_attrs.remove(&low_part(&params.attr));
    }
    Ok(())
}

/// Random spheres that share their content.
#[cfg(test)]
pub(crate) fn packed_items(n: u64) -> GeoDetail {
    use crate::geo_detail::{PackedGeoKind, PagedColumn};
    use crate::sop_kit::{hash2, unit};
    use bevy_math::Quat;
    let shared = Arc::new(GeoDetail::from_polymesh(
        &crate::primitives::primitive_uv_sphere(0.5, 8, 6),
    ));
    let mut pays = Vec::new();
    let mut g = GeoDetail::new();
    for i in 0..n {
        let u = |k| unit(hash2(k, i)) as f32 - 0.5;
        let at = Vec3::new(u(1), u(2), u(3)) * 100.0;
        pays.push(PackedGeoPayload {
            kind: PackedGeoKind::Geometry,
            label: String::new(),
            disk_path: None,
            fragment_id: i as i32,
            position: at.to_array(),
            orient: Quat::from_xyzw(u(4), u(5), u(6), 1.0)
                .normalize()
                .to_array(),
            scale: [1.0 + u(7), 1.0 + u(8), 1.0],
            geo: Some(shared.clone()),
        });
    }
    let pos: Vec<[f32; 3]> = pays.iter().map(|p| p.position).collect();
    g.point_count = pos.len();
    g.point_attrs.insert(
        "P".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(pos, [0.0; 3])),
    );
    for p in pays {
        g.push_packed_primitive(p);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::*;
    use crate::sop_kit::{hash2, unit};
    use bevy_math::DMat3;

    fn boxed(min: Vec3, size: Vec3) -> GeoDetail {
        let mut m = primitive_cube(1.0);
        for p in &mut m.positions {
            *p = min + (*p + 0.5) * size;
        }
        GeoDetail::from_polymesh(&m)
    }

    #[test]
    fn random_boxes_agree_on_every_anchor_and_mode() {
        use FitAnchor::{Center, Max, Min};
        let mut worst = 0.0f64;
        for i in 0..10_000u64 {
            let mut k = 0;
            let mut u = || {
                k += 1;
                unit(hash2(i, k)) as f32
            };
            let mut v = |lo: f32, hi: f32| {
                Vec3::new(
                    lo + (hi - lo) * u(),
                    lo + (hi - lo) * u(),
                    lo + (hi - lo) * u(),
                )
            };
            let (sa, sb) = (v(0.1, 10.0), v(0.1, 10.0));
            let mut a = boxed(v(-20.0, 20.0), sa);
            let b = boxed(v(-20.0, 20.0), sb);
            let pick = |n: u64, m: u64| (hash2(i ^ 0xabc, n) % m) as usize;
            let anchors = [Min, Center, Max];
            let by = [
                FitBy::X,
                FitBy::Y,
                FitBy::Z,
                FitBy::Smallest,
                FitBy::Largest,
                FitBy::Perimeter,
                FitBy::Area,
                FitBy::Volume,
            ];
            let p = FitAlignParams {
                scale: match pick(0, 10) {
                    8 => FitScale::Off,
                    9 => FitScale::PerAxis([true, pick(1, 2) == 0, true]),
                    n => FitScale::Uniform(by[n]),
                },
                axes: std::array::from_fn(|k| FitAxis {
                    align: true,
                    source: anchors[pick(k as u64 + 2, 3)],
                    target: Some(anchors[pick(k as u64 + 5, 3)]),
                    offset: pick(k as u64 + 8, 3) as f32 * 0.5,
                }),
                ..Default::default()
            };
            let before = exact_bounds(&a).unwrap().size();
            let r = fit_align(&mut a, Some(&b), &p).unwrap();
            // Measured from the points, independently of the report.
            let (got, to) = (exact_bounds(&a).unwrap(), exact_bounds(&b).unwrap());
            for k in 0..3 {
                let ax = p.axes[k];
                let want = to.anchor(k, ax.target.unwrap()) + f64::from(ax.offset);
                let reach = to.size().into_iter().chain(got.size()).fold(0.0, f64::max);
                worst = worst.max((got.anchor(k, ax.source) - want).abs() / reach);
                let size = before[k] * r.scale[k];
                assert!((got.size()[k] - size).abs() < 1e-5 * reach.max(20.0));
            }
            let (f, t) = (got.size(), to.size());
            let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-4, "{p:?} {a} {b}");
            match p.scale {
                FitScale::Uniform(FitBy::Volume) => near(f.iter().product(), t.iter().product()),
                FitScale::Uniform(FitBy::Perimeter) => near(f.iter().sum(), t.iter().sum()),
                FitScale::Uniform(FitBy::Area) => {
                    let area = |s: [f64; 3]| s[0] * s[1] + s[1] * s[2] + s[2] * s[0];
                    near(area(f), area(t));
                }
                FitScale::Uniform(FitBy::Smallest) => {
                    near((0..3).map(|k| f[k] / t[k]).fold(0.0, f64::max), 1.0);
                }
                _ => {}
            }
        }
        println!("worst anchor error {worst:e} of size");
        assert!(worst < 1e-5, "{worst:e}");
    }

    #[test]
    fn fit_and_restore_is_exact_ten_kilometres_out() {
        let mut g = GeoDetail::from_polymesh(&primitive_uv_sphere(0.7, 24, 12));
        let p: Vec<Vec3> = positions(&g)
            .iter()
            .map(|p| *p * Vec3::new(1.0, 2.0, 0.5) + Vec3::new(10_000.0, 37.0, -10_000.0))
            .collect();
        crate::sop_kit::set_positions(&mut g, &p);
        let fit = FitAlignParams {
            scale: FitScale::PerAxis([true; 3]),
            ..Default::default()
        };
        let before = g.clone();
        let r = fit_align(&mut g, None, &fit).unwrap();
        assert!(r.result.size().iter().all(|s| (s - 1.0).abs() < 1e-6));
        restore_fit(&mut g, &RestoreFitParams::default()).unwrap();
        let worst = positions(&g)
            .iter()
            .zip(&p)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        assert_eq!(worst, 0.0, "metres off");
        assert_eq!(
            g.detail_attrs.keys().collect::<Vec<_>>(),
            before.detail_attrs.keys().collect::<Vec<_>>()
        );
        assert!(restore_fit(&mut g, &RestoreFitParams::default()).is_err());
    }

    #[test]
    fn flat_and_empty_input_warn_instead_of_failing() {
        let mut card = GeoDetail::from_polymesh(&primitive_plane(2.0));
        let fit = FitAlignParams {
            scale: FitScale::PerAxis([true; 3]),
            ..Default::default()
        };
        let r = fit_align(&mut card, None, &fit).unwrap();
        assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
        assert_eq!(r.result.size(), [1.0, 0.0, 1.0]);
        for by in [FitBy::Y, FitBy::Volume, FitBy::Smallest, FitBy::Area] {
            let mut card = GeoDetail::from_polymesh(&primitive_plane(2.0));
            let p = FitAlignParams {
                scale: FitScale::Uniform(by),
                ..Default::default()
            };
            let r = fit_align(&mut card, None, &p).unwrap();
            assert!(
                positions(&card).iter().all(|p| p.is_finite()),
                "{by:?} {r:?}"
            );
        }
        let r = fit_align(&mut GeoDetail::new(), None, &fit).unwrap();
        assert!(r.warnings[0].contains("empty"));
        let r = fit_align(&mut card, Some(&GeoDetail::new()), &fit).unwrap();
        assert!(r.warnings[0].contains("empty"));
        let p = FitAlignParams {
            source_group: Some("x".into()),
            ..Default::default()
        };
        assert!(fit_align(&mut card, None, &p).is_err());
        let p = FitAlignParams {
            padding: f32::NAN,
            ..Default::default()
        };
        assert!(fit_align(&mut card, None, &p).is_err());
    }

    #[test]
    fn normals_follow_the_inverse_transpose() {
        let mut g = GeoDetail::from_polymesh(&primitive_uv_sphere(0.5, 48, 24));
        // Exact sphere normals.
        let refs = crate::sop_kit::point_refs(&g);
        let pos = positions(&g);
        let n = refs
            .iter()
            .map(|p| pos[*p as usize].normalize().to_array())
            .collect();
        g.vertex_attrs.insert(
            "N".into(),
            AttrColumn::Vec3(PagedColumn::from_vec(n, [0.0; 3])),
        );
        let p = FitAlignParams {
            reference: FitBox {
                center: [0.0; 3],
                size: [1.0, 2.0, 4.0],
            },
            scale: FitScale::PerAxis([true; 3]),
            ..Default::default()
        };
        fit_align(&mut g, None, &p).unwrap();
        let AttrColumn::Vec3(n) = &g.vertex_attrs["N"] else {
            panic!()
        };
        let pos = positions(&g);
        let mut worst = 0.0f64;
        for (v, p) in refs.iter().enumerate() {
            let p = pos[*p as usize].as_dvec3();
            let want = (p / DVec3::new(0.25, 1.0, 4.0)).normalize();
            let got = Vec3::from_array(n.get_or_default(v)).as_dvec3();
            worst = worst.max(got.cross(want).length().asin().to_degrees());
        }
        assert!(worst < 0.05, "{worst}");
    }

    #[test]
    fn presets_and_groups() {
        let table = boxed(Vec3::new(1.0, 0.0, 1.0), Vec3::new(2.0, 0.75, 1.0));
        let mut cup = boxed(Vec3::new(9.0, 9.0, 9.0), Vec3::splat(0.1));
        let b = fit_align(&mut cup, Some(&table), &FitAlignParams::on_top_of())
            .unwrap()
            .result;
        assert!((b.min[1] - 0.75).abs() < 1e-6 && (b.min[0] - 1.95).abs() < 1e-6);
        let b = fit_align(&mut cup, None, &FitAlignParams::on_ground())
            .unwrap()
            .result;
        assert!(b.min[1].abs() < 1e-6 && (b.min[0] + 0.05).abs() < 1e-6);
        let b = fit_align(&mut cup, Some(&table), &FitAlignParams::beside(0, 0.25))
            .unwrap()
            .result;
        assert!((b.min[0] - 3.25).abs() < 1e-6 && b.min[1].abs() < 1e-6);
        let r = fit_align(&mut cup, Some(&table), &FitAlignParams::inside(0.05)).unwrap();
        assert!((r.result.size()[1] - 0.65).abs() < 1e-6);

        // Measured by one corner of the source, the rest follows.
        let mut chair = boxed(Vec3::ZERO, Vec3::ONE);
        let corner = positions(&chair)
            .iter()
            .position(|p| *p == Vec3::ONE)
            .unwrap();
        chair.set_group_member(GroupDomain::Point, "peg", corner, true);
        let p = FitAlignParams {
            source_group: Some("peg".into()),
            ..Default::default()
        };
        let r = fit_align(&mut chair, None, &p).unwrap();
        assert_eq!(r.result.max, [0.0; 3]);
        assert_eq!(r.result.min, [-1.0; 3]);
        let mut big = boxed(Vec3::ZERO, Vec3::splat(90.0));
        let r = fit_align(&mut big, None, &FitAlignParams::on_ground()).unwrap();
        assert!(r.warnings[0].contains("0.01"));
        assert_eq!(r.scale, [1.0; 3]);
    }

    #[test]
    fn sphere_rests_on_a_slope() {
        let (s, c) = 30f64.to_radians().sin_cos();
        // One large quad, tilted 30 degrees about Z through the origin.
        let mut slope = GeoDetail::new();
        let ids: Vec<u32> = [(-20.0, 20.0), (20.0, 20.0), (20.0, -20.0), (-20.0, -20.0)]
            .iter()
            .map(|&(x, z): &(f64, f64)| slope.add_point(DVec3::new(x * c, x * s, z).as_vec3()))
            .collect();
        slope.add_polygon(&ids, &[], None, 0, false);
        let n = DVec3::new(-s, c, 0.0);
        for (at, dir) in [
            (4.0, [0.0, -1.0, 0.0]),
            (-1.0, [0.0, -2.0, 0.0]),
            (4.0, [0.3, -1.0, 0.1]),
        ] {
            let mut ball = GeoDetail::from_polymesh(&primitive_uv_sphere(1.0, 48, 24));
            let mut p = FitAlignParams {
                rest_direction: Some(dir),
                ..Default::default()
            };
            p.axes[1].offset = at;
            p.reference.size = [0.0; 3];
            // The box of the slope is centred on the origin too.
            let r = fit_align(&mut ball, Some(&slope), &p).unwrap();
            assert!(r.rest_distance.is_some());
            let low = positions(&ball)
                .iter()
                .map(|p| p.as_dvec3().dot(n))
                .fold(f64::INFINITY, f64::min);
            assert!(low.abs() <= 1e-5, "gap or penetration {low:e}");
        }
        // Edge on edge: two crossed wedges only touch between vertices.
        let ridge = |turn: bool, up: bool| {
            let mut g = GeoDetail::new();
            let k = if up { 1.0 } else { -1.0 };
            let q = |x: f32, y: f32, z: f32| {
                if turn {
                    Vec3::new(z, y * k, x)
                } else {
                    Vec3::new(x, y * k, z)
                }
            };
            let v: Vec<u32> = [
                q(-3.0, 0.0, 0.0),
                q(3.0, 0.0, 0.0),
                q(3.0, -1.0, 1.0),
                q(-3.0, -1.0, 1.0),
                q(3.0, -1.0, -1.0),
                q(-3.0, -1.0, -1.0),
            ]
            .into_iter()
            .map(|p| g.add_point(p))
            .collect();
            g.add_polygon(&[v[0], v[1], v[2], v[3]], &[], None, 0, false);
            g.add_polygon(&[v[1], v[0], v[5], v[4]], &[], None, 0, false);
            g
        };
        let mut top = ridge(true, false);
        let mut p = FitAlignParams {
            rest_direction: Some([0.0, -1.0, 0.0]),
            ..Default::default()
        };
        p.axes[1].offset = 5.0;
        fit_align(&mut top, Some(&ridge(false, true)), &p).unwrap();
        let low = positions(&top)
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        assert!(low.abs() < 1e-6, "{low}");
    }

    #[test]
    fn packed_items_use_true_bounds_and_stay_packed() {
        let mut g = packed_items(5000);
        let brute = |g: &GeoDetail| {
            let mut b = EMPTY;
            for pay in &g.packed_payloads {
                let m = DMat3::from_mat4(payload_matrix(pay));
                for p in positions(pay.geo.as_ref().unwrap()) {
                    b = grow(
                        b,
                        m * p.as_dvec3() + Vec3::from_array(pay.position).as_dvec3(),
                    );
                }
            }
            Bounds::new(b)
        };
        let (got, want) = (exact_bounds(&g).unwrap(), brute(&g));
        for k in 0..3 {
            assert!(
                (got.min[k] - want.min[k]).abs() < 1e-9 && (got.max[k] - want.max[k]).abs() < 1e-9
            );
        }
        let shared = g.packed_payloads[0].geo.clone().unwrap();
        let r = fit_align(&mut g, None, &FitAlignParams::inside(0.0)).unwrap();
        assert!(r.warnings.is_empty());
        assert!((r.result.size().into_iter().fold(0.0, f64::max) - 1.0).abs() < 1e-5);
        assert!(
            g.packed_payloads
                .iter()
                .all(|p| Arc::ptr_eq(p.geo.as_ref().unwrap(), &shared))
        );
        assert_eq!(
            g.point_position(9).to_array(),
            g.packed_payloads[9].position
        );
        let p = FitAlignParams {
            scale: FitScale::PerAxis([true, false, false]),
            reference: FitBox {
                size: [9.0; 3],
                center: [0.0; 3],
            },
            ..Default::default()
        };
        assert!(fit_align(&mut g, None, &p).unwrap().warnings[0].contains("packed"));
    }

    #[test]
    #[ignore = "timing"]
    fn timing_100k_packed() {
        let mut g = packed_items(100_000);
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let b = exact_bounds(&g);
            println!("bounds of 100k packed: {:?} {:?}", t.elapsed(), b.is_some());
            let t = std::time::Instant::now();
            fit_align(&mut g, None, &FitAlignParams::inside(0.0)).unwrap();
            println!("fit 100k packed: {:?}", t.elapsed());
        }
    }
}
