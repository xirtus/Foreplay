// SPDX-License-Identifier: MPL-2.0
//! SectionLoom: curve resampling, rotation-minimising frames, sweep and loft
//! (`foreplay-polyamour::section_loom`, register T10).
//!
//! Licensed under `MPL-2.0`.
//!
//! Original Rust kernels. Houdini's Resample / Sweep / Loft nodes were studied only from their
//! public manual pages (see `docs/design/polymour-overhaul/rea/section-loom.md`); no SideFX
//! text, code or assets are reproduced. The frame transport generalises the Flora organ
//! sampler's parallel-transport frames (`arbor_geometry::parallel_transport_frames`) to all
//! modelling, using double-reflection rotation-minimising frames.
//!
//! * [`resample_polyline`] places stations by arc length: fixed maximum segment length, fixed
//!   count, or a curvature-adaptive density that is equidistributed along the curve, so corners
//!   get more stations and straight runs fewer. Every station remembers the source segment and
//!   parameter it came from, so spine attributes interpolate exactly.
//! * [`rotation_minimising_frames`] uses the double-reflection method. Closed curves have their
//!   holonomy spread evenly along the length so the frame closes without a seam.
//! * [`sweep`] places one or more profiles along each spine curve. Profiles are matched by arc
//!   length, so different point counts are allowed, and blended along the spine. Scale and twist
//!   ramps are sampled curves over `curveu`. Closed sections get watertight end caps and UVs are
//!   laid out by arc length.
//! * [`loft`] skins a surface through an ordered list of curves with matched point counts,
//!   start-point alignment for closed curves and continuous UVs.
//!
//! All kernels are deterministic: ordered containers only, no hashing, no threads.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind, GroupDomain,
};
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------------------------
// Curve extraction and ramps
// ---------------------------------------------------------------------------------------------

/// A curve read from a [`GeoDetail`]: a polyline (open) or a polygon (closed).
#[derive(Clone, Debug, PartialEq)]
pub struct SourceCurve {
    /// Source primitive index.
    pub prim: u32,
    /// Source point indices in order (closed curves do not repeat the first point).
    pub points: Vec<u32>,
    pub closed: bool,
}

impl SourceCurve {
    pub fn positions(&self, geo: &GeoDetail) -> Vec<Vec3> {
        self.points
            .iter()
            .map(|&p| geo.point_position(p as usize))
            .collect()
    }
}

/// Every polyline (open; closed if it ends on its first point or position) and, when `polygons_as_closed`
/// is set, every polygon (closed) of `geo`, in primitive order.
pub fn extract_curves(geo: &GeoDetail, polygons_as_closed: bool) -> Vec<SourceCurve> {
    let mut out = Vec::new();
    for (prim, kind) in geo.primitives.iter().enumerate() {
        let (vs, vc, mut closed) = match *kind {
            GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => (vert_start, vert_count, false),
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } if polygons_as_closed => (vert_start, vert_count, true),
            _ => continue,
        };
        let mut points: Vec<u32> = (0..vc as usize)
            .map(|k| geo.vertex_point_ref(vs as usize + k))
            .collect();
        let same_end = |a: u32, b: u32| {
            a == b
                || geo
                    .point_position(a as usize)
                    .distance_squared(geo.point_position(b as usize))
                    < 1e-12
        };
        if !closed && points.len() > 2 && same_end(points[0], points[points.len() - 1]) {
            points.pop();
            closed = true;
        }
        if points.len() >= 2 {
            out.push(SourceCurve {
                prim: prim as u32,
                points,
                closed,
            });
        }
    }
    out
}

/// A piecewise-linear sampled curve `u -> value` (u usually `curveu` in `[0, 1]`).
/// Keys are `[u, value]`; evaluation clamps outside the key range.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ramp {
    pub keys: Vec<[f32; 2]>,
}

impl Ramp {
    pub fn new(keys: &[[f32; 2]]) -> Self {
        let mut keys = keys.to_vec();
        keys.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Self { keys }
    }

    /// Value at `u`; `default` when the ramp has no keys.
    pub fn eval(&self, u: f32, default: f32) -> f32 {
        let k = &self.keys;
        match k.len() {
            0 => default,
            1 => k[0][1],
            _ => {
                if u <= k[0][0] {
                    return k[0][1];
                }
                for w in k.windows(2) {
                    if u <= w[1][0] {
                        let span = w[1][0] - w[0][0];
                        let t = if span > 1e-12 {
                            (u - w[0][0]) / span
                        } else {
                            1.0
                        };
                        return w[0][1] + (w[1][1] - w[0][1]) * t;
                    }
                }
                k[k.len() - 1][1]
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Resample
// ---------------------------------------------------------------------------------------------

/// How stations are spaced along a curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ResampleMode {
    /// Even arc-length spacing with no segment longer than `length`.
    MaxSegment { length: f32 },
    /// Exactly `segments` even arc-length segments.
    Count { segments: u32 },
    /// Station density follows turning angle: no segment longer than `max_length` or shorter
    /// than `min_length`, and no more than `max_angle_deg` of turning per segment.
    Adaptive {
        max_length: f32,
        min_length: f32,
        max_angle_deg: f32,
    },
}

impl Default for ResampleMode {
    fn default() -> Self {
        Self::MaxSegment { length: 0.1 }
    }
}

/// A resampled point: position, source segment `seg` (from point `seg` to `seg + 1`, wrapping
/// for closed curves) with parameter `t`, and arc length `s` from the curve start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    pub pos: Vec3,
    pub seg: usize,
    pub t: f32,
    pub s: f32,
}

fn segment_lengths(pos: &[Vec3], closed: bool) -> Vec<f32> {
    let n = pos.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    (0..segs)
        .map(|i| pos[i].distance(pos[(i + 1) % n]))
        .collect()
}

/// Total arc length of a polyline.
pub fn curve_length(pos: &[Vec3], closed: bool) -> f32 {
    segment_lengths(pos, closed).iter().sum()
}

/// Station at arc length `s`.
fn station_at(pos: &[Vec3], lens: &[f32], cum: &[f32], s: f32) -> Station {
    let n = pos.len();
    let seg = match cum.binary_search_by(|c| c.total_cmp(&s)) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    }
    .min(lens.len().saturating_sub(1));
    let l = lens.get(seg).copied().unwrap_or(0.0);
    let t = if l > 1e-12 {
        ((s - cum[seg]) / l).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let a = pos[seg];
    let b = pos[(seg + 1) % n];
    Station {
        pos: a.lerp(b, t),
        seg,
        t,
        s,
    }
}

/// Resamples a polyline by arc length. Open curves keep both end points; closed curves return
/// stations without repeating the start.
pub fn resample_polyline(pos: &[Vec3], closed: bool, mode: &ResampleMode) -> Vec<Station> {
    let n = pos.len();
    if n < 2 {
        return pos
            .iter()
            .map(|&p| Station {
                pos: p,
                seg: 0,
                t: 0.0,
                s: 0.0,
            })
            .collect();
    }
    let lens = segment_lengths(pos, closed);
    let mut cum = Vec::with_capacity(lens.len() + 1);
    let mut acc = 0.0f32;
    cum.push(0.0);
    for &l in &lens {
        acc += l;
        cum.push(acc);
    }
    let total = acc;
    if total <= 1e-12 {
        return vec![station_at(pos, &lens, &cum, 0.0)];
    }

    // Piecewise-constant density rho(s) (stations per unit length) as (s0, s1, rho) pieces.
    let pieces: Vec<(f32, f32, f32)> = match mode {
        ResampleMode::MaxSegment { length } => vec![(0.0, total, 1.0 / length.max(1e-6))],
        ResampleMode::Count { segments } => vec![(0.0, total, (*segments).max(1) as f32 / total)],
        ResampleMode::Adaptive {
            max_length,
            min_length,
            max_angle_deg,
        } => {
            let max_angle = max_angle_deg.to_radians().max(1e-4);
            let lo = 1.0 / max_length.max(1e-6);
            let hi = 1.0 / min_length.max(1e-6).min(max_length.max(1e-6));
            // Turning angle at every point, as density over the two adjacent half segments.
            let turn = |i: usize| -> f32 {
                if !closed && (i == 0 || i + 1 == n) {
                    return 0.0;
                }
                let a = pos[(i + n - 1) % n];
                let b = pos[i];
                let c = pos[(i + 1) % n];
                let d0 = (b - a).normalize_or_zero();
                let d1 = (c - b).normalize_or_zero();
                d0.dot(d1).clamp(-1.0, 1.0).acos()
            };
            let mut out = Vec::new();
            for (seg, &l) in lens.iter().enumerate() {
                let i0 = seg;
                let i1 = (seg + 1) % n;
                let prev_len = if closed || i0 > 0 {
                    lens[(seg + lens.len() - 1) % lens.len()]
                } else {
                    l
                };
                let next_len = if closed || i1 + 1 < n {
                    lens[(seg + 1) % lens.len()]
                } else {
                    l
                };
                let k0 = turn(i0) / (0.5 * (prev_len + l)).max(1e-9);
                let k1 = turn(i1) / (0.5 * (l + next_len)).max(1e-9);
                let rho0 = (k0 / max_angle).clamp(lo, hi);
                let rho1 = (k1 / max_angle).clamp(lo, hi);
                let mid = cum[seg] + 0.5 * l;
                out.push((cum[seg], mid, rho0));
                out.push((mid, cum[seg + 1], rho1));
            }
            out
        }
    };
    // Equidistribute: N(s) = integral of rho; place stations at equal N steps.
    let mut w_cum = Vec::with_capacity(pieces.len() + 1);
    let mut w = 0.0f64;
    w_cum.push(0.0f64);
    for &(s0, s1, rho) in &pieces {
        w += ((s1 - s0) * rho) as f64;
        w_cum.push(w);
    }
    let segs = (w.ceil() as usize).max(1);
    let count = if closed { segs } else { segs + 1 };
    let mut out = Vec::with_capacity(count);
    let mut pi = 0usize;
    for k in 0..count {
        let target = w * k as f64 / segs as f64;
        let s = if !closed && k + 1 == count {
            total
        } else {
            while pi + 1 < pieces.len() && w_cum[pi + 1] < target {
                pi += 1;
            }
            let (s0, s1, rho) = pieces[pi];
            ((s0 as f64 + (target - w_cum[pi]) / rho as f64) as f32).clamp(s0, s1)
        };
        out.push(station_at(pos, &lens, &cum, s));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------------------------

/// An orthonormal frame on a curve; `binormal = tangent x normal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveFrame {
    pub origin: Vec3,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub binormal: Vec3,
    /// Arc length from the curve start.
    pub s: f32,
}

/// How the first (or every) frame normal is chosen.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum UpVector {
    /// Initial normal from the axis least aligned with the first tangent, then transported.
    #[default]
    Auto,
    /// Initial normal is this vector made perpendicular to the first tangent, then transported
    /// without twist.
    Initial([f32; 3]),
    /// Every frame's normal is this vector made perpendicular to its tangent (no transport;
    /// flips when the tangent passes through the axis).
    Constant([f32; 3]),
    /// Per-station up vector interpolated from a `Vec3` spine point attribute; stations where it
    /// is parallel to the tangent fall back to the transported normal.
    PointAttr(String),
}

fn perp(t: Vec3, hint: Vec3) -> Option<Vec3> {
    let n = hint - t * t.dot(hint);
    (n.length_squared() > 1e-10).then(|| n.normalize())
}

fn auto_perp(t: Vec3) -> Vec3 {
    let a = t.abs();
    let axis = if a.x <= a.y && a.x <= a.z {
        Vec3::X
    } else if a.y <= a.z {
        Vec3::Y
    } else {
        Vec3::Z
    };
    perp(t, axis).unwrap_or(Vec3::X)
}

/// Unit tangents by central difference (one-sided at open ends).
pub fn station_tangents(pos: &[Vec3], closed: bool) -> Vec<Vec3> {
    let n = pos.len();
    let mut out: Vec<Vec3> = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = if closed {
            (pos[(i + n - 1) % n], pos[(i + 1) % n])
        } else if n == 1 {
            (pos[0], pos[0])
        } else if i == 0 {
            (pos[0], pos[1])
        } else if i + 1 == n {
            (pos[n - 2], pos[n - 1])
        } else {
            (pos[i - 1], pos[i + 1])
        };
        let d = b - a;
        let t = if d.length_squared() > 1e-16 {
            d.normalize()
        } else {
            out.last().copied().unwrap_or(Vec3::Z)
        };
        out.push(t);
    }
    out
}

/// Double-reflection rotation-minimising frames (Wang, Juttler, Zheng and Liu 2008) along
/// `pos`, with `initial` as the first normal. Closed curves get their holonomy angle spread
/// linearly over arc length so the last frame transports back onto the first.
pub fn rotation_minimising_frames(
    pos: &[Vec3],
    closed: bool,
    initial: Option<Vec3>,
) -> Vec<CurveFrame> {
    let n = pos.len();
    if n == 0 {
        return Vec::new();
    }
    let tan = station_tangents(pos, closed);
    let mut normals = Vec::with_capacity(n);
    normals.push(
        initial
            .and_then(|h| perp(tan[0], h))
            .unwrap_or_else(|| auto_perp(tan[0])),
    );
    let reflect = |r: Vec3, ti: Vec3, x0: Vec3, x1: Vec3, t1: Vec3| -> Vec3 {
        let v1 = x1 - x0;
        let c1 = v1.length_squared();
        if c1 < 1e-20 {
            return perp(t1, r).unwrap_or(r);
        }
        let r_l = r - v1 * (2.0 / c1 * v1.dot(r));
        let t_l = ti - v1 * (2.0 / c1 * v1.dot(ti));
        let v2 = t1 - t_l;
        let c2 = v2.length_squared();
        let r1 = if c2 < 1e-20 {
            r_l
        } else {
            r_l - v2 * (2.0 / c2 * v2.dot(r_l))
        };
        perp(t1, r1).unwrap_or_else(|| auto_perp(t1))
    };
    for i in 0..n - 1 {
        let r = reflect(normals[i], tan[i], pos[i], pos[i + 1], tan[i + 1]);
        normals.push(r);
    }
    let mut s = vec![0.0f32; n];
    for i in 1..n {
        s[i] = s[i - 1] + pos[i].distance(pos[i - 1]);
    }
    if closed && n > 2 {
        // Transport the last normal across the closing segment and measure the mismatch.
        let back = reflect(normals[n - 1], tan[n - 1], pos[n - 1], pos[0], tan[0]);
        let b0 = tan[0].cross(normals[0]);
        let angle = back.dot(b0).atan2(back.dot(normals[0]));
        let total = s[n - 1] + pos[n - 1].distance(pos[0]);
        if total > 1e-12 {
            for i in 0..n {
                let a = -angle * s[i] / total;
                normals[i] = Quat::from_axis_angle(tan[i], -a) * normals[i];
            }
        }
    }
    (0..n)
        .map(|i| {
            let t = tan[i];
            let nn = perp(t, normals[i]).unwrap_or_else(|| auto_perp(t));
            CurveFrame {
                origin: pos[i],
                tangent: t,
                normal: nn,
                binormal: t.cross(nn).normalize_or_zero(),
                s: s[i],
            }
        })
        .collect()
}

/// Rotates a frame's normal and binormal about its tangent by `angle` radians.
pub fn roll_frame(f: &mut CurveFrame, angle: f32) {
    if angle != 0.0 {
        let q = Quat::from_axis_angle(f.tangent, angle);
        f.normal = (q * f.normal).normalize();
        f.binormal = f.tangent.cross(f.normal).normalize_or_zero();
    }
}

// ---------------------------------------------------------------------------------------------
// Attribute helpers
// ---------------------------------------------------------------------------------------------

/// Writes `lerp(src[a], src[b], t)` into `dst[di]` for float-like columns; other kinds (and
/// `CopyParent` attributes) copy the nearer parent.
pub(crate) fn lerp_column(
    dst: &mut AttrColumn,
    di: usize,
    src: &AttrColumn,
    a: usize,
    b: usize,
    t: f32,
    rule: AttrInterpRule,
) {
    let near = if t < 0.5 { a } else { b };
    if matches!(rule, AttrInterpRule::CopyParent) {
        dst.copy_from(di, src, near);
        return;
    }
    macro_rules! vlerp {
        ($d:expr, $s:expr, $n:expr) => {{
            let x = $s.get_or_default(a);
            let y = $s.get_or_default(b);
            let mut o = x;
            for k in 0..$n {
                o[k] = x[k] + (y[k] - x[k]) * t;
            }
            $d.set(di, o);
        }};
    }
    match (dst, src) {
        (AttrColumn::F32(d), AttrColumn::F32(s)) => {
            let x = s.get_or_default(a);
            let y = s.get_or_default(b);
            d.set(di, x + (y - x) * t);
        }
        (AttrColumn::Vec2(d), AttrColumn::Vec2(s)) => vlerp!(d, s, 2),
        (AttrColumn::Vec3(d), AttrColumn::Vec3(s)) => vlerp!(d, s, 3),
        (AttrColumn::Vec4(d), AttrColumn::Vec4(s)) => vlerp!(d, s, 4),
        (d, s) => d.copy_from(di, s, near),
    }
}

/// Registers every attribute of `src` on `domain` in `out` (except `P` and `point_ref`).
fn mirror_attrs(out: &mut GeoDetail, src: &GeoDetail, domain: AttrDomain) -> Vec<String> {
    let mut names = Vec::new();
    for (name, col) in src.domain_attrs(domain) {
        if name == "P" || name == "point_ref" {
            continue;
        }
        let rule = src.get_attr_interp_rule(domain, name);
        out.ensure_attr(domain, name, col.kind(), rule);
        names.push(name.clone());
    }
    names
}

fn set_f32(geo: &mut GeoDetail, dom: AttrDomain, name: &str, i: usize, v: f32) {
    if let Some(AttrColumn::F32(c)) = geo.domain_attrs_mut(dom).get_mut(name) {
        c.set(i, v);
    }
}

fn set_i32(geo: &mut GeoDetail, dom: AttrDomain, name: &str, i: usize, v: i32) {
    if let Some(AttrColumn::I32(c)) = geo.domain_attrs_mut(dom).get_mut(name) {
        c.set(i, v);
    }
}

fn set_vec3(geo: &mut GeoDetail, dom: AttrDomain, name: &str, i: usize, v: Vec3) {
    if let Some(AttrColumn::Vec3(c)) = geo.domain_attrs_mut(dom).get_mut(name) {
        c.set(i, v.to_array());
    }
}

/// Copies the spine attributes at `station` onto output point `di`.
fn station_attrs(
    out: &mut GeoDetail,
    src: &GeoDetail,
    names: &[String],
    curve: &SourceCurve,
    st: &Station,
    di: usize,
) {
    let n = curve.points.len();
    let a = curve.points[st.seg % n] as usize;
    let b = curve.points[(st.seg + 1) % n] as usize;
    for name in names {
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        if let (Some(s), Some(d)) = (src.point_attrs.get(name), out.point_attrs.get_mut(name)) {
            lerp_column(d, di, s, a, b, st.t, rule);
        }
    }
    let near = if st.t < 0.5 { a } else { b };
    for (name, grp) in &src.point_groups {
        out.set_group_member(GroupDomain::Point, name, di, grp.contains(near));
    }
}

/// Gives output primitive `prim` the primitive groups of the curve it was made from.
fn curve_groups(out: &mut GeoDetail, src: &GeoDetail, curve: &SourceCurve, prim: usize) {
    for (name, grp) in &src.prim_groups {
        let member = grp.contains(curve.prim as usize);
        out.set_group_member(GroupDomain::Prim, name, prim, member);
    }
}

// ---------------------------------------------------------------------------------------------
// Resample operator
// ---------------------------------------------------------------------------------------------

/// Parameters of the `Resample` operator.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResampleParams {
    pub mode: ResampleMode,
}

/// Resamples every curve of `src` (polylines; closed polygons are treated as closed curves and
/// stay polygons). Output point attributes: `curveu` (0..1 by arc length), `curve_dist`
/// (arc length), `curve_tangent` (unit) and `curve_id` (source primitive); every spine point
/// attribute is interpolated by arc length and primitive attributes are copied. Non-curve
/// primitives are dropped.
pub fn resample(src: &GeoDetail, p: &ResampleParams) -> GeoDetail {
    let mut out = GeoDetail::new();
    out.interner = src.interner.clone();
    let pnames = mirror_attrs(&mut out, src, AttrDomain::Point);
    let prim_names = mirror_attrs(&mut out, src, AttrDomain::Primitive);
    for (name, ty) in [
        ("curveu", AttrType::F32),
        ("curve_dist", AttrType::F32),
        ("curve_tangent", AttrType::Vec3),
        ("curve_id", AttrType::I32),
    ] {
        out.ensure_attr(AttrDomain::Point, name, ty, AttrInterpRule::Lerp);
    }
    out.set_attr_interp_rule(AttrDomain::Point, "curve_id", AttrInterpRule::CopyParent);
    for curve in extract_curves(src, true) {
        let pos = curve.positions(src);
        let total = curve_length(&pos, curve.closed).max(1e-12);
        let st = resample_polyline(&pos, curve.closed, &p.mode);
        let spos: Vec<Vec3> = st.iter().map(|s| s.pos).collect();
        let tan = station_tangents(&spos, curve.closed);
        let mut ids = Vec::with_capacity(st.len());
        for (k, s) in st.iter().enumerate() {
            let i = out.add_point(s.pos) as usize;
            station_attrs(&mut out, src, &pnames, &curve, s, i);
            set_f32(&mut out, AttrDomain::Point, "curveu", i, s.s / total);
            set_f32(&mut out, AttrDomain::Point, "curve_dist", i, s.s);
            set_vec3(&mut out, AttrDomain::Point, "curve_tangent", i, tan[k]);
            set_i32(
                &mut out,
                AttrDomain::Point,
                "curve_id",
                i,
                curve.prim as i32,
            );
            ids.push(i as u32);
        }
        let prim = if curve.closed
            && matches!(
                src.primitives[curve.prim as usize],
                GeoPrimKind::Polygon { .. }
            ) {
            out.add_polygon(&ids, &[], None, 0, false)
        } else {
            if curve.closed {
                ids.push(ids[0]);
            }
            out.add_polyline(&ids)
        };
        for name in &prim_names {
            if let (Some(s), Some(d)) = (src.prim_attrs.get(name), out.prim_attrs.get_mut(name)) {
                d.copy_from(prim, s, curve.prim as usize);
            }
        }
        curve_groups(&mut out, src, &curve, prim);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Grid surface emitter shared by sweep and loft
// ---------------------------------------------------------------------------------------------

/// A rows x columns point grid to be skinned with quads.
struct Grid {
    /// `rows[r][c]` positions.
    rows: Vec<Vec<Vec3>>,
    /// Columns wrap (closed section / closed curves).
    col_closed: bool,
    /// Rows wrap (closed spine).
    row_closed: bool,
    /// Per-column U (length `cols + 1` when `col_closed`, the last entry is the seam).
    col_u: Vec<f32>,
    /// Per-row V (length `rows + 1` when `row_closed`).
    row_v: Vec<f32>,
    caps: bool,
    /// Planar section coordinates for cap UVs, per column (optional).
    cap_uv: Option<Vec<[f32; 2]>>,
}

struct GridOut {
    /// Output point id of `(row, col)`.
    pts: Vec<Vec<u32>>,
    side_prims: Vec<usize>,
    cap_prims: Vec<usize>,
}

fn emit_grid(out: &mut GeoDetail, g: &Grid, smooth: bool) -> GridOut {
    let nr = g.rows.len();
    let nc = g.rows.first().map_or(0, Vec::len);
    let mut pts = Vec::with_capacity(nr);
    for row in &g.rows {
        pts.push(row.iter().map(|&p| out.add_point(p)).collect::<Vec<u32>>());
    }
    let mut side_prims = Vec::new();
    let mut cap_prims = Vec::new();
    if nr < 2 || nc < 2 {
        return GridOut {
            pts,
            side_prims,
            cap_prims,
        };
    }
    let row_spans = if g.row_closed { nr } else { nr - 1 };
    let col_spans = if g.col_closed { nc } else { nc - 1 };
    for r in 0..row_spans {
        let r1 = (r + 1) % nr;
        for c in 0..col_spans {
            let c1 = (c + 1) % nc;
            let quad = [pts[r][c], pts[r][c1], pts[r1][c1], pts[r1][c]];
            let (u0, u1) = (g.col_u[c], g.col_u[c + 1]);
            let (v0, v1) = (g.row_v[r], g.row_v[r + 1]);
            let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
            side_prims.push(out.add_polygon(&quad, &uvs, None, 0, smooth));
        }
    }
    if g.caps && g.col_closed && !g.row_closed && nc >= 3 {
        let uv_of = |c: usize| g.cap_uv.as_ref().map_or([0.0, 0.0], |u| u[c]);
        let start: Vec<u32> = (0..nc).rev().map(|c| pts[0][c]).collect();
        let suv: Vec<[f32; 2]> = (0..nc).rev().map(uv_of).collect();
        cap_prims.push(out.add_polygon(&start, &suv, None, 0, false));
        let end: Vec<u32> = (0..nc).map(|c| pts[nr - 1][c]).collect();
        let euv: Vec<[f32; 2]> = (0..nc).map(uv_of).collect();
        cap_prims.push(out.add_polygon(&end, &euv, None, 0, false));
    }
    GridOut {
        pts,
        side_prims,
        cap_prims,
    }
}

/// Signed volume of the given polygon prims (divergence theorem, fan triangulation).
fn signed_volume(geo: &GeoDetail, prims: &[usize]) -> f32 {
    let mut v = 0.0;
    for &p in prims {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = geo.primitives[p]
        {
            let pos: Vec<Vec3> = (0..vert_count as usize)
                .map(|k| geo.point_position(geo.vertex_point_ref(vert_start as usize + k) as usize))
                .collect();
            for i in 1..pos.len().saturating_sub(1) {
                v += pos[0].dot(pos[i].cross(pos[i + 1])) / 6.0;
            }
        }
    }
    v
}

// `AttrColumn` has no swap; go through one-element scratch columns.
trait SingleClone {
    fn clone_single(&self, idx: usize) -> AttrColumn;
}
impl SingleClone for AttrColumn {
    fn clone_single(&self, idx: usize) -> AttrColumn {
        let mut c = AttrColumn::new_default(self.kind(), 1);
        c.copy_from(0, self, idx);
        c
    }
}

/// Makes closed results face outward: flips every listed prim when the signed volume is
/// negative.
fn orient_outward(geo: &mut GeoDetail, prims: &[usize]) {
    if signed_volume(geo, prims) < 0.0 {
        reverse_prims(geo, prims);
    }
}

fn reverse_prims(geo: &mut GeoDetail, prims: &[usize]) {
    for &p in prims {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = geo.primitives[p]
        {
            let vs = vert_start as usize;
            let n = vert_count as usize;
            for col in geo.vertex_attrs.values_mut() {
                for k in 0..n / 2 {
                    let a = vs + k;
                    let b = vs + n - 1 - k;
                    let ta = col.clone_single(a);
                    let tb = col.clone_single(b);
                    col.copy_from(a, &tb, 0);
                    col.copy_from(b, &ta, 0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sweep
// ---------------------------------------------------------------------------------------------

/// Cross-section source for [`sweep`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SectionShape {
    /// Regular `columns`-gon of `radius` (closed).
    Circle { radius: f32, columns: u32 },
    /// Square of side `width` (closed, 4 columns).
    Square { width: f32 },
    /// Flat strip of `width` along the frame normal (open, 2 columns).
    Ribbon { width: f32 },
    /// Curves from input 1, authored in the XY plane (x along the frame normal, y along the
    /// binormal). Several curves are spread evenly along each spine and blended.
    Input,
}

/// Parameters of the `Sweep` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SweepParams {
    pub shape: SectionShape,
    /// Resample the spine first (otherwise its points are the stations).
    pub resample: Option<ResampleMode>,
    pub up: UpVector,
    /// Constant roll of every section, degrees.
    pub roll_deg: f32,
    /// Twist accumulated per unit of arc length, degrees.
    pub twist_deg_per_unit: f32,
    /// Extra twist in degrees as a function of `curveu`.
    pub twist_ramp: Option<Ramp>,
    /// Uniform section scale.
    pub scale: f32,
    /// Scale multiplier as a function of `curveu`.
    pub scale_ramp: Option<Ramp>,
    /// Resample input profiles to this many points (default: the largest profile count).
    pub profile_points: Option<u32>,
    /// Cap the ends of closed sections on open spines.
    pub end_caps: bool,
    /// UV scale; with `uv_by_length` U and V are world lengths times this scale, otherwise
    /// both are normalised to `[0, 1]` and multiplied by it.
    pub uv_scale: [f32; 2],
    pub uv_by_length: bool,
}

impl Default for SweepParams {
    fn default() -> Self {
        Self {
            shape: SectionShape::Circle {
                radius: 0.1,
                columns: 8,
            },
            resample: None,
            up: UpVector::Auto,
            roll_deg: 0.0,
            twist_deg_per_unit: 0.0,
            twist_ramp: None,
            scale: 1.0,
            scale_ramp: None,
            profile_points: None,
            end_caps: true,
            uv_scale: [1.0, 1.0],
            uv_by_length: true,
        }
    }
}

/// One or more 2D sections with matched point counts.
struct Sections {
    profiles: Vec<Vec<[f32; 2]>>,
    closed: bool,
}

/// Resamples a polyline to exactly `count` points (closed: `count` distinct stations).
pub(crate) fn resample_count(pos: &[Vec3], closed: bool, count: usize) -> Vec<Vec3> {
    let segs = if closed {
        count
    } else {
        count.saturating_sub(1)
    }
    .max(1);
    resample_polyline(
        pos,
        closed,
        &ResampleMode::Count {
            segments: segs as u32,
        },
    )
    .into_iter()
    .map(|s| s.pos)
    .collect()
}

fn signed_area(p: &[[f32; 2]]) -> f32 {
    let n = p.len();
    (0..n)
        .map(|i| {
            let a = p[i];
            let b = p[(i + 1) % n];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f32>()
        * 0.5
}

fn build_sections(p: &SweepParams, profiles: Option<&GeoDetail>) -> Result<Sections, String> {
    let sec = match &p.shape {
        SectionShape::Circle { radius, columns } => {
            let n = (*columns).max(3) as usize;
            Sections {
                profiles: vec![
                    (0..n)
                        .map(|k| {
                            let a = std::f32::consts::TAU * k as f32 / n as f32;
                            [radius * a.cos(), radius * a.sin()]
                        })
                        .collect(),
                ],
                closed: true,
            }
        }
        SectionShape::Square { width } => {
            let h = width * 0.5;
            Sections {
                profiles: vec![vec![[h, -h], [h, h], [-h, h], [-h, -h]]],
                closed: true,
            }
        }
        SectionShape::Ribbon { width } => {
            let h = width * 0.5;
            Sections {
                profiles: vec![vec![[-h, 0.0], [h, 0.0]]],
                closed: false,
            }
        }
        SectionShape::Input => {
            let geo = profiles.ok_or("sweep: SectionShape::Input needs input 1")?;
            let curves = extract_curves(geo, true);
            if curves.is_empty() {
                return Err("sweep: input 1 has no curves".into());
            }
            let closed = curves[0].closed;
            if curves.iter().any(|c| c.closed != closed) {
                return Err("sweep: profiles mix open and closed curves".into());
            }
            let count = p
                .profile_points
                .map(|c| c as usize)
                .unwrap_or_else(|| curves.iter().map(|c| c.points.len()).max().unwrap_or(2));
            let count = count.max(if closed { 3 } else { 2 });
            let profiles = curves
                .iter()
                .map(|c| {
                    let pos = c.positions(geo);
                    let same = pos.len() == count;
                    let pts = if same {
                        pos
                    } else {
                        resample_count(&pos, closed, count)
                    };
                    pts.iter().map(|v| [v.x, v.y]).collect()
                })
                .collect();
            Sections { profiles, closed }
        }
    };
    let mut sec = sec;
    // Closed sections wind counter-clockwise in (normal, binormal) so sides face outward.
    if sec.closed {
        for prof in &mut sec.profiles {
            if signed_area(prof) < 0.0 {
                prof.reverse();
                prof.rotate_right(1);
            }
        }
    }
    Ok(sec)
}

fn profile_at(sec: &Sections, u: f32) -> Vec<[f32; 2]> {
    let k = sec.profiles.len();
    if k == 1 {
        return sec.profiles[0].clone();
    }
    let x = u.clamp(0.0, 1.0) * (k - 1) as f32;
    let i = (x.floor() as usize).min(k - 2);
    let t = x - i as f32;
    sec.profiles[i]
        .iter()
        .zip(&sec.profiles[i + 1])
        .map(|(a, b)| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
        .collect()
}

fn frames_for(
    spine: &GeoDetail,
    curve: &SourceCurve,
    stations: &[Station],
    up: &UpVector,
) -> Vec<CurveFrame> {
    let pos: Vec<Vec3> = stations.iter().map(|s| s.pos).collect();
    let initial = match up {
        UpVector::Initial(v) | UpVector::Constant(v) => Some(Vec3::from_array(*v)),
        _ => None,
    };
    let mut frames = rotation_minimising_frames(&pos, curve.closed, initial);
    for (f, st) in frames.iter_mut().zip(stations) {
        f.s = st.s;
    }
    match up {
        UpVector::Constant(v) => {
            let v = Vec3::from_array(*v);
            for f in &mut frames {
                if let Some(nn) = perp(f.tangent, v) {
                    f.normal = nn;
                    f.binormal = f.tangent.cross(nn).normalize_or_zero();
                }
            }
        }
        UpVector::PointAttr(name) => {
            if let Some(AttrColumn::Vec3(col)) = spine.point_attrs.get(name) {
                let n = curve.points.len();
                for (f, st) in frames.iter_mut().zip(stations) {
                    let a = Vec3::from_array(col.get_or_default(curve.points[st.seg % n] as usize));
                    let b = Vec3::from_array(
                        col.get_or_default(curve.points[(st.seg + 1) % n] as usize),
                    );
                    if let Some(nn) = perp(f.tangent, a.lerp(b, st.t)) {
                        f.normal = nn;
                        f.binormal = f.tangent.cross(nn).normalize_or_zero();
                    }
                }
            }
        }
        _ => {}
    }
    frames
}

/// Sweeps sections along every curve of `spine` (input 0). `profiles` (input 1) is used when
/// `shape` is [`SectionShape::Input`].
///
/// Output point attributes: `curveu`, `sweep_row`, `sweep_col`, `curve_id`, plus every spine
/// point attribute interpolated along the spine; spine primitive attributes are copied onto
/// every face of that curve's surface. Vertex `uv0` is laid out by arc length (U around the
/// section, V along the spine); caps use planar section UVs. Groups: `sweep_side`,
/// `sweep_cap` (prims). Closed capped results are oriented outward.
pub fn sweep(
    spine: &GeoDetail,
    profiles: Option<&GeoDetail>,
    p: &SweepParams,
) -> Result<GeoDetail, String> {
    let sec = build_sections(p, profiles)?;
    let mut out = GeoDetail::new();
    out.interner = spine.interner.clone();
    let pnames = mirror_attrs(&mut out, spine, AttrDomain::Point);
    let prim_names = mirror_attrs(&mut out, spine, AttrDomain::Primitive);
    for (name, ty) in [
        ("curveu", AttrType::F32),
        ("sweep_row", AttrType::I32),
        ("sweep_col", AttrType::I32),
        ("curve_id", AttrType::I32),
    ] {
        out.ensure_attr(AttrDomain::Point, name, ty, AttrInterpRule::Lerp);
    }
    for n in ["sweep_row", "sweep_col", "curve_id"] {
        out.set_attr_interp_rule(AttrDomain::Point, n, AttrInterpRule::CopyParent);
    }
    let smooth = matches!(p.shape, SectionShape::Circle { .. });
    for curve in extract_curves(spine, false) {
        let pos = curve.positions(spine);
        let total = curve_length(&pos, curve.closed).max(1e-12);
        let stations: Vec<Station> = match &p.resample {
            Some(mode) => resample_polyline(&pos, curve.closed, mode),
            None => {
                let mut s = 0.0;
                (0..pos.len())
                    .map(|i| {
                        if i > 0 {
                            s += pos[i].distance(pos[i - 1]);
                        }
                        Station {
                            pos: pos[i],
                            seg: i,
                            t: 0.0,
                            s,
                        }
                    })
                    .collect()
            }
        };
        let mut frames = frames_for(spine, &curve, &stations, &p.up);
        let mut rows = Vec::with_capacity(frames.len());
        let mut row_scale = Vec::with_capacity(frames.len());
        for (f, st) in frames.iter_mut().zip(&stations) {
            let u = st.s / total;
            let twist = p.roll_deg
                + p.twist_deg_per_unit * st.s
                + p.twist_ramp.as_ref().map_or(0.0, |r| r.eval(u, 0.0));
            roll_frame(f, twist.to_radians());
            let scale = p.scale * p.scale_ramp.as_ref().map_or(1.0, |r| r.eval(u, 1.0));
            row_scale.push(scale);
            let prof = profile_at(&sec, u);
            rows.push(
                prof.iter()
                    .map(|q| f.origin + f.normal * (q[0] * scale) + f.binormal * (q[1] * scale))
                    .collect::<Vec<Vec3>>(),
            );
        }
        if rows.len() < 2 {
            continue;
        }
        // UVs: U by section perimeter (row 0 profile), V by spine arc length.
        let prof0 = profile_at(&sec, 0.0);
        let nc = prof0.len();
        let col_spans = if sec.closed { nc } else { nc - 1 };
        let mut col_u = vec![0.0f32];
        for c in 0..col_spans {
            let a = prof0[c];
            let b = prof0[(c + 1) % nc];
            let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt() * p.scale;
            col_u.push(col_u[c] + d);
        }
        let perim = col_u.last().copied().unwrap_or(1.0).max(1e-12);
        let mut row_v: Vec<f32> = stations.iter().map(|s| s.s).collect();
        if curve.closed {
            row_v.push(total);
        }
        if p.uv_by_length {
            col_u.iter_mut().for_each(|u| *u *= p.uv_scale[0]);
            row_v.iter_mut().for_each(|v| *v *= p.uv_scale[1]);
        } else {
            col_u.iter_mut().for_each(|u| *u *= p.uv_scale[0] / perim);
            row_v.iter_mut().for_each(|v| *v *= p.uv_scale[1] / total);
        }
        // Planar cap UVs from the first profile's bounding square.
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for q in &prof0 {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-12);
        let cap_uv = prof0
            .iter()
            .map(|q| [(q[0] - lo[0]) / ext, (q[1] - lo[1]) / ext])
            .collect();
        let grid = Grid {
            rows,
            col_closed: sec.closed,
            row_closed: curve.closed,
            col_u,
            row_v,
            caps: p.end_caps,
            cap_uv: Some(cap_uv),
        };
        let first_prim = out.prim_count;
        let g = emit_grid(&mut out, &grid, smooth);
        for (r, row) in g.pts.iter().enumerate() {
            for (c, &pt) in row.iter().enumerate() {
                let i = pt as usize;
                station_attrs(&mut out, spine, &pnames, &curve, &stations[r], i);
                set_f32(
                    &mut out,
                    AttrDomain::Point,
                    "curveu",
                    i,
                    stations[r].s / total,
                );
                set_i32(&mut out, AttrDomain::Point, "sweep_row", i, r as i32);
                set_i32(&mut out, AttrDomain::Point, "sweep_col", i, c as i32);
                set_i32(
                    &mut out,
                    AttrDomain::Point,
                    "curve_id",
                    i,
                    curve.prim as i32,
                );
            }
        }
        let all: Vec<usize> = (first_prim..out.prim_count).collect();
        for &prim in &all {
            for name in &prim_names {
                if let (Some(s), Some(d)) =
                    (spine.prim_attrs.get(name), out.prim_attrs.get_mut(name))
                {
                    d.copy_from(prim, s, curve.prim as usize);
                }
            }
            curve_groups(&mut out, spine, &curve, prim);
            if let Some(AttrColumn::U32(c)) = out.prim_attrs.get_mut("smooth") {
                c.set(prim, u32::from(smooth && !g.cap_prims.contains(&prim)));
            }
        }
        if !g.cap_prims.is_empty() || curve.closed && sec.closed {
            orient_outward(&mut out, &all);
        }
        for &prim in &g.side_prims {
            out.set_group_member(
                crate::geo_detail::GroupDomain::Prim,
                "sweep_side",
                prim,
                true,
            );
        }
        for &prim in &g.cap_prims {
            out.set_group_member(
                crate::geo_detail::GroupDomain::Prim,
                "sweep_cap",
                prim,
                true,
            );
        }
        let _ = row_scale;
    }
    let all: Vec<usize> = (0..out.prim_count).collect();
    crate::sop_modeling::recompute_normals(&mut out, &all);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Loft
// ---------------------------------------------------------------------------------------------

/// Parameters of the `Loft` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoftParams {
    /// Points per curve after matching (default: the largest input count).
    pub points: Option<u32>,
    /// Extra interpolated rows between consecutive curves (Catmull-Rom across curves).
    pub rows_between: u32,
    /// Rotate closed curves (and reverse any curve) to best match its predecessor.
    pub align: bool,
    /// Cap the first and last curve when they are closed.
    pub end_caps: bool,
    /// V by mean distance between rows (true) or by row index (false); U is always arc length
    /// normalised to `[0, 1]`.
    pub uv_by_length: bool,
}

impl Default for LoftParams {
    fn default() -> Self {
        Self {
            points: None,
            rows_between: 0,
            align: true,
            end_caps: false,
            uv_by_length: true,
        }
    }
}

/// Best cyclic shift / direction of `b` to match `a` (sum of squared distances).
pub(crate) fn align_to(a: &[Vec3], b: &[Vec3], closed: bool) -> Vec<Vec3> {
    let n = b.len();
    let cost = |c: &[Vec3]| -> f32 { a.iter().zip(c).map(|(x, y)| x.distance_squared(*y)).sum() };
    let mut best = b.to_vec();
    let mut best_cost = cost(b);
    let mut rev = b.to_vec();
    rev.reverse();
    let candidates: Vec<Vec<Vec3>> = if closed {
        let mut v = Vec::with_capacity(2 * n);
        for base in [b.to_vec(), rev] {
            for k in 0..n {
                let mut c = base.clone();
                c.rotate_left(k);
                v.push(c);
            }
        }
        v
    } else {
        vec![rev]
    };
    for c in candidates {
        let cc = cost(&c);
        if cc + 1e-9 < best_cost {
            best_cost = cc;
            best = c;
        }
    }
    best
}

fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Skins a surface through the curves of `src` in primitive order. Curves may have different
/// point counts: each is resampled by arc length to a common count. Output point attributes:
/// `loft_row` (I32), `loft_v` (F32, 0..1); groups `loft_side` and `loft_cap`.
pub fn loft(src: &GeoDetail, p: &LoftParams) -> Result<GeoDetail, String> {
    let curves = extract_curves(src, true);
    if curves.len() < 2 {
        return Err("loft: needs at least two curves".into());
    }
    let closed = curves[0].closed;
    if curves.iter().any(|c| c.closed != closed) {
        return Err("loft: curves mix open and closed".into());
    }
    let count = p
        .points
        .map(|c| c as usize)
        .unwrap_or_else(|| curves.iter().map(|c| c.points.len()).max().unwrap_or(2))
        .max(if closed { 3 } else { 2 });
    let mut keys: Vec<Vec<Vec3>> = Vec::with_capacity(curves.len());
    for c in &curves {
        let pos = c.positions(src);
        let mut r = resample_count(&pos, closed, count);
        if p.align
            && let Some(prev) = keys.last()
        {
            r = align_to(prev, &r, closed);
        }
        keys.push(r);
    }
    // Rows: keys plus Catmull-Rom rows between them.
    let k = keys.len();
    let mut rows: Vec<Vec<Vec3>> = Vec::new();
    let mut row_key: Vec<f32> = Vec::new();
    for i in 0..k {
        rows.push(keys[i].clone());
        row_key.push(i as f32);
        if i + 1 == k {
            break;
        }
        for j in 1..=p.rows_between {
            let t = j as f32 / (p.rows_between + 1) as f32;
            let i0 = i.saturating_sub(1);
            let i3 = (i + 2).min(k - 1);
            rows.push(
                (0..count)
                    .map(|c| catmull_rom(keys[i0][c], keys[i][c], keys[i + 1][c], keys[i3][c], t))
                    .collect(),
            );
            row_key.push(i as f32 + t);
        }
    }
    // U: normalised arc length of the first key; V: cumulative mean row distance.
    let first = &keys[0];
    let col_spans = if closed { count } else { count - 1 };
    let mut col_u = vec![0.0f32];
    for c in 0..col_spans {
        col_u.push(col_u[c] + first[c].distance(first[(c + 1) % count]));
    }
    let perim = col_u.last().copied().unwrap_or(1.0).max(1e-12);
    col_u.iter_mut().for_each(|u| *u /= perim);
    let mut row_v = vec![0.0f32];
    for r in 1..rows.len() {
        let d = if p.uv_by_length {
            rows[r]
                .iter()
                .zip(&rows[r - 1])
                .map(|(a, b)| a.distance(*b))
                .sum::<f32>()
                / count as f32
        } else {
            1.0
        };
        row_v.push(row_v[r - 1] + d);
    }
    let vmax = row_v.last().copied().unwrap_or(1.0).max(1e-12);
    row_v.iter_mut().for_each(|v| *v /= vmax);

    let mut out = GeoDetail::new();
    out.interner = src.interner.clone();
    out.ensure_attr(
        AttrDomain::Point,
        "loft_row",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "loft_v",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "curveu",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    let grid = Grid {
        rows,
        col_closed: closed,
        row_closed: false,
        col_u: col_u.clone(),
        row_v: row_v.clone(),
        caps: p.end_caps,
        cap_uv: None,
    };
    let g = emit_grid(&mut out, &grid, true);
    for (r, row) in g.pts.iter().enumerate() {
        for (c, &pt) in row.iter().enumerate() {
            set_i32(
                &mut out,
                AttrDomain::Point,
                "loft_row",
                pt as usize,
                r as i32,
            );
            set_f32(&mut out, AttrDomain::Point, "loft_v", pt as usize, row_v[r]);
            set_f32(&mut out, AttrDomain::Point, "curveu", pt as usize, col_u[c]);
        }
    }
    let all: Vec<usize> = (0..out.prim_count).collect();
    if let Some(AttrColumn::U32(c)) = out.prim_attrs.get_mut("smooth") {
        for &prim in &all {
            c.set(prim, u32::from(!g.cap_prims.contains(&prim)));
        }
    }
    if !g.cap_prims.is_empty() {
        orient_outward(&mut out, &all);
    }
    for &prim in &g.side_prims {
        out.set_group_member(
            crate::geo_detail::GroupDomain::Prim,
            "loft_side",
            prim,
            true,
        );
    }
    for &prim in &g.cap_prims {
        out.set_group_member(crate::geo_detail::GroupDomain::Prim, "loft_cap", prim, true);
    }
    let _ = row_key;
    crate::sop_modeling::recompute_normals(&mut out, &all);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop_modeling::manifold_report;

    fn polyline_geo(curves: &[(Vec<Vec3>, bool)]) -> GeoDetail {
        let mut g = GeoDetail::new();
        for (pts, closed) in curves {
            let ids: Vec<u32> = pts.iter().map(|&p| g.add_point(p)).collect();
            if *closed {
                g.add_polygon(&ids, &[], None, 0, false);
            } else {
                g.add_polyline(&ids);
            }
        }
        g
    }

    fn helix(n: usize, turns: f32) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let a = std::f32::consts::TAU * turns * i as f32 / (n - 1) as f32;
                Vec3::new(a.cos(), 0.15 * a, a.sin())
            })
            .collect()
    }

    fn circle(n: usize, r: f32, y: f32, phase: f32) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let a = phase + std::f32::consts::TAU * i as f32 / n as f32;
                Vec3::new(r * a.cos(), y, r * a.sin())
            })
            .collect()
    }

    fn volume(geo: &GeoDetail) -> f32 {
        signed_volume(geo, &(0..geo.prim_count).collect::<Vec<_>>())
    }

    #[test]
    fn rmf_on_helix_is_continuous_and_orthonormal() {
        let pts = helix(400, 3.0);
        let f = rotation_minimising_frames(&pts, false, Some(Vec3::Y));
        let tan = station_tangents(&pts, false);
        for i in 0..f.len() {
            assert!((f[i].normal.length() - 1.0).abs() < 1e-4);
            assert!(f[i].normal.dot(f[i].tangent).abs() < 1e-4);
            assert!(f[i].binormal.dot(f[i].tangent).abs() < 1e-4);
            if i > 0 {
                // A rotation-minimising frame turns no more than the tangent does.
                let turn = tan[i - 1].dot(tan[i]).clamp(-1.0, 1.0).acos();
                let nturn = f[i - 1].normal.dot(f[i].normal).clamp(-1.0, 1.0).acos();
                assert!(nturn <= turn * 1.01 + 1e-3, "flip at {i}: {nturn} > {turn}");
            }
        }
    }

    #[test]
    fn planar_three_quarter_turn_has_no_twist_and_closed_curves_close() {
        let arc: Vec<Vec3> = (0..=90)
            .map(|i| {
                let a = 1.5 * std::f32::consts::PI * i as f32 / 90.0;
                Vec3::new(a.cos(), 0.0, a.sin())
            })
            .collect();
        for f in rotation_minimising_frames(&arc, false, Some(Vec3::Y)) {
            assert!(f.normal.dot(Vec3::Y) > 0.99999, "twist: {:?}", f.normal);
        }
        // A closed, non-planar loop: the frame must come back to itself.
        let n = 120;
        let loop_pts: Vec<Vec3> = (0..n)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / n as f32;
                Vec3::new(a.cos(), 0.4 * (3.0 * a).sin(), a.sin())
            })
            .collect();
        let f = rotation_minimising_frames(&loop_pts, true, None);
        let step = f[0].normal.dot(f[1].normal).acos();
        let seam = f[n - 1].normal.dot(f[0].normal).clamp(-1.0, 1.0).acos();
        assert!(seam < step * 3.0 + 0.02, "seam {seam} vs step {step}");
    }

    #[test]
    fn resample_uniform_and_adaptive() {
        let l = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
        ];
        let st = resample_polyline(&l, false, &ResampleMode::MaxSegment { length: 0.07 });
        let lens: Vec<f32> = st.windows(2).map(|w| w[0].pos.distance(w[1].pos)).collect();
        // Chord lengths across the corner are shorter; arc spacing is exact.
        for w in st.windows(2) {
            assert!(((w[1].s - w[0].s) - 2.0 / 29.0).abs() < 1e-4);
        }
        assert!(lens.iter().all(|&d| d <= 0.07 + 1e-5));
        assert_eq!(st.len(), 30);
        assert_eq!(st.last().unwrap().pos, l[2]);
        // Adaptive: a smooth arc with a sharp kink gets denser stations near the kink.
        let mut curve: Vec<Vec3> = (0..=40)
            .map(|i| Vec3::new(i as f32 * 0.05, 0.0, 0.0))
            .collect();
        curve.extend((1..=40).map(|i| Vec3::new(2.0, 0.0, i as f32 * 0.05)));
        let ad = resample_polyline(
            &curve,
            false,
            &ResampleMode::Adaptive {
                max_length: 0.5,
                min_length: 0.01,
                max_angle_deg: 10.0,
            },
        );
        let near = ad.iter().filter(|s| (s.s - 2.0).abs() < 0.1).count();
        let far = ad.iter().filter(|s| s.s < 1.0).count();
        assert!(near > far, "near {near} far {far}");
        assert!(ad.windows(2).all(|w| w[1].s > w[0].s));
        // Resample operator keeps attributes and closedness.
        let g = polyline_geo(&[(circle(5, 1.0, 0.0, 0.0), true)]);
        let r = resample(
            &g,
            &ResampleParams {
                mode: ResampleMode::Count { segments: 20 },
            },
        );
        assert_eq!(r.point_count, 20);
        assert!(matches!(r.primitives[0], GeoPrimKind::Polygon { .. }));
    }

    #[test]
    fn capped_sweep_is_watertight_with_analytic_volume() {
        let spine: Vec<Vec3> = (0..5)
            .map(|i| Vec3::new(0.0, 0.0, i as f32 * 0.5))
            .collect();
        let mut g = polyline_geo(&[(spine, false)]);
        g.ensure_attr(
            AttrDomain::Point,
            "heat",
            AttrType::F32,
            AttrInterpRule::Lerp,
        );
        for i in 0..5 {
            set_f32(&mut g, AttrDomain::Point, "heat", i, i as f32);
        }
        let p = SweepParams {
            shape: SectionShape::Circle {
                radius: 0.5,
                columns: 16,
            },
            resample: Some(ResampleMode::MaxSegment { length: 0.1 }),
            ..Default::default()
        };
        let out = sweep(&g, None, &p).unwrap();
        let r = manifold_report(&out);
        assert!(r.is_watertight(), "{r:?}");
        let n = 16.0f32;
        let area = 0.5 * n * 0.25 * (std::f32::consts::TAU / n).sin();
        assert!((volume(&out) - area * 2.0).abs() < 1e-4, "{}", volume(&out));
        assert_eq!(out.prim_groups["sweep_cap"].count_ones(), 2);
        // Spine attribute follows stations: heat = 2 * z.
        if let Some(AttrColumn::F32(h)) = out.point_attrs.get("heat") {
            for i in 0..out.point_count {
                assert!((h.get_or_default(i) - 2.0 * out.point_position(i).z).abs() < 1e-4);
            }
        } else {
            panic!("heat missing");
        }
        // Helix sweep with twist and scale ramps, square section: still watertight.
        let hg = polyline_geo(&[(helix(120, 1.5), false)]);
        let p2 = SweepParams {
            shape: SectionShape::Square { width: 0.2 },
            twist_deg_per_unit: 30.0,
            scale_ramp: Some(Ramp::new(&[[0.0, 1.0], [1.0, 0.3]])),
            ..Default::default()
        };
        let h = sweep(&hg, None, &p2).unwrap();
        assert!(manifold_report(&h).is_watertight());
        assert!(volume(&h) > 0.0);
        // Bit-identical repeat.
        assert_eq!(h, sweep(&hg, None, &p2).unwrap());
    }

    #[test]
    fn multi_profile_sweep_and_closed_spine_torus() {
        let spine = polyline_geo(&[(
            (0..10)
                .map(|i| Vec3::new(0.0, 0.0, i as f32 * 0.2))
                .collect(),
            false,
        )]);
        // Square (4 points, clockwise) blended into an 8-point circle.
        let sq = vec![
            Vec3::new(-0.3, -0.3, 0.0),
            Vec3::new(-0.3, 0.3, 0.0),
            Vec3::new(0.3, 0.3, 0.0),
            Vec3::new(0.3, -0.3, 0.0),
        ];
        let profiles = polyline_geo(&[
            (sq, true),
            (
                circle(8, 0.2, 0.0, 0.0)
                    .into_iter()
                    .map(|v| Vec3::new(v.x, v.z, 0.0))
                    .collect(),
                true,
            ),
        ]);
        let p = SweepParams {
            shape: SectionShape::Input,
            ..Default::default()
        };
        let out = sweep(&spine, Some(&profiles), &p).unwrap();
        assert!(manifold_report(&out).is_watertight());
        assert!(volume(&out) > 0.0);
        // Closed spine: a torus without caps.
        let mut ring_pts = circle(24, 1.0, 0.0, 0.0);
        ring_pts.push(ring_pts[0]);
        let ring = polyline_geo(&[(ring_pts, false)]);
        let torus = sweep(&ring, None, &SweepParams::default()).unwrap();
        let r = manifold_report(&torus);
        assert!(r.is_watertight(), "{r:?}");
        assert_eq!(torus.prim_count, 24 * 8);
    }

    #[test]
    fn loft_different_counts_has_continuous_uvs() {
        let g = polyline_geo(&[
            (circle(6, 1.0, 0.0, 0.0), true),
            (circle(8, 0.7, 1.0, 1.0), true),
            (circle(12, 1.2, 2.0, 2.5), true),
        ]);
        let out = loft(
            &g,
            &LoftParams {
                rows_between: 2,
                end_caps: true,
                ..Default::default()
            },
        )
        .unwrap();
        let r = manifold_report(&out);
        assert!(r.is_watertight(), "{r:?}");
        assert!(volume(&out) > 0.0);
        // Every point carries one UV, except seam points which carry exactly u and u + 1.
        let mut uvs: std::collections::BTreeMap<u32, Vec<[f32; 2]>> = Default::default();
        let uv = match out.vertex_attrs.get("uv0") {
            Some(AttrColumn::Vec2(c)) => c.clone(),
            _ => panic!(),
        };
        for (prim, kind) in out.primitives.iter().enumerate() {
            if out.prim_groups["loft_cap"].contains(prim) {
                continue;
            }
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *kind
            {
                for k in 0..vert_count as usize {
                    let v = vert_start as usize + k;
                    let e = uvs.entry(out.vertex_point_ref(v)).or_default();
                    let val = uv.get_or_default(v);
                    if !e.contains(&val) {
                        e.push(val);
                    }
                }
            }
        }
        for vals in uvs.values() {
            match vals.len() {
                1 => {}
                2 => {
                    assert_eq!(vals[0][1], vals[1][1]);
                    assert!(((vals[0][0] - vals[1][0]).abs() - 1.0).abs() < 1e-6);
                }
                _ => panic!("discontinuous uv {vals:?}"),
            }
        }
        // V is monotone across rows.
        if let Some(AttrColumn::F32(v)) = out.point_attrs.get("loft_v") {
            let vals: Vec<f32> = (0..out.point_count).map(|i| v.get_or_default(i)).collect();
            assert!(vals.windows(2).all(|w| w[1] >= w[0]));
            assert_eq!(*vals.last().unwrap(), 1.0);
        }
        assert_eq!(
            out,
            loft(
                &g,
                &LoftParams {
                    rows_between: 2,
                    end_caps: true,
                    ..Default::default()
                }
            )
            .unwrap()
        );
    }

    #[test]
    fn sop_dag_sweep_and_loopcut_cook_warm_equals_cold() {
        use crate::sop_dag::{SopCache, SopDag, SopOp};
        use crate::wrangle_vm::WrangleEvalContext;
        use std::sync::Arc;
        let mut dag = SopDag::new();
        let input = dag.add_node("spine", SopOp::InputPort { port_index: 0 });
        let sw = dag.add_node(
            "sweep",
            SopOp::Sweep(SweepParams {
                resample: Some(ResampleMode::Count { segments: 12 }),
                ..Default::default()
            }),
        );
        let cut = dag.add_node(
            "cut",
            SopOp::LoopCut(crate::sop_cut::LoopCutParams {
                edge: [0, 8],
                ..Default::default()
            }),
        );
        dag.connect(input, 0, sw, 0).unwrap();
        dag.connect(sw, 0, cut, 0).unwrap();
        let inputs = vec![Arc::new(polyline_geo(&[(helix(40, 1.0), false)]))];
        let ctx = WrangleEvalContext::default();
        let mut cache = SopCache::new();
        let (a, rep) = dag
            .cook_node_with_report(cut, &mut cache, &inputs, &ctx)
            .unwrap();
        let (b, _) = dag
            .cook_node_with_report(cut, &mut SopCache::new(), &inputs, &ctx)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&*a).unwrap(),
            serde_json::to_vec(&*b).unwrap()
        );
        assert_eq!(rep.topo_deltas.len(), 1);
        assert!(manifold_report(&a).is_watertight());
        let (_, warm) = dag
            .cook_node_with_report(cut, &mut cache, &inputs, &ctx)
            .unwrap();
        assert_eq!(warm.cooked_nodes, 0);
    }
}
