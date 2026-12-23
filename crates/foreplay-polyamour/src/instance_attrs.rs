// SPDX-License-Identifier: MPL-2.0
//! The one place that turns a point into an instance matrix, and moves a geometry by a matrix
//! (`foreplay-polyamour::instance_attrs`). Copying, fitting and exporters share it.
//!
//! # Point to matrix
//!
//! `M = translate(P + trans) * R * scale(scale * pscale) * translate(-pivot)`
//!
//! * `R` is `orient`; without it the prototype's Y axis turns to `N`, and `up` (when present)
//!   fixes the roll by pulling the prototype's Z axis toward it.
//! * `rot` (quaternion) multiplies on the inside of `R`.
//! * `transform` (4 x 4) replaces `R` and the scales; its translation adds to `P + trans`.
//!
//! # Which attributes turn
//!
//! Directions follow the rotation and stay unit length, velocities follow the full linear part,
//! normals follow the inverse transpose, quaternions are pre-multiplied. The class comes from
//! the type, the interpolation rule and a list of well-known names ([`DIRECTION_NAMES`],
//! [`VELOCITY_NAMES`]).
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind, PackedGeoPayload,
    PagedColumn,
};
use crate::sop_kit::{positions, prim_range};
use bevy_math::{DMat3, DMat4, DQuat, DVec3, Mat3, Quat, Vec3};
use rayon::prelude::*;

/// Vec3 attributes that are unit directions.
pub const DIRECTION_NAMES: &[&str] = &[
    "up",
    "tangent",
    "bitangent",
    "binormal",
    "tangentu",
    "tangentv",
    "dir",
    "direction",
];

/// Vec3 attributes that are displacements per time: rotated and scaled.
pub const VELOCITY_NAMES: &[&str] = &["v", "velocity", "accel", "force", "flow"];

/// How a value follows a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Turn {
    Normal,
    Direction,
    Velocity,
    /// Unit direction plus handedness in `w`.
    Tangent,
    Rotation,
}

pub(crate) fn turn_of(
    name: &str,
    kind: AttrType,
    rule: AttrInterpRule,
    extra: &[String],
) -> Option<Turn> {
    match kind {
        AttrType::Vec3 if name == "N" || rule == AttrInterpRule::RecomputeNormal => {
            Some(Turn::Normal)
        }
        AttrType::Vec3 if DIRECTION_NAMES.contains(&name) => Some(Turn::Direction),
        AttrType::Vec3 if VELOCITY_NAMES.contains(&name) || extra.iter().any(|e| e == name) => {
            Some(Turn::Velocity)
        }
        AttrType::Vec4 if name == "tangent" || rule == AttrInterpRule::RecomputeNormal => {
            Some(Turn::Tangent)
        }
        AttrType::Quat => Some(Turn::Rotation),
        _ => None,
    }
}

/// A matrix prepared for every kind of value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mover {
    pub(crate) m: DMat4,
    linear: Mat3,
    normal: Mat3,
    rotation: Quat,
    pub(crate) mirrored: bool,
}

/// Rotation closest to the frame of `l`, dropping scale, mirroring and shear.
pub(crate) fn rotation_of(l: DMat3) -> DQuat {
    let x = l.x_axis.normalize_or(DVec3::X);
    let y = (l.y_axis - x * x.dot(l.y_axis)).normalize_or(x.any_orthonormal_vector());
    DQuat::from_mat3(&DMat3::from_cols(x, y, x.cross(y))).normalize()
}

impl Mover {
    pub(crate) fn new(m: DMat4) -> Self {
        let l = DMat3::from_mat4(m);
        // Cofactors give the inverse transpose without dividing by a zero determinant.
        let co = DMat3::from_cols(
            l.y_axis.cross(l.z_axis),
            l.z_axis.cross(l.x_axis),
            l.x_axis.cross(l.y_axis),
        );
        let mirrored = l.determinant() < 0.0;
        let size = co
            .to_cols_array()
            .iter()
            .fold(0.0f64, |a, b| a.max(b.abs()));
        let k = if size > 0.0 { 1.0 / size } else { 1.0 };
        Self {
            m,
            linear: l.as_mat3(),
            normal: (co * if mirrored { -k } else { k }).as_mat3(),
            rotation: rotation_of(if mirrored { l * -1.0 } else { l }).as_quat(),
            mirrored,
        }
    }

    pub(crate) fn point(&self, p: Vec3) -> Vec3 {
        self.m.transform_point3(p.as_dvec3()).as_vec3()
    }

    pub(crate) fn vec3(&self, turn: Turn, v: [f32; 3]) -> [f32; 3] {
        let v = Vec3::from_array(v);
        let out = match turn {
            Turn::Normal => (self.normal * v).normalize_or(v),
            Turn::Direction => (self.linear * v).normalize_or(v),
            _ => self.linear * v,
        };
        out.to_array()
    }

    pub(crate) fn vec4(&self, turn: Turn, v: [f32; 4]) -> [f32; 4] {
        if turn == Turn::Rotation {
            return (self.rotation * Quat::from_array(v)).normalize().to_array();
        }
        let d = self.vec3(Turn::Direction, [v[0], v[1], v[2]]);
        [d[0], d[1], d[2], if self.mirrored { -v[3] } else { v[3] }]
    }
}

/// Applies per-range movers to every directional attribute of `geo`. `ranges` lists, per class,
/// the first element of each copy; copy `i` owns `i * size..(i + 1) * size` style runs given by
/// consecutive starts.
pub(crate) fn turn_attrs(
    geo: &mut GeoDetail,
    movers: &[Mover],
    starts: [&[u32]; 3],
    extra: &[String],
) {
    for (domain, starts) in [AttrDomain::Point, AttrDomain::Vertex, AttrDomain::Primitive]
        .into_iter()
        .zip(starts)
    {
        let rules = geo.attr_interp_rules.clone();
        for (name, col) in geo.domain_attrs_mut(domain) {
            if domain == AttrDomain::Point && name == "P" {
                continue;
            }
            let rule = rules
                .get(&(domain, name.clone()))
                .copied()
                .unwrap_or(AttrInterpRule::Lerp);
            let Some(turn) = turn_of(name, col.kind(), rule, extra) else {
                continue;
            };
            match col {
                AttrColumn::Vec3(c) => {
                    *c = per_copy(c, movers, starts, |m, v| m.vec3(turn, v));
                }
                AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
                    *c = per_copy(c, movers, starts, |m, v| m.vec4(turn, v));
                }
                _ => {}
            }
        }
    }
}

/// Maps every element of `c` with the mover of the copy it belongs to.
pub(crate) fn per_copy<T: Copy + PartialEq + Send + Sync>(
    c: &PagedColumn<T>,
    movers: &[Mover],
    starts: &[u32],
    f: impl Fn(&Mover, T) -> T + Sync,
) -> PagedColumn<T> {
    let mut v = c.to_vec();
    split_runs(&mut v, starts)
        .into_par_iter()
        .zip(movers)
        .with_min_len(64)
        .for_each(|(run, m)| run.iter_mut().for_each(|x| *x = f(m, *x)));
    PagedColumn::from_vec(v, c.default_value)
}

/// Cuts `v` at `starts` (one start per run).
pub(crate) fn split_runs<'a, T>(v: &'a mut [T], starts: &[u32]) -> Vec<&'a mut [T]> {
    let len = v.len();
    let mut rest = v;
    let mut out = Vec::with_capacity(starts.len());
    for (i, &s) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(len, |e| *e as usize);
        let (run, tail) = std::mem::take(&mut rest).split_at_mut(end - s as usize);
        out.push(run);
        rest = tail;
    }
    out
}

/// Reverses the corner order of the listed polygons, keeping the first corner first.
pub(crate) fn reverse_faces(geo: &mut GeoDetail, flip: impl Fn(usize) -> bool) {
    let mut order: Vec<u32> = (0..geo.vertex_count as u32).collect();
    let mut any = false;
    for (p, kind) in geo.primitives.iter().enumerate() {
        if matches!(kind, GeoPrimKind::Polygon { .. }) && flip(p) {
            let r = prim_range(kind);
            if r.len() > 1 {
                order[r.start + 1..r.end].reverse();
                any = true;
            }
        }
    }
    if any {
        for col in geo.vertex_attrs.values_mut() {
            *col = crate::sop_kit::gather(col, &order);
        }
    }
}

/// Matrix of a packed item.
pub(crate) fn payload_matrix(p: &PackedGeoPayload) -> DMat4 {
    DMat4::from_scale_rotation_translation(
        Vec3::from_array(p.scale).as_dvec3(),
        Quat::from_array(p.orient).as_dquat().normalize(),
        Vec3::from_array(p.position).as_dvec3(),
    )
}

/// Splits a matrix into scale, rotation and translation. The flag is false when it holds shear,
/// which the three parts cannot express.
pub(crate) fn split_matrix(m: DMat4) -> (DVec3, DQuat, DVec3, bool) {
    let l = DMat3::from_mat4(m);
    let mut s = DVec3::new(l.x_axis.length(), l.y_axis.length(), l.z_axis.length());
    let unit = |a: DVec3, s: f64| if s > 0.0 { a / s } else { DVec3::ZERO };
    let (x, y, z) = (
        unit(l.x_axis, s.x),
        unit(l.y_axis, s.y),
        unit(l.z_axis, s.z),
    );
    let clean = x.dot(y).abs().max(y.dot(z).abs()).max(z.dot(x).abs()) < 1e-5;
    let sign = if l.determinant() < 0.0 { -1.0 } else { 1.0 };
    s *= sign;
    let q = rotation_of(DMat3::from_cols(x * sign, y * sign, z * sign));
    (s, q, m.w_axis.truncate(), clean)
}

/// Moves a whole geometry. Mirroring matrices also reverse the faces, so they keep facing out.
/// Returns the number of packed items that would have needed shear and were moved without it.
pub(crate) fn transform_geo(geo: &mut GeoDetail, m: DMat4, extra: &[String]) -> usize {
    let mover = Mover::new(m);
    let mut p = positions(geo);
    p.par_iter_mut()
        .with_min_len(4096)
        .for_each(|p| *p = mover.point(*p));
    crate::sop_kit::set_positions(geo, &p);
    turn_attrs(geo, &[mover], [&[0]; 3], extra);
    if mover.mirrored {
        reverse_faces(geo, |_| true);
    }
    geo.packed_payloads
        .par_iter_mut()
        .with_min_len(1024)
        .map(|pay| {
            let (s, q, t, clean) = split_matrix(m * payload_matrix(pay));
            pay.position = t.as_vec3().to_array();
            pay.orient = q.as_quat().to_array();
            pay.scale = s.as_vec3().to_array();
            usize::from(!clean)
        })
        .sum()
}

// ---------------------------------------------------------------------------------------------
// Point to matrix
// ---------------------------------------------------------------------------------------------

/// Reads the placement attributes of a point cloud (see the module docs).
#[derive(Debug)]
pub struct InstanceReader<'a> {
    position: Option<&'a AttrColumn>,
    /// Columns of [`PLACEMENT_NAMES`] after `P`.
    orient: Option<&'a AttrColumn>,
    normal: Option<&'a AttrColumn>,
    up: Option<&'a AttrColumn>,
    rot: Option<&'a AttrColumn>,
    pscale: Option<&'a AttrColumn>,
    scale: Option<&'a AttrColumn>,
    trans: Option<&'a AttrColumn>,
    pivot: Option<&'a AttrColumn>,
    transform: Option<&'a AttrColumn>,
    /// Turn the prototype toward `N` when a point has no `orient`.
    pub align_to_normal: bool,
}

impl<'a> InstanceReader<'a> {
    #[must_use]
    pub fn new(geo: &'a GeoDetail, align_to_normal: bool) -> Self {
        let col = |name: &str| geo.point_attrs.get(name);
        Self {
            position: col("P"),
            orient: col("orient"),
            normal: col("N"),
            up: col("up"),
            rot: col("rot"),
            pscale: col("pscale"),
            scale: col("scale"),
            trans: col("trans"),
            pivot: col("pivot"),
            transform: col("transform"),
            align_to_normal,
        }
    }

    fn v3(col: Option<&AttrColumn>, i: usize) -> Option<DVec3> {
        match col? {
            AttrColumn::Vec3(c) => c.get(i).map(|v| Vec3::from_array(v).as_dvec3()),
            _ => None,
        }
    }

    fn quat(col: Option<&AttrColumn>, i: usize) -> Option<DQuat> {
        match col? {
            AttrColumn::Quat(c) | AttrColumn::Vec4(c) => {
                let q = Quat::from_array(c.get(i)?).as_dquat();
                Some(if q.length_squared() > 1e-12 {
                    q.normalize()
                } else {
                    DQuat::IDENTITY
                })
            }
            _ => None,
        }
    }

    /// Rotation from `N` and `up`: Y goes to `N`, Z as close to `up` as possible.
    #[must_use]
    pub fn frame(normal: DVec3, up: Option<DVec3>) -> DQuat {
        let n = normal.normalize_or(DVec3::Y);
        let z = up.map_or(DVec3::ZERO, |u| u - n * n.dot(u));
        // `up` along the normal says nothing about the roll.
        if z.length_squared() <= 1e-12 {
            return DQuat::from_rotation_arc(DVec3::Y, n);
        }
        let z = z.normalize();
        DQuat::from_mat3(&DMat3::from_cols(n.cross(z), n, z)).normalize()
    }

    /// Matrix that places a prototype on point `i`.
    #[must_use]
    pub fn matrix(&self, i: usize) -> DMat4 {
        let at = Self::v3(self.position, i).unwrap_or(DVec3::ZERO)
            + Self::v3(self.trans, i).unwrap_or(DVec3::ZERO);
        let back = DMat4::from_translation(-Self::v3(self.pivot, i).unwrap_or(DVec3::ZERO));
        if let Some(AttrColumn::Mat4(c)) = self.transform
            && let Some(m) = c.get(i)
        {
            let m = DMat4::from_cols_array(&m.map(f64::from));
            return DMat4::from_translation(at) * m * back;
        }
        let rotation = Self::quat(self.orient, i).unwrap_or_else(|| {
            if self.align_to_normal {
                Self::frame(
                    Self::v3(self.normal, i).unwrap_or(DVec3::Y),
                    Self::v3(self.up, i),
                )
            } else {
                DQuat::IDENTITY
            }
        }) * Self::quat(self.rot, i).unwrap_or(DQuat::IDENTITY);
        let uniform = self
            .pscale
            .and_then(|c| crate::sop_kit::number(c, i))
            .unwrap_or(1.0);
        let scale = Self::v3(self.scale, i).unwrap_or(DVec3::ONE) * uniform;
        DMat4::from_scale_rotation_translation(scale, rotation, at) * back
    }
}

/// Names that place a copy; they are used up by the copy instead of being passed on.
pub const PLACEMENT_NAMES: &[&str] = &[
    "P",
    "N",
    "up",
    "orient",
    "rot",
    "pscale",
    "scale",
    "trans",
    "pivot",
    "transform",
];
