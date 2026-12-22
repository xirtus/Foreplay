// SPDX-License-Identifier: MPL-2.0
//! Corner normals with a cusp angle (`foreplay-polyamour::sop_normals`).
//!
//! Two faces that share an edge are smoothed together when they turn by less than the cusp
//! angle, the edge is not marked hard and (optionally) no UV seam runs along it. The corners
//! round a point that are connected through such edges form one fan and share one normal, so a
//! hard edge splits only the corners it touches.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, GeoDetail, GeoPrimKind, GroupDomain, PagedColumn,
};
use crate::sop_kit::{
    OpError, REPORT_ID_LIMIT, Sets, bad_param, edge_uses, group, mask, point_refs, positions,
    prim_range,
};
use bevy_math::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// How much each face of a fan counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalWeight {
    /// Angle of the corner: independent of how a flat area is cut into triangles.
    #[default]
    CornerAngle,
    /// Area of the face: keeps large faces flat next to bevels.
    FaceArea,
    /// Area times corner angle.
    AreaAndAngle,
    Equal,
}

/// Parameters of [`corner_normals`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CornerNormalsParams {
    /// Faces that turn by at least this many degrees keep separate normals.
    pub cusp_deg: f32,
    pub weight: NormalWeight,
    /// Edge group that is always hard.
    pub hard_edge_group: Option<String>,
    /// Also split where `uv0` is not continuous.
    pub split_uv_seams: bool,
    /// Only write corners of this primitive group.
    pub group: Option<String>,
}

impl Default for CornerNormalsParams {
    fn default() -> Self {
        Self {
            cusp_deg: 60.0,
            weight: NormalWeight::CornerAngle,
            hard_edge_group: None,
            split_uv_seams: false,
            group: None,
        }
    }
}

/// What [`corner_normals`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CornerNormalsReport {
    pub corners_written: usize,
    /// Edges between two faces that stayed smooth / became hard.
    pub smooth_edges: usize,
    pub hard_edges: usize,
    /// Edges used by more than two faces; always hard.
    pub nonmanifold_edges: usize,
    /// Faces without an area. They count for nothing and borrow a normal from their neighbours.
    pub degenerate_faces: usize,
    /// The first of them.
    pub degenerate_ids: Vec<u32>,
}

/// Interior angle of the corner at `b`, in `0..2 pi` (reflex corners exceed pi).
fn corner_angle(a: DVec3, b: DVec3, c: DVec3, n: DVec3) -> f64 {
    let (u, v) = (c - b, a - b);
    let angle = u.cross(v).dot(n).atan2(u.dot(v));
    if angle < 0.0 {
        angle + std::f64::consts::TAU
    } else {
        angle
    }
}

/// Writes vertex `N`. Positions, topology and every other attribute stay as they are.
pub fn corner_normals(
    geo: &mut GeoDetail,
    params: &CornerNormalsParams,
) -> Result<CornerNormalsReport, OpError> {
    if !(0.0..=180.0).contains(&params.cusp_deg) {
        return Err(bad_param(
            "cusp_deg",
            format!("{} is outside 0..180", params.cusp_deg),
            "0 is fully faceted, 180 fully smooth, 30 to 60 suits hard surfaces",
        ));
    }
    let write = mask(
        geo,
        GroupDomain::Prim,
        params.group.as_deref(),
        geo.prim_count,
    )?;
    let hard: BTreeSet<[u32; 2]> = match &params.hard_edge_group {
        Some(name) => group(geo, GroupDomain::Edge, name)?
            .iter_set_bits()
            .filter_map(|e| geo.edge_table.get(e).copied())
            .collect(),
        None => BTreeSet::new(),
    };
    let mut report = CornerNormalsReport::default();
    let pos = positions(geo);
    let refs = point_refs(geo);
    let at = |v: usize| {
        pos.get(refs[v] as usize)
            .copied()
            .unwrap_or(Vec3::ZERO)
            .as_dvec3()
    };

    // Face normals (unit) and areas, relative to the first corner for precision.
    let mut face = vec![(DVec3::ZERO, 0.0f64); geo.prim_count];
    for (p, kind) in geo.primitives.iter().enumerate() {
        if !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let r = prim_range(kind);
        let mut sum = DVec3::ZERO;
        let mut reach = 0.0f64;
        if !r.is_empty() {
            let o = at(r.start);
            for v in r.start + 1..r.end.saturating_sub(1) {
                let (a, b) = (at(v) - o, at(v + 1) - o);
                sum += a.cross(b);
                reach = reach.max(a.length_squared()).max(b.length_squared());
            }
        }
        let len = sum.length();
        if len > reach * 1e-12 && len.is_finite() {
            face[p] = (sum / len, len * 0.5);
        } else {
            report.degenerate_faces += 1;
            if report.degenerate_ids.len() < REPORT_ID_LIMIT {
                report.degenerate_ids.push(p as u32);
            }
        }
    }

    // Join corners across smooth edges.
    let uv = match geo.vertex_attrs.get("uv0") {
        Some(AttrColumn::Vec2(c)) if params.split_uv_seams => Some(c.to_vec()),
        _ => None,
    };
    let cos = f64::from(params.cusp_deg).to_radians().cos();
    let uses = edge_uses(geo, &refs);
    let mut fans = Sets::new(geo.vertex_count);
    let mut i = 0;
    while i < uses.len() {
        let mut j = i + 1;
        while j < uses.len() && uses[j].key == uses[i].key {
            j += 1;
        }
        if j - i > 2 {
            report.nonmanifold_edges += 1;
        } else if j - i == 2 {
            let (a, b) = (uses[i], uses[i + 1]);
            // Corners of the two faces at each end of the edge.
            let ends = if refs[a.v as usize] == refs[b.v as usize] {
                [(a.v, b.v), (a.w, b.w)]
            } else {
                [(a.v, b.w), (a.w, b.v)]
            };
            let (na, nb) = (face[a.prim as usize].0, face[b.prim as usize].0);
            let flat = na != DVec3::ZERO && nb != DVec3::ZERO;
            // 180 degrees smooths everything; otherwise the turn must stay below the cusp.
            let bend = params.cusp_deg >= 180.0 || (params.cusp_deg > 0.0 && na.dot(nb) > cos);
            let seam = uv.as_ref().is_some_and(|uv| {
                ends.iter().any(|&(x, y)| {
                    let (x, y) = (uv[x as usize], uv[y as usize]);
                    (x[0] - y[0]).abs() > 1e-5 || (x[1] - y[1]).abs() > 1e-5
                })
            });
            if flat && bend && !seam && !hard.contains(&a.edge()) {
                report.smooth_edges += 1;
                for (x, y) in ends {
                    fans.join(x, y);
                }
            } else {
                report.hard_edges += 1;
            }
        }
        i = j;
    }

    // Weighted sum per fan. Fans whose faces all share one normal keep it exactly.
    let mut sum = vec![DVec3::ZERO; geo.vertex_count];
    let mut only: Vec<Option<DVec3>> = vec![None; geo.vertex_count];
    let mut mixed = vec![false; geo.vertex_count];
    let mut near_point = vec![DVec3::ZERO; geo.point_count];
    for (p, kind) in geo.primitives.iter().enumerate() {
        let (n, area) = face[p];
        if n == DVec3::ZERO {
            continue;
        }
        let r = prim_range(kind);
        for v in r.clone() {
            let prev = if v == r.start { r.end - 1 } else { v - 1 };
            let next = if v + 1 == r.end { r.start } else { v + 1 };
            let angle = || corner_angle(at(prev), at(v), at(next), n);
            let w = match params.weight {
                NormalWeight::CornerAngle => angle(),
                NormalWeight::FaceArea => area,
                NormalWeight::AreaAndAngle => area * angle(),
                NormalWeight::Equal => 1.0,
            };
            let f = fans.find(v as u32) as usize;
            sum[f] += n * w;
            mixed[f] |= only[f].is_some_and(|o| o != n);
            only[f] = Some(n);
            if let Some(s) = near_point.get_mut(refs[v] as usize) {
                *s += n * w;
            }
        }
    }

    let mut out = match geo.vertex_attrs.get("N") {
        Some(AttrColumn::Vec3(c)) => c.to_vec(),
        _ => vec![[0.0, 1.0, 0.0]; geo.vertex_count],
    };
    for (p, kind) in geo.primitives.iter().enumerate() {
        if !write[p] || !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        for v in prim_range(kind) {
            let f = fans.find(v as u32) as usize;
            let n = match only[f] {
                Some(n) if !mixed[f] => n,
                // Opposite faces can cancel out: fall back to the face itself.
                Some(_) => sum[f].normalize_or(face[p].0),
                None => near_point
                    .get(refs[v] as usize)
                    .copied()
                    .unwrap_or(DVec3::Y)
                    .normalize_or(DVec3::Y),
            };
            out[v] = n.as_vec3().to_array();
            report.corners_written += 1;
        }
    }
    geo.vertex_attrs.insert(
        "N".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(out, [0.0; 3])),
    );
    geo.set_attr_interp_rule(AttrDomain::Vertex, "N", AttrInterpRule::RecomputeNormal);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::PolyMesh;
    use crate::primitives::{primitive_cube, primitive_cylinder};

    fn normals(geo: &GeoDetail) -> Vec<Vec3> {
        match &geo.vertex_attrs["N"] {
            AttrColumn::Vec3(c) => c.to_vec().into_iter().map(Vec3::from_array).collect(),
            _ => panic!(),
        }
    }

    #[test]
    fn capped_cylinder_has_radial_sides_and_exact_caps() {
        let mut g = GeoDetail::from_polymesh(&primitive_cylinder(1.0, 2.0, 32));
        let r = corner_normals(
            &mut g,
            &CornerNormalsParams {
                cusp_deg: 40.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((r.smooth_edges, r.hard_edges), (32, 64));
        let n = normals(&g);
        let mut worst = 0.0f32;
        for (p, kind) in g.primitives.iter().enumerate() {
            for v in prim_range(kind) {
                if p < 2 {
                    assert_eq!(n[v], if p == 0 { Vec3::Y } else { Vec3::NEG_Y });
                } else {
                    let q = g.point_position(g.vertex_point_ref(v) as usize);
                    let radial = Vec3::new(q.x, 0.0, q.z).normalize();
                    worst = worst.max(n[v].cross(radial).length().asin().to_degrees());
                }
            }
        }
        assert!(worst < 0.01, "{worst} degrees off radial");
    }

    #[test]
    fn corner_angle_weight_ignores_triangulation() {
        // One face of the cube cut along either diagonal.
        let cut = |diagonal: usize| {
            let cube = primitive_cube(1.0);
            let mut m = PolyMesh::new();
            m.positions = cube.positions.clone();
            for (i, f) in cube.faces.iter().enumerate() {
                let v = &f.verts;
                if i == 0 {
                    let q = |k: usize| v[(k + diagonal) % 4];
                    m.add_face(vec![q(0), q(1), q(2)], vec![[0.0; 2]; 3], true, 0);
                    m.add_face(vec![q(0), q(2), q(3)], vec![[0.0; 2]; 3], true, 0);
                } else {
                    m.add_face(v.clone(), vec![[0.0; 2]; 4], true, 0);
                }
            }
            let mut g = GeoDetail::from_polymesh(&m);
            corner_normals(
                &mut g,
                &CornerNormalsParams {
                    cusp_deg: 180.0,
                    ..Default::default()
                },
            )
            .unwrap();
            g
        };
        for g in [cut(0), cut(1)] {
            for (v, n) in normals(&g).into_iter().enumerate() {
                let q = g.point_position(g.vertex_point_ref(v) as usize).normalize();
                assert!((n - q).length() < 1e-6, "{n} {q}");
            }
        }
    }

    #[test]
    fn hard_edges_uv_seams_and_area_weight() {
        let mut g = GeoDetail::from_polymesh(&primitive_cube(1.0));
        let smooth = CornerNormalsParams {
            cusp_deg: 180.0,
            ..Default::default()
        };
        assert_eq!(corner_normals(&mut g, &smooth).unwrap().hard_edges, 0);
        g.set_group_member(GroupDomain::Edge, "crease", 0, true);
        let p = CornerNormalsParams {
            hard_edge_group: Some("crease".into()),
            ..smooth.clone()
        };
        assert_eq!(corner_normals(&mut g, &p).unwrap().hard_edges, 1);
        let p = CornerNormalsParams {
            split_uv_seams: true,
            ..smooth
        };
        // Every face of the cube has its own full UV square.
        assert!(corner_normals(&mut g, &p).unwrap().hard_edges > 0);
        let bad = CornerNormalsParams {
            hard_edge_group: Some("nope".into()),
            ..Default::default()
        };
        let msg = corner_normals(&mut g, &bad).unwrap_err().to_string();
        assert!(msg.contains("crease"), "{msg}");
        for cusp_deg in [-1.0, 181.0, f32::NAN] {
            let p = CornerNormalsParams {
                cusp_deg,
                ..Default::default()
            };
            assert!(corner_normals(&mut g, &p).is_err());
        }

        // A wide face bent by 30 degrees into a narrow strip: area weight keeps it nearly flat.
        let mut m = PolyMesh::new();
        let (s, c) = 30f32.to_radians().sin_cos();
        for x in [0.0, 1.0] {
            m.add_vertex(Vec3::new(x, 0.0, 0.0));
            m.add_vertex(Vec3::new(x, 0.0, -10.0));
            m.add_vertex(Vec3::new(x, -0.1 * s, 0.1 * c));
        }
        m.add_face(vec![0, 3, 4, 1], vec![[0.0; 2]; 4], true, 0);
        m.add_face(vec![2, 5, 3, 0], vec![[0.0; 2]; 4], true, 0);
        let turn = |weight| {
            let mut g = GeoDetail::from_polymesh(&m);
            let p = CornerNormalsParams {
                weight,
                ..Default::default()
            };
            corner_normals(&mut g, &p).unwrap();
            normals(&g)[0].angle_between(Vec3::Y).to_degrees()
        };
        assert!((turn(NormalWeight::CornerAngle) - 15.0).abs() < 0.01);
        assert!(turn(NormalWeight::FaceArea) < 0.4);
    }

    #[test]
    fn degenerate_and_nan_input_is_reported_not_fatal() {
        let mut m = PolyMesh::new();
        for x in 0..3 {
            m.add_vertex(Vec3::X * x as f32);
        }
        m.add_vertex(Vec3::splat(f32::NAN));
        m.add_face(vec![0, 1, 2], vec![[0.0; 2]; 3], true, 0);
        m.add_face(vec![0, 1, 3], vec![[0.0; 2]; 3], true, 0);
        let mut g = GeoDetail::from_polymesh(&m);
        let r = corner_normals(&mut g, &CornerNormalsParams::default()).unwrap();
        assert_eq!((r.degenerate_faces, r.degenerate_ids), (2, vec![0, 1]));
        assert!(normals(&g).iter().all(|n| n.is_finite()));
        let r = corner_normals(&mut GeoDetail::new(), &CornerNormalsParams::default()).unwrap();
        assert_eq!(r, CornerNormalsReport::default());
    }
}
