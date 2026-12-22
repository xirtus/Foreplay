// SPDX-License-Identifier: MPL-2.0
//! Solid booleans on [`GeoDetail`] (`foreplay-polyamour::solid_boolean`).
//!
//! The geometry work is done by the exact solver in [`foreplay_core::arrangement`]; this module
//! feeds it polygons, carries attributes and groups to the result, and writes piece numbers and
//! the contact graph of a shatter. The older BSP solver is a choice for input that is not closed.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_carry::{PrimSource, carry_from_prims, merge_geo};
use crate::geo_detail::{
    AttrColumn, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind, GroupDomain,
};
use crate::mesh::PolyMesh;
use crate::ops::{
    BOOLEAN_EDGE_CUT, BOOLEAN_GROUP_A, BOOLEAN_GROUP_B, BOOLEAN_GROUP_CUT, BooleanOp,
};
use bevy_math::{DVec3, Vec3};
use foreplay_core::arrangement::{Arrangement, ArrangementError, SolidInput, SolidMesh};
use foreplay_core::csg::{CsgBrush, CsgMesh, CsgOperation, CsgPrimitive};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Primitive attribute with the number of the part a face belongs to, written by `Shatter`.
pub const PIECE_ATTR: &str = "piece";

/// What [`solid_boolean`] makes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum SolidBooleanOp {
    Union,
    Intersect,
    #[default]
    Subtract,
    /// B minus A.
    SubtractReverse,
    /// A cut into closed parts by the shells of B. Parts are numbered in [`PIECE_ATTR`].
    Shatter,
    /// Shatter, but the result is the graph of the parts: one point for each part at its centre
    /// of mass, and one line for each pair that shares a wall, with `area` and `rest_length`.
    ShatterContacts,
}

/// Which solver does the work.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum BooleanSolver {
    #[default]
    Exact,
    /// Plane splitting with fixed tolerances. Takes open input. Always gives triangles, and
    /// finely faceted round shapes can come out open.
    Bsp,
}

/// Parameters of the `SolidBoolean` operator.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SolidBooleanParams {
    pub op: SolidBooleanOp,
    pub solver: BooleanSolver,
    /// Give whole polygons where the source face allows it, not triangles.
    pub merge_polygons: bool,
    /// `Shatter` also keeps the parts of B outside A.
    pub keep_cutters: bool,
}

impl Default for SolidBooleanParams {
    fn default() -> Self {
        Self {
            op: SolidBooleanOp::default(),
            solver: BooleanSolver::Exact,
            merge_polygons: true,
            keep_cutters: false,
        }
    }
}

/// Why [`solid_boolean`] gave no result.
#[derive(Clone, PartialEq, Debug, thiserror::Error)]
pub enum SolidBooleanError {
    #[error("{0}")]
    Solver(#[from] ArrangementError),
    #[error("the BSP solver cannot shatter; choose the exact solver")]
    BspCannotShatter,
}

/// Face of a result: points, source primitive in the merged input, part number.
type Face = (Vec<u32>, u32, i32);

/// Boolean of the polygons of `a` and `b` that keeps attributes and groups as
/// [`crate::ops::boolean_csg_geo`] describes.
pub fn solid_boolean(
    a: &GeoDetail,
    b: &GeoDetail,
    p: &SolidBooleanParams,
) -> Result<GeoDetail, SolidBooleanError> {
    let (src, bases) = merge_geo(&[a, b]);
    let split = bases[1].prim;
    let shatter = matches!(
        p.op,
        SolidBooleanOp::Shatter | SolidBooleanOp::ShatterContacts
    );
    if p.solver == BooleanSolver::Bsp {
        if shatter {
            return Err(SolidBooleanError::BspCannotShatter);
        }
        let (positions, faces) = bsp(&soup(a, 0), &soup(b, split), p.op);
        return Ok(build(a, b, &src, split, &positions, &faces));
    }
    let mut inputs = vec![soup(a, 0)];
    if shatter {
        inputs.extend(shells(soup(b, split)));
    } else {
        inputs.push(soup(b, split));
    }
    let arranged = Arrangement::new(&inputs)?;
    let ok: Option<&foreplay_core::arrangement::PolygonTest<'_>> = if p.merge_polygons {
        Some(&polygon_ok)
    } else {
        None
    };
    let append = |to: &mut (Vec<Vec3>, Vec<Face>), m: &SolidMesh, part: i32| {
        let base = to.0.len() as u32;
        to.0.extend(m.positions.iter().map(|p| p.as_vec3()));
        to.1.extend(m.faces.iter().map(|f| {
            let points = f.points.iter().map(|i| i + base).collect();
            (points, f.polygon, part)
        }));
    };
    let mut all = (Vec::new(), Vec::new());
    if shatter {
        let keep = p.keep_cutters;
        let s = arranged.shatter(|i| i[0] || keep && i.contains(&true), ok)?;
        if p.op == SolidBooleanOp::ShatterContacts {
            return Ok(contact_graph(&s));
        }
        for (i, m) in s.parts.iter().enumerate() {
            append(&mut all, m, i as i32);
        }
    } else {
        let rule = |i: &[bool]| match p.op {
            SolidBooleanOp::Union => i[0] || i[1],
            SolidBooleanOp::Intersect => i[0] && i[1],
            SolidBooleanOp::SubtractReverse => i[1] && !i[0],
            _ => i[0] && !i[1],
        };
        append(&mut all, &arranged.extract(rule, ok)?, 0);
    }
    let mut out = build(a, b, &src, split, &all.0, &all.1);
    if shatter {
        let mut col = AttrColumn::new_default(AttrType::I32, out.prim_count);
        for (i, f) in all.1.iter().enumerate() {
            col.set_value(i, AttrValue::I32(f.2));
        }
        out.prim_attrs.insert(PIECE_ATTR.into(), col);
    }
    Ok(out)
}

/// Operators split a face into a fan from its first corner or clip its ears. Both must work.
fn polygon_ok(p: &[DVec3], normal: DVec3) -> bool {
    let at: Vec<Vec3> = p.iter().map(|p| p.as_vec3()).collect();
    let good = |tris: &mut dyn Iterator<Item = [usize; 3]>| {
        let (mut total, mut worst) = (0.0, 0.0f64);
        for t in tris {
            let [a, b, c] = t.map(|i| at[i].as_dvec3());
            let area = (b - a).cross(c - a).dot(normal);
            total += area;
            worst = worst.min(area);
        }
        total > 0.0 && worst >= -1e-6 * total
    };
    let ids: Vec<u32> = (0..p.len() as u32).collect();
    good(&mut (1..p.len() - 1).map(|i| [0, i, i + 1]))
        && good(&mut PolyMesh::ear_clip_polygon(&ids, &at, normal.as_vec3()).into_iter())
}

/// The polygons of `g` as triangles. `base` is added to primitive numbers.
fn soup(g: &GeoDetail, base: usize) -> SolidInput {
    let mut out = SolidInput {
        positions: (0..g.point_count)
            .map(|i| g.point_position(i).as_dvec3())
            .collect(),
        ..Default::default()
    };
    for (prim, kind) in g.primitives.iter().enumerate() {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *kind
        else {
            continue;
        };
        let ids: Vec<u32> = (0..vert_count as usize)
            .map(|k| g.vertex_point_ref(vert_start as usize + k))
            .collect();
        if ids.len() < 3 {
            continue;
        }
        let mut push = |t: [usize; 3]| {
            out.triangles.push(t.map(|i| ids[i]));
            out.polygons.push((base + prim) as u32);
        };
        if ids.len() == 3 {
            push([0, 1, 2]);
            continue;
        }
        // Unit size, because the ear test has a fixed tolerance.
        let mut at: Vec<Vec3> = ids.iter().map(|&i| g.point_position(i as usize)).collect();
        let first = at[0];
        let size = at
            .iter()
            .fold(0.0f32, |m, p| m.max((*p - first).abs().max_element()));
        if size > 0.0 && size.is_finite() {
            at.iter_mut().for_each(|p| *p = (*p - first) / size);
        }
        let normal = crate::sop_modeling::newell_pos(&at).normalize_or_zero();
        let up = |a: usize, b: usize, c: usize| (at[b] - at[a]).cross(at[c] - at[a]).dot(normal);
        if ids.len() == 4 && up(0, 1, 2).min(up(0, 2, 3)) < up(1, 2, 3).min(up(1, 3, 0)).min(0.0) {
            push([1, 2, 3]);
            push([1, 3, 0]);
            continue;
        }
        let local: Vec<u32> = (0..ids.len() as u32).collect();
        PolyMesh::ear_clip_polygon(&local, &at, normal)
            .into_iter()
            .for_each(&mut push);
    }
    out
}

/// One input for each connected shell, so that a shatter also cuts where cutters overlap.
/// A cutter with hollows stays whole.
fn shells(s: SolidInput) -> Vec<SolidInput> {
    let mut first: HashMap<[u32; 3], u32> = HashMap::new();
    let mut parent: Vec<u32> = s
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let key = (p.as_vec3() + Vec3::ZERO).to_array().map(f32::to_bits);
            *first.entry(key).or_insert(i as u32)
        })
        .collect();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for t in &s.triangles {
        for i in [t[1], t[2]] {
            let (p, q) = (find(&mut parent, t[0]), find(&mut parent, i));
            parent[p.max(q) as usize] = p.min(q);
        }
    }
    let mut out: BTreeMap<u32, (SolidInput, f64)> = BTreeMap::new();
    for (t, &polygon) in s.triangles.iter().zip(&s.polygons) {
        let (shell, volume) = out.entry(find(&mut parent, t[0])).or_default();
        shell.triangles.push(*t);
        shell.polygons.push(polygon);
        let [a, b, c] = t.map(|i| s.positions[i as usize]);
        *volume += a.dot(b.cross(c));
    }
    if out.len() < 2 || out.values().any(|s| s.1 < 0.0) {
        return vec![s];
    }
    out.into_values()
        .map(|(mut shell, _)| {
            // Keep only the points of this shell.
            let mut new: HashMap<u32, u32> = HashMap::new();
            for i in shell.triangles.iter_mut().flatten() {
                let positions = &mut shell.positions;
                *i = *new.entry(*i).or_insert_with(|| {
                    positions.push(s.positions[*i as usize]);
                    positions.len() as u32 - 1
                });
            }
            shell
        })
        .collect()
}

fn bsp(a: &SolidInput, b: &SolidInput, op: SolidBooleanOp) -> (Vec<Vec3>, Vec<Face>) {
    // The solver hands each triangle's material through every split, so it carries the source.
    let brush = |s: &SolidInput| {
        let mesh = CsgMesh {
            positions: s.positions.iter().map(|p| p.as_vec3().to_array()).collect(),
            indices: s.triangles.iter().flatten().copied().collect(),
            triangle_materials: s.polygons.clone(),
            ..Default::default()
        };
        CsgBrush::from_primitive(
            &CsgPrimitive::CustomMesh(mesh),
            bevy_math::Mat4::IDENTITY,
            0,
        )
    };
    let (a, b) = (brush(a), brush(b));
    let solved = match op {
        SolidBooleanOp::Union => a.boolean_bsp(&b, CsgOperation::Union),
        SolidBooleanOp::Intersect => a.boolean_bsp(&b, CsgOperation::Intersection),
        SolidBooleanOp::SubtractReverse => b.boolean_bsp(&a, CsgOperation::Subtraction),
        _ => a.boolean_bsp(&b, CsgOperation::Subtraction),
    }
    .to_mesh();
    let faces = solved
        .indices
        .chunks_exact(3)
        .zip(&solved.triangle_materials)
        .map(|(t, &prim)| (t.to_vec(), prim, 0));
    (
        solved
            .positions
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect(),
        faces.collect(),
    )
}

fn build(
    a: &GeoDetail,
    b: &GeoDetail,
    src: &GeoDetail,
    split: usize,
    positions: &[Vec3],
    faces: &[Face],
) -> GeoDetail {
    let mut out = GeoDetail::new();
    let mut points: Vec<Option<u32>> = vec![None; positions.len()];
    let mut sources = Vec::with_capacity(faces.len());
    for (loop_points, prim, _) in faces {
        let refs: Vec<u32> = loop_points
            .iter()
            .map(|&i| {
                *points[i as usize].get_or_insert_with(|| out.add_point(positions[i as usize]))
            })
            .collect();
        out.add_polygon(&refs, &[], None, 0, false);
        sources.push(Some(PrimSource {
            prim: *prim,
            offset: Vec3::ZERO,
        }));
    }
    let has = |side: usize, name: &str| [a, b][side].point_attrs.contains_key(name);
    carry_from_prims(&mut out, src, &sources, &[], (split, &has));

    // ---- provenance groups ----
    let from_b: Vec<bool> = faces.iter().map(|f| f.1 as usize >= split).collect();
    let mut faces_of: Vec<Vec<usize>> = vec![Vec::new(); out.edge_table.len()];
    for (prim, kind) in out.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *kind
        {
            let at = |k: u32| out.vertex_point_ref((vert_start + k % vert_count) as usize);
            for k in 0..vert_count {
                let (u, v) = (at(k), at(k + 1));
                if let Some(&e) = out.edge_index_map.get(&[u.min(v), u.max(v)]) {
                    faces_of[e].push(prim);
                }
            }
        }
    }
    let mut groups = [(); 3].map(|()| GeoGroup::new(GroupDomain::Prim, out.prim_count));
    let mut seam = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
    for (prim, &b) in from_b.iter().enumerate() {
        groups[usize::from(b)].set(prim, true);
    }
    for (e, faces) in faces_of.iter().enumerate() {
        if faces.iter().any(|&f| from_b[f]) && faces.iter().any(|&f| !from_b[f]) {
            seam.set(e, true);
            for &f in faces {
                groups[2].set(f, true);
            }
        }
    }
    let [ga, gb, cut] = groups;
    for (name, g) in [
        (BOOLEAN_GROUP_A, ga),
        (BOOLEAN_GROUP_B, gb),
        (BOOLEAN_GROUP_CUT, cut),
    ] {
        out.prim_groups.insert(name.into(), g);
    }
    out.edge_groups.insert(BOOLEAN_EDGE_CUT.into(), seam);
    out
}

fn contact_graph(s: &foreplay_core::arrangement::Shattered) -> GeoDetail {
    let mut out = GeoDetail::new();
    let mut centres = Vec::with_capacity(s.parts.len());
    for m in &s.parts {
        let o = m.positions.first().copied().unwrap_or_default();
        let (mut volume, mut moment) = (0.0, DVec3::ZERO);
        for f in &m.faces {
            let p: Vec<DVec3> = f
                .points
                .iter()
                .map(|&i| m.positions[i as usize] - o)
                .collect();
            for w in p[1..].windows(2) {
                let v = p[0].dot(w[0].cross(w[1]));
                volume += v;
                moment += (p[0] + w[0] + w[1]) * v / 4.0;
            }
        }
        let c = if volume == 0.0 {
            o
        } else {
            o + moment / volume
        };
        out.add_point(c.as_vec3());
        centres.push(c);
    }
    let mut area = AttrColumn::new_default(AttrType::F32, s.contacts.len());
    let mut rest = area.clone();
    for (i, c) in s.contacts.iter().enumerate() {
        out.add_polyline(&c.parts);
        let [a, b] = c.parts.map(|p| centres[p as usize]);
        area.set_value(i, AttrValue::F32(c.area as f32));
        rest.set_value(i, AttrValue::F32(a.distance(b) as f32));
    }
    out.prim_attrs.insert("area".into(), area);
    out.prim_attrs.insert("rest_length".into(), rest);
    out
}

/// The exact boolean behind the older `BooleanCsg` operator.
pub(crate) fn plain(
    a: &GeoDetail,
    b: &GeoDetail,
    op: BooleanOp,
) -> Result<GeoDetail, SolidBooleanError> {
    let op = match op {
        BooleanOp::Union => SolidBooleanOp::Union,
        BooleanOp::Difference => SolidBooleanOp::Subtract,
        BooleanOp::Intersect => SolidBooleanOp::Intersect,
    };
    solid_boolean(
        a,
        b,
        &SolidBooleanParams {
            op,
            ..Default::default()
        },
    )
}

#[cfg(test)]
#[path = "solid_boolean_tests.rs"]
mod tests;
