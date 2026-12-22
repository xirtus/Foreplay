// SPDX-License-Identifier: MPL-2.0
//! Blend Shapes and Sequence Blend SOP kernels (`foreplay-polyamour::sop_blend`, register T23).
//!
//! Licensed under `MPL-2.0`. Clean-room design (see
//! `docs/design/polymour-overhaul/rea/blend-shapes.md`).
//!
//! * **Correspondence first.** Points are matched by point number (then the primitive/vertex
//!   topology must be identical) or by an `I32` point id attribute (unique ids, every base id
//!   present in each target). A mismatch is an explicit error naming the target and the cause.
//! * **Exact dense path.** Positions and listed point attributes are blended in affine form
//!   `base·(1 − Σwᵢ) + Σ wᵢ·targetᵢ`, so weight 0 returns the base and weight 1 returns the
//!   target bit-exactly (single target), and sequence endpoints equal their inputs.
//! * **Compact path.** `compact: true` routes the position blend through Persona's quantised
//!   sparse evaluator (`PersonaMorphSpace`) — the same evaluator the character stack uses —
//!   trading bit-exactness (i16 quantisation) for ~10 bytes per moved point.
//! * **Normals by rule.** `Recompute` rebuilds vertex `N` from blended positions (smooth prims
//!   get area-weighted point normals, others face normals); `Keep` leaves them.
//! * The detail attribute `blend_delta_bytes` reports the blend-array memory the cook needed.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind};
use bevy_math::Vec3;
use foreplay_persona::identity_morph::PersonaMorphSpace;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How target points are matched to base points.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointMatch {
    /// Same point numbers and identical primitive/vertex topology.
    #[default]
    PointNumber,
    /// Matching values of an `I32` point attribute (e.g. `id`).
    IdAttr(String),
}

/// What happens to vertex normals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalRule {
    #[default]
    Recompute,
    Keep,
}

/// Parameters of `SopOp::BlendShapes` (input 0 = base, inputs 1.. = targets).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BlendShapesParams {
    /// One weight per target (missing weights are 0).
    pub weights: Vec<f32>,
    /// Optional `F32` point attribute on the base scaling every weight per point.
    pub mask_attr: Option<String>,
    pub matching: PointMatch,
    /// Extra point attributes (`F32`/`Vec2`/`Vec3`/`Vec4`) blended like positions.
    pub attrs: Vec<String>,
    pub normals: NormalRule,
    /// Use Persona's quantised sparse evaluator for positions.
    pub compact: bool,
}

/// Parameters of `SopOp::SequenceBlend` (inputs 0..N form the sequence).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SequenceBlendParams {
    /// Position in the sequence, `0..=N-1` (clamped); integers reproduce an input exactly.
    pub blend: f32,
    pub matching: PointMatch,
    pub attrs: Vec<String>,
    pub normals: NormalRule,
}

/// Base point -> target point for one target, after validation.
fn correspondence(
    base: &GeoDetail,
    target: &GeoDetail,
    m: &PointMatch,
    ti: usize,
) -> Result<Vec<usize>, String> {
    match m {
        PointMatch::PointNumber => {
            if base.point_count != target.point_count {
                return Err(format!(
                    "target {ti}: {} points, base has {} (point-number matching)",
                    target.point_count, base.point_count
                ));
            }
            if base.primitives.len() != target.primitives.len() {
                return Err(format!(
                    "target {ti}: {} primitives, base has {}",
                    target.primitives.len(),
                    base.primitives.len()
                ));
            }
            for (pi, (a, b)) in base.primitives.iter().zip(&target.primitives).enumerate() {
                let range = |p: &GeoPrimKind| match p {
                    GeoPrimKind::Polygon {
                        vert_start,
                        vert_count,
                    }
                    | GeoPrimKind::Polyline {
                        vert_start,
                        vert_count,
                    } => Some((*vert_start, *vert_count)),
                    _ => None,
                };
                let (ra, rb) = (range(a), range(b));
                let same = match (ra, rb) {
                    (Some((sa, ca)), Some((sb, cb))) => {
                        ca == cb
                            && std::mem::discriminant(a) == std::mem::discriminant(b)
                            && (0..ca).all(|k| {
                                base.vertex_point_ref((sa + k) as usize)
                                    == target.vertex_point_ref((sb + k) as usize)
                            })
                    }
                    (None, None) => std::mem::discriminant(a) == std::mem::discriminant(b),
                    _ => false,
                };
                if !same {
                    return Err(format!("target {ti}: topology differs at primitive {pi}"));
                }
            }
            Ok((0..base.point_count).collect())
        }
        PointMatch::IdAttr(name) => {
            let ids = |g: &GeoDetail, who: &str| -> Result<Vec<i32>, String> {
                match g.point_attrs.get(name) {
                    Some(AttrColumn::I32(c)) => {
                        Ok((0..g.point_count).map(|i| c.get_or_default(i)).collect())
                    }
                    _ => Err(format!("{who}: missing I32 point attribute '{name}'")),
                }
            };
            let bid = ids(base, "base")?;
            let tid = ids(target, &format!("target {ti}"))?;
            let mut lookup = BTreeMap::new();
            for (i, id) in tid.iter().enumerate() {
                if lookup.insert(*id, i).is_some() {
                    return Err(format!("target {ti}: duplicate {name} {id}"));
                }
            }
            let mut seen = std::collections::BTreeSet::new();
            bid.iter()
                .map(|id| {
                    if !seen.insert(*id) {
                        return Err(format!("base: duplicate {name} {id}"));
                    }
                    lookup
                        .get(id)
                        .copied()
                        .ok_or_else(|| format!("target {ti}: no point with {name} {id}"))
                })
                .collect()
        }
    }
}

fn read_floats(g: &GeoDetail, name: &str) -> Option<(usize, Vec<f32>)> {
    let n = g.point_count;
    let col = g.point_attrs.get(name)?;
    Some(match col {
        AttrColumn::F32(c) => (1, (0..n).map(|i| c.get_or_default(i)).collect()),
        AttrColumn::Vec2(c) => (2, (0..n).flat_map(|i| c.get_or_default(i)).collect()),
        AttrColumn::Vec3(c) => (3, (0..n).flat_map(|i| c.get_or_default(i)).collect()),
        AttrColumn::Vec4(c) => (4, (0..n).flat_map(|i| c.get_or_default(i)).collect()),
        _ => return None,
    })
}

fn write_floats(g: &mut GeoDetail, name: &str, width: usize, vals: &[f32]) {
    let Some(col) = g.point_attrs.get_mut(name) else {
        return;
    };
    for i in 0..vals.len() / width {
        let s = &vals[i * width..(i + 1) * width];
        match col {
            AttrColumn::F32(c) => c.set(i, s[0]),
            AttrColumn::Vec2(c) => c.set(i, [s[0], s[1]]),
            AttrColumn::Vec3(c) => c.set(i, [s[0], s[1], s[2]]),
            AttrColumn::Vec4(c) => c.set(i, [s[0], s[1], s[2], s[3]]),
            _ => {}
        }
    }
}

/// Affine blend of `attr` (point domain) of `targets` onto `out`.
fn blend_attr(
    out: &mut GeoDetail,
    base: &GeoDetail,
    targets: &[(&GeoDetail, Vec<usize>)],
    weights: &[f32],
    mask: Option<&[f32]>,
    attr: &str,
) -> Result<usize, String> {
    let Some((width, bv)) = read_floats(base, attr) else {
        return Err(format!(
            "base: point attribute '{attr}' missing or not a float type"
        ));
    };
    let mut tv = Vec::new();
    for (ti, (t, _)) in targets.iter().enumerate() {
        match read_floats(t, attr) {
            Some((w, v)) if w == width => tv.push(v),
            _ => {
                return Err(format!(
                    "target {ti}: point attribute '{attr}' missing or of another type"
                ));
            }
        }
    }
    let mut res = vec![0.0f32; bv.len()];
    for p in 0..base.point_count {
        let m = mask.map_or(1.0, |m| m[p]);
        let sum: f32 = weights.iter().map(|w| w * m).sum();
        for c in 0..width {
            let mut x = bv[p * width + c] * (1.0 - sum);
            for (k, (_, map)) in targets.iter().enumerate() {
                let wk = weights[k] * m;
                if wk != 0.0 {
                    x += wk * tv[k][map[p] * width + c];
                }
            }
            res[p * width + c] = x;
        }
    }
    write_floats(out, attr, width, &res);
    Ok(bv.len() * 4 * (1 + targets.len()))
}

/// Recomputes vertex `N` from point positions.
pub fn recompute_vertex_normals(geo: &mut GeoDetail) {
    if !matches!(geo.vertex_attrs.get("N"), Some(AttrColumn::Vec3(_))) {
        return;
    }
    let mut pn = vec![Vec3::ZERO; geo.point_count];
    let mut face = Vec::with_capacity(geo.primitives.len());
    for prim in &geo.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = prim
        {
            let pts: Vec<usize> = (0..*vert_count)
                .map(|k| geo.vertex_point_ref((vert_start + k) as usize) as usize)
                .collect();
            // Newell normal (area-weighted, works for n-gons).
            let mut n = Vec3::ZERO;
            for k in 0..pts.len() {
                let a = geo.point_position(pts[k]);
                let b = geo.point_position(pts[(k + 1) % pts.len()]);
                n += a.cross(b);
            }
            for &p in &pts {
                pn[p] += n;
            }
            face.push(Some(n.normalize_or_zero()));
        } else {
            face.push(None);
        }
    }
    let smooth: Vec<bool> = (0..geo.prim_count)
        .map(|i| match geo.prim_attrs.get("smooth") {
            Some(AttrColumn::U32(c)) => c.get_or_default(i) != 0,
            _ => true,
        })
        .collect();
    let mut writes = Vec::new();
    for (pi, prim) in geo.primitives.iter().enumerate() {
        if let (
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            },
            Some(fnrm),
        ) = (prim, face[pi])
        {
            for k in 0..*vert_count {
                let vi = (vert_start + k) as usize;
                let p = geo.vertex_point_ref(vi) as usize;
                let n = if smooth[pi] {
                    pn[p].normalize_or_zero()
                } else {
                    fnrm
                };
                writes.push((vi, n));
            }
        }
    }
    if let Some(AttrColumn::Vec3(c)) = geo.vertex_attrs.get_mut("N") {
        for (vi, n) in writes {
            c.set(vi, n.to_array());
        }
    }
}

fn report_bytes(geo: &mut GeoDetail, bytes: usize) {
    geo.ensure_attr(
        AttrDomain::Detail,
        "blend_delta_bytes",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    if let Some(AttrColumn::I32(c)) = geo.detail_attrs.get_mut("blend_delta_bytes") {
        c.set(0, i32::try_from(bytes).unwrap_or(i32::MAX));
    }
}

fn triangles(geo: &GeoDetail) -> Vec<[u32; 3]> {
    let mut t = Vec::new();
    for prim in &geo.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = prim
        {
            let p: Vec<u32> = (0..*vert_count)
                .map(|k| geo.vertex_point_ref((vert_start + k) as usize))
                .collect();
            for k in 1..p.len().saturating_sub(1) {
                t.push([p[0], p[k], p[k + 1]]);
            }
        }
    }
    t
}

/// Blend Shapes kernel.
pub fn blend_shapes(
    base: &GeoDetail,
    targets: &[&GeoDetail],
    params: &BlendShapesParams,
) -> Result<GeoDetail, String> {
    let maps: Vec<(&GeoDetail, Vec<usize>)> = targets
        .iter()
        .enumerate()
        .map(|(i, t)| correspondence(base, t, &params.matching, i + 1).map(|m| (*t, m)))
        .collect::<Result<_, _>>()?;
    let weights: Vec<f32> = (0..maps.len())
        .map(|i| params.weights.get(i).copied().unwrap_or(0.0))
        .collect();
    let mask = match &params.mask_attr {
        Some(name) => match base.point_attrs.get(name) {
            Some(AttrColumn::F32(c)) => Some(
                (0..base.point_count)
                    .map(|i| c.get_or_default(i))
                    .collect::<Vec<_>>(),
            ),
            _ => return Err(format!("base: mask attribute '{name}' missing or not F32")),
        },
        None => None,
    };
    let mut out = base.clone();
    let mut bytes = 0;
    if params.compact {
        let rest: Vec<Vec3> = (0..base.point_count)
            .map(|i| base.point_position(i))
            .collect();
        let tris = triangles(base);
        let mut space =
            PersonaMorphSpace::new(rest, tris.clone()).map_err(|e| format!("compact: {e}"))?;
        for (ti, (t, map)) in maps.iter().enumerate() {
            let pos: Vec<Vec3> = map.iter().map(|&j| t.point_position(j)).collect();
            space
                .add_sculpt(&pos, &tris, mask.as_deref())
                .map_err(|e| format!("target {}: compact: {e}", ti + 1))?;
            bytes += pos.len() * 10 + 4;
        }
        let blended = space
            .sample(&weights)
            .map_err(|e| format!("compact: {e}"))?;
        for (i, p) in blended.into_iter().enumerate() {
            out.set_point_position(i, p);
        }
    } else {
        bytes += blend_attr(&mut out, base, &maps, &weights, mask.as_deref(), "P")?;
    }
    for a in &params.attrs {
        bytes += blend_attr(&mut out, base, &maps, &weights, mask.as_deref(), a)?;
    }
    if params.normals == NormalRule::Recompute {
        recompute_vertex_normals(&mut out);
    }
    report_bytes(&mut out, bytes);
    Ok(out)
}

/// Sequence Blend kernel.
pub fn sequence_blend(
    inputs: &[&GeoDetail],
    params: &SequenceBlendParams,
) -> Result<GeoDetail, String> {
    let Some(first) = inputs.first() else {
        return Err("sequence blend needs at least one input".into());
    };
    for (i, g) in inputs.iter().enumerate().skip(1) {
        correspondence(first, g, &params.matching, i)?;
    }
    if inputs.len() == 1 {
        let mut out = (*first).clone();
        report_bytes(&mut out, 0);
        return Ok(out);
    }
    let b = params.blend.clamp(0.0, (inputs.len() - 1) as f32);
    let i = (b.floor() as usize).min(inputs.len() - 2);
    let t = b - i as f32;
    let a_geo = inputs[i];
    let b_geo = inputs[i + 1];
    let map_ab = correspondence(a_geo, b_geo, &params.matching, i + 1)?;
    let mut bytes = 0;
    let mut out = a_geo.clone();
    let pairs = [(b_geo, map_ab)];
    let mut names = vec!["P".to_string()];
    names.extend(params.attrs.iter().cloned());
    for n in &names {
        bytes += blend_attr(&mut out, a_geo, &pairs, &[t], None, n)?;
    }
    if params.normals == NormalRule::Recompute && t != 0.0 {
        recompute_vertex_normals(&mut out);
    }
    report_bytes(&mut out, bytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_grid;
    use crate::sop_dag::{SopCache, SopDag, SopOp};
    use crate::wrangle_vm::WrangleEvalContext;
    use std::sync::Arc;

    fn grid() -> GeoDetail {
        GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 4))
    }
    fn displaced(f: impl Fn(Vec3) -> Vec3) -> GeoDetail {
        let mut g = grid();
        for i in 0..g.point_count {
            let p = g.point_position(i);
            g.set_point_position(i, f(p));
        }
        g
    }
    fn positions(g: &GeoDetail) -> Vec<Vec3> {
        (0..g.point_count).map(|i| g.point_position(i)).collect()
    }

    #[test]
    fn weights_zero_half_one_are_exact_and_normals_follow() {
        let base = grid();
        let tgt = displaced(|p| p + Vec3::Y * (p.x * 3.0).sin() * 0.3 + Vec3::X * 0.1);
        let run = |w: f32| {
            blend_shapes(
                &base,
                &[&tgt],
                &BlendShapesParams {
                    weights: vec![w],
                    ..Default::default()
                },
            )
            .unwrap()
        };
        assert_eq!(positions(&run(0.0)), positions(&base));
        assert_eq!(positions(&run(1.0)), positions(&tgt));
        let half = run(0.5);
        for (h, (a, b)) in positions(&half)
            .iter()
            .zip(positions(&base).iter().zip(positions(&tgt)))
        {
            assert_eq!(*h, *a * 0.5 + b * 0.5);
        }
        // Normals were recomputed: the bent shape's normals differ from the flat base's.
        let n = |g: &GeoDetail| match g.vertex_attrs.get("N") {
            Some(AttrColumn::Vec3(c)) => c.to_vec(),
            _ => vec![],
        };
        assert_ne!(n(&run(1.0)), n(&base));
        let full = run(1.0);
        let mut t2 = tgt.clone();
        recompute_vertex_normals(&mut t2);
        assert_eq!(n(&full), n(&t2));
        assert!(
            matches!(full.detail_attrs.get("blend_delta_bytes"), Some(AttrColumn::I32(c)) if c.get_or_default(0) > 0)
        );
    }

    #[test]
    fn topology_and_id_mismatches_are_explicit_errors() {
        let base = grid();
        let other = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 5, 4));
        let err = blend_shapes(&base, &[&base, &other], &BlendShapesParams::default()).unwrap_err();
        assert!(err.contains("target 2"), "{err}");
        let err = blend_shapes(
            &base,
            &[&base],
            &BlendShapesParams {
                matching: PointMatch::IdAttr("id".into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("'id'"), "{err}");
    }

    #[test]
    fn id_matching_follows_reordered_points_and_compact_uses_persona() {
        let mut base = grid();
        base.ensure_attr(
            AttrDomain::Point,
            "id",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        if let Some(AttrColumn::I32(c)) = base.point_attrs.get_mut("id") {
            for i in 0..base.point_count {
                c.set(i, i as i32 * 7);
            }
        }
        // Target: points reversed, ids carried with them, every point raised by 0.25.
        let n = base.point_count;
        let mut tgt = GeoDetail::new();
        tgt.ensure_attr(
            AttrDomain::Point,
            "id",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        for k in 0..n {
            let src = n - 1 - k;
            tgt.add_point(base.point_position(src) + Vec3::Y * 0.25);
            if let Some(AttrColumn::I32(c)) = tgt.point_attrs.get_mut("id") {
                c.set(k, src as i32 * 7);
            }
        }
        let p = BlendShapesParams {
            weights: vec![1.0],
            matching: PointMatch::IdAttr("id".into()),
            ..Default::default()
        };
        let out = blend_shapes(&base, &[&tgt], &p).unwrap();
        for i in 0..n {
            assert!(
                (out.point_position(i) - (base.point_position(i) + Vec3::Y * 0.25)).length() < 1e-6
            );
        }
        let compact =
            blend_shapes(&base, &[&tgt], &BlendShapesParams { compact: true, ..p }).unwrap();
        for i in 0..n {
            assert!((compact.point_position(i) - out.point_position(i)).length() < 1e-4);
        }
    }

    #[test]
    fn sequence_endpoints_equal_inputs_and_dag_cooks_warm() {
        let a = grid();
        let b = displaced(|p| p + Vec3::Y * 0.2);
        let c = displaced(|p| p * 1.5);
        for (blend, want) in [(0.0, &a), (1.0, &b), (2.0, &c)] {
            let out = sequence_blend(
                &[&a, &b, &c],
                &SequenceBlendParams {
                    blend,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(positions(&out), positions(want), "blend {blend}");
        }
        let mid = sequence_blend(
            &[&a, &b, &c],
            &SequenceBlendParams {
                blend: 1.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            (mid.point_position(0) - (b.point_position(0) * 0.5 + c.point_position(0) * 0.5))
                .length()
                < 1e-6
        );

        let mut dag = SopDag::new();
        let i0 = dag.add_node("base", SopOp::InputPort { port_index: 0 });
        let i1 = dag.add_node("t1", SopOp::InputPort { port_index: 1 });
        let bs = dag.add_node(
            "blend",
            SopOp::BlendShapes(BlendShapesParams {
                weights: vec![0.5],
                ..Default::default()
            }),
        );
        dag.connect(i0, 0, bs, 0).unwrap();
        dag.connect(i1, 0, bs, 1).unwrap();
        dag.set_display_node(bs).unwrap();
        let ext = vec![Arc::new(a.clone()), Arc::new(b.clone())];
        let mut cache = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let cold = dag.cook(&mut cache, &ext, &ctx).unwrap();
        let warm = dag.cook(&mut cache, &ext, &ctx).unwrap();
        assert_eq!(cold, warm);
        assert!(
            (cold.point_position(0) - (a.point_position(0) * 0.5 + b.point_position(0) * 0.5))
                .length()
                < 1e-6
        );
    }
}
