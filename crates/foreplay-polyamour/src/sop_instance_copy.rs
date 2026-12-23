// SPDX-License-Identifier: MPL-2.0
//! Copy to points with variants (`foreplay-polyamour::sop_instance_copy`).
//!
//! The prototype input is split into variants by a piece attribute; every template point picks
//! one. Choices hash the point's `id`, so they survive deleting other points. Packed output
//! shares one geometry per variant and is ready for GPU instancing; realised output gathers
//! source elements directly, so every attribute and group arrives without a merge.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_carry::{carry_detail, import_column};
use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain, PackedGeoPayload, PagedColumn,
};
use crate::instance_attrs::{
    InstanceReader, Mover, PLACEMENT_NAMES, payload_matrix, reverse_faces, split_matrix,
    split_runs, turn_attrs,
};
use crate::sop_dag::CopyToPointsMode;
use crate::sop_kit::{
    Key, OpError, REPORT_ID_LIMIT, Selection, attr, bad_param, classes, finite, gather, hash2,
    matches_any, number, numbers, point_refs, positions, prim_range, set_positions, unit,
};
use bevy_math::{DMat4, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// One line of a [`VariantChooser::Table`]: values in `min..=max` give `variant`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VariantRow {
    pub min: f32,
    pub max: f32,
    pub variant: String,
}

/// How a template point picks its variant. Variants are numbered in ascending order of the
/// piece attribute; weights follow that order and missing ones count as 1.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum VariantChooser {
    /// Every point gets the whole prototype input.
    #[default]
    Whole,
    /// The point attribute with the name of the piece attribute names the variant. Points
    /// without a partner get no copy and are counted.
    Match,
    /// Variant `id modulo count`.
    Cycle,
    /// Independent weighted choice per point.
    Random { weights: Vec<f32> },
    /// One weighted choice per cellular patch about `size` wide.
    Clumps { size: f32, weights: Vec<f32> },
    /// Smooth bands of a noise field with features about `size` wide.
    Noise { size: f32 },
    /// First row whose range holds the value of a numeric point attribute.
    Table {
        attr: String,
        rows: Vec<VariantRow>,
        /// Variant for values no row covers; without it those points get no copy.
        fallback: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetOp {
    Set,
    /// Also: intersect, for groups. Multiplying a missing attribute sets it.
    Multiply,
    /// Also: unite, for groups.
    Add,
    /// Also: remove, for groups.
    Subtract,
    /// Do not pass on.
    None,
}

/// What happens to a template point attribute (or group) on the copy. The first rule whose
/// pattern matches wins.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetRule {
    /// Name pattern with `*` and `?`.
    pub name: String,
    pub op: TargetOp,
    /// Point, vertex or primitive class of the copy.
    pub to: AttrDomain,
}

/// Parameters of [`instance_copy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InstanceCopyParams {
    pub mode: CopyToPointsMode,
    pub chooser: VariantChooser,
    /// Primitive (or point) attribute that splits the prototype into variants.
    pub piece_attr: String,
    /// Stable integer id per template point; the point number stands in when it is missing.
    pub id_attr: String,
    pub seed: u64,
    /// Turn the prototype's Y axis to `N` when a point has no `orient`.
    pub align_to_normal: bool,
    /// Rules in front of the defaults (colour, alpha and width multiply; velocity adds; the
    /// rest is set). Used by realised copies; packed copies keep the values on their point.
    pub rules: Vec<TargetRule>,
    /// Further Vec3 attributes that turn and scale with the copy.
    pub vector_attrs: Vec<String>,
    /// Most output points a realised copy may produce.
    pub max_points: usize,
}

impl Default for InstanceCopyParams {
    fn default() -> Self {
        Self {
            mode: CopyToPointsMode::Realized,
            chooser: VariantChooser::Whole,
            piece_attr: "variant".into(),
            id_attr: "id".into(),
            seed: 0,
            align_to_normal: true,
            rules: Vec::new(),
            vector_attrs: Vec::new(),
            max_points: 100_000_000,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantCount {
    pub variant: String,
    pub copies: usize,
    pub triangles: usize,
}

/// What [`instance_copy`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceCopyReport {
    pub copies: usize,
    pub variants: Vec<VariantCount>,
    /// Template points without a matching variant.
    pub unmatched: usize,
    pub unmatched_ids: Vec<u32>,
    /// Template points whose placement is not finite; they get no copy.
    pub bad_transforms: usize,
    /// Packed copies whose `transform` holds shear, which a packed item cannot store.
    pub shear_dropped: usize,
    /// Meshes a renderer has to draw, each with instancing.
    pub draw_calls: usize,
    pub unique_triangles: usize,
    pub instanced_triangles: usize,
    /// Bytes of unique geometry, and of the per-copy records.
    pub geometry_bytes: usize,
    pub instance_bytes: usize,
    /// The id attribute was missing, so choices follow point numbers.
    pub ids_from_index: bool,
}

/// Source elements of one variant.
struct Variant {
    name: String,
    points: Vec<u32>,
    prims: Vec<(u32, u32)>,
    verts: Vec<u32>,
    /// Point of every corner, as an index into `points`.
    refs: Vec<u32>,
    loose: Vec<([u32; 2], [u32; 2])>,
    triangles: usize,
}

impl Variant {
    fn new(
        src: &GeoDetail,
        refs: &[u32],
        name: String,
        keep: impl Fn(usize) -> bool,
        loose_point: impl Fn(usize) -> bool,
    ) -> Self {
        let mut v = Self {
            name,
            points: Vec::new(),
            prims: Vec::new(),
            verts: Vec::new(),
            refs: Vec::new(),
            loose: Vec::new(),
            triangles: 0,
        };
        let mut wanted: Vec<bool> = (0..src.point_count).map(loose_point).collect();
        for (p, kind) in src.primitives.iter().enumerate().filter(|(p, _)| keep(*p)) {
            let r = prim_range(kind);
            v.prims.push((p as u32, r.len() as u32));
            if matches!(kind, GeoPrimKind::Polygon { .. }) {
                v.triangles += r.len().saturating_sub(2);
            }
            for c in r {
                if let Some(w) = wanted.get_mut(refs[c] as usize) {
                    *w = true;
                }
                v.verts.push(c as u32);
            }
        }
        let mut local = vec![0u32; src.point_count];
        for p in 0..src.point_count {
            if wanted[p] {
                local[p] = v.points.len() as u32;
                v.points.push(p as u32);
            }
        }
        v.refs = v
            .verts
            .iter()
            .map(|c| local.get(refs[*c as usize] as usize).copied().unwrap_or(0))
            .collect();
        for e in &src.loose_edges {
            if e.iter()
                .all(|p| wanted.get(*p as usize).copied().unwrap_or(false))
            {
                v.loose.push((e.map(|p| local[p as usize]), *e));
            }
        }
        v
    }

    fn extract(&self, src: &GeoDetail) -> GeoDetail {
        Selection {
            points: self.points.clone(),
            prims: self.prims.clone(),
            verts: self.verts.clone(),
            refs: self.refs.clone(),
            loose: self.loose.clone(),
        }
        .build(src)
    }
}

fn split_variants(
    src: &GeoDetail,
    params: &InstanceCopyParams,
) -> Result<(Vec<Variant>, Vec<Key>), OpError> {
    let refs = point_refs(src);
    if params.chooser == VariantChooser::Whole {
        let all = Variant::new(src, &refs, "all".into(), |_| true, |_| true);
        return Ok((vec![all], vec![Key::Int(0)]));
    }
    let name = &params.piece_attr;
    let (of_prim, of_point, keys): (Vec<u32>, Vec<u32>, Vec<Key>) =
        if let Some(col) = src.prim_attrs.get(name) {
            let (ids, keys) = classes(src, col, src.prim_count);
            (ids, vec![u32::MAX; src.point_count], keys)
        } else if let Some(col) = src.point_attrs.get(name) {
            let (ids, keys) = classes(src, col, src.point_count);
            let prims = src
                .primitives
                .iter()
                .map(|k| {
                    let r = prim_range(k);
                    if r.is_empty() {
                        u32::MAX
                    } else {
                        ids.get(refs[r.start] as usize).copied().unwrap_or(u32::MAX)
                    }
                })
                .collect();
            (prims, ids, keys)
        } else {
            return attr(src, AttrDomain::Primitive, name).map(|_| (Vec::new(), Vec::new()));
        };
    if keys.is_empty() {
        return Err(OpError::BadInput {
            port: 0,
            why: "the prototype has nothing to split into variants".into(),
            fix: "merge the variants, each with its own piece attribute value".into(),
        });
    }
    if keys.len() > 4096 {
        return Err(bad_param(
            "piece_attr",
            format!("'{name}' has {} different values", keys.len()),
            "use an attribute with one value per variant (Connectivity can number pieces)",
        ));
    }
    let variants = keys
        .iter()
        .enumerate()
        .map(|(k, key)| {
            let k = k as u32;
            Variant::new(
                src,
                &refs,
                key.to_string(),
                |p| of_prim[p] == k,
                |p| of_point[p] == k,
            )
        })
        .collect();
    Ok((variants, keys))
}

/// Running sums of the weights, checked.
fn cumulative(weights: &[f32], count: usize) -> Result<Vec<f64>, OpError> {
    let mut sum = 0.0;
    let mut out = Vec::with_capacity(count);
    if weights.iter().any(|w| !(*w >= 0.0) || w.is_infinite()) || weights.len() > count {
        return Err(bad_param(
            "chooser.weights",
            format!("{weights:?} does not fit {count} variants"),
            "give at most one finite weight >= 0 per variant, in piece order",
        ));
    }
    for k in 0..count {
        sum += f64::from(weights.get(k).copied().unwrap_or(1.0));
        out.push(sum);
    }
    if sum <= 0.0 {
        return Err(bad_param(
            "chooser.weights",
            "they add up to 0",
            "raise one of them",
        ));
    }
    Ok(out)
}

fn weighted(cum: &[f64], u: f64) -> u32 {
    let x = u * cum[cum.len() - 1];
    // Strictly greater, so zero-weight variants are never picked.
    cum.partition_point(|c| *c <= x).min(cum.len() - 1) as u32
}

fn cell_hash(seed: u64, c: [i64; 3]) -> u64 {
    c.iter().fold(seed, |h, v| hash2(h, *v as u64))
}

/// Hash of the cellular patch that holds `p`: the nearest jittered cell centre.
fn patch(seed: u64, p: Vec3, size: f32) -> u64 {
    let q = p.as_dvec3() / f64::from(size);
    let base = q.floor().as_i64vec3().to_array();
    let mut best = (f64::INFINITY, 0);
    for o in 0..27i64 {
        let c = [
            base[0] + o / 9 - 1,
            base[1] + o / 3 % 3 - 1,
            base[2] + o % 3 - 1,
        ];
        let h = cell_hash(seed, c);
        let d: f64 = (0..3)
            .map(|k| (c[k] as f64 + unit(hash2(h, k as u64 + 1)) - q[k]).powi(2))
            .sum();
        if d < best.0 {
            best = (d, h);
        }
    }
    best.1
}

/// Trilinear value noise in 0..1.
fn noise(seed: u64, p: Vec3, size: f32) -> f64 {
    let q = p.as_dvec3() / f64::from(size);
    let base = q.floor();
    let f = q - base;
    let f = f * f * (3.0 - 2.0 * f);
    let base = base.as_i64vec3().to_array();
    (0..8usize)
        .map(|o| {
            let on = [o & 1, o >> 1 & 1, o >> 2];
            let c = std::array::from_fn(|k| base[k] + on[k] as i64);
            let w: f64 = (0..3)
                .map(|k| if on[k] == 1 { f[k] } else { 1.0 - f[k] })
                .product();
            w * unit(cell_hash(seed, c))
        })
        .sum()
}

/// Variant number per template point; `None` = no copy.
fn choose(
    pts: &GeoDetail,
    params: &InstanceCopyParams,
    keys: &[Key],
    report: &mut InstanceCopyReport,
) -> Result<Vec<Option<u32>>, OpError> {
    use VariantChooser as C;
    let n = pts.point_count;
    let count = keys.len();
    let id_col = pts.point_attrs.get(&params.id_attr);
    let uses_id = matches!(params.chooser, C::Cycle | C::Random { .. });
    report.ids_from_index = uses_id && id_col.is_none();
    let id = |i: usize| -> u64 {
        id_col
            .and_then(|c| number(c, i))
            .map_or(i as u64, |v| v as i64 as u64)
    };
    let all = |f: &(dyn Fn(usize) -> Option<u32> + Sync)| -> Vec<Option<u32>> {
        (0..n).into_par_iter().with_min_len(4096).map(f).collect()
    };
    let named = |name: &str| -> Result<u32, OpError> {
        keys.iter()
            .position(|k| k.to_string() == name)
            .map(|k| k as u32)
            .ok_or_else(|| {
                let have: Vec<String> = keys.iter().map(Key::to_string).collect();
                bad_param(
                    "chooser.rows",
                    format!("there is no variant '{name}'"),
                    format!("use one of: {}", have.join(", ")),
                )
            })
    };
    let size_ok = |size: f32| {
        if size > 0.0 && size.is_finite() {
            Ok(())
        } else {
            Err(bad_param(
                "chooser.size",
                format!("{size} is not > 0"),
                "use the patch width in metres",
            ))
        }
    };
    let pos = positions(pts);
    let seed = params.seed;
    Ok(match &params.chooser {
        C::Whole => vec![Some(0); n],
        C::Match => {
            let col = attr(pts, AttrDomain::Point, &params.piece_attr)?;
            let (ids, point_keys) = classes(pts, col, n);
            let to: Vec<Option<u32>> = point_keys
                .iter()
                .map(|k| keys.binary_search(k).ok().map(|k| k as u32))
                .collect();
            ids.iter().map(|i| to[*i as usize]).collect()
        }
        C::Cycle => all(&|i| Some((id(i) as i64).rem_euclid(count as i64) as u32)),
        C::Random { weights } => {
            let cum = cumulative(weights, count)?;
            all(&|i| Some(weighted(&cum, unit(hash2(seed, id(i))))))
        }
        C::Clumps { size, weights } => {
            size_ok(*size)?;
            let cum = cumulative(weights, count)?;
            all(&|i| {
                pos[i]
                    .is_finite()
                    .then(|| weighted(&cum, unit(hash2(patch(seed, pos[i], *size), 9))))
            })
        }
        C::Noise { size } => {
            size_ok(*size)?;
            all(&|i| {
                let v = pos[i].is_finite().then(|| noise(seed, pos[i], *size))?;
                Some(((v * count as f64) as u32).min(count as u32 - 1))
            })
        }
        C::Table {
            attr: name,
            rows,
            fallback,
        } => {
            let vals = numbers(pts, AttrDomain::Point, name, "a variant table")?;
            finite(
                "chooser.rows",
                &rows.iter().flat_map(|r| [r.min, r.max]).collect::<Vec<_>>(),
            )?;
            let to = rows
                .iter()
                .map(|r| named(&r.variant))
                .collect::<Result<Vec<_>, _>>()?;
            let other = fallback.as_deref().map(named).transpose()?;
            all(&|i| {
                rows.iter()
                    .position(|r| (r.min..=r.max).contains(&vals[i]))
                    .map(|r| to[r])
                    .or(other)
            })
        }
    })
}

/// Default treatment of a template attribute.
fn default_op(name: &str) -> TargetOp {
    match name {
        "Cd" | "color" | "colour" | "alpha" | "Alpha" | "width" => TargetOp::Multiply,
        "v" | "velocity" | "accel" | "force" => TargetOp::Add,
        _ => TargetOp::Set,
    }
}

/// Component-wise `a op b` for the numeric types.
fn combine(op: TargetOp, a: AttrValue, b: AttrValue) -> AttrValue {
    use AttrValue as V;
    let f = |x: f32, y: f32| match op {
        TargetOp::Multiply => x * y,
        TargetOp::Add => x + y,
        TargetOp::Subtract => x - y,
        _ => y,
    };
    match (a, b) {
        (V::F32(a), V::F32(b)) => V::F32(f(a, b)),
        (V::Vec2(a), V::Vec2(b)) => V::Vec2(std::array::from_fn(|k| f(a[k], b[k]))),
        (V::Vec3(a), V::Vec3(b)) => V::Vec3(std::array::from_fn(|k| f(a[k], b[k]))),
        (V::Vec4(a), V::Vec4(b)) => V::Vec4(std::array::from_fn(|k| f(a[k], b[k]))),
        (V::I32(a), V::I32(b)) => V::I32(match op {
            TargetOp::Multiply => a.saturating_mul(b),
            TargetOp::Add => a.saturating_add(b),
            TargetOp::Subtract => a.saturating_sub(b),
            _ => b,
        }),
        (V::U32(a), V::U32(b)) => V::U32(match op {
            TargetOp::Multiply => a.saturating_mul(b),
            TargetOp::Add => a.saturating_add(b),
            TargetOp::Subtract => a.saturating_sub(b),
            _ => b,
        }),
        (_, b) => b,
    }
}

/// Places a prototype, or one of its variants, on every point of `pts`.
pub fn instance_copy(
    src: &GeoDetail,
    pts: &GeoDetail,
    params: &InstanceCopyParams,
) -> Result<(GeoDetail, InstanceCopyReport), OpError> {
    let mut report = InstanceCopyReport::default();
    if let Some(r) = params.rules.iter().find(|r| r.to == AttrDomain::Detail) {
        return Err(bad_param(
            "rules",
            format!(
                "'{}' targets the detail class, which all copies share",
                r.name
            ),
            "target points, vertices or primitives",
        ));
    }
    let (variants, keys) = split_variants(src, params)?;
    let picks = choose(pts, params, &keys, &mut report)?;

    // ---- placement ----
    let reader = InstanceReader::new(pts, params.align_to_normal);
    let usable: Vec<bool> = (0..pts.point_count)
        .into_par_iter()
        .with_min_len(4096)
        .map(|i| reader.matrix(i).is_finite())
        .collect();
    let mut copies: Vec<(u32, u32)> = Vec::with_capacity(pts.point_count);
    for (i, pick) in picks.iter().enumerate() {
        match (pick, usable[i]) {
            (None, _) => {
                report.unmatched += 1;
                if report.unmatched_ids.len() < REPORT_ID_LIMIT {
                    report.unmatched_ids.push(i as u32);
                }
            }
            (_, false) => report.bad_transforms += 1,
            (Some(v), _) => copies.push((i as u32, *v)),
        }
    }
    // Worked out again where it is used: a million stored matrices cost more than that.
    let mat = |i: u32| reader.matrix(i as usize);
    report.copies = copies.len();
    let mut used = vec![0usize; variants.len()];
    for c in &copies {
        used[c.1 as usize] += 1;
    }
    for (v, n) in variants.iter().zip(&used) {
        report.instanced_triangles += v.triangles * n;
        if *n > 0 {
            report.draw_calls += 1;
            report.unique_triangles += v.triangles;
        }
        report.variants.push(VariantCount {
            variant: v.name.clone(),
            copies: *n,
            triangles: v.triangles,
        });
    }

    let mut out = match params.mode {
        CopyToPointsMode::Packed(kind) => {
            let shared: Vec<Option<Arc<GeoDetail>>> = variants
                .iter()
                .zip(&used)
                .map(|(v, n)| (*n > 0).then(|| Arc::new(v.extract(src))))
                .collect();
            report.geometry_bytes = shared
                .iter()
                .flatten()
                .map(|g| crate::geo_fingerprint::resident_bytes(g))
                .sum();
            report.instance_bytes = copies.len() * std::mem::size_of::<PackedGeoPayload>();
            pack(pts, &copies, &variants, &shared, kind, mat, &mut report)
        }
        CopyToPointsMode::Realized => {
            let total: usize = copies
                .iter()
                .map(|c| variants[c.1 as usize].points.len())
                .sum();
            let corners: usize = copies
                .iter()
                .map(|c| variants[c.1 as usize].verts.len())
                .sum();
            let limit = params.max_points.min(u32::MAX as usize - 1);
            if total > limit || corners > limit {
                return Err(bad_param(
                    "max_points",
                    format!("the copies need {total} points and {corners} corners, above {limit}"),
                    "use packed mode, fewer points, or raise max_points",
                ));
            }
            let out = realize(src, pts, &copies, &variants, mat, params);
            report.geometry_bytes = crate::geo_fingerprint::resident_bytes(&out);
            out
        }
    };
    carry_detail(&mut out, pts);
    Ok((out, report))
}

fn pack(
    pts: &GeoDetail,
    copies: &[(u32, u32)],
    variants: &[Variant],
    shared: &[Option<Arc<GeoDetail>>],
    kind: crate::geo_detail::PackedGeoKind,
    mat: impl Fn(u32) -> DMat4 + Sync,
    report: &mut InstanceCopyReport,
) -> GeoDetail {
    let sheared = std::sync::atomic::AtomicUsize::new(0);
    let mut payloads: Vec<PackedGeoPayload> = copies
        .par_iter()
        .with_min_len(4096)
        .map(|&(i, v)| {
            let (s, q, t, clean) = split_matrix(mat(i));
            if !clean {
                sheared.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            PackedGeoPayload {
                kind,
                label: variants[v as usize].name.clone(),
                disk_path: None,
                fragment_id: i as i32,
                position: t.as_vec3().to_array(),
                orient: q.as_quat().to_array(),
                scale: s.as_vec3().to_array(),
                geo: None,
            }
        })
        .collect();
    // On one thread: several would fight over the one reference count.
    for (pay, (_, v)) in payloads.iter_mut().zip(copies) {
        pay.geo.clone_from(&shared[*v as usize]);
    }
    report.shear_dropped = sheared.into_inner();
    let n = copies.len();
    let idx: Vec<u32> = copies.iter().map(|c| c.0).collect();
    let mut out = GeoDetail::new();
    out.point_count = n;
    out.prim_count = n;
    out.primitives = (0..n as u32)
        .map(|packed_idx| GeoPrimKind::Packed { kind, packed_idx })
        .collect();
    out.packed_payloads = payloads;
    out.point_attrs.insert(
        "P".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(
            out.packed_payloads.iter().map(|p| p.position).collect(),
            [0.0; 3],
        )),
    );
    for col in out.prim_attrs.values_mut() {
        col.resize(n);
    }
    let ints = |v: Vec<i32>| AttrColumn::I32(PagedColumn::from_vec(v, 0));
    out.prim_attrs.insert(
        "fracture_piece_id".into(),
        ints(idx.iter().map(|i| *i as i32).collect()),
    );
    out.prim_attrs.insert(
        "variant".into(),
        ints(copies.iter().map(|c| c.1 as i32).collect()),
    );
    out.set_attr_interp_rule(AttrDomain::Primitive, "variant", AttrInterpRule::CopyParent);
    // Output point `k` is template point `idx[k]`.
    let every = n == pts.point_count;
    for (name, col) in pts.point_attrs.iter().filter(|(n, _)| *n != "P") {
        let col = if every {
            import_column(col, &pts.interner, &mut out.interner)
        } else {
            import_column(&gather(col, &idx), &pts.interner, &mut out.interner)
        };
        out.set_attr_interp_rule(
            AttrDomain::Point,
            name,
            pts.get_attr_interp_rule(AttrDomain::Point, name),
        );
        out.point_attrs.insert(name.clone(), col);
    }
    for (name, g) in &pts.point_groups {
        let mut o = GeoGroup::new(GroupDomain::Point, n);
        for (k, i) in idx.iter().enumerate() {
            if g.contains(*i as usize) {
                o.set(k, true);
            }
        }
        out.point_groups.insert(name.clone(), o);
    }
    out
}

fn realize(
    src: &GeoDetail,
    pts: &GeoDetail,
    copies: &[(u32, u32)],
    variants: &[Variant],
    mat: impl Fn(u32) -> DMat4 + Sync,
    params: &InstanceCopyParams,
) -> GeoDetail {
    let mut sel = Selection::default();
    // First point, vertex and primitive of every copy.
    let mut starts: [Vec<u32>; 3] = Default::default();
    for &(_, v) in copies {
        let v = &variants[v as usize];
        let base = sel.points.len() as u32;
        starts[0].push(base);
        starts[1].push(sel.verts.len() as u32);
        starts[2].push(sel.prims.len() as u32);
        sel.points.extend_from_slice(&v.points);
        sel.prims.extend_from_slice(&v.prims);
        sel.verts.extend_from_slice(&v.verts);
        sel.refs.extend(v.refs.iter().map(|r| r + base));
        sel.loose
            .extend(v.loose.iter().map(|(n, o)| (n.map(|p| p + base), *o)));
    }
    let mut out = sel.build(src);
    let movers: Vec<Mover> = copies.par_iter().map(|c| Mover::new(mat(c.0))).collect();

    let mut p = positions(&out);
    split_runs(&mut p, &starts[0])
        .into_par_iter()
        .zip(&movers)
        .with_min_len(64)
        .for_each(|(run, m)| run.iter_mut().for_each(|p| *p = m.point(*p)));
    set_positions(&mut out, &p);
    turn_attrs(
        &mut out,
        &movers,
        [&starts[0], &starts[1], &starts[2]],
        &params.vector_attrs,
    );
    // Copy of every primitive, for mirrored faces and nested packed items.
    let mut copy_of = vec![0u32; out.prim_count];
    for (c, run) in split_runs(&mut copy_of, &starts[2]).into_iter().enumerate() {
        run.fill(c as u32);
    }
    if movers.iter().any(|m| m.mirrored) {
        reverse_faces(&mut out, |p| movers[copy_of[p] as usize].mirrored);
    }
    for (p, kind) in out.primitives.iter().enumerate() {
        if let GeoPrimKind::Packed { packed_idx, .. } = kind
            && let Some(pay) = out.packed_payloads.get_mut(*packed_idx as usize)
        {
            let (s, q, t, _) = split_matrix(movers[copy_of[p] as usize].m * payload_matrix(pay));
            pay.position = t.as_vec3().to_array();
            pay.orient = q.as_quat().to_array();
            pay.scale = s.as_vec3().to_array();
        }
    }

    // ---- template attributes ----
    let rule_for = |name: &str| {
        params
            .rules
            .iter()
            .find(|r| matches_any(std::slice::from_ref(&r.name), name))
    };
    let copy_index = |starts: &[u32], len: usize| {
        let mut v = vec![0u32; len];
        for (c, run) in split_runs(&mut v, starts).into_iter().enumerate() {
            run.fill(copies[c].0);
        }
        v
    };
    let slot = |d: AttrDomain| match d {
        AttrDomain::Vertex => 1,
        AttrDomain::Primitive => 2,
        _ => 0,
    };
    let mut index: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (name, col) in &pts.point_attrs {
        let rule = rule_for(name);
        // Placement attributes are used up unless a rule asks for them.
        if name == "P" || (rule.is_none() && PLACEMENT_NAMES.contains(&name.as_str())) {
            continue;
        }
        let (mut op, to) = rule.map_or((default_op(name), AttrDomain::Point), |r| (r.op, r.to));
        if op == TargetOp::None || (to == AttrDomain::Vertex && name == "point_ref") {
            continue;
        }
        let old = out.domain_attrs(to).get(name);
        // By default the prototype's own value wins over a plain "set".
        if rule.is_none() && op == TargetOp::Set && old.is_some() {
            continue;
        }
        if old.is_none_or(|o| o.kind() != col.kind()) || col.kind() == AttrType::InternedStr {
            op = TargetOp::Set;
        }
        let len = out.domain_len(to);
        let k = slot(to);
        let idx = index
            .entry(k)
            .or_insert_with(|| copy_index(&starts[k], len));
        let col = import_column(col, &pts.interner, &mut out.interner);
        let mut new = gather(&col, idx);
        if op != TargetOp::Set
            && let Some(old) = out.domain_attrs(to).get(name)
        {
            let vals: Vec<Option<AttrValue>> = (0..len)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| {
                    Some(combine(
                        op,
                        old.get_value(i, &out.interner)?,
                        new.get_value(i, &out.interner)?,
                    ))
                })
                .collect();
            for (i, v) in vals.into_iter().enumerate() {
                if let Some(v) = v {
                    new.set_value(i, v);
                }
            }
        }
        out.domain_attrs_mut(to).insert(name.clone(), new);
        let r = pts.get_attr_interp_rule(AttrDomain::Point, name);
        out.set_attr_interp_rule(to, name, r);
    }
    for (name, g) in &pts.point_groups {
        let (op, to) = rule_for(name).map_or((TargetOp::Add, AttrDomain::Point), |r| (r.op, r.to));
        // There are no vertex groups: those go to points.
        let to = if to == AttrDomain::Primitive {
            to
        } else {
            AttrDomain::Point
        };
        if op == TargetOp::None {
            continue;
        }
        let len = out.domain_len(to);
        let k = slot(to);
        let idx = index
            .entry(k)
            .or_insert_with(|| copy_index(&starts[k], len));
        let (map, domain) = if to == AttrDomain::Primitive {
            (&mut out.prim_groups, GroupDomain::Prim)
        } else {
            (&mut out.point_groups, GroupDomain::Point)
        };
        let old = map.get(name);
        let mut new = GeoGroup::new(domain, len);
        for (i, s) in idx.iter().enumerate() {
            let t = g.contains(*s as usize);
            let on = match (op, old) {
                (TargetOp::Add, Some(o)) => o.contains(i) || t,
                (TargetOp::Multiply, Some(o)) => o.contains(i) && t,
                (TargetOp::Subtract, o) => o.is_some_and(|o| o.contains(i)) && !t,
                _ => t,
            };
            if on {
                new.set(i, true);
            }
        }
        map.insert(name.clone(), new);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::PackedGeoKind;
    use crate::primitives::*;
    use bevy_math::{Mat4, Quat, Vec4};

    fn rnd(k: u64, i: u64) -> f32 {
        unit(hash2(k, i)) as f32
    }

    fn set(g: &mut GeoDetail, d: AttrDomain, name: &str, col: AttrColumn) {
        g.domain_attrs_mut(d).insert(name.into(), col);
        let rule = if name == "N" {
            AttrInterpRule::RecomputeNormal
        } else {
            AttrInterpRule::Lerp
        };
        g.set_attr_interp_rule(d, name, rule);
    }

    fn f32s(v: Vec<f32>) -> AttrColumn {
        AttrColumn::F32(PagedColumn::from_vec(v, 0.0))
    }
    fn i32s(v: Vec<i32>) -> AttrColumn {
        AttrColumn::I32(PagedColumn::from_vec(v, 0))
    }
    fn vec3s(v: Vec<Vec3>) -> AttrColumn {
        AttrColumn::Vec3(PagedColumn::from_vec(
            v.iter().map(|v| v.to_array()).collect(),
            [0.0; 3],
        ))
    }
    fn quats(v: Vec<Quat>) -> AttrColumn {
        AttrColumn::Quat(PagedColumn::from_vec(
            v.iter().map(|q| q.to_array()).collect(),
            [0.0, 0.0, 0.0, 1.0],
        ))
    }
    fn read3(g: &GeoDetail, d: AttrDomain, name: &str) -> Vec<Vec3> {
        match &g.domain_attrs(d)[name] {
            AttrColumn::Vec3(c) => c.to_vec().into_iter().map(Vec3::from_array).collect(),
            _ => panic!("{name}"),
        }
    }
    fn read4(g: &GeoDetail, d: AttrDomain, name: &str) -> Vec<Vec4> {
        match &g.domain_attrs(d)[name] {
            AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
                c.to_vec().into_iter().map(Vec4::from_array).collect()
            }
            _ => panic!("{name}"),
        }
    }

    fn cloud(n: usize) -> GeoDetail {
        let mut g = GeoDetail::new();
        g.point_count = n;
        let p = (0..n as u64).map(|i| Vec3::new(rnd(1, i), rnd(2, i), rnd(3, i)) * 20.0 - 10.0);
        set_positions(&mut g, &p.collect::<Vec<_>>());
        g
    }

    /// Five boxes of one, two, ... faces, told apart by `variant`.
    fn kit() -> GeoDetail {
        let mut g = GeoDetail::new();
        let mut ids = Vec::new();
        for v in 0..5 {
            for f in 0..=v {
                let y = f as f32;
                let q = [
                    Vec3::new(0.0, y, 0.0),
                    Vec3::new(0.0, y, 1.0),
                    Vec3::new(1.0, y, 1.0),
                    Vec3::new(1.0, y, 0.0),
                ]
                .map(|p| g.add_point(p));
                g.add_polygon(&q, &[], None, v, false);
                ids.push(v as i32);
            }
        }
        set(&mut g, AttrDomain::Primitive, "variant", i32s(ids));
        g.rebuild_edge_table();
        g
    }

    /// Every point turned by its own full attribute set, against matrices put together here.
    #[test]
    fn thousand_transforms_match_reference_matrices() {
        let n = 1000;
        let mut pts = cloud(n);
        let many = |f: &dyn Fn(u64) -> Vec3| (0..n as u64).map(f).collect::<Vec<_>>();
        let any =
            |k: u64| move |i: u64| Vec3::new(rnd(k, i), rnd(k + 1, i), rnd(k + 2, i)) * 2.0 - 1.0;
        let orient: Vec<Quat> = (0..n as u64)
            .map(|i| {
                Quat::from_xyzw(
                    rnd(20, i) - 0.5,
                    rnd(21, i) - 0.5,
                    rnd(22, i) - 0.5,
                    rnd(23, i) - 0.5,
                )
                .normalize()
            })
            .collect();
        let scale = many(&|i| {
            let s = Vec3::new(rnd(30, i), rnd(31, i), rnd(32, i)) * 2.0 + 0.3;
            if i % 3 == 0 {
                s * Vec3::new(-1.0, 1.0, 1.0)
            } else {
                s
            }
        });
        let pscale: Vec<f32> = (0..n as u64).map(|i| 0.2 + rnd(33, i)).collect();
        let (trans, pivot) = (many(&any(40)), many(&any(50)));
        let rot: Vec<Quat> = (0..n as u64)
            .map(|i| Quat::from_rotation_z(rnd(60, i) * 6.0))
            .collect();
        use AttrDomain::{Point, Primitive, Vertex};
        set(&mut pts, Point, "orient", quats(orient.clone()));
        set(&mut pts, Point, "N", vec3s(vec![Vec3::X; n]));
        set(&mut pts, Point, "scale", vec3s(scale.clone()));
        set(&mut pts, Point, "pscale", f32s(pscale.clone()));
        set(&mut pts, Point, "trans", vec3s(trans.clone()));
        set(&mut pts, Point, "pivot", vec3s(pivot.clone()));
        set(&mut pts, Point, "rot", quats(rot.clone()));

        let mut proto = GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 7));
        let c = proto.vertex_count;
        let t0 = Vec3::new(0.6, 0.0, 0.8);
        set(
            &mut proto,
            Vertex,
            "tangent",
            AttrColumn::Vec4(PagedColumn::from_vec(
                vec![[0.6, 0.0, 0.8, 1.0]; c],
                [0.0; 4],
            )),
        );
        let pn: Vec<Vec3> = positions(&proto).iter().map(|p| p.normalize()).collect();
        set(&mut proto, Point, "N", vec3s(pn.clone()));
        set(&mut proto, Point, "v", vec3s(pn.clone()));
        let prims = proto.prim_count;
        set(&mut proto, Primitive, "up", vec3s(vec![t0; prims]));
        let (out, r) = instance_copy(&proto, &pts, &InstanceCopyParams::default()).unwrap();
        assert_eq!((r.copies, out.point_count), (n, n * proto.point_count));

        let (p, vn, tan) = (
            positions(&out),
            read3(&out, Vertex, "N"),
            read4(&out, Vertex, "tangent"),
        );
        let (on, ov, up) = (
            read3(&out, Point, "N"),
            read3(&out, Point, "v"),
            read3(&out, Primitive, "up"),
        );
        let refs = point_refs(&out);
        let (p0, vn0) = (positions(&proto), read3(&proto, Vertex, "N"));
        let mut worst = [0.0f32; 4];
        for i in 0..n {
            let m = Mat4::from_translation(pts.point_position(i) + trans[i])
                * Mat4::from_quat(orient[i])
                * Mat4::from_quat(rot[i])
                * Mat4::from_scale(scale[i] * pscale[i])
                * Mat4::from_translation(-pivot[i]);
            let inv = m.inverse().transpose();
            let turn = |v: Vec3| inv.transform_vector3(v).normalize();
            for k in 0..proto.point_count {
                let q = i * proto.point_count + k;
                worst[0] = worst[0].max(p[q].distance(m.transform_point3(p0[k])));
                worst[1] = worst[1].max(on[q].distance(turn(pn[k])));
                worst[3] = worst[3].max(ov[q].distance(m.transform_vector3(pn[k])));
            }
            for k in 0..c {
                let q = i * c + k;
                let want = m.transform_vector3(t0).normalize();
                worst[2] = worst[2].max(tan[q].truncate().distance(want));
                assert_eq!(tan[q].w, if i % 3 == 0 { -1.0 } else { 1.0 });
            }
            assert!(up[i * prims].distance(m.transform_vector3(t0).normalize()) < 1e-5);
            // Winding and normals agree on every face, mirrored copies included.
            for f in 0..prims {
                let r = prim_range(&out.primitives[i * prims + f]);
                let ring: Vec<Vec3> = r.clone().map(|v| p[refs[v] as usize]).collect();
                let g = crate::sop_modeling::newell_pos(&ring).normalize();
                let src = prim_range(&proto.primitives[f]);
                // First corners stay first, so their normals pair up.
                worst[1] = worst[1].max(vn[r.start].distance(turn(vn0[src.start])));
                if f < 2 {
                    assert!(g.dot(vn[r.start]) > 0.999, "copy {i} face {f}");
                }
            }
        }
        println!("worst P, N, tangent, v error: {worst:?}");
        assert!(worst.iter().all(|w| *w < 1e-5), "{worst:?}");
        for used in ["scale", "pscale", "trans", "pivot", "rot", "orient"] {
            assert!(!out.point_attrs.contains_key(used), "{used}");
        }

        // Packed items hold the same matrices.
        let packed = InstanceCopyParams {
            mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
            ..Default::default()
        };
        let (pk, r) = instance_copy(&proto, &pts, &packed).unwrap();
        assert_eq!((r.shear_dropped, r.draw_calls), (0, 1));
        for i in 0..n {
            let m = payload_matrix(&pk.packed_payloads[i]);
            for k in [0, 5, 9] {
                let q = m.transform_point3(p0[k].as_dvec3()).as_vec3();
                assert!(q.distance(p[i * proto.point_count + k]) < 1e-5);
            }
        }
    }

    #[test]
    fn normal_up_and_transform_attribute_place_copies() {
        let mut pts = cloud(50);
        let dir = |k: u64, i: usize| {
            (Vec3::new(rnd(k, i as u64), rnd(k + 1, i as u64), rnd(k + 2, i as u64)) - 0.5)
                .normalize()
        };
        let normals: Vec<Vec3> = (0..50).map(|i| dir(7, i)).collect();
        let ups: Vec<Vec3> = (0..50).map(|i| dir(70, i)).collect();
        set(&mut pts, AttrDomain::Point, "N", vec3s(normals.clone()));
        set(&mut pts, AttrDomain::Point, "up", vec3s(ups.clone()));
        let r = InstanceReader::new(&pts, true);
        for i in 0..50 {
            let m = r.matrix(i).as_mat4();
            assert!(m.transform_vector3(Vec3::Y).distance(normals[i]) < 1e-5);
            // Z leans toward `up`, X is square to both.
            assert!(m.transform_vector3(Vec3::Z).dot(ups[i]) > 0.0);
            assert!(m.transform_vector3(Vec3::X).dot(ups[i]).abs() < 1e-5);
        }
        let shear = Mat4::from_cols(
            Vec4::X,
            Vec4::new(0.5, 1.0, 0.0, 0.0),
            Vec4::Z * 2.0,
            Vec4::W,
        );
        set(
            &mut pts,
            AttrDomain::Point,
            "transform",
            AttrColumn::Mat4(PagedColumn::from_vec(
                vec![shear.to_cols_array(); 50],
                [0.0; 16],
            )),
        );
        let r = InstanceReader::new(&pts, true);
        let got = r.matrix(3).as_mat4().transform_point3(Vec3::ONE);
        assert!(got.distance(pts.point_position(3) + Vec3::new(1.5, 1.0, 2.0)) < 1e-5);
        let packed = InstanceCopyParams {
            mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
            ..Default::default()
        };
        let (_, rep) = instance_copy(&kit(), &pts, &packed).unwrap();
        assert_eq!(rep.shear_dropped, 50);
    }

    #[test]
    fn weighted_variants_share_meshes_and_follow_ids() {
        let n = 10_000;
        let mut pts = cloud(n);
        set(
            &mut pts,
            AttrDomain::Point,
            "id",
            i32s((0..n as i32).map(|i| i * 7 + 3).collect()),
        );
        let p = InstanceCopyParams {
            mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
            chooser: VariantChooser::Random {
                weights: vec![5.0, 2.0, 1.0, 1.0, 1.0],
            },
            ..Default::default()
        };
        let (out, r) = instance_copy(&kit(), &pts, &p).unwrap();
        for (v, w) in r.variants.iter().zip([0.5, 0.2, 0.1, 0.1, 0.1]) {
            let sigma = (n as f64 * w * (1.0 - w)).sqrt();
            assert!(
                (v.copies as f64 - n as f64 * w).abs() < 3.0 * sigma,
                "{r:?}"
            );
        }
        let meshes: std::collections::BTreeSet<usize> = out
            .packed_payloads
            .iter()
            .map(|p| Arc::as_ptr(p.geo.as_ref().unwrap()) as usize)
            .collect();
        assert_eq!((meshes.len(), r.draw_calls, r.unique_triangles), (5, 5, 30));
        assert!(!r.ids_from_index);

        // Delete every third point: the others keep their variant.
        let left: Vec<u32> = (0..n as u32).filter(|i| i % 3 != 0).collect();
        let fewer = Selection {
            points: left.clone(),
            ..Default::default()
        }
        .build(&pts);
        let (out2, _) = instance_copy(&kit(), &fewer, &p).unwrap();
        let pick = |g: &GeoDetail, i: usize| number(&g.prim_attrs["variant"], i);
        for (k, i) in left.iter().enumerate() {
            assert_eq!(pick(&out2, k), pick(&out, *i as usize));
        }
        // Realised and packed agree on the choice.
        let (real, _) = instance_copy(
            &kit(),
            &pts,
            &InstanceCopyParams {
                mode: CopyToPointsMode::Realized,
                ..p
            },
        )
        .unwrap();
        let faces: usize = r
            .variants
            .iter()
            .enumerate()
            .map(|(v, c)| c.copies * (v + 1))
            .sum();
        assert_eq!(real.prim_count, faces);
    }

    #[test]
    fn choosers_match_cycle_clump_noise_and_table() {
        let n = 2000;
        let mut pts = cloud(n);
        set(
            &mut pts,
            AttrDomain::Point,
            "variant",
            i32s((0..n as i32).map(|i| i % 8).collect()),
        );
        set(
            &mut pts,
            AttrDomain::Point,
            "h",
            f32s((0..n).map(|i| i as f32 / n as f32).collect()),
        );
        let run = |chooser| {
            let p = InstanceCopyParams {
                mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
                chooser,
                ..Default::default()
            };
            instance_copy(&kit(), &pts, &p)
        };
        let of = |g: &GeoDetail| -> Vec<i32> {
            (0..g.prim_count)
                .map(|i| number(&g.prim_attrs["variant"], i).unwrap() as i32)
                .collect()
        };
        let (g, r) = run(VariantChooser::Match).unwrap();
        assert_eq!((r.copies, r.unmatched), (1250, 750));
        assert_eq!(r.unmatched_ids[..3], [5, 6, 7]);
        assert_eq!(of(&g)[..6], [0, 1, 2, 3, 4, 0]);
        let (g, r) = run(VariantChooser::Cycle).unwrap();
        assert!(r.ids_from_index);
        assert_eq!(of(&g)[..6], [0, 1, 2, 3, 4, 0]);

        // Clumps and noise: neighbours mostly agree, all variants occur.
        let pos = positions(&pts);
        for (c, least) in [
            (
                VariantChooser::Clumps {
                    size: 8.0,
                    weights: vec![],
                },
                0.6,
            ),
            (VariantChooser::Noise { size: 12.0 }, 0.6),
            (VariantChooser::Random { weights: vec![] }, 0.0),
        ] {
            let random = matches!(c, VariantChooser::Random { .. });
            let (g, r) = run(c).unwrap();
            let v = of(&g);
            let (mut same, mut all) = (0, 0);
            for i in 0..n {
                for j in 0..i {
                    if pos[i].distance(pos[j]) < 1.0 {
                        all += 1;
                        same += usize::from(v[i] == v[j]);
                    }
                }
            }
            let share = same as f32 / all as f32;
            assert!(share > least && (!random || share < 0.35), "{share}");
            assert!(r.draw_calls >= 3, "{r:?}");
        }
        let rows = vec![
            VariantRow {
                min: 0.0,
                max: 0.25,
                variant: "2".into(),
            },
            VariantRow {
                min: 0.2,
                max: 0.5,
                variant: "4".into(),
            },
        ];
        let table = |fallback: Option<&str>, attr: &str| VariantChooser::Table {
            attr: attr.into(),
            rows: rows.clone(),
            fallback: fallback.map(Into::into),
        };
        let (g, r) = run(table(None, "h")).unwrap();
        assert_eq!((r.copies, r.unmatched), (1001, 999));
        assert_eq!((of(&g)[0], of(&g)[999]), (2, 4));
        assert_eq!(run(table(Some("0"), "h")).unwrap().1.unmatched, 0);
        for bad in [
            table(Some("9"), "h"),
            table(None, "nope"),
            VariantChooser::Random {
                weights: vec![0.0; 5],
            },
            VariantChooser::Random {
                weights: vec![1.0; 6],
            },
            VariantChooser::Clumps {
                size: 0.0,
                weights: vec![],
            },
        ] {
            assert!(run(bad).is_err());
        }
    }

    #[test]
    fn target_rules_combine_with_prototype_values() {
        let mut proto = kit();
        let n = proto.point_count;
        set(
            &mut proto,
            AttrDomain::Point,
            "Cd",
            vec3s(vec![Vec3::new(0.5, 1.0, 2.0); n]),
        );
        set(&mut proto, AttrDomain::Point, "heat", f32s(vec![1.0; n]));
        proto.set_group_member(GroupDomain::Point, "wet", 0, true);
        let mut pts = cloud(3);
        set(
            &mut pts,
            AttrDomain::Point,
            "Cd",
            vec3s(vec![Vec3::splat(0.5); 3]),
        );
        set(
            &mut pts,
            AttrDomain::Point,
            "heat",
            f32s(vec![1.0, 2.0, 3.0]),
        );
        set(&mut pts, AttrDomain::Point, "age", i32s(vec![7, 8, 9]));
        pts.set_group_member(GroupDomain::Point, "wet", 1, true);
        let rule = |name: &str, op, to| TargetRule {
            name: name.into(),
            op,
            to,
        };
        let p = InstanceCopyParams {
            rules: vec![
                rule("he*", TargetOp::Add, AttrDomain::Point),
                rule("age", TargetOp::Set, AttrDomain::Primitive),
            ],
            ..Default::default()
        };
        let (out, _) = instance_copy(&proto, &pts, &p).unwrap();
        assert_eq!(
            read3(&out, AttrDomain::Point, "Cd")[n],
            Vec3::new(0.25, 0.5, 1.0)
        );
        assert_eq!(number(&out.point_attrs["heat"], 2 * n), Some(4.0));
        assert!(!out.point_attrs.contains_key("age"));
        assert_eq!(number(&out.prim_attrs["age"], proto.prim_count), Some(8.0));
        assert_eq!(out.point_groups["wet"].count_ones(), 2 + n);
        let p = InstanceCopyParams {
            rules: vec![rule("*", TargetOp::None, AttrDomain::Point)],
            ..Default::default()
        };
        let (out, _) = instance_copy(&proto, &pts, &p).unwrap();
        assert!(!out.point_attrs.contains_key("age"));
        let p = InstanceCopyParams {
            rules: vec![rule("x", TargetOp::Set, AttrDomain::Detail)],
            ..Default::default()
        };
        assert!(instance_copy(&proto, &pts, &p).is_err());
    }

    #[test]
    fn empty_and_non_finite_input() {
        let p = InstanceCopyParams::default();
        let (out, r) = instance_copy(&GeoDetail::new(), &cloud(3), &p).unwrap();
        assert_eq!((out.point_count, r.copies), (0, 3));
        assert_eq!(
            instance_copy(&kit(), &GeoDetail::new(), &p)
                .unwrap()
                .0
                .prim_count,
            0
        );
        let mut pts = cloud(3);
        pts.set_point_position(1, Vec3::NAN);
        assert_eq!(instance_copy(&kit(), &pts, &p).unwrap().1.bad_transforms, 1);
        let small = InstanceCopyParams {
            max_points: 10,
            ..p.clone()
        };
        assert!(instance_copy(&kit(), &pts, &small).is_err());
        let empty = InstanceCopyParams {
            chooser: VariantChooser::Cycle,
            ..p
        };
        assert!(instance_copy(&GeoDetail::new(), &pts, &empty).is_err());
    }

    #[test]
    #[ignore = "timing"]
    fn timing_1m_packed() {
        let mut pts = cloud(1_000_000);
        let q = (0..1_000_000u64)
            .map(|i| Quat::from_rotation_y(rnd(4, i) * 6.0))
            .collect();
        set(&mut pts, AttrDomain::Point, "orient", quats(q));
        for chooser in [
            VariantChooser::Whole,
            VariantChooser::Random {
                weights: vec![5.0, 2.0, 1.0],
            },
        ] {
            let p = InstanceCopyParams {
                mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
                chooser,
                ..Default::default()
            };
            for _ in 0..2 {
                let t = std::time::Instant::now();
                let (_, r) = instance_copy(&kit(), &pts, &p).unwrap();
                println!("1M packed, {} variants: {:?}", r.draw_calls, t.elapsed());
            }
        }
    }
}
