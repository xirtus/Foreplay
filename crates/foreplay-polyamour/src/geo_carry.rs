// SPDX-License-Identifier: MPL-2.0
//! Attribute and group carry between [`GeoDetail`]s (`foreplay-polyamour::geo_carry`).
//!
//! Licensed under `MPL-2.0`.
//!
//! # Merge rule ([`merge_geo`])
//!
//! Every attribute (point, vertex, primitive, detail) and group (point, edge, primitive) of
//! every input is present on the output. Elements keep input order.
//!
//! * **Missing on an input.** Its elements get the declared default (`PagedColumn::default_value`)
//!   of the first input that has the attribute: zero, identity or empty text unless set
//!   otherwise. A missing `fracture_piece_id` reads `-1` (no piece).
//! * **Type conflict.** The first input that has the name decides the type (the canonical
//!   columns of `GeoDetail::new` keep their canonical type).
//!   * Later `F32` / `I32` / `U32` columns, and `Vec4` / `Quat` pairs, are converted into it.
//!     If any value does not convert exactly, the untouched column is also kept as
//!     `<name>_<type>` (`id_i32`).
//!   * Other types never convert: the later column is kept as `<name>_<type>` (`tint_str`).
//! * **Interpolation rule.** Taken from the first input that has the column.
//! * **Detail attributes** hold one value, so the first input that has the name wins. The
//!   canonical `seed` exists on every geometry, so its first non-zero value wins.
//! * **Text** is re-interned; ids are never copied between interners.
//! * **Groups** with the same name and domain are united.
//!
//! # Carry onto rebuilt faces ([`carry_from_prims`])
//!
//! When an operator can name the source primitive of each output polygon, every corner is
//! located inside that primitive. A corner that sits on a source corner copies its values
//! bit-exactly, any other is interpolated by the attribute's [`AttrInterpRule`].

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain, PagedColumn, StringInterner,
};
use crate::mesh::PolyMesh;
use crate::selection_raycast::canonical_edge;
use crate::sop_kit::{build_edge_table, build_edge_table_in_runs};
use bevy_math::{DVec3, Vec3};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// First element index of one merged input in each output domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeBase {
    pub point: usize,
    pub vertex: usize,
    pub prim: usize,
}

// ---------------------------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------------------------

fn type_suffix(kind: AttrType) -> &'static str {
    match kind {
        AttrType::F32 => "f32",
        AttrType::I32 => "i32",
        AttrType::U32 => "u32",
        AttrType::Vec2 => "vec2",
        AttrType::Vec3 => "vec3",
        AttrType::Vec4 => "vec4",
        AttrType::Quat => "quat",
        AttrType::Mat4 => "mat4",
        AttrType::InternedStr => "str",
    }
}

/// Empty column of `like`'s type and default. Text defaults to the empty string because
/// interner ids do not transfer.
pub(crate) fn blank_like(like: &AttrColumn, len: usize) -> AttrColumn {
    macro_rules! blank {
        ($($v:ident),*) => {
            match like {
                $(AttrColumn::$v(c) => {
                    AttrColumn::$v(PagedColumn::new(len, c.default_value.clone()))
                })*
                AttrColumn::InternedStr(_) => AttrColumn::new_default(AttrType::InternedStr, len),
            }
        };
    }
    blank!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4)
}

fn converts(from: AttrType, to: AttrType) -> bool {
    use AttrType::{F32, I32, Quat, U32, Vec4};
    from == to
        || matches!((from, to), (F32 | I32 | U32, F32 | I32 | U32))
        || matches!((from, to), (Vec4, Quat) | (Quat, Vec4))
}

/// Reads element `i` as `to`; the flag is false when the value was rounded or clamped.
fn read_as(src: &AttrColumn, i: usize, to: AttrType) -> Option<(AttrValue, bool)> {
    let v = match src {
        AttrColumn::F32(c) => c.get(i)? as f64,
        AttrColumn::I32(c) => c.get(i)? as f64,
        AttrColumn::U32(c) => c.get(i)? as f64,
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
            let v = c.get(i)?;
            return match to {
                AttrType::Vec4 => Some((AttrValue::Vec4(v), true)),
                AttrType::Quat => Some((AttrValue::Quat(v), true)),
                _ => None,
            };
        }
        _ => return None,
    };
    match to {
        AttrType::F32 => Some((AttrValue::F32(v as f32), (v as f32) as f64 == v)),
        AttrType::I32 => Some((AttrValue::I32(v as i32), (v as i32) as f64 == v)),
        AttrType::U32 => Some((AttrValue::U32(v as u32), (v as u32) as f64 == v)),
        _ => None,
    }
}

/// Copies `src[0..n]` to `dst[base..]`, translating text ids through `text`.
pub(crate) fn write_range(
    dst: &mut AttrColumn,
    base: usize,
    src: &AttrColumn,
    n: usize,
    text: &[u32],
) {
    if let (AttrColumn::InternedStr(d), AttrColumn::InternedStr(s)) = (&mut *dst, src) {
        d.write_run(base, n, |i| {
            let id = s.get_or_default(i) as usize;
            text.get(id).copied().unwrap_or(0)
        });
        return;
    }
    if dst.kind() == src.kind() {
        dst.copy_run(base, src, n.min(src.len()), |i| i);
        return;
    }
    let to = dst.kind();
    for i in 0..n {
        if let Some((v, _)) = read_as(src, i, to) {
            dst.set_value(base + i, v);
        }
    }
}

/// `src` with its text ids re-interned into `into` (other types are cloned).
pub(crate) fn import_column(
    src: &AttrColumn,
    from: &StringInterner,
    into: &mut StringInterner,
) -> AttrColumn {
    let mut out = blank_like(src, src.len());
    write_range(&mut out, 0, src, src.len(), &from.remap_into(into));
    out
}

// ---------------------------------------------------------------------------------------------
// Merge
// ---------------------------------------------------------------------------------------------

/// Output column fed by one attribute name of the inputs.
struct Slot {
    name: String,
    kind: AttrType,
    /// Also accepts convertible columns of other types.
    main: bool,
    first: usize,
}

fn plan_slots(inputs: &[&GeoDetail], out: &GeoDetail, domain: AttrDomain) -> Vec<(String, Slot)> {
    // Types per name, in input order, with the first input that has each.
    let mut seen: BTreeMap<&str, Vec<(AttrType, usize)>> = BTreeMap::new();
    for (i, g) in inputs.iter().enumerate() {
        // Many inputs in a row have the same columns.
        let known = i > 0 && {
            let (a, b) = (g.domain_attrs(domain), inputs[i - 1].domain_attrs(domain));
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| a.1.kind() == b.1.kind() && a.0 == b.0)
        };
        if known {
            continue;
        }
        for (name, col) in g.domain_attrs(domain) {
            let types = seen.entry(name).or_default();
            if !types.iter().any(|t| t.0 == col.kind()) {
                types.push((col.kind(), i));
            }
        }
    }
    let mut taken: BTreeSet<String> = seen.keys().map(|n| (*n).to_string()).collect();
    let mut slots = Vec::new();
    for (name, types) in &seen {
        let main = out
            .domain_attrs(domain)
            .get(*name)
            .map_or(types[0].0, AttrColumn::kind);
        slots.push((
            (*name).to_string(),
            Slot {
                name: (*name).to_string(),
                kind: main,
                main: true,
                first: types.iter().find(|t| t.0 == main).unwrap_or(&types[0]).1,
            },
        ));
        for &(kind, first) in types.iter().filter(|t| t.0 != main) {
            let exact = converts(kind, main)
                && inputs.iter().all(|g| {
                    g.domain_attrs(domain)
                        .get(*name)
                        .filter(|c| c.kind() == kind)
                        .is_none_or(|c| {
                            (0..g.domain_len(domain))
                                .all(|i| read_as(c, i, main).is_none_or(|(_, exact)| exact))
                        })
                });
            if exact {
                continue;
            }
            let mut alias = format!("{name}_{}", type_suffix(kind));
            while !taken.insert(alias.clone()) {
                alias.push('_');
            }
            slots.push((
                (*name).to_string(),
                Slot {
                    name: alias,
                    kind,
                    main: false,
                    first,
                },
            ));
        }
    }
    slots
}

/// Concatenates `inputs` under the rule in the module docs, with each input's first indices.
#[must_use]
pub fn merge_geo(inputs: &[&GeoDetail]) -> (GeoDetail, Vec<MergeBase>) {
    let mut out = GeoDetail::new();
    let mut bases = Vec::with_capacity(inputs.len());

    // ---- topology and payloads ----
    for g in inputs {
        let base = MergeBase {
            point: out.point_count,
            vertex: out.vertex_count,
            prim: out.primitives.len(),
        };
        bases.push(base);
        let (packed, volumes) = (out.packed_payloads.len() as u32, out.vdb_volumes.len());
        let mut used = vec![false; g.vdb_volumes.len()];
        for prim in &g.primitives {
            let mut prim = *prim;
            match &mut prim {
                GeoPrimKind::Polygon { vert_start, .. }
                | GeoPrimKind::Polyline { vert_start, .. } => *vert_start += base.vertex as u32,
                GeoPrimKind::Packed { packed_idx, .. } => *packed_idx += packed,
                GeoPrimKind::Vdb { volume_idx } => {
                    if let Some(u) = used.get_mut(*volume_idx as usize) {
                        *u = true;
                    }
                    *volume_idx += volumes as u32;
                }
            }
            out.primitives.push(prim);
        }
        // Volumes no primitive refers to get one, unless the output already has them.
        for (i, vol) in g.vdb_volumes.iter().enumerate() {
            let known = |v: &std::sync::Arc<_>| std::sync::Arc::ptr_eq(v, vol);
            if !used[i] && !out.vdb_volumes.iter().any(known) {
                out.primitives.push(GeoPrimKind::Vdb {
                    volume_idx: (volumes + i) as u32,
                });
            }
        }
        out.packed_payloads
            .extend(g.packed_payloads.iter().cloned());
        out.vdb_volumes.extend(g.vdb_volumes.iter().cloned());
        out.loose_edges.extend(
            g.loose_edges
                .iter()
                .map(|e| e.map(|p| p + base.point as u32)),
        );
        out.point_count += g.point_count;
        out.vertex_count += g.vertex_count;
        out.detail_count = out.detail_count.max(g.detail_count);
    }
    out.prim_count = out.primitives.len();

    // ---- attributes ----
    let text: Vec<Vec<u32>> = inputs
        .iter()
        .map(|g| g.interner.remap_into(&mut out.interner))
        .collect();
    for domain in [
        AttrDomain::Point,
        AttrDomain::Vertex,
        AttrDomain::Primitive,
        AttrDomain::Detail,
    ] {
        let len = out.domain_len(domain);
        let slots = plan_slots(inputs, &out, domain);
        let fill = |(source, slot): &(String, Slot)| -> AttrColumn {
            let first = &inputs[slot.first].domain_attrs(domain)[source];
            let mut col = if first.kind() == slot.kind {
                blank_like(first, len)
            } else {
                AttrColumn::new_default(slot.kind, len)
            };
            for (i, g) in inputs.iter().enumerate() {
                let base = match domain {
                    AttrDomain::Point => bases[i].point,
                    AttrDomain::Vertex => bases[i].vertex,
                    AttrDomain::Primitive => bases[i].prim,
                    AttrDomain::Detail => 0,
                };
                let n = g.domain_len(domain);
                if n == 0 && domain != AttrDomain::Detail {
                    continue;
                }
                match g.domain_attrs(domain).get(source) {
                    Some(src)
                        if src.kind() == slot.kind
                            || (slot.main && converts(src.kind(), slot.kind)) =>
                    {
                        write_range(&mut col, base, src, n, &text[i]);
                        let unset_seed = source == "seed"
                            && src.get_value(0, &g.interner) == Some(AttrValue::I32(0));
                        if domain == AttrDomain::Detail && !unset_seed {
                            break;
                        }
                    }
                    None if domain == AttrDomain::Primitive && source == "fracture_piece_id" => {
                        for p in 0..n {
                            col.set_value(base + p, AttrValue::I32(-1));
                        }
                    }
                    _ => {}
                }
            }
            col
        };
        let columns: Vec<AttrColumn> = if len + inputs.len() < 1024 {
            slots.iter().map(fill).collect()
        } else {
            slots.par_iter().map(fill).collect()
        };
        for ((source, slot), col) in slots.into_iter().zip(columns) {
            let rule = inputs[slot.first].get_attr_interp_rule(domain, &source);
            out.set_attr_interp_rule(domain, &slot.name, rule);
            out.domain_attrs_mut(domain).insert(slot.name, col);
        }
        // Canonical columns no input has.
        for col in out.domain_attrs_mut(domain).values_mut() {
            col.resize(len);
        }
    }
    let mut refs = Vec::new();
    if let Some(AttrColumn::U32(c)) = out.vertex_attrs.get_mut("point_ref") {
        refs = c.to_vec();
        for (g, base) in inputs.iter().zip(&bases).filter(|(_, b)| b.point > 0) {
            for r in &mut refs[base.vertex..base.vertex + g.vertex_count] {
                *r += base.point as u32;
            }
        }
        c.write_run(0, refs.len(), |v| refs[v]);
    }

    // ---- groups ----
    for (g, base) in inputs.iter().zip(&bases) {
        for (from, to, dom, off, len) in [
            (
                &g.point_groups,
                &mut out.point_groups,
                GroupDomain::Point,
                base.point,
                out.point_count,
            ),
            (
                &g.prim_groups,
                &mut out.prim_groups,
                GroupDomain::Prim,
                base.prim,
                out.prim_count,
            ),
        ] {
            for (name, grp) in from {
                let dst = to
                    .entry(name.clone())
                    .or_insert_with(|| GeoGroup::new(dom, len));
                for i in grp.iter_set_bits().filter(|i| off + i < len) {
                    dst.set(off + i, true);
                }
            }
        }
    }
    // Inputs share no points, so each has its own part of the edge table.
    let mut loose = 0;
    let runs: Vec<[usize; 3]> = inputs
        .iter()
        .zip(&bases)
        .map(|(g, b)| {
            loose += g.loose_edges.len();
            [b.prim, b.point, loose - g.loose_edges.len()]
        })
        .collect();
    if !build_edge_table_in_runs(&mut out, &refs, &runs) {
        build_edge_table(&mut out, &refs);
    }
    for (g, base) in inputs.iter().zip(&bases) {
        for (name, grp) in &g.edge_groups {
            let members: Vec<usize> = grp
                .iter_set_bits()
                .filter_map(|i| g.edge_table.get(i).copied())
                .map(|[a, b]| out.intern_edge(a + base.point as u32, b + base.point as u32))
                .collect();
            let len = out.edge_table.len();
            let dst = out
                .edge_groups
                .entry(name.clone())
                .or_insert_with(|| GeoGroup::new(GroupDomain::Edge, len));
            for e in members {
                dst.set(e, true);
            }
        }
    }
    (out, bases)
}

// ---------------------------------------------------------------------------------------------
// Carry from source primitives
// ---------------------------------------------------------------------------------------------

/// Where an output polygon came from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrimSource {
    pub(crate) prim: u32,
    /// Translation the operator applied after cutting (output minus source position).
    pub(crate) offset: Vec3,
}

/// Location of an output corner inside its source polygon.
#[derive(Clone, Copy, Debug)]
struct Spot {
    /// Source vertices and weights; an exact corner has weights `[1, 0, 0]`.
    verts: [usize; 3],
    w: [f32; 3],
    /// The output face is wound opposite to its source.
    flipped: bool,
}

impl Spot {
    fn exact(&self) -> bool {
        self.w[0] == 1.0
    }
    fn dominant(&self) -> usize {
        let mut k = 0;
        for i in 1..3 {
            if self.w[i] > self.w[k] {
                k = i;
            }
        }
        self.verts[k]
    }
}

struct SourcePoly {
    start: usize,
    pos: Vec<Vec3>,
    tris: Vec<[usize; 3]>,
    normal: Vec3,
    /// Snap distance: a corner or edge closer than this counts as touched.
    eps: f32,
}

impl SourcePoly {
    fn new(src: &GeoDetail, prim: usize) -> Option<Self> {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *src.primitives.get(prim)?
        else {
            return None;
        };
        let start = vert_start as usize;
        let pos: Vec<Vec3> = (0..vert_count as usize)
            .map(|k| src.point_position(src.vertex_point_ref(start + k) as usize))
            .collect();
        if pos.len() < 3 {
            return None;
        }
        let normal = crate::sop_modeling::newell_pos(&pos);
        let local: Vec<u32> = (0..vert_count).collect();
        let tris = PolyMesh::ear_clip_polygon(&local, &pos, normal.normalize_or(Vec3::Y));
        let reach = pos.iter().map(|p| p.distance(pos[0])).fold(0.0, f32::max);
        Some(Self {
            start,
            pos,
            tris,
            normal,
            // The CSG kernel welds within 1e-5.
            eps: (reach * 1e-3).min(1e-5),
        })
    }

    fn locate(&self, p: Vec3, flipped: bool) -> Spot {
        let nearest = (0..self.pos.len())
            .min_by(|&a, &b| {
                let d = |k: usize| self.pos[k].distance_squared(p);
                d(a).total_cmp(&d(b))
            })
            .unwrap_or(0);
        let corner = Spot {
            verts: [self.start + nearest; 3],
            w: [1.0, 0.0, 0.0],
            flipped,
        };
        if self.pos[nearest].distance(p) <= self.eps {
            return corner;
        }
        // Triangle whose smallest barycentric weight is largest: contains p, or is closest to it.
        let mut best: Option<(f64, Spot)> = None;
        let p = p.as_dvec3();
        for t in &self.tris {
            let [a, b, c] = t.map(|k| self.pos[k].as_dvec3());
            let n = (b - a).cross(c - a);
            let area = n.length_squared();
            if area <= 1e-30 {
                continue;
            }
            let part = |u: DVec3, v: DVec3| (u - p).cross(v - p).dot(n) / area;
            let w = [part(b, c), part(c, a), part(a, b)];
            let low = w[0].min(w[1]).min(w[2]);
            if best.as_ref().is_none_or(|(l, _)| low > *l) {
                let c = w.map(|x| x.max(0.0));
                let sum = c[0] + c[1] + c[2];
                best = Some((
                    low,
                    Spot {
                        verts: t.map(|k| self.start + k),
                        w: c.map(|x| (x / sum) as f32),
                        flipped,
                    },
                ));
            }
        }
        best.map_or(corner, |(_, s)| s)
    }

    /// Source polygon edge that contains the segment `a..b`.
    fn edge_under(&self, src: &GeoDetail, a: Vec3, b: Vec3) -> impl Iterator<Item = [u32; 2]> {
        let n = self.pos.len();
        let on = |p: Vec3, u: Vec3, v: Vec3| {
            let d = v - u;
            let t = ((p - u).dot(d) / d.length_squared().max(1e-30)).clamp(0.0, 1.0);
            (u + d * t).distance(p) <= self.eps * 2.0
        };
        (0..n)
            .filter(|&k| {
                let (u, v) = (self.pos[k], self.pos[(k + 1) % n]);
                on(a, u, v) && on(b, u, v)
            })
            .map(|k| {
                canonical_edge(
                    src.vertex_point_ref(self.start + k),
                    src.vertex_point_ref(self.start + (k + 1) % n),
                )
            })
            .collect::<Vec<_>>()
            .into_iter()
    }
}

/// Writes `src` at the spot (element indices `idx`) into `dst[di]`.
fn write_spot(
    dst: &mut AttrColumn,
    di: usize,
    src: &AttrColumn,
    idx: [usize; 3],
    spot: &Spot,
    rule: AttrInterpRule,
    interner: &StringInterner,
) {
    let same = || {
        let v = idx.map(|i| src.get_value(i, interner));
        v[0] == v[1] && v[1] == v[2]
    };
    // Equal inputs are copied, so per-face constants and large integers never drift.
    if spot.exact() || same() {
        dst.copy_from(di, src, idx[0]);
    } else if let Some(v) = src.interpolate_barycentric(idx, spot.w, rule, interner) {
        dst.set_value(di, v);
    }
}

/// Normals and tangent frames turn with a flipped face.
fn turn(col: &mut AttrColumn, name: &str, i: usize) {
    match (name, col) {
        ("N", AttrColumn::Vec3(c)) => c.set(i, (-Vec3::from_array(c.get_or_default(i))).into()),
        ("tangent", AttrColumn::Vec4(c)) => {
            let [x, y, z, w] = c.get_or_default(i);
            c.set(i, [x, y, z, -w]);
        }
        _ => {}
    }
}

/// Copies the attribute columns of `src` that `out` lacks (or has with another type).
fn mirror_schema(out: &mut GeoDetail, src: &GeoDetail, domain: AttrDomain, authored: &[&str]) {
    let len = out.domain_len(domain);
    for (name, col) in src.domain_attrs(domain) {
        if authored.contains(&name.as_str()) {
            continue;
        }
        let known = out
            .domain_attrs(domain)
            .get(name)
            .is_some_and(|c| c.kind() == col.kind());
        if !known {
            out.domain_attrs_mut(domain)
                .insert(name.clone(), blank_like(col, len));
        }
        out.set_attr_interp_rule(domain, name, src.get_attr_interp_rule(domain, name));
    }
}

/// Copies detail attributes of `src` that `out` does not have. A `seed` still at its default
/// counts as missing, because every new geometry carries one.
pub fn carry_detail(out: &mut GeoDetail, src: &GeoDetail) {
    for (name, col) in &src.detail_attrs {
        let unset_seed = name == "seed"
            && out
                .detail_attrs
                .get(name)
                .is_some_and(|c| c.get_value(0, &out.interner) == Some(AttrValue::I32(0)));
        if out.detail_attrs.contains_key(name) && !unset_seed {
            continue;
        }
        let mut copy = import_column(col, &src.interner, &mut out.interner);
        copy.resize(out.detail_count);
        out.set_attr_interp_rule(
            AttrDomain::Detail,
            name,
            src.get_attr_interp_rule(AttrDomain::Detail, name),
        );
        out.detail_attrs.insert(name.clone(), copy);
    }
}

/// Carries every attribute and group of `src` onto freshly built polygons of `out`.
///
/// `sources[p]` names the source primitive of output primitive `p`; `None` marks new faces,
/// which keep what the operator wrote. `authored` lists attributes the operator owns.
/// `out` must not hold text attributes of its own yet.
///
/// Output points shared by several faces take point data from the first face by `side`
/// (primitives below `side.0` belong to side 0) among sides that have the attribute
/// (`side.1(side, name)`), preferring an exact source point within a side.
pub(crate) fn carry_from_prims(
    out: &mut GeoDetail,
    src: &GeoDetail,
    sources: &[Option<PrimSource>],
    authored: &[&str],
    side: (usize, &dyn Fn(usize, &str) -> bool),
) {
    let mut skip = vec!["P", "point_ref"];
    skip.extend_from_slice(authored);
    out.interner = src.interner.clone();
    for d in [AttrDomain::Point, AttrDomain::Vertex, AttrDomain::Primitive] {
        mirror_schema(out, src, d, &skip);
    }

    // ---- locate every output corner ----
    let mut polys: BTreeMap<u32, Option<SourcePoly>> = BTreeMap::new();
    let mut spots: Vec<Option<Spot>> = vec![None; out.vertex_count];
    let mut at_point: Vec<[Option<Spot>; 2]> = vec![[None; 2]; out.point_count];
    let want_edges = src.edge_groups.values().any(|g| g.count_ones() > 0);
    let mut edge_source: BTreeMap<[u32; 2], BTreeSet<[u32; 2]>> = BTreeMap::new();
    for (prim, source) in sources.iter().enumerate() {
        let (
            Some(source),
            Some(&GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            }),
        ) = (source, out.primitives.get(prim))
        else {
            continue;
        };
        let Some(poly) = polys
            .entry(source.prim)
            .or_insert_with(|| SourcePoly::new(src, source.prim as usize))
        else {
            continue;
        };
        let refs: Vec<u32> = (0..vert_count as usize)
            .map(|k| out.vertex_point_ref(vert_start as usize + k))
            .collect();
        let pos: Vec<Vec3> = refs
            .iter()
            .map(|&p| out.point_position(p as usize) - source.offset)
            .collect();
        let flipped = crate::sop_modeling::newell_pos(&pos).dot(poly.normal) < 0.0;
        let lane = usize::from(source.prim as usize >= side.0);
        for (k, &p) in pos.iter().enumerate() {
            let spot = poly.locate(p, flipped);
            spots[vert_start as usize + k] = Some(spot);
            let slot = &mut at_point[refs[k] as usize][lane];
            if slot.is_none_or(|s| spot.exact() && !s.exact()) {
                *slot = Some(spot);
            }
            if want_edges {
                let j = (k + 1) % pos.len();
                for e in poly.edge_under(src, p, pos[j]) {
                    edge_source
                        .entry(canonical_edge(refs[k], refs[j]))
                        .or_default()
                        .insert(e);
                }
            }
        }
    }

    // ---- vertex attributes ----
    for (name, col) in &src.vertex_attrs {
        if skip.contains(&name.as_str()) {
            continue;
        }
        let rule = src.get_attr_interp_rule(AttrDomain::Vertex, name);
        let Some(dst) = out.vertex_attrs.get_mut(name) else {
            continue;
        };
        for (v, spot) in spots.iter().enumerate() {
            let Some(spot) = spot else { continue };
            // An unset source normal must not replace the face normal.
            if let ("N", AttrColumn::Vec3(c)) = (name.as_str(), col)
                && Vec3::from_array(c.get_or_default(spot.dominant())) == Vec3::ZERO
            {
                continue;
            }
            write_spot(dst, v, col, spot.verts, spot, rule, &src.interner);
            if spot.flipped {
                turn(dst, name, v);
            }
        }
    }

    // ---- point attributes and groups ----
    let choose = |pt: usize, name: &str| -> Option<Spot> {
        let [a, b] = at_point[pt];
        match (a, b) {
            (Some(a), Some(b)) => Some(if side.1(0, name) || !side.1(1, name) {
                a
            } else {
                b
            }),
            (a, b) => a.or(b),
        }
    };
    for (name, col) in &src.point_attrs {
        if skip.contains(&name.as_str()) {
            continue;
        }
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        let Some(dst) = out.point_attrs.get_mut(name) else {
            continue;
        };
        for pt in 0..at_point.len() {
            let Some(spot) = choose(pt, name) else {
                continue;
            };
            let idx = spot.verts.map(|v| src.vertex_point_ref(v) as usize);
            write_spot(dst, pt, col, idx, &spot, rule, &src.interner);
            if spot.flipped {
                turn(dst, name, pt);
            }
        }
    }
    for (name, grp) in &src.point_groups {
        let mut g = GeoGroup::new(GroupDomain::Point, out.point_count);
        for (pt, lanes) in at_point.iter().enumerate() {
            if lanes
                .iter()
                .flatten()
                .any(|s| grp.contains(src.vertex_point_ref(s.dominant()) as usize))
            {
                g.set(pt, true);
            }
        }
        out.point_groups.insert(name.clone(), g);
    }

    // ---- primitive attributes and groups ----
    let prims = || {
        sources
            .iter()
            .enumerate()
            .filter_map(|(p, s)| s.map(|s| (p, s.prim as usize)))
    };
    for (name, col) in &src.prim_attrs {
        if skip.contains(&name.as_str()) {
            continue;
        }
        if let Some(dst) = out.prim_attrs.get_mut(name) {
            for (p, sp) in prims() {
                dst.copy_from(p, col, sp);
            }
        }
    }
    for (name, grp) in &src.prim_groups {
        let mut g = GeoGroup::new(GroupDomain::Prim, out.prim_count);
        for (p, sp) in prims() {
            if grp.contains(sp) {
                g.set(p, true);
            }
        }
        out.prim_groups.insert(name.clone(), g);
    }

    // ---- edge groups ----
    out.rebuild_edge_table();
    for (name, grp) in &src.edge_groups {
        let tagged: BTreeSet<[u32; 2]> = grp
            .iter_set_bits()
            .filter_map(|i| src.edge_table.get(i))
            .map(|e| canonical_edge(e[0], e[1]))
            .collect();
        let mut g = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
        for (e, from) in &edge_source {
            if let Some(&i) = out.edge_index_map.get(e)
                && from.iter().any(|s| tagged.contains(s))
            {
                g.set(i, true);
            }
        }
        out.edge_groups.insert(name.clone(), g);
    }
    carry_detail(out, src);
}
