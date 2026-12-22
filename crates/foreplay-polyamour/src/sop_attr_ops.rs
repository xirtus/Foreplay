// SPDX-License-Identifier: MPL-2.0
//! Moving attributes and groups between element classes and between geometries
//! (`foreplay-polyamour::sop_attr_ops`): promote, surface transfer, group conversion.
//!
//! A request that would do nothing (missing name, wrong type) is an error that names the
//! available choices, never a silent pass-through.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_carry::import_column;
use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoGroup, GeoPrimKind,
    GroupDomain, PagedColumn,
};
use crate::sop_kit::{
    Hit, OpError, PointCloud, Sets, Surface, attr, bad_param, classes, edge_uses, finite, group,
    is_pattern, matches_any, point_refs, positions, prim_range,
};
use bevy_math::{Quat, Vec3, Vec4};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

// ---------------------------------------------------------------------------------------------
// Promote
// ---------------------------------------------------------------------------------------------

/// How the source values of one target combine. Vectors combine per component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromoteMethod {
    Min,
    Max,
    /// Integers round to the nearest, ties to even; normals and quaternions stay unit length.
    #[default]
    Mean,
    /// Most common value; ties give the smallest.
    Mode,
    /// Middle value; an even count gives the upper of the middle two.
    Median,
    Sum,
    SumOfSquares,
    RootMeanSquare,
    First,
    Last,
    /// All values in element order, as a JSON list in a text attribute.
    Array,
    /// The distinct values in ascending order, as a JSON list in a text attribute.
    Unique,
}

/// Parameters of [`promote`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromoteParams {
    pub attr: String,
    pub from: AttrDomain,
    pub to: AttrDomain,
    pub method: PromoteMethod,
    /// Combine over all source elements with the same value of this attribute; every target
    /// element gets the result of its own piece. The attribute may live on any class.
    pub piece_attr: Option<String>,
    /// Output name (default: unchanged).
    pub new_name: Option<String>,
    /// Remove the source attribute.
    pub delete_source: bool,
    /// Also write the source element that gave the result (`Min`, `Max`, `First`, `Last`).
    pub index_attr: Option<String>,
}

impl Default for PromoteParams {
    fn default() -> Self {
        Self {
            attr: "field".into(),
            from: AttrDomain::Point,
            to: AttrDomain::Primitive,
            method: PromoteMethod::Mean,
            piece_attr: None,
            new_name: None,
            delete_source: false,
            index_attr: None,
        }
    }
}

/// What [`promote`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromoteReport {
    pub targets: usize,
    /// Targets without any source element (loose points, packed items); they get the default.
    pub empty_targets: usize,
    /// Results that did not fit the integer type and were clamped.
    pub clamped: usize,
    pub pieces: usize,
}

/// `lists[start[i]..start[i + 1]]`: source elements of target `i`, ascending, no repeats.
struct Relation {
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Relation {
    fn of(&self, i: usize) -> &[u32] {
        &self.items[self.start[i] as usize..self.start[i + 1] as usize]
    }

    /// Builds the lists from `(target, source)` pairs given in ascending source order.
    fn from_pairs(targets: usize, pairs: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut start = vec![0u32; targets + 1];
        for (t, _) in pairs.clone() {
            start[t as usize + 1] += 1;
        }
        for i in 0..targets {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; start[targets] as usize];
        for (t, s) in pairs {
            items[fill[t as usize] as usize] = s;
            fill[t as usize] += 1;
        }
        Self { start, items }
    }

    /// Sorts each list and drops repeats.
    fn unique(mut self) -> Self {
        let mut write = 0usize;
        let mut from = 0usize;
        for t in 0..self.start.len() - 1 {
            let end = self.start[t + 1] as usize;
            self.items[from..end].sort_unstable();
            let first = write;
            for k in from..end {
                if write == first || self.items[write - 1] != self.items[k] {
                    self.items[write] = self.items[k];
                    write += 1;
                }
            }
            from = end;
            self.start[t + 1] = write as u32;
        }
        self.items.truncate(write);
        self
    }

    fn new(geo: &GeoDetail, from: AttrDomain, to: AttrDomain) -> Self {
        use AttrDomain::{Detail, Point, Primitive, Vertex};
        let refs = point_refs(geo);
        let n = geo.domain_len(to);
        let owner = || {
            let mut o = vec![u32::MAX; geo.vertex_count];
            for (p, kind) in geo.primitives.iter().enumerate() {
                for v in prim_range(kind) {
                    if let Some(o) = o.get_mut(v) {
                        *o = p as u32;
                    }
                }
            }
            o
        };
        let points = geo.point_count as u32;
        match (from, to) {
            _ if from == to => Self::from_pairs(n, (0..n as u32).map(|i| (i, i))),
            (_, Detail) => {
                let m = geo.domain_len(from) as u32;
                Self::from_pairs(
                    n,
                    (0..n.min(1) as u32).flat_map(|t| (0..m).map(move |i| (t, i))),
                )
            }
            (Detail, _) => {
                let some = geo.detail_count > 0;
                Self::from_pairs(n, (0..n as u32).filter(move |_| some).map(|i| (i, 0)))
            }
            (Vertex, Point) => Self::from_pairs(
                n,
                refs.iter()
                    .enumerate()
                    .filter(|(_, p)| **p < points)
                    .map(|(v, &p)| (p, v as u32)),
            ),
            (Primitive, Point) => {
                let own = owner();
                Self::from_pairs(
                    n,
                    refs.iter()
                        .zip(&own)
                        .filter(|(p, o)| **p < points && **o != u32::MAX)
                        .map(|(&p, &o)| (p, o)),
                )
                .unique()
            }
            (Point, Vertex) => Self::from_pairs(
                n,
                refs.iter()
                    .enumerate()
                    .filter(|(_, p)| **p < points)
                    .map(|(v, &p)| (v as u32, p)),
            ),
            (Primitive, Vertex) => {
                let own = owner();
                Self::from_pairs(
                    n,
                    own.iter()
                        .enumerate()
                        .filter(|(_, o)| **o != u32::MAX)
                        .map(|(v, &o)| (v as u32, o)),
                )
            }
            (Vertex, Primitive) => {
                let own = owner();
                Self::from_pairs(
                    n,
                    own.iter()
                        .enumerate()
                        .filter(|(_, o)| **o != u32::MAX)
                        .map(|(v, &o)| (o, v as u32)),
                )
            }
            (Point, Primitive) => {
                let own = owner();
                Self::from_pairs(
                    n,
                    refs.iter()
                        .zip(&own)
                        .filter(|(p, o)| **p < points && **o != u32::MAX)
                        .map(|(&p, &o)| (o, p)),
                )
                .unique()
            }
            _ => Self::from_pairs(n, std::iter::empty()),
        }
    }
}

/// Piece number of every element of `domain`. The attribute is read from that class, or taken
/// from the first incident element of the class that has it.
fn pieces_on(
    geo: &GeoDetail,
    domain: AttrDomain,
    name: &str,
) -> Result<(Vec<Option<u32>>, usize), OpError> {
    let holder = std::iter::once(domain)
        .chain([AttrDomain::Primitive, AttrDomain::Point, AttrDomain::Vertex])
        .find(|d| geo.domain_attrs(*d).contains_key(name));
    let Some(holder) = holder else {
        return attr(geo, domain, name).map(|_| (Vec::new(), 0));
    };
    let (ids, keys) = classes(geo, &geo.domain_attrs(holder)[name], geo.domain_len(holder));
    let rel = Relation::new(geo, holder, domain);
    Ok((
        (0..geo.domain_len(domain))
            .map(|i| rel.of(i).first().map(|&s| ids[s as usize]))
            .collect(),
        keys.len(),
    ))
}

/// `N` floats per element, plus how to get back to the column type.
trait Lanes: Copy + Send + Sync + PartialEq + Default {
    const N: usize;
    fn get(&self, k: usize) -> f64;
    /// Writes component `k`; returns false when the value was clamped.
    fn put(&mut self, k: usize, v: f64) -> bool;
}

impl Lanes for f32 {
    const N: usize = 1;
    fn get(&self, _: usize) -> f64 {
        f64::from(*self)
    }
    fn put(&mut self, _: usize, v: f64) -> bool {
        *self = v as f32;
        true
    }
}

macro_rules! int_lanes {
    ($t:ty) => {
        impl Lanes for $t {
            const N: usize = 1;
            fn get(&self, _: usize) -> f64 {
                f64::from(*self)
            }
            fn put(&mut self, _: usize, v: f64) -> bool {
                let r = v.round_ties_even();
                *self = r as $t;
                f64::from(*self) == r
            }
        }
    };
}
int_lanes!(i32);
int_lanes!(u32);

macro_rules! arr_lanes {
    ($n:literal) => {
        impl Lanes for [f32; $n] {
            const N: usize = $n;
            fn get(&self, k: usize) -> f64 {
                f64::from(self[k])
            }
            fn put(&mut self, k: usize, v: f64) -> bool {
                self[k] = v as f32;
                true
            }
        }
    };
}
arr_lanes!(2);
arr_lanes!(3);
arr_lanes!(4);

/// Combines `src[idx]`; returns the value, the winning element and the clamp flag.
fn reduce<T: Lanes>(src: &[T], idx: &[u32], method: PromoteMethod) -> (T, u32, bool) {
    use PromoteMethod as M;
    let mut out = T::default();
    let mut from = u32::MAX;
    let mut exact = true;
    if idx.is_empty() {
        return (out, from, false);
    }
    match method {
        M::First | M::Last => {
            from = if method == M::First {
                idx[0]
            } else {
                idx[idx.len() - 1]
            };
            return (src[from as usize], from, false);
        }
        _ => {}
    }
    let mut sorted: Vec<f64> = Vec::new();
    for k in 0..T::N {
        let get = |i: &u32| src[*i as usize].get(k);
        let n = idx.len() as f64;
        let v = match method {
            M::Min | M::Max => {
                let sign = if method == M::Min { 1.0 } else { -1.0 };
                let mut best = f64::INFINITY;
                let mut at = idx[0];
                for i in idx {
                    let v = get(i) * sign;
                    if v < best {
                        best = v;
                        at = *i;
                    }
                }
                if k == 0 {
                    from = at;
                }
                get(&at)
            }
            M::Mean => idx.iter().map(get).sum::<f64>() / n,
            M::Sum => idx.iter().map(get).sum::<f64>(),
            M::SumOfSquares => idx.iter().map(|i| get(i).powi(2)).sum::<f64>(),
            M::RootMeanSquare => (idx.iter().map(|i| get(i).powi(2)).sum::<f64>() / n).sqrt(),
            M::Mode | M::Median => {
                sorted.clear();
                sorted.extend(idx.iter().map(get));
                sorted.sort_unstable_by(f64::total_cmp);
                if method == M::Median {
                    sorted[sorted.len() / 2]
                } else {
                    let (mut best, mut count) = (sorted[0], 0);
                    let mut i = 0;
                    while i < sorted.len() {
                        let mut j = i + 1;
                        while j < sorted.len() && sorted[j] == sorted[i] {
                            j += 1;
                        }
                        if j - i > count {
                            (best, count) = (sorted[i], j - i);
                        }
                        i = j;
                    }
                    best
                }
            }
            M::First | M::Last | M::Array | M::Unique => 0.0,
        };
        exact &= out.put(k, v);
    }
    (out, from, !exact)
}

fn json_number(col: &AttrColumn, v: f64) -> String {
    match col.kind() {
        AttrType::I32 | AttrType::U32 => format!("{v:.0}"),
        _ if v.is_finite() => (v as f32).to_string(),
        _ => "null".into(),
    }
}

/// Combines an attribute of one class into another class of the same geometry.
pub fn promote(geo: &mut GeoDetail, params: &PromoteParams) -> Result<PromoteReport, OpError> {
    use PromoteMethod as M;
    let src = attr(geo, params.from, &params.attr)?.clone();
    let name = params.new_name.clone().unwrap_or(params.attr.clone());
    if name.is_empty() {
        return Err(bad_param(
            "new_name",
            "it is empty",
            "give a name or leave it out",
        ));
    }
    if params.to == AttrDomain::Vertex && name == "point_ref" {
        return Err(bad_param(
            "new_name",
            "'point_ref' is the topology",
            "choose another name",
        ));
    }
    if params.from == params.to && params.piece_attr.is_none() && name == params.attr {
        return Err(bad_param(
            "to",
            "source and target class are the same, so nothing would change",
            "pick another class, a piece_attr, or a new_name to make a copy",
        ));
    }
    let wrong = |what: &str, fix: &str| OpError::WrongType {
        name: params.attr.clone(),
        found: src.kind(),
        what: what.into(),
        fix: fix.into(),
    };
    let rule = geo.get_attr_interp_rule(params.from, &params.attr);
    let picks = matches!(params.method, M::First | M::Last);
    match src.kind() {
        AttrType::InternedStr
            if matches!(
                params.method,
                M::Mean | M::Sum | M::SumOfSquares | M::RootMeanSquare
            ) =>
        {
            return Err(wrong(
                &format!("{:?}", params.method),
                "text has no arithmetic; use Mode, Min, Max, First, Last, Array or Unique",
            ));
        }
        AttrType::Quat if !picks && params.method != M::Mean => {
            return Err(wrong(
                &format!("{:?}", params.method),
                "rotations combine with Mean, First or Last",
            ));
        }
        AttrType::Mat4 if !picks => {
            return Err(wrong(&format!("{:?}", params.method), "use First or Last"));
        }
        _ => {}
    }
    if params.index_attr.is_some() && !(picks || matches!(params.method, M::Min | M::Max)) {
        return Err(bad_param(
            "index_attr",
            format!("{:?} has no single source element", params.method),
            "use it with Min, Max, First or Last",
        ));
    }

    // Lists of source elements, and which list each target reads.
    let targets = geo.domain_len(params.to);
    let mut report = PromoteReport {
        targets,
        ..Default::default()
    };
    let (rel, list_of): (Relation, Vec<Option<u32>>) = match &params.piece_attr {
        None => (
            Relation::new(geo, params.from, params.to),
            (0..targets as u32).map(Some).collect(),
        ),
        Some(piece) => {
            if params.to == AttrDomain::Detail || params.from == AttrDomain::Detail {
                return Err(bad_param(
                    "piece_attr",
                    "the detail class has one element, not one per piece",
                    "promote to points or primitives, or leave piece_attr out",
                ));
            }
            let (from, count) = pieces_on(geo, params.from, piece)?;
            let (to, _) = pieces_on(geo, params.to, piece)?;
            report.pieces = count;
            let pairs = from
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.map(|p| (p, i as u32)));
            (Relation::from_pairs(count, pairs), to)
        }
    };
    let lists = rel.start.len() - 1;
    let filled = |l: Option<u32>| l.is_some_and(|l| !rel.of(l as usize).is_empty());
    report.empty_targets = list_of.iter().filter(|l| !filled(**l)).count();

    let mut winners: Vec<u32> = Vec::new();
    macro_rules! run {
        ($v:ident, $c:expr, $fix:expr) => {{
            let flat = $c.to_vec();
            let vals: Vec<_> = (0..lists)
                .into_par_iter()
                .with_min_len(1024)
                .map(|l| {
                    let (v, from, clamped) = reduce(&flat, rel.of(l), params.method);
                    ($fix(v, &flat, rel.of(l)), from, clamped)
                })
                .collect();
            report.clamped = vals.iter().filter(|v| v.2).count();
            winners = vals.iter().map(|v| v.1).collect();
            let d = $c.default_value;
            let out: Vec<_> = list_of
                .iter()
                .map(|&l| {
                    if filled(l) {
                        vals[l.unwrap_or(0) as usize].0
                    } else {
                        d
                    }
                })
                .collect();
            AttrColumn::$v(PagedColumn::from_vec(out, d))
        }};
    }
    macro_rules! plain {
        ($t:ty) => {
            |v: $t, _: &[$t], _: &[u32]| v
        };
    }
    let mean = params.method == M::Mean;
    let unit_normal = mean && rule == AttrInterpRule::RecomputeNormal;
    let out = if matches!(params.method, M::Array | M::Unique)
        || src.kind() == AttrType::InternedStr
    {
        // Text results.
        let lanes = |i: u32| -> String {
            let arr = |v: &[f32]| {
                let v: Vec<String> = v.iter().map(|x| json_number(&src, f64::from(*x))).collect();
                format!("[{}]", v.join(","))
            };
            match src.get_value(i as usize, &geo.interner) {
                Some(AttrValue::F32(v)) => json_number(&src, v.into()),
                Some(AttrValue::I32(v)) => v.to_string(),
                Some(AttrValue::U32(v)) => v.to_string(),
                Some(AttrValue::Vec2(v)) => arr(&v),
                Some(AttrValue::Vec3(v)) => arr(&v),
                Some(AttrValue::Vec4(v) | AttrValue::Quat(v)) => arr(&v),
                Some(AttrValue::Mat4(v)) => arr(&v),
                Some(AttrValue::InternedStr(_, s)) => serde_json::to_string(&s).unwrap_or_default(),
                None => "null".into(),
            }
        };
        let (ids, _) = classes(geo, &src, geo.domain_len(params.from));
        let text_of = |i: u32| match src.get_value(i as usize, &geo.interner) {
            Some(AttrValue::InternedStr(_, s)) => s,
            _ => String::new(),
        };
        let mut texts = Vec::with_capacity(lists);
        for l in 0..lists {
            let idx = rel.of(l);
            // Lowest element per rank, in ascending value order.
            let mut ranks: BTreeMap<u32, (usize, u32)> = BTreeMap::new();
            for &i in idx {
                ranks.entry(ids[i as usize]).or_insert((0, i)).0 += 1;
            }
            let join = |v: Vec<String>| format!("[{}]", v.join(","));
            let mut best = |i: Option<u32>| {
                winners.push(i.unwrap_or(u32::MAX));
                i.map(text_of).unwrap_or_default()
            };
            texts.push(match params.method {
                M::Array => join(idx.iter().map(|&i| lanes(i)).collect()),
                M::Unique => {
                    let float = matches!(src.kind(), AttrType::F32);
                    let mut firsts: Vec<u32> = ranks.values().map(|v| v.1).collect();
                    if float {
                        // Ranks order floats by bits; lists read best in numeric order.
                        let v = |i: &u32| crate::sop_kit::number(&src, *i as usize).unwrap_or(0.0);
                        firsts.sort_by(|a, b| v(a).total_cmp(&v(b)));
                    }
                    join(firsts.into_iter().map(lanes).collect())
                }
                M::Min => best(ranks.values().next().map(|v| v.1)),
                M::Max => best(ranks.values().next_back().map(|v| v.1)),
                M::First => best(idx.first().copied()),
                M::Last => best(idx.last().copied()),
                M::Median => {
                    let mut left = idx.len() / 2;
                    let mid = ranks.values().find(|(n, _)| {
                        let hit = left < *n;
                        left = left.saturating_sub(*n);
                        hit
                    });
                    best(mid.map(|v| v.1))
                }
                _ => {
                    let top = ranks.values().map(|v| v.0).max().unwrap_or(0);
                    best(ranks.values().find(|v| v.0 == top).map(|v| v.1))
                }
            });
        }
        let ids: Vec<u32> = texts.iter().map(|t| geo.interner.intern(t)).collect();
        let out = list_of
            .iter()
            .map(|&l| {
                if filled(l) {
                    ids[l.unwrap_or(0) as usize]
                } else {
                    0
                }
            })
            .collect();
        AttrColumn::InternedStr(PagedColumn::from_vec(out, 0))
    } else {
        match &src {
            AttrColumn::F32(c) => run!(F32, c, plain!(f32)),
            AttrColumn::I32(c) => run!(I32, c, plain!(i32)),
            AttrColumn::U32(c) => run!(U32, c, plain!(u32)),
            AttrColumn::Vec2(c) => run!(Vec2, c, plain!([f32; 2])),
            AttrColumn::Vec3(c) => run!(Vec3, c, |v: [f32; 3], _: &[_], _: &[u32]| {
                if unit_normal {
                    Vec3::from_array(v).normalize_or_zero().to_array()
                } else {
                    v
                }
            }),
            AttrColumn::Vec4(c) => run!(Vec4, c, |v: [f32; 4], _: &[_], _: &[u32]| {
                if unit_normal {
                    // Tangent frame: unit direction plus a handedness sign.
                    let d = Vec4::from_array(v);
                    let sign = if d.w < 0.0 { -1.0 } else { 1.0 };
                    d.truncate().normalize_or_zero().extend(sign).to_array()
                } else {
                    v
                }
            }),
            AttrColumn::Quat(c) => run!(Quat, c, |v, all: &[[f32; 4]], idx: &[u32]| {
                if !mean || idx.is_empty() {
                    return v;
                }
                let first = Quat::from_array(all[idx[0] as usize]);
                let sum = idx.iter().fold(Vec4::ZERO, |s, &i| {
                    let q = Quat::from_array(all[i as usize]);
                    s + Vec4::from(if q.dot(first) < 0.0 { -q } else { q })
                });
                sum.normalize_or(Vec4::W).to_array()
            }),
            AttrColumn::Mat4(c) => {
                let flat = c.to_vec();
                winners = (0..lists)
                    .map(|l| {
                        let idx = rel.of(l);
                        let e = if params.method == M::First {
                            idx.first()
                        } else {
                            idx.last()
                        };
                        e.copied().unwrap_or(u32::MAX)
                    })
                    .collect();
                let d = c.default_value;
                let pick = |l: Option<u32>| flat.get(winners[l? as usize] as usize).copied();
                let out = list_of.iter().map(|&l| pick(l).unwrap_or(d)).collect();
                AttrColumn::Mat4(PagedColumn::from_vec(out, d))
            }
            AttrColumn::InternedStr(_) => src.clone(),
        }
    };

    if let Some(index) = &params.index_attr {
        let out = list_of
            .iter()
            .map(|&l| {
                if filled(l) {
                    winners[l.unwrap_or(0) as usize] as i32
                } else {
                    -1
                }
            })
            .collect();
        geo.domain_attrs_mut(params.to).insert(
            index.clone(),
            AttrColumn::I32(PagedColumn::from_vec(out, -1)),
        );
        geo.set_attr_interp_rule(params.to, index, AttrInterpRule::CopyParent);
    }
    let kept = if out.kind() == src.kind() {
        rule
    } else {
        AttrInterpRule::CopyParent
    };
    if params.delete_source {
        let core = matches!(
            (params.from, params.attr.as_str()),
            (AttrDomain::Point, "P") | (AttrDomain::Vertex, "point_ref")
        );
        if core {
            return Err(bad_param(
                "delete_source",
                format!("'{}' cannot be deleted", params.attr),
                "leave delete_source off",
            ));
        }
        geo.domain_attrs_mut(params.from).remove(&params.attr);
    }
    geo.domain_attrs_mut(params.to).insert(name.clone(), out);
    geo.set_attr_interp_rule(params.to, &name, kept);
    Ok(report)
}

// ---------------------------------------------------------------------------------------------
// Transfer
// ---------------------------------------------------------------------------------------------

/// Parameters of [`surface_transfer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SurfaceTransferParams {
    /// Attribute name patterns per class: `*` and `?` match text, `^name` excludes. `P` and
    /// the topology only move when named exactly.
    pub point_attrs: Vec<String>,
    pub vertex_attrs: Vec<String>,
    pub prim_attrs: Vec<String>,
    pub detail_attrs: Vec<String>,
    pub point_groups: Vec<String>,
    pub prim_groups: Vec<String>,
    /// Full strength up to this distance (`None`: no limit).
    pub distance: Option<f32>,
    /// Width over which the transfer fades back to the existing value beyond `distance`.
    pub fade: f32,
    /// Vertex attribute whose seams divide the source into islands. All corners of a target
    /// face read one island, so no face spans two.
    pub island_attr: Option<String>,
}

impl Default for SurfaceTransferParams {
    fn default() -> Self {
        Self {
            point_attrs: vec!["*".into()],
            vertex_attrs: vec![],
            prim_attrs: vec![],
            detail_attrs: vec![],
            point_groups: vec![],
            prim_groups: vec![],
            distance: None,
            fade: 0.0,
            island_attr: Some("uv0".into()),
        }
    }
}

/// What a transfer did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TransferReport {
    /// `Class.name` of everything written.
    pub written: Vec<String>,
    /// Target elements that received values, faded ones included.
    pub reached: usize,
    /// Target elements beyond the distance limit, or without a usable position.
    pub out_of_reach: usize,
    pub max_distance: f32,
}

/// Names of `cols` selected by `patterns`; a plain name that is missing is an error.
fn select(
    geo: &GeoDetail,
    domain: AttrDomain,
    patterns: &[String],
) -> Result<Vec<String>, OpError> {
    for p in patterns.iter().filter(|p| !is_pattern(p)) {
        attr(geo, domain, p)?;
    }
    Ok(geo
        .domain_attrs(domain)
        .keys()
        .filter(|n| {
            let core = matches!(
                (domain, n.as_str()),
                (AttrDomain::Point, "P") | (AttrDomain::Vertex, "point_ref")
            );
            if core {
                domain == AttrDomain::Point && patterns.contains(n)
            } else {
                matches_any(patterns, n)
            }
        })
        .cloned()
        .collect())
}

/// Island number per corner: corners join when they agree in position and in `attr_name`.
/// Working by position keeps islands whole on meshes whose points are not shared.
fn islands(geo: &GeoDetail, attr_name: Option<&str>) -> Vec<u32> {
    let pos = positions(geo);
    let refs = point_refs(geo);
    let uv = match attr_name.and_then(|n| geo.vertex_attrs.get(n)) {
        Some(AttrColumn::Vec2(c)) => c.to_vec(),
        _ => vec![[0.0; 2]; geo.vertex_count],
    };
    let mut sets = Sets::new(geo.vertex_count);
    // Corners of one face belong together.
    for kind in &geo.primitives {
        let r = prim_range(kind);
        for v in r.clone().skip(1) {
            sets.join(r.start as u32, v as u32);
        }
    }
    // Faces join over a shared edge whose two ends agree.
    type End = ([u32; 3], [i64; 2]);
    let end = |v: usize| -> End {
        let p = pos.get(refs[v] as usize).copied().unwrap_or(Vec3::NAN);
        (
            (p + Vec3::ZERO).to_array().map(f32::to_bits),
            uv[v].map(|x| (f64::from(x) * 1e5).round() as i64),
        )
    };
    let mut seen: HashMap<(End, End), u32> = HashMap::new();
    for kind in &geo.primitives {
        if !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let r = prim_range(kind);
        for v in r.clone() {
            let w = if v + 1 == r.end { r.start } else { v + 1 };
            let (a, b) = (end(v), end(w));
            let key = if a <= b { (a, b) } else { (b, a) };
            match seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => sets.join(*e.get(), v as u32),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(v as u32);
                }
            }
        }
    }
    (0..geo.vertex_count as u32).map(|v| sets.find(v)).collect()
}

/// Mixes `new` over `old` by weight `w`; types that cannot blend switch at one half.
fn fade_value(old: Option<AttrValue>, new: AttrValue, w: f32) -> AttrValue {
    use AttrValue as V;
    if w >= 1.0 {
        return new;
    }
    let mix = |a: f32, b: f32| a + (b - a) * w;
    match (old, new) {
        (Some(V::F32(a)), V::F32(b)) => V::F32(mix(a, b)),
        (Some(V::Vec2(a)), V::Vec2(b)) => V::Vec2(std::array::from_fn(|k| mix(a[k], b[k]))),
        (Some(V::Vec3(a)), V::Vec3(b)) => V::Vec3(std::array::from_fn(|k| mix(a[k], b[k]))),
        (Some(V::Vec4(a)), V::Vec4(b)) => V::Vec4(std::array::from_fn(|k| mix(a[k], b[k]))),
        (Some(V::Quat(a)), V::Quat(b)) => {
            V::Quat(Quat::from_array(a).slerp(Quat::from_array(b), w).to_array())
        }
        (Some(old), new) => {
            if w >= 0.5 {
                new
            } else {
                old
            }
        }
        (None, new) => new,
    }
}

/// Copies attributes and groups of `src` onto `dst` from the closest point of its surface.
///
/// Points read the closest surface point (the closest source point when the source has no
/// polygons). Corners read the closest point on one island per target face. Primitives read
/// the face closest to their centre. Detail attributes are copied.
pub fn surface_transfer(
    dst: &mut GeoDetail,
    src: &GeoDetail,
    params: &SurfaceTransferParams,
) -> Result<TransferReport, OpError> {
    use AttrDomain::{Detail, Point, Primitive, Vertex};
    if let Some(d) = params.distance
        && !(d >= 0.0)
    {
        return Err(bad_param(
            "distance",
            format!("{d} is not >= 0"),
            "use None for no limit",
        ));
    }
    if !(params.fade >= 0.0) || params.fade.is_infinite() {
        return Err(bad_param(
            "fade",
            format!("{} is not >= 0", params.fade),
            "use 0 for a sharp end",
        ));
    }
    let lists = [
        (Point, select(src, Point, &params.point_attrs)?),
        (Vertex, select(src, Vertex, &params.vertex_attrs)?),
        (Primitive, select(src, Primitive, &params.prim_attrs)?),
        (Detail, select(src, Detail, &params.detail_attrs)?),
    ];
    let groups = |domain: GroupDomain, pats: &[String]| -> Result<Vec<String>, OpError> {
        for p in pats.iter().filter(|p| !is_pattern(p)) {
            group(src, domain, p)?;
        }
        let map = if domain == GroupDomain::Point {
            &src.point_groups
        } else {
            &src.prim_groups
        };
        Ok(map
            .keys()
            .filter(|n| matches_any(pats, n))
            .cloned()
            .collect())
    };
    let point_groups = groups(GroupDomain::Point, &params.point_groups)?;
    let prim_groups = groups(GroupDomain::Prim, &params.prim_groups)?;
    if lists.iter().all(|l| l.1.is_empty()) && point_groups.is_empty() && prim_groups.is_empty() {
        let have: Vec<String> = [Point, Vertex, Primitive, Detail]
            .iter()
            .map(|d| {
                let n: Vec<&str> = src.domain_attrs(*d).keys().map(String::as_str).collect();
                format!("{d:?}: {}", n.join(" "))
            })
            .collect();
        return Err(bad_param(
            "attribute patterns",
            "they select nothing on the source, so nothing would be transferred",
            format!("name one of its attributes ({})", have.join("; ")),
        ));
    }
    if src.point_count == 0 && lists[..3].iter().any(|l| !l.1.is_empty()) {
        return Err(OpError::BadInput {
            port: 1,
            why: "the source has no points".into(),
            fix: "wire geometry with points, or transfer detail attributes only".into(),
        });
    }

    let mut clock = crate::phase_clock::Phases::start("transfer");
    let mut report = TransferReport::default();
    let mut surface = Surface::new(src, |_| true);
    clock.lap("triangles");
    surface.index();
    clock.lap("tree");
    if surface.is_empty()
        && !(lists[1].1.is_empty() && lists[2].1.is_empty() && prim_groups.is_empty())
    {
        return Err(OpError::BadInput {
            port: 1,
            why: "vertex and primitive data need polygons on the source".into(),
            fix: "convert it to polygons, or transfer point attributes".into(),
        });
    }
    let src_refs = point_refs(src);
    let dst_pos = positions(dst);
    let dst_refs = point_refs(dst);
    let limit = params.distance.unwrap_or(f32::INFINITY);
    let strength = |d: f32| -> f32 {
        if d <= limit {
            1.0
        } else if d < limit + params.fade {
            1.0 - (d - limit) / params.fade
        } else {
            0.0
        }
    };
    /// Source elements, weights and strength for one target element.
    type Sample = Option<([usize; 3], [f32; 3], f32)>;
    let write = |dst: &mut GeoDetail,
                 domain: AttrDomain,
                 names: &[String],
                 samples: &[Sample],
                 report: &mut TransferReport| {
        for name in names {
            let col = &src.domain_attrs(domain)[name];
            let col = import_column(col, &src.interner, &mut dst.interner);
            let rule = src.get_attr_interp_rule(domain, name);
            let clash = dst
                .domain_attrs(domain)
                .get(name)
                .is_some_and(|c| c.kind() != col.kind());
            if clash {
                dst.domain_attrs_mut(domain).remove(name);
            }
            dst.ensure_attr(domain, name, col.kind(), rule);
            let interner = &dst.interner;
            let old = &dst.domain_attrs(domain)[name];
            let value = |i: usize| {
                let (idx, w, k) = samples[i]?;
                let v = if w[0] == 1.0 {
                    col.get_value(idx[0], interner)?
                } else {
                    col.interpolate_barycentric(idx, w, rule, interner)?
                };
                if k >= 1.0 {
                    return Some(v);
                }
                Some(fade_value(old.get_value(i, interner), v, k))
            };
            let mut new = old.clone();
            new.fill_values(samples.len(), value);
            dst.domain_attrs_mut(domain).insert(name.clone(), new);
            report.written.push(format!("{domain:?}.{name}"));
        }
    };
    let tally = |samples: &[Sample], far: f32, report: &mut TransferReport| {
        let hit = samples.iter().flatten().count();
        report.reached += hit;
        report.out_of_reach += samples.len() - hit;
        report.max_distance = report.max_distance.max(far);
    };
    let furthest = |a: f32, b: f32| a.max(b);

    if !lists[0].1.is_empty() || !point_groups.is_empty() {
        let cloud = surface.is_empty().then(|| PointCloud::new(positions(src)));
        let hits = if cloud.is_some() {
            Vec::new()
        } else {
            surface.closest_all(&dst_pos, |_, _| true)
        };
        let found: Vec<(Sample, f32)> = dst_pos
            .par_iter()
            .with_min_len(512)
            .enumerate()
            .map(|(i, &p)| {
                let (idx, w, d) = if let Some(cloud) = &cloud {
                    let Some((i, d2)) = cloud.closest(p) else {
                        return (None, 0.0);
                    };
                    ([i as usize; 3], [1.0, 0.0, 0.0], d2.sqrt())
                } else {
                    let Some(h) = &hits[i] else {
                        return (None, 0.0);
                    };
                    let v = surface.verts[h.tri as usize];
                    (
                        v.map(|v| src_refs[v as usize] as usize),
                        h.bary,
                        h.d2.sqrt(),
                    )
                };
                let k = strength(d);
                (
                    (k > 0.0).then_some((idx, w, k)),
                    if k > 0.0 { d } else { 0.0 },
                )
            })
            .collect();
        clock.lap("search");
        let far = found.iter().map(|f| f.1).fold(0.0, furthest);
        let samples: Vec<Sample> = found.into_iter().map(|f| f.0).collect();
        tally(&samples, far, &mut report);
        write(dst, Point, &lists[0].1, &samples, &mut report);
        clock.lap("write");
        for name in &point_groups {
            let g = &src.point_groups[name];
            for (i, s) in samples.iter().enumerate() {
                if let Some((idx, w, k)) = s
                    && *k >= 0.5
                {
                    let share: f32 = (0..3).filter(|&j| g.contains(idx[j])).map(|j| w[j]).sum();
                    dst.set_group_member(GroupDomain::Point, name, i, share >= 0.5);
                }
            }
            report.written.push(format!("Point group {name}"));
        }
    }

    let centres: Vec<Option<Hit>> =
        if lists[1].1.is_empty() && lists[2].1.is_empty() && prim_groups.is_empty() {
            Vec::new()
        } else {
            // Primitives without corners have no centre, and NaN finds nothing.
            let middle: Vec<Vec3> = dst
                .primitives
                .par_iter()
                .with_min_len(2048)
                .map(|kind| {
                    let r = prim_range(kind);
                    if r.is_empty() {
                        return Vec3::NAN;
                    }
                    let n = r.len() as f32;
                    r.map(|v| dst_pos[dst_refs[v] as usize]).sum::<Vec3>() / n
                })
                .collect();
            surface.closest_all(&middle, |_, _| true)
        };
    if !lists[1].1.is_empty() {
        let island = islands(src, params.island_attr.as_deref());
        let tri_island: Vec<u32> = surface
            .verts
            .iter()
            .map(|v| island[v[0] as usize])
            .collect();
        let single = tri_island.iter().all(|i| *i == tri_island[0]);
        let mut owner = vec![usize::MAX; dst.vertex_count];
        for (p, kind) in dst.primitives.iter().enumerate() {
            for v in prim_range(kind) {
                owner[v] = p;
            }
        }
        // Island each corner reads, and where it looks from.
        let home: Vec<Option<u32>> = owner
            .iter()
            .map(|p| {
                let h = centres.get(*p)?.as_ref()?;
                Some(tri_island[h.tri as usize])
            })
            .collect();
        let from: Vec<Vec3> = (0..dst.vertex_count)
            .map(|v| match home[v] {
                Some(_) => dst_pos[dst_refs[v] as usize],
                None => Vec3::NAN,
            })
            .collect();
        let hits = if single {
            surface.closest_all(&from, |_, _| true)
        } else {
            surface.closest_all(&from, |v, t| Some(tri_island[t as usize]) == home[v])
        };
        let found: Vec<(Sample, f32)> = hits
            .par_iter()
            .with_min_len(512)
            .map(|hit| {
                let Some(h) = hit else { return (None, 0.0) };
                let d = h.d2.sqrt();
                let k = strength(d);
                let idx = surface.verts[h.tri as usize].map(|v| v as usize);
                (
                    (k > 0.0).then_some((idx, h.bary, k)),
                    if k > 0.0 { d } else { 0.0 },
                )
            })
            .collect();
        let far = found.iter().map(|f| f.1).fold(0.0, furthest);
        let samples: Vec<Sample> = found.into_iter().map(|f| f.0).collect();
        tally(&samples, far, &mut report);
        write(dst, Vertex, &lists[1].1, &samples, &mut report);
    }
    if !lists[2].1.is_empty() || !prim_groups.is_empty() {
        let samples: Vec<Sample> = centres
            .iter()
            .map(|h| {
                let h = h.as_ref()?;
                let k = strength(h.d2.sqrt());
                (k > 0.0).then_some((
                    [surface.prim[h.tri as usize] as usize; 3],
                    [1.0, 0.0, 0.0],
                    k,
                ))
            })
            .collect();
        let far = centres
            .iter()
            .flatten()
            .map(|h| h.d2.sqrt())
            .filter(|d| strength(*d) > 0.0)
            .fold(0.0, furthest);
        tally(&samples, far, &mut report);
        write(dst, Primitive, &lists[2].1, &samples, &mut report);
        for name in &prim_groups {
            let g = &src.prim_groups[name];
            for (i, s) in samples.iter().enumerate() {
                if let Some((idx, _, k)) = s
                    && *k >= 0.5
                {
                    dst.set_group_member(GroupDomain::Prim, name, i, g.contains(idx[0]));
                }
            }
            report.written.push(format!("Primitive group {name}"));
        }
    }
    if !lists[3].1.is_empty() {
        let samples: Vec<Sample> = vec![Some(([0; 3], [1.0, 0.0, 0.0], 1.0)); dst.detail_count];
        write(dst, Detail, &lists[3].1, &samples, &mut report);
    }
    Ok(report)
}

/// The `AttrTransfer` node: points blend up to `max_samples` source points within `radius` by
/// inverse distance (the closest point when none is in reach); other classes read the closest
/// source surface.
pub(crate) fn attr_transfer(
    dst: &mut GeoDetail,
    src: &GeoDetail,
    domain: AttrDomain,
    names: &[String],
    radius: f32,
    max_samples: usize,
) -> Result<(), OpError> {
    for n in names {
        attr(src, domain, n)?;
    }
    if domain == AttrDomain::Point {
        transfer_points(dst, src, names, radius, max_samples);
        return Ok(());
    }
    let empty = |g: &GeoDetail| g.domain_len(domain) == 0;
    if empty(dst) || empty(src) {
        return Ok(());
    }
    let list = if names.is_empty() {
        vec!["*".into()]
    } else {
        names.to_vec()
    };
    let mut p = SurfaceTransferParams {
        point_attrs: vec![],
        ..Default::default()
    };
    match domain {
        AttrDomain::Vertex => p.vertex_attrs = list,
        AttrDomain::Primitive => p.prim_attrs = list,
        _ => p.detail_attrs = list,
    }
    surface_transfer(dst, src, &p).map(|_| ())
}

/// Inverse-distance transfer between point clouds; an empty side is left as it is.
pub(crate) fn transfer_points(
    dst: &mut GeoDetail,
    src: &GeoDetail,
    names: &[String],
    radius: f32,
    max_samples: usize,
) {
    if dst.point_count == 0 || src.point_count == 0 {
        return;
    }
    let list: Vec<String> = if names.is_empty() {
        src.point_attrs
            .keys()
            .filter(|k| *k != "P")
            .cloned()
            .collect()
    } else {
        names.to_vec()
    };
    let r2 = radius.max(1e-4) * radius.max(1e-4);
    let cloud = PointCloud::new(positions(src));
    let samples: Vec<Vec<(f32, usize)>> = positions(dst)
        .par_iter()
        .with_min_len(256)
        .map(|&p| {
            let mut near = cloud.within(p, r2);
            if near.is_empty() {
                let (i, d2) = cloud.closest(p).unwrap_or((0, f32::INFINITY));
                near.push((d2, i as usize));
            }
            near.truncate(max_samples.max(1));
            // Inverse-distance weights.
            let sum: f32 = near.iter().map(|s| 1.0 / (s.0.sqrt() + 1e-4)).sum();
            for s in &mut near {
                s.0 = 1.0 / (s.0.sqrt() + 1e-4) / sum.max(1e-6);
            }
            near
        })
        .collect();
    for name in &list {
        let Some(col) = src.point_attrs.get(name) else {
            continue;
        };
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        dst.ensure_attr(AttrDomain::Point, name, col.kind(), rule);
        // Text ids only mean something in their own interner.
        let col = import_column(col, &src.interner, &mut dst.interner);
        let Some(out) = dst.point_attrs.get_mut(name) else {
            continue;
        };
        for (i, near) in samples.iter().enumerate() {
            match (&col, &mut *out) {
                (AttrColumn::F32(s), AttrColumn::F32(d)) => {
                    d.set(i, near.iter().map(|&(w, k)| s.get_or_default(k) * w).sum());
                }
                (AttrColumn::Vec3(s), AttrColumn::Vec3(d)) => {
                    let v = near
                        .iter()
                        .map(|&(w, k)| Vec3::from_array(s.get_or_default(k)) * w)
                        .sum::<Vec3>();
                    d.set(i, v.to_array());
                }
                (s, d) => d.copy_from(i, s, near[0].1),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Group conversion
// ---------------------------------------------------------------------------------------------

/// What a [`GroupConvertParams`] starts from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GroupSource {
    /// An existing group.
    Group { domain: GroupDomain, name: String },
    /// Edges used by one face only.
    UnsharedEdges,
    /// Edges whose two faces turn by an angle in this range (degrees, both ends included).
    EdgeAngle { min_deg: f32, max_deg: f32 },
    /// Edges along which this vertex attribute is not continuous (`uv0` gives UV seams).
    AttrSeams { attr: String, tolerance: f32 },
}

/// Parameters of [`convert_group`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroupConvertParams {
    pub source: GroupSource,
    pub to: GroupDomain,
    /// Output group (default: the source name).
    pub output: Option<String>,
    /// A target is chosen only when all of its source elements are (otherwise any one will do).
    pub require_all: bool,
    /// Keep only what touches the border of the source faces.
    pub border_only: bool,
    /// Border edges include the open edges of the mesh.
    pub include_unshared: bool,
    /// Border edges also run where this vertex attribute changes, e.g. `uv0`.
    pub seam_attr: Option<String>,
    pub seam_tolerance: f32,
    /// Rings to add (positive) or take away (negative), in the target class.
    pub grow: i32,
    /// Face neighbours must share an edge (otherwise a point is enough).
    pub edge_connected: bool,
}

impl Default for GroupConvertParams {
    fn default() -> Self {
        Self {
            source: GroupSource::UnsharedEdges,
            to: GroupDomain::Edge,
            output: Some("border".into()),
            require_all: false,
            border_only: false,
            include_unshared: true,
            seam_attr: None,
            seam_tolerance: 1e-4,
            grow: 0,
            edge_connected: false,
        }
    }
}

/// What [`convert_group`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupConvertReport {
    pub source_members: usize,
    pub members: usize,
    pub border_edges: usize,
}

/// Element incidence used by group conversion.
struct Incidence {
    refs: Vec<u32>,
    uses: Vec<crate::sop_kit::EdgeUse>,
    /// Runs of `uses` that share an edge.
    runs: Vec<std::ops::Range<usize>>,
    edge_ids: Vec<usize>,
}

impl Incidence {
    fn run(&self, k: usize) -> &[crate::sop_kit::EdgeUse] {
        &self.uses[self.runs[k].clone()]
    }
}

/// Largest difference of a numeric vertex attribute across an edge use pair exceeds `tol`.
fn seam_test<'a>(
    geo: &'a GeoDetail,
    name: &str,
    tol: f32,
) -> Result<impl Fn(u32, u32) -> bool + 'a, OpError> {
    let col = attr(geo, AttrDomain::Vertex, name)?;
    Ok(move |a: u32, b: u32| {
        let read = |v: u32| match col.get_value(v as usize, &geo.interner) {
            Some(AttrValue::F32(x)) => vec![x],
            Some(AttrValue::Vec2(x)) => x.to_vec(),
            Some(AttrValue::Vec3(x)) => x.to_vec(),
            Some(AttrValue::Vec4(x) | AttrValue::Quat(x)) => x.to_vec(),
            Some(AttrValue::I32(x)) => vec![x as f32],
            Some(AttrValue::U32(x) | AttrValue::InternedStr(x, _)) => vec![x as f32],
            _ => vec![],
        };
        read(a)
            .iter()
            .zip(&read(b))
            .any(|(x, y)| (x - y).abs() > tol)
    })
}

fn corner_pairs(
    refs: &[u32],
    a: &crate::sop_kit::EdgeUse,
    b: &crate::sop_kit::EdgeUse,
) -> [(u32, u32); 2] {
    if refs[a.v as usize] == refs[b.v as usize] {
        [(a.v, b.v), (a.w, b.w)]
    } else {
        [(a.v, b.w), (a.w, b.v)]
    }
}

/// Turns a selection of one class into a group of another, with borders and rings.
pub fn convert_group(
    geo: &mut GeoDetail,
    params: &GroupConvertParams,
) -> Result<GroupConvertReport, OpError> {
    use GroupDomain::{Edge, Point, Prim};
    let name = match (&params.output, &params.source) {
        (Some(n), _) if !n.is_empty() => n.clone(),
        (None, GroupSource::Group { name, .. }) => name.clone(),
        _ => {
            return Err(bad_param(
                "output",
                "no group name",
                "name the group to write",
            ));
        }
    };
    finite("seam_tolerance", &[params.seam_tolerance])?;
    if let GroupSource::Group { domain, name } = &params.source {
        group(geo, *domain, name)?;
    }
    let refs = point_refs(geo);
    let uses = edge_uses(geo, &refs);
    let mut runs = Vec::new();
    let mut i = 0;
    while i < uses.len() {
        let mut j = i + 1;
        while j < uses.len() && uses[j].key == uses[i].key {
            j += 1;
        }
        runs.push(i..j);
        i = j;
    }
    let edge_ids = runs
        .iter()
        .map(|r| {
            let e = uses[r.start].edge();
            geo.intern_edge(e[0], e[1])
        })
        .collect();
    let inc = Incidence {
        refs,
        uses,
        runs,
        edge_ids,
    };
    let edge_count = geo.edge_table.len();

    // ---- source set ----
    let (from, set): (GroupDomain, Vec<bool>) = match &params.source {
        GroupSource::Group { domain, name } => {
            let g = group(geo, *domain, name)?;
            let n = match domain {
                Point => geo.point_count,
                Edge => edge_count,
                Prim => geo.prim_count,
            };
            (*domain, (0..n).map(|i| g.contains(i)).collect())
        }
        GroupSource::UnsharedEdges => {
            let mut s = vec![false; edge_count];
            for k in 0..inc.runs.len() {
                s[inc.edge_ids[k]] = inc.run(k).len() == 1;
            }
            (Edge, s)
        }
        GroupSource::EdgeAngle { min_deg, max_deg } => {
            finite("source.min_deg", &[*min_deg, *max_deg])?;
            if min_deg > max_deg {
                return Err(bad_param(
                    "source.min_deg",
                    "it is above max_deg",
                    "swap the two",
                ));
            }
            let pos = positions(geo);
            let normal: Vec<Vec3> = geo
                .primitives
                .iter()
                .map(|k| {
                    let c: Vec<Vec3> = prim_range(k).map(|v| pos[inc.refs[v] as usize]).collect();
                    crate::sop_modeling::newell_pos(&c).normalize_or_zero()
                })
                .collect();
            let mut s = vec![false; edge_count];
            for k in 0..inc.runs.len() {
                if let [a, b] = inc.run(k) {
                    let (a, b) = (normal[a.prim as usize], normal[b.prim as usize]);
                    if a != Vec3::ZERO && b != Vec3::ZERO {
                        let turn = a.cross(b).length().atan2(a.dot(b)).to_degrees();
                        s[inc.edge_ids[k]] = (*min_deg..=*max_deg).contains(&turn);
                    }
                }
            }
            (Edge, s)
        }
        GroupSource::AttrSeams { attr, tolerance } => {
            let seam = seam_test(geo, attr, *tolerance)?;
            let mut s = vec![false; edge_count];
            for k in 0..inc.runs.len() {
                let run = inc.run(k);
                s[inc.edge_ids[k]] = run.windows(2).any(|w| {
                    corner_pairs(&inc.refs, &w[0], &w[1])
                        .iter()
                        .any(|&(x, y)| seam(x, y))
                });
            }
            (Edge, s)
        }
    };
    let mut report = GroupConvertReport {
        source_members: set.iter().filter(|b| **b).count(),
        ..Default::default()
    };

    // ---- faces of a selection (used by borders and face targets) ----
    let prims_of = |from: GroupDomain, set: &[bool], all: bool| -> Vec<bool> {
        if from == Prim {
            return set.to_vec();
        }
        // Edge id per corner, for edge selections.
        let mut edge_of = vec![usize::MAX; inc.refs.len()];
        if from == Edge {
            for k in 0..inc.runs.len() {
                for u in inc.run(k) {
                    edge_of[u.v as usize] = inc.edge_ids[k];
                }
            }
        }
        geo.primitives
            .iter()
            .map(|kind| {
                let r = prim_range(kind);
                if r.is_empty() {
                    return false;
                }
                let mut hit = r.map(|v| match from {
                    Point => set.get(inc.refs[v] as usize).copied().unwrap_or(false),
                    _ => set.get(edge_of[v]).copied().unwrap_or(false),
                });
                if all { hit.all(|b| b) } else { hit.any(|b| b) }
            })
            .collect()
    };

    // ---- conversion ----
    let mut out: Vec<bool>;
    let points_of_edges = |edges: &[bool]| {
        let mut o = vec![false; geo.point_count];
        for (e, _) in edges.iter().enumerate().filter(|e| *e.1) {
            for p in geo.edge_table[e] {
                if let Some(o) = o.get_mut(p as usize) {
                    *o = true;
                }
            }
        }
        o
    };
    if params.border_only {
        if from == Edge {
            return Err(bad_param(
                "border_only",
                "an edge selection has no border",
                "start from a face or point group",
            ));
        }
        let faces = prims_of(from, &set, true);
        let seam = match &params.seam_attr {
            Some(a) => Some(seam_test(geo, a, params.seam_tolerance)?),
            None => None,
        };
        let mut border = vec![false; edge_count];
        for k in 0..inc.runs.len() {
            let run = inc.run(k);
            let inside = run.iter().filter(|u| faces[u.prim as usize]).count();
            border[inc.edge_ids[k]] = inside > 0
                && (inside < run.len()
                    || (run.len() == 1 && params.include_unshared)
                    || seam.as_ref().is_some_and(|seam| {
                        run.windows(2).any(|w| {
                            corner_pairs(&inc.refs, &w[0], &w[1])
                                .iter()
                                .any(|&(x, y)| seam(x, y))
                        })
                    }));
        }
        report.border_edges = border.iter().filter(|b| **b).count();
        out = match params.to {
            Edge => border,
            Point => points_of_edges(&border),
            Prim => {
                let mut o = vec![false; geo.prim_count];
                for k in 0..inc.runs.len() {
                    if border[inc.edge_ids[k]] {
                        for u in inc.run(k) {
                            o[u.prim as usize] = faces[u.prim as usize];
                        }
                    }
                }
                o
            }
        };
    } else {
        out = match (from, params.to) {
            (a, b) if a == b => set.clone(),
            (_, Prim) => prims_of(from, &set, params.require_all),
            (Prim, Edge) => {
                let mut o = vec![false; edge_count];
                for k in 0..inc.runs.len() {
                    let mut hit = inc.run(k).iter().map(|u| set[u.prim as usize]);
                    o[inc.edge_ids[k]] = if params.require_all {
                        hit.all(|b| b)
                    } else {
                        hit.any(|b| b)
                    };
                }
                o
            }
            (Point, Edge) => geo
                .edge_table
                .iter()
                .map(|e| {
                    let [a, b] = e.map(|p| set.get(p as usize).copied().unwrap_or(false));
                    if params.require_all { a && b } else { a || b }
                })
                .collect(),
            // Point targets: any or all incident elements.
            _ => {
                let mut any = vec![false; geo.point_count];
                let mut all = vec![true; geo.point_count];
                let mut note = |p: u32, hit: bool| {
                    if let Some(a) = any.get_mut(p as usize) {
                        *a |= hit;
                        all[p as usize] &= hit;
                    }
                };
                if from == Prim {
                    for (p, kind) in geo.primitives.iter().enumerate() {
                        for v in prim_range(kind) {
                            note(inc.refs[v], set[p]);
                        }
                    }
                } else {
                    for (e, pts) in geo.edge_table.iter().enumerate() {
                        for p in pts {
                            note(*p, set[e]);
                        }
                    }
                }
                if params.require_all {
                    any.iter().zip(&all).map(|(a, b)| *a && *b).collect()
                } else {
                    any
                }
            }
        };
    }

    // ---- rings ----
    let add = params.grow > 0;
    for _ in 0..params.grow.unsigned_abs() {
        // Shrinking is growing what is not selected.
        let on: Vec<bool> = out.iter().map(|b| *b == add).collect();
        let mut next = on.clone();
        match params.to {
            Prim if params.edge_connected => {
                for k in 0..inc.runs.len() {
                    if inc.run(k).iter().any(|u| on[u.prim as usize]) {
                        inc.run(k).iter().for_each(|u| next[u.prim as usize] = true);
                    }
                }
            }
            Prim => {
                let mut touched = vec![false; geo.point_count];
                for pass in 0..2 {
                    for (p, kind) in geo.primitives.iter().enumerate() {
                        for v in prim_range(kind) {
                            let q = inc.refs[v] as usize;
                            if pass == 0 && on[p] {
                                touched[q] = true;
                            } else if pass == 1 && touched[q] {
                                next[p] = true;
                            }
                        }
                    }
                }
            }
            Point => {
                for e in &geo.edge_table {
                    if e.iter().any(|p| on[*p as usize]) {
                        e.iter().for_each(|p| next[*p as usize] = true);
                    }
                }
            }
            Edge => {
                let touched = points_of_edges(&on);
                for (e, pts) in geo.edge_table.iter().enumerate() {
                    next[e] |= pts.iter().any(|p| touched[*p as usize]);
                }
            }
        }
        let done = next == on;
        out = next.into_iter().map(|b| b == add).collect();
        if done {
            break;
        }
    }

    let mut g = GeoGroup::new(params.to, out.len());
    for (i, _) in out.iter().enumerate().filter(|b| *b.1) {
        g.set(i, true);
    }
    report.members = g.count_ones();
    match params.to {
        Point => geo.point_groups.insert(name, g),
        Edge => geo.edge_groups.insert(name, g),
        Prim => geo.prim_groups.insert(name, g),
    };
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::PolyMesh;
    use crate::primitives::*;
    use crate::sop_kit::{hash2, number, unit};
    use AttrDomain::{Detail, Point, Primitive, Vertex};

    /// Random polygon soup over shared points, with a few loose points.
    fn random_mesh(seed: u64) -> GeoDetail {
        let mut k = 0;
        let mut r = |n: u64| {
            k += 1;
            hash2(seed, k) % n
        };
        let mut g = GeoDetail::new();
        let points = 3 + r(12);
        for _ in 0..points {
            let p = Vec3::new(r(9) as f32, r(9) as f32, r(9) as f32);
            g.add_point(p);
        }
        for _ in 0..r(9) {
            // Repeated points are allowed on purpose.
            let f: Vec<u32> = (0..3 + r(4)).map(|_| r(points) as u32).collect();
            g.add_polygon(&f, &[], None, 0, false);
        }
        for d in [Point, Vertex, Primitive, Detail] {
            let n = g.domain_len(d);
            let vals = |r: &mut dyn FnMut(u64) -> u64, m: u64| -> Vec<i32> {
                (0..n).map(|_| r(m) as i32 - 3).collect()
            };
            let i = vals(&mut r, 8);
            let f: Vec<f32> = vals(&mut r, 8).iter().map(|v| *v as f32 * 0.25).collect();
            let v: Vec<[f32; 3]> = (0..n)
                .map(|_| [r(5) as f32, r(5) as f32, -(r(5) as f32)])
                .collect();
            for (name, col) in [
                ("i", AttrColumn::I32(PagedColumn::from_vec(i, 0))),
                ("f", AttrColumn::F32(PagedColumn::from_vec(f, 0.0))),
                ("v", AttrColumn::Vec3(PagedColumn::from_vec(v, [0.0; 3]))),
            ] {
                g.domain_attrs_mut(d).insert(name.into(), col);
                g.set_attr_interp_rule(d, name, AttrInterpRule::Lerp);
            }
        }
        g
    }

    /// Source elements of a target, by definition instead of by index lists.
    fn incident(g: &GeoDetail, from: AttrDomain, to: AttrDomain, t: usize) -> Vec<usize> {
        let refs = point_refs(g);
        let corners: Vec<(usize, usize, usize)> = g
            .primitives
            .iter()
            .enumerate()
            .flat_map(|(p, k)| prim_range(k).map(move |v| (v, p)))
            .map(|(v, p)| (v, refs[v] as usize, p))
            .collect();
        let of = |d: AttrDomain, c: &(usize, usize, usize)| match d {
            Vertex => c.0,
            Point => c.1,
            _ => c.2,
        };
        (0..g.domain_len(from))
            .filter(|&s| {
                if from == to {
                    s == t
                } else if from == Detail || to == Detail {
                    true
                } else {
                    corners.iter().any(|c| of(from, c) == s && of(to, c) == t)
                }
            })
            .collect()
    }

    fn brute(method: PromoteMethod, x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mut s = x.to_vec();
        s.sort_by(f64::total_cmp);
        match method {
            PromoteMethod::Min => s[0],
            PromoteMethod::Max => s[s.len() - 1],
            PromoteMethod::Mean => x.iter().sum::<f64>() / n,
            PromoteMethod::Median => s[s.len() / 2],
            PromoteMethod::Sum => x.iter().sum(),
            PromoteMethod::SumOfSquares => x.iter().map(|v| v * v).sum(),
            PromoteMethod::RootMeanSquare => (x.iter().map(|v| v * v).sum::<f64>() / n).sqrt(),
            PromoteMethod::First => x[0],
            PromoteMethod::Last => x[x.len() - 1],
            _ => {
                let count = |v: f64| s.iter().filter(|w| **w == v).count();
                let top = s.iter().map(|v| count(*v)).max().unwrap();
                *s.iter().find(|v| count(**v) == top).unwrap()
            }
        }
    }

    #[test]
    fn promote_matches_brute_force_on_random_meshes() {
        use PromoteMethod as M;
        let methods = [
            M::Min,
            M::Max,
            M::Mean,
            M::Mode,
            M::Median,
            M::Sum,
            M::SumOfSquares,
            M::RootMeanSquare,
            M::First,
            M::Last,
            M::Array,
            M::Unique,
        ];
        let domains = [Point, Vertex, Primitive, Detail];
        for seed in 0..1000u64 {
            let g = random_mesh(seed);
            for (a, from) in domains.into_iter().enumerate() {
                for (b, to) in domains.into_iter().enumerate() {
                    // All 192 combinations take turns.
                    let method = methods[(seed as usize + a * 4 + b) % 12];
                    let name = ["i", "f", "v"][(seed as usize / 12) % 3];
                    let mut out = g.clone();
                    let p = PromoteParams {
                        attr: name.into(),
                        from,
                        to,
                        method,
                        new_name: Some("r".into()),
                        ..Default::default()
                    };
                    let rep = promote(&mut out, &p).unwrap();
                    let src = &g.domain_attrs(from)[name];
                    let dst = &out.domain_attrs(to)["r"];
                    let read = |c: &AttrColumn, i: usize, k: usize| -> f64 {
                        match c.get_value(i, &g.interner) {
                            Some(AttrValue::Vec3(v)) => v[k].into(),
                            _ => number(c, i).unwrap(),
                        }
                    };
                    let mut empty = 0;
                    for t in 0..g.domain_len(to) {
                        let idx = incident(&g, from, to, t);
                        empty += usize::from(idx.is_empty());
                        if matches!(method, M::Array | M::Unique) {
                            let AttrValue::InternedStr(_, s) =
                                dst.get_value(t, &out.interner).unwrap()
                            else {
                                panic!()
                            };
                            if name == "v" || idx.is_empty() {
                                continue;
                            }
                            let got: Vec<f64> = serde_json::from_str(&s).unwrap();
                            let mut want: Vec<f64> = idx.iter().map(|&i| read(src, i, 0)).collect();
                            if method == M::Unique {
                                want.sort_by(f64::total_cmp);
                                want.dedup();
                            }
                            assert_eq!(got, want, "{p:?}");
                            continue;
                        }
                        for k in 0..if name == "v" { 3 } else { 1 } {
                            let x: Vec<f64> = idx.iter().map(|&i| read(src, i, k)).collect();
                            let mut want = if x.is_empty() { 0.0 } else { brute(method, &x) };
                            if name == "i" {
                                want = want.round_ties_even();
                            }
                            assert_eq!(
                                read(dst, t, k) as f32,
                                want as f32,
                                "seed {seed} {p:?} {t}"
                            );
                        }
                    }
                    assert_eq!(rep.empty_targets, empty);
                }
            }
        }
    }

    #[test]
    fn promote_pieces_text_index_and_errors() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 4, 1));
        let tint: Vec<u32> = ["b", "a", "b", "a"].map(|s| g.interner.intern(s)).to_vec();
        g.prim_attrs.insert(
            "tint".into(),
            AttrColumn::InternedStr(PagedColumn::from_vec(tint, 0)),
        );
        g.prim_attrs.insert(
            "h".into(),
            AttrColumn::F32(PagedColumn::from_vec(vec![1.0, 2.0, 5.0, 4.0], 0.0)),
        );
        let base = PromoteParams {
            attr: "h".into(),
            from: Primitive,
            to: Primitive,
            method: PromoteMethod::Max,
            piece_attr: Some("tint".into()),
            new_name: Some("top".into()),
            index_attr: Some("who".into()),
            ..Default::default()
        };
        let r = promote(&mut g, &base).unwrap();
        assert_eq!(r.pieces, 2);
        let read = |g: &GeoDetail, n: &str| -> Vec<f64> {
            (0..4)
                .map(|i| number(&g.prim_attrs[n], i).unwrap())
                .collect()
        };
        assert_eq!(read(&g, "top"), [5.0, 4.0, 5.0, 4.0]);
        assert_eq!(read(&g, "who"), [2.0, 3.0, 2.0, 3.0]);

        let text = PromoteParams {
            attr: "tint".into(),
            from: Primitive,
            to: Detail,
            method: PromoteMethod::Mode,
            ..Default::default()
        };
        promote(&mut g, &text).unwrap();
        assert_eq!(
            g.detail_attrs["tint"].get_value(0, &g.interner).unwrap(),
            AttrValue::InternedStr(g.interner.intern("a"), "a".into())
        );
        for bad in [
            PromoteParams {
                method: PromoteMethod::Mean,
                ..text.clone()
            },
            PromoteParams {
                attr: "nope".into(),
                ..text.clone()
            },
            PromoteParams {
                from: Point,
                ..text.clone()
            },
            PromoteParams {
                to: Detail,
                ..base.clone()
            },
            PromoteParams {
                method: PromoteMethod::Sum,
                ..base.clone()
            },
        ] {
            let e = promote(&mut g.clone(), &bad).unwrap_err().to_string();
            assert!(e.contains("Fix"), "{e}");
        }
    }

    /// A cube unwrapped into six islands, cut into `n` x `n` cells per side.
    fn unwrapped_cube(n: u32, turn: bool) -> GeoDetail {
        let mut g = GeoDetail::new();
        for side in 0..6u32 {
            let axis = (side / 2) as usize;
            let sign = if side % 2 == 0 { 0.5 } else { -0.5 };
            let at = |i: u32, j: u32| {
                let mut p = [0.0f32; 3];
                p[axis] = sign;
                p[(axis + 1) % 3] = i as f32 / n as f32 - 0.5;
                p[(axis + 2) % 3] = j as f32 / n as f32 - 0.5;
                Vec3::from_array(p)
            };
            let uv = |i: u32, j: u32| {
                [
                    side as f32 * 10.0 + i as f32 / n as f32,
                    j as f32 / n as f32,
                ]
            };
            let base = g.point_count as u32;
            for i in 0..=n {
                for j in 0..=n {
                    g.add_point(at(i, j));
                }
            }
            let id = |i: u32, j: u32| base + i * (n + 1) + j;
            for i in 0..n {
                for j in 0..n {
                    let mut c = vec![(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                    if side % 2 == 1 {
                        c.reverse();
                    }
                    let tris = if turn {
                        [[0, 1, 2], [0, 2, 3]]
                    } else {
                        [[1, 2, 3], [1, 3, 0]]
                    };
                    for t in tris {
                        let t = t.map(|k| c[k]);
                        let pts = t.map(|(i, j)| id(i, j));
                        let uvs = t.map(|(i, j)| uv(i, j));
                        g.add_polygon(&pts, &uvs, None, side, false);
                    }
                }
            }
        }
        // Shared points, so island detection has to look at the UVs.
        crate::sop_cleanup::fuse(&g, &Default::default()).unwrap().0
    }

    #[test]
    fn uv_transfer_keeps_every_face_on_one_island() {
        let src = unwrapped_cube(5, true);
        assert_eq!(src.point_count, 6 * 25 + 2);
        let mut dst = unwrapped_cube(8, false);
        let want = dst.vertex_attrs["uv0"].clone();
        let zero = vec![[0.0; 2]; dst.vertex_count];
        dst.vertex_attrs.insert(
            "uv0".into(),
            AttrColumn::Vec2(PagedColumn::from_vec(zero, [0.0; 2])),
        );
        let p = SurfaceTransferParams {
            point_attrs: vec![],
            vertex_attrs: vec!["uv0".into()],
            prim_attrs: vec!["material*".into()],
            ..Default::default()
        };
        let r = surface_transfer(&mut dst, &src, &p).unwrap();
        assert_eq!(r.out_of_reach, 0);
        assert_eq!(r.written, ["Vertex.uv0", "Primitive.material_id"]);
        let (AttrColumn::Vec2(got), AttrColumn::Vec2(want)) = (&dst.vertex_attrs["uv0"], &want)
        else {
            panic!()
        };
        for (f, kind) in dst.primitives.iter().enumerate() {
            let side = number(&dst.prim_attrs["material_id"], f).unwrap() as f32;
            for v in prim_range(kind) {
                let (a, b) = (got.get_or_default(v), want.get_or_default(v));
                assert!(
                    (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4,
                    "{a:?} {b:?}"
                );
                assert_eq!((a[0] / 10.0 + 0.01).floor(), side);
            }
        }
        // The plain node does the same for vertex data now, instead of nothing.
        let zero = vec![[0.0; 2]; dst.vertex_count];
        dst.vertex_attrs.insert(
            "uv0".into(),
            AttrColumn::Vec2(PagedColumn::from_vec(zero, [0.0; 2])),
        );
        attr_transfer(&mut dst, &src, Vertex, &["uv0".into()], 1.0, 1).unwrap();
        let AttrColumn::Vec2(again) = &dst.vertex_attrs["uv0"] else {
            panic!()
        };
        assert_eq!(again.get(77), got_at(&dst, 77));
        fn got_at(g: &GeoDetail, v: usize) -> Option<[f32; 2]> {
            match g.vertex_attrs["uv0"].get_value(v, &g.interner) {
                Some(AttrValue::Vec2(u)) => Some(u),
                _ => None,
            }
        }
        assert!(again.to_vec().iter().any(|u| u[0] > 50.0));
    }

    #[test]
    fn transfer_interpolates_fades_and_rejects_no_ops() {
        let mut src = GeoDetail::from_polymesh(&primitive_grid(2.0, 2.0, 2, 2));
        let f: Vec<f32> = positions(&src)
            .iter()
            .map(|p| 3.0 * p.x - p.z + 1.0)
            .collect();
        src.point_attrs
            .insert("f".into(), AttrColumn::F32(PagedColumn::from_vec(f, 0.0)));
        src.set_attr_interp_rule(Point, "f", AttrInterpRule::Lerp);
        src.set_group_member(GroupDomain::Prim, "corner", 0, true);
        let mut dst = GeoDetail::new();
        for (x, y) in [
            (0.3, 0.0),
            (0.3, 0.5),
            (0.3, 0.75),
            (0.3, 2.0),
            (f32::NAN, 0.0),
        ] {
            dst.add_point(Vec3::new(x, y, 0.2));
        }
        let p = SurfaceTransferParams {
            point_attrs: vec!["*".into(), "^q*".into()],
            distance: Some(0.5),
            fade: 0.5,
            ..Default::default()
        };
        let r = surface_transfer(&mut dst, &src, &p).unwrap();
        assert_eq!((r.reached, r.out_of_reach), (3, 2));
        let full = 3.0 * 0.3 - 0.2 + 1.0;
        for (i, want) in [full, full, full / 2.0, 0.0, 0.0].into_iter().enumerate() {
            let got = number(&dst.point_attrs["f"], i).unwrap();
            assert!((got - want).abs() < 1e-5, "{i}: {got} {want}");
        }
        for bad in [
            SurfaceTransferParams {
                point_attrs: vec![],
                ..Default::default()
            },
            SurfaceTransferParams {
                point_attrs: vec!["zz*".into()],
                ..Default::default()
            },
            SurfaceTransferParams {
                point_attrs: vec!["zz".into()],
                ..Default::default()
            },
            SurfaceTransferParams {
                distance: Some(-1.0),
                ..Default::default()
            },
        ] {
            assert!(surface_transfer(&mut dst, &src, &bad).is_err());
        }
        let e = attr_transfer(&mut dst, &src, Vertex, &["f".into()], 1.0, 1).unwrap_err();
        assert!(e.to_string().contains("exists on Point"), "{e}");
    }

    fn members(g: &GeoGroup) -> Vec<usize> {
        g.iter_set_bits().collect()
    }

    #[test]
    fn border_of_a_face_block_is_the_rectangle() {
        let mut g = GeoDetail::from_polymesh(&primitive_grid(100.0, 100.0, 100, 100));
        let centre = |g: &GeoDetail, p: usize| {
            let r = prim_range(&g.primitives[p]);
            let n = r.len() as f32;
            r.map(|v| g.point_position(g.vertex_point_ref(v) as usize))
                .sum::<Vec3>()
                / n
        };
        // 30 x 20 faces, none on the rim.
        for p in 0..g.prim_count {
            let c = centre(&g, p);
            let inside = c.x > -20.0 && c.x < 10.0 && c.z > 5.0 && c.z < 25.0;
            g.set_group_member(GroupDomain::Prim, "block", p, inside);
        }
        assert_eq!(g.prim_groups["block"].count_ones(), 600);
        let from_block = |to, output: &str| GroupConvertParams {
            source: GroupSource::Group {
                domain: GroupDomain::Prim,
                name: "block".into(),
            },
            to,
            output: Some(output.into()),
            border_only: true,
            ..Default::default()
        };
        let r = convert_group(&mut g, &from_block(GroupDomain::Edge, "rim")).unwrap();
        assert_eq!((r.source_members, r.members), (600, 100));
        for e in members(&g.edge_groups["rim"]) {
            let [a, b] = g.edge_table[e].map(|p| g.point_position(p as usize));
            let on =
                |f: fn(Vec3) -> f32, at: f32| (f(a) - at).abs() < 1e-3 && (f(b) - at).abs() < 1e-3;
            assert!(
                on(|p| p.x, -20.0) || on(|p| p.x, 10.0) || on(|p| p.z, 5.0) || on(|p| p.z, 25.0)
            );
        }
        convert_group(&mut g, &from_block(GroupDomain::Point, "rim")).unwrap();
        assert_eq!(g.point_groups["rim"].count_ones(), 100);
        convert_group(&mut g, &from_block(GroupDomain::Prim, "ring")).unwrap();
        assert_eq!(g.prim_groups["ring"].count_ones(), 600 - 28 * 18);

        let step = |grow, edge_connected| GroupConvertParams {
            border_only: false,
            grow,
            edge_connected,
            ..from_block(GroupDomain::Prim, "g")
        };
        for (grow, edges, want) in [
            (1, false, 32 * 22),
            (1, true, 600 + 100),
            (-1, false, 28 * 18),
            (-20, false, 0),
        ] {
            let r = convert_group(&mut g, &step(grow, edges)).unwrap();
            assert_eq!(r.members, want, "{grow} {edges}");
        }
        // Points: any face / all faces of the block.
        for (require_all, want) in [(false, 31 * 21), (true, 29 * 19)] {
            let p = GroupConvertParams {
                border_only: false,
                require_all,
                ..from_block(GroupDomain::Point, "p")
            };
            assert_eq!(convert_group(&mut g, &p).unwrap().members, want);
        }
        // And back: faces with all corners selected lose one ring.
        let p = GroupConvertParams {
            source: GroupSource::Group {
                domain: GroupDomain::Point,
                name: "p".into(),
            },
            require_all: true,
            border_only: false,
            ..from_block(GroupDomain::Prim, "back")
        };
        assert_eq!(convert_group(&mut g, &p).unwrap().members, 28 * 18);
    }

    #[test]
    fn edge_selections_and_group_errors() {
        let mut g = GeoDetail::from_polymesh(&primitive_cylinder(1.0, 2.0, 16));
        let mut run = |source| {
            convert_group(
                &mut g,
                &GroupConvertParams {
                    source,
                    ..Default::default()
                },
            )
        };
        assert_eq!(run(GroupSource::UnsharedEdges).unwrap().members, 0);
        let sharp = GroupSource::EdgeAngle {
            min_deg: 60.0,
            max_deg: 180.0,
        };
        assert_eq!(run(sharp).unwrap().members, 32);
        let seams = GroupSource::AttrSeams {
            attr: "uv0".into(),
            tolerance: 1e-4,
        };
        // Both rims plus the one vertical cut of the side strip.
        assert_eq!(run(seams).unwrap().members, 33);
        for bad in [
            GroupSource::Group {
                domain: GroupDomain::Edge,
                name: "x".into(),
            },
            GroupSource::AttrSeams {
                attr: "x".into(),
                tolerance: 0.0,
            },
            GroupSource::EdgeAngle {
                min_deg: 9.0,
                max_deg: 1.0,
            },
        ] {
            assert!(run(bad).is_err());
        }
        let r = convert_group(&mut GeoDetail::new(), &GroupConvertParams::default()).unwrap();
        assert_eq!(r, GroupConvertReport::default());
    }

    #[test]
    #[ignore = "timing"]
    fn timing_promote_and_transfer_1m() {
        let mut src = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 1000, 1000));
        let f: Vec<f32> = positions(&src).iter().map(|p| p.x).collect();
        src.point_attrs
            .insert("f".into(), AttrColumn::F32(PagedColumn::from_vec(f, 0.0)));
        let mut dst = PolyMesh::new();
        for i in 0..1_000_000u64 {
            let u = |k| unit(hash2(k, i)) as f32 - 0.5;
            dst.positions.push(Vec3::new(u(1), 0.01 * u(2), u(3)));
        }
        let mut dst = GeoDetail::from_polymesh(&dst);
        for _ in 0..2 {
            let t = std::time::Instant::now();
            surface_transfer(
                &mut dst,
                &src,
                &SurfaceTransferParams {
                    point_attrs: vec!["f".into()],
                    ..Default::default()
                },
            )
            .unwrap();
            println!("transfer 1M to 1M: {:?}", t.elapsed());
            let t = std::time::Instant::now();
            promote(
                &mut src,
                &PromoteParams {
                    attr: "f".into(),
                    ..Default::default()
                },
            )
            .unwrap();
            println!("promote 1M points to faces: {:?}", t.elapsed());
        }
    }
}
