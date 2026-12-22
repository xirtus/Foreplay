// SPDX-License-Identifier: MPL-2.0
//! Mesh repair and measurement (`foreplay-polyamour::sop_cleanup`): fuse, clean, measure.
//!
//! *Fuse* welds the connected components of the "closer than `distance`" graph. A chain
//! A-B-C whose ends are further apart than the distance therefore becomes one point: the result
//! does not depend on point order, which greedy snapping cannot promise.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, GeoDetail, GeoGroup, GeoPrimKind, GroupDomain,
    PagedColumn,
};
#[cfg(test)]
use crate::sop_kit::set_positions;
use crate::sop_kit::{
    OpError, REPORT_ID_LIMIT, Selection, Sets, attr, bad_param, classes, edge_uses, mask,
    point_refs, positions, prim_range,
};
use crate::topo_delta::{TopoDelta, TopoDomain};
use bevy_math::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

// ---------------------------------------------------------------------------------------------
// Fuse
// ---------------------------------------------------------------------------------------------

/// Where a welded point ends up, and how its numbers combine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FuseRule {
    /// Values of the lowest point number.
    #[default]
    Lowest,
    /// Mean of the welded points (text and integers still come from the lowest).
    Average,
}

/// Parameters of [`fuse`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FuseParams {
    /// Points this close or closer weld. 0 welds exact duplicates only.
    pub distance: f32,
    pub position: FuseRule,
    pub attributes: FuseRule,
    /// Only weld points with equal values of this point attribute.
    pub match_attr: Option<String>,
    /// Only weld points of this group.
    pub group: Option<String>,
    /// Drop faces that end up with fewer than three points, and curves with one.
    pub remove_collapsed: bool,
}

impl Default for FuseParams {
    fn default() -> Self {
        Self {
            distance: 1e-4,
            position: FuseRule::Lowest,
            attributes: FuseRule::Lowest,
            match_attr: None,
            group: None,
            remove_collapsed: true,
        }
    }
}

/// What [`fuse`] did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FuseReport {
    pub points_removed: usize,
    pub prims_removed: usize,
    /// First source primitives that collapsed.
    pub removed_prim_ids: Vec<u32>,
    pub corners_removed: usize,
    /// Points left alone because their position is not finite.
    pub non_finite_points: usize,
    /// Longest distance between a welded point and its lowest partner.
    pub max_move: f32,
}

/// Joins every pair of `pos` within `d`. Class ids that differ never join.
fn weld(pos: &[Vec3], active: &[bool], class: &[u32], d: f32) -> Sets {
    let mut sets = Sets::new(pos.len());
    // Exact duplicates first: afterwards every cell holds distinct positions.
    let mut order: Vec<([u32; 4], u32)> = (0..pos.len())
        .filter(|&i| active[i])
        .map(|i| {
            let p = (pos[i] + Vec3::ZERO).to_array().map(f32::to_bits);
            ([p[0], p[1], p[2], class[i]], i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let mut reps: Vec<u32> = Vec::with_capacity(order.len());
    for (k, (key, i)) in order.iter().enumerate() {
        if k > 0 && order[k - 1].0 == *key {
            let low = reps[reps.len() - 1];
            sets.0[*i as usize] = low;
        } else {
            reps.push(*i);
        }
    }
    if d <= 0.0 || reps.len() < 2 {
        return sets;
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for &i in &reps {
        lo = lo.min(pos[i as usize]);
        hi = hi.max(pos[i as usize]);
    }
    let d2 = d * d;
    let near = |a: u32, b: u32| {
        class[a as usize] == class[b as usize]
            && pos[a as usize].distance_squared(pos[b as usize]) <= d2
    };
    // Coarse cells: almost every point is further than `d` from its cell walls, so most
    // points look into one cell only.
    let cell =
        (f64::from((hi - lo).max_element()) / (reps.len() as f64).sqrt()).max(f64::from(d) * 4.0);
    let cell_of = |p: Vec3, c: f64| (p.as_dvec3() / c).floor().as_i64vec3().to_array();
    let grid = |c: f64| {
        let mut g: Vec<([i64; 3], u32)> = reps
            .par_iter()
            .with_min_len(4096)
            .map(|&i| (cell_of(pos[i as usize], c), i))
            .collect();
        g.par_sort_unstable();
        let mut runs: HashMap<[i64; 3], (u32, u32)> = HashMap::with_capacity(g.len() / 2);
        let mut i = 0;
        while i < g.len() {
            let mut j = i + 1;
            while j < g.len() && g[j].0 == g[i].0 {
                j += 1;
            }
            runs.insert(g[i].0, (i as u32, j as u32));
            i = j;
        }
        (g, runs)
    };
    let (g, runs) = grid(cell);
    let crowded = runs.values().any(|(a, b)| b - a > 256);
    if !crowded {
        let pairs: Vec<(u32, u32)> = g
            .par_iter()
            .with_min_len(2048)
            .flat_map_iter(|(c, i)| {
                let p = pos[*i as usize].as_dvec3();
                // A little slack keeps pairs whose rounding crosses a wall.
                let r = f64::from(d) * 1.0001 + cell * 1e-9;
                let lo = ((p - r) / cell).floor().as_i64vec3();
                let hi = ((p + r) / cell).floor().as_i64vec3();
                let mut hits = Vec::new();
                for x in lo.x..=hi.x {
                    for y in lo.y..=hi.y {
                        for z in lo.z..=hi.z {
                            // Each pair is found from its later cell, or within one cell.
                            if [x, y, z] > *c {
                                continue;
                            }
                            let Some(&(a, b)) = runs.get(&[x, y, z]) else {
                                continue;
                            };
                            for (_, k) in &g[a as usize..b as usize] {
                                if k != i && near(*i, *k) {
                                    hits.push((*i, *k));
                                }
                            }
                        }
                    }
                }
                hits
            })
            .collect();
        for (a, b) in pairs {
            sets.join(a, b);
        }
        return sets;
    }
    // Dense input: in cells this small all points of a class weld at once.
    let fine = f64::from(d) / 3f64.sqrt() * 0.9999;
    let (g, runs) = grid(fine);
    let mut cells: Vec<([i64; 3], Vec<(u32, Vec<u32>)>)> = runs
        .iter()
        .map(|(c, &(a, b))| {
            let mut by: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for (_, i) in &g[a as usize..b as usize] {
                by.entry(class[*i as usize]).or_default().push(*i);
            }
            (*c, by.into_iter().collect())
        })
        .collect();
    cells.sort_unstable_by_key(|c| c.0);
    for (_, groups) in &cells {
        for (_, m) in groups {
            m.windows(2).for_each(|w| sets.join(w[0], w[1]));
        }
    }
    for (c, groups) in &cells {
        for o in 0..125i64 {
            let n = [c[0] + o / 25 - 2, c[1] + o / 5 % 5 - 2, c[2] + o % 5 - 2];
            if n <= *c {
                continue;
            }
            let Ok(k) = cells.binary_search_by_key(&n, |c| c.0) else {
                continue;
            };
            for (class_a, a) in groups {
                let Some((_, b)) = cells[k].1.iter().find(|g| g.0 == *class_a) else {
                    continue;
                };
                if sets.find(a[0]) != sets.find(b[0])
                    && let Some((x, y)) = a
                        .iter()
                        .find_map(|x| b.iter().find(|y| near(*x, **y)).map(|y| (*x, *y)))
                {
                    sets.join(x, y);
                }
            }
        }
    }
    sets
}

fn push_id(list: &mut Vec<u32>, id: usize) {
    if list.len() < REPORT_ID_LIMIT {
        list.push(id as u32);
    }
}

/// Welds points that lie within a distance of each other. Corner attributes (UV seams, hard
/// normals) are kept, because they do not live on points.
pub fn fuse(
    geo: &GeoDetail,
    params: &FuseParams,
) -> Result<(GeoDetail, FuseReport, TopoDelta), OpError> {
    if !(params.distance >= 0.0) || params.distance.is_infinite() {
        return Err(bad_param(
            "distance",
            format!("{} is not a finite number >= 0", params.distance),
            "use about a tenth of the shortest edge you want to keep",
        ));
    }
    let mut clock = crate::phase_clock::Phases::start("fuse");
    let n = geo.point_count;
    let pos = positions(geo);
    let refs = point_refs(geo);
    let mut active = mask(geo, GroupDomain::Point, params.group.as_deref(), n)?;
    let mut report = FuseReport::default();
    if !geo.packed_payloads.is_empty() {
        // Packed items own one point each, in order; welding those would break the pairing.
        let mut used = vec![false; n];
        for &p in &refs {
            if let Some(u) = used.get_mut(p as usize) {
                *u = true;
            }
        }
        active.iter_mut().zip(&used).for_each(|(a, u)| *a &= u);
    }
    for (a, p) in active.iter_mut().zip(&pos) {
        if !p.is_finite() {
            report.non_finite_points += 1;
            *a = false;
        }
    }
    let class = match &params.match_attr {
        Some(name) => classes(geo, attr(geo, AttrDomain::Point, name)?, n).0,
        None => vec![0; n],
    };
    clock.lap("read");
    let mut sets = weld(&pos, &active, &class, params.distance);
    clock.lap("weld");
    let root: Vec<u32> = (0..n as u32).map(|i| sets.find(i)).collect();

    // ---- lists of the result ----
    let mut sel = Selection {
        points: (0..n as u32).filter(|&i| root[i as usize] == i).collect(),
        ..Default::default()
    };
    let mut new_id = vec![0u32; n];
    for (new, &old) in sel.points.iter().enumerate() {
        new_id[old as usize] = new as u32;
    }
    let to_new = |p: u32| {
        root.get(p as usize)
            .map_or(u32::MAX, |r| new_id[*r as usize])
    };
    let mut prim_map: Vec<Option<u32>> = Vec::with_capacity(geo.prim_count);
    let mut vert_map: Vec<Option<u32>> = vec![None; geo.vertex_count];
    let mut changed = Vec::new();
    for (p, kind) in geo.primitives.iter().enumerate() {
        let r = prim_range(kind);
        let polygon = matches!(kind, GeoPrimKind::Polygon { .. });
        let first = sel.verts.len();
        for v in r.clone() {
            let q = to_new(refs[v]);
            // Only corners brought together by the weld go; authored repeats stay.
            let same = |u: usize| to_new(refs[u]) == q && refs[u] != refs[v];
            let prev_same = sel.verts.len() > first && {
                let u = sel.verts[sel.verts.len() - 1] as usize;
                same(u)
            };
            let wraps = polygon
                && v + 1 == r.end
                && sel.verts.len() > first + 1
                && same(sel.verts[first] as usize);
            if prev_same || wraps {
                report.corners_removed += 1;
                continue;
            }
            vert_map[v] = Some(sel.verts.len() as u32);
            sel.verts.push(v as u32);
            sel.refs.push(q);
        }
        let count = sel.verts.len() - first;
        let need = if polygon { 3 } else { 2 };
        let lost = count < r.len();
        if params.remove_collapsed && lost && count < need {
            for &v in &sel.verts[first..] {
                vert_map[v as usize] = None;
            }
            report.corners_removed += count;
            sel.verts.truncate(first);
            sel.refs.truncate(first);
            report.prims_removed += 1;
            push_id(&mut report.removed_prim_ids, p);
            prim_map.push(None);
            continue;
        }
        if lost {
            changed.push(sel.prims.len() as u32);
        }
        prim_map.push(Some(sel.prims.len() as u32));
        sel.prims.push((p as u32, count as u32));
    }
    let mut seen = BTreeSet::new();
    for e in &geo.loose_edges {
        let new = e.map(to_new);
        if new[0] != new[1] && seen.insert(crate::selection_raycast::canonical_edge(new[0], new[1]))
        {
            sel.loose.push((new, *e));
        }
    }
    clock.lap("lists");
    let mut out = sel.build(geo);
    clock.lap("build");
    report.points_removed = n - sel.points.len();

    // ---- merged values ----
    if report.points_removed > 0 {
        let members: Vec<(u32, u32)> = {
            let mut m: Vec<(u32, u32)> = root
                .iter()
                .enumerate()
                .filter(|(i, r)| *i as u32 != **r)
                .map(|(i, r)| (*r, i as u32))
                .collect();
            m.par_sort_unstable();
            m
        };
        let mut i = 0;
        while i < members.len() {
            let r = members[i].0;
            let mut j = i;
            while j < members.len() && members[j].0 == r {
                let far = pos[r as usize].distance(pos[members[j].1 as usize]);
                report.max_move = report.max_move.max(far);
                j += 1;
            }
            let new = new_id[r as usize] as usize;
            let all = || std::iter::once(r).chain(members[i..j].iter().map(|m| m.1));
            let count = (j - i + 1) as f32;
            for (name, col) in &geo.point_attrs {
                let how = if name == "P" {
                    params.position
                } else {
                    params.attributes
                };
                if how == FuseRule::Lowest {
                    continue;
                }
                let Some(dst) = out.point_attrs.get_mut(name) else {
                    continue;
                };
                match (col, dst) {
                    (AttrColumn::F32(s), AttrColumn::F32(d)) => {
                        let v = all().map(|k| s.get_or_default(k as usize)).sum::<f32>();
                        d.set(new, v / count);
                    }
                    (AttrColumn::Vec2(s), AttrColumn::Vec2(d)) => {
                        let v = all()
                            .map(|k| bevy_math::Vec2::from_array(s.get_or_default(k as usize)))
                            .sum::<bevy_math::Vec2>();
                        d.set(new, (v / count).to_array());
                    }
                    (AttrColumn::Vec3(s), AttrColumn::Vec3(d)) => {
                        let v = all()
                            .map(|k| Vec3::from_array(s.get_or_default(k as usize)).as_dvec3())
                            .sum::<DVec3>();
                        let normal = geo.get_attr_interp_rule(AttrDomain::Point, name)
                            == AttrInterpRule::RecomputeNormal;
                        let v = if normal {
                            v.normalize_or_zero()
                        } else {
                            v / f64::from(count)
                        };
                        d.set(new, v.as_vec3().to_array());
                    }
                    _ => {}
                }
            }
            for (name, g) in &geo.point_groups {
                if all().any(|k| g.contains(k as usize)) {
                    out.set_group_member(GroupDomain::Point, name, new, true);
                }
            }
            i = j;
        }
    }

    clock.lap("merge values");
    let kept: Vec<Option<u32>> = (0..n)
        .map(|i| (root[i] == i as u32).then(|| new_id[i]))
        .collect();
    let mut delta = TopoDelta::identity();
    delta.add_index_map(TopoDomain::Point, &kept, out.point_count as u32);
    delta.add_index_map(TopoDomain::Vertex, &vert_map, out.vertex_count as u32);
    delta.add_index_map(TopoDomain::Primitive, &prim_map, out.prim_count as u32);
    for p in changed {
        delta.push_modified(TopoDomain::Primitive, p);
    }
    clock.lap("delta");
    Ok((out, report, delta))
}

// ---------------------------------------------------------------------------------------------
// Clean
// ---------------------------------------------------------------------------------------------

/// Parameters of [`clean`]. Steps run in field order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CleanParams {
    /// Remove points with non-finite positions and the primitives that use them.
    pub remove_non_finite: bool,
    /// Remove faces with an area at or below `min_area`, or fewer than three distinct points.
    pub remove_degenerate: bool,
    pub min_area: f32,
    /// Remove faces with the same points as an earlier face, in any winding.
    pub remove_duplicate_faces: bool,
    /// Turn faces so that neighbours agree; closed pieces face outward.
    pub orient: bool,
    /// Give every fan of faces that only touches at a point, or at an edge with more than two
    /// faces, its own points.
    pub split_non_manifold: bool,
    pub remove_unused_points: bool,
    pub remove_empty_groups: bool,
}

impl Default for CleanParams {
    fn default() -> Self {
        Self {
            remove_non_finite: true,
            remove_degenerate: true,
            min_area: 0.0,
            remove_duplicate_faces: true,
            orient: true,
            split_non_manifold: false,
            remove_unused_points: true,
            remove_empty_groups: true,
        }
    }
}

/// Counts per step of [`clean`]. Ids are input primitives (first few only).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanReport {
    pub non_finite_points: usize,
    pub non_finite_prims: usize,
    pub degenerate_prims: usize,
    pub degenerate_ids: Vec<u32>,
    pub duplicate_prims: usize,
    pub duplicate_ids: Vec<u32>,
    pub flipped_prims: usize,
    /// Pieces that cannot be oriented consistently (Moebius-like).
    pub unorientable_pieces: usize,
    pub split_points: usize,
    pub unused_points: usize,
    pub empty_groups: usize,
    /// Edges with more than two faces that remain.
    pub non_manifold_edges: usize,
    /// Edges with one face that remain.
    pub open_edges: usize,
}

/// Removes defects step by step and counts each. Clean input comes back unchanged.
pub fn clean(
    geo: &GeoDetail,
    params: &CleanParams,
) -> Result<(GeoDetail, CleanReport, TopoDelta), OpError> {
    if !(params.min_area >= 0.0) || params.min_area.is_infinite() {
        return Err(bad_param(
            "min_area",
            "it is not a finite number >= 0",
            "use 0",
        ));
    }
    let mut report = CleanReport::default();
    let pos = positions(geo);
    let refs = point_refs(geo);
    let bad_point: Vec<bool> = pos.iter().map(|p| !p.is_finite()).collect();
    report.non_finite_points = bad_point.iter().filter(|b| **b).count();
    let mut keep = vec![true; geo.prim_count];
    let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
    for (p, kind) in geo.primitives.iter().enumerate() {
        let r = prim_range(kind);
        if r.is_empty() && !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let pts = &refs[r];
        let broken = pts
            .iter()
            .any(|q| bad_point.get(*q as usize).copied().unwrap_or(true));
        if broken {
            if params.remove_non_finite {
                keep[p] = false;
                report.non_finite_prims += 1;
            }
            continue;
        }
        if !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let mut sorted = pts.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if params.remove_degenerate {
            let c: Vec<DVec3> = pts.iter().map(|q| pos[*q as usize].as_dvec3()).collect();
            let sum: DVec3 = (1..c.len().max(2) - 1)
                .map(|k| (c[k] - c[0]).cross(c[k + 1] - c[0]))
                .sum();
            let reach = c
                .iter()
                .map(|q| q.distance_squared(c[0]))
                .fold(0.0, f64::max);
            let area = 0.5 * sum.length();
            if sorted.len() < 3 || area <= f64::from(params.min_area).max(reach * 1e-12) {
                keep[p] = false;
                report.degenerate_prims += 1;
                push_id(&mut report.degenerate_ids, p);
                continue;
            }
        }
        if params.remove_duplicate_faces && !seen.insert(sorted) {
            keep[p] = false;
            report.duplicate_prims += 1;
            push_id(&mut report.duplicate_ids, p);
        }
    }

    // ---- orientation ----
    let uses: Vec<_> = edge_uses(geo, &refs)
        .into_iter()
        .filter(|u| keep[u.prim as usize])
        .collect();
    let runs: Vec<&[crate::sop_kit::EdgeUse]> = uses.chunk_by(|a, b| a.key == b.key).collect();
    let mut flip = vec![false; geo.prim_count];
    if params.orient {
        let mut next: Vec<Vec<(u32, bool)>> = vec![Vec::new(); geo.prim_count];
        let mut open = vec![false; geo.prim_count];
        for run in &runs {
            if let [a, b] = run {
                let clash = refs[a.v as usize] == refs[b.v as usize];
                next[a.prim as usize].push((b.prim, clash));
                next[b.prim as usize].push((a.prim, clash));
            } else {
                run.iter().for_each(|u| open[u.prim as usize] = true);
            }
        }
        let mut done = vec![false; geo.prim_count];
        for start in 0..geo.prim_count {
            if done[start] || !keep[start] || next[start].is_empty() {
                continue;
            }
            done[start] = true;
            let mut piece = vec![start];
            let (mut k, mut twisted) = (0, false);
            while k < piece.len() {
                let p = piece[k];
                k += 1;
                for &(q, clash) in &next[p] {
                    let q = q as usize;
                    let want = flip[p] ^ clash;
                    if !done[q] {
                        done[q] = true;
                        flip[q] = want;
                        piece.push(q);
                    } else if flip[q] != want {
                        twisted = true;
                    }
                }
            }
            if twisted {
                // No consistent answer: leave the piece as it was.
                report.unorientable_pieces += 1;
                piece.iter().for_each(|&p| flip[p] = false);
                continue;
            }
            let closed = !piece.iter().any(|&p| open[p]);
            let turn = if closed {
                let o = pos[refs[prim_range(&geo.primitives[start]).start] as usize].as_dvec3();
                let volume: f64 = piece
                    .iter()
                    .map(|&p| {
                        let v = volume6(&pos, &refs, &geo.primitives[p], o);
                        if flip[p] { -v } else { v }
                    })
                    .sum();
                volume < 0.0
            } else {
                // Open sheets keep the winding most faces already have.
                piece.iter().filter(|&&p| flip[p]).count() * 2 > piece.len()
            };
            if turn {
                piece.iter().for_each(|&p| flip[p] = !flip[p]);
            }
        }
        report.flipped_prims = flip.iter().filter(|f| **f).count();
    }

    // ---- point fans ----
    let mut fan_of: Vec<u32> = Vec::new();
    if params.split_non_manifold {
        let mut fans = Sets::new(geo.vertex_count);
        for run in &runs {
            if let [a, b] = run {
                if refs[a.v as usize] == refs[b.v as usize] {
                    fans.join(a.v, b.v);
                    fans.join(a.w, b.w);
                } else {
                    fans.join(a.v, b.w);
                    fans.join(a.w, b.v);
                }
            }
        }
        fan_of = (0..geo.vertex_count as u32).map(|v| fans.find(v)).collect();
    }

    // ---- rebuild ----
    let n = geo.point_count;
    let mut used = vec![false; n];
    for (p, kind) in geo.primitives.iter().enumerate() {
        if keep[p] {
            for v in prim_range(kind) {
                if let Some(u) = used.get_mut(refs[v] as usize) {
                    *u = true;
                }
            }
        }
    }
    for e in &geo.loose_edges {
        for p in e {
            if let Some(u) = used.get_mut(*p as usize) {
                *u = true;
            }
        }
    }
    let has_packed = !geo.packed_payloads.is_empty();
    let mut sel = Selection::default();
    let mut point_map: Vec<Option<u32>> = vec![None; n];
    for p in 0..n {
        let bad = params.remove_non_finite && bad_point[p];
        let unused = params.remove_unused_points && !used[p] && !has_packed;
        if unused && !bad {
            report.unused_points += 1;
        }
        if !bad && !unused {
            point_map[p] = Some(sel.points.len() as u32);
            sel.points.push(p as u32);
        }
    }
    let mut prim_map = vec![None; geo.prim_count];
    let mut vert_map = vec![None; geo.vertex_count];
    let mut fan_point: HashMap<(u32, u32), u32> = HashMap::new();
    let mut taken = vec![false; n];
    let mut created = Vec::new();
    for (p, kind) in geo.primitives.iter().enumerate() {
        if !keep[p] {
            continue;
        }
        prim_map[p] = Some(sel.prims.len() as u32);
        let r = prim_range(kind);
        sel.prims.push((p as u32, r.len() as u32));
        let polygon = matches!(kind, GeoPrimKind::Polygon { .. });
        for k in 0..r.len() {
            // Reversing keeps the first corner first.
            let k = if flip[p] { (r.len() - k) % r.len() } else { k };
            let v = r.start + k;
            let old = refs[v];
            let mut to = point_map.get(old as usize).copied().flatten().unwrap_or(0);
            if polygon && !fan_of.is_empty() {
                to = *fan_point.entry((old, fan_of[v])).or_insert_with(|| {
                    if std::mem::replace(&mut taken[old as usize], true) {
                        let new = sel.points.len() as u32;
                        sel.points.push(old);
                        created.push((new, old));
                        new
                    } else {
                        to
                    }
                });
            }
            vert_map[v] = Some(sel.verts.len() as u32);
            sel.verts.push(v as u32);
            sel.refs.push(to);
        }
    }
    report.split_points = created.len();
    for e in &geo.loose_edges {
        if let [Some(a), Some(b)] = e.map(|p| point_map.get(p as usize).copied().flatten()) {
            sel.loose.push(([a, b], *e));
        }
    }
    let mut out = sel.build(geo);
    for (p, new) in prim_map.iter().enumerate().filter(|(p, _)| flip[*p]) {
        let Some(new) = new else { continue };
        debug_assert!(keep[p]);
        for v in prim_range(&out.primitives[*new as usize]) {
            turn_corner(&mut out, v);
        }
    }
    if params.remove_empty_groups {
        for map in [
            &mut out.point_groups,
            &mut out.edge_groups,
            &mut out.prim_groups,
        ] {
            let before = map.len();
            map.retain(|_, g: &mut GeoGroup| g.count_ones() > 0);
            report.empty_groups += before - map.len();
        }
    }
    let uses = edge_uses(&out, &sel.refs);
    for run in uses.chunk_by(|a, b| a.key == b.key) {
        report.open_edges += usize::from(run.len() == 1);
        report.non_manifold_edges += usize::from(run.len() > 2);
    }

    let mut delta = TopoDelta::identity();
    let base = (sel.points.len() - created.len()) as u32;
    delta.add_index_map(TopoDomain::Point, &point_map, base);
    delta.add_index_map(TopoDomain::Vertex, &vert_map, out.vertex_count as u32);
    delta.add_index_map(TopoDomain::Primitive, &prim_map, out.prim_count as u32);
    for (new, old) in created {
        delta.push_created(TopoDomain::Point, new, Some(old));
    }
    for (p, new) in prim_map.iter().enumerate() {
        if let (true, Some(new)) = (flip[p], new) {
            delta.push_modified(TopoDomain::Primitive, *new);
        }
    }
    Ok((out, report, delta))
}

/// Turns the authored frame of one corner over with its face.
fn turn_corner(geo: &mut GeoDetail, v: usize) {
    if let Some(AttrColumn::Vec3(c)) = geo.vertex_attrs.get_mut("N") {
        c.set(v, (-Vec3::from_array(c.get_or_default(v))).to_array());
    }
    if let Some(AttrColumn::Vec4(c)) = geo.vertex_attrs.get_mut("tangent") {
        let [x, y, z, w] = c.get_or_default(v);
        c.set(v, [x, y, z, -w]);
    }
}

/// Six times the signed volume between `o` and a face.
fn volume6(pos: &[Vec3], refs: &[u32], kind: &GeoPrimKind, o: DVec3) -> f64 {
    let r = prim_range(kind);
    let at = |v: usize| pos[refs[v] as usize].as_dvec3() - o;
    (r.start + 1..r.end.saturating_sub(1))
        .map(|v| at(r.start).dot(at(v).cross(at(v + 1))))
        .sum()
}

// ---------------------------------------------------------------------------------------------
// Measure
// ---------------------------------------------------------------------------------------------

/// Over what [`measure`] adds up.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeasureScope {
    /// One result per face, on primitives.
    Element,
    /// One result per value of this primitive attribute, written on its primitives.
    Piece { attr: String },
    /// One result, on the detail class.
    #[default]
    Whole,
}

/// Parameters of [`measure`]. Empty names are not written.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeasureParams {
    pub scope: MeasureScope,
    pub area_attr: String,
    pub volume_attr: String,
    pub perimeter_attr: String,
    pub centroid_attr: String,
}

impl Default for MeasureParams {
    fn default() -> Self {
        Self {
            scope: MeasureScope::Whole,
            area_attr: "area".into(),
            volume_attr: "volume".into(),
            perimeter_attr: "perimeter".into(),
            centroid_attr: "centroid".into(),
        }
    }
}

/// Totals of one element, piece or geometry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    pub piece: String,
    pub faces: usize,
    pub area: f64,
    /// Signed volume; meaningful when `closed`. Single faces report 0.
    pub volume: f64,
    /// Length of the open border (of a single face: its outline).
    pub perimeter: f64,
    /// Centre of volume when closed, centre of area otherwise.
    pub centroid: [f64; 3],
    pub closed: bool,
}

/// What [`measure`] found.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeasureReport {
    /// Whole geometry or pieces (single faces are only in the attributes).
    pub results: Vec<Measurement>,
    /// Faces left out because a corner is not finite.
    pub skipped_faces: usize,
}

/// Measures without changing anything: per-group totals in double precision.
/// `group_of[p]` numbers the group of primitive `p`.
fn totals(
    geo: &GeoDetail,
    group_of: &[u32],
    names: &[String],
    per_face: bool,
) -> (Vec<Measurement>, usize) {
    let pos = positions(geo);
    let refs = point_refs(geo);
    let mut out: Vec<Measurement> = names
        .iter()
        .map(|n| Measurement {
            piece: n.clone(),
            ..Default::default()
        })
        .collect();
    let mut origin: Vec<Option<DVec3>> = vec![None; names.len()];
    let mut by_area = vec![DVec3::ZERO; names.len()];
    let mut by_volume = vec![DVec3::ZERO; names.len()];
    let mut skipped = 0;
    let mut ok = vec![false; geo.prim_count];
    for (p, kind) in geo.primitives.iter().enumerate() {
        if !matches!(kind, GeoPrimKind::Polygon { .. }) {
            continue;
        }
        let r = prim_range(kind);
        let c: Vec<DVec3> = r.map(|v| pos[refs[v] as usize].as_dvec3()).collect();
        if c.len() < 3 || c.iter().any(|q| !q.is_finite()) {
            skipped += 1;
            continue;
        }
        ok[p] = true;
        let g = group_of[p] as usize;
        // A local origin keeps far-away geometry accurate.
        let o = *origin[g].get_or_insert(c[0]);
        let mut sum = DVec3::ZERO;
        for k in 1..c.len() - 1 {
            sum += (c[k] - c[0]).cross(c[k + 1] - c[0]);
        }
        let n = sum.normalize_or_zero();
        let m = &mut out[g];
        m.faces += 1;
        m.area += sum.length() * 0.5;
        for k in 1..c.len() - 1 {
            let (a, b, d) = (c[0] - o, c[k] - o, c[k + 1] - o);
            // Signed against the face normal, so concave faces come out right.
            let area = (b - a).cross(d - a).dot(n) * 0.5;
            by_area[g] += (a + b + d) / 3.0 * area;
            let v = a.dot(b.cross(d)) / 6.0;
            m.volume += v;
            by_volume[g] += (a + b + d) / 4.0 * v;
        }
        if per_face {
            m.perimeter = (0..c.len())
                .map(|k| c[k].distance(c[(k + 1) % c.len()]))
                .sum();
        }
    }
    if per_face {
        for m in &mut out {
            m.volume = 0.0;
        }
    } else {
        out.iter_mut().for_each(|m| m.closed = m.faces > 0);
        let uses: Vec<(u64, u32)> = edge_uses(geo, &refs)
            .into_iter()
            .filter(|u| ok[u.prim as usize])
            .map(|u| (u.key, group_of[u.prim as usize]))
            .collect();
        for run in uses.chunk_by(|a, b| a.0 == b.0) {
            let [a, b] = [(run[0].0 >> 32) as usize, run[0].0 as u32 as usize];
            let len = pos[a].as_dvec3().distance(pos[b].as_dvec3());
            let mut g: Vec<u32> = run.iter().map(|u| u.1).collect();
            g.sort_unstable();
            for same in g.chunk_by(|a, b| a == b) {
                let m = &mut out[same[0] as usize];
                if same.len() == 1 {
                    m.perimeter += len;
                }
                m.closed &= same.len() % 2 == 0;
            }
        }
    }
    for (g, m) in out.iter_mut().enumerate() {
        let c = if m.closed && m.volume.abs() > 1e-300 {
            by_volume[g] / m.volume
        } else if m.area > 0.0 {
            by_area[g] / m.area
        } else {
            DVec3::ZERO
        };
        m.centroid = (c + origin[g].unwrap_or(DVec3::ZERO)).to_array();
    }
    (out, skipped)
}

/// Writes area, volume, centroid and border length per face, per piece or for the whole.
pub fn measure(geo: &mut GeoDetail, params: &MeasureParams) -> Result<MeasureReport, OpError> {
    let n = geo.prim_count;
    let (domain, group_of, names) = match &params.scope {
        MeasureScope::Element => (
            AttrDomain::Primitive,
            (0..n as u32).collect(),
            vec![String::new(); n],
        ),
        MeasureScope::Piece { attr: name } => {
            let (ids, keys) = classes(geo, attr(geo, AttrDomain::Primitive, name)?, n);
            let names = keys.iter().map(ToString::to_string).collect();
            (AttrDomain::Primitive, ids, names)
        }
        MeasureScope::Whole => (AttrDomain::Detail, vec![0; n], vec![String::new()]),
    };
    let element = params.scope == MeasureScope::Element;
    let (results, skipped_faces) = totals(geo, &group_of, &names, element);
    let row: Vec<usize> = match domain {
        AttrDomain::Detail => vec![0; geo.detail_count],
        _ => group_of.iter().map(|g| *g as usize).collect(),
    };
    let mut put = |name: &str, col: AttrColumn| {
        if !name.is_empty() {
            geo.domain_attrs_mut(domain).insert(name.into(), col);
            geo.set_attr_interp_rule(domain, name, AttrInterpRule::CopyParent);
        }
    };
    let scalar = |f: &dyn Fn(&Measurement) -> f64| {
        AttrColumn::F32(PagedColumn::from_vec(
            row.iter().map(|&r| f(&results[r]) as f32).collect(),
            0.0,
        ))
    };
    put(&params.area_attr, scalar(&|m| m.area));
    if !element {
        put(&params.volume_attr, scalar(&|m| m.volume));
    }
    put(&params.perimeter_attr, scalar(&|m| m.perimeter));
    let c = row
        .iter()
        .map(|&r| results[r].centroid.map(|x| x as f32))
        .collect();
    put(
        &params.centroid_attr,
        AttrColumn::Vec3(PagedColumn::from_vec(c, [0.0; 3])),
    );
    Ok(MeasureReport {
        results: if element { Vec::new() } else { results },
        skipped_faces,
    })
}

/// Splits every polygon off its neighbours: each corner gets its own point.
#[cfg(test)]
pub(crate) fn explode_to_soup(geo: &GeoDetail) -> GeoDetail {
    let refs = point_refs(geo);
    let sel = Selection {
        points: refs.clone(),
        prims: geo
            .primitives
            .iter()
            .enumerate()
            .filter(|(_, k)| matches!(k, GeoPrimKind::Polygon { .. }))
            .map(|(p, k)| (p as u32, prim_range(k).len() as u32))
            .collect(),
        verts: (0..geo.vertex_count as u32).collect(),
        refs: (0..geo.vertex_count as u32).collect(),
        loose: vec![],
    };
    debug_assert_eq!(sel.prims.len(), geo.prim_count);
    let mut out = sel.build(geo);
    set_positions(
        &mut out,
        &refs
            .iter()
            .map(|p| geo.point_position(*p as usize))
            .collect::<Vec<_>>(),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::AttrType;
    use crate::mesh::PolyMesh;
    use crate::primitives::*;

    fn poly(m: &PolyMesh) -> GeoDetail {
        GeoDetail::from_polymesh(m)
    }

    #[test]
    fn soup_welds_back_to_the_closed_mesh() {
        let mut src = poly(&primitive_torus(2.0, 0.5, 40, 24));
        src.set_group_member(GroupDomain::Edge, "tag", 5, true);
        let soup = explode_to_soup(&src);
        assert_eq!(soup.point_count, src.vertex_count);
        let (out, r, delta) = fuse(&soup, &FuseParams::default()).unwrap();
        assert_eq!(
            (out.point_count, out.prim_count, out.edge_table.len()),
            (src.point_count, src.prim_count, src.edge_table.len())
        );
        assert_eq!(r.points_removed, src.vertex_count - src.point_count);
        assert_eq!((r.prims_removed, r.max_move), (0, 0.0));
        let (_, c, _) = clean(&out, &CleanParams::default()).unwrap();
        assert_eq!(
            (c.open_edges, c.non_manifold_edges, c.flipped_prims),
            (0, 0, 0)
        );
        // Corner data, hence UV seams, is untouched, and edge groups follow.
        assert_eq!(out.vertex_attrs["uv0"], src.vertex_attrs["uv0"]);
        assert_eq!(out.edge_groups["tag"].count_ones(), 1);
        let d = delta.domain(TopoDomain::Point).unwrap();
        assert_eq!(d.removed.len(), r.points_removed);
        // The fast edge table equals the reference one.
        let mut slow = out.clone();
        slow.edge_groups.clear();
        slow.rebuild_edge_table();
        assert_eq!(
            (slow.edge_table, slow.edge_index_map),
            (out.edge_table, out.edge_index_map)
        );
    }

    /// Weld result against the all-pairs graph, on sparse, clustered and crowded clouds.
    #[test]
    fn weld_matches_brute_force() {
        for (n, spread, d) in [
            (300, 1.0, 0.08),
            (600, 1.0, 0.0),
            (700, 0.05, 0.004),
            (500, 0.0, 0.1),
            (900, 0.3, 0.2),
        ] {
            let mut g = GeoDetail::new();
            for i in 0..n as u64 {
                let u = |k| crate::sop_kit::unit(crate::sop_kit::hash2(k, i)) as f32;
                let far = if i % 7 == 0 { 1.0 } else { 0.0 };
                g.add_point(Vec3::new(u(1), u(2), u(3)) * spread + Vec3::X * far * 3.0);
            }
            g.ensure_attr(
                AttrDomain::Point,
                "id",
                AttrType::I32,
                AttrInterpRule::CopyParent,
            );
            for i in 0..n {
                g.point_attrs
                    .get_mut("id")
                    .unwrap()
                    .set_value(i, crate::geo_detail::AttrValue::I32((i % 2) as i32));
            }
            for matched in [None, Some("id".to_string())] {
                let mut want = Sets::new(n);
                for a in 0..n {
                    for b in 0..a {
                        if g.point_position(a).distance_squared(g.point_position(b)) <= d * d
                            && (matched.is_none() || a % 2 == b % 2)
                        {
                            want.join(a as u32, b as u32);
                        }
                    }
                }
                let roots: BTreeSet<u32> = (0..n as u32).map(|i| want.find(i)).collect();
                let p = FuseParams {
                    distance: d,
                    match_attr: matched,
                    ..Default::default()
                };
                let (out, _, _) = fuse(&g, &p).unwrap();
                assert_eq!(out.point_count, roots.len(), "n {n} spread {spread} d {d}");
                for (new, old) in roots.iter().enumerate() {
                    assert_eq!(out.point_position(new), g.point_position(*old as usize));
                }
            }
        }
    }

    #[test]
    fn fuse_rules_collapse_and_bad_input() {
        let mut g = GeoDetail::new();
        for x in [0.0, 0.1, 1.0, 2.0] {
            g.add_point(Vec3::X * x);
        }
        g.add_point(Vec3::Y);
        g.add_point(Vec3::splat(f32::NAN));
        g.ensure_attr(AttrDomain::Point, "w", AttrType::F32, AttrInterpRule::Lerp);
        g.point_attrs
            .get_mut("w")
            .unwrap()
            .set_value(1, crate::geo_detail::AttrValue::F32(4.0));
        g.set_group_member(GroupDomain::Point, "b", 1, true);
        g.add_polygon(&[0, 1, 4], &[], None, 0, false);
        g.add_polygon(&[0, 1, 2, 4], &[], None, 0, false);
        let p = FuseParams {
            distance: 0.1,
            position: FuseRule::Average,
            attributes: FuseRule::Average,
            ..Default::default()
        };
        let (out, r, _) = fuse(&g, &p).unwrap();
        assert_eq!(
            (r.points_removed, r.prims_removed, r.non_finite_points),
            (1, 1, 1)
        );
        assert_eq!((r.removed_prim_ids, r.corners_removed), (vec![0], 4));
        assert_eq!(prim_range(&out.primitives[0]).len(), 3);
        assert!((out.point_position(0).x - 0.05).abs() < 1e-7);
        assert_eq!(crate::sop_kit::number(&out.point_attrs["w"], 0), Some(2.0));
        assert!(out.point_groups["b"].contains(0));
        for d in [-1.0, f32::NAN, f32::INFINITY] {
            let p = FuseParams {
                distance: d,
                ..Default::default()
            };
            assert!(fuse(&g, &p).is_err());
        }
        assert_eq!(fuse(&GeoDetail::new(), &p).unwrap().0.point_count, 0);
    }

    #[test]
    fn clean_counts_every_defect_and_leaves_clean_input_alone() {
        let cube = poly(&primitive_cube(1.0));
        let (same, r, delta) = clean(&cube, &CleanParams::default()).unwrap();
        assert!(delta.is_identity());
        assert_eq!((same.point_count, same.prim_count), (8, 6));
        assert_eq!(same.vertex_attrs, cube.vertex_attrs);
        assert_eq!(r, CleanReport::default());

        // One face flipped, one doubled, one without area, one with a NaN, one loose point.
        let mut m = primitive_cube(1.0);
        m.faces[2].verts.reverse();
        let f = m.faces[1].clone();
        m.faces.push(f);
        let v = m.faces[0].verts.clone();
        m.add_face(vec![v[0], v[1], v[0]], vec![[0.0; 2]; 3], false, 0);
        m.add_vertex(Vec3::splat(f32::NAN));
        m.add_face(vec![v[0], v[1], 8], vec![[0.0; 2]; 3], false, 0);
        m.add_vertex(Vec3::splat(5.0));
        let mut g = poly(&m);
        g.prim_groups.insert(
            "empty".into(),
            GeoGroup::new(GroupDomain::Prim, g.prim_count),
        );
        let (out, r, _) = clean(&g, &CleanParams::default()).unwrap();
        assert_eq!(
            r,
            CleanReport {
                non_finite_points: 1,
                non_finite_prims: 1,
                degenerate_prims: 1,
                degenerate_ids: vec![7],
                duplicate_prims: 1,
                duplicate_ids: vec![6],
                flipped_prims: 1,
                unused_points: 1,
                empty_groups: 1,
                ..Default::default()
            }
        );
        assert_eq!((out.point_count, out.prim_count), (8, 6));
        let mut out = out;
        let m = measure(&mut out, &MeasureParams::default()).unwrap();
        assert!(m.results[0].closed && (m.results[0].volume - 1.0).abs() < 1e-9);

        // An inside-out piece turns outward.
        let mut m = primitive_cube(1.0);
        m.faces.iter_mut().for_each(|f| f.verts.reverse());
        assert_eq!(
            clean(&poly(&m), &CleanParams::default())
                .unwrap()
                .1
                .flipped_prims,
            6
        );
    }

    #[test]
    fn non_manifold_fans_get_their_own_points() {
        // Two cubes that share one edge.
        let mut m = primitive_cube(1.0);
        let base = m.positions.clone();
        let mut ids = Vec::new();
        for p in &base {
            let q = *p + Vec3::new(1.0, 1.0, 0.0);
            let known = m.positions.iter().position(|x| x.distance(q) < 1e-6);
            ids.push(known.unwrap_or_else(|| {
                m.positions.push(q);
                m.positions.len() - 1
            }) as u32);
        }
        for f in primitive_cube(1.0).faces {
            let v = f.verts.iter().map(|v| ids[*v as usize]).collect();
            m.add_face(v, f.uvs.clone(), false, 0);
        }
        let g = poly(&m);
        assert_eq!(g.point_count, 14);
        let plain = clean(&g, &CleanParams::default()).unwrap().1;
        assert_eq!(plain.non_manifold_edges, 1);
        let p = CleanParams {
            split_non_manifold: true,
            ..Default::default()
        };
        let (out, r, delta) = clean(&g, &p).unwrap();
        assert_eq!(
            (r.split_points, r.non_manifold_edges, r.open_edges),
            (2, 0, 0)
        );
        assert_eq!(out.point_count, 16);
        assert_eq!(delta.domain(TopoDomain::Point).unwrap().created.len(), 2);
    }

    #[test]
    fn measures_cube_pieces_and_faces() {
        let mut g = poly(&primitive_cube(1.0));
        let r = measure(&mut g, &MeasureParams::default()).unwrap();
        let m = &r.results[0];
        assert!((m.area - 6.0).abs() < 1e-9 && (m.volume - 1.0).abs() < 1e-9);
        assert!(DVec3::from_array(m.centroid).length() < 1e-9);
        assert!(m.closed && m.perimeter == 0.0);
        assert_eq!(
            crate::sop_kit::number(&g.detail_attrs["area"], 0),
            Some(6.0)
        );

        // A thousand boxes far from the origin, each its own piece.
        let mut m = PolyMesh::new();
        for i in 0..1000u32 {
            let base = m.positions.len() as u32;
            let s = 1.0 + (i % 4) as f32;
            let at = Vec3::new(4096.0 + 8.0 * (i % 32) as f32, 8.0 * (i / 32) as f32, 0.0);
            for p in primitive_cube(s).positions {
                m.positions.push(p + at);
            }
            for f in primitive_cube(s).faces {
                let v = f.verts.iter().map(|v| v + base).collect();
                m.add_face(v, f.uvs.clone(), false, i as u16);
            }
        }
        let mut g = poly(&m);
        let r = measure(
            &mut g,
            &MeasureParams {
                scope: MeasureScope::Piece {
                    attr: "material_id".into(),
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r.results.len(), 1000);
        for (i, m) in r.results.iter().enumerate() {
            let s = 1.0 + (i % 4) as f64;
            assert!((m.volume - s.powi(3)).abs() < 1e-9 && (m.area - 6.0 * s * s).abs() < 1e-9);
            let want = [4096.0 + 8.0 * (i % 32) as f64, 8.0 * (i / 32) as f64, 0.0];
            assert!(DVec3::from_array(m.centroid).distance(DVec3::from_array(want)) < 1e-9);
        }
        let p = MeasureParams {
            scope: MeasureScope::Element,
            ..Default::default()
        };
        measure(&mut g, &p).unwrap();
        assert_eq!(
            crate::sop_kit::number(&g.prim_attrs["perimeter"], 7),
            Some(8.0)
        );
    }

    #[test]
    #[ignore = "timing"]
    fn timing_fuse_100k_triangle_soup() {
        let mut m = primitive_torus(2.0, 0.5, 250, 200);
        for f in std::mem::take(&mut m.faces) {
            let v = f.verts;
            m.add_face(vec![v[0], v[1], v[2]], vec![[0.0; 2]; 3], true, 0);
            m.add_face(vec![v[0], v[2], v[3]], vec![[0.0; 2]; 3], true, 0);
        }
        let g = poly(&m);
        let soup = explode_to_soup(&g);
        let t = std::time::Instant::now();
        let (out, _, _) = fuse(&soup, &FuseParams::default()).unwrap();
        println!("fuse {} tris: {:?}", soup.prim_count, t.elapsed());
        assert_eq!(
            (out.point_count, out.edge_table.len()),
            (g.point_count, g.edge_table.len())
        );
    }
}
