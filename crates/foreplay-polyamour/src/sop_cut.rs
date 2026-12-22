// SPDX-License-Identifier: MPL-2.0
//! Edge-loop cut and plane knife (`foreplay-polyamour::sop_cut`, register T11).
//!
//! Licensed under `MPL-2.0`.
//!
//! Original Rust kernels. Houdini's knife / poly-cut / edge-cusp nodes were studied only from
//! public manual pages (see `docs/design/polymour-overhaul/rea/loopcut-knife.md`); no SideFX
//! text, code or assets are reproduced.
//!
//! Both kernels go through the shared modelling output builder of
//! [`crate::sop_modeling`], so they inherit its guarantees: surviving primitives keep their
//! ids, every attribute survives (new points and vertices blend their parents per
//! `AttrInterpRule`), groups follow parents, vertex `N` is recomputed on touched faces, repeat
//! cooks are bit-identical, and each cook returns a [`TopoDelta`].
//!
//! * [`loop_cut`] walks the quad ring through a seed edge (across opposite quad edges, both
//!   ways, until a non-quad, a boundary or the ring closes) and inserts `cuts` parallel edge
//!   loops. Quads stay quads; neighbouring n-gons on the ring ends receive the new points so no
//!   T-junction is left.
//! * [`knife`] splits every polygon that crosses a plane. Crossing points are shared per edge,
//!   so a closed mesh stays watertight. It can keep both sides (grouped), or only one.

use crate::geo_detail::GeoDetail;
use crate::sop_modeling::{
    Blend, Build, Carrier, NewPoly, Poly, collect_polys, emit_topo, half_edges,
};
use crate::topo_delta::TopoDelta;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------------------------------------------
// Loop cut
// ---------------------------------------------------------------------------------------------

/// Parameters of the `LoopCut` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopCutParams {
    /// Seed edge as two point indices; the ring runs across this edge.
    pub edge: [u32; 2],
    /// Number of parallel loops to insert (evenly spaced when more than one).
    pub cuts: u32,
    /// Position of a single cut along the seed edge from `edge[0]` (0..1). Ignored when
    /// `cuts > 1`.
    pub fraction: f32,
}

impl Default for LoopCutParams {
    fn default() -> Self {
        Self {
            edge: [0, 1],
            cuts: 1,
            fraction: 0.5,
        }
    }
}

/// One ring step: quad `poly`, entered across oriented edge `(s, e)`, left across `(s2, e2)`
/// with `s2` on the same side as `s`.
struct RingQuad {
    poly: usize,
    s: u32,
    e: u32,
    s2: u32,
    e2: u32,
}

fn corner_of(poly: &Poly, pt: u32) -> Option<usize> {
    poly.pts.iter().position(|&p| p == pt)
}

/// Given a quad containing oriented edge `(s, e)`, the parallel opposite edge oriented the same
/// way.
fn opposite(poly: &Poly, s: u32, e: u32) -> Option<(u32, u32)> {
    if poly.pts.len() != 4 {
        return None;
    }
    let i = corner_of(poly, s)?;
    let n = 4;
    if poly.pts[(i + 1) % n] == e {
        Some((poly.pts[(i + 3) % n], poly.pts[(i + 2) % n]))
    } else if poly.pts[(i + 3) % n] == e {
        Some((poly.pts[(i + 1) % n], poly.pts[(i + 2) % n]))
    } else {
        None
    }
}

/// Polygons using the undirected edge `{a, b}`.
fn edge_polys(he: &crate::sop_modeling::HalfEdges, a: u32, b: u32) -> Vec<usize> {
    let mut v: Vec<usize> = he
        .get(&(a, b))
        .into_iter()
        .chain(he.get(&(b, a)))
        .flat_map(|l| l.iter().map(|&(p, _)| p))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Inserts `cuts` edge loops across the quad ring through `p.edge`.
///
/// Output groups: `loopcut` (the split quads, prims) and `loopcut_edges` (the new loop edges).
/// Errors if the seed edge does not exist or touches no quad.
pub fn loop_cut(src: &GeoDetail, p: &LoopCutParams) -> Result<(GeoDetail, TopoDelta), String> {
    let polys = collect_polys(src);
    let he = half_edges(&polys);
    let [a, b] = p.edge;
    let seed_polys = edge_polys(&he, a, b);
    if seed_polys.is_empty() {
        return Err(format!(
            "loop cut: edge {a}-{b} is not an edge of a polygon"
        ));
    }
    if !seed_polys.iter().any(|&q| polys[q].pts.len() == 4) {
        return Err(format!("loop cut: edge {a}-{b} touches no quad"));
    }
    // Ring walk in both directions from the seed edge.
    let mut ring: Vec<RingQuad> = Vec::new();
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut oriented: Vec<(u32, u32)> = vec![(a, b)];
    let mut closed = false;
    for (dir, &start_poly) in seed_polys.iter().take(2).enumerate() {
        let (mut s, mut e) = (a, b);
        let mut q = start_poly;
        let mut prev = usize::MAX;
        loop {
            if visited.contains(&q) {
                if dir == 0 && q == seed_polys[0] && prev != usize::MAX {
                    closed = true;
                }
                break;
            }
            let Some((s2, e2)) = opposite(&polys[q], s, e) else {
                break;
            };
            visited.insert(q);
            ring.push(RingQuad {
                poly: q,
                s,
                e,
                s2,
                e2,
            });
            if !oriented.contains(&(s2, e2)) {
                oriented.push((s2, e2));
            }
            let next: Vec<usize> = edge_polys(&he, s2, e2)
                .into_iter()
                .filter(|&x| x != q)
                .collect();
            if next.len() != 1 {
                break;
            }
            prev = q;
            q = next[0];
            s = s2;
            e = e2;
        }
        if closed {
            break;
        }
    }
    let cuts = p.cuts.max(1);
    let fracs: Vec<f32> = if cuts == 1 {
        vec![p.fraction.clamp(1e-4, 1.0 - 1e-4)]
    } else {
        (1..=cuts).map(|j| j as f32 / (cuts + 1) as f32).collect()
    };

    let mut build = Build::identity(src);
    // New points per oriented ring edge, from s to e.
    let mut edge_pts: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    for &(s, e) in &oriented {
        let ids = fracs
            .iter()
            .map(|&t| {
                build.add_pt(
                    Blend::lerp(&Blend::one(s), &Blend::one(e), t),
                    None,
                    Carrier::Edge(s.min(e), s.max(e)),
                )
            })
            .collect();
        edge_pts.insert((s, e), ids);
    }
    let pts_on = |x: u32, y: u32| -> Option<Vec<u32>> {
        if let Some(v) = edge_pts.get(&(x, y)) {
            Some(v.clone())
        } else {
            edge_pts
                .get(&(y, x))
                .map(|v| v.iter().rev().copied().collect())
        }
    };
    let ring_polys: BTreeSet<usize> = ring.iter().map(|r| r.poly).collect();
    let mut loop_edges: Vec<(u32, u32)> = Vec::new();
    for rq in &ring {
        let poly = &polys[rq.poly];
        let vtx_of = |pt: u32| poly.vtx(corner_of(poly, pt).expect("ring corner"));
        let (vs, ve, vs2, ve2) = (vtx_of(rq.s), vtx_of(rq.e), vtx_of(rq.s2), vtx_of(rq.e2));
        let p_ids = pts_on(rq.s, rq.e).expect("ring edge");
        let q_ids = pts_on(rq.s2, rq.e2).expect("ring edge");
        // Lines across the quad, from the s side to the e side.
        let mut lines: Vec<(u32, u32, Blend, Blend)> =
            vec![(rq.s, rq.s2, Blend::one(vs), Blend::one(vs2))];
        for (k, &t) in fracs.iter().enumerate() {
            lines.push((
                p_ids[k],
                q_ids[k],
                Blend::lerp(&Blend::one(vs), &Blend::one(ve), t),
                Blend::lerp(&Blend::one(vs2), &Blend::one(ve2), t),
            ));
            loop_edges.push((p_ids[k], q_ids[k]));
        }
        lines.push((rq.e, rq.e2, Blend::one(ve), Blend::one(ve2)));
        let i = corner_of(poly, rq.s).expect("corner");
        let forward = poly.pts[(i + 1) % 4] == rq.e;
        for j in 0..lines.len() - 1 {
            let (l0, l1) = (&lines[j], &lines[j + 1]);
            let (pts, vtx) = if forward {
                (
                    vec![l0.0, l1.0, l1.1, l0.1],
                    vec![l0.2.clone(), l1.2.clone(), l1.3.clone(), l0.3.clone()],
                )
            } else {
                (
                    vec![l1.0, l0.0, l0.1, l1.1],
                    vec![l1.2.clone(), l0.2.clone(), l0.3.clone(), l1.3.clone()],
                )
            };
            if j == 0 {
                let np = &mut build.polys[rq.poly];
                np.pts = Some(pts);
                np.vtx = vtx;
                np.touched = true;
                np.tags.push("loopcut".into());
            } else {
                build.polys.push(NewPoly {
                    pts: Some(pts),
                    vtx,
                    uv_override: None,
                    src_prim: poly.prim,
                    inherit_groups: true,
                    touched: true,
                    keeps_id: false,
                    tags: vec!["loopcut".into()],
                });
            }
        }
    }
    // Non-ring polygons on a cut edge get the new points inserted (no T-junctions).
    for (pi, poly) in polys.iter().enumerate() {
        if ring_polys.contains(&pi) {
            continue;
        }
        let n = poly.pts.len();
        let mut pts = Vec::with_capacity(n);
        let mut vtx = Vec::with_capacity(n);
        let mut changed = false;
        for c in 0..n {
            let (x, y) = (poly.pts[c], poly.pts[(c + 1) % n]);
            pts.push(x);
            vtx.push(Blend::one(poly.vtx(c)));
            if let Some(ids) = pts_on(x, y) {
                changed = true;
                let m = ids.len();
                for (k, &id) in ids.iter().enumerate() {
                    // Parameter of this point along x -> y.
                    let t = if edge_pts.contains_key(&(x, y)) {
                        fracs[k]
                    } else {
                        1.0 - fracs[m - 1 - k]
                    };
                    pts.push(id);
                    vtx.push(Blend::lerp(
                        &Blend::one(poly.vtx(c)),
                        &Blend::one(poly.vtx((c + 1) % n)),
                        t,
                    ));
                }
            }
        }
        if changed {
            let np = &mut build.polys[poly.prim as usize];
            np.pts = Some(pts);
            np.vtx = vtx;
            np.touched = true;
        }
    }
    for (x, y) in loop_edges {
        build
            .edge_tags
            .push(("loopcut_edges".into(), x.min(y), x.max(y)));
    }
    let _ = closed;
    Ok(emit_topo(build))
}

// ---------------------------------------------------------------------------------------------
// Knife
// ---------------------------------------------------------------------------------------------

/// Which side(s) of the plane [`knife`] keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnifeKeep {
    #[default]
    Both,
    /// Keep the side the normal points to.
    Above,
    Below,
}

/// Parameters of the `Knife` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KnifeParams {
    pub origin: [f32; 3],
    pub normal: [f32; 3],
    pub keep: KnifeKeep,
    /// Distances below this snap onto the plane (no sliver cuts).
    pub snap: f32,
}

impl Default for KnifeParams {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            keep: KnifeKeep::Both,
            snap: 1e-5,
        }
    }
}

/// Splits every polygon crossing the plane. Output groups: `knife_above`, `knife_below`
/// (prims) and `knife_cut` (edges on the plane created by the cut). The part of a split polygon
/// that is kept and listed first (above, unless only below is kept) keeps the primitive id.
/// Concave polygons crossing the plane more than twice are split by plane clipping, which may
/// produce touching parts; that case is not yet handled specially.
pub fn knife(src: &GeoDetail, p: &KnifeParams) -> Result<(GeoDetail, TopoDelta), String> {
    let nrm = Vec3::from_array(p.normal);
    if nrm.length_squared() < 1e-12 {
        return Err("knife: plane normal is zero".into());
    }
    let nrm = nrm.normalize();
    let origin = Vec3::from_array(p.origin);
    let dist: Vec<f32> = (0..src.point_count)
        .map(|i| {
            let d = (src.point_position(i) - origin).dot(nrm);
            if d.abs() < p.snap { 0.0 } else { d }
        })
        .collect();
    let polys = collect_polys(src);
    let mut build = Build::identity(src);
    let mut cut_pt: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut cut_edges: Vec<(u32, u32)> = Vec::new();
    // Every polygon slot, rebuilt: (poly slot index into build.polys, side).
    let mut new_polys: Vec<NewPoly> = Vec::new();
    // Second halves are appended after every surviving primitive so ids stay stable.
    let mut extra: Vec<NewPoly> = Vec::new();
    let keep_above = p.keep != KnifeKeep::Below;
    let keep_below = p.keep != KnifeKeep::Above;
    let identity_polys = std::mem::take(&mut build.polys);
    let mut poly_iter = polys.iter().peekable();
    for (prim, slot) in identity_polys.into_iter().enumerate() {
        let Some(poly) = poly_iter.next_if(|q| q.prim as usize == prim) else {
            new_polys.push(slot); // non-polygon primitive passes through
            continue;
        };
        let n = poly.pts.len();
        let has_above = poly.pts.iter().any(|&q| dist[q as usize] > 0.0);
        let has_below = poly.pts.iter().any(|&q| dist[q as usize] < 0.0);
        if !(has_above && has_below) {
            let above = has_above || !has_below && keep_above;
            let mut np = slot;
            np.tags
                .push(if above { "knife_above" } else { "knife_below" }.into());
            if (above && keep_above) || (!above && keep_below) {
                new_polys.push(np);
            }
            continue;
        }
        // Clip into both sides, sharing crossing points per edge.
        let mut sides: [(Vec<u32>, Vec<Blend>); 2] = Default::default();
        let mut on_plane: Vec<u32> = Vec::new();
        for c in 0..n {
            let x = poly.pts[c];
            let y = poly.pts[(c + 1) % n];
            let (dx, dy) = (dist[x as usize], dist[y as usize]);
            let vx = Blend::one(poly.vtx(c));
            if dx >= 0.0 {
                sides[0].0.push(x);
                sides[0].1.push(vx.clone());
            }
            if dx <= 0.0 {
                sides[1].0.push(x);
                sides[1].1.push(vx.clone());
            }
            if dx == 0.0 {
                on_plane.push(x);
            }
            if (dx > 0.0 && dy < 0.0) || (dx < 0.0 && dy > 0.0) {
                let t = dx / (dx - dy);
                let key = (x.min(y), x.max(y));
                let id = *cut_pt.entry(key).or_insert_with(|| {
                    let (lo, hi, tt) = if x < y { (x, y, t) } else { (y, x, 1.0 - t) };
                    build.add_pt(
                        Blend::lerp(&Blend::one(lo), &Blend::one(hi), tt),
                        None,
                        Carrier::Edge(lo, hi),
                    )
                });
                let vb = Blend::lerp(&vx, &Blend::one(poly.vtx((c + 1) % n)), t);
                sides[0].0.push(id);
                sides[0].1.push(vb.clone());
                sides[1].0.push(id);
                sides[1].1.push(vb);
                on_plane.push(id);
            }
        }
        if on_plane.len() == 2 {
            cut_edges.push((on_plane[0], on_plane[1]));
        }
        let mut first = true;
        for (k, (pts, vtx)) in sides.into_iter().enumerate() {
            let above = k == 0;
            if pts.len() < 3 || (above && !keep_above) || (!above && !keep_below) {
                continue;
            }
            let target = if first { &mut new_polys } else { &mut extra };
            target.push(NewPoly {
                pts: Some(pts),
                vtx,
                uv_override: None,
                src_prim: poly.prim,
                inherit_groups: true,
                touched: true,
                keeps_id: first,
                tags: vec![if above { "knife_above" } else { "knife_below" }.into()],
            });
            first = false;
        }
    }
    new_polys.extend(extra);
    build.polys = new_polys;
    for (x, y) in cut_edges {
        build
            .edge_tags
            .push(("knife_cut".into(), x.min(y), x.max(y)));
    }
    Ok(emit_topo(build))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoPrimKind};
    use crate::primitives::{primitive_cube, primitive_cylinder, primitive_grid};
    use crate::sop_modeling::manifold_report;
    use crate::topo_delta::TopoDomain;

    fn cube_with_cd() -> GeoDetail {
        let mut g = GeoDetail::from_polymesh(&primitive_cube(1.0));
        g.ensure_attr(
            AttrDomain::Point,
            "Cd",
            AttrType::Vec3,
            AttrInterpRule::Lerp,
        );
        for p in 0..g.point_count {
            let pos = g.point_position(p);
            if let Some(AttrColumn::Vec3(c)) = g.point_attrs.get_mut("Cd") {
                c.set(p, (pos + 0.5).to_array());
            }
        }
        g
    }

    fn volume(geo: &GeoDetail) -> f32 {
        collect_polys(geo)
            .iter()
            .map(|p| {
                let pos: Vec<Vec3> = p
                    .pts
                    .iter()
                    .map(|&q| geo.point_position(q as usize))
                    .collect();
                (1..pos.len() - 1)
                    .map(|i| pos[0].dot(pos[i].cross(pos[i + 1])) / 6.0)
                    .sum::<f32>()
            })
            .sum()
    }

    fn all_quads(g: &GeoDetail) -> bool {
        g.primitives
            .iter()
            .all(|p| matches!(p, GeoPrimKind::Polygon { vert_count: 4, .. }))
    }

    #[test]
    fn loop_cut_cube_keeps_quads_attributes_and_volume() {
        let cube = cube_with_cd();
        for cuts in [1u32, 3] {
            let (out, delta) = loop_cut(
                &cube,
                &LoopCutParams {
                    edge: [0, 1],
                    cuts,
                    fraction: 0.25,
                },
            )
            .unwrap();
            assert_eq!(out.prim_count, 6 + 4 * cuts as usize);
            assert!(all_quads(&out));
            let r = manifold_report(&out);
            assert!(r.is_watertight(), "{r:?}");
            assert!((volume(&out) - 1.0).abs() < 1e-5);
            assert_eq!(out.point_count, 8 + 4 * cuts as usize);
            // Linear colour is reproduced exactly on new points.
            if let Some(AttrColumn::Vec3(c)) = out.point_attrs.get("Cd") {
                for p in 0..out.point_count {
                    let want = out.point_position(p) + 0.5;
                    assert!((Vec3::from_array(c.get_or_default(p)) - want).length() < 1e-5);
                }
            }
            // The loops lie at x = const planes; single cut at the fraction.
            if cuts == 1 {
                for p in 8..out.point_count {
                    assert!((out.point_position(p).x - (-0.5 + 0.25)).abs() < 1e-5);
                }
            }
            assert_eq!(
                out.edge_groups["loopcut_edges"].count_ones(),
                4 * cuts as usize
            );
            let created = &delta.domain(TopoDomain::Point).unwrap().created;
            assert_eq!(created.len(), 4 * cuts as usize);
            assert!(created.iter().all(|c| c.parent.is_some()));
            // Surviving prims keep their ids.
            assert!(
                delta
                    .domain(TopoDomain::Primitive)
                    .is_none_or(|d| d.removed.is_empty())
            );
        }
    }

    #[test]
    fn loop_cut_open_grid_and_cylinder_ngon_ends() {
        let grid = GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 3, 3));
        let (out, _) = loop_cut(
            &grid,
            &LoopCutParams {
                edge: [1, 2],
                cuts: 2,
                fraction: 0.5,
            },
        )
        .unwrap();
        assert_eq!(out.prim_count, 9 + 6);
        assert!(all_quads(&out));
        let r = manifold_report(&out);
        assert_eq!(r.degenerate_polygons, 0);
        assert_eq!(r.inconsistent_edges, 0);
        assert_eq!(r.boundary_edges, 12 + 4);
        // Rim edge on a cylinder: the ring runs down one side quad and ends at both caps,
        // which receive the new points (no T-junctions).
        let cyl = GeoDetail::from_polymesh(&primitive_cylinder(1.0, 2.0, 8));
        assert!(manifold_report(&cyl).is_watertight());
        let (c2, _) = loop_cut(
            &cyl,
            &LoopCutParams {
                edge: [0, 1],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(manifold_report(&c2).is_watertight());
        assert_eq!(c2.prim_count, cyl.prim_count + 1);
        // Vertical edge: a closed horizontal ring around the side.
        let (c3, _) = loop_cut(
            &cyl,
            &LoopCutParams {
                edge: [0, 8],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(manifold_report(&c3).is_watertight());
        assert_eq!(c3.prim_count, cyl.prim_count + 8);
        assert_eq!(
            c3,
            loop_cut(
                &cyl,
                &LoopCutParams {
                    edge: [0, 8],
                    ..Default::default()
                }
            )
            .unwrap()
            .0
        );
        assert!(
            loop_cut(
                &cyl,
                &LoopCutParams {
                    edge: [0, 5],
                    ..Default::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn knife_splits_cube_watertight_and_keeps_one_side() {
        let cube = cube_with_cd();
        let p = KnifeParams {
            origin: [0.0, 0.1, 0.0],
            ..Default::default()
        };
        let (both, delta) = knife(&cube, &p).unwrap();
        assert!(manifold_report(&both).is_watertight());
        assert!((volume(&both) - 1.0).abs() < 1e-5);
        assert_eq!(both.prim_count, 10);
        assert_eq!(both.prim_groups["knife_above"].count_ones(), 5);
        assert_eq!(both.prim_groups["knife_below"].count_ones(), 5);
        assert_eq!(both.edge_groups["knife_cut"].count_ones(), 4);
        assert_eq!(
            delta.domain(TopoDomain::Primitive).unwrap().created.len(),
            4
        );
        assert_eq!(delta.domain(TopoDomain::Point).unwrap().created.len(), 4);
        let (above, _) = knife(
            &cube,
            &KnifeParams {
                keep: KnifeKeep::Above,
                ..p.clone()
            },
        )
        .unwrap();
        let r = manifold_report(&above);
        assert_eq!(r.boundary_edges, 4);
        assert_eq!(r.orphan_points, 0);
        assert!((0..above.point_count).all(|i| above.point_position(i).y >= 0.1 - 1e-5));
        assert_eq!(above.prim_count, 5);
        // Tilted plane, repeat cooks are bit-identical.
        let tilt = KnifeParams {
            normal: [0.3, 1.0, -0.2],
            ..Default::default()
        };
        let (t1, _) = knife(&cube, &tilt).unwrap();
        assert!(manifold_report(&t1).is_watertight());
        assert_eq!(t1, knife(&cube, &tilt).unwrap().0);
    }
}
