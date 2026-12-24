// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Gate: the posterior/underside perineum bed — welded dense patch, external
//! anus on the corrected reference arc, pore + pucker, perineal raphe.
//!
//! `cargo test -p foreplay-people --test perineum_anus_gate`

use foreplay_people::perineum_bed::{ANUS_PORE_RADIUS, ANUS_RIM_RADIUS};
use foreplay_people::{Motion, Person, PersonRecipe};
use std::collections::{HashMap, HashSet};

fn recipe() -> PersonRecipe {
    PersonRecipe::woman(12, 1.66, 60.0)
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn bary_point(pts: &[[f32; 3]], t: [u32; 3], w: [f32; 3]) -> [f32; 3] {
    let mut q = [0.0f32; 3];
    for k in 0..3 {
        for c in 0..3 {
            q[c] += w[k] * pts[t[k] as usize][c];
        }
    }
    q
}

#[test]
fn perineum_bed_is_welded_disjoint_and_pose_exact() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().expect("woman must have a perineum bed");
    let bed = p.skin_bed.as_ref().expect("anterior bed");
    let tris = p.triangles();
    let rest = p.rest_skin();
    assert!(b.hidden.len() >= 64, "perineum block too small: {}", b.hidden.len());
    assert!(b.vertex_count() > 2000);
    assert!(b.triangles.len() > 4000);

    // Disjoint from the anterior bed and the vulva aperture: no shared hidden
    // body triangle, no hidden body vertex on the anterior bed's boundary.
    let hid: HashSet<u32> = b.hidden.iter().copied().collect();
    let ahid: HashSet<u32> = bed.hidden.iter().copied().collect();
    assert!(hid.is_disjoint(&ahid), "perineum and anterior beds hide the same body triangle");
    let ap: HashSet<u32> = p.pelvic.aperture_triangles.iter().copied().collect();
    assert!(hid.is_disjoint(&ap), "perineum bed hides a vulva aperture triangle");
    let mut ahv: HashSet<u32> = HashSet::new();
    for &ti in &bed.hidden {
        for &v in &tris[ti as usize] {
            ahv.insert(v);
        }
    }
    let mut bhv: HashSet<u32> = HashSet::new();
    for &ti in &b.hidden {
        for &v in &tris[ti as usize] {
            assert!(!ahv.contains(&v), "perineum block touches anterior-bed vertex {v}");
            bhv.insert(v);
        }
    }

    // Boundary: zero local offset, a zero barycentric coordinate, exactly on
    // the host edge (rest) and on the posed host edge (Walk 0.3 s).
    let mut edge_use: HashMap<(u32, u32), u32> = HashMap::new();
    for &ti in &b.hidden {
        let t = tris[ti as usize];
        for k in 0..3 {
            let (a, c) = (t[k], t[(k + 1) % 3]);
            let e = if a < c { (a, c) } else { (c, a) };
            *edge_use.entry(e).or_insert(0) += 1;
        }
    }
    let boundary_edges: HashSet<(u32, u32)> =
        edge_use.iter().filter(|&(_, &n)| n == 1).map(|(&e, _)| e).collect();
    assert!(boundary_edges.len() >= 24, "block boundary too short: {}", boundary_edges.len());
    let (placed_rest, _) = b.place(&rest);
    let mut boundary_count = 0usize;
    for i in 0..b.vertex_count() {
        assert!(
            dist(placed_rest[i], b.rest_positions[i]) < 2e-5,
            "place(rest) != rest position at {i}"
        );
        if !b.is_boundary(i) {
            continue;
        }
        boundary_count += 1;
        let (tri, bary, local) = b.host_bind(i);
        let lo = (local[0] * local[0] + local[1] * local[1] + local[2] * local[2]).sqrt();
        assert!(lo < 1e-9, "boundary vertex {i} has local offset {lo}");
        let zeros = (0..3).filter(|&k| bary[k].abs() < 1e-6).count();
        assert!(zeros >= 1, "boundary vertex {i} is not on a host edge ({bary:?})");
        let t = tris[tri as usize];
        assert!(
            dist(bary_point(&rest, t, bary), b.rest_positions[i]) < 1e-6,
            "boundary vertex {i} not on the rest host edge"
        );
        if zeros == 1 {
            // The host edge under this vertex must be a block boundary edge.
            let zi = (0..3).find(|&k| bary[k].abs() < 1e-6).unwrap();
            let a = t[(zi + 1) % 3];
            let c = t[(zi + 2) % 3];
            let e = if a < c { (a, c) } else { (c, a) };
            assert!(boundary_edges.contains(&e), "boundary vertex {i} on a non-boundary edge");
        }
    }
    assert!(boundary_count >= 64, "too few boundary vertices: {boundary_count}");

    // Every kept body triangle across a boundary edge (welded, no crack).
    for &(a, c) in &boundary_edges {
        let shared = tris
            .iter()
            .enumerate()
            .filter(|(i, t)| !hid.contains(&(*i as u32)) && t.contains(&a) && t.contains(&c))
            .count();
        assert!(shared >= 1, "boundary edge {a}-{c} has no kept body triangle across it");
    }

    // Posed: boundary stays barycentric on the posed host edge.
    let skin = p.animate(Motion::Walk, 0.3).unwrap();
    let moved = skin.iter().zip(&rest).map(|(a, c)| dist(*a, *c)).fold(0.0f32, f32::max);
    assert!(moved > 0.002, "walk pose did not move the skin");
    let (placed, _) = b.place(&skin);
    for i in 0..b.vertex_count() {
        if !b.is_boundary(i) {
            continue;
        }
        let (tri, bary, _) = b.host_bind(i);
        let q = bary_point(&skin, tris[tri as usize], bary);
        assert!(
            dist(placed[i], q) < 1e-5,
            "posed boundary vertex {i} leaves the posed body edge by {}",
            dist(placed[i], q)
        );
    }
}

#[test]
fn perineum_anus_is_on_the_corrected_arc_with_pore_pucker_and_raphe() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    let t = foreplay_people::crotch::targets(py, pz, h);
    let c = b.anus_center();

    // Position: the corrected reference arc (addenda 2/3) — anus above the
    // fourchette, 70–76 mm behind it, NOT the old y_pubis − 0.055 h anchor.
    assert!((c[0]).abs() < 1e-6, "anus not on the midline: x {}", c[0]);
    assert!((c[1] - t[2].1).abs() < 0.0005, "anus y {} != ref {}", c[1], t[2].1);
    assert!((c[2] - t[2].0).abs() < 0.0005, "anus z {} != ref {}", c[2], t[2].0);
    assert!(c[1] > t[0].1 + 0.015, "anus should be above the fourchette");
    assert!(t[0].0 - c[2] > 0.065 && t[0].0 - c[2] < 0.080, "fourchette-anus depth {}", t[0].0 - c[2]);
    let legacy = [0.0, py - 0.055 * h, pz - 0.030 * h];
    assert!(
        dist(c, legacy) > 0.08,
        "anus is still on the legacy tet anchor (distance {})",
        dist(c, legacy)
    );

    // External ring: an annulus of vertices around the pore, all 12 angular
    // sectors populated.
    let mut sectors = [false; 12];
    let mut ring_n = 0usize;
    let mut floor = 0.0f32;
    let mut nf = 0usize;
    let mut rim = 0.0f32;
    let mut nr = 0usize;
    let mut bins: HashMap<i32, Vec<f32>> = HashMap::new();
    for i in 0..b.vertex_count() {
        let q = b.rest_positions[i];
        let dx = q[0] - c[0];
        let dz = q[2] - c[2];
        let r = (dx * dx + dz * dz).sqrt();
        if r < 1.4e-3 {
            floor += q[1];
            nf += 1;
        }
        if r > 3.5e-3 && r < 5.2e-3 {
            rim += q[1];
            nr += 1;
        }
        if r > 1.5e-3 && r < 5.6e-3 {
            let th = dz.atan2(dx);
            let s = (((th + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * 12.0)
                .floor() as usize
                % 12;
            sectors[s] = true;
            ring_n += 1;
        }
        if r > 1.6e-3 && r < 3.4e-3 {
            bins.entry((r * 4000.0).round() as i32).or_default().push(q[1]);
        }
    }
    assert!(ring_n > 80, "external anus ring has too few vertices: {ring_n}");
    assert_eq!(sectors.iter().filter(|s| **s).count(), 12, "anus ring has angular gaps");
    assert!(nf > 3 && nr > 20, "pore/rim sampling too sparse ({nf}/{nr})");

    // Pore depth: the pore floor is pushed inward (up, into the body) at
    // least 2 mm relative to the rim; ~5 mm design depth.
    let depth = floor / nf as f32 - rim / nr as f32;
    assert!(depth > 0.002, "anus pore is not deep enough: {:.2} mm", depth * 1000.0);
    assert!(depth < 0.012, "anus pore is a crater: {:.2} mm", depth * 1000.0);
    // Round-22 sweep: rim upper bound 6.0 → 8.0 mm (old 0.006) because the
    // reference-distance score improved at 7.0 mm; pore bound unchanged.
    assert!(ANUS_PORE_RADIUS > 0.0014 && ANUS_RIM_RADIUS < 0.008, "pore/rim radius out of the design band");

    // Pucker: fold amplitude across a narrow radius band (same-radius
    // vertices at different angles differ by the radial crease).
    let mut span = 0.0f32;
    for v in bins.values() {
        let mx = v.iter().cloned().fold(f32::MIN, f32::max);
        let mn = v.iter().cloned().fold(f32::MAX, f32::min);
        span = span.max(mx - mn);
    }
    assert!(span > 0.0005, "anus pucker folds below 0.5 mm: {:.3} mm", span * 1000.0);
    assert!(span < 0.004, "anus pucker folds too loud: {:.3} mm", span * 1000.0);

    // Midline arc from the anus forward: the sheet follows crotch::arc_y.
    let mut worst = 0.0f32;
    let mut raphed = 0.0f32;
    for zi in 0..10 {
        let z = 0.0 + 0.0042 * zi as f32;
        let mut best = (f32::MAX, 0usize);
        for i in 0..b.vertex_count() {
            let q = b.rest_positions[i];
            let dd = (q[2] - z).powi(2) + q[0].powi(2) * 4.0;
            if dd < best.0 {
                best = (dd, i);
            }
        }
        let q = b.rest_positions[best.1];
        let arc = foreplay_people::crotch::arc_y(z, t);
        let e = (q[1] - arc).abs();
        worst = worst.max(e);
        // the raphe is a low midline ridge: the midline sits just BELOW the
        // arc (toward the viewer) while the arc holds.
        raphed = raphed.min(q[1] - arc);
        assert!(
            q[0].abs() < 0.001,
            "midline sample z {z} left the midline (x {})",
            q[0]
        );
    }
    assert!(worst < 0.0008, "midline leaves the corrected arc by {:.2} mm", worst * 1000.0);
    assert!(raphed < -0.00005, "no midline raphe ridge visible off the arc: {raphed}");

    // The raphe bump is narrow: a vertex at |x|≈2 mm on the same z sits
    // measurably closer to the arc than the midline (within 0.15 mm).
    let mut rail: Vec<f32> = Vec::new();
    for i in 0..b.vertex_count() {
        let q = b.rest_positions[i];
        if q[2] > 0.012 && q[2] < 0.030 && q[0] > 0.0014 && q[0] < 0.0030 {
            rail.push(q[1] - foreplay_people::crotch::arc_y(q[2], t));
        }
    }
    assert!(!rail.is_empty(), "no flank samples beside the raphe");
    let flank = rail.iter().sum::<f32>() / rail.len() as f32;
    assert!(
        flank > raphed + 0.00005,
        "raphe is not a narrow ridge: midline {raphed} flank {flank}"
    );
}

#[test]
fn perineum_bed_is_a_closed_welded_manifold_patch() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let n = b.vertex_count();
    let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
    let mut undirected: HashMap<(u32, u32), u32> = HashMap::new();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(par: &mut Vec<usize>, mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }
    for t in &b.triangles {
        assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2], "degenerate index triangle {t:?}");
        for k in 0..3 {
            *directed.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            let a = t[k];
            let c = t[(k + 1) % 3];
            let e = if a < c { (a, c) } else { (c, a) };
            *undirected.entry(e).or_insert(0) += 1;
            let ra = find(&mut parent, a as usize);
            let rc = find(&mut parent, c as usize);
            if ra != rc {
                parent[ra] = rc;
            }
        }
    }
    assert!(directed.values().all(|&v| v == 1), "duplicate directed edge (non-manifold / folded winding)");
    assert!(
        undirected.values().all(|&v| v == 2 || v == 1),
        "an edge is shared by more than two perineum triangles (non-manifold)"
    );
    let boundary_edges: Vec<(u32, u32)> =
        undirected.iter().filter(|&(_, &v)| v == 1).map(|(&e, _)| e).collect();
    let mut bverts: HashSet<u32> = HashSet::new();
    for &(a, c) in &boundary_edges {
        bverts.insert(a);
        bverts.insert(c);
    }
    let flagged: HashSet<u32> = (0..n as u32)
        .filter(|&i| b.is_boundary(i as usize) || b.is_open_rim(i as usize))
        .collect();
    assert_eq!(bverts, flagged, "boundary edges and boundary vertex flags disagree");
    // One connected patch.
    let root = find(&mut parent, 0);
    assert!(
        (1..n).all(|i| find(&mut parent, i) == root),
        "perineum bed is not one connected patch"
    );
    // No degenerate (zero-area) triangle.
    let mut tiny = 0usize;
    for t in &b.triangles {
        let a = b.rest_positions[t[0] as usize];
        let c = b.rest_positions[t[1] as usize];
        let d = b.rest_positions[t[2] as usize];
        let u = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let ar = (u[1] * v[2] - u[2] * v[1]).powi(2)
            + (u[2] * v[0] - u[0] * v[2]).powi(2)
            + (u[0] * v[1] - u[1] * v[0]).powi(2);
        if ar.sqrt() * 0.5 < 1e-11 {
            tiny += 1;
        }
    }
    assert_eq!(tiny, 0, "{tiny} zero-area perineum triangles");
}

/// Pass 2: the perineum bed's dense sheet must not cross itself. The old
/// world-space y(x,z) field collapsed the crotch's xz folds onto one graph
/// (57784-115921 pairs). The topology-space bulge is 0 pairs at rest; see
/// `docs/people/anus-perineum-bed-pass-2.md`.
#[test]
fn perineum_bed_has_no_self_intersections() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let (pairs, _) = count_self_intersections(&b.rest_positions, &b.triangles);
    assert_eq!(pairs, 0, "perineum bed self-intersection pairs: {pairs}");
}

/// Pass 3: the bespoke bed must also stay self-intersection-free when the
/// hip is posed.  The host-skin weight pin (`couple_perineum_skin_weights`)
/// makes the whole host block ride the sacrum as one piece, so the dense
/// sheet is a rigid motion of its rest shape at Walk 0.3 s (0 pairs; was
/// 1,521 before the pin).
#[test]
fn perineum_bed_has_no_self_intersections_when_posed() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let skin = p.animate(Motion::Walk, 0.3).unwrap();
    let (pp, _) = b.place(&skin);
    let (pairs, _) = count_self_intersections(&pp, &b.triangles);
    assert_eq!(pairs, 0, "posed perineum bed self-intersection pairs: {pairs}");
}

fn count_self_intersections(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> (usize, usize) {
    fn seg_tri(o: [f32; 3], d: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let pv = [
            d[1] * e2[2] - d[2] * e2[1],
            d[2] * e2[0] - d[0] * e2[2],
            d[0] * e2[1] - d[1] * e2[0],
        ];
        let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if det.abs() < 1e-16 {
            return false;
        }
        let inv = 1.0 / det;
        let tv = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        let u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) * inv;
        if !(1e-7..=1.0 - 1e-7).contains(&u) {
            return false;
        }
        let q = [
            tv[1] * e1[2] - tv[2] * e1[1],
            tv[2] * e1[0] - tv[0] * e1[2],
            tv[0] * e1[1] - tv[1] * e1[0],
        ];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < 1e-7 || u + v > 1.0 - 1e-7 {
            return false;
        }
        let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        t > 1e-6 && t < 1.0 - 1e-6
    }
    let cs = 0.005f32;
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    let mut boxes = vec![[[0f32; 3]; 2]; tris.len()];
    for (ti, t) in tris.iter().enumerate() {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for &v in t {
            let q = pos[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        boxes[ti] = [lo, hi];
        for ix in (lo[0] / cs).floor() as i32..=(hi[0] / cs).floor() as i32 {
            for iy in (lo[1] / cs).floor() as i32..=(hi[1] / cs).floor() as i32 {
                for iz in (lo[2] / cs).floor() as i32..=(hi[2] / cs).floor() as i32 {
                    grid.entry((ix, iy, iz)).or_default().push(ti as u32);
                }
            }
        }
    }
    let mut pairs = 0usize;
    for (ti, t) in tris.iter().enumerate() {
        let [lo, hi] = boxes[ti];
        for ix in (lo[0] / cs).floor() as i32..=(hi[0] / cs).floor() as i32 {
            for iy in (lo[1] / cs).floor() as i32..=(hi[1] / cs).floor() as i32 {
                for iz in (lo[2] / cs).floor() as i32..=(hi[2] / cs).floor() as i32 {
                    let Some(v) = grid.get(&(ix, iy, iz)) else { continue };
                    for &tj in v {
                        let tj = tj as usize;
                        if tj <= ti {
                            continue;
                        }
                        let u = tris[tj];
                        if t.iter().any(|x| u.contains(x)) {
                            continue;
                        }
                        let [b0, b1] = boxes[tj];
                        if lo[0] > b1[0] || b0[0] > hi[0] || lo[1] > b1[1] || b0[1] > hi[1] || lo[2] > b1[2] || b0[2] > hi[2] {
                            continue;
                        }
                        let a = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                        let bb = [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]];
                        let mut hit = false;
                        for k in 0..3 {
                            let o = a[k];
                            let e = a[(k + 1) % 3];
                            let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
                            if seg_tri(o, d, bb[0], bb[1], bb[2]) {
                                hit = true;
                                break;
                            }
                            let o = bb[k];
                            let e = bb[(k + 1) % 3];
                            let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
                            if seg_tri(o, d, a[0], a[1], a[2]) {
                                hit = true;
                                break;
                            }
                        }
                        if hit {
                            pairs += 1;
                        }
                    }
                }
            }
        }
    }
    (pairs, tris.len())
}

/// Pass 4: the dense bed must not cross the kept body at rest. The pass-3
/// count was 1; after the vulva minora/visibility work moved the anterior
/// bed's hidden set, the flat front window crossed two kept triangles
/// (2 rest, 3 Walk 0.3 s). The shaped front window (midline keeps 78 mm,
/// lateral front stops at 40 mm) restores 0.
#[test]
fn perineum_bed_has_no_rest_seam_crossings_with_kept_body() {
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let skin = p.rest_skin();
    let tris = p.triangles();
    let ab = p.skin_bed.as_ref().unwrap();
    let mut hid = vec![false; tris.len()];
    for &t in &b.hidden {
        hid[t as usize] = true;
    }
    for &t in &ab.hidden {
        hid[t as usize] = true;
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for q in &b.rest_positions {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let mut body: Vec<[f32; 3]> = Vec::new();
    let mut btris: Vec<[u32; 3]> = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        if hid[ti] {
            continue;
        }
        let (a, c, d) = (skin[t[0] as usize], skin[t[1] as usize], skin[t[2] as usize]);
        let mn = [a[0].min(c[0]).min(d[0]), a[1].min(c[1]).min(d[1]), a[2].min(c[2]).min(d[2])];
        let mx = [a[0].max(c[0]).max(d[0]), a[1].max(c[1]).max(d[1]), a[2].max(c[2]).max(d[2])];
        if mn[0] > hi[0] || mx[0] < lo[0] || mn[1] > hi[1] || mx[1] < lo[1] || mn[2] > hi[2] || mx[2] < lo[2] {
            continue;
        }
        let k = body.len() as u32;
        btris.push([k, k + 1, k + 2]);
        body.extend_from_slice(&[a, c, d]);
    }
    let (crossings, contacts) = foreplay_people::perineum_bed::count_seam_crossings(
        &b.rest_positions,
        &b.triangles,
        &body,
        &btris,
    );
    assert_eq!(crossings, 0, "perineum bed crosses the kept body in {crossings} rest triangle pairs");
    assert!(contacts > 0, "expected welded boundary contact, got {contacts}");
}

/// Pass 6: the old closed funnel floor is cut open. The perineum bed's
/// 8-vertex aperture ring (the funnel floor, `open_rim`) is the seam contract
/// with the tet anal canal's mouth ring: same centre, same radius, same
/// horizontal plane, one-to-one within the 0.2 mm stature-scale residual.
/// The pet anal canal's deep ring is still `anal_canal_deep`; the pucker and
/// the quadrant sleeve are unchanged.
#[test]
fn perineum_anus_aperture_is_welded_to_the_tet_anal_canal() {
    use foreplay_anatomy::pelvic_system::{self, PelvicSex, with_pelvic_system};
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    let c = b.anus_center();
    let helper = pelvic_system::anal_intro_center(h, py, pz);
    assert!(
        dist(c, helper) < 1e-6,
        "perineum anus_center {:?} != anal_intro_center {:?}",
        c,
        helper
    );
    let mouth = pelvic_system::anal_canal_mouth(h, py, pz);
    let deep = pelvic_system::anal_canal_deep(h, py, pz);
    let axis = [deep[0] - mouth[0], deep[1] - mouth[1], deep[2] - mouth[2]];
    let axis_len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    assert!(axis[1] > 0.0 && axis[2] > 0.0, "canal does not re-aim inward/up: {axis:?}");
    // The mouth is the old funnel floor point: 5 mm above the external anus.
    assert!((mouth[1] - (c[1] + 0.0050)).abs() < 1e-6);
    assert!((mouth[2] - c[2]).abs() < 1e-6);

    // ---- perineum aperture ring (8 vertices, open_rim) ------------------
    let rim: Vec<usize> = (0..b.vertex_count()).filter(|&i| b.is_open_rim(i)).collect();
    assert_eq!(rim.len(), 8, "aperture ring must be 8 vertices, got {}", rim.len());
    let rr = pelvic_system::ANAL_CANAL_INTRO_RADIUS * h;
    let mut rc = [0.0f32; 3];
    for &i in &rim {
        let q = b.rest_positions[i];
        for k in 0..3 {
            rc[k] += q[k] / 8.0;
        }
        assert!((q[1] - mouth[1]).abs() < 5e-4, "rim vertex {i} not on the horizontal floor: {}", q[1]);
        let r = ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt();
        assert!((r - rr).abs() < 0.03 * rr, "rim radius {r} != {rr}");
    }
    assert!(dist(rc, mouth) < 5e-4, "rim centroid {:?} != mouth {:?}", rc, mouth);
    // The old 5 mm floor is gone: no bed vertex inside the aperture circle.
    let inside = (0..b.vertex_count())
        .filter(|&i| {
            let q = b.rest_positions[i];
            ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt() < rr - 5e-4
        })
        .count();
    assert_eq!(inside, 0, "{inside} perineum vertices still inside the aperture");

    // ---- tet anal canal: mouth ring = the same point/radius -------------
    let (asset, _) = with_pelvic_system(&p.anatomy, PelvicSex::Female).unwrap();
    let group = pelvic_system::pelvic_group_named(&asset, "pelvic_anal_canal_wall")
        .expect("anal canal tet group");
    let tets = asset.tetrahedra();
    let groups = asset.tet_groups();
    let pos = asset.tet_positions();
    let group_vids = |g: u32| -> Vec<u32> {
        let mut v: Vec<u32> = (0..tets.len())
            .filter(|&i| groups[i] == g)
            .flat_map(|i| tets[i].iter().copied())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let vids = group_vids(group);
    assert_eq!(vids.len(), 64, "anal canal cage vertex count changed");
    let mut by_m = vids.clone();
    by_m.sort_by(|&a, &b| {
        let pa = [pos[a as usize][0], pos[a as usize][1], pos[a as usize][2]];
        let pb = [pos[b as usize][0], pos[b as usize][1], pos[b as usize][2]];
        dist(pa, mouth).partial_cmp(&dist(pb, mouth)).unwrap()
    });
    let ring0 = &by_m[..8];
    let mut c0 = [0.0f32; 3];
    for &v in ring0 {
        for k in 0..3 {
            c0[k] += pos[v as usize][k] / 8.0;
        }
    }
    let ring_off = dist(c0, mouth);
    eprintln!("tet anal mouth ring centre offset from funnel floor: {:.3} mm", ring_off * 1000.0);
    assert!(ring_off < 1e-3, "tet mouth ring centre {:?} != funnel floor {:?}", c0, mouth);
    for &v in ring0 {
        let q = [pos[v as usize][0], pos[v as usize][1], pos[v as usize][2]];
        let r = ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt();
        assert!(r > 0.0008 && r < 0.00125, "tet mouth ring radius changed: {r} (want {rr})");
        assert!((q[1] - mouth[1]).abs() < 7e-4, "tet mouth ring is not horizontal: y {}", q[1]);
    }
    // One-to-one seam pairs: every perineum rim vertex has a distinct tet
    // mouth-ring vertex within the 0.2 mm stature-scale residual.
    let mut used = [false; 8];
    let mut worst = 0.0f32;
    for &i in &rim {
        let q = b.rest_positions[i];
        let mut best = (f32::MAX, 0usize);
        for (k, &v) in ring0.iter().enumerate() {
            let s = [pos[v as usize][0], pos[v as usize][1], pos[v as usize][2]];
            let d = dist(q, s);
            if d < best.0 {
                best = (d, k);
            }
        }
        assert!(best.0 < 5e-4, "rim vertex {i} is {:.3} mm from its tet mouth vertex", best.0 * 1000.0);
        assert!(!used[best.1], "two rim vertices map to one tet mouth vertex");
        used[best.1] = true;
        worst = worst.max(best.0);
    }
    assert!(used.iter().all(|&u| u), "not all tet mouth vertices are seam-paired");
    eprintln!("seam ring pairs: worst offset {:.3} mm", worst * 1000.0);

    // ---- deep ring (unchanged endpoint of the moved canal) --------------
    let mut by_d = vids.clone();
    by_d.sort_by(|&a, &b| {
        let pa = [pos[a as usize][0], pos[a as usize][1], pos[a as usize][2]];
        let pb = [pos[b as usize][0], pos[b as usize][1], pos[b as usize][2]];
        dist(pa, deep).partial_cmp(&dist(pb, deep)).unwrap()
    });
    let mut cd = [0.0f32; 3];
    for &v in &by_d[..8] {
        for k in 0..3 {
            cd[k] += pos[v as usize][k] / 8.0;
        }
    }
    let deep_off = dist(cd, deep);
    eprintln!("tet anal deep ring centre offset from anal_canal_deep: {:.3} mm", deep_off * 1000.0);
    assert!(deep_off < 2e-3, "deep ring centre {:?} != {:?}", cd, deep);
    for &v in &by_d[..8] {
        let q = [pos[v as usize][0], pos[v as usize][1], pos[v as usize][2]];
        assert!(
            (dist(q, deep) - 0.0075 * h).abs() < 0.05 * 0.0075 * h,
            "deep ring radius changed: {} vs {}",
            dist(q, deep),
            0.0075 * h
        );
        assert!(q[1] > mouth[1] + 0.02, "deep ring is not below the mouth: y {}", q[1]);
    }
    // The quadrant sleeve still starts at the corrected anus (unchanged).
    for name in [
        "pelvic_anus_quadrant_ant",
        "pelvic_anus_quadrant_right",
        "pelvic_anus_quadrant_post",
        "pelvic_anus_quadrant_left",
    ] {
        let g = pelvic_system::pelvic_group_named(&asset, name).expect("quadrant group");
        let qv = group_vids(g);
        let nearest = qv
            .iter()
            .map(|&v| dist([pos[v as usize][0], pos[v as usize][1], pos[v as usize][2]], c))
            .fold(f32::MAX, f32::min);
        assert!(
            (nearest - 0.0115 * h).abs() < 0.05 * 0.0115 * h,
            "{name}: sleeve does not start on the corrected anus ({nearest})"
        );
    }
    eprintln!(
        "open anus: mouth {:?} ring r {:.2} mm, depth {:.2} mm; canal length {:.1} mm; seam worst {:.3} mm",
        mouth,
        rr * 1000.0,
        (mouth[1] - c[1]) * 1000.0,
        axis_len * 1000.0,
        worst * 1000.0
    );
}

/// f64 ray / triangle (Möller–Trumbore), two-sided. Returns hit distance.
fn ray_tri(o: [f64; 3], d: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<f64> {
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let pv = [
        d[1] * e2[2] - d[2] * e2[1],
        d[2] * e2[0] - d[0] * e2[2],
        d[0] * e2[1] - d[1] * e2[0],
    ];
    let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
    if det.abs() < 1e-18 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = sub(o, a);
    let u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = [
        tv[1] * e1[2] - tv[2] * e1[1],
        tv[2] * e1[0] - tv[0] * e1[2],
        tv[0] * e1[1] - tv[1] * e1[0],
    ];
    let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    if t > 1e-6 {
        Some(t)
    } else {
        None
    }
}

fn first_hit(pos: &[[f32; 3]], tris: &[[u32; 3]], o: [f64; 3], d: [f64; 3]) -> Option<f64> {
    let mut best = f64::INFINITY;
    for t in tris {
        let a = t.map(|i| {
            let q = pos[i as usize];
            [q[0] as f64, q[1] as f64, q[2] as f64]
        });
        if let Some(x) = ray_tri(o, d, a[0], a[1], a[2]) {
            best = best.min(x);
        }
    }
    best.is_finite().then_some(best)
}

/// Pass 6 no-leak gate. The perineum bed (with its collar) is merged with the
/// tet anal canal's lumen skin, welding the 8 seam pairs within the 0.2 mm
/// stature-scale residual. Checks:
///  * topology: the only boundary is the perineum's welded block boundary
///    plus the open tet deep rim (8 edges); no side hole anywhere;
///  * rays along the canal axis through the aperture reach the tet end
///    without a hit (open channel), while lateral offsets outside the
///    aperture ring still hit the perineum surface (no leak outside the pore);
///  * radial rays from on-axis points hit the lumen wall at the expected
///    station radius (no side hole at intro / mid / near deep).
#[test]
fn perineum_anus_aperture_is_watertight_and_passes_axis_rays() {
    use foreplay_anatomy::pelvic_system::{self, PelvicSex, with_pelvic_system};
    let p = Person::new(&recipe()).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    let mouth = pelvic_system::anal_canal_mouth(h, py, pz);
    let deep = pelvic_system::anal_canal_deep(h, py, pz);
    let axis = [deep[0] - mouth[0], deep[1] - mouth[1], deep[2] - mouth[2]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = [axis[0] / len, axis[1] / len, axis[2] / len];
    // perpendicular basis (right-handed)
    let e1 = {
        let v = [ax[2], 0.0, -ax[0]];
        let l = (v[0] * v[0] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let e2 = [
        ax[1] * e1[2] - ax[2] * e1[1],
        ax[2] * e1[0] - ax[0] * e1[2],
        ax[0] * e1[1] - ax[1] * e1[0],
    ];
    let rr = pelvic_system::ANAL_CANAL_INTRO_RADIUS * h;
    let rd = 0.0075 * h;

    // ---- merge perineum bed + appended tet anal lumen skin --------------
    let (asset, _) = with_pelvic_system(&p.anatomy, PelvicSex::Female).unwrap();
    let n_old = p.anatomy.rest_positions().len();
    let ask = asset.rest_positions();
    let a_skin_tris = asset.skin_triangles();
    let n_old_tris = p.anatomy.skin_triangles().len();
    // female appended skin: 40 canal-verts then 32 anal-lumen verts (4x8).
    let anal_lo = n_old + 40;
    let mut pos: Vec<[f32; 3]> = b.rest_positions.clone();
    let base = pos.len() as u32;
    for q in &ask[anal_lo..] {
        pos.push([q[0], q[1], q[2]]);
    }
    let mut tris: Vec<[u32; 3]> = b.triangles.clone();
    for t in &a_skin_tris[n_old_tris..] {
        if t.iter().all(|&v| v as usize >= anal_lo) {
            tris.push([
                t[0] - anal_lo as u32 + base,
                t[1] - anal_lo as u32 + base,
                t[2] - anal_lo as u32 + base,
            ]);
        }
    }
    let n_lumen_v = ask.len() - anal_lo;
    assert_eq!(n_lumen_v, 32, "anal lumen skin vertex count changed");
    assert_eq!(tris.len() - b.triangles.len(), 48, "anal lumen skin changed");
    // The tet mouth ring = the 8 lumen verts nearest the mouth; weld the 8
    // perineum rim vertices to them one-to-one.
    let mut lm: Vec<usize> = (0..n_lumen_v).collect();
    lm.sort_by(|&a2, &b2| {
        let pa = pos[base as usize + a2];
        let pb = pos[base as usize + b2];
        dist(pa, mouth).partial_cmp(&dist(pb, mouth)).unwrap()
    });
    let seam: Vec<usize> = (0..b.vertex_count()).filter(|&i| b.is_open_rim(i)).collect();
    assert_eq!(seam.len(), 8);
    let mut weld: HashMap<u32, u32> = HashMap::new();
    let mut taken = [false; 8];
    for &si in &seam {
        let q = b.rest_positions[si];
        let mut best = (f32::MAX, 0usize);
        for (k, &v) in lm[..8].iter().enumerate() {
            let d = dist(q, pos[base as usize + v]);
            if d < best.0 {
                best = (d, k);
            }
        }
        assert!(best.0 < 5e-4, "seam gap {:.3} mm", best.0 * 1000.0);
        assert!(!taken[best.1]);
        taken[best.1] = true;
        weld.insert(lm[best.1] as u32 + base, si as u32);
    }
    assert!(taken.iter().all(|&t| t));
    for t in &mut tris {
        for v in t.iter_mut() {
            if let Some(&w) = weld.get(v) {
                *v = w;
            }
        }
    }
    // ---- topology: boundary = block boundary + the open deep tet rim -----
    let mut und: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &tris {
        for k in 0..3 {
            let (a2, b2) = (t[k], t[(k + 1) % 3]);
            *und.entry(if a2 < b2 { (a2, b2) } else { (b2, a2) }).or_insert(0) += 1;
        }
    }
    assert!(und.values().all(|&n| n == 1 || n == 2), "non-manifold merged edge");
    let bed_edges: usize = b.triangles.len() * 3;
    let _ = bed_edges;
    let mut outer = 0usize;
    let mut deep_rim = 0usize;
    for (&(a2, b2), &n) in &und {
        if n != 1 {
            continue;
        }
        let both_host = a2 < b.vertex_count() as u32
            && b2 < b.vertex_count() as u32
            && b.is_boundary(a2 as usize)
            && b.is_boundary(b2 as usize);
        let qa = pos[a2 as usize];
        let qb = pos[b2 as usize];
        let deep_pair = (dist(qa, deep) - rd).abs() < 0.002
            && (dist(qb, deep) - rd).abs() < 0.002;
        if both_host {
            outer += 1;
        } else if deep_pair {
            deep_rim += 1;
        } else {
            panic!("unexpected boundary edge {a2}-{b2} (side hole or unstitched seam)");
        }
    }
    assert_eq!(deep_rim, 8, "tet deep rim boundary changed: {deep_rim} edges");
    // The outer block boundary is unchanged (count edges with both host-boundary).
    let outer_before = {
        let mut u: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &b.triangles {
            for k in 0..3 {
                let (a2, b2) = (t[k], t[(k + 1) % 3]);
                *u.entry(if a2 < b2 { (a2, b2) } else { (b2, a2) }).or_insert(0) += 1;
            }
        }
        u.iter()
            .filter(|(e, n)| {
                **n == 1
                    && b.is_boundary(e.0 as usize)
                    && b.is_boundary(e.1 as usize)
            })
            .count()
    };
    assert_eq!(outer, outer_before, "outer block boundary changed");
    eprintln!("merged boundary: outer {outer} + deep rim {deep_rim} edges only, no side holes");

    // ---- axis rays through the aperture go to the tet end ---------------
    let off = |r: f32, th: f32| -> [f32; 3] {
        [
            ax[0] * -0.02 + e1[0] * r * th.cos() + e2[0] * r * th.sin(),
            mouth[1] + ax[1] * -0.02 + e1[1] * r * th.cos() + e2[1] * r * th.sin(),
            mouth[2] + ax[2] * -0.02 + e1[2] * r * th.cos() + e2[2] * r * th.sin(),
        ]
    };
    for (r, th) in [(0.0f32, 0.0), (rr * 0.3, 0.3), (rr * 0.5, 2.1), (rr * 0.65, 4.0)] {
        let q = off(r, th);
        let o = [q[0] as f64, q[1] as f64, q[2] as f64];
        let d = [ax[0] as f64, ax[1] as f64, ax[2] as f64];
        if let Some(t) = first_hit(&pos, &tris, o, d) {
            // Any hit must be beyond the tet end (we only need the channel).
            panic!("axis ray (r {:.3} mm, th {th}) blocked at {:.2} mm (len {:.1} mm)", r * 1000.0, t * 1000.0, len * 1000.0);
        }
    }
    eprintln!("axis rays (4 offsets inside the aperture) reach the tet end unobstructed");
    // ---- lateral offsets outside the aperture ring still hit skin -------
    for r in [rr * 1.5f32, rr * 2.0, rr * 2.6] {
        let mut hits = 0;
        for k in 0..8 {
            let th = k as f32 * std::f32::consts::TAU / 8.0;
            let q = off(r, th);
            let o = [q[0] as f64, q[1] as f64, q[2] as f64];
            let d = [ax[0] as f64, ax[1] as f64, ax[2] as f64];
            match first_hit(&pos, &tris, o, d) {
                Some(t) if (t as f32) * 1000.0 < len * 500.0 => hits += 1,
                Some(_) => {}
                None => {}
            }
        }
        assert!(hits >= 6, "outside ring r {:.2} mm only {hits}/8 rays hit skin (leak)", r * 1000.0);
    }
    eprintln!("outside-aperture ring: 8/8-ish rays hit the skin (no leak outside the pore)");
    // ---- radial rays from the axis hit the lumen wall (no side holes) ----
    for s in [0.15f32, 0.5, 0.85] {
        let a = s * len;
        let cpt = [
            mouth[0] as f64 + ax[0] as f64 * a as f64,
            mouth[1] as f64 + ax[1] as f64 * a as f64,
            mouth[2] as f64 + ax[2] as f64 * a as f64,
        ];
        let want = rr as f64 + (rd as f64 - rr as f64) * s as f64;
        let mut hit = 0;
        for k in 0..8 {
            let th = k as f32 * std::f32::consts::TAU / 8.0;
            let d = [
                (e1[0] * th.cos() + e2[0] * th.sin()) as f64,
                (e1[1] * th.cos() + e2[1] * th.sin()) as f64,
                (e1[2] * th.cos() + e2[2] * th.sin()) as f64,
            ];
            let t = first_hit(&pos, &tris, cpt, d);
            match t {
                Some(t) => {
                    // Horizontal ring radius vs perpendicular distance: the
                    // tilted axis makes the wall hit shift (within ~45%).
                    assert!(
                        t > 0.5 * want && t < 1.6 * want + 0.0004,
                        "radial wall at station {s}: {:.3} mm, expected ~{:.3} mm",
                        t * 1000.0,
                        want * 1000.0
                    );
                    hit += 1;
                }
                None => panic!("radial ray at station {s} found no lumen wall (side hole)"),
            }
        }
        assert_eq!(hit, 8);
    }
    eprintln!("radial rays at 15/50/85%: wall hit at expected cone radius 8/8 (no side holes)");
}
