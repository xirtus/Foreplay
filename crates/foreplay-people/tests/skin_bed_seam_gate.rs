// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Gate: the dense skin-bed patch is sewn to the body skin without a crack.
//!
//! The patch replaces a block of body triangles with a barycentric 8x8
//! subdivision. Its boundary vertices sit on the original body boundary
//! edges (zero local offset, one zero barycentric coordinate) and the
//! original body edge is fully subdivided (k/8 for k = 1..7). This is what
//! makes the boundary watertight: the kept body triangles keep the straight
//! edge, the patch adds only points exactly on it, rest and posed.
//!
//! `cargo test -p foreplay-people --test skin_bed_seam_gate`

use foreplay_people::{Motion, Person, PersonRecipe};
use std::collections::HashMap;

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Weight of the canonical (smaller id) endpoint of an edge on the host tri.
fn w_step(w: [f32; 3], t: [u32; 3], e: (u32, u32)) -> f32 {
    for k in 0..3 {
        if t[k] == e.0 {
            return w[k];
        }
    }
    0.0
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
fn skin_bed_boundary_is_sewn_to_the_body_in_rest_and_pose() {
    let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let bed = p.skin_bed.as_ref().expect("woman must have a dense skin bed");
    let tris = p.triangles();
    let rest = p.rest_skin();
    assert!(bed.hidden.len() >= 8, "no body triangles hidden under the bed");

    // Recompute the boundary edges of the replaced block (edge use count 1).
    let mut edge_use: HashMap<(u32, u32), u32> = HashMap::new();
    for &ti in &bed.hidden {
        let t = tris[ti as usize];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let e = if a < b { (a, b) } else { (b, a) };
            *edge_use.entry(e).or_insert(0) += 1;
        }
    }
    let boundary_edges: Vec<(u32, u32)> = edge_use
        .iter()
        .filter(|e| *e.1 == 1)
        .map(|(&e, _)| e)
        .collect();
    assert!(boundary_edges.len() >= 12, "block boundary too short");

    let (placed_rest, _) = bed.place(&rest);

    // 1. Every boundary vertex is a zero-offset point of a host edge: exactly
    //    on the rest body edge (no crack), and the bind reproduces the rest
    //    position for all vertices.
    let mut covered: HashMap<(u32, u32), u32> = HashMap::new();
    let mut boundary_count = 0usize;
    for i in 0..bed.vertex_count() {
        let (tri, bary, local) = bed.host_bind(i);
        let t = tris[tri as usize];
        assert!(dist(placed_rest[i], bed.rest_positions[i]) < 2e-5,
            "place(rest) != bed rest position at {i}");
        if bed.is_boundary(i) {
            boundary_count += 1;
            let off = (local[0] * local[0] + local[1] * local[1] + local[2] * local[2]).sqrt();
            assert!(off < 1e-9, "boundary vertex {i} has local offset {off}");
            let zeros: Vec<usize> = (0..3).filter(|&k| bary[k].abs() < 1e-6).collect();
            assert!(!zeros.is_empty(), "boundary vertex {i} is not on a host edge ({bary:?})");
            if zeros.len() == 1 {
                let e = {
                    let a = t[(zeros[0] + 1) % 3];
                    let b = t[(zeros[0] + 2) % 3];
                    if a < b { (a, b) } else { (b, a) }
                };
                assert!(boundary_edges.contains(&e), "boundary vertex {i} on a non-boundary edge");
                let w = w_step(bary, t, e);
                let step = (w * 8.0).round() as u32;
                assert!(
                    (w * 8.0 - step as f32).abs() < 1e-3,
                    "boundary vertex {i} is not at a k/8 step (w {w})"
                );
                *covered.entry(e).or_insert(0) |= 1 << step;
            } else {
                // Original coarse corner vertex (bary is a unit vector).
                assert_eq!(zeros.len(), 2, "boundary vertex {i} has odd bary {bary:?}");
            }
            let q = bary_point(&rest, t, bary);
            assert!(dist(q, bed.rest_positions[i]) < 1e-6,
                "boundary vertex {i} is off the rest body edge by {}", dist(q, bed.rest_positions[i]));
        }
    }
    assert!(boundary_count > 100, "too few boundary vertices ({boundary_count})");

    // 2. Every original boundary edge of the block is fully subdivided
    //    (k/8 for k = 1..7), so the straight body edge is covered.
    for &(a, b) in &boundary_edges {
        let mask = covered.get(&(a, b)).copied().unwrap_or(0);
        // endpoints (0,8) exist on the body, the 1..7 interior points here.
        let inner = (1..8).all(|k| mask & (1 << k) != 0);
        assert!(inner, "boundary edge {a}-{b} not fully subdivided (mask {mask:b})");
    }
    // every boundary edge is shared with a kept (non-hidden) body triangle:
    for &(a, b) in &boundary_edges {
        let shared = tris
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !bed.hidden.contains(&(*i as u32))
                    && t.contains(&a)
                    && t.contains(&b)
            })
            .count();
        assert!(shared >= 1, "boundary edge {a}-{b} has no kept body triangle across it");
    }

    // 3. Posed (Walk 0.3 s): boundary vertices stay exactly on the straight
    //    posed body edge (barycentric combination of the posed host verts).
    let skin = p.animate(Motion::Walk, 0.3).unwrap();
    let (placed, _) = bed.place(&skin);
    let moved = skin.iter().zip(&rest).map(|(a, b)| dist(*a, *b)).fold(0.0f32, f32::max);
    assert!(moved > 0.002, "walk pose did not move the skin");
    for i in 0..bed.vertex_count() {
        if !bed.is_boundary(i) {
            continue;
        }
        let (tri, bary, _) = bed.host_bind(i);
        let q = bary_point(&skin, tris[tri as usize], bary);
        assert!(
            dist(placed[i], q) < 1e-5,
            "posed boundary vertex {i} leaves the posed body edge by {}",
            dist(placed[i], q)
        );
    }

    // 4. No body triangle is left under the patch: every hidden triangle's
    //    centroid is inside the bed's rest xy outline.
    for &ti in &bed.hidden {
        let t = tris[ti as usize];
        let c = [
            (rest[t[0] as usize][0] + rest[t[1] as usize][0] + rest[t[2] as usize][0]) / 3.0,
            (rest[t[0] as usize][1] + rest[t[1] as usize][1] + rest[t[2] as usize][1]) / 3.0,
        ];
        assert!(bed.locate(c[0], c[1]).is_some(), "hidden body triangle {ti} is not under the dense bed");
    }
}
