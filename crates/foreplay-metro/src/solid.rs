// SPDX-License-Identifier: MPL-2.0
//! Makes shapes that were drawn only where one sees them into closed solids.

use crate::works::{Finish, Works, vert};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use rayon::prelude::*;
use std::collections::HashMap;

/// Corners nearer than this are one.
const WELD: f64 = 1e4;

/// Each corner's place, one number per place.
fn welded(m: &PieceMesh) -> (Vec<u32>, Vec<DVec3>) {
    let mut at: HashMap<[i64; 3], u32> = HashMap::new();
    let mut places = Vec::new();
    let id = m.vertices.iter().map(|v| {
        *at.entry(v.pos.map(|q| (f64::from(q) * WELD).round() as i64)).or_insert_with(|| {
            places.push(DVec3::from(v.pos.map(f64::from)));
            places.len() as u32 - 1
        })
    }).collect();
    (id, places)
}

/// Edges with a triangle on one side only, as they run along that triangle.
fn rims(m: &PieceMesh, id: &[u32]) -> Vec<(u32, u32)> {
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        let t = [t[0], t[1], t[2]].map(|i| id[i as usize]);
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    let mut out: Vec<(u32, u32)> = edges.into_iter().flat_map(|((a, b), n)| std::iter::repeat_n(if n > 0 { (a, b) } else { (b, a) }, n.unsigned_abs() as usize)).collect();
    out.sort_unstable();
    out
}

/// Whether the shape encloses a space: every edge has as many triangles one way as the other.
#[must_use]
pub fn closed(m: &PieceMesh) -> bool {
    rims(m, &welded(m).0).is_empty()
}

/// Space inside a closed shape, cubic metres.
#[must_use]
pub fn volume(m: &PieceMesh) -> f64 {
    m.indices.chunks_exact(3).map(|t| {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)));
        a.dot(b.cross(c)) / 6.0
    }).sum()
}

fn flat(m: &mut PieceMesh, [a, b, c]: [DVec3; 3]) {
    let n = (b - a).cross(c - a);
    if n.length_squared() > 1e-16 {
        let n = n.normalize();
        let t = [a, b, c].map(|p| vert(m, p, n, DVec2::new(p.x + p.z, p.y)));
        m.indices.extend(t);
    }
}

/// Puts a lid on every opening.
fn lidded(m: &PieceMesh) -> PieceMesh {
    let (id, at) = welded(m);
    let mut left = rims(m, &id);
    let mut out = m.clone();
    while let Some((first, mut now)) = left.pop() {
        let mut ring = vec![first, now];
        while now != first {
            let Some(k) = left.iter().position(|e| e.0 == now) else { break };
            now = left.swap_remove(k).1;
            if now != first {
                // a figure of eight is two openings
                if let Some(k) = ring.iter().position(|r| *r == now) {
                    lid(&mut out, &ring[k..], &at);
                    ring.truncate(k + 1);
                } else {
                    ring.push(now);
                }
            }
        }
        lid(&mut out, &ring, &at);
    }
    out
}

fn lid(out: &mut PieceMesh, ring: &[u32], at: &[DVec3]) {
    if ring.len() < 3 {
        return;
    }
    let p: Vec<DVec3> = ring.iter().map(|i| at[*i as usize]).collect();
    // the rim runs along the shape's own triangles, so the lid runs against it
    let n = (0..p.len()).map(|i| p[(i + 1) % p.len()].cross(p[i])).sum::<DVec3>().normalize_or(DVec3::Y);
    let (u, v) = n.any_orthonormal_pair();
    let q: Vec<DVec2> = p.iter().map(|p| DVec2::new(p.dot(u), p.dot(v))).collect();
    let mut left: Vec<usize> = (0..p.len()).rev().collect();
    // ears cut off one after another
    while left.len() > 3 {
        let k = left.len();
        let ear = (0..k).find(|i| {
            let [a, b, c] = [left[(i + k - 1) % k], left[*i], left[(i + 1) % k]];
            let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
            turn(q[a], q[b], q[c]) > 1e-12 && !left.iter().any(|d| *d != a && *d != b && *d != c && turn(q[a], q[b], q[*d]) > 1e-12 && turn(q[b], q[c], q[*d]) > 1e-12 && turn(q[c], q[a], q[*d]) > 1e-12)
        }).unwrap_or(0);
        tri(out, [p[left[(ear + k - 1) % k]], p[left[ear]], p[left[(ear + 1) % k]]], n);
        left.remove(ear);
    }
    tri(out, [p[left[0]], p[left[1]], p[left[2]]], n);
}

/// A triangle even if it is nearly a line, so that no edge is left alone.
fn tri(m: &mut PieceMesh, t: [DVec3; 3], n: DVec3) {
    let t = t.map(|p| vert(m, p, n, DVec2::new(p.x + p.z, p.y)));
    m.indices.extend(t);
}

/// Gives a sheet a back `thick` metres behind it, and edges.
fn thickened(m: &PieceMesh, thick: f64) -> PieceMesh {
    let (id, at) = welded(m);
    let mut back = vec![DVec3::ZERO; at.len()];
    for t in m.indices.chunks_exact(3) {
        let t = [t[0], t[1], t[2]].map(|i| id[i as usize] as usize);
        let n = (at[t[1]] - at[t[0]]).cross(at[t[2]] - at[t[0]]);
        t.iter().for_each(|i| back[*i] += n);
    }
    let back: Vec<DVec3> = at.iter().zip(&back).map(|(p, n)| *p - n.normalize_or_zero() * thick).collect();
    let mut out = m.clone();
    for t in m.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[2], t[1]].map(|i| back[id[i as usize] as usize]);
        flat(&mut out, [a, b, c]);
    }
    for (a, b) in rims(m, &id) {
        let (a, b) = (a as usize, b as usize);
        flat(&mut out, [at[b], at[a], back[a]]);
        flat(&mut out, [at[b], back[a], back[b]]);
    }
    out
}

/// Closes every open shape: sheets get a thickness, everything else a lid.
pub fn close(w: &mut Works) {
    let mut finish = vec![Finish::Concrete; w.model.shapes.len()];
    for (p, c) in w.model.pieces.iter().zip(&w.coats) {
        finish[p.shape as usize] = c.finish;
    }
    w.model.shapes.par_iter_mut().zip(finish).for_each(|(s, f)| {
        for l in &mut s.lods {
            if closed(&l.mesh) {
                continue;
            }
            let thick = match f {
                Finish::Cloth => 0.0015,
                Finish::Print => 0.0008,
                Finish::Glass | Finish::OldGlass => 0.004,
                _ => 0.003,
            };
            let lid = lidded(&l.mesh);
            let area: f64 = l.mesh.indices.chunks_exact(3).map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from)));
                (b - a).cross(c - a).length() * 0.5
            }).sum();
            // a lid on a sheet would enclose next to nothing
            l.mesh = if f != Finish::Cloth && volume(&lid) > area * 0.002 { lid } else { thickened(&l.mesh, thick) };
        }
    });
}
