// SPDX-License-Identifier: MPL-2.0
//! Closes the open backs of a building's pieces, so that each is a solid with a weight
//! (`foreplay-polyamour::fair_pieces`). The rules and the check are in [`crate::demolish`].
//!
//! Licensed under `MPL-2.0`.

use crate::building_mesh::triangulate_region;
use crate::building_model::BuildingModel;
use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;

type Key = [i64; 3];
fn key(p: [f32; 3]) -> Key {
    p.map(|v| (f64::from(v) * 1.0e4).round() as i64)
}

/// Edges without a partner, as they have to run in what closes the mesh, with their number.
fn border(m: &PieceMesh) -> Vec<((Key, Key), i32)> {
    let mut edges: HashMap<(Key, Key), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        let k = [0, 1, 2].map(|i| key(m.vertices[t[i] as usize].pos));
        if k[0] == k[1] || k[1] == k[2] || k[2] == k[0] {
            continue;
        }
        for i in 0..3 {
            let (a, b) = (k[i], k[(i + 1) % 3]);
            if a < b {
                *edges.entry((a, b)).or_insert(0) += 1;
            } else if b < a {
                *edges.entry((b, a)).or_insert(0) -= 1;
            }
        }
    }
    let mut out: Vec<_> = edges
        .into_iter()
        .filter(|e| e.1 != 0)
        .map(|((a, b), n)| if n > 0 { ((b, a), n) } else { ((a, b), -n) })
        .collect();
    out.sort_unstable();
    out
}

/// Closes the finest mesh of every shape: the kit leaves the backs of plates, frames and carved
/// work open, because they cannot be seen, but a piece that falls has a weight and a back.
pub fn seal(m: &mut BuildingModel) {
    for s in &mut m.shapes {
        if let Some(l) = s.lods.first_mut() {
            seal_mesh(&mut l.mesh);
        }
    }
}

pub fn seal_mesh(m: &mut PieceMesh) {
    let edges = border(m);
    if edges.is_empty() {
        return;
    }
    let mut next: HashMap<Key, Vec<Key>> = HashMap::new();
    for ((a, b), n) in &edges {
        for _ in 0..*n {
            next.entry(*a).or_default().push(*b);
        }
    }
    // rings; where one comes back to a point it already has, that part is a ring of its own
    let mut rings: Vec<Vec<Key>> = Vec::new();
    for ((start, _), _) in &edges {
        while let Some(first) = next.get_mut(start).and_then(Vec::pop) {
            let mut path = vec![*start];
            let mut at = first;
            loop {
                if let Some(i) = path.iter().position(|k| *k == at) {
                    let ring = path.split_off(i);
                    if ring.len() > 2 {
                        rings.push(ring);
                    }
                    if path.is_empty() {
                        break;
                    }
                }
                path.push(at);
                let Some(n) = next.get_mut(&at).and_then(Vec::pop) else {
                    break;
                };
                at = n;
            }
        }
    }
    // the points themselves, so that new corners round to the same place as the old
    let real: HashMap<Key, DVec3> = m
        .vertices
        .iter()
        .map(|v| (key(v.pos), DVec3::from(v.pos.map(f64::from))))
        .collect();
    let pos = |k: &Key| real[k];
    // rings in one plane are filled together, so that a hole stays a hole
    let mut flats: Vec<(DVec3, f64, Vec<Vec<DVec3>>)> = Vec::new();
    for r in rings {
        let p: Vec<DVec3> = r.iter().map(pos).collect();
        let mid = p.iter().sum::<DVec3>() / p.len() as f64;
        let area: DVec3 = (0..p.len())
            .map(|i| (p[i] - mid).cross(p[(i + 1) % p.len()] - mid))
            .sum::<DVec3>()
            * 0.5;
        let size = p.iter().map(|q| q.distance(mid)).fold(0.0, f64::max);
        let n = area.normalize_or_zero();
        let flat = area.length() > 1e-7
            && p.iter()
                .all(|q| (*q - mid).dot(n).abs() < 0.001 + size * 0.01);
        if !flat {
            fan(m, &p, mid);
            continue;
        }
        let d = n.dot(mid);
        match flats
            .iter_mut()
            .find(|f| f.0.dot(n).abs() > 0.9999 && (f.0.dot(mid) - f.1).abs() < 0.002)
        {
            Some(f) => f.2.push(p),
            None => flats.push((n, d, vec![p])),
        }
    }
    for (n, _, rings) in flats {
        let x = n.any_orthonormal_vector();
        let y = n.cross(x);
        let plan: Vec<Vec<DVec2>> = rings
            .iter()
            .map(|r| r.iter().map(|p| DVec2::new(p.dot(x), p.dot(y))).collect())
            .collect();
        let area: Vec<f64> = plan
            .iter()
            .map(|r| {
                (0..r.len())
                    .map(|i| r[i].perp_dot(r[(i + 1) % r.len()]))
                    .sum()
            })
            .collect();
        let bounds: Vec<(DVec2, DVec2)> = plan
            .iter()
            .map(|r| {
                r.iter()
                    .fold((DVec2::MAX, DVec2::MIN), |b, p| (b.0.min(*p), b.1.max(*p)))
            })
            .collect();
        // a ring that runs against the smallest ring round it is a hole in that one
        let mut home: Vec<Option<usize>> = vec![None; plan.len()];
        for h in 0..plan.len() {
            let q = (plan[h][0] + plan[h][1]) * 0.5;
            home[h] = (0..plan.len())
                .filter(|&o| {
                    area[o].abs() > area[h].abs() * 1.0001
                        && area[o] * area[h] < 0.0
                        && bounds[o].0.cmple(q).all()
                        && bounds[o].1.cmpge(q).all()
                        && inside(&plan[o], q)
                })
                .min_by(|a, b| area[*a].abs().total_cmp(&area[*b].abs()));
        }
        for o in (0..plan.len()).filter(|&o| home[o].is_none()) {
            let mine: Vec<usize> = std::iter::once(o)
                .chain((0..plan.len()).filter(|&h| home[h] == Some(o)))
                .collect();
            let s = area[o].signum();
            let base = m.vertices.len() as u32;
            for &i in &mine {
                for (p, q) in rings[i].iter().zip(&plan[i]) {
                    m.vertices.push(PieceVertex {
                        pos: p.as_vec3().to_array(),
                        normal: (n * s).as_vec3().to_array(),
                        uv: q.as_vec2().to_array(),
                        edge: 0.5,
                    });
                }
            }
            let flipped: Vec<Vec<DVec2>> = mine
                .iter()
                .map(|&i| plan[i].iter().map(|q| DVec2::new(q.x * s, q.y)).collect())
                .collect();
            for t in triangulate_region(&flipped) {
                m.indices.extend(t.map(|i| base + i));
            }
        }
    }
}

fn inside(ring: &[DVec2], q: DVec2) -> bool {
    let mut odd = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y) {
            odd = !odd;
        }
    }
    odd
}

fn fan(m: &mut PieceMesh, p: &[DVec3], mid: DVec3) {
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let n = (a - mid)
            .cross(b - mid)
            .normalize_or(DVec3::Y)
            .as_vec3()
            .to_array();
        let base = m.vertices.len() as u32;
        for q in [mid, a, b] {
            m.vertices.push(PieceVertex {
                pos: q.as_vec3().to_array(),
                normal: n,
                uv: [0.0; 2],
                edge: 0.5,
            });
        }
        m.indices.extend([base, base + 1, base + 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::{Findings, open_edges};

    #[test]
    fn fair_pieces_closes_backs() {
        use crate::building_trim::{frame_ring, plate};
        let o = [
            DVec2::new(0.0, 0.0),
            DVec2::new(2.0, 0.0),
            DVec2::new(2.0, 1.0),
            DVec2::new(1.0, 0.3),
            DVec2::new(0.0, 1.0),
        ];
        let volume = |m: &PieceMesh| {
            let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
            m.indices
                .chunks_exact(3)
                .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
                .sum::<f64>()
        };
        let mut a = plate(&o, 1.0, 1.5, 0.0);
        // without its first face
        a.indices.drain(..6);
        assert!(open_edges(&a) > 0.0);
        seal_mesh(&mut a);
        assert!(
            open_edges(&a) < 1e-9 && (volume(&a) - 1.3 * 0.5).abs() < 1e-4,
            "{}",
            volume(&a)
        );
        // a frame keeps its opening
        let mut f = frame_ring(
            &[
                DVec2::ZERO,
                DVec2::X * 2.0,
                DVec2::splat(2.0),
                DVec2::Y * 2.0,
            ],
            0.5,
            0.0,
            0.2,
            0.0,
        );
        seal_mesh(&mut f);
        assert!(
            open_edges(&f) < 1e-9 && (volume(&f) - 3.0 * 0.2).abs() < 1e-4,
            "{}",
            volume(&f)
        );
    }

    /// `FAIR=court_ cargo test --release -- --ignored fair_pieces_survey --nocapture`
    #[test]
    #[ignore]
    fn fair_pieces_survey() {
        let want = std::env::var("FAIR").unwrap_or_default();
        for l in crate::landmark_set::landmarks().filter(|l| l.id.contains(&want)) {
            let m = (l.build)().unwrap();
            let b = m.boxes();
            let r = Findings::of(&m);
            println!(
                "== {}: {} pieces, {} bearing, {} storeys, {} shapes open of {}, {} floating, {} adrift, {} without storey, {} lumps",
                l.id,
                r.pieces,
                r.bearing,
                m.storeys.len(),
                r.open_shapes.len(),
                m.shapes.len(),
                r.floating.len(),
                r.adrift.len(),
                r.no_storey,
                r.lumps.len()
            );
            for (what, ids) in [
                ("floating", &r.floating),
                ("adrift", &r.adrift),
                ("lump", &r.lumps),
            ] {
                for &i in ids.iter().step_by((ids.len() / 10).max(1)) {
                    let q = &b[i as usize];
                    println!(
                        "   {what} {i} shape {} {:?} at {:.1} half {:.2}",
                        m.pieces[i as usize].shape, q.stuff, q.center, q.half
                    );
                }
            }
            for i in r
                .open_shapes
                .iter()
                .step_by((r.open_shapes.len() / 8).max(1))
            {
                let s = &m.shapes[*i as usize];
                println!("   open shape {i} {:?}, size {:.2}", s.stuff, s.hi - s.lo);
            }
            let mut big: Vec<usize> = (0..b.len()).collect();
            big.sort_by(|i, j| {
                b[*j]
                    .half
                    .element_product()
                    .total_cmp(&b[*i].half.element_product())
            });
            for i in big.into_iter().step_by(4).take(8) {
                println!(
                    "   big {i} {:?} bears {} size {:.1}",
                    b[i].stuff,
                    b[i].bears,
                    b[i].half * 2.0
                );
            }
        }
    }
}
