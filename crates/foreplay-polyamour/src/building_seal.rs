// SPDX-License-Identifier: MPL-2.0
//! Turns open pieces into closed solids (`foreplay-polyamour::building_seal`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Recipes like to leave out faces that nobody sees: the back of a slate, the bed of a cornice, the
//! end of a pipe in a wall. A piece that falls out of a building needs them, and so does its weight.
//! The holes of a mesh are found from its unpaired edges and covered with new faces; the old ones
//! stay as they are.

use crate::building_contacts::volume;
use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, ModelShape, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;

/// Thickness given to single sheets, metres.
const SHEET: f64 = 0.01;

/// Loops of edges that lack a partner, in the direction of the faces that would close them.
fn holes(m: &PieceMesh) -> Vec<Vec<DVec3>> {
    let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
    let mut at: Vec<DVec3> = Vec::new();
    let of: Vec<u32> = m
        .vertices
        .iter()
        .map(|v| {
            *ids.entry(v.pos.map(|x| (f64::from(x) * 1e5).round() as i64))
                .or_insert_with(|| {
                    at.push(DVec3::from(v.pos.map(f64::from)));
                    at.len() as u32 - 1
                })
        })
        .collect();
    let mut net: HashMap<(u32, u32), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        let t = [of[t[0] as usize], of[t[1] as usize], of[t[2] as usize]];
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a != b {
                *net.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
    }
    let mut missing: Vec<(u32, u32)> = net
        .into_iter()
        .flat_map(|((a, b), n)| {
            std::iter::repeat_n(
                if n > 0 { (b, a) } else { (a, b) },
                n.unsigned_abs() as usize,
            )
        })
        .collect();
    missing.sort_unstable();
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for (a, b) in &missing {
        next.entry(*a).or_default().push(*b);
    }
    let mut out = Vec::new();
    for (start, _) in missing {
        // as many edges leave a point as reach it, so every walk comes home
        let mut path = vec![start];
        let mut seen: HashMap<u32, usize> = HashMap::from([(start, 0)]);
        while let Some(b) = path.last().and_then(|p| next.get_mut(p)).and_then(Vec::pop) {
            if let Some(&k) = seen.get(&b) {
                let ring = path.split_off(k);
                for p in &ring {
                    seen.remove(p);
                }
                out.push(ring.iter().map(|i| at[*i as usize]).collect());
            }
            seen.insert(b, path.len());
            path.push(b);
        }
    }
    out
}

fn area(p: &[DVec3]) -> DVec3 {
    (0..p.len())
        .map(|i| (p[i] - p[0]).cross(p[(i + 1) % p.len()] - p[0]))
        .sum::<DVec3>()
        * 0.5
}

fn inside(q: DVec2, p: &[DVec2]) -> bool {
    (0..p.len()).fold(false, |odd, i| {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        odd ^ ((a.y > q.y) != (b.y > q.y) && q.x < a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y))
    })
}

/// Covers the holes of a mesh. Returns the number of new triangles.
pub fn seal(m: &mut PieceMesh) -> usize {
    let before = m.indices.len();
    let mut rings: Vec<(Vec<DVec3>, DVec3)> = holes(m)
        .into_iter()
        .map(|r| {
            let a = area(&r);
            (r, a)
        })
        .collect();
    rings.sort_by(|a, b| b.1.length().total_cmp(&a.1.length()));
    while !rings.is_empty() {
        let (first, a) = rings.remove(0);
        let n = a.normalize_or(DVec3::Y);
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let flat = |p: &DVec3| DVec2::new(p.dot(u), p.dot(v));
        let mut group = vec![first];
        let outline: Vec<DVec2> = group[0].iter().map(flat).collect();
        let level = group[0][0].dot(n);
        if group[0].iter().all(|p| (p.dot(n) - level).abs() < 2e-3) {
            // rings that turn the other way in the same plane are openings in it
            let mut k = 0;
            while k < rings.len() {
                let (r, b) = &rings[k];
                if b.dot(n) < -0.99 * b.length()
                    && b.length() > 1e-10
                    && r.iter()
                        .all(|p| (p.dot(n) - level).abs() < 2e-3 && inside(flat(p), &outline))
                {
                    group.push(rings.remove(k).0);
                } else {
                    k += 1;
                }
            }
        }
        let base = m.vertices.len() as u32;
        let loops: Vec<Vec<DVec2>> = group.iter().map(|r| r.iter().map(flat).collect()).collect();
        for p in group.iter().flatten() {
            m.vertices.push(PieceVertex {
                pos: p.as_vec3().to_array(),
                normal: n.as_vec3().to_array(),
                uv: flat(p).as_vec2().to_array(),
                edge: 0.0,
            });
        }
        for t in triangulate_region(&loops) {
            m.indices.extend(t.map(|i| i + base));
        }
    }
    (m.indices.len() - before) / 3
}

/// Turns every face round, and the normals with them if they do not look outwards by then.
fn turn_out(m: &mut PieceMesh) {
    let mut agree = 0.0;
    for t in m.indices.chunks_exact_mut(3) {
        t.swap(1, 2);
        let q = [t[0], t[1], t[2]].map(|i| m.vertices[i as usize]);
        let p = q.map(|v| DVec3::from(v.pos.map(f64::from)));
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        agree += q
            .iter()
            .map(|v| n.dot(DVec3::from(v.normal.map(f64::from))))
            .sum::<f64>();
    }
    if agree < 0.0 {
        m.vertices
            .iter_mut()
            .for_each(|v| v.normal = v.normal.map(|x| -x));
    }
}

/// Gives flat sheets that all look the same way, such as the panes of a sash, a back `thick`
/// metres behind them and a rim. False, and no change, for any other mesh.
fn thicken(m: &mut PieceMesh, thick: f64) -> bool {
    let corner = |m: &PieceMesh, i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    let faces: Vec<DVec3> = m
        .indices
        .chunks_exact(3)
        .map(|t| {
            let q = [0, 1, 2].map(|k| corner(m, t[k]));
            (q[1] - q[0]).cross(q[2] - q[0])
        })
        .collect();
    let n = faces.iter().sum::<DVec3>().normalize_or_zero();
    if n == DVec3::ZERO || faces.iter().any(|f| f.dot(n) < 0.9999 * f.length()) {
        return false;
    }
    let (front, count) = (m.indices.clone(), m.vertices.len() as u32);
    let rims = holes(m);
    let behind = |p: DVec3| (p - n * thick).as_vec3().to_array();
    let back: Vec<PieceVertex> = m
        .vertices
        .iter()
        .map(|v| PieceVertex {
            pos: behind(DVec3::from(v.pos.map(f64::from))),
            normal: (-n).as_vec3().to_array(),
            ..*v
        })
        .collect();
    m.vertices.extend(back);
    m.indices.extend(
        front
            .chunks_exact(3)
            .flat_map(|t| [t[0], t[2], t[1]])
            .map(|i| i + count),
    );
    for r in &rims {
        for i in 0..r.len() {
            // runs the way of the missing face, against the sheet
            let (a, b) = (r[i], r[(i + 1) % r.len()]);
            let normal = (b - a).cross(-n).normalize_or(n).as_vec3().to_array();
            let k = m.vertices.len() as u32;
            for (p, uv) in [
                (a.as_vec3().to_array(), [0.0, 0.0]),
                (b.as_vec3().to_array(), [1.0, 0.0]),
                (behind(b), [1.0, 1.0]),
                (behind(a), [0.0, 1.0]),
            ] {
                m.vertices.push(PieceVertex {
                    pos: p,
                    normal,
                    uv,
                    edge: 0.0,
                });
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| i + k));
        }
    }
    true
}

/// Closes the finest level; false, and no change, if that gives no volume.
fn close(s: &mut ModelShape) -> bool {
    let Some(l) = s.lods.first_mut() else {
        return true;
    };
    let (points, faces) = (l.mesh.vertices.len(), l.mesh.indices.len());
    if thicken(&mut l.mesh, SHEET) {
        if let Some((lo, hi)) = l
            .mesh
            .vertices
            .iter()
            .map(|v| DVec3::from(v.pos.map(f64::from)))
            .map(|p| (p, p))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        {
            (s.lo, s.hi) = (lo, hi);
        }
        return volume(s) > 1e-9;
    }
    seal(&mut l.mesh);
    if volume(s) > 1e-9 {
        return true;
    }
    // inside out; dark rooms are meant to be
    if s.stuff != Stuff::Dark && volume(s) < -1e-9 {
        s.lods.iter_mut().for_each(|l| turn_out(&mut l.mesh));
        return true;
    }
    s.lods[0].mesh.vertices.truncate(points);
    s.lods[0].mesh.indices.truncate(faces);
    false
}

impl BuildingModel {
    /// Closes the finest level of every shape that can be closed. Those that are inside out
    /// are turned round. Flat sheets become 1 cm thick. Shapes that would have no volume and rooms seen from inside stay as they are; their numbers come back.
    pub fn seal(&mut self) -> Vec<u32> {
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16);
        let next = std::sync::Mutex::new(self.shapes.iter_mut().enumerate());
        let mut left: Vec<u32> = std::thread::scope(|t| {
            let jobs: Vec<_> = (0..threads)
                .map(|_| {
                    t.spawn(|| {
                        let mut left = Vec::new();
                        loop {
                            let job = next.lock().map_or(None, |mut n| n.next());
                            let Some((i, s)) = job else { return left };
                            if !close(s) {
                                left.push(i as u32);
                            }
                        }
                    })
                })
                .collect();
            jobs.into_iter()
                .flat_map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        left.sort_unstable();
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_contacts::open_edges;
    use crate::building_model::Stuff;
    use crate::building_trim::soft_box;

    #[test]
    fn sheets_get_a_back_and_a_rim() {
        let v = |x: f32, y: f32| PieceVertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [x, y],
            edge: 0.0,
        };
        let mut m = PieceMesh {
            vertices: vec![v(0.0, 0.0), v(2.0, 0.0), v(2.0, 1.0), v(0.0, 1.0)],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        assert!(thicken(&mut m, 0.01));
        assert!(holes(&m).is_empty());
        let mut six = 0.0;
        for t in m.indices.chunks_exact(3) {
            let q = [0, 1, 2].map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)));
            six += q[0].dot(q[1].cross(q[2]));
        }
        assert!((six / 6.0 - 0.02).abs() < 1e-6, "{six}");
        assert!(!thicken(&mut m, 0.01));
    }

    #[test]
    fn seal_closes_backs_and_keeps_openings() {
        let v = DVec3::new;
        let mut m = BuildingModel::default();
        // a box without its back
        let mut b = soft_box(DVec3::ZERO, v(2.0, 1.0, 0.5), 0.02);
        let keep: Vec<u32> = b
            .indices
            .chunks_exact(3)
            .filter(|t| !t.iter().all(|i| b.vertices[*i as usize].pos[2] < 1e-6))
            .flatten()
            .copied()
            .collect();
        assert!(keep.len() < b.indices.len());
        b.indices = keep;
        m.shape(b, Stuff::Limestone);
        // the four sides, inner and outer, of a frame: both ends open
        let mut f = PieceMesh::default();
        let ring = |r: f64| [v(-r, -r, 0.0), v(r, -r, 0.0), v(r, r, 0.0), v(-r, r, 0.0)];
        for (r, out) in [(1.0, true), (0.7, false)] {
            for i in 0..4 {
                let (a, b) = (ring(r)[i], ring(r)[(i + 1) % 4]);
                let q = [a, b, b + DVec3::Z * 0.2, a + DVec3::Z * 0.2];
                let k = f.vertices.len() as u32;
                f.vertices.extend(q.map(|p| PieceVertex {
                    pos: p.as_vec3().to_array(),
                    ..Default::default()
                }));
                f.indices.extend(
                    if out {
                        [0, 1, 2, 0, 2, 3]
                    } else {
                        [0, 2, 1, 0, 3, 2]
                    }
                    .map(|i| i + k),
                );
            }
        }
        m.shape(f.clone(), Stuff::Timber);
        // a sheet, which becomes a plate
        m.shape(
            PieceMesh {
                vertices: f.vertices[..4].to_vec(),
                indices: vec![0, 1, 2, 0, 2, 3],
            },
            Stuff::Cloth,
        );
        assert!(m.seal().is_empty());
        assert!(
            open_edges(&m.shapes[2]) == 0
                && (volume(&m.shapes[2]) - 2.0 * 0.2 * SHEET).abs() < 1e-6,
            "{}",
            volume(&m.shapes[2])
        );
        assert!(
            open_edges(&m.shapes[0]) == 0 && (volume(&m.shapes[0]) - 1.0).abs() < 0.01,
            "{}",
            volume(&m.shapes[0])
        );
        assert!(
            open_edges(&m.shapes[1]) == 0
                && (volume(&m.shapes[1]) - (4.0 - 1.96) * 0.2).abs() < 1e-5,
            "{}",
            volume(&m.shapes[1])
        );
        // nothing lies across the opening
        let l = &m.shapes[1].lods[0].mesh;
        for t in l.indices.chunks_exact(3) {
            let c = t
                .iter()
                .map(|i| DVec3::from(l.vertices[*i as usize].pos.map(f64::from)))
                .sum::<DVec3>()
                / 3.0;
            assert!(c.x.abs().max(c.y.abs()) > 0.69, "{c}");
        }
    }
}
