// SPDX-License-Identifier: MPL-2.0
//! Makes shapes that were drawn only where one sees them into closed solids.

use crate::works::{Finish, Works, vert};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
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
                // vaults drawn by their underside
                Finish::Concrete | Finish::Brickwork => 0.14,
                _ => 0.003,
            };
            let lid = lidded(&l.mesh);
            let area: f64 = l.mesh.indices.chunks_exact(3).map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from)));
                (b - a).cross(c - a).length() * 0.5
            }).sum();
            let thick = if f == Finish::Plaster && area > 2.0 { 0.12 } else { thick };
            // a lid on a sheet would enclose next to nothing
            l.mesh = if !matches!(f, Finish::Cloth | Finish::Concrete | Finish::Plaster) && volume(&lid) > area * 0.002 { lid } else { thickened(&l.mesh, thick) };
        }
        let at = |v: &foreplay_polyamour::building_pieces::PieceVertex| DVec3::from(v.pos.map(f64::from));
        s.lo = s.lods[0].mesh.vertices.iter().map(at).fold(DVec3::MAX, DVec3::min);
        s.hi = s.lods[0].mesh.vertices.iter().map(at).fold(DVec3::MIN, DVec3::max);
    });
}

/// Cuts a closed shape by the plane where axis `k` is `at`; gives what lies below and above.
#[must_use]
pub fn cut(m: &PieceMesh, k: usize, at: f64) -> [PieceMesh; 2] {
    let mut out = [PieceMesh::default(), PieceMesh::default()];
    // which corner of the old mesh became which of the new
    let mut kept: [HashMap<u32, u32>; 2] = Default::default();
    let mut made: [HashMap<(u32, u32), u32>; 2] = Default::default();
    let off = |i: u32| f64::from(m.vertices[i as usize].pos[k]) - at;
    let side = |i: u32| { let d = off(i); if d.abs() < 1e-6 { 0 } else if d > 0.0 { 1 } else { -1 } };
    for t in m.indices.chunks_exact(3) {
        for (s, sign) in [(0, -1), (1, 1)] {
            if t.iter().all(|i| side(*i) * sign <= 0) {
                // a face lying in the plane goes with the part it closes, which is on the far side of its normal
                let flat = t.iter().all(|i| side(*i) == 0);
                if !flat || (m.vertices[t[0] as usize].normal[k] > 0.0) == (sign > 0) {
                    continue;
                }
            }
            let mut ring = Vec::with_capacity(4);
            for j in 0..3 {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                if side(a) * sign >= 0 {
                    ring.push(*kept[s].entry(a).or_insert_with(|| { out[s].vertices.push(m.vertices[a as usize]); out[s].vertices.len() as u32 - 1 }));
                }
                if side(a) * side(b) < 0 {
                    // from the same end always, so that neighbours agree
                    let key = (a.min(b), a.max(b));
                    ring.push(*made[s].entry(key).or_insert_with(|| {
                        let (p, q) = (m.vertices[key.0 as usize], m.vertices[key.1 as usize]);
                        let (p, q) = if p.pos.partial_cmp(&q.pos) == Some(std::cmp::Ordering::Greater) { (q, p) } else { (p, q) };
                        let f = ((at - f64::from(p.pos[k])) / (f64::from(q.pos[k]) - f64::from(p.pos[k]))) as f32;
                        let mix = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * f);
                        let mut v = p;
                        v.pos = mix(p.pos, q.pos);
                        v.pos[k] = at as f32;
                        v.normal = bevy_math::Vec3::from(mix(p.normal, q.normal)).normalize_or(bevy_math::Vec3::Y).to_array();
                        v.uv = [0, 1].map(|i| p.uv[i] + (q.uv[i] - p.uv[i]) * f);
                        out[s].vertices.push(v);
                        out[s].vertices.len() as u32 - 1
                    }));
                }
            }
            (2..ring.len()).for_each(|j| out[s].indices.extend([ring[0], ring[j - 1], ring[j]]));
        }
    }
    out.map(|m| if m.indices.is_empty() || closed(&m) { m } else { lidded(&m) })
}

/// Cuts everything longer than `most` allows into equal lengths along its own axes.
pub fn shorten(w: &mut Works, most: impl Fn(Finish) -> f64 + Sync) {
    let mut finish = vec![Finish::Concrete; w.model.shapes.len()];
    for (p, c) in w.model.pieces.iter().zip(&w.coats) {
        finish[p.shape as usize] = c.finish;
    }
    let shapes = std::mem::take(&mut w.model.shapes);
    let parts: Vec<Vec<_>> = shapes.into_par_iter().zip(finish).map(|(s, f)| {
        let most = most(f);
        let long = s.hi - s.lo;
        if long.max_element() <= most * 1.02 {
            return vec![s];
        }
        let mut now = vec![s.lods[0].mesh.clone()];
        for k in 0..3 {
            let n = (long[k] / most - 0.02).ceil().max(1.0) as usize;
            for i in 1..n {
                let at = s.lo[k] + long[k] * i as f64 / n as f64;
                for m in std::mem::take(&mut now) {
                    now.extend(cut(&m, k, at).into_iter().filter(|m| !m.indices.is_empty()));
                }
            }
        }
        let mut one = foreplay_polyamour::building_model::BuildingModel::default();
        now.into_iter().for_each(|m| { one.shape(m, s.stuff); });
        one.shapes
    }).collect();
    let mut first = Vec::with_capacity(parts.len());
    for p in parts {
        first.push((w.model.shapes.len() as u32, p.len() as u32));
        w.model.shapes.extend(p);
    }
    let old = std::mem::take(&mut w.model.pieces);
    let coats = std::mem::take(&mut w.coats);
    for (p, c) in old.into_iter().zip(coats) {
        let (from, n) = first[p.shape as usize];
        for i in 0..n {
            w.model.pieces.push(foreplay_polyamour::building_model::ModelPiece { shape: from + i, seed: p.seed.wrapping_add(i), ..p });
            w.coats.push(c);
        }
    }
}

/// How many pieces bear, and which of them do not reach the lowest through others they touch.
#[must_use]
pub fn standing(w: &Works, gap: f64) -> (usize, Vec<usize>) {
    let boxes = w.model.boxes();
    let ends: Vec<(DVec3, DVec3)> = boxes.iter().map(|b| {
        let r = (0..3).map(|k| b.axes[k].abs() * [b.half.x, b.half.y, b.half.z][k]).sum::<DVec3>();
        (b.center - r - gap * 0.5, b.center + r + gap * 0.5)
    }).collect();
    let bears: Vec<usize> = (0..boxes.len()).filter(|i| boxes[*i].bears).collect();
    let foot = bears.iter().map(|i| ends[*i].0.y).fold(f64::MAX, f64::min) + 0.05;
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let cells = |i: usize| {
        let (a, b) = (ends[i].0.floor().as_ivec3(), ends[i].1.floor().as_ivec3());
        (a.x..=b.x).flat_map(move |x| (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| [x, y, z])))
    };
    for i in &bears {
        cells(*i).for_each(|c| grid.entry(c).or_default().push(*i));
    }
    let mut seen = vec![false; boxes.len()];
    let mut next: Vec<usize> = bears.iter().copied().filter(|i| ends[*i].0.y < foot).collect();
    next.iter().for_each(|i| seen[*i] = true);
    while let Some(i) = next.pop() {
        for c in cells(i) {
            for k in &grid[&c] {
                if !seen[*k] && ends[i].0.cmple(ends[*k].1).all() && ends[*k].0.cmple(ends[i].1).all() {
                    seen[*k] = true;
                    next.push(*k);
                }
            }
        }
    }
    let adrift = bears.iter().copied().filter(|i| !seen[*i]).collect();
    (bears.len(), adrift)
}

/// Joins small neighbours of the same coat into panels about `cell` across, as they come away from
/// a wall together with their mortar.
#[must_use]
pub fn gathered(w: &Works, cell: f64) -> Works {
    let mut out = Works::default();
    out.lamps.clone_from(&w.lamps);
    let boxes = w.model.boxes();
    let mut at: HashMap<([i32; 3], [u32; 4]), usize> = HashMap::new();
    let mut lumps: Vec<(PieceMesh, crate::works::Coat, Vec<PieceMesh>)> = Vec::new();
    for ((p, c), b) in w.model.pieces.iter().zip(&w.coats).zip(&boxes) {
        let shape = &w.model.shapes[p.shape as usize];
        let turn = bevy_math::DMat3::from_cols_array_2d(&[0, 1, 2].map(|k| [0, 1, 2].map(|r| f64::from(p.m[r][k]))));
        let mesh = crate::works::moved(shape.lods[0].mesh.clone(), turn, DVec3::new(f64::from(p.m[0][3]), f64::from(p.m[1][3]), f64::from(p.m[2][3])));
        if b.half.max_element() * 2.0 > cell {
            out.add(mesh, *c);
            continue;
        }
        let q = (b.center / cell).floor().as_ivec3().to_array();
        let key = (q, [c.color.x.to_bits(), c.color.y.to_bits(), c.color.z.to_bits(), c.finish as u32]);
        let i = *at.entry(key).or_insert_with(|| {
            lumps.push((PieceMesh::default(), *c, Vec::new()));
            lumps.len() - 1
        });
        foreplay_polyamour::building_trim::join(&mut lumps[i].0, &mesh);
        lumps[i].2.push(mesh);
    }
    for (m, c, parts) in lumps {
        // rods and leads that share an edge do not make one solid
        if c.finish != Finish::Brass || closed(&m) {
            out.add(m, c);
        } else {
            for p in parts {
                out.add(p, c);
            }
        }
    }
    out
}

/// Makes underground works into pieces that can be knocked down one by one: closed solids no
/// longer than what is put in at one go, those that carry the street marked as such.
pub fn dismantle(w: &mut Works, outline: Vec<DVec2>, elevation: f64, height: f64) {
    close(w);
    for s in w.model.shapes.iter_mut().filter(|s| s.stuff == Stuff::Plaster && (s.hi - s.lo).max_element() > 1.0) {
        // under the whitewash
        s.stuff = Stuff::Brick;
    }
    shorten(w, |f| match f {
        // girders reach from column to column
        Finish::OldPaint | Finish::Rust => 4.8,
        _ => 3.05,
    });
    let heavy: Vec<bool> = w.model.boxes().iter().zip(&w.coats).map(|(b, c)| {
        let v = b.half.x * b.half.y * b.half.z * 8.0;
        // whitewashed vaults between the beams
        (c.finish == Finish::Plaster && v > 0.1) || matches!(c.finish, Finish::Concrete | Finish::Grout | Finish::Platform | Finish::Rust | Finish::OldPaint | Finish::Granite) && v > 0.012
    }).collect();
    w.model.pieces.iter_mut().zip(heavy).for_each(|(p, h)| p.bears = h);
    // signs and brackets of steel hang from the others
    for i in standing(w, 0.004).1 {
        w.model.pieces[i].bears = false;
    }
    w.model.storeys = vec![foreplay_polyamour::building_model::Storey { outline, holes: vec![], elevation, height }];
}
