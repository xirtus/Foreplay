// SPDX-License-Identifier: MPL-2.0
//! Makes shapes that were drawn only where one sees them into closed solids.

use crate::works::{Finish, Works, vert};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_rail::thin::Quick;
use rayon::prelude::*;

/// Corners nearer than this are one.
const WELD: f64 = 1e4;

#[inline]
fn pack_edge(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
fn mix64(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn hash_key(k: [i64; 3]) -> usize {
    let h = (k[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k[1] as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (k[2] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(h) as usize
}

#[inline]
fn hash_u64(k: u64) -> usize {
    // Mix high/low lanes asymmetrically so consecutive (a, a+1) edges never collide.
    let h = (k >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mix64(h) as usize
}

/// Each corner's welded id and unique count via a flat open-addressed table (zero HashMap).
fn welded_ids(m: &PieceMesh) -> (Vec<u32>, u32) {
    let n = m.vertices.len();
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut keys: Vec<[i64; 3]> = Vec::with_capacity(n);
    let mut id = Vec::with_capacity(n);
    for v in &m.vertices {
        let key = v.pos.map(|q| (f64::from(q) * WELD).round() as i64);
        let mut slot = hash_key(key) & mask;
        let found = loop {
            let entry = table[slot];
            if entry == u32::MAX {
                let cur = keys.len() as u32;
                table[slot] = cur;
                keys.push(key);
                break cur;
            }
            if keys[entry as usize] == key {
                break entry;
            }
            slot = (slot + 1) & mask;
        };
        id.push(found);
    }
    (id, keys.len() as u32)
}

/// Each corner's place, one number per place, via a flat open-addressed table.
fn welded(m: &PieceMesh) -> (Vec<u32>, Vec<DVec3>) {
    let n = m.vertices.len();
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut keys: Vec<[i64; 3]> = Vec::with_capacity(n);
    let mut places: Vec<DVec3> = Vec::with_capacity(n);
    let mut id = Vec::with_capacity(n);
    for v in &m.vertices {
        let key = v.pos.map(|q| (f64::from(q) * WELD).round() as i64);
        let mut slot = hash_key(key) & mask;
        let found = loop {
            let entry = table[slot];
            if entry == u32::MAX {
                let cur = places.len() as u32;
                table[slot] = cur;
                keys.push(key);
                places.push(DVec3::from(v.pos.map(f64::from)));
                break cur;
            }
            if keys[entry as usize] == key {
                break entry;
            }
            slot = (slot + 1) & mask;
        };
        id.push(found);
    }
    (id, places)
}

/// Accumulates signed directed-edge counts in O(E) using a flat open-addressed table.
/// Returns `(table, nonzero_count)` where empty slots have `key == u64::MAX`.
fn edge_table(m: &PieceMesh, id: &[u32]) -> (Vec<(u64, i32)>, usize) {
    // Each interior edge appears twice, so capacity >= indices.len() keeps load <= ~0.5.
    let cap = m.indices.len().max(16).next_power_of_two();
    let mut mask = cap - 1;
    let mut table = vec![(u64::MAX, 0i32); cap];
    let mut used = 0usize;
    let mut nonzero = 0usize;
    for t in m.indices.chunks_exact(3) {
        let a0 = id[t[0] as usize];
        let a1 = id[t[1] as usize];
        let a2 = id[t[2] as usize];
        if a0 == a1 || a1 == a2 || a2 == a0 {
            continue;
        }
        for (a, b) in [(a0, a1), (a1, a2), (a2, a0)] {
            let (key, sign) = if a < b {
                ((u64::from(a) << 32) | u64::from(b), 1i32)
            } else {
                ((u64::from(b) << 32) | u64::from(a), -1i32)
            };
            let mut slot = hash_u64(key) & mask;
            loop {
                let (k, cnt) = table[slot];
                if k == key {
                    let next = cnt + sign;
                    if cnt == 0 && next != 0 {
                        nonzero += 1;
                    } else if cnt != 0 && next == 0 {
                        nonzero -= 1;
                    }
                    table[slot].1 = next;
                    break;
                }
                if k == u64::MAX {
                    used += 1;
                    if used * 4 >= table.len() * 3 {
                        // Non-manifold meshes can exceed 1 unique edge per 2 half-edges; grow cleanly.
                        let new_cap = table.len() * 2;
                        let new_mask = new_cap - 1;
                        let mut grown = vec![(u64::MAX, 0i32); new_cap];
                        for &(gk, gc) in &table {
                            if gk != u64::MAX {
                                let mut gs = hash_u64(gk) & new_mask;
                                while grown[gs].0 != u64::MAX {
                                    gs = (gs + 1) & new_mask;
                                }
                                grown[gs] = (gk, gc);
                            }
                        }
                        table = grown;
                        mask = table.len() - 1;
                        slot = hash_u64(key) & mask;
                        while table[slot].0 != u64::MAX {
                            slot = (slot + 1) & mask;
                        }
                    }
                    table[slot] = (key, sign);
                    nonzero += 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }
    (table, nonzero)
}

/// Edges with a triangle on one side only, as they run along that triangle.
fn rims(m: &PieceMesh, id: &[u32]) -> Vec<(u32, u32)> {
    let (table, nonzero) = edge_table(m, id);
    if nonzero == 0 {
        return Vec::new();
    }
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(nonzero);
    for (key, net) in table {
        if key != u64::MAX && net != 0 {
            let a = (key >> 32) as u32;
            let b = key as u32;
            let dir = if net > 0 { (a, b) } else { (b, a) };
            out.extend(std::iter::repeat_n(dir, net.unsigned_abs() as usize));
        }
    }
    out.sort_unstable();
    out
}

/// Whether the shape encloses a space: every edge has as many triangles one way as the other.
#[must_use]
pub fn closed(m: &PieceMesh) -> bool {
    let (id, _) = welded_ids(m);
    edge_table(m, &id).1 == 0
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

/// Puts a lid on every opening in O(E) using an adjacency list instead of linear scans.
fn lidded_with(m: &PieceMesh, at: &[DVec3], left: &[(u32, u32)]) -> PieceMesh {
    let mut out = m.clone();
    if left.is_empty() {
        return out;
    }
    let e_len = left.len();
    let mut adj: Quick<u32, Vec<usize>> = Quick::with_capacity_and_hasher(e_len, Default::default());
    let mut used = vec![false; e_len];
    for (idx, &(a, _)) in left.iter().enumerate() {
        adj.entry(a).or_default().push(idx);
    }
    for start in (0..e_len).rev() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let (first, mut now) = left[start];
        let mut ring = vec![first, now];
        while now != first {
            let Some(list) = adj.get_mut(&now) else { break };
            let mut next_edge = None;
            while let Some(idx) = list.pop() {
                if !used[idx] {
                    used[idx] = true;
                    next_edge = Some(left[idx].1);
                    break;
                }
            }
            let Some(to) = next_edge else { break };
            now = to;
            if now != first {
                // a figure of eight is two openings
                if let Some(k) = ring.iter().position(|r| *r == now) {
                    lid(&mut out, &ring[k..], at);
                    ring.truncate(k + 1);
                } else {
                    ring.push(now);
                }
            }
        }
        lid(&mut out, &ring, at);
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
    // ears cut off one after another (2D AABB guard skips points far from candidate ear)
    while left.len() > 3 {
        let k = left.len();
        let ear = (0..k).find(|i| {
            let [a, b, c] = [left[(i + k - 1) % k], left[*i], left[(i + 1) % k]];
            let (qa, qb, qc) = (q[a], q[b], q[c]);
            let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
            if turn(qa, qb, qc) <= 1e-12 {
                return false;
            }
            let min_x = qa.x.min(qb.x).min(qc.x);
            let max_x = qa.x.max(qb.x).max(qc.x);
            let min_y = qa.y.min(qb.y).min(qc.y);
            let max_y = qa.y.max(qb.y).max(qc.y);
            !left.iter().any(|&d| {
                if d == a || d == b || d == c {
                    return false;
                }
                let qd = q[d];
                if qd.x < min_x || qd.x > max_x || qd.y < min_y || qd.y > max_y {
                    return false;
                }
                turn(qa, qb, qd) > 1e-12 && turn(qb, qc, qd) > 1e-12 && turn(qc, qa, qd) > 1e-12
            })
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
fn thickened_with(m: &PieceMesh, id: &[u32], at: &[DVec3], open: &[(u32, u32)], thick: f64) -> PieceMesh {
    let mut back = vec![DVec3::ZERO; at.len()];
    for t in m.indices.chunks_exact(3) {
        let t = [t[0], t[1], t[2]].map(|i| id[i as usize] as usize);
        let n = (at[t[1]] - at[t[0]]).cross(at[t[2]] - at[t[0]]);
        t.iter().for_each(|i| back[*i] += n);
    }
    let back: Vec<DVec3> = at.iter().zip(&back).map(|(p, n)| *p - n.normalize_or_zero() * thick).collect();
    let mut out = m.clone();
    out.vertices.reserve(m.vertices.len() + open.len() * 6);
    out.indices.reserve(m.indices.len() + open.len() * 6);
    for t in m.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[2], t[1]].map(|i| back[id[i as usize] as usize]);
        flat(&mut out, [a, b, c]);
    }
    for &(a, b) in open {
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
            let (id, at) = welded(&l.mesh);
            let open = rims(&l.mesh, &id);
            if open.is_empty() {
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
            // Avoid computing area or a discarded lid on sheets that always thicken.
            if matches!(f, Finish::Cloth | Finish::Concrete) {
                l.mesh = thickened_with(&l.mesh, &id, &at, &open, thick);
            } else {
                let area: f64 = l.mesh.indices.chunks_exact(3).map(|t| {
                    let [a, b, c] = [t[0], t[1], t[2]].map(|i| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from)));
                    (b - a).cross(c - a).length() * 0.5
                }).sum();
                let thick = if f == Finish::Plaster && area > 2.0 { 0.12 } else { thick };
                if f == Finish::Plaster {
                    l.mesh = thickened_with(&l.mesh, &id, &at, &open, thick);
                } else {
                    let lid = lidded_with(&l.mesh, &at, &open);
                    l.mesh = if volume(&lid) > area * 0.002 { lid } else { thickened_with(&l.mesh, &id, &at, &open, thick) };
                }
            }
        }
        let at = |v: &foreplay_polyamour::building_pieces::PieceVertex| DVec3::from(v.pos.map(f64::from));
        s.lo = s.lods[0].mesh.vertices.iter().map(at).fold(DVec3::MAX, DVec3::min);
        s.hi = s.lods[0].mesh.vertices.iter().map(at).fold(DVec3::MIN, DVec3::max);
    });
}

/// Cuts a closed shape by the plane where axis `k` is `at`; gives what lies below and above.
#[must_use]
pub fn cut(m: &PieceMesh, k: usize, at: f64) -> [PieceMesh; 2] {
    let n_verts = m.vertices.len();
    let mut sides = Vec::with_capacity(n_verts);
    let mut has_neg = false;
    let mut has_pos = false;
    for v in &m.vertices {
        let d = f64::from(v.pos[k]) - at;
        let s: i8 = if d.abs() < 1e-6 { 0 } else if d > 0.0 { has_pos = true; 1 } else { has_neg = true; -1 };
        sides.push(s);
    }
    if !has_neg {
        return [PieceMesh::default(), m.clone()];
    }
    if !has_pos {
        return [m.clone(), PieceMesh::default()];
    }
    let mut out = [
        PieceMesh {
            vertices: Vec::with_capacity(n_verts / 2 + 64),
            indices: Vec::with_capacity(m.indices.len() / 2 + 64),
        },
        PieceMesh {
            vertices: Vec::with_capacity(n_verts / 2 + 64),
            indices: Vec::with_capacity(m.indices.len() / 2 + 64),
        },
    ];
    // Flat O(1) vertex remap arrays replace HashMap<u32, u32>.
    let mut kept = [vec![u32::MAX; n_verts], vec![u32::MAX; n_verts]];
    let mut made: [Quick<u64, u32>; 2] = [
        Quick::with_capacity_and_hasher(64, Default::default()),
        Quick::with_capacity_and_hasher(64, Default::default()),
    ];
    for t in m.indices.chunks_exact(3) {
        let sa = sides[t[0] as usize];
        let sb = sides[t[1] as usize];
        let sc = sides[t[2] as usize];
        let ts = [sa, sb, sc];
        for (s, sign) in [(0, -1i8), (1, 1i8)] {
            if sa * sign <= 0 && sb * sign <= 0 && sc * sign <= 0 {
                // a face lying in the plane goes with the part it closes, which is on the far side of its normal
                let flat = sa == 0 && sb == 0 && sc == 0;
                if !flat || (m.vertices[t[0] as usize].normal[k] > 0.0) == (sign > 0) {
                    continue;
                }
            }
            let mut ring = Vec::with_capacity(4);
            for j in 0..3 {
                let jn = (j + 1) % 3;
                let (a, b) = (t[j], t[jn]);
                let (s_a, s_b) = (ts[j], ts[jn]);
                if s_a * sign >= 0 {
                    let slot = &mut kept[s][a as usize];
                    if *slot == u32::MAX {
                        *slot = out[s].vertices.len() as u32;
                        out[s].vertices.push(m.vertices[a as usize]);
                    }
                    ring.push(*slot);
                }
                if s_a * s_b < 0 {
                    // from the same end always, so that neighbours agree
                    let key = pack_edge(a, b);
                    let (k0, k1) = (key >> 32, key as u32 as u64);
                    ring.push(*made[s].entry(key).or_insert_with(|| {
                        let (p, q) = (m.vertices[k0 as usize], m.vertices[k1 as usize]);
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
            for j in 2..ring.len() {
                out[s].indices.extend([ring[0], ring[j - 1], ring[j]]);
            }
        }
    }
    out.map(|m| {
        if m.indices.is_empty() {
            return m;
        }
        let (id, at_pts) = welded(&m);
        let open = rims(&m, &id);
        if open.is_empty() { m } else { lidded_with(&m, &at_pts, &open) }
    })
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
            if n <= 1 {
                continue;
            }
            let mut next = Vec::with_capacity(now.len() * n);
            for mut rem in now {
                for i in 1..n {
                    let at = s.lo[k] + long[k] * i as f64 / n as f64;
                    let [lo, hi] = cut(&rem, k, at);
                    if !lo.indices.is_empty() {
                        next.push(lo);
                    }
                    if hi.indices.is_empty() {
                        rem = hi;
                        break;
                    }
                    rem = hi;
                }
                if !rem.indices.is_empty() {
                    next.push(rem);
                }
            }
            now = next;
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
    let mut grid: Quick<[i32; 3], Vec<usize>> = Quick::with_capacity_and_hasher(bears.len(), Default::default());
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
    let mut at: Quick<([i32; 3], [u32; 4]), usize> = Quick::with_capacity_and_hasher(w.model.pieces.len(), Default::default());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::works::{coat, sheet};

    #[test]
    fn close_and_cut_keep_concrete_vaults_and_large_open_rims_watertight() {
        // Concrete vault skips wasted lid generation and thickens to a closed solid.
        let vault = sheet(40, 24, |u, v| {
            let a = std::f64::consts::PI * v;
            DVec3::new(u * 8.0, a.sin() * 2.0, a.cos() * 2.0)
        });
        let mut w = Works::default();
        w.add(vault, coat(Finish::Concrete, 0.5, 0.5, 0.5));
        close(&mut w);
        let solid_v = &w.model.shapes[0].lods[0].mesh;
        assert!(closed(solid_v));
        assert!(volume(solid_v) > 0.1);

        // Open 400-segment cylinder (outward normals) tests O(E) lidded_with on both 400-edge rims.
        let n = 400usize;
        let cyl = sheet(n, 4, |u, v| {
            let a = -u * std::f64::consts::TAU;
            DVec3::new(v * 2.0, a.sin(), a.cos())
        });
        let mut wc = Works::default();
        wc.add(cyl, coat(Finish::Stainless, 0.5, 0.5, 0.5));
        close(&mut wc);
        let solid_c = &wc.model.shapes[0].lods[0].mesh;
        assert!(closed(solid_c));
        let expected_vol = std::f64::consts::PI * 2.0;
        let vol_c = volume(solid_c);
        assert!((vol_c - expected_vol).abs() < 0.05, "vol {vol_c} vs expected {expected_vol}");

        // Cutting through the middle closes both halves with matching volume; missing cut returns intact copy.
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        for v in &solid_c.vertices {
            min_x = min_x.min(v.pos[0]);
            max_x = max_x.max(v.pos[0]);
        }
        let mid_x = f64::from(min_x + max_x) * 0.5;
        let [lo, hi] = cut(solid_c, 0, mid_x);
        assert!(!lo.indices.is_empty() && !hi.indices.is_empty());
        assert!(closed(&lo) && closed(&hi));
        let split_vol = volume(&lo) + volume(&hi);
        assert!((split_vol - vol_c).abs() < 1e-3, "split vol {split_vol} vs {vol_c}");
        let [miss_lo, miss_hi] = cut(solid_c, 0, 99.0);
        assert_eq!(miss_lo.indices.len(), solid_c.indices.len());
        assert!(miss_hi.indices.is_empty());
    }
}
