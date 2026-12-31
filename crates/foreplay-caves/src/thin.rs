// SPDX-License-Identifier: MPL-2.0
//! Fewer triangles for a piece that keeps its look: a vertex is left out only where the skin
//! without it stays close to every vertex left out so far, in place and in normal. The vertices
//! that stay are untouched, so they still carry the shading of the fine piece.

use std::collections::HashMap;

use bevy_math::Vec3;

use crate::{Piece, Vertex};

/// How far the thinned skin may be from the fine one.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Metres between a vertex left out and the skin.
    pub far: f32,
    /// Length of the difference between its normal and the one the skin has there.
    pub bend: f32,
    /// Longest edge, metres: light is kept at the vertices.
    pub edge: f32,
}

struct Skin<'a> {
    v: &'a [Vertex],
    tri: Vec<[u32; 3]>,
    /// The vertices left out that lie on each triangle.
    on: Vec<Vec<u32>>,
    /// The triangles around each vertex.
    near: Vec<Vec<u32>>,
}

/// Precomputed triangle basis for repeated closest-point queries against the same face.
#[derive(Clone, Copy)]
struct TriGeom {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    ab: Vec3,
    ac: Vec3,
    bc: Vec3,
    n: Vec3,
    inv_n2: f32,
    inv_ab2: f32,
    inv_bc2: f32,
    inv_ca2: f32,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
}

impl TriGeom {
    #[inline]
    fn new(v: &[Vertex], tri: [u32; 3]) -> Self {
        let a = Vec3::from(v[tri[0] as usize].pos);
        let b = Vec3::from(v[tri[1] as usize].pos);
        let c = Vec3::from(v[tri[2] as usize].pos);
        let ab = b - a;
        let ac = c - a;
        let bc = c - b;
        let ca = a - c;
        let n = ab.cross(ac);
        let l2 = n.length_squared();
        Self {
            a,
            b,
            c,
            ab,
            ac,
            bc,
            n,
            inv_n2: if l2 > 0.0 { 1.0 / l2 } else { 0.0 },
            inv_ab2: 1.0 / ab.length_squared().max(1e-20),
            inv_bc2: 1.0 / bc.length_squared().max(1e-20),
            inv_ca2: 1.0 / ca.length_squared().max(1e-20),
            n0: Vec3::from(v[tri[0] as usize].normal),
            n1: Vec3::from(v[tri[1] as usize].normal),
            n2: Vec3::from(v[tri[2] as usize].normal),
        }
    }

    #[inline]
    fn nearest(&self, p: Vec3) -> (f32, Vec3) {
        let ap = p - self.a;
        if self.inv_n2 > 0.0 {
            let v = ap.cross(self.ac).dot(self.n) * self.inv_n2;
            let w = self.ab.cross(ap).dot(self.n) * self.inv_n2;
            if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
                let s = Vec3::new(1.0 - v - w, v, w);
                let q = self.a * s.x + self.b * s.y + self.c * s.z;
                return (p.distance_squared(q), s);
            }
        }
        let t0 = (ap.dot(self.ab) * self.inv_ab2).clamp(0.0, 1.0);
        let d0 = p.distance_squared(self.a + self.ab * t0);
        let t1 = ((p - self.b).dot(self.bc) * self.inv_bc2).clamp(0.0, 1.0);
        let d1 = p.distance_squared(self.b + self.bc * t1);
        let t2 = ((p - self.c).dot(self.a - self.c) * self.inv_ca2).clamp(0.0, 1.0);
        let d2 = p.distance_squared(self.c + (self.a - self.c) * t2);
        if d0 <= d1 && d0 <= d2 {
            (d0, Vec3::new(1.0 - t0, t0, 0.0))
        } else if d1 <= d2 {
            (d1, Vec3::new(0.0, 1.0 - t1, t1))
        } else {
            (d2, Vec3::new(t2, 0.0, 1.0 - t2))
        }
    }
}

/// Reusable scratch buffers for `Skin::step` eliminating per-candidate heap churn.
#[derive(Default)]
struct StepBuf {
    from: usize,
    gone: Vec<u32>,
    new_tri: Vec<[u32; 3]>,
    new_geom: Vec<TriGeom>,
    new_on_start: Vec<usize>,
    new_on_data: Vec<u32>,
    out: Vec<u32>,
    counts: Vec<usize>,
    assign_buf: Vec<(usize, u32)>,
    other_ring: Vec<(u32, u32)>,
    error: f32,
}

impl StepBuf {
    fn clear(&mut self) {
        self.gone.clear();
        self.new_tri.clear();
        self.new_geom.clear();
        self.new_on_start.clear();
        self.new_on_data.clear();
        self.out.clear();
        self.counts.clear();
        self.assign_buf.clear();
        self.other_ring.clear();
        self.error = 0.0;
    }
}

/// Shares of the corners at the point of a triangle nearest to `p`.
#[cfg(test)]
fn nearest(p: Vec3, [a, b, c]: [Vec3; 3]) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let n = ab.cross(ac);
    let l = n.length_squared();
    if l > 0.0 {
        let v = ap.cross(ac).dot(n) / l;
        let w = ab.cross(ap).dot(n) / l;
        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
            return Vec3::new(1.0 - v - w, v, w);
        }
    }
    let along = |a: Vec3, b: Vec3| {
        let d = b - a;
        let t = ((p - a).dot(d) / d.length_squared().max(1e-20)).clamp(0.0, 1.0);
        (t, p.distance_squared(a + d * t))
    };
    let (r, s, t) = (along(a, b), along(b, c), along(c, a));
    if r.1 <= s.1 && r.1 <= t.1 {
        Vec3::new(1.0 - r.0, r.0, 0.0)
    } else if s.1 <= t.1 {
        Vec3::new(0.0, 1.0 - s.0, s.0)
    } else {
        Vec3::new(t.0, 0.0, 1.0 - t.0)
    }
}

impl Skin<'_> {
    fn pos(&self, i: u32) -> Vec3 {
        Vec3::from(self.v[i as usize].pos)
    }

    /// The vertices joined to `v`, each with the number of triangles on that edge.
    fn ring_into(&self, v: usize, out: &mut Vec<(u32, u32)>) {
        out.clear();
        for &t in &self.near[v] {
            for i in self.tri[t as usize] {
                if i as usize == v {
                    continue;
                }
                match out.iter_mut().find(|o| o.0 == i) {
                    Some(o) => o.1 += 1,
                    None => out.push((i, 1)),
                }
            }
        }
    }

    /// Leave `u` out and join its triangles to its neighbour `to`, writing into `buf`.
    /// Returns `false` where that goes past the limits or tears the skin.
    fn step_into(
        &self,
        u: usize,
        to: u32,
        ring: &[(u32, u32)],
        most: f32,
        l: &Limits,
        buf: &mut StepBuf,
    ) -> bool {
        let Some(shared) = ring.iter().find(|r| r.0 == to).map(|r| r.1) else {
            return false;
        };
        buf.clear();
        self.ring_into(to as usize, &mut buf.other_ring);
        // an edge has no common neighbours but the corners across from it
        let common = ring
            .iter()
            .filter(|r| buf.other_ring.iter().any(|o| o.0 == r.0))
            .count();
        if common != shared as usize {
            return false;
        }
        buf.from = u;
        buf.out.push(u as u32);
        let edge_sq = l.edge * l.edge;
        let n = |t: [u32; 3]| {
            let [a, b, c] = t.map(|i| self.pos(i));
            (b - a).cross(c - a)
        };
        for &t in &self.near[u] {
            let old = self.tri[t as usize];
            buf.out.extend_from_slice(&self.on[t as usize]);
            if old.contains(&to) {
                continue;
            }
            let tri = old.map(|i| if i as usize == u { to } else { i });
            let g = TriGeom::new(self.v, tri);
            let old_n = n(old);
            let dot = old_n.dot(g.n);
            if dot <= 0.0 || dot * dot <= 0.09 * old_n.length_squared() * g.n.length_squared() {
                return false;
            }
            let d01 = g.ab.length_squared();
            let d12 = g.bc.length_squared();
            let d20 = g.ac.length_squared();
            if (tri[0] == to && d01.max(d20) > edge_sq)
                || (tri[1] == to && d12.max(d01) > edge_sq)
                || (tri[2] == to && d20.max(d12) > edge_sq)
            {
                return false;
            }
            buf.new_tri.push(tri);
            buf.new_geom.push(g);
        }
        let max_d_sq = (most * l.far) * (most * l.far);
        let inv_far = 1.0 / l.far;
        let inv_bend = 1.0 / l.bend;
        let mut error = 0.0f32;
        let n_new = buf.new_tri.len();
        for &i in &buf.out {
            let p = self.pos(i);
            let mut best = (f32::MAX, 0usize, Vec3::ZERO);
            for (k, g) in buf.new_geom.iter().enumerate() {
                let (d, s) = g.nearest(p);
                if d < best.0 {
                    best = (d, k, s);
                }
            }
            let (d, k, s) = best;
            if d > max_d_sq {
                return false;
            }
            let Some(g) = buf.new_geom.get(k) else {
                return false;
            };
            let nv = (g.n0 * s.x + g.n1 * s.y + g.n2 * s.z).normalize_or_zero();
            let bend = nv.distance(Vec3::from(self.v[i as usize].normal));
            error = error.max(d.sqrt() * inv_far).max(bend * inv_bend);
            if error > most {
                return false;
            }
            buf.assign_buf.push((k, i));
        }
        // Pack per-triangle `on` lists contiguously in `buf.new_on_data`.
        buf.new_on_start.reserve(n_new + 1);
        buf.counts.resize(n_new, 0);
        for &(k, _) in &buf.assign_buf {
            buf.counts[k] += 1;
        }
        let mut off = 0usize;
        for c in &mut buf.counts {
            buf.new_on_start.push(off);
            let cnt = *c;
            *c = off;
            off += cnt;
        }
        buf.new_on_start.push(off);
        buf.new_on_data.resize(off, 0);
        for &(k, i) in &buf.assign_buf {
            let pos = buf.counts[k];
            buf.new_on_data[pos] = i;
            buf.counts[k] = pos + 1;
        }
        buf.gone.extend_from_slice(&self.near[u]);
        buf.error = error;
        true
    }

    fn take(&mut self, s: &StepBuf) {
        for t in &s.gone {
            for i in self.tri[*t as usize] {
                let list = &mut self.near[i as usize];
                if let Some(pos) = list.iter().position(|k| k == t) {
                    list.swap_remove(pos);
                }
            }
            self.on[*t as usize].clear();
        }
        debug_assert!(self.near[s.from].is_empty());
        // there are always fewer new ones than old ones
        for (idx, t) in s.gone.iter().zip(s.new_tri.iter().enumerate()) {
            let (new_idx, &tri) = t;
            self.tri[*idx as usize] = tri;
            let lo = s.new_on_start[new_idx];
            let hi = s.new_on_start[new_idx + 1];
            let slot = &mut self.on[*idx as usize];
            slot.clear();
            slot.extend_from_slice(&s.new_on_data[lo..hi]);
            for i in tri {
                self.near[i as usize].push(*idx);
            }
        }
    }
}

/// `m` with the vertices left out that its look does not need. Where two parts of it meet in
/// vertices at the same place, such as the sharp edge of a cut end, they stay together.
#[must_use]
pub fn thin(m: &Piece, limits: &Limits) -> Piece {
    const NONE: u32 = u32::MAX;
    const MULTI: u32 = u32::MAX - 1;
    let tri: Vec<[u32; 3]> = m
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mut near = vec![Vec::new(); m.vertices.len()];
    for (k, t) in tri.iter().enumerate() {
        for i in t {
            near[*i as usize].push(k as u32);
        }
    }
    let mut s = Skin {
        v: &m.vertices,
        on: vec![Vec::new(); tri.len()],
        tri,
        near,
    };
    // Precompute twin-vertex index once instead of hashing every vertex on every pass.
    let mut at: HashMap<[u32; 3], u32> = HashMap::with_capacity(m.vertices.len());
    let mut twins = vec![NONE; m.vertices.len()];
    for (i, v) in m.vertices.iter().enumerate() {
        let key = v.pos.map(f32::to_bits);
        if let Some(&first) = at.get(&key) {
            if first == MULTI {
                twins[i] = MULTI;
            } else if twins[first as usize] == NONE {
                twins[first as usize] = i as u32;
                twins[i] = first;
            } else {
                let prev = twins[first as usize];
                twins[first as usize] = MULTI;
                twins[prev as usize] = MULTI;
                twins[i] = MULTI;
                at.insert(key, MULTI);
            }
        } else {
            at.insert(key, i as u32);
        }
    }
    let mut alive = vec![true; s.tri.len()];
    let mut dirty = vec![true; m.vertices.len()];
    let mut next_dirty = vec![false; m.vertices.len()];
    let mut ring_u = Vec::with_capacity(16);
    let mut ring_o = Vec::with_capacity(16);
    let mut cand_a = StepBuf::default();
    let mut cand_b = StepBuf::default();
    let mut best_a = StepBuf::default();
    let mut best_b = StepBuf::default();
    let mut prev_most = -1.0f32;
    let mut touched_verts = Vec::with_capacity(64);
    for most in [0.15f32, 0.4, 0.7, 1.0, 1.0, 1.0] {
        let same_most = most.to_bits() == prev_most.to_bits();
        if !same_most {
            dirty.fill(true);
            prev_most = most;
        }
        next_dirty.fill(false);
        let mut some = false;
        for u in 0..m.vertices.len() {
            if same_most && !dirty[u] {
                continue;
            }
            if s.near[u].is_empty() {
                continue;
            }
            let twin_u = twins[u];
            if twin_u == MULTI {
                continue;
            }
            s.ring_into(u, &mut ring_u);
            let border = ring_u.iter().any(|r| r.1 == 1);
            if border != (twin_u != NONE) {
                continue;
            }
            let mut has_best = false;
            let mut has_best_b = false;
            let mut best_err = most;
            for &(to, sides) in &ring_u {
                // the border shrinks only along itself
                if border && sides != 1 {
                    continue;
                }
                if !s.step_into(u, to, &ring_u, best_err, limits, &mut cand_a) {
                    continue;
                }
                let mut cand_err = cand_a.error;
                let mut cand_has_b = false;
                if twin_u != NONE {
                    s.ring_into(twin_u as usize, &mut ring_o);
                    let far = ring_o.iter().find(|r| {
                        r.1 == 1 && m.vertices[r.0 as usize].pos == m.vertices[to as usize].pos
                    });
                    let Some(f) = far else {
                        continue;
                    };
                    if !s.step_into(twin_u as usize, f.0, &ring_o, best_err, limits, &mut cand_b) {
                        continue;
                    }
                    cand_err = cand_err.max(cand_b.error);
                    cand_has_b = true;
                }
                if !has_best || cand_err < best_err {
                    has_best = true;
                    has_best_b = cand_has_b;
                    best_err = cand_err;
                    std::mem::swap(&mut best_a, &mut cand_a);
                    if cand_has_b {
                        std::mem::swap(&mut best_b, &mut cand_b);
                    }
                }
            }
            if has_best {
                // Mark 1-ring of affected vertices (and their neighbors) dirty for repeated `most` passes.
                touched_verts.clear();
                for &ti in &best_a.gone {
                    touched_verts.extend_from_slice(&s.tri[ti as usize]);
                }
                if has_best_b {
                    for &ti in &best_b.gone {
                        touched_verts.extend_from_slice(&s.tri[ti as usize]);
                    }
                }
                for &ti in &best_a.gone[best_a.new_tri.len()..] {
                    alive[ti as usize] = false;
                }
                s.take(&best_a);
                some = true;
                if has_best_b {
                    for &ti in &best_b.gone[best_b.new_tri.len()..] {
                        alive[ti as usize] = false;
                    }
                    s.take(&best_b);
                }
                for &vi in &touched_verts {
                    let vu = vi as usize;
                    dirty[vu] = true;
                    next_dirty[vu] = true;
                    if twins[vu] != NONE && twins[vu] != MULTI {
                        let tw = twins[vu] as usize;
                        dirty[tw] = true;
                        next_dirty[tw] = true;
                    }
                    for &nt in &s.near[vu] {
                        for nv in s.tri[nt as usize] {
                            let nvu = nv as usize;
                            dirty[nvu] = true;
                            next_dirty[nvu] = true;
                            if twins[nvu] != NONE && twins[nvu] != MULTI {
                                let tw = twins[nvu] as usize;
                                dirty[tw] = true;
                                next_dirty[tw] = true;
                            }
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut dirty, &mut next_dirty);
        if !some && most >= 1.0 {
            break;
        }
    }
    let mut out = Piece {
        part: m.part,
        ..Piece::default()
    };
    let mut map = vec![u32::MAX; m.vertices.len()];
    for (k, t) in s.tri.iter().enumerate() {
        if !alive[k] {
            continue;
        }
        for i in t {
            let to = &mut map[*i as usize];
            if *to == u32::MAX {
                *to = out.vertices.len() as u32;
                out.vertices.push(m.vertices[*i as usize]);
            }
            out.indices.push(*to);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lying log, open at its ends, with a cut end on one side.
    fn log() -> Piece {
        let (around, rings) = (32u32, 60u32);
        let mut m = Piece::default();
        let at = |i: u32, z: f32, r: f32| {
            let t = i as f32 / around as f32 * std::f32::consts::TAU;
            let r = r * (1.0 + 0.04 * libm::sinf(3.0 * t + z * 4.0));
            [r * libm::cosf(t), r * libm::sinf(t), z]
        };
        let mut put = |pos| {
            m.vertices.push(Vertex {
                pos,
                ..Vertex::default()
            });
        };
        for j in 0..=rings {
            (0..around).for_each(|i| put(at(i, j as f32 * 0.04, 0.1)));
        }
        (0..around).for_each(|i| put(at(i, 0.0, 0.1)));
        put([0.0; 3]);
        for i in 0..around {
            let k = (i + 1) % around;
            for j in 0..rings {
                let [a, b, c, d] =
                    [(j, i), (j, k), (j + 1, k), (j + 1, i)].map(|(j, i)| j * around + i);
                m.indices.extend([a, b, c, a, c, d]);
            }
            let base = (rings + 1) * around;
            m.indices.extend([base + i, base + around, base + k]);
        }
        crate::lathe::smooth_normals(&mut m);
        m
    }

    #[test]
    fn a_thin_log_looks_like_the_fine_one() {
        let fine = log();
        let l = Limits {
            far: 0.002,
            bend: 0.25,
            edge: 0.25,
        };
        let m = thin(&fine, &l);
        assert!(
            m.indices.len() * 3 < fine.indices.len(),
            "{}",
            m.indices.len()
        );
        assert!(m.vertices.iter().all(|v| fine.vertices.contains(v)));
        let place = |i: &u32| Vec3::from(m.vertices[*i as usize].pos);
        for v in &fine.vertices {
            let p = Vec3::from(v.pos);
            let d = m.indices.chunks_exact(3).map(|t| {
                let c = [place(&t[0]), place(&t[1]), place(&t[2])];
                let s = nearest(p, c);
                p.distance(c[0] * s.x + c[1] * s.y + c[2] * s.z)
            });
            assert!(d.fold(f32::MAX, f32::min) < l.far * 1.01);
        }
        // the only open edge is the end that was open: the cut end still closes the other
        let mut edges: HashMap<[[u32; 3]; 2], i32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for k in 0..3 {
                let e =
                    [t[k], t[(k + 1) % 3]].map(|i| m.vertices[i as usize].pos.map(f32::to_bits));
                *edges.entry(e).or_default() += 1;
            }
        }
        for [a, b] in edges.keys() {
            let open = a[2] == b[2] && f32::from_bits(a[2]) > 1.0;
            assert!(open || edges.contains_key(&[*b, *a]), "a crack");
        }
    }
}
