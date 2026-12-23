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

/// What leaving a vertex out would do: the triangles that go and the ones that come.
struct Step {
    from: usize,
    gone: Vec<u32>,
    new: Vec<([u32; 3], Vec<u32>)>,
    error: f32,
}

/// Shares of the corners at the point of a triangle nearest to `p`.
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
    fn ring(&self, v: usize) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(8);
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
        out
    }

    /// Leave `u` out and join its triangles to its neighbour `to`. `None` where that goes past
    /// the limits or tears the skin.
    fn step(&self, u: usize, to: u32, ring: &[(u32, u32)], most: f32, l: &Limits) -> Option<Step> {
        let shared = ring.iter().find(|r| r.0 == to)?.1;
        let other = self.ring(to as usize);
        // an edge has no common neighbours but the corners across from it
        let common = ring.iter().filter(|r| other.iter().any(|o| o.0 == r.0));
        if common.count() != shared as usize {
            return None;
        }
        let mut new = Vec::with_capacity(8);
        let mut out = vec![u as u32];
        for &t in &self.near[u] {
            let old = self.tri[t as usize];
            out.extend(&self.on[t as usize]);
            if old.contains(&to) {
                continue;
            }
            let tri = old.map(|i| if i as usize == u { to } else { i });
            let n = |t: [u32; 3]| {
                let [a, b, c] = t.map(|i| self.pos(i));
                (b - a).cross(c - a)
            };
            let (x, y) = (n(old), n(tri));
            if x.dot(y) <= 0.3 * x.length() * y.length() {
                return None;
            }
            let long = |i: usize| {
                self.pos(tri[i])
                    .distance_squared(self.pos(tri[(i + 1) % 3]))
            };
            if (0..3).any(|i| tri[i] == to && long(i).max(long((i + 2) % 3)) > l.edge * l.edge) {
                return None;
            }
            new.push((tri, Vec::new()));
        }
        let mut error = 0.0f32;
        for i in out {
            let p = self.pos(i);
            let mut best = (f32::MAX, 0, Vec3::ZERO);
            for (k, (t, _)) in new.iter().enumerate() {
                let c = t.map(|i| self.pos(i));
                let s = nearest(p, c);
                let d = p.distance_squared(c[0] * s.x + c[1] * s.y + c[2] * s.z);
                if d < best.0 {
                    best = (d, k, s);
                }
            }
            let (d, k, s) = best;
            let n = new.get(k)?.0.map(|i| Vec3::from(self.v[i as usize].normal));
            let n = (n[0] * s.x + n[1] * s.y + n[2] * s.z).normalize_or_zero();
            let bend = n.distance(Vec3::from(self.v[i as usize].normal));
            error = error.max(d.sqrt() / l.far).max(bend / l.bend);
            if error > most {
                return None;
            }
            new[k].1.push(i);
        }
        Some(Step {
            from: u,
            gone: self.near[u].clone(),
            new,
            error,
        })
    }

    fn take(&mut self, s: Step) {
        for t in &s.gone {
            for i in self.tri[*t as usize] {
                self.near[i as usize].retain(|k| k != t);
            }
            self.on[*t as usize] = Vec::new();
        }
        debug_assert!(self.near[s.from].is_empty());
        // there are always fewer new ones than old ones
        for (t, (tri, on)) in s.gone.iter().zip(s.new) {
            self.tri[*t as usize] = tri;
            self.on[*t as usize] = on;
            for i in tri {
                self.near[i as usize].push(*t);
            }
        }
    }
}

/// `m` with the vertices left out that its look does not need. Where two parts of it meet in
/// vertices at the same place, such as the sharp edge of a cut end, they stay together.
#[must_use]
pub fn thin(m: &Piece, limits: &Limits) -> Piece {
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
    // the vertex at the same place, on the other side of a sharp edge
    let mut at: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    for (i, v) in m.vertices.iter().enumerate() {
        at.entry(v.pos.map(f32::to_bits))
            .or_default()
            .push(i as u32);
    }
    let twin = |i: u32| at[&m.vertices[i as usize].pos.map(f32::to_bits)].as_slice();
    for most in [0.15, 0.4, 0.7, 1.0, 1.0, 1.0] {
        let mut some = false;
        for u in 0..m.vertices.len() {
            if s.near[u].is_empty() {
                continue;
            }
            let ring = s.ring(u);
            let border = ring.iter().any(|r| r.1 == 1);
            let both = twin(u as u32);
            if both.len() > 2 || (border != (both.len() == 2)) {
                continue;
            }
            let other = both.iter().copied().find(|o| *o as usize != u);
            let mut best: Option<Vec<Step>> = None;
            let error = |b: &[Step]| b.iter().fold(0.0f32, |e, s| e.max(s.error));
            for &(to, sides) in &ring {
                // the border shrinks only along itself
                if border && sides != 1 {
                    continue;
                }
                let most = best.as_ref().map_or(most, |b| error(b));
                let Some(one) = s.step(u, to, &ring, most, limits) else {
                    continue;
                };
                let mut steps = vec![one];
                if let Some(o) = other {
                    let ring = s.ring(o as usize);
                    let far = ring.iter().find(|r| {
                        r.1 == 1 && m.vertices[r.0 as usize].pos == m.vertices[to as usize].pos
                    });
                    let Some(two) = far.and_then(|f| s.step(o as usize, f.0, &ring, most, limits))
                    else {
                        continue;
                    };
                    steps.push(two);
                }
                if best.as_ref().is_none_or(|b| error(&steps) < error(b)) {
                    best = Some(steps);
                }
            }
            for step in best.into_iter().flatten() {
                s.take(step);
                some = true;
            }
        }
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
        // a triangle that went is in no vertex's list
        if !s.near[t[0] as usize].contains(&(k as u32)) {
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
