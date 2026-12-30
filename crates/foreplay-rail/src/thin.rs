// SPDX-License-Identifier: MPL-2.0
//! The same piece with fewer triangles, for shelves and for far away: edges are drawn together
//! where the surface stays within a given distance of where it was.
//!
//! Own implementation of the error measure in M. Garland and P. Heckbert, "Surface Simplification
//! Using Quadric Error Metrics" (1997).

use crate::model::Mesh;
use bevy_math::{DVec3, Vec3};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// Mixes keys quickly; they are our own numbers, so nobody can make them clash.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|b| self.write_u64(u64::from(*b)));
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    fn write_i32(&mut self, x: i32) {
        self.write_u64(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
pub type Quick<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

/// Squared distances to a set of planes, and how much surface they stand for.
#[derive(Clone, Copy, Default)]
struct Planes {
    a: [f64; 6],
    b: DVec3,
    c: f64,
    area: f64,
}

impl Planes {
    fn plane(n: DVec3, p: DVec3, area: f64) -> Self {
        let d = -n.dot(p);
        Self { a: [n.x * n.x, n.x * n.y, n.x * n.z, n.y * n.y, n.y * n.z, n.z * n.z].map(|q| q * area), b: n * (d * area), c: d * d * area, area }
    }
    fn add(&mut self, o: &Self) {
        for (a, b) in self.a.iter_mut().zip(o.a) {
            *a += b;
        }
        self.b += o.b;
        self.c += o.c;
        self.area += o.area;
    }
    fn at_raw(&self, p: DVec3) -> f64 {
        let a = &self.a;
        let m = DVec3::new(a[0] * p.x + a[1] * p.y + a[2] * p.z, a[1] * p.x + a[3] * p.y + a[4] * p.z, a[2] * p.x + a[4] * p.y + a[5] * p.z);
        (p.dot(m) + 2.0 * self.b.dot(p) + self.c).max(0.0)
    }
}

struct Pull {
    cost: f64,
    a: u32,
    b: u32,
    /// Ages of both points when this was reckoned.
    age: (u32, u32),
    to: DVec3,
}
impl PartialEq for Pull {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Pull {}
impl PartialOrd for Pull {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pull {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost).then(o.a.cmp(&self.a)).then(o.b.cmp(&self.b))
    }
}

/// `m` with every surface within about `far` metres of where it was. Parts smaller than that
/// disappear.
#[must_use]
pub fn thinned(m: &Mesh, far: f64) -> Mesh {
    if m.tris.is_empty() {
        return Mesh::default();
    }
    let mut place: Quick<[i32; 3], u32> = Quick::with_capacity_and_hasher(m.points.len(), Default::default());
    let mut pts: Vec<DVec3> = Vec::with_capacity(m.points.len());
    let mut id: Vec<u32> = Vec::with_capacity(m.points.len());
    for v in &m.points {
        let p = v.as_dvec3();
        let key = (p * 1e5).round().as_ivec3().to_array();
        id.push(*place.entry(key).or_insert_with(|| {
            let idx = pts.len() as u32;
            pts.push(p);
            idx
        }));
    }
    drop(place);
    let n_pts = pts.len();
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(m.tris.len());
    for t in &m.tris {
        let mapped = [id[t[0] as usize], id[t[1] as usize], id[t[2] as usize]];
        if mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
            tris.push(mapped);
        }
    }
    drop(id);
    let n_tris = tris.len();
    let mut q = vec![Planes::default(); n_pts];
    // Flat intrusive adjacency pool: 3 allocations total instead of one Vec per vertex.
    let mut head = vec![u32::MAX; n_pts];
    let mut link_tri = Vec::with_capacity(n_tris * 3);
    let mut link_next = Vec::with_capacity(n_tris * 3);
    let mut tri_n = Vec::with_capacity(n_tris);
    let mut edges: Vec<(u64, u32)> = Vec::with_capacity(n_tris * 3);
    let normal = |pts: &[DVec3], t: [u32; 3]| {
        let p0 = pts[t[0] as usize];
        (pts[t[1] as usize] - p0).cross(pts[t[2] as usize] - p0)
    };
    let pack_edge = |a: u32, b: u32| -> u64 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        (u64::from(lo) << 32) | u64::from(hi)
    };
    for (k, &t) in tris.iter().enumerate() {
        let ku = k as u32;
        let c = normal(&pts, t);
        tri_n.push(c);
        let area = c.length() * 0.5;
        let n = c.normalize_or_zero();
        let w = area + 1e-12;
        for i in 0..3 {
            let vi = t[i] as usize;
            q[vi].add(&Planes::plane(n, pts[vi], w));
            let node = link_tri.len() as u32;
            link_tri.push(ku);
            link_next.push(head[vi]);
            head[vi] = node;
            edges.push((pack_edge(t[i], t[(i + 1) % 3]), ku));
        }
    }
    edges.sort_unstable_by_key(|e| e.0);
    let limit = far * far;
    let mut age = vec![0u32; n_pts];
    let pull = |a: u32, b: u32, pts: &[DVec3], q: &[Planes], age: &[u32]| {
        let mut s = q[a as usize];
        s.add(&q[b as usize]);
        let inv_area = 1.0 / s.area.max(1e-18);
        let (p, r) = (pts[a as usize], pts[b as usize]);
        let (to, raw) = [p, r, (p + r) * 0.5]
            .map(|x| (x, s.at_raw(x)))
            .into_iter()
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap_or((p, f64::MAX));
        // among equals, short edges first
        Pull { cost: raw * inv_area + p.distance_squared(r) * 1e-6, a, b, age: (age[a as usize], age[b as usize]), to }
    };
    // First pass detects open-rim edges (count == 1) and adds their wall planes before scoring.
    let mut i = 0;
    while i < edges.len() {
        let key = edges[i].0;
        let k0 = edges[i].1;
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == key {
            j += 1;
        }
        if j - i == 1 {
            let a = (key >> 32) as usize;
            let b = key as u32 as usize;
            let (p, r) = (pts[a], pts[b]);
            let wall = tri_n[k0 as usize].normalize_or_zero().cross(r - p).normalize_or_zero();
            let s = Planes::plane(wall, p, p.distance_squared(r));
            q[a].add(&s);
            q[b].add(&s);
        }
        i = j;
    }
    let mut heap: BinaryHeap<Pull> = BinaryHeap::new();
    let mut i = 0;
    while i < edges.len() {
        let key = edges[i].0;
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == key {
            j += 1;
        }
        let a = (key >> 32) as u32;
        let b = key as u32;
        let cand = pull(a, b, &pts, &q, &age);
        if cand.cost < limit {
            heap.push(cand);
        }
        i = j;
    }
    drop(edges);
    if heap.is_empty() {
        // Nothing can collapse within `far`: emit surviving non-degenerate triangles directly.
        let mut out = Mesh::default();
        let mut own = vec![u32::MAX; n_pts];
        for (k, &t) in tris.iter().enumerate() {
            if tri_n[k].length_squared() < 1e-22 {
                continue;
            }
            out.tris.push(t.map(|vi| {
                let slot = &mut own[vi as usize];
                if *slot == u32::MAX {
                    *slot = out.points.len() as u32;
                    out.points.push(pts[vi as usize].as_vec3());
                }
                *slot
            }));
        }
        return out;
    }
    let mut dead = vec![false; n_tris];
    let mut seen = vec![0u32; n_pts];
    let mut stamp = 0u32;
    let mut next_buf: Vec<u32> = Vec::with_capacity(32);
    while let Some(Pull { a, b, age: old, to, .. }) = heap.pop() {
        if (age[a as usize], age[b as usize]) != old {
            continue;
        }
        // no triangle may turn over
        let mut flipped = false;
        for (x, other) in [(a, b), (b, a)] {
            let mut node = head[x as usize];
            while node != u32::MAX {
                let k = link_tri[node as usize] as usize;
                node = link_next[node as usize];
                if dead[k] {
                    continue;
                }
                let t = tris[k];
                if t[0] == other || t[1] == other || t[2] == other {
                    continue;
                }
                let was = tri_n[k];
                let p0 = if t[0] == x { to } else { pts[t[0] as usize] };
                let p1 = if t[1] == x { to } else { pts[t[1] as usize] };
                let p2 = if t[2] == x { to } else { pts[t[2] as usize] };
                let now = (p1 - p0).cross(p2 - p0);
                let dot = now.dot(was);
                if dot <= 0.0 || dot * dot <= 0.04 * now.length_squared() * was.length_squared() {
                    flipped = true;
                    break;
                }
            }
            if flipped {
                break;
            }
        }
        if flipped {
            continue;
        }
        pts[a as usize] = to;
        let qb = q[b as usize];
        q[a as usize].add(&qb);
        // Prune dead links from `a` and refresh normals of triangles incident to `a`.
        let mut new_head = u32::MAX;
        let mut node = head[a as usize];
        while node != u32::MAX {
            let nxt = link_next[node as usize];
            let k = link_tri[node as usize] as usize;
            if !dead[k] {
                tri_n[k] = normal(&pts, tris[k]);
                link_next[node as usize] = new_head;
                new_head = node;
            }
            node = nxt;
        }
        // Splice live non-degenerate triangles from `b` into `a`, reusing link nodes.
        let mut node = head[b as usize];
        head[b as usize] = u32::MAX;
        while node != u32::MAX {
            let nxt = link_next[node as usize];
            let k = link_tri[node as usize] as usize;
            if !dead[k] {
                let t = &mut tris[k];
                if t[0] == a || t[1] == a || t[2] == a {
                    dead[k] = true;
                } else {
                    for vi in t.iter_mut() {
                        if *vi == b {
                            *vi = a;
                        }
                    }
                    tri_n[k] = normal(&pts, *t);
                    link_next[node as usize] = new_head;
                    new_head = node;
                }
            }
            node = nxt;
        }
        head[a as usize] = new_head;
        age[a as usize] += 1;
        age[b as usize] = u32::MAX;
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen.fill(0);
            stamp = 1;
        }
        seen[a as usize] = stamp;
        next_buf.clear();
        let mut node = new_head;
        while node != u32::MAX {
            let k = link_tri[node as usize] as usize;
            node = link_next[node as usize];
            for &vi in &tris[k] {
                if seen[vi as usize] != stamp {
                    seen[vi as usize] = stamp;
                    next_buf.push(vi);
                }
            }
        }
        for &n in &next_buf {
            let cand = pull(a.min(n), a.max(n), &pts, &q, &age);
            if cand.cost < limit {
                heap.push(cand);
            }
        }
    }
    let mut out = Mesh::default();
    let mut own = vec![u32::MAX; n_pts];
    for (k, &t) in tris.iter().enumerate() {
        if dead[k] || tri_n[k].length_squared() < 1e-22 {
            continue;
        }
        out.tris.push(t.map(|vi| {
            let slot = &mut own[vi as usize];
            if *slot == u32::MAX {
                *slot = out.points.len() as u32;
                out.points.push(pts[vi as usize].as_vec3());
            }
            *slot
        }));
    }
    out
}

/// `m` cut across at least every `long` metres, so that light worked out at the corners shows on
/// wide flat sides. Neighbours are cut in the same places and stay joined.
#[must_use]
pub fn split(m: &Mesh, long: f32) -> Mesh {
    let mut out = Mesh { points: m.points.clone(), tris: m.tris.clone(), ..Mesh::default() };
    let (lo, hi) = m.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    for axis in 0..3 {
        let cells = ((hi[axis] - lo[axis]) / long - 0.01).ceil().max(1.0) as usize;
        for k in 1..cells {
            let at = lo[axis] + (hi[axis] - lo[axis]) * k as f32 / cells as f32;
            // points almost on the cut count as on it
            let side = |p: Vec3| { let d = p[axis] - at; if d.abs() < 2e-4 { 0 } else if d < 0.0 { -1 } else { 1 } };
            let mut middle: Quick<(u32, u32), u32> = Quick::default();
            for i in 0..out.tris.len() {
                let t = out.tris[i];
                let d = t.map(|i| side(out.points[i as usize]));
                let crossed = |a: usize, b: usize| d[a] * d[b] < 0;
                let mut cut = |a: u32, b: u32| {
                    *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let (p, q) = (out.points[a.min(b) as usize], out.points[a.max(b) as usize]);
                        out.points.push(p + (q - p) * ((at - p[axis]) / (q[axis] - p[axis])));
                        out.points.len() as u32 - 1
                    })
                };
                // turned until the corner that stands alone comes first
                let Some(r) = (0..3).find(|r| crossed(*r, (r + 1) % 3) && (crossed(*r, (r + 2) % 3) || d[(r + 2) % 3] == 0)) else { continue };
                let [a, b, c] = [0, 1, 2].map(|i| t[(i + r) % 3]);
                let x = cut(a, b);
                if d[(r + 2) % 3] == 0 {
                    out.tris[i] = [a, x, c];
                    out.tris.push([x, b, c]);
                } else {
                    let y = cut(a, c);
                    out.tris[i] = [a, x, y];
                    out.tris.extend([[x, b, c], [x, c, y]]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{boxed, v};

    fn area(m: &Mesh) -> f32 {
        m.tris.iter().map(|t| { let p = t.map(|i| m.points[i as usize]); (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5 }).sum()
    }

    #[test]
    fn flat_sides_need_few_triangles_and_splitting_keeps_them_whole() {
        let b = split(&boxed(v(-2.0, -0.2, -0.05), v(2.0, 0.2, 0.05), 0.0), 0.1);
        let t = thinned(&b, 0.001);
        assert!(b.tris.len() > 1000 && t.tris.len() < 40, "{} {}", b.tris.len(), t.tris.len());
        assert!((area(&b) - area(&t)).abs() < 0.01);
        let s = split(&t, 0.3);
        assert!(s.tris.len() < 800, "{}", s.tris.len());
        assert!((area(&s) - area(&t)).abs() < 1e-3);
        // closed: every edge is used once each way
        let mut e = std::collections::HashMap::new();
        for t in &s.tris {
            for i in 0..3 {
                *e.entry((t[i], t[(i + 1) % 3])).or_insert(0) += 1;
                assert!(s.points[t[i] as usize].distance(s.points[t[(i + 1) % 3] as usize]) <= 0.53);
            }
        }
        assert!(e.iter().all(|((a, b), n)| *n == 1 && e.contains_key(&(*b, *a))));
        let hi = s.points.iter().fold(Vec3::MIN, |h, p| h.max(*p));
        assert!(hi.distance(v(2.0, 0.2, 0.05)) < 1e-3);
    }

    #[test]
    fn sharp_box_fast_path_drops_degenerates_and_preserves_area() {
        let mut b = boxed(v(-0.5, -0.5, -0.5), v(0.5, 0.5, 0.5), 0.0);
        let base_area = area(&b);
        let base_tris = b.tris.len();
        // Inject a degenerate zero-area triangle that the zero-collapse fast path must drop.
        b.tris.push([0, 0, 1]);
        let t = thinned(&b, 0.006);
        assert_eq!(t.tris.len(), base_tris);
        assert!((area(&t) - base_area).abs() < 1e-5);
    }
}
