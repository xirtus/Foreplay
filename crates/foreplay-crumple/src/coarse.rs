// SPDX-License-Identifier: MPL-2.0
//! Turns a finely drawn vehicle into sheets coarse enough to solve, and carries the fine
//! drawing along on them.
//!
//! Short edges are drawn together one by one, cheapest change of shape first, so a rail keeps
//! its box section and a flange stays a flange while the element size grows to what the time
//! budget allows.

use crate::shape::Quick;
use bevy_math::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Sheets as triangles; every triangle belongs to a part.
#[derive(Clone, Debug, Default)]
pub struct Sheets {
    pub points: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub part: Vec<u32>,
}

/// Where a fine point sits on the coarse sheets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seat {
    pub tri: u32,
    pub bary: Vec3,
    /// Height above the triangle, along its normal.
    pub lift: f32,
}

/// Coarse sheets, and a seat for every fine point (`tri` is `u32::MAX` for points of no sheet).
#[derive(Clone, Debug, Default)]
pub struct Coarse {
    pub sheets: Sheets,
    pub seats: Vec<Seat>,
    /// Coarse point nearest to each fine one; `u32::MAX` for none.
    pub near: Vec<u32>,
}

/// Squared distance to a set of planes.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(n: Vec3, d: f32, w: f32) -> Self {
        let (a, b, c, d, w) = (f64::from(n.x), f64::from(n.y), f64::from(n.z), f64::from(d), f64::from(w));
        Self([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d].map(|x| x * w))
    }
    fn add(&mut self, o: &Self) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a += b;
        }
    }
    fn at(&self, p: Vec3) -> f64 {
        let q = &self.0;
        let (x, y, z) = (f64::from(p.x), f64::from(p.y), f64::from(p.z));
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
    }
}

#[derive(PartialEq)]
struct Cost(f64);
impl Eq for Cost {}
impl PartialOrd for Cost {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cost {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

#[inline]
fn pack_edge(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
fn tri_normal(p: &[Vec3], t: [u32; 3]) -> Vec3 {
    let p0 = p[t[0] as usize];
    (p[t[1] as usize] - p0).cross(p[t[2] as usize] - p0)
}

struct Patch {
    p: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    tri_n: Vec<Vec3>,
    alive: Vec<bool>,
    // Flat intrusive adjacency pool: 3 contiguous allocations instead of one Vec per vertex.
    head: Vec<u32>,
    link_tri: Vec<u32>,
    link_next: Vec<u32>,
    edge: Vec<bool>,
    q: Vec<Quadric>,
    into: Vec<u32>,
    stamp: Vec<u32>,
    init_edges: Vec<(u32, u32)>,
}

type Collapse = Reverse<(Cost, u32, u32, u32, u32, [u32; 3])>;

impl Patch {
    fn new(p: Vec<Vec3>, tris: Vec<[u32; 3]>) -> Self {
        let n = p.len();
        let nt = tris.len();
        let mut head = vec![u32::MAX; n];
        let mut tail = vec![u32::MAX; n];
        let mut link_tri = Vec::with_capacity(nt * 3);
        let mut link_next = Vec::with_capacity(nt * 3);
        let mut tri_n = Vec::with_capacity(nt);
        let mut edge = vec![false; n];
        let mut q = vec![Quadric::default(); n];
        let mut edges: Vec<(u64, u32)> = Vec::with_capacity(nt * 3);
        for (k, &t) in tris.iter().enumerate() {
            let ku = k as u32;
            let m = tri_normal(&p, t);
            tri_n.push(m);
            let u = m.normalize_or_zero();
            let qp = Quadric::plane(u, -u.dot(p[t[0] as usize]), m.length());
            for j in 0..3 {
                let vi = t[j] as usize;
                let node = link_tri.len() as u32;
                link_tri.push(ku);
                link_next.push(u32::MAX);
                if tail[vi] == u32::MAX {
                    head[vi] = node;
                } else {
                    link_next[tail[vi] as usize] = node;
                }
                tail[vi] = node;
                q[vi].add(&qp);
                edges.push((pack_edge(t[j], t[(j + 1) % 3]), ku));
            }
        }
        edges.sort_unstable();
        let mut init_edges = Vec::with_capacity(edges.len() / 2 + 1);
        let mut i = 0;
        while i < edges.len() {
            let key = edges[i].0;
            let k0 = edges[i].1;
            let mut j = i + 1;
            while j < edges.len() && edges[j].0 == key {
                j += 1;
            }
            let a = (key >> 32) as u32;
            let b = key as u32;
            init_edges.push((a, b));
            if j - i != 2 {
                // hold borders and seams in place with an upright plane
                let n_face = tri_n[k0 as usize].normalize_or_zero();
                let e = p[b as usize] - p[a as usize];
                let u = e.cross(n_face).normalize_or_zero();
                let qb = Quadric::plane(u, -u.dot(p[a as usize]), e.length_squared() * 2.0);
                edge[a as usize] = true;
                edge[b as usize] = true;
                q[a as usize].add(&qb);
                q[b as usize].add(&qb);
            }
            i = j;
        }
        Self {
            p,
            tris,
            tri_n,
            alive: vec![true; nt],
            head,
            link_tri,
            link_next,
            edge,
            q,
            into: (0..n as u32).collect(),
            stamp: vec![0; n],
            init_edges,
        }
    }

    fn offer(&self, a: u32, b: u32, size: f32, most: f64) -> Option<(f64, Vec3)> {
        let (pa, pb) = (self.p[a as usize], self.p[b as usize]);
        let l = pa.distance(pb);
        if l > size {
            return None;
        }
        let mut q = self.q[a as usize];
        q.add(&self.q[b as usize]);
        let best = match (self.edge[a as usize], self.edge[b as usize]) {
            (true, false) => (q.at(pa).max(0.0), pa),
            (false, true) => (q.at(pb).max(0.0), pb),
            _ => [pa, pb, (pa + pb) * 0.5]
                .into_iter()
                .map(|p| (q.at(p).max(0.0), p))
                .min_by(|x, y| x.0.total_cmp(&y.0))?,
        };
        if best.0 > most {
            return None;
        }
        // shape first, but always favour the shortest edges a little
        Some((best.0 + f64::from(l * l * l * l) * 0.02, best.1))
    }

    fn thin(&mut self, size: f32, most: f64) {
        let max_edge_sq = (2.0 * size).powi(2);
        let init_edges = std::mem::take(&mut self.init_edges);
        let mut heap: BinaryHeap<Collapse> = BinaryHeap::with_capacity(init_edges.len());
        for (a, b) in init_edges {
            if let Some((c, at)) = self.offer(a, b, size, most) {
                heap.push(Reverse((Cost(c), a, b, self.stamp[a as usize], self.stamp[b as usize], at.to_array().map(f32::to_bits))));
            }
        }
        let mut seen = vec![0u32; self.p.len()];
        let mut mark = 0u32;
        let mut ring_buf = Vec::with_capacity(32);
        while let Some(Reverse((_, a, b, sa, sb, at_bits))) = heap.pop() {
            if sa == u32::MAX || sb == u32::MAX || self.stamp[a as usize] != sa || self.stamp[b as usize] != sb {
                continue;
            }
            let at = Vec3::from_array(at_bits.map(f32::from_bits));
            // Count shared ring neighbors via stamp array (O(deg(a) + deg(b)), zero alloc/sort).
            if mark >= u32::MAX - 3 {
                seen.fill(0);
                mark = 0;
            }
            mark += 1;
            let seen_a = mark;
            let mut node = self.head[a as usize];
            while node != u32::MAX {
                let t = self.link_tri[node as usize] as usize;
                node = self.link_next[node as usize];
                if !self.alive[t] {
                    continue;
                }
                for &vi in &self.tris[t] {
                    if vi != a {
                        seen[vi as usize] = seen_a;
                    }
                }
            }
            mark += 1;
            let seen_b = mark;
            let mut shared = 0usize;
            let mut node = self.head[b as usize];
            while node != u32::MAX {
                let t = self.link_tri[node as usize] as usize;
                node = self.link_next[node as usize];
                if !self.alive[t] {
                    continue;
                }
                for &vi in &self.tris[t] {
                    if vi != b && seen[vi as usize] == seen_a {
                        seen[vi as usize] = seen_b;
                        shared += 1;
                    }
                }
            }
            let mut both = 0usize;
            let mut ok = true;
            for &v in &[a, b] {
                let mut node = self.head[v as usize];
                while node != u32::MAX {
                    let t = self.link_tri[node as usize] as usize;
                    node = self.link_next[node as usize];
                    if !self.alive[t] {
                        continue;
                    }
                    let c = self.tris[t];
                    if (c[0] == a || c[1] == a || c[2] == a) && (c[0] == b || c[1] == b || c[2] == b) {
                        both += usize::from(v == a);
                        continue;
                    }
                    let m = self.tri_n[t];
                    let p0 = if c[0] == v { at } else { self.p[c[0] as usize] };
                    let p1 = if c[1] == v { at } else { self.p[c[1] as usize] };
                    let p2 = if c[2] == v { at } else { self.p[c[2] as usize] };
                    let n = (p1 - p0).cross(p2 - p0);
                    let long = p0.distance_squared(p1).max(p1.distance_squared(p2)).max(p2.distance_squared(p0));
                    let m_len = m.length();
                    let n_len = n.length();
                    let dot = m.dot(n);
                    if dot < 0.3 * m_len * n_len || n_len < 0.12 * long || long > max_edge_sq {
                        // a sliver that was there before may stay one
                        if !(m_len < 0.12 * long && dot >= 0.0 && n_len >= m_len) {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok || shared != both || (self.edge[a as usize] && self.edge[b as usize] && both > 1) {
                continue;
            }
            self.p[a as usize] = at;
            let qb = self.q[b as usize];
            self.q[a as usize].add(&qb);
            self.edge[a as usize] |= self.edge[b as usize];
            self.into[b as usize] = a;
            // Pass 1: prune `a` (killing shared [a, b, c] triangles immediately) and refresh survivors
            // in original FIFO order; Pass 2: append `b`'s remaining live triangles (rewritten b -> a)
            // in original FIFO order so `new_head` holds only live triangles and dead vertex `b` can
            // never re-enter `ring_buf` / `heap`.
            let mut new_head = u32::MAX;
            let mut new_tail = u32::MAX;
            let mut node = self.head[a as usize];
            while node != u32::MAX {
                let nxt = self.link_next[node as usize];
                let t = self.link_tri[node as usize] as usize;
                if self.alive[t] {
                    let c = self.tris[t];
                    if c[0] == b || c[1] == b || c[2] == b {
                        self.alive[t] = false;
                    } else {
                        self.tri_n[t] = tri_normal(&self.p, c);
                        self.link_next[node as usize] = u32::MAX;
                        if new_tail == u32::MAX {
                            new_head = node;
                        } else {
                            self.link_next[new_tail as usize] = node;
                        }
                        new_tail = node;
                    }
                }
                node = nxt;
            }
            let mut node = self.head[b as usize];
            self.head[b as usize] = u32::MAX;
            while node != u32::MAX {
                let nxt = self.link_next[node as usize];
                let t = self.link_tri[node as usize] as usize;
                if self.alive[t] {
                    let c = &mut self.tris[t];
                    if c[0] == a || c[1] == a || c[2] == a {
                        self.alive[t] = false;
                    } else {
                        for i in c.iter_mut() {
                            if *i == b {
                                *i = a;
                            }
                        }
                        self.tri_n[t] = tri_normal(&self.p, *c);
                        self.link_next[node as usize] = u32::MAX;
                        if new_tail == u32::MAX {
                            new_head = node;
                        } else {
                            self.link_next[new_tail as usize] = node;
                        }
                        new_tail = node;
                    }
                }
                node = nxt;
            }
            self.head[a as usize] = new_head;
            self.stamp[a as usize] += 1;
            self.stamp[b as usize] = u32::MAX;
            mark = mark.wrapping_add(1);
            if mark == 0 {
                seen.fill(0);
                mark = 1;
            }
            seen[a as usize] = mark;
            ring_buf.clear();
            let mut node = new_head;
            while node != u32::MAX {
                let t = self.link_tri[node as usize] as usize;
                node = self.link_next[node as usize];
                if !self.alive[t] {
                    continue;
                }
                for &vi in &self.tris[t] {
                    if self.stamp[vi as usize] != u32::MAX && seen[vi as usize] != mark {
                        seen[vi as usize] = mark;
                        ring_buf.push(vi);
                    }
                }
            }
            ring_buf.sort_unstable();
            for &u in &ring_buf {
                if let Some((c, at_new)) = self.offer(a, u, size, most) {
                    heap.push(Reverse((Cost(c), a, u, self.stamp[a as usize], self.stamp[u as usize], at_new.to_array().map(f32::to_bits))));
                }
            }
        }
    }

    fn root(&self, mut v: u32) -> u32 {
        while self.into[v as usize] != v {
            v = self.into[v as usize];
        }
        v
    }
}

/// Barycentric place on a triangle nearest to `p`.
#[must_use]
pub fn nearest(p: Vec3, t: [Vec3; 3]) -> Vec3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return Vec3::X;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return Vec3::Y;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return Vec3::new(1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return Vec3::Z;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return Vec3::new(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return Vec3::new(0.0, 1.0 - w, w);
    }
    let s = va + vb + vc;
    if s <= 0.0 {
        return Vec3::X;
    }
    Vec3::new(va, vb, vc) / s
}

/// Draw `fine` with edges of about `size` metres.
#[must_use]
pub fn coarsen(fine: &Sheets, size: impl Fn(u32) -> f32 + Sync) -> Coarse {
    thinned(fine, size, f64::INFINITY)
}

/// The same for looking at: edges stay short where longer ones would show, that is where a
/// centimetre of surface would end up more than `off` metres from its place.
#[must_use]
pub fn coarsen_for_show(fine: &Sheets, size: f32, off: f32) -> Coarse {
    thinned(fine, |_| size, 1e-4 * f64::from(off).powi(2))
}

fn thinned(fine: &Sheets, size: impl Fn(u32) -> f32 + Sync, most: f64) -> Coarse {
    let parts = fine.part.iter().max().map_or(0, |m| *m as usize + 1);
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); parts];
    for (i, &p) in fine.part.iter().enumerate() {
        lists[p as usize].push(i as u32);
    }
    let done: Vec<_> = lists
        .par_iter()
        .enumerate()
        .with_max_len(1)
        .filter(|(_, l)| !l.is_empty())
        .map(|(part, l)| {
            let mut ids: Vec<u32> = Vec::with_capacity(l.len() * 3);
            for &t in l {
                ids.extend(fine.tris[t as usize]);
            }
            ids.sort_unstable();
            ids.dedup();
            let mut local_map: Quick<u32, u32> = Quick::with_capacity_and_hasher(ids.len(), Default::default());
            let mut local_pts: Vec<Vec3> = Vec::with_capacity(ids.len());
            for (idx, &gid) in ids.iter().enumerate() {
                local_map.insert(gid, idx as u32);
                local_pts.push(fine.points[gid as usize]);
            }
            let mut tris: Vec<[u32; 3]> = Vec::with_capacity(l.len());
            for &t in l {
                let mapped = fine.tris[t as usize].map(|gid| local_map[&gid]);
                if mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
                    tris.push(mapped);
                }
            }
            drop(local_map);
            let mut s = Patch::new(local_pts, tris);
            s.thin(size(part as u32), most);
            // number what is left
            let mut name = vec![u32::MAX; ids.len()];
            let mut points = Vec::new();
            let mut kept = Vec::new();
            let mut slot = vec![u32::MAX; s.tris.len()];
            for k in 0..s.tris.len() {
                if s.alive[k] {
                    slot[k] = kept.len() as u32;
                    kept.push(s.tris[k].map(|i| {
                        if name[i as usize] == u32::MAX {
                            name[i as usize] = points.len() as u32;
                            points.push(s.p[i as usize]);
                        }
                        name[i as usize]
                    }));
                }
            }
            let mut seen_tri = vec![0u32; s.tris.len()];
            let mut seen_v = vec![0u32; ids.len()];
            let mut stamp_t = 0u32;
            let mut stamp_v = 0u32;
            let mut ring_v = Vec::with_capacity(16);
            let mut seats = Vec::with_capacity(ids.len());
            for (i, &id) in ids.iter().enumerate() {
                let p = fine.points[id as usize];
                let r = s.root(i as u32);
                stamp_t = stamp_t.wrapping_add(1);
                if stamp_t == 0 {
                    seen_tri.fill(0);
                    stamp_t = 1;
                }
                stamp_v = stamp_v.wrapping_add(1);
                if stamp_v == 0 {
                    seen_v.fill(0);
                    stamp_v = 1;
                }
                ring_v.clear();
                seen_v[r as usize] = stamp_v;
                let mut best = (f32::INFINITY, Seat { tri: u32::MAX, ..Seat::default() });
                let mut best_t = usize::MAX;
                let mut eval_tri = |t: usize| {
                    if !s.alive[t] || seen_tri[t] == stamp_t {
                        return;
                    }
                    seen_tri[t] = stamp_t;
                    let c = s.tris[t].map(|vi| s.p[vi as usize]);
                    let b = nearest(p, c);
                    let q = c[0] * b.x + c[1] * b.y + c[2] * b.z;
                    let d = p.distance_squared(q);
                    if d < best.0 || (d == best.0 && t < best_t) {
                        let n = s.tri_n[t].normalize_or_zero();
                        best = (d, Seat { tri: slot[t], bary: b, lift: (p - q).dot(n) });
                        best_t = t;
                    }
                };
                let mut node = s.head[r as usize];
                while node != u32::MAX {
                    let t = s.link_tri[node as usize] as usize;
                    node = s.link_next[node as usize];
                    if s.alive[t] {
                        eval_tri(t);
                        for &vi in &s.tris[t] {
                            if seen_v[vi as usize] != stamp_v {
                                seen_v[vi as usize] = stamp_v;
                                ring_v.push(vi);
                            }
                        }
                    }
                }
                for &v in &ring_v {
                    let mut node = s.head[v as usize];
                    while node != u32::MAX {
                        let t = s.link_tri[node as usize] as usize;
                        node = s.link_next[node as usize];
                        eval_tri(t);
                    }
                }
                seats.push((id, best.1, name[r as usize]));
            }
            (part as u32, points, kept, seats)
        })
        .collect();
    let mut out = Coarse { seats: vec![Seat { tri: u32::MAX, ..Seat::default() }; fine.points.len()], near: vec![u32::MAX; fine.points.len()], ..Coarse::default() };
    for (part, points, tris, seats) in done {
        let (vb, tb) = (out.sheets.points.len() as u32, out.sheets.tris.len() as u32);
        out.sheets.points.extend(points);
        out.sheets.part.extend(std::iter::repeat_n(part, tris.len()));
        out.sheets.tris.extend(tris.into_iter().map(|t| t.map(|i| i + vb)));
        for (id, mut s, near) in seats {
            if s.tri != u32::MAX {
                s.tri += tb;
                out.seats[id as usize] = s;
            }
            if near != u32::MAX {
                out.near[id as usize] = near + vb;
            }
        }
    }
    out
}

impl Coarse {
    /// The fine points, moved with the coarse ones. Each coarse point carries the turn and
    /// stretch of the sheet round it, and a fine point blends its three, so a dent stays round
    /// where flat triangles would show facets, and small detail rides along undistorted.
    #[must_use]
    pub fn carry(&self, fine: &[Vec3], now: &[Vec3]) -> Vec<Vec3> {
        let rest = &self.sheets.points;
        let mut before = vec![Vec3::ZERO; rest.len()];
        let mut after = vec![Vec3::ZERO; rest.len()];
        let mut size = vec![(0.0f32, 0.0f32); rest.len()];
        for t in &self.sheets.tris {
            for (p, n) in [(rest.as_slice(), &mut before), (now, &mut after)] {
                let c = t.map(|i| p[i as usize]);
                let m = (c[1] - c[0]).cross(c[2] - c[0]);
                for &i in t {
                    n[i as usize] += m;
                }
            }
        }
        let mut a = vec![Mat3::ZERO; rest.len()];
        let mut b = vec![Mat3::ZERO; rest.len()];
        let outer = |p: Vec3, q: Vec3| Mat3::from_cols(p * q.x, p * q.y, p * q.z);
        for t in &self.sheets.tris {
            for k in 0..3 {
                let (i, j) = (t[k] as usize, t[(k + 1) % 3] as usize);
                let (d, e) = (rest[j] - rest[i], now[j] - now[i]);
                let w = 1.0 / d.length_squared().max(1e-12);
                for i in [i, j] {
                    a[i] += outer(e, d) * w;
                    b[i] += outer(d, d) * w;
                    size[i].0 += 1.0;
                    size[i].1 += e.length_squared() * w;
                }
            }
        }
        let turn: Vec<Mat3> = (0..rest.len())
            .into_par_iter()
            .map(|i| {
                let (n, m) = (before[i].normalize_or_zero(), after[i].normalize_or_zero());
                if n == Vec3::ZERO || m == Vec3::ZERO {
                    return Mat3::IDENTITY;
                }
                let w = size[i].0;
                let q = b[i] + outer(n, n) * w + Mat3::IDENTITY * (1e-4 * w);
                let f = (a[i] + outer(m, n) * w + Mat3::IDENTITY * (1e-4 * w)) * q.inverse();
                if f.is_finite() && f.col(0).length() < 3.0 && f.col(1).length() < 3.0 && f.col(2).length() < 3.0 { f } else { Mat3::from_quat(Quat::from_rotation_arc(n, m)) }
            })
            .collect();
        self.seats
            .par_iter()
            .zip(fine)
            .map(|(s, &p)| {
                if s.tri == u32::MAX {
                    return p;
                }
                let t = self.sheets.tris[s.tri as usize].map(|i| i as usize);
                (0..3).map(|k| (now[t[k]] + turn[t[k]] * (p - rest[t[k]])) * s.bary[k]).sum()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Mesh;

    #[test]
    fn a_coarse_dome_keeps_its_shape_and_carries_the_fine_one() {
        let f = |a: f32, b: f32| {
            let (x, z) = (a - 0.5, b - 0.5);
            Vec3::new(x, 0.3 * (1.0 - x * x - z * z), z)
        };
        let m = Mesh::grid(80, 80, f);
        let fine = Sheets { part: vec![0; m.tris.len()], points: m.points, tris: m.tris };
        let c = coarsen(&fine, |_| 0.08);
        assert!(c.sheets.tris.len() < 900 && c.sheets.tris.len() > 150, "{}", c.sheets.tris.len());
        assert!(c.seats.iter().all(|s| s.tri != u32::MAX && s.lift.abs() < 0.004));
        // turning and moving the coarse sheet turns and moves the fine one exactly
        let q = Quat::from_rotation_y(0.7) * Quat::from_rotation_x(1.1);
        let now: Vec<Vec3> = c.sheets.points.iter().map(|p| q * *p + Vec3::X).collect();
        for (p, r) in c.carry(&fine.points, &now).iter().zip(&fine.points) {
            assert!(p.distance(q * *r + Vec3::X) < 1e-3, "{p} {r}");
        }
    }

    #[test]
    fn dead_vertex_cannot_resurrect_during_tube_coarsen() {
        let line: Vec<Vec3> = (0..12)
            .map(|i| Vec3::new(i as f32 * 0.04, (i as f32 * 0.25).sin() * 0.02, 0.0))
            .collect();
        let tube = Mesh::tube(&line, 0.0055, 8);
        let fine = Sheets { part: vec![0; tube.tris.len()], points: tube.points.clone(), tris: tube.tris.clone() };
        let c = coarsen(&fine, |_| 0.08);
        assert!(c.sheets.tris.len() >= 4);
        assert!(c.sheets.points.iter().all(|p| p.is_finite()));
        for &end in &[line[0], *line.last().unwrap()] {
            let best = c.sheets.points.iter().map(|p| p.distance(end)).fold(f32::MAX, f32::min);
            assert!(best < 0.025, "tube endpoint shifted {best} m from {end}");
        }
    }
}
