// SPDX-License-Identifier: MPL-2.0
//! Turns a finely drawn vehicle into sheets coarse enough to solve, and carries the fine
//! drawing along on them.
//!
//! Short edges are drawn together one by one, cheapest change of shape first, so a rail keeps
//! its box section and a flange stays a flange while the element size grows to what the time
//! budget allows.

use bevy_math::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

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

struct Patch {
    p: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    alive: Vec<bool>,
    around: Vec<Vec<u32>>,
    edge: Vec<bool>,
    q: Vec<Quadric>,
    into: Vec<u32>,
    stamp: Vec<u32>,
}

impl Patch {
    fn new(p: Vec<Vec3>, tris: Vec<[u32; 3]>) -> Self {
        let n = p.len();
        let mut s = Self { p, alive: vec![true; tris.len()], around: vec![Vec::new(); n], edge: vec![false; n], q: vec![Quadric::default(); n], into: (0..n as u32).collect(), stamp: vec![0; n], tris };
        let mut seen: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        for (k, t) in s.tris.iter().enumerate() {
            let c = t.map(|i| s.p[i as usize]);
            let m = (c[1] - c[0]).cross(c[2] - c[0]);
            let u = m.normalize_or_zero();
            let q = Quadric::plane(u, -u.dot(c[0]), m.length());
            for j in 0..3 {
                s.around[t[j] as usize].push(k as u32);
                s.q[t[j] as usize].add(&q);
                let (a, b) = (t[j], t[(j + 1) % 3]);
                seen.entry((a.min(b), a.max(b))).or_insert((0, k as u32)).0 += 1;
            }
        }
        let mut seen: Vec<_> = seen.into_iter().collect();
        seen.sort_unstable();
        for ((a, b), (c, k)) in seen {
            if c != 2 {
                // hold borders and seams in place with an upright plane
                let t = s.tris[k as usize].map(|i| s.p[i as usize]);
                let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
                let e = s.p[b as usize] - s.p[a as usize];
                let u = e.cross(n).normalize_or_zero();
                let q = Quadric::plane(u, -u.dot(s.p[a as usize]), e.length_squared() * 2.0);
                for i in [a, b] {
                    s.edge[i as usize] = true;
                    s.q[i as usize].add(&q);
                }
            }
        }
        s
    }

    fn ring(&self, v: u32) -> Vec<u32> {
        let mut r: Vec<u32> = self.around[v as usize].iter().filter(|&&t| self.alive[t as usize]).flat_map(|&t| self.tris[t as usize]).filter(|&i| i != v).collect();
        r.sort_unstable();
        r.dedup();
        r
    }

    fn offer(&self, a: u32, b: u32, size: f32, most: f64) -> Option<(f64, Vec3)> {
        let (pa, pb) = (self.p[a as usize], self.p[b as usize]);
        let l = pa.distance(pb);
        if l > size {
            return None;
        }
        let mut q = self.q[a as usize];
        q.add(&self.q[b as usize]);
        let spots = match (self.edge[a as usize], self.edge[b as usize]) {
            (true, false) => [pa; 3],
            (false, true) => [pb; 3],
            _ => [pa, pb, (pa + pb) * 0.5],
        };
        let best = spots.into_iter().map(|p| (q.at(p).max(0.0), p)).min_by(|x, y| x.0.total_cmp(&y.0))?;
        if best.0 > most {
            return None;
        }
        // shape first, but always favour the shortest edges a little
        Some((best.0 + f64::from(l * l * l * l) * 0.02, best.1))
    }

    fn thin(&mut self, size: f32, most: f64) {
        let mut heap = BinaryHeap::new();
        let push = |s: &Self, heap: &mut BinaryHeap<_>, a: u32, b: u32| {
            if let Some((c, _)) = s.offer(a, b, size, most) {
                heap.push(Reverse((Cost(c), a, b, s.stamp[a as usize], s.stamp[b as usize])));
            }
        };
        for v in 0..self.p.len() as u32 {
            for u in self.ring(v) {
                if u > v {
                    push(self, &mut heap, v, u);
                }
            }
        }
        while let Some(Reverse((_, a, b, sa, sb))) = heap.pop() {
            if self.stamp[a as usize] != sa || self.stamp[b as usize] != sb {
                continue;
            }
            let Some((_, at)) = self.offer(a, b, size, most) else { continue };
            let (ra, rb) = (self.ring(a), self.ring(b));
            let shared = ra.iter().filter(|x| rb.binary_search(x).is_ok()).count();
            let mut both = 0;
            let mut ok = true;
            for &v in &[a, b] {
                for &t in &self.around[v as usize] {
                    if !self.alive[t as usize] {
                        continue;
                    }
                    let c = self.tris[t as usize];
                    if c.contains(&a) && c.contains(&b) {
                        both += usize::from(v == a);
                        continue;
                    }
                    let old = c.map(|i| self.p[i as usize]);
                    let new = c.map(|i| if i == v { at } else { self.p[i as usize] });
                    let (m, n) = ((old[1] - old[0]).cross(old[2] - old[0]), (new[1] - new[0]).cross(new[2] - new[0]));
                    let long = (0..3).map(|j| new[j].distance_squared(new[(j + 1) % 3])).fold(0.0, f32::max);
                    if m.dot(n) < 0.3 * m.length() * n.length() || n.length() < 0.12 * long || long > (2.0 * size).powi(2) {
                        // a sliver that was there before may stay one
                        if !(m.length() < 0.12 * long && m.dot(n) >= 0.0 && n.length() >= m.length()) {
                            ok = false;
                        }
                    }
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
            let moved = std::mem::take(&mut self.around[b as usize]);
            for t in moved {
                if !self.alive[t as usize] {
                    continue;
                }
                let c = &mut self.tris[t as usize];
                if c.contains(&a) {
                    self.alive[t as usize] = false;
                } else {
                    for i in c.iter_mut() {
                        if *i == b {
                            *i = a;
                        }
                    }
                    self.around[a as usize].push(t);
                }
            }
            let alive = &self.alive;
            self.around[a as usize].retain(|&t| alive[t as usize]);
            self.stamp[a as usize] += 1;
            self.stamp[b as usize] = u32::MAX;
            for u in self.ring(a) {
                push(self, &mut heap, a, u);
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
            let mut ids: Vec<u32> = l.iter().flat_map(|&t| fine.tris[t as usize]).collect();
            ids.sort_unstable();
            ids.dedup();
            let local = |i: u32| ids.binary_search(&i).unwrap_or(0) as u32;
            let tris: Vec<[u32; 3]> = l.iter().map(|&t| fine.tris[t as usize].map(local)).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
            let mut s = Patch::new(ids.iter().map(|&i| fine.points[i as usize]).collect(), tris);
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
            let seats: Vec<(u32, Seat, u32)> = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    let p = fine.points[id as usize];
                    let r = s.root(i as u32);
                    let mut near: Vec<u32> = s.around[r as usize].clone();
                    for v in s.ring(r) {
                        near.extend(&s.around[v as usize]);
                    }
                    near.sort_unstable();
                    near.dedup();
                    let mut best = (f32::INFINITY, Seat { tri: u32::MAX, ..Seat::default() });
                    for t in near.into_iter().filter(|&t| s.alive[t as usize]) {
                        let c = s.tris[t as usize].map(|i| s.p[i as usize]);
                        let b = nearest(p, c);
                        let q = c[0] * b.x + c[1] * b.y + c[2] * b.z;
                        let d = p.distance_squared(q);
                        if d < best.0 {
                            let n = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero();
                            best = (d, Seat { tri: slot[t as usize], bary: b, lift: (p - q).dot(n) });
                        }
                    }
                    (id, best.1, name[r as usize])
                })
                .collect();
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
}
