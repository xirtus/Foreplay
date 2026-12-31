// SPDX-License-Identifier: MPL-2.0
//! From the volume to triangles: surface nets, then edge collapse for the coarser levels.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use bevy_math::{DVec3, Vec3};

use crate::grid::Grid;

/// Plain positions and triangles, counter-clockwise seen from outside.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Soup {
    pub p: Vec<Vec3>,
    pub i: Vec<u32>,
}

/// One vertex per cell the surface passes through, pulled onto the surface.
#[must_use]
pub fn nets(g: &Grid) -> Soup {
    let [nx, ny, nz] = g.n;
    let nxy = nx * ny;
    let v = &g.v;
    let mut id = vec![u32::MAX; v.len()];
    let mut m = Soup::default();
    let at = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let corner_offsets = [0, 1, nx, nx + 1, nxy, nxy + 1, nxy + nx, nxy + nx + 1];
    for z in 0..nz - 1 {
        let z_off = z * nxy;
        for y in 0..ny - 1 {
            let y_off = z_off + y * nx;
            for x in 0..nx - 1 {
                let k0 = y_off + x;
                let mut c = [0.0f32; 8];
                let mut mask = 0u8;
                for ci in 0..8 {
                    let val = v[k0 + corner_offsets[ci]];
                    c[ci] = val;
                    if val < 0.0 {
                        mask |= 1u8 << ci;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }
                let (mut s, mut n) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    let a_in = (mask & (1u8 << a)) != 0;
                    for b in [a | 1, a | 2, a | 4] {
                        if b != a && a_in != ((mask & (1u8 << b)) != 0) {
                            let t = c[a] / (c[a] - c[b]);
                            let q = |k: usize| {
                                Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2 & 1) as f32)
                            };
                            s += q(a).lerp(q(b), t);
                            n += 1.0;
                        }
                    }
                }
                let base = g.point(x, y, z);
                let mut p = base + s / n * g.h;
                for _ in 0..2 {
                    let e = g.gradient(p);
                    let step = e * (g.sample(p) / e.length_squared().max(0.05));
                    p -= step.clamp_length_max(0.4 * g.h);
                }
                // stay in the cell, so neighbours cannot cross
                p = p.clamp(
                    base + Vec3::splat(0.02 * g.h),
                    base + Vec3::splat(0.98 * g.h),
                );
                id[k0] = m.p.len() as u32;
                m.p.push(p);
            }
        }
    }
    let mut quad = |a: usize, b: usize, c: usize, d: usize, flip: bool, p: &[Vec3]| {
        let q = [id[a], id[b], id[c], id[d]];
        if q.contains(&u32::MAX) {
            return;
        }
        let q = if flip { [q[0], q[3], q[2], q[1]] } else { q };
        // split along the shorter diagonal
        let e = |i: usize, j: usize| p[q[i] as usize].distance_squared(p[q[j] as usize]);
        if e(0, 2) <= e(1, 3) {
            m.i.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        } else {
            m.i.extend_from_slice(&[q[0], q[1], q[3], q[1], q[2], q[3]]);
        }
    };
    let pos = std::mem::take(&mut m.p);
    for z in 1..nz - 1 {
        let z_off = z * nxy;
        for y in 1..ny - 1 {
            let y_off = z_off + y * nx;
            for x in 1..nx - 1 {
                let k0 = y_off + x;
                let s0 = v[k0] < 0.0;
                if s0 != (v[k0 + 1] < 0.0) {
                    quad(
                        at(x, y - 1, z - 1),
                        at(x, y, z - 1),
                        k0,
                        at(x, y - 1, z),
                        !s0,
                        &pos,
                    );
                }
                if s0 != (v[k0 + nx] < 0.0) {
                    quad(
                        at(x - 1, y, z - 1),
                        at(x - 1, y, z),
                        k0,
                        at(x, y, z - 1),
                        !s0,
                        &pos,
                    );
                }
                if s0 != (v[k0 + nxy] < 0.0) {
                    quad(
                        at(x - 1, y - 1, z),
                        at(x, y - 1, z),
                        k0,
                        at(x - 1, y, z),
                        !s0,
                        &pos,
                    );
                }
            }
        }
    }
    m.p = pos;
    m
}

impl Soup {
    #[must_use]
    pub fn normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; self.p.len()];
        for t in self.i.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|k| self.p[k as usize]);
            let f = (b - a).cross(c - a);
            for &k in t {
                n[k as usize] += f;
            }
        }
        n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
    }
    #[must_use]
    pub fn area(&self) -> f32 {
        self.i
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|k| self.p[k as usize]);
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }
    /// Volume enclosed, cubic metres.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.i
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|k| self.p[k as usize]);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }
}

/// Symmetric 4x4 of squared plane distances.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(n: DVec3, d: f64, w: f64) -> Self {
        Self(
            [
                n.x * n.x,
                n.x * n.y,
                n.x * n.z,
                n.x * d,
                n.y * n.y,
                n.y * n.z,
                n.y * d,
                n.z * n.z,
                n.z * d,
                d * d,
            ]
            .map(|v| v * w),
        )
    }
    fn add(&mut self, o: &Self) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a += b;
        }
    }
    fn cost(&self, p: DVec3) -> f64 {
        let q = &self.0;
        q[0] * p.x * p.x
            + 2.0 * (q[1] * p.x * p.y + q[2] * p.x * p.z + q[3] * p.x)
            + q[4] * p.y * p.y
            + 2.0 * (q[5] * p.y * p.z + q[6] * p.y)
            + q[7] * p.z * p.z
            + 2.0 * q[8] * p.z
            + q[9]
    }
    fn best(&self, a: DVec3, b: DVec3) -> DVec3 {
        let q = &self.0;
        let c0 = DVec3::new(q[0], q[1], q[2]);
        let c1 = DVec3::new(q[1], q[4], q[5]);
        let c2 = DVec3::new(q[2], q[5], q[7]);
        let r = -DVec3::new(q[3], q[6], q[8]);
        let det = c0.dot(c1.cross(c2));
        let mid = (a + b) * 0.5;
        let size = (q[0] + q[4] + q[7]).max(1e-300);
        let p = if det.abs() > 1e-4 * size * size * size {
            DVec3::new(
                r.dot(c1.cross(c2)),
                c0.dot(r.cross(c2)),
                c0.dot(c1.cross(r)),
            ) / det
        } else {
            mid
        };
        // never far from the edge it replaces
        if p.distance(mid) <= a.distance(b) {
            p
        } else {
            mid
        }
    }
}

struct Edge {
    cost: f64,
    a: u32,
    b: u32,
    age: u32,
}
impl PartialEq for Edge {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Edge {}
impl PartialOrd for Edge {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Edge {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost
            .total_cmp(&self.cost)
            .then(o.a.cmp(&self.a))
            .then(o.b.cmp(&self.b))
    }
}

/// Collapse edges, least change first, down to each number of triangles in `targets` (falling).
/// Closed in, closed out. Stops early rather than move the skin by more than `far` metres.
#[must_use]
pub fn coarser(m: &Soup, targets: &[usize], far: f32) -> Vec<Soup> {
    coarser_held(m, targets, far, &[])
}

/// [`coarser`] for one piece of a larger skin: vertices marked in `held` stay where they are at
/// every level, so pieces at different levels still meet without a crack. Empty holds none.
#[must_use]
pub fn coarser_held(m: &Soup, targets: &[usize], far: f32, held: &[bool]) -> Vec<Soup> {
    const NONE: u32 = u32::MAX;
    let fixed = |v: u32| held.get(v as usize).copied().unwrap_or(false);
    let mut p: Vec<DVec3> = m.p.iter().map(|v| v.as_dvec3()).collect();
    let mut tri: Vec<[u32; 3]> = m.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let mut live = vec![true; tri.len()];
    // Flat doubly-linked incidence lists over the 3 * tri.len() corner slots: zero per-vertex
    // heap allocations and O(1) unlink/relink on collapse.
    let mut head = vec![NONE; p.len()];
    let mut next = vec![NONE; tri.len() * 3];
    let mut prev = vec![NONE; tri.len() * 3];
    let link = |slot: u32, v: usize, head: &mut [u32], next: &mut [u32], prev: &mut [u32]| {
        let s = slot as usize;
        let h = head[v];
        next[s] = h;
        prev[s] = NONE;
        if h != NONE {
            prev[h as usize] = slot;
        }
        head[v] = slot;
    };
    let unlink = |slot: u32, v: usize, head: &mut [u32], next: &mut [u32], prev: &mut [u32]| {
        let s = slot as usize;
        let pr = prev[s];
        let nx = next[s];
        if pr != NONE {
            next[pr as usize] = nx;
        } else {
            head[v] = nx;
        }
        if nx != NONE {
            prev[nx as usize] = pr;
        }
        next[s] = NONE;
        prev[s] = NONE;
    };
    let mut q = vec![Quadric::default(); p.len()];
    for (k, t) in tri.iter().enumerate() {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let n = (b - a).cross(c - a);
        let area = n.length();
        let n = n.normalize_or_zero();
        let f = Quadric::plane(n, -n.dot(a), area);
        for (corner, &i) in t.iter().enumerate() {
            q[i as usize].add(&f);
            link(
                (k * 3 + corner) as u32,
                i as usize,
                &mut head,
                &mut next,
                &mut prev,
            );
        }
    }
    let mut age = vec![0u32; p.len()];
    let edge = |a: u32, b: u32, p: &[DVec3], q: &[Quadric], age: &[u32]| {
        let (a, b) = (a.min(b), a.max(b));
        let mut s = q[a as usize];
        s.add(&q[b as usize]);
        let x = s.best(p[a as usize], p[b as usize]);
        let l = p[a as usize].distance_squared(p[b as usize]);
        Edge {
            // a trace of length keeps flat faces evenly divided
            cost: s.cost(x).max(0.0) + 1e-9 * l * l,
            a,
            b,
            age: age[a as usize].wrapping_add(age[b as usize]),
        }
    };
    let mut init_edges = Vec::with_capacity(tri.len() * 3 / 2 + 16);
    for t in &tri {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a < b {
                init_edges.push(edge(a, b, &p, &q, &age));
            }
        }
    }
    let mut heap = BinaryHeap::from(init_edges);
    let mut count = tri.len();
    let mut out = Vec::new();
    let mut seen = vec![0u32; p.len()];
    let mut stamp = 0u32;
    let far_sq = f64::from(far * far);
    for &target in targets {
        let mut last = count;
        while count > target {
            let Some(e) = heap.pop() else {
                // edges turned down once may fit now that their surroundings changed
                if last == count {
                    break;
                }
                last = count;
                let mut rebuilt = Vec::with_capacity(count * 3 / 2 + 16);
                for (t, _) in tri.iter().zip(&live).filter(|(_, l)| **l) {
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        if a < b {
                            rebuilt.push(edge(a, b, &p, &q, &age));
                        }
                    }
                }
                heap = BinaryHeap::from(rebuilt);
                continue;
            };
            let (a, b) = (e.a as usize, e.b as usize);
            if fixed(e.a) || fixed(e.b) {
                continue;
            }
            if head[a] == NONE || head[b] == NONE || e.age != age[a].wrapping_add(age[b]) {
                continue;
            }
            // squared distance, averaged over the skin the edge stands for
            let skin = q[a].0[0] + q[a].0[4] + q[a].0[7] + q[b].0[0] + q[b].0[4] + q[b].0[7];
            if e.cost > far_sq * skin {
                continue;
            }
            // exactly two common neighbours, or the surface would pinch
            if stamp >= u32::MAX - 8 {
                seen.fill(0);
                stamp = 0;
            }
            stamp += 2;
            let mut slot = head[a];
            while slot != NONE {
                for &u in &tri[(slot / 3) as usize] {
                    if u != e.a && u != e.b {
                        seen[u as usize] = stamp;
                    }
                }
                slot = next[slot as usize];
            }
            let mut common = 0usize;
            slot = head[b];
            while slot != NONE {
                for &u in &tri[(slot / 3) as usize] {
                    if u != e.a && u != e.b && seen[u as usize] == stamp {
                        seen[u as usize] = stamp + 1;
                        common += 1;
                    }
                }
                slot = next[slot as usize];
            }
            if common != 2 {
                continue;
            }
            // no triangle may turn over
            let turns = |v: usize, o: u32, to: DVec3| {
                let mut s = head[v];
                while s != NONE {
                    let t = tri[(s / 3) as usize];
                    if !t.contains(&o) {
                        let old = t.map(|i| p[i as usize]);
                        let new = t.map(|i| if i == v as u32 { to } else { p[i as usize] });
                        let f = |c: [DVec3; 3]| (c[1] - c[0]).cross(c[2] - c[0]);
                        let (x, y) = (f(old), f(new));
                        let d = x.dot(y);
                        if d <= 0.0 || d * d <= 0.01 * x.length_squared() * y.length_squared() {
                            return true;
                        }
                    }
                    s = next[s as usize];
                }
                false
            };
            let mut qs = q[a];
            qs.add(&q[b]);
            let best_p = qs.best(p[a], p[b]);
            let places = [best_p, (p[a] + p[b]) * 0.5, p[a], p[b]];
            let Some(to) = places
                .into_iter()
                .find(|to| !turns(a, e.b, *to) && !turns(b, e.a, *to))
            else {
                continue;
            };
            while head[b] != NONE {
                let slot = head[b];
                let t = (slot / 3) as usize;
                let c = tri[t];
                if c.contains(&e.a) {
                    live[t] = false;
                    count -= 1;
                    for (corner, &v) in c.iter().enumerate() {
                        unlink(
                            (t * 3 + corner) as u32,
                            v as usize,
                            &mut head,
                            &mut next,
                            &mut prev,
                        );
                    }
                } else {
                    let corner = (slot % 3) as usize;
                    unlink(slot, b, &mut head, &mut next, &mut prev);
                    tri[t][corner] = e.a;
                    link(slot, a, &mut head, &mut next, &mut prev);
                }
            }
            p[a] = to;
            let s = q[b];
            q[a].add(&s);
            age[a] = age[a].wrapping_add(1);
            age[b] = age[b].wrapping_add(1);
            stamp += 2;
            let mut emit = head[a];
            while emit != NONE {
                for &u in &tri[(emit / 3) as usize] {
                    if u != e.a && seen[u as usize] != stamp {
                        seen[u as usize] = stamp;
                        heap.push(edge(e.a, u, &p, &q, &age));
                    }
                }
                emit = next[emit as usize];
            }
        }
        if count > target + target / 4 {
            break;
        }
        let mut map = vec![u32::MAX; p.len()];
        let mut s = Soup::default();
        for (t, _) in tri.iter().zip(&live).filter(|(_, l)| **l) {
            for &i in t {
                let k = &mut map[i as usize];
                if *k == u32::MAX {
                    *k = s.p.len() as u32;
                    s.p.push(p[i as usize].as_vec3());
                }
                s.i.push(*k);
            }
        }
        out.push(s);
    }
    out
}
