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
    let mut id = vec![u32::MAX; g.v.len()];
    let mut m = Soup::default();
    let at = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let c: [f32; 8] =
                    std::array::from_fn(|k| g.at(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2 & 1)));
                let inside = c.iter().filter(|v| **v < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut s, mut n) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for b in [a | 1, a | 2, a | 4] {
                        if b != a && (c[a] < 0.0) != (c[b] < 0.0) {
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
                id[at(x, y, z)] = m.p.len() as u32;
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
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let v = g.at(x, y, z) < 0.0;
                if v != (g.at(x + 1, y, z) < 0.0) {
                    quad(
                        at(x, y - 1, z - 1),
                        at(x, y, z - 1),
                        at(x, y, z),
                        at(x, y - 1, z),
                        !v,
                        &pos,
                    );
                }
                if v != (g.at(x, y + 1, z) < 0.0) {
                    quad(
                        at(x - 1, y, z - 1),
                        at(x - 1, y, z),
                        at(x, y, z),
                        at(x, y, z - 1),
                        !v,
                        &pos,
                    );
                }
                if v != (g.at(x, y, z + 1) < 0.0) {
                    quad(
                        at(x - 1, y - 1, z),
                        at(x, y - 1, z),
                        at(x, y, z),
                        at(x - 1, y, z),
                        !v,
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
    p: DVec3,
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

/// The vertices joined to `v`, sorted.
fn ring(v: usize, near: &[Vec<u32>], tri: &[[u32; 3]], out: &mut Vec<u32>) {
    out.clear();
    for &t in &near[v] {
        out.extend(tri[t as usize].iter().filter(|i| **i != v as u32));
    }
    out.sort_unstable();
    out.dedup();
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
    let fixed = |v: u32| held.get(v as usize).copied().unwrap_or(false);
    let mut p: Vec<DVec3> = m.p.iter().map(|v| v.as_dvec3()).collect();
    let mut tri: Vec<[u32; 3]> = m.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let mut live = vec![true; tri.len()];
    let mut near: Vec<Vec<u32>> = vec![Vec::new(); p.len()];
    let mut q = vec![Quadric::default(); p.len()];
    for (k, t) in tri.iter().enumerate() {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let n = (b - a).cross(c - a);
        let area = n.length();
        let n = n.normalize_or_zero();
        let f = Quadric::plane(n, -n.dot(a), area);
        for &i in t {
            q[i as usize].add(&f);
            near[i as usize].push(k as u32);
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
            p: x,
        }
    };
    let mut heap = BinaryHeap::new();
    for t in &tri {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a < b {
                heap.push(edge(a, b, &p, &q, &age));
            }
        }
    }
    let mut count = tri.len();
    let mut out = Vec::new();
    let mut ring_a = Vec::new();
    let mut ring_b = Vec::new();
    for &target in targets {
        let mut last = count;
        while count > target {
            let Some(e) = heap.pop() else {
                // edges turned down once may fit now that their surroundings changed
                if last == count {
                    break;
                }
                last = count;
                for (t, _) in tri.iter().zip(&live).filter(|(_, l)| **l) {
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        if a < b {
                            heap.push(edge(a, b, &p, &q, &age));
                        }
                    }
                }
                continue;
            };
            let (a, b) = (e.a as usize, e.b as usize);
            if fixed(e.a) || fixed(e.b) {
                continue;
            }
            if near[a].is_empty() || near[b].is_empty() || e.age != age[a].wrapping_add(age[b]) {
                continue;
            }
            // squared distance, averaged over the skin the edge stands for
            let skin = q[a].0[0] + q[a].0[4] + q[a].0[7] + q[b].0[0] + q[b].0[4] + q[b].0[7];
            if e.cost > f64::from(far * far) * skin {
                continue;
            }
            // exactly two common neighbours, or the surface would pinch
            ring(a, &near, &tri, &mut ring_a);
            ring(b, &near, &tri, &mut ring_b);
            if ring_a
                .iter()
                .filter(|i| ring_b.binary_search(i).is_ok())
                .count()
                != 2
            {
                continue;
            }
            // no triangle may turn over
            let turns = |v: usize, o: usize, to: DVec3| {
                near[v].iter().any(|&t| {
                    let t = tri[t as usize];
                    if t.contains(&(o as u32)) {
                        return false;
                    }
                    let old = t.map(|i| p[i as usize]);
                    let new = t.map(|i| if i == v as u32 { to } else { p[i as usize] });
                    let f = |c: [DVec3; 3]| (c[1] - c[0]).cross(c[2] - c[0]);
                    let (x, y) = (f(old), f(new));
                    x.dot(y) <= 0.1 * x.length() * y.length()
                })
            };
            let places = [e.p, (p[a] + p[b]) * 0.5, p[a], p[b]];
            let Some(to) = places
                .into_iter()
                .find(|to| !turns(a, b, *to) && !turns(b, a, *to))
            else {
                continue;
            };
            let moved = std::mem::take(&mut near[b]);
            for t in moved {
                let c = &mut tri[t as usize];
                if c.contains(&(a as u32)) {
                    live[t as usize] = false;
                    count -= 1;
                    for i in *c {
                        near[i as usize].retain(|k| *k != t);
                    }
                } else {
                    for i in c.iter_mut() {
                        if *i == b as u32 {
                            *i = a as u32;
                        }
                    }
                    near[a].push(t);
                }
            }
            p[a] = to;
            let s = q[b];
            q[a].add(&s);
            age[a] = age[a].wrapping_add(1);
            age[b] = age[b].wrapping_add(1);
            ring(a, &near, &tri, &mut ring_a);
            for &n in &ring_a {
                heap.push(edge(a as u32, n, &p, &q, &age));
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
