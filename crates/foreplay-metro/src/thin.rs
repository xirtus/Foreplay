// SPDX-License-Identifier: MPL-2.0
//! The same piece with fewer triangles, for shelves and for far away: edges are drawn together
//! where the surface stays within a given distance of where it was.
//!
//! Own implementation of the error measure in M. Garland and P. Heckbert, "Surface Simplification
//! Using Quadric Error Metrics" (1997).

use bevy_math::{DVec3, Vec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// Mixes keys quickly; they are our own numbers, so nobody can make them clash.
#[derive(Default)]
struct Mix(u64);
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
    fn write_i64(&mut self, x: i64) {
        self.write_u64(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
type Quick<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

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
    fn at(&self, p: DVec3) -> f64 {
        let a = &self.a;
        let m = DVec3::new(a[0] * p.x + a[1] * p.y + a[2] * p.z, a[1] * p.x + a[3] * p.y + a[4] * p.z, a[2] * p.x + a[4] * p.y + a[5] * p.z);
        ((p.dot(m) + 2.0 * self.b.dot(p) + self.c) / self.area.max(1e-18)).max(0.0)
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
/// disappear. Edges sharper than 40 degrees stay sharp.
#[must_use]
pub fn thinned(m: &PieceMesh, far: f64) -> PieceMesh {
    let mut place: Quick<[i64; 3], u32> = Quick::default();
    let mut pts: Vec<DVec3> = Vec::new();
    let id: Vec<u32> = m.vertices.iter().map(|v| {
        let p = Vec3::from(v.pos).as_dvec3();
        *place.entry((p * 1e5).round().as_i64vec3().to_array()).or_insert_with(|| {
            pts.push(p);
            pts.len() as u32 - 1
        })
    }).collect();
    let mut tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]].map(|i| id[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
    let mut q = vec![Planes::default(); pts.len()];
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); pts.len()];
    let mut sides: Quick<(u32, u32), (u32, u32)> = Quick::default();
    let normal = |pts: &[DVec3], t: [u32; 3]| {
        let p = t.map(|i| pts[i as usize]);
        (p[1] - p[0]).cross(p[2] - p[0])
    };
    for (k, t) in tris.iter().enumerate() {
        let c = normal(&pts, *t);
        let area = c.length() * 0.5;
        let n = c.normalize_or_zero();
        for i in 0..3 {
            q[t[i] as usize].add(&Planes::plane(n, pts[t[i] as usize], area + 1e-12));
            around[t[i] as usize].push(k as u32);
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let e = sides.entry((a.min(b), a.max(b))).or_insert((0, k as u32));
            e.0 += 1;
        }
    }
    // an open rim holds its line: a wall standing on it
    for (&(a, b), &(n, k)) in &sides {
        if n == 1 {
            let (p, r) = (pts[a as usize], pts[b as usize]);
            let wall = normal(&pts, tris[k as usize]).normalize_or_zero().cross(r - p).normalize_or_zero();
            let s = Planes::plane(wall, p, p.distance_squared(r));
            q[a as usize].add(&s);
            q[b as usize].add(&s);
        }
    }
    let limit = far * far;
    let mut age = vec![0u32; pts.len()];
    let pull = |a: u32, b: u32, pts: &[DVec3], q: &[Planes], age: &[u32]| {
        let mut s = q[a as usize];
        s.add(&q[b as usize]);
        let (p, r) = (pts[a as usize], pts[b as usize]);
        let (to, cost) = [p, r, (p + r) * 0.5].map(|x| (x, s.at(x))).into_iter().min_by(|x, y| x.1.total_cmp(&y.1)).unwrap_or((p, f64::MAX));
        // among equals, short edges first
        Pull { cost: cost + p.distance_squared(r) * 1e-6, a, b, age: (age[a as usize], age[b as usize]), to }
    };
    let mut order: Vec<_> = sides.keys().copied().collect();
    order.sort_unstable();
    let mut heap: BinaryHeap<Pull> = order.into_iter().map(|(a, b)| pull(a, b, &pts, &q, &age)).filter(|p| p.cost < limit).collect();
    let mut dead = vec![false; tris.len()];
    while let Some(Pull { a, b, age: old, to, .. }) = heap.pop() {
        if (age[a as usize], age[b as usize]) != old {
            continue;
        }
        // no triangle may turn over
        let turns = |x: u32, other: u32| around[x as usize].iter().any(|&k| {
            let t = tris[k as usize];
            if dead[k as usize] || t.contains(&other) {
                return false;
            }
            let was = normal(&pts, t);
            let p = t.map(|i| if i == x { to } else { pts[i as usize] });
            let now = (p[1] - p[0]).cross(p[2] - p[0]);
            now.dot(was) <= 0.2 * now.length() * was.length()
        });
        if turns(a, b) || turns(b, a) {
            continue;
        }
        pts[a as usize] = to;
        let qb = q[b as usize];
        q[a as usize].add(&qb);
        let moved = std::mem::take(&mut around[b as usize]);
        for k in moved {
            if dead[k as usize] {
                continue;
            }
            let t = &mut tris[k as usize];
            if t.contains(&a) {
                dead[k as usize] = true;
            } else {
                t.iter_mut().filter(|i| **i == b).for_each(|i| *i = a);
                around[a as usize].push(k);
            }
        }
        around[a as usize].retain(|k| !dead[*k as usize]);
        age[a as usize] += 1;
        age[b as usize] = u32::MAX;
        let mut next: Vec<u32> = around[a as usize].iter().flat_map(|k| tris[*k as usize]).filter(|i| *i != a).collect();
        next.sort_unstable();
        next.dedup();
        heap.extend(next.into_iter().map(|n| pull(a.min(n), a.max(n), &pts, &q, &age)).filter(|p| p.cost < limit));
    }
    // corners take the mean of the faces that meet there within 40 degrees
    let flat: Vec<DVec3> = tris.iter().map(|t| normal(&pts, *t)).collect();
    let mut out = PieceMesh::default();
    let mut seen: Quick<(u32, [i32; 3]), u32> = Quick::default();
    for (k, t) in tris.iter().enumerate() {
        if dead[k] || flat[k].length_squared() < 1e-22 {
            continue;
        }
        let own = flat[k].normalize();
        for i in t {
            let n = around[*i as usize].iter().filter(|j| !dead[**j as usize]).map(|j| flat[*j as usize]).filter(|f| f.dot(own) > 0.766 * f.length()).sum::<DVec3>().normalize_or(own);
            let v = *seen.entry((*i, (n * 500.0).round().as_ivec3().to_array())).or_insert_with(|| {
                out.vertices.push(PieceVertex { pos: pts[*i as usize].as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: [0.0; 2], edge: 0.3 });
                out.vertices.len() as u32 - 1
            });
            out.indices.push(v);
        }
    }
    out
}
