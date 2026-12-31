// SPDX-License-Identifier: MPL-2.0
//! Sheet-metal tools: draw curves, loft skins through them, cut panels out, fold their edges,
//! and turn, sweep and press the small parts.
//!
//! Axes: `x` left, `y` up, `z` forward, metres.

use bevy_math::{Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic hasher for internal vertex/edge tables.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mix(u64);

impl Hasher for Mix {
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    #[inline]
    fn write_i32(&mut self, x: i32) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub(crate) type Quick<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

#[inline]
fn pack_edge(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
fn cell_hash(x: i32, y: i32, z: i32) -> usize {
    let h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 30)) as usize
}

/// A sheet or a closed skin.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub points: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// Smooth curve through points (natural cubic over chord length).
#[derive(Clone, Debug)]
pub struct Curve<const N: usize> {
    knots: Vec<f32>,
    keys: Vec<[f32; N]>,
    bend: Vec<[f32; N]>,
}

impl<const N: usize> Curve<N> {
    /// Through `keys`, at the given knots.
    ///
    /// # Panics
    /// With fewer than two keys, or knots that do not rise.
    #[must_use]
    pub fn at_knots(knots: Vec<f32>, keys: Vec<[f32; N]>) -> Self {
        let n = keys.len();
        assert!(n >= 2 && knots.len() == n && knots.windows(2).all(|w| w[1] > w[0]), "a curve needs rising knots");
        let mut bend = vec![[0.0; N]; n];
        let mut c = vec![0.0f32; n];
        for i in 1..n - 1 {
            let (h0, h1) = (knots[i] - knots[i - 1], knots[i + 1] - knots[i]);
            let m = 2.0 * (h0 + h1) - h0 * c[i - 1];
            c[i] = h1 / m;
            for k in 0..N {
                let r = 6.0 * ((keys[i + 1][k] - keys[i][k]) / h1 - (keys[i][k] - keys[i - 1][k]) / h0);
                bend[i][k] = (r - h0 * bend[i - 1][k]) / m;
            }
        }
        for i in (1..n - 1).rev() {
            for k in 0..N {
                bend[i][k] -= c[i] * bend[i + 1][k];
            }
        }
        Self { knots, keys, bend }
    }

    /// Through `keys`, spaced by the distance between them.
    #[must_use]
    pub fn new(keys: &[[f32; N]]) -> Self {
        let mut knots = vec![0.0f32];
        for w in keys.windows(2) {
            let d = (0..N).map(|k| (w[1][k] - w[0][k]).powi(2)).sum::<f32>().sqrt();
            knots.push(knots[knots.len() - 1] + d.max(1e-5));
        }
        Self::at_knots(knots, keys.to_vec())
    }

    #[must_use]
    pub fn len(&self) -> f32 {
        self.knots[self.knots.len() - 1]
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[must_use]
    pub fn at(&self, t: f32) -> [f32; N] {
        let n = self.knots.len();
        let t = t.clamp(self.knots[0], self.knots[n - 1]);
        let i = self.knots.partition_point(|k| *k <= t).clamp(1, n - 1);
        let h = self.knots[i] - self.knots[i - 1];
        let (a, b) = ((self.knots[i] - t) / h, (t - self.knots[i - 1]) / h);
        std::array::from_fn(|k| {
            a * self.keys[i - 1][k] + b * self.keys[i][k] + ((a * a * a - a) * self.bend[i - 1][k] + (b * b * b - b) * self.bend[i][k]) * h * h / 6.0
        })
    }
}

/// A smooth path through points, cut into even steps.
#[must_use]
pub fn path(keys: &[Vec3], step: f32) -> Vec<Vec3> {
    let c = Curve::new(&keys.iter().map(|k| k.to_array()).collect::<Vec<_>>());
    let n = (c.len() / step).ceil().max(1.0) as usize;
    (0..=n).map(|i| Vec3::from(c.at(c.len() * i as f32 / n as f32))).collect()
}

/// Rises from 0 to 1 between `a` and `b`, level at both ends.
#[must_use]
pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance to a rounded box centred on zero; negative inside.
#[must_use]
pub fn rounded(p: Vec2, half: Vec2, r: f32) -> f32 {
    let q = p.abs() - half + Vec2::splat(r);
    q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - r
}

/// Distance to a polygon with corners rounded by `r`; negative inside.
#[must_use]
pub fn polygon(p: Vec2, v: &[Vec2], r: f32) -> f32 {
    let mut d = f32::MAX;
    let mut s = 1.0;
    let mut j = v.len() - 1;
    // shrink by r about each edge is close enough for gentle corners: round outward instead
    for i in 0..v.len() {
        let (e, w) = (v[j] - v[i], p - v[i]);
        let b = w - e * (w.dot(e) / e.length_squared()).clamp(0.0, 1.0);
        d = d.min(b.length_squared());
        let c = [p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x];
        if c.iter().all(|x| *x) || c.iter().all(|x| !*x) {
            s = -s;
        }
        j = i;
    }
    s * d.sqrt() - r
}

impl Mesh {
    fn raw_grid(nu: usize, nv: usize, f: impl Fn(f32, f32) -> Vec3) -> Self {
        let mut points = Vec::with_capacity((nu + 1) * (nv + 1));
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            for j in 0..=nv {
                points.push(f(u, j as f32 / nv as f32));
            }
        }
        let mut tris = Vec::with_capacity(nu * nv * 2);
        let w = nv as u32 + 1;
        for i in 0..nu as u32 {
            for j in 0..nv as u32 {
                let a = i * w + j;
                // short diagonal keeps creases crisp
                let q = [a, a + 1, a + w + 1, a + w];
                if points[q[0] as usize].distance_squared(points[q[2] as usize])
                    <= points[q[1] as usize].distance_squared(points[q[3] as usize])
                {
                    tris.push([q[0], q[1], q[2]]);
                    tris.push([q[0], q[2], q[3]]);
                } else {
                    tris.push([q[0], q[1], q[3]]);
                    tris.push([q[1], q[2], q[3]]);
                }
            }
        }
        Self { points, tris }
    }

    /// A sheet of `nu` by `nv` cells.
    #[must_use]
    pub fn grid(nu: usize, nv: usize, f: impl Fn(f32, f32) -> Vec3) -> Self {
        Self::raw_grid(nu, nv, f).weld(1e-5)
    }

    /// Join points closer than `tol` and drop triangles that vanish.
    #[must_use]
    pub fn weld(self, tol: f32) -> Self {
        let n = self.points.len();
        if n == 0 || !(tol > 0.0 && tol.is_finite()) {
            return self;
        }
        // Flat power-of-2 intrusive spatial hash: 4 contiguous allocations, zero per-cell Vecs.
        let cell = tol * 4.0;
        let tol_sq = tol * tol;
        let bucket_count = (n.saturating_mul(2)).next_power_of_two().max(16);
        let mask = bucket_count - 1;
        let mut buckets = vec![u32::MAX; bucket_count];
        let mut tails = vec![u32::MAX; bucket_count];
        let mut next = Vec::with_capacity(n);
        let mut cells: Vec<[i32; 3]> = Vec::with_capacity(n);
        let mut out_points: Vec<Vec3> = Vec::with_capacity(n);
        let mut to = Vec::with_capacity(n);
        for &p in &self.points {
            let c = (p / cell).floor().as_ivec3();
            let mut hit = u32::MAX;
            'find: for dx in -1..=1 {
                let cx = c.x.wrapping_add(dx);
                for dy in -1..=1 {
                    let cy = c.y.wrapping_add(dy);
                    for dz in -1..=1 {
                        let cz = c.z.wrapping_add(dz);
                        let mut i = buckets[cell_hash(cx, cy, cz) & mask];
                        while i != u32::MAX {
                            if cells[i as usize] == [cx, cy, cz] && out_points[i as usize].distance_squared(p) <= tol_sq {
                                hit = i;
                                break 'find;
                            }
                            i = next[i as usize];
                        }
                    }
                }
            }
            if hit != u32::MAX {
                to.push(hit);
            } else {
                let i = out_points.len() as u32;
                out_points.push(p);
                cells.push(c.to_array());
                let b = cell_hash(c.x, c.y, c.z) & mask;
                next.push(u32::MAX);
                if tails[b] == u32::MAX {
                    buckets[b] = i;
                } else {
                    next[tails[b] as usize] = i;
                }
                tails[b] = i;
                to.push(i);
            }
        }
        let mut out_tris = Vec::with_capacity(self.tris.len());
        for t in &self.tris {
            let mapped = [to[t[0] as usize], to[t[1] as usize], to[t[2] as usize]];
            if mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
                out_tris.push(mapped);
            }
        }
        Self { points: out_points, tris: out_tris }
    }

    /// Split long edges until none is over `long`; the shape does not change.
    #[must_use]
    pub fn refine(mut self, long: f32) -> Self {
        for _ in 0..12 {
            let mut mid: Quick<u64, u32> = Quick::default();
            let mut tris = Vec::with_capacity(self.tris.len());
            for t in std::mem::take(&mut self.tris) {
                let m: [Option<u32>; 3] = std::array::from_fn(|k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    let (p, q) = (self.points[a as usize], self.points[b as usize]);
                    (p.distance_squared(q) > long * long).then(|| {
                        *mid.entry(pack_edge(a, b)).or_insert_with(|| {
                            self.points.push((p + q) * 0.5);
                            self.points.len() as u32 - 1
                        })
                    })
                });
                match m {
                    [None, None, None] => tris.push(t),
                    [Some(a), Some(b), Some(c)] => tris.extend([[t[0], a, c], [a, t[1], b], [c, b, t[2]], [a, b, c]]),
                    _ => {
                        // walk the rim with the new points in it and fan from a new point's corner
                        let mut rim = vec![];
                        for k in 0..3 {
                            rim.push(t[k]);
                            rim.extend(m[k]);
                        }
                        let from = rim.iter().position(|i| m.contains(&Some(*i))).unwrap_or(0);
                        rim.rotate_left(from);
                        for k in 1..rim.len() - 1 {
                            tris.push([rim[0], rim[k], rim[k + 1]]);
                        }
                    }
                }
            }
            self.tris = tris;
            if mid.is_empty() {
                break;
            }
        }
        self
    }

    /// Forget points no triangle uses.
    #[must_use]
    pub fn tidy(self) -> Self {
        let mut to = vec![u32::MAX; self.points.len()];
        let mut out = Self { points: Vec::with_capacity(self.points.len()), tris: Vec::with_capacity(self.tris.len()) };
        for t in &self.tris {
            out.tris.push(t.map(|i| {
                if to[i as usize] == u32::MAX {
                    to[i as usize] = out.points.len() as u32;
                    out.points.push(self.points[i as usize]);
                }
                to[i as usize]
            }));
        }
        out
    }

    pub fn add(&mut self, o: &Self) -> &mut Self {
        let b = self.points.len() as u32;
        self.points.extend(&o.points);
        self.tris.extend(o.tris.iter().map(|t| t.map(|i| i + b)));
        self
    }

    #[must_use]
    pub fn with(mut self, o: &Self) -> Self {
        self.add(o);
        self
    }

    #[must_use]
    pub fn map(mut self, f: impl Fn(Vec3) -> Vec3) -> Self {
        for p in &mut self.points {
            *p = f(*p);
        }
        self
    }

    #[must_use]
    pub fn moved(self, by: Vec3) -> Self {
        self.map(|p| p + by)
    }

    #[must_use]
    pub fn turned(self, q: Quat) -> Self {
        self.map(|p| q * p)
    }

    #[must_use]
    pub fn flipped(mut self) -> Self {
        for t in &mut self.tris {
            t.swap(1, 2);
        }
        self
    }

    /// The same part for the other side of the car.
    #[must_use]
    pub fn mirrored(&self) -> Self {
        self.clone().map(|p| Vec3::new(-p.x, p.y, p.z)).flipped()
    }

    /// This half and its mirror, welded down the middle.
    #[must_use]
    pub fn both(&self) -> Self {
        self.clone().with(&self.mirrored()).weld(2e-4)
    }

    /// Cut along `f = 0`: what lies where `f < 0`, and the rest.
    #[must_use]
    pub fn cut(&self, f: impl Fn(Vec3) -> f32) -> (Self, Self) {
        // keep the line off the points themselves
        let d: Vec<f32> = self.points.iter().map(|p| f(*p)).map(|d| if d.abs() < 1e-6 { 1e-6 } else { d }).collect();
        let mut side = [
            Self { points: self.points.clone(), tris: Vec::with_capacity(self.tris.len()) },
            Self { points: self.points.clone(), tris: Vec::with_capacity(self.tris.len()) },
        ];
        let mut on: [Quick<u64, u32>; 2] = Default::default();
        for t in &self.tris {
            for (s, m) in side.iter_mut().enumerate() {
                let sign = if s == 0 { 1.0 } else { -1.0 };
                let inside = |i: u32| d[i as usize] * sign < 0.0;
                let mut poly = Vec::with_capacity(4);
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if inside(a) {
                        poly.push(a);
                    }
                    if inside(a) != inside(b) {
                        let (e0, e1) = if a < b { (a, b) } else { (b, a) };
                        let e = (u64::from(e0) << 32) | u64::from(e1);
                        let next = m.points.len() as u32;
                        let i = *on[s].entry(e).or_insert(next);
                        if i == next {
                            // two steps of false position follow a curved line better than one
                            let (p, q) = (self.points[e0 as usize], self.points[e1 as usize]);
                            let (da, db) = (d[e0 as usize], d[e1 as usize]);
                            let mut w = da / (da - db);
                            let dm = f(p.lerp(q, w));
                            if dm * da > 0.0 {
                                w += (1.0 - w) * dm / (dm - db);
                            } else if dm != 0.0 {
                                w *= da / (da - dm);
                            }
                            m.points.push(p.lerp(q, w.clamp(0.001, 0.999)));
                        }
                        poly.push(i);
                    }
                }
                for k in 1..poly.len().saturating_sub(1) {
                    m.tris.push([poly[0], poly[k], poly[k + 1]]);
                }
            }
        }
        let [a, b] = side;
        (a.tidy(), b.tidy())
    }

    #[must_use]
    pub fn keep(&self, f: impl Fn(Vec3) -> f32) -> Self {
        self.cut(f).0
    }

    #[must_use]
    pub fn drop(&self, f: impl Fn(Vec3) -> f32) -> Self {
        self.cut(f).1
    }

    /// Normal at every point, by area.
    #[must_use]
    pub fn normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; self.points.len()];
        for t in &self.tris {
            let c = t.map(|i| self.points[i as usize]);
            let m = (c[1] - c[0]).cross(c[2] - c[0]);
            for &i in t {
                n[i as usize] += m;
            }
        }
        n.iter().map(|n| n.normalize_or_zero()).collect()
    }

    /// Shift the whole sheet along its own normals.
    #[must_use]
    pub fn offset(mut self, by: f32) -> Self {
        let n = self.normals();
        for (p, n) in self.points.iter_mut().zip(n) {
            *p += n * by;
        }
        self
    }

    /// Open edges, as they run in their triangle.
    #[must_use]
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let mut seen: Vec<(u64, u32, u32)> = Vec::with_capacity(self.tris.len() * 3);
        for t in &self.tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                seen.push((pack_edge(a, b), a, b));
            }
        }
        seen.sort_unstable_by_key(|e| e.0);
        let mut out = Vec::new();
        let mut i = 0;
        while i < seen.len() {
            let key = seen[i].0;
            let mut j = i + 1;
            while j < seen.len() && seen[j].0 == key {
                j += 1;
            }
            if j - i == 1 {
                out.push([seen[i].1, seen[i].2]);
            }
            i = j;
        }
        out.sort_unstable();
        out
    }

    /// Open edges strung together, closed loops first point not repeated.
    #[must_use]
    pub fn loops(&self) -> Vec<(Vec<u32>, bool)> {
        let mut next: Quick<u32, Vec<u32>> = Quick::default();
        let mut before: Quick<u32, u32> = Quick::default();
        let e = self.edges();
        for [a, b] in &e {
            next.entry(*a).or_default().push(*b);
            *before.entry(*b).or_default() += 1;
        }
        let mut out = vec![];
        let mut starts: Vec<u32> = e.iter().map(|e| e[0]).collect();
        starts.sort_by_key(|a| (before.contains_key(a), *a));
        for s in starts {
            let mut l = vec![s];
            let mut at = s;
            while let Some(b) = next.get_mut(&at).and_then(Vec::pop) {
                if b == s {
                    out.push((std::mem::take(&mut l), true));
                    break;
                }
                l.push(b);
                at = b;
            }
            if l.len() > 1 {
                out.push((l, false));
            }
        }
        out
    }

    /// Fold open edges down, as a press does: a bend of radius `r`, then a flange of `depth`.
    /// Only edges for which `which` says yes at both ends are folded.
    #[must_use]
    pub fn hem(mut self, r: f32, depth: f32, which: impl Fn(Vec3) -> bool) -> Self {
        let n = self.normals();
        let edges: Vec<[u32; 2]> = self.edges().into_iter().filter(|e| e.iter().all(|&i| which(self.points[i as usize]))).collect();
        let mut out: Quick<u32, Vec3> = Quick::default();
        for e in &edges {
            let d = (self.points[e[1] as usize] - self.points[e[0] as usize]).normalize_or_zero();
            for &i in e {
                *out.entry(i).or_default() += d.cross(n[i as usize]);
            }
        }
        const ROWS: usize = 5;
        let mut row: Quick<u32, [u32; ROWS]> = Quick::with_capacity_and_hasher(out.len(), Default::default());
        let mut ids: Vec<u32> = out.keys().copied().collect();
        ids.sort_unstable();
        for i in ids {
            let (p, n, o) = (self.points[i as usize], n[i as usize], out[&i].normalize_or_zero());
            let b = self.points.len() as u32;
            for a in [0.25f32, 0.5, 0.75, 1.0] {
                let (s, c) = (a * PI * 0.5).sin_cos();
                self.points.push(p + o * (r * s) - n * (r * (1.0 - c)));
            }
            self.points.push(p + o * r - n * (r + depth));
            row.insert(i, std::array::from_fn(|k| b + k as u32));
        }
        for [a, b] in edges {
            let (ra, rb) = (row[&a], row[&b]);
            let (mut pa, mut pb) = (a, b);
            for k in 0..ROWS {
                self.tris.push([pb, pa, ra[k]]);
                self.tris.push([pb, ra[k], rb[k]]);
                (pa, pb) = (ra[k], rb[k]);
            }
        }
        self
    }

    /// Give a sheet a back and closed edges.
    #[must_use]
    pub fn thick(&self, t: f32) -> Self {
        let mut m = self.clone();
        let back = self.clone().offset(-t);
        let b = m.points.len() as u32;
        m.add(&back.flipped());
        for [i, j] in self.edges() {
            m.tris.push([j, i, i + b]);
            m.tris.push([j, i + b, j + b]);
        }
        m
    }

    /// Turn a profile (along the axis, away from the axis) around `x`.
    #[must_use]
    pub fn lathe(profile: &[Vec2], n: usize) -> Self {
        let sincos: Vec<(f32, f32)> = (0..=n).map(|j| (j as f32 / n as f32 * TAU).sin_cos()).collect();
        let rows = profile.len() - 1;
        Self::raw_grid(rows, n, |u, v| {
            let p = profile[(u * rows as f32).round() as usize];
            let (s, c) = sincos[(v * n as f32).round() as usize];
            Vec3::new(p.x, p.y * c, p.y * s)
        })
        .weld(1e-5)
    }

    /// Carry a section along a path. `up` gives the section's own up at each step, and `size`
    /// scales it. Closed sections repeat no point.
    #[must_use]
    pub fn sweep(line: &[Vec3], section: &[Vec2], shut: bool, ring: bool, up: impl Fn(usize) -> Vec3, size: impl Fn(f32) -> f32) -> Self {
        let n = line.len();
        let s = section.len();
        let rows = if ring { n } else { n - 1 };
        let cols = if shut { s } else { s - 1 };
        let cap_tris = if shut && !ring { 2 * s.saturating_sub(2) } else { 0 };
        let mut m = Self { points: Vec::with_capacity(n * s), tris: Vec::with_capacity(rows * cols * 2 + cap_tris) };
        for i in 0..n {
            let (a, b) = if ring { (line[(i + n - 1) % n], line[(i + 1) % n]) } else { (line[i.saturating_sub(1)], line[(i + 1).min(n - 1)]) };
            let t = (b - a).normalize_or_zero();
            let side = t.cross(up(i)).normalize_or_zero();
            let v = side.cross(t);
            let k = size(i as f32 / (n - 1).max(1) as f32);
            m.points.extend(section.iter().map(|q| line[i] + (side * q.x + v * q.y) * k));
        }
        for i in 0..rows {
            for j in 0..cols {
                let q = [i * s + j, i * s + (j + 1) % s, ((i + 1) % n) * s + (j + 1) % s, ((i + 1) % n) * s + j].map(|x| x as u32);
                m.tris.extend([[q[0], q[2], q[1]], [q[0], q[3], q[2]]]);
            }
        }
        if shut && !ring {
            for (row, flip) in [(0, false), (n - 1, true)] {
                let b = (row * s) as u32;
                for j in 1..s as u32 - 1 {
                    m.tris.push(if flip { [b, b + j + 1, b + j] } else { [b, b + j, b + j + 1] });
                }
            }
        }
        m
    }

    /// Round tube or rod along a path.
    #[must_use]
    pub fn tube(line: &[Vec3], r: f32, sides: usize) -> Self {
        let ring: Vec<Vec2> = (0..sides).map(|i| Vec2::from_angle(i as f32 / sides as f32 * TAU) * r).collect();
        let d = (line[line.len() - 1] - line[0]).normalize_or_zero();
        let up = if d.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        Self::sweep(line, &ring, true, false, |_| up, |_| 1.0)
    }

    /// Box with rounded edges.
    #[must_use]
    pub fn block(half: Vec3, r: f32) -> Self {
        const N: usize = 5;
        let side = 2 * N + 1;
        let r = r.min(half.min_element() * 0.999);
        let core = half - Vec3::splat(r);
        // dense at the rounded rims, one cell across the flat
        let at = |t: f32, h: f32| {
            let i = (t * side as f32).round() as usize;
            if i <= N { -h + r * i as f32 / N as f32 } else { h - r + r * (i - N - 1) as f32 / N as f32 }
        };
        let face_pts = (side + 1) * (side + 1);
        let face_tris = side * side * 2;
        let per_face_weld = r < 1e-4 || core.min_element() < 1e-4;
        let mut m = Self { points: Vec::with_capacity(6 * face_pts), tris: Vec::with_capacity(6 * face_tris) };
        for (a, u, v) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
            for s in [1.0, -1.0] {
                let face = |p, q| {
                    let p = u * at(p, half.dot(u)) + v * at(q, half.dot(v)) + a * (half.dot(a) * s);
                    let c = p.clamp(-core, core);
                    c + (p - c).normalize_or_zero() * r
                };
                let g = if per_face_weld {
                    Self::grid(side, side, face)
                } else {
                    Self::raw_grid(side, side, face)
                };
                m.add(&if s > 0.0 { g } else { g.flipped() });
            }
        }
        m.weld(1e-6)
    }

    /// Flat plate from an outline in its own plane, fan-filled from the middle.
    #[must_use]
    pub fn plate(outline: &[Vec3]) -> Self {
        let mid = outline.iter().sum::<Vec3>() / outline.len() as f32;
        let mut m = Self { points: outline.to_vec(), tris: vec![] };
        let c = outline.len() as u32;
        m.points.push(mid);
        for i in 0..c {
            m.tris.push([c, i, (i + 1) % c]);
        }
        m
    }

    #[must_use]
    pub fn area(&self) -> f32 {
        self.tris.iter().map(|t| {
            let c = t.map(|i| self.points[i as usize]);
            (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5
        }).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_weld_edges_block_and_lathe_stay_watertight() {
        // Cross-cell boundary welding (within tol on opposite sides of cell boundary).
        let eps = 1e-5f32;
        let m = Mesh {
            points: vec![
                Vec3::new(4.0 * eps - 0.2 * eps, 0.0, 0.0),
                Vec3::new(4.0 * eps + 0.2 * eps, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            tris: vec![[0, 2, 3], [1, 2, 3]],
        };
        let w = m.weld(eps);
        assert_eq!(w.points.len(), 3);
        assert_eq!(w.tris.len(), 2);

        // Non-positive tolerance is a safe no-op.
        assert_eq!(w.clone().weld(0.0).points.len(), 3);

        // Closed rounded block has zero open edges and expected surface area.
        let b = Mesh::block(Vec3::new(0.5, 0.3, 0.2), 0.04);
        assert!(b.edges().is_empty(), "block open edges: {}", b.edges().len());
        let expected_box_area = 2.0 * (0.5 * 0.3 + 0.5 * 0.2 + 0.3 * 0.2) * 4.0;
        assert!(b.area() < expected_box_area && b.area() > expected_box_area * 0.9);

        // Thin rounded block (core < 1e-4) matches per-face weld topology (e.g. number plate).
        let thin = Mesh::block(Vec3::new(0.165, 0.046, 0.003), 0.003);
        assert_eq!((thin.points.len(), thin.tris.len()), (684, 1364));
        assert!(thin.edges().is_empty(), "thin block open edges: {}", thin.edges().len());

        // Closed lathe sphere-like profile with poles has zero open edges.
        let prof: Vec<Vec2> = (0..=12)
            .map(|i| {
                let a = i as f32 / 12.0 * PI;
                Vec2::new(a.cos() * 0.5, a.sin() * 0.5)
            })
            .collect();
        let l = Mesh::lathe(&prof, 24);
        assert!(l.edges().is_empty(), "lathe open edges: {}", l.edges().len());
        assert!((l.area() - PI).abs() < 0.15, "lathe area {}", l.area());
    }
}
