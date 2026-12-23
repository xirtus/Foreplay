// SPDX-License-Identifier: MPL-2.0
//! Tiles, tesserae and leaded glass laid by hand on any curved surface.
//!
//! The one who lays them works in the plane of the wall, in metres; a [`Bed`] says where that
//! plane lies in the world. Every tile is a closed solid with its own edge, joint and lean.

use crate::works::{Coat, Works, face, luck, vert};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_mesh::triangulate_region;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::join;
use std::collections::BTreeMap;

/// How a tile is made and laid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// Width of the joint to the next tile.
    pub joint: f64,
    /// How far it stands out of its bed.
    pub thick: f64,
    pub bevel: f64,
    /// How much it leans, as a slope.
    pub lean: f64,
}

/// Glazed tiles of a hand's size.
pub const TILE: Cut = Cut { joint: 0.0032, thick: 0.007, bevel: 0.0016, lean: 0.007 };
/// Cubes of glass or marble.
pub const STONE: Cut = Cut { joint: 0.0022, thick: 0.004, bevel: 0.0, lean: 0.045 };
/// Roman brick, struck joints.
pub const BRICK: Cut = Cut { joint: 0.007, thick: 0.012, bevel: 0.0022, lean: 0.008 };
/// Slabs of marble.
pub const SLAB: Cut = Cut { joint: 0.0012, thick: 0.012, bevel: 0.0012, lean: 0.0005 };

/// The surface things are laid on.
pub struct Bed<'a> {
    /// Place and outward direction for a point of the plane.
    pub at: &'a dyn Fn(DVec2) -> (DVec3, DVec3),
    bins: BTreeMap<(usize, i64, i64), PieceMesh>,
    coats: Vec<Coat>,
    /// Side of the sheets small stones are gathered in.
    sheet: f64,
    n: u32,
}

impl std::fmt::Debug for Bed<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Bed of {} sheets", self.bins.len())
    }
}

#[must_use]
pub fn area(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

/// Moves the sides of a counter-clockwise outline inwards by `d`.
#[must_use]
pub fn inset(p: &[DVec2], d: f64) -> Vec<DVec2> {
    let n = p.len();
    (0..n).map(|i| {
        let a = (p[i] - p[(i + n - 1) % n]).normalize_or_zero().perp();
        let b = (p[(i + 1) % n] - p[i]).normalize_or_zero().perp();
        let q = (a + b).normalize_or(a);
        p[i] + q * (d / q.dot(a).max(0.45))
    }).collect()
}

/// The part of a convex outline on the side of a line through `at` that `into` points to.
#[must_use]
pub fn clip(p: &[DVec2], at: DVec2, into: DVec2) -> Vec<DVec2> {
    let mut out = Vec::with_capacity(p.len() + 1);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let (x, y) = ((a - at).dot(into), (b - at).dot(into));
        if x >= 0.0 {
            out.push(a);
        }
        if (x > 0.0 && y < 0.0) || (x < 0.0 && y > 0.0) {
            out.push(a.lerp(b, x / (x - y)));
        }
    }
    out
}

/// The part of a convex outline within a rectangle.
#[must_use]
pub fn trim(p: &[DVec2], lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    let p = clip(p, lo, DVec2::X);
    let p = clip(&p, lo, DVec2::Y);
    let p = clip(&p, hi, DVec2::NEG_X);
    clip(&p, hi, DVec2::NEG_Y)
}

#[must_use]
pub fn quad(lo: DVec2, hi: DVec2) -> [DVec2; 4] {
    [lo, DVec2::new(hi.x, lo.y), hi, DVec2::new(lo.x, hi.y)]
}

impl<'a> Bed<'a> {
    #[must_use]
    pub fn new(at: &'a dyn Fn(DVec2) -> (DVec3, DVec3), sheet: f64) -> Self {
        Self { at, bins: BTreeMap::new(), coats: Vec::new(), sheet, n: 0 }
    }

    /// The solid for one tile, if the joint leaves anything of it.
    #[must_use]
    pub fn cut(&self, p: &[DVec2], c: Cut, seed: u32) -> Option<PieceMesh> {
        if p.len() < 3 {
            return None;
        }
        let whole = area(p);
        let p: Vec<DVec2> = if whole < 0.0 { p.iter().rev().copied().collect() } else { p.to_vec() };
        // no two corners in one place
        let mut q: Vec<DVec2> = Vec::with_capacity(p.len());
        for a in p {
            if q.last().is_none_or(|b| b.distance_squared(a) > 1e-8) {
                q.push(a);
            }
        }
        while q.len() > 3 && q[0].distance_squared(q[q.len() - 1]) < 1e-8 {
            q.pop();
        }
        let low = inset(&q, c.joint * 0.5);
        let high = if c.bevel > 0.0 { inset(&low, c.bevel) } else { low.clone() };
        if q.len() < 3 || area(&low) < whole.abs() * 0.12 || area(&high) < whole.abs() * 0.08 || area(&high) < 2e-6 {
            return None;
        }
        let n = q.len();
        let mid = q.iter().sum::<DVec2>() / n as f64;
        let k = |j: u32| luck(seed, j) - 0.5;
        let lean = DVec2::new(k(61), k(62)) * 2.0 * c.lean;
        let slip = DVec2::new(k(63), k(64)) * c.joint * 0.35;
        let up = k(65) * c.lean * 0.05;
        let put = |p: DVec2, h: f64| {
            let (o, out) = (self.at)(p + slip);
            (o + out * (h + if h > 0.0 { (p - mid).dot(lean) + up } else { 0.0 }), out)
        };
        let mut m = PieceMesh::default();
        let rings: Vec<Vec<(DVec3, DVec3)>> = if c.bevel > 0.0 {
            vec![low.iter().map(|p| put(*p, -0.003)).collect(), low.iter().map(|p| put(*p, c.thick - c.bevel)).collect(), high.iter().map(|p| put(*p, c.thick)).collect()]
        } else {
            vec![low.iter().map(|p| put(*p, -0.003)).collect(), low.iter().map(|p| put(*p, c.thick)).collect()]
        };
        for (k, w) in rings.windows(2).enumerate() {
            for i in 0..n {
                let j = (i + 1) % n;
                let c4 = [w[0][i], w[0][j], w[1][j], w[1][i]];
                let side = (c4[1].0 - c4[0].0).cross(c4[0].1);
                // the arris is soft: it leans half towards the face
                let nor = if k == 1 { side.normalize_or_zero() + c4[0].1 } else { side };
                let id = c4.map(|q| vert(&mut m, q.0, nor, DVec2::ZERO));
                face(&mut m, [id[0], id[1], id[2]]);
                face(&mut m, [id[0], id[2], id[3]]);
            }
        }
        let top = &rings[rings.len() - 1];
        let flat = {
            let (a, b) = (top[1].0 - top[0].0, top[n - 1].0 - top[0].0);
            let f = a.cross(b).normalize_or_zero();
            if f.dot(top[0].1) < 0.0 { -f } else { f }
        };
        let tris: Vec<[u32; 3]> = if n == 4 { vec![[0, 1, 2], [0, 2, 3]] } else if n == 3 { vec![[0, 1, 2]] } else { triangulate_region(std::slice::from_ref(&high)) };
        for (ring, s) in [(top, 1.0), (&rings[0], -1.0)] {
            let id: Vec<u32> = ring.iter().map(|q| vert(&mut m, q.0, if n <= 5 && flat.dot(q.1) > 0.9 { flat * s } else { q.1 * s }, DVec2::ZERO)).collect();
            for t in &tris {
                face(&mut m, t.map(|i| id[i as usize]));
            }
        }
        Some(m)
    }

    /// Lays a tile that is a piece of its own.
    pub fn tile(&mut self, w: &mut Works, p: &[DVec2], c: Cut, coat: Coat) {
        self.n += 1;
        if let Some(m) = self.cut(p, c, self.n) {
            w.add(m, coat);
        }
    }

    /// Lays a small stone as part of a sheet with its neighbours of the same colour.
    pub fn stone(&mut self, p: &[DVec2], c: Cut, coat: Coat) {
        self.n += 1;
        let Some(m) = self.cut(p, c, self.n) else { return };
        let k = self.coats.iter().position(|q| *q == coat).unwrap_or_else(|| {
            self.coats.push(coat);
            self.coats.len() - 1
        });
        let mid = p.iter().sum::<DVec2>() / p.len() as f64 / self.sheet;
        join(self.bins.entry((k, mid.x.floor() as i64, mid.y.floor() as i64)).or_default(), &m);
    }

    /// Fills a rectangle with square stones about `pitch` wide; `pick` says which, if any.
    pub fn mosaic(&mut self, lo: DVec2, hi: DVec2, pitch: f64, c: Cut, pick: impl Fn(DVec2) -> Option<Coat>) {
        let n = ((hi - lo) / pitch).round().max(DVec2::ONE);
        let d = (hi - lo) / n;
        for r in 0..n.y as u32 {
            for k in 0..n.x as u32 {
                let a = lo + d * DVec2::new(f64::from(k), f64::from(r));
                if let Some(coat) = pick(a + d * 0.5) {
                    self.stone(&quad(a, a + d), c, coat);
                }
            }
        }
    }

    /// Herringbone of tiles `n` times as long as `wide` over a rectangle; `left` cuts away what
    /// must stay free, `pick` gives the colour for a number.
    pub fn herringbone(&mut self, w: &mut Works, lo: DVec2, hi: DVec2, wide: f64, n: usize, left: impl Fn(Vec<DVec2>) -> Vec<DVec2>, pick: impl Fn(DVec2, u32) -> Coat) {
        let mid = (lo + hi) * 0.5;
        let q = DVec2::splat(std::f64::consts::FRAC_1_SQRT_2);
        let reach = ((hi - lo).length() * 0.5 / wide).ceil() as i64 + n as i64 * 2;
        let long = n as f64;
        for r in -reach..=reach {
            for k in -reach..=reach {
                // one lying and one standing tile to each step of the pattern
                if (k - r).rem_euclid(2 * n as i64) != 0 {
                    continue;
                }
                let o = DVec2::new(k as f64, r as f64);
                for (a, b) in [(o, o + DVec2::new(long, 1.0)), (o + DVec2::new(long, 1.0 - long), o + DVec2::new(long + 1.0, 1.0))] {
                    let p: Vec<DVec2> = quad(a, b).iter().map(|p| mid + q.rotate(*p * wide)).collect();
                    let c = p.iter().sum::<DVec2>() * 0.25;
                    if (c - mid).abs().cmpgt((hi - lo) * 0.5 + wide * long).any() {
                        continue;
                    }
                    let p = left(trim(&p, lo, hi));
                    if p.len() > 2 {
                        let coat = pick(c, self.n);
                        self.tile(w, &p, TILE, coat);
                    }
                }
            }
        }
    }

    /// Puts the sheets of small stones in.
    pub fn done(self, w: &mut Works) {
        for ((k, ..), m) in self.bins {
            w.add(m, self.coats[k]);
        }
    }
}

/// Lead or bronze strip along a line on a bed, `wide` across, standing `high` over it.
#[must_use]
pub fn came(at: &dyn Fn(DVec2) -> (DVec3, DVec3), line: &[DVec2], wide: f64, high: f64, shut: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = line.len();
    if n < 2 {
        return m;
    }
    let ring = |i: usize| {
        let (a, b) = if shut { (line[(i + n - 1) % n], line[(i + 1) % n]) } else { (line[i.max(1) - 1], line[(i + 1).min(n - 1)]) };
        let side = (b - a).normalize_or(DVec2::X).perp() * wide * 0.5;
        let (o, up) = at(line[i]);
        let across = (at(line[i] + side).0 - o).normalize_or(up.any_orthonormal_vector()) * wide * 0.5;
        // flat below, round above
        [(-1.0, -0.002), (-0.86, high * 0.55), (-0.45, high * 0.92), (0.45, high * 0.92), (0.86, high * 0.55), (1.0, -0.002)].map(|(x, y): (f64, f64)| (o + across * x + up * y, across.normalize() * x * (1.0 - (y / high).clamp(0.0, 1.0) * 0.5) + up * (y / high).max(0.0) * 1.4))
    };
    let ends = if shut { n } else { n - 1 };
    for i in 0..ends {
        let (a, b) = (ring(i), ring((i + 1) % n));
        for k in 0..5 {
            let id = [a[k], a[k + 1], b[k + 1], b[k]].map(|q| vert(&mut m, q.0, q.1, DVec2::ZERO));
            face(&mut m, [id[0], id[1], id[2]]);
            face(&mut m, [id[0], id[2], id[3]]);
        }
        let under = -at(line[i]).1;
        let id = [a[0], a[5], b[5], b[0]].map(|q| vert(&mut m, q.0, under, DVec2::ZERO));
        face(&mut m, [id[0], id[1], id[2]]);
        face(&mut m, [id[0], id[2], id[3]]);
    }
    if !shut {
        for (i, s) in [(0, -1.0), (n - 1, 1.0)] {
            let along = (at(line[(i + 1).min(n - 1)]).0 - at(line[i.max(1) - 1]).0) * s;
            let id = ring(i).map(|q| vert(&mut m, q.0, along, DVec2::ZERO));
            for k in 1..5 {
                face(&mut m, [id[0], id[k], id[k + 1]]);
            }
        }
    }
    m
}

/// A section carried along a line: every stop gives the place, the way out of the wall and the way
/// up. The section is an outline of (out, up); bends under 40 degrees come out smooth.
#[must_use]
pub fn run(line: &[[DVec3; 3]], section: &[DVec2], shut: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (n, k) = (line.len(), section.len());
    if n < 2 || k < 3 {
        return m;
    }
    let mut o = section.to_vec();
    if area(&o) < 0.0 {
        o.reverse();
    }
    let nor = |i: usize| -(o[(i + 1) % k] - o[i % k]).normalize_or_zero().perp();
    let put = |q: &[DVec3; 3], p: DVec2| q[0] + q[1] * p.x + q[2] * p.y;
    let turn = |q: &[DVec3; 3], p: DVec2| q[1].normalize_or_zero() * p.x + q[2].normalize_or_zero() * p.y;
    for i in 0..if shut { n } else { n - 1 } {
        let (a, b) = (&line[i], &line[(i + 1) % n]);
        for j in 0..k {
            let own = nor(j);
            let soft = |q: DVec2| if q.dot(own) > 0.766 { (q + own).normalize() } else { own };
            let (l, r) = (soft(nor(j + k - 1)), soft(nor(j + 1)));
            let (p, q) = (o[j], o[(j + 1) % k]);
            let id = [(a, p, l), (a, q, r), (b, q, r), (b, p, l)].map(|(f, p, n)| vert(&mut m, put(f, p), turn(f, n), DVec2::ZERO));
            face(&mut m, [id[0], id[1], id[2]]);
            face(&mut m, [id[0], id[2], id[3]]);
        }
    }
    if !shut {
        let tris = triangulate_region(std::slice::from_ref(&o));
        for (i, j) in [(0, 1), (n - 1, n - 2)] {
            let away = line[i][0] - line[j][0];
            let id: Vec<u32> = o.iter().map(|p| vert(&mut m, put(&line[i], *p), away, *p)).collect();
            for t in &tris {
                face(&mut m, t.map(|i| id[i as usize]));
            }
        }
    }
    m
}

/// Curved block between two depths of a surface over a rectangle of its plane.
#[must_use]
pub fn patch(at: &dyn Fn(DVec2) -> (DVec3, DVec3), lo: DVec2, hi: DVec2, depth: [f64; 2], cells: [u32; 2]) -> PieceMesh {
    let mut m = PieceMesh::default();
    let [nu, nv] = cells;
    let p = |i: u32, j: u32| lo + (hi - lo) * DVec2::new(f64::from(i) / f64::from(nu), f64::from(j) / f64::from(nv));
    for (d, s) in [(depth[0], -1.0), (depth[1], 1.0)] {
        let first = m.vertices.len() as u32;
        for j in 0..=nv {
            for i in 0..=nu {
                let (o, n) = at(p(i, j));
                vert(&mut m, o + n * d, n * s, DVec2::ZERO);
            }
        }
        for j in 0..nv {
            for i in 0..nu {
                let a = first + j * (nu + 1) + i;
                face(&mut m, [a, a + 1, a + nu + 2]);
                face(&mut m, [a, a + nu + 2, a + nu + 1]);
            }
        }
    }
    let mid = at((lo + hi) * 0.5).0;
    let rim: Vec<DVec2> = (0..nu).map(|i| p(i, 0)).chain((0..nv).map(|j| p(nu, j))).chain((0..nu).map(|i| p(nu - i, nv))).chain((0..nv).map(|j| p(0, nv - j))).collect();
    for i in 0..rim.len() {
        let (a, b) = (at(rim[i]), at(rim[(i + 1) % rim.len()]));
        let c = [a.0 + a.1 * depth[0], b.0 + b.1 * depth[0], b.0 + b.1 * depth[1], a.0 + a.1 * depth[1]];
        let q = (c[1] - c[0]).cross(c[3] - c[0]);
        let q = if q.dot(c[0] - mid) < 0.0 { -q } else { q };
        let id = c.map(|c| vert(&mut m, c, q, DVec2::ZERO));
        face(&mut m, [id[0], id[1], id[2]]);
        face(&mut m, [id[0], id[2], id[3]]);
    }

    m.vertices.iter_mut().for_each(|v| v.edge = crate::letters::LAID);
    m
}

impl Bed<'_> {
    /// Row of tiles about `long` from `a` to `b`, between `d[0]` and `d[1]` to the side `into`.
    pub fn row(&mut self, w: &mut Works, [a, b]: [DVec2; 2], into: DVec2, d: [f64; 2], long: f64, pick: impl Fn(u32) -> Coat) {
        let n = (a.distance(b) / long).round().max(1.0) as u32;
        for i in 0..n {
            let (p, q) = (a.lerp(b, f64::from(i) / f64::from(n)), a.lerp(b, f64::from(i + 1) / f64::from(n)));
            self.tile(w, &[p + into * d[0], q + into * d[0], q + into * d[1], p + into * d[1]], TILE, pick(i));
        }
    }

    /// Teeth of two colours, points alternately up and down.
    pub fn teeth(&mut self, w: &mut Works, [a, b]: [DVec2; 2], into: DVec2, d: [f64; 2], long: f64, one: Coat, other: Coat) {
        let n = (a.distance(b) / long).round().max(1.0) as u32;
        let at = |t: f64, k: usize| a.lerp(b, (t / f64::from(n)).clamp(0.0, 1.0)) + into * d[k];
        for i in 0..n {
            let t = f64::from(i);
            self.tile(w, &[at(t, 0), at(t + 1.0, 0), at(t + 0.5, 1)], TILE, one);
            self.tile(w, &[at(t - 0.5, 1), at(t, 0), at(t + 0.5, 1)], TILE, other);
        }
        let t = f64::from(n);
        self.tile(w, &[at(t - 0.5, 1), at(t, 0), at(t, 1)], TILE, other);
    }
}

/// Carved board over a rectangle of a surface: `h` says how far the wood stands out, `deep` how
/// thick the ground is below.
#[must_use]
pub fn relief(at: &dyn Fn(DVec2) -> (DVec3, DVec3), lo: DVec2, hi: DVec2, step: f64, deep: f64, h: &dyn Fn(DVec2) -> f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = ((hi - lo) / step).ceil().max(DVec2::ONE);
    let d = (hi - lo) / n;
    let (nu, nv) = (n.x as u32, n.y as u32);
    let put = |p: DVec2| { let (o, n) = at(p); o + n * h(p.clamp(lo, hi)) };
    let grid = |i: u32, j: u32| lo + d * DVec2::new(f64::from(i), f64::from(j));
    for j in 0..=nv {
        for i in 0..=nu {
            let p = grid(i, j);
            let n = (put(p + DVec2::X * step * 0.5) - put(p - DVec2::X * step * 0.5)).cross(put(p + DVec2::Y * step * 0.5) - put(p - DVec2::Y * step * 0.5));
            let n = if n.dot(at(p).1) < 0.0 { -n } else { n };
            vert(&mut m, put(p), n, DVec2::ZERO);
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = j * (nu + 1) + i;
            face(&mut m, [a, a + 1, a + nu + 2]);
            face(&mut m, [a, a + nu + 2, a + nu + 1]);
        }
    }
    let rim: Vec<DVec2> = (0..nu).map(|i| grid(i, 0)).chain((0..nv).map(|j| grid(nu, j))).chain((0..nu).map(|i| grid(nu - i, nv))).chain((0..nv).map(|j| grid(0, nv - j))).collect();
    let low = |p: DVec2| { let (o, n) = at(p); o - n * deep };
    let mid = put((lo + hi) * 0.5);
    for i in 0..rim.len() {
        let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
        let c = [low(a), low(b), put(b), put(a)];
        let q = (c[1] - c[0]).cross(c[3] - c[0]);
        let q = if q.dot(c[0] - mid) < 0.0 { -q } else { q };
        let id = c.map(|c| vert(&mut m, c, q, DVec2::ZERO));
        face(&mut m, [id[0], id[1], id[2]]);
        face(&mut m, [id[0], id[2], id[3]]);
    }
    // the back: flat over a flat ground, bent with a bent one
    let bent = (0..rim.len()).any(|i| {
        let (a, b) = (rim[i], rim[(i + rim.len() / 2) % rim.len()]);
        low((a + b) * 0.5).distance((low(a) + low(b)) * 0.5) > 2e-4
    });
    if bent {
        let first = m.vertices.len() as u32;
        for (i, j) in (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))) {
            let p = grid(i, j);
            vert(&mut m, low(p), -at(p).1, DVec2::ZERO);
        }
        for (i, j) in (0..nv).flat_map(|j| (0..nu).map(move |i| (i, j))) {
            let a = first + j * (nu + 1) + i;
            face(&mut m, [a, a + 1, a + nu + 2]);
            face(&mut m, [a, a + nu + 2, a + nu + 1]);
        }
    } else {
        let id: Vec<u32> = rim.iter().map(|p| vert(&mut m, low(*p), -at(*p).1, DVec2::ZERO)).collect();
        for t in triangulate_region(std::slice::from_ref(&rim)) {
            face(&mut m, t.map(|i| id[i as usize]));
        }
    }

    let high = (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))).map(|(i, j)| h(grid(i, j).clamp(lo, hi))).fold(0.0, f64::max);
    m.vertices.iter_mut().for_each(|v| v.edge = crate::letters::RAISED + high.min(0.09) as f32);
    m
}
