// SPDX-License-Identifier: MPL-2.0
//! Paving to drape over the ground: a round square of wedge stones with a sun of green stone, a
//! straight lane in the same stones, and the white village's crooked flags of split stone in thick limewash,
//! as a round square or as one tread of a stepped lane. The walked surface is height 0.

use crate::boat::{Gear, bar};
use crate::church::{GREEN, PALE, SEEN};
use crate::house::face_marked;
use crate::quay::{edging, field, slab, stone};
use crate::sculpt::{v2, v3};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::TAU;

/// Tint of limewash, as on the houses.
const LIME: f32 = crate::chapel::WHITE;

/// A stone of a ring between two radii and two angles.
fn wedge(g: &mut Gear, r: [f64; 2], a: [f64; 2], stuff: Stuff) {
    let h = 0.0045;
    let turn = [h / r[0], h / r[1]];
    let n = (((a[1] - a[0]) * r[1]) / 0.55).ceil().max(1.0) as i32;
    let jog = [0, 1, 2, 3].map(|_| g.r.pm(0.0035));
    let p = |rr: f64, a: f64| v2(a.sin(), a.cos()) * rr;
    let mut line: Vec<DVec2> = (0..=n).map(|i| { let t = f64::from(i) / f64::from(n); p(r[0] + h + jog[0], a[0] + turn[0] + (a[1] - a[0] - 2.0 * turn[0]) * t) }).collect();
    line.extend((0..=n).rev().map(|i| { let t = f64::from(i) / f64::from(n); p(r[1] - h + jog[1], a[0] + turn[1] + (a[1] - a[0] - 2.0 * turn[1]) * t) }));
    let mid = p((r[0] + r[1]) * 0.5, (a[0] + a[1]) * 0.5);
    let (tilt, sink) = (v2(g.r.pm(0.005), g.r.pm(0.005)), -g.r.next() * 0.004);
    let wear = g.r.span(0.007, 0.015);
    let mut m = PieceMesh::default();
    slab(&mut m, &line, &|q| sink + (q - mid).dot(tilt), wear);
    g.put(m, stuff, 0.0);
}

/// Sand under the stones, or lime between them, in cells of half a metre.
fn bed(g: &mut Gear, lo: DVec2, hi: DVec2, y: f64, stuff: Stuff, tint: f32) {
    let n = ((hi - lo) / 0.5).ceil();
    let step = (hi - lo) / n;
    let mut m = PieceMesh::default();
    for i in 0..n.x as i32 {
        for k in 0..n.y as i32 {
            let a = lo + step * v2(f64::from(i), f64::from(k));
            let q = [a, a + step * DVec2::Y, a + step, a + step * DVec2::X];
            face_marked(&mut m, &q.map(|p| v3(p.x, y, p.y)), SEEN);
        }
    }
    g.put(m, stuff, tint);
}

/// The same for a round square.
fn round_bed(g: &mut Gear, radius: f64, y: f64, stuff: Stuff, tint: f32) {
    let (rings, n) = ((radius / 0.6).ceil() as i32, 48);
    let p = |i: i32, k: i32| { let (r, a) = (radius * f64::from(i) / f64::from(rings), TAU * f64::from(k) / f64::from(n)); v3(a.sin() * r, y, a.cos() * r) };
    let mut m = PieceMesh::default();
    for i in 0..rings {
        for k in 0..n {
            let q = [p(i, k), p(i + 1, k), p(i + 1, k + 1), p(i, k + 1)];
            face_marked(&mut m, &q[usize::from(i == 0)..], SEEN);
        }
    }
    g.put(m, stuff, tint);
}

/// A round square; what stands in its middle covers everything within `inner`.
#[must_use]
pub fn sun_square(radius: f64, inner: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x5a5a) };
    let edge = radius - 0.30;
    // rays of green stone from ring to ring, twice as many further out
    let rings: Vec<f64> = { let n = ((edge - inner) / 3.4).round().max(1.0); (0..=n as i32).map(|k| inner + (edge - inner) * f64::from(k) / n).collect() };
    let band = 0.17;
    for (k, w) in rings.windows(2).enumerate() {
        let rays = if k == 0 { 8 } else { 16 };
        let (r0, r1) = (w[0] + band, w[1]);
        // the green ring
        let n = (TAU * w[0] / 0.6).round();
        for i in 0..n as i32 {
            wedge(&mut g, [w[0], r0], [TAU * f64::from(i) / n, TAU * f64::from(i + 1) / n], GREEN);
        }
        let rows = ((r1 - r0) / 0.50).round().max(1.0);
        for i in 0..rows as i32 {
            let r = [f64::from(i), f64::from(i + 1)].map(|i| r0 + (r1 - r0) * i / rows);
            for ray in 0..rays {
                let turn = TAU / f64::from(rays);
                let (from, half) = (turn * f64::from(ray), band * 0.5 / r[0]);
                wedge(&mut g, r, [from - half, from + half], GREEN);
                let (a, b) = (from + half, from + turn - half);
                let n = ((b - a) * r[1] / 0.72).round().max(1.0);
                // odd rows break the joints of the even ones
                let mut cuts = vec![a];
                let shift = if i % 2 == 0 { 0.0 } else { 0.5 };
                cuts.extend((1..=n as i32).map(|j| (f64::from(j) - shift) / n).filter(|t| *t > 0.02 && *t < 0.98).map(|t| a + (b - a) * (t + g.r.pm(0.12 / n))));
                cuts.push(b);
                for c in cuts.windows(2) {
                    wedge(&mut g, r, [c[0], c[1]], PALE);
                }
            }
        }
    }
    let n = (TAU * radius / 1.0).round();
    for i in 0..n as i32 {
        // the kerb stands a little proud
        let a = [f64::from(i), f64::from(i + 1)].map(|i| TAU * i / n);
        let lift = 0.035 + g.r.pm(0.003);
        let rows: Vec<Vec<DVec3>> = [a[0] + 0.004 / radius, a[1] - 0.004 / radius].iter().map(|a| { let o = v3(a.sin(), 0.0, a.cos()); vec![o * edge - DVec3::Y * 0.1, o * radius - DVec3::Y * 0.22, o * radius + DVec3::Y * (lift - 0.02), o * (radius - 0.02) + DVec3::Y * lift, o * (edge + 0.02) + DVec3::Y * lift, o * edge + DVec3::Y * (lift - 0.02)] }).collect();
        g.put(bar(&rows), PALE, 0.0);
    }
    round_bed(&mut g, radius - 0.25, -0.014, Stuff::Granite, 0.0);
    m
}

/// A straight lane along +z from 0 in the stones of the square.
#[must_use]
pub fn lane(long: f64, wide: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x1a9e) };
    let half = wide * 0.5;
    let (kerb, band) = (0.24, 0.17);
    // built along x, then turned
    for e in [-1.0, 1.0] {
        let p = [v2(half - kerb, -0.2), v2(half, -0.2), v2(half, 0.015), v2(half - 0.02, 0.035), v2(half - kerb + 0.02, 0.035), v2(half - kerb, 0.015)].map(|q| v2(q.x * e, q.y));
        edging(&mut g, [0.0, long], &p, PALE);
    }
    let n = (long / 4.2).round().max(1.0);
    let (lo, hi) = (-half + kerb, half - kerb);
    for k in 0..n as i32 {
        let x = [f64::from(k), f64::from(k + 1)].map(|k| long * k / n);
        for i in 0..8 {
            let z = [f64::from(i), f64::from(i + 1)].map(|i| lo + (hi - lo) * i / 8.0);
            stone(&mut g, [x[0], x[0] + band], z, GREEN);
        }
        field(&mut g, [x[0] + band, x[1]], [lo, hi]);
    }
    bed(&mut g, v2(0.0, lo), v2(long, hi), -0.014, Stuff::Granite, 0.0);
    for p in &mut m.pieces {
        // (x, z) to (-z, x)
        let c = p.m;
        p.m[0] = c[2].map(|v| -v);
        p.m[2] = c[0];
    }
    m
}

/// An edge that the flags stop at: a way out, and how far they go that way.
type Limit = (DVec2, f64);

/// What is left of `poly` on the near side of `limit`.
fn clip(poly: &[DVec2], (out, far): Limit) -> Vec<DVec2> {
    let mut left = Vec::with_capacity(poly.len() + 1);
    for (i, a) in poly.iter().enumerate() {
        let b = poly[(i + 1) % poly.len()];
        let (da, db) = (a.dot(out) - far, b.dot(out) - far);
        if da <= 0.0 {
            left.push(*a);
        }
        if (da < 0.0) != (db < 0.0) && (da - db).abs() > 1e-12 {
            left.push(*a + (b - *a) * (da / (da - db)));
        }
    }
    left
}

/// How far the lime stands over the walked surface: brushed on, never even.
fn lump(q: DVec2) -> f64 {
    0.0035 + 0.0012 * (q.x * 23.0 + 1.7 * (q.y * 11.0).sin()).sin() + 0.0010 * (q.y * 29.0 + 1.3 * (q.x * 17.0).sin()).sin()
}

/// Flags of split stone, large and small as they came, over the box `lo` to `hi` where `limits`
/// lets them. Lime is brushed over all joints and a little way onto the stones.
fn crooked(g: &mut Gear, lo: DVec2, hi: DVec2, limits: &dyn Fn(DVec2) -> Vec<Limit>) {
    // a place for each stone, the larger ones first
    let mut sites: Vec<(DVec2, f64)> = Vec::new();
    let tries = ((hi - lo).element_product() * 90.0) as usize;
    for i in 0..tries {
        let late = i as f64 / tries as f64;
        let r = g.r.span(0.15, 0.20) + 0.17 * (1.0 - late).powi(3) * g.r.next();
        let at = v2(g.r.span(lo.x, hi.x), g.r.span(lo.y, hi.y));
        if limits(at).iter().all(|(out, far)| at.dot(*out) < far - 0.6 * r) && sites.iter().all(|(q, o)| q.distance(at) > 0.92 * (r + o)) {
            sites.push((at, r));
        }
    }
    let mut lime = PieceMesh::default();
    for (i, (at, r)) in sites.iter().enumerate() {
        let mut cell: Vec<DVec2> = [v2(-1.0, -1.0), v2(1.0, -1.0), v2(1.0, 1.0), v2(-1.0, 1.0)].map(|c| *at + c).to_vec();
        for limit in limits(*at) {
            cell = clip(&cell, limit);
        }
        for (k, (q, o)) in sites.iter().enumerate() {
            let away = *q - *at;
            let d = away.length();
            if k != i && d < 2.0 {
                let out = away / d;
                cell = clip(&cell, (out, at.dot(out) + (d * d + r * r - o * o) / (2.0 * d)));
            }
        }
        cell.dedup_by(|a, b| a.distance(*b) < 0.012);
        if cell.len() < 3 {
            continue;
        }
        // round it with a point every span
        let n = cell.len();
        let mut rim: Vec<DVec2> = Vec::new();
        let mut inner: Vec<DVec2> = Vec::new();
        let mid = cell.iter().sum::<DVec2>() / n as f64;
        let brush = g.r.span(0.013, 0.021);
        for c in 0..n {
            let (a, b, z) = (cell[c], cell[(c + 1) % n], cell[(c + n - 1) % n]);
            let side = |a: DVec2, b: DVec2| { let s = (b - a).perp().normalize_or_zero(); if s.dot(mid - a) < 0.0 { -s } else { s } };
            let (now, before) = (side(a, b), side(z, a));
            // corners of split stone are broken off
            let miter = (now + before) / (1.0 + now.dot(before)).max(0.35);
            rim.push(a);
            inner.push(a + miter * brush + (mid - a).normalize_or_zero() * g.r.span(0.008, 0.034));
            let steps = ((b - a).length() / 0.17).round().max(1.0) as i32;
            for k in 1..steps {
                let q = a.lerp(b, f64::from(k) / f64::from(steps));
                rim.push(q);
                inner.push(q + now * (brush + g.r.pm(0.009)));
            }
        }
        let tilt = v2(g.r.pm(0.006), g.r.pm(0.006));
        let top = |q: DVec2| (q - mid).dot(tilt);
        let up = |m: &mut PieceMesh, q: DVec2, y: f64, n: DVec3| {
            m.vertices.push(PieceVertex { pos: v3(q.x, y, q.y).as_vec3().to_array(), normal: n.normalize().as_vec3().to_array(), uv: [q.x as f32, q.y as f32], edge: SEEN });
            m.vertices.len() as u32 - 1
        };
        let face = |m: &mut PieceMesh, t: [u32; 3]| {
            let [a, b, c] = t.map(|i| bevy_math::Vec3::from(m.vertices[i as usize].pos));
            m.indices.extend(if (b - a).cross(c - a).y > 0.0 { t } else { [t[0], t[2], t[1]] });
        };
        let flat = v3(-tilt.x, 1.0, -tilt.y);
        let mut stone = PieceMesh::default();
        up(&mut stone, mid, top(mid), flat);
        let (first, m) = (lime.vertices.len() as u32, rim.len() as u32);
        for (r, q) in rim.iter().zip(&inner) {
            up(&mut stone, *q, top(*q), flat);
            up(&mut lime, *r, lump(*r), DVec3::Y);
            let out = (*q - *r).normalize_or_zero() * 0.3;
            up(&mut lime, *q, top(*q), v3(out.x, 1.0, out.y));
        }
        for k in 0..m {
            let j = (k + 1) % m;
            face(&mut stone, [0, 1 + k, 1 + j]);
            let [a, b, c, d] = [2 * k, 2 * k + 1, 2 * j + 1, 2 * j].map(|i| first + i);
            face(&mut lime, [a, b, c]);
            face(&mut lime, [a, c, d]);
        }
        g.put(stone, Stuff::Paving, 0.0);
    }
    g.put(lime, Stuff::Plaster, 0.0);
}

/// The white village's square.
#[must_use]
pub fn white_square(radius: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xc1c1) };
    crooked(&mut g, DVec2::splat(-radius), DVec2::splat(radius), &|q| {
        // the round edge as the few straight ones that are near
        let a = q.y.atan2(q.x);
        (-4..=4).map(|k| (DVec2::from_angle(a + 0.05 * f64::from(k)), radius - 0.10)).collect()
    });
    round_bed(&mut g, radius - 0.10, -0.006, Stuff::Stucco, LIME);
    let n = 56;
    let rows: Vec<Vec<DVec3>> = (0..=n).map(|i| { let a = TAU * f64::from(i % n) / f64::from(n); let o = v3(a.sin(), 0.0, a.cos()); [(radius - 0.14, -0.1), (radius, -0.3), (radius + 0.02, -0.02), (radius - 0.03, 0.012), (radius - 0.11, 0.014)].map(|(r, y)| o * r + DVec3::Y * y).to_vec() }).collect();
    g.put(bar(&rows), Stuff::Stucco, LIME);
    m
}

/// One tread of a stepped lane, along +z from 0 to `run`: flags in lime with a white edge all
/// round that goes down `drop` to the ground. Its corners have been painted round.
#[must_use]
pub fn tread(run: f64, wide: f64, drop: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x7ead) };
    let (half, rim) = (wide * 0.5, 0.085);
    let (lo, hi) = (v2(-half + rim, rim), v2(half - rim, run - rim));
    crooked(&mut g, lo, hi, &|_| vec![(DVec2::X, hi.x), (-DVec2::X, -lo.x), (DVec2::Y, hi.y), (-DVec2::Y, -lo.y)]);
    bed(&mut g, lo - 0.01, hi + 0.01, -0.006, Stuff::Stucco, LIME);
    let k = g.r.next() * TAU;
    // the painted edge: along both ends and both sides, a little lumpy
    let edge = |a: DVec2, b: DVec2, out: DVec2| {
        let n = ((b - a).length() / 0.24).ceil().max(2.0) as i32;
        let rows: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let c = a.lerp(b, t);
                let s = (c.x + c.y * 1.7) * 6.0;
                let (h, o) = (0.003 * (s + k).sin(), 0.007 * (s * 0.7 - k).sin());
                [(-rim, 0.002), (-rim, -0.05), (0.0, -drop), (o, -0.045), (o - 0.010, -0.014), (o - 0.032, 0.003 + h)].map(|(d, y)| { let q = c + out * d; v3(q.x, y, q.y) }).to_vec()
            })
            .collect();
        bar(&rows)
    };
    for (a, b, out) in [(v2(-half, 0.0), v2(half, 0.0), -DVec2::Y), (v2(-half, run), v2(half, run), DVec2::Y), (v2(-half, 0.0), v2(-half, run), -DVec2::X), (v2(half, 0.0), v2(half, run), DVec2::X)] {
        let p = edge(a, b, out);
        g.put(p, Stuff::Stucco, LIME);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walkable(m: &BuildingModel, most: usize, lift: f64) {
        let (_, hi) = m.bounds().unwrap();
        assert!(hi.y < lift, "{hi}");
        assert!((30..most).contains(&m.triangles(0)), "{}", m.triangles(0));
        for s in &m.shapes {
            let k = &s.lods[0].mesh;
            assert!(k.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())));
        }
        // slabs look up, else they are holes
        for p in &m.pieces {
            let s = &m.shapes[p.shape as usize];
            if !matches!(s.stuff, Stuff::Stucco | Stuff::Plaster) && s.hi.y - s.lo.y < 0.05 {
                let up: f32 = s.lods[0].mesh.vertices.iter().map(|v| v.normal[1]).sum();
                assert!(up > 0.0);
            }
        }
    }

    #[test]
    fn paving_is_whole_and_flat_enough_to_walk_on() {
        walkable(&sun_square(15.8, 3.0, 1), 60_000, 0.05);
        walkable(&lane(20.0, 5.2, 1), 9_000, 0.05);
        walkable(&white_square(7.0, 1), 60_000, 0.05);
        for seed in 0..5 {
            walkable(&tread(0.88, 3.0, 0.4, seed), 1_500, 0.03);
        }
    }
}
