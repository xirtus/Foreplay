// SPDX-License-Identifier: MPL-2.0
//! Paving to drape over the ground: a round square of wedge stones with a sun of green stone, a
//! straight lane in the same stones, and the white village's crooked flags in thick limewash,
//! as a round square or as one tread of a stepped lane. The walked surface is height 0.

use crate::boat::{Gear, bar};
use crate::church::{GREEN, PALE, SEEN};
use crate::house::face_marked;
use crate::quay::{edging, field, slab, stone};
use crate::sculpt::{v2, v3};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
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

/// Crooked grey flags over the box `lo` to `hi`, cut to what `keep` leaves of each corner.
fn crooked(g: &mut Gear, lo: DVec2, hi: DVec2, keep: &dyn Fn(DVec2) -> Option<DVec2>) {
    let salt = g.r.seed();
    let shake = |i: i32, k: i32| {
        let mut r = Rng::new(salt ^ ((i as u64) << 20 ^ (k as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        v2(r.pm(0.105), r.pm(0.085))
    };
    let (sx, sz) = (0.27, 0.40);
    let rows = ((hi.y - lo.y) / sz).ceil() as i32;
    let cols = ((hi.x - lo.x) / sx).ceil() as i32;
    // each stone spans two steps across, and touches corners of the rows before and behind it
    let at = |i: i32, k: i32| lo + v2(f64::from(i) * sx, f64::from(k) * sz) + shake(i, k);
    for k in -1..=rows {
        let first = if k.rem_euclid(2) == 0 { -2 } else { -1 };
        let mut i = first;
        while i <= cols {
            let ring = [at(i, k), at(i + 1, k), at(i + 2, k), at(i + 2, k + 1), at(i + 1, k + 1), at(i, k + 1)];
            i += 2;
            let mid = ring.iter().sum::<DVec2>() / 6.0;
            if keep(mid).is_none_or(|q| q.distance(mid) > 0.10) {
                continue;
            }
            let gap = g.r.span(0.013, 0.023);
            let mut p: Vec<DVec2> = Vec::new();
            for q in ring {
                let q = q + (mid - q).normalize() * gap * 1.3;
                let q = keep(q).unwrap_or(mid);
                if p.last().is_none_or(|l| l.distance(q) > 0.03) {
                    p.push(q);
                }
            }
            let area = (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>().abs() * 0.5;
            if p.len() < 3 || area < 0.02 {
                continue;
            }
            let tilt = v2(g.r.pm(0.007), g.r.pm(0.007));
            let mut m = PieceMesh::default();
            slab(&mut m, &p, &|q| 0.004 + (q - mid).dot(tilt), 0.012);
            g.put(m, Stuff::Granite, 0.0);
        }
    }
}

/// The white village's square.
#[must_use]
pub fn white_square(radius: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xc1c1) };
    crooked(&mut g, DVec2::splat(-radius), DVec2::splat(radius), &|q| { let l = q.length(); if l > radius + 0.5 { None } else { Some(q * ((radius - 0.12) / l).min(1.0)) } });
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
    crooked(&mut g, lo, hi, &|q| Some(q.clamp(lo + 0.008, hi - 0.008)));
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
            if s.stuff != Stuff::Stucco && s.hi.y - s.lo.y < 0.05 {
                let up: f32 = s.lods[0].mesh.vertices.iter().map(|v| v.normal[1]).sum();
                assert!(up > 0.0);
            }
        }
    }

    #[test]
    fn paving_is_whole_and_flat_enough_to_walk_on() {
        walkable(&sun_square(15.8, 3.0, 1), 60_000, 0.05);
        walkable(&lane(20.0, 5.2, 1), 9_000, 0.05);
        walkable(&white_square(7.0, 1), 30_000, 0.05);
        for seed in 0..5 {
            walkable(&tread(0.88, 3.0, 0.4, seed), 1_500, 0.03);
        }
    }
}
