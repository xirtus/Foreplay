// SPDX-License-Identifier: MPL-2.0
//! The inside of Manufactures and Liberal Arts, 1893: steel arches, nave, galleries, floor and
//! roofs (`foreplay-polyamour::fair_manufactures_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: twenty arches besides those of the ends and corners, ribs 14 ft deep below
//! and 10 ft at the top (H. H. Bancroft, "The Book of the Fair", ch. 8); ribs about 50 ft apart,
//! the inner chord curved, on hinges (Kidder, "Building Construction and Superintendence", part
//! III); a gallery 50 ft wide round the hall and in it, thirty stairs 12 ft wide, 11 acres of
//! skylights, pile foundation (Bancroft). W. H. Jackson's "Columbia Avenue in Manufactures
//! Building" shows the inner chord falling to the floor in one curve away from the wall, upright
//! glass over the galleries, glass in the foot of the great roof, a dark boarded band with purlins
//! above it and glass over the middle.
//! ESTIMATES: sizes of posts, purlins and trusses, height of the galleries (25 ft), roofs of the
//! nave and galleries (after the outside, see `fair_court_halls`).

use crate::building_model::{Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, soft_box};
use crate::fair_court_halls::{ManufacturesSpec, sheet};
use crate::fair_court_kit::{FT, STAFF};
use crate::fair_frame::{Rings, Works, stretch};
use crate::iron_glass::{railing, v2, v3};
use crate::suspension_bridge::member;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, SQRT_2};

/// Distance of the great arches.
const BAY: f64 = 50.0 * FT;
/// Purlins and ribs lie this far under the skin of the roof.
const UNDER: f64 = 0.32;

/// Tone of floor boards, for the material.
const BOARDS: f32 = 5.0;

/// What a strip of roof is covered with.
#[derive(Clone, Copy, PartialEq)]
enum Cover {
    Tin,
    Glass,
}

struct House<'a, 'b> {
    w: Works<'a>,
    r: Rings,
    /// Places of the frames along the sides.
    at: &'b [Vec<f64>; 2],
}

impl House<'_, '_> {
    /// A line of girders round the house, `d` in at the height `y`.
    fn row(&mut self, d: f64, y: f64, depth: f64, wide: f64) {
        for k in 0..4 {
            let us = stretch(self.r.side(k).2 - d, &self.at[k % 2]);
            for u in us.windows(2) {
                self.w.girder(self.r.at(k, u[0], d, y), self.r.at(k, u[1], d, y), depth, wide);
            }
        }
    }

    /// Posts under a line, with one at every corner.
    fn posts(&mut self, d: f64, y0: f64, y1: f64, wide: f64) {
        for k in 0..4 {
            let us = stretch(self.r.side(k).2 - d, &self.at[k % 2]);
            for u in &us[..us.len() - 1] {
                self.w.post(self.r.at(k, *u, d, y0), y1, wide);
            }
        }
    }

    /// Members across every frame from `a` to `b`, both (inward, up), and on the hips.
    fn across(&mut self, a: DVec2, b: DVec2, depth: f64, wide: f64) {
        for k in 0..4 {
            let half = self.r.side(k).2;
            for &u in &self.at[k % 2] {
                let most = half - u.abs();
                let (lo, hi) = (a.x.min(b.x), a.x.max(b.x));
                if most <= lo + 0.5 {
                    continue;
                }
                let end = if most < hi { a.lerp(b, (most - a.x) / (b.x - a.x)) } else { b };
                let (p, q) = if a.x < b.x { (a, end) } else { (if most < hi { a.lerp(b, (a.x - most) / (a.x - b.x)) } else { a }, b) };
                self.w.girder(self.r.at(k, u, p.x, p.y), self.r.at(k, u, q.x, q.y), depth, wide);
            }
            self.w.girder(self.r.at(k, half - a.x, a.x, a.y), self.r.at(k, half - b.x, b.x, b.y), depth, wide);
        }
    }

    /// Roof between two lines, in panels no wider than 2.6 m for glass and 5.2 m for tin.
    fn cover(&mut self, a: DVec2, b: DVec2, what: Cover) {
        let m = &mut *self.w.m;
        m.bears = false;
        for k in 0..4 {
            let half = self.r.side(k).2;
            let (la, lb) = (half - a.x, half - b.x);
            let wide = if what == Cover::Glass { 2.6 } else { 5.2 };
            // even panels in the middle, one cut on the hip at each end
            let short = la.min(lb).max(0.0);
            let n = (2.0 * short / wide).round().max(1.0) as usize;
            let mut us: Vec<(f64, f64)> = (0..=n).map(|i| { let u = -short + 2.0 * short * i as f64 / n as f64; (u, u) }).collect();
            if (la - lb).abs() > 0.05 {
                us.insert(0, (-la, -lb));
                us.push((la, lb));
            }
            for w in us.windows(2) {
                let p = [self.r.at(k, w[0].0, a.x, a.y), self.r.at(k, w[1].0, a.x, a.y)];
                let q = [self.r.at(k, w[0].1, b.x, b.y), self.r.at(k, w[1].1, b.x, b.y)];
                // from the low edge to the high one, so that the outside is up
                let (p, q) = if a.x < b.x { (p, q) } else { ([p[1], p[0]], [q[1], q[0]]) };
                match what {
                    Cover::Tin => {
                        m.tint = 0.0;
                        m.once(sheet(&p, &q, 0.035), Stuff::Zinc);
                    }
                    Cover::Glass => {
                        m.tint = 0.0;
                        m.once(sheet(&p, &q, 0.008), Stuff::Glass);
                        let mut bars = PieceMesh::default();
                        for i in 0..4 {
                            let t = f64::from(i) / 4.0;
                            let (s, e) = (p[0].lerp(p[1], t), q[0].lerp(q[1], t));
                            if s.distance(e) > 0.2 {
                                join(&mut bars, &member(s - DVec3::Y * 0.05, e - DVec3::Y * 0.05, 0.045, 0.09, DVec3::Y));
                            }
                        }
                        m.once(bars, Stuff::Steel);
                    }
                }
            }
        }
        m.bears = true;
        m.tint = 0.0;
    }
}

/// Upper edge of the great roof as (inward, up), from its foot to the walk on the ridge: a
/// shallow curve that leaves the wall at 57 degrees and reaches the ridge at 17, after the
/// photographs from the Casino and the west.
fn great_roof(s: &ManufacturesSpec) -> Vec<DVec2> {
    let (g, f) = (s.width / 787.0, s.cornice / 52.0);
    let foot = v2(202.4 * g, 107.0 * f);
    let size = v2(368.0 * g, s.roof) - foot;
    let steps = 9;
    let (steep, flat) = (57f64.to_radians(), 17f64.to_radians());
    let on = |i: i32| {
        let t = steep + (flat - steep) * f64::from(i) / f64::from(steps);
        v2(steep.sin() - t.sin(), t.cos() - steep.cos())
    };
    (0..=steps).map(|i| foot + on(i) / on(steps) * size).collect()
}

/// Inner chord of a great arch across from every point of the outer one: one curve from the pin
/// at the floor to the crown, so the rib is deepest where the roof meets the wall.
fn inner_chord(outer: &[DVec2], crown: f64) -> Vec<DVec2> {
    let last = outer.len() - 1;
    let (a, d) = (outer[0] + v2(1.2, 0.0), outer[last] - DVec2::Y * crown);
    let (run, rise) = (d.x - a.x, d.y - a.y);
    let (b, c) = (a + v2(0.0, rise * 0.54), v2(a.x + run * 0.32, a.y + rise * 0.955));
    let curve: Vec<DVec2> = (0..=600)
        .map(|i| {
            let t = f64::from(i) / 600.0;
            let e = 1.0 - t;
            a * e * e * e + b * 3.0 * e * e * t + c * 3.0 * e * t * t + d * t * t * t
        })
        .collect();
    let mut from = 0;
    (0..=last)
        .map(|i| {
            if i == 0 {
                return a;
            }
            if i == last {
                return d;
            }
            let along = (outer[i + 1] - outer[i - 1]).normalize();
            let off = |p: DVec2| (p - outer[i]).dot(along).abs();
            from = (from..=600).min_by(|&p, &q| off(curve[p]).total_cmp(&off(curve[q]))).unwrap_or(from);
            curve[from]
        })
        .collect()
}

/// Builds everything behind the fronts. Heights and distances of the roofs follow the outside.
pub(crate) fn inside(m: &mut crate::building_model::BuildingModel, s: &ManufacturesSpec) {
    let (g, f) = (s.width / 787.0, s.cornice / 52.0);
    let (hx, hz) = (s.width * 0.5, s.depth * 0.5);
    let (ft, up) = (|v: f64| v * g, |v: f64| v * f);
    let roof = great_roof(s);
    let top = roof[roof.len() - 1];
    // frames: the great arches stand between the two hips of the ridge, jack ribs beyond them
    let lz = hz - top.x;
    let n = (2.0 * lz / BAY).round().max(1.0);
    let bay = 2.0 * lz / n;
    let mut long: Vec<f64> = (0..=n as usize).map(|i| -lz + bay * i as f64).collect();
    let more = ((hz - lz - ft(8.0)) / bay).floor() as usize;
    for i in 1..=more {
        long.push(lz + bay * i as f64);
        long.push(-lz - bay * i as f64);
    }
    long.sort_by(f64::total_cmp);
    let k = ((hx - ft(8.0)) / BAY).floor() as i32;
    let short: Vec<f64> = (-k..=k).map(|i| BAY * f64::from(i)).collect();
    let at = [short, long];
    let mut h = House { w: Works::new(m), r: Rings { half: v2(hx, hz) }, at: &at };

    // ---- floor: boards on piles, in fields of 7.6 m ----
    let size = v2(2.0 * hx / (2.0 * hx / 7.6).round(), 2.0 * hz / (2.0 * hz / 7.6).round());
    let fields = (v2(2.0 * hx, 2.0 * hz) / size).round();
    h.w.m.tint = BOARDS;
    for i in 0..fields.x as i32 {
        for j in 0..fields.y as i32 {
            let c = (v2(f64::from(i), f64::from(j)) + 0.5) * size - v2(hx, hz);
            h.w.slab(v3(c.x, 0.26, c.y), 0.0, size, 0.3, Stuff::Timber);
        }
    }

    h.w.m.tint = 0.0;

    // ---- posts, galleries, trusses ----
    let floor2 = up(25.0);
    let (d1, d2, d3, d4) = (ft(7.4), ft(48.0), ft(151.5), ft(201.0));
    h.posts(d1, 0.0, up(50.6), 0.36);
    h.posts(d2, 0.0, up(75.0), 0.45);
    h.posts(d3, 0.0, up(79.4), 0.45);
    h.posts(d4, 0.0, up(107.0), 0.45);
    for (a, b) in [(d1, d2), (d3, d4)] {
        let y = floor2 - 0.10;
        h.w.m.tint = 0.0;
        for d in [a, (a + b) * 0.5, b] {
            h.row(d, y, 0.7, 0.22);
        }
        h.across(v2(a, y), v2(b, y), 0.9, 0.26);
        // boards in fields of a quarter bay by half the gallery
        h.w.m.tint = BOARDS;
        for k in 0..4 {
            let half = h.r.side(k).2 - b;
            let n = (2.0 * half / 7.6).round().max(1.0);
            let yaw = FRAC_PI_2 * k as f64;
            for i in 0..n as usize {
                let u = -half + 2.0 * half * (i as f64 + 0.5) / n;
                for j in 0..2 {
                    let d = a + (b - a) * (f64::from(j) + 0.5) * 0.5;
                    h.w.slab(h.r.at(k, u, d, floor2), yaw, v2(2.0 * half / n, (b - a) * 0.5), 0.10, Stuff::Timber);
                }
            }
            // the square at the corner
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let q = |v: i32| (b - a) * (f64::from(v) + 0.5) * 0.5;
                h.w.slab(h.r.at(k, half + q(i), b - q(j), floor2), yaw, DVec2::splat((b - a) * 0.5), 0.10, Stuff::Timber);
            }
        }
    }
    h.w.m.tint = 0.0;
    // gallery roof, trusses of the nave with their purlins, roof of the inner gallery
    let u = UNDER;
    let gallery = [v2(ft(3.4), up(51.0)), v2(ft(47.0), up(56.0))];
    let nave = [v2(ft(43.0), up(75.0)), v2(ft(72.0), up(90.0)), v2(ft(100.0), up(98.0)), v2(ft(153.0), up(80.0))];
    let lean = [v2(ft(150.0), up(80.0)), v2(ft(204.0), up(84.0))];
    let on = |a: DVec2, b: DVec2, d: f64| v2(d, a.y + (b.y - a.y) * (d - a.x) / (b.x - a.x) - u);
    for (a, b, from, to) in [(gallery[0], gallery[1], d1, d2), (lean[0], lean[1], d3, d4)] {
        h.across(on(a, b, from), on(a, b, to), 1.0, 0.26);
        for t in [0.0, 0.34, 0.67, 1.0] {
            let p = on(a, b, from + (to - from) * t);
            h.row(p.x, p.y, 0.6, 0.2);
        }
    }
    let n0 = on(nave[0], nave[1], d2);
    let n3 = on(nave[2], nave[3], d3);
    let line = [n0, nave[1] - DVec2::Y * u, nave[2] - DVec2::Y * u, n3];
    for w in line.windows(2) {
        h.across(w[0], w[1], 1.7, 0.3);
    }
    // tie between the feet of a truss
    h.across(v2(d2, up(73.0)), v2(d3, up(73.0)), 0.8, 0.24);
    for w in line.windows(2) {
        let n = if w[1].x < w[0].x + ft(35.0) { 2 } else { 4 };
        for i in 0..n {
            let p = w[0].lerp(w[1], f64::from(i) / f64::from(n));
            h.row(p.x, p.y, 0.6, 0.2);
        }
    }
    h.row(n3.x, n3.y, 0.6, 0.2);

    // ---- great arches ----
    // the outer chord stands beside the wall of the hall, then follows the roof
    let normal = |i: usize| {
        let t = (roof[(i + 1).min(roof.len() - 1)] - roof[i.saturating_sub(1)]).normalize();
        v2(t.y, -t.x)
    };
    let foot = roof[0].x + 1.35;
    let mut outer: Vec<DVec2> = (0..6).map(|i| v2(foot - 0.6 * (f64::from(i) / 6.0).powi(2), 0.25 + (roof[0].y - 0.9) * f64::from(i) / 6.0)).collect();
    outer.extend((0..roof.len()).map(|i| if i == 0 { v2(roof[0].x + 0.55, roof[0].y - u) } else { roof[i] + normal(i) * u }));
    let ridge = hx.min(hz);
    outer.push(v2(ridge, top.y - u + 0.05));
    let inner = inner_chord(&outer, 10.0 * FT * g);
    let wider = |c: &[DVec2]| -> Vec<DVec2> { c.iter().map(|p| v2(p.x * SQRT_2, p.y)).collect() };
    let hip = [wider(&outer), wider(&inner)];
    for k in 0..4 {
        let half = h.r.side(k).2;
        let [inward, diagonal] = h.r.inward(k);
        for &u in &at[k % 2] {
            let reach = (half - u.abs()).min(if k % 2 == 0 { top.x } else { ridge });
            if reach > foot + 1.0 {
                h.w.slab(h.r.at(k, u, foot + 0.6, 0.36), FRAC_PI_2 * k as f64, v2(1.3, 2.4), 0.36, Stuff::Granite);
                h.w.rib(h.r.at(k, u, 0.0, 0.0), inward, [&outer, &inner], 0.75, reach);
            }
        }
        h.w.slab(h.r.at(k, half - foot - 0.4, foot + 0.4, 0.36), FRAC_PI_2 * (k as f64 + 0.5), v2(1.5, 2.8), 0.36, Stuff::Granite);
        h.w.rib(h.r.at(k, half, 0.0, 0.0), diagonal, [&hip[0], &hip[1]], 0.9, top.x * SQRT_2);
    }
    for p in &outer[6..6 + roof.len()] {
        h.row(p.x, p.y, 0.9, 0.24);
    }
    // lighter purlins between
    for w in outer[6..6 + roof.len()].windows(2) {
        let p = w[0].lerp(w[1], 0.5);
        h.row(p.x, p.y, 0.45, 0.18);
    }

    // ---- roofs ----
    h.cover(gallery[0], gallery[1], Cover::Tin);
    h.cover(nave[0], nave[1], Cover::Glass);
    h.cover(nave[1], nave[2], Cover::Tin);
    h.cover(nave[3], nave[2], Cover::Tin);
    h.cover(lean[0], lean[1], Cover::Tin);
    for (i, w) in roof.windows(2).enumerate() {
        h.cover(w[0], w[1], if i < 2 || i >= 6 { Cover::Glass } else { Cover::Tin });
    }

    // ---- walk on the ridge with its lantern ----
    let (lx, lz) = ((hx - top.x + 1.0).max(3.0), hz - top.x + 1.0);
    let n = (2.0 * lz / 7.6).round().max(2.0);
    let w = 2.0 * lz / n;
    let m = &mut *h.w.m;
    m.bears = false;
    let wide = 5;
    let part = 2.0 * (lx + 0.6) / f64::from(wide);
    let post = m.shape(soft_box(v3(-0.35, -0.6, -0.25), v3(0.35, up(3.4), 0.25), 0.01), STAFF);
    let cap = m.shape(soft_box(v3(-part * 0.5, up(3.4), -w * 0.5), v3(part * 0.5, up(3.4) + 0.06, w * 0.5), 0.01), Stuff::Glass);
    let bar = m.shape(soft_box(v3(-part * 0.5, up(3.4) - 0.24, -0.06), v3(part * 0.5, up(3.4), 0.06), 0.01), Stuff::Steel);
    let gutter = m.shape(soft_box(v3(-0.35, up(3.4), -w * 0.5), v3(0.35, up(4.6), w * 0.5), 0.02), Stuff::Lead);
    let pane = m.shape(soft_box(v3(-0.01, 0.2, -w * 0.5), v3(0.01, up(3.4), w * 0.5), 0.0), Stuff::Glass);
    for i in 0..n as usize {
        let c = v3(0.0, top.y, -lz + w * (i as f64 + 0.5));
        for j in 0..wide {
            let q = c + DVec3::X * (f64::from(j) - 0.5 * f64::from(wide - 1)) * part;
            m.stand(cap, q, 0.0);
            m.stand(bar, q - DVec3::Z * w * 0.5, 0.0);
        }
        for e in [-1.0, 1.0] {
            m.stand(pane, c + DVec3::X * e * lx, 0.0);
            m.stand(post, c + v3(e * lx, 0.0, -w * 0.5), 0.0);
            m.stand(gutter, c + DVec3::X * e * (lx + 0.25), 0.0);
        }
    }
    // rails of the galleries: towards the nave, and towards the hall
    for (k, d) in (0..4).flat_map(|k| [d2 + 0.3, d3 - 0.3, d4 - 0.1].map(|d| (k, d))) {
        let r = Rings { half: v2(hx, hz) };
        let half = r.side(k).2 - d;
        railing(m, r.at(k, -half, d, floor2), r.at(k, half, d, floor2), 1.1);
    }
    let ring = |d: f64| vec![v2(-hx + d, -hz + d), v2(hx - d, -hz + d), v2(hx - d, hz - d), v2(-hx + d, hz - d)];
    let back = |d: f64| { let mut v = ring(d); v.reverse(); v };
    m.storeys = vec![
        Storey { outline: ring(d1), holes: vec![], elevation: 0.0, height: floor2 },
        Storey { outline: ring(d1), holes: vec![back(d2), ring(d3), back(d4)], elevation: floor2, height: s.roof - floor2 },
    ];
}
