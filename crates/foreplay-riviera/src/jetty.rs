// SPDX-License-Identifier: MPL-2.0
//! Jetties of the harbour, timber by timber: trunks driven into the sea bed with weed up to the
//! tide line, clamped beams and braces, joists, worn boards nailed one by one, painted mooring
//! posts, cleats, ropes and a ladder. And the boathouse that stands on the widest of them.
//!
//! The deck is height 0 and starts at z = 0; the jetty runs out along +z.

use crate::boat::{COAT, Gear, WHITE, bar, coat, fish_box, net, seen};
use crate::church::{SEEN, Site, Structure};
use crate::house::{block, face_marked};
use crate::kinds::LAMP;
use crate::sculpt::{grid, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, tube};
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JettySpec {
    pub long: f64,
    pub wide: f64,
    /// Metres of its end that are as wide as `head_wide`; 0 for none.
    pub head: f64,
    pub head_wide: f64,
    /// The deck over the water.
    pub high: f64,
    /// The deepest sea bed under the deck; the trunks go on into it.
    pub deep: f64,
    pub seed: u64,
}

impl Default for JettySpec {
    fn default() -> Self {
        Self { long: 24.0, wide: 3.0, head: 0.0, head_wide: 8.4, high: 1.7, deep: 4.0, seed: 1 }
    }
}

/// Tint of timber that is always wet.
pub(crate) const WEED: f32 = 1.5;
const BOARD: f64 = 0.05;
const BLUE: usize = 1;
/// Between two rows of trunks.
const BAY: f64 = 2.9;

/// A squared timber from `a` to `b`: how wide it is along `side` and how thick across that.
pub(crate) fn beam(a: DVec3, b: DVec3, side: DVec3, size: DVec2) -> PieceMesh {
    let d = (b - a).normalize();
    let s = (side - d * side.dot(d)).normalize() * size.x * 0.5;
    let t = d.cross(s).normalize() * size.y * 0.5;
    let w = 0.86;
    // its long edges are worn round
    let ring = |p: DVec3| vec![p - s * w - t, p + s * w - t, p + s - t * w, p + s + t * w, p + s * w + t, p - s * w + t, p - s + t * w, p - s - t * w];
    bar(&[ring(a), ring(b)])
}

pub(crate) struct Jetty<'a> {
    pub(crate) g: Gear<'a>,
    pub(crate) s: JettySpec,
}

impl Jetty<'_> {
    fn neck(&self) -> f64 {
        self.s.long - self.s.head
    }
    /// Boards have sunk a little between the beams, and the whole deck is not quite level.
    fn lie(&self, z: f64) -> f64 {
        let k = self.s.seed as f64;
        -0.007 * (1.0 - (TAU * (z - 1.2) / BAY).cos()) * 0.5 + 0.005 * (z * 0.31 + k).sin() - 0.005
    }

    fn wood(&mut self) -> f32 {
        let old = self.g.r.next() > 0.09;
        (if old { self.g.r.span(0.62, 1.0) } else { self.g.r.span(0.15, 0.4) }) as f32
    }

    /// Boards across, from `z[0]` to `z[1]`, on joists at `on`.
    pub(crate) fn boards(&mut self, z: [f64; 2], half: f64, on: &[f64]) {
        let mut at = z[0] + 0.01;
        while at < z[1] - 0.05 {
            let mut wide = self.g.r.span(0.135, 0.17).min(z[1] - at);
            if z[1] - at - wide < 0.07 {
                wide = z[1] - at;
            }
            // long decks have their boards in two, meeting on a joist
            let split = if half > 2.5 || self.g.r.next() < 0.16 { Some(on[1 + self.g.r.below(on.len() - 2)]) } else { None };
            let ends = [-half - 0.05 - self.g.r.next() * 0.035, half + 0.05 + self.g.r.next() * 0.035];
            let runs = split.map_or(vec![ends], |m| vec![[ends[0], m - 0.003], [m + 0.003, ends[1]]]);
            for run in runs {
                let (mid, turn) = (at + wide * 0.5, self.g.r.pm(0.0022));
                let y = self.lie(mid) + self.g.r.pm(0.0022);
                let warp = self.g.r.pm(0.004);
                let half_w = wide * 0.5 - 0.0045 - self.g.r.next() * 0.002;
                let n = (((run[1] - run[0]) / 1.1).ceil() as usize).max(1);
                let rings: Vec<Vec<DVec3>> = (0..=n)
                    .map(|i| {
                        let t = i as f64 / n as f64;
                        let x = run[0] + (run[1] - run[0]) * t;
                        let (c, h) = (mid + turn * x, y + warp * (t - 0.5) - 0.003 * (PI * t).sin());
                        let p = |dz: f64, dy: f64| v3(x, h + dy, c + dz);
                        // hollow in the middle, where feet and rain wear it
                        vec![p(-half_w, -BOARD), p(half_w, -BOARD), p(half_w, -0.007), p(half_w - 0.009, 0.0), p(0.0, -0.0025), p(-half_w + 0.009, 0.0), p(-half_w, -0.007)]
                    })
                    .collect();
                let tint = self.wood();
                self.g.put(bar(&rings), Stuff::Timber, tint);
                let mut nails = PieceMesh::default();
                for x in on.iter().filter(|x| **x > run[0] - 0.02 && **x < run[1] + 0.02) {
                    let x = x.clamp(run[0] + 0.03, run[1] - 0.03);
                    for e in [-1.0, 1.0] {
                        let c = v3(x + self.g.r.pm(0.008), y + 0.0022, mid + turn * x + e * half_w * 0.6 + self.g.r.pm(0.006));
                        let a = self.g.r.next() * TAU;
                        face_marked(&mut nails, &(0..5).map(|k| { let a = a - TAU * f64::from(k) / 5.0; c + v3(a.cos(), 0.0, a.sin()) * 0.0065 }).collect::<Vec<_>>(), SEEN);
                    }
                }
                self.g.put(nails, Stuff::CastIron, 0.0);
            }
            at += wide;
        }
    }

    /// A trunk that stands at `x`, `z` and is cut at `top`.
    fn trunk(&mut self, x: f64, z: f64, top: f64, thick: f64) {
        let lean = v3(self.g.r.pm(0.02), 0.0, self.g.r.pm(0.02));
        let k = self.g.r.next() * TAU;
        let foot = -self.s.deep - 1.0;
        let tide = -self.s.high + 0.32;
        let at = |a: f64, y: f64, more: f64| {
            let r = thick * (1.05 - 0.05 * (y - foot) / (top - foot)) * (1.0 + 0.035 * (3.0 * a + k + y * 0.4).sin() + 0.02 * (7.0 * a - k + y).sin()) + more;
            v3(x, y, z) + lean * (y / 2.0) + v3(a.cos(), 0.0, a.sin()) * r
        };
        let n = 14;
        let shell = |lo: f64, hi: f64, rows: usize, more: f64, ragged: f64| {
            let g: Vec<Vec<DVec3>> = (0..=rows)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let a = TAU * j as f64 / n as f64;
                            let up = hi + ragged * ((a * 2.0 + k).sin() * 0.6 + (a * 5.0 - k).sin() * 0.4);
                            at(a, lo + (up - lo) * i as f64 / rows as f64, more * if i == rows { 0.0 } else { 1.0 })
                        })
                        .collect()
                })
                .collect();
            let mut m = grid(&g, true);
            // seen from outside
            let out = m.indices.chunks_exact(3).next().is_some_and(|t| {
                let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
                (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).dot((p(t[0]) - v3(x, 0.0, z)).with_y(0.0)) < 0.0
            });
            if out {
                m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
                m.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|q| -q));
            }
            m
        };
        let tint = self.g.r.span(0.45, 0.85) as f32;
        self.g.put(shell(tide - 0.3, top, 4, 0.0, 0.0), Stuff::Timber, tint);
        self.g.put(shell(foot, tide, 3, 0.014, 0.07), Stuff::Timber, WEED);
        let mut lid = PieceMesh::default();
        face_marked(&mut lid, &(0..n).rev().map(|j| at(TAU * j as f64 / n as f64, top, 0.0)).collect::<Vec<_>>(), SEEN);
        self.g.put(lid, Stuff::Timber, tint * 0.6);
        // mussels under the tide line
        for _ in 0..16 {
            let (a, y) = (self.g.r.next() * TAU, tide - 0.12 - self.g.r.next() * 0.35);
            let c = at(a, y, 0.012);
            let q = self.g.r.span(0.022, 0.036);
            self.g.put(seen(lathe(&[v2(0.0, -q), v2(q * 0.6, -q * 0.3), v2(q * 0.55, q * 0.4), v2(0.0, q)], c, 5)), Stuff::CastIron, 0.0);
        }
        if top > 0.3 {
            // a mooring post: white head with a blue ring, and rope wound round it
            let bare = |lo: f64, hi: f64, more: f64| shell(lo, hi, 1, more, 0.0);
            let mut head = bare(top - 0.36, top - 0.002, 0.004);
            join(&mut head, &seen(lathe(&[v2(thick * 1.02, top - 0.01), v2(thick * 0.94, top + 0.035), v2(thick * 0.55, top + 0.075), v2(0.0, top + 0.09)], v3(x, 0.0, z) + lean * (top / 2.0), n)));
            self.g.put(seen(head), COAT, coat(WHITE));
            self.g.put(seen(bare(top - 0.25, top - 0.13, 0.008)), COAT, coat(BLUE));
            let turns = 3 + self.g.r.below(3);
            let line: Vec<DVec3> = (0..=turns * 14).map(|i| { let t = i as f64 / 14.0; at(t * TAU, 0.16 + t * 0.027, 0.013) }).collect();
            self.g.put(seen(tube(&line, 0.0135, 6)), Stuff::Rope, 0.0);
        }
    }

    fn bolt(&mut self, at: DVec3, out: DVec3) {
        self.g.put(seen(tube(&[at, at + out * 0.018], 0.019, 6)), Stuff::CastIron, 0.0);
    }

    /// A row of trunks across, with the beams that clamp them and the braces between.
    fn bent(&mut self, z: f64, xs: &[f64], tall: &[bool]) {
        let mut thick = 0.0f64;
        for (x, tall) in xs.iter().zip(tall) {
            let t = self.g.r.span(0.145, 0.175);
            let top = if *tall { self.g.r.span(0.80, 1.02) } else { -BOARD - 0.24 };
            self.trunk(*x, z, top, t);
            thick = thick.max(t);
        }
        let (a, b) = (xs[0] - 0.34, xs[xs.len() - 1] + 0.34);
        let y = -BOARD - 0.22 - 0.12;
        for e in [-1.0, 1.0] {
            let zz = z + e * (thick + 0.035);
            let tint = self.g.r.span(0.5, 0.8) as f32;
            let droop = self.g.r.pm(0.008);
            let ends = [a + self.g.r.pm(0.04), b + self.g.r.pm(0.04)];
            self.g.put(beam(v3(ends[0], y + droop, zz), v3(ends[1], y - droop, zz), DVec3::Y, v2(0.23, 0.085)), Stuff::Timber, tint);
            for x in xs {
                for d in [-0.05, 0.05] {
                    self.bolt(v3(x + d, y + d, zz + e * 0.042), DVec3::Z * e);
                }
            }
        }
        let low = (-self.s.high - 0.15).max(-self.s.deep + 0.4);
        if y - low < 0.7 {
            return;
        }
        for (w, k) in xs.windows(2).zip(0..) {
            if k % 2 == 1 {
                continue;
            }
            for e in [-1.0, 1.0] {
                let zz = z + e * (thick + 0.028);
                let (p, q) = if e > 0.0 { (w[0], w[1]) } else { (w[1], w[0]) };
                let (hi, lo) = (v3(p, y - 0.22, zz), v3(q, low, zz));
                let cut = hi.lerp(lo, 0.78);
                let tint = self.g.r.span(0.45, 0.75) as f32;
                self.g.put(beam(hi - (lo - hi).normalize() * 0.2, cut, DVec3::Y, v2(0.15, 0.055)), Stuff::Timber, tint);
                self.g.put(beam(cut, lo + (lo - hi).normalize() * 0.2, DVec3::Y, v2(0.154, 0.059)), Stuff::Timber, WEED);
                self.bolt(hi + DVec3::Z * e * 0.027, DVec3::Z * e);
                self.bolt(lo + DVec3::Z * e * 0.027, DVec3::Z * e);
            }
        }
    }

    /// A long timber in lengths of a few metres, from `a` to `b`.
    fn run(&mut self, a: DVec3, b: DVec3, size: DVec2) {
        let n = ((b - a).length() / 5.6).ceil().max(1.0) as usize;
        for i in 0..n {
            let t = |k: usize| k as f64 / n as f64;
            let gap = (b - a).normalize() * 0.003;
            let off = DVec3::Y * self.g.r.pm(0.004);
            let tint = self.g.r.span(0.5, 0.9) as f32;
            self.g.put(beam(a.lerp(b, t(i)) + gap + off, a.lerp(b, t(i + 1)) - gap - off, DVec3::Y, size), Stuff::Timber, tint);
        }
    }

    /// A low rail along an edge on blocks, so that nothing rolls into the sea.
    fn kerb(&mut self, a: DVec3, b: DVec3) {
        let n = ((b - a).length() / 1.45).ceil().max(1.0) as usize;
        for i in 0..=n {
            let c = a.lerp(b, (i as f64 / n as f64).clamp(0.02, 0.98));
            self.g.put(block(c - v3(0.055, 0.004, 0.055), c + v3(0.055, 0.062, 0.055), 0.006), Stuff::Timber, 0.6);
        }
        self.run(a + DVec3::Y * 0.107, b + DVec3::Y * 0.107, v2(0.09, 0.11));
    }

    /// Iron cleat with a rope made fast on it, some with the rest of the rope beside it.
    fn cleat(&mut self, x: f64, z: f64) {
        let side = x.signum();
        let mut m = block(v3(x - 0.05, 0.0, z - 0.13), v3(x + 0.05, 0.016, z + 0.13), 0.005);
        for e in [-1.0, 1.0] {
            join(&mut m, &tube(&[v3(x, 0.01, z + e * 0.055), v3(x, 0.085, z + e * 0.045)], 0.02, 8));
        }
        let horn: Vec<DVec3> = (0..=8).map(|i| { let t = f64::from(i) / 4.0 - 1.0; v3(x, 0.092 + 0.022 * t * t, z + t * 0.185) }).collect();
        join(&mut m, &tube(&horn, 0.017, 8));
        self.g.put(seen(m), Stuff::CastIron, 0.0);
        if self.g.r.next() < 0.6 {
            // figure of eight over the horns
            let eight: Vec<DVec3> = (0..=48).map(|i| { let a = TAU * f64::from(i) / 24.0; v3(x + 0.045 * (2.0 * a).sin(), 0.108 + 0.012 * a.cos().abs() + f64::from(i) * 0.0004, z + 0.115 * a.sin()) }).collect();
            self.g.put(seen(tube(&eight, 0.012, 6)), Stuff::Rope, 0.0);
            let over = (x.abs() + 0.25).max(self.s.wide * 0.5 + 0.12) * side;
            let drop = [v3(x, 0.10, z), v3(x + side * 0.10, 0.03, z + 0.05), v3(over - side * 0.06, 0.02, z + 0.10), v3(over, -0.05, z + 0.11), v3(over + side * 0.01, -self.s.high - 0.3, z + 0.13)];
            self.g.put(seen(tube(&smoothed(&drop), 0.012, 6)), Stuff::Rope, 0.0);
            let size = self.g.r.span(0.20, 0.28);
            self.g.coil(v3(x - side * 0.36, 0.004, z - 0.32), size);
        }
    }

    /// From 90 cm over the deck down into the water, on the side `x` looks to.
    fn ladder(&mut self, x: f64, z: f64) {
        let side = x.signum();
        let foot = (-self.s.high - 0.9).max(-self.s.deep + 0.1);
        let out = x + side * 0.16;
        for e in [-0.24, 0.24] {
            // the rails bend over onto the deck
            let mut line = vec![v3(out, foot, z + e), v3(out, 0.55, z + e)];
            line.extend((1..=6).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 3.0; v3(out - side * 0.26 * (1.0 - a.cos()), 0.55 + 0.26 * a.sin(), z + e) }));
            line.push(v3(out - side * 0.52, 0.0, z + e));
            self.g.put(seen(tube(&line, 0.021, 8)), Stuff::Zinc, 0.0);
            self.g.put(block(v3(out - side * 0.52 - 0.06, 0.0, z + e - 0.06), v3(out - side * 0.52 + 0.06, 0.012, z + e + 0.06), 0.003), Stuff::Zinc, 0.0);
            self.g.put(beam(v3(x - side * 0.02, -0.2, z + e), v3(out, -0.2, z + e), DVec3::Y, v2(0.05, 0.03)), Stuff::CastIron, 0.0);
        }
        let mut y = foot + 0.15;
        while y < -0.02 {
            self.g.put(seen(tube(&[v3(out, y, z - 0.24), v3(out, y, z + 0.24)], 0.015, 8)), Stuff::Zinc, 0.0);
            y += 0.28;
        }
    }

    /// A post with a ring of cork and its line.
    fn buoy(&mut self, x: f64, z: f64) {
        let side = x.signum();
        self.g.put(block(v3(x - 0.05, 0.0, z - 0.05), v3(x + 0.05, 1.52, z + 0.05), 0.01), COAT, coat(WHITE));
        self.g.put(block(v3(x - 0.075, 1.52, z - 0.075), v3(x + 0.075, 1.56, z + 0.075), 0.012), COAT, coat(BLUE));
        self.g.ring(v3(x - side * 0.05, 1.08, z), -side * FRAC_PI_2);
        self.g.rope(v3(x - side * 0.10, 1.36, z - 0.12), v3(x - side * 0.10, 1.36, z + 0.12), 0.22, 0.007);
    }
}

/// A smooth line through points.
pub(crate) fn smoothed(p: &[DVec3]) -> Vec<DVec3> {
    let q = |i: i32| p[i.clamp(0, p.len() as i32 - 1) as usize];
    (0..(p.len() as i32 - 1) * 5 + 1)
        .map(|k| {
            let (i, t) = (k / 5, f64::from(k % 5) / 5.0);
            let (a, b, c, d) = (q(i - 1), q(i), q(i + 1), q(i + 2));
            0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)
        })
        .collect()
}

/// Builds the jetty.
#[must_use]
pub fn jetty(s: &JettySpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut j = Jetty { g: Gear { m: &mut m, r: Rng::new(s.seed ^ 0x7e77) }, s: *s };
    let (half, neck, wide) = (s.wide * 0.5, j.neck(), s.head_wide * 0.5);
    let joists: Vec<f64> = (0..4).map(|k| (half - 0.17) * (f64::from(k) / 1.5 - 1.0)).collect();
    let broad: Vec<f64> = (0..11).map(|k| (wide - 0.17) * (f64::from(k) / 5.0 - 1.0)).collect();
    j.boards([0.0, neck], half, &joists);
    let y = -BOARD - 0.012 - 0.105;
    for x in &joists {
        j.run(v3(*x, y, 0.0), v3(*x, y, neck), v2(0.21, 0.09));
    }
    // rows of trunks
    let n = ((neck - 1.4) / BAY).round().max(1.0) as usize;
    let last = if s.head > 0.0 { neck - 0.6 } else { neck - 0.3 };
    for k in 0..=n {
        let z = 1.2 + (last - 1.2) * k as f64 / n as f64;
        j.bent(z, &[-half - 0.24, half + 0.24], &[k % 3 == 1, k % 3 == 0]);
    }
    let end = if s.head > 0.0 { wide } else { half };
    if s.head > 0.0 {
        j.boards([neck, s.long], wide, &broad);
        for x in &broad {
            j.run(v3(*x, y, neck), v3(*x, y, s.long), v2(0.21, 0.09));
        }
        let rows = (s.head / BAY).round().max(1.0) as usize;
        for k in 0..=rows {
            let z = neck + 0.35 + (s.head - 0.7) * k as f64 / rows as f64;
            j.bent(z, &[-wide - 0.24, -1.45, 1.45, wide + 0.24], &[k % 2 == 0, false, false, k % 2 == 1]);
        }
        for e in [-1.0, 1.0] {
            j.run(v3(e * (wide + 0.03), -0.17, neck), v3(e * (wide + 0.03), -0.17, s.long), v2(0.24, 0.05));
            j.kerb(v3(e * (wide - 0.09), 0.0, neck + 0.2), v3(e * (wide - 0.09), 0.0, if e > 0.0 { s.long - 2.5 } else { s.long - 0.5 }));
        }
    }
    for e in [-1.0, 1.0] {
        j.run(v3(e * (half + 0.03), -0.17, 0.0), v3(e * (half + 0.03), -0.17, neck), v2(0.24, 0.05));
    }
    j.run(v3(-end, -0.17, s.long + 0.03), v3(end, -0.17, s.long + 0.03), v2(0.24, 0.05));
    let mut z = 3.0;
    let mut side = 1.0;
    while z < neck - 1.0 {
        j.cleat(side * (half - 0.22), z + 0.3);
        z += 3.4;
        side = -side;
    }
    if s.head > 0.0 {
        for z in [neck + 1.6, neck + s.head * 0.5] {
            j.cleat(-wide + 0.35, z);
        }
    }
    j.ladder(end + 0.05, s.long - 1.6);
    j.buoy(half - 0.09, if s.head > 0.0 { neck - 1.6 } else { s.long - 3.1 });
    // what the fishermen left
    if neck > 12.0 {
        let z = neck * j.g.r.span(0.55, 0.65);
        let x = half - 0.55;
        let turn = j.g.r.pm(0.15);
        for k in 0..j.g.r.below(3) + 1 {
            fish_box(&mut j.g, v3(x, 0.29 * k as f64, z), FRAC_PI_2 + turn * (1.0 + k as f64));
        }
        net(&mut j.g, v3(x - 0.05, 0.0, z + 0.95), 0.52, 0.34);
    }
    m
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoathouseSpec {
    pub wide: f64,
    pub deep: f64,
    pub high: f64,
    /// Colour of its boards and of its doors, among the boat paints.
    pub paint: [usize; 2],
    pub seed: u64,
}

impl Default for BoathouseSpec {
    fn default() -> Self {
        Self { wide: 4.6, deep: 6.6, high: 2.75, paint: [8, 1], seed: 1 }
    }
}

const PITCH: f64 = 0.66;

/// A wall of upright boards with a batten over every seam: from `a` to `b`, the open part of
/// each height at `u`, the top at `u`, painted.
pub(crate) struct Boards<'a> {
    pub(crate) a: DVec3,
    pub(crate) b: DVec3,
    pub(crate) top: &'a dyn Fn(f64) -> f64,
    pub(crate) gap: &'a dyn Fn(f64) -> Option<[f64; 2]>,
    pub(crate) paint: usize,
}

/// An upright board between two lines `u`, from `lo` to `hi` at either edge, `z` thick.
pub(crate) fn slat(c: &dyn Fn(f64, f64, f64) -> DVec3, u: [f64; 2], lo: [f64; 2], hi: [f64; 2], z: [f64; 2]) -> PieceMesh {
    bar(&z.map(|z| vec![c(u[0], lo[0], z), c(u[1], lo[1], z), c(u[1], hi[1], z), c(u[0], hi[0], z)]))
}

pub(crate) fn wall(y: &mut Site, w: &Boards) {
    let along = (w.b - w.a).normalize();
    let out = along.cross(DVec3::Y);
    let c = |u: f64, h: f64, z: f64| w.a + along * u + DVec3::Y * h + out * z;
    let long = (w.b - w.a).length();
    let n = (long / 0.185).round() as usize;
    let mut edges: Vec<f64> = (0..=n).map(|k| long * k as f64 / n as f64).collect();
    for e in &mut edges[1..n] {
        *e += y.r.pm(0.012);
    }
    for (k, u) in edges.windows(2).enumerate() {
        let mid = (u[0] + u[1]) * 0.5;
        let lift = y.r.pm(0.004);
        // paint has weathered off a few of them
        let bare = y.r.next() < 0.07;
        y.m.tint = if bare { y.r.span(0.7, 1.0) as f32 } else { coat(w.paint) };
        let stuff = if bare { Stuff::Timber } else { COAT };
        let tops = [(w.top)(u[0]), (w.top)(u[1])];
        let parts = match (w.gap)(mid) {
            Some(g) => vec![([0.03; 2], [g[0]; 2]), ([g[1]; 2], tops)],
            None => vec![([0.03; 2], tops)],
        };
        for (lo, hi) in parts {
            if hi[0].min(hi[1]) - lo[0] > 0.02 {
                y.m.once(slat(&c, [u[0] + 0.002, u[1] - 0.002], lo, hi, [-0.03, lift]), stuff);
            }
        }
        if k > 0 {
            let q = [u[0] - 0.024, u[0] + 0.024];
            let tops = q.map(|u| (w.top)(u));
            let parts = match (w.gap)(u[0]) {
                Some(g) => vec![([0.03; 2], [g[0]; 2]), ([g[1]; 2], tops)],
                None => vec![([0.03; 2], tops)],
            };
            y.m.tint = coat(w.paint);
            for (lo, hi) in parts {
                if hi[0].min(hi[1]) - lo[0] > 0.02 {
                    y.m.once(slat(&c, q, lo, hi, [0.0, 0.022]), COAT);
                }
            }
        }
    }
    y.m.tint = 0.0;
}

/// The boathouse, its great doors towards +z, on the boards of a jetty.
#[must_use]
pub fn boathouse(s: &BoathouseSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0xb0a7, false);
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let peak = s.high + hw * PITCH;
    let white = coat(WHITE);
    let put = |y: &mut Site, m: PieceMesh, stuff: Stuff, tint: f32| {
        y.m.tint = tint;
        y.m.once(m, stuff);
        y.m.tint = 0.0;
    };
    // the great doorway has a flat arch
    let (door, spring, rise) = (1.42, 2.05, 0.42);
    let arch = |x: f64| spring + rise * (1.0 - (x / door).powi(2)).max(0.0).sqrt();
    let port = (s.high + 0.42, 0.30);
    let gable = |u: f64| peak - 0.10 - (u - hw).abs() * PITCH;
    let front = |u: f64| {
        let x = u - hw;
        if x.abs() < door { Some([0.0, arch(x)]) } else { None }
    };
    wall(&mut y, &Boards { a: v3(-hw, 0.0, hd), b: v3(hw, 0.0, hd), top: &gable, gap: &front, paint: s.paint[0] });
    wall(&mut y, &Boards { a: v3(hw, 0.0, -hd), b: v3(-hw, 0.0, -hd), top: &gable, gap: &|_| None, paint: s.paint[0] });
    let eave = |_: f64| s.high - 0.02;
    // two windows to the lee, a door and a window to the jetty
    let window = |at: f64| move |u: f64| if (u - at).abs() < 0.46 { Some([1.0, 2.1]) } else { None };
    let (w1, w2) = (window(s.deep * 0.29), window(s.deep * 0.71));
    let both = |u: f64| w1(u).or(w2(u));
    wall(&mut y, &Boards { a: v3(hw, 0.0, hd), b: v3(hw, 0.0, -hd), top: &eave, gap: &both, paint: s.paint[0] });
    let small = |u: f64| if (u - s.deep * 0.3).abs() < 0.46 { Some([0.0, 2.02]) } else { w2(u) };
    wall(&mut y, &Boards { a: v3(-hw, 0.0, -hd), b: v3(-hw, 0.0, hd), top: &eave, gap: &small, paint: s.paint[0] });

    // frame inside and white corners outside
    for (x, z) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let p = v3(x * (hw - 0.05), 0.0, z * (hd - 0.05));
        put(&mut y, beam(p, p + DVec3::Y * (s.high - 0.05), DVec3::X, v2(0.20, 0.20)), COAT, white);
    }
    for z in [-hd + 0.12, 0.0, hd - 0.12] {
        put(&mut y, beam(v3(-hw, s.high - 0.10, z), v3(hw, s.high - 0.10, z), DVec3::Y, v2(0.18, 0.11)), Stuff::Timber, 0.35);
        for e in [-1.0, 1.0] {
            put(&mut y, beam(v3(e * (hw - 0.07), 0.0, z), v3(e * (hw - 0.07), s.high - 0.1, z), DVec3::Z, v2(0.11, 0.09)), Stuff::Timber, 0.4);
        }
    }
    for e in [-1.0, 1.0] {
        // sill
        put(&mut y, beam(v3(e * hw, 0.045, -hd - 0.03), v3(e * hw, 0.045, hd + 0.03), DVec3::Y, v2(0.11, 0.13)), Stuff::Timber, 0.75);
    }
    for (a, b) in [(-hw, -door - 0.02), (door + 0.02, hw)] {
        put(&mut y, beam(v3(a, 0.045, hd), v3(b, 0.045, hd), DVec3::Y, v2(0.11, 0.13)), Stuff::Timber, 0.75);
    }
    put(&mut y, beam(v3(-hw, 0.045, -hd), v3(hw, 0.045, -hd), DVec3::Y, v2(0.11, 0.13)), Stuff::Timber, 0.75);

    great_doors(&mut y, s, door, &arch);
    porthole(&mut y, v3(0.0, port.0, hd), port.1);
    for (at, e) in [(0.29, 1.0), (0.71, 1.0), (0.71, -1.0)] {
        let z = if e > 0.0 { hd - s.deep * at } else { -hd + s.deep * at };
        casement(&mut y, v3(e * hw, 1.0, z), DVec3::X * e, [0.45, 1.10], Some(s.paint[1]));
    }
    small_door(&mut y, v3(-hw, 0.0, -hd + s.deep * 0.3), -1.0, s.paint[1]);
    roof(&mut y, s, peak);
    hoist(&mut y, v3(0.0, peak - 0.42, hd));
    Structure { model: y.m, roofs: y.roofs, eave: s.high }
}

/// Two leaves of boards, the left one folded back against the wall.
fn great_doors(y: &mut Site, s: &BoathouseSpec, door: f64, arch: &dyn Fn(f64) -> f64) {
    let hd = s.deep * 0.5;
    // white frame round the opening
    let line: Vec<DVec2> = std::iter::once(v2(-door, 0.0)).chain((0..=16).map(|i| { let x = -door * (PI * f64::from(i) / 16.0).cos(); v2(x, arch(x)) })).chain([v2(door, 0.0)]).collect();
    let sections: Vec<Vec<DVec3>> = line
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let d = (line[(i + 1).min(line.len() - 1)] - line[i.saturating_sub(1)]).normalize();
            let o = v2(-d.y, d.x) * 0.13;
            let i = v2(-d.y, d.x) * -0.02;
            [(i, -0.10), (i, 0.055), (o, 0.055), (o, -0.10)].map(|(o, z)| v3(p.x + o.x, p.y + o.y, hd + z)).to_vec()
        })
        .collect();
    y.m.tint = coat(WHITE);
    y.m.once(bar(&sections), COAT);
    for e in [-1.0, 1.0] {
        // the closed leaf hangs a little open, the other stands far out
        let (turn, sag) = if e > 0.0 { (0.16, 0.0) } else { (2.62, 0.012) };
        let hinge = v3(e * (door + 0.01), 0.0, hd + 0.075);
        let q = DMat3::from_rotation_y(e * turn);
        let c = |u: f64, h: f64, z: f64| hinge + q * v3(-e * u, h - sag * u, z);
        let n = 8;
        let w = (door - 0.02) / f64::from(n);
        for k in 0..n {
            let u = [w * f64::from(k) + 0.002, w * f64::from(k + 1) - 0.002];
            let top = u.map(|u| arch(door - u) - 0.03);
            y.m.tint = coat(s.paint[1]);
            let lift = y.r.pm(0.003);
            y.m.once(slat(&c, u, [0.035; 2], top, [-0.018, 0.018 + lift]), COAT);
        }
        y.m.tint = coat(WHITE);
        for (a, b) in [([0.02, 0.30], [door - 0.04, 0.30]), ([0.02, 1.72], [door - 0.04, 1.72]), ([0.02, 0.36], [door - 0.04, 1.66])] {
            for f in [-1.0, 1.0] {
                let (p, r) = (c(a[0], a[1], f * 0.032), c(b[0], b[1], f * 0.032));
                y.m.once(beam(p, r, DVec3::Y, v2(0.13, 0.028)), COAT);
            }
        }
        y.m.tint = 0.0;
        for h in [0.30, 1.72] {
            y.m.once(beam(c(-0.05, h, 0.050), c(0.62, h, 0.050), DVec3::Y, v2(0.05, 0.010)), Stuff::WroughtIron);
            y.m.once(seen(tube(&[c(-0.01, h - 0.05, 0.05), c(-0.01, h + 0.05, 0.05)], 0.016, 8)), Stuff::WroughtIron);
        }
        y.m.once(seen(tube(&[c(door - 0.16, 0.98, 0.022), c(door - 0.16, 0.98, 0.065), c(door - 0.16, 1.18, 0.065), c(door - 0.16, 1.18, 0.022)], 0.010, 7)), Stuff::WroughtIron);
    }
}

fn porthole(y: &mut Site, at: DVec3, r: f64) {
    let ring = lathe(&[v2(r - 0.05, 0.0), v2(r - 0.05, 0.05), v2(r - 0.02, 0.075), v2(r + 0.05, 0.075), v2(r + 0.08, 0.05), v2(r + 0.08, 0.0)], DVec3::ZERO, 24);
    let stand = |mut m: PieceMesh| {
        for v in &mut m.vertices {
            let t = |q: [f32; 3]| [q[0], -q[2], q[1]];
            v.normal = t(v.normal);
            v.pos = (DVec3::from(t(v.pos).map(f64::from)) + at + DVec3::Z * 0.02).as_vec3().to_array();
        }
        seen(m)
    };
    y.m.once(stand(ring), Stuff::Bronze);
    y.m.once(stand(lathe(&[v2(r - 0.04, 0.012), v2(0.0, 0.016)], DVec3::ZERO, 24)), Stuff::Glass);
    for k in 0..8 {
        let a = TAU * (f64::from(k) + 0.5) / 8.0;
        let c = at + v3(a.cos() * (r + 0.025), a.sin() * (r + 0.025), 0.09);
        y.m.once(seen(tube(&[c, c + DVec3::Z * 0.014], 0.012, 6)), Stuff::Bronze);
    }
}

/// A window that looks `out`, half as wide as `w`, `h` high, with six panes, a white frame and
/// perhaps a shutter in some paint.
pub(crate) fn casement(y: &mut Site, at: DVec3, out: DVec3, [w, h]: [f64; 2], shutter: Option<usize>) {
    let along = DVec3::Y.cross(out);
    let c = |u: f64, h: f64, z: f64| at + along * u + DVec3::Y * h + out * z;
    y.m.tint = coat(WHITE);
    let mut m = PieceMesh::default();
    let mut bar_ = |a: [f64; 2], b: [f64; 2], wide: f64, z: [f64; 2]| {
        let up = if (a[0] - b[0]).abs() < 1e-6 { along } else { DVec3::Y };
        let mid = (z[0] + z[1]) * 0.5;
        join(&mut m, &beam(c(a[0], a[1], mid), c(b[0], b[1], mid), up, v2(wide, z[1] - z[0])));
    };
    for s in [-1.0, 1.0] {
        bar_([s * w, -0.05], [s * w, h + 0.05], 0.10, [-0.05, 0.045]);
    }
    bar_([-w - 0.09, h + 0.02], [w + 0.09, h + 0.02], 0.12, [-0.05, 0.06]);
    bar_([-w - 0.11, -0.03], [w + 0.11, -0.03], 0.07, [-0.05, 0.10]);
    bar_([0.0, 0.0], [0.0, h], 0.045, [-0.04, 0.012]);
    for k in 1..3 {
        let v = h * f64::from(k) / 3.0;
        bar_([-w, v], [w, v], 0.024, [-0.035, 0.0]);
    }
    y.m.once(m, COAT);
    y.m.tint = 0.0;
    let mut glass = PieceMesh::default();
    face_marked(&mut glass, &[c(-w, 0.0, -0.022), c(w, 0.0, -0.022), c(w, h, -0.022), c(-w, h, -0.022)], SEEN);
    y.m.once(glass, Stuff::Glass);
    let Some(paint) = shutter else { return };
    // its boards, folded back
    y.m.tint = coat(paint);
    let hinge = -w - 0.06;
    let mut m = PieceMesh::default();
    for k in 0..4 {
        let u = hinge - 0.115 * (f64::from(k) + 0.5) - 0.02;
        join(&mut m, &beam(c(u, -0.01, 0.05), c(u, h + 0.01, 0.052), along, v2(0.111, 0.024)));
    }
    for v in [0.18, h - 0.18] {
        join(&mut m, &beam(c(hinge - 0.02, v, 0.075), c(hinge - 0.47, v, 0.075), DVec3::Y, v2(0.09, 0.024)));
    }
    y.m.once(m, COAT);
    y.m.tint = 0.0;
}

/// A door of boards that looks to the side `e` of x.
pub(crate) fn small_door(y: &mut Site, at: DVec3, e: f64, paint: usize) {
    let c = |u: f64, h: f64, z: f64| at + v3(e * z, h, u);
    let mut m = PieceMesh::default();
    for s in [-1.0, 1.0] {
        join(&mut m, &beam(c(s * 0.47, 0.0, 0.0), c(s * 0.47, 2.06, 0.0), DVec3::Z, v2(0.10, 0.11)));
    }
    join(&mut m, &beam(c(-0.56, 2.07, 0.005), c(0.56, 2.07, 0.005), DVec3::Y, v2(0.12, 0.13)));
    y.m.tint = coat(WHITE);
    y.m.once(m, COAT);
    y.m.tint = coat(paint);
    for k in 0..6 {
        let u = -0.42 + 0.14 * (f64::from(k) + 0.5);
        let lift = y.r.pm(0.002);
        y.m.once(beam(c(u, 0.03, -0.01 + lift), c(u, 2.0, -0.01 + lift), DVec3::Z, v2(0.137, 0.034)), COAT);
    }
    y.m.tint = 0.0;
    for h in [0.35, 1.65] {
        y.m.once(beam(c(-0.43, h, 0.013), c(0.20, h, 0.013), DVec3::Y, v2(0.045, 0.010)), Stuff::WroughtIron);
    }
    y.m.once(seen(tube(&[c(0.33, 0.98, 0.01), c(0.33, 1.0, 0.06), c(0.33, 1.14, 0.06), c(0.33, 1.16, 0.01)], 0.010, 7)), Stuff::Bronze);
}

fn roof(y: &mut Site, s: &BoathouseSpec, peak: f64) {
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let (over, front) = (0.48, 0.55);
    let foot = peak - (hw + over) * PITCH;
    for e in [-1.0, 1.0] {
        let p = |x: f64, h: f64, z: f64| v3(e * x, h + 0.06, z);
        let mut q = vec![p(hw + over, foot, hd + front), p(hw + over, foot, -hd - front), p(0.0, peak, -hd - front), p(0.0, peak, hd + front)];
        if e < 0.0 {
            q = vec![q[1], q[0], q[3], q[2]];
        }
        y.slope(q);
        // rafters, shaped at their ends
        let n = 11;
        for k in 0..n {
            let z = -hd - front + 0.1 + (s.deep + 2.0 * front - 0.2) * f64::from(k) / f64::from(n - 1);
            y.m.tint = 0.45 + y.r.pm(0.15) as f32;
            y.m.once(beam(v3(e * 0.04, peak - 0.13, z), v3(e * (hw + over - 0.05), foot - 0.10, z), DVec3::Y, v2(0.12, 0.07)), Stuff::Timber);
        }
        // boards along the gables, cut in waves along their lower edge
        for f in [-1.0, 1.0] {
            let z = f * (hd + front + 0.02);
            let long = ((hw + over).powi(2) + (peak - foot).powi(2)).sqrt();
            let waves = (long / 0.24).round();
            let rows: Vec<Vec<DVec3>> = (0..=(waves as i32) * 6)
                .map(|i| {
                    let t = f64::from(i) / (waves * 6.0);
                    let c = v3(e * (hw + over) * t, peak + (foot - peak) * t + 0.10, z);
                    let deep = 0.20 + 0.055 * (PI * t * waves).sin().abs();
                    vec![c, c + DVec3::Z * f * 0.03, c + DVec3::Z * f * 0.03 - DVec3::Y * deep, c - DVec3::Y * deep]
                })
                .collect();
            y.m.tint = coat(WHITE);
            y.m.once(bar(&rows), COAT);
        }
        y.m.tint = 0.0;
        // curved brackets under the eaves
        for z in [-hd + 0.12, 0.0, hd - 0.12] {
            let line: Vec<Vec<DVec3>> = (0..=8)
                .map(|i| {
                    let a = FRAC_PI_2 * f64::from(i) / 8.0;
                    let (x, h) = (hw + 0.02 + 0.40 * (1.0 - a.cos()), s.high - 0.72 + 0.46 * a.sin());
                    let d = v2(a.sin(), -a.cos()) * 0.035;
                    vec![v3(e * (x - d.x), h - d.y, z - 0.035), v3(e * (x - d.x), h - d.y, z + 0.035), v3(e * (x + d.x), h + d.y, z + 0.035), v3(e * (x + d.x), h + d.y, z - 0.035)]
                })
                .collect();
            y.m.tint = coat(WHITE);
            y.m.once(bar(&line), COAT);
        }
        y.m.tint = 0.0;
    }
    y.ridge(v3(0.0, peak + 0.08, -hd - front), v3(0.0, peak + 0.08, hd + front));
}

/// The beam that lifts boats, with its wheel, hook and a lamp under it.
fn hoist(y: &mut Site, at: DVec3) {
    y.m.tint = 0.5;
    y.m.once(beam(at - DVec3::Z * 0.8, at + DVec3::Z * 1.25, DVec3::Y, v2(0.19, 0.13)), Stuff::Timber);
    y.m.tint = 0.0;
    let c = at + v3(0.0, -0.30, 1.05);
    for e in [-0.045, 0.045] {
        y.m.once(beam(c + v3(e, 0.24, 0.0), c + v3(e, -0.08, 0.0), DVec3::Z, v2(0.06, 0.012)), Stuff::WroughtIron);
    }
    let wheel: Vec<DVec3> = (0..=20).map(|i| { let a = TAU * f64::from(i) / 20.0; c + v3(0.0, a.sin(), a.cos()) * 0.085 }).collect();
    y.m.once(seen(tube(&wheel, 0.024, 8)), Stuff::CastIron);
    y.m.once(seen(tube(&[c - DVec3::X * 0.06, c + DVec3::X * 0.06], 0.016, 8)), Stuff::CastIron);
    // the rope goes over it, down to the hook and back to a cleat by the door
    let hook = c + v3(0.0, -0.85, 0.10);
    y.m.once(seen(tube(&[hook, c + v3(0.0, 0.0, 0.105), c + v3(0.0, 0.075, 0.075), c + v3(0.0, 0.105, 0.0)], 0.011, 6)), Stuff::Rope);
    let down = [c + v3(0.0, 0.105, 0.0), c + v3(0.01, 0.06, -0.09), v3(at.x + 1.72, 1.25, at.z + 0.09), v3(at.x + 1.72, 1.10, at.z + 0.07)];
    y.m.once(seen(tube(&down, 0.011, 6)), Stuff::Rope);
    let foot = v3(at.x + 1.72, 1.13, at.z + 0.055);
    y.m.once(seen(tube(&[foot - DVec3::Y * 0.10, foot + DVec3::Z * 0.02, foot + DVec3::Y * 0.10], 0.013, 7)), Stuff::CastIron);
    let bend: Vec<DVec3> = (0..=12).map(|i| { let a = -FRAC_PI_2 * 0.9 + 1.55 * PI * f64::from(i) / 12.0; hook + v3(0.0, -0.13 + 0.065 * a.sin(), 0.065 * a.cos()) }).collect();
    y.m.once(seen(tube(&bend, 0.013, 7)), Stuff::CastIron);
    y.m.once(seen(tube(&[hook + DVec3::Y * 0.02, hook - DVec3::Y * 0.08], 0.022, 8)), Stuff::CastIron);
    // lamp on a swan's neck over the doors
    let foot = v3(at.x, 2.62, at.z + 0.02);
    let neck: Vec<DVec3> = (0..=10).map(|i| { let a = PI * f64::from(i) / 10.0; foot + v3(0.0, 0.17 * a.sin(), 0.19 * (1.0 - a.cos())) }).collect();
    y.m.once(seen(tube(&neck, 0.012, 7)), Stuff::WroughtIron);
    let c = foot + v3(0.0, -0.10, 0.38);
    y.m.once(seen(lathe(&[v2(0.0, 0.12), v2(0.035, 0.11), v2(0.045, 0.05), v2(0.17, -0.02), v2(0.175, -0.035), v2(0.0, 0.0)], c, 16)), Stuff::Zinc);
    y.m.tint = LAMP;
    y.m.once(seen(lathe(&[v2(0.0, -0.09), v2(0.035, -0.075), v2(0.05, -0.035), v2(0.03, 0.0), v2(0.0, 0.0)], c, 10)), Stuff::Glass);
    y.m.tint = 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jetty_reaches_the_bed_and_keeps_its_deck_level() {
        for (long, head) in [(12.0, 0.0), (30.0, 0.0), (34.0, 9.0)] {
            let s = JettySpec { long, head, ..JettySpec::default() };
            let m = jetty(&s);
            let (lo, hi) = m.bounds().unwrap();
            assert!(lo.y < -s.deep && hi.y < 1.8, "{lo} {hi}");
            assert!(lo.z > -0.1 && (hi.z - long).abs() < 0.7, "{lo} {hi}");
            assert!(m.triangles(0) < 160_000, "{}", m.triangles(0));
            // feet stand on height 0: no board may lie more than 2 cm away from it
            for z in 0..=(long * 10.0) as i32 {
                let j = Jetty { g: Gear { m: &mut BuildingModel::default(), r: Rng::new(1) }, s };
                assert!(j.lie(f64::from(z) * 0.1).abs() < 0.018);
            }
        }
    }

    #[test]
    fn the_boathouse_stands_on_its_deck_under_a_roof() {
        let h = boathouse(&BoathouseSpec::default());
        let (lo, hi) = h.model.bounds().unwrap();
        assert!(lo.y > -0.02 && hi.y < 5.0, "{lo} {hi}");
        assert_eq!(h.roofs.len(), 2);
        assert!(h.model.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))));
        assert!(h.model.triangles(0) < 60_000, "{}", h.model.triangles(0));
    }
}
