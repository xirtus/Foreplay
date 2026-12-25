// SPDX-License-Identifier: MPL-2.0
//! The stone quay in bays, for a level to put end to end and bend along its shore: slabs laid one
//! by one between bands of green stone, a kerb, coping, a sea wall of rough blocks with weed at
//! the tide line, water steps, and the ropes and nets that lie about on it.
//!
//! A bay runs along +x from 0; the sea is towards +z and the paving is height 0.

use crate::boat::{Gear, bar, net, seen};
use crate::church::{GREEN, PALE, SEEN};
use crate::house::face_marked;
use crate::jetty::{WEED, smoothed};
use crate::sculpt::{v2, v3};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::tube;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bay {
    Plain,
    /// A flight of steps goes down along the wall into the water.
    Steps,
    /// A jetty begins here, so there is no raised coping.
    Landing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuaySpec {
    pub bay: Bay,
    pub long: f64,
    /// From the middle line, z = 0, to the kerb on the land side, and to the face of the wall.
    pub inner: f64,
    pub outer: f64,
    /// The paving over the water, and over the foot of the wall.
    pub high: f64,
    pub deep: f64,
    /// Its start and its end can be seen from the side.
    pub ends: [bool; 2],
    pub seed: u64,
}

impl Default for QuaySpec {
    fn default() -> Self {
        Self { bay: Bay::Plain, long: 6.0, inner: 5.0, outer: 2.0, high: 1.7, deep: 2.6, ends: [false; 2], seed: 1 }
    }
}

/// Width of the coping on the paving, and how far it stands out over the wall.
const COPING: f64 = 0.5;
const OVER: f64 = 0.08;
const JOINT: f64 = 0.009;
/// Steps begin this far from the start of their bay.
pub const BEFORE_STEPS: f64 = 0.3;
const RISE: f64 = 0.2;

/// A slab with worn edges that shows only its upper side; `p` runs round it seen from above.
pub(crate) fn slab(m: &mut PieceMesh, p: &[DVec2], top: &dyn Fn(DVec2) -> f64, wear: f64) {
    let mid = p.iter().sum::<DVec2>() / p.len() as f64;
    let small: Vec<DVec2> = p.iter().map(|q| *q + (mid - *q).normalize() * wear * 1.4).collect();
    let up = |q: DVec2, d: f64| v3(q.x, top(q) - d, q.y);
    // counter-clockwise from above means clockwise in x and z
    let turned = (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() > 0.0;
    let mut put = |mut f: Vec<DVec3>| {
        if turned {
            f.reverse();
        }
        face_marked(m, &f, SEEN);
    };
    put(small.iter().map(|q| up(*q, 0.0)).collect());
    for i in 0..p.len() {
        let j = (i + 1) % p.len();
        put(vec![up(p[i], 0.012), up(p[j], 0.012), up(small[j], 0.0), up(small[i], 0.0)]);
    }
}

pub(crate) fn field(g: &mut Gear, x: [f64; 2], z: [f64; 2]) {
    // courses along the quay, each with its own stones
    let mut at = z[0];
    let mut last: Vec<f64> = Vec::new();
    while at < z[1] - 0.05 {
        let mut wide = g.r.span(0.36, 0.60);
        if z[1] - at - wide < 0.34 {
            wide = if z[1] - at < 0.72 { z[1] - at } else { (z[1] - at) * 0.5 };
        }
        let mut cuts = vec![x[0]];
        while let Some(&c) = cuts.last() {
            let mut next = c + g.r.span(0.52, 1.12);
            // no joint runs on from the course before
            if last.iter().any(|l| (l - next).abs() < 0.11) {
                next += 0.17;
            }
            if x[1] - next < 0.42 {
                cuts.push(x[1]);
                break;
            }
            cuts.push(next);
        }
        for w in cuts.windows(2) {
            stone(g, [w[0], w[1]], [at, at + wide], PALE);
        }
        last = cuts;
        at += wide;
    }
}

/// One slab, now and then a cracked one.
pub(crate) fn stone(g: &mut Gear, x: [f64; 2], z: [f64; 2], stuff: Stuff) {
    let h = JOINT * 0.5;
    let mut jog = |a: f64, b: f64| v2(a + g.r.pm(0.004), b + g.r.pm(0.004));
    let p = [jog(x[0] + h, z[0] + h), jog(x[1] - h, z[0] + h), jog(x[1] - h, z[1] - h), jog(x[0] + h, z[1] - h)];
    let mid = v2((x[0] + x[1]) * 0.5, (z[0] + z[1]) * 0.5);
    let tilt = v2(g.r.pm(0.0045), g.r.pm(0.006));
    let sink = -g.r.next() * 0.004;
    let top = move |q: DVec2| sink + (q - mid).dot(tilt);
    let wear = g.r.span(0.008, 0.016);
    let mut m = PieceMesh::default();
    if g.r.next() < 0.045 && x[1] - x[0] > 0.6 {
        let (a, b) = (g.r.span(0.25, 0.75), g.r.span(0.25, 0.75));
        let (c, d) = (p[0].lerp(p[1], a), p[3].lerp(p[2], b));
        let gap = DVec2::X * 0.0025;
        slab(&mut m, &[p[0], c - gap, d - gap, p[3]], &top, 0.006);
        slab(&mut m, &[c + gap, p[1], p[2], d + gap], &move |q| top(q) - 0.003, 0.006);
    } else {
        slab(&mut m, &p, &top, wear);
    }
    g.put(m, stuff, 0.0);
}

/// A wall of rough blocks in courses; `at` places what lies `u` along, `y` high and `z` out.
fn blocks(g: &mut Gear, long: f64, y: [f64; 2], tide: f64, at: &dyn Fn(f64, f64, f64) -> DVec3) {
    let courses = ((y[1] - y[0]) / 0.40).round().max(1.0) as i32;
    let step = (y[1] - y[0]) / f64::from(courses);
    for k in 0..courses {
        let (hi, lo) = (y[1] - step * f64::from(k), y[1] - step * f64::from(k + 1));
        let mut u = 0.0;
        let first = if k % 2 == 0 { 1.0 } else { 0.55 };
        while u < long - 0.01 {
            let mut next = u + if u == 0.0 { g.r.span(0.6, 0.95) * first } else { g.r.span(0.55, 1.15) };
            if long - next < 0.4 {
                next = long;
            }
            let j = 0.007;
            let ring = |inset: f64, z: f64| [v3(u + j + inset, lo + j + inset, z), v3(next - j - inset, lo + j + inset, z), v3(next - j - inset, hi - j - inset, z), v3(u + j + inset, hi - j - inset, z)];
            let bulge = [0.022, 0.030, 0.042, 0.034].map(|b| b + g.r.pm(0.009));
            let rings = [ring(0.0, -0.02), ring(0.012, 0.006), ring(0.075, 0.0)];
            let p = |r: usize, i: usize| { let q = rings[r][i % 4]; at(q.x, q.y, if r == 2 { bulge[i % 4] } else { q.z }) };
            let mut m = PieceMesh::default();
            for r in 0..2 {
                for i in 0..4 {
                    face_marked(&mut m, &[p(r, i), p(r, i + 1), p(r + 1, i + 1), p(r + 1, i)], SEEN);
                }
            }
            // four corners of a rough face meet over its middle
            let q = [0, 1, 2, 3].map(|i| p(2, i));
            let c = rings[2].iter().sum::<DVec3>() * 0.25;
            let c = at(c.x + g.r.pm(0.06), c.y + g.r.pm(0.03), 0.045 + g.r.pm(0.012));
            for i in 0..4 {
                face_marked(&mut m, &[q[i], q[(i + 1) % 4], c], SEEN);
            }
            g.put(m, if k % 4 == 1 { GREEN } else { PALE }, 0.0);
            u = next;
        }
    }
    // what is in the joints
    let mut back = PieceMesh::default();
    let n = (long / 0.8).ceil();
    for i in 0..n as i32 {
        let u = [f64::from(i), f64::from(i + 1)].map(|i| long * i / n);
        face_marked(&mut back, &[at(u[0], y[0], -0.012), at(u[1], y[0], -0.012), at(u[1], y[1], -0.012), at(u[0], y[1], -0.012)], SEEN);
    }
    g.put(back, Stuff::Granite, 0.0);
    if tide > y[0] {
        weed(g, long, y[0], tide, at);
    }
}

/// Weed on a wall: tufts that hang over each other like shingles, thin and single at the tide
/// line and close together under it, where the water hides all but a coat of green.
fn weed(g: &mut Gear, long: f64, foot: f64, tide: f64, at: &dyn Fn(f64, f64, f64) -> DVec3) {
    let k = g.r.next() * TAU;
    let edge = move |u: f64| tide + 0.05 * (u * 2.3 + k).sin() + 0.035 * (u * 7.1 - k).sin();
    let mut coat = PieceMesh::default();
    let n = (long / 0.16).ceil() as i32;
    for i in 0..n {
        let u = [f64::from(i), f64::from(i + 1)].map(|i| long * i / f64::from(n));
        let top = u.map(|u| (edge(u) - 0.42 + 0.03 * (u * 19.0 + k).sin()).max(foot + 0.02));
        let out = u.map(|u| 0.068 + 0.008 * (u * 11.0 + k).sin());
        face_marked(&mut coat, &[at(u[0], foot, out[0]), at(u[1], foot, out[1]), at(u[1], top[1], out[1]), at(u[0], top[0], out[0])], SEEN);
        face_marked(&mut coat, &[at(u[0], top[0], out[0]), at(u[1], top[1], out[1]), at(u[1], top[1] + 0.05, 0.0), at(u[0], top[0] + 0.05, 0.0)], SEEN);
    }
    g.put(coat, Stuff::Timber, WEED);
    let mut tufts = PieceMesh::default();
    for row in 0..9 {
        let under = 0.055 * f64::from(row);
        // the lower, the closer
        let chance = 0.22 + 0.12 * f64::from(row);
        let mut u = g.r.next() * 0.06;
        while u < long {
            let here = u;
            u += g.r.span(0.045, 0.085);
            if g.r.next() > chance {
                continue;
            }
            let root = edge(here) - under + g.r.pm(0.028);
            let (tall, wide, lean) = (g.r.span(0.09, 0.19), g.r.span(0.022, 0.050), g.r.pm(0.05));
            let thick = g.r.span(0.006, 0.013);
            // left, ridge and right at three heights, then the tip
            let line = [(0.0, 0.45, 0.35), (0.35, 1.0, 1.0), (0.72, 0.8, 0.8)].map(|(t, w, h)| {
                let (x, y) = ((here + lean * t * t).clamp(0.0, long), root - tall * t);
                let base = 0.054 + 0.016 * t + 0.0015 * f64::from(row);
                [at((x - wide * w).max(0.0), y, base - 0.004), at(x, y, base + thick * h), at((x + wide * w).min(long), y, base - 0.004)]
            });
            let tip = at((here + lean).clamp(0.0, long), (root - tall).max(foot), 0.066);
            for w in line.windows(2) {
                for i in 0..2 {
                    face_marked(&mut tufts, &[w[1][i], w[1][i + 1], w[0][i + 1], w[0][i]], SEEN);
                }
            }
            for i in 0..2 {
                face_marked(&mut tufts, &[tip, line[2][i + 1], line[2][i]], SEEN);
            }
        }
    }
    g.put(tufts, Stuff::Timber, WEED);
}

/// Long stones side by side with the outline `p` (out, up) across, from `x[0]` to `x[1]`.
pub(crate) fn edging(g: &mut Gear, x: [f64; 2], p: &[DVec2], stuff: Stuff) {
    let n = ((x[1] - x[0]) / 1.05).round().max(1.0);
    let mut from = x[0];
    for k in 0..n as i32 {
        let to = if f64::from(k) + 1.5 > n { x[1] } else { x[0] + (x[1] - x[0]) * f64::from(k + 1) / n + g.r.pm(0.13) };
        let (dy, dz) = (g.r.pm(0.0035), g.r.pm(0.004));
        let mid = p.iter().sum::<DVec2>() / p.len() as f64;
        let ring = |x: f64, s: f64| p.iter().map(|q| { let q = mid + (*q - mid) * s; v3(x, q.y + dy, q.x + dz) }).collect::<Vec<_>>();
        let j = 0.004;
        g.put(bar(&[ring(from + j, 0.95), ring(from + j + 0.012, 1.0), ring((from + to) * 0.5, 1.0), ring(to - j - 0.012, 1.0), ring(to - j, 0.95)]), stuff, 0.0);
        from = to;
    }
}

/// An iron ring that hangs from an eye in the wall.
fn mooring_ring(g: &mut Gear, at: DVec3) {
    g.put(seen(tube(&[at - DVec3::Z * 0.05, at + DVec3::Z * 0.055], 0.017, 8)), Stuff::CastIron, 0.0);
    let ring: Vec<DVec3> = (0..=20).map(|i| { let a = TAU * f64::from(i) / 20.0; at + v3(a.sin() * 0.095, a.cos() * 0.095 - 0.085, 0.048 + 0.02 * (1.0 - a.cos())) }).collect();
    g.put(seen(tube(&ring, 0.0125, 7)), Stuff::CastIron, 0.0);
}

/// Builds a bay.
#[must_use]
pub fn quay(s: &QuaySpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(s.seed ^ 0x90a7) };
    let l = s.long;
    let band = 0.17;
    let (land, sea) = (-s.inner + 0.30, s.outer - COPING);
    // a green band across at the start of every bay and two along it, slabs between
    for (z0, z1) in [(land, land + band), (0.0 - band, 0.0), (sea - band, sea)] {
        let n = (l / 0.62).round();
        for k in 0..n as i32 {
            stone(&mut g, [band + (l - band) * f64::from(k) / n, band + (l - band) * f64::from(k + 1) / n], [z0, z1], GREEN);
        }
    }
    let n = ((sea - land) / 0.60).round();
    for k in 0..n as i32 {
        stone(&mut g, [0.0, band], [land + (sea - land) * f64::from(k) / n, land + (sea - land) * f64::from(k + 1) / n], GREEN);
    }
    field(&mut g, [band, l], [land + band, -band]);
    field(&mut g, [band, l], [0.0, sea - band]);
    // sand in the joints
    let mut bed = PieceMesh::default();
    let n = (l / 0.8).ceil();
    for i in 0..n as i32 {
        let x = [f64::from(i), f64::from(i + 1)].map(|i| l * i / n);
        face_marked(&mut bed, &[v3(x[0], -0.010, land), v3(x[0], -0.010, s.outer), v3(x[1], -0.010, s.outer), v3(x[1], -0.010, land)], SEEN);
    }
    g.put(bed, Stuff::Granite, 0.0);

    let kerb = [v2(-s.inner, -0.25), v2(land, -0.25), v2(land, 0.105), v2(land - 0.025, 0.13), v2(-s.inner + 0.02, 0.13), v2(-s.inner, 0.11)];
    edging(&mut g, [0.0, l], &kerb, PALE);
    let nose = [v2(sea, -0.24), v2(s.outer + 0.01, -0.24), v2(s.outer + OVER - 0.02, -0.06), v2(s.outer + OVER, 0.03), v2(s.outer + OVER - 0.035, 0.115), v2(s.outer + OVER - 0.10, 0.14), v2(sea + 0.03, 0.14), v2(sea, 0.115)];
    match s.bay {
        Bay::Plain => edging(&mut g, [0.0, l], &nose, PALE),
        // flush, so that nobody stumbles where they step over
        Bay::Steps | Bay::Landing => edging(&mut g, [0.0, l], &[v2(sea + 0.005, -0.24), v2(s.outer, -0.24), v2(s.outer + 0.02, -0.05), v2(s.outer + 0.015, -0.015), v2(s.outer - 0.02, -0.001), v2(sea + 0.02, -0.001), v2(sea + 0.005, -0.012)], PALE),
    }

    let batter = 0.08;
    let tide = -s.high + 0.28;
    let outer = s.outer;
    blocks(&mut g, l, [-s.deep, -0.22], tide, &|u, y, z| v3(u, y, outer + z - y * batter));
    let across = s.inner + s.outer;
    if s.ends[0] {
        blocks(&mut g, across, [-s.deep, -0.06], tide, &|u, y, z| v3(-z, y, u - s.inner));
    }
    if s.ends[1] {
        blocks(&mut g, across, [-s.deep, -0.06], tide, &|u, y, z| v3(l + z, y, s.outer - u));
    }
    match s.bay {
        Bay::Plain => {
            let x = l * g.r.span(0.35, 0.65);
            mooring_ring(&mut g, v3(x, -0.62, outer + 0.62 * batter + 0.03));
        }
        Bay::Steps => flight(&mut g, s, tide),
        Bay::Landing => {}
    }
    m
}

/// Steps of single stones out before the wall, with a rope through rings to hold on to.
fn flight(g: &mut Gear, s: &QuaySpec, tide: f64) {
    let n = (s.high / RISE).floor();
    let run = (s.long - 2.0 * BEFORE_STEPS) / n;
    let (z0, z1) = (s.outer - 0.02, s.outer + 1.1);
    for k in 0..n as i32 {
        let x = BEFORE_STEPS + run * f64::from(k);
        let top = -RISE * f64::from(k + 1);
        let hollow = g.r.span(0.006, 0.016);
        let wet = top < tide;
        // its tread is worn hollow where everybody walks
        let sections: Vec<Vec<DVec3>> = (0..=8)
            .map(|i| {
                let t = f64::from(i) / 8.0;
                let (z, h) = (z0 + (z1 - z0) * t, top - hollow * (t * std::f64::consts::PI).sin());
                let (a, b) = (x + 0.003, x + run + 0.035);
                vec![v3(a, -s.deep, z), v3(b - 0.035, -s.deep, z), v3(b - 0.035, h - 0.06, z), v3(b, h - 0.05, z), v3(b, h - 0.018, z), v3(b - 0.018, h, z), v3(a, h, z)]
            })
            .collect();
        g.put(bar(&sections), if wet { Stuff::Timber } else { PALE }, if wet { WEED } else { 0.0 });
    }
    // weed on the side of the flight that looks to the sea
    let long = run * n;
    blocks(g, long, [-s.deep, tide.min(-s.high + 0.1)], tide, &|u, y, z| v3(BEFORE_STEPS + u, y, z1 + z));
    blocks(g, z1 - z0, [-s.deep, -RISE - 0.05], tide, &|u, y, z| v3(BEFORE_STEPS - z, y, z0 + u));
    let hold = |k: f64| { let x = BEFORE_STEPS + long * k; v3(x, -RISE - (x - BEFORE_STEPS) / run * RISE + 0.92, s.outer + 0.10) };
    // it starts where the wall is high enough
    let from = 0.52;
    for k in 0..3 {
        let t = from + (1.0 - from) * f64::from(k) / 2.0;
        let p = hold(t);
        g.put(seen(tube(&[p.with_z(s.outer - 0.05), p], 0.014, 7)), Stuff::CastIron, 0.0);
        if k < 2 {
            g.rope(p, hold(from + (1.0 - from) * f64::from(k + 1) / 2.0), 0.05, 0.016);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Left {
    /// A coil of rope.
    Coil,
    /// A line made fast on a bollard at the origin, over the coping and down into the water.
    Line,
    /// Heaps of net with their floats.
    Net,
}

/// What lies on the quay; `high` is the paving over the water.
#[must_use]
pub fn left(what: Left, high: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x1ef7) };
    match what {
        Left::Coil => {
            let size = g.r.span(0.24, 0.32);
            g.coil(DVec3::Y * 0.004, size);
            // its end has slipped off
            let a = g.r.next() * TAU;
            let p = |r: f64, d: f64| v3((a + d).cos() * r, 0.016, (a + d).sin() * r);
            g.put(seen(tube(&smoothed(&[p(size, 0.0), p(size * 1.25, 0.5), p(size * 1.7, 0.7), p(size * 2.1, 0.55), p(size * 2.5, 0.75)]), 0.013, 6)), Stuff::Rope, 0.0);
        }
        Left::Line => {
            let turns = 34;
            let mut line: Vec<DVec3> = (0..=turns).map(|i| { let a = -TAU * 2.2 * f64::from(i) / f64::from(turns); v3(a.sin() * 0.135, 0.30 + 0.0010 * f64::from(i), -a.cos() * 0.135) }).collect();
            let sway = g.r.pm(1.1);
            let end = *line.last().unwrap();
            let far = g.r.span(2.0, 3.2);
            line.extend(smoothed(&[end, v3(end.x + 0.04, 0.26, 0.35), v3(sway * 0.1, 0.165, 0.78), v3(sway * 0.12, 0.10, 0.865), v3(sway * 0.3, -high * 0.55, 0.98 + far * 0.18), v3(sway * 0.7, -high * 0.93, 0.9 + far * 0.6), v3(sway, -high - 0.35, 0.9 + far)]).into_iter().skip(1));
            g.put(seen(tube(&line, 0.0155, 6)), Stuff::Rope, 0.0);
        }
        Left::Net => {
            let (a, b) = (g.r.span(0.7, 1.0), g.r.span(0.30, 0.44));
            net(&mut g, DVec3::ZERO, a, b);
            let turn = g.r.pm(0.5);
            net(&mut g, v3(a * 0.95, 0.0, turn), a * 0.6, b * 0.7);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bays_fit_end_to_end_and_are_flat_to_walk_on() {
        for bay in [Bay::Plain, Bay::Steps, Bay::Landing] {
            for seed in 1..4 {
                let s = QuaySpec { bay, long: 3.3, seed, ..QuaySpec::default() };
                let m = quay(&s);
                let (lo, hi) = m.bounds().unwrap();
                assert!(lo.x > -0.02 && hi.x < s.long + 0.02, "{lo} {hi}");
                assert!(lo.y >= -s.deep - 0.02 && hi.y < 0.16, "{lo} {hi}");
                assert!((500..12_000).contains(&m.triangles(0)), "{}", m.triangles(0));
                for p in &m.pieces {
                    let shape = &m.shapes[p.shape as usize];
                    let at = |k: usize, v: f64| f64::from(p.m[k][3]) + v;
                    // slabs of the promenade
                    if at(2, shape.hi.z) < -0.2 && at(2, shape.lo.z) > -s.inner + 0.29 && shape.hi.y - shape.lo.y < 0.05 {
                        assert!(at(1, shape.hi.y).abs() < 0.02, "{}", at(1, shape.hi.y));
                    }
                }
            }
        }
    }

    #[test]
    fn ropes_and_nets_are_sound() {
        for what in [Left::Coil, Left::Line, Left::Net] {
            for seed in 0..5 {
                let m = left(what, 1.7, seed);
                assert!((100..8_000).contains(&m.triangles(0)), "{what:?} {}", m.triangles(0));
                assert!(m.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))));
            }
        }
    }
}
