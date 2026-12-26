// SPDX-License-Identifier: MPL-2.0
//! A round hall all of glass where tunnels meet under the sea: a dome, or a drum with a low dome on
//! it. Curved panes fitted edge to edge, a glass floor, a glass bowl under it, and a short neck to
//! each tunnel, cut to the very curve where the tube meets the hall. Rings of glass with a line of
//! light on both sides stiffen it, and white steel legs carry it.
//!
//! The middle of the floor is the origin. A tunnel's middle runs 2.2 m over the floor and its glass
//! has a radius of 3.4 m, both at size 1 of [`crate::tube`].

use crate::boat::{Gear, bar, coat, seen, spar};
use crate::kinds::{CLEAR, DECK, EDGE, ICE, PANE};
use crate::sculpt::v3;
use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_2, TAU};

const TUBE: f64 = 3.4;
const AXIS: f64 = 2.2;
/// The wall starts this far under the floor, and curves in under it from there.
const SPRING: f64 = -0.2;
/// How far the bowl under the floor curves in, and how deep it is.
const BOWL: [f64; 2] = [1.3, 1.15];
/// Half the width of the tunnel's glass floor.
const LANE: f64 = 2.585;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roof {
    /// Half a ball.
    Dome,
    /// A round wall with a low dome.
    Drum,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HallSpec {
    pub roof: Roof,
    pub radius: f64,
    /// Where tunnels leave, in degrees from +z towards +x.
    pub ways: Vec<f64>,
}

/// From the middle of the hall to where its necks end and the tunnels begin.
#[must_use]
pub fn neck_end(radius: f64) -> f64 {
    radius + 1.2
}

/// One band of panes: the line it follows, and how many panes go round.
struct Band {
    line: Vec<[f64; 2]>,
    panes: usize,
}

struct Way {
    dir: DVec3,
    side: DVec3,
}

impl HallSpec {
    fn ways(&self) -> Vec<Way> {
        self.ways.iter().map(|a| { let (s, c) = a.to_radians().sin_cos(); Way { dir: v3(s, 0.0, c), side: v3(c, 0.0, -s) } }).collect()
    }

    /// Height of the drum's wall.
    const WALL: f64 = 6.2;
    const CAP: f64 = 1.9;

    /// How far from the middle the glass is at a height, up to where the roof closes.
    fn reach(&self, y: f64) -> f64 {
        let r = self.radius;
        if y < SPRING {
            let t = ((SPRING - y) / BOWL[1]).min(1.0);
            r - BOWL[0] * (1.0 - (1.0 - t * t).sqrt())
        } else {
            match self.roof {
                Roof::Dome => (r * r - (y - SPRING).powi(2)).max(0.0).sqrt(),
                Roof::Drum if y <= Self::WALL => r,
                Roof::Drum => r * (1.0 - ((y - Self::WALL) / Self::CAP).powi(2)).max(0.0).sqrt(),
            }
        }
    }

    /// The line of the wall from the spring to the top, by the share of the way.
    fn wall(&self, t: f64) -> [f64; 2] {
        let r = self.radius;
        match self.roof {
            Roof::Dome => { let (s, c) = (t * FRAC_PI_2).sin_cos(); [r * c, SPRING + r * s] }
            Roof::Drum => {
                let up = Self::WALL - SPRING;
                let round = 0.5 * (r + Self::CAP) * 1.45;
                let run = t * (up + round);
                if run <= up { [r, SPRING + run] } else { let (s, c) = ((run - up) / round * FRAC_PI_2).sin_cos(); [r * c, Self::WALL + Self::CAP * s] }
            }
        }
    }

    fn bands(&self, fine: u32) -> Vec<Band> {
        let steps = if fine > 1 { 5 } else { 3 };
        let line = |f: &dyn Fn(f64) -> [f64; 2], a: f64, b: f64| -> Vec<[f64; 2]> { (0..=steps).map(|i| f(a + (b - a) * f64::from(i) / f64::from(steps))).collect() };
        // half as many panes once they get too narrow, so that every joint goes on or ends at one
        let first = (TAU * self.radius / 2.7 / 12.0).round().max(1.0) * 12.0;
        let count = |r: f64| { let mut n = first; while n > 6.0 && TAU * r / n < 1.55 { n /= 2.0; } n as usize };
        let mut out = Vec::new();
        let rows = match self.roof { Roof::Dome => (self.radius * FRAC_PI_2 / 2.6).round() as i32, Roof::Drum => 6 };
        for i in 0..rows {
            let l = line(&|t| self.wall(t), f64::from(i) / f64::from(rows), f64::from(i + 1) / f64::from(rows));
            let top = i + 1 == rows;
            out.push(Band { panes: if top { 0 } else { count(l[steps as usize / 2][0]) }, line: l });
        }
        // the bowl, and the flat bottom of it
        let r = self.radius;
        out.push(Band { panes: first as usize, line: line(&|t| { let (s, c) = (t * FRAC_PI_2).sin_cos(); [r - BOWL[0] * (1.0 - c), SPRING - BOWL[1] * s] }, 0.0, 1.0) });
        out.extend(flat(r - BOWL[0], SPRING - BOWL[1], &count));
        out
    }
}

/// Rings of panes over a round flat, a round pane in the middle.
fn flat(r: f64, y: f64, count: &dyn Fn(f64) -> usize) -> Vec<Band> {
    let n = (r / 2.6).round().max(1.0) as i32;
    (0..n).rev().map(|i| { let (a, b) = (r * f64::from(i + 1) / f64::from(n), r * f64::from(i) / f64::from(n)); Band { panes: if i == 0 { 0 } else { count(0.5 * (a + b)) }, line: (0..=2).map(|k| [a + (b - a) * f64::from(k) / 2.0, y]).collect() } }).collect()
}

/// A corner of a pane: where it is round the hall (in turns) and along its band.
#[derive(Clone, Copy)]
struct Corner {
    turn: f64,
    along: f64,
}

fn on_line(l: &[[f64; 2]], t: f64) -> [f64; 2] {
    let x = t.clamp(0.0, 1.0) * (l.len() - 1) as f64;
    let i = (x.floor() as usize).min(l.len() - 2);
    let f = x - i as f64;
    [l[i][0] + (l[i + 1][0] - l[i][0]) * f, l[i][1] + (l[i + 1][1] - l[i][1]) * f]
}

/// Panes round the middle, without what lies inside `hole` (under 0). `out` is a point on the side
/// that the glass faces away from. `uv` counts panes, so that a joint is wherever it is whole.
fn panes(bands: &[Band], around: usize, hole: &dyn Fn(DVec3) -> f64, up: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    for (row, b) in bands.iter().enumerate() {
        let at = |c: Corner| { let [r, y] = on_line(&b.line, c.along); let (s, k) = (c.turn * TAU).sin_cos(); v3(s * r, y, k * r) };
        let normal = |c: Corner| {
            if up {
                return DVec3::Y;
            }
            let (p, q) = (on_line(&b.line, (c.along - 0.02).max(0.0)), on_line(&b.line, (c.along + 0.02).min(1.0)));
            let (s, k) = (c.turn * TAU).sin_cos();
            // across the line, away from the middle; the flat bottom faces down
            let (dr, dy) = (q[0] - p[0], q[1] - p[1]);
            let n = if p[1] < SPRING - 1e-6 || q[1] < SPRING - 1e-6 { [-dy, dr] } else { [dy, -dr] };
            v3(s * n[0], n[1], k * n[0]).normalize_or(DVec3::Y)
        };
        let uv = |c: Corner| -> [f32; 2] {
            if b.panes == 0 {
                // one round pane: no joint of its own
                let (s, k) = (c.turn * TAU).sin_cos();
                let r = 0.46 * (1.0 - c.along);
                return [(0.5 + s * r) as f32, (row as f64 + 0.5 + k * r) as f32];
            }
            [(c.turn * b.panes as f64) as f32, (row as f64 + c.along) as f32]
        };
        let n = if b.panes == 0 { around } else { b.panes * (around / b.panes).max(1) };
        let k = b.line.len() - 1;
        let mut put = |poly: &[Corner]| {
            let first = m.vertices.len() as u32;
            for c in poly {
                m.vertices.push(PieceVertex { pos: at(*c).as_vec3().to_array(), normal: normal(*c).as_vec3().to_array(), uv: uv(*c), edge: 0.0 });
            }
            for i in 1..poly.len() as u32 - 1 {
                let p = [0, i as usize, i as usize + 1].map(|i| at(poly[i]));
                let (across, out) = ((p[1] - p[0]).cross(p[2] - p[0]), normal(poly[0]));
                if across.length() > 1e-9 {
                    m.indices.extend(if across.dot(out) > 0.0 { [first, first + i, first + i + 1] } else { [first, first + i + 1, first + i] });
                }
            }
        };
        for i in 0..n {
            for j in 0..k {
                let c = |a: usize, b: usize| Corner { turn: (i + a) as f64 / n as f64, along: (j + b) as f64 / k as f64 };
                let quad = [c(0, 0), c(1, 0), c(1, 1), c(0, 1)];
                let far = quad.map(|c| hole(at(c)));
                if far.iter().all(|d| *d >= 0.0) {
                    put(&quad);
                    continue;
                }
                // cut it on the very edge of the opening
                let mut left = Vec::new();
                for e in 0..4 {
                    let (a, b) = (quad[e], quad[(e + 1) % 4]);
                    if far[e] >= 0.0 {
                        left.push(a);
                    }
                    if (far[e] >= 0.0) != (far[(e + 1) % 4] >= 0.0) {
                        let mix = |t: f64| Corner { turn: a.turn + (b.turn - a.turn) * t, along: a.along + (b.along - a.along) * t };
                        let (mut lo, mut hi) = (0.0, 1.0);
                        for _ in 0..24 {
                            let t = 0.5 * (lo + hi);
                            if (hole(at(mix(t))) >= 0.0) == (far[e] >= 0.0) { lo = t; } else { hi = t; }
                        }
                        left.push(mix(0.5 * (lo + hi)));
                    }
                }
                if left.len() > 2 {
                    put(&left);
                }
            }
        }
    }
    seen(m)
}

/// A sheet through rows of points with their normals and places on the pane.
fn sheet(rows: &[Vec<(DVec3, DVec3, [f64; 2])>]) -> PieceMesh {
    let mut m = PieceMesh::default();
    let k = rows[0].len();
    for r in rows {
        for (p, n, uv) in r {
            m.vertices.push(PieceVertex { pos: p.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: uv.map(|x| x as f32), edge: 0.0 });
        }
    }
    for i in 0..rows.len() - 1 {
        for j in 0..k - 1 {
            let q = [i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j];
            let p = q.map(|q| rows[q / k][q % k].0);
            let out = rows[i][j].1;
            let turn = (p[1] - p[0]).cross(p[2] - p[0]).dot(out) < 0.0;
            for t in [[0, 1, 2], [0, 2, 3]] {
                let t = if turn { [t[0], t[2], t[1]] } else { t };
                m.indices.extend(t.map(|t| q[t] as u32));
            }
        }
    }
    seen(m)
}

/// A section swept through a closed or open line of frames: middle, and two ways across it.
fn sweep(line: &[(DVec3, DVec3, DVec3)], section: &[[f64; 2]]) -> PieceMesh {
    seen(bar(&line.iter().map(|(p, x, y)| section.iter().map(|s| *p + *x * s[0] + *y * s[1]).collect()).collect::<Vec<_>>()))
}

/// Round the middle at a height: outwards and up.
fn hoop(r: f64, y: f64, from: f64, to: f64, n: usize) -> Vec<(DVec3, DVec3, DVec3)> {
    (0..=n).map(|i| { let (s, c) = (from + (to - from) * i as f64 / n as f64).sin_cos(); let o = v3(s, 0.0, c); (o * r + DVec3::Y * y, o, DVec3::Y) }).collect()
}

/// The arcs round the middle at radius `r` that stay `gap` metres from the middle of every way.
fn between(ways: &[Way], r: f64, gap: f64) -> Vec<[f64; 2]> {
    if ways.is_empty() || gap >= r {
        return if ways.is_empty() { vec![[0.0, TAU]] } else { Vec::new() };
    }
    let half = (gap / r).asin();
    let mut at: Vec<f64> = ways.iter().map(|w| w.dir.x.atan2(w.dir.z).rem_euclid(TAU)).collect();
    at.sort_by(f64::total_cmp);
    (0..at.len()).map(|i| [at[i] + half, if i + 1 < at.len() { at[i + 1] } else { at[0] + TAU } - half]).filter(|a| a[1] - a[0] > 0.02).collect()
}

/// `fine` is 2 up close, 1 a little way off, 0 far away.
#[must_use]
pub fn hall(spec: &HallSpec, fine: u32, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x4A11) };
    let ways = spec.ways();
    let r = spec.radius;
    let around = [48, 96, 144][fine.min(2) as usize];
    let step = [15, 8, 5][fine.min(2) as usize];

    // the hall itself
    let hole = |p: DVec3| ways.iter().filter(|w| p.dot(w.dir) > 0.0).map(|w| p.dot(w.side).hypot(p.y - AXIS) - TUBE).fold(f64::MAX, f64::min);
    g.put(panes(&spec.bands(fine), around, &hole, false), Stuff::Glass, PANE);
    let edge = spec.reach(0.0) - 0.004;
    let first = (TAU * r / 2.7 / 12.0).round().max(1.0) * 12.0;
    let count = |r: f64| { let mut n = first; while n > 6.0 && TAU * r / n < 1.55 { n /= 2.0; } n as usize };
    g.put(panes(&flat(edge, 0.0, &count), around, &|_| 1.0, true), Stuff::Glass, DECK);

    let end = neck_end(r);
    for w in &ways {
        // where a line along the tunnel, `a` degrees from its top and `q` from its middle, meets the hall
        let meet = |a: f64, q: f64| {
            let (s, c) = a.to_radians().sin_cos();
            let (x, y) = (s * q, AXIS + c * q);
            let from = (spec.reach(y.max(SPRING - BOWL[1])).powi(2) - x * x).max(0.0).sqrt();
            (w.side * x + DVec3::Y * y, w.side * s + DVec3::Y * c, from)
        };
        let turns: Vec<f64> = (0..=360 / step).map(|i| f64::from(i * step)).collect();
        let neck: Vec<Vec<(DVec3, DVec3, [f64; 2])>> = turns.iter().map(|a| { let (p, n, from) = meet(*a, TUBE); (0..=3).map(|k| { let t = f64::from(k) / 3.0; (p + w.dir * (from + (end - from) * t), n, [a / 36.0 + 0.5, t]) }).collect() }).collect();
        g.put(sheet(&neck), Stuff::Glass, PANE);
        // the floor goes on through it
        let lane: Vec<Vec<(DVec3, DVec3, [f64; 2])>> = (0..=12).map(|i| { let x = LANE * (f64::from(i) / 6.0 - 1.0); let from = (edge * edge - x * x).sqrt(); [from, end].iter().enumerate().map(|(k, z)| (w.side * x + w.dir * *z, DVec3::Y, [(x + LANE) / 1.7233, k as f64])).collect() }).collect();
        g.put(sheet(&lane), Stuff::Glass, DECK);
        for x in [-2.5, 2.5] {
            let line: Vec<_> = [(edge * edge - x * x).sqrt() - 0.10, end].iter().map(|z| (w.side * x + w.dir * *z, w.side, DVec3::Y)).collect();
            g.put(sweep(&line, &[[-0.022, 0.004], [0.022, 0.004], [0.022, 0.030], [-0.022, 0.030]]), Stuff::Glass, ICE);
        }
        // a ring of glass along the joint, and light on both sides of it
        let ring = |section: &[[f64; 2]]| seen(bar(&turns.iter().map(|a| section.iter().map(|s| { let (p, _, from) = meet(*a, s[0]); p + w.dir * (from + s[1]) }).collect()).collect::<Vec<Vec<DVec3>>>()));
        g.put(ring(&[[3.385, -0.030], [3.185, -0.030], [3.170, -0.018], [3.170, 0.018], [3.185, 0.030], [3.385, 0.030]]), Stuff::Glass, EDGE);
        for z in [-1.0, 1.0] {
            g.put(ring(&[[3.372, z * 0.036], [3.356, z * 0.040], [3.356, z * 0.056], [3.372, z * 0.060]]), Stuff::Glass, ICE);
        }
    }

    // light along the edge of the floor
    for [a, b] in between(&ways, edge - 0.085, 2.5) {
        let n = ((b - a) / TAU * around as f64).ceil() as usize;
        g.put(sweep(&hoop(edge - 0.085, 0.0, a, b, n), &[[-0.022, 0.004], [0.022, 0.004], [0.022, 0.030], [-0.022, 0.030]]), Stuff::Glass, ICE);
    }
    // rings of glass in the roof, over the tunnels and round the topmost pane
    let rows = spec.bands(0).iter().filter(|b| b.line[0][1] >= SPRING - 1e-9 && b.line[b.line.len() - 1][1] > SPRING).count();
    let over = (0..rows).find(|i| spec.wall(*i as f64 / rows as f64)[1] > AXIS + TUBE + 0.3).unwrap_or(rows - 1);
    for i in [over, rows - 1] {
        let t = i as f64 / rows as f64;
        let ([q, y], [q1, y1]) = (spec.wall(t), spec.wall(t + 0.004));
        let along = v3(q1 - q, y1 - y, 0.0).normalize();
        let line: Vec<_> = hoop(q, y, 0.0, TAU, around).into_iter().map(|(p, o, up)| (p, up * -along.x + o * along.y, o * along.x + up * along.y)).collect();
        g.put(sweep(&line, &[[-0.015, -0.030], [-0.215, -0.030], [-0.230, -0.018], [-0.230, 0.018], [-0.215, 0.030], [-0.015, 0.030]]), Stuff::Glass, EDGE);
        for z in [-1.0, 1.0] {
            g.put(sweep(&line, &[[-0.028, z * 0.036], [-0.044, z * 0.040], [-0.044, z * 0.056], [-0.028, z * 0.060]]), Stuff::Glass, ICE);
        }
        if i == rows - 1 && over == rows - 1 {
            break;
        }
    }

    bearing(&mut g, r, around);
    benches(&mut g, &ways, r, fine);
    m
}

/// White steel under the edge of the bowl, and the legs it stands on. Nothing is in the way of the
/// view down through the floor.
fn bearing(g: &mut Gear, r: f64, around: usize) {
    let y = SPRING - BOWL[1] - 0.09;
    let steel = (Stuff::PaintedSteel, coat(0));
    let (q, legs) = (r - BOWL[0] - 0.3, (r * 1.1).round());
    g.put(sweep(&hoop(q, y, 0.0, TAU, around), &[[-0.045, -0.08], [0.045, -0.08], [0.045, 0.08], [-0.045, 0.08]]), steel.0, steel.1);
    for i in 0..legs as usize {
        let (s, c) = (TAU * (i as f64 + 0.5) / legs).sin_cos();
        let at = |y: f64| v3(s * q, y, c * q);
        g.put(seen(spar(at(-2.6), at(y - 0.06), [0.055, 0.050])), steel.0, steel.1);
    }
}

/// Seats of bent slats in arcs that leave the ways free, on glass blades.
fn benches(g: &mut Gear, ways: &[Way], r: f64, fine: u32) {
    if fine == 0 {
        return;
    }
    let q = if r > 10.0 { r * 0.62 } else { r * 0.72 };
    for [a, b] in between(ways, q, 3.0 + 0.6 * r / 15.0) {
        // long arcs in pieces that one can walk between
        let long = (b - a) * q;
        let parts = (long / 7.5).round().max(1.0);
        for k in 0..parts as usize {
            let (a, b) = (a + (b - a) * (k as f64 / parts) + 0.55 / q, a + (b - a) * ((k + 1) as f64 / parts) - 0.55 / q);
            if (b - a) * q < 1.2 {
                continue;
            }
            let n = ((b - a) * q / 0.35).ceil() as usize;
            for s in 0..5 {
                let (x, bow) = (f64::from(s) * 0.095 - 0.19, 0.012 * (f64::from(s) - 2.0).powi(2) / 4.0);
                let lift = 0.0015 * (g.r.next() - 0.5);
                g.put(sweep(&hoop(q + x, 0.43 + bow + lift, a, b, n), &[[-0.040, -0.014], [0.040, -0.014], [0.040, 0.008], [0.034, 0.014], [-0.034, 0.014], [-0.040, 0.008]]), Stuff::Timber, 0.0);
            }
            let feet = ((b - a) * q / 1.3).round().max(1.0) as usize;
            for i in 0..=feet {
                let t = a + (b - a) * (0.06 + 0.88 * i as f64 / feet as f64);
                let d = 0.011 / q;
                g.put(sweep(&hoop(q, 0.0, t - d, t + d, 1), &[[-0.15, 0.002], [0.15, 0.002], [0.21, 0.414], [-0.21, 0.414]]), Stuff::Glass, CLEAR);
            }
            g.put(sweep(&hoop(q, 0.405, a + 0.02, b - 0.02, n), &[[-0.010, -0.006], [0.010, -0.006], [0.010, 0.006], [-0.010, 0.006]]), Stuff::Glass, ICE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hall_is_closed_but_for_its_ways() {
        for spec in [HallSpec { roof: Roof::Dome, radius: 15.0, ways: vec![80.0, 262.0] }, HallSpec { roof: Roof::Drum, radius: 7.5, ways: vec![0.0, 95.0, 268.0] }] {
            let glass = |fine| { let ways = spec.ways(); let hole = |p: DVec3| ways.iter().filter(|w| p.dot(w.dir) > 0.0).map(|w| p.dot(w.side).hypot(p.y - AXIS) - TUBE).fold(f64::MAX, f64::min); panes(&spec.bands(fine), 144, &hole, false) };
            let m = glass(2);
            // every edge that only one triangle has lies on the rim of a way
            let key = |i: u32| m.vertices[i as usize].pos.map(|x| (x * 500.0).round() as i64);
            let mut edges = std::collections::BTreeMap::new();
            for t in m.indices.chunks_exact(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    let (a, b) = (key(a), key(b));
                    if a != b {
                        *edges.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0) += 1;
                    }
                }
            }
            let ways = spec.ways();
            let open: Vec<_> = edges.iter().filter(|(_, n)| **n == 1).filter(|((a, b), _)| {
                [a, b].iter().any(|p| { let p = DVec3::from(p.map(|x| x as f64 / 500.0)); !ways.iter().any(|w| p.dot(w.dir) > 0.0 && (p.dot(w.side).hypot(p.y - AXIS) - TUBE).abs() < 0.02) })
            }).collect();
            assert!(open.is_empty(), "{:?}: {} open edges, {:?}", spec.roof, open.len(), open.first());
            // glass looks out of the hall
            let middle = DVec3::Y * 1.0;
            for t in m.indices.chunks_exact(3) {
                let p = [0, 1, 2].map(|i| DVec3::from(m.vertices[t[i] as usize].pos.map(f64::from)));
                assert!((p[1] - p[0]).cross(p[2] - p[0]).dot((p[0] + p[1] + p[2]) / 3.0 - middle) > 0.0, "{p:?} looks in");
            }
        }
    }
}
