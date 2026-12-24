// SPDX-License-Identifier: MPL-2.0
//! The street plan: avenues and ring roads first, then the small streets of every district in
//! the way that district grew, and the blocks between them.
//!
//! The old town lies in rings round its square and the avenues leave it in all directions; the
//! districts between the avenues have grids of their own, each turned and spaced differently, so
//! that they meet at the avenues in odd corners and small squares. Lines of a grid are rows of a
//! map from (row, place along it) to the ground, whether the rows are rings or straight. The
//! blocks are the faces of the net of all streets, drawn in by the width of the street at each side.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use bevy_math::{DVec2, IVec2, Vec2};

use crate::plan::{AVENUES, Avenue, DISTRICTS, District, LANDMARKS, PLAZA, Quarter};

/// How the small streets of a district lie.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Manner {
    /// Turn of the rows against the map, or rings round the main square.
    pub turn: Option<f64>,
    /// Length and depth of a block between the kerbs.
    pub block: DVec2,
    /// Kerb to the middle of the road, and width of the pavement; 0 for lanes without one.
    pub half: f64,
    pub walk: f64,
    /// Metres the rows swing to the side.
    pub bend: f64,
    /// Share of cross streets that were never built.
    pub missing: f64,
    /// Cross streets do not go on in the next row.
    pub staggered: bool,
}

impl Manner {
    #[must_use]
    pub fn of(d: &District) -> Self {
        let m = |turn: f64, u: f64, v: f64, half: f64, walk: f64, bend: f64, missing: f64, staggered: bool| Self { turn: Some(turn), block: DVec2::new(u, v), half, walk, bend, missing, staggered };
        match (d.quarter, d.name) {
            (Quarter::NewYork, _) => m(0.0, 1e6, 1e6, 5.5, 4.6, 0.0, 0.0, false),
            (_, "Barrio Viejo") => Self { turn: None, ..m(0.0, 82.0, 56.0, 4.6, 3.6, 0.0, 0.10, true) },
            (_, "Yungay") => m(0.02, 104.0, 74.0, 5.6, 4.2, 4.0, 0.12, false),
            (_, "Providencia") => m(-0.62, 112.0, 70.0, 5.6, 4.2, 9.0, 0.15, false),
            (_, "Barrio Italia") => m(0.42, 96.0, 62.0, 5.2, 3.8, 8.0, 0.14, false),
            (Quarter::OldEurope, _) => m(0.1, 100.0, 66.0, 5.4, 4.0, 6.0, 0.12, false),
            (Quarter::SanFrancisco, _) => m(0.12, 118.0, 52.0, 5.6, 3.6, 3.0, 0.08, false),
            // two rows of houses back to back, with nothing to spare
            (Quarter::Medina, _) => m(0.35, 52.0, 29.5, 1.9, 0.0, 13.0, 0.22, true),
            (Quarter::Mosques, _) => m(-0.12, 54.0, 29.5, 1.9, 0.0, 11.0, 0.20, true),
            (Quarter::MainStreet, _) => m(0.05, 92.0, 56.0, 5.4, 3.4, 5.0, 0.10, false),
            (Quarter::Suburb, "La Reina") => m(0.5, 140.0, 64.0, 4.4, 2.0, 30.0, 0.25, true),
            (Quarter::Suburb, "Los Olivos") => m(-0.35, 150.0, 66.0, 4.4, 2.0, 34.0, 0.28, true),
            (Quarter::Suburb, _) => m(1.25, 150.0, 66.0, 4.6, 2.0, 28.0, 0.25, true),
            (Quarter::BeachTown, _) => m(1.5, 110.0, 56.0, 4.2, 2.0, 10.0, 0.15, true),
            (Quarter::Farms, _) => m(0.06, 300.0, 200.0, 2.6, 0.0, 26.0, 0.06, true),
        }
    }
}

/// One street or avenue without a gap in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Way {
    /// Avenues have a name of their own.
    pub name: Option<&'static str>,
    /// District, whether it runs along the rows, and its number there.
    pub district: usize,
    pub along: bool,
    pub number: usize,
    pub half: f64,
    pub walk: f64,
    pub line: Vec<DVec2>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    Houses,
    Park,
    /// Index into [`Streets::plots`].
    Landmark(usize),
    /// Something else plans it: Midtown.
    Own,
}

/// The ground between streets. Its lines run with the block on the side of `(-dz, dx)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub district: usize,
    pub what: Use,
    pub kerb: Vec<DVec2>,
    /// Behind the pavement, with sharp corners; empty when the block is too small for one.
    pub lot: Vec<DVec2>,
    /// Width of its pavement.
    pub walk: f64,
}

/// A place kept for a large building.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plot {
    /// Index into [`LANDMARKS`].
    pub landmark: usize,
    pub district: usize,
    pub at: DVec2,
    pub yaw: f64,
    /// Half width along the front and half depth of the plot, kerb to kerb.
    pub half: DVec2,
}

impl Plot {
    /// From the middle: along the front to the right, and towards the front.
    #[must_use]
    pub fn local(&self, p: DVec2) -> DVec2 {
        let (s, c) = self.yaw.sin_cos();
        let d = p - self.at;
        DVec2::new(d.x * c - d.y * s, d.x * s + d.y * c)
    }
    /// Back from [`Self::local`].
    #[must_use]
    pub fn world(&self, p: DVec2) -> DVec2 {
        let (s, c) = self.yaw.sin_cos();
        self.at + DVec2::new(p.x * c + p.y * s, -p.x * s + p.y * c)
    }
    /// Metres outside the plot, negative inside.
    #[must_use]
    pub fn out(&self, p: DVec2) -> f64 {
        let q = self.local(p).abs() - self.half;
        q.max(DVec2::ZERO).length() + q.max_element().min(0.0)
    }
    fn ring(&self, grow: f64) -> Vec<DVec2> {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(x, y)| self.world((self.half + grow) * DVec2::new(x, y))).to_vec()
    }
}

/// Side of the squares of [`Streets::inside`].
const CELL: f64 = 6.0;

/// The whole plan.
#[derive(Clone, Debug, Default)]
pub struct Streets {
    pub ways: Vec<Way>,
    pub blocks: Vec<Block>,
    pub plots: Vec<Plot>,
    /// Where streets meet: the place and the widest half width there.
    pub junctions: Vec<(DVec2, f64)>,
    inside: HashMap<IVec2, f32>,
}

fn dice(a: u32, b: u32) -> f64 {
    let h = (a.wrapping_mul(0x9e37_79b9) ^ b).wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
}

/// Slow, smooth noise from -1 to 1.
fn sway(x: f64, seed: u32) -> f64 {
    let i = x.floor();
    let t = x - i;
    let at = |k: f64| dice(seed, (k as i64) as u32) * 2.0 - 1.0;
    at(i) + (at(i + 1.0) - at(i)) * t * t * (3.0 - 2.0 * t)
}

fn cross(a: DVec2, b: DVec2) -> f64 {
    a.perp_dot(b)
}

fn near(p: DVec2, a: DVec2, b: DVec2) -> DVec2 {
    a + (b - a) * ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0)
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| cross(p[i], p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

fn holds(poly: &[DVec2], p: DVec2) -> bool {
    let n = poly.len();
    (0..n).filter(|&i| { let (a, b) = (poly[i], poly[(i + 1) % n]); (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) }).count() % 2 == 1
}

/// The points of a line with `step` metres between them, corners included.
fn stepped(line: &[DVec2], step: f64) -> Vec<DVec2> {
    let mut out = vec![line[0]];
    for w in line.windows(2) {
        let n = (w[0].distance(w[1]) / step).ceil().max(1.0) as u32;
        out.extend((1..=n).map(|i| w[0].lerp(w[1], f64::from(i) / f64::from(n))));
    }
    out
}

/// Leaves out points on a straight stretch.
fn thin(line: &[DVec2]) -> Vec<DVec2> {
    let mut out: Vec<DVec2> = vec![line[0]];
    let mut from = 0;
    for i in 1..line.len() - 1 {
        let (a, b) = (line[from], line[i + 1]);
        if a.distance(b) > 60.0 || line[from + 1..=i].iter().any(|&p| near(p, a, b).distance(p) > 0.06) {
            out.push(line[i]);
            from = i;
        }
    }
    out.push(line[line.len() - 1]);
    out
}

impl Avenue {
    /// The line it runs along; ring roads swing through their pins.
    fn line(&self) -> Vec<DVec2> {
        let p: Vec<DVec2> = self.pins.iter().map(|&p| DVec2::from(p)).collect();
        if !self.round {
            return p;
        }
        let n = p.len();
        let closed = p[0] == p[n - 1];
        let at = |i: isize| if closed { p[i.rem_euclid(n as isize - 1) as usize] } else { p[i.clamp(0, n as isize - 1) as usize] };
        let mut out = vec![p[0]];
        for i in 0..n as isize - 1 {
            let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            let k = (b.distance(c) / 18.0).ceil().max(1.0) as u32;
            out.extend((1..=k).map(|j| {
                let t = f64::from(j) / f64::from(k);
                0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)
            }));
        }
        out
    }
}

/// Outline of a district along the avenues that bound it, and which stretches no avenue follows.
fn rim(d: &District) -> (Vec<DVec2>, Vec<[DVec2; 2]>) {
    let (mut out, mut open) = (Vec::new(), Vec::new());
    let n = d.outline.len();
    for i in 0..n {
        let (a, b) = (DVec2::from(Vec2::from(d.outline[i]).as_dvec2()), Vec2::from(d.outline[(i + 1) % n]).as_dvec2());
        let mut found = None;
        for v in AVENUES {
            let on = |p: DVec2| v.pins.iter().position(|&q| DVec2::from(q) == p);
            let line = v.line();
            let closed = v.pins[0] == v.pins[v.pins.len() - 1];
            if let (Some(i), Some(j)) = (on(a), on(b))
                && (i.abs_diff(j) == 1 || closed && i.abs_diff(j) == v.pins.len() - 2)
            {
                let k = |p: DVec2| line.iter().position(|&q| q.distance(p) < 1e-6).unwrap_or(0);
                let (mut s, mut e) = (k(a), k(b));
                if closed && i.abs_diff(j) > 1 {
                    if s == 0 { s = line.len() - 1 } else { e = line.len() - 1 }
                }
                found = Some(if s < e { line[s..e].to_vec() } else { line[e + 1..=s].iter().rev().copied().collect() });
            }
        }
        match found {
            Some(l) => out.extend(l),
            None => {
                out.push(a);
                open.push([a, b]);
            }
        }
    }
    (out, open)
}

struct Raw {
    name: Option<&'static str>,
    district: usize,
    along: bool,
    number: usize,
    half: f64,
    walk: f64,
    line: Vec<DVec2>,
}

/// The rows of a district and the cross streets between them, before they are cut to its outline.
fn lattice(m: &Manner, d: usize, rim: &[DVec2], avenues: &[(Vec<DVec2>, f64)]) -> Vec<(bool, usize, Vec<DVec2>)> {
    let seed = d as u32 * 101 + 7;
    let mid = (rim.iter().fold(DVec2::MAX, |a, &b| a.min(b)) + rim.iter().fold(DVec2::MIN, |a, &b| a.max(b))) * 0.5;
    let mut out = Vec::new();
    let pitch = m.block + 2.0 * m.half;
    let Some(turn) = m.turn else {
        // rings, none of them round
        let round = |r: f64, a: f64| PLAZA + DVec2::new(a.cos(), a.sin()) * r * (1.0 + 0.045 * (2.0 * a + 0.6).sin() + 0.03 * (3.0 * a + r / 160.0).sin());
        let radii: Vec<f64> = (0..11).map(|j| 52.0 + pitch.y * (f64::from(j) + 0.18 * dice(seed, j as u32))).collect();
        for (j, &r) in radii.iter().enumerate() {
            let n = (r * 6.3 / 12.0).ceil() as u32;
            if j > 0 {
                out.push((true, j, (0..=n).map(|i| round(r, f64::from(i) / f64::from(n) * std::f64::consts::TAU)).collect()));
            }
            let Some(&next) = radii.get(j + 1) else { break };
            let k = ((r + next) * std::f64::consts::PI / pitch.x).round() as u32;
            for i in 0..k {
                let a = (f64::from(i) + 0.35 * dice(seed + 9, j as u32 * 64 + i)) / f64::from(k) * std::f64::consts::TAU + j as f64;
                let (p, q) = (round(r, a), round(next, a + 0.03));
                let clear = avenues.iter().all(|(l, _)| l.windows(2).all(|w| near((p + q) * 0.5, w[0], w[1]).distance((p + q) * 0.5) > 30.0));
                if clear && dice(seed + 3, j as u32 * 64 + i) > m.missing {
                    out.push((false, j * 100 + i as usize, vec![p, q]));
                }
            }
        }
        return out;
    };
    let reach = rim.iter().map(|p| p.distance(mid)).fold(0.0, f64::max) + 40.0;
    let (s, c) = turn.sin_cos();
    let rows = (reach / pitch.y).ceil() as i32;
    let vs: Vec<f64> = (-rows..=rows).map(|j| (f64::from(j) + 0.16 * (dice(seed, j as u32) - 0.5)) * pitch.y).collect();
    let at = |j: usize, u: f64| {
        // the swing that all rows share, and a little that is each row's own
        let v = vs[j] + m.bend * (sway(u / 190.0 + vs[j] / 900.0, seed + 1) + 0.35 * sway(u / 75.0, seed + 40 + j as u32));
        mid + DVec2::new(c * u + s * v, -s * u + c * v)
    };
    let steps = (reach / 12.0).ceil() as i32;
    let cols = (reach / pitch.x).ceil() as i32;
    let col = |k: i32, j: usize| {
        let own = if m.staggered { 0.8 * dice(seed + 5, j as u32) + 0.24 * dice(seed + 6, (k as u32).wrapping_mul(97).wrapping_add(j as u32)) } else { 0.2 * dice(seed + 6, k as u32) };
        (f64::from(k) + own) * pitch.x
    };
    for j in 0..vs.len() {
        out.push((true, j, (-steps..=steps).map(|i| at(j, f64::from(i) * 12.0)).collect()));
    }
    for k in -cols..=cols {
        let mut run: Vec<DVec2> = Vec::new();
        for j in 0..vs.len() - 1 {
            let u = col(k, j);
            let gone = dice(seed + 3, ((k + 500) as u32).wrapping_mul(131) + j as u32) < m.missing;
            if !gone {
                if run.is_empty() {
                    run.push(at(j, u));
                }
                run.push(at(j + 1, u));
            }
            if (gone || m.staggered || j + 2 == vs.len()) && run.len() > 1 {
                out.push((false, (k + cols) as usize, std::mem::take(&mut run)));
            }
        }
    }
    out
}

/// Finds a place for every landmark, as near as possible to where it is wanted.
fn plots(rims: &[(Vec<DVec2>, Vec<[DVec2; 2]>)], avenues: &[(Vec<DVec2>, f64)]) -> Vec<Plot> {
    let mut out: Vec<Plot> = Vec::new();
    for (k, l) in LANDMARKS.iter().enumerate() {
        let Some(d) = DISTRICTS.iter().position(|d| d.name == l.district) else { continue };
        let m = Manner::of(&DISTRICTS[d]);
        let wish = DVec2::from(l.at);
        let half = DVec2::from(l.size) * 0.5 + l.clear;
        let good = |p: &Plot| {
            let corners = p.ring(m.half + 4.0);
            corners.iter().all(|&c| holds(&rims[d].0, c) && rims[d].1.iter().all(|e| near(c, e[0], e[1]).distance(c) > 12.0))
                && out.iter().all(|q| corners.windows(2).all(|w| (0..=8).all(|i| q.out(w[0].lerp(w[1], f64::from(i) / 8.0)) > 30.0)) && q.ring(0.0).iter().all(|&c| p.out(c) > 30.0))
                && avenues.iter().all(|(line, w)| stepped(line, 12.0).iter().all(|&a| p.out(a) > w + 22.0))
        };
        let place = (0..4000u32).find_map(|i| {
            let (r, a) = (f64::from(i).sqrt() * 8.0, f64::from(i) * 2.4);
            let at = wish + DVec2::new(a.cos(), a.sin()) * r;
            // the front looks along the district's rows, or at the main square
            let own = m.turn.unwrap_or_else(|| { let to = PLAZA - at; to.x.atan2(to.y) });
            let p = Plot { landmark: k, district: d, at, yaw: own + l.turns * std::f64::consts::FRAC_PI_2, half };
            good(&p).then_some(p)
        });
        out.extend(place);
    }
    out
}

/// The parts of a line where `ok` holds, a little longer than that so that they reach what stopped them.
fn cut(line: &[DVec2], ok: &dyn Fn(DVec2, DVec2) -> bool) -> Vec<Vec<DVec2>> {
    let line = stepped(line, 8.0);
    let mut out = Vec::new();
    let mut run: Vec<DVec2> = Vec::new();
    let mut last = false;
    for w in line.windows(2) {
        let dir = (w[1] - w[0]).normalize_or(DVec2::X);
        let edge = |from: DVec2, to: DVec2| {
            // `from` is good, `to` is not
            let (mut a, mut b) = (from, to);
            for _ in 0..14 {
                let m = (a + b) * 0.5;
                if ok(m, dir) { a = m } else { b = m }
            }
            a + (to - from).normalize_or(DVec2::ZERO) * 1.6
        };
        let (a, b) = (if run.is_empty() { ok(w[0], dir) } else { last }, ok(w[1], dir));
        match (a, b) {
            (true, true) => {
                if run.is_empty() {
                    run.push(w[0]);
                }
                run.push(w[1]);
            }
            (true, false) => {
                if run.is_empty() {
                    run.push(w[0]);
                }
                run.push(edge(w[0], w[1]));
                out.push(std::mem::take(&mut run));
            }
            (false, true) => run = vec![edge(w[1], w[0]), w[1]],
            _ => {}
        }
        last = b;
    }
    if run.len() > 1 {
        out.push(run);
    }
    out.into_iter().filter(|r| r.len() > 1).map(|r| thin(&r)).collect()
}

/// All lines cut at every place where they meet.
struct Net {
    nodes: Vec<DVec2>,
    grid: HashMap<IVec2, Vec<usize>>,
    /// Nodes along each line.
    runs: Vec<Vec<usize>>,
}

const SNAP: f64 = 2.2;

impl Net {
    fn node(&mut self, p: DVec2) -> usize {
        let c = (p / 8.0).floor().as_ivec2();
        let close = (-1..=1).flat_map(|j| (-1..=1).map(move |i| c + IVec2::new(i, j))).filter_map(|c| self.grid.get(&c)).flatten().copied();
        if let Some(k) = close.filter(|&k| self.nodes[k].distance(p) < SNAP).min_by(|&a, &b| self.nodes[a].distance(p).total_cmp(&self.nodes[b].distance(p))) {
            return k;
        }
        self.nodes.push(p);
        self.grid.entry(c).or_default().push(self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    fn new(raw: &[Raw]) -> Self {
        let mut n = Self { nodes: Vec::new(), grid: HashMap::new(), runs: Vec::new() };
        let segs: Vec<(usize, DVec2, DVec2)> = raw.iter().enumerate().flat_map(|(k, r)| r.line.windows(2).map(move |w| (k, w[0], w[1]))).collect();
        let mut cells: HashMap<IVec2, Vec<usize>> = HashMap::new();
        for (i, s) in segs.iter().enumerate() {
            let (lo, hi) = (((s.1.min(s.2) - SNAP) / 40.0).floor().as_ivec2(), ((s.1.max(s.2) + SNAP) / 40.0).floor().as_ivec2());
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    cells.entry(IVec2::new(x, y)).or_default().push(i);
                }
            }
        }
        let mut cuts: Vec<Vec<DVec2>> = segs.iter().map(|s| vec![s.1, s.2]).collect();
        let mut keys: Vec<_> = cells.keys().copied().collect();
        keys.sort_by_key(|k| k.to_array());
        let mut done = HashSet::new();
        for key in keys {
            let list = &cells[&key];
            for (x, &i) in list.iter().enumerate() {
                for &j in &list[x + 1..] {
                    if !done.insert((i, j)) {
                        continue;
                    }
                    let ((ki, a, b), (kj, c, d)) = (segs[i], segs[j]);
                    if ki == kj && i.abs_diff(j) == 1 {
                        continue;
                    }
                    for (p, q) in [(a, j), (b, j), (c, i), (d, i)] {
                        if near(p, segs[q].1, segs[q].2).distance(p) < SNAP {
                            cuts[q].push(p);
                        }
                    }
                    let den = cross(b - a, d - c);
                    if den.abs() < 1e-9 {
                        continue;
                    }
                    let (t, u) = (cross(c - a, d - c) / den, cross(c - a, b - a) / den);
                    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                        let p = a + (b - a) * t;
                        cuts[i].push(p);
                        cuts[j].push(p);
                    }
                }
            }
        }
        // the avenues come first, so that streets give way to them
        let mut at = 0;
        for r in raw {
            let mut run: Vec<usize> = Vec::new();
            for _ in 1..r.line.len() {
                let (_, a, b) = segs[at];
                let mut c = std::mem::take(&mut cuts[at]);
                c.sort_by(|p, q| (*p - a).dot(b - a).total_cmp(&(*q - a).dot(b - a)));
                for p in c {
                    let k = n.node(p);
                    if run.last() != Some(&k) && !(run.len() > 1 && run[run.len() - 2] == k) {
                        run.push(k);
                    }
                }
                at += 1;
            }
            n.runs.push(run);
        }
        n
    }
}

/// A face drawn in by a width of its own at every side; `None` when nothing is left.
fn inset(mut face: Vec<(DVec2, f64)>) -> Option<Vec<DVec2>> {
    for _ in 0..60 {
        let n = face.len();
        if n < 3 {
            return None;
        }
        // straight on with the same width
        if let Some(i) = (0..n).find(|&i| {
            let (a, b, c) = (face[(i + n - 1) % n], face[i], face[(i + 1) % n]);
            (a.1 - b.1).abs() < 0.01 && near(b.0, a.0, c.0).distance(b.0) < 0.05 && (b.0 - a.0).dot(c.0 - b.0) > 0.0
        }) {
            face.remove(i);
            continue;
        }
        let dir = |i: usize| (face[(i + 1) % n].0 - face[i].0).normalize_or(DVec2::X);
        let inward = |d: DVec2| DVec2::new(-d.y, d.x);
        let out: Vec<DVec2> = (0..n)
            .map(|i| {
                let (a, b) = ((i + n - 1) % n, i);
                let (da, db, wa, wb) = (dir(a), dir(b), face[a].1, face[b].1);
                let (p, q) = (face[i].0 + inward(da) * wa, face[i].0 + inward(db) * wb);
                let den = cross(da, db);
                let m = if den.abs() < 0.03 { (p + q) * 0.5 } else { p + da * (cross(q - p, db) / den) };
                let (far, most) = (m - face[i].0, 5.0 * wa.max(wb));
                if den < 0.0 && far.length() > most { face[i].0 + far * (most / far.length()) } else { m }
            })
            .collect();
        // sides that turned over are gone
        let flipped = (0..n).filter(|&i| (out[(i + 1) % n] - out[i]).dot(dir(i)) <= 0.0).min_by(|&a, &b| {
            let l = |i: usize| face[i].0.distance(face[(i + 1) % n].0);
            l(a).total_cmp(&l(b))
        });
        let Some(i) = flipped else { return Some(out) };
        if n == 3 {
            return None;
        }
        // its neighbours run on until they meet
        let (a, b) = ((i + n - 1) % n, (i + 1) % n);
        let (da, db) = (dir(a), dir(b));
        let den = cross(da, db);
        let meet = if den.abs() < 0.05 { (face[i].0 + face[b].0) * 0.5 } else { face[i].0 + da * (cross(face[b].0 - face[i].0, db) / den) };
        let near_by = meet.distance(face[i].0) < 60.0;
        face[b].0 = if near_by { meet } else { (face[i].0 + face[b].0) * 0.5 };
        face.remove(i);
    }
    None
}

/// Corners cut to a curve, as kerbs are.
fn rounded(p: &[DVec2], r: f64) -> Vec<DVec2> {
    let n = p.len();
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
        let (u, v) = ((a - b).normalize_or(DVec2::X), (c - b).normalize_or(DVec2::Y));
        if -u.dot(v) > 0.93 {
            out.push(b);
            continue;
        }
        let back = r.min(a.distance(b) * 0.4).min(b.distance(c) * 0.4);
        let (s, e) = (b + u * back, b + v * back);
        out.extend((0..=4).map(|k| f64::from(k) / 4.0).map(|t| s * (1.0 - t) * (1.0 - t) + b * 2.0 * t * (1.0 - t) + e * t * t));
    }
    out
}

/// The shared island's street plan.
#[must_use]
pub fn streets() -> &'static Streets {
    static PLAN: OnceLock<Streets> = OnceLock::new();
    PLAN.get_or_init(Streets::plan)
}

impl Streets {
    /// Draws the plan. It is the same every time.
    #[must_use]
    pub fn plan() -> Self {
        let avenues: Vec<(Vec<DVec2>, f64)> = AVENUES.iter().map(|a| (a.line(), a.half)).collect();
        let rims: Vec<_> = DISTRICTS.iter().map(rim).collect();
        let plots = plots(&rims, &avenues);
        let mut raw: Vec<Raw> = AVENUES
            .iter()
            .zip(&avenues)
            .enumerate()
            .map(|(k, (a, l))| Raw { name: Some(a.name), district: 0, along: true, number: k, half: a.half, walk: a.walk, line: l.0.clone() })
            .collect();
        for (d, (district, (rim, open))) in DISTRICTS.iter().zip(&rims).enumerate() {
            let m = Manner::of(district);
            let mut add = |along, number, line| raw.push(Raw { name: None, district: d, along, number, half: m.half, walk: m.walk, line });
            for (k, e) in open.iter().enumerate() {
                add(true, 200 + k, e.to_vec());
            }
            if district.quarter == Quarter::NewYork {
                continue;
            }
            let own: Vec<&Plot> = plots.iter().filter(|p| p.district == d).collect();
            for (k, p) in own.iter().enumerate() {
                add(true, 300 + k, p.ring(m.half));
            }
            let borders: Vec<[DVec2; 2]> = (0..rim.len()).map(|i| [rim[i], rim[(i + 1) % rim.len()]]).chain(avenues.iter().flat_map(|a| a.0.windows(2).map(|w| [w[0], w[1]]))).collect();
            let far = 0.36 * m.block.y;
            let ok = |p: DVec2, dir: DVec2| {
                holds(rim, p)
                    && own.iter().all(|q| q.out(p) > m.half)
                    && !own.iter().any(|q| q.out(p) < far && { let l = q.local(p).abs() - q.half; let side = if l.x > l.y { DVec2::Y } else { DVec2::X }; (q.world(side) - q.at).dot(dir).abs() > 0.9 })
                    && !borders.iter().any(|b| (b[1] - b[0]).normalize_or(DVec2::X).dot(dir).abs() > 0.92 && near(p, b[0], b[1]).distance(p) < far)
            };
            for (along, number, line) in lattice(&m, d, rim, &avenues) {
                for part in cut(&line, &ok) {
                    add(along, number, part);
                }
            }
        }

        let net = Net::new(&raw);
        // pieces between two nodes, the widest street first
        let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
        for (k, r) in net.runs.iter().enumerate() {
            for w in r.windows(2) {
                let e = edges.entry((w[0].min(w[1]), w[0].max(w[1]))).or_insert(k);
                if raw[k].half > raw[*e].half {
                    *e = k;
                }
            }
        }
        // nothing ends blind, except an avenue that leaves the city
        let mut degree = vec![0; net.nodes.len()];
        let mut keys: Vec<_> = edges.keys().copied().collect();
        keys.sort_unstable();
        for e in &keys {
            degree[e.0] += 1;
            degree[e.1] += 1;
        }
        loop {
            let before = keys.len();
            keys.retain(|e| {
                let blind = (degree[e.0] == 1 || degree[e.1] == 1) && raw[edges[e]].name.is_none();
                if blind {
                    degree[e.0] -= 1;
                    degree[e.1] -= 1;
                    edges.remove(e);
                }
                !blind
            });
            if keys.len() == before {
                break;
            }
        }

        // faces: at every node take the next street round
        let mut round: Vec<Vec<usize>> = vec![Vec::new(); net.nodes.len()];
        for e in &keys {
            round[e.0].push(e.1);
            round[e.1].push(e.0);
        }
        for (k, r) in round.iter_mut().enumerate() {
            let a = |j: usize| { let d = net.nodes[j] - net.nodes[k]; d.y.atan2(d.x) };
            r.sort_by(|&i, &j| a(i).total_cmp(&a(j)));
        }
        let mut seen = HashSet::new();
        let mut faces: Vec<Vec<usize>> = Vec::new();
        for e in &keys {
            for start in [(e.0, e.1), (e.1, e.0)] {
                let mut face = Vec::new();
                let (mut a, mut b) = start;
                while seen.insert((a, b)) {
                    face.push(a);
                    let r = &round[b];
                    let i = r.iter().position(|&x| x == a).unwrap_or(0);
                    (a, b) = (b, r[(i + r.len() - 1) % r.len()]);
                }
                if face.len() > 2 {
                    faces.push(face);
                }
            }
        }

        let mut s = Self { plots, ..Default::default() };
        let mut alive: HashSet<(usize, usize)> = HashSet::new();
        for face in &faces {
            let p: Vec<DVec2> = face.iter().map(|&k| net.nodes[k]).collect();
            let size = area(&p);
            if size < 60.0 {
                continue;
            }
            let middle = p.iter().sum::<DVec2>() / p.len() as f64;
            let probe = if holds(&p, middle) { middle } else { p[0].lerp(p[1], 0.5) + (p[1] - p[0]).normalize_or(DVec2::X).perp() * 2.0 };
            let Some(d) = rims.iter().position(|r| holds(&r.0, probe)) else { continue };
            let m = Manner::of(&DISTRICTS[d]);
            // the city frays towards the land
            let plot = s.plots.iter().position(|q| q.out(probe) < 0.0 && size < q.half.x * q.half.y * 4.0 + 6000.0);
            let own = DISTRICTS[d].quarter == Quarter::NewYork;
            let edge = rims[d].1.iter().map(|e| near(middle, e[0], e[1]).distance(middle)).fold(f64::MAX, f64::min);
            let ragged = 55.0 + 75.0 * sway(middle.x / 140.0 + middle.y / 310.0, 77);
            if !own && plot.is_none() && edge < ragged {
                continue;
            }
            let n = face.len();
            let sides = (0..n).map(|i| {
                let (a, b) = (face[i], face[(i + 1) % n]);
                let half = edges.get(&(a.min(b), a.max(b))).map_or(m.half, |&k| raw[k].half);
                (net.nodes[a], half)
            });
            let kerb = inset(sides.collect()).filter(|k| area(k) > 40.0);
            for i in 0..n {
                alive.insert((face[i].min(face[(i + 1) % n]), face[i].max(face[(i + 1) % n])));
            }
            // fields stay part of the land
            if DISTRICTS[d].quarter != Quarter::Farms {
                s.fill(&p);
            }
            let Some(kerb) = kerb else { continue };
            let what = match plot {
                _ if own => Use::Own,
                Some(k) => Use::Landmark(k),
                // odd corners too small for a house, and here and there a whole block
                None if area(&kerb) < 420.0 => Use::Park,
                None if area(&kerb) > 2500.0 && DISTRICTS[d].quarter != Quarter::Farms && dice(d as u32 + 900, (middle.x * 0.37 + middle.y * 7.0) as i32 as u32) < 0.055 => Use::Park,
                None => Use::Houses,
            };
            let lot = inset(kerb.iter().map(|&p| (p, m.walk + 0.05)).collect()).unwrap_or_default();
            let kerb = if own { kerb } else { rounded(&kerb, if m.walk > 0.0 { 4.5 } else { 1.0 }) };
            s.blocks.push(Block { district: d, what, kerb, lot, walk: m.walk });
        }

        // streets with nothing left beside them are gone too
        let mut meets: HashMap<usize, (HashSet<usize>, f64)> = HashMap::new();
        for (k, run) in net.runs.iter().enumerate() {
            let r = &raw[k];
            let there = |w: &[usize]| {
                let e = (w[0].min(w[1]), w[0].max(w[1]));
                edges.get(&e) == Some(&k) && (alive.contains(&e) || r.name.is_some())
            };
            let mut line: Vec<usize> = Vec::new();
            let mut flush = |line: &mut Vec<usize>| {
                if line.len() > 1 {
                    for w in line.windows(2) {
                        for (a, b) in [(w[0], w[1]), (w[1], w[0])] {
                            let m = meets.entry(a).or_default();
                            m.0.insert(b);
                            m.1 = m.1.max(r.half);
                        }
                    }
                    s.ways.push(Way { name: r.name, district: r.district, along: r.along, number: r.number, half: r.half, walk: r.walk, line: line.iter().map(|&i| net.nodes[i]).collect() });
                }
                line.clear();
            };
            for w in run.windows(2) {
                if there(w) {
                    if line.is_empty() {
                        line.push(w[0]);
                    }
                    line.push(w[1]);
                } else {
                    flush(&mut line);
                }
            }
            flush(&mut line);
        }
        let mut meets: Vec<_> = meets.into_iter().filter(|m| m.1.0.len() > 2).collect();
        meets.sort_by_key(|m| m.0);
        // the streets at the edge belong to the city as a whole
        for w in s.ways.iter().filter(|w| w.name.is_some() || DISTRICTS[w.district].quarter != Quarter::Farms) {
            let r = ((w.half + w.walk + 7.0) / CELL).ceil() as i32;
            for p in stepped(&w.line, CELL) {
                let c = (p / CELL).round().as_ivec2();
                for n in (-r..=r).flat_map(|y| (-r..=r).map(move |x| IVec2::new(x, y))) {
                    if n.as_dvec2().length() * CELL < w.half + w.walk + 7.0 {
                        s.inside.insert(c + n, f32::MAX);
                    }
                }
            }
        }
        s.junctions = meets.into_iter().map(|(k, (_, half))| (net.nodes[k], half)).collect();
        s.spread();
        s
    }

    fn fill(&mut self, p: &[DVec2]) {
        let lo = (p.iter().fold(DVec2::MAX, |a, &b| a.min(b)) / CELL).floor().as_ivec2();
        let hi = (p.iter().fold(DVec2::MIN, |a, &b| a.max(b)) / CELL).ceil().as_ivec2();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let c = IVec2::new(x, y);
                if holds(p, c.as_dvec2() * CELL) {
                    self.inside.insert(c, f32::MAX);
                }
            }
        }
    }

    /// Distances from the edge of the city, up to 60 m.
    fn spread(&mut self) {
        let around = |c: IVec2| (-1..=1).flat_map(move |j| (-1..=1).map(move |i| c + IVec2::new(i, j))).filter(move |&n| n != c);
        let mut front: Vec<IVec2> = self.inside.keys().copied().filter(|&c| around(c).any(|n| !self.inside.contains_key(&n))).collect();
        for step in 0..10 {
            let mut next = Vec::new();
            for c in front {
                if let Some(v) = self.inside.get_mut(&c)
                    && *v == f32::MAX
                {
                    *v = (step as f32 + 0.5) * CELL as f32;
                    next.extend(around(c));
                }
            }
            front = next;
        }
        for v in self.inside.values_mut() {
            *v = v.min(66.0);
        }
    }

    /// Metres inside the built-up land; negative outside. It stops counting at 60.
    #[must_use]
    pub fn depth(&self, p: Vec2) -> f32 {
        let g = p.as_dvec2() / CELL;
        let c = g.floor();
        let t = (g - c).as_vec2();
        let at = |x: i32, y: i32| self.inside.get(&(c.as_ivec2() + IVec2::new(x, y))).copied().unwrap_or(-3.0);
        let (a, b) = (at(0, 0) + (at(1, 0) - at(0, 0)) * t.x, at(0, 1) + (at(1, 1) - at(0, 1)) * t.x);
        a + (b - a) * t.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_city_is_one_net_of_streets_and_whole_blocks() {
        let s = Streets::plan();
        assert_eq!(s.plots.len(), LANDMARKS.len(), "missing: {:?}", LANDMARKS.iter().enumerate().filter(|(k, _)| s.plots.iter().all(|p| p.landmark != *k)).map(|l| l.1.id).collect::<Vec<_>>());
        for (d, district) in DISTRICTS.iter().enumerate() {
            let n = s.blocks.iter().filter(|b| b.district == d).count();
            assert!(n >= if district.quarter == Quarter::NewYork { 1 } else { 5 }, "{}: {n} blocks", district.name);
        }
        for b in &s.blocks {
            assert!(area(&b.kerb) > 0.0);
            // no street runs over a block
            let c = b.kerb.iter().sum::<DVec2>() / b.kerb.len() as f64;
            if b.what != Use::Own && holds(&b.kerb, c) {
                let close = s.ways.iter().flat_map(|w| w.line.windows(2).map(move |l| near(c, l[0], l[1]).distance(c) - w.half)).fold(f64::MAX, f64::min);
                assert!(close > -0.5, "a street over the block at {c}: {close}");
            }
        }
        // the plan holds rings, avenues out of the square and grids of many turns
        let turns: HashSet<i64> = DISTRICTS.iter().filter_map(|d| Manner::of(d).turn).map(|t| (t.rem_euclid(std::f64::consts::FRAC_PI_2) * 20.0) as i64).collect();
        assert!(turns.len() > 6 && AVENUES.iter().any(|a| a.round));
    }
}
