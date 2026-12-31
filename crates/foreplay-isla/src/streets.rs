// SPDX-License-Identifier: MPL-2.0
//! The street plan: avenues and ring roads first, then the small streets of every district in
//! the way that district grew, and the blocks between them.
//!
//! The old town lies in rings round its square and the avenues leave it in all directions; the
//! districts between the avenues have grids of their own, each turned and spaced differently, so
//! that they meet at the avenues in odd corners and small squares. Lines of a grid are rows of a
//! map from (row, place along it) to the ground, whether the rows are rings or straight. The
//! blocks are the faces of the net of all streets, drawn in by the width of the street at each side.

use std::sync::OnceLock;

use bevy_math::{DVec2, IVec2, Vec2};

use crate::plan::{AVENUES, Avenue, DISTRICTS, District, LANDMARKS, PLAZA, Quarter};

#[inline]
fn mix64(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn pack_u32(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

#[inline]
fn pack_pair(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    pack_u32(lo as u32, hi as u32)
}

#[inline]
fn hash_u64(k: u64) -> usize {
    let h = (k >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mix64(h) as usize
}

#[inline]
fn hash_ivec2(c: IVec2) -> usize {
    hash_u64(pack_u32(c.x as u32, c.y as u32))
}

/// Flat open-addressed `u64` set (`u64::MAX` empty sentinel).
struct U64Set {
    table: Vec<u64>,
    used: usize,
    mask: usize,
}

impl U64Set {
    fn with_capacity(hint: usize) -> Self {
        let cap = hint.saturating_mul(2).max(32).next_power_of_two();
        Self { table: vec![u64::MAX; cap], used: 0, mask: cap - 1 }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.table.len() * 2;
        let new_mask = new_cap - 1;
        let mut grown = vec![u64::MAX; new_cap];
        for &k in &self.table {
            if k != u64::MAX {
                let mut s = hash_u64(k) & new_mask;
                while grown[s] != u64::MAX {
                    s = (s + 1) & new_mask;
                }
                grown[s] = k;
            }
        }
        self.table = grown;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, key: u64) -> bool {
        if self.used * 3 >= self.table.len() * 2 {
            self.grow();
        }
        let mut s = hash_u64(key) & self.mask;
        loop {
            let k = self.table[s];
            if k == key {
                return false;
            }
            if k == u64::MAX {
                self.table[s] = key;
                self.used += 1;
                return true;
            }
            s = (s + 1) & self.mask;
        }
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        let mut s = hash_u64(key) & self.mask;
        loop {
            let k = self.table[s];
            if k == key {
                return true;
            }
            if k == u64::MAX {
                return false;
            }
            s = (s + 1) & self.mask;
        }
    }
}

/// Flat open-addressed `u64 -> usize` map (`u64::MAX` empty sentinel).
struct U64Map {
    table: Vec<(u64, usize)>,
    used: usize,
    mask: usize,
}

impl U64Map {
    fn with_capacity(hint: usize) -> Self {
        let cap = hint.saturating_mul(2).max(32).next_power_of_two();
        Self { table: vec![(u64::MAX, usize::MAX); cap], used: 0, mask: cap - 1 }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.table.len() * 2;
        let new_mask = new_cap - 1;
        let mut grown = vec![(u64::MAX, usize::MAX); new_cap];
        for &(k, v) in &self.table {
            if k != u64::MAX {
                let mut s = hash_u64(k) & new_mask;
                while grown[s].0 != u64::MAX {
                    s = (s + 1) & new_mask;
                }
                grown[s] = (k, v);
            }
        }
        self.table = grown;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, key: u64) -> Option<usize> {
        let mut s = hash_u64(key) & self.mask;
        loop {
            let (k, v) = self.table[s];
            if k == key {
                return (v != usize::MAX).then_some(v);
            }
            if k == u64::MAX {
                return None;
            }
            s = (s + 1) & self.mask;
        }
    }

    #[inline]
    fn insert_or_max(&mut self, key: u64, val: usize, better: impl FnOnce(usize, usize) -> bool) {
        if self.used * 3 >= self.table.len() * 2 {
            self.grow();
        }
        let mut s = hash_u64(key) & self.mask;
        loop {
            let (k, v) = self.table[s];
            if k == key {
                if v == usize::MAX || better(val, v) {
                    self.table[s].1 = val;
                }
                return;
            }
            if k == u64::MAX {
                self.table[s] = (key, val);
                self.used += 1;
                return;
            }
            s = (s + 1) & self.mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) {
        let mut s = hash_u64(key) & self.mask;
        loop {
            let k = self.table[s].0;
            if k == key {
                self.table[s].1 = usize::MAX;
                return;
            }
            if k == u64::MAX {
                return;
            }
            s = (s + 1) & self.mask;
        }
    }
}

/// Flat open-addressed `IVec2 -> FIFO linked list of u32 indices` spatial grid.
#[derive(Clone, Copy)]
struct CellHead {
    key: IVec2,
    head: u32,
    tail: u32,
}

struct CellGrid {
    table: Vec<u32>,
    cells: Vec<CellHead>,
    next: Vec<u32>,
    mask: usize,
}

impl CellGrid {
    fn with_capacity(hint: usize) -> Self {
        let cap = hint.saturating_mul(2).max(64).next_power_of_two();
        Self { table: vec![u32::MAX; cap], cells: Vec::with_capacity(hint.min(cap)), next: Vec::new(), mask: cap - 1 }
    }

    fn grow(&mut self) {
        let new_cap = self.table.len() * 2;
        let new_mask = new_cap - 1;
        let mut grown = vec![u32::MAX; new_cap];
        for (i, c) in self.cells.iter().enumerate() {
            let mut s = hash_ivec2(c.key) & new_mask;
            while grown[s] != u32::MAX {
                s = (s + 1) & new_mask;
            }
            grown[s] = i as u32;
        }
        self.table = grown;
        self.mask = new_mask;
    }

    #[inline]
    fn get_head(&self, key: IVec2) -> u32 {
        let mut s = hash_ivec2(key) & self.mask;
        loop {
            let ci = self.table[s];
            if ci == u32::MAX {
                return u32::MAX;
            }
            let c = self.cells[ci as usize];
            if c.key == key {
                return c.head;
            }
            s = (s + 1) & self.mask;
        }
    }

    #[inline]
    fn push(&mut self, key: IVec2, val: u32) {
        let idx = self.next.len() as u32;
        assert_eq!(idx, val, "CellGrid expects sequential 0..N insertion");
        self.next.push(u32::MAX);
        if self.cells.len() * 3 >= self.table.len() * 2 {
            self.grow();
        }
        let mut s = hash_ivec2(key) & self.mask;
        loop {
            let ci = self.table[s];
            if ci == u32::MAX {
                self.table[s] = self.cells.len() as u32;
                self.cells.push(CellHead { key, head: val, tail: val });
                return;
            }
            if self.cells[ci as usize].key == key {
                let tail = self.cells[ci as usize].tail as usize;
                self.next[tail] = val;
                self.cells[ci as usize].tail = val;
                return;
            }
            s = (s + 1) & self.mask;
        }
    }
}

/// Dense flat 2D grid holding distance-from-edge values for `Streets::depth`.
#[derive(Clone, Debug, Default)]
struct InsideGrid {
    origin: IVec2,
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl InsideGrid {
    fn new(lo: IVec2, hi: IVec2) -> Self {
        let w = (hi.x - lo.x + 1).max(0) as usize;
        let h = (hi.y - lo.y + 1).max(0) as usize;
        Self { origin: lo, w, h, data: vec![-3.0; w * h] }
    }

    #[inline]
    fn get(&self, x: i32, y: i32) -> f32 {
        let lx = x.wrapping_sub(self.origin.x) as usize;
        let ly = y.wrapping_sub(self.origin.y) as usize;
        if lx < self.w && ly < self.h {
            self.data[ly * self.w + lx]
        } else {
            -3.0
        }
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, val: f32) {
        let lx = x.wrapping_sub(self.origin.x) as usize;
        let ly = y.wrapping_sub(self.origin.y) as usize;
        if lx < self.w && ly < self.h {
            self.data[ly * self.w + lx] = val;
        }
    }
}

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
    fn ring_arr(&self, grow: f64) -> [DVec2; 5] {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)]
            .map(|(x, y)| self.world((self.half + grow) * DVec2::new(x, y)))
    }
    fn ring(&self, grow: f64) -> Vec<DVec2> {
        self.ring_arr(grow).to_vec()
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
    inside: InsideGrid,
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
    let ave_stepped: Vec<(Vec<DVec2>, DVec2, DVec2, f64)> = avenues
        .iter()
        .map(|(line, w)| {
            let pts = stepped(line, 12.0);
            let lo = pts.iter().fold(DVec2::MAX, |a, &b| a.min(b));
            let hi = pts.iter().fold(DVec2::MIN, |a, &b| a.max(b));
            (pts, lo, hi, w + 22.0)
        })
        .collect();
    let mut out: Vec<Plot> = Vec::new();
    let mut placed: Vec<(Plot, [DVec2; 5], DVec2, DVec2)> = Vec::new();
    for (k, l) in LANDMARKS.iter().enumerate() {
        let Some(d) = DISTRICTS.iter().position(|d| d.name == l.district) else { continue };
        let m = Manner::of(&DISTRICTS[d]);
        let wish = DVec2::from(l.at);
        let half = DVec2::from(l.size) * 0.5 + l.clear;
        let reach_r = (half + m.half + 4.0).length();
        let good = |p: &Plot| {
            let corners = p.ring_arr(m.half + 4.0);
            if !corners.iter().all(|&c| holds(&rims[d].0, c) && rims[d].1.iter().all(|e| near(c, e[0], e[1]).distance(c) > 12.0)) {
                return false;
            }
            let p_lo = corners.iter().fold(DVec2::MAX, |a, &b| a.min(b));
            let p_hi = corners.iter().fold(DVec2::MIN, |a, &b| a.max(b));
            for &(q, ref q_ring, q_lo, q_hi) in &placed {
                if p_hi.x + 30.0 < q_lo.x || p_lo.x - 30.0 > q_hi.x || p_hi.y + 30.0 < q_lo.y || p_lo.y - 30.0 > q_hi.y {
                    continue;
                }
                if !corners.windows(2).all(|w| (0..=8).all(|i| q.out(w[0].lerp(w[1], f64::from(i) / 8.0)) > 30.0))
                    || !q_ring.iter().all(|&c| p.out(c) > 30.0)
                {
                    return false;
                }
            }
            for (pts, a_lo, a_hi, min_d) in &ave_stepped {
                if p.at.x + reach_r + *min_d < a_lo.x
                    || p.at.x - reach_r - *min_d > a_hi.x
                    || p.at.y + reach_r + *min_d < a_lo.y
                    || p.at.y - reach_r - *min_d > a_hi.y
                {
                    continue;
                }
                if !pts.iter().all(|&a| p.out(a) > *min_d) {
                    return false;
                }
            }
            true
        };
        let place = (0..4000u32).find_map(|i| {
            let (r, a) = (f64::from(i).sqrt() * 8.0, f64::from(i) * 2.4);
            let at = wish + DVec2::new(a.cos(), a.sin()) * r;
            // the front looks along the district's rows, or at the main square
            let own = m.turn.unwrap_or_else(|| { let to = PLAZA - at; to.x.atan2(to.y) });
            let p = Plot { landmark: k, district: d, at, yaw: own + l.turns * std::f64::consts::FRAC_PI_2, half };
            good(&p).then_some(p)
        });
        if let Some(p) = place {
            let r = p.ring_arr(0.0);
            let lo = r.iter().fold(DVec2::MAX, |a, &b| a.min(b));
            let hi = r.iter().fold(DVec2::MIN, |a, &b| a.max(b));
            placed.push((p, r, lo, hi));
            out.push(p);
        }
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
    grid: CellGrid,
    /// Nodes along each line.
    runs: Vec<Vec<usize>>,
}

const SNAP: f64 = 2.2;
const SNAP_SQ: f64 = SNAP * SNAP;

impl Net {
    fn node(&mut self, p: DVec2) -> usize {
        let c = (p / 8.0).floor().as_ivec2();
        let mut best: Option<(f64, usize)> = None;
        for j in -1..=1 {
            for i in -1..=1 {
                let mut idx = self.grid.get_head(c + IVec2::new(i, j));
                while idx != u32::MAX {
                    let k = idx as usize;
                    let d2 = self.nodes[k].distance_squared(p);
                    if d2 < SNAP_SQ && best.is_none_or(|b| d2 < b.0) {
                        best = Some((d2, k));
                    }
                    idx = self.grid.next[k];
                }
            }
        }
        if let Some((_, k)) = best {
            return k;
        }
        let k = self.nodes.len();
        self.nodes.push(p);
        self.grid.push(c, k as u32);
        k
    }

    fn new(raw: &[Raw]) -> Self {
        let seg_count: usize = raw.iter().map(|r| r.line.len().saturating_sub(1)).sum();
        let mut n = Self { nodes: Vec::with_capacity(seg_count), grid: CellGrid::with_capacity(seg_count), runs: Vec::with_capacity(raw.len()) };
        let mut segs: Vec<(usize, DVec2, DVec2, DVec2, DVec2)> = Vec::with_capacity(seg_count);
        for (k, r) in raw.iter().enumerate() {
            for w in r.line.windows(2) {
                segs.push((k, w[0], w[1], w[0].min(w[1]) - SNAP, w[0].max(w[1]) + SNAP));
            }
        }
        // Flat open-addressed cell -> segment-index list (zero HashMap, zero per-cell Vec).
        let cell_cap = (segs.len().saturating_mul(4)).max(64).next_power_of_two();
        let cell_mask = cell_cap - 1;
        let mut cell_table = vec![u32::MAX; cell_cap];
        let mut cell_keys: Vec<IVec2> = Vec::new();
        let mut cell_head: Vec<u32> = Vec::new();
        let mut cell_tail: Vec<u32> = Vec::new();
        let mut seg_next: Vec<u32> = Vec::with_capacity(segs.len() * 2);
        let mut seg_val: Vec<u32> = Vec::with_capacity(segs.len() * 2);
        let mut cell_mask_cur = cell_mask;
        for (i, s) in segs.iter().enumerate() {
            let (lo, hi) = ((s.3 / 40.0).floor().as_ivec2(), (s.4 / 40.0).floor().as_ivec2());
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let key = IVec2::new(x, y);
                    if cell_keys.len() * 3 >= cell_table.len() * 2 {
                        let new_cap = cell_table.len() * 2;
                        cell_mask_cur = new_cap - 1;
                        let mut grown = vec![u32::MAX; new_cap];
                        for (ci, &ck) in cell_keys.iter().enumerate() {
                            let mut gs = hash_ivec2(ck) & cell_mask_cur;
                            while grown[gs] != u32::MAX {
                                gs = (gs + 1) & cell_mask_cur;
                            }
                            grown[gs] = ci as u32;
                        }
                        cell_table = grown;
                    }
                    let node_i = seg_val.len() as u32;
                    seg_val.push(i as u32);
                    seg_next.push(u32::MAX);
                    let mut slot = hash_ivec2(key) & cell_mask_cur;
                    loop {
                        let ci = cell_table[slot];
                        if ci == u32::MAX {
                            cell_table[slot] = cell_keys.len() as u32;
                            cell_keys.push(key);
                            cell_head.push(node_i);
                            cell_tail.push(node_i);
                            break;
                        }
                        if cell_keys[ci as usize] == key {
                            let tail = cell_tail[ci as usize] as usize;
                            seg_next[tail] = node_i;
                            cell_tail[ci as usize] = node_i;
                            break;
                        }
                        slot = (slot + 1) & cell_mask_cur;
                    }
                }
            }
        }
        let mut cuts: Vec<Vec<DVec2>> = segs.iter().map(|s| vec![s.1, s.2]).collect();
        let mut order: Vec<u32> = (0..cell_keys.len() as u32).collect();
        order.sort_by_key(|&ci| cell_keys[ci as usize].to_array());
        let mut done = U64Set::with_capacity(segs.len().saturating_mul(2));
        let mut list = Vec::new();
        for ci in order {
            list.clear();
            let mut cur = cell_head[ci as usize];
            while cur != u32::MAX {
                list.push(seg_val[cur as usize] as usize);
                cur = seg_next[cur as usize];
            }
            for (x, &i) in list.iter().enumerate() {
                let (ki, a, b, lo_i, hi_i) = segs[i];
                for &j in &list[x + 1..] {
                    let (kj, c, d, lo_j, hi_j) = segs[j];
                    if ki == kj && i.abs_diff(j) == 1 {
                        continue;
                    }
                    if hi_i.x < lo_j.x || lo_i.x > hi_j.x || hi_i.y < lo_j.y || lo_i.y > hi_j.y {
                        continue;
                    }
                    if !done.insert(pack_u32(i as u32, j as u32)) {
                        continue;
                    }
                    for (p, q) in [(a, j), (b, j), (c, i), (d, i)] {
                        if near(p, segs[q].1, segs[q].2).distance_squared(p) < SNAP_SQ {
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
            let mut run: Vec<usize> = Vec::with_capacity(r.line.len());
            for _ in 1..r.line.len() {
                let (_, a, b, _, _) = segs[at];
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
            let far = 0.36 * m.block.y;
            let far_sq = far * far;
            let rim_lo = rim.iter().fold(DVec2::MAX, |a, &b| a.min(b));
            let rim_hi = rim.iter().fold(DVec2::MIN, |a, &b| a.max(b));
            let borders: Vec<(DVec2, DVec2, DVec2, DVec2, DVec2)> = (0..rim.len())
                .map(|i| [rim[i], rim[(i + 1) % rim.len()]])
                .chain(avenues.iter().flat_map(|a| a.0.windows(2).map(|w| [w[0], w[1]])))
                .map(|b| (b[0], b[1], (b[1] - b[0]).normalize_or(DVec2::X), b[0].min(b[1]) - far, b[0].max(b[1]) + far))
                .collect();
            let ok = |p: DVec2, dir: DVec2| {
                if p.x < rim_lo.x || p.x > rim_hi.x || p.y < rim_lo.y || p.y > rim_hi.y || !holds(rim, p) {
                    return false;
                }
                for q in &own {
                    let d = q.out(p);
                    if d <= m.half {
                        return false;
                    }
                    if d < far {
                        let l = q.local(p).abs() - q.half;
                        let side = if l.x > l.y { DVec2::Y } else { DVec2::X };
                        if (q.world(side) - q.at).dot(dir).abs() > 0.9 {
                            return false;
                        }
                    }
                }
                for &(a, b, b_dir, blo, bhi) in &borders {
                    if p.x < blo.x || p.x > bhi.x || p.y < blo.y || p.y > bhi.y {
                        continue;
                    }
                    if b_dir.dot(dir).abs() > 0.92 && near(p, a, b).distance_squared(p) < far_sq {
                        return false;
                    }
                }
                true
            };
            for (along, number, line) in lattice(&m, d, rim, &avenues) {
                for part in cut(&line, &ok) {
                    add(along, number, part);
                }
            }
        }

        let net = Net::new(&raw);
        let n_nodes = net.nodes.len();
        // pieces between two nodes, the widest street first
        let est_edges: usize = net.runs.iter().map(|r| r.len().saturating_sub(1)).sum();
        let mut edges = U64Map::with_capacity(est_edges);
        let mut keys: Vec<(usize, usize)> = Vec::with_capacity(est_edges);
        for (k, r) in net.runs.iter().enumerate() {
            for w in r.windows(2) {
                let pair = (w[0].min(w[1]), w[0].max(w[1]));
                let key = pack_pair(pair.0, pair.1);
                if edges.get(key).is_none() {
                    keys.push(pair);
                }
                edges.insert_or_max(key, k, |new_k, old_k| raw[new_k].half > raw[old_k].half);
            }
        }
        // nothing ends blind, except an avenue that leaves the city
        let mut degree = vec![0usize; n_nodes];
        keys.sort_unstable();
        for e in &keys {
            degree[e.0] += 1;
            degree[e.1] += 1;
        }
        loop {
            let before = keys.len();
            keys.retain(|e| {
                let key = pack_pair(e.0, e.1);
                let idx = edges.get(key).unwrap();
                let blind = (degree[e.0] == 1 || degree[e.1] == 1) && raw[idx].name.is_none();
                if blind {
                    degree[e.0] -= 1;
                    degree[e.1] -= 1;
                    edges.remove(key);
                }
                !blind
            });
            if keys.len() == before {
                break;
            }
        }

        // faces: 2-pass flat CSR adjacency instead of Vec<Vec<usize>>.
        let mut counts = vec![0u32; n_nodes];
        for e in &keys {
            counts[e.0] += 1;
            counts[e.1] += 1;
        }
        let mut offsets = Vec::with_capacity(n_nodes + 1);
        let mut total = 0u32;
        offsets.push(0);
        for &c in &counts {
            total += c;
            offsets.push(total);
        }
        let mut cursor = offsets[..n_nodes].to_vec();
        let mut adj = vec![0usize; total as usize];
        for e in &keys {
            adj[cursor[e.0] as usize] = e.1;
            cursor[e.0] += 1;
            adj[cursor[e.1] as usize] = e.0;
            cursor[e.1] += 1;
        }
        for k in 0..n_nodes {
            let (s, e) = (offsets[k] as usize, offsets[k + 1] as usize);
            let p_k = net.nodes[k];
            adj[s..e].sort_by(|&i, &j| {
                let di = net.nodes[i] - p_k;
                let dj = net.nodes[j] - p_k;
                di.y.atan2(di.x).total_cmp(&dj.y.atan2(dj.x))
            });
        }
        let mut seen = U64Set::with_capacity(keys.len() * 2);
        let mut faces: Vec<Vec<usize>> = Vec::new();
        for e in &keys {
            for start in [(e.0, e.1), (e.1, e.0)] {
                let mut face = Vec::new();
                let (mut a, mut b) = start;
                while seen.insert(pack_u32(a as u32, b as u32)) {
                    face.push(a);
                    let r = &adj[offsets[b] as usize..offsets[b + 1] as usize];
                    let i = r.iter().position(|&x| x == a).unwrap_or(0);
                    (a, b) = (b, r[(i + r.len() - 1) % r.len()]);
                }
                if face.len() > 2 {
                    faces.push(face);
                }
            }
        }

        let mut s = Self { plots, ..Default::default() };
        let mut alive = U64Set::with_capacity(keys.len());
        let mut filled_polys: Vec<Vec<DVec2>> = Vec::new();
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
                let half = edges.get(pack_pair(a, b)).map_or(m.half, |k| raw[k].half);
                (net.nodes[a], half)
            });
            let kerb = inset(sides.collect()).filter(|k| area(k) > 40.0);
            for i in 0..n {
                alive.insert(pack_pair(face[i], face[(i + 1) % n]));
            }
            // fields stay part of the land
            if DISTRICTS[d].quarter != Quarter::Farms {
                filled_polys.push(p);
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
        let mut deg = vec![0u32; n_nodes];
        let mut max_half = vec![0.0f64; n_nodes];
        let mut used_edges = U64Set::with_capacity(keys.len());
        for (k, run) in net.runs.iter().enumerate() {
            let r = &raw[k];
            let there = |w: &[usize]| {
                let e = pack_pair(w[0], w[1]);
                edges.get(e) == Some(k) && (alive.contains(e) || r.name.is_some())
            };
            let mut line: Vec<usize> = Vec::new();
            let mut flush = |line: &mut Vec<usize>| {
                if line.len() > 1 {
                    for w in line.windows(2) {
                        let e = pack_pair(w[0], w[1]);
                        if used_edges.insert(e) {
                            deg[w[0]] += 1;
                            deg[w[1]] += 1;
                        }
                        max_half[w[0]] = max_half[w[0]].max(r.half);
                        max_half[w[1]] = max_half[w[1]].max(r.half);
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
        s.junctions = (0..n_nodes)
            .filter(|&k| deg[k] > 2)
            .map(|k| (net.nodes[k], max_half[k]))
            .collect();

        // Compute exact bounding box over filled blocks and street buffers, then populate dense InsideGrid.
        let mut lo = IVec2::splat(i32::MAX);
        let mut hi = IVec2::splat(i32::MIN);
        for p in &filled_polys {
            lo = lo.min((p.iter().fold(DVec2::MAX, |a, &b| a.min(b)) / CELL).floor().as_ivec2());
            hi = hi.max((p.iter().fold(DVec2::MIN, |a, &b| a.max(b)) / CELL).ceil().as_ivec2());
        }
        for w in s.ways.iter().filter(|w| w.name.is_some() || DISTRICTS[w.district].quarter != Quarter::Farms) {
            let r = ((w.half + w.walk + 7.0) / CELL).ceil() as i32;
            let wlo = (w.line.iter().fold(DVec2::MAX, |a, &b| a.min(b)) / CELL).round().as_ivec2() - r;
            let whi = (w.line.iter().fold(DVec2::MIN, |a, &b| a.max(b)) / CELL).round().as_ivec2() + r;
            lo = lo.min(wlo);
            hi = hi.max(whi);
        }
        if lo.x <= hi.x && lo.y <= hi.y {
            // 1-cell outside border guarantees zero bounds checks in spread().
            s.inside = InsideGrid::new(lo - 1, hi + 1);
            let mut xs = Vec::with_capacity(32);
            for p in &filled_polys {
                s.fill(p, &mut xs);
            }
            for w in s.ways.iter().filter(|w| w.name.is_some() || DISTRICTS[w.district].quarter != Quarter::Farms) {
                let rad = w.half + w.walk + 7.0;
                let r = (rad / CELL).ceil() as i32;
                let rad_sq = rad * rad;
                let cell_sq = CELL * CELL;
                for p in stepped(&w.line, CELL) {
                    let c = (p / CELL).round().as_ivec2();
                    for dy in -r..=r {
                        let dy2 = f64::from(dy * dy) * cell_sq;
                        for dx in -r..=r {
                            if f64::from(dx * dx) * cell_sq + dy2 < rad_sq {
                                s.inside.set(c.x + dx, c.y + dy, f32::MAX);
                            }
                        }
                    }
                }
            }
            s.spread();
        }
        s
    }

    /// Exact scanline fill matching `holds(p, (x, y) * CELL)` with `O((w + h) * n)` work.
    fn fill(&mut self, p: &[DVec2], xs: &mut Vec<f64>) {
        let n = p.len();
        if n < 3 {
            return;
        }
        let lo = (p.iter().fold(DVec2::MAX, |a, &b| a.min(b)) / CELL).floor().as_ivec2();
        let hi = (p.iter().fold(DVec2::MIN, |a, &b| a.max(b)) / CELL).ceil().as_ivec2();
        for y in lo.y..=hi.y {
            let py = f64::from(y) * CELL;
            xs.clear();
            for i in 0..n {
                let (a, b) = (p[i], p[(i + 1) % n]);
                if (a.y > py) != (b.y > py) {
                    xs.push(a.x + (b.x - a.x) * (py - a.y) / (b.y - a.y));
                }
            }
            xs.sort_unstable_by(f64::total_cmp);
            let row = (y - self.inside.origin.y) as usize * self.inside.w;
            for pair in xs.chunks_exact(2) {
                let (x0, x1) = (pair[0], pair[1]);
                let mut ix0 = (x0 / CELL).ceil() as i32;
                while f64::from(ix0 - 1) * CELL >= x0 {
                    ix0 -= 1;
                }
                while f64::from(ix0) * CELL < x0 {
                    ix0 += 1;
                }
                let mut ix1 = (x1 / CELL).ceil() as i32 - 1;
                while f64::from(ix1 + 1) * CELL < x1 {
                    ix1 += 1;
                }
                while f64::from(ix1) * CELL >= x1 {
                    ix1 -= 1;
                }
                let start = ix0.max(lo.x);
                let end = ix1.min(hi.x);
                if start <= end {
                    let s_col = (start - self.inside.origin.x) as usize;
                    let e_col = (end - self.inside.origin.x) as usize;
                    self.inside.data[row + s_col..=row + e_col].fill(f32::MAX);
                }
            }
        }
    }

    /// Distances from the edge of the city, up to 60 m, over the flat grid.
    fn spread(&mut self) {
        let w = self.inside.w;
        let h = self.inside.h;
        if w < 3 || h < 3 {
            return;
        }
        let wi = w as isize;
        let nbrs = [-wi - 1, -wi, -wi + 1, -1, 1, wi - 1, wi, wi + 1];
        let mut front: Vec<usize> = Vec::new();
        for y in 1..h - 1 {
            let row = y * w;
            for x in 1..w - 1 {
                let idx = row + x;
                if self.inside.data[idx] == f32::MAX
                    && nbrs.iter().any(|&d| self.inside.data[(idx as isize + d) as usize] < 0.0)
                {
                    front.push(idx);
                }
            }
        }
        let mut next = Vec::with_capacity(front.len() * 2);
        for step in 0..10 {
            let val = (step as f32 + 0.5) * CELL as f32;
            next.clear();
            for &idx in &front {
                if self.inside.data[idx] == f32::MAX {
                    self.inside.data[idx] = val;
                    for &d in &nbrs {
                        let ni = (idx as isize + d) as usize;
                        if self.inside.data[ni] == f32::MAX {
                            next.push(ni);
                        }
                    }
                }
            }
            std::mem::swap(&mut front, &mut next);
        }
        for v in &mut self.inside.data {
            if *v > 66.0 {
                *v = 66.0;
            }
        }
    }

    /// Metres inside the built-up land; negative outside. It stops counting at 60.
    #[must_use]
    pub fn depth(&self, p: Vec2) -> f32 {
        let g = p.as_dvec2() / CELL;
        let c = g.floor();
        let t = (g - c).as_vec2();
        let ci = c.as_ivec2();
        let v00 = self.inside.get(ci.x, ci.y);
        let v10 = self.inside.get(ci.x + 1, ci.y);
        let v01 = self.inside.get(ci.x, ci.y + 1);
        let v11 = self.inside.get(ci.x + 1, ci.y + 1);
        let a = v00 + (v10 - v00) * t.x;
        let b = v01 + (v11 - v01) * t.x;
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
        let turns: std::collections::HashSet<i64> = DISTRICTS.iter().filter_map(|d| Manner::of(d).turn).map(|t| (t.rem_euclid(std::f64::consts::FRAC_PI_2) * 20.0) as i64).collect();
        assert!(turns.len() > 6 && AVENUES.iter().any(|a| a.round));
    }

    #[test]
    fn inside_grid_and_depth_match_empty_and_out_of_bounds() {
        let empty = Streets::default();
        assert_eq!(empty.depth(Vec2::ZERO), -3.0);
        let s = Streets::plan();
        assert_eq!(s.depth(Vec2::new(100_000.0, 100_000.0)), -3.0);
        assert!(s.depth(Vec2::ZERO) > 0.0);
        assert!(s.depth(Vec2::ZERO) <= 66.0);
    }
}
