// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A mountain under snow. The rock comes from TerrainForge as a grid of heights; this lays a winter on
//! it. Snow evens out what is small, so boulders become pillows and gullies fill; wind takes it off
//! ridges and leaves it in the lee; and it slides off what is steeper than about 45 degrees. Then
//! lines down it are found by letting go at the top, and the forest stands beside them.

use crate::pilot::Jump;
use crate::slab::{Slab, Weak};
use crate::slope::{CHOPPED, Kicker};
use bevy_math::{Vec2, Vec3};
use foreplay_snow::cover::{Column, Land, reaches};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Mountain {
    /// Points along a side, metres between them, and where the first one is.
    pub n: usize,
    pub cell: f32,
    pub from: Vec2,
    bed: Vec<f32>,
    top: Vec<f32>,
    /// Without anything smaller than a house, to find the way by.
    broad: Vec<f32>,
    /// Cracks in the rock that snow has grown over: the underside of the roof, and which cells it stands over.
    roof: Vec<f32>,
    /// What has blown into them, metres, under a roof or not.
    blown: Vec<f32>,
    cracked: Vec<bool>,
    hides: Vec<bool>,
    /// Gaps too narrow for the grid, and which of them reach into each square of [`TILE`] metres.
    pub gaps: Vec<Gap>,
    tiles: HashMap<(i32, i32), Vec<u32>>,
    /// Jumps somebody has built, and how the ground falls where they stand.
    dug: Vec<(Kicker, Jump, f32)>,
    /// The layer that hardly holds, if this winter left one.
    pub weak: Option<Weak>,
    /// How far the snow has been ridden down, 0 to 1, and how dense it is there; empty where nobody has been.
    ridden: Vec<f32>,
    packed: f32,
}

/// A gap between rocks under the snow, longer than wide, that nobody can see from above. Loose powder has run into it and
/// a roof of older snow lies over it. Whoever is too heavy for that roof sinks through the powder like through an hourglass.
#[derive(Clone, Copy, Debug)]
pub struct Gap {
    pub at: Vec2,
    /// Along it, of length 1.
    pub way: Vec2,
    /// Half as long and half as wide as it is at the brim, and how deep under it the ground lies, metres.
    pub half: Vec2,
    pub deep: f32,
}

impl Gap {
    /// How deep the ground lies under the brim at a place, if that is in it.
    fn under(&self, x: f32, z: f32) -> Option<f32> {
        let d = Vec2::new(x, z) - self.at;
        let along = d.dot(self.way) / self.half.x;
        // It winds a little.
        let across = (d.perp_dot(self.way) + 0.35 * self.half.y * (3.0 * along + self.at.x).sin()) / self.half.y;
        let out = along * along + across * across;
        (out < 1.0).then(|| self.deep * (1.0 - 0.6 * out * out))
    }
}

/// How much winter there was.
#[derive(Clone, Copy, Debug)]
pub struct Winter {
    /// On open even ground, metres.
    pub depth: f32,
    /// Of what fell last, kg/m3.
    pub rho: f32,
    /// Degrees up to which all of it stays, and beyond which none does. Damp snow from a sea clings to more.
    pub holds: [f32; 2],
    /// Steps of the rock up to about this size it fills up, metres.
    pub evens: f32,
    /// How often it has slid off by itself, a little each time, before anybody comes: on steep faces that leaves ribs.
    pub sluffs: u32,
    /// Hidden gaps in every hectare where the snow lies deep. The number is for the game to choose.
    pub gaps: f32,
    /// A layer that hardly holds under what fell last, or none: then slabs break off under skiers.
    pub weak: Option<Weak>,
}

impl Winter {
    /// A steep face near a sea: more snow, that clings to nearly everything. Its ribs are measured on film only roughly:
    /// 6 to 10 m from one to the next.
    pub const FACE: Self = Self { depth: 3.2, rho: 95.0, holds: [58.0, 74.0], evens: 2.5, sluffs: 60, gaps: 2.0, weak: None };
    /// After a storm on old snow with buried frost: slabs wait under skiers. What fell last has bound together, so skis sink
    /// in less than in fresh powder.
    pub const LOADED: Self = Self { depth: 1.9, rho: 110.0, holds: [43.0, 56.0], evens: 1.1, sluffs: 0, gaps: 2.0, weak: Some(Weak::SOFT) };
}

impl Default for Winter {
    fn default() -> Self {
        Self { depth: 1.9, rho: 75.0, holds: [43.0, 56.0], evens: 1.1, sluffs: 0, gaps: 2.0, weak: None }
    }
}

/// Density of a roof of snow over a crack, kg/m3: older than what fell last, and settled. A guess between fresh powder and
/// a wind slab.
const ROOF: f32 = 180.0;
/// What blows into a crack fills it up to this share, kg/m3 and as loose as sugar: nothing has ever pressed on it. A guess.
const BLOWN: (f32, f32) = (0.9, 50.0);
/// Where it can run out it stands no steeper than this, 38 degrees.
const RUNS: f32 = 0.78;
/// Metres along a square of the list of gaps.
const TILE: f32 = 8.0;
/// Heavy powder: from this depth on there may be gaps under it, metres.
const HEAVY: f32 = 1.6;
/// A gap in the rock at least so deep and at most so wide is a crack: snow does not fill it, it closes over it from both
/// sides as far as it holds, and stays open where it does not.
const CRACK: [f32; 2] = [1.8, 5.0];

/// The highest within `r` points along both ways, or with `sign` -1 the lowest.
fn most(of: &[f32], n: usize, r: usize, sign: f32) -> Vec<f32> {
    let mut a = of.to_vec();
    for _ in 0..2 {
        // Along a row and turned over, twice.
        let mut b = vec![0.0; a.len()];
        for j in 0..n {
            let row = &a[j * n..(j + 1) * n];
            for i in 0..n {
                b[i * n + j] = row[i.saturating_sub(r)..(i + r + 1).min(n)].iter().fold(f32::MIN, |m, h| m.max(sign * h)) * sign;
            }
        }
        a = b;
    }
    a
}

/// Rock with every gap up to `wide` metres filled to the brim.
fn filled(rock: &[f32], n: usize, cell: f32, wide: f32) -> Vec<f32> {
    let r = (0.5 * wide / cell).floor() as usize;
    most(&most(rock, n, r, 1.0), n, r, -1.0)
}

/// A tree beside a run.
#[derive(Clone, Copy, Debug)]
pub struct Tree {
    /// Foot of the trunk, on the ground below the snow.
    pub at: Vec3,
    /// As a share of a grown one.
    pub size: f32,
    pub kind: u32,
}

fn dice(i: i32, j: i32, k: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ (j as u32).wrapping_mul(0x85EB_CA77) ^ k.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    f32::from((h >> 16) as u16) / 65536.0
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The mean of what is within `r` points, three times over: near enough a bell.
fn even(of: &[f32], n: usize, r: usize) -> Vec<f32> {
    let mut a = of.to_vec();
    let mut b = vec![0.0; a.len()];
    for _ in 0..3 {
        // Along a row and turned over, twice.
        for _ in 0..2 {
            for j in 0..n {
                let row = &a[j * n..(j + 1) * n];
                let at = |i: i64| f64::from(row[i.clamp(0, n as i64 - 1) as usize]);
                let mut sum: f64 = (-(r as i64)..=r as i64).map(at).sum();
                for i in 0..n {
                    b[i * n + j] = (sum / (2 * r + 1) as f64) as f32;
                    sum += at(i as i64 + r as i64 + 1) - at(i as i64 - r as i64);
                }
            }
            std::mem::swap(&mut a, &mut b);
        }
    }
    a
}

/// One small slide all over a mountain. What comes loose on steep ground runs down the steepest way and gathers, and the
/// more runs through a place the more it takes along; where it gets flat it stays. New snow and the wind round off what is
/// left in between. Ribs and runnels come out of this by themselves, as ridges and valleys do where water runs (the
/// balance of Perron, Kirchner and Dietrich, Nature 2009); its three strengths are set by eye.
fn sluff(top: &mut [f32], rock: &[f32], n: usize, cell: f32, depth: f32) {
    const TAKES: f32 = 0.018;
    const ROUNDS: f32 = 0.032;
    let mut order: Vec<u32> = (0..(n * n) as u32).collect();
    order.sort_unstable_by(|a, b| top[*b as usize].total_cmp(&top[*a as usize]));
    // Metres of slope above, for every metre of width.
    let mut runs = vec![cell; n * n];
    let mut takes = vec![0.0f32; n * n];
    for k in order.into_iter().map(|k| k as usize) {
        let (i, j) = (k % n, k / n);
        if i == 0 || j == 0 || i == n - 1 || j == n - 1 {
            continue;
        }
        // Shared among all that lie lower, the steepest gets the most.
        let to = [(k - 1, 1.0), (k + 1, 1.0), (k - n, 1.0), (k + n, 1.0), (k - n - 1, 0.707), (k - n + 1, 0.707), (k + n - 1, 0.707), (k + n + 1, 0.707)];
        let falls = to.map(|(t, near)| ((top[k] - top[t]) * near / cell).max(0.0));
        let share = falls.map(|f| f * f * f);
        let all: f32 = share.iter().sum();
        let steep = falls.iter().copied().fold(0.0, f32::max);
        // 33 degrees, below which nothing goes by itself.
        let loose = ((steep - 0.65) / 0.35).clamp(0.0, 1.0);
        takes[k] = TAKES * loose * runs[k].min(60.0).sqrt();
        if all > 0.0 {
            for ((t, _), s) in to.iter().zip(share) {
                runs[*t] += runs[k] * loose * s / all;
            }
        }
    }
    let was = top.to_vec();
    let spread = ROUNDS / (cell * cell).max(ROUNDS * 4.0);
    for k in 0..n * n {
        let (i, j) = (k % n, k / n);
        let has = was[k] - rock[k];
        if i == 0 || j == 0 || i == n - 1 || j == n - 1 || has < 0.05 {
            continue;
        }
        let round = was[k - 1] + was[k + 1] + was[k - n] + was[k + n] - 4.0 * was[k];
        // What is gone from a rib snows on again.
        let new = 0.03 * (depth - has).max(0.0) * f32::from(u8::from(takes[k] < 4.0 * TAKES));
        top[k] = (was[k] + spread * round - takes[k] + new).max(rock[k] + 0.12 * depth.min(has));
    }
}

impl Mountain {
    /// Many have come down a trail before: it is packed to `rho` over `half` metres to both sides of a line, and lies as
    /// much lower as that takes. Beside it the snow stands as it fell, with a soft edge. Cracks under it are full: the
    /// first who came down broke their roofs, and the rest stamped them shut.
    pub fn tread(&mut self, line: &[Vec3], half: f32, rho: f32) {
        const EDGE: f32 = 0.55;
        // So far to the side of it skis and legs still press on a roof.
        const PRESS: f32 = 0.6;
        self.ridden.resize(self.n * self.n, 0.0);
        self.packed = rho;
        let reach = half + EDGE;
        for w in line.windows(2) {
            let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
            let grid = |p: Vec2| ((p - self.from) / self.cell).round().as_ivec2().clamp(bevy_math::IVec2::ZERO, bevy_math::IVec2::splat(self.n as i32 - 1));
            let (lo, hi) = (grid(a.min(b) - reach - PRESS), grid(a.max(b) + reach + PRESS));
            for j in lo.y..=hi.y {
                for i in lo.x..=hi.x {
                    let p = self.from + Vec2::new(i as f32, j as f32) * self.cell;
                    let along = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-6)).clamp(0.0, 1.0);
                    let off = p.distance(a.lerp(b, along));
                    let k = j as usize * self.n + i as usize;
                    self.ridden[k] = self.ridden[k].max(1.0 - step(half - 0.5 * EDGE, half + 0.5 * EDGE, off));
                    if off < reach + PRESS && self.hides[k] {
                        self.bed[k] = self.bed[k].max(self.roof[k]);
                        (self.hides[k], self.cracked[k]) = (false, false);
                    }
                }
            }
        }
    }

    /// What may break off it, if this winter left a layer that hardly holds. Tell it what skiers weigh on the snow with
    /// [`Slab::load`], and step it with the rest.
    #[must_use]
    pub fn slab(&self) -> Option<Slab> {
        self.weak.map(Slab::new)
    }

    /// Moves all of it. Numbers near nought are the most exact, so a run is best near there.
    pub fn shift(&mut self, by: Vec3) {
        self.from += Vec2::new(by.x, by.z);
        self.tiles.clear();
        for mut g in std::mem::take(&mut self.gaps) {
            g.at += Vec2::new(by.x, by.z);
            self.gap(g);
        }
        for h in [&mut self.bed, &mut self.top, &mut self.broad, &mut self.roof] {
            h.iter_mut().for_each(|h| *h += by.y);
        }
    }

    /// Friends build a jump on a line, at the first place at least so many metres down it where the land goes on straight
    /// and steep enough to come down softly. Gives back what a [`crate::pilot::Pilot`] has to know.
    pub fn dig(&mut self, line: &[Vec3], after: f32, kicker: Kicker) -> Option<Jump> {
        let flat = |p: Vec3| Vec2::new(p.x, p.z);
        let high = |s: &Self, p: Vec2| s.column(p.x, p.y).top();
        let mut gone = 0.0;
        for k in 4..line.len().saturating_sub(16) {
            gone += line[k].distance(line[k - 1]);
            let way = (flat(line[k + 8]) - flat(line[k - 4])).normalize_or_zero();
            let at = flat(line[k]);
            // What falls away under them on the way in and where they come down.
            let fall = (high(self, at - way * 5.0) - high(self, at)) / 5.0;
            let land = (high(self, at + way * 8.0) - high(self, at + way * 22.0)) / 14.0;
            let bends = (4..16).map(|i| (flat(line[k + i]) - at).perp_dot(way).abs()).fold(0.0, f32::max);
            if gone < after || !(0.25..0.75).contains(&fall) || !(0.36..0.85).contains(&land) || bends > 3.0 {
                continue;
            }
            let k = Kicker { lip: [0.0; 2], ..kicker };
            let lip = high(self, at) + k.high(fall, 0.0, 0.0);
            let over = lip - (high(self, at + way * 8.0) + 8.0 * land);
            let jump = Jump { lip: Vec3::new(at.x, lip, at.y), yaw: way.x.atan2(way.y), up: k.up, fall: land, high: over, wide: k.wide };
            self.dug.push((k, jump, fall));
            return Some(jump);
        }
        None
    }

    /// `rock` is row by row, X first.
    #[must_use]
    pub fn new(rock: Vec<f32>, n: usize, cell: f32, from: Vec2, winter: Winter) -> Self {
        assert_eq!(rock.len(), n * n, "a square of heights");
        let points = |m: f32| ((m / cell).round() as usize).max(1);
        // Cracks, wherever the grid is fine enough to show them.
        let whole = filled(&rock, n, cell, CRACK[1]);
        let cracked: Vec<bool> = whole.iter().zip(&rock).map(|(w, r)| w - r > CRACK[0]).collect();
        let spans = reaches(winter.depth, ROOF).0;
        let roof = filled(&rock, n, cell, spans);
        let hides: Vec<bool> = (0..n * n).map(|k| cracked[k] && roof[k] - rock[k] > 0.7 * (whole[k] - rock[k])).collect();
        let bed = rock;
        // The winter lies on the rock as if they were not there.
        let rock: Vec<f32> = (0..n * n).map(|k| if cracked[k] { whole[k] } else { bed[k] }).collect();
        let smooth = even(&rock, n, points(winter.evens));
        let broad = even(&rock, n, points(6.0));
        let mut top = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                let k = j * n + i;
                let (i0, i1, j0, j1) = (i.max(1) - 1, (i + 1).min(n - 1), j.max(1) - 1, (j + 1).min(n - 1));
                let dx = (smooth[j * n + i1] - smooth[j * n + i0]) / ((i1 - i0) as f32 * cell);
                let dz = (smooth[j1 * n + i] - smooth[j0 * n + i]) / ((j1 - j0) as f32 * cell);
                let steep = dx.hypot(dz).atan().to_degrees();
                let lee = (0.30 * (broad[k] - smooth[k])).clamp(-0.85, 1.2);
                let deep = winter.depth * (1.0 + lee) * (1.0 - step(winter.holds[0], winter.holds[1], steep));
                // On a rock that sticks out lies a cap, if it is not too steep.
                let cap = 0.22 * deep;
                top[k] = (smooth[k] + deep).max(rock[k] + cap).max(rock[k]);
            }
        }
        for _ in 0..winter.sluffs {
            sluff(&mut top, &rock, n, cell, winter.depth);
        }
        // It bridges the last small steps.
        let round = even(&top, n, points(0.45));
        for k in 0..n * n {
            if top[k] - rock[k] > 0.05 {
                top[k] = round[k].max(rock[k] + 0.02);
            }
        }
        // What blew into the cracks ran out where it could.
        let mut fill: Vec<f32> = (0..n * n).map(|k| if cracked[k] { bed[k] + BLOWN.0 * (whole[k] - bed[k]) } else { top[k] }).collect();
        for back in [false, true, false, true] {
            for q in 0..n * n {
                let k = if back { n * n - 1 - q } else { q };
                let (i, j) = (k % n, k / n);
                if !cracked[k] || i == 0 || j == 0 || i == n - 1 || j == n - 1 {
                    continue;
                }
                for (t, far) in [(k - 1, 1.0), (k + 1, 1.0), (k - n, 1.0), (k + n, 1.0), (k - n - 1, 1.414), (k - n + 1, 1.414), (k + n - 1, 1.414), (k + n + 1, 1.414)] {
                    fill[k] = fill[k].min(fill[t] + RUNS * cell * far);
                }
                fill[k] = fill[k].max(bed[k] + 0.3);
            }
        }
        let blown: Vec<f32> = (0..n * n).map(|k| if cracked[k] { fill[k] - bed[k] } else { 0.0 }).collect();
        for k in (0..n * n).filter(|k| cracked[*k] && !hides[*k]) {
            top[k] = fill[k];
        }
        // Its underside follows the rock at both sides, and arches up a little in between.
        let roof = (0..n * n).map(|k| if hides[k] { roof[k].min(top[k] - 0.35) } else { bed[k] }).collect();
        let mut m = Self { n, cell, from, bed, top, broad, roof, blown, cracked, hides, gaps: vec![], tiles: HashMap::new(), dug: vec![], weak: winter.weak, ridden: vec![], packed: 0.0 };
        m.hide(winter.gaps);
        m
    }

    /// Gaps between the rocks wherever the snow is deep, so many a hectare. The deeper the snow, the likelier.
    fn hide(&mut self, many: f32) {
        // One try for every square of so many metres.
        let side = 100.0 / (3.0 * many).max(1e-3).sqrt();
        let across = ((self.n as f32 * self.cell - 24.0) / side).max(0.0) as i32;
        for k in 0..across * across {
            let (i, j) = (k % across, k / across);
            let d = |s: u32| dice(i, j, 40 + s);
            let p = self.from + 12.0 + side * Vec2::new(i as f32 + d(0), j as f32 + d(1));
            let c = self.column(p.x, p.y);
            let down = self.down(p.x, p.y);
            if d(2) > (c.depth / HEAVY - 1.0).clamp(0.0, 1.0) || !(0.2..1.2).contains(&down.length()) {
                continue;
            }
            // Rock splits down the hill or across it, and a roof reaches only so far.
            let turn = 0.6 * (d(3) - 0.5) + if d(4) < 0.3 { 1.57 } else { 0.0 };
            let half = Vec2::new(1.8 + 2.2 * d(5), 0.5 * reaches(c.depth, ROOF).0 * (0.75 + 0.22 * d(6)));
            // Few are as deep as a house, up to 12 m.
            self.gap(Gap { at: p, way: Vec2::from_angle(turn).rotate(down.normalize()), half, deep: 3.0 + 9.0 * d(7) * d(7) });
        }
    }

    /// Opens a gap in the rock below the snow.
    pub fn gap(&mut self, g: Gap) {
        let k = self.gaps.len() as u32;
        let [a, b] = [g.at - g.half.x, g.at + g.half.x].map(|p| (p / TILE).floor().as_ivec2());
        for i in a.x..=b.x {
            for j in a.y..=b.y {
                self.tiles.entry((i, j)).or_default().push(k);
            }
        }
        self.gaps.push(g);
    }

    fn gap_at(&self, x: f32, z: f32) -> Option<f32> {
        let of = self.tiles.get(&((x / TILE).floor() as i32, (z / TILE).floor() as i32))?;
        of.iter().filter_map(|k| self.gaps[*k as usize].under(x, z)).reduce(f32::max)
    }

    fn is(&self, of: &[bool], x: f32, z: f32) -> bool {
        let q = ((Vec2::new(x, z) - self.from) / self.cell).round();
        q.min_element() >= 0.0 && q.max_element() < self.n as f32 && of[q.y as usize * self.n + q.x as usize]
    }

    /// Whether a roof of snow hides a crack there.
    #[must_use]
    pub fn hides(&self, x: f32, z: f32) -> bool {
        self.is(&self.hides, x, z)
    }

    /// Places where somebody can fall through: a point for every square metre over a hidden crack, and how deep the ground
    /// lies under the snow there.
    #[must_use]
    pub fn traps(&self) -> Vec<(Vec3, f32)> {
        let step = ((1.0 / self.cell) as usize).max(1);
        let mut out: Vec<_> = self.gaps.iter().map(|g| (Vec3::new(g.at.x, self.read(&self.top, g.at.x, g.at.y), g.at.y), g.deep)).collect();
        for (at, deep) in &mut out {
            *deep += self.column(at.x, at.z).depth;
        }
        for j in (0..self.n).step_by(step) {
            for i in (0..self.n).step_by(step) {
                let k = j * self.n + i;
                if self.hides[k] {
                    let p = self.from + Vec2::new(i as f32, j as f32) * self.cell;
                    out.push((Vec3::new(p.x, self.top[k], p.y), self.top[k] - self.bed[k]));
                }
            }
        }
        out
    }

    /// Smooth in between, so that no ski feels the grid.
    fn read(&self, of: &[f32], x: f32, z: f32) -> f32 {
        let q = (Vec2::new(x, z) - self.from) / self.cell;
        let q = q.clamp(Vec2::splat(1.0), Vec2::splat(self.n as f32 - 3.001));
        let (i, j) = (q.x as usize, q.y as usize);
        let w = |t: f32| [((3.0 - t) * t - 3.0) * t + 1.0, (3.0 * t - 6.0) * t * t + 4.0, ((3.0 - 3.0 * t) * t + 3.0) * t + 1.0, t * t * t];
        let (a, b) = (w(q.x.fract()), w(q.y.fract()));
        let mut sum = 0.0;
        for (v, bv) in b.iter().enumerate() {
            let row = (j + v - 1) * self.n + i - 1;
            sum += bv * (a[0] * of[row] + a[1] * of[row + 1] + a[2] * of[row + 2] + a[3] * of[row + 3]);
        }
        sum / 36.0
    }

    /// Down the hill there, as a slope: its length is the tangent.
    #[must_use]
    pub fn down(&self, x: f32, z: f32) -> Vec2 {
        let e = 2.0;
        let f = |x: f32, z: f32| self.read(&self.broad, x, z);
        -Vec2::new(f(x + e, z) - f(x - e, z), f(x, z + e) - f(x, z - e)) / (2.0 * e)
    }

    /// Where whoever lets go at a place ends up: a point every 2 m, for as far as `long` or until it is
    /// flat or the end of the map.
    #[must_use]
    pub fn line(&self, x: f32, z: f32, long: f32) -> Vec<Vec3> {
        if self.down(x, z).length() < 0.06 {
            return vec![];
        }
        let mut p = Vec2::new(x, z);
        let mut way = self.down(x, z).normalize_or_zero();
        let mut out = vec![];
        let edge = self.n as f32 * self.cell - 8.0;
        while out.len() as f32 * 2.0 < long {
            let d = self.down(p.x, p.y);
            let q = p - self.from;
            if d.length() < 0.06 || q.min_element() < 8.0 || q.max_element() > edge {
                break;
            }
            // Whoever skis has a swing of their own and does not follow every dip.
            way = way.lerp(d.normalize(), 0.18).normalize_or(way);
            out.push(Vec3::new(p.x, self.read(&self.top, p.x, p.y), p.y));
            p += way * 2.0;
        }
        out
    }

    /// The best line of a length that falls about as steeply as wanted, everywhere on it, with snow all the
    /// way: tangent of the slope.
    #[must_use]
    pub fn best(&self, long: f32, steep: f32) -> Vec<Vec3> {
        let side = self.n as f32 * self.cell;
        let tries = 48;
        let mut best = (f32::INFINITY, vec![]);
        for k in 0..tries * tries {
            let p = self.from + side * (Vec2::new((k % tries) as f32, (k / tries) as f32) + 0.5) / tries as f32;
            let line = self.line(p.x, p.y, long);
            if (line.len() as f32) < 0.95 * long / 2.0 {
                continue;
            }
            let falls: Vec<f32> = line.windows(2).map(|w| (w[0].y - w[1].y) / 2.0).collect();
            let off = line[1..].iter().zip(&falls).map(|(p, fall)| {
                let thin = (0.9 - self.column(p.x, p.z).depth).max(0.0);
                // A flat stretch or a step up spoils it more than a steeper pitch.
                let flat = (0.55 * steep - fall).max(0.0);
                (fall - steep).powi(2) + 12.0 * flat * flat + thin * thin
            }).sum::<f32>() / falls.len() as f32;
            // One bad place spoils a run however good the rest is: a flat where the snow stops them, a small cliff that
            // buries them, a sharp bend in the slope, or cracks. How much each counts is set by skiing eleven mountains.
            let low = falls.windows(4).map(|w| w.iter().sum::<f32>() / 4.0).fold(f32::INFINITY, f32::min);
            let high = falls.iter().copied().fold(0.0, f32::max);
            let bend = falls.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
            let holes = line.iter().filter(|p| self.is(&self.cracked, p.x, p.z)).count() as f32;
            let worst = 2.0 * (0.75 * steep - low).max(0.0) + (high - 1.6 * steep).max(0.0) + 0.5 * bend + 0.05 * holes;
            let off = off + worst;
            if off < best.0 {
                best = (off, line);
            }
        }
        best.1
    }

    /// A forest: thick beside `clear` (a line, and how wide it stays open), thin toward the tops, none
    /// where nothing holds.
    #[must_use]
    pub fn forest(&self, clear: &[Vec3], wide: f32, near: Vec2, far: f32, gap: f32) -> Vec<Tree> {
        let (lo, hi) = self.broad.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), h| (a.min(*h), b.max(*h)));
        let r = (far / gap) as i32;
        let (ci, cj) = ((near.x / gap) as i32, (near.y / gap) as i32);
        let mut out = vec![];
        for j in cj - r..=cj + r {
            for i in ci - r..=ci + r {
                let p = Vec2::new(i as f32 + dice(i, j, 1), j as f32 + dice(i, j, 2)) * gap;
                let q = p - self.from;
                if p.distance(near) > far || q.min_element() < 4.0 || q.max_element() > self.n as f32 * self.cell - 4.0 {
                    continue;
                }
                let high = (self.read(&self.broad, p.x, p.y) - lo) / (hi - lo);
                let steep = self.down(p.x, p.y).length();
                // Trees come in groups.
                let group = 0.5 + 0.5 * ((p.x * 0.045 + 3.0 * (p.y * 0.021).sin()).sin() * (p.y * 0.038 + 1.0).cos());
                let chance = (0.45 + 0.55 * group) * (1.0 - step(0.55, 0.85, high)) * (1.0 - step(0.85, 1.2, steep));
                let off = clear.iter().map(|c| Vec2::new(c.x, c.z).distance(p)).fold(f32::INFINITY, f32::min);
                // The edge of the run is not a ruler's.
                if off < wide * (0.8 + 0.5 * dice(i, j, 5)) || dice(i, j, 3) > chance {
                    continue;
                }
                let size = (0.35 + 0.75 * dice(i, j, 4).sqrt()) * (1.0 - 0.45 * high);
                let kind = (dice(i, j, 6) * 1000.0) as u32;
                out.push(Tree { at: Vec3::new(p.x, self.read(&self.bed, p.x, p.y), p.y), size, kind });
            }
        }
        out
    }
}

impl Land for Mountain {
    fn column(&self, x: f32, z: f32) -> Column {
        let bed = self.read(if self.hides(x, z) { &self.roof } else { &self.bed }, x, z);
        let depth = (self.read(&self.top, x, z) - bed).max(0.0);
        // What the wind leaves thin it also packs.
        let rho = 170.0 - 95.0 * step(0.25, 1.1, depth);
        // What breaks off as one piece is bound together.
        let rho = self.weak.map_or(rho, |w| rho.max(w.rho));
        let rho = if self.hides(x, z) { ROOF } else { rho };
        let mut c = Column { bed, depth, rho, loose: 0.0 };
        if self.is(&self.cracked, x, z) && !self.hides(x, z) {
            (c.rho, c.loose) = (BLOWN.1, 1.0);
        } else if self.gap_at(x, z).is_some() {
            c.rho = c.rho.max(ROOF);
        }
        if !self.ridden.is_empty() && !self.hides(x, z) {
            // As heavy as before, only closer.
            let rho = c.rho + (self.packed - c.rho).max(0.0) * self.read(&self.ridden, x, z).clamp(0.0, 1.0);
            c.depth *= c.rho / rho;
            c.rho = rho;
        }
        for (k, jump, fall) in &self.dug {
            let (sin, cos) = jump.yaw.sin_cos();
            let (x, z) = (x - jump.lip.x, z - jump.lip.z);
            let (across, along) = (x * cos - z * sin, x * sin + z * cos);
            if along.abs() > 40.0 || across.abs() > 2.0 * k.wide {
                continue;
            }
            let high = k.high(*fall, across, along);
            // It is shovelled even: over a plane, and not over every dip of the ground.
            let even = jump.lip.y - k.high(*fall, 0.0, 0.0) - fall * along + high;
            c.depth += (even - c.top()) * (high / 0.35).min(1.0);
            c.depth = c.depth.max(0.0);
            c.rho += (480.0 - c.rho).max(0.0) * (high / 0.05).min(1.0);
            // The way in is trodden, or nobody would have any speed at the lip.
            let trod = ((along + 22.0) / 3.0).min(1.0 - along).min((1.5 - across.abs()) / 0.6).clamp(0.0, 1.0);
            c.rho += (320.0 - c.rho).max(0.0) * trod;
            let in_it = (along - k.chops[0]).min(k.chops[1] - along).min(1.2 * k.wide - across.abs());
            c.rho += (CHOPPED - c.rho).min(0.0) * in_it.clamp(0.0, 1.0);
        }
        c
    }

    fn hollow(&self, x: f32, z: f32) -> Option<Column> {
        if let Some(deep) = self.gap_at(x, z) {
            let bed = self.read(&self.bed, x, z) - deep;
            return Some(Column { bed, depth: BLOWN.0 * deep, rho: BLOWN.1, loose: 1.0 });
        }
        let bed = self.hides(x, z).then(|| self.read(&self.bed, x, z))?;
        // What blew in is as light as snow gets, and it does not reach the roof.
        let room = self.read(&self.roof, x, z) - bed;
        Some(Column { bed, depth: self.read(&self.blown, x, z).min(0.8 * room).max(0.0), rho: BLOWN.1, loose: 1.0 })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A hill with boulders and a gully, 200 m of it.
    pub fn hill() -> Mountain {
        let (n, cell) = (400, 0.5);
        let rock = (0..n * n)
            .map(|k| {
                let (x, z) = ((k % n) as f32 * cell, (k / n) as f32 * cell);
                let boulder = 1.2 * ((x * 0.9).sin() * (z * 0.8).sin() - 0.6).max(0.0);
                150.0 - 0.5 * z + 6.0 * (x * 0.03).cos() + 1.5 * (z * 0.06 + x * 0.02).sin() + boulder
            })
            .collect();
        Mountain::new(rock, n, cell, Vec2::ZERO, Winter::default())
    }

    /// A trail that many rode down lies lower and is firmer, between walls of snow as it fell, and nothing is lost.
    #[test]
    fn a_ridden_trail_lies_between_walls_of_snow() {
        let mut m = hill();
        let line = m.best(80.0, 0.5);
        let at = line[line.len() / 2];
        let on = (line[line.len() / 2 + 1] - at).with_y(0.0).normalize();
        let beside = at + Vec3::Y.cross(on) * 3.0;
        let (was, wild) = (m.column(at.x, at.z), m.column(beside.x, beside.z));
        m.tread(&line, 1.1, 330.0);
        let (now, still) = (m.column(at.x, at.z), m.column(beside.x, beside.z));
        println!("{:.2} m of {:.0} becomes {:.2} m of {:.0}", was.depth, was.rho, now.depth, now.rho);
        assert!(now.depth < 0.6 * was.depth && (now.rho - 330.0).abs() < 1.0);
        assert!((now.depth * now.rho - was.depth * was.rho).abs() < 0.01 * was.depth * was.rho);
        assert!((still.depth - wild.depth).abs() < 1e-4 && (still.rho - wild.rho).abs() < 1e-3);
    }

    /// A jump on the line down a wild hill: the pilot sees it, and lands on their feet after a flip.
    #[test]
    fn a_jump_in_the_wild_is_taken() {
        use crate::pilot::Pilot;
        use crate::rider::Rider;
        use crate::ski::Skis;
        use foreplay_snow::cover::Cover;
        let mut m = hill();
        let line = m.best(150.0, 0.5);
        let jump = m.dig(&line, 25.0, Kicker::booter(0.0, 0.0)).expect("a place for it");
        let mut pilot = Pilot::new(line.clone(), 8.5, 2.6);
        (pilot.jumps, pilot.bold) = (vec![jump], 0.9);
        let mut cover = Cover::new(0.05);
        let way = line[3] - line[0];
        let mut r = Rider::new(foreplay_motion::duo::Build::plain(1.75), Skis::POWDER, &m, &cover, (line[0].x, line[0].z), way.x.atan2(way.z));
        r.skier.velocity = way.normalize() * 6.0;
        let (mut air, mut over, mut near) = (0.0f32, false, f32::INFINITY);
        for i in 0..(16 * 60) {
            let w = pilot.step(1.0 / 60.0, &r.skier);
            if std::env::var("LOG").is_ok() && i % 6 == 0 {
                let s = &r.skier;
                println!("  z {:.1} {:.1} m to it, v {:.1} turn {:.2} brake {:.2} pop {:.2} air {:.2} {:?}", s.at.z, s.at.distance(jump.lip), s.speed(), w.turn, w.brake, w.pop, s.air, w.trick.is_some());
            }
            r.step(1.0 / 60.0, &w, &m, &mut cover);
            near = near.min(r.skier.feet().distance(jump.lip));
            air = air.max(r.skier.air);
            over |= (r.now.body.rot[0] * Vec3::Y).y < -0.7;
            assert!(r.tumble.is_none(), "fell");
        }
        println!("lip {jump:.2?}: {near:.2} m beside it, {air:.2} s in the air, over {over}, on at {:.1} m/s", r.skier.speed());
        assert!(near < 1.0 && over && (1.4..2.1).contains(&air) && r.skier.speed() > 3.0);
        assert!((r.now.body.rot[0] * Vec3::Y).y > 0.6);
    }

    /// Slides comb the snow of a steep face into ribs that run down it: rough from side to side, smooth downhill.
    #[test]
    fn slides_leave_ribs_on_a_steep_face() {
        let (n, cell) = (240, 0.5);
        let rock: Vec<f32> = (0..n * n)
            .map(|k| {
                let (x, z) = ((k % n) as f32 * cell, (k / n) as f32 * cell);
                200.0 - 1.2 * z + 0.25 * ((x * 0.7).sin() + (x * 0.31 + z * 0.09).sin() + (z * 0.23 - x * 0.12).cos())
            })
            .collect();
        let grow = |sluffs| Mountain::new(rock.clone(), n, cell, Vec2::ZERO, Winter { sluffs, ..Winter::FACE });
        // How much the snow bends over 6 m, from side to side and downhill, on the lower half.
        let bends = |m: &Mountain| {
            let rough = |dx: f32, dz: f32| {
                let all = (0..900).map(|k| {
                    let (x, z) = (20.0 + (k % 30) as f32 * 2.6, 62.0 + (k / 30) as f32 * 1.4);
                    let top = |s: f32| m.column(x + s * dx, z + s * dz).top();
                    (top(1.0) + top(-1.0) - 2.0 * top(0.0)).powi(2)
                });
                (all.sum::<f32>() / 900.0).sqrt()
            };
            (rough(3.0, 0.0), rough(0.0, 3.0))
        };
        let (even, ribbed) = (bends(&grow(0)), bends(&grow(60)));
        println!("bends across and down: {even:.3?} m before, {ribbed:.3?} m after");
        assert!(ribbed.0 > 1.5 * even.0 && ribbed.0 > 2.0 * ribbed.1);
    }

    /// Under heavy powder lie gaps that nobody sees. Whoever comes down on one sinks through the powder in it, and that
    /// slows them; beside it they stay on top.
    #[test]
    fn heavy_powder_hides_hourglasses() {
        use crate::rider::Rider;
        use crate::ski::{Skis, Wish};
        use foreplay_snow::cover::Cover;
        let mut m = hill();
        let deep = m.gaps.iter().map(|g| g.deep).fold(0.0, f32::max);
        println!("{} gaps on {} hectares, down to {deep:.1} m", m.gaps.len(), 4);
        assert!((2..12).contains(&m.gaps.len()));
        for g in &m.gaps {
            let c = m.column(g.at.x, g.at.y);
            assert!(c.depth > HEAVY && m.hollow(g.at.x, g.at.y).is_some() && m.hollow(g.at.x + g.half.x + 1.0, g.at.y + g.half.x).is_none());
        }
        // Replace the generated cracks with one 12 m test gap. Appending
        // over the first crack takes the union of two differently oriented
        // cavities in gap_at, changing the roof collapse and the fall.
        let at = m.gaps[0].at;
        m.gaps.clear();
        m.tiles.clear();
        let away = at + Vec2::new(9.0, 0.0);
        let down = m.down(at.x, at.y).normalize();
        m.gap(Gap { at, way: down, half: Vec2::new(3.0, 0.55), deep: 12.0 });
        assert_eq!(m.gaps.len(), 1);
        assert!(m.hollow(at.x, at.y).is_some() && m.hollow(away.x, away.y).is_none());
        for (p, sinks) in [(at, true), (away, false)] {
            let mut cover = Cover::new(0.05);
            cover.pours = true;
            let mut r = Rider::new(foreplay_motion::duo::Build::plain(1.78), Skis::POWDER, &m, &cover, (p.x, p.y), down.x.atan2(down.y));
            let top = cover.top(&m, p.x, p.y);
            r.skier.at.y += 2.5;
            let (mut fast, mut low, mut kg) = (0.0f32, 0.0f32, 0.0);
            for i in 0..480 {
                r.step(1.0 / 60.0, &Wish::default(), &m, &mut cover);
                cover.settle(&m);
                kg += cover.falls.drain(..).map(|f| f.kg).sum::<f32>();
                let s = &r.skier;
                if i % 12 == 0 && sinks {
                    println!("{:.1} s {:.1} m down at {:.1} m/s, {kg:.0} kg after them", i as f32 / 60.0, top - s.at.y, s.speed());
                }
                // Measure burial where the skier is. Downhill travel from
                // the drop point cannot count as sinking through the roof.
                let depth = cover.top(&m, s.at.x, s.at.z).max(m.column(s.at.x, s.at.z).top()) - s.at.y;
                low = low.max(depth);
                if depth > 3.0 {
                    fast = fast.max(s.speed());
                }
            }
            println!("sinks {sinks}: {low:.1} m under, {fast:.1} m/s");
            // Through air it would be 14 m/s.
            assert!(if sinks { low > 9.0 && fast < 10.0 && kg > 300.0 } else { low < 1.5 });
        }
    }

    #[test]
    fn snow_rounds_what_is_small() {
        let m = hill();
        let rough = |of: &dyn Fn(f32, f32) -> f32| {
            (0..400)
                .map(|k| {
                    let (x, z) = (50.0 + (k % 20) as f32 * 5.0, 50.0 + (k / 20) as f32 * 5.0);
                    (of(x + 1.0, z) + of(x - 1.0, z) - 2.0 * of(x, z)).powi(2)
                })
                .sum::<f32>()
                .sqrt()
        };
        let (rock, snow) = (rough(&|x, z| m.column(x, z).bed), rough(&|x, z| m.column(x, z).top()));
        println!("rock {rock:.2}, snow {snow:.2}");
        assert!(snow < 0.5 * rock);
        for k in 0..900 {
            let c = m.column(10.0 + (k % 30) as f32 * 6.0, 10.0 + (k / 30) as f32 * 6.0);
            assert!(c.depth >= 0.0 && c.depth < 6.0, "{c:?}");
        }
    }

    #[test]
    fn lines_go_down_and_the_forest_leaves_them_open() {
        let m = hill();
        let line = m.best(120.0, 0.5);
        assert!(line.len() >= 57);
        assert!(line.windows(6).all(|w| w[5].y < w[0].y), "never up");
        let trees = m.forest(&line, 7.0, Vec2::new(100.0, 100.0), 90.0, 3.0);
        println!("{} trees", trees.len());
        assert!(trees.len() > 300);
        let near = |t: &Tree| line.iter().map(|c| c.with_y(0.0).distance(t.at.with_y(0.0))).fold(f32::INFINITY, f32::min);
        assert!(trees.iter().all(|t| near(t) > 5.0));
    }
}
