// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow that breaks off in one piece. Under what fell last there may be a [`Weak`] layer. A skier's weight, a landing or
//! a fall that is more than it bears cracks it, and the crack runs on by itself as far as the layer there is weak too.
//! Where all of the snow over it is pulled down harder than it holds at its rim, it tears off along a crown, shatters
//! into [`Block`]s and slides. The blocks break up on the way and end as a [`Sluff`]. Where the slope is too flat, or the
//! rim holds, there is only a crack in the snow and a thump.
//!
//! Measured: the pull of a skier in the depth (Foehn 1987, 500 N on a metre of ski), a crack that runs at 20 to 55 m/s (van
//! Herwijnen and others 2010, Bergfeld and others 2023), friction of a slab on its bed of about 0.6 at first and less as the
//! bed wears off, slabs 0.3 to 0.63 m thick with 110 to 200 kg/m3 on slopes of 37 to 42 degrees (Schweizer and Jamieson 2000),
//! deposits with half of their weight in pieces under 8 cm (Bartelt and McArdell 2009). How strong snow is comes from
//! [`foreplay_snow::cover`]. Guesses are named where they stand.

use crate::ski::GRAVITY;
use crate::sluff::Sluff;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_snow::cover::{Cover, Land, shears, tears};
use crate::cells::{Cells, Marks};
use std::collections::VecDeque;

/// Metres along a cell of the list of what has cracked.
const CELL: f32 = 0.5;
/// m/s of the crack.
const RUNS: f32 = 45.0;
/// N on a metre of ski from somebody who stands on both.
const STANDS: f32 = 500.0;
/// Friction on the bed at first, and once it has slid some [`WEARS`] metres: then it goes on crumbs, as [`Sluff`] does.
/// How soon is a guess.
const RUBS: [f32; 2] = [0.58, 0.34];
const WEARS: f32 = 12.0;
/// Slowed when fast, m/s2, as [`Sluff`].
const SLOWS: f32 = 1250.0;
/// The crack goes on where the layer bears less than this many times what already pulls at it. A guess: a crack brings its
/// own pull along at its tip.
const DRIVES: f32 = 2.2;
/// Blocks are about so many times as wide as thick when a slab shatters. By eye off pictures.
const BLOCK: f32 = 3.2;
/// A block breaks in two after it has slid about so many times its own width. A guess.
const BREAKS: f32 = 5.0;
/// Metres across, from which on it is no block any more.
const CRUMB: f32 = 0.40;
/// kg of a parcel that the last of a block becomes.
const PARCEL: f32 = 6.0;
/// Nothing thinner breaks off as a slab, metres.
const THIN: f32 = 0.15;

/// A layer under the last snow that hardly holds: buried frost, or grains like sugar.
#[derive(Clone, Copy, Debug)]
pub struct Weak {
    /// Metres of snow over it.
    pub over: f32,
    /// How much pull it bears, kPa.
    pub kpa: f32,
    /// By how much that differs from place to place, 0 to 1. A guess.
    pub varies: f32,
    /// kg/m3 of what lies over it: it is bound together, or it would not break off as one.
    pub rho: f32,
}

impl Default for Weak {
    fn default() -> Self {
        Self { over: 0.46, kpa: 0.55, varies: 0.35, rho: 140.0 }
    }
}

impl Weak {
    /// Under fresh snow that has hardly bound yet: a quarter of the measured slabs were no denser.
    pub const SOFT: Self = Self { over: 0.46, kpa: 0.55, varies: 0.35, rho: 110.0 };

    /// How much pull it bears at a place. Places some ten metres apart have nothing to do with each other.
    #[must_use]
    pub fn bears(&self, x: f32, z: f32) -> f32 {
        let wave = |a: f32, b: f32, c: f32| (x * a + z * b + c).sin();
        let n = (wave(0.31, 0.11, 0.0) + wave(-0.13, 0.29, 1.7) + wave(0.21, -0.23, 4.1) + 0.7 * wave(0.83, 0.61, 2.2)) / 3.7;
        self.kpa * (1.0 + 1.4 * self.varies * n).max(0.2)
    }

    /// What pulls at it from the snow over it, kPa, on a slope with this tangent.
    #[must_use]
    pub fn pull(&self, thick: f32, steep: f32) -> f32 {
        self.rho * GRAVITY * thick * steep / (1.0 + steep * steep) * 1e-3
    }

    /// What a skier adds, kPa, who presses `times` as hard as one who stands, with `under` metres of snow between the skis
    /// and the layer. It is the most anywhere under them: Boussinesq's law for a line that presses on a slope.
    #[must_use]
    pub fn skier(under: f32, steep: f32, times: f32) -> f32 {
        let slope = steep.atan();
        let h = (under * slope.cos()).max(0.08);
        let most = (1..60).map(|k| k as f32 * 0.05).map(|a| a.cos() * a.sin().powi(2) * (a + slope).sin()).fold(0.0, f32::max);
        2.0 * STANDS * times * most / (std::f32::consts::PI * h) * 1e-3
    }
}

/// A piece of the slab. Its outline goes round to the left seen from above.
#[derive(Clone, Debug)]
pub struct Block {
    /// Always the same number.
    pub id: u32,
    /// The middle of its underside, and where that lay before it broke off. A corner lay as far from that as it is in
    /// `rim`.
    pub at: Vec3,
    pub home: Vec3,
    pub velocity: Vec3,
    pub turn: Quat,
    /// Its corners from the middle, on the underside; straight over each, `thick` higher, is one on top.
    pub rim: Vec<Vec3>,
    pub thick: f32,
    pub rho: f32,
    /// Metres it has slid, and since it last broke.
    pub slid: f32,
    whole: f32,
    /// Up from the ground where it lay, and how it has turned round that since, and does.
    up: Vec3,
    yaw: f32,
    spin: f32,
    falls: bool,
    still: f32,
}

impl Block {
    /// Seen from above, m2.
    #[must_use]
    pub fn area(&self) -> f32 {
        area(&self.rim)
    }
    #[must_use]
    pub fn mass(&self) -> f32 {
        self.area() * self.thick * self.rho
    }
    /// The corners as they are now: below, and on top.
    #[must_use]
    pub fn corners(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        let low: Vec<Vec3> = self.rim.iter().map(|r| self.at + self.turn * *r).collect();
        let up = self.turn * (Vec3::Y * self.thick);
        (low.clone(), low.into_iter().map(|p| p + up).collect())
    }
}

fn area(rim: &[Vec3]) -> f32 {
    let n = rim.len();
    0.5 * (0..n).map(|i| (rim[i], rim[(i + 1) % n])).map(|(a, b)| a.z * b.x - a.x * b.z).sum::<f32>().abs()
}

/// What is left of an outline on the side of a line that `keeps` points away from.
fn clip(rim: &[Vec2], on: Vec2, keeps: Vec2) -> Vec<Vec2> {
    let far = |p: Vec2| (p - on).dot(keeps);
    let mut out = vec![];
    for i in 0..rim.len() {
        let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
        let (fa, fb) = (far(a), far(b));
        if fa <= 0.0 {
            out.push(a);
        }
        if (fa < 0.0) != (fb < 0.0) && fa != fb {
            out.push(a.lerp(b, fa / (fa - fb)));
        }
    }
    out
}

/// What became of a slab.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Fate {
    #[default]
    Whole,
    /// The layer has cracked and the snow over it still holds.
    Cracked,
    /// It is on its way.
    Slides,
}

/// All that has cracked, and the blocks on their way.
#[derive(Clone, Debug)]
pub struct Slab {
    pub weak: Weak,
    pub fate: Fate,
    pub blocks: Vec<Block>,
    /// No more than this many, and no crack further than so many metres from where it began.
    pub most: usize,
    pub far: f32,
    /// kg that have broken off, and of them what has gone over to the [`Sluff`].
    pub broke: f32,
    pub crumbled: f32,
    /// When the crack came to each cell, and how thick and steep it is there.
    cracks: Cells<(i32, i32), (f32, f32, f32)>,
    edge: VecDeque<((i32, i32), f32, usize)>,
    /// Where cracks began, and when.
    from: Vec<(Vec3, f32)>,
    clock: f32,
    /// Pieces of the pattern it shatters in that have come off already.
    off: Marks<(i32, i32)>,
    made: u32,
    dice: u32,
}

impl Slab {
    #[must_use]
    pub fn new(weak: Weak) -> Self {
        Self {
            weak,
            fate: Fate::Whole,
            blocks: vec![],
            most: 9000,
            far: 60.0,
            broke: 0.0,
            crumbled: 0.0,
            cracks: Cells::default(),
            edge: VecDeque::new(),
            from: vec![],
            clock: 0.0,
            off: Marks::default(),
            made: 0,
            dice: 1,
        }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// How thick the slab is at a place, how steep the slope is and which way it falls. Nothing where rock comes through.
    fn lies(&self, land: &impl Land, x: f32, z: f32) -> Option<(f32, Vec2)> {
        const E: f32 = 1.0;
        let c = land.column(x, z);
        let thick = self.weak.over.min(c.depth - 0.05);
        let top = |x: f32, z: f32| land.column(x, z).top();
        let down = Vec2::new(top(x - E, z) - top(x + E, z), top(x, z - E) - top(x, z + E)) / (2.0 * E);
        (thick > THIN && land.hollow(x, z).is_none()).then_some((thick, down))
    }

    /// Somebody presses on the snow, `times` as hard as one who stands on skis, `sunk` metres deep in it. Whether that
    /// cracks the layer.
    pub fn load(&mut self, land: &impl Land, at: Vec3, times: f32, sunk: f32) -> bool {
        let key = cell(at.x, at.z);
        if times <= 0.0 || self.cracks.contains_key(&key) || self.fate == Fate::Slides {
            return false;
        }
        let Some((thick, down)) = self.lies(land, at.x, at.z) else { return false };
        let steep = down.length();
        // Skis that have gone through it do not press on it.
        if sunk > thick || self.weak.pull(thick, steep) + Weak::skier(thick - sunk, steep, times) < self.weak.bears(at.x, at.z) {
            return false;
        }
        self.fate = Fate::Cracked;
        self.from.push((at, self.clock));
        self.cracks.insert(key, (self.clock, thick, steep));
        self.edge.push_back((key, self.clock, self.from.len() - 1));
        true
    }

    /// Somebody goes over the blocks: those under them go to pieces.
    pub fn crush(&mut self, at: Vec3, wide: f32, sluff: &mut Sluff) {
        let mut blocks = std::mem::take(&mut self.blocks);
        blocks.retain(|b| {
            let under = (b.at - at).with_y(0.0).length() < wide + 0.4 * b.area().sqrt() && (b.at.y - at.y).abs() < 2.0;
            if under {
                self.crumble(b, sluff);
            }
            !under
        });
        self.blocks = blocks;
    }

    /// `dt` seconds on. `held` says where trees or rocks nail the snow down.
    pub fn step(&mut self, dt: f32, land: &impl Land, cover: &mut Cover, sluff: &mut Sluff, held: impl Fn(f32, f32) -> bool) {
        if self.fate == Fate::Whole {
            return;
        }
        self.clock += dt;
        if self.run(land, held) || self.fate == Fate::Slides {
            self.tear(land, cover, sluff);
        }
        self.slide(dt, land, cover, sluff);
    }

    /// The crack goes on to where it has come by now. Whether it came anywhere.
    fn run(&mut self, land: &impl Land, held: impl Fn(f32, f32) -> bool) -> bool {
        let mut any = false;
        while let Some(&((i, j), when, whose)) = self.edge.front() {
            if when > self.clock {
                break;
            }
            self.edge.pop_front();
            any = true;
            let (from, since) = self.from[whose];
            for (p, q) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let to = (i + p, j + q);
                let (x, z) = (to.0 as f32 * CELL, to.1 as f32 * CELL);
                let far = Vec2::new(x - from.x, z - from.z).length();
                if self.cracks.contains_key(&to) || far > self.far || held(x, z) {
                    continue;
                }
                let Some((thick, down)) = self.lies(land, x, z) else { continue };
                let steep = down.length();
                if self.weak.bears(x, z) > DRIVES * self.weak.pull(thick, steep) {
                    continue;
                }
                // Round as a wave is, though it goes from cell to cell.
                let when = when.max(since + far / RUNS);
                self.cracks.insert(to, (when, thick, steep));
                self.edge.push_back((to, when, whose));
            }
        }
        any
    }

    /// Whether all that has cracked is pulled down harder than it holds at its rim, kN.
    #[must_use]
    pub fn balance(&self) -> (f32, f32) {
        let (mut pull, mut holds) = (0.0, 0.0);
        let rim = [tears(self.weak.rho), shears(self.weak.rho)];
        for (&(i, j), &(_, thick, steep)) in &self.cracks {
            if steep <= RUBS[0] {
                continue;
            }
            let kpa = self.weak.pull(thick, steep);
            pull += kpa * (1.0 - RUBS[0] / steep) * CELL * CELL * (1.0 + steep * steep).sqrt();
            for (p, q) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if self.cracks.get(&(i + p, j + q)).is_none_or(|c| c.2 <= RUBS[0]) {
                    // Half of it is crown, half are flanks.
                    holds += 0.5 * (rim[0] + rim[1]) * thick * CELL;
                }
            }
        }
        (pull, holds)
    }

    /// Blocks come off where the crack has been, once their weight is more than the rim holds.
    fn tear(&mut self, land: &impl Land, cover: &mut Cover, sluff: &mut Sluff) {
        if self.fate == Fate::Cracked {
            let (pull, holds) = self.balance();
            if pull <= holds {
                return;
            }
            self.fate = Fate::Slides;
        }
        let wide = (0.8 * BLOCK * self.weak.over).max(2.0 * CELL);
        // A seed in most squares of the pattern, not in their middle: no two blocks are alike.
        let seed = |a: i32, b: i32| {
            let h = |k: u32| {
                let n = (a as u32).wrapping_mul(374_761_393).wrapping_add((b as u32).wrapping_mul(668_265_263)).wrapping_add(k.wrapping_mul(2_246_822_519));
                let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
                ((n ^ (n >> 16)) & 0xffff) as f32 / 65535.0
            };
            (h(3) > 0.35).then(|| Vec2::new(a as f32 + 0.05 + 0.9 * h(1), b as f32 + 0.05 + 0.9 * h(2)) * wide)
        };
        let mut new: Vec<(i32, i32)> = vec![];
        // A block waits until the crack has gone by all of it.
        let clock = self.clock - 2.0 * wide / RUNS;
        for (&(i, j), &(when, _, steep)) in &self.cracks {
            let (x, z) = (i as f32 * CELL / wide, j as f32 * CELL / wide);
            let key = (x.floor() as i32, z.floor() as i32);
            if when <= clock && steep > RUBS[0] && !self.off.contains(&key) {
                let Some(s) = seed(key.0, key.1) else {
                    self.off.insert(key);
                    continue;
                };
                if self.cracks.get(&cell(s.x, s.y)).is_some_and(|c| c.0 <= clock && c.2 > RUBS[0]) && self.off.insert(key) {
                    new.push(key);
                }
            }
        }
        new.sort_unstable();
        for (a, b) in new {
            let Some(own) = seed(a, b) else { continue };
            let r = 2.2 * wide;
            let mut rim = vec![Vec2::new(-r, -r), Vec2::new(-r, r), Vec2::new(r, r), Vec2::new(r, -r)].into_iter().map(|p| own + p).collect::<Vec<_>>();
            for (p, q) in (-4..=4).flat_map(|p| (-4..=4).map(move |q| (p, q))).filter(|k| *k != (0, 0)) {
                let Some(other) = seed(a + p, b + q) else { continue };
                rim = clip(&rim, 0.5 * (own + other), other - own);
            }
            if rim.len() < 3 {
                continue;
            }
            let mid = rim.iter().copied().sum::<Vec2>() / rim.len() as f32;
            let Some((thick, _)) = self.lies(land, mid.x, mid.y) else { continue };
            let n = up(land, mid);
            let top = |p: Vec2| cover.top(land, p.x, p.y) - thick;
            let at = Vec3::new(mid.x, top(mid), mid.y);
            let (lo, hi) = rim.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
            let within = |x: f32, z: f32| {
                let p = Vec2::new(x, z);
                (0..rim.len()).all(|k| (rim[(k + 1) % rim.len()] - rim[k]).perp_dot(p - rim[k]) <= 0.0)
            };
            // Where the crack has not come, because a tree or firm snow holds it there, the snow stays.
            let (mut all, mut free) = (0u32, 0u32);
            for k in 0..256 {
                let p = lo + (hi - lo) * (Vec2::new((k % 16) as f32, (k / 16) as f32) + 0.5) / 16.0;
                if within(p.x, p.y) {
                    all += 1;
                    free += u32::from(self.cracks.contains_key(&cell(p.x, p.y)));
                }
            }
            let share = free as f32 / all.max(1) as f32;
            if share < 0.5 {
                continue;
            }
            let corners: Vec<Vec3> = rim.iter().map(|p| mid + (*p - mid) * share.sqrt()).map(|p| Vec3::new(p.x, top(p), p.y) - at).collect();
            let kg = cover.lift(land, (lo.x, lo.y), (hi.x, hi.y), |x, z| if within(x, z) && self.cracks.contains_key(&cell(x, z)) { thick } else { 0.0 });
            if kg <= 0.0 {
                continue;
            }
            self.made += 1;
            // It weighs what it took off the slope.
            let rho = kg / (area(&corners) * thick).max(1e-3);
            self.broke += kg;
            let whole = BREAKS * (0.5 + self.roll());
            let block = Block { id: self.made, at, home: at, velocity: Vec3::ZERO, turn: Quat::IDENTITY, rim: corners, thick, rho, slid: 0.0, whole, up: n, yaw: 0.0, spin: 0.0, falls: false, still: 0.0 };
            // Past the budget it goes as loose snow at once: its weight still comes down.
            if self.blocks.len() < self.most {
                self.blocks.push(block);
            } else {
                self.crumble(&block, sluff);
            }
        }
    }

    fn slide(&mut self, dt: f32, land: &impl Land, cover: &mut Cover, sluff: &mut Sluff) {
        let mut blocks = std::mem::take(&mut self.blocks);
        self.apart(&mut blocks);
        let room = self.most;
        let mut more: Vec<Block> = vec![];
        let count = blocks.len();
        blocks.retain_mut(|b| {
            let mid = Vec2::new(b.at.x, b.at.z);
            let high = b.at.y - cover.top(land, mid.x, mid.y);
            let mut hit = 0.0;
            if high > 0.4 {
                b.falls = true;
            }
            if b.falls {
                b.velocity.y -= GRAVITY * dt;
                b.at += b.velocity * dt;
                if b.at.y > cover.top(land, b.at.x, b.at.z) {
                    return true;
                }
                hit = -b.velocity.y;
                b.falls = false;
            }
            let n = up(land, mid);
            let mut v = b.velocity - n * b.velocity.dot(n);
            let pull = -Vec3::Y * GRAVITY;
            v += (pull - n * pull.dot(n)) * dt;
            let fast = v.length();
            let rubs = RUBS[0] + (RUBS[1] - RUBS[0]) * (b.slid / WEARS).min(1.0);
            let slow = (rubs * GRAVITY * n.y + GRAVITY * fast * fast / (SLOWS * b.thick)) * dt;
            v *= 1.0 - (slow / fast.max(1e-4)).min(1.0);
            let fast = v.length();
            b.velocity = v;
            b.at += v * dt;
            b.at.y = cover.top(land, b.at.x, b.at.z);
            b.slid += fast * dt;
            b.yaw += b.spin * dt;
            b.spin *= 1.0 - (1.5 * dt).min(1.0);
            // It leans with the ground, not at once.
            let lean = Quat::from_rotation_arc(b.up, n) * Quat::from_axis_angle(b.up, b.yaw);
            b.turn = b.turn.slerp(lean, 1.0 - (-6.0 * dt).exp());
            b.still = if fast < 0.05 { b.still + dt } else { 0.0 };
            let wide = b.area().sqrt();
            b.whole -= fast * dt / wide + 0.6 * hit;
            if b.whole > 0.0 {
                return true;
            }
            if wide < CRUMB || count + more.len() >= room {
                self.crumble(b, sluff);
                return false;
            }
            // In two, through somewhere near its middle.
            let (a, off) = (self.roll() * std::f32::consts::TAU, (self.roll() - 0.5) * 0.3 * wide);
            let line = Vec2::from_angle(a);
            let flat: Vec<Vec2> = b.rim.iter().map(|r| Vec2::new(r.x, r.z)).collect();
            // The underside is as good as even: its height goes with x and z.
            let sinks = Vec2::new(-b.up.x, -b.up.z) / b.up.y;
            for side in [1.0, -1.0] {
                let rim = clip(&flat, line * off, line * side);
                if rim.len() < 3 {
                    continue;
                }
                let m = rim.iter().copied().sum::<Vec2>() / rim.len() as f32;
                let from = |p: Vec2| Vec3::new(p.x, p.dot(sinks), p.y);
                let corners: Vec<Vec3> = rim.iter().map(|p| from(*p - m)).collect();
                self.made += 1;
                let away = b.turn * from(line * -side);
                let whole = BREAKS * (0.5 + self.roll());
                let piece = Block {
                    id: self.made,
                    at: b.at + b.turn * from(m),
                    home: b.home + from(m),
                    velocity: b.velocity + away * (0.06 * fast),
                    rim: corners,
                    whole,
                    spin: b.spin + (self.roll() - 0.5) * 0.35 * fast,
                    ..b.clone()
                };
                more.push(piece);
            }
            false
        });
        blocks.append(&mut more);
        self.blocks = blocks;
    }

    /// The last of a block goes on as loose snow.
    fn crumble(&mut self, b: &Block, sluff: &mut Sluff) {
        let kg = b.mass();
        self.crumbled += kg;
        let n = (kg / PARCEL).ceil().max(1.0) as usize;
        for _ in 0..n {
            let r = [self.roll(), self.roll()];
            let k = (r[0] * b.rim.len() as f32) as usize % b.rim.len();
            sluff.add(b.at + b.turn * (b.rim[k] * r[1]), b.velocity, kg / n as f32);
        }
    }

    /// Two blocks are not in one place: they push each other apart and go on more alike.
    fn apart(&mut self, blocks: &mut [Block]) {
        // Those that lie as they broke off fill the slope without a gap, so corners do not count.
        let size: Vec<f32> = blocks.iter().map(|b| 0.86 * (b.area() / std::f32::consts::PI).sqrt()).collect();
        let grid = |p: Vec3| ((p.x / 2.0).floor() as i32, (p.z / 2.0).floor() as i32);
        let mut on: Cells<(i32, i32), Vec<usize>> = Cells::default();
        for (k, b) in blocks.iter().enumerate() {
            on.entry(grid(b.at)).or_default().push(k);
        }
        for k in 0..blocks.len() {
            let c = grid(blocks[k].at);
            for (p, q) in (-1..=1).flat_map(|p| (-1..=1).map(move |q| (p, q))) {
                for &m in on.get(&(c.0 + p, c.1 + q)).map_or(&[][..], Vec::as_slice) {
                    if m <= k {
                        continue;
                    }
                    let d = (blocks[m].at - blocks[k].at).with_y(0.0);
                    let (far, near) = (d.length(), size[k] + size[m]);
                    if far >= near || (blocks[m].at.y - blocks[k].at.y).abs() > 2.0 * near {
                        continue;
                    }
                    let n = d.normalize_or(Vec3::X);
                    let (a, b) = (blocks[k].mass(), blocks[m].mass());
                    let share = b / (a + b);
                    let push = 0.3 * (near - far);
                    blocks[k].at -= n * (push * share);
                    blocks[m].at += n * (push * (1.0 - share));
                    let into = (blocks[k].velocity - blocks[m].velocity).dot(n).max(0.0);
                    blocks[k].velocity -= n * (into * share);
                    blocks[m].velocity += n * (into * (1.0 - share));
                    let twist = 0.10 * into * if (k + m) % 2 == 0 { 1.0 } else { -1.0 };
                    blocks[k].spin += twist;
                    blocks[m].spin -= twist;
                }
            }
        }
    }
}

fn cell(x: f32, z: f32) -> (i32, i32) {
    ((x / CELL).round() as i32, (z / CELL).round() as i32)
}

/// Up from the slope at large, as nobody has touched it.
fn up(land: &impl Land, p: Vec2) -> Vec3 {
    const E: f32 = 0.7;
    let top = |x: f32, z: f32| land.column(p.x + x, p.y + z).top();
    Vec3::new(top(-E, 0.0) - top(E, 0.0), 2.0 * E, top(0.0, -E) - top(0.0, E)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slope::Slope;
    use crate::spray::Spray;

    const DT: f32 = 1.0 / 60.0;

    fn after(degrees: f32, weak: Weak, seconds: f32) -> (Slab, Sluff, Cover, Slope, bool) {
        let slope = Slope::new(degrees, 1.6, weak.rho);
        let (mut cover, mut sluff, mut spray) = (Cover::new(0.1), Sluff::default(), Spray::new(20_000));
        sluff.most = 40_000;
        let mut slab = Slab::new(weak);
        slab.far = 14.0;
        let breaks = slab.load(&slope, Vec3::new(0.0, 0.0, 0.0), 1.3, 0.15);
        for _ in 0..(seconds / DT) as usize {
            slab.step(DT, &slope, &mut cover, &mut sluff, |_, _| false);
            sluff.step(DT, &slope, &mut cover, &mut spray, 0.05);
            spray.clumps.clear();
        }
        (slab, sluff, cover, slope, breaks)
    }

    /// Where most of them were set off, slabs go; on a hill for beginners none does, though the layer may crack.
    #[test]
    fn it_goes_on_steep_slopes_only() {
        let weak = Weak { varies: 0.0, ..Weak::default() };
        for (degrees, goes) in [(20.0, false), (27.0, false), (38.0, true), (42.0, true)] {
            let (s, _, _, _, breaks) = after(degrees, weak, 1.0);
            let (pull, holds) = s.balance();
            println!("{degrees}: cracks {breaks}, {:?}, pull {pull:.0} kN, rim {holds:.0} kN, {} blocks, {:.0} t", s.fate, s.blocks.len(), s.broke / 1000.0);
            assert_eq!(s.fate == Fate::Slides, goes);
        }
        // A strong layer bears a skier.
        assert!(!after(38.0, Weak { kpa: 1.6, ..weak }, 0.1).4);
        // A deep one hardly feels them: over a metre it is rare.
        assert!(Weak::skier(1.0, 0.78, 1.0) < 0.35 * Weak::skier(0.3, 0.78, 1.0));
    }

    /// The blocks fill the slope as they break off, lose nothing, get faster, smaller, and stop as loose snow.
    #[test]
    fn it_shatters_and_keeps_its_weight() {
        let weak = Weak { varies: 0.0, ..Weak::default() };
        let (s, ..) = after(38.0, weak, 0.6);
        let (whole, wide) = (s.blocks.len(), s.blocks.iter().map(|b| b.area().sqrt()).sum::<f32>() / s.blocks.len() as f32);
        let (s, sluff, ..) = after(38.0, weak, 5.0);
        let on: f32 = s.blocks.iter().map(Block::mass).sum();
        let fast = s.blocks.iter().map(|b| b.velocity.length()).sum::<f32>() / s.blocks.len() as f32;
        let small = s.blocks.iter().map(|b| b.area().sqrt()).sum::<f32>() / s.blocks.len() as f32;
        println!("{whole} blocks of {wide:.2} m, later {} of {small:.2} m at {fast:.1} m/s; {:.0} t broke off, {:.0} t crumbled, {} parcels", s.blocks.len(), s.broke / 1e3, s.crumbled / 1e3, sluff.parcels.len());
        assert!((s.broke - on - s.crumbled).abs() < 0.01 * s.broke);
        assert!((1.0..2.2).contains(&wide) && small < wide && fast > 4.0);
    }

    /// Snow that trees hold stays where it is, though blocks break off right beside it; and past the budget what breaks
    /// off comes down as loose snow, all of it.
    #[test]
    fn trees_hold_snow_and_the_budget_holds() {
        let weak = Weak { varies: 0.0, ..Weak::default() };
        let slope = Slope::new(38.0, 1.6, weak.rho);
        let (mut cover, mut sluff) = (Cover::new(0.1), Sluff::default());
        sluff.most = 40_000;
        let mut slab = Slab::new(weak);
        (slab.far, slab.most) = (14.0, 20);
        assert!(slab.load(&slope, Vec3::ZERO, 1.3, 0.15));
        let held = |x: f32, z: f32| (x - 5.0).hypot(z - 1.0) < 2.0;
        for _ in 0..40 {
            slab.step(DT, &slope, &mut cover, &mut sluff, held);
        }
        let gone = |x: f32, z: f32| slope.column(x, z).top() - cover.top(&slope, x, z);
        let deepest = (0..400).map(|k| ((k % 20) as f32 * 0.2 - 1.9, (k / 20) as f32 * 0.2 - 1.9)).filter(|p| p.0.hypot(p.1) < 1.5).map(|p| gone(5.0 + p.0, 1.0 + p.1)).fold(0.0, f32::max);
        let on: f32 = slab.blocks.iter().map(Block::mass).sum();
        println!("{} blocks, {:.0} t broke off, {:.0} t crumbled, held snow is {deepest:.2} m lower, beside it {:.2}", slab.blocks.len(), slab.broke / 1e3, slab.crumbled / 1e3, gone(1.5, 1.0));
        assert!(slab.fate == Fate::Slides && deepest < 0.05);
        assert!(slab.blocks.len() <= slab.most && slab.crumbled > 0.0);
        assert!((slab.broke - on - slab.crumbled).abs() < 0.01 * slab.broke);
    }
}
