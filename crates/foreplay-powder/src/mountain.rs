// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A mountain under snow. The rock comes from TerrainForge as a grid of heights; this lays a winter on
//! it. Snow evens out what is small, so boulders become pillows and gullies fill; wind takes it off
//! ridges and leaves it in the lee; and it slides off what is steeper than about 45 degrees. Then
//! lines down it are found by letting go at the top, and the forest stands beside them.

use crate::pilot::Jump;
use crate::slope::{CHOPPED, Kicker};
use bevy_math::{Vec2, Vec3};
use foreplay_snow::cover::{Column, Land};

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
    /// Jumps somebody has built, and how the ground falls where they stand.
    dug: Vec<(Kicker, Jump, f32)>,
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
}

impl Winter {
    /// A steep face near a sea: more snow, that clings to nearly everything. Its ribs are measured on film only roughly:
    /// 6 to 10 m from one to the next.
    pub const FACE: Self = Self { depth: 3.2, rho: 95.0, holds: [58.0, 74.0], evens: 2.5, sluffs: 60 };
}

impl Default for Winter {
    fn default() -> Self {
        Self { depth: 1.9, rho: 75.0, holds: [43.0, 56.0], evens: 1.1, sluffs: 0 }
    }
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
    /// Moves all of it. Numbers near nought are the most exact, so a run is best near there.
    pub fn shift(&mut self, by: Vec3) {
        self.from += Vec2::new(by.x, by.z);
        for h in [&mut self.bed, &mut self.top, &mut self.broad] {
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
        Self { n, cell, from, bed: rock, top, broad, dug: vec![] }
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
            let off: f32 = line
                .windows(2)
                .map(|w| {
                    let c = self.column(w[1].x, w[1].z);
                    let fall = (w[0].y - w[1].y) / 2.0;
                    let thin = (0.9 - c.depth).max(0.0);
                    // A flat stretch or a step up spoils it more than a steeper pitch.
                    let flat = (0.55 * steep - fall).max(0.0);
                    (fall - steep).powi(2) + 12.0 * flat * flat + thin * thin
                })
                .sum::<f32>()
                / line.len() as f32;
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
        let bed = self.read(&self.bed, x, z);
        let depth = (self.read(&self.top, x, z) - bed).max(0.0);
        // What the wind leaves thin it also packs.
        let rho = 170.0 - 95.0 * step(0.25, 1.1, depth);
        let mut c = Column { bed, depth, rho, loose: 0.0 };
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
