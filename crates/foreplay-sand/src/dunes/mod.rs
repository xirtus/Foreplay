// SPDX-License-Identifier: MPL-2.0
//! Dry sand under the wind, from drifts against a tent to a sea of dunes.
//!
//! The wind presses harder on the windward flank of a hill and hardest just before its crest, which
//! is why a dune grows at all; behind a steep crest the flow lets go of the ground and leaves a
//! pocket of still air, where the sand it carried falls and slides down the slip face. [`Dunes`]
//! solves exactly that on a grid that wraps round, so a square of it repeats without a seam:
//!
//! 1. the pocket of still air behind every crest (a surface falling at 14 degrees);
//! 2. the push of the wind on the ground under hill and pocket together, solved in one go with a
//!    Fourier transform (Jackson and Hunt 1975, in the form of Kroy, Sauermann and Herrmann 2002);
//! 3. the sand in the air, which needs a few metres to fill up and to settle, taken along the
//!    local wind and booked against the ground to the gram;
//! 4. slides wherever the sand stands steeper than it can.
//!
//! Crescents, long ridges, star dunes, bare lanes and tails behind rocks all come out of these four
//! steps; none of them is drawn. Any height you lay under the sand ([`Dunes::rock`]) is an obstacle:
//! a cliff, or the roof of a tent.

mod fft;
#[cfg(feature = "live")]
pub mod live;
#[cfg(feature = "render")]
pub mod render;
pub mod ripples;
mod sea;
mod soft;
mod steps;

use fft::Fft;
pub use sea::Sea;
pub use soft::{Bed, Wader, Went, turn_to};
pub use steps::{Edge, Tread};

/// Tangent of the steepest slope dry sand keeps, 33 degrees.
pub const REPOSE: f32 = 0.649;
/// Fall of the still pocket behind a crest, 14 degrees.
const POCKET: f32 = 0.249;

fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)
}

/// Runs `f(first row, rows)` on threads, the rows cut into bands of a multiple of `grain`.
fn bands<T: Send>(a: &mut [T], n: usize, grain: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = a.len() / n;
    let each = rows.div_ceil(workers()).next_multiple_of(grain);
    if rows <= each {
        return f(0, a);
    }
    std::thread::scope(|s| {
        for (k, band) in a.chunks_mut(each * n).enumerate() {
            let f = &f;
            s.spawn(move || f(k * each, band));
        }
    });
}

fn rows<T: Send>(a: &mut [T], n: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    bands(a, n, 1, |first, band| band.chunks_exact_mut(n).enumerate().for_each(|(k, row)| f(first + k, row)));
}

/// The wind over the whole field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    /// Where it blows to, radians from +X towards +Z.
    pub toward: f32,
    /// Friction velocity over flat ground, m/s. Sand starts to move at about 0.22; 0.4 is a windy
    /// day, 0.8 a storm.
    pub speed: f32,
}

impl Default for Blow {
    fn default() -> Self {
        Self { toward: 0.0, speed: 0.45 }
    }
}

/// Friction velocity at which dry dune sand starts to move, m/s.
pub const START: f32 = 0.22;

/// Sand carried by a wind of friction velocity `u` over flat ground once the air is full, as bulk
/// sand in m2/s (Bagnold's law with a threshold).
pub fn full_flux(u: f32) -> f32 {
    let over = (1.0 - (START / u.max(1e-3)).powi(2)).max(0.0);
    // 1.8 * air density / (gravity * bulk density) * u^3
    1.8 * 1.2 / (9.81 * 1600.0) * u * u * u * over
}

#[derive(Clone, Debug)]
pub struct Dunes {
    n: usize,
    cell: f32,
    /// How far the wind carries sand before the air is full, metres.
    pub fill: f32,
    /// Ground that never moves, metres; row by row along X, rows along Z.
    pub rock: Vec<f32>,
    /// Depth of loose sand on it, metres.
    pub sand: Vec<f32>,
    /// Sand in the air over each cell, 1 = what flat ground gives this wind.
    pub air: Vec<f32>,
    /// Top of the still air behind crests, metres (the ground itself where there is none).
    pub pocket: Vec<f32>,
    /// The push of the wind on the ground against that on flat ground, along and across the wind.
    pub push: Vec<[f32; 2]>,
    /// How lately and how much sand slid here, metres, fading. Below 0: ground that feet and hooves
    /// keep trodden, -1 on a busy path. No ripples stand there.
    pub slid: Vec<f32>,
    /// How fast the ground itself changes, cell by cell: 0 never, 1 with the wind. Empty means 1
    /// everywhere. The wind blows on over ground that holds still; see [`Dunes::steady_round`].
    pub pace: Vec<f32>,
    /// Sand crossing the edge of the sweep, m2 for each cell, kept between steps.
    aloft: Vec<f32>,
    aloft_way: (bool, bool),
    fft: Fft,
    seconds: f64,
}

/// One cell of the way the wind goes over the grid: rows across it, taken one after another.
struct Way {
    /// The wind runs mostly along X (or Z), and towards the high end.
    along_x: bool,
    up: bool,
    /// Sideways cells for one cell along, and the length of that step in cells.
    side: f32,
    step: f32,
}

impl Way {
    fn new(b: Blow) -> Self {
        let (s, c) = (libm::sinf(b.toward), libm::cosf(b.toward));
        let along_x = c.abs() >= s.abs();
        let (main, other) = if along_x { (c, s) } else { (s, c) };
        let side = other / main.abs();
        Self { along_x, up: main >= 0.0, side, step: (1.0 + side * side).sqrt() }
    }
    fn at(&self, n: usize, line: usize, across: usize) -> usize {
        let l = if self.up { line } else { n - 1 - line };
        if self.along_x { across * n + l } else { l * n + across }
    }
    fn read(&self, n: usize, line: usize, src: &[f32], to: &mut [f32]) {
        for (j, v) in to.iter_mut().enumerate() {
            *v = src[self.at(n, line, j)];
        }
    }
}

impl Dunes {
    /// Bare flat ground of `n` by `n` cells of `cell` metres; `n` is a power of two.
    pub fn new(n: usize, cell: f32) -> Self {
        let z = vec![0.0; n * n];
        Self {
            n,
            cell,
            fill: cell.max(0.9),
            rock: z.clone(),
            sand: z.clone(),
            air: z.clone(),
            pocket: z.clone(),
            push: vec![[1.0, 0.0]; n * n],
            slid: z,
            pace: Vec::new(),
            aloft: vec![0.0; n],
            aloft_way: (true, true),
            fft: Fft::new(n),
            seconds: 0.0,
        }
    }

    pub fn side(&self) -> usize {
        self.n
    }
    pub fn cell(&self) -> f32 {
        self.cell
    }
    /// Seconds of wind so far.
    pub fn seconds(&self) -> f64 {
        self.seconds
    }
    pub fn ground(&self, i: usize) -> f32 {
        self.rock[i] + self.sand[i]
    }

    /// All the sand there is, on the ground and in the air, m3.
    pub fn volume(&self) -> f64 {
        let a = f64::from(self.cell);
        (self.sand.iter().map(|&s| f64::from(s)).sum::<f64>()) * a * a + self.aloft.iter().map(|&s| f64::from(s)).sum::<f64>() * a
    }

    /// Height of the surface at a point, metres; the field repeats for ever.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.sample(x, z, |i| self.ground(i))
    }

    pub fn sample(&self, x: f32, z: f32, of: impl Fn(usize) -> f32) -> f32 {
        let (u, v) = (x / self.cell - 0.5, z / self.cell - 0.5);
        let (i, j) = (u.floor(), v.floor());
        let (a, b) = (u - i, v - j);
        let m = self.n as i64;
        let at = |i: f32, j: f32| of((j as i64).rem_euclid(m) as usize * self.n + (i as i64).rem_euclid(m) as usize);
        let lo = at(i, j) * (1.0 - a) + at(i + 1.0, j) * a;
        let hi = at(i, j + 1.0) * (1.0 - a) + at(i + 1.0, j + 1.0) * a;
        lo * (1.0 - b) + hi * b
    }

    /// Height of the smooth surface that is drawn (a cubic B-spline through the cells).
    pub fn smooth_height(&self, x: f32, z: f32) -> f32 {
        let (u, v) = (x / self.cell - 0.5, z / self.cell - 0.5);
        let (i, j) = (u.floor(), v.floor());
        let w = |f: f32| {
            let e = 1.0 - f;
            [e * e * e / 6.0, (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0, (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0, f * f * f / 6.0]
        };
        let (a, b, m) = (w(u - i), w(v - j), self.n as i64);
        let mut sum = 0.0;
        for (r, b) in b.iter().enumerate() {
            for (c, a) in a.iter().enumerate() {
                let at = (j as i64 + r as i64 - 1).rem_euclid(m) as usize * self.n + (i as i64 + c as i64 - 1).rem_euclid(m) as usize;
                sum += a * b * self.ground(at);
            }
        }
        sum
    }

    /// The same field on a grid twice as fine, with every sand depth kept.
    pub fn finer(&self) -> Self {
        let mut d = Self::new(self.n * 2, self.cell * 0.5);
        let up = |a: &[f32]| -> Vec<f32> {
            let c = d.cell;
            (0..d.n * d.n).map(|i| self.sample(((i % d.n) as f32 + 0.5) * c, ((i / d.n) as f32 + 0.5) * c, |k| a[k])).collect()
        };
        (d.rock, d.sand) = (up(&self.rock), up(&self.sand));
        d.seconds = self.seconds;
        d
    }

    /// Heaps the sand up in soft lumps about `wide` metres across and up to `tall` higher or lower,
    /// for the wind to start from. Takes no sand from bare ground.
    pub fn lumps(&mut self, tall: f32, wide: f32, seed: u32) {
        let size = self.n as f32 * self.cell;
        let k = (size / wide).round().max(1.0) as usize;
        let dot = |i: usize, j: usize| ripples::noise((j % k * k + i % k) as u32 ^ seed.wrapping_mul(0x9e37_79b9)) * 2.0 - 1.0;
        for i in 0..self.n * self.n {
            let at = |v: usize| (v as f32 + 0.5) / self.n as f32 * k as f32;
            let (x, z) = (at(i % self.n), at(i / self.n));
            let (a, b) = (x.fract(), z.fract());
            let (a, b) = (a * a * (3.0 - 2.0 * a), b * b * (3.0 - 2.0 * b));
            let (x, z) = (x as usize, z as usize);
            let v = (dot(x, z) * (1.0 - a) + dot(x + 1, z) * a) * (1.0 - b) + (dot(x, z + 1) * (1.0 - a) + dot(x + 1, z + 1) * a) * b;
            self.sand[i] = (self.sand[i] + tall * v).max(0.0);
        }
    }

    /// The longest step that moves the ground no more than a third of a cell at a slip face.
    pub fn longest_step(&self, wind: Blow) -> f32 {
        0.35 * self.cell * self.cell / full_flux(wind.speed).max(1e-9)
    }

    /// Lets the wind blow for `dt` seconds, in as many steps as it needs.
    pub fn blow(&mut self, wind: Blow, dt: f32) {
        let parts = (dt / self.longest_step(wind)).ceil().clamp(1.0, 1e6);
        for _ in 0..parts as usize {
            self.step(wind, dt / parts);
        }
    }

    fn step(&mut self, wind: Blow, dt: f32) {
        self.seconds += f64::from(dt);
        self.find_pockets(wind);
        self.find_push(wind);
        self.carry(wind, dt);
        self.creep();
        // the lee side takes as many slides as it needs to stand
        for _ in 0..6 {
            self.slide(6);
            if self.steepest() < REPOSE * 1.12 {
                break;
            }
        }
    }

    /// Keeps the ground steady round someone while the hills further off go on wandering: `slow` is
    /// the pace within `near` metres, full pace begins at `far`. Call it again as they walk. No sand
    /// is made or lost at the border.
    pub fn steady_round(&mut self, x: f32, z: f32, near: f32, far: f32, slow: f32) {
        let (n, cell) = (self.n, self.cell);
        let size = n as f32 * cell;
        self.pace.resize(n * n, 1.0);
        // the field repeats: the nearest copy counts
        let off = |a: f32, b: f32| ((a - b + size * 0.5).rem_euclid(size) - size * 0.5).abs();
        rows(&mut self.pace, n, |j, row| {
            for (i, p) in row.iter_mut().enumerate() {
                let r = off((i as f32 + 0.5) * cell, x).hypot(off((j as f32 + 0.5) * cell, z));
                let t = ((r - near) / (far - near).max(1e-3)).clamp(0.0, 1.0);
                *p = slow + (1.0 - slow) * t * t * (3.0 - 2.0 * t);
            }
        });
    }

    /// The top of the still air: from every crest a surface that falls no faster than 14 degrees.
    fn find_pockets(&mut self, wind: Blow) {
        let (n, w) = (self.n, Way::new(wind));
        let fall = POCKET * self.cell * w.step;
        let mut last = vec![f32::MIN; n];
        let mut now = vec![0.0; n];
        let ground: Vec<f32> = self.rock.iter().zip(&self.sand).map(|(a, b)| a + b).collect();
        // the first turn finds what comes in over the edge, the second writes
        for line in (n * 2 / 3..2 * n).map(|k| k % n) {
            w.read(n, line, &ground, &mut now);
            for (j, h) in now.iter_mut().enumerate() {
                *h = h.max(between(&last, j as f32 - w.side) - fall);
            }
            for (j, h) in now.iter().enumerate() {
                self.pocket[w.at(n, line, j)] = *h;
            }
            std::mem::swap(&mut last, &mut now);
        }
    }

    /// For every point the height above it at which the sun comes in, with
    /// the sun `up` (tangent of its height) and its light travelling `toward` (as in [`Blow`]).
    /// Below 0 where it already shines, down to -0.5, so that the edge of a shadow lies between points.
    pub fn shade(&self, toward: f32, up: f32) -> Vec<f32> {
        let (n, w) = (self.n, Way::new(Blow { toward, speed: 0.0 }));
        let fall = up.max(0.01) * self.cell * w.step;
        let ground: Vec<f32> = self.rock.iter().zip(&self.sand).map(|(a, b)| a + b).collect();
        let (mut last, mut now, mut own) = (vec![f32::MIN; n], vec![0.0; n], vec![0.0; n]);
        let mut out = vec![0.0; n * n];
        for line in (0..2 * n).map(|k| k % n) {
            w.read(n, line, &ground, &mut own);
            for j in 0..n {
                let over = between(&last, j as f32 - w.side) - fall;
                out[w.at(n, line, j)] = (over - own[j]).max(-0.5);
                now[j] = own[j].max(over);
            }
            std::mem::swap(&mut last, &mut now);
        }
        // where the sun only just grazes the sand, a centimetre decides: even that out between
        // neighbours, or the grid shows as a honeycomb of light
        let mut even = out.clone();
        for (i, e) in even.iter_mut().enumerate() {
            let own = out[i];
            if own.abs() > 0.4 {
                continue;
            }
            let (x, z) = (i % n, i / n);
            let mut sum = own * 4.0;
            for (dx, dz, k) in [(1, 0, 2.0), (n - 1, 0, 2.0), (0, 1, 2.0), (0, n - 1, 2.0), (1, 1, 1.0), (n - 1, 1, 1.0), (1, n - 1, 1.0), (n - 1, n - 1, 1.0)] {
                sum += k * out[(z + dz) % n * n + (x + dx) % n].clamp(own - 0.2, own + 0.2);
            }
            *e = sum / 16.0;
        }
        even
    }

    /// The fine sand that the wind tears off the crests: for every point how thick it hangs there
    /// (about 1 right behind a sharp crest in a storm) and how high its middle is, metres.
    pub fn plumes(&self, wind: Blow) -> Vec<[f32; 2]> {
        let (n, w) = (self.n, Way::new(wind));
        let step = self.cell * w.step;
        let (keep, fall) = ((-step / 26.0).exp(), 0.09 * step);
        let mut out = vec![[0.0; 2]; n * n];
        let mut last = vec![[0.0f32, f32::MIN]; n];
        let mut now = last.clone();
        for line in (n / 2..2 * n).map(|k| k % n) {
            for (j, v) in now.iter_mut().enumerate() {
                let at = j as f32 - w.side;
                let (lo, f) = (at.floor(), at - at.floor());
                let (a, b) = (last[(lo as i32).rem_euclid(n as i32) as usize], last[(lo as i32 + 1).rem_euclid(n as i32) as usize]);
                let thick = (a[0] * (1.0 - f) + b[0] * f) * keep;
                // the height goes with whatever carries most of it
                let (p, q) = (a[0] * (1.0 - f) + 1e-6, b[0] * f + 1e-6);
                let mut high = (a[1].max(-1e3) * p + b[1].max(-1e3) * q) / (p + q) - fall;
                let i = w.at(n, line, j);
                let ground = self.ground(i);
                // sand leaves the ground where the push drops away in front of the wind
                let next = w.at(n, (line + 1) % n, j);
                let edge = ((self.pocket[next] - self.ground(next)) / (0.3 * self.cell)).clamp(0.0, 1.0) * (1.0 - ((self.pocket[i] - ground) / (0.3 * self.cell)).clamp(0.0, 1.0));
                let fresh = edge * (self.air[i] * 0.45).min(1.3);
                if fresh > thick {
                    high = ground + 0.15;
                }
                *v = [thick.max(fresh), high.max(ground)];
                out[i] = *v;
            }
            std::mem::swap(&mut last, &mut now);
        }
        out
    }

    /// The wind's push on hill and pocket together.
    fn find_push(&mut self, wind: Blow) {
        let n = self.n;
        let mut a: Vec<[f32; 2]> = self.pocket.iter().map(|&h| [h, 0.0]).collect();
        let mut spare = Vec::new();
        self.fft.plane(&mut a, &mut spare);
        let (s, c) = (libm::sinf(wind.toward), libm::cosf(wind.toward));
        let k1 = std::f32::consts::TAU / (n as f32 * self.cell);
        let soft = (1.1 * self.cell).powi(2);
        let scale = 1.0 / (n * n) as f32;
        let signed = |i: usize| if i < n / 2 { i as f32 } else { i as f32 - n as f32 };
        rows(&mut a, n, |z, row| {
            for (x, v) in row.iter_mut().enumerate() {
                let (kx, kz) = (signed(x) * k1, signed(z) * k1);
                let k = (kx * kx + kz * kz).sqrt();
                if k == 0.0 || x == n / 2 || z == n / 2 {
                    *v = [0.0; 2];
                    continue;
                }
                let (l, t) = (kx * c + kz * s, kz * c - kx * s);
                let damp = scale * (-k * k * soft).exp();
                // along: (A + iB sign) l^2/k, across: A l t / k. Both are real fields, so the
                // second travels as the imaginary part of the first.
                let (p, q, r) = (RISE * l * l / k * damp, LEAD * l * l.abs() / k * damp, RISE * l * t / k * damp);
                // (p + iq) + i r
                let (re, im) = (p, q + r);
                *v = [v[0] * re - v[1] * im, -(v[0] * im + v[1] * re)];
            }
        });
        self.fft.plane(&mut a, &mut spare);
        for (p, v) in self.push.iter_mut().zip(&a) {
            // on steep small things the linear answer runs away: ease it off
            let along = v[0] / (1.0 + v[0].abs() * 0.16);
            *p = [(1.0 + along).max(0.0), -v[1] / (1.0 + v[1].abs() * 0.5)];
        }
    }

    /// Takes the sand along the wind, picking up and dropping on the way.
    fn carry(&mut self, wind: Blow, dt: f32) {
        let (n, w) = (self.n, Way::new(wind));
        let full = full_flux(wind.speed);
        if full <= 0.0 {
            self.air.iter_mut().for_each(|a| *a *= 0.9);
            return;
        }
        let start = (START / wind.speed).powi(2);
        let norm = 1.0 / (1.0 - start);
        let way = (w.along_x, w.up);
        if way != self.aloft_way {
            // what was in the air at the old edge comes down there
            let old = Way { along_x: self.aloft_way.0, up: self.aloft_way.1, side: 0.0, step: 1.0 };
            for (j, a) in self.aloft.iter_mut().enumerate() {
                self.sand[old.at(n, 0, j)] += std::mem::take(a) / self.cell;
            }
            self.aloft_way = way;
        }
        // m2 of sand crossing one cell's width in this step, for each unit of flux
        let unit = full * dt / w.step;
        let part = 1.0 - (-self.cell * w.step / self.fill).exp();
        // in still air it drops at once
        let drop = 1.0 - (-self.cell * w.step / (0.45 * self.fill)).exp();
        let sign = if w.along_x == w.up { 1.0 } else { -1.0 };
        // sand rolls a little downhill as it goes, which keeps the crests whole across the wind
        let beside = |i: usize, by: usize| if w.along_x { (i + by * n) % (n * n) } else { i / n * n + (i % n + by) % n };
        let mut now = std::mem::take(&mut self.aloft);
        let mut next = vec![0.0; n];
        for line in 0..n {
            next.fill(0.0);
            for j in 0..n {
                let i = w.at(n, line, j);
                let [along, across] = self.push[i];
                let ground = self.rock[i] + self.sand[i];
                let still = ((self.pocket[i] - ground) / (0.06 * self.cell) - 0.3).clamp(0.0, 1.0);
                let press = (along * along + across * across).sqrt() * (1.0 - still);
                let hold = (press - start).max(0.0) * norm * press.sqrt() * unit;
                let have = now[j];
                let change = if hold < have {
                    (hold - have) * (part + (drop - part) * still)
                } else {
                    // no more than lies there
                    ((hold - have) * part).min(self.sand[i] * self.cell)
                } * self.pace.get(i).copied().unwrap_or(1.0);
                if self.slid[i] < 0.0 {
                    // moving sand wipes out a path
                    self.slid[i] = (self.slid[i] + 4.0 * change.abs() / self.cell).min(0.0);
                }
                self.sand[i] = (self.sand[i] - change / self.cell).max(0.0);
                let have = have + change;
                self.air[i] = have / unit;
                // on to the next line, turned a little by the ground
                let (a, b) = (beside(i, 1), beside(i, n - 1));
                let lean = (self.rock[b] + self.sand[b] - self.rock[a] - self.sand[a]) / (2.0 * self.cell);
                let turn = (across / along.max(0.35)).clamp(-0.7, 0.7) * (1.0 - still) * sign + 0.12 * lean.clamp(-0.7, 0.7);
                let to = j as f32 + (w.side + turn).clamp(-1.6, 1.6);
                let (lo, f) = (to.floor(), to - to.floor());
                let lo = (lo as i32).rem_euclid(n as i32) as usize;
                next[lo] += have * (1.0 - f);
                next[if lo + 1 == n { 0 } else { lo + 1 }] += have * f;
            }
            std::mem::swap(&mut now, &mut next);
        }
        self.aloft = now;
    }

    /// Landing grains knock the ones they hit a little downhill, which wears off whatever is only a
    /// cell or two wide.
    fn creep(&mut self) {
        let n = self.n;
        let mut change = vec![0.0f32; n * n];
        let (sand, rock, air, pace) = (&self.sand, &self.rock, &self.air, &self.pace);
        let slower = |i: usize, k: usize| if pace.is_empty() { 1.0 } else { pace[i].min(pace[k]) };
        rows(&mut change, n, |z, row| {
            let (up, here, down) = ((z + n - 1) % n * n, z * n, (z + 1) % n * n);
            for (x, c) in row.iter_mut().enumerate() {
                let (l, r, i) = (if x == 0 { n - 1 } else { x - 1 }, if x + 1 == n { 0 } else { x + 1 }, here + x);
                let mut sum = 0.0;
                for (k, share) in [(here + l, 0.045), (here + r, 0.045), (up + x, 0.045), (down + x, 0.045), (up + l, 0.022), (up + r, 0.022), (down + l, 0.022), (down + r, 0.022)] {
                    let d = rock[k] + sand[k] - rock[i] - sand[i];
                    let most = if d > 0.0 { sand[k] } else { sand[i] };
                    sum += (d.abs() * share * (air[i] + air[k]).min(2.0)).min(most * 0.1).copysign(d) * slower(i, k);
                }
                *c = sum;
            }
        });
        self.sand.iter_mut().zip(&change).for_each(|(s, c)| *s = (*s + c).max(0.0));
    }

    /// Lets sand slide wherever it stands too steep, `times` times over.
    pub fn slide(&mut self, times: usize) {
        let (n, cell) = (self.n, self.cell);
        self.slid.iter_mut().filter(|s| **s > 0.0).for_each(|s| *s *= 0.97);
        let mut change = vec![0.0f32; n * n];
        for _ in 0..times {
            let (sand, rock, pace) = (&self.sand, &self.rock, &self.pace);
            // each cell works out the same give and take as its neighbour does, so none is lost
            rows(&mut change, n, |z, row| {
                let (up, down) = (if z == 0 { n - 1 } else { z - 1 } * n, if z + 1 == n { 0 } else { z + 1 } * n);
                let here = z * n;
                for (x, c) in row.iter_mut().enumerate() {
                    let (l, r) = (if x == 0 { n - 1 } else { x - 1 }, if x + 1 == n { 0 } else { x + 1 });
                    let (s, h) = (sand[here + x], rock[here + x] + sand[here + x]);
                    let mut sum = 0.0;
                    let mut pair = |i: usize, far: f32, share: f32| {
                        let d = rock[i] + sand[i] - h;
                        let over = d.abs() - far;
                        if over > 0.0 {
                            let most = if d > 0.0 { sand[i] } else { s };
                            // ground that changes slowly still falls when it stands too steep
                            let slower = if pace.is_empty() { 1.0 } else { (pace[here + x].min(pace[i]) * 50.0).min(1.0) };
                            sum += (over * share).min(most * 0.12).copysign(d) * slower;
                        }
                    };
                    let (near, far) = (REPOSE * cell, REPOSE * cell * std::f32::consts::SQRT_2);
                    pair(here + l, near, 0.16);
                    pair(here + r, near, 0.16);
                    pair(up + x, near, 0.16);
                    pair(down + x, near, 0.16);
                    pair(up + l, far, 0.08);
                    pair(up + r, far, 0.08);
                    pair(down + l, far, 0.08);
                    pair(down + r, far, 0.08);
                    *c = sum;
                }
            });
            for ((s, c), slid) in self.sand.iter_mut().zip(&change).zip(&mut self.slid) {
                *s = (*s + c).max(0.0);
                *slid = if *slid < 0.0 { (*slid + 4.0 * c.abs()).min(0.0) } else { *slid + c.abs() };
            }
        }
    }

    /// Steepest slope anywhere that sand lies, as a tangent.
    pub fn steepest(&self) -> f32 {
        let n = self.n;
        let mut worst = 0.0f32;
        for z in 0..n {
            for x in 0..n {
                let i = z * n + x;
                if self.pace.get(i).is_some_and(|p| *p < 0.5) {
                    continue;
                }
                for j in [z * n + (x + 1) % n, (z + 1) % n * n + x] {
                    let d = self.ground(i) - self.ground(j);
                    if (if d > 0.0 { self.sand[i] } else { self.sand[j] }) > 0.05 {
                        worst = worst.max(d.abs() / self.cell);
                    }
                }
            }
        }
        worst
    }
}

/// How much harder the wind presses on a rise, and how far its push runs ahead of the ground.
const RISE: f32 = 3.4;
const LEAD: f32 = 2.0;

fn between(line: &[f32], at: f32) -> f32 {
    let n = line.len() as i32;
    let (lo, f) = (at.floor(), at - at.floor());
    let i = (lo as i32).rem_euclid(n);
    let j = if i + 1 == n { 0 } else { i + 1 };
    line[i as usize] * (1.0 - f) + line[j as usize] * f
}

#[cfg(test)]
mod tests;
