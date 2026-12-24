// SPDX-License-Identifier: MPL-2.0
//! A spring in a hollow between the dunes: a shallow pool, wet flats round it, and in them the places
//! where the water comes up from below and holds the grains apart. Those are quick.
//!
//! [`Soak`] is the place: its shape, where it is quick and how deep. [`Skin`] is what its surface does:
//! it gives way round whoever goes down, bulges beside them, trembles where it has fallen apart, runs
//! back in, gives off its water as it sets, and goes pale for a moment under a foot, as wet sand does.

use super::ground::Marks;
use super::quick::{DRY, Mire};
use super::super::Dunes;
use bevy_math::Vec2;
use std::f32::consts::TAU;

/// The picture of the place: cells a side and metres it covers.
pub const PICTURE: (usize, f32) = (512, 64.0);
/// Mean radius of the pool, metres.
const POOL: f32 = 4.4;

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn chance(i: i32, j: i32, seed: u32) -> f32 {
    let mut v = (i as u32).wrapping_mul(0x9e37_79b9) ^ (j as u32).wrapping_mul(0x85eb_ca6b) ^ seed.wrapping_mul(0xc2b2_ae35);
    v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
    v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

/// Smooth, between 0 and 1, lumps about one unit wide.
fn lumps(p: Vec2, seed: u32) -> f32 {
    let (i, j) = (p.x.floor(), p.y.floor());
    let (a, b) = (soft(p.x - i), soft(p.y - j));
    let at = |di: i32, dj: i32| chance(i as i32 + di, j as i32 + dj, seed);
    (at(0, 0) * (1.0 - a) + at(1, 0) * a) * (1.0 - b) + (at(0, 1) * (1.0 - a) + at(1, 1) * a) * b
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Soak {
    pub mid: [f32; 2],
    /// Height of the water.
    pub level: f32,
    pub seed: u32,
}

impl Soak {
    /// In the most even hollow near `p`.
    pub fn site(d: &Dunes, p: [f32; 2]) -> Self {
        let h = |x: f32, z: f32| d.smooth_height(x, z);
        let mut best = (f32::MAX, p, 0.0);
        for k in 0..41 * 41 {
            let c = [p[0] + (k % 41) as f32 * 5.0 - 100.0, p[1] + (k / 41) as f32 * 5.0 - 100.0];
            let ring = |r: f32| (0..12).map(move |a| (a as f32 / 12.0 * TAU).sin_cos()).map(move |(s, e)| h(c[0] + r * e, c[1] + r * s));
            let (lo, hi) = ring(9.0).chain(ring(16.0)).fold((f32::MAX, f32::MIN), |(l, m), y| (l.min(y), m.max(y)));
            let out = ring(30.0).sum::<f32>() / 12.0;
            // even within, and lower than what stands round it
            let cost = (hi - lo) - 0.35 * (out - lo).min(9.0);
            if cost < best.0 {
                best = (cost, c, lo);
            }
        }
        Self { mid: best.1, level: best.2 + 0.1, seed: 11 }
    }

    /// Radius against that of the shore in this direction, which has bays and tongues.
    fn round(&self, p: Vec2) -> f32 {
        let a = p.y.atan2(p.x);
        let w = |n: f32, k: i32| (n * a + chance(k, 7, self.seed) * TAU).sin();
        let shore = POOL * (1.0 + 0.26 * w(2.0, 1) + 0.13 * w(3.0, 2) + 0.07 * w(5.0, 3) + 0.04 * w(9.0, 4));
        p.length() / shore
    }

    fn from(&self, p: [f32; 2]) -> Vec2 {
        Vec2::new(p[0] - self.mid[0], p[1] - self.mid[1])
    }

    /// Height of the ground over the water as the large grid can hold it, and how much of it counts.
    pub fn large(&self, p: [f32; 2]) -> (f32, f32) {
        let q = self.from(p);
        let r = self.round(q);
        let floor = if r < 1.0 { -0.34 * (1.0 - r * r) } else { 0.055 * (r - 1.0) + 0.028 * (r - 1.0).powi(2) + 0.55 * soft((r - 2.3) / 2.2) };
        (floor, soft((24.0 - q.length()) / 11.0))
    }

    /// What is finer than that: hummocks, runnels, low swells of mud.
    pub fn fine(&self, p: [f32; 2]) -> f32 {
        let q = self.from(p);
        let near = soft((19.0 - q.length()) / 8.0);
        if near <= 0.0 {
            return 0.0;
        }
        let r = self.round(q);
        let big = lumps(q / 1.9, self.seed + 1) - 0.5;
        let small = lumps(q / 0.55 + 9.0, self.seed + 2) - 0.5;
        let tiny = lumps(q / 0.17 + 3.0, self.seed + 5) - 0.5;
        // runnels go down to the pool
        let a = q.y.atan2(q.x) + 0.25 * (lumps(q / 2.6, self.seed + 3) - 0.5);
        let run = (1.0 - ((a * 7.0 + 1.3).sin().abs() * r * 1.4).min(1.0)) * soft((r - 1.0) / 0.4) * soft((3.0 - r) / 0.8);
        near * (0.075 * big + 0.028 * small + 0.007 * tiny - 0.035 * run)
    }

    /// 0 firm, 1 as quick as it gets. Tongues of firm sand run through it.
    pub fn quick(&self, p: [f32; 2]) -> f32 {
        let q = self.from(p);
        let r = self.round(q);
        let band = soft((r - 0.10) / 0.25) * soft((2.45 - r) / 0.55);
        if band <= 0.0 {
            return 0.0;
        }
        let a = q.y.atan2(q.x);
        let tongue = (0..3).map(|k| {
            let to = (k as f32 + 0.25 + 0.4 * chance(k, 1, self.seed)) / 3.0 * TAU;
            let bend = to + 0.35 * (r * 1.7 + k as f32 * 2.0).sin();
            let off = ((a - bend + TAU * 1.5).rem_euclid(TAU) - TAU / 2.0).abs() * q.length();
            1.0 - soft((off - 0.45) / 0.7)
        }).fold(0.0f32, f32::max);
        band * soft((lumps(q / 2.4 + 5.0, self.seed + 4) - 0.18) / 0.22) * (1.0 - tongue)
    }

    /// The same for a place as large as a step or two.
    pub fn around(&self, p: [f32; 2]) -> f32 {
        (0..9).map(|k| {
            let (s, c) = (k as f32 * TAU / 8.0).sin_cos();
            let r = if k == 8 { 0.0 } else { 0.8 };
            self.quick([p[0] + r * c, p[1] + r * s])
        }).sum::<f32>() / 9.0
    }

    /// The ground for whoever goes in: `top` is the height of the surface there now.
    pub fn mire(&self, p: [f32; 2], top: f32) -> Mire {
        Mire { top, deep: 2.6 * soft((self.quick(p) - 0.25) / 0.6), wet: true, holds: DRY }
    }

    /// Red: height finer than the dunes' grid; green: quick; blue: height over the water; alpha: how
    /// near.
    pub fn picture(&self) -> Vec<[f32; 4]> {
        let (n, wide) = PICTURE;
        let cell = wide / n as f32;
        (0..n * n)
            .map(|i| {
                let p = [self.mid[0] - wide * 0.5 + ((i % n) as f32 + 0.5) * cell, self.mid[1] - wide * 0.5 + ((i / n) as f32 + 0.5) * cell];
                let (large, near) = self.large(p);
                [self.fine(p), self.quick(p), large + self.fine(p), near]
            })
            .collect()
    }

    /// Holds the dunes off: wet sand does not blow. For every state of the solver.
    pub fn hold(&self, d: &mut Dunes) {
        let (n, cell) = (d.side(), d.cell());
        let reach = (26.0 / cell) as i64;
        let mid = self.mid.map(|v| (v / cell) as i64);
        for j in -reach..=reach {
            for i in -reach..=reach {
                let (x, z) = (mid[0] + i, mid[1] + j);
                let (floor, w) = self.large([(x as f32 + 0.5) * cell, (z as f32 + 0.5) * cell]);
                if w > 0.0 {
                    let k = (z.rem_euclid(n as i64) as usize) * n + x.rem_euclid(n as i64) as usize;
                    let rock = d.ground(k) - d.sand[k];
                    d.sand[k] = (d.sand[k] + (self.level + floor - rock - d.sand[k]) * w).max(0.0);
                }
            }
        }
    }
}

/// Speed of the waves in sand that has fallen apart, m/s.
const WAVES: f32 = 0.95;

/// The surface on the cells of [`Marks`].
#[derive(Clone, Debug)]
pub struct Skin {
    n: usize,
    cell: f32,
    pub corner: [f32; 2],
    /// Height of the trembling, metres, and its speed.
    wave: Vec<f32>,
    rate: Vec<f32>,
    /// 1 has fallen apart, 0 has set.
    pub loose: Vec<f32>,
    /// Water that stands on it, metres.
    pub film: Vec<f32>,
    /// How far it is squeezed open, so that the water sinks in and it looks dry.
    pub pale: Vec<f32>,
    /// Where it is quick at all, and height over the water without tracks.
    quick: Vec<f32>,
    over: Vec<f32>,
    /// 0 outside the boxes that are worked on, while they are.
    edge: Vec<f32>,
    /// Cells that a picture has not shown yet.
    dirty: Option<[usize; 4]>,
    /// Places that are awake: middle and seconds since something moved there.
    awake: Vec<([f32; 2], f32)>,
}

/// Something that moves in it: where, how wide, m3 it has pushed in since last time, how hard it stirs
/// (0 to 1), and how much it presses (0 to 1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stir {
    pub at: [f32; 2],
    pub wide: f32,
    pub room: f32,
    pub stirs: f32,
    pub press: f32,
}

impl Skin {
    pub fn new(n: usize, cell: f32) -> Self {
        let z = || vec![0.0; n * n];
        Self { n, cell, corner: [f32::MAX; 2], wave: z(), rate: z(), loose: z(), film: z(), pale: z(), quick: z(), over: z(), edge: z(), dirty: None, awake: Vec::new() }
    }

    /// Lies over the square of the tracks.
    pub fn follow(&mut self, corner: [f32; 2], soak: &Soak) {
        if self.corner == corner {
            return;
        }
        let n = self.n as i32;
        let by = if self.corner[0] == f32::MAX { [n, n] } else { [0, 1].map(|k| ((corner[k] - self.corner[k]) / self.cell).round() as i32) };
        self.corner = corner;
        self.dirty = Some([0, self.n, 0, self.n]);
        for a in [&mut self.wave, &mut self.rate, &mut self.loose, &mut self.film, &mut self.pale] {
            let old = std::mem::replace(a, vec![0.0; (n * n) as usize]);
            for z in 0..n {
                for x in 0..n {
                    let (u, v) = (x + by[0], z + by[1]);
                    if (0..n).contains(&u) && (0..n).contains(&v) {
                        a[(z * n + x) as usize] = old[(v * n + u) as usize];
                    }
                }
            }
        }
        for i in 0..(n * n) as usize {
            let p = self.middle(i);
            self.quick[i] = soak.quick(p);
            self.over[i] = soak.large(p).0 + soak.fine(p);
        }
    }

    fn middle(&self, i: usize) -> [f32; 2] {
        [self.corner[0] + ((i % self.n) as f32 + 0.5) * self.cell, self.corner[1] + ((i / self.n) as f32 + 0.5) * self.cell]
    }

    /// The box of cells round a point.
    fn window(&self, at: [f32; 2], reach: f32) -> Option<[usize; 4]> {
        let q = |k: usize, r: f32| ((at[k] + r - self.corner[k]) / self.cell).clamp(2.0, self.n as f32 - 3.0) as usize;
        let w = [q(0, -reach), q(0, reach), q(1, -reach), q(1, reach)];
        (w[0] + 2 < w[1] && w[2] + 2 < w[3]).then_some(w)
    }

    /// Height of the trembling at a point.
    pub fn height(&self, p: [f32; 2]) -> f32 {
        let q = [0, 1].map(|k| (p[k] - self.corner[k]) / self.cell - 0.5);
        if q.iter().any(|v| *v < 1.0 || *v > self.n as f32 - 2.0) {
            return 0.0;
        }
        let (x, z) = (q[0] as usize, q[1] as usize);
        let (a, b) = (q[0].fract(), q[1].fract());
        let w = |i: usize, j: usize| self.wave[(z + j) * self.n + x + i];
        (w(0, 0) * (1.0 - a) + w(1, 0) * a) * (1.0 - b) + (w(0, 1) * (1.0 - a) + w(1, 1) * a) * b
    }

    /// How far it has fallen apart at a point.
    pub fn loose_at(&self, p: [f32; 2]) -> f32 {
        self.window(p, self.cell * 3.0).map_or(0.0, |w| self.loose[(w[2] + w[3]) / 2 * self.n + (w[0] + w[1]) / 2])
    }

    /// Goes on for `dt` seconds with everything that moves in it.
    pub fn step(&mut self, marks: &mut Marks, stirs: &[Stir], time: f32, dt: f32) {
        for s in stirs {
            self.push(marks, s, time, dt);
            if s.stirs > 0.01 || s.room.abs() > 1e-6 || s.press > 0.01 {
                match self.awake.iter_mut().find(|a| (a.0[0] - s.at[0]).hypot(a.0[1] - s.at[1]) < 1.2) {
                    Some(a) => *a = (s.at, 0.0),
                    None => self.awake.push((s.at, 0.0)),
                }
            }
        }
        for a in &mut self.awake {
            a.1 += dt;
        }
        self.awake.retain(|a| a.1 < 26.0);
        let boxes: Vec<_> = self.awake.iter().filter_map(|a| self.window(a.0, 2.6)).collect();
        // every cell once, however many boxes hold it, and how near the end of its box it is
        let mut runs = Vec::new();
        let (z0, z1) = boxes.iter().fold((self.n, 0), |(a, b), w| (a.min(w[2]), b.max(w[3])));
        for z in z0..z1 {
            let mut row: Vec<_> = boxes.iter().filter(|b| (b[2]..b[3]).contains(&z)).map(|b| (b[0], b[1])).collect();
            row.sort_unstable();
            for (a, b) in row {
                match runs.last_mut() {
                    Some((y, _, end)) if *y == z && a <= *end => *end = b.max(*end),
                    _ => runs.push((z, a, b)),
                }
            }
        }
        for w in &boxes {
            for z in w[2]..w[3] {
                for x in w[0]..w[1] {
                    let e = (x - w[0]).min(w[1] - 1 - x).min(z - w[2]).min(w[3] - 1 - z) as f32 / 14.0;
                    let i = z * self.n + x;
                    self.edge[i] = self.edge[i].max(0.90 + 0.10 * e.min(1.0));
                }
            }
        }
        self.flow(marks, &runs, dt);
        for w in &boxes {
            for z in w[2]..w[3] {
                self.edge[z * self.n + w[0]..z * self.n + w[1]].fill(0.0);
            }
            marks.touched([w[0], w[2]], [w[1], w[3]]);
            self.dirty = Some(self.dirty.map_or(*w, |d: [usize; 4]| [d[0].min(w[0]), d[1].max(w[1]), d[2].min(w[2]), d[3].max(w[3])]));
        }
    }

    /// What one of them does to the sand round it.
    fn push(&mut self, marks: &mut Marks, s: &Stir, time: f32, dt: f32) {
        let reach = s.wide + 0.65;
        let Some([x0, x1, z0, z1]) = self.window(s.at, reach) else { return };
        let far = |x: usize, z: usize| {
            let p = [self.corner[0] + (x as f32 + 0.5) * self.cell, self.corner[1] + (z as f32 + 0.5) * self.cell];
            Vec2::new(p[0] - s.at[0], p[1] - s.at[1])
        };
        // what is pushed in comes up beside it; what is pulled out leaves a hole where it was
        let share = |d: f32| if s.room > 0.0 { (-((d - s.wide * 1.35) / (0.35 * s.wide + 0.08)).powi(2)).exp() } else { soft((s.wide * 1.25 - d) / (s.wide * 0.8)) };
        let mut all = 0.0;
        for z in z0..z1 {
            for x in x0..x1 {
                all += share(far(x, z).length()) * (0.2 + 0.8 * self.quick[z * self.n + x]);
            }
        }
        let per = if all > 0.0 { s.room / (all * self.cell * self.cell) } else { 0.0 };
        for z in z0..z1 {
            for x in x0..x1 {
                let i = z * self.n + x;
                let q = far(x, z);
                let d = q.length();
                let near = soft((s.wide + 0.62 - d) / 0.55);
                let quick = self.quick[i];
                marks.lift(i, per * share(d) * (0.2 + 0.8 * quick));
                self.loose[i] += (1.0 - self.loose[i]) * (near * quick * s.stirs * 5.0 * dt).min(1.0);
                // wet sand that is squeezed opens up and drinks its water
                let ring = soft((s.wide + 0.22 - d) / 0.22) * s.press * (1.0 - self.loose[i]);
                self.pale[i] += (ring - self.pale[i]).max(0.0) * (dt * 9.0).min(1.0);
                // it shakes unevenly, limb by limb
                let shake = (time * 13.0 + q.x * 7.0).sin() * (time * 9.1 + q.y * 8.0).cos() + 0.5 * (time * 21.0 + d * 11.0).sin();
                self.rate[i] += shake * near * s.stirs * quick * 1.1 * dt;
            }
        }
    }

    /// `runs` are rows of cells: z, and x from and up to.
    fn flow(&mut self, marks: &mut Marks, runs: &[(usize, usize, usize)], dt: f32) {
        let n = self.n;
        let k = (WAVES / self.cell).powi(2);
        // the finest step the waves allow
        let parts = (dt * WAVES / self.cell / 0.6).ceil().max(1.0);
        let h = dt / parts;
        for _ in 0..parts as usize {
            for &(z, x0, x1) in runs {
                for i in z * n + x0..z * n + x1 {
                    if self.quick[i] < 0.02 && self.over[i] > 0.0 {
                        continue;
                    }
                    let a = &self.wave;
                    let bend = a[i - 1] + a[i + 1] + a[i - n] + a[i + n] - 4.0 * a[i];
                    // set sand quakes a little like jelly; open water runs on
                    let fluid = if self.over[i] < -0.02 { 0.95 } else { (0.18 + 0.82 * self.loose[i]) * self.quick[i] };
                    let slow = h * (0.9 + 9.0 * (1.0 - fluid));
                    self.rate[i] = (self.rate[i] + (k * fluid * bend - 30.0 * (1.0 - fluid) * a[i]) * h) / (1.0 + slow + 0.5 * slow * slow);
                }
            }
            for &(z, x0, x1) in runs {
                for i in z * n + x0..z * n + x1 {
                    // it dies away towards the end of the box
                    self.wave[i] = ((self.wave[i] + self.rate[i] * h) * self.edge[i]).clamp(-0.05, 0.05);
                }
            }
        }
        // the mud itself runs level, as fast as it is loose; set sand only where it is too steep
        let runny = 0.014 * dt / (self.cell * self.cell) / 3.0 * 0.5;
        for _ in 0..3 {
            for by in [1, n] {
                for &(z, x0, x1) in runs {
                    for i in z * n + x0..z * n + x1 {
                        let j = i + by;
                        let d = marks.level(j) - marks.level(i);
                        if d == 0.0 {
                            continue;
                        }
                        let run = self.loose[i] * self.quick[i] + self.loose[j] * self.quick[j];
                        let steep = (d.abs() - 1.15 * self.cell).max(0.0).copysign(d) * 0.20;
                        let m = d * (runny * run).min(0.12) + steep;
                        marks.lift(i, m);
                        marks.lift(j, -m);
                    }
                }
            }
        }
        let (sets, dries, fills) = ((-dt / 5.5).exp(), dt / 9.0, (-dt / 1.6).exp());
        for &(z, x0, x1) in runs {
            for i in z * n + x0..z * n + x1 {
                let was = self.loose[i];
                self.loose[i] *= sets;
                // grains settle, water is left on top and finds its way back
                self.film[i] += (was - self.loose[i]) * 0.030 * self.quick[i];
                self.film[i] -= self.film[i] * dries;
                self.pale[i] *= fills;
                // the spring lifts it all level again, slowly
                let m = marks.level(i);
                marks.lift(i, -m * (dt * 0.035 * self.quick[i]).min(1.0));
            }
        }
    }

    /// What has changed since last time, for the picture: height of the trembling, loose, film, pale;
    /// and the box of cells it is for (x from and up to, z from and up to).
    pub fn picture(&mut self) -> Option<([usize; 4], Vec<[f32; 4]>)> {
        let d = self.dirty.take()?;
        let of = |i: usize| [self.wave[i], self.loose[i] * self.quick[i], self.film[i], self.pale[i]];
        Some((d, (d[2]..d[3]).flat_map(|z| (z * self.n + d[0]..z * self.n + d[1]).map(of)).collect()))
    }
}
