// SPDX-License-Identifier: MPL-2.0
//! What a live game stands on: the dunes gliding from one state of the solver to the next, and a fine
//! square round the player that keeps the tracks.

use super::super::render::{Desert, Looks};
use super::super::{Blow, Dunes, Tread};
use bevy_math::{Vec2, Vec3};

/// The dunes as they show now, and where they come from and go to.
#[derive(Clone, Debug)]
pub struct Land {
    pub now: Dunes,
    still: [Vec<f32>; 2],
    from: Vec<f32>,
    to: Vec<f32>,
    /// How far along, 0 to 1, and seconds for the whole way.
    glide: [f32; 2],
}

impl Land {
    pub fn new(now: Dunes, still: Vec<f32>) -> Self {
        Self { still: [still.clone(), still], from: now.sand.clone(), to: now.sand.clone(), now, glide: [1.0, 1.0] }
    }

    /// The next state has come: glide there within `seconds`.
    pub fn arrive(&mut self, sand: &[f32], still: Vec<f32>, slid: &[f32], seconds: f32) -> bool {
        if sand.len() != self.to.len() || still.len() != sand.len() || slid.len() != sand.len() {
            return false;
        }
        self.from.copy_from_slice(&self.now.sand);
        self.to.copy_from_slice(sand);
        self.still[0] = std::mem::replace(&mut self.still[1], still);
        self.now.slid.copy_from_slice(slid);
        self.glide = [0.0, seconds.clamp(0.05, 2.0)];
        true
    }

    /// `looks` go with the state that [`Land::arrive`] was given.
    pub fn show(&self, desert: &Desert, queue: &wgpu::Queue, looks: &Looks) {
        desert.set_looks(queue, looks);
    }

    pub fn step(&mut self, desert: &Desert, queue: &wgpu::Queue, dt: f32) {
        if self.glide[0] >= 1.0 {
            return;
        }
        self.glide[0] = (self.glide[0] + dt / self.glide[1]).min(1.0);
        let t = self.glide[0];
        for i in 0..self.now.sand.len() {
            let h = self.from[i] + (self.to[i] - self.from[i]) * t;
            self.now.sand[i] = h;
            self.now.pocket[i] = h + self.still[0][i] + (self.still[1][i] - self.still[0][i]) * t;
        }
        desert.set_heights(queue, &self.now);
    }

    pub fn height(&self, p: [f32; 2]) -> f32 {
        self.now.smooth_height(p[0], p[1])
    }

    pub fn grade(&self, p: [f32; 2]) -> [f32; 2] {
        let h = |x: f32, z: f32| self.now.smooth_height(p[0] + x, p[1] + z);
        [(h(0.4, 0.0) - h(-0.4, 0.0)) / 0.8, (h(0.0, 0.4) - h(0.0, -0.4)) / 0.8]
    }
}

/// Sand depth that means untouched.
const LEVEL: f32 = 1.0;

/// The fine square of tracks.
#[derive(Clone, Debug)]
pub struct Marks {
    sand: Dunes,
    pub corner: [f32; 2],
    n: usize,
    cell: f32,
    dirty: Option<[[usize; 2]; 2]>,
}

impl Marks {
    pub fn new(n: usize, cell: f32) -> Self {
        let mut sand = Dunes::new(n, cell);
        sand.sand.fill(LEVEL);
        sand.pocket.fill(LEVEL);
        sand.air.fill(1.0);
        Self { sand, corner: [0.0; 2], n, cell, dirty: None }
    }

    /// Height of the tracks above the dunes.
    pub fn height(&self, p: [f32; 2]) -> f32 {
        self.sand.height(p[0] - self.corner[0], p[1] - self.corner[1]) - LEVEL
    }

    /// Is a point well inside the square?
    pub fn holds(&self, p: [f32; 2]) -> bool {
        let wide = self.n as f32 * self.cell;
        (0..2).all(|k| (1.0..wide - 1.0).contains(&(p[k] - self.corner[k])))
    }

    /// Keeps the square round someone; the tracks stay where they are.
    pub fn follow(&mut self, at: [f32; 2], slack: f32) {
        let (n, cell) = (self.n, self.cell);
        let half = n as f32 * cell * 0.5;
        let mid = [at[0] - self.corner[0] - half, at[1] - self.corner[1] - half];
        if mid[0].hypot(mid[1]) < slack {
            return;
        }
        let by = mid.map(|v| (v / cell).round() as i32);
        self.corner = [self.corner[0] + by[0] as f32 * cell, self.corner[1] + by[1] as f32 * cell];
        let shift = |a: &mut Vec<f32>, fill: f32| {
            let old = std::mem::replace(a, vec![fill; n * n]);
            for z in 0..n as i32 {
                let from = z + by[1];
                if (0..n as i32).contains(&from) {
                    let (x0, x1) = ((-by[0]).clamp(0, n as i32), (n as i32 - by[0]).clamp(0, n as i32));
                    if x0 < x1 {
                        let (t, f) = ((z * n as i32 + x0) as usize, (from * n as i32 + x0 + by[0]) as usize);
                        let w = (x1 - x0) as usize;
                        a[t..t + w].copy_from_slice(&old[f..f + w]);
                    }
                }
            }
        };
        shift(&mut self.sand.sand, LEVEL);
        shift(&mut self.sand.slid, 0.0);
        shift(&mut self.sand.pocket, LEVEL);
        self.dirty = Some([[0; 2], [n; 2]]);
    }

    /// Cells round a point have changed. Where sand has just moved there are no ripples.
    fn touch(&mut self, at: [f32; 2], reach: f32) {
        let (n, cell) = (self.n, self.cell);
        let lo = at.map(|v| (((v - reach) / cell).max(0.0) as usize).min(n));
        let hi = at.map(|v| (((v + reach) / cell).max(0.0) as usize + 1).min(n));
        for z in lo[1]..hi[1] {
            for i in z * n + lo[0]..z * n + hi[0] {
                self.sand.pocket[i] = self.sand.sand[i] + ((self.sand.sand[i] - LEVEL).abs() * 30.0).min(1.5);
            }
        }
        self.dirty = Some(match self.dirty {
            Some([a, b]) => [[a[0].min(lo[0]), a[1].min(lo[1])], [b[0].max(hi[0]), b[1].max(hi[1])]],
            None => [lo, hi],
        });
    }

    /// A foot comes down, on ground of the slope `grade`.
    pub fn stamp(&mut self, foot: Tread, grade: [f32; 2]) {
        let at = [foot.at[0] - self.corner[0], foot.at[1] - self.corner[1]];
        self.sand.stamp(&Tread { at, ..foot }, grade);
        self.sand.slide_near(at, 0.8, grade, 14);
        self.touch(at, 0.9);
    }

    /// Someone wades from `a` to `b`, `down` metres deep.
    pub fn part(&mut self, a: [f32; 2], b: [f32; 2], down: f32, grade: [f32; 2]) {
        let here = |p: [f32; 2]| [p[0] - self.corner[0], p[1] - self.corner[1]];
        let (a, b) = (here(a), here(b));
        self.sand.part(a, b, down);
        self.sand.slide_near(b, 1.4, grade, 2);
        self.touch(b, 1.5);
    }

    /// Works over the square within `reach` metres of a point: `of` gets the way from that point and
    /// the height of the tracks there, and says the new height.
    pub fn shape(&mut self, at: [f32; 2], reach: f32, of: impl Fn(Vec2, f32) -> f32) {
        let (n, cell) = (self.n, self.cell);
        let mid = [at[0] - self.corner[0], at[1] - self.corner[1]];
        let lo = mid.map(|v| (((v - reach) / cell).max(0.0) as usize).min(n));
        let hi = mid.map(|v| (((v + reach) / cell).max(0.0) as usize + 1).min(n));
        for z in lo[1]..hi[1] {
            for x in lo[0]..hi[0] {
                let p = Vec2::new((x as f32 + 0.5) * cell - mid[0], (z as f32 + 0.5) * cell - mid[1]);
                if p.length_squared() < reach * reach {
                    let s = &mut self.sand.sand[z * n + x];
                    *s = (LEVEL + of(p, *s - LEVEL)).max(0.0);
                }
            }
        }
        self.touch(mid, reach);
    }

    /// Sand within `reach` metres runs down until it can lie, on dunes of the slope `grade`.
    pub fn run_in(&mut self, at: [f32; 2], reach: f32, grade: [f32; 2], times: usize) {
        if self.holds(at) {
            let mid = [at[0] - self.corner[0], at[1] - self.corner[1]];
            self.sand.slide_near(mid, reach, grade, times);
            self.touch(mid, reach + 0.1);
        }
    }

    /// `much` m3 of sand come down at a point.
    pub fn sprinkle(&mut self, at: [f32; 2], much: f32) {
        if self.holds(at) {
            let mid = [at[0] - self.corner[0], at[1] - self.corner[1]];
            let [x, z] = mid.map(|v| (v / self.cell) as usize);
            for (dx, dz, share) in [(0, 0, 0.36), (1, 0, 0.16), (0, 1, 0.16), (1, 1, 0.16), (2, 1, 0.16)] {
                self.sand.sand[(z + dz) * self.n + x + dx] += much * share / (self.cell * self.cell);
            }
            self.touch(mid, 0.1);
        }
    }

    /// Height of one cell above the dunes, and a little more or less of it.
    pub fn level(&self, i: usize) -> f32 {
        self.sand.sand[i] - LEVEL
    }

    pub fn lift(&mut self, i: usize, by: f32) {
        self.sand.sand[i] = (self.sand.sand[i] + by).max(0.0);
    }

    /// Cells of a box have been lifted.
    pub fn touched(&mut self, lo: [usize; 2], hi: [usize; 2]) {
        for z in lo[1]..hi[1] {
            for i in z * self.n + lo[0]..z * self.n + hi[0] {
                self.sand.pocket[i] = self.sand.sand[i] + ((self.sand.sand[i] - LEVEL).abs() * 30.0).min(1.5);
            }
        }
        self.dirty = Some(self.dirty.map_or([lo, hi], |[a, b]| [[a[0].min(lo[0]), a[1].min(lo[1])], [b[0].max(hi[0]), b[1].max(hi[1])]]));
    }

    /// The wind closes the tracks: after `last` seconds little is left of them.
    pub fn fade(&mut self, wind: Blow, seconds: f32, last: f32) {
        self.sand.rub_out(wind, seconds);
        let keep = (-3.0 * seconds / last).exp();
        for i in 0..self.sand.sand.len() {
            let left = (self.sand.sand[i] - LEVEL) * keep;
            self.sand.sand[i] = LEVEL + left;
            self.sand.pocket[i] = LEVEL + left + (left.abs() * 30.0).min(1.5);
        }
        self.dirty = Some([[0; 2], [self.n; 2]]);
    }

    /// Sends what has changed.
    pub fn send(&mut self, desert: &mut Desert, queue: &wgpu::Queue) {
        if let Some([lo, hi]) = self.dirty.take() {
            desert.set_drift_part(queue, &self.sand, self.corner, LEVEL, lo, hi);
        }
    }
}

impl Land {
    /// Depth of the still air at a point, metres: behind a crest one is out of the wind.
    pub fn shelter(&self, p: [f32; 2]) -> f32 {
        self.now.sample(p[0], p[1], |i| self.now.pocket[i] - self.now.ground(i))
    }
}

/// Feet on the tracks on the dunes.
pub fn foot(land: &Land, marks: &Marks, p: [f32; 2]) -> Vec3 {
    Vec3::new(p[0], land.height(p) + marks.height(p), p[1])
}
