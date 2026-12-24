// SPDX-License-Identifier: MPL-2.0
//! The brink of a dune from close by: a true edge where the two flanks meet, and the feet that break
//! it. The big grid rounds a brink off over a metre or two; [`Edge`] works on a fine square of its own.

use super::{Blow, Dunes, REPOSE};

/// One footfall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tread {
    pub at: [f32; 2],
    /// The way the foot points, length 1.
    pub toward: [f32; 2],
    /// How deep it sinks, metres.
    pub deep: f32,
}

impl Dunes {
    /// A foot comes down on a fine grid, where the ground under the sand has the slope `grade`.
    pub fn stamp(&mut self, t: &Tread, grade: [f32; 2]) {
        let (n, cell) = (self.side(), self.cell());
        let (u, v) = (t.at[0] / cell, t.at[1] / cell);
        let reach = (0.6 / cell) as i32;
        let [gx, gz] = grade;
        for j in -reach..=reach {
            for i in -reach..=reach {
                let (x, z) = (u as i32 + i, v as i32 + j);
                if x < 0 || z < 0 || x >= n as i32 || z >= n as i32 {
                    continue;
                }
                let (dx, dz) = ((x as f32 + 0.5 - u) * cell, (z as f32 + 0.5 - v) * cell);
                let (a, b) = (dx * t.toward[0] + dz * t.toward[1], dz * t.toward[0] - dx * t.toward[1]);
                // the heel goes deeper than the ball of the foot, and the sole is level on a slope
                let e = (a / 0.17).powi(2) + (b / 0.085).powi(2);
                let sole = (1.0 - e * e * 0.6).clamp(0.0, 1.0);
                let level = -(gx * dx + gz * dz) * 0.8;
                let push = (-(e.sqrt() - 1.55).powi(2) * 5.0).exp() * t.deep * 0.30 * (1.0 - 1.6 * (gx * dx + gz * dz) / 0.3).clamp(0.2, 2.2);
                let c = &mut self.sand[z as usize * n + x as usize];
                *c = (*c + sole * (level - t.deep * (1.0 - 0.25 * a / 0.17)) + push * (1.0 - sole)).max(0.0);
            }
        }
    }

    /// Lets sand slide within `reach` metres of a point alone, on ground of the slope `grade`.
    pub fn slide_near(&mut self, at: [f32; 2], reach: f32, grade: [f32; 2], times: usize) {
        let (n, cell) = (self.side() as i32, self.cell());
        let r = (reach / cell).ceil() as i32;
        let (ci, cj) = ((at[0] / cell) as i32, (at[1] / cell) as i32);
        let (x0, x1, z0, z1) = ((ci - r).max(0), (ci + r).min(n - 1), (cj - r).max(0), (cj + r).min(n - 1));
        if x0 >= x1 || z0 >= z1 {
            return;
        }
        for k in 0..times {
            // pair by pair, each time from another side, so that nothing is lost and nothing leans
            for (dx, dz) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let far = REPOSE * cell * ((dx * dx + dz * dz) as f32).sqrt();
                let rise = (grade[0] * dx as f32 + grade[1] * dz as f32) * cell;
                let (lo, hi) = (z0 + i32::from(dz < 0), z1 - i32::from(dz > 0));
                for z in lo..=hi {
                    let z = if k % 2 == 1 { lo + hi - z } else { z };
                    for x in x0..=x1 - dx {
                        let x = if k % 2 == 1 { x0 + x1 - dx - x } else { x };
                        let (i, j) = ((z * n + x) as usize, ((z + dz) * n + x + dx) as usize);
                        let d = self.sand[j] + rise - self.sand[i];
                        let over = d.abs() - far;
                        if over > 0.0 {
                            let most = if d > 0.0 { self.sand[j] } else { self.sand[i] };
                            let m = (over * 0.4).min(most * 0.5).copysign(d);
                            self.sand[i] += m;
                            self.sand[j] -= m;
                        }
                    }
                }
            }
        }
    }
}

/// A fine square laid over a brink.
#[derive(Clone, Debug)]
pub struct Edge {
    /// What [`Desert::set_drift`](super::render::Desert::set_drift) wants, for the level [`Edge::LEVEL`].
    pub dunes: Dunes,
    /// Corner of the square, in the axes of the big field.
    pub corner: [f32; 2],
    /// The smooth ground under it.
    under: Vec<f32>,
    /// The sand as the wind had left it, before anyone came.
    calm: Vec<f32>,
}

/// Half the width of the strip that the big grid has rounded off, metres.
const ROUND: f32 = 2.4;

impl Edge {
    pub const LEVEL: f32 = 1.0;

    /// Sharpens the brink that runs along `line` (points a metre or so apart, in the axes of the big
    /// field) on a square of `n` cells of `cell` metres.
    pub fn sharpen(land: &Dunes, line: &[[f32; 2]], corner: [f32; 2], n: usize, cell: f32) -> Self {
        let mut dunes = Dunes::new(n, cell);
        let mut under = vec![0.0; n * n];
        super::rows(&mut under, n, |z, row| {
            for (x, h) in row.iter_mut().enumerate() {
                *h = land.smooth_height(corner[0] + (x as f32 + 0.5) * cell, corner[1] + (z as f32 + 0.5) * cell);
            }
        });
        super::rows(&mut dunes.sand, n, |z, row| {
            for (x, s) in row.iter_mut().enumerate() {
                let p = [corner[0] + (x as f32 + 0.5) * cell, corner[1] + (z as f32 + 0.5) * cell];
                let here = under[z * n + x];
                *s = Self::LEVEL + sharp(land, line, p, here) - here;
            }
        });
        dunes.air.fill(1.0);
        let calm = dunes.sand.clone();
        Self { dunes, corner, under, calm }
    }

    /// Height of the surface, in the axes of the big field. Only inside the square.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.dunes.sample(x - self.corner[0], z - self.corner[1], |i| self.under[i] + self.dunes.sand[i] - Self::LEVEL)
    }

    /// Feet press the sand down and aside; what then stands too steep slides.
    pub fn tread(&mut self, steps: &[Tread]) {
        let n = self.dunes.side();
        let mut full = self.dunes.clone();
        let low = self.under.iter().copied().fold(f32::MAX, f32::min) - 8.0;
        full.sand.iter_mut().zip(&self.under).for_each(|(s, u)| *s += u - Self::LEVEL - low);
        let before = full.sand.clone();
        for t in steps {
            let grade = |dx: f32, dz: f32| (self.height(t.at[0] + dx, t.at[1] + dz) - self.height(t.at[0] - dx, t.at[1] - dz)) / 0.6;
            let g = [grade(0.3, 0.0), grade(0.0, 0.3)];
            full.stamp(&Tread { at: [t.at[0] - self.corner[0], t.at[1] - self.corner[1]], ..*t }, g);
        }
        full.slid.fill(0.0);
        full.slide(60);
        for i in 0..n * n {
            let moved = (full.sand[i] - before[i]).abs();
            self.dunes.sand[i] = full.sand[i] + low - self.under[i] + Self::LEVEL;
            self.dunes.slid[i] = full.slid[i].min(0.3);
            // no ripples where the sand has just moved
            self.dunes.pocket[i] = self.dunes.sand[i] + (moved * 40.0).min(1.5);
        }
    }

    /// `seconds` of wind over the tracks: they run in, soften and are gone after some `last` seconds,
    /// while the edge itself stays keen. What feet moved adds up to nothing, so no sand is lost.
    pub fn wear(&mut self, wind: Blow, seconds: f32, last: f32) {
        let mut marks = Dunes::new(self.dunes.side(), self.dunes.cell());
        for ((m, s), c) in marks.sand.iter_mut().zip(&self.dunes.sand).zip(&self.calm) {
            *m = s - c + 2.0;
        }
        marks.rub_out(wind, seconds);
        let keep = (-3.0 * seconds / last.max(1e-3)).exp();
        for (i, m) in marks.sand.iter().enumerate() {
            let left = (m - 2.0) * keep;
            self.dunes.sand[i] = self.calm[i] + left;
            self.dunes.slid[i] *= keep;
            // ripples come back where the marks have gone
            self.dunes.pocket[i] = self.dunes.sand[i] + (self.dunes.pocket[i] - self.dunes.sand[i]).max(0.0).min(left.abs() * 60.0);
        }
    }

    /// A body wades from `a` to `b`, both in the axes of the big field, `down` metres deep.
    pub fn wade(&mut self, a: [f32; 2], b: [f32; 2], down: f32) {
        let here = |p: [f32; 2]| [p[0] - self.corner[0], p[1] - self.corner[1]];
        self.dunes.part(here(a), here(b), down);
    }

    /// Sand runs in wherever the real ground stands too steep.
    pub fn settle(&mut self, times: usize) {
        let low = self.under.iter().copied().fold(f32::MAX, f32::min) - 8.0;
        let up = |u: &f32| u - Self::LEVEL - low;
        self.dunes.sand.iter_mut().zip(&self.under).for_each(|(s, u)| *s += up(u));
        self.dunes.slide(times);
        self.dunes.sand.iter_mut().zip(&self.under).for_each(|(s, u)| *s -= up(u));
    }

    /// The highest point of the edge across `line` at each of its points.
    pub fn along(&self, line: &[[f32; 2]]) -> Vec<[f32; 2]> {
        (0..line.len())
            .map(|k| {
                let [nx, nz] = across(line, k);
                let at = |s: f32| [line[k][0] + nx * s, line[k][1] + nz * s];
                let s = (-25..=25).map(|i| i as f32 * 0.1).max_by(|a, b| {
                    let h = |s: f32| self.height(at(s)[0], at(s)[1]);
                    h(*a).total_cmp(&h(*b))
                });
                at(s.unwrap_or(0.0))
            })
            .collect()
    }
}

/// Across the line at one of its points, length 1.
fn across(line: &[[f32; 2]], k: usize) -> [f32; 2] {
    let (a, b) = (line[k.saturating_sub(2)], line[(k + 2).min(line.len() - 1)]);
    let (x, z) = (b[0] - a[0], b[1] - a[1]);
    let l = (x * x + z * z).sqrt().max(1e-6);
    [-z / l, x / l]
}

/// Where the flanks on both sides, carried on as they come, meet.
fn sharp(land: &Dunes, line: &[[f32; 2]], p: [f32; 2], here: f32) -> f32 {
    let far = |q: &[f32; 2]| (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2);
    let Some(k) = (0..line.len()).min_by(|&a, &b| far(&line[a]).total_cmp(&far(&line[b]))) else { return here };
    if far(&line[k]) > ROUND * ROUND * 1.5 {
        return here;
    }
    let [nx, nz] = across(line, k);
    let s = (p[0] - line[k][0]) * nx + (p[1] - line[k][1]) * nz;
    if s.abs() >= ROUND {
        return here;
    }
    let flank = |side: f32| {
        let d = side * ROUND - s;
        let h = |d: f32| land.smooth_height(p[0] + nx * d, p[1] + nz * d);
        let rise = ((h(d) - h(d + side * 0.8)) / 0.8).clamp(-REPOSE, REPOSE);
        h(d) + rise * d.abs()
    };
    let top = flank(-1.0).min(flank(1.0));
    // never lower than the rounded ground
    let w = ((ROUND - s.abs()) / 0.6).min(1.0);
    here + (top - here).max(0.0) * w * w * (3.0 - 2.0 * w)
}
