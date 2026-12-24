// SPDX-License-Identifier: MPL-2.0
//! The sand of the valley: how it lay in every age, and how a storm moves it on from there.

use crate::history;
use crate::pack::Ages;
use crate::valley::{TOMBS, ease, stands};
use crate::{CORNER, FIELD};
use foreplay_sand::dunes::render::Looks;
use foreplay_sand::dunes::{Blow, Dunes};

/// The solver counts bare rock from here, so that all of it lies above 0.
const DOWN: f32 = 100.0;
/// The wind of most days, from the north-north-west.
pub const WIND: Blow = Blow { toward: 1.05, speed: 0.4 };

/// Ground without sand, with whatever stands on it in a year, as the solver of the dunes takes it:
/// 100 m higher than it is. `tops` are the heights of what is built over `land`.
pub fn rock(land: &[f32], tops: &[f32], year: f32) -> Vec<f32> {
    let small = ease(-2575.0, -2520.0, year);
    let high = [0, 1, 2].map(|k| stands(k, year));
    land.iter()
        .zip(tops)
        .enumerate()
        .map(|(i, (h, &top))| {
            if top <= 0.0 {
                return h + DOWN;
            }
            let (x, z) = (CORNER[0] + ((i % FIELD.0) as f32 + 0.5) * FIELD.1, CORNER[1] + ((i / FIELD.0) as f32 + 0.5) * FIELD.1);
            let big = (0..3).find(|&k| (x - TOMBS[k].0[0]).abs().max((z - TOMBS[k].0[2]).abs()) < TOMBS[k].1 + 1.0);
            h + DOWN + big.map_or(top * small, |k| top.min(high[k]))
        })
        .collect()
}

/// The sand now.
#[derive(Debug)]
pub struct Drift {
    ages: Ages,
    /// Cells on which something stands, for the ground under it.
    built: Vec<u32>,
    pub dunes: Dunes,
    year: f32,
    /// Steps of the storm so far.
    steps: u32,
}

impl Drift {
    pub fn new(ages: Ages) -> Self {
        let built = (0..ages.tops.len() as u32).filter(|&i| ages.tops[i as usize] > 0.05).collect();
        let mut d = Self { ages, built, dunes: Dunes::new(FIELD.0, FIELD.1), year: f32::NAN, steps: 0 };
        d.go(history::LAST);
        d
    }

    /// Lays the sand as it lay in a year, between the two ages next to it.
    pub fn go(&mut self, year: f32) {
        self.year = year;
        self.steps = 0;
        self.dunes.rock = rock(&self.ages.land, &self.ages.tops, year);
        let a = &self.ages.sands;
        let k = a.iter().rposition(|a| a.year <= year).unwrap_or(0);
        let b = a.get(k + 1).unwrap_or(&a[k]);
        let t = ((year - a[k].year) / (b.year - a[k].year).max(1e-3)).clamp(0.0, 1.0);
        for ((o, p), q) in self.dunes.sand.iter_mut().zip(&a[k].sand).zip(&b.sand) {
            *o = p + (q - p) * t;
        }
        self.dunes.air.fill(0.0);
        self.dunes.slid.fill(0.0);
    }

    /// Some days of storm in one step. It brings sand from the western desert, `more` metres of it on
    /// every place among the tombs; below 0 it finds none to bring, and carries off what lies there.
    pub fn storm(&mut self, more: f32) {
        self.steps += 1;
        let turn = self.steps as f32 * 2.399;
        let wind = Blow { toward: WIND.toward + 0.35 * turn.sin(), speed: 0.62 };
        let plain = history::river(self.year).plain;
        for (i, s) in self.dunes.sand.iter_mut().enumerate() {
            let above = self.ages.land[i] - plain;
            if above < 1.0 {
                *s *= 0.5;
            } else if more >= 0.0 {
                // it settles most where the last steps found still air
                *s += more * (0.55 + 0.9 * (self.dunes.pocket[i] - self.dunes.rock[i] - *s).clamp(0.0, 1.5));
            } else {
                *s = (*s * (1.0 + more * 0.5) + more * 0.4).max(0.0);
            }
        }
        let dt = self.dunes.longest_step(wind);
        self.dunes.blow(wind, dt * 0.98);
    }

    /// The ground as it is drawn, and how the wind and the light go over it. `light` points to the
    /// sun or the moon.
    pub fn show(&self, light: [f32; 3]) -> (Vec<f32>, Looks) {
        let mut surface = self.ages.land.clone();
        ground_under(&self.dunes, &self.ages.land, &self.built, &mut surface);
        // bare rock counts as thinly covered: it is the shelf of the plateau, no crag
        let mut thin = self.dunes.clone();
        for s in &mut thin.sand {
            *s = s.max(0.0505);
        }
        // what is built throws a shadow of its own
        let mut bare = Dunes::new(FIELD.0, FIELD.1);
        let silt = history::river(self.year).plain;
        bare.rock = surface.iter().map(|h| h.max(silt)).collect();
        let looks = Looks::shaded(&thin, &bare, light, WIND);
        (surface, looks)
    }

    /// Share of the roofs of the tombs that lie under sand, and metres of it round the Sphinx.
    pub fn under(&self) -> [f32; 2] {
        let (mut many, mut deep, mut hollow, mut cells) = (0, 0, 0.0, 0);
        for &i in &self.built {
            let i = i as usize;
            if self.ages.tops[i] < 14.0 && self.ages.land[i] > -20.0 {
                many += 1;
                deep += usize::from(self.dunes.sand[i] > 0.4);
            }
        }
        for j in 0..18 {
            let (x, z) = (((328.0 - 30.0 + j as f32 * 3.4 - CORNER[0]) / FIELD.1) as usize, ((432.0 - 16.0 - CORNER[1]) / FIELD.1) as usize);
            let i = z * FIELD.0 + x;
            hollow += self.ages.land[i] + self.dunes.sand[i] + 39.65;
            cells += 1;
        }
        [deep as f32 / (many as f32).max(1.0), hollow / cells as f32]
    }
}

/// The ground as it is drawn: under buildings the sand from beside them goes on, until it is as high
/// as they are.
fn ground_under(d: &Dunes, land: &[f32], built: &[u32], out: &mut [f32]) {
    let n = d.side();
    for (i, o) in out.iter_mut().enumerate() {
        *o = land[i] + d.sand[i];
    }
    // from the edges inwards; what lies deeper than a few cells is never seen
    let mut left: Vec<u32> = built.to_vec();
    let mut open = vec![true; n * n];
    for &i in built {
        open[i as usize] = false;
    }
    for _ in 0..8 {
        let mut done: Vec<(u32, f32)> = Vec::new();
        left.retain(|&i| {
            let (x, z) = (i as usize % n, i as usize / n);
            let (mut sum, mut many) = (0.0, 0.0);
            for (dx, dz) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (a, b) = (x as i32 + dx, z as i32 + dz);
                if a >= 0 && b >= 0 && a < n as i32 && b < n as i32 {
                    let k = b as usize * n + a as usize;
                    if open[k] {
                        sum += out[k] - land[k];
                        many += 1.0;
                    }
                }
            }
            if many > 0.0 {
                done.push((i, land[i as usize] + sum / many));
            }
            many == 0.0
        });
        for (i, h) in done {
            let i = i as usize;
            let (roof, top) = (d.rock[i] - DOWN, d.rock[i] - DOWN + d.sand[i]);
            open[i] = true;
            out[i] = h + (top - h) * ease(-0.7, 0.3, h - roof);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sand_goes_over_a_roof_only_when_it_is_high_enough() {
        let mut d = Dunes::new(16, 2.5);
        d.rock = vec![DOWN; 256];
        let land = vec![0.0; 256];
        let built: Vec<u32> = (0..256).filter(|i| (5..11).contains(&(i % 16)) && (5..11).contains(&(i / 16))).collect();
        for &i in &built {
            d.rock[i as usize] += 4.0;
        }
        let mut o = vec![0.0; 256];
        d.sand = vec![1.0; 256];
        ground_under(&d, &land, &built, &mut o);
        assert!((o[8 * 16 + 8] - 1.0).abs() < 1e-4, "{}", o[8 * 16 + 8]);
        for (i, s) in d.sand.iter_mut().enumerate() {
            *s = if built.contains(&(i as u32)) { 1.0 } else { 5.0 };
        }
        ground_under(&d, &land, &built, &mut o);
        assert!((o[8 * 16 + 8] - 5.0).abs() < 1e-3);
    }
}
