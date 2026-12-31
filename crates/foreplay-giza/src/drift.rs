// SPDX-License-Identifier: MPL-2.0
//! The sand of the valley: how it lay in every age, and how a storm moves it on from there.

use crate::history;
use crate::pack::Ages;
use crate::valley::{TOMBS, ease, stands};
use crate::{CORNER, FIELD};
use foreplay_sand::dunes::render::Looks;
use foreplay_sand::dunes::{Blow, Dunes};
use std::sync::Mutex;

/// The solver counts bare rock from here, so that all of it lies above 0.
const DOWN: f32 = 100.0;
/// The wind of most days, from the north-north-west.
pub const WIND: Blow = Blow { toward: 1.05, speed: 0.4 };

/// Ground without sand, with whatever stands on it in a year, as the solver of the dunes takes it:
/// 100 m higher than it is. `tops` are the heights of what is built over `land`.
pub fn rock(land: &[f32], tops: &[f32], year: f32) -> Vec<f32> {
    let mut out = vec![0.0; land.len().min(tops.len())];
    rock_into(land, tops, year, &mut out);
    out
}

fn rock_into(land: &[f32], tops: &[f32], year: f32, out: &mut Vec<f32>) {
    let small = ease(-2575.0, -2520.0, year);
    let high = [0, 1, 2].map(|k| stands(k, year));
    out.resize(land.len().min(tops.len()), 0.0);
    for (i, ((dst, &h), &top)) in out.iter_mut().zip(land).zip(tops).enumerate() {
        if top <= 0.0 {
            *dst = h + DOWN;
            continue;
        }
        let (x, z) = (CORNER[0] + ((i % FIELD.0) as f32 + 0.5) * FIELD.1, CORNER[1] + ((i / FIELD.0) as f32 + 0.5) * FIELD.1);
        let big = (0..3).find(|&k| (x - TOMBS[k].0[0]).abs().max((z - TOMBS[k].0[2]).abs()) < TOMBS[k].1 + 1.0);
        *dst = h + DOWN + big.map_or(top * small, |k| top.min(high[k]));
    }
}

#[derive(Debug)]
struct ShowScratch {
    thin: Dunes,
    bare: Dunes,
    open: Vec<bool>,
    left: Vec<u32>,
    done: Vec<(u32, f32)>,
}

impl ShowScratch {
    fn new(side: usize, cell: f32) -> Self {
        Self { thin: Dunes::new(side, cell), bare: Dunes::new(side, cell), open: Vec::new(), left: Vec::new(), done: Vec::new() }
    }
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
    scratch: Mutex<Option<ShowScratch>>,
}

impl Drift {
    pub fn new(ages: Ages) -> Self {
        let built = (0..ages.tops.len() as u32).filter(|&i| ages.tops[i as usize] > 0.05).collect();
        let mut d = Self { ages, built, dunes: Dunes::new(FIELD.0, FIELD.1), year: f32::NAN, steps: 0, scratch: Mutex::new(None) };
        d.go(history::LAST);
        d
    }

    /// Lays the sand as it lay in a year, between the two ages next to it.
    pub fn go(&mut self, year: f32) {
        self.year = year;
        self.steps = 0;
        rock_into(&self.ages.land, &self.ages.tops, year, &mut self.dunes.rock);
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
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = guard.get_or_insert_with(|| ShowScratch::new(FIELD.0, FIELD.1));
        let mut surface: Vec<f32> = self.ages.land.iter().zip(&self.dunes.sand).map(|(l, s)| l + s).collect();
        ground_under_with(&self.dunes, &self.ages.land, &self.built, &mut surface, &mut scratch.open, &mut scratch.left, &mut scratch.done);
        // bare rock counts as thinly covered: it is the shelf of the plateau, no crag
        let thin = &mut scratch.thin;
        thin.rock.copy_from_slice(&self.dunes.rock);
        for (dst, &src) in thin.sand.iter_mut().zip(&self.dunes.sand) {
            *dst = src.max(0.0505);
        }
        thin.air.copy_from_slice(&self.dunes.air);
        thin.pocket.copy_from_slice(&self.dunes.pocket);
        thin.push.copy_from_slice(&self.dunes.push);
        thin.slid.copy_from_slice(&self.dunes.slid);
        // what is built throws a shadow of its own
        let silt = history::river(self.year).plain;
        for (dst, &h) in scratch.bare.rock.iter_mut().zip(&surface) {
            *dst = h.max(silt);
        }
        let looks = Looks::shaded(&scratch.thin, &scratch.bare, light, WIND);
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
#[cfg(test)]
fn ground_under(d: &Dunes, land: &[f32], built: &[u32], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = land[i] + d.sand[i];
    }
    let (mut open, mut left, mut done) = (Vec::new(), Vec::new(), Vec::new());
    ground_under_with(d, land, built, out, &mut open, &mut left, &mut done);
}

fn ground_under_with(d: &Dunes, land: &[f32], built: &[u32], out: &mut [f32], open: &mut Vec<bool>, left: &mut Vec<u32>, done: &mut Vec<(u32, f32)>) {
    let n = d.side();
    // from the edges inwards; what lies deeper than a few cells is never seen
    left.clear();
    left.extend_from_slice(built);
    open.resize(n * n, true);
    open.fill(true);
    for &i in built {
        open[i as usize] = false;
    }
    for _ in 0..8 {
        done.clear();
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
        for &(i, h) in done.as_slice() {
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

    #[test]
    fn drift_show_reuses_scratch_with_identical_output() {
        let cells = FIELD.0 * FIELD.0;
        let ages = Ages {
            land: vec![12.0; cells],
            tops: vec![0.0; cells],
            sands: vec![crate::pack::Age { year: history::LAST, sand: vec![0.4; cells] }],
        };
        let drift = Drift::new(ages);
        let light = [0.5, 0.7, 0.5];
        let t0 = std::time::Instant::now();
        let (s1, l1) = drift.show(light);
        let d1 = t0.elapsed();
        let t1 = std::time::Instant::now();
        let (s2, l2) = drift.show(light);
        let d2 = t1.elapsed();
        println!("Drift::show: first {:.2} ms, reused {:.2} ms", d1.as_secs_f64() * 1e3, d2.as_secs_f64() * 1e3);
        assert_eq!(s1, s2);
        assert_eq!(l1.state, l2.state);
        assert_eq!(l1.flow, l2.flow);
    }
}
