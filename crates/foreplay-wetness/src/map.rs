// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A top-down wetness grid over a level: ground height, material and [`Wet`] per cell, rain
//! in, film running downhill into hollows, drying out.

use crate::{Material, Wet, clamp, sheet_speed};

#[derive(Clone, Debug)]
pub struct WetMap {
    /// World x, z of cell (0, 0)'s corner.
    pub origin: [f32; 2],
    pub cell: f32,
    pub nx: usize,
    pub nz: usize,
    /// Ground height per cell (m).
    pub ground: Vec<f32>,
    /// Index into `materials` per cell.
    pub material: Vec<u8>,
    pub materials: Vec<Material>,
    pub wet: Vec<Wet>,
    /// Fraction of rain each cell receives (1 = open sky, 0 = under a roof). Canopy shelter.
    pub open: Vec<f32>,
    /// Water (m) waiting to arrive on each cell this step (drips, splashes, deposits).
    pending: Vec<f32>,
    /// Cells with free water: index, free depth, and speed (then depth moved) to each side.
    moving: Vec<(u32, f32, [f32; 4])>,
    /// Reusable per-step cache of `covered(x, z)` so each cell is queried at most once.
    covered_mask: Vec<bool>,
    /// Total water that arrived on the map (m^3).
    pub booked_in: f64,
    /// Total water that left it over the edges or into covered cells (creeks, pools) (m^3).
    pub booked_out: f64,
}

impl WetMap {
    /// A grid of `nx` x `nz` cells of `cell` metres from `origin`, all of `material`, ground
    /// height from `height(x, z)` at cell centres.
    pub fn new(
        origin: [f32; 2],
        cell: f32,
        nx: usize,
        nz: usize,
        material: Material,
        height: impl Fn(f32, f32) -> f32,
    ) -> WetMap {
        let n = nx * nz;
        let mut ground = Vec::with_capacity(n);
        for j in 0..nz {
            for i in 0..nx {
                let (x, z) = (origin[0] + (i as f32 + 0.5) * cell, origin[1] + (j as f32 + 0.5) * cell);
                ground.push(height(x, z));
            }
        }
        WetMap {
            origin,
            cell,
            nx,
            nz,
            ground,
            material: vec![0; n],
            materials: vec![material],
            wet: vec![Wet::default(); n],
            open: vec![1.0; n],
            pending: vec![0.0; n],
            moving: Vec::new(),
            covered_mask: vec![false; n],
            booked_in: 0.0,
            booked_out: 0.0,
        }
    }

    /// Add a material; returns its index for [`WetMap::paint`].
    pub fn add_material(&mut self, m: Material) -> u8 {
        self.materials.push(m);
        (self.materials.len() - 1) as u8
    }

    /// Set each cell's material from `pick(x, z, ground_y)`.
    pub fn paint(&mut self, pick: impl Fn(f32, f32, f32) -> u8) {
        for j in 0..self.nz {
            for i in 0..self.nx {
                let k = j * self.nx + i;
                let (x, z) = self.centre(i, j);
                self.material[k] = pick(x, z, self.ground[k]);
            }
        }
    }

    #[inline(always)]
    pub fn centre(&self, i: usize, j: usize) -> (f32, f32) {
        (self.origin[0] + (i as f32 + 0.5) * self.cell, self.origin[1] + (j as f32 + 0.5) * self.cell)
    }

    #[inline(always)]
    /// The cell at (x, z), as an index into the per-cell arrays. `None` off the map.
    pub fn index_of(&self, x: f32, z: f32) -> Option<usize> {
        let fi = (x - self.origin[0]) / self.cell;
        let fj = (z - self.origin[1]) / self.cell;
        if !(fi >= 0.0 && fj >= 0.0 && fi < self.nx as f32 && fj < self.nz as f32) {
            return None;
        }
        Some(fj as usize * self.nx + fi as usize)
    }

    /// `kg` of water lands at (x, z): a drop, a drip, a splash.
    pub fn deposit(&mut self, x: f32, z: f32, kg: f32) {
        if let Some(k) = self.index_of(x, z) {
            let m = kg * 1.0e-3 / (self.cell * self.cell);
            self.pending[k] += m;
            self.booked_in += (kg * 1.0e-3) as f64;
        }
    }

    /// Rain of `kg_m2_s` everywhere for `dt` seconds, cut by each cell's `open` fraction.
    pub fn deposit_flux(&mut self, kg_m2_s: f32, dt: f32) {
        let m = kg_m2_s * 1.0e-3 * dt;
        let area = (self.cell * self.cell) as f64;
        for (p, o) in self.pending.iter_mut().zip(&self.open) {
            *p += m * o;
            self.booked_in += (m * o) as f64 * area;
        }
    }

    /// Rain through a canopy for `dt` seconds: `rain` (m/s) reaches each cell's open part
    /// directly, `drip` (m/s, from [`crate::Canopy::step`]) falls off the leaves on the rest.
    pub fn deposit_rain(&mut self, rain: f32, drip: f32, dt: f32) {
        let area = (self.cell * self.cell) as f64;
        for (p, &o) in self.pending.iter_mut().zip(&self.open) {
            let m = (rain * o + drip * (1.0 - o)) * dt;
            *p += m;
            self.booked_in += m as f64 * area;
        }
    }

    /// Advance the whole map by `dt` seconds: water arrives, soaks, runs off downhill, dries.
    /// `covered(x, z)` marks cells under standing or flowing water (creeks, waves).
    pub fn step(&mut self, dt: f32, covered: impl Fn(f32, f32) -> bool) {
        let (nx, nz) = (self.nx, self.nz);
        let total = nx * nz;
        if self.covered_mask.len() != total {
            self.covered_mask.resize(total, false);
        }
        for j in 0..nz {
            for i in 0..nx {
                let k = j * nx + i;
                let (x, z) = self.centre(i, j);
                let is_covered = covered(x, z);
                self.covered_mask[k] = is_covered;
                let m = self.materials[self.material[k] as usize];
                let water = std::mem::take(&mut self.pending[k]);
                self.wet[k].step(&m, water, is_covered, dt);
            }
        }
        self.run_off(dt);
        // Streams take what falls on them and what runs into them: it must not pile up there
        // and flood the banks.
        for k in 0..total {
            if self.wet[k].film > 0.0 && self.covered_mask[k] {
                self.booked_out += (self.wet[k].film * self.cell * self.cell) as f64;
                self.wet[k].film = 0.0;
            }
        }
    }

    /// Film above what each surface holds runs to its lower neighbours at the speed a sheet of
    /// that depth has on that slope ([`sheet_speed`]), in as many sub-steps as the fastest
    /// cell needs, and never past level. Hollows fill into puddles; at the map's edges water
    /// leaves where the ground falls outward.
    fn run_off(&mut self, dt: f32) {
        let mut left = dt;
        while left > 1e-5 {
            let h = self.run_off_part(left, dt / 4.0);
            if h <= 0.0 {
                break;
            }
            left -= h;
        }
    }

    /// One sub-step of at most `dt` and, for the Courant limit, at least `least`. Returns how
    /// long it was; 0 when no water is free to move. Only cells with free water are visited.
    fn run_off_part(&mut self, dt: f32, least: f32) -> f32 {
        let (nx, nz, cell) = (self.nx, self.nz, self.cell);
        self.moving.clear();
        for (k, w) in self.wet.iter().enumerate() {
            let free = w.runoff(&self.materials[self.material[k] as usize]);
            if free > 1.0e-6 {
                self.moving.push((k as u32, free, [0.0; 4]));
            }
        }
        let around = |k: usize| {
            let (i, j) = (k % nx, k / nx);
            let w = (i > 0).then(|| k - 1);
            let e = (i + 1 < nx).then(|| k + 1);
            let n = (j > 0).then(|| k - nx);
            let s = (j + 1 < nz).then(|| k + nx);
            [(w, e), (e, w), (n, s), (s, n)]
        };
        let level = |k: usize| self.ground[k] + self.wet[k].film;
        let slope = |k: usize, n: Option<usize>, opposite: Option<usize>| -> f32 {
            match (n, opposite) {
                (Some(n), _) => (level(k) - level(n)) / cell,
                // Over the edge: the ground goes on as it came.
                (None, Some(o)) => (self.ground[o] - self.ground[k]) / cell,
                _ => 0.0,
            }
        };
        let mut moving = std::mem::take(&mut self.moving);
        let mut fastest = 0.0f32;
        for (k, free, speed) in &mut moving {
            let k = *k as usize;
            let n = self.materials[self.material[k] as usize].roughness();
            for (v, (a, o)) in speed.iter_mut().zip(around(k)) {
                *v = sheet_speed(*free, slope(k, a, o), n);
                fastest = fastest.max(*v);
            }
        }
        if fastest <= 0.0 {
            self.moving = moving;
            return 0.0;
        }
        // Courant: water crosses at most a quarter of a cell per sub-step. The floor `least`
        // bounds the cost of a torrent; the limits below keep that stable.
        let h = dt.min((0.25 * cell / fastest).max(least));
        for (k, free, speed) in &mut moving {
            let k = *k as usize;
            for (q, (a, o)) in speed.iter_mut().zip(around(k)) {
                // Depth moved across this side, at most an eighth of the way to level.
                *q = (*free * *q * h / cell).min(0.125 * slope(k, a, o).max(0.0) * cell);
            }
            let sum: f32 = speed.iter().sum();
            if sum > *free {
                speed.iter_mut().for_each(|q| *q *= *free / sum);
            }
        }
        for (k, _, out) in &moving {
            let k = *k as usize;
            for (&q, (a, _)) in out.iter().zip(around(k)) {
                self.wet[k].film -= q;
                match a {
                    Some(a) => self.wet[a].film += q,
                    None => self.booked_out += (q * cell * cell) as f64,
                }
            }
            self.wet[k].film = self.wet[k].film.max(0.0);
        }
        self.moving = moving;
        h
    }

    /// Wetness at (x, z), nearest cell. `None` off the map.
    pub fn sample(&self, x: f32, z: f32) -> Option<Wet> {
        self.index_of(x, z).map(|k| self.wet[k])
    }

    /// Water on the surface plus in the pores, in m^3, for mass books.
    pub fn water_m3(&self) -> f64 {
        let a = (self.cell * self.cell) as f64;
        self.wet
            .iter()
            .zip(&self.material)
            .map(|(w, &m)| (w.film + w.sat * self.materials[m as usize].pore_m) as f64 * a)
            .sum()
    }

    /// Four floats per cell for a GPU texture (Rgba32Float), row by row in z:
    /// saturation, film (m), ground height (m), material index + 0.99 x open-sky fraction.
    pub fn texels(&self) -> Vec<[f32; 4]> {
        (0..self.wet.len())
            .map(|k| {
                let w = self.wet[k];
                // Material index with the cell's open-sky fraction as its fraction part.
                [
                    clamp(w.sat + w.local, 0.0, 1.0),
                    w.film,
                    self.ground[k],
                    self.material[k] as f32 + 0.99 * clamp(self.open[k], 0.0, 1.0),
                ]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn step_calls_covered_once_per_cell_even_when_wet() {
        let mut map = WetMap::new([0.0, 0.0], 1.0, 4, 4, Material::SAND, |x, _z| -0.1 * x);
        for w in &mut map.wet {
            w.film = 0.02;
        }
        let calls = Cell::new(0usize);
        map.step(0.5, |x, _z| {
            calls.set(calls.get() + 1);
            x > 2.0
        });
        assert_eq!(calls.get(), map.nx * map.nz);
        assert!(map.booked_out > 0.0);
        for j in 0..map.nz {
            for i in 0..map.nx {
                let (x, _z) = map.centre(i, j);
                if x > 2.0 {
                    assert_eq!(map.wet[j * map.nx + i].film, 0.0);
                }
            }
        }
    }

    #[test]
    fn index_of_and_deposit_reject_nan_and_out_of_bounds() {
        let mut map = WetMap::new([0.0, 0.0], 1.0, 4, 4, Material::SAND, |_, _| 0.0);
        assert_eq!(map.index_of(0.5, 0.5), Some(0));

        for (x, z) in [
            (f32::NAN, f32::NAN),
            (f32::NAN, 0.5),
            (0.5, f32::NAN),
            (f32::INFINITY, 0.5),
            (0.5, f32::NEG_INFINITY),
            (f32::MAX, f32::MAX),
            (-1.0, 0.0),
            (4.0, 0.0),
            (0.0, 4.0),
        ] {
            assert_eq!(map.index_of(x, z), None, "index_of({x}, {z})");
            map.deposit(x, z, 5.0);
        }
        assert_eq!(map.pending[0], 0.0, "cell 0 must remain unchanged");
        assert_eq!(map.booked_in, 0.0, "rejected deposits must not book water");
    }
}
