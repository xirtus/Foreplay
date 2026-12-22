// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A top-down wetness grid over a level: ground height, material and [`Wet`] per cell, rain
//! in, film running downhill into hollows, drying out.

use crate::{Material, Wet, clamp};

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
    flow: Vec<f32>,
    /// Total water booked in, soaked, evaporated or still on the surface (m^3), for tests.
    pub booked_in: f64,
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
            flow: vec![0.0; n],
            booked_in: 0.0,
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
    fn index(&self, x: f32, z: f32) -> Option<usize> {
        let fi = (x - self.origin[0]) / self.cell;
        let fj = (z - self.origin[1]) / self.cell;
        if fi < 0.0 || fj < 0.0 || fi >= self.nx as f32 || fj >= self.nz as f32 {
            return None;
        }
        Some(fj as usize * self.nx + fi as usize)
    }

    /// `kg` of water lands at (x, z): a drop, a drip, a splash.
    pub fn deposit(&mut self, x: f32, z: f32, kg: f32) {
        if let Some(k) = self.index(x, z) {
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

    /// Advance the whole map by `dt` seconds: water arrives, soaks, runs off downhill, dries.
    /// `covered(x, z)` marks cells under standing or flowing water (creeks, waves).
    pub fn step(&mut self, dt: f32, covered: impl Fn(f32, f32) -> bool) {
        let (nx, nz) = (self.nx, self.nz);
        for j in 0..nz {
            for i in 0..nx {
                let k = j * nx + i;
                let (x, z) = self.centre(i, j);
                let m = self.materials[self.material[k] as usize];
                let water = std::mem::take(&mut self.pending[k]);
                self.wet[k].step(&m, water, covered(x, z), dt);
            }
        }
        self.run_off(dt);
    }

    /// Film above what each surface holds moves to its lower neighbours, shared by drop in
    /// water level, limited so a step never overshoots a level. Hollows fill into puddles;
    /// on materials that don't pool, the excess keeps moving and leaves the map at its edges.
    fn run_off(&mut self, dt: f32) {
        let (nx, nz) = (self.nx, self.nz);
        self.flow.iter_mut().for_each(|f| *f = 0.0);
        // Sheet flow speed ~0.2 m/s on a 10 % slope: a cell's excess moves within a few steps.
        let rate = clamp(dt * 0.2 / self.cell, 0.0, 0.5);
        for j in 0..nz {
            for i in 0..nx {
                let k = j * nx + i;
                let m = &self.materials[self.material[k] as usize];
                let free = self.wet[k].runoff(m);
                if free <= 0.0 {
                    continue;
                }
                let level = self.ground[k] + self.wet[k].film;
                let mut drops = [0.0f32; 4];
                let mut sum = 0.0;
                let nb = [
                    (i > 0).then(|| k - 1),
                    (i + 1 < nx).then(|| k + 1),
                    (j > 0).then(|| k - nx),
                    (j + 1 < nz).then(|| k + nx),
                ];
                for (d, n) in drops.iter_mut().zip(nb) {
                    if let Some(n) = n {
                        let dl = level - (self.ground[n] + self.wet[n].film);
                        if dl > 0.0 {
                            *d = dl;
                            sum += dl;
                        }
                    }
                }
                if sum <= 0.0 {
                    continue;
                }
                // Never move more than levels the cell with its lowest neighbour.
                let max_d = drops.iter().cloned().fold(0.0, f32::max);
                let out = (free * rate).min(free).min(0.5 * max_d);
                self.flow[k] -= out;
                for (d, n) in drops.iter().zip(nb) {
                    if let (Some(n), true) = (n, *d > 0.0) {
                        self.flow[n] += out * d / sum;
                    }
                }
            }
        }
        for (w, f) in self.wet.iter_mut().zip(&self.flow) {
            w.film = (w.film + f).max(0.0);
        }
    }

    /// Wetness at (x, z), nearest cell. `None` off the map.
    pub fn sample(&self, x: f32, z: f32) -> Option<Wet> {
        self.index(x, z).map(|k| self.wet[k])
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
