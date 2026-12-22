// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rainline's wetness: the shared `foreplay-wetness` model over the level. Rain falls through
//! the canopy (shelter from the leaf area above each spot), soaks the forest soil, runs down
//! into hollows, darkens rock and bark, beads on leaves, and dries again when it stops.

use super::{World, ground::terrain_height};
use foreplay_wetness::{Material, Wet, WetMap, rain_kg_m2_s, rain_m_per_s};

/// Surfaces of the level's meshes (see environment.wgsl).
fn rock(surface: u32) -> bool {
    matches!(surface, 1 | 19 | 27 | 63)
}
fn foliage(surface: u32) -> bool {
    matches!(surface, 4 | 29 | 38 | 39 | 13 | 16 | 17 | 18 | 20 | 22 | 24 | 26)
}

pub struct LevelWetness {
    pub map: WetMap,
    /// Canopy, one state for all leaves and one for all bark (they see the same rain).
    pub leaf: Wet,
    pub bark: Wet,
    covered: Vec<bool>,
    /// Simulated seconds so far.
    pub clock_s: f32,
}

impl LevelWetness {
    pub const CELL: f32 = 0.25;
    pub const SIZE: f32 = 128.0;

    pub fn build(world: &World) -> LevelWetness {
        let n = (Self::SIZE / Self::CELL) as usize;
        // Centred on the hornbeam and the creek below it.
        let c = world.hero.root;
        let origin = [c.x - 0.5 * Self::SIZE, c.z - 0.45 * Self::SIZE];
        let mut map = WetMap::new(origin, Self::CELL, n, n, Material::SOIL, terrain_height);
        let stone = map.add_material(Material::STONE);
        let mut leaf_area = vec![0.0f32; n * n];
        let mut rock_top = vec![f32::MIN; n * n];
        let index = |x: f32, z: f32| -> Option<usize> {
            let i = ((x - origin[0]) / Self::CELL).floor();
            let j = ((z - origin[1]) / Self::CELL).floor();
            (i >= 0.0 && j >= 0.0 && (i as usize) < n && (j as usize) < n).then(|| j as usize * n + i as usize)
        };
        for mesh in [&world.solid, &world.hero.flora] {
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, d] = [t[0], t[1], t[2]].map(|k| &mesh.vertices[k as usize]);
                let s = a.surface;
                let (pa, pb, pd) = (a.position, b.position, d.position);
                let cx = (pa[0] + pb[0] + pd[0]) / 3.0;
                let cy = (pa[1] + pb[1] + pd[1]) / 3.0;
                let cz = (pa[2] + pb[2] + pd[2]) / 3.0;
                let Some(k) = index(cx, cz) else { continue };
                // Area projected on the ground.
                let ux = [pb[0] - pa[0], pb[2] - pa[2]];
                let vx = [pd[0] - pa[0], pd[2] - pa[2]];
                let area = 0.5 * (ux[0] * vx[1] - ux[1] * vx[0]).abs();
                if foliage(s) {
                    if cy > terrain_height(cx, cz) + 1.5 {
                        leaf_area[k] += area;
                    }
                } else if rock(s) {
                    let up = a.normal[1] + b.normal[1] + d.normal[1];
                    if up > 1.2 {
                        rock_top[k] = rock_top[k].max(cy);
                    }
                }
            }
        }
        let cell_area = Self::CELL * Self::CELL;
        // Rain through a canopy: Beer-Lambert in leaf area index, with a little blur because
        // drops fall at an angle and drip off leaf tips.
        let mut lai = vec![0.0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                let mut sum = 0.0;
                let mut w = 0.0;
                for dj in -2i32..=2 {
                    for di in -2i32..=2 {
                        let (ii, jj) = (i as i32 + di, j as i32 + dj);
                        if ii < 0 || jj < 0 || ii >= n as i32 || jj >= n as i32 {
                            continue;
                        }
                        sum += leaf_area[jj as usize * n + ii as usize];
                        w += 1.0;
                    }
                }
                lai[j * n + i] = sum / (w * cell_area);
            }
        }
        for k in 0..n * n {
            map.open[k] = 0.15 + 0.85 * (-0.55 * lai[k]).exp();
            if rock_top[k] > map.ground[k] - 0.05 {
                map.ground[k] = map.ground[k].max(rock_top[k]);
                map.material[k] = stone;
            }
        }
        // Cells under the creek and pools are covered by moving water.
        let positions: Vec<[f32; 3]> = world.water.vertices.iter().map(|v| v.position).collect();
        let water = foreplay_raindrops::world::WaterMap::from_triangles(
            &positions,
            &world.water.indices,
            origin,
            Self::SIZE,
            n as u32,
        );
        let mut covered = vec![false; n * n];
        for j in 0..n {
            for i in 0..n {
                let (x, z) = map.centre(i, j);
                covered[j * n + i] = water.height_at(x, z).is_some_and(|h| h > map.ground[j * n + i] - 0.3);
            }
        }
        LevelWetness { map, leaf: Wet::default(), bark: Wet::default(), covered, clock_s: 0.0 }
    }

    /// Run the level's wetness forward `dt` seconds of rain at `rain_mm_h` (0 = dry weather).
    pub fn step(&mut self, dt: f32, rain_mm_h: f32) {
        let mut left = dt;
        while left > 1e-4 {
            let h = left.min(2.0);
            left -= h;
            self.map.deposit_flux(rain_kg_m2_s(rain_mm_h), h);
            let (nx, covered) = (self.map.nx, &self.covered);
            let origin = self.map.origin;
            let cell = self.map.cell;
            self.map.step(h, |x, z| {
                let i = ((x - origin[0]) / cell) as usize;
                let j = ((z - origin[1]) / cell) as usize;
                covered.get(j * nx + i).copied().unwrap_or(false)
            });
            let r = rain_m_per_s(rain_mm_h) * h;
            self.leaf.step(&Material::LEAF, r, false, h);
            self.leaf.film = self.leaf.film.min(Material::LEAF.film_hold);
            self.bark.step(&Material::BARK, r * 0.4, false, h);
            self.bark.film = self.bark.film.min(Material::BARK.film_hold);
            self.clock_s += h;
        }
    }
}
