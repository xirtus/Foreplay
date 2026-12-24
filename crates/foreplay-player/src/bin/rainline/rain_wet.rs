// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rainline's wetness: the shared `foreplay-wetness` model over the level. Rain falls through
//! the canopy (shelter from the leaf area above each spot), soaks the forest soil, runs down
//! into hollows, darkens rock and bark, beads on leaves, and dries again when it stops.

use super::{World, ground::terrain_height};
use foreplay_raindrops::{physics::RainSpectrum, world::RainWorldSettings};
use foreplay_wetness::beads::{BeadSheet, Grip};
use foreplay_wetness::{Canopy, Material, Wet, WetMap, rain_m_per_s};
use bevy_math::Vec3;

/// Surfaces of the level's meshes (see environment.wgsl).
fn rock(surface: u32) -> bool {
    matches!(surface, 1 | 19 | 27 | 63 | 76)
}
fn foliage(surface: u32) -> bool {
    matches!(surface, 4 | 29 | 38 | 39 | 13 | 16 | 17 | 18 | 20 | 22 | 24 | 26)
}

/// A leaf tip that lets go of a drop now and then, always over the same spot.
pub struct LeafTip {
    /// Where its drops land: a point over the rock (they fall straight down from it).
    pub over: Vec3,
    pub every_s: f32,
    /// Drop diameter (m).
    pub size: f32,
    due_s: f32,
}

impl LeafTip {
    pub fn new(over: Vec3, every_s: f32, size: f32) -> LeafTip {
        LeafTip { over, every_s: every_s.max(0.02), size, due_s: 0.0 }
    }
}

pub struct LevelWetness {
    pub map: WetMap,
    /// The leaves overhead; they fill, drip, and drip on after the rain.
    pub canopy: Canopy,
    /// Water falling from them now (m/s over the ground below).
    pub drip: f32,
    /// One state for all bark and one for all standing rock (they see the same rain).
    pub bark: Wet,
    pub rock: Wet,
    /// Single beads on the rocks near the camera.
    pub beads: BeadSheet,
    /// Leaf tips that drip on the rocks, besides the spread-out drip of the canopy.
    pub tips: Vec<LeafTip>,
    /// Rock triangles of the level, and where the followed patch was last cut from them.
    rocks: Vec<([[f32; 3]; 3], [[f32; 3]; 3])>,
    patch: Option<Vec3>,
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
        let mut rocks = Vec::new();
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
                    rocks.push(([pa, pb, pd], [a.normal, b.normal, d.normal]));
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
        LevelWetness {
            map,
            canopy: Canopy::default(),
            drip: 0.0,
            bark: Wet::default(),
            rock: Wet::default(),
            beads: BeadSheet::new(Grip::ROCK),
            tips: Vec::new(),
            rocks,
            patch: None,
            covered,
            clock_s: 0.0,
        }
    }

    /// Run the level's wetness forward `dt` seconds of rain at `rain_mm_h` (0 = dry weather).
    pub fn step(&mut self, dt: f32, rain_mm_h: f32) {
        let mut left = dt;
        while left > 1e-4 {
            let h = left.min(2.0);
            left -= h;
            let rain = rain_m_per_s(rain_mm_h);
            self.drip = self.canopy.step(rain, Material::LEAF.evaporate, h);
            self.map.deposit_rain(rain, self.drip, h);
            let (nx, covered) = (self.map.nx, &self.covered);
            let origin = self.map.origin;
            let cell = self.map.cell;
            self.map.step(h, |x, z| {
                let i = ((x - origin[0]) / cell) as usize;
                let j = ((z - origin[1]) / cell) as usize;
                covered.get(j * nx + i).copied().unwrap_or(false)
            });
            // Trunks and boulders see part of the open rain and part of the drips.
            let r = (0.4 * rain + 0.4 * self.drip) * h;
            self.bark.step(&Material::BARK, r, false, h);
            self.bark.film = self.bark.film.min(Material::BARK.film_hold);
            self.rock.step(&Material::STONE, r, false, h);
            self.rock.film = self.rock.film.min(Material::STONE.film_hold);
            self.clock_s += h;
        }
    }

    /// Film on the leaves (m): their share of what the canopy holds, spread over about four
    /// layers of leaves.
    pub fn leaf_film(&self) -> f32 { (0.25 * self.canopy.store).min(Material::LEAF.film_hold) }

    pub fn into_settings(&self, s: &mut RainWorldSettings) {
        s.leaf_film_m = self.leaf_film();
        s.bark_sat = self.bark.sat;
        s.rock_sat = self.rock.sat;
        s.drip_mm_h = self.drip * 3.6e6;
    }

    /// How far from the camera single beads are followed (m), and how much rock at most (m^2
    /// as the rain sees it). Further off a bead is smaller than a pixel.
    pub const BEAD_REACH: f32 = 2.6;
    const BEAD_AREA: f32 = 3.0;

    /// Follow the beads on the rocks around `eye` for `dt` seconds of `rain_mm_h`. Rock that
    /// comes into reach is given its recent weather first.
    pub fn step_beads(&mut self, eye: Vec3, look: Vec3, dt: f32, rain_mm_h: f32) {
        let centre = eye + look.normalize_or_zero() * 0.8;
        let moved = self.patch.is_none_or(|p| p.distance(centre) > 0.6);
        let spectrum = RainSpectrum::new(rain_mm_h);
        // Under the trees most of the water comes as fewer, bigger drips.
        let open = self.map.index_of(centre.x, centre.z).map_or(1.0, |k| self.map.open[k]);
        let mut sizes: Vec<f32> = spectrum.ground.to_vec();
        let mut rate = spectrum.per_m2_s * open;
        let drip_volume = std::f32::consts::PI / 6.0 * 0.0045f32.powi(3);
        let drips = self.drip * (1.0 - open) / drip_volume;
        if drips > 0.0 {
            let share = drips / (rate + drips).max(1e-6);
            let n = ((share * 64.0).round() as usize).clamp(1, 64);
            sizes = (0..64).map(|i| if i < n { 0.0045 } else { spectrum.ground[i % 32] }).collect();
            rate += drips;
        }
        if moved {
            let near: Vec<_> = {
                let mut near: Vec<(f32, usize)> = self
                    .rocks
                    .iter()
                    .enumerate()
                    .filter_map(|(k, (p, _))| {
                        let c = (Vec3::from(p[0]) + Vec3::from(p[1]) + Vec3::from(p[2])) / 3.0;
                        let size = c.distance(p[0].into()).max(c.distance(p[1].into())).max(c.distance(p[2].into()));
                        let d = c.distance(centre) - size;
                        (d < Self::BEAD_REACH).then_some((d, k))
                    })
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut area = 0.0;
                near.into_iter()
                    .take_while(|&(_, k)| {
                        let (p, n) = &self.rocks[k];
                        let (u, v) = (Vec3::from(p[1]) - Vec3::from(p[0]), Vec3::from(p[2]) - Vec3::from(p[0]));
                        let up = if n[0][1] + n[1][1] + n[2][1] > 0.0 { 0.5 * u.cross(v).y.abs() } else { 0.0 };
                        area += up;
                        area - up < Self::BEAD_AREA
                    })
                    .map(|(_, k)| self.rocks[k])
                    .collect()
            };
            self.beads.set_surface(&near);
            self.patch = Some(centre);
            // Catch up with the weather this rock has had.
            if self.rock.film > 0.0 || rain_mm_h > 0.0 {
                self.beads.settle(rate, &sizes, 40.0, 0.0004);
            }
        }
        let mut left = dt.min(2.0);
        while left > 1e-6 {
            let h = left.min(1.0 / 60.0);
            left -= h;
            self.beads.rain(rate, &sizes, h);
            for tip in &mut self.tips {
                tip.due_s -= h;
                if tip.due_s <= 0.0 {
                    tip.due_s += tip.every_s;
                    if let Some((p, n)) = below(&self.rocks, tip.over) {
                        self.beads.place(p, n, std::f32::consts::PI / 6.0 * tip.size.powi(3));
                    }
                }
            }
            self.beads.step(h, if rain_mm_h > 0.0 { 0.0 } else { Material::STONE.evaporate });
        }
    }
}

/// The first rock straight below `from`: the point and its normal.
fn below(rocks: &[([[f32; 3]; 3], [[f32; 3]; 3])], from: Vec3) -> Option<([f32; 3], [f32; 3])> {
    let mut best: Option<(Vec3, Vec3)> = None;
    for (p, n) in rocks {
        let [a, b, c] = p.map(Vec3::from);
        let (u, v, w) = (b - a, c - a, from - a);
        let det = u.x * v.z - u.z * v.x;
        if det.abs() < 1e-12 {
            continue;
        }
        let s = (w.x * v.z - w.z * v.x) / det;
        let t = (u.x * w.z - u.z * w.x) / det;
        if s < 0.0 || t < 0.0 || s + t > 1.0 {
            continue;
        }
        let hit = a + u * s + v * t;
        if hit.y <= from.y && best.is_none_or(|(q, _)| hit.y > q.y) {
            let [na, nb, nc] = n.map(Vec3::from);
            best = Some((hit, (na * (1.0 - s - t) + nb * s + nc * t).normalize_or(Vec3::Y)));
        }
    }
    best.map(|(p, n)| (p.into(), n.into()))
}
