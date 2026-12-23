// SPDX-License-Identifier: MPL-2.0
//! The outline of the island before the rock is carved, and the soft valley floor under the city.

use bevy_math::Vec2;
use foreplay_terrain::landform::{GameMap, RouteStation};
use foreplay_terrain::noise::fbm_2d;
use foreplay_terrain::{NoiseConfig, NoiseMode};

use crate::plan::{DISTRICTS, Quarter};

/// Zero below `a`, one above `b`, smooth between; `a` may be the larger.
#[must_use]
pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn bump(x: f32, wide: f32) -> f32 {
    (-(x / wide) * (x / wide)).exp()
}

/// The island's own form.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub seed: u64,
}

impl Shape {
    fn noise(&self, p: Vec2, seed: u64, period: f32, octaves: u32, mode: NoiseMode) -> f32 {
        let c = NoiseConfig {
            seed: seed ^ self.seed.wrapping_sub(1).wrapping_mul(0x9E37_79B9),
            mode,
            frequency: 1.0 / period,
            octaves,
            amplitude: 1.0,
            warp_strength: 0.0,
            ..Default::default()
        };
        fbm_2d(p, &c)
    }

    fn fbm(&self, p: Vec2, seed: u64, period: f32, octaves: u32) -> f32 {
        self.noise(p, seed, period, octaves, NoiseMode::Fbm)
    }

    /// Metres inland from the shore; negative at sea.
    #[must_use]
    pub fn inland(&self, p: Vec2) -> f32 {
        let q = p + Vec2::new(self.fbm(p, 5, 2300.0, 4), self.fbm(p, 6, 2300.0, 4)) * 620.0;
        // headlands and bights: no island is round
        let a = q.y.atan2(q.x);
        let lobes = 1.0 + 0.085 * (2.0 * a + 0.9).sin() + 0.075 * (3.0 * a - 0.7).sin() + 0.045 * (5.0 * a + 2.1).sin();
        let e = Vec2::new(q.x / 3350.0, q.y / 3150.0).length() / lobes;
        // a wide bay with the beach town on the west side
        let bay = 300.0 * bump(q.y - 300.0, 560.0) * smooth(-1900.0, -3300.0, q.x);
        (1.0 - e) * 3300.0 - bay
    }

    /// Floor of the valley: it falls gently from the mountains to the sea, and rolls.
    #[must_use]
    pub fn floor(&self, p: Vec2) -> f32 {
        let fall = 34.0 + 0.020 * (p.x + 1600.0).max(-900.0) + 0.004 * p.y.abs();
        fall + 9.0 * self.fbm(p, 21, 900.0, 3) + 2.2 * self.fbm(p, 22, 210.0, 3)
    }

    /// The land before TerrainForge carves it.
    #[must_use]
    pub fn height(&self, p: Vec2) -> f32 {
        let s = self.inland(p);
        if s < 0.0 {
            return (s * 0.045).max(-14.0) + 0.02 * (s + 300.0).min(0.0);
        }
        let beach = 5.0 * smooth(0.0, 130.0, s);
        let up = smooth(70.0, 620.0, s);
        // the cordillera in the east, snow-high for an island, with a pass for the mountain road
        let spine = p.x - 2050.0 - 260.0 * (p.y / 1050.0).sin();
        let ridged = 0.5 + 0.5 * self.noise(p, 31, 1300.0, 6, NoiseMode::Ridged);
        let pass = 1.0 - 0.45 * bump(p.y - 260.0, 330.0);
        let high = (bump(spine, 640.0) * 0.82 + 0.18 * bump(spine, 1150.0)) * (560.0 + 560.0 * ridged) * pass;
        // the lower coast range, open where the river and the motorway go to the sea
        let coast = p.x + 1720.0 + 210.0 * (p.y / 800.0 + 0.6).sin();
        let gap = 1.0 - 0.93 * bump(p.y - 560.0, 430.0);
        let low = bump(coast, 420.0) * (250.0 + 150.0 * self.fbm(p, 33, 760.0, 5)) * gap;
        // hill country closes the valley in the north and the south
        let ends = smooth(1500.0, 2600.0, p.y.abs()) * (150.0 + 130.0 * self.fbm(p, 35, 700.0, 6));
        // foothills with loose spurs
        let foot = 70.0 * smooth(700.0, 1500.0, p.x) * (0.6 + self.fbm(p, 36, 420.0, 5));
        beach + up * (self.floor(p) + high.max(0.0) + low.max(0.0) + ends.max(0.0) + foot.max(0.0))
    }

    /// How far a place belongs to built ground, 0 to 1.
    #[must_use]
    pub fn built(&self, p: Vec2) -> f32 {
        DISTRICTS.iter().map(|d| smooth(-160.0, 0.0, d.depth(p))).fold(0.0, f32::max)
    }

    /// Ground that people levelled over the centuries: the valley floor, or the slope itself,
    /// eased, where a district climbs a hill.
    fn eased(&self, p: Vec2) -> f32 {
        let mut sum = 0.0;
        let mut weight = 1e-6;
        for d in DISTRICTS {
            let w = smooth(-260.0, 0.0, d.depth(p)).powi(2);
            if w <= 0.0 {
                continue;
            }
            let q = p - d.middle();
            let h = match d.quarter {
                // steep streets over round hills
                Quarter::SanFrancisco => {
                    self.floor(p) + 18.0 + 46.0 * bump((q - Vec2::new(-90.0, -120.0)).length(), 210.0) + 34.0 * bump((q - Vec2::new(-150.0, 260.0)).length(), 170.0) + 22.0 * bump((q - Vec2::new(170.0, 160.0)).length(), 150.0)
                }
                Quarter::BeachTown => 4.5 + 0.022 * (self.inland(p) - 120.0).max(0.0) + 1.6 * self.fbm(p, 41, 190.0, 3),
                Quarter::Medina => self.floor(p) + 12.0 + 20.0 * bump(q.length(), 230.0),
                Quarter::Suburb => self.floor(p) + 6.0 + 0.045 * (p.x - 700.0).max(0.0) + 7.0 * self.fbm(p, 42, 330.0, 3),
                _ => self.floor(p),
            };
            sum += w * h;
            weight += w;
        }
        sum / weight
    }

    /// Eases the grown land under the districts and lays the roads there back on the ground.
    pub(crate) fn settle(&self, map: &mut GameMap) {
        let field = &mut map.land.land.height;
        for z in 0..field.height {
            for x in 0..field.width {
                let p = field.cell_world_pos(x, z);
                let w = self.built(p);
                if w > 0.0 {
                    let h = field.data[(z * field.width + x) as usize];
                    field.set(x, z, h + (self.eased(p) - h) * w);
                }
            }
        }
        // nobody rides a goat trail through a living room
        map.land.paths.retain(|p| {
            let inside = |s: &&RouteStation| {
                let at = Vec2::new(s.center.x, s.center.z);
                DISTRICTS.iter().any(|d| d.quarter != Quarter::Farms && d.contains(at))
            };
            p.stations.iter().filter(inside).count() * 4 < p.stations.len()
        });
        let field = &map.land.land.height;
        let routes = map.land.routes.iter_mut().map(|r| &mut r.stations);
        let paths = map.land.paths.iter_mut().map(|r| &mut r.stations);
        for stations in routes.chain(paths) {
            for s in stations {
                let p = Vec2::new(s.center.x, s.center.z);
                let w = self.built(p);
                if w > 0.0 {
                    s.center.y += (field.sample_bilinear(p) - s.center.y) * w;
                }
            }
        }
        // the ground is coarser than a road is wide: keep it under the paving
        let field = &mut map.land.land.height;
        for r in map.land.routes.iter().filter(|r| r.spec.bmx.is_none()) {
            let reach = r.spec.half_width_m + field.cell_size * 1.1;
            let cells = (reach / field.cell_size).ceil() as i32;
            for s in r.stations.iter().step_by(3) {
                let p = Vec2::new(s.center.x, s.center.z);
                let g = field.world_to_grid(p).round().as_ivec2();
                for (x, z) in (-cells..=cells).flat_map(|j| (-cells..=cells).map(move |i| (g.x + i, g.y + j))) {
                    if x < 0 || z < 0 || x >= field.width as i32 || z >= field.height as i32 {
                        continue;
                    }
                    let (x, z) = (x as u32, z as u32);
                    let far = field.cell_world_pos(x, z).distance(p);
                    let most = s.center.y - 0.35 + 0.8 * (far - reach).max(0.0);
                    let h = field.data[(z * field.width + x) as usize];
                    if far < reach + field.cell_size && h > most {
                        field.set(x, z, most);
                    }
                }
            }
        }
    }
}
