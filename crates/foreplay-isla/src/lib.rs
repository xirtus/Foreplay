// SPDX-License-Identifier: MPL-2.0
//! One island for every game: a cordillera, a green valley with a city of many districts, farms,
//! rain forest and beaches, joined by a motorway, streets, dirt roads and bike trails.
//!
//! The land is grown by TerrainForge ([`foreplay_terrain::landform`]) on an
//! outline of its own. X runs east, Z south, Y up, in metres; the sea is at zero and the city's
//! main square at the origin.
//!
//! ```no_run
//! let isla = foreplay_isla::Isla::grow(&foreplay_isla::IslaSpec::default())?;
//! let height = isla.height(120.0, -40.0);
//! let district = isla.district(bevy_math::Vec2::new(120.0, -40.0));
//! # Ok::<(), foreplay_terrain::TerrainError>(())
//! ```

mod plan;
mod shape;
pub mod streets;
pub mod town;

pub use plan::{AVENUES, Avenue, DISTRICTS, District, LANDMARKS, Landmark, PLAZA, Quarter};
pub use shape::{Shape, smooth};

use bevy_math::Vec2;
use foreplay_terrain::landform::{GameMap, MapConfig, MapPlace, RouteCarveConfig, carve_with_routes, paint_ground};
use foreplay_terrain::{HeightField, Result};

/// Side of the square map, sea included.
pub const SIZE_M: f32 = 8192.0;

/// What to grow. The defaults are the island every game shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslaSpec {
    pub seed: u64,
    /// Grid points along a side; 2048 is 4 m a cell.
    pub cells: u32,
}

impl Default for IslaSpec {
    fn default() -> Self {
        Self { seed: 1, cells: 2048 }
    }
}

/// The grown island.
#[derive(Clone, Debug)]
pub struct Isla {
    pub shape: Shape,
    pub map: GameMap,
    /// Name of each entry of `map.land.routes`.
    pub road_names: Vec<&'static str>,
}

impl Isla {
    pub fn grow(spec: &IslaSpec) -> Result<Self> {
        let shape = Shape { seed: spec.seed };
        let half = SIZE_M * 0.5;
        let cell = HeightField::cell_size_for_world_extent(spec.cells, SIZE_M)?;
        let mut ground = HeightField::new(spec.cells, spec.cells, Vec2::splat(-half), cell)?;
        for z in 0..spec.cells {
            for x in 0..spec.cells {
                let p = ground.cell_world_pos(x, z);
                ground.set(x, z, shape.height(p));
            }
        }
        let roads = plan::roads(&shape);
        let mut config = MapConfig {
            seed: spec.seed,
            // rock beds and valleys at the size they have in nature, not stretched over 8 km
            size_m: 2600.0,
            cells: spec.cells,
            origin: Vec2::splat(-half),
            plants: 1.5,
            ..MapConfig::new(MapPlace::Highland)
        };
        config.paths.sea_m = Some(0.0);
        config.paths.spacing_m = 190.0;
        config.paths.seed ^= spec.seed;
        let mut carve = config.carve();
        // rivers that run out over a coastal plain, not gorges down to the sea bed
        carve.outlet_drop_m = 27.0;
        carve.channel_area_m2 = 90_000.0;
        let land = carve_with_routes(&ground, &RouteCarveConfig { carve, routes: roads.iter().map(|r| r.route()).collect(), paths: Some(config.paths.clone()), ..Default::default() })?;
        let painted = paint_ground(&land.land.height, (&land).into(), &config.look())?;
        let mut map = GameMap { land, ground: painted };
        shape.settle(&mut map);
        Ok(Self { shape, map, road_names: roads.iter().map(|r| r.name).collect() })
    }

    /// Height of the ground, or of the sea bed.
    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.map.height(x, z)
    }

    /// The district a place lies in, if it is in the city or a town.
    #[must_use]
    pub fn district(&self, p: Vec2) -> Option<&'static District> {
        DISTRICTS.iter().find(|d| d.contains(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_terrain::landform::PathKind;

    #[test]
    fn the_island_has_everything_on_it() {
        let isla = Isla::grow(&IslaSpec { cells: 1024, ..Default::default() }).unwrap();
        // sea all round
        for k in 0..64 {
            let a = k as f32 / 64.0 * std::f32::consts::TAU;
            let p = Vec2::new(a.cos(), a.sin()) * (SIZE_M * 0.495);
            assert!(isla.height(p.x, p.y) < -3.0, "no sea at {p}");
        }
        let (_, top) = isla.map.height_field().min_max();
        assert!((700.0..1500.0).contains(&top), "highest peak {top} m");
        // every district stands dry, on ground that can be built on and yet is never flat
        for d in DISTRICTS {
            let mut h = Vec::new();
            let mut steep = 0;
            let mut n = 0;
            for p in d.samples(40.0) {
                h.push(isla.height(p.x, p.y));
                n += 1;
                steep += usize::from(isla.map.height_field().slope_at(p).tan() > d.steepest);
            }
            let (lo, hi) = h.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            assert!(lo > 1.5, "{} is wet: {lo} m", d.name);
            assert!(hi - lo > 1.5, "{} is flat: {} m of relief", d.name, hi - lo);
            assert!(steep * 20 < n, "{}: {steep} of {n} places are too steep", d.name);
        }
        // roads, trails and jumps
        assert!(isla.map.land.routes.len() >= 12);
        for (r, name) in isla.map.land.routes.iter().zip(&isla.road_names) {
            let wet = r.stations.iter().filter(|s| s.center.y < 0.8 && !s.bridge).count();
            assert!(wet * 50 < r.stations.len(), "{name}: {wet} of {} m are wet", r.stations.len());
        }
        // the motorway stays well above the water, on its bridges too
        let i = isla.road_names.iter().position(|n| *n == "Autopista del Valle").unwrap();
        let low = isla.map.land.routes[i].stations.iter().map(|s| s.center.y).fold(f32::MAX, f32::min);
        println!("the motorway's lowest place is {low:.1} m above the sea");
        assert!(low > 2.0, "the motorway comes down to {low} m");
        let bikes: f32 = isla.map.land.paths.iter().filter(|p| p.kind == PathKind::Bike).map(|p| p.length_m).sum();
        assert!(bikes > 30_000.0, "{bikes} m of bike trail");
    }
}
