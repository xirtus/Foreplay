// SPDX-License-Identifier: MPL-2.0
//! The starting point of every map: one call grows a whole piece of land.
//!
//! [`MapConfig::new`] picks a kind of country, and [`MapConfig::grow`] gives it
//! rock layers, valleys, rough dirt roads, bike trails all over, animal trails,
//! climbs, shelves on the walls, and ground colour with plant cover.
//!
//! ```no_run
//! use foreplay_terrain::landform::{MapConfig, MapPlace};
//! let map = MapConfig { seed: 7, size_m: 800.0, ..MapConfig::new(MapPlace::Highland) }.grow()?;
//! let height = map.height(400.0, 250.0);
//! # Ok::<(), foreplay_terrain::TerrainError>(())
//! ```
//!
//! A map with a shape of its own, such as an island, passes it to
//! [`MapConfig::grow_on`].

use bevy_math::Vec2;
use foreplay_ir::road::{RoadMaterial, RoadSpec};
use serde::{Deserialize, Serialize};

use super::{
    BedrockConfig, CarveConfig, GroundConfig, GroundLook, GroundOutput, LandRoute, PathNetwork,
    RouteCarveConfig, RouteCarveOutput, paint_ground, route::carve_with_routes_while,
};
use crate::{
    HeightField, MountainConfig, MountainMode, NoiseBasis, NoiseConfig, NoiseFbmConfig, NoiseMode,
    Result, TerrainError, TerrainNodeKind,
    erosion::apply_mountain,
    noise::{fbm_2d, fold_seed_u64, hash2_unit},
};

/// Kind of country.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MapPlace {
    /// Green hills with rocky gorges.
    #[default]
    Highland,
    /// Plateaus above deep red canyons.
    Canyon,
    /// Bare banded ridges and gullies.
    Badlands,
    /// High peaks, forest and snow.
    Alpine,
}

impl MapPlace {
    pub const ALL: [Self; 4] = [Self::Highland, Self::Canyon, Self::Badlands, Self::Alpine];
}

/// Everything needed to grow a map. The defaults are the house style, so a map
/// normally sets only `place`, `seed` and `size_m`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MapConfig {
    pub place: MapPlace,
    pub seed: u64,
    /// Side of the square map.
    pub size_m: f32,
    /// Grid points along a side. Shelves and jumps look best at 0.25 m a cell.
    pub cells: u32,
    /// Lowest corner of the map, as X and Z.
    pub origin: Vec2,
    /// Rough dirt roads that find their own way across.
    pub roads: u32,
    /// Roads and trails with pins of your own, as well as those.
    pub routes: Vec<LandRoute>,
    /// Tracks, trails, climbs and shelves. `spacing_m` of zero picks one that
    /// suits the grid.
    pub paths: PathNetwork,
    /// `0` is bare, `1` is normal, up to `2`.
    pub plants: f32,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self::new(MapPlace::default())
    }
}

/// A grown map: its land with every mask and path, and the painted ground.
#[derive(Clone, Debug, PartialEq)]
pub struct GameMap {
    pub land: RouteCarveOutput,
    pub ground: GroundOutput,
}

impl GameMap {
    #[must_use]
    pub fn height_field(&self) -> &HeightField {
        &self.land.land.height
    }

    /// Height of the ground at X and Z, in metres.
    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.height_field().sample_bilinear(Vec2::new(x, z))
    }
}

impl MapConfig {
    #[must_use]
    pub fn new(place: MapPlace) -> Self {
        Self {
            place,
            seed: 1,
            size_m: 1000.0,
            cells: 1024,
            origin: Vec2::ZERO,
            roads: 2,
            routes: Vec::new(),
            paths: PathNetwork {
                spacing_m: 0.0,
                ..Default::default()
            },
            plants: 1.0,
        }
    }

    /// Size at which the numbers of each place were tuned.
    fn natural_m(&self) -> f32 {
        match self.place {
            MapPlace::Highland | MapPlace::Canyon => 2600.0,
            MapPlace::Badlands => 900.0,
            MapPlace::Alpine => 3200.0,
        }
    }

    fn scale(&self) -> f32 {
        self.size_m / self.natural_m()
    }

    /// The smooth ground that the rock is carved from.
    #[must_use]
    pub fn starting_ground(&self) -> (NoiseFbmConfig, Option<MountainConfig>) {
        let k = self.scale();
        let (seed, period, amplitude, base, octaves) = match self.place {
            MapPlace::Canyon => (12, 1900.0, 150.0, 420.0, 6),
            MapPlace::Alpine => (21, 900.0, 170.0, 260.0, 7),
            MapPlace::Badlands => (33, 420.0, 26.0, 120.0, 6),
            MapPlace::Highland => (58, 1500.0, 230.0, 330.0, 6),
        };
        let noise = NoiseFbmConfig {
            noise: NoiseConfig {
                seed: seed ^ self.seed.wrapping_sub(1).wrapping_mul(0x9E37_79B9),
                basis: NoiseBasis::Gradient,
                mode: NoiseMode::Fbm,
                frequency: 1.0 / (period * k),
                octaves,
                amplitude: amplitude * k,
                offset: -self.origin,
                ..Default::default()
            },
            base_height_m: base * k,
        };
        let mountain = (self.place == MapPlace::Alpine).then(|| MountainConfig {
            mode: MountainMode::Imposing,
            seed: 404 ^ self.seed.wrapping_sub(1),
            center: self.origin + self.size_m * 0.54,
            radius_m: self.size_m * 0.46,
            peak_height_m: 820.0 * k,
            ..Default::default()
        });
        (noise, mountain)
    }

    /// Rock, valleys and scree of this place, at this size.
    #[must_use]
    pub fn carve(&self) -> CarveConfig {
        let base = CarveConfig::default();
        let rock = BedrockConfig::default();
        let tuned = match self.place {
            MapPlace::Canyon => CarveConfig {
                bedrock: BedrockConfig {
                    seed: 41,
                    formation_m: 34.0,
                    ..rock
                },
                channel_area_m2: 45_000.0,
                headward_reach_m: 3_000.0,
                outlet_drop_m: 260.0,
                soil_m: 0.32,
                ..base
            },
            MapPlace::Alpine => CarveConfig {
                bedrock: BedrockConfig {
                    seed: 7,
                    formation_m: 60.0,
                    dip_deg: 24.0,
                    dip_azimuth_deg: 40.0,
                    fold_amplitude_m: 40.0,
                    hard_angle_deg: 74.0,
                    soft_angle_deg: 45.0,
                    ..rock
                },
                channel_area_m2: 16_000.0,
                headward_reach_m: 1_700.0,
                outlet_drop_m: 330.0,
                soil_m: 0.75,
                scree: 0.12,
                ..base
            },
            MapPlace::Badlands => CarveConfig {
                bedrock: BedrockConfig {
                    seed: 19,
                    formation_m: 8.0,
                    dip_deg: 1.0,
                    fold_amplitude_m: 1.5,
                    fold_wavelength_m: 400.0,
                    hard_angle_deg: 60.0,
                    soft_angle_deg: 35.0,
                    ..rock
                },
                channel_area_m2: 260.0,
                headward_reach_m: 14_000.0,
                outlet_drop_m: 75.0,
                soil_m: 0.18,
                channel_half_width_m: 30.0,
                scree: 0.12,
                ..base
            },
            MapPlace::Highland => CarveConfig {
                bedrock: BedrockConfig {
                    seed: 77,
                    formation_m: 26.0,
                    dip_deg: 6.0,
                    hard_angle_deg: 70.0,
                    soft_angle_deg: 31.0,
                    ..rock
                },
                channel_area_m2: 45_000.0,
                headward_reach_m: 3_000.0,
                outlet_drop_m: 170.0,
                soil_m: 2.5,
                ..base
            },
        };
        let k = self.scale();
        // Beds stay thicker than the map shrinks, or walls turn to fine stripes.
        let beds = k.powf(0.6);
        CarveConfig {
            bedrock: BedrockConfig {
                seed: tuned.bedrock.seed ^ self.seed.wrapping_sub(1),
                formation_m: tuned.bedrock.formation_m * beds,
                fold_amplitude_m: tuned.bedrock.fold_amplitude_m * k,
                fold_wavelength_m: tuned.bedrock.fold_wavelength_m * k,
                ..tuned.bedrock
            },
            channel_area_m2: tuned.channel_area_m2 * k * k,
            headward_reach_m: tuned.headward_reach_m * k,
            outlet_drop_m: tuned.outlet_drop_m * k,
            channel_half_width_m: tuned.channel_half_width_m * k,
            ..tuned
        }
    }

    /// Ground colour and plants of this place.
    #[must_use]
    pub fn look(&self) -> GroundConfig {
        let (look, plants) = match self.place {
            MapPlace::Canyon => (GroundLook::RedCanyon, 0.8),
            MapPlace::Alpine => (GroundLook::Alpine, 1.0),
            MapPlace::Badlands => (GroundLook::Badlands, 0.6),
            MapPlace::Highland => (GroundLook::Highland, 1.0),
        };
        GroundConfig {
            look,
            plants: (plants * self.plants).clamp(0.0, 2.0),
            snow_line_m: (self.place == MapPlace::Alpine).then_some(560.0 * self.scale()),
            ..Default::default()
        }
    }

    /// The whole recipe as nodes of a [`crate::TerrainGraph`], in order.
    pub fn nodes(&self) -> Result<Vec<TerrainNodeKind>> {
        let ground = self.start()?;
        let (noise, mountain) = self.starting_ground();
        let mut nodes = vec![TerrainNodeKind::NoiseFbm(noise)];
        nodes.extend(mountain.map(TerrainNodeKind::Mountain));
        nodes.push(TerrainNodeKind::CarveWithRoutes(self.routes_on(&ground)));
        nodes.push(TerrainNodeKind::PaintGround(self.look()));
        Ok(nodes)
    }

    /// Grow the map.
    pub fn grow(&self) -> Result<GameMap> {
        self.grow_on(&self.start()?)
    }

    /// Grow the map on ground of your own. Its grid is used as it is.
    pub fn grow_on(&self, ground: &HeightField) -> Result<GameMap> {
        Ok(self
            .grow_on_checked(ground, &|| true)?
            .expect("unconditional map growth"))
    }

    /// Grow on the supplied grid while the caller still wants the map.
    /// The callback runs between stages of the cook. Returning false drops
    /// all work in progress and returns `Ok(None)`, leaving `ground` intact.
    pub fn grow_on_while(
        &self,
        ground: &HeightField,
        wanted: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<GameMap>> {
        self.grow_on_checked(ground, wanted)
    }

    // Keep the unconditional path statically dispatched all the way down.
    fn grow_on_checked<F: Fn() -> bool + Sync + ?Sized>(
        &self,
        ground: &HeightField,
        wanted: &F,
    ) -> Result<Option<GameMap>> {
        self.check()?;
        if !wanted() {
            return Ok(None);
        }
        let Some(land) = carve_with_routes_while(ground, &self.routes_on(ground), wanted)? else {
            return Ok(None);
        };
        if !wanted() {
            return Ok(None);
        }
        let ground = paint_ground(&land.land.height, (&land).into(), &self.look())?;
        Ok(wanted().then_some(GameMap { land, ground }))
    }

    fn check(&self) -> Result<()> {
        let sizes = (30.0..=20_000.0).contains(&self.size_m) && (16..=8192).contains(&self.cells);
        let rest = self.origin.is_finite() && self.plants.is_finite() && self.roads <= 32;
        if sizes && rest {
            return Ok(());
        }
        Err(TerrainError::InvalidParameter(
            "a map needs 30 m to 20 km a side, 16 to 8192 cells and at most 32 roads".into(),
        ))
    }

    fn start(&self) -> Result<HeightField> {
        self.check()?;
        let cell = HeightField::cell_size_for_world_extent(self.cells, self.size_m)?;
        let (noise, mountain) = self.starting_ground();
        let mut ground = HeightField::new(self.cells, self.cells, self.origin, cell)?;
        for z in 0..self.cells {
            for x in 0..self.cells {
                let at = ground.cell_world_pos(x, z);
                ground.set(x, z, noise.base_height_m + fbm_2d(at, &noise.noise));
            }
        }
        if let Some(mountain) = mountain {
            ground = apply_mountain(&ground, &mountain)?.heightfield;
        }
        Ok(ground)
    }

    fn routes_on(&self, ground: &HeightField) -> RouteCarveConfig {
        let mut paths = self.paths.clone();
        if paths.spacing_m <= 0.0 {
            // Wide cells draw wide paths, so they stand further apart.
            paths.spacing_m = (45.0 + 60.0 * ground.cell_size).clamp(45.0, 180.0);
        }
        paths.seed ^= self.seed;
        let mut routes = self.routes.clone();
        routes.extend(self.own_roads(ground, &paths));
        let mut carve = self.carve();
        if let Some(sea) = paths.sea_m {
            // Streams cut down to the sea, not below it.
            let peak = ground.data.iter().copied().fold(sea, f32::max);
            carve.outlet_drop_m = carve.outlet_drop_m.min(0.35 * (peak - sea).max(1.0));
        }
        RouteCarveConfig {
            carve,
            routes,
            paths: Some(paths),
            ..Default::default()
        }
    }

    /// Roads across the map: a worn one from side to side, then rougher ones
    /// that leave it.
    fn own_roads(&self, ground: &HeightField, paths: &PathNetwork) -> Vec<LandRoute> {
        let seed = fold_seed_u64(self.seed) ^ 0x0D1A_70AD;
        let (low, extent) = (ground.bounds_min, ground.world_extent());
        // A map in the sea keeps its roads ashore; others run off the edge.
        let floor = paths.sea_m.map(|s| s + 2.5);
        let spots: Vec<Vec2> = (0..400)
            .filter_map(|n| {
                let r = |k| hash2_unit(n, k, seed);
                let mut f = Vec2::new(r(1), r(2)) * 0.96 + 0.02;
                if floor.is_none() {
                    let side = if r(3) < 0.5 { 0.02 } else { 0.98 };
                    if r(4) < 0.5 { f.x = side } else { f.y = side }
                }
                let at = low + f * extent;
                let dry = floor.is_none_or(|h| ground.sample_bilinear(at) > h);
                let taken = |&[x, z, r]: &[f32; 3]| at.distance(Vec2::new(x, z)) < r + 3.0;
                let free = !paths.obstacles.iter().any(taken);
                (dry && free && ground.slope_at(at) < 0.5).then_some(at)
            })
            .collect();
        let mut roads: Vec<[Vec2; 2]> = Vec::new();
        for n in 0..self.roads {
            // Score a pair by its length and by how far it stays from the rest.
            let clear = |p: Vec2| {
                roads
                    .iter()
                    .flat_map(|&[a, b]| [a, a.lerp(b, 0.5), b])
                    .map(|q| p.distance(q))
                    .fold(extent.min_element(), f32::min)
            };
            let best = if n == 0 {
                spots
                    .iter()
                    .flat_map(|&a| spots.iter().map(move |&b| [a, b]))
                    .max_by(|p, q| p[0].distance(p[1]).total_cmp(&q[0].distance(q[1])))
            } else {
                // From the middle of an older road to the emptiest corner left.
                let [a, b] = roads[(n as usize - 1) / 2];
                let from = a.lerp(b, 0.35 + 0.3 * hash2_unit(n as i32, 9, seed));
                spots
                    .iter()
                    .copied()
                    .max_by(|p, q| clear(*p).total_cmp(&clear(*q)))
                    .map(|to| [from, to])
            };
            roads.extend(best);
        }
        roads
            .iter()
            .enumerate()
            .map(|(n, pins)| LandRoute {
                spec: RoadSpec {
                    points_m: pins.iter().map(|p| [p.x, 0.0, p.y]).collect(),
                    material: RoadMaterial::Dirt,
                    half_width_m: if n == 0 { 2.4 } else { 1.7 },
                    ..Default::default()
                },
                max_grade: if n == 0 { 0.12 } else { 0.20 },
                rough: if n == 0 { 0.45 } else { 1.0 },
                ..Default::default()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landform::PathKind;

    fn small(place: MapPlace) -> MapConfig {
        MapConfig {
            size_m: 300.0,
            cells: 301,
            ..MapConfig::new(place)
        }
    }

    #[test]
    fn guarded_map_growth_discards_cancelled_work_and_preserves_complete_maps() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let config = MapConfig {
            cells: 97,
            ..small(MapPlace::Highland)
        };
        let ground = config.start().unwrap();
        let original = ground.clone();
        let grow = |wanted: &(dyn Fn() -> bool + Sync)| config.grow_on_while(&ground, wanted);
        assert!(grow(&|| false).unwrap().is_none());
        let polls = AtomicUsize::new(0);
        let interrupted = grow(&|| polls.fetch_add(1, Relaxed) < 4).unwrap();
        assert!(interrupted.is_none());
        assert!(polls.load(Relaxed) >= 5);
        assert_eq!(ground, original);

        let complete = grow(&|| true).unwrap().unwrap();
        assert!(!complete.land.routes.is_empty());
        assert_eq!(complete, config.grow_on(&ground).unwrap());
        let invalid = MapConfig { cells: 1, ..config };
        assert!(matches!(
            invalid.grow_on_while(&ground, &|| true),
            Err(TerrainError::InvalidParameter(_))
        ));
    }

    #[test]
    fn new_map_uses_the_same_ecology_as_direct_growth() {
        use crate::{CpuParallelBackend, GraphCache, OutputConfig, ResolutionTier, TerrainGraph};
        let map = MapConfig {
            cells: 256,
            ..small(MapPlace::Highland)
        };
        let grown = map.grow().unwrap();
        let mut graph = TerrainGraph::new(map.origin, map.size_m, ResolutionTier::Res256);
        let mut last = None;
        for kind in map
            .nodes()
            .unwrap()
            .into_iter()
            .chain([TerrainNodeKind::Output(OutputConfig::default())])
        {
            let id = graph.add_node(kind);
            if let Some(prev) = last {
                graph.connect(prev, id, 0).unwrap();
            }
            last = Some(id);
        }
        let out = graph
            .evaluate(&mut GraphCache::new(), &CpuParallelBackend::default())
            .unwrap()
            .output;
        let g = &grown.ground;
        for mask in [
            &g.moisture,
            &g.nutrients,
            &g.sunlight,
            &g.debris,
            &g.weathering,
            &g.trees,
            &g.grass,
        ] {
            assert_eq!(out.masks[&mask.name], *mask, "{}", mask.name);
        }
        assert!(!out.scatter_points.is_empty());
        for s in &out.scatter_points {
            let p = out
                .heightfield
                .world_to_grid(Vec2::new(s.position.x, s.position.z))
                .round();
            let (x, z) = (p.x as u32, p.y as u32);
            assert!(
                grown.land.footprint.get_f32(x, z) <= 0.05
                    && grown.land.trodden.get_f32(x, z) <= 0.05
            );
            assert!([&g.trees, &g.grass, &g.debris][s.kind_id as usize].get_f32(x, z) > 0.0);
        }
    }

    #[test]
    fn every_place_comes_with_roads_trails_and_no_flat_ground() {
        for place in MapPlace::ALL {
            let map = small(place).grow().unwrap();
            assert_eq!(map.land.routes.len(), 2, "{place:?}");
            let length = |kind| -> f32 {
                let paths = map.land.paths.iter().filter(|p| p.kind == kind);
                paths.map(|p| p.length_m).sum()
            };
            assert!(length(PathKind::Bike) > 600.0, "{place:?} bike trails");
            assert!(length(PathKind::Animal) > 100.0, "{place:?} animal trails");
            let field = map.height_field();
            let soil = &map.land.land.soil_m;
            let mut range = (f32::INFINITY, 0.0_f32);
            for z in 0..soil.height {
                for x in 0..soil.width {
                    let depth = soil.get_f32(x, z);
                    assert!(depth.is_finite() && depth >= 0.0);
                    range = (range.0.min(depth), range.1.max(depth));
                }
            }
            assert!(range.1 - range.0 > 0.01, "{place:?} soil {range:?}");
            let flat = field
                .data
                .windows(4)
                .filter(|w| w.iter().all(|h| (h - w[0]).abs() < 1e-4))
                .count();
            assert!(
                flat * 200 < field.data.len(),
                "{place:?}: {flat} flat cells"
            );
        }
    }

    #[test]
    fn a_seed_gives_one_map_and_another_seed_gives_another() {
        let map = |seed| {
            MapConfig {
                seed,
                ..small(MapPlace::Highland)
            }
            .grow()
            .unwrap()
        };
        assert_eq!(map(3), map(3));
        assert_ne!(map(3).height_field(), map(4).height_field());
    }

    #[test]
    fn an_island_keeps_its_roads_and_trails_out_of_the_sea() {
        let mut ground = HeightField::new(301, 301, Vec2::splat(-150.0), 1.0).unwrap();
        for z in 0..301 {
            for x in 0..301 {
                let p = ground.cell_world_pos(x, z);
                ground.set(x, z, 26.0 - 0.26 * p.length() + (p.x * 0.05).sin());
            }
        }
        let mut config = small(MapPlace::Highland);
        config.paths.sea_m = Some(0.0);
        let map = config.grow_on(&ground).unwrap();
        let roads = map.land.routes.iter().map(|r| &r.stations);
        let paths = map.land.paths.iter().map(|p| &p.stations);
        let all: Vec<_> = roads.chain(paths).flatten().collect();
        let wet = all.iter().filter(|s| s.center.y < 0.0).count();
        assert!(all.len() > 800, "{} metres of path", all.len());
        assert!(
            wet * 100 < all.len(),
            "{wet} of {} metres are wet",
            all.len()
        );
    }
}
