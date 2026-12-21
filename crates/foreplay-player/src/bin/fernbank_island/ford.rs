// SPDX-License-Identifier: MPL-2.0

//! Existing northern Alpine Lake shoal with native ford support and one Neptune stage.

use bevy_math::{Vec2, Vec3};
use foreplay_core::surface_water::WaterSample;
use foreplay_terrain::{
    field::HeightField,
    roads::crossing::{
        CookedRoadCrossing, CrossingSupport, RoadCrossingKind, RoadCrossingSpec, SharedFordWater,
        cook_road_crossing,
    },
};
use neptune::ShallowWaterGrid;

use super::types::{ALPINE_LAKE_POS, FluidSample};
use super::world_gen::IslandWorld;

// Surveyed across the shallow natural northern rim. Ground sampling preserves
// the existing island grade. The deep south river gorge remains bridge-only.
const FORD_FROM: Vec2 = Vec2::new(12.846_283, 87.439_28);
const FORD_TO: Vec2 = Vec2::new(-2.846_282_5, 90.560_72);
const FORD_HALF_WIDTH_M: f32 = 2.1;
const FORD_SAMPLE_PITCH_M: f32 = 0.25;
pub(super) const ALPINE_WATER_RADIUS_M: f32 = 33.0;

#[derive(Clone, Debug)]
pub(super) struct AlpineFord {
    pub(super) from: Vec3,
    pub(super) to: Vec3,
    bed: HeightField,
    crossing: CookedRoadCrossing,
}

impl AlpineFord {
    pub(super) fn prepare(world: &IslandWorld) -> Option<Self> {
        let from = Vec3::new(
            FORD_FROM.x,
            world.terrain_height(FORD_FROM.x, FORD_FROM.y),
            FORD_FROM.y,
        );
        let to = Vec3::new(
            FORD_TO.x,
            world.terrain_height(FORD_TO.x, FORD_TO.y),
            FORD_TO.y,
        );
        let padding = Vec2::splat(FORD_HALF_WIDTH_M + FORD_SAMPLE_PITCH_M);
        let origin = FORD_FROM.min(FORD_TO) - padding;
        let extent = FORD_FROM.max(FORD_TO) + padding - origin;
        let width = (extent.x / FORD_SAMPLE_PITCH_M).ceil() as u32 + 1;
        let height = (extent.y / FORD_SAMPLE_PITCH_M).ceil() as u32 + 1;
        let mut bed = HeightField::new(width, height, origin, FORD_SAMPLE_PITCH_M).ok()?;
        for z in 0..height {
            for x in 0..width {
                let p = bed.cell_world_pos(x, z);
                bed.set(x, z, world.terrain_height(p.x, p.y));
            }
        }
        let crossing = cook_road_crossing(
            &bed,
            &RoadCrossingSpec {
                start_m: from.to_array(),
                end_m: to.to_array(),
                half_width_m: FORD_HALF_WIDTH_M,
                kind: RoadCrossingKind::Ford,
            },
        )
        .ok()?;
        Some(Self {
            from,
            to,
            bed,
            crossing,
        })
    }

    pub(super) fn contains(&self, p: Vec2) -> bool {
        let from = Vec2::new(self.from.x, self.from.z);
        let axis = Vec2::new(self.to.x, self.to.z) - from;
        let length = axis.length();
        let dir = axis / length;
        let local = p - from;
        (0.0..=length).contains(&local.dot(dir)) && local.perp_dot(dir).abs() <= FORD_HALF_WIDTH_M
    }

    pub(super) fn support_below(&self, p: Vec3) -> Option<CrossingSupport> {
        self.crossing.surface_below(&self.bed, p)
    }

    pub(super) fn water_at(
        &self,
        world: &IslandWorld,
        xz: Vec2,
        time_s: f32,
    ) -> Option<SharedFordWater> {
        self.crossing.ford_water_at(&self.bed, xz, |bed| {
            let sample = world.sample_fluid(bed, time_s);
            Some(WaterSample {
                depth: sample.depth,
                flow: Vec2::new(sample.flow_velocity.x, sample.flow_velocity.z),
                normal: sample.normal,
                wetness: (sample.depth / 0.03).clamp(0.0, 1.0),
                ripple: sample.height - ALPINE_LAKE_POS.y,
            })
        })
    }
}

/// Sample the existing Alpine highland grade into the scene's steady Neptune
/// stage. Flux is the authored southbound outlet current, in m²/s, rather than
/// a separately painted speed at the crossing. This fixture has a fixed level.
pub(super) fn bake_alpine_water(world: &IslandWorld) -> ShallowWaterGrid {
    const PITCH_M: f32 = 0.75;
    const SIZE: usize = 89;
    let center = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    let origin = center - Vec2::splat(ALPINE_WATER_RADIUS_M);
    let mut grid = ShallowWaterGrid::new(SIZE, SIZE, PITCH_M, origin, 0.0);
    for z in 0..SIZE {
        for x in 0..SIZE {
            let p = origin + Vec2::new(x as f32, z as f32) * PITCH_M;
            let index = z * SIZE + x;
            let bed = world.terrain_height(p.x, p.y);
            grid.bed_height[index] = bed;
            if p.distance_squared(center) >= ALPINE_WATER_RADIUS_M.powi(2) {
                continue;
            }
            let depth = (ALPINE_LAKE_POS.y - bed).max(0.0);
            grid.water_depth[index] = depth;
            grid.flux_z[index] = -0.85 * depth;
            if depth > 0.0 {
                grid.foam[index] = 0.14 * (1.0 - (depth / 0.7).clamp(0.0, 1.0));
            }
        }
    }
    grid
}

pub(super) fn alpine_sample(
    grid: &ShallowWaterGrid,
    p: Vec2,
    ground_y: f32,
) -> Option<FluidSample> {
    let center = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    if p.distance_squared(center) >= ALPINE_WATER_RADIUS_M.powi(2) {
        return None;
    }
    let (height, normal, foam_density) = grid.sample_world(p.x, p.y)?;
    // Dry cells blend their bed into Neptune's edge interpolation. The existing
    // lake stage is the upper limit of the wetted surface.
    let height = height.min(ALPINE_LAKE_POS.y);
    let depth = (height - ground_y).max(0.0);
    let flux = grid.sample_flux_world(p.x, p.y)?;
    let flow = if depth > 0.015 {
        (flux / depth.max(0.05)).clamp_length_max(0.85)
    } else {
        Vec2::ZERO
    };
    Some(FluidSample {
        height,
        normal,
        flow_velocity: Vec3::new(flow.x, 0.0, flow.y),
        foam_density,
        depth,
        in_dry_tunnel: false,
    })
}
