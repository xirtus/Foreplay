// SPDX-License-Identifier: MPL-2.0
//! A narrow Causeway singletrack along the eastern escarpment toe.

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{BmxTrailProfile, RoadEdgeStyle, RoadMaterial, RoadSpec};
use foreplay_terrain::roads::authored::{AuthoredRoad, cook_bound_road};

use super::{
    arch_mesh::IslandGeometry,
    terrain_benchmark::sample_source_tile,
    types::{IslandVertex, MAT_TRAIL_EARTH},
    world_gen::IslandWorld,
};

const WIDTH: f32 = 0.72;
const APRON: f32 = 2.5;
const KNOTS: [[f32; 2]; 10] = [
    [57.0, -106.0],
    [60.0, -89.0],
    [64.5, -75.0],
    [73.0, -65.0],
    [86.0, -60.0],
    [94.0, -50.0],
    [92.0, -39.5],
    [84.0, -30.0],
    [83.0, -19.0],
    [100.0, -7.5],
];

#[derive(Clone, Debug)]
pub(super) struct HabitatTrail {
    road: AuthoredRoad,
    min: Vec2,
    max: Vec2,
}

impl HabitatTrail {
    pub(super) fn cook(world: &IslandWorld) -> Result<Self, String> {
        let terrain = sample_source_tile(world, 86, 150, Vec2::new(47.0, -114.0), 0.75);
        let spec = RoadSpec {
            points_m: KNOTS
                .iter()
                .map(|&[x, z]| [x, world.terrain_height(x, z), z])
                .collect(),
            material: RoadMaterial::Dirt,
            edges: [RoadEdgeStyle::SoftVerge; 2],
            half_width_m: WIDTH,
            shoulder_m: 0.28,
            apron_m: APRON,
            seed: world.seed ^ 0xc8d3,
            bmx: Some(BmxTrailProfile {
                spacing_m: 13.0,
                roller_height_m: 0.17,
                dip_depth_m: 0.08,
                berm_height_m: 0.19,
            }),
        };
        let road = cook_bound_road(&terrain, &spec)
            .map_err(|error| format!("Fernbank hillside singletrack: {error}"))?;
        let (min, max) = road.centerline.stations.iter().fold(
            (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
            |(min, max), station| (min.min(station.position), max.max(station.position)),
        );
        Ok(Self { road, min, max })
    }

    fn distance(&self, point: Vec2, radius: f32) -> Option<f32> {
        if point.cmplt(self.min - radius).any() || point.cmpgt(self.max + radius).any() {
            return None;
        }
        if radius <= APRON {
            let cell = self
                .road
                .surface
                .world_to_grid(point)
                .floor()
                .as_uvec2()
                .to_array();
            if self
                .road
                .patches
                .binary_search_by_key(&cell, |patch| patch.cell)
                .is_err()
            {
                return None;
            }
        }
        self.road
            .centerline
            .closest_sample(point)
            .map(|sample| sample.signed_dist.abs())
            .filter(|&d| d < radius)
    }

    pub(super) fn contains(&self, point: Vec2, clearance: f32) -> bool {
        self.distance(point, WIDTH + clearance).is_some()
    }

    pub(super) fn support(&self, point: Vec2, ground: f32) -> f32 {
        let Some(d) = self.distance(point, APRON) else {
            return ground;
        };
        let t = ((APRON - d) / (APRON - WIDTH)).clamp(0.0, 1.0);
        let blend = t * t * (3.0 - 2.0 * t);
        self.road.sample_height(point).map_or(ground, |height| {
            if blend == 1.0 {
                height
            } else {
                ground + (height - ground) * blend
            }
        })
    }

    pub(super) fn draw(&self, world: &IslandWorld, g: &mut IslandGeometry) {
        const COLS: usize = 7;
        let base = g.solid_vertices.len() as u32;
        for station in &self.road.centerline.stations {
            let s = station.arc_length;
            // Taper the ends into animals' multiple routes. The outer edge wanders independently of the tread.
            let taper = (s.min(self.road.centerline.total_length - s) / 3.0).clamp(0.10, 1.0);
            let edge_width =
                WIDTH * taper * (0.95 + 0.07 * (s * 0.53).sin() + 0.045 * (s * 1.19 + 0.8).cos());
            let right = Vec2::new(station.tangent.y, -station.tangent.x);
            for col in 0..COLS {
                let u = col as f32 / (COLS - 1) as f32;
                let point = station.position + right * ((2.0 * u - 1.0) * edge_width);
                let height = world.terrain_height(point.x, point.y);
                let normal = world.terrain_normal(point.x, point.y);
                g.solid_vertices.push(IslandVertex::new(
                    Vec3::new(point.x, height + 0.033, point.y),
                    normal,
                    MAT_TRAIL_EARTH,
                    Vec2::new(u, s),
                    0.14,
                    0.91,
                    [255; 4],
                ));
            }
        }
        let stride = COLS as u32;
        for row in 0..self.road.centerline.stations.len().saturating_sub(1) as u32 {
            for col in 0..stride - 1 {
                let a = base + row * stride + col;
                g.solid_indices.extend_from_slice(&[
                    a,
                    a + stride,
                    a + 1,
                    a + 1,
                    a + stride,
                    a + stride + 1,
                ]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_island::{terrain_benchmark::protected_probes, types::ISLAND_SEED};

    #[test]
    fn native_trail_is_visible_supported_and_preserves_surveyed_road_and_water() {
        let original = IslandWorld::new(ISLAND_SEED).with_paved_causeway().unwrap();
        let world = original.clone().with_habitat_trail().unwrap();
        let trail = world.habitat_trail.as_ref().unwrap();
        assert!(trail.road.centerline.total_length > 60.0);
        assert!(!trail.road.patches.is_empty());
        for p in protected_probes(&world) {
            assert_eq!(
                world.terrain_height(p.x, p.y).to_bits(),
                original.terrain_height(p.x, p.y).to_bits()
            );
        }
        for station in &trail.road.centerline.stations {
            let p = station.position;
            assert_eq!(
                world.terrain_height(p.x, p.y).to_bits(),
                trail.road.sample_height(p).unwrap().to_bits()
            );
        }
        let mut geo = IslandGeometry::default();
        trail.draw(&world, &mut geo);
        assert!(!geo.solid_indices.is_empty());
        assert!(geo.solid_indices.chunks_exact(3).all(|tri| {
            let [a, b, c] = [tri[0], tri[1], tri[2]]
                .map(|index| Vec3::from_array(geo.solid_vertices[index as usize].position));
            (b - a).cross(c - a).y > 0.0
        }));
    }
}
