// SPDX-License-Identifier: MPL-2.0
//! The MrsDaisy survey fitted to the inland Timber Camp heightfield.

use std::sync::OnceLock;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::Surface;
use foreplay_gameplay::camp_road::{CampRoad, RoadStation};

use super::{Heightfield, MstInstanceJson, OxideCollisionWorld};

const ROAD_ORIGIN: Vec2 = Vec2::new(56.0, 135.0);
const ROAD_YAW: f32 = 260.0_f32.to_radians();
const VERGE_M: f32 = 8.0;
const ELEVATION_SAMPLE_M: f32 = 1.0;
const ELEVATION_SMOOTH_M: f32 = 11.0;
const MAX_GRADE: f32 = 0.165;
const GARAGE_STATION_M: f32 = 3.0;
const BARRIER_STATION_M: f32 = 27.0;
const BARRIER_OFFSET_M: f32 = 2.20;
const BARRIER_HALF_EXTENTS: Vec3 = Vec3::new(0.62, 0.55, 0.32);

struct Placement {
    survey: CampRoad,
    min: Vec2,
    max: Vec2,
}

struct Profile {
    station: RoadStation,
    offset_m: f32,
    beyond_end_m: f32,
}

impl Profile {
    fn edge_m(&self) -> f32 {
        self.station.half_lane_m
            + if self.offset_m > 0.0 {
                self.station.turnout_m
            } else {
                0.0
            }
    }

    fn blend_to_landscape(&self) -> f32 {
        let shoulder_edge = self.edge_m() + self.station.shoulder_m;
        (1.0 - smoothstep(shoulder_edge, shoulder_edge + VERGE_M, self.offset_m.abs()))
            * (1.0 - smoothstep(0.0, VERGE_M, self.beyond_end_m))
    }

    fn material_weights(&self) -> [f32; 2] {
        let edge = self.edge_m();
        let offset = self.offset_m.abs();
        let end = 1.0 - smoothstep(0.0, 2.0, self.beyond_end_m);
        let pavement = (1.0 - smoothstep(edge - 0.45, edge + 0.33, offset)) * end;
        let shoulder_edge = edge + self.station.shoulder_m;
        let gravel = (1.0 - smoothstep(shoulder_edge - 0.18, shoulder_edge + 1.1, offset)) * end;
        [pavement, gravel]
    }
}

impl Placement {
    fn contains(&self, point: Vec2) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }

    fn point(&self, station: RoadStation, offset_m: f32) -> Vec2 {
        ROAD_ORIGIN + Vec2::from_angle(-ROAD_YAW).rotate(station.point_at_offset(offset_m).xz())
    }

    fn profile(&self, point: Vec2) -> Option<Profile> {
        if !self.contains(point) {
            return None;
        }
        let local = Vec2::from_angle(ROAD_YAW).rotate(point - ROAD_ORIGIN);
        let sample = self.survey.sample(local.x, local.y);
        let station = self.survey.station(sample.station_m);
        let beyond_end_m = if sample.station_m == 0.0 || sample.station_m == self.survey.length_m()
        {
            let forward = Vec2::new(station.heading_rad.sin(), station.heading_rad.cos());
            (local - station.center.xz()).dot(forward).abs()
        } else {
            0.0
        };
        Some(Profile {
            station,
            offset_m: sample.offset_m,
            beyond_end_m,
        })
    }
}

fn road() -> &'static Placement {
    static ROAD: OnceLock<Placement> = OnceLock::new();
    ROAD.get_or_init(|| {
        let mut placement = Placement {
            survey: CampRoad::default(),
            min: Vec2::splat(f32::INFINITY),
            max: Vec2::splat(f32::NEG_INFINITY),
        };
        let n = placement.survey.length_m().ceil() as usize;
        for i in 0..=n {
            let station = placement.survey.station(i as f32);
            let p = placement.point(station, 0.0);
            let verge = station.half_lane_m + station.shoulder_m + station.turnout_m + VERGE_M;
            placement.min = placement.min.min(p - Vec2::splat(verge));
            placement.max = placement.max.max(p + Vec2::splat(verge));
        }
        placement
    })
}

fn smoothstep(lo: f32, hi: f32, value: f32) -> f32 {
    let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fitted_elevation(placement: &Placement, terrain: &Heightfield) -> Option<Vec<f32>> {
    let n = (placement.survey.length_m() / ELEVATION_SAMPLE_M).ceil() as usize;
    let mut source = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let station = placement.survey.station(i as f32 * ELEVATION_SAMPLE_M);
        let center = placement.point(station, 0.0);
        let a = placement.point(station, -station.half_lane_m);
        let b = placement.point(station, station.half_lane_m + station.turnout_m);
        source.push(
            (terrain.sample_height(a.x, a.y)? + terrain.sample_height(b.x, b.y)?) * 0.25
                + terrain.sample_height(center.x, center.y)? * 0.5,
        );
    }

    let reach = (ELEVATION_SMOOTH_M / ELEVATION_SAMPLE_M).ceil() as usize;
    let mut elevation = Vec::with_capacity(source.len());
    for i in 0..source.len() {
        let mut weighted = 0.0;
        let mut weight = 0.0;
        for (j, &height) in source
            .iter()
            .enumerate()
            .take((i + reach + 1).min(source.len()))
            .skip(i.saturating_sub(reach))
        {
            let w = 1.0
                - smoothstep(
                    0.0,
                    ELEVATION_SMOOTH_M,
                    i.abs_diff(j) as f32 * ELEVATION_SAMPLE_M,
                );
            weighted += height * w;
            weight += w;
        }
        elevation.push(weighted / weight);
    }

    // Balance cut and fill between the two grade-limited envelopes.
    let step_limit = MAX_GRADE * ELEVATION_SAMPLE_M;
    let mut fill = elevation.clone();
    for i in 1..elevation.len() {
        elevation[i] = elevation[i].min(elevation[i - 1] + step_limit);
        fill[i] = fill[i].max(fill[i - 1] - step_limit);
    }
    for i in (0..elevation.len() - 1).rev() {
        elevation[i] = elevation[i].min(elevation[i + 1] + step_limit);
        fill[i] = fill[i].max(fill[i + 1] - step_limit);
    }
    for (cut, fill) in elevation.iter_mut().zip(fill) {
        *cut = (*cut + fill) * 0.5;
    }
    Some(elevation)
}

fn roadside_destination(
    placement: &Placement,
    terrain: &Heightfield,
    instance: &MstInstanceJson,
) -> Option<(Vec2, f32)> {
    let clearance = match instance.role.as_str() {
        "tree" => 1.5,
        "ore" => 0.65,
        "foliage" => 0.45,
        _ => return None,
    };
    let p = Vec3::from_array(instance.world_pos);
    let profile = placement.profile(p.xz())?;
    let edge = profile.edge_m() + profile.station.shoulder_m;
    if profile.beyond_end_m > 1.0 || profile.offset_m.abs() >= edge + clearance {
        return None;
    }
    let above_ground = p.y - terrain.sample_height(p.x, p.z)?;
    if above_ground.abs() > 2.8 {
        return None;
    }
    let offset = (edge + clearance + 0.4).copysign(profile.offset_m);
    Some((placement.point(profile.station, offset), above_ground))
}

pub(super) fn cut_into(terrain: &mut Heightfield, instances: &mut [MstInstanceJson]) {
    let placement = road();
    let Some(elevation) = fitted_elevation(placement, terrain) else {
        return;
    };
    let moves: Vec<_> = instances
        .iter()
        .enumerate()
        .filter_map(|(i, instance)| {
            roadside_destination(placement, terrain, instance)
                .map(|(p, elevation)| (i, p, elevation))
        })
        .collect();
    for iz in 0..terrain.height {
        let z = terrain.origin.z + iz as f32 * terrain.step_z;
        for ix in 0..terrain.width {
            let x = terrain.origin.x + ix as f32 * terrain.step_x;
            let Some(profile) = placement.profile(Vec2::new(x, z)) else {
                continue;
            };
            let blend = profile.blend_to_landscape();
            if blend <= 0.0 {
                continue;
            }
            let station = profile.station.distance_m / ELEVATION_SAMPLE_M;
            let index = (station.floor() as usize).min(elevation.len() - 2);
            let center = elevation[index]
                + (elevation[index + 1] - elevation[index]) * (station - index as f32);
            let section_height =
                profile.station.point_at_offset(profile.offset_m).y - profile.station.center.y;
            let height = &mut terrain.heights[iz * terrain.width + ix];
            *height += (center + section_height - *height) * blend;
        }
    }
    // Preserve every source instance's identity and its root offset above the ground.
    for (i, p, above_ground) in moves {
        let Some(y) = terrain.sample_height(p.x, p.y) else {
            continue;
        };
        let instance = &mut instances[i];
        let position = Vec3::new(p.x, y + above_ground, p.y);
        let delta = position - Vec3::from_array(instance.world_pos);
        instance.world_pos = position.to_array();
        for (axis, v) in delta.to_array().into_iter().enumerate() {
            instance.matrix_fp[3][axis] += v;
        }
    }
}

pub(super) fn material_weights(x: f32, z: f32) -> [f32; 2] {
    road()
        .profile(Vec2::new(x, z))
        .map_or([0.0; 2], |p| p.material_weights())
}

pub(super) fn within_fit_bounds(x: f32, z: f32) -> bool {
    road().contains(Vec2::new(x, z))
}

pub(super) fn surface_at(collider: &OxideCollisionWorld, x: f32, z: f32) -> Option<Surface> {
    let profile = road().profile(Vec2::new(x, z))?;
    if profile.beyond_end_m > 0.5 {
        return None;
    }
    let offset = profile.offset_m.abs();
    let surface = if offset <= profile.edge_m() {
        Surface::Asphalt
    } else if offset <= profile.edge_m() + profile.station.shoulder_m {
        Surface::Dirt
    } else {
        return None;
    };
    collider.heightfield.sample_height(x, z)?;
    Some(surface)
}

fn pose(collider: &OxideCollisionWorld, station_m: f32, offset_m: f32) -> Option<(Vec3, f32)> {
    let road = road();
    let station = road.survey.station(station_m);
    let p = road.point(station, offset_m);
    let height = collider.heightfield.sample_height(p.x, p.y)?;
    let yaw = ROAD_YAW + station.heading_rad;
    Some((Vec3::new(p.x, height, p.y), yaw.sin().atan2(yaw.cos())))
}

pub(super) fn garage_spawn(collider: &OxideCollisionWorld) -> Option<(Vec3, f32)> {
    pose(collider, GARAGE_STATION_M, 0.0)
}

pub(super) fn obstacle(collider: &OxideCollisionWorld) -> Option<(Vec3, Vec3, f32)> {
    let (floor, yaw) = pose(collider, BARRIER_STATION_M, BARRIER_OFFSET_M)?;
    Some((
        floor + Vec3::Y * BARRIER_HALF_EXTENTS.y,
        BARRIER_HALF_EXTENTS,
        yaw,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oxide_mst_view::{
        MstMapId, OxideArchive, find_oxide_mst_archive_dir, ray_tri_down_xz,
    };

    #[test]
    fn mrsdaisy_road_has_shared_support_and_clearance_on_oxide_island() {
        let Some(archive_dir) = find_oxide_mst_archive_dir() else {
            eprintln!(
                "Skipping live terrain survey check because the Oxide archive is unavailable"
            );
            return;
        };
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let id = MstMapId::MstProIsland;
        let source_instances = archive.maps[id.json_key()].instances.clone();
        let terrain = archive.get_or_load_heightfield(id).unwrap();
        let map = &archive.maps[id.json_key()];
        let source = Heightfield::load(&archive.scene_dir, &map.landscape).unwrap();
        let water_y = map.water_level_y;
        let (vertices, indices) = terrain.build_mesh(1, true);
        for (x, z) in [(17.0, 119.0), (27.5, 102.0), (-44.0, 116.0), (8.0, -35.0)] {
            assert_eq!(
                source.sample_height(x, z),
                terrain.sample_height(x, z),
                "preserve gameplay landmark ({x}, {z})"
            );
        }

        let route = road();
        assert_eq!(source_instances.len(), map.instances.len());
        let mut moved = 0;
        for (before, after) in source_instances.iter().zip(&map.instances) {
            assert_eq!(before.actor_name, after.actor_name);
            assert_eq!(before.mesh_id, after.mesh_id);
            if before.world_pos == after.world_pos {
                continue;
            }
            let p = Vec3::from_array(after.world_pos);
            assert!(matches!(after.role.as_str(), "tree" | "ore" | "foliage"));
            assert!(
                material_weights(p.x, p.z)[0] < 0.07,
                "open carriageway at {p:?}"
            );
            moved += 1;
        }
        assert!(moved >= 3, "source route resources were relocated");
        let mut highest_grade = 0.0_f32;
        let mut previous: Option<f32> = None;
        for station_m in 1..route.survey.length_m() as usize {
            let station = route.survey.station(station_m as f32);
            let p = route.point(station, 0.0);
            let y = terrain.sample_height(p.x, p.y).unwrap();
            assert!(y > water_y + 2.0, "dry road station {station_m}");
            if let Some(last) = previous {
                highest_grade = highest_grade.max((y - last).abs());
            }
            previous = Some(y);
            let ix = ((p.x - terrain.origin.x) / terrain.step_x).floor() as usize;
            let iz = ((p.y - terrain.origin.z) / terrain.step_z).floor() as usize;
            let first_index = (iz * (terrain.width - 1) + ix) * 6;
            let visual_y = indices[first_index..first_index + 6]
                .chunks_exact(3)
                .find_map(|tri| {
                    let corner = |i: usize| Vec3::from_array(vertices[tri[i] as usize].pos);
                    ray_tri_down_xz(p.x, p.y, [corner(0), corner(1), corner(2)])
                })
                .unwrap();
            assert!(
                (y - visual_y).abs() < 0.001,
                "support and mesh diverged at {station_m}"
            );
            assert!(
                material_weights(p.x, p.y)[0] > 0.96,
                "asphalt at {station_m}"
            );
        }
        assert!(
            highest_grade < 0.26,
            "highest center interval {highest_grade}"
        );

        archive.preload_meshes(id, true);
        let collider = OxideCollisionWorld::from_map(
            &archive.maps[id.json_key()],
            terrain,
            &archive.fpm_cache,
        );
        let (garage, garage_yaw) = garage_spawn(&collider).unwrap();
        let (barrier, half, barrier_yaw) = obstacle(&collider).unwrap();
        for point in [garage, barrier - Vec3::Y * half.y] {
            assert_eq!(
                surface_at(&collider, point.x, point.z),
                Some(Surface::Asphalt)
            );
            let ground = collider
                .ground_height_at(point.x, point.z, point.y + 3.0, point.y - 1.0)
                .unwrap();
            assert!(
                (point.y - ground).abs() < 0.05,
                "stock scene collision at {point:?}"
            );
            let mut pushed = point;
            collider.push_out_walls_span(&mut pushed, 0.9, 1.65);
            assert!(pushed.distance(point) < 0.01, "blocked pose at {point:?}");
        }
        eprintln!(
            "MrsDaisy road {:.2} m, peak center grade {:.1}%, {moved} roadside instances re-seated, garage {garage:.3?} yaw {garage_yaw:.3}, barrier {barrier:.3?} yaw {barrier_yaw:.3}",
            route.survey.length_m(),
            highest_grade * 100.0,
        );
    }
}
