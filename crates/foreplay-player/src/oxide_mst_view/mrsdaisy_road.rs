// SPDX-License-Identifier: MPL-2.0
//! The MrsDaisy survey fitted to the inland Timber Camp heightfield.

use std::sync::OnceLock;

use bevy_math::{Mat4, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::weathered_rock::WeatheredRock;
use foreplay_gameplay::Surface;
use foreplay_gameplay::camp_road::{CampRoad, RoadStation};
use foreplay_terrain::roads::corridor::RoadCorridorStyle;
use std::sync::Arc;

mod terrain_detail;
pub(super) use terrain_detail::RoadDetail;

use super::{
    Heightfield, MstInstanceJson, MstMapJson, OxideArchive, OxideCollisionWorld, groundcover,
    scene_art, threadline_art,
};

const ROAD_ORIGIN: Vec2 = Vec2::new(56.0, 135.0);
const ROAD_YAW: f32 = 260.0_f32.to_radians();
pub(super) const STYLE: RoadCorridorStyle = RoadCorridorStyle::LOGGING_ROAD;
const END_BLEND_M: f32 = 8.0;
pub(super) const ROAD_STONE_ID: u32 = 0x4f58_b200;
pub(super) const ROAD_CHUNK_M: u32 = 24;
const ELEVATION_SAMPLE_M: f32 = 1.0;
const ELEVATION_SMOOTH_M: f32 = 11.0;
const MAX_GRADE: f32 = 0.165;
const GARAGE_STATION_M: f32 = 3.0;
const BARRIER_STATION_M: f32 = 27.0;
const BARRIER_OFFSET_M: f32 = 1.23;
const BARRIER_HALF_EXTENTS: Vec3 = Vec3::new(0.62, 0.55, 0.32);
pub(super) const GRAVEL_CHIPS: &str = "Oxide Road Gravel Chips";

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
    fn chart(&self) -> Vec3 {
        Vec3::new(self.station.distance_m, self.offset_m, self.beyond_end_m)
    }

    fn edge_m(&self) -> f32 {
        self.station.half_lane_m
            + if self.offset_m > 0.0 {
                self.station.turnout_m
            } else {
                0.0
            }
    }

    fn material_weights(&self) -> [f32; 2] {
        let section = STYLE.cross_section(self.station.distance_m, self.offset_m, self.edge_m());
        let edge = self.edge_m() + section.edge_wander_m;
        let offset = self.offset_m.abs();
        let end = 1.0 - smoothstep(0.0, 2.0, self.beyond_end_m);
        let pavement = (1.0 - smoothstep(edge - 0.85, edge + 0.12, offset)) * end;
        let shoulder_edge = edge + STYLE.shoulder_m;
        let gravel = (1.0 - smoothstep(shoulder_edge - 0.40, shoulder_edge + 0.82, offset)) * end;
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
            let verge =
                station.half_lane_m + station.turnout_m + STYLE.shoulder_m + END_BLEND_M + 2.5;
            placement.min = placement.min.min(p - Vec2::splat(verge));
            placement.max = placement.max.max(p + Vec2::splat(verge));
        }
        placement
    })
}

pub(super) fn smoothstep(lo: f32, hi: f32, value: f32) -> f32 {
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

fn grade_profile(profile: &Profile, elevation: &[f32], upstream: f32, graded_apron: bool) -> f32 {
    let edge = profile.edge_m();
    let section = STYLE.cross_section(profile.station.distance_m, profile.offset_m, edge);
    let blend =
        section.cut_fill_weight * (1.0 - smoothstep(0.0, END_BLEND_M, profile.beyond_end_m));
    if blend <= 0.0 {
        return upstream;
    }
    let station = profile.station.distance_m / ELEVATION_SAMPLE_M;
    let index = (station.floor() as usize).min(elevation.len() - 2);
    let center =
        elevation[index] + (elevation[index + 1] - elevation[index]) * (station - index as f32);
    let section_offset = profile.offset_m.clamp(
        -profile.station.half_lane_m - STYLE.shoulder_m,
        profile.station.half_lane_m + profile.station.turnout_m + STYLE.shoulder_m,
    );
    let section_height =
        profile.station.point_at_offset(section_offset).y - profile.station.center.y;
    let relief = if graded_apron {
        let s = profile.station.distance_m;
        let d = profile.offset_m;
        let phase = if d < 0.0 { 2.7 } else { -0.6 };
        let wheel = STYLE.wheel_offset_m + 0.045 * (s * 0.52 + phase).sin();
        let shallow_rut = (1.0 - smoothstep(0.09, 0.32, (d.abs() - wheel).abs()))
            * (1.0 - smoothstep(-0.58, 0.0, d.abs() - edge))
            * 0.045;
        section.relief_m - section.wheel_relief_m - shallow_rut
    } else {
        let s = profile.station.distance_m;
        let d = profile.offset_m;
        let worn = STYLE.cross_section(s, d - traveled_offset(s), edge);
        section.relief_m - section.wheel_relief_m
            + worn.wheel_relief_m * (1.0 - 0.71 * crossing_wear(s, d))
    };
    upstream + (center + section_height + relief - upstream) * blend
}

fn traveled_offset(station_m: f32) -> f32 {
    // The wheel paths wander around the scars on the cabin approach. Blend
    // back through the graded apron and where the road opens into the turnout.
    let on_approach = smoothstep(5.0, 8.3, station_m) * (1.0 - smoothstep(17.0, 23.0, station_m));
    let curve = 0.42 * ((station_m - 6.0) * 0.47).sin() + 0.14 * ((station_m - 5.0) * 0.91).sin();
    let drift = 0.41 * (terrain_detail::value_noise(Vec2::new(station_m * 0.24, 8.37)) - 0.5);
    curve * on_approach + drift * smoothstep(32.0, 41.0, station_m)
}

fn crossing_wear(s: f32, offset: f32) -> f32 {
    let crossing = |at: f32, width: f32| 1.0 - smoothstep(width * 0.35, width, (s - at).abs());
    // Skew the cuts so one wheel or shoulder enters them before the other.
    let apron = crossing(13.1 + offset * 0.43, 1.36) * 0.90;
    let washed = crossing(17.9 - offset * 0.72, 1.0) * (0.73 + 0.2 * offset.signum());
    let flattened_verge = (1.0 - smoothstep(-1.70, -0.72, offset)) * crossing(15.7, 0.92) * 0.76;
    let downhill = smoothstep(34.0, 42.0, s)
        * smoothstep(
            0.66,
            0.89,
            terrain_detail::deposition(s * 0.35, offset * 0.22),
        )
        * 0.63;
    apron.max(washed).max(flattened_verge).max(downhill)
}

fn windrow(station: RoadStation, side: f32) -> (f32, f32) {
    let s = station.distance_m;
    let phase = if side < 0.0 { 1.25 } else { 17.18 };
    let coarse = terrain_detail::value_noise(Vec2::new(s * 0.46, phase));
    let fine = terrain_detail::value_noise(Vec2::new(s * 1.31, phase + 9.52));
    let wander = 0.37 * (coarse - 0.5) + 0.17 * (fine - 0.5);
    let turnout = if side > 0.0 { station.turnout_m } else { 0.0 };
    let offset = 1.76 + wander + turnout + side * traveled_offset(s);
    let rise = 0.23 + 0.23 * coarse + 0.075 * fine;
    // Ease out of the parked-car apron and leave the positive-side crash turnout usable.
    let pullout = smoothstep(19.0, 24.0, s) * (1.0 - smoothstep(29.0, 33.5, s));
    (
        offset,
        rise * smoothstep(1.5, 6.3, s)
            * (1.0 - 0.85 * pullout)
            * (1.0 - 0.87 * crossing_wear(s, side * offset)),
    )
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
    terrain.road_detail = Some(Arc::new(RoadDetail::bake(terrain, placement, &elevation)));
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

pub(super) fn material_sample(x: f32, z: f32) -> [f32; 4] {
    road().profile(Vec2::new(x, z)).map_or([0.0; 4], |p| {
        let [pavement, gravel] = p.material_weights();
        [pavement, gravel, p.station.distance_m, p.offset_m]
    })
}

pub(super) fn dress(archive: &mut OxideArchive, map: &mut MstMapJson, terrain: &Heightfield) {
    let road = road();
    let end = road.survey.length_m().floor() as u32;
    let plant_verge = archive.materials.contains_key(groundcover::MATERIAL);
    let aggregate = threadline_art::gravel_material(&mut archive.generated_textures);
    archive.materials.insert(GRAVEL_CHIPS.into(), aggregate);
    for start in (0..end).step_by(ROAD_CHUNK_M as usize) {
        let chunk_end = (start + ROAD_CHUNK_M).min(end);
        let mid = road.survey.station((start + chunk_end) as f32 * 0.5);
        let p = road.point(mid, 0.0);
        let anchor = Vec3::new(p.x, terrain.sample_height(p.x, p.y).unwrap_or(0.0), p.y);
        let mut mesh = scene_art::empty_mesh();
        for metre in start..chunk_end {
            for side in [-1.0_f32, 1.0] {
                let seed = 8731 + metre * 1471 + if side > 0.0 { 7957 } else { 0 };
                let cluster = scene_art::hash(seed) > 0.47;
                for i in 0..if cluster { 18 } else { 5 } {
                    let seed = seed + 31 + i * 37;
                    let random = |salt| scene_art::hash(seed + salt);
                    let station = road.survey.station(metre as f32 + random(0));
                    let edge =
                        station.half_lane_m + if side > 0.0 { station.turnout_m } else { 0.0 };
                    let wander = STYLE
                        .cross_section(station.distance_m, side * edge, edge)
                        .edge_wander_m;
                    let spread = random(1);
                    let offset = edge + wander + 0.18 + spread * spread * 2.5;
                    let radius = 0.025 + random(2).powi(3) * (0.16 + spread * 0.14);
                    let height = radius * (0.40 + random(3) * 0.46);
                    let pos = road.point(station, side * offset);
                    threadline_art::append_stone(
                        &mut mesh,
                        anchor,
                        terrain,
                        pos,
                        WeatheredRock {
                            seed: seed.into(),
                            radius,
                            height,
                            subdivisions: if radius > 0.12 { 4 } else { 2 },
                            pin_front: false,
                        },
                        0.34,
                    );
                }
            }
        }
        if mesh.indices.is_empty() {
            continue;
        }
        scene_art::end_section(&mut mesh, 0);
        let mut materials = vec![threadline_art::STONE.into()];
        let gravel_start = mesh.indices.len();
        for metre in start..chunk_end {
            for side in [-1.0_f32, 1.0] {
                let seed = 23531 + metre * 3109 + if side > 0.0 { 12161 } else { 0 };
                let density = 1.0 - smoothstep(32.0, 56.0, metre as f32);
                let count = (59.0 + 139.0 * density + scene_art::hash(seed) * 32.0) as u32;
                for i in 0..count {
                    let seed = seed + 73 + i * 43;
                    let random = |salt| scene_art::hash(seed + salt);
                    let station = road.survey.station(metre as f32 + random(0));
                    let (ridge, rise) = windrow(station, side);
                    // Peak coverage sits on the rise and disperses toward the
                    // track. A few smaller fragments reach the central seam.
                    let center_debris = i < 20;
                    let offset = if center_debris {
                        random(1) * 0.43 + side * traveled_offset(station.distance_m)
                    } else {
                        ridge + (random(1) + random(2) - 1.0) * 1.16
                    };
                    let deposits = terrain_detail::deposition(station.distance_m, side * offset);
                    let worn = crossing_wear(station.distance_m, side * offset);
                    let coverage = if center_debris {
                        terrain_detail::center_chip_coverage(
                            station.distance_m,
                            side * offset,
                            worn,
                        )
                    } else {
                        (rise * 2.15 + 0.12).min(0.94) * (0.56 + 0.53 * deposits)
                    };
                    if random(3) > coverage {
                        continue;
                    }
                    let point = road.point(station, side * offset);
                    let Some(y) = terrain.sample_height(point.x, point.y) else {
                        continue;
                    };
                    let size_class = random(4);
                    let scatter = random(6);
                    let size = if center_debris {
                        0.006 + 0.026 * scatter.powi(2)
                    } else if size_class < 0.40 {
                        0.018 + 0.028 * scatter
                    } else if size_class < 0.89 {
                        0.041 + 0.037 * scatter
                    } else {
                        0.073 + 0.067 * scatter
                    };
                    terrain_detail::append_chip(
                        &mut mesh,
                        Vec3::new(point.x, y, point.y) - anchor,
                        terrain.road_normal(point.x, point.y, y),
                        size,
                        seed,
                    );
                }
            }
        }
        // Fill the crest and exposed center pockets with the existing small
        // chip size distribution. The shoulder candidates keep their seeds.
        for metre in start.max(8)..chunk_end.min(21) {
            for i in 0..420_u32 {
                let seed = 89_377 + metre * 19_039 + i * 1_597;
                let random = |salt| scene_art::hash(seed + salt);
                let s = metre as f32 + random(0);
                let offset = traveled_offset(s) + (random(1) - 0.5) * 1.06;
                if random(3) >= terrain_detail::center_pocket_coverage(s, offset) {
                    continue;
                }
                let point = road.point(road.survey.station(s), offset);
                let Some(y) = terrain.sample_height(point.x, point.y) else {
                    continue;
                };
                let size = 0.006 + 0.026 * random(6).powi(2);
                terrain_detail::append_chip(
                    &mut mesh,
                    Vec3::new(point.x, y, point.y) - anchor,
                    terrain.road_normal(point.x, point.y, y),
                    size,
                    seed,
                );
            }
        }
        scene_art::end_section(&mut mesh, gravel_start);
        materials.push(GRAVEL_CHIPS.into());
        let plant_start = mesh.indices.len();
        if plant_verge {
            for metre in start..chunk_end {
                for side in [-1.0_f32, 1.0] {
                    let seed = 27691 + metre * 919 + if side > 0.0 { 553 } else { 0 };
                    if scene_art::hash(seed) < 0.32 {
                        continue;
                    }
                    for i in 0..3 {
                        let seed = seed + 53 * i;
                        let pos = metre as f32 + scene_art::hash(seed + 1);
                        let station = road.survey.station(pos);
                        let edge =
                            station.half_lane_m + if side > 0.0 { station.turnout_m } else { 0.0 };
                        let offset = edge + 0.80 + 1.75 * scene_art::hash(seed + 2);
                        let point = road.point(station, side * offset);
                        let Some(y) = terrain.sample_height(point.x, point.y) else {
                            continue;
                        };
                        let section = STYLE.cross_section(pos, side * offset, edge);
                        let base = Vec3::new(point.x, y - 0.035, point.y) - anchor;
                        let scale = 0.30 + scene_art::hash(seed + 3) * 0.49;
                        if section.drainage > 0.6 && scene_art::hash(seed + 4) > 0.55 {
                            groundcover::fern(
                                &mut mesh,
                                base,
                                scale,
                                scene_art::hash(seed + 5) * std::f32::consts::TAU,
                                seed,
                            );
                        } else {
                            groundcover::grass(&mut mesh, base, scale, false, seed);
                        }
                    }
                }
            }
        }
        if mesh.indices.len() > plant_start {
            scene_art::end_section(&mut mesh, plant_start);
            materials.push(groundcover::MATERIAL.into());
        }
        let id = ROAD_STONE_ID + start / ROAD_CHUNK_M;
        archive.fpm_cache.insert(id, Arc::new(mesh));
        archive.mesh_materials.insert(id, materials);
        map.instances.push(MstInstanceJson {
            matrix_fp: Mat4::from_translation(anchor).to_cols_array_2d(),
            mesh_id: id,
            mesh_name: "Timber Camp Road Aggregate".into(),
            role: "understory".into(),
            world_pos: anchor.to_array(),
            actor_name: String::new(),
            material_overrides: None,
        });
    }
}

pub(super) fn within_fit_bounds(x: f32, z: f32) -> bool {
    road().contains(Vec2::new(x, z))
}

pub(super) fn loose_gravel_at(x: f32, z: f32) -> Option<f32> {
    let p = road().profile(Vec2::new(x, z))?;
    let s = p.station.distance_m;
    let d = p.offset_m;
    if s < 7.0 || p.beyond_end_m > 0.3 {
        return None;
    }
    let (ridge, height) = windrow(p.station, d.signum());
    let packed = (d - traveled_offset(s)).abs() < STYLE.wheel_offset_m + 0.36;
    if packed || height < 0.11 || (d.abs() - ridge).abs() > 0.64 {
        return None;
    }
    Some(0.24 + 0.42 * terrain_detail::deposition(s, d))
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
pub(super) fn review_road_point(station_m: f32, offset_m: f32) -> Vec2 {
    let road = road();
    road.point(road.survey.station(station_m), offset_m)
}

#[cfg(test)]
pub(super) fn review_road_chart(point: Vec2) -> Option<Vec2> {
    road().profile(point).map(|profile| profile.chart().xy())
}

#[cfg(test)]
pub(super) fn review_center_offset(station_m: f32) -> f32 {
    traveled_offset(station_m)
}

#[cfg(test)]
pub(super) fn review_road_length() -> f32 {
    road().survey.length_m()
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
        let mut cell_starts = Vec::new();
        let (vertices, indices) = terrain.build_mesh(1, true, Some(&mut cell_starts));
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
                material_sample(p.x, p.z)[0] < 0.07,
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
            let cell = iz * (terrain.width - 1) + ix;
            let visual_y = indices[cell_starts[cell]..cell_starts[cell + 1]]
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
                material_sample(p.x, p.y)[0] > 0.96,
                "asphalt at {station_m}"
            );
        }
        let mut shallowest_windrow = f32::INFINITY;
        let mut pressed_windrow = f32::NEG_INFINITY;
        for s in [8.0, 10.0, 13.1, 15.7, 20.0] {
            let station = route.survey.station(s);
            let height = |offset| {
                let p = route.point(station, offset);
                let y = terrain.sample_height(p.x, p.y).unwrap();
                let ix = ((p.x - terrain.origin.x) / terrain.step_x).floor() as usize;
                let iz = ((p.y - terrain.origin.z) / terrain.step_z).floor() as usize;
                let cell = iz * (terrain.width - 1) + ix;
                let triangles = &indices[cell_starts[cell]..cell_starts[cell + 1]];
                assert!(
                    triangles.len() > 6,
                    "wheel tracks and shoulders are refined"
                );
                let rendered = triangles
                    .chunks_exact(3)
                    .find_map(|tri| {
                        let corner = |i: usize| Vec3::from_array(vertices[tri[i] as usize].pos);
                        ray_tri_down_xz(p.x, p.y, [corner(0), corner(1), corner(2)])
                    })
                    .unwrap();
                assert!(
                    (rendered - y).abs() < 0.001,
                    "shared road support at {s:.1} m and offset {offset:.2}"
                );
                y
            };
            for side in [-1.0_f32, 1.0] {
                let (ridge, _) = windrow(station, side);
                let tread = height(traveled_offset(s) + side * STYLE.wheel_offset_m);
                let loose_shoulder = height(side * ridge);
                if s == 13.1 {
                    pressed_windrow = pressed_windrow.max(loose_shoulder - tread);
                } else if s == 15.7 && side < 0.0 {
                    assert!(
                        loose_shoulder - tread < 0.16,
                        "the left bank feathers into the verge"
                    );
                } else {
                    shallowest_windrow = shallowest_windrow.min(loose_shoulder - tread);
                }
            }
        }
        assert!(
            shallowest_windrow > 0.16,
            "windrow above the wheel path {shallowest_windrow:.3} m"
        );
        assert!(
            pressed_windrow < shallowest_windrow,
            "the diagonal crossing breaks the ridge"
        );
        let center_section = |s, name| {
            let height = |across| {
                let p = review_road_point(s, review_center_offset(s) + across);
                terrain.sample_height(p.x, p.y).unwrap()
            };
            let wheel = STYLE.wheel_offset_m;
            let left = height(-wheel);
            let right = height(wheel);
            let over_rut_line = |d| {
                let base = left + (right - left) * (0.5 + d / (2.0 * wheel));
                height(d) - base
            };
            let (crest_at, rise) = (-11..=11)
                .map(|i| i as f32 * 0.05)
                .map(|d| (d, over_rut_line(d)))
                .max_by(|l, r| l.1.total_cmp(&r.1))
                .unwrap();
            let middle = over_rut_line(0.0);
            eprintln!(
                "{name} at {s:.1} m: center {middle:+.3} m, peak {rise:+.3} m at {crest_at:+.2} m across the traveled axis"
            );
            (middle, crest_at, rise)
        };
        let (hardpack, _, _) = center_section(9.4, "Hardpack");
        let (_, crest_at, crest) = center_section(11.2, "Gravel crest");
        let (saddle, _, saddle_rise) = center_section(13.1, "Oblique saddle");
        assert!(hardpack.abs() < 0.035, "hardpack is almost flush");
        assert!(crest > 0.11 && crest_at > 0.10, "crest leans into one rut");
        assert!(
            saddle < 0.015 && saddle_rise < 0.055,
            "ruts connect through saddle"
        );

        let station = route.survey.station(10.0);
        let path = |offset| route.point(station, offset);
        let (ridge, _) = windrow(station, 1.0);
        let inner_wheel = path(traveled_offset(10.0) + STYLE.wheel_offset_m);
        let outer_wheel = path(ridge);
        assert!(loose_gravel_at(inner_wheel.x, inner_wheel.y).is_none());
        assert!(loose_gravel_at(outer_wheel.x, outer_wheel.y).is_some());
        assert!(
            terrain.sample_height(outer_wheel.x, outer_wheel.y).unwrap()
                - terrain.sample_height(inner_wheel.x, inner_wheel.y).unwrap()
                > 0.16
        );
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
