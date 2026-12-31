// SPDX-License-Identifier: MPL-2.0
//! Dense, irregular pockets of understory along the dry escarpment and riverbank.

use bevy_math::{Vec2, Vec3};

use super::{
    FloraAnchors, IslandGeometry, IslandVertex, IslandWorld, Rng, distance_to_polyline_xz, fbm2,
    hash_2d, hash_to_unit,
};
use crate::fernbank_island::types::{MAT_FOLIAGE_PALM, MAT_WILDFLOWER};

const CELL_M: f32 = 7.5;

/// Continuous gaps in the grasses leave room for broadleaf vegetation and bare soil.
pub(super) fn habitat(xz: Vec2) -> Option<f32> {
    if !(26.0..=112.0).contains(&xz.x) || !(-130.0..=17.0).contains(&xz.y) {
        return None;
    }
    Some(fbm2(xz * 0.078 + Vec2::new(-4.7, 8.2), 3))
}

pub(super) fn plant_understory(
    world: &IslandWorld,
    geometry: &mut IslandGeometry,
    anchors: &mut FloraAnchors,
) {
    let mut occupied = Vec::<Vec2>::new();
    let mut rng = Rng::new(world.seed ^ 0x83a2_665e_7407_31b5);
    for z in -17..=2 {
        let mut fern_budget = 8;
        let mut flower_budget = 16;
        let rotation = (hash_2d(7, z, world.seed) % 11) as i32;
        for column in 0..11 {
            let x = 4 + (column + rotation) % 11;
            let hash = hash_2d(x, z, world.seed ^ 0x9146);
            let center = Vec2::new(
                x as f32 + hash_to_unit(hash),
                z as f32 + hash_to_unit(hash.rotate_right(25)),
            ) * CELL_M;
            let Some(patch) = habitat(center) else {
                continue;
            };
            // Colonies have distinct centers and thinning, irregular margins.
            let kind = hash_to_unit(hash.rotate_right(13));
            if patch < 0.42 || (patch > 0.59 && kind < 0.42) {
                continue;
            }
            let fern = kind < 0.72;
            let candidates = if fern { 5 } else { 9 };
            let radius = rng.range(1.4, 3.6);
            for birth in 0..candidates {
                if (fern && fern_budget == 0) || (!fern && flower_budget == 0) {
                    break;
                }
                let angle = rng.range(0.0, std::f32::consts::TAU);
                let radial = rng.range(0.1_f32, 1.0).sqrt() * radius;
                let point = center + Vec2::new(angle.cos(), angle.sin()) * radial;
                let minimum_gap: f32 = if fern { 0.66 } else { 0.31 };
                if habitat(point).is_none()
                    || occupied
                        .iter()
                        .any(|other| other.distance_squared(point) < minimum_gap.powi(2))
                    || world.is_on_road(point.x, point.y)
                    || world.on_habitat_trail(point, if fern { 1.1 } else { 0.65 })
                {
                    continue;
                }
                let river_dist = distance_to_polyline_xz(world.river_spline(), point);
                let y = world.terrain_height(point.x, point.y);
                if river_dist < 9.5
                    || !(2.65..=39.0).contains(&y)
                    || world.terrain_normal(point.x, point.y).y < 0.72
                {
                    continue;
                }
                let root = Vec3::new(point.x, y - 0.025, point.y);
                let start = geometry.solid_vertices.len();
                if fern {
                    fern_budget -= 1;
                    let size = rng.range(0.55, 1.35);
                    draw_fern(geometry, root, size, &mut rng);
                } else {
                    flower_budget -= 1;
                    let color = if birth % 4 == 0 {
                        [220, 193, 79, 255]
                    } else if kind > 0.9 {
                        [221, 218, 175, 255]
                    } else {
                        [185, 133, 202, 255]
                    };
                    draw_flower(geometry, root, rng.range(0.34, 0.83), angle, color);
                }
                anchors.record(geometry, start, point, y);
                occupied.push(point);
            }
        }
    }
}

fn leaf(
    geometry: &mut IslandGeometry,
    [root, left, tip, right]: [Vec3; 4],
    color: [u8; 4],
    material: u32,
) {
    let normal = (left - root).cross(tip - root).normalize_or(Vec3::Y);
    let start = geometry.solid_vertices.len() as u32;
    for (index, position) in [root, left, tip, right].into_iter().enumerate() {
        let position_uv = [
            Vec2::new(0.5, 0.0),
            Vec2::new(0.0, 0.36),
            Vec2::new(0.5, 1.0),
            Vec2::new(1.0, 0.36),
        ][index];
        geometry.solid_vertices.push(IslandVertex::new(
            position,
            normal,
            material,
            position_uv,
            0.17,
            0.80 + 0.06 * index as f32,
            color,
        ));
    }
    geometry.solid_indices.extend_from_slice(&[
        start,
        start + 1,
        start + 2,
        start,
        start + 2,
        start + 3,
        start + 2,
        start + 1,
        start,
        start + 3,
        start + 2,
        start,
    ]);
}

fn draw_fern(geometry: &mut IslandGeometry, center: Vec3, size: f32, rng: &mut Rng) {
    let yaw = rng.range(0.0, std::f32::consts::TAU);
    let shade = rng.range(136.0, 193.0) as u8;
    for frond in 0..6 {
        let angle = yaw + frond as f32 * 1.0472 + rng.range(-0.16, 0.16);
        let axis = Vec3::new(angle.cos(), 0.0, angle.sin());
        let cross = Vec3::Y.cross(axis);
        let spread = rng.range(0.57, 0.99) * size;
        let rise = rng.range(0.52, 0.86) * size;
        let stem =
            |t: f32| center + axis * (t * spread) + Vec3::Y * (rise * (2.4 * t - 1.76 * t * t));
        let mid = stem(0.51);
        leaf(
            geometry,
            [
                stem(0.0),
                mid - cross * (0.009 * size),
                stem(1.0),
                mid + cross * (0.009 * size),
            ],
            [shade, 208, 107, 255],
            MAT_FOLIAGE_PALM,
        );
        for pinna in 0..7 {
            let t = 0.21 + pinna as f32 * 0.103;
            let p = stem(t);
            let fan = (std::f32::consts::PI * t).sin() * (1.12 - t * 0.57);
            for side in [-1.0, 1.0] {
                let tip = p
                    + cross * (side * 0.25 * size * fan)
                    + axis * (0.13 * size * fan)
                    + Vec3::Y * (0.028 * size);
                let centerline = p.lerp(tip, 0.42);
                let width = axis * (0.043 * size * fan);
                leaf(
                    geometry,
                    [
                        p,
                        centerline + width,
                        tip,
                        centerline - width + Vec3::Y * 0.017,
                    ],
                    [shade, 225, 132, 255],
                    MAT_FOLIAGE_PALM,
                );
            }
        }
    }
}

fn draw_flower(geometry: &mut IslandGeometry, root: Vec3, height: f32, angle: f32, color: [u8; 4]) {
    let axis = Vec3::new(angle.cos(), 0.0, angle.sin());
    let side = Vec3::Y.cross(axis);
    let crown = root + Vec3::Y * height + axis * (0.13 * height);
    let mid = root.lerp(crown, 0.54);
    let stem_color = [96, 166, 84, 255];
    leaf(
        geometry,
        [root, mid + side * 0.010, crown, mid - side * 0.011],
        stem_color,
        MAT_WILDFLOWER,
    );
    for sign in [-1.0, 1.0] {
        let p = root.lerp(crown, 0.30 + 0.14 * sign);
        let tip = p + side * (sign * height * 0.30) + Vec3::Y * (height * 0.20);
        let leaf_mid = p.lerp(tip, 0.46);
        leaf(
            geometry,
            [
                p,
                leaf_mid - axis * (height * 0.072),
                tip,
                leaf_mid + axis * (height * 0.064),
            ],
            stem_color,
            MAT_WILDFLOWER,
        );
    }
    let cup = crown + Vec3::Y * 0.016;
    let radius = height * 0.14;
    for petal in 0..5 {
        let angle = angle + petal as f32 * std::f32::consts::TAU / 5.0;
        let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
        let cross = Vec3::Y.cross(radial) * radius * 0.38;
        let p = cup + radial * 0.49 * radius;
        leaf(
            geometry,
            [
                cup,
                p + cross,
                cup + radial * radius + Vec3::Y * 0.028,
                p - cross,
            ],
            color,
            MAT_WILDFLOWER,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_island::types::ISLAND_SEED;

    #[test]
    fn hillside_understory_has_ferns_and_blooms_with_a_bounded_mesh() {
        let world = IslandWorld::new(ISLAND_SEED).with_habitat_trail().unwrap();
        let mut geometry = IslandGeometry::default();
        plant_understory(&world, &mut geometry, &mut FloraAnchors::default());
        let ferns = geometry
            .solid_vertices
            .iter()
            .filter(|v| v.material_id == MAT_FOLIAGE_PALM)
            .count();
        let flowers = geometry
            .solid_vertices
            .iter()
            .filter(|v| v.material_id == MAT_WILDFLOWER)
            .count();
        assert!(
            ferns > 3_000 && flowers > 800,
            "{ferns} fern vertices and {flowers} flower vertices"
        );
        assert!(geometry.solid_indices.len() / 3 <= 74_000);
        assert!(
            geometry
                .solid_vertices
                .iter()
                .all(|v| v.position.iter().all(|channel| channel.is_finite()))
        );
    }
}
