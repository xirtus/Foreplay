// SPDX-License-Identifier: MPL-2.0

//! Original Surf Cove foredunes, grass clumps and salt-pruned scrub.

// The eelgrass meadow lives in a sibling file and appends to the same
// instanced grass upload with a negative species-tagged `tint_seed`.
#[path = "shore_eelgrass.rs"]
mod eelgrass;

use std::f32::consts::TAU;
use std::sync::OnceLock;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_flora::{grow, species::PINE};

use super::pcg_flora::GrassInstance;
use super::rocky_shore_sim::bed_height;
use super::types::{IslandVertex, MAT_FOLIAGE_PINE, SURF_COVE_POS};

const COAST_WOOD: u32 = 24;

const CAMPS: [Vec2; 3] = [
    Vec2::new(11.8, 5.3),
    Vec2::new(-9.7, 6.45),
    Vec2::new(-1.0, 2.9),
];

pub(super) fn terrain_height(x: f32, z: f32) -> f32 {
    let beach = bed_height(x, z);
    if z <= 5.5 {
        return beach;
    }
    let point = Vec2::new(x, z);
    let center = 9.1 + 1.1 * (x * 0.20).sin();
    let foredune = 1.42 * (-((z - center) / 4.1).powi(2)).exp();
    let backdune = 2.00 * (-((z - 20.8 - 2.0 * (x * 0.11).sin()) / 9.7).powi(2)).exp();
    let ripple = 0.55 + 0.27 * (x * 0.28 + z * 0.13).cos() + 0.13 * (x * 0.67 - z * 0.42).sin();
    let dune = 0.72 + (foredune + backdune) * ripple * (1.0 - smoothstep(28.0, 75.0, x.abs()));
    let camp_distance = CAMPS
        .iter()
        .map(|anchor| point.distance_squared(*anchor))
        .fold(f32::INFINITY, f32::min)
        .sqrt();
    let transition = smoothstep(5.5, 8.8, z);
    // The terrain falls back to a low bluff instead of continuing the
    // beach's constant slope all the way to the far plane. Keep the first
    // upland camp seated on the same uncontoured fixture as the beach.
    let near_camp = 1.0 - smoothstep(1.1, 2.9, camp_distance);
    let target = dune + (beach - dune) * near_camp;
    beach + (target - beach) * transition
}

/// Every instanced shoot for Surf Cove: the land meadow first, then the
/// submerged eelgrass meadow tagged with a negative `tint_seed`.
pub(super) fn grass() -> Vec<GrassInstance> {
    let mut instances = meadow_grass();
    instances.extend(eelgrass::eelgrass_instances());
    instances
}

/// Land foredune meadow only (all tint seeds stay positive, all roots dry).
fn meadow_grass() -> Vec<GrassInstance> {
    let mut instances = Vec::with_capacity(3600);
    let step = 0.45;
    for row in 0..63 {
        for column in -50..50 {
            let seed = cell_hash(column, row, 0x945b_3e17);
            let p = Vec2::new(
                (column as f32 + 0.12 + 0.76 * uniform(seed)) * step,
                6.25 + (row as f32 + 0.12 + 0.76 * uniform(seed.rotate_left(9))) * step,
            );
            if camp_clearance(p) < 2.10 {
                continue;
            }
            let along_path = (p.x - (1.45 * (p.y * 0.25).sin() - 0.35)).abs();
            let clusters = value_noise(p * 0.44, 0xefc4_2141);
            let floor = terrain_height(p.x, p.y);
            let density = smoothstep(0.87, 1.58, floor)
                * smoothstep(0.85, 1.85, along_path)
                * (0.34 + 0.64 * smoothstep(0.20, 0.74, clusters));
            if uniform(seed.rotate_left(19)) > density {
                continue;
            }
            let h = 0.12;
            let slope_x = (terrain_height(p.x + h, p.y) - terrain_height(p.x - h, p.y)) / (2.0 * h);
            let slope_z = (terrain_height(p.x, p.y + h) - terrain_height(p.x, p.y - h)) / (2.0 * h);
            let size = 0.37 + 0.48 * uniform(seed.rotate_left(27));
            let root = Vec3::new(p.x, floor - 0.025, p.y) + SURF_COVE_POS;
            instances.push(GrassInstance {
                root_pos: root.to_array(),
                scale: size,
                yaw_rad: TAU * uniform(seed.rotate_left(15)),
                tint_seed: (clusters * 0.44 + 0.56 * uniform(seed.rotate_left(5))).clamp(0.0, 1.0),
                slope_x,
                slope_z,
            });
        }
    }
    instances
}

pub(super) fn append_dressing(vertices: &mut Vec<IslandVertex>, indices: &mut Vec<u32>) {
    static DRESSING: OnceLock<(Vec<IslandVertex>, Vec<u32>)> = OnceLock::new();
    let (grown, topology) = DRESSING.get_or_init(|| {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        build_dressing(&mut vertices, &mut indices);
        (vertices, indices)
    });
    let base = vertices.len() as u32;
    vertices.extend_from_slice(grown);
    indices.extend(topology.iter().map(|index| base + index));
}

fn build_dressing(vertices: &mut Vec<IslandVertex>, indices: &mut Vec<u32>) {
    for (i, (x, z, height)) in [
        (-17.4, 12.8, 3.6),
        (-14.9, 16.3, 5.1),
        (-11.8, 20.6, 4.6),
        (-7.0, 25.4, 3.7),
        (6.4, 25.2, 4.6),
        (13.1, 19.8, 5.5),
        (17.9, 14.6, 4.1),
        (20.6, 17.3, 3.7),
    ]
    .into_iter()
    .enumerate()
    {
        coastal_pine(ground(x, z), height, i as u32, vertices, indices);
    }

    for row in 0..8 {
        for column in -8..9 {
            let seed = cell_hash(column, row, 0xe481_a521);
            let x = (column as f32 + uniform(seed) * 0.64) * 2.45;
            let z = 8.8 + (row as f32 + uniform(seed.rotate_left(13)) * 0.64) * 2.45;
            if x.abs() < 2.8 || camp_clearance(Vec2::new(x, z)) < 2.65 {
                continue;
            }
            let patch = value_noise(Vec2::new(x, z) * 0.24, 0xed11_e315);
            if uniform(seed.rotate_left(23)) < 0.60 - patch * 0.40 {
                continue;
            }
            let size = 0.30 + 0.37 * uniform(seed.rotate_left(6));
            scrub(ground(x, z), size, seed, vertices, indices);
        }
    }

    for (x, z, yaw, length) in [(-6.7, 5.80, 0.26_f32, 1.7), (7.9, 6.85, -0.45, 2.3)] {
        let root = ground(x, z) + Vec3::Y * 0.07;
        let axis = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        append_branch(
            &[
                (root - axis * 0.50 * length, 0.077),
                (root - axis * 0.05 * length + Vec3::Y * 0.18, 0.093),
                (root + axis * 0.51 * length + Vec3::Y * 0.085, 0.041),
            ],
            [207, 205, 189, 255],
            vertices,
            indices,
        );
        let fork = root + axis * 0.14 * length + Vec3::Y * 0.15;
        let side = Vec3::new(-axis.z, 0.0, axis.x);
        append_branch(
            &[
                (fork, 0.057),
                (fork + axis * 0.32 + side * 0.24 + Vec3::Y * 0.15, 0.031),
                (fork + axis * 0.59 + side * 0.30 + Vec3::Y * 0.22, 0.015),
            ],
            [207, 205, 189, 255],
            vertices,
            indices,
        );
    }
}

fn coastal_pine(
    root: Vec3,
    height: f32,
    seed: u32,
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) {
    // Bake the native Flora conifer's woody scaffold and ranked foliage in
    // the Island's opaque mesh. This ride view shares the same shadow pass.
    let mut coastal = PINE;
    coastal.height = (height * 0.96, height);
    coastal.crown_base = 0.37;
    coastal.crown_radius = 0.26;
    coastal.droop = 0.22;
    coastal.leaf_density = 21.0;
    coastal.leaf_len = 0.23;
    let pine = grow::grow(&coastal, 0xa934_12b7 + u64::from(seed) * 721);
    let rotation = Quat::from_rotation_y(seed as f32 * 2.39);
    let drift = Vec3::new(0.38, 0.0, 0.23);
    let position = |p: Vec3| {
        let high = (p.y / pine.height).max(0.0);
        root + rotation * p + drift * (pine.height * high * high)
    };

    let base = vertices.len() as u32;
    for bark in &pine.bark {
        let local = Vec3::from_array(bark.pos);
        let normal = unpack_normal(bark.normal);
        let around = normal.z.atan2(normal.x) / TAU;
        let ao = (bark.wind & 255) as f32 / 255.0;
        vertices.push(IslandVertex::new(
            position(local),
            rotation * normal,
            COAST_WOOD,
            Vec2::new(around, local.y),
            0.0,
            ao.max(0.36),
            [166, 153, 135, 255],
        ));
    }
    indices.extend(
        pine.bark_index[..pine.bark_counts[0] as usize]
            .iter()
            .map(|i| base + *i),
    );

    let keep = pine.leaves.len().min(2000);
    let spread = (pine.leaves.len() as f32 / keep.max(1) as f32)
        .sqrt()
        .clamp(1.0, 2.4);
    for leaf in pine.leaves.iter().take(keep) {
        let base = position(Vec3::from_array(leaf.pos));
        let axis = rotation * unpack_normal(leaf.axis);
        let normal = rotation * unpack_normal(leaf.normal);
        let across = normal.cross(axis).normalize_or(Vec3::X);
        let ao = ((leaf.rank_ao >> 16) & 255) as f32 / 255.0;
        let tint = (leaf.rank_ao >> 24) as u8;
        let green = 144 + tint / 3;
        let tint = [green - 16, green, green - 30, 255];
        let size = leaf.size * spread;
        for sway in [-0.32, 0.0, 0.42] {
            let direction = (axis + across * sway).normalize();
            let tip = base + (direction - Vec3::Y * 0.09) * size;
            let shape = (across + normal * sway) * (0.115 * size);
            let shoulder = base + direction * (size * 0.24);
            let first = vertices.len() as u32;
            for (p, x, y) in [
                (base, 0.5, 0.0),
                (shoulder + shape, 0.0, 0.24),
                (tip, 0.5, 1.0),
                (shoulder - shape, 1.0, 0.24),
            ] {
                vertices.push(IslandVertex::new(
                    p,
                    normal,
                    MAT_FOLIAGE_PINE,
                    Vec2::new(x, y),
                    0.0,
                    ao.max(0.28),
                    tint,
                ));
            }
            indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
        }
    }
}

fn unpack_normal(packed: u32) -> Vec3 {
    let x = (packed as i16 as f32 / 32767.0).max(-1.0);
    let z = ((packed >> 16) as i16 as f32 / 32767.0).max(-1.0);
    let y = 1.0 - x.abs() - z.abs();
    let normal = if y >= 0.0 {
        Vec3::new(x, y, z)
    } else {
        Vec3::new((1.0 - z.abs()).copysign(x), y, (1.0 - x.abs()).copysign(z))
    };
    normal.normalize_or(Vec3::Y)
}

fn scrub(
    root: Vec3,
    size: f32,
    seed: u32,
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) {
    for n in 0..4 {
        let yaw = uniform(seed.rotate_left(n * 5)) * TAU;
        let side = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let drift = Vec3::new(0.34, 0.0, 0.49) * size;
        let elbow = root + side * size * 0.32 + Vec3::Y * size * 0.32;
        let tip = root + drift + side * size * 0.64 + Vec3::Y * size * (0.65 + 0.10 * n as f32);
        append_branch(
            &[
                (root - Vec3::Y * 0.06, 0.040 * size),
                (elbow, 0.025 * size),
                (tip, 0.010 * size),
            ],
            [170, 145, 113, 255],
            vertices,
            indices,
        );
        append_foliage(
            tip,
            side,
            Vec3::new(0.56, 0.25, 0.39) * size,
            seed.wrapping_add(n),
            vertices,
            indices,
        );
    }
}

fn append_branch(
    spine: &[(Vec3, f32)],
    color: [u8; 4],
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) {
    const SIDES: usize = 7;
    let base = vertices.len() as u32;
    for (row, &(center, radius)) in spine.iter().enumerate() {
        let direction =
            (spine[(row + 1).min(spine.len() - 1)].0 - spine[row.saturating_sub(1)].0).normalize();
        let right = Vec3::new(-direction.z, 0.0, direction.x)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let up = direction.cross(right);
        for column in 0..SIDES {
            let fraction = column as f32 / SIDES as f32;
            let phase = TAU * fraction;
            let normal = right * phase.cos() + up * phase.sin();
            vertices.push(IslandVertex::new(
                center + normal * radius,
                normal,
                COAST_WOOD,
                Vec2::new(fraction, row as f32),
                0.0,
                0.93,
                color,
            ));
        }
    }
    append_rings(base, spine.len(), SIDES, indices);
}

fn append_foliage(
    center: Vec3,
    forward: Vec3,
    radii: Vec3,
    seed: u32,
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) {
    const SIDES: usize = 9;
    let across = Vec3::Y.cross(forward);
    let base = vertices.len() as u32;
    for (row, (y, width)) in [
        (-0.78, 0.23),
        (-0.37, 0.84),
        (0.27, 1.0),
        (0.76, 0.51),
        (0.93, 0.15),
    ]
    .into_iter()
    .enumerate()
    {
        for i in 0..SIDES {
            let angle = TAU * (i as f32 / SIDES as f32 + 0.037 * row as f32);
            let height = y * radii.y;
            let irregular = 0.76 + 0.40 * uniform(cell_hash(i as i32, row as i32, seed));
            let radial = forward * angle.cos() * radii.x + across * angle.sin() * radii.z;
            let position = center + Vec3::Y * height + radial * (width * irregular);
            let right = forward * (angle.cos() / radii.x) + across * (angle.sin() / radii.z);
            let normal = (right * width + Vec3::Y * (y / radii.y)).normalize();
            let tint = (207.0 + 35.0 * irregular) as u8;
            vertices.push(IslandVertex::new(
                position,
                normal,
                MAT_FOLIAGE_PINE,
                Vec2::new(angle / TAU, (y + 1.0) * 0.5),
                0.0,
                (0.81 + 0.17 * y).clamp(0.59, 1.0),
                [tint - 11, tint, tint - 14, 255],
            ));
        }
    }
    append_rings(base, 5, SIDES, indices);
}

fn append_rings(base: u32, rows: usize, sides: usize, indices: &mut Vec<u32>) {
    for row in 0..rows - 1 {
        for i in 0..sides {
            let a = base + (row * sides + i) as u32;
            let b = base + (row * sides + (i + 1) % sides) as u32;
            let c = a + sides as u32;
            let d = b + sides as u32;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
}

fn ground(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, terrain_height(x, z), z) + SURF_COVE_POS
}

fn camp_clearance(point: Vec2) -> f32 {
    CAMPS
        .iter()
        .map(|camp| point.distance_squared(*camp))
        .fold(f32::INFINITY, f32::min)
        .sqrt()
}

fn value_noise(point: Vec2, seed: u32) -> f32 {
    let cell = point.floor();
    let f = point - cell;
    let f = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (cell.x as i32, cell.y as i32);
    let a = uniform(cell_hash(x, y, seed));
    let b = uniform(cell_hash(x + 1, y, seed));
    let c = uniform(cell_hash(x, y + 1, seed));
    let d = uniform(cell_hash(x + 1, y + 1, seed));
    (a + (b - a) * f.x) * (1.0 - f.y) + (c + (d - c) * f.x) * f.y
}

fn cell_hash(x: i32, z: i32, salt: u32) -> u32 {
    let mut n = (x as u32).wrapping_mul(0x9e37_79b1) ^ (z as u32).wrapping_mul(0x85eb_ca77) ^ salt;
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb_352d);
    n ^= n >> 15;
    n.wrapping_mul(0x846c_a68b) ^ (n >> 16)
}

fn uniform(seed: u32) -> f32 {
    (seed >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn smoothstep(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vegetation_respects_the_camps_and_neptune_beach_profile() {
        for x in -24..=24 {
            for z in -24..=5 {
                assert_eq!(
                    terrain_height(x as f32, z as f32),
                    bed_height(x as f32, z as f32)
                );
            }
            assert_eq!(terrain_height(x as f32, 5.5), bed_height(x as f32, 5.5));
            assert!(terrain_height(x as f32, 120.0) < 1.0);
        }
        let meadow = meadow_grass();
        assert!(
            (2000..=5000).contains(&meadow.len()),
            "{}",
            meadow.len()
        );
        for tuft in &meadow {
            let p = Vec3::from_array(tuft.root_pos) - SURF_COVE_POS;
            assert!(p.z > 5.5);
            assert!(tuft.tint_seed >= 0.0);
            assert!(camp_clearance(Vec2::new(p.x, p.z)) > 2.09);
            assert!((terrain_height(p.x, p.z) - p.y - 0.025).abs() < 0.001);
        }
        let all = grass();
        assert!(all.len() > meadow.len());
        assert_eq!(
            all.iter().filter(|tuft| tuft.tint_seed > 0.0).count(),
            meadow.len()
        );
        assert!(all.iter().any(|tuft| tuft.tint_seed < 0.0));

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        append_dressing(&mut vertices, &mut indices);
        assert!(vertices.len() > 4000 && indices.len() % 3 == 0);
        assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
        assert!(vertices.iter().all(|v| {
            v.position[2] > SURF_COVE_POS.z + 5.15 && Vec3::from_array(v.normal).is_normalized()
        }));
    }
}
