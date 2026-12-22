// SPDX-License-Identifier: MPL-2.0
//! Render-only understory along the Timber Camp shore and cabin approach.

use super::scene_art::{
    empty_mesh, end_section, hash, insert_material_texture, material, surface_noise,
};
use super::{
    Heightfield, MstInstanceJson, MstMapJson, OxideArchive, ParsedFpmMesh, mrsdaisy_road,
    threadline_art,
};
use bevy_math::{Mat4, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::biome_patch::{PatchConfig, PatchSite, PatchSpecies};
use std::{f32::consts::TAU, sync::Arc};

pub(super) const ID: u32 = 0x4f57_0000;
pub(super) const MATERIAL: &str = "Oxide Camp Forest Understory";
const BLADES: &str = "generated/oxide/understory";
const LITTER: &str = "Oxide Camp Forest Litter";
const LITTER_COLOR: &str = "generated/oxide/forest-litter";

fn path_distance(p: Vec2) -> f32 {
    let start = Vec2::new(10.8, 118.5);
    let path = Vec2::new(28.0, 102.0) - start;
    let t = ((p - start).dot(path) / path.length_squared()).clamp(0.0, 1.0);
    (p - start - t * path).length()
}

pub(super) fn dress(archive: &mut OxideArchive, map: &mut MstMapJson, terrain: &Heightfield) {
    let mut mesh = empty_mesh();
    let anchor = Vec3::new(23.5, 0.0, 112.0);
    let center = Vec2::new(anchor.x, anchor.z);
    let extent = Vec2::new(46.0, 33.0);
    let mut canopy = Vec::new();
    let mut activity = Vec::new();
    for instance in &map.instances {
        let pos = Vec3::from_array(instance.world_pos).xz();
        if ((pos - center).abs() - extent - Vec2::splat(8.0)).max_element() > 0.0 {
            continue;
        }
        match instance.role.as_str() {
            "tree" if !instance.mesh_name.to_ascii_lowercase().ends_with("_log") => {
                canopy.push(pos)
            }
            "campfire" | "farm" | "chest" | "station" => activity.push(pos),
            _ => {}
        }
    }
    let settings = PatchConfig {
        min: center - extent,
        max: center + extent,
        spacing: 0.59,
        wavelength: 5.8,
        min_normal_y: 0.74,
        seed: 0x0a1de179,
        root_limit: 4500,
        children_per_root: 0,
    };
    let palette = [
        PatchSpecies {
            assembly: "grass",
            radius: 0.14,
            weight: 1.0,
            preferred_density: 0.56,
        },
        PatchSpecies {
            assembly: "sword-fern",
            radius: 0.38,
            weight: 0.18,
            preferred_density: 0.86,
        },
    ];
    let sample = |x, z| {
        let p = Vec2::new(x, z);
        if mrsdaisy_road::material_sample(x, z)[1] > 0.28 {
            return None;
        }
        let edge = (1.0 - ((p - center) / extent).length()) * extent.y;
        let house_center = Vec2::new(17.1, 119.5);
        let house = ((p - house_center).abs() - Vec2::new(6.1, 5.7)).max_element();
        let trail = path_distance(p) - 1.00;
        let work_space = activity
            .iter()
            .map(|&point| p.distance(point) - 1.55)
            .fold(f32::INFINITY, f32::min);
        let clearance = edge.min(house).min(trail).min(work_space);
        if clearance <= 0.0 {
            return None;
        }
        let height = terrain.sample_height(x, z)?;
        let slope_x = (terrain.sample_height(x + 0.48, z)? - height) / 0.48;
        let slope_z = (terrain.sample_height(x, z + 0.48)? - height) / 0.48;
        let bank_height = height - map.water_level_y;
        let water_margin = ((bank_height - 0.17) / 0.4).clamp(0.0, 1.0);
        let damp_swale = (1.0 - (bank_height - 1.03).abs() / 1.25).max(0.0);
        let woodland_edge = canopy
            .iter()
            .map(|&point| p.distance_squared(point))
            .fold(f32::INFINITY, f32::min)
            .sqrt();
        let under_trees = (1.0 - (woodland_edge - 3.7).abs() / 5.5).max(0.0);
        let open_ground = surface_noise(p * 0.026, 9, 13);
        let habitat =
            (0.32 + open_ground * 0.40 + (under_trees * 0.49).max(damp_swale * 0.51)).min(1.0);
        Some(PatchSite {
            height,
            normal: Vec3::new(-slope_x, 1.0, -slope_z),
            clearance,
            suitability: water_margin * habitat,
        })
    };
    let Ok(plants) = settings.scatter(&palette, &[], sample) else {
        return;
    };
    for plant in plants {
        let placement = plant.placement;
        let p = placement.point;
        let seed = (p.seed ^ (p.seed >> 32)) as u32;
        let base = p.position - anchor - Vec3::Y * 0.050;
        let shore = p.position.y < map.water_level_y + 1.15;
        if placement.assembly_id == "sword-fern" && !shore {
            fern(&mut mesh, base, p.scale.x, p.rotation_yaw, seed);
        } else {
            let edge = path_distance(p.position.xz());
            let scale = p.scale.x * ((edge - 0.92) / 1.85).clamp(0.21, 1.0);
            grass(&mut mesh, base, scale, shore, seed);
        }
    }
    if mesh.indices.is_empty() {
        return;
    }
    end_section(&mut mesh, 0);
    let mut grass = material(BLADES, 0.84, false);
    grass.two_sided = true;
    archive.materials.insert(MATERIAL.to_owned(), grass);
    insert_material_texture(
        &mut archive.generated_textures,
        BLADES,
        true,
        128,
        |u, v| {
            let p = Vec2::new(u, v);
            let fiber = surface_noise(p, 57, 9);
            let hue = surface_noise(p, 11, 3);
            let light = 0.44 + 0.54 * v + 0.12 * fiber;
            let dry_tip = ((v - 0.64) * 2.6).max(0.0) * ((hue - 0.54) * 2.2).max(0.0);
            [
                ((62.0 + 40.0 * hue) * light + 36.0 * dry_tip) as u8,
                ((83.0 + 34.0 * hue) * light + 12.0 * dry_tip) as u8,
                ((38.0 + 16.0 * hue) * light + 12.0 * dry_tip) as u8,
                255,
            ]
        },
    );
    let litter_start = mesh.indices.len();
    dress_litter(&mut mesh, anchor, terrain, map.water_level_y, &canopy);
    let mut materials = vec![MATERIAL.into()];
    if mesh.indices.len() > litter_start {
        end_section(&mut mesh, litter_start);
        archive
            .materials
            .insert(LITTER.into(), material(LITTER_COLOR, 0.94, false));
        insert_material_texture(
            &mut archive.generated_textures,
            LITTER_COLOR,
            true,
            128,
            |u, v| {
                let color = surface_noise(Vec2::new(u, v), 5, 13);
                let fiber = surface_noise(Vec2::new(u, v), 53, 19);
                let veins = (TAU * (v * 8.0 - u * 3.0 + color * 0.37))
                    .cos()
                    .max(0.0)
                    .powi(7);
                [
                    (55.0 + color * 36.0 + fiber * 28.0 + veins * 10.0) as u8,
                    (40.0 + color * 33.0 + fiber * 18.0 + veins * 7.0) as u8,
                    (25.0 + color * 25.0 + fiber * 14.0 + veins * 5.0) as u8,
                    255,
                ]
            },
        );
        materials.push(LITTER.into());
    }
    let stone_start = mesh.indices.len();
    threadline_art::trail_stones(&mut mesh, anchor, terrain);
    if mesh.indices.len() > stone_start {
        end_section(&mut mesh, stone_start);
        materials.push(threadline_art::STONE.into());
    }
    archive.fpm_cache.insert(ID, Arc::new(mesh));
    archive.mesh_materials.insert(ID, materials);
    map.instances.push(MstInstanceJson {
        matrix_fp: Mat4::from_translation(anchor).to_cols_array_2d(),
        mesh_id: ID,
        mesh_name: MATERIAL.into(),
        role: "understory".into(),
        world_pos: anchor.to_array(),
        actor_name: String::new(),
        material_overrides: None,
    });
}

fn dress_litter(
    mesh: &mut ParsedFpmMesh,
    anchor: Vec3,
    terrain: &Heightfield,
    water_level: f32,
    canopy: &[Vec2],
) {
    let cabin = Vec2::new(17.1, 119.5);
    for row in 0..66 {
        for col in 0..71 {
            let seed = (row * 71 + col) as u32 * 13 + 0x3789;
            let p = Vec2::new(
                2.2 + (col as f32 + hash(seed)) * 0.40,
                101.0 + (row as f32 + hash(seed + 1)) * 0.40,
            );
            let inside_cabin = ((p - cabin).abs() - Vec2::new(6.3, 5.7)).max_element() < 0.0;
            let trail = (path_distance(p) * 0.5).clamp(0.28, 1.0);
            let layer = surface_noise(p * 0.053, 11, 9);
            let crowns = canopy
                .iter()
                .map(|tree| p.distance_squared(*tree))
                .fold(f32::INFINITY, f32::min);
            let under_crown = (1.0 - crowns / 36.0).max(0.0);
            if inside_cabin || hash(seed + 2) > trail * (0.22 + layer * 0.32 + under_crown * 0.26) {
                continue;
            }
            let at = |p: Vec2| terrain.sample_height(p.x, p.y);
            let Some(y) = at(p) else { continue };
            if y < water_level + 0.34 {
                continue;
            }
            let (Some(hx), Some(hz)) = (at(p + Vec2::X * 0.12), at(p + Vec2::Y * 0.12)) else {
                continue;
            };
            if (hx - y).hypot(hz - y) > 0.086 {
                continue;
            }
            let normal = Vec3::new((y - hx) / 0.12, 1.0, (y - hz) / 0.12).normalize();
            let angle = TAU * hash(seed + 3);
            let forward = Vec2::new(angle.cos(), angle.sin());
            let side = forward.perp();
            let half_length = 0.041 + 0.083 * hash(seed + 4);
            let half_width = half_length * (0.14 + 0.35 * hash(seed + 5));
            let bend = (hash(seed + 6) - 0.5) * 0.69;
            let tint = hash(seed + 7);
            let first = mesh.positions.len() as u32;
            for (along, across, rise) in [
                (-1.0, 0.0, 0.0),
                (-0.37, -0.68, 0.10),
                (0.29, -1.0, 0.15),
                (1.0, bend, 0.16),
                (0.34, 0.71, 0.05),
                (-0.49, 0.58, 0.06),
                (0.05, bend * 0.35, 0.29),
            ] {
                let d = side * (across * half_width) + forward * (along * half_length);
                let q = p + d;
                let floor = y + ((hx - y) * d.x + (hz - y) * d.y) / 0.12;
                let lift = 0.015 + rise * half_length * 0.26;
                mesh.positions
                    .push((Vec3::new(q.x, floor + lift, q.y) - anchor).to_array());
                mesh.normals.push(normal.to_array());
                mesh.uvs.push([tint + across * 0.10, (along + 1.0) * 0.5]);
            }
            for i in 0..6 {
                mesh.indices
                    .extend([first + i, first + 6, first + (i + 1) % 6]);
            }
        }
    }
}

pub(super) fn grass(mesh: &mut ParsedFpmMesh, base: Vec3, scale: f32, shore: bool, seed: u32) {
    for blade in 0..if shore { 8u32 } else { 6u32 } {
        let rand = |salt| hash(seed ^ (salt + (blade + 1) * 41));
        let angle = rand(1) * TAU;
        let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
        let cross = Vec3::new(-dir.z, 0.0, dir.x);
        let h = (0.10 + rand(2).powi(2) * if shore { 0.56 } else { 0.36 }) * scale;
        let w = (0.009 + rand(3) * if shore { 0.017 } else { 0.021 }) * scale;
        let origin = base + dir * rand(4) * 0.19 * scale;
        let mid = origin + dir * (0.17 * h) + Vec3::Y * (0.59 * h);
        let tip = origin + dir * (h * (0.35 + rand(5) * 0.58)) + Vec3::Y * h;
        let first = mesh.positions.len() as u32;
        mesh.positions.extend([
            (origin - cross * w).to_array(),
            (origin + cross * w).to_array(),
            (mid - cross * w * 0.63).to_array(),
            (mid + cross * w * 0.63).to_array(),
            tip.to_array(),
        ]);
        let n = (Vec3::Y * 0.86 + dir * 0.50).normalize().to_array();
        mesh.normals.extend([n; 5]);
        let u = 0.06 + rand(6) * 0.88;
        mesh.uvs.extend([
            [u - 0.018, 0.04],
            [u + 0.018, 0.04],
            [u - 0.014, 0.54],
            [u + 0.014, 0.54],
            [u, 0.94],
        ]);
        mesh.indices.extend([
            first,
            first + 1,
            first + 2,
            first + 1,
            first + 3,
            first + 2,
            first + 2,
            first + 3,
            first + 4,
        ]);
    }
}

pub(super) fn fern(mesh: &mut ParsedFpmMesh, base: Vec3, scale: f32, yaw: f32, seed: u32) {
    let u = 0.20 + hash(seed ^ 0x1713) * 0.54;
    for i in 0..6 {
        let angle = yaw + i as f32 * 2.399963;
        let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let length = scale * (0.45 + 0.29 * hash(seed ^ i));
        let frond =
            |t: f32| base + dir * length * t + Vec3::Y * (length * (0.80 * t - 0.52 * t * t));
        for row in 0..7 {
            let t = 0.20 + row as f32 * 0.11;
            let root = frond(t);
            let next = frond(t + 0.11);
            let stem = side * 0.006 * scale;
            let mut add = |points: [Vec3; 4], v| {
                let first = mesh.positions.len() as u32;
                mesh.positions.extend(points.map(|point| point.to_array()));
                mesh.normals
                    .extend([(Vec3::Y * 0.88 + dir * 0.47).normalize().to_array(); 4]);
                mesh.uvs
                    .extend([[u - 0.02, v], [u + 0.02, v], [u, 0.94], [u, 0.73]]);
                mesh.indices
                    .extend([first, first + 1, first + 3, first + 1, first + 2, first + 3]);
            };
            add([root - stem, root + stem, next + stem, next - stem], 0.40);
            for sign in [-1.0, 1.0] {
                let reach = length * (1.0 - t).sqrt() * 0.26;
                let tip = root + side * (sign * reach) + dir * (reach * 0.62);
                let fold = root.lerp(tip, 0.54) + Vec3::Y * (reach * 0.14);
                add([root, root - dir * (reach * 0.39), tip, fold], 0.55);
            }
        }
    }
}
