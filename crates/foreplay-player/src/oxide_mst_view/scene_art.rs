// SPDX-License-Identifier: MPL-2.0
//! Render-only art bindings for the two playable Oxide demo locations.

use super::{
    DecodedMap, ISLAND_POIS, MeshSectionRange, MstInstanceJson, MstMapId, MstMapJson,
    MstMaterialDefJson, OxideArchive, ParsedFpmMesh, groundcover, rock, shoreline, threadline_art,
    timber, woodland,
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use std::sync::Arc;

const OXIDE_ART_ID_BASE: u32 = 0x4f58_0000;
const LARGE_OUTCROP_ID_BASE: u32 = OXIDE_ART_ID_BASE + 0x8000;
const WATERFALL_BANK_ID_BASE: u32 = OXIDE_ART_ID_BASE + 0x9000;
const WEATHERED_TUNNEL_STONE: &str = "Oxide_WeatheredTunnelStone";

pub(super) const fn replacement_id(mesh: u32) -> u32 {
    OXIDE_ART_ID_BASE + mesh
}

pub(super) fn at_starter_cavern(position: Vec3) -> bool {
    let delta = position - ISLAND_POIS[0].pos;
    delta.xz().length_squared() <= 35.0 * 35.0 && (-9.0..=13.0).contains(&delta.y)
}

pub(super) fn at_timber_camp(position: Vec3) -> bool {
    let camp = ISLAND_POIS[1].pos;
    let clearing_and_bank = Vec2::new(camp.x - 4.0, camp.z + 10.0);
    ((position.xz() - clearing_and_bank) / Vec2::new(79.0, 63.0)).length_squared() <= 1.0
}

pub(super) fn has_replacement_area(instance: &MstInstanceJson) -> bool {
    let position = Vec3::from_array(instance.world_pos);
    at_starter_cavern(position)
        || at_timber_camp(position)
        || waterfall_bank(instance)
        || (instance.role == "tree" && within_camp_forest(position))
}

fn waterfall_bank(instance: &MstInstanceJson) -> bool {
    let [x, _, z] = instance.world_pos;
    matches!(instance.mesh_id, 59 | 60)
        && (-80.0..=-51.0).contains(&x)
        && (36.0..=58.0).contains(&z)
}

fn within_camp_forest(position: Vec3) -> bool {
    let camp = &ISLAND_POIS[1];
    let (sin, cos) = camp.yaw.sin_cos();
    let offset = position.xz() - camp.pos.xz();
    let ahead = offset.dot(Vec2::new(-sin, -cos));
    let across = offset.dot(Vec2::new(cos, -sin)).abs();
    // Include the trees along the approach and across the inlet in the camp's view.
    (-55.0..=185.0).contains(&ahead) && across <= 82.0 + ahead.max(0.0) * 0.32
}

pub(super) fn mesh_bounds(mesh: &ParsedFpmMesh) -> (Vec3, Vec3) {
    mesh.positions.iter().copied().map(Vec3::from_array).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), position| (min.min(position), max.max(position)),
    )
}

pub(super) fn hash(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    (x ^ (x >> 16)) as f32 / u32::MAX as f32
}

/// Periodic value noise with independent frequencies across and along a surface.
pub(super) fn surface_noise(uv: Vec2, x: i32, y: i32) -> f32 {
    let p = uv * Vec2::new(x as f32, y as f32);
    let cell = p.floor().as_ivec2();
    let f = p - p.floor();
    let w = f * f * (Vec2::splat(3.0) - f * 2.0);
    let sample = |dx: i32, dy: i32| {
        let i = (cell.x + dx).rem_euclid(x);
        let j = (cell.y + dy).rem_euclid(y);
        hash((i + j * 379) as u32 + 177)
    };
    let row = |dy| sample(0, dy) * (1.0 - w.x) + sample(1, dy) * w.x;
    row(0) * (1.0 - w.y) + row(1) * w.y
}

pub(super) fn insert_material_texture(
    textures: &mut DecodedMap,
    path: &str,
    srgb: bool,
    size: u32,
    sample: impl Fn(f32, f32) -> [u8; 4],
) {
    let extent = size as f32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            rgba.extend(sample((x as f32 + 0.5) / extent, (y as f32 + 0.5) / extent));
        }
    }
    textures.insert((path.to_owned(), srgb), (size, size, rgba));
}

pub(super) fn material(albedo: &str, roughness: f32, alpha_masked: bool) -> MstMaterialDefJson {
    MstMaterialDefJson {
        albedo: Some(albedo.to_owned()),
        normal: None,
        orm: None,
        emissive: None,
        base_color: [1.0; 4],
        emissive_color: [0.0; 3],
        metallic: 0.0,
        roughness,
        alpha_masked,
        two_sided: false,
    }
}

pub(super) fn empty_mesh() -> ParsedFpmMesh {
    ParsedFpmMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
        sections: Vec::new(),
        col_tris: Vec::new(),
    }
}

pub(super) fn end_section(mesh: &mut ParsedFpmMesh, start: usize) {
    if mesh.indices.len() > start {
        let slot = mesh.sections.len() as u32;
        mesh.sections.push(MeshSectionRange {
            slot,
            _material_id: slot,
            index_range: start..mesh.indices.len(),
        });
    }
}

type MeshArt = (ParsedFpmMesh, Vec<&'static str>);

fn visual_scale(instance: &MstInstanceJson) -> Vec3 {
    let axis_length =
        |axis: usize| Vec3::from_array(instance.matrix_fp[axis][..3].try_into().unwrap()).length();
    Vec3::new(axis_length(0), axis_length(1), axis_length(2))
}

fn large_shore_outcrop(instance: &MstInstanceJson) -> bool {
    instance.mesh_id == 60
        && at_timber_camp(Vec3::from_array(instance.world_pos))
        && visual_scale(instance).min_element() >= 3.5
}

fn build_replacement(
    instance: &MstInstanceJson,
    source: &ParsedFpmMesh,
    profiled_bank: bool,
) -> Option<MeshArt> {
    let (min, max) = mesh_bounds(source);
    if !min.is_finite() || !max.is_finite() {
        return None;
    }
    if instance.mesh_name == "SM_coastal_cliff_04" || profiled_bank {
        let scale = if profiled_bank {
            visual_scale(instance)
        } else {
            Vec3::ONE
        };
        let material = if profiled_bank && !waterfall_bank(instance) {
            threadline_art::BANK
        } else {
            shoreline::BANK
        };
        return shoreline::bank(source, min, max, scale).map(|mesh| (mesh, vec![material]));
    }
    rock::mesh(instance, min, max)
        .map(|mesh| {
            let mut materials = vec![rock::MATERIAL];
            if mesh.sections.len() == 2 {
                materials.push(rock::CAVE_FLOOR);
            }
            (mesh, materials)
        })
        .or_else(|| woodland::mesh(instance, min, max))
        .or_else(|| timber::mesh(instance, min, max))
}

pub(super) fn prepare(archive: &mut OxideArchive, map: &mut MstMapJson) {
    archive
        .materials
        .insert(rock::MATERIAL.to_owned(), rock::material());
    archive
        .materials
        .insert(rock::CAVE_FLOOR.to_owned(), rock::floor_material());
    archive.generated_textures.extend(rock::textures());
    archive
        .materials
        .insert(shoreline::BANK.into(), shoreline::bank_material());
    archive.generated_textures.extend(shoreline::textures());
    let stone = threadline_art::stone_maps(&mut archive.generated_textures);
    archive
        .materials
        .insert(threadline_art::STONE.into(), stone.clone());
    archive.materials.insert(threadline_art::BANK.into(), stone);
    archive.materials.insert(
        WEATHERED_TUNNEL_STONE.into(),
        MstMaterialDefJson {
            base_color: [0.69, 0.68, 0.62, 1.0],
            ..rock::material()
        },
    );
    woodland::add_materials(&mut archive.materials, &mut archive.generated_textures);
    timber::add_materials(&mut archive.materials, &mut archive.generated_textures);

    let mut next_waterfall_bank_id = WATERFALL_BANK_ID_BASE;
    for instance in &mut map.instances {
        if instance.mesh_name == "SM_Cave_Part_02" {
            let materials = instance.material_overrides.get_or_insert_with(|| {
                archive
                    .mesh_materials
                    .get(&instance.mesh_id)
                    .cloned()
                    .unwrap_or_default()
            });
            // The mounted ruin slots point at packed RGB masks. Use the Oxide
            // slate material on that continuation of the Starter Cavern route.
            for material in materials {
                if material.starts_with("MI_Jungle") || material == "MI_Stairs_PInst1" {
                    *material = WEATHERED_TUNNEL_STONE.to_owned();
                }
            }
        }
        if !has_replacement_area(instance) {
            continue;
        }
        let source_id = instance.mesh_id;
        let outcrop = large_shore_outcrop(instance);
        let cascade_bank = waterfall_bank(instance);
        let art_id = if cascade_bank {
            // These instances have different scales. Bake their profiles at
            // world density without sharing a scale-dependent mesh.
            let id = next_waterfall_bank_id;
            next_waterfall_bank_id += 1;
            id
        } else if outcrop {
            LARGE_OUTCROP_ID_BASE + source_id
        } else {
            let Some(id) = OXIDE_ART_ID_BASE.checked_add(source_id) else {
                continue;
            };
            id
        };
        if !archive.fpm_cache.contains_key(&art_id) {
            let Some(source) = archive.fpm_cache.get(&source_id) else {
                continue;
            };
            let Some((mesh, materials)) =
                build_replacement(instance, source, outcrop || cascade_bank)
            else {
                continue;
            };
            archive.fpm_cache.insert(art_id, Arc::new(mesh));
            archive
                .mesh_materials
                .insert(art_id, materials.into_iter().map(str::to_owned).collect());
        }
        instance.mesh_id = art_id;
        instance.material_overrides = None;
    }
    // The building wheel needs its replacements even when a piece has no
    // pre-placed instance in the cabin's art pass.
    for category in super::combat_ui::BuildCategory::ALL {
        let source_id = super::PlacedStructure::mesh_for(category);
        let art_id = replacement_id(source_id);
        if archive.fpm_cache.contains_key(&art_id) {
            continue;
        }
        let Some(source) = archive.fpm_cache.get(&source_id) else {
            continue;
        };
        let (min, max) = mesh_bounds(source);
        let Some((mesh, materials)) = timber::build_kit_mesh(source_id, min, max) else {
            continue;
        };
        archive.fpm_cache.insert(art_id, Arc::new(mesh));
        archive
            .mesh_materials
            .insert(art_id, materials.into_iter().map(str::to_owned).collect());
    }
    if let Ok(terrain) = archive.get_or_load_heightfield(MstMapId::MstProIsland) {
        groundcover::dress(archive, map, &terrain);
        super::mrsdaisy_road::dress(archive, map, &terrain);
    }
    rock::dress_chamber(archive, map);
}
