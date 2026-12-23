// SPDX-License-Identifier: MPL-2.0
//! Threadline's Matsynth surface maps and WeatheredRock trail dressing.

use super::{DecodedMap, Heightfield, MstMaterialDefJson, ParsedFpmMesh, scene_art};
use bevy_math::{Vec2, Vec3};
use foreplay_core::weathered_rock::WeatheredRock;
use foreplay_matsynth::{ground, masonry, material};
use foreplay_terrain::roads::corridor::RoadMaterial;
use std::path::Path;
use std::sync::OnceLock;

pub(super) const STONE: &str = "Oxide Forest Weathered Stone";
pub(super) const BANK: &str = "Oxide Forest Weathered Outcrop";
const STONE_COLOR: &str = "generated/oxide/threadline/rock";
const STONE_NORMAL: &str = "generated/oxide/threadline/rock-normal";

const SIZE: u32 = 1024;
const MATERIAL_SEED: u64 = 7;

pub(super) type Image = (u32, u32, Vec<u8>);

fn matsynth_maps() -> &'static [[Image; 2]; 4] {
    static MAPS: OnceLock<[[Image; 2]; 4]> = OnceLock::new();
    MAPS.get_or_init(|| {
        // Matsynth's Flora upload contract packs linear roughness in albedo
        // alpha. Use the same deterministic bake for every Oxide island load.
        let layers: [_; 4] = foreplay_matsynth::flora_layers(SIZE as usize, MATERIAL_SEED)
            .try_into()
            .expect("Matsynth's four Flora materials");
        layers.map(|(color, normal)| [(SIZE, SIZE, color), (SIZE, SIZE, normal)])
    })
}

pub(super) fn ground_maps() -> [&'static Image; 4] {
    let [[forest, forest_normal], _, _, [mud, mud_normal]] = matsynth_maps();
    [forest, forest_normal, mud, mud_normal]
}

pub(super) fn road_maps() -> &'static [Image; 2] {
    static ROAD_MAPS: OnceLock<[Image; 2]> = OnceLock::new();
    ROAD_MAPS.get_or_init(|| bake_road_maps(super::mrsdaisy_road::STYLE.material))
}

fn bake_road_maps(surface: RoadMaterial) -> [Image; 2] {
    let size = SIZE as usize;
    let seed = MATERIAL_SEED + 57;
    let material = match surface {
        RoadMaterial::Dirt => {
            let mut soil = ground::gravel(seed);
            soil.falls.truncate(2);
            soil.falls[1].per_m2 *= 0.16;
            soil.bed_relief *= 0.65;
            ground::grow(&soil, size)
        }
        RoadMaterial::Gravel => {
            let mut gravel = ground::gravel(seed);
            gravel.soil = [0.156, 0.119, 0.086];
            gravel.soil_damp = [0.107, 0.080, 0.058];
            gravel.falls[1].per_m2 *= 0.70;
            gravel.falls[1].fresh = [0.231, 0.184, 0.133];
            gravel.falls[1].dry = gravel.falls[1].fresh;
            gravel.falls[2].fresh = [0.205, 0.164, 0.124];
            gravel.falls[2].dry = gravel.falls[2].fresh;
            ground::grow(&gravel, size)
        }
        RoadMaterial::Cobblestone => masonry::grow(&masonry::cobble(seed), size),
        RoadMaterial::CrackedConcrete => {
            let slabs = masonry::MasonryParams {
                courses: 3.0,
                irregular: 0.22,
                dome: 0.0008,
                joint_d: 0.004,
                stone: [[0.30, 0.28, 0.25], [0.26, 0.25, 0.23], [0.33, 0.31, 0.28]],
                mortar: [0.11, 0.105, 0.09],
                ..masonry::setts(seed)
            };
            masonry::grow(&slabs, size)
        }
        RoadMaterial::Asphalt => masonry::grow(&masonry::asphalt(seed), size),
    };
    let encode = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut color = Vec::with_capacity(size * size * 4);
    for (rgb, &roughness) in material.albedo.iter().zip(&material.rough.d) {
        color.extend(rgb.map(|v| encode(material::to_srgb(v))));
        color.push(encode(roughness));
    }
    let mut normal = Vec::with_capacity(color.len());
    for n in material.normals() {
        normal.extend(n.map(|v| encode(v * 0.5 + 0.5)));
        normal.push(255);
    }
    [(SIZE, SIZE, color), (SIZE, SIZE, normal)]
}

pub(super) fn bark_maps() -> [Image; 3] {
    let [_, [color, normal], _, _] = matsynth_maps();
    // Oxide's mesh PBR uses the green channel of a separate ORM texture.
    let roughness = color
        .2
        .chunks_exact(4)
        .flat_map(|p| [255, p[3], 0, 255])
        .collect();
    [color.clone(), normal.clone(), (color.0, color.1, roughness)]
}

pub(super) fn stone_maps(textures: &mut DecodedMap) -> MstMaterialDefJson {
    let override_maps = std::env::var_os("OXIDE_ROCK_MATERIAL_DIR").and_then(|dir| {
        let path = Path::new(&dir);
        let images = baked_stone_maps(path);
        if images.is_none() {
            eprintln!(
                "Oxide: rock material maps unreadable or mismatched in {}; using Matsynth",
                path.display()
            );
        }
        images
    });
    let [color, normal] = override_maps.unwrap_or_else(|| matsynth_maps()[2].clone());
    textures.insert((STONE_COLOR.into(), true), color);
    textures.insert((STONE_NORMAL.into(), false), normal);
    MstMaterialDefJson {
        normal: Some(STONE_NORMAL.into()),
        base_color: [1.05, 0.90, 0.70, 1.0],
        ..scene_art::material(STONE_COLOR, 0.88, false)
    }
}

pub(super) fn gravel_material(textures: &mut DecodedMap) -> MstMaterialDefJson {
    const COLOR: &str = "generated/oxide/road/matsynth_stone";
    const NORMAL: &str = "generated/oxide/road/matsynth_stone_normal";
    // Use the fitted MatSynth rock surface at chip scale independently of
    // any optional photo material mounted for the larger island outcrops.
    let [color, normal] = matsynth_maps()[2].clone();
    textures.insert((COLOR.into(), true), color);
    textures.insert((NORMAL.into(), false), normal);
    MstMaterialDefJson {
        normal: Some(NORMAL.into()),
        ..scene_art::material(COLOR, 0.94, false)
    }
}

fn baked_stone_maps(dir: &Path) -> Option<[Image; 2]> {
    let read = |channel, srgb| {
        ["png", "jpg"].into_iter().find_map(|ext| {
            let file = dir.join(format!("rock_face_04_{channel}_1k.{ext}"));
            super::decode_png_rgba8(&file, SIZE, srgb)
        })
    };
    let mut color = read("diff", true)?;
    let normal = read("nor_gl", false)?;
    let rough = read("rough", false)?;
    if (color.0, color.1) != (normal.0, normal.1) || (color.0, color.1) != (rough.0, rough.1) {
        return None;
    }
    for (texel, roughness) in color.2.chunks_exact_mut(4).zip(rough.2.chunks_exact(4)) {
        texel[3] = roughness[0];
    }
    Some([color, normal])
}

pub(super) fn trail_stones(mesh: &mut ParsedFpmMesh, anchor: Vec3, terrain: &Heightfield) {
    let start = Vec2::new(10.8, 118.5);
    let trail = Vec2::new(28.0, 102.0) - start;
    let across = trail.normalize().perp();
    // Like Threadline's pin rocks, keep the tread readable and set the stone
    // into the bank. These small shoulder rocks are visual dressing.
    let shoulders = [
        (0.38, -2.3, 0.34, 0.30),
        (0.49, 2.3, 0.55, 0.46),
        (0.55, 2.8, 0.41, 0.33),
        (0.64, -2.5, 0.66, 0.52),
        (0.71, -2.2, 0.28, 0.20),
        (0.79, 2.6, 0.58, 0.48),
        (0.92, -2.5, 0.48, 0.36),
    ];
    for (i, (along, side, radius, height)) in shoulders.into_iter().enumerate() {
        let place = start + trail * along + across * side;
        append_stone(
            mesh,
            anchor,
            terrain,
            place,
            WeatheredRock {
                seed: 0xef14 + i as u64 * 23,
                radius,
                height,
                subdivisions: 18,
                pin_front: true,
            },
            0.18,
        );
    }
}

pub(super) fn append_stone(
    mesh: &mut ParsedFpmMesh,
    anchor: Vec3,
    terrain: &Heightfield,
    place: Vec2,
    shape: WeatheredRock,
    embed: f32,
) {
    let Some(y) = terrain.sample_height(place.x, place.y) else {
        return;
    };
    let Ok(rock) = shape.build() else {
        return;
    };
    let center = Vec3::new(place.x, y - shape.height * embed, place.y) - anchor;
    let base = mesh.positions.len() as u32;
    for vertex in rock.vertices {
        mesh.positions.push((center + vertex.position).to_array());
        mesh.normals.push(vertex.normal.to_array());
        mesh.uvs.push([vertex.mineral, vertex.deposition]);
    }
    mesh.indices
        .extend(rock.indices.into_iter().map(|index| index + base));
}
