// SPDX-License-Identifier: MPL-2.0
//! Threadline's Matsynth surface maps and WeatheredRock trail dressing.

use super::{DecodedMap, Heightfield, MstMaterialDefJson, ParsedFpmMesh, scene_art};
use bevy_math::{Vec2, Vec3};
use foreplay_core::weathered_rock::WeatheredRock;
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

pub(super) fn bark_maps() -> [Image; 3] {
    let [_, [color, normal], _, _] = matsynth_maps();
    // Oxide's mesh PBR uses the green channel of a separate ORM texture.
    let roughness = color.2.chunks_exact(4).flat_map(|p| [255, p[3], 0, 255]).collect();
    [color.clone(), normal.clone(), (color.0, color.1, roughness)]
}

pub(super) fn stone_maps(textures: &mut DecodedMap) -> MstMaterialDefJson {
    let override_maps = std::env::var_os("OXIDE_ROCK_MATERIAL_DIR").and_then(|dir| {
        let path = Path::new(&dir);
        let images = baked_stone_maps(path);
        if images.is_none() {
            eprintln!("Oxide: rock material maps unreadable or mismatched in {}; using Matsynth", path.display());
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
        let Some(y) = terrain.sample_height(place.x, place.y) else {
            continue;
        };
        let Some(rock) = (WeatheredRock {
            seed: 0xef14 + i as u64 * 23,
            radius,
            height,
            subdivisions: 18,
            pin_front: true,
        }).build().ok() else {
            continue;
        };
        let center = Vec3::new(place.x, y - height * 0.18, place.y) - anchor;
        let base = mesh.positions.len() as u32;
        for vertex in rock.vertices {
            mesh.positions.push((center + vertex.position).to_array());
            mesh.normals.push(vertex.normal.to_array());
            mesh.uvs.push([vertex.mineral, vertex.deposition]);
        }
        mesh.indices.extend(rock.indices.into_iter().map(|index| index + base));
    }
}
