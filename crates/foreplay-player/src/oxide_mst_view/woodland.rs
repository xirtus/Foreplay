// SPDX-License-Identifier: MPL-2.0
//! Botanical meshes and original cutout textures for the Timber Camp woods.

use super::scene_art::{empty_mesh, end_section, insert_material_texture, material};
use super::{DecodedMap, MstInstanceJson, MstMaterialDefJson, ParsedFpmMesh};
use bevy_math::{Vec2, Vec3};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_flora::{grow, species};
use std::collections::HashMap;

const BARK: &str = "Oxide Timber Camp Bark";
const NEEDLES: &str = "Oxide Timber Camp Needle Spray";
const LEAVES: &str = "Oxide Timber Camp Leaf Spray";
const BARK_TEXTURE: &str = "generated/oxide/pine-bark";
const BARK_NORMAL: &str = "generated/oxide/pine-bark-normal";
const BARK_ORM: &str = "generated/oxide/pine-bark-orm";
const NEEDLE_TEXTURE: &str = "generated/oxide/pine-spray";
const NEEDLE_ORM: &str = "generated/oxide/pine-spray-orm";
const LEAF_TEXTURE: &str = "generated/oxide/broadleaf-spray";

pub(super) fn is_canopy_material(name: &str) -> bool {
    matches!(name, NEEDLES | LEAVES)
}

pub(super) fn mesh(
    instance: &MstInstanceJson,
    min: Vec3,
    max: Vec3,
) -> Option<(ParsedFpmMesh, Vec<&'static str>)> {
    if instance.role != "tree" || instance.mesh_name.to_ascii_lowercase().ends_with("_log") {
        return None;
    }
    let name = instance.mesh_name.to_ascii_lowercase();
    let broadleaf = !name.contains("pine") && !name.contains("spruce") && !name.contains("fir");
    let mut recipe = if broadleaf {
        species::OAK
    } else if name.contains("spruce") || name.contains("fir") || name.contains("tree_02") {
        species::SPRUCE
    } else {
        species::PINE
    };
    if !broadleaf {
        recipe.crown_base = if name.contains("sapling") { 0.24 } else { 0.34 };
    }
    let tree = grow::grow(&recipe, 0xd84d_712a ^ u64::from(instance.mesh_id));
    if tree.bark_index.is_empty() || tree.leaves.is_empty() {
        return None;
    }

    // Fit Flora's seeded skeleton to the placed tree. The existing instance
    // transform and gameplay obstacle keep their authored size and location.
    let max_crown = Vec3::new(
        tree.crown_radius * 2.0,
        tree.height,
        tree.crown_radius * 2.0,
    );
    let scale = (max - min).max(Vec3::splat(0.02)) / max_crown.max(Vec3::splat(0.02));
    let offset = Vec3::new(0.0, min.y, 0.0);
    let mut mesh = empty_mesh();
    for bark in &tree.bark {
        mesh.positions
            .push((Vec3::from_array(bark.pos) * scale + offset).to_array());
        mesh.normals
            .push(fit_normal(oct_decode(bark.normal), scale));
        mesh.uvs
            .push([unpack_half(bark.uv), unpack_half(bark.uv >> 16)]);
    }
    mesh.indices
        .extend_from_slice(&tree.bark_index[..tree.bark_counts[1] as usize]);
    end_section(&mut mesh, 0);

    // Flora sorts blades by stochastic rank. Preserve their anchors and
    // orientation and compensate for the preview's fixed leaf budget.
    let start = mesh.indices.len();
    let leaf_count = tree.leaves.len().min(7_000);
    let coverage = (tree.leaves.len() as f32 / leaf_count as f32)
        .sqrt()
        .min(4.0);
    for (i, leaf) in tree.leaves.iter().take(leaf_count).enumerate() {
        let root = Vec3::from_array(leaf.pos);
        let n = oct_decode(leaf.normal);
        let axis = oct_decode(leaf.axis);
        let side = n.cross(axis).normalize_or(Vec3::X);
        let size = leaf.size * coverage;
        let width = ((leaf.wind >> 16) & 255) as f32 / 127.0;
        let curl = (leaf.wind >> 24) as f32 / 255.0;
        let base = mesh.positions.len() as u32;
        for [u, v] in [[0.0_f32, 0.0_f32], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
            let cross = 2.0 * u - 1.0;
            let p = root + axis * (v * size) + side * (cross * size * width * 0.5)
                - n * (v * v * curl * size * 0.18);
            mesh.positions.push((p * scale + offset).to_array());
            mesh.normals
                .push(fit_normal(n + side * cross * 0.18, scale));
            let uv = if broadleaf {
                [u, v]
            } else {
                [
                    (i % 2) as f32 * 0.5 + 0.013 + u * 0.474,
                    ((leaf.rank_ao >> 23) & 1) as f32 * 0.5 + 0.013 + v * 0.474,
                ]
            };
            mesh.uvs.push(uv);
        }
        mesh.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    end_section(&mut mesh, start);
    Some((mesh, vec![BARK, if broadleaf { LEAVES } else { NEEDLES }]))
}

fn fit_normal(normal: Vec3, scale: Vec3) -> [f32; 3] {
    (normal / scale).normalize_or(Vec3::Y).to_array()
}

fn oct_decode(packed: u32) -> Vec3 {
    let x = ((packed as i16) as f32 / 32767.0).max(-1.0);
    let z = (((packed >> 16) as i16) as f32 / 32767.0).max(-1.0);
    let y = 1.0 - x.abs() - z.abs();
    let n = if y < 0.0 {
        Vec3::new(
            (1.0 - z.abs()) * x.signum(),
            y,
            (1.0 - x.abs()) * z.signum(),
        )
    } else {
        Vec3::new(x, y, z)
    };
    n.normalize_or(Vec3::Y)
}

fn unpack_half(bits: u32) -> f32 {
    let sign = (bits & 0x8000) << 16;
    let exp = (bits >> 10) & 31;
    if exp == 0 {
        return 0.0;
    }
    f32::from_bits(sign | ((exp + 112) << 23) | ((bits & 1023) << 13))
}

pub(super) fn add_materials(
    materials: &mut HashMap<String, MstMaterialDefJson>,
    textures: &mut DecodedMap,
) {
    let mut bark = material(BARK_TEXTURE, 0.88, false);
    bark.normal = Some(BARK_NORMAL.to_owned());
    bark.orm = Some(BARK_ORM.to_owned());
    materials.insert(BARK.to_owned(), bark);
    let mut needles = material(NEEDLE_TEXTURE, 0.88, true);
    needles.orm = Some(NEEDLE_ORM.into());
    materials.insert(NEEDLES.to_owned(), needles);
    materials.insert(LEAVES.to_owned(), material(LEAF_TEXTURE, 0.76, true));
    let [bark_color, bark_normal, bark_orm] = super::threadline_art::bark_maps();
    textures.insert((BARK_TEXTURE.to_owned(), true), bark_color);
    textures.insert((BARK_NORMAL.to_owned(), false), bark_normal);
    textures.insert((BARK_ORM.to_owned(), false), bark_orm);
    let needles = needle_atlas();
    textures.insert(
        (NEEDLE_TEXTURE.to_owned(), true),
        (needles.width(), needles.height(), needles.into_raw()),
    );
    insert_material_texture(textures, NEEDLE_ORM, false, 256, |u, v| {
        let x = (u * 2.0).fract();
        let y = (v * 2.0).fract();
        let deep = if v < 0.5 { 0.52 } else { 0.74 };
        let edge = (x - 0.5).abs() * 1.21;
        let occlusion = (deep + 0.18 * y + 0.18 * edge).min(1.0);
        [channel(occlusion), channel(0.90 - y * 0.09), 0, 255]
    });
    insert_material_texture(textures, LEAF_TEXTURE, true, 256, leaf_color);
}

fn channel(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

// Original layered needle sprays with a woody leader and irregular secondary
// twigs. The soft silhouette survives mips better than evenly spaced bands.
fn needle_atlas() -> image::RgbaImage {
    const TILE: u32 = 128;
    let mut atlas = image::RgbaImage::from_pixel(TILE * 2, TILE * 2, image::Rgba([51, 65, 42, 0]));
    for tile in 0..4 {
        let mut rng = SeedTreeRng::from_seed(0x93d4_ca20 + tile as u64);
        let mut spray = image::RgbaImage::from_pixel(TILE, TILE, image::Rgba([51, 65, 42, 0]));
        let origin = Vec2::new(64.0, 4.0);
        let top = Vec2::new(rng.range_f32(54.0, 75.0), 119.0);
        paint_spray_line(&mut spray, origin, top, 1.55, [82, 66, 38]);
        for branch in 0..14 {
            let t = 0.11 + (branch as f32 / 14.0) * 0.84 + rng.range_f32(-0.035, 0.035);
            let side = if (branch + usize::from(tile % 2 == 1)) % 2 == 0 {
                -1.0
            } else {
                1.0
            };
            let start = origin.lerp(top, t);
            let length = (1.0 - t).powf(0.71) * rng.range_f32(34.0, 60.0);
            let tip = start + Vec2::new(length * side, length * rng.range_f32(0.26, 0.58));
            paint_spray_line(&mut spray, start, tip, 0.87, [80, 62, 38]);
            let direction = (tip - start).normalize();
            let orthogonal = Vec2::new(-direction.y, direction.x);
            for needle in 0..28 {
                let along = rng.range_f32(0.16, 1.03);
                let divergence = if needle % 2 == 0 { -1.0 } else { 1.0 };
                let begin = start.lerp(tip, along);
                let extent = rng.range_f32(5.0, 14.0) * (1.0 - 0.38 * along);
                let end = begin
                    + direction * extent * rng.range_f32(0.53, 1.0)
                    + orthogonal * extent * divergence * rng.range_f32(0.32, 1.1);
                let tone = rng.range_f32(0.82, 1.14)
                    * (0.83 + along * 0.17)
                    * if tile >= 2 { 1.07 } else { 0.91 };
                let color = [
                    (82.0 * tone) as u8,
                    (95.0 * tone) as u8,
                    (64.0 * tone) as u8,
                ];
                paint_spray_line(&mut spray, begin, end, rng.range_f32(0.56, 1.25), color);
            }
        }
        let base = [tile % 2 * TILE, tile / 2 * TILE];
        for (x, y, pixel) in spray.enumerate_pixels() {
            atlas.put_pixel(base[0] + x, base[1] + y, *pixel);
        }
    }
    atlas
}

fn paint_spray_line(
    image: &mut image::RgbaImage,
    start: Vec2,
    end: Vec2,
    width: f32,
    color: [u8; 3],
) {
    let lo = (start.min(end) - Vec2::splat(width + 1.0))
        .max(Vec2::ZERO)
        .as_uvec2();
    let hi = (start.max(end) + Vec2::splat(width + 1.0))
        .min(Vec2::splat((image.width() - 1) as f32))
        .as_uvec2();
    let delta = end - start;
    for y in lo.y..=hi.y {
        for x in lo.x..=hi.x {
            let p = Vec2::new(x as f32, y as f32);
            let t = ((p - start).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            let alpha = channel(width * (1.0 - 0.45 * t) + 0.55 - p.distance(start + delta * t));
            let dst = image.get_pixel_mut(x, y);
            if alpha >= dst[3] && alpha > 0 {
                *dst = image::Rgba([color[0], color[1], color[2], alpha]);
            }
        }
    }
}

fn leaf_color(u: f32, v: f32) -> [u8; 4] {
    let mut alpha = 0;
    let mut tone = 1.0;
    for row in 0..7 {
        let t = row as f32 / 7.0;
        for side in [-1.0, 1.0] {
            let center = Vec2::new(0.5 + side * (0.25 - 0.16 * t), 0.81 - t * 0.77);
            let delta = Vec2::new(u, v) - center;
            let along = delta.dot(Vec2::new(side * 0.88, -0.475));
            let across = delta.dot(Vec2::new(side * 0.475, 0.88));
            let width = 0.061 * (1.0 - 0.46 * t);
            let radius = (along / (width * 2.65)).powi(2) + (across / width).powi(2);
            if radius < 1.0 {
                alpha = 255;
                tone = 0.73 + 0.24 * (1.0 - radius) + 0.24 * t;
            }
        }
    }
    if (u - 0.5).abs() < 0.012 && (0.08..0.97).contains(&v) {
        alpha = 255;
        tone *= 0.80;
    }
    [
        (108.0 * tone) as u8,
        (139.0 * tone) as u8,
        (66.0 * tone) as u8,
        alpha,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needle_tiles_are_distinct_masked_sprays() {
        let atlas = needle_atlas();
        let tile = |col: u32, row: u32| {
            image::imageops::crop_imm(&atlas, col * 128, row * 128, 128, 128).to_image()
        };
        let first = tile(0, 0);
        for sample in [first.clone(), tile(1, 0), tile(0, 1), tile(1, 1)] {
            let opaque = sample.pixels().filter(|p| p[3] >= 98).count();
            assert!(
                (1600..9000).contains(&opaque),
                "unusable needle coverage: {opaque}"
            );
        }
        assert_ne!(first.as_raw(), tile(1, 0).as_raw());
        assert_ne!(first.as_raw(), tile(1, 1).as_raw());
    }
}
