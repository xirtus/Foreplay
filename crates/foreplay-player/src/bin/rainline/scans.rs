// SPDX-License-Identifier: MPL-2.0
//! Local, licensed reference meshes and photographed PBR detail.

use super::{Mesh, Vertex};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use image::RgbaImage;
use serde_json::Value;

pub const SCAN_START: u32 = 11;
pub const SCAN_ROCK: u32 = 19;
pub const PACKET_LEAF: u32 = 20;
pub const BEECH_BARK: u32 = 21;
pub const BEECH_LEAF: u32 = BEECH_BARK + 1;
pub const CLIFF: u32 = BEECH_BARK + 6;
const BASE_LAYERS: usize = 9;

type Layer = (RgbaImage, RgbaImage);

#[derive(Default)]
pub struct Woodland {
    pub trees: [Mesh; 2],
    pub beeches: [Mesh; 3],
    pub ferns: Vec<Mesh>,
    pub herbs: Vec<Mesh>,
    pub rocks: Vec<Mesh>,
    pub layers: Vec<Layer>,
}

fn image(bytes: &[u8]) -> Result<RgbaImage, String> {
    image::load_from_memory(bytes)
        .map(|rgb| rgb.to_rgba8())
        .map_err(|error| error.to_string())
}

fn restore_island_leaf_alpha(color: &mut RgbaImage) {
    // This atlas has a black matte and an opaque alpha channel. Recover
    // coverage from the matte before mip generation, keeping the image's
    // venation, torn edges and stems.
    if color.pixels().all(|pixel| pixel[3] == 255) {
        for pixel in color.pixels_mut() {
            let value = pixel[0].max(pixel[1]).max(pixel[2]);
            pixel[3] = ((f32::from(value) - 7.0) / 23.0 * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
}

impl Woodland {
    pub fn load() -> Result<Self, String> {
        let mut set = Self::default();
        set.layers.extend([
            (
                image(include_bytes!(
                    "../../../../../templates/coastal-materials/forrest_ground_01_diff_1k.jpg"
                ))?,
                image(include_bytes!(
                    "../../../../../templates/coastal-materials/forrest_ground_01_nor_gl_1k.jpg"
                ))?,
            ),
            (
                image(include_bytes!("data/mossy_rock_diff_1k.jpg"))?,
                image(include_bytes!("data/mossy_rock_nor_gl_1k.jpg"))?,
            ),
            (
                image(include_bytes!(
                    "../../../../../templates/coastal-materials/bark_willow_diff_1k.jpg"
                ))?,
                image(include_bytes!(
                    "../../../../../templates/coastal-materials/bark_willow_nor_gl_1k.jpg"
                ))?,
            ),
        ]);
        for (index, name, bytes) in [
            (
                0,
                "Island Tree 01",
                include_bytes!("data/island_tree_01.glb").as_slice(),
            ),
            (
                1,
                "Island Tree 02",
                include_bytes!("data/island_tree_02.glb").as_slice(),
            ),
        ] {
            let mut asset = read_glb(name, bytes, SCAN_START + index as u32 * 3, false)?;
            let (leaf, _) = asset
                .layers
                .last_mut()
                .ok_or("Island Tree has no leaf atlas")?;
            restore_island_leaf_alpha(leaf);
            set.layers.extend(asset.layers);
            set.trees[index] = merge(asset.meshes);
        }
        for (name, bytes, surface, meshes) in [
            (
                "Fern 02",
                include_bytes!("data/fern_02.glb").as_slice(),
                17,
                &mut set.ferns,
            ),
            (
                "Shrub Sorrel 01",
                include_bytes!("data/shrub_sorrel_01.glb").as_slice(),
                18,
                &mut set.herbs,
            ),
            (
                "Rock Moss Set 01",
                include_bytes!("data/rock_moss_set_01.glb").as_slice(),
                19,
                &mut set.rocks,
            ),
        ] {
            let asset = read_glb(name, bytes, surface, true)?;
            set.layers.extend(asset.layers);
            meshes.extend(asset.meshes);
        }
        if set.layers.len() + 6 != BASE_LAYERS + (SCAN_ROCK - SCAN_START + 1) as usize
            || set.trees.iter().any(|tree| tree.indices.is_empty())
            || set.ferns.is_empty()
            || set.herbs.is_empty()
            || set.rocks.is_empty()
        {
            return Err("Rainline woodland material slots do not match their meshes".into());
        }
        for (i, bytes) in [
            include_bytes!("data/beech-0.glb").as_slice(),
            include_bytes!("data/beech-1.glb").as_slice(),
            include_bytes!("data/beech-2.glb").as_slice(),
        ]
        .into_iter()
        .enumerate()
        {
            let mut asset = read_glb("European Beech", bytes, SCAN_START, false)?;
            if asset.layers.len() < 2 {
                return Err("European Beech is missing bark or leaf textures".into());
            }
            let last = SCAN_START + asset.layers.len() as u32 - 1;
            let leaf = asset.layers.pop().expect("beech materials checked");
            let bark = asset.layers.remove(0);
            set.layers.extend([bark, leaf]);
            let mut mesh = merge(asset.meshes);
            for v in &mut mesh.vertices {
                v.surface = if v.surface == last {
                    BEECH_LEAF + i as u32 * 2
                } else {
                    BEECH_BARK + i as u32 * 2
                };
            }
            set.beeches[i] = mesh;
        }
        println!(
            "Rainline woodland reference assets · European beech and two understory broadleaves, {} fern variants, {} understory variants, {} scanned rocks",
            set.ferns.len(),
            set.herbs.len(),
            set.rocks.len()
        );
        Ok(set)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_glb_rejects_underflowing_glb_header_without_panicking() {
        let bad = *b"glTF\x02\x00\x00\x00\x08\x00\x00\x00";
        let err = read_glb("hostile", &bad, SCAN_START, false)
            .err()
            .expect("total_len < 12 must return Err");
        assert!(err.contains("GLB"), "{err}");
    }

    #[test]
    fn island_tree_photographs_supply_leaf_coverage() {
        let asset = read_glb(
            "Island Tree 01",
            include_bytes!("data/island_tree_01.glb"),
            SCAN_START,
            false,
        )
        .unwrap();
        let mut leaf = asset.layers.last().unwrap().0.clone();
        restore_island_leaf_alpha(&mut leaf);
        let clear = leaf.pixels().filter(|pixel| pixel[3] < 32).count();
        let opaque = leaf.pixels().filter(|pixel| pixel[3] > 223).count();
        let total = (leaf.width() * leaf.height()) as usize;
        assert!(
            clear > total / 3 && opaque > total / 7,
            "{clear} clear, {opaque} covered of {total}"
        );
    }
}

pub fn height(mesh: &Mesh) -> f32 {
    mesh.vertices
        .iter()
        .map(|v| v.position[1])
        .fold(0.0, f32::max)
}

fn merge(meshes: Vec<Mesh>) -> Mesh {
    let mut output = Mesh::default();
    for mesh in meshes {
        output.append(mesh);
    }
    output
}

pub(super) fn single_surface_scan(
    name: &str,
    bytes: &[u8],
    surface: u32,
) -> Result<(Mesh, Layer), String> {
    let mut asset = read_glb(name, bytes, surface, false)?;
    let [layer] = <[Layer; 1]>::try_from(std::mem::take(&mut asset.layers))
        .map_err(|_| format!("{name}: expected one scanned material"))?;
    Ok((merge(asset.meshes), layer))
}

pub fn place(
    out: &mut Mesh,
    asset: &Mesh,
    position: Vec3,
    orientation: Quat,
    scale: Vec3,
    tint: Vec3,
) {
    let base = out.vertices.len() as u32;
    out.vertices.extend(asset.vertices.iter().map(|source| {
        let local = Vec3::from_array(source.position);
        let n = orientation * (Vec3::from_array(source.normal) / scale);
        let ground_shade = 0.76 + 0.24 * (local.y * 0.86 + 0.13).clamp(0.0, 1.0);
        Vertex {
            position: (position + orientation * (local * scale)).to_array(),
            normal: n.normalize_or(Vec3::Y).to_array(),
            color: (Vec3::from_array(source.color) * tint * ground_shade).to_array(),
            ..*source
        }
    }));
    out.indices
        .extend(asset.indices.iter().map(|index| base + index));
}

struct GlbAsset {
    layers: Vec<Layer>,
    meshes: Vec<Mesh>,
}

fn read_glb(
    name: &str,
    bytes: &[u8],
    start: u32,
    separate_roots: bool,
) -> Result<GlbAsset, String> {
    let chunks = foreplay_assets::parse_glb_from_slice_checked(bytes)
        .map_err(|err| format!("{name}: {err}"))?;
    let raw: Value = serde_json::from_slice(&chunks.json).map_err(|err| err.to_string())?;
    let data = chunks
        .bin
        .as_deref()
        .ok_or_else(|| format!("{name}: missing GLB buffer"))?;
    // These pinned CC0 files use embedded WebP or per-material UV transforms.
    // Container framing is validated above; decode the JSON root without strict
    // validation so those two extensions are handled explicitly instead of dropped.
    let root: gltf::json::Root = gltf::json::deserialize::from_slice(&chunks.json)
        .map_err(|err| format!("{name}: {err}"))?;
    let document = gltf::Document::from_json_without_validation(root);
    let texture = |index: usize| -> Result<RgbaImage, String> {
        let entry = &raw["textures"][index];
        let image_index = entry["source"]
            .as_u64()
            .or_else(|| entry["extensions"]["EXT_texture_webp"]["source"].as_u64())
            .ok_or_else(|| format!("{name}: missing texture source"))?;
        let descriptor = document
            .images()
            .nth(image_index as usize)
            .ok_or_else(|| format!("{name}: unknown image index"))?;
        let gltf::image::Source::View { view, .. } = descriptor.source() else {
            return Err(format!("{name}: texture should be embedded"));
        };
        let end = view
            .offset()
            .checked_add(view.length())
            .ok_or("image offset overflow")?;
        image(
            data.get(view.offset()..end)
                .ok_or("invalid GLB image range")?,
        )
        .map_err(|err| format!("{name}: {err}"))
    };
    let mut layers = Vec::new();
    for m in document.materials() {
        let pbr = m.pbr_metallic_roughness();
        let color = pbr
            .base_color_texture()
            .ok_or_else(|| format!("{name}: missing albedo"))?;
        let normal = m
            .normal_texture()
            .ok_or_else(|| format!("{name}: missing normal"))?;
        layers.push((
            texture(color.texture().index())?,
            texture(normal.texture().index())?,
        ));
    }
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or_else(|| format!("{name}: no scene"))?;
    let scene_meshes = scene
        .nodes()
        .map(|node| {
            let mut mesh = Mesh::default();
            let transform = Mat4::from_cols_array_2d(&node.transform().matrix());
            let parent = if separate_roots {
                Mat4::from_translation(-transform.w_axis.truncate())
            } else {
                Mat4::IDENTITY
            };
            read_node(node, parent, &raw, data, start, &mut mesh)?;
            mesh.validate()?;
            Ok(mesh)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(GlbAsset {
        layers,
        meshes: scene_meshes,
    })
}

fn read_node(
    node: gltf::Node<'_>,
    parent: Mat4,
    meta: &Value,
    data: &[u8],
    start: u32,
    out: &mut Mesh,
) -> Result<(), String> {
    let matrix = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        let normal_matrix = matrix.inverse().transpose();
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                return Err("Rainline scan primitive is not triangular".into());
            }
            let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(data));
            let positions = reader.read_positions().ok_or("scan missing positions")?;
            let normals = reader.read_normals().ok_or("scan missing normals")?;
            let uv = reader
                .read_tex_coords(0)
                .ok_or("scan missing UVs")?
                .into_f32();
            let index = primitive
                .material()
                .index()
                .ok_or("scan missing material")?;
            let options = &meta["materials"][index]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]
                ["KHR_texture_transform"];
            let vec2 = |value: &Value, fallback: Vec2| {
                value
                    .as_array()
                    .filter(|xy| xy.len() == 2)
                    .and_then(|xy| Some(Vec2::new(xy[0].as_f64()? as f32, xy[1].as_f64()? as f32)))
                    .unwrap_or(fallback)
            };
            let bias = vec2(&options["offset"], Vec2::ZERO);
            let scale = vec2(&options["scale"], Vec2::ONE);
            let angle = options["rotation"].as_f64().unwrap_or(0.0) as f32;
            let (sin, cos) = angle.sin_cos();
            let factor = Vec4::from_array(
                primitive
                    .material()
                    .pbr_metallic_roughness()
                    .base_color_factor(),
            );
            let offset = out.vertices.len() as u32;
            for ((p, n), uv) in positions.zip(normals).zip(uv) {
                let uv = Vec2::from_array(uv) * scale;
                let uv = Vec2::new(uv.x * cos - uv.y * sin, uv.x * sin + uv.y * cos) + bias;
                let position = matrix.transform_point3(Vec3::from_array(p));
                let normal = normal_matrix
                    .transform_vector3(Vec3::from_array(n))
                    .normalize_or(Vec3::Y);
                out.vertices.push(
                    Vertex::new(
                        position,
                        normal,
                        factor.truncate().to_array(),
                        start + index as u32,
                    )
                    .with_uv(uv.x, uv.y),
                );
            }
            let indices = reader
                .read_indices()
                .ok_or("scan missing triangle indices")?;
            out.indices
                .extend(indices.into_u32().map(|index| index + offset));
        }
    }
    for child in node.children() {
        read_node(child, matrix, meta, data, start, out)?;
    }
    Ok(())
}
