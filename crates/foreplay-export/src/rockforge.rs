// SPDX-License-Identifier: GPL-3.0-only
//! Portable RockForge mesh/material assets and native dielectric reference stills.

use std::collections::BTreeSet;

use bevy_math::Vec3;
use foreplay_core::rock_forge::{FracturedRockPiece, RockForgeVertex};
use foreplay_ir::rock_recipe::RockRecipe;
use foreplay_polyamour::{
    PathTracerCamera, PathTracerConfig, PathTracerDirectionalLight, PathTracerEnvironment,
    PathTracerPbrMaterial, PathTracerSceneSettings, PathTracerSurfaceHit, PathTracerSurfaceSample,
    PathTracerVolume, SahBvh, TriangulatedMesh, bake_pathtraced_scene_hdr_with_surface,
    tonemap_hdr_to_rgba8,
};
use foreplay_render::rays_house::causal_matsynth::rock_material::{
    RockMaterial, RockMaterialMasks,
};
use foreplay_terrain::rockforge::cook_rock_asset_preview;
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use serde_json::{Value, json};

use crate::khr_gaussian_spz::{GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION};

const ATLAS_LIMIT: usize = 2048;

#[derive(Debug, thiserror::Error)]
pub enum RockExportError {
    #[error("RockForge cook failed: {0}")]
    Cook(String),
    #[error("RockForge mesh has no surfaces or exceeds the texture atlas budget")]
    AtlasBudget,
    #[error("RockForge generated invalid indexed geometry")]
    Geometry,
    #[error("RockForge native reference settings are out of range")]
    ReferenceSettings,
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Image(#[from] image::ImageError),
}

/// Cook one portable asset. Fracture pieces are independent glTF nodes with stable IDs.
pub fn export_rock_glb(recipe: &RockRecipe) -> Result<Vec<u8>, RockExportError> {
    export_rock_glb_with_atlas_limit(recipe, ATLAS_LIMIT)
}

/// Bake an asset with an explicit power-of-two texture budget suitable for the destination.
pub fn export_rock_glb_with_atlas_limit(
    recipe: &RockRecipe,
    atlas_limit: usize,
) -> Result<Vec<u8>, RockExportError> {
    if !atlas_limit.is_power_of_two() || !(128..=ATLAS_LIMIT).contains(&atlas_limit) {
        return Err(RockExportError::AtlasBudget);
    }
    let pieces = cook_rock_asset_preview(recipe).map_err(RockExportError::Cook)?;
    let material = RockMaterial::from_recipe(recipe);
    let triangles = pieces
        .iter()
        .map(|piece| piece.mesh.indices.len() / 3)
        .sum();
    let mut atlas = SurfaceAtlas::new(triangles, atlas_limit)?;
    let mut buffer = GlbBuffer::default();
    let mut meshes = Vec::with_capacity(pieces.len());
    let mut nodes = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let mut positions = Vec::with_capacity(piece.mesh.indices.len());
        let mut normals = Vec::with_capacity(piece.mesh.indices.len());
        let mut uvs = Vec::with_capacity(piece.mesh.indices.len());
        let mut tangents = Vec::with_capacity(piece.mesh.indices.len());
        for indices in piece.mesh.indices.chunks_exact(3) {
            let vertices = triangle_vertices(piece, indices)?;
            let chart = atlas.paint(vertices, piece.world_offset, &material);
            let du = vertices[1].position - vertices[0].position;
            let dv = vertices[2].position - vertices[0].position;
            positions.extend(vertices.map(|vertex| vertex.position.to_array()));
            for vertex in vertices {
                let normal = vertex.normal.normalize_or(Vec3::Y);
                let (tangent, sign) = tangent_from_chart(normal, du, dv);
                normals.push(normal.to_array());
                tangents.push(tangent.extend(sign).to_array());
            }
            uvs.extend(chart);
        }
        if positions.is_empty() || !piece.world_offset.is_finite() {
            return Err(RockExportError::Geometry);
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for position in &positions {
            let position = Vec3::from_array(*position);
            min = min.min(position);
            max = max.max(position);
        }
        let position = buffer.floats(&positions, "VEC3", Some((min, max)));
        let normal = buffer.floats(&normals, "VEC3", None);
        let texcoord = buffer.floats(&uvs, "VEC2", None);
        let tangent = buffer.floats(&tangents, "VEC4", None);
        let mesh = meshes.len();
        meshes.push(json!({ "primitives": [{ "attributes": {
            "POSITION": position, "NORMAL": normal, "TEXCOORD_0": texcoord, "TANGENT": tangent
        }, "material": 0 }] }));
        nodes.push(json!({
            "name": format!("Rock {}", piece.cell_index),
            "mesh": mesh,
            "translation": piece.world_offset.to_array(),
            "extras": { "rockforgePieceId": piece.cell_index }
        }));
    }

    let images = [
        ("MatSynth base color", atlas.color),
        ("MatSynth occlusion and roughness", atlas.orm),
        ("MatSynth tangent-space relief", atlas.normal),
    ]
        .into_iter()
        .map(|(name, pixels)| {
            let mut png = Vec::new();
            PngEncoder::new(&mut png).write_image(
                &pixels, atlas.size as u32, atlas.size as u32, ExtendedColorType::Rgb8,
            )?;
            Ok(json!({ "name": name, "mimeType": "image/png", "bufferView": buffer.append(&png, None) }))
        })
        .collect::<Result<Vec<_>, RockExportError>>()?;
    let (gltf_material, extensions) = gltf_material(recipe, &material);
    let scene_nodes: Vec<_> = (0..nodes.len()).collect();
    let mut document = json!({
        "asset": { "version": "2.0", "generator": "Foreplay RockForge" },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [gltf_material],
        "samplers": [{ "minFilter": 9729, "magFilter": 9729, "wrapS": 33071, "wrapT": 33071 }],
        "textures": [
            { "source": 0, "sampler": 0 }, { "source": 1, "sampler": 0 },
            { "source": 2, "sampler": 0 }
        ],
        "images": images,
        "accessors": buffer.accessors,
        "buffers": [{ "byteLength": buffer.bytes.len() }],
        "bufferViews": buffer.views,
        "extras": { "foreplay": { "rockRecipe": recipe } }
    });
    if !extensions.is_empty() {
        document["extensionsUsed"] = json!(extensions);
    }
    pack_glb(&document, buffer.bytes)
}

fn tangent_from_chart(normal: Vec3, du: Vec3, dv: Vec3) -> (Vec3, f32) {
    let tangent = (du - normal * du.dot(normal)).normalize_or_zero();
    let tangent = if tangent == Vec3::ZERO {
        normal.any_orthonormal_vector()
    } else {
        tangent
    };
    let sign = if normal.cross(tangent).dot(dv) < 0.0 {
        -1.0
    } else {
        1.0
    };
    (tangent, sign)
}

fn triangle_vertices<'a>(
    piece: &'a FracturedRockPiece,
    indices: &[u32],
) -> Result<[&'a RockForgeVertex; 3], RockExportError> {
    let load = |index| {
        piece
            .mesh
            .vertices
            .get(index as usize)
            .filter(|v| v.position.is_finite() && v.normal.is_finite())
            .ok_or(RockExportError::Geometry)
    };
    Ok([load(indices[0])?, load(indices[1])?, load(indices[2])?])
}

fn interpolate_masks(vertices: [&RockForgeVertex; 3], weights: [f32; 3]) -> RockMaterialMasks {
    let blend = |get: fn(&RockForgeVertex) -> f32| {
        weights[0] * get(vertices[0])
            + weights[1] * get(vertices[1])
            + weights[2] * get(vertices[2])
    };
    RockMaterialMasks {
        mineral: blend(|v| v.mineral),
        strata: blend(|v| v.strata),
        deposition: blend(|v| v.deposition),
        crevice_ao: blend(|v| v.crevice_ao),
        fracture_age: blend(|v| v.fracture_age),
        moisture: blend(|v| v.moisture),
        erosion: blend(|v| v.erosion),
        coatings: std::array::from_fn(|channel| {
            vertices.iter().zip(weights).map(|(vertex, weight)| vertex.coatings[channel] * weight).sum()
        }),
    }
}

struct SurfaceAtlas {
    size: usize,
    cell: usize,
    next_triangle: usize,
    color: Vec<u8>,
    orm: Vec<u8>,
    normal: Vec<u8>,
}

impl SurfaceAtlas {
    fn new(triangles: usize, limit: usize) -> Result<Self, RockExportError> {
        let side = triangles.isqrt() + 1;
        let cell = (limit / side).min(24);
        if triangles == 0 || cell < 5 {
            return Err(RockExportError::AtlasBudget);
        }
        let size = (cell * side).next_power_of_two().min(limit);
        Ok(Self {
            size,
            cell,
            next_triangle: 0,
            color: vec![0; size * size * 3],
            orm: vec![0; size * size * 3],
            normal: vec![0; size * size * 3],
        })
    }

    fn paint(
        &mut self,
        vertices: [&RockForgeVertex; 3],
        world_offset: Vec3,
        material: &RockMaterial,
    ) -> [[f32; 2]; 3] {
        let columns = self.size / self.cell;
        let x0 = self.next_triangle % columns * self.cell;
        let y0 = self.next_triangle / columns * self.cell;
        self.next_triangle += 1;
        let span = (self.cell - 3) as f32;
        let du = vertices[1].position - vertices[0].position;
        let dv = vertices[2].position - vertices[0].position;
        let face_normal = du.cross(dv).normalize_or(Vec3::Y);
        let uv = |x: f32, y: f32| {
            [
                (x0 as f32 + x) / self.size as f32,
                (y0 as f32 + y) / self.size as f32,
            ]
        };
        for y in 0..self.cell {
            for x in 0..self.cell {
                let mut u = ((x as f32 - 1.0) / span).clamp(0.0, 1.0);
                let mut v = ((y as f32 - 1.0) / span).clamp(0.0, 1.0);
                // Extend the nearest triangle edge into the one-texel gutter.
                let correction = ((u + v - 1.0) * 0.5).max(0.0);
                u -= correction;
                v -= correction;
                let a = 1.0 - u - v;
                let position =
                    a * vertices[0].position + u * vertices[1].position + v * vertices[2].position;
                let masks = interpolate_masks(vertices, [a, u, v]);
                let sample = material.sample(position + world_offset, masks);
                let normal =
                    (vertices[0].normal * a + vertices[1].normal * u + vertices[2].normal * v)
                        .normalize_or(face_normal);
                let (tangent, sign) = tangent_from_chart(normal, du, dv);
                let bitangent = normal.cross(tangent) * sign;
                let bump = Vec3::new(
                    -sample.height_gradient.dot(tangent),
                    -sample.height_gradient.dot(bitangent),
                    1.0,
                )
                .normalize_or(Vec3::Z);
                let offset = ((y0 + y) * self.size + x0 + x) * 3;
                // Transmission uses volume attenuation. Keep the surface tint subtle for gems.
                let surface_color = if material.transmission > 0.0 {
                    sample
                        .albedo
                        .map(|channel| 1.0 + (channel - 1.0) * (1.0 - material.transmission))
                } else {
                    sample.albedo
                };
                self.color[offset..offset + 3].copy_from_slice(&surface_color.map(srgb_byte));
                self.orm[offset..offset + 3].copy_from_slice(&[
                    linear_byte(sample.ao),
                    linear_byte(sample.roughness),
                    0,
                ]);
                self.normal[offset..offset + 3]
                    .copy_from_slice(&bump.to_array().map(|value| linear_byte(value * 0.5 + 0.5)));
            }
        }
        [uv(1.5, 1.5), uv(1.5 + span, 1.5), uv(1.5, 1.5 + span)]
    }
}

fn linear_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_byte(value: f32) -> u8 {
    linear_byte(if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    })
}

fn gltf_material(recipe: &RockRecipe, material: &RockMaterial) -> (Value, BTreeSet<&'static str>) {
    let mut result = json!({
        "name": recipe.material_id,
        "pbrMetallicRoughness": {
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorTexture": { "index": 0 },
            "metallicRoughnessTexture": { "index": 1 }
        },
        "occlusionTexture": { "index": 1 },
        "normalTexture": { "index": 2 },
        "extras": { "rockforgeOptics": **material },
    });
    let mut extensions = BTreeSet::new();
    if material.ior != 1.5 {
        extensions.insert("KHR_materials_ior");
        result["extensions"]["KHR_materials_ior"] = json!({ "ior": material.ior });
    }
    if material.transmission > 0.0 {
        extensions.extend(["KHR_materials_transmission", "KHR_materials_volume"]);
        result["extensions"]["KHR_materials_transmission"] = json!({
            "transmissionFactor": material.transmission
        });
        result["extensions"]["KHR_materials_volume"] = json!({
            "thicknessFactor": material.thickness_m,
            "attenuationDistance": material.attenuation_distance_m,
            "attenuationColor": material.attenuation_color
        });
        if material.dispersion > 0.0 {
            extensions.insert("KHR_materials_dispersion");
            result["extensions"]["KHR_materials_dispersion"] =
                json!({ "dispersion": material.dispersion });
        }
    }
    (result, extensions)
}

#[derive(Default)]
struct GlbBuffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl GlbBuffer {
    fn append(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        let mut view = json!({
            "buffer": 0, "byteOffset": self.bytes.len(), "byteLength": data.len()
        });
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.bytes.extend_from_slice(data);
        self.views.push(view);
        self.views.len() - 1
    }

    fn floats<const N: usize>(
        &mut self,
        data: &[[f32; N]],
        kind: &str,
        bounds: Option<(Vec3, Vec3)>,
    ) -> usize {
        let bytes: Vec<_> = data
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = self.append(&bytes, Some(34_962));
        let mut accessor = json!({
            "bufferView": view, "componentType": 5126, "count": data.len(), "type": kind,
        });
        if let Some((min, max)) = bounds {
            accessor["min"] = json!(min.to_array());
            accessor["max"] = json!(max.to_array());
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }
}

fn pack_glb(document: &Value, mut bin: Vec<u8>) -> Result<Vec<u8>, RockExportError> {
    let mut json = serde_json::to_vec(document)?;
    json.resize(json.len().next_multiple_of(4), b' ');
    bin.resize(bin.len().next_multiple_of(4), 0);
    let total = 28 + json.len() + bin.len();
    let mut bytes = Vec::with_capacity(total);
    for word in [
        GLB_MAGIC,
        GLB_VERSION,
        total as u32,
        json.len() as u32,
        GLB_CHUNK_JSON,
    ] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend(json);
    bytes.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    bytes.extend(bin);
    Ok(bytes)
}

/// Bounds-controlled native reference with internal bounces, distance-based absorption,
/// and optional dispersion. Returns an RGBA PNG.
pub fn render_rock_reference(
    recipe: &RockRecipe,
    width: u32,
    samples: u32,
    turn_deg: f32,
) -> Result<Vec<u8>, RockExportError> {
    render_rock_reference_with_style(
        recipe,
        width,
        samples,
        turn_deg,
        RockReferenceStyle::Material,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RockReferenceStyle {
    Material,
    Clay,
}

/// A calibrated studio with a contact shadow. Clay disables material colour and relief.
pub fn render_rock_reference_with_style(
    recipe: &RockRecipe,
    width: u32,
    samples: u32,
    turn_deg: f32,
    style: RockReferenceStyle,
) -> Result<Vec<u8>, RockExportError> {
    if !(16..=1024).contains(&width) || !(1..=128).contains(&samples) || !turn_deg.is_finite() {
        return Err(RockExportError::ReferenceSettings);
    }
    let pieces = cook_rock_asset_preview(recipe).map_err(RockExportError::Cook)?;
    let material = RockMaterial::from_recipe(recipe);
    let clay = style == RockReferenceStyle::Clay;
    let transmission = if clay { 0.0 } else { material.transmission };
    let mut mesh = TriangulatedMesh::default();
    let surface = PathTracerPbrMaterial {
        base_color: if clay {
            Vec3::splat(0.38)
        } else {
            Vec3::from_array(material.base_color)
        },
        roughness: if clay {
            0.82
        } else {
            (material.roughness + material.scattering * 0.12).clamp(0.0, 1.0)
        },
        transmission,
        ior: material.ior,
        spectral_dispersion: if clay {
            0.0
        } else {
            material.dispersion * (material.ior - 1.0) * 0.07
        },
        ..Default::default()
    };
    let floor = PathTracerPbrMaterial {
        base_color: Vec3::new(0.14, 0.155, 0.175),
        roughness: 0.86,
        ..Default::default()
    };
    let mut rock_vertices = Vec::new();
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for piece in &pieces {
        let base = mesh.positions.len() as u32;
        for vertex in &piece.mesh.vertices {
            let position = vertex.position + piece.world_offset;
            min = min.min(position);
            max = max.max(position);
            mesh.positions.push(position);
            mesh.normals.push(vertex.normal);
            mesh.uvs.push([0.0; 2]);
            rock_vertices.push(*vertex);
        }
        mesh.indices
            .extend(piece.mesh.indices.iter().map(|index| base + index));
    }
    if mesh.indices.is_empty() || !min.is_finite() || !max.is_finite() {
        return Err(RockExportError::Geometry);
    }
    let center = (min + max) * 0.5;
    let radius = (max - min).length().max(0.005) * 0.5;
    let (sin, cos) = turn_deg.to_radians().sin_cos();
    let view_dir = Vec3::new(sin, 0.47, cos).normalize();
    let right = Vec3::Y.cross(view_dir).normalize();
    let up = view_dir.cross(right);
    let frustum_slope = 21.0_f32.to_radians().tan() * 0.80;
    let distance = mesh
        .positions
        .iter()
        .map(|p| {
            let delta = *p - center;
            let screen_extent = delta.dot(right).abs().max(delta.dot(up).abs());
            delta.dot(view_dir) + screen_extent / frustum_slope
        })
        .fold(radius, f32::max);
    let rock_triangle_count = mesh.indices.len() / 3;
    mesh.material_slots.resize(rock_triangle_count, 0);
    let floor_center = Vec3::new(center.x, min.y + radius * 0.0008, center.z);
    let floor_start = mesh.positions.len() as u32;
    mesh.positions.extend(
        [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
            .map(|(x, z)| floor_center + Vec3::new(x, 0.0, z) * (radius * 28.0)),
    );
    mesh.normals.extend([Vec3::Y; 4]);
    mesh.indices
        .extend([0, 1, 2, 0, 2, 3].map(|index| floor_start + index));
    mesh.material_slots.extend([1, 1]);
    let config = PathTracerConfig {
        width,
        height: width,
        samples_per_pixel: samples,
        max_bounces: 12,
        seed: recipe.seed,
        enable_denoiser: true,
        camera: PathTracerCamera {
            eye: center + view_dir * distance,
            target: center,
            up: Vec3::Y,
            fov_degrees: 42.0,
        },
        ..Default::default()
    };
    let scene = PathTracerSceneSettings {
        materials: vec![surface, floor],
        environment: PathTracerEnvironment::Studio,
        sun_light: PathTracerDirectionalLight {
            direction: Vec3::new(-0.87, 0.55, 0.29).normalize(),
            radiance: Vec3::new(8.8, 8.1, 7.3),
            angular_radius_rad: 0.10,
            enabled: true,
        },
        volumes: vec![(transmission > 0.0).then_some(PathTracerVolume {
            attenuation_color: Vec3::from_array(material.attenuation_color),
            attenuation_distance_m: material.attenuation_distance_m,
        })],
        enable_spectral_hero_wavelength: material.dispersion > 0.0 && transmission > 0.0,
        ..Default::default()
    };
    let material_at_hit = |hit: PathTracerSurfaceHit| {
        if clay || hit.triangle >= rock_triangle_count {
            return None;
        }
        let i = hit.triangle * 3;
        let vertices = [mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]]
            .map(|index| &rock_vertices[index as usize]);
        let sample = material.sample(hit.position, interpolate_masks(vertices, hit.barycentric));
        let local_gradient =
            sample.height_gradient - hit.normal * sample.height_gradient.dot(hit.normal);
        Some(PathTracerSurfaceSample {
            base_color: Vec3::from_array(sample.albedo),
            roughness: sample.roughness,
            normal: (hit.normal - local_gradient).normalize_or(hit.normal),
        })
    };
    let hdr = bake_pathtraced_scene_hdr_with_surface(
        &SahBvh::build(&mesh),
        &scene,
        &config,
        Some(&material_at_hit),
    );
    let rgba = tonemap_hdr_to_rgba8(&hdr, config.view_transform, scene.exposure_ev);
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(&rgba, width, width, ExtendedColorType::Rgba8)?;
    Ok(png)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::rock_recipe::{RockFormation, RockOutput};

    #[test]
    fn rockforge_glb_has_baked_maps_and_physical_diamond_ior() {
        let recipe = RockRecipe {
            formation: RockFormation::Diamond,
            output: RockOutput::CutGem,
            diameter_m: 0.04,
            height_m: 0.028,
            ..Default::default()
        };
        let glb = export_rock_glb(&recipe).unwrap();
        let word =
            |offset| u32::from_le_bytes(glb[offset..offset + 4].try_into().unwrap()) as usize;
        assert_eq!(word(8), glb.len());
        let json_end = 20 + word(12);
        let doc: Value = serde_json::from_slice(&glb[20..json_end]).unwrap();
        let optics = &doc["materials"][0]["extensions"];
        assert!((optics["KHR_materials_ior"]["ior"].as_f64().unwrap() - 2.417).abs() < 1e-5);
        assert!(
            optics["KHR_materials_volume"]["thicknessFactor"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert!(
            optics["KHR_materials_dispersion"]["dispersion"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert_eq!(doc["accessors"][0]["type"], "VEC3");
        let images = doc["images"].as_array().unwrap();
        assert_eq!(images.len(), 3);
        for image in images {
            let view = &doc["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
            let start = json_end + 8 + view["byteOffset"].as_u64().unwrap() as usize;
            let end = start + view["byteLength"].as_u64().unwrap() as usize;
            assert!(image::load_from_memory(&glb[start..end]).is_ok());
        }
        assert_eq!(export_rock_glb(&recipe).unwrap(), glb);
        let png = render_rock_reference(&recipe, 24, 4, 35.0).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().width(), 24);
    }
}
