// SPDX-License-Identifier: MPL-2.0
//! Geometry and portable UVs for authored RockForge recipes.

use crate::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind, TriangulatedMesh,
};
use bevy_math::Vec3;
use foreplay_core::rock_forge::{FracturedRockPiece, RockError, cook_rock_recipe};
use foreplay_ir::rock_recipe::RockRecipe;
use std::collections::HashMap;

pub const ROCK_MASKS: [&str; 7] = [
    "mineral",
    "deposition",
    "crevice_ao",
    "fracture_age",
    "moisture",
    "strata",
    "erosion",
];

/// Cook the same piece geometry for SOPs, scene previews, and web export.
pub fn cook_rock_geometry(recipe: &RockRecipe) -> Result<GeoDetail, RockError> {
    let pieces = cook_rock_recipe(recipe)?;
    Ok(assemble_rock_geometry(&pieces))
}

/// Assemble local pieces, including terrain-owned output, into one attributed geometry.
pub fn assemble_rock_geometry(pieces: &[FracturedRockPiece]) -> GeoDetail {
    let mut geometry = GeoDetail::new();
    for name in ROCK_MASKS {
        geometry.ensure_attr(AttrDomain::Point, name, AttrType::F32, AttrInterpRule::Lerp);
    }
    let columns = (pieces.len() as f32).sqrt().ceil().max(1.0);
    for (slot, piece) in pieces.iter().enumerate() {
        let base_point = geometry.point_count as u32;
        let radius = piece.mesh.bounds_radius_m.max(f32::EPSILON);
        let atlas_cell = [slot as f32 % columns, (slot as f32 / columns).floor()];
        for vertex in &piece.mesh.vertices {
            let point = geometry.add_point(vertex.position + piece.world_offset) as usize;
            let masks = [
                vertex.mineral,
                vertex.deposition,
                vertex.crevice_ao,
                vertex.fracture_age,
                vertex.moisture,
                vertex.strata,
                vertex.erosion,
            ];
            for (name, value) in ROCK_MASKS.into_iter().zip(masks) {
                if let Some(AttrColumn::F32(column)) = geometry.point_attrs.get_mut(name) {
                    column.set(point, value);
                }
            }
        }
        for tri in piece.mesh.indices.chunks_exact(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|index| &piece.mesh.vertices[index as usize]);
            let normal = (b.position - a.position).cross(c.position - a.position);
            let uvs = [a, b, c]
                .map(|vertex| project_uv(vertex.position, radius, normal, atlas_cell, columns));
            let primitive = geometry.add_polygon(
                &[
                    base_point + tri[0],
                    base_point + tri[1],
                    base_point + tri[2],
                ],
                &uvs,
                Some(&[a.normal, b.normal, c.normal]),
                u32::from(piece.mesh.response_card_id),
                true,
            );
            if let Some(AttrColumn::I32(column)) = geometry.prim_attrs.get_mut("fracture_piece_id")
            {
                column.set(primitive, piece.cell_index as i32);
            }
        }
    }
    geometry.rebuild_edge_table();
    geometry
}

fn project_uv(
    position: Vec3,
    radius: f32,
    normal: Vec3,
    atlas_cell: [f32; 2],
    columns: f32,
) -> [f32; 2] {
    let axes = normal.abs();
    let (column, side, u, v) = if axes.x >= axes.y && axes.x >= axes.z {
        (0.0, normal.x, -position.z, position.y)
    } else if axes.y >= axes.z {
        (1.0, normal.y, position.x, -position.z)
    } else {
        (2.0, normal.z, position.x, position.y)
    };
    let row = if side.is_sign_negative() { 1.0 } else { 0.0 };
    let signed_u = if side.is_sign_negative() { -u } else { u };
    let inset = 0.48 / radius;
    [
        (atlas_cell[0] + (column + 0.5 + signed_u * inset) / 3.0) / columns,
        (atlas_cell[1] + (row + 0.5 + v * inset) / 2.0) / columns,
    ]
}

/// Indexed mesh with masks in vertex order. UV and normal seams retain separate vertices.
#[derive(Clone, Debug, Default)]
pub struct RockPreviewMesh {
    pub triangles: TriangulatedMesh,
    pub masks: Vec<[f32; ROCK_MASKS.len()]>,
}

impl RockPreviewMesh {
    pub fn from_cooked_geometry(geometry: &GeoDetail) -> Self {
        let mut preview = Self::default();
        let normals = geometry.vertex_attrs.get("N");
        let uvs = geometry.vertex_attrs.get("uv0");
        let materials = geometry.prim_attrs.get("material_id");
        let masks = ROCK_MASKS.map(|name| geometry.point_attrs.get(name));
        let mut corners = HashMap::new();
        for (index, primitive) in geometry.primitives.iter().enumerate() {
            let GeoPrimKind::Polygon {
                vert_start,
                vert_count: 3,
            } = *primitive
            else {
                continue;
            };
            for corner in vert_start as usize..vert_start as usize + 3 {
                let point = geometry.vertex_point_ref(corner);
                let normal = match normals {
                    Some(AttrColumn::Vec3(column)) => {
                        column.get(corner).unwrap_or(Vec3::Y.to_array())
                    }
                    _ => Vec3::Y.to_array(),
                };
                let uv = match uvs {
                    Some(AttrColumn::Vec2(column)) => column.get(corner).unwrap_or_default(),
                    _ => [0.0; 2],
                };
                let key = (point, normal.map(f32::to_bits), uv.map(f32::to_bits));
                let index = *corners.entry(key).or_insert_with(|| {
                    let index = preview.triangles.positions.len() as u32;
                    preview
                        .triangles
                        .positions
                        .push(geometry.point_position(point as usize));
                    preview.triangles.normals.push(Vec3::from_array(normal));
                    preview.triangles.uvs.push(uv);
                    preview.masks.push(masks.map(|column| match column {
                        Some(AttrColumn::F32(column)) => {
                            column.get(point as usize).unwrap_or_default()
                        }
                        _ => 0.0,
                    }));
                    index
                });
                preview.triangles.indices.push(index);
            }
            let material = match materials {
                Some(AttrColumn::U32(column)) => column.get(index).unwrap_or_default() as u16,
                _ => 0,
            };
            preview.triangles.material_slots.push(material);
        }
        preview
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SopCache, SopDag, SopOp, WrangleEvalContext};
    use foreplay_ir::rock_recipe::{RockFormation, RockOutput};

    #[test]
    fn rock_recipe_sop_keeps_shard_transforms_and_portable_attributes() {
        let recipe = RockRecipe {
            output: RockOutput::FractureKit,
            subdivisions: 6,
            fracture_count: Some(5),
            ..RockRecipe::preset(RockFormation::ColumnarBasalt, 2.6, 3.4, 71)
        };
        let expected = cook_rock_recipe(&recipe).unwrap();
        let mut dag = SopDag::new();
        let source = dag.add_node(
            "RockForge",
            SopOp::RockRecipeSop {
                recipe: recipe.clone(),
            },
        );
        dag.set_display_node(source).unwrap();
        let persisted = serde_json::to_string(&dag).unwrap();
        let dag: SopDag = serde_json::from_str(&persisted).unwrap();
        let geometry = dag
            .cook(&mut SopCache::new(), &[], &WrangleEvalContext::default())
            .unwrap();
        let Some(AttrColumn::I32(ids)) = geometry.prim_attrs.get("fracture_piece_id") else {
            panic!("piece IDs are missing");
        };
        let mut point = 0;
        let mut triangle = 0;
        for piece in expected {
            assert_eq!(
                geometry.point_position(point),
                piece.mesh.vertices[0].position + piece.world_offset
            );
            assert_eq!(ids.get(triangle), Some(piece.cell_index as i32));
            point += piece.mesh.vertices.len();
            triangle += piece.mesh.indices.len() / 3;
        }
        let preview = RockPreviewMesh::from_cooked_geometry(&geometry);
        let direct = RockPreviewMesh::from_cooked_geometry(&cook_rock_geometry(&recipe).unwrap());
        assert_eq!(preview.triangles, direct.triangles);
        assert_eq!(preview.masks, direct.masks);
        assert!(preview.triangles.positions.len() < preview.triangles.indices.len());
        assert!(
            preview
                .triangles
                .uvs
                .iter()
                .flatten()
                .all(|v| (0.0..=1.0).contains(v))
        );
        assert!(
            preview
                .triangles
                .uvs
                .windows(2)
                .any(|window| window[0] != window[1])
        );
    }
}
