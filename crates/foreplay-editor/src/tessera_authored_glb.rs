// SPDX-License-Identifier: GPL-3.0-only
//! Wave N G3z: authored GLB scene-node geometry for the editor's GPU-driven Tessera view.
//!
//! The Wave L G3w persistent scene node carried only procedural displaced-sphere parameters.
//! This module adds the second, non-procedural path: an ordinary `MeshInstance3D` `IrNode`
//! that stores only a path to a real authored `.glb` (never the vertex arrays). The normal
//! viewport sync calls [`crate::tabs::viewport_3d::resolve_node_tri_mesh`], which dispatches to
//! [`tessera_authored_glb_tri_mesh`] and regenerates the same `TriangulatedMesh` every sync —
//! the same persistent-node contract as the displaced sphere.
//!
//! The loader merges every triangle primitive of every mesh node, baking the glTF node world
//! transforms into positions and inverse-transpose normals. It reuses `foreplay-assets`' GLB
//! parser (`load_glb_or_gltf_bytes`) so no new asset dependency or decoder is introduced. It is
//! deliberately a single static mesh: the GPU-driven hierarchy currently supports one shared
//! DAG geometry per view, so a multi-primitive asset is merged into that one mesh (material
//! boundaries are kept as `material_slots` but the renderer still shades one albedo).

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_assets::glb::{GlbPrimitiveMode, load_glb_or_gltf_bytes};
use foreplay_ir::{IrNode, IrValue, NodeId};
use foreplay_polyamour::TriangulatedMesh;
use serde::Serialize;

/// Scene-node property holding the authored `.glb` path (absolute, or relative to the process
/// working directory). Only the path is persisted in the `.fscn`; the mesh is regenerated at
/// sync time.
pub const TESSERA_AUTHORED_GLB_PROPERTY: &str = "tessera_authored_glb_path";

/// Bounds and counts of the merged authored mesh — receipt metadata, not renderer state.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TesseraAuthoredGlbMeshStats {
    pub path: String,
    pub file_bytes: usize,
    pub nodes_with_mesh: usize,
    pub primitives_total: usize,
    pub primitives_non_triangle: usize,
    pub primitives_merged: usize,
    pub triangles: usize,
    pub vertices: usize,
    pub material_names: Vec<String>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// The path property of an authored-GLB scene node, if present.
#[must_use]
pub fn tessera_authored_glb_node_path(node: &IrNode) -> Option<&str> {
    match node.properties.get(TESSERA_AUTHORED_GLB_PROPERTY) {
        Some(IrValue::String(path)) if !path.is_empty() => Some(path.as_str()),
        _ => None,
    }
}

/// Build the ordinary persistent `MeshInstance3D` node for an authored `.glb`. The node carries
/// only the path (no vertex/index payload) and is inserted through `EditorCommand::InsertNode`.
#[must_use]
pub fn tessera_authored_glb_scene_node(
    id: NodeId,
    name: impl Into<String>,
    glb_path: impl Into<String>,
) -> IrNode {
    let mut properties = BTreeMap::new();
    properties.insert(
        TESSERA_AUTHORED_GLB_PROPERTY.to_string(),
        IrValue::String(glb_path.into()),
    );
    IrNode {
        id,
        name: name.into(),
        class_name: "MeshInstance3D".to_string(),
        parent: None,
        instance_scene: None,
        properties,
        groups: Vec::new(),
    }
}

/// Load a `.glb` (or embedded `.gltf`) into one `TriangulatedMesh` for the viewport scene path.
///
/// All triangle primitives of every mesh node are concatenated after their node world
/// transforms are baked into the vertices; non-triangle primitives are skipped and counted.
/// Fails closed on unreadable files, parse errors, non-finite vertices, or an empty mesh.
pub fn tessera_authored_glb_tri_mesh(
    path: &str,
) -> Result<(TriangulatedMesh, TesseraAuthoredGlbMeshStats), String> {
    let raw = std::fs::read(path).map_err(|error| format!("read authored GLB '{path}': {error}"))?;
    let bytes = raw.len();
    let asset = load_glb_or_gltf_bytes(&raw)
        .map_err(|error| format!("parse authored GLB '{path}': {error}"))?;
    let world = asset.compute_node_world_matrices();

    let mut mesh = TriangulatedMesh::default();
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut nodes_with_mesh = 0usize;
    let mut primitives_total = 0usize;
    let mut primitives_non_triangle = 0usize;
    let mut primitives_merged = 0usize;
    let mut material_names: Vec<String> = Vec::new();

    for node in &asset.nodes {
        let Some(mesh_index) = node.mesh_index else {
            continue;
        };
        let Some(gltf_mesh) = asset.meshes.get(mesh_index) else {
            continue;
        };
        nodes_with_mesh += 1;
        let transform = world[node.index];
        let normal_matrix = transform.inverse().transpose();
        for primitive in &gltf_mesh.primitives {
            primitives_total += 1;
            if primitive.mode != GlbPrimitiveMode::Triangles {
                primitives_non_triangle += 1;
                continue;
            }
            if primitive.positions.is_empty() {
                continue;
            }
            let vertex_count = primitive.positions.len();
            let base = mesh.positions.len() as u32;
            for i in 0..vertex_count {
                let position = transform.transform_point3(Vec3::from(primitive.positions[i]));
                if !position.is_finite() || position.abs().max_element() > 1.0e6 {
                    return Err(format!(
                        "authored GLB '{path}': non-finite or absurdly distant vertex"
                    ));
                }
                min = min.min(position);
                max = max.max(position);
                let normal_source = primitive.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let normal = normal_matrix
                    .transform_vector3(Vec3::from(normal_source))
                    .normalize_or_zero();
                let normal = if normal.length_squared() > 0.5 {
                    normal
                } else {
                    Vec3::Y
                };
                mesh.positions.push(position);
                mesh.normals.push(normal);
                mesh.uvs.push(primitive.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
            }
            let slot = primitive
                .material_index
                .map(|index| index.min(u16::MAX as usize) as u16)
                .unwrap_or(0);
            let mut triangles_added = 0usize;
            match &primitive.indices {
                Some(indices) => {
                    for chunk in indices.chunks_exact(3) {
                        if chunk.iter().all(|&i| (i as usize) < vertex_count) {
                            mesh.indices.extend([
                                base + chunk[0],
                                base + chunk[1],
                                base + chunk[2],
                            ]);
                            mesh.material_slots.push(slot);
                            triangles_added += 1;
                        }
                    }
                }
                None => {
                    let mut i = 0usize;
                    while i + 2 < vertex_count {
                        mesh.indices
                            .extend([base + i as u32, base + i as u32 + 1, base + i as u32 + 2]);
                        mesh.material_slots.push(slot);
                        triangles_added += 1;
                        i += 3;
                    }
                }
            }
            if triangles_added > 0 {
                primitives_merged += 1;
                if let Some(name) = primitive
                    .material_index
                    .and_then(|index| asset.materials.get(index))
                    .and_then(|material| material.name.clone())
                {
                    if !material_names.contains(&name) {
                        material_names.push(name);
                    }
                }
            }
        }
    }

    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err(format!(
            "authored GLB '{path}': no triangle geometry after merging mesh nodes"
        ));
    }

    let triangles = mesh.indices.len() / 3;
    let vertices = mesh.positions.len();
    Ok((
        mesh,
        TesseraAuthoredGlbMeshStats {
            path: path.to_string(),
            file_bytes: bytes,
            nodes_with_mesh,
            primitives_total,
            primitives_non_triangle,
            primitives_merged,
            triangles,
            vertices,
            material_names,
            bounds_min: min.to_array(),
            bounds_max: max.to_array(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrScene;

    fn beech_2_path() -> String {
        format!(
            "{}/../foreplay-player/src/bin/rainline/data/beech-2.glb",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    #[test]
    fn authored_glb_node_round_trips_path_only_and_resolves_to_the_merged_mesh() {
        let path = beech_2_path();
        let node = tessera_authored_glb_scene_node(
            NodeId::new(1, 1).expect("valid node id"),
            "Beech2Authored",
            &path,
        );
        assert_eq!(
            node.properties.len(),
            1,
            "the persistent node stores only the GLB path"
        );
        assert_eq!(tessera_authored_glb_node_path(&node), Some(path.as_str()));
        let scene = IrScene {
            name: "authored GLB node test".into(),
            nodes: [(node.id, node)].into_iter().collect(),
            ..IrScene::default()
        };
        let text = scene.to_fscn_string();
        let round_trip = IrScene::from_fscn_str(&text).expect("scene text parses");
        let round_trip_node = round_trip.nodes.values().next().expect("node persisted");
        assert_eq!(
            tessera_authored_glb_node_path(round_trip_node),
            Some(path.as_str())
        );
        assert!(!text.contains("positions") && !text.contains("indices"));

        let (mesh, stats) =
            tessera_authored_glb_tri_mesh(&path).expect("shipped beech-2.glb loads");
        assert_eq!(stats.triangles, 5_708, "beech-2.glb triangle count");
        assert_eq!(mesh.indices.len(), stats.triangles * 3);
        assert_eq!(stats.vertices, mesh.positions.len());
        assert_eq!(stats.primitives_non_triangle, 0);
        assert!(
            stats.material_names.iter().any(|name| name.contains("Bark"))
                || !stats.material_names.is_empty(),
            "authored materials are reported: {:?}",
            stats.material_names
        );
        assert!(mesh.positions.iter().all(|p| p.is_finite()));
        assert!(mesh.normals.iter().all(|n| n.is_finite()));
        assert!(
            mesh.indices.iter().all(|&i| (i as usize) < mesh.positions.len()),
            "all indices are in range"
        );
    }
}
