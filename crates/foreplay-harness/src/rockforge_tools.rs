// SPDX-License-Identifier: GPL-3.0-only
//! Preview and commit RockForge recipes through the shared command session.

use bevy_math::Vec3;
use foreplay_ir::{
    IrScene, NodeId,
    rock_finish::RockMaterialProfile,
    rock_recipe::{RockRecipe, RockRecipeBinding},
};
use foreplay_terrain::rockforge::cook_rock_asset_preview;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{HarnessSession, rpc::RpcError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    recipe: RockRecipe,
    node_id: Option<NodeId>,
    name: Option<String>,
    expected_scene_revision: Option<String>,
}

pub(crate) fn dispatch(
    session: &mut HarnessSession,
    method: &str,
    params: &Value,
) -> Result<Value, RpcError> {
    let request: Request = serde_json::from_value(params.clone())
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    let scene = &session.tree.active_scene;
    let before = scene_revision(scene);
    if request
        .expected_scene_revision
        .as_ref()
        .is_some_and(|expected| *expected != before)
    {
        return Err(RpcError::invalid_params(
            "RockForge preview revision no longer matches the scene",
        ));
    }
    let existing = request
        .node_id
        .map(|id| {
            let node = scene
                .nodes
                .get(&id)
                .ok_or_else(|| RpcError::invalid_params("unknown RockForge node"))?;
            RockRecipeBinding::from_node(node).map_err(RpcError::invalid_params)?;
            Ok(node)
        })
        .transpose()?;
    if request
        .name
        .as_ref()
        .is_some_and(|name| name.trim().is_empty() || name.len() > 96)
    {
        return Err(RpcError::invalid_params(
            "RockForge names require 1–96 characters",
        ));
    }
    if existing.is_some() && request.name.is_some() {
        return Err(RpcError::invalid_params(
            "rename a RockForge node through the scene rename command",
        ));
    }
    request
        .recipe
        .validate()
        .map_err(RpcError::invalid_params)?;
    let pieces = cook_rock_asset_preview(&request.recipe).map_err(RpcError::invalid_params)?;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut signature = Vec::new();
    let mut vertex_count = 0;
    let mut triangle_count = 0;
    for piece in &pieces {
        signature.extend((piece.cell_index as u64).to_le_bytes());
        for vertex in &piece.mesh.vertices {
            let position = vertex.position + piece.world_offset;
            min = min.min(position);
            max = max.max(position);
            signature.extend(position.to_array().into_iter().flat_map(f32::to_le_bytes));
        }
        signature.extend(
            piece
                .mesh
                .indices
                .iter()
                .flat_map(|index| index.to_le_bytes()),
        );
        vertex_count += piece.mesh.vertices.len();
        triangle_count += piece.mesh.indices.len() / 3;
    }
    if triangle_count == 0 || !min.is_finite() || !max.is_finite() {
        return Err(RpcError::invalid_params(
            "RockForge did not cook a nonempty finite mesh",
        ));
    }
    let mut result = json!({
        "committed": false,
        "node_id": request.node_id,
        "scene_revision": before,
        "recipe": request.recipe,
        "material": RockMaterialProfile::from_recipe(&request.recipe),
        "piece_count": pieces.len(),
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "bounds_m": [min.to_array(), max.to_array()],
        "geometry_signature": format!("{:016x}", foreplay_export::fnv1a_64(&signature)),
    });
    if method == "foreplay/rockforge_commit" {
        let binding = RockRecipeBinding {
            recipe: request.recipe,
        };
        let (id, command) = if let Some(node) = existing {
            (node.id, binding.update_command(node))
        } else {
            let next = scene
                .nodes
                .keys()
                .map(|id| id.index)
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| RpcError::invalid_params("scene node IDs exhausted"))?;
            let id =
                NodeId::new(next, 1).ok_or_else(|| RpcError::invalid_params("invalid node ID"))?;
            (
                id,
                binding.insert_command(id, request.name.unwrap_or_else(|| format!("Rock {next}"))),
            )
        };
        session
            .execute(command.map_err(RpcError::invalid_params)?)
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        result["committed"] = json!(true);
        result["node_id"] = json!(id);
        result["scene_revision"] = json!(scene_revision(&session.tree.active_scene));
    }
    Ok(result)
}

fn scene_revision(scene: &IrScene) -> String {
    format!(
        "{:016x}",
        foreplay_export::fnv1a_64(scene.to_fscn_string().as_bytes())
    )
}

pub(crate) fn schemas() -> Vec<Value> {
    [
        ("foreplay/rockforge_preview", "Validate and cook a RockForge recipe without changing the scene."),
        ("foreplay/rockforge_commit", "Cook a RockForge recipe and insert or update it as one undoable command."),
    ].into_iter().map(|(name, description)| json!({
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "required": ["recipe"],
            "additionalProperties": false,
            "properties": {
                "recipe": { "type": "object", "description": "Versioned RockRecipe. Use {} for defaults." },
                "node_id": { "type": "object" },
                "name": { "type": "string" },
                "expected_scene_revision": { "type": "string", "description": "Optional scene revision returned by preview." }
            }
        }
    })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rockforge_preview_commit_roundtrip_and_stale_guard() {
        let mut session = HarnessSession::new(IrScene::new("RockForge"));
        let params = json!({ "recipe": RockRecipe::default(), "name": "Layered sandstone" });
        let preview = dispatch(&mut session, "foreplay/rockforge_preview", &params).unwrap();
        assert!(session.tree.active_scene.nodes.is_empty());
        let mut commit = params;
        commit["expected_scene_revision"] = preview["scene_revision"].clone();
        let result = dispatch(&mut session, "foreplay/rockforge_commit", &commit).unwrap();
        assert_eq!(result["geometry_signature"], preview["geometry_signature"]);
        assert_eq!(result["committed"], true);
        let text = session.tree.active_scene.to_fscn_string();
        let loaded = IrScene::from_fscn_str(&text).unwrap();
        let node = loaded.nodes.values().next().unwrap();
        assert_eq!(
            RockRecipeBinding::from_node(node).unwrap().recipe,
            RockRecipe::default()
        );
        assert!(dispatch(&mut session, "foreplay/rockforge_commit", &commit).is_err());
        assert!(session.undo().unwrap());
        assert!(session.tree.active_scene.nodes.is_empty());
        assert!(session.redo().unwrap());
        assert_eq!(session.tree.active_scene.nodes.len(), 1);
    }
}
