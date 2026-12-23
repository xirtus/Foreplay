// SPDX-License-Identifier: GPL-3.0-only
//! Preview and commit RockForge recipes through the shared command session.

use bevy_math::Vec3;
use foreplay_ir::{
    EditorCommand, IrScene, NodeId,
    rock_finish::RockMaterialProfile,
    rock_recipe::{RockRecipe, RockRecipeBinding},
};
use foreplay_polyamour::live_link::{FNV1A_OFFSET_BASIS, FNV1A_PRIME};
use foreplay_terrain::rockforge::cook_rock_asset_preview;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{HarnessSession, rpc::RpcError, terrain_cave_authoring::prepare_terrain_cave_edit};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    recipe: RockRecipe,
    node_id: Option<NodeId>,
    terrain_node_id: Option<NodeId>,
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
    if let Some(terrain_id) = request.terrain_node_id {
        return dispatch_bound_cave(session, method, request, terrain_id, before);
    }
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
            let id = next_source_id(scene)?;
            (
                id,
                binding.insert_command(
                    id,
                    request.name.unwrap_or_else(|| format!("Rock {}", id.index)),
                ),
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

fn next_source_id(scene: &IrScene) -> Result<NodeId, RpcError> {
    let next = scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| RpcError::invalid_params("scene node IDs exhausted"))?;
    NodeId::new(next, 1).ok_or_else(|| RpcError::invalid_params("invalid node ID"))
}

fn dispatch_bound_cave(
    session: &mut HarnessSession,
    method: &str,
    request: Request,
    terrain_id: NodeId,
    before: String,
) -> Result<Value, RpcError> {
    use foreplay_ir::rock_recipe::RockOutput;

    let scene = &session.tree.active_scene;
    let source_id = if let Some(id) = request.node_id {
        let source =
            RockRecipeBinding::from_node(&scene.nodes[&id]).map_err(RpcError::invalid_params)?;
        if !matches!(source.recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
            return Err(RpcError::invalid_params(
                "terrain cave binding requires a cave or tunnel source",
            ));
        }
        id
    } else {
        next_source_id(scene)?
    };

    let prepared =
        prepare_terrain_cave_edit(&scene.nodes, source_id, Some((terrain_id, &request.recipe)))
            .map_err(RpcError::invalid_params)?;
    let vertex_count: usize = prepared
        .meshes
        .values()
        .map(|mesh| mesh.positions_m.len())
        .sum();
    let triangle_count: usize = prepared
        .meshes
        .values()
        .map(|mesh| mesh.triangle_indices.len() / 3)
        .sum();
    let (min, max) = prepared
        .meshes
        .values()
        .flat_map(|mesh| &mesh.positions_m)
        .fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), &point| {
                let point = Vec3::from_array(point);
                (min.min(point), max.max(point))
            },
        );
    let signature = prepared
        .meshes
        .values()
        .flat_map(|mesh| {
            mesh.positions_m
                .iter()
                .flatten()
                .flat_map(|value| value.to_le_bytes())
                .chain(
                    mesh.triangle_indices
                        .iter()
                        .flat_map(|index| index.to_le_bytes()),
                )
        })
        .fold(FNV1A_OFFSET_BASIS, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV1A_PRIME)
        });
    let mut result = json!({
        "committed": false,
        "node_id": request.node_id,
        "terrain_node_id": terrain_id,
        "terrain_node_ids": prepared.terrain_node_ids,
        "mesh_scope": "terrain_replacement",
        "scene_revision": before,
        "recipe": request.recipe,
        "material": RockMaterialProfile::from_recipe(&request.recipe),
        "piece_count": prepared.meshes.len(),
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "bounds_m": [min.to_array(), max.to_array()],
        "geometry_signature": format!("{signature:016x}"),
    });
    if method == "foreplay/rockforge_commit" {
        let mut commands = Vec::new();
        // Existing sources keep their local template. The accepted route lives in terrain world
        // coordinates, as with applying a cave in the editor.
        if request.node_id.is_none() {
            let binding = RockRecipeBinding {
                recipe: request.recipe,
            };
            let name = request
                .name
                .unwrap_or_else(|| format!("Cave {}", source_id.index));
            commands.push(
                binding
                    .insert_command(source_id, name)
                    .map_err(RpcError::invalid_params)?,
            );
        }
        commands.extend(prepared.commands);
        session
            .execute(EditorCommand::Batch {
                label: "Apply RockForge terrain cave".into(),
                commands,
            })
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        result["committed"] = json!(true);
        result["node_id"] = json!(source_id);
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
                "recipe": { "type": "object", "description": "Versioned RockRecipe. Use {} for defaults. With terrain_node_id, provide a cave or tunnel with world-space floor waypoints." },
                "node_id": { "type": "object" },
                "terrain_node_id": { "type": "object", "description": "Optional anchor TerrainRecipe node. Cook all aligned terrain tiles reached by the world-space passage and store the route at the anchor. An existing source keeps its local recipe." },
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

    #[test]
    fn rockforge_bound_cave_rpc_previews_and_commits_one_replacement_surface() {
        use crate::rpc::HarnessRpcServer;
        use foreplay_ir::{
            road::RoadTerrain,
            rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
            terrain_recipe::{
                TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
            },
        };

        let rpc = |session: &mut HarnessSession, method: &str, params: &Value| -> Value {
            let request = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
            serde_json::from_str(&HarnessRpcServer::handle_json(
                session,
                &request.to_string(),
            ))
            .unwrap()
        };
        let field = RoadTerrain {
            width: 25,
            height: 17,
            origin_xz_m: [-6.0, -4.0],
            cell_size_m: 0.5,
            heights_m: (0..17)
                .flat_map(|_| {
                    (0..25).map(|x| (3.5 - (x as f32 * 0.5 - 6.0).abs()).clamp(0.0, 1.2) * 2.25)
                })
                .collect(),
        };
        let terrain_id = NodeId::new(1, 1).unwrap();
        let protected_id = NodeId::new(2, 1).unwrap();
        let mut tile = TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: "north-overlook".into(),
                    center_xz_m: [0.0, 2.8],
                    radius_m: 0.5,
                    elevation_m: 2.7,
                }],
                ..TerrainRecipe::default()
            },
            source: field.clone(),
            residual_m: None,
            terrain: field,
        };
        let mut session = HarnessSession::new(IrScene::new("Limestone tunnel"));
        session
            .execute(tile.insert_command(terrain_id, "Ridge".into()).unwrap())
            .unwrap();
        tile.recipe.features.push(TerrainFeature::ProtectedPad {
            id: "keep-west-portal-sealed".into(),
            center_xz_m: [-3.5, 0.1],
            radius_m: 0.7,
            elevation_m: 0.0,
        });
        session
            .execute(
                tile.insert_command(protected_id, "Protected ridge".into())
                    .unwrap(),
            )
            .unwrap();
        let before = session.tree.active_scene.clone();
        let recipe = RockRecipe {
            output: RockOutput::Tunnel,
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[-4.0, 0.073, 0.1], [4.0, 0.073, 0.1]],
                half_width_m: 0.74,
                headroom_m: 1.8,
                vault_rise_m: 0.19,
                flat_floor_allowance_m: 0.11,
            }],
            ..RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51)
        };

        let mut params =
            json!({"terrain_node_id": terrain_id, "recipe": recipe, "name": "Limestone passage"});
        let preview = rpc(&mut session, "foreplay/rockforge_preview", &params);
        let preview = preview.get("result").unwrap_or_else(|| panic!("{preview}"));
        assert_eq!(preview["mesh_scope"], "terrain_replacement");
        assert!(preview["triangle_count"].as_u64().unwrap() > 768);
        assert_eq!(session.tree.active_scene, before);

        let protected = json!({"terrain_node_id": protected_id, "recipe": recipe});
        let denied = rpc(&mut session, "foreplay/rockforge_commit", &protected);
        assert!(
            denied["error"]["message"]
                .as_str()
                .unwrap()
                .contains("protected")
        );
        assert_eq!(session.tree.active_scene, before);

        params["expected_scene_revision"] = preview["scene_revision"].clone();
        let result = rpc(&mut session, "foreplay/rockforge_commit", &params);
        let result = result.get("result").unwrap_or_else(|| panic!("{result}"));
        assert_eq!(result["committed"], true);
        assert_eq!(result["geometry_signature"], preview["geometry_signature"]);
        let source_id: NodeId = serde_json::from_value(result["node_id"].clone()).unwrap();
        let accepted = session.tree.active_scene.clone();
        let reopened = IrScene::from_fscn_str(&accepted.to_fscn_string()).unwrap();
        assert_eq!(
            RockRecipeBinding::from_node(&reopened.nodes[&source_id])
                .unwrap()
                .recipe,
            recipe
        );
        assert_eq!(
            TerrainRockCaveBindings::from_node(&reopened.nodes[&terrain_id])
                .unwrap()
                .caves[&source_id],
            recipe
        );
        assert!(
            rpc(&mut session, "foreplay/rockforge_commit", &params)
                .get("error")
                .is_some()
        );
        assert_eq!(session.tree.active_scene, accepted);
        assert!(session.undo().unwrap());
        assert_eq!(session.tree.active_scene, before);
        assert!(session.redo().unwrap());
        assert_eq!(session.tree.active_scene, accepted);
    }

    #[test]
    fn rockforge_two_tile_cave_rpc_saves_and_reopens_an_atomic_attachment() {
        use crate::{rpc::HarnessRpcServer, terrain_cave_authoring::committed_terrain_cave_meshes};
        use foreplay_ir::{
            road::RoadTerrain,
            rock_recipe::{RockFormation, RockOutput, RockPassageSpec},
            terrain_recipe::{
                TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
            },
        };
        use std::io::Write;

        let rpc = |session: &mut HarnessSession, method: &str, params: Value| -> Value {
            let request = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
            serde_json::from_str(&HarnessRpcServer::handle_json(
                session,
                &request.to_string(),
            ))
            .unwrap()
        };
        let ridge_tile = |origin: f32| {
            let terrain = RoadTerrain {
                width: 13,
                height: 17,
                origin_xz_m: [origin, -4.0],
                cell_size_m: 0.5,
                heights_m: (0..17)
                    .flat_map(|_| {
                        (0..13).map(move |x| {
                            (3.5 - (origin + x as f32 * 0.5).abs()).clamp(0.0, 1.2) * 2.25
                        })
                    })
                    .collect(),
            };
            TerrainRecipeBinding {
                recipe: TerrainRecipe {
                    features: vec![TerrainFeature::ProtectedPad {
                        id: "ridge-overlook".into(),
                        center_xz_m: [origin + 3.0, 2.8],
                        radius_m: 0.5,
                        elevation_m: 1.125,
                    }],
                    ..TerrainRecipe::default()
                },
                source: terrain.clone(),
                residual_m: None,
                terrain,
            }
        };
        let west = NodeId::new(1, 1).unwrap();
        let east = NodeId::new(2, 1).unwrap();
        let west_tile = ridge_tile(-6.0);
        let east_tile = ridge_tile(0.0);
        let mut protected = east_tile.clone();
        protected
            .recipe
            .features
            .push(TerrainFeature::ProtectedPad {
                id: "keep-east-portal-sealed".into(),
                center_xz_m: [3.5, 0.1],
                radius_m: 0.7,
                elevation_m: 0.0,
            });
        let mut session = HarnessSession::new(IrScene::new("Limestone seam"));
        session
            .execute(west_tile.insert_command(west, "West ridge".into()).unwrap())
            .unwrap();
        session
            .execute(
                protected
                    .insert_command(east, "Protected east ridge".into())
                    .unwrap(),
            )
            .unwrap();
        let recipe = RockRecipe {
            output: RockOutput::Tunnel,
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[-4.0, 0.073, 0.1], [4.0, 0.073, 0.1]],
                half_width_m: 0.74,
                headroom_m: 1.8,
                vault_rise_m: 0.19,
                flat_floor_allowance_m: 0.11,
            }],
            ..RockRecipe::preset(RockFormation::Limestone, 9.0, 3.4, 51)
        };
        let params = json!({"terrain_node_id": west, "recipe": recipe, "name": "Limestone seam"});
        let before = session.tree.active_scene.clone();
        let denied = rpc(&mut session, "foreplay/rockforge_commit", params.clone());
        assert!(
            denied["error"]["message"]
                .as_str()
                .unwrap()
                .contains("protected"),
            "{denied}"
        );
        assert_eq!(session.tree.active_scene, before);

        assert!(session.undo().unwrap());
        session
            .execute(east_tile.insert_command(east, "East ridge".into()).unwrap())
            .unwrap();
        let before = session.tree.active_scene.clone();
        let preview_reply = rpc(&mut session, "foreplay/rockforge_preview", params.clone());
        let preview = preview_reply
            .get("result")
            .unwrap_or_else(|| panic!("{preview_reply}"));
        assert_eq!(preview["terrain_node_ids"], json!([west, east]));
        assert_eq!(session.tree.active_scene, before);
        let mut guarded_commit = params;
        guarded_commit["expected_scene_revision"] = preview["scene_revision"].clone();
        let reply = rpc(&mut session, "foreplay/rockforge_commit", guarded_commit);
        let committed = reply.get("result").unwrap_or_else(|| panic!("{reply}"));
        assert_eq!(committed["committed"], true);
        assert_eq!(
            committed["geometry_signature"],
            preview["geometry_signature"]
        );
        let source: NodeId = serde_json::from_value(committed["node_id"].clone()).unwrap();

        let accepted = session.tree.active_scene.clone();
        let path = std::env::temp_dir().join(format!(
            "foreplay-cave-{}-{}.fscn",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let export = rpc(&mut session, "foreplay/export_fscn", json!({}));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(export["result"]["fscn"].as_str().unwrap().as_bytes())
            .unwrap();
        drop(file);
        let saved = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let reopened = IrScene::from_fscn_str(&saved).unwrap();
        assert_eq!(reopened, accepted);
        assert_eq!(
            TerrainRockCaveBindings::from_node(&reopened.nodes[&west])
                .unwrap()
                .caves[&source],
            recipe
        );
        assert!(
            TerrainRockCaveBindings::from_node(&reopened.nodes[&east])
                .unwrap()
                .caves
                .is_empty()
        );
        let meshes = committed_terrain_cave_meshes(&reopened.nodes);
        assert_eq!(meshes.keys().copied().collect::<Vec<_>>(), [west, east]);
        assert_eq!(meshes, committed_terrain_cave_meshes(&accepted.nodes));

        let mut shortened = recipe;
        shortened.passages[0].waypoints_m[1][0] = -1.8;
        let recovered =
            prepare_terrain_cave_edit(&reopened.nodes, source, Some((west, &shortened))).unwrap();
        assert_eq!(recovered.terrain_node_ids, [west]);
        let uncarved = foreplay_terrain::rockforge::preview_bound_cave_in_scene(
            &east_tile,
            &[],
            reopened.nodes.values(),
        )
        .unwrap();
        assert_eq!(recovered.meshes[&east], uncarved);

        assert!(session.undo().unwrap());
        assert_eq!(session.tree.active_scene, before);
        assert!(session.redo().unwrap());
        assert_eq!(session.tree.active_scene, accepted);
    }
}
