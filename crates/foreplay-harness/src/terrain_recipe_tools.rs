// SPDX-License-Identifier: GPL-3.0-only
//! Preview and commit author-directed terrain through the normal scene command bus.

use std::collections::BTreeMap;

use bevy_math::Vec2;
use foreplay_ir::{
    EditorCommand, IrScene, IrValue, NodeId,
    road::{ROAD_CLASS, ROAD_CROSSING_CLASS, RoadTerrain},
    rock_recipe::{RockRecipe, RockRecipeBinding},
    terrain_recipe::{
        MAX_TERRAIN_FEATURES, ROCK_TERRAIN_GEOLOGY_PROPERTY, TERRAIN_RECIPE_CLASS, TerrainFeature,
        TerrainRecipe, TerrainRecipeBinding,
    },
};
use foreplay_terrain::{
    HeightField, cliffs::CliffSkirtConfig, rockforge::cook_rock_terrain_with_residual,
    terrain_recipe::cook_terrain_recipe_with_residual,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{HarnessSession, rpc::RpcError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TerrainRequest {
    node_id: Option<NodeId>,
    name: Option<String>,
    source: Option<RoadTerrain>,
    residual_m: Option<Vec<f32>>,
    #[serde(default)]
    clear_residual: bool,
    recipe: TerrainRecipe,
    rockforge: Option<RockTerrainRequest>,
    #[serde(default)]
    sample_xz_m: Vec<[f32; 2]>,
    #[serde(default)]
    include_terrain: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RockTerrainRequest {
    feature_id: String,
    points_m: Vec<[f32; 3]>,
    recipe: RockRecipe,
}

pub(crate) fn dispatch(
    session: &mut HarnessSession,
    method: &str,
    params: &Value,
) -> Result<Value, RpcError> {
    let commit = match method {
        "foreplay/terrain_preview" => false,
        "foreplay/terrain_commit" => true,
        _ => return Err(RpcError::method_not_found(method)),
    };
    let request: TerrainRequest = serde_json::from_value(params.clone())
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    if request.sample_xz_m.len() > 512
        || request.sample_xz_m.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(RpcError::invalid_params(
            "terrain preview allows up to 512 finite sample positions",
        ));
    }
    if request
        .name
        .as_ref()
        .is_some_and(|name| name.trim().is_empty() || name.len() > 96)
    {
        return Err(RpcError::invalid_params(
            "terrain recipe name requires 1–96 characters",
        ));
    }
    let scene = &session.tree.active_scene;
    let existing = request
        .node_id
        .map(|id| {
            scene
                .nodes
                .get(&id)
                .ok_or_else(|| RpcError::invalid_params("unknown TerrainRecipe node"))
        })
        .transpose()?;
    if request.clear_residual && request.residual_m.is_some() {
        return Err(RpcError::invalid_params(
            "choose either clear_residual or a new residual_m",
        ));
    }
    let previous = existing
        .map(TerrainRecipeBinding::from_node)
        .transpose()
        .map_err(RpcError::invalid_params)?;
    let source = match &previous {
        Some(binding) => {
            if request
                .source
                .as_ref()
                .is_some_and(|candidate| candidate != &binding.source)
            {
                return Err(RpcError::invalid_params(
                    "an existing recipe reuses its immutable source terrain",
                ));
            }
            if request.name.is_some() {
                return Err(RpcError::invalid_params(
                    "rename the existing recipe through the scene rename command",
                ));
            }
            retain_protected_features(&binding.recipe, &request.recipe)?;
            if binding.recipe.footprint_xz_m == request.recipe.footprint_xz_m {
                binding.source.clone()
            } else {
                binding.terrain.clone()
            }
        }
        None => request
            .source
            .ok_or_else(|| RpcError::invalid_params("provide source terrain for a new recipe"))?,
    };
    let residual = request.residual_m.or_else(|| {
        if request.clear_residual {
            None
        } else {
            previous
                .as_ref()
                .and_then(|binding| binding.residual_m.clone())
        }
    });
    let mut terrain_recipe = request.recipe;
    let previous_geology =
        existing.and_then(|node| node.properties.get(ROCK_TERRAIN_GEOLOGY_PROPERTY));
    let mut geology = match previous_geology {
        None => BTreeMap::new(),
        Some(IrValue::Map(geology)) => geology.clone(),
        Some(_) => {
            return Err(RpcError::invalid_params(
                "invalid RockForge terrain geology binding",
            ));
        }
    };
    let mut rock_report = None;
    let cook = if let Some(rock) = request.rockforge {
        if let Some(index) = terrain_recipe
            .features
            .iter()
            .position(|item| item.id() == rock.feature_id)
        {
            if !geology.contains_key(&rock.feature_id)
                || !matches!(
                    terrain_recipe.features[index],
                    TerrainFeature::Ridge { .. } | TerrainFeature::RockBreak { .. }
                )
            {
                return Err(RpcError::invalid_params(
                    "RockForge feature ID belongs to another terrain feature",
                ));
            }
            terrain_recipe.features.remove(index);
        }
        let built = cook_rock_terrain_with_residual(
            &source,
            &terrain_recipe,
            rock.feature_id.clone(),
            rock.points_m,
            &rock.recipe,
            &CliffSkirtConfig::default(),
            residual.as_deref(),
        )
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        geology.insert(
            rock.feature_id.clone(),
            RockRecipeBinding {
                recipe: rock.recipe,
            }
            .to_value()
            .map_err(RpcError::invalid_params)?,
        );
        rock_report = Some(json!({
            "feature_id": rock.feature_id,
            "cliff_strip_count": built.cliff_skirts.len(),
            "cliff_triangle_count": built.cliff_skirts.iter()
                .map(|skirt| skirt.indices.len() / 3).sum::<usize>(),
        }));
        terrain_recipe = built.recipe;
        built.terrain
    } else {
        cook_terrain_recipe_with_residual(&source, &terrain_recipe, residual.as_deref())
            .map_err(|error| RpcError::invalid_params(error.to_string()))?
    };
    geology.retain(|id, _| {
        terrain_recipe.features.iter().any(|feature| {
            feature.id() == id
                && matches!(
                    feature,
                    TerrainFeature::Ridge { .. } | TerrainFeature::RockBreak { .. }
                )
        })
    });
    let conflicts = overlaps(scene, request.node_id, &cook.terrain)?;
    let visible_before = previous
        .as_ref()
        .map_or(&source, |binding| &binding.terrain);
    let source_field = heightfield(visible_before)?;
    let changed_from_current = cook
        .terrain
        .heights_m
        .iter()
        .zip(&visible_before.heights_m)
        .filter(|(a, b)| a != b)
        .count();
    let terrain_field = heightfield(&cook.terrain)?;
    let samples=request.sample_xz_m.iter().map(|&xz| {
        let p=Vec2::from_array(xz);
        let accepted=p.cmpge(source_field.bounds_min).all()&&p.cmple(source_field.bounds_max()).all();
        json!({
            "xz_m":xz,
            "before_y_m":accepted.then(|| source_field.sample_bilinear(p)),
            "after_y_m":accepted.then(|| terrain_field.sample_bilinear(p)),
            "influence":accepted.then(|| {
                let uv=(p-source_field.bounds_min)/(source_field.bounds_max()-source_field.bounds_min);
                cook.influence.sample_bilinear_uv(uv.x,uv.y)
            })
        })
    }).collect::<Vec<_>>();
    let mut result = json!({
        "node_id":request.node_id, "committed":false,"commit_ready":conflicts.is_empty(),
        "conflicting_nodes":conflicts,"changed_sample_count":cook.changed_sample_count,
        "changed_from_current":changed_from_current,
        "max_delta_m":cook.max_delta_m, "max_added_grade":cook.max_added_grade,
        "accepted_scale":cook.accepted_scale,"outlets":cook.outlets,"drainage":cook.drainage,"samples":samples,
    });
    if request.include_terrain {
        result["terrain"] =
            serde_json::to_value(&cook.terrain).map_err(|e| RpcError::internal(e.to_string()))?;
    }
    if let Some(report) = rock_report {
        result["rockforge"] = report;
    }
    if commit {
        if !conflicts.is_empty() {
            return Err(RpcError::invalid_params(
                "accepted terrain overlaps an existing owner. Keep one owner, or retain the exact accepted tile for a road or crossing",
            ));
        }
        if existing.is_none() && cook.changed_sample_count == 0 {
            return Err(RpcError::invalid_params(
                "terrain recipe made no changes within the editable footprint",
            ));
        }
        let binding = TerrainRecipeBinding {
            recipe: terrain_recipe,
            source,
            residual_m: residual,
            terrain: cook.terrain,
        };
        let (id, command) = match existing {
            Some(node) => (node.id, binding.update_command(node)),
            None => {
                let next = scene
                    .nodes
                    .keys()
                    .map(|id| id.index)
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| RpcError::invalid_params("scene node IDs exhausted"))?;
                let id = NodeId::new(next, 1)
                    .ok_or_else(|| RpcError::invalid_params("invalid terrain recipe node ID"))?;
                (
                    id,
                    binding.insert_command(
                        id,
                        request
                            .name
                            .unwrap_or_else(|| format!("Terrain Recipe {next}")),
                    ),
                )
            }
        };
        let geology = (!geology.is_empty()).then_some(IrValue::Map(geology));
        let command = command.map_err(RpcError::invalid_params)?;
        let command = match command {
            EditorCommand::InsertNode { mut node } => {
                if let Some(geology) = geology {
                    node.properties
                        .insert(ROCK_TERRAIN_GEOLOGY_PROPERTY.into(), geology);
                }
                EditorCommand::InsertNode { node }
            }
            command if previous_geology != geology.as_ref() => EditorCommand::Batch {
                label: "Update RockForge terrain".into(),
                commands: vec![
                    command,
                    EditorCommand::SetProperty {
                        node_id: id,
                        key: ROCK_TERRAIN_GEOLOGY_PROPERTY.into(),
                        old_value: previous_geology.cloned(),
                        new_value: geology,
                    },
                ],
            },
            command => command,
        };
        session
            .execute(command)
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        result["node_id"] = json!(id);
        result["committed"] = json!(true);
    }
    Ok(result)
}

fn retain_protected_features(
    previous: &TerrainRecipe,
    requested: &TerrainRecipe,
) -> Result<(), RpcError> {
    for feature in &previous.features {
        let next = requested
            .features
            .iter()
            .find(|item| item.id() == feature.id());
        let retained = match feature {
            TerrainFeature::ProtectedPad { .. } | TerrainFeature::ProtectedCorridor { .. } => {
                next == Some(feature)
            }
            TerrainFeature::Stream {
                outlet_id,
                points_m,
                ..
            } => matches!(next,
                Some(TerrainFeature::Stream {outlet_id: next_id,points_m: next_points,..})
                if outlet_id==next_id && points_m.last()==next_points.last()),
            TerrainFeature::WeatheredHillside { .. } | TerrainFeature::NaturalizedGround { .. }
                if !feature.drainage_probes().is_empty() =>
            {
                next.is_some_and(|candidate| {
                    std::mem::discriminant(candidate) == std::mem::discriminant(feature)
                        && feature
                            .drainage_probes()
                            .iter()
                            .all(|point| candidate.drainage_probes().contains(point))
                })
            }
            _ => true,
        };
        if !retained {
            return Err(RpcError::invalid_params(format!(
                "reroll must retain the protected surface, drainage probe or named stream outlet for {}",
                feature.id()
            )));
        }
    }
    Ok(())
}

fn heightfield(source: &RoadTerrain) -> Result<HeightField, RpcError> {
    HeightField::from_data(
        source.width,
        source.height,
        Vec2::from_array(source.origin_xz_m),
        source.cell_size_m,
        source.heights_m.clone(),
    )
    .map_err(|error| RpcError::invalid_params(error.to_string()))
}

fn overlaps(
    scene: &IrScene,
    id: Option<NodeId>,
    candidate: &RoadTerrain,
) -> Result<Vec<NodeId>, RpcError> {
    let mut found = Vec::new();
    for (&other_id, node) in &scene.nodes {
        if id == Some(other_id) {
            continue;
        }
        let (existing, allow_equal) = match node.class_name.as_str() {
            TERRAIN_RECIPE_CLASS => (
                Some(
                    TerrainRecipeBinding::from_node(node)
                        .map_err(RpcError::invalid_params)?
                        .terrain,
                ),
                false,
            ),
            ROAD_CLASS | ROAD_CROSSING_CLASS => (
                RoadTerrain::from_node(node).map_err(RpcError::invalid_params)?,
                true,
            ),
            _ => continue,
        };
        if let Some(existing) = existing
            && candidate.overlaps_interior(&existing)
            && (!allow_equal || candidate != &existing)
        {
            found.push(other_id);
        }
    }
    Ok(found)
}

pub(crate) fn schemas() -> Vec<Value> {
    let pair = json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2});
    let triple = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3});
    let feature = json!({"type":"object","required":["kind","id"],
        "allOf":[{"if":{"properties":{"kind":{"const":"naturalized_ground"}}},
                   "then":{"required":["profile","strength"]}},
                  {"if":{"properties":{"kind":{"const":"ground_sculpt"}}},
                   "then":{"required":["strokes"]}}],
        "properties":{
        "kind":{"enum":["ridge","stream","rock_break","protected_pad","protected_corridor","weathered_hillside","naturalized_ground","ground_sculpt"]},
        "id":{"type":"string","maxLength":64},
        "points_m":{"type":"array","minItems":2,"maxItems":128,"items":triple},
        "half_width_m":{"type":"number","exclusiveMinimum":0},
        "height_m":{"type":"number","exclusiveMinimum":0},
        "depth_m":{"type":"number","exclusiveMinimum":0},
        "outlet_id":{"type":"string","maxLength":64},
        "center_xz_m":pair,"radius_m":{"type":"number","exclusiveMinimum":0},
        "elevation_m":{"type":"number"},
        "points_xz_m":{"type":"array","minItems":2,"maxItems":128,"items":pair},
        "channel_depth_m":{"type":"number","minimum":0,"maximum":32},
        "channel_area_m2":{"type":"number","minimum":1,"maximum":1000000},
        "terrace_rise_m":{"type":"number","minimum":0.1,"maximum":64},
        "terrace_strength":{"type":"number","minimum":0,"maximum":1},
        "rock_relief_m":{"type":"number","minimum":0,"maximum":8},
        "profile":{"enum":["meadow","forest","desert","maintained_grade"]},
        "strength":{"type":"number","exclusiveMinimum":0,"maximum":1},
        "wind_direction_deg":{"type":"number","minimum":0,"exclusiveMaximum":360,"default":0},
        "drainage_probes_xz_m":{"type":"array","maxItems":16,"items":pair},
        "strokes":{"type":"array","minItems":1,"maxItems":foreplay_ir::terrain_recipe::MAX_TERRAIN_BRUSH_STROKES,
            "items":{"type":"object","required":["center_xz_m","radius_m","strength_m"],"additionalProperties":false,
                     "properties":{"center_xz_m":pair,"radius_m":{"type":"number","minimum":0.1,"maximum":96},
                                   "strength_m":{"type":"number","minimum":-16,"maximum":16}}}}
    }});
    let recipe = json!({"type":"object","required":["features"],"additionalProperties":false,"properties":{
        "version":{"const":1},"seed":{"type":"integer","minimum":0},
        "footprint_xz_m":{"type":"array","maxItems":64,"items":pair},
        "max_delta_m":{"type":"number","minimum":0.01,"maximum":256},
        "max_added_grade":{"type":"number","minimum":0.01,"maximum":12},
        "features":{"type":"array","maxItems":MAX_TERRAIN_FEATURES,"items":feature}
    }});
    let source = json!({"type":"object","required":["width","height","origin_xz_m","cell_size_m","heights_m"],
        "properties":{
            "width":{"type":"integer","minimum":3},"height":{"type":"integer","minimum":3},
            "origin_xz_m":pair,"cell_size_m":{"type":"number","exclusiveMinimum":0},
            "heights_m":{"type":"array","maxItems":foreplay_ir::road::MAX_ROAD_TERRAIN_SAMPLES,"items":{"type":"number"}}
        }
    });
    let input = json!({
        "type":"object","required":["recipe"],"additionalProperties":false,
        "properties":{
            "node_id":{"type":"object","required":["index","generation"],"properties":{
                "index":{"type":"integer","minimum":0}, "generation":{"type":"integer","minimum":1}
            }},
            "name":{"type":"string","minLength":1,"maxLength":96},
            "residual_m":{"type":"array","items":{"type":"number"},"maxItems":foreplay_ir::road::MAX_ROAD_TERRAIN_SAMPLES,
                "description":"Optional row-major metre proposal, aligned to the source terrain grid."},
            "clear_residual":{"type":"boolean","default":false},
            "source":source,"recipe":recipe,
            "rockforge":{
                "type":"object","required":["feature_id","points_m","recipe"],
                "additionalProperties":false,
                "properties":{
                    "feature_id":{"type":"string","maxLength":64},
                    "points_m":{"type":"array","minItems":2,"maxItems":128,"items":triple},
                    "recipe":{"type":"object","description":"RockRecipe with a mountain or cliff output."}
                }
            },
            "sample_xz_m":{"type":"array","maxItems":512,"items":pair},
            "include_terrain":{"type":"boolean","default":false}
        }
    });
    [
        ("foreplay/terrain_preview","Evaluate terrain landforms, hillside erosion, naturalized ground profiles, protected surfaces, named outlets and owner conflicts without changing the scene."),
        ("foreplay/terrain_commit","Cook and save the accepted terrain and its immutable source through one undoable scene command. Use node_id for a scoped reroll."),
    ].into_iter().map(|(name,description)|json!({"name":name,"description":description,"inputSchema":input})).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpc::HarnessRpcServer;

    fn call(session: &mut HarnessSession, method: &str, params: Value) -> Value {
        let request = json!({"id":1,"jsonrpc":"2.0","method":method,"params":params});
        serde_json::from_str(&HarnessRpcServer::handle_json(
            session,
            &request.to_string(),
        ))
        .unwrap()
    }

    fn source() -> RoadTerrain {
        RoadTerrain {
            width: 81,
            height: 65,
            origin_xz_m: [-40.0, -32.0],
            cell_size_m: 1.0,
            heights_m: (-32..=32)
                .flat_map(|z| (-40..=40).map(move |x| 2.0 - z as f32 * 0.1 + x as f32 * 0.004))
                .collect(),
        }
    }

    fn recipe() -> Value {
        json!({
            "version":1,"seed":52,"footprint_xz_m":[[-28.0,-24.0],[25.0,-24.0],[25.0,24.0],[-28.0,24.0]],
            "max_delta_m":3.0,"max_added_grade":1.0,
            "features":[
              {"kind":"ridge","id":"ridge-a","points_m":[[-13.0,3.55,-16.0],[-13.0,0.35,16.0]],"half_width_m":6.0,"height_m":1.8},
              {"kind":"stream","id":"stream-a","outlet_id":"estuary","points_m":[[12.0,3.0,-20.0],[12.0,1.0,0.0],[12.0,-1.0,20.0]],"half_width_m":3.0,"depth_m":1.1},
              {"kind":"rock_break","id":"cut-a","points_m":[[-21.0,3.12,-12.0],[-21.0,1.12,8.0]],"half_width_m":3.0,"height_m":0.75},
              {"kind":"protected_pad","id":"station-pad","center_xz_m":[-10.0,-2.0],"radius_m":1.0,"elevation_m":2.16}
            ]
        })
    }

    #[test]
    fn hillside_weathering_preview_and_commit_preserve_a_corridor_and_outlet() {
        let mut session = HarnessSession::new(IrScene::new("Hillside weathering fixture"));
        let mut base = source();
        for (i, height) in base.heights_m.iter_mut().enumerate() {
            // A connected gully at x=0, with open drainage at the south edge.
            let x = i as i32 % base.width as i32 - 40;
            *height += x.abs() as f32 * 0.16;
        }
        let recipe = json!({
            "seed":27,"max_delta_m":1.0,"max_added_grade":0.25,
            "footprint_xz_m":[[-29,-25],[29,-25],[29,25],[-29,25]],
            "features":[
                {"kind":"weathered_hillside","id":"hillside",
                 "channel_depth_m":0.35,"channel_area_m2":26.0,"terrace_rise_m":1.5,
                 "terrace_strength":0.55,"rock_relief_m":0.19,"drainage_probes_xz_m":[[0,-18]]},
                {"kind":"protected_corridor","id":"road",
                 "points_xz_m":[[13,-21],[13,16],[18,21]],"radius_m":2.0}
            ]
        });
        let input = json!({"source":base,"recipe":recipe,"include_terrain":true,
            "sample_xz_m":[[14.7,9.2],[-37,20],[0,4]]});
        let preview = call(&mut session, "foreplay/terrain_preview", input.clone());
        assert!(preview["error"].is_null(), "{preview}");
        let result = &preview["result"];
        assert!(result["changed_sample_count"].as_u64().unwrap() > 1500);
        assert!(result["max_delta_m"].as_f64().unwrap() > 0.1);
        println!(
            "weathered hillside: {} changed samples, {} m peak relief, {} added grade, outlet {:?}",
            result["changed_sample_count"],
            result["max_delta_m"],
            result["max_added_grade"],
            result["drainage"][0]["after"],
        );
        for i in [0, 1] {
            assert_eq!(
                result["samples"][i]["before_y_m"],
                result["samples"][i]["after_y_m"]
            );
            assert_eq!(result["samples"][i]["influence"], 0.0);
        }
        assert_eq!(
            result["drainage"][0]["before"],
            result["drainage"][0]["after"]
        );
        assert_eq!(result["drainage"][0]["reaches_boundary"], true);
        assert!(session.tree.active_scene.nodes.is_empty());
        let committed = call(&mut session, "foreplay/terrain_commit", input);
        assert!(committed["error"].is_null(), "{committed}");
        assert_eq!(result["terrain"], committed["result"]["terrain"]);
        let reopened = IrScene::from_fscn_str(&session.tree.active_scene.to_fscn_string()).unwrap();
        let node = reopened.nodes.values().next().unwrap();
        let binding = TerrainRecipeBinding::from_node(node).unwrap();
        assert_eq!(
            binding.recipe,
            serde_json::from_value(recipe.clone()).unwrap()
        );
        let mut no_probe = recipe.clone();
        no_probe["features"][0]["drainage_probes_xz_m"] = json!([]);
        let reroll = call(
            &mut session,
            "foreplay/terrain_commit",
            json!({"node_id":committed["result"]["node_id"],"recipe":no_probe}),
        );
        assert!(
            reroll["error"]["message"]
                .as_str()
                .unwrap()
                .contains("drainage probe")
        );
        let mut invalid = recipe;
        invalid["features"].as_array_mut().unwrap().pop();
        let reroll = call(
            &mut session,
            "foreplay/terrain_commit",
            json!({"node_id":committed["result"]["node_id"],"recipe":invalid}),
        );
        assert!(
            reroll["error"]["message"]
                .as_str()
                .unwrap()
                .contains("protected surface")
        );
        assert!(session.undo().unwrap());
        assert!(session.tree.active_scene.nodes.is_empty());
    }

    #[test]
    fn rockforge_ridge_commits_real_terrain_and_keeps_authored_geology_on_reload() {
        let mut session = HarnessSession::new(IrScene::new("RockForge mountain fixture"));
        let rock = foreplay_ir::rock_recipe::RockRecipe {
            output: foreplay_ir::rock_recipe::RockOutput::Mountain,
            diameter_m: 12.0,
            height_m: 2.0,
            ..Default::default()
        };
        let input = json!({
            "source": source(),
            "recipe": { "features": [] },
            "rockforge": {
                "feature_id": "rockforge-ridge",
                "points_m": [[-13.0,3.55,-16.0],[-13.0,0.35,16.0]],
                "recipe": rock,
            },
            "include_terrain": true,
        });
        let preview = call(&mut session, "foreplay/terrain_preview", input.clone());
        assert!(preview["error"].is_null(), "{preview}");
        assert!(session.tree.active_scene.nodes.is_empty());
        assert!(preview["result"]["changed_sample_count"].as_u64().unwrap() > 0);
        let committed = call(&mut session, "foreplay/terrain_commit", input);
        assert!(committed["error"].is_null(), "{committed}");
        assert_eq!(preview["result"]["terrain"], committed["result"]["terrain"]);
        let reopened = IrScene::from_fscn_str(&session.tree.active_scene.to_fscn_string()).unwrap();
        let node = reopened.nodes.values().next().unwrap();
        let terrain = TerrainRecipeBinding::from_node(node).unwrap();
        assert!(
            matches!(&terrain.recipe.features[..], [TerrainFeature::Ridge { id, .. }] if id == "rockforge-ridge")
        );
        let IrValue::Map(geology) = &node.properties[ROCK_TERRAIN_GEOLOGY_PROPERTY] else {
            panic!("expected RockForge geology metadata");
        };
        assert_eq!(
            RockRecipeBinding::from_value(&geology["rockforge-ridge"])
                .unwrap()
                .recipe,
            rock
        );
        assert!(session.undo().unwrap());
        assert!(session.tree.active_scene.nodes.is_empty());
    }

    #[test]
    fn terrain_recipe_tools_preview_commit_reroll_and_reload() {
        let mut session = HarnessSession::new(IrScene::new("Terrain recipe fixture"));
        let tools = call(&mut session, "tools/list", json!({}));
        assert!(
            tools["result"]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["name"] == "foreplay/terrain_commit")
        );
        let before = session.tree.active_scene.to_fscn_string();
        let terrain = source();
        let residual = vec![0.02_f32; terrain.heights_m.len()];
        let recipe = recipe();
        let input = json!({"name":"Arrival reach","source":terrain,"recipe":recipe,"residual_m":residual,
            "include_terrain":true,"sample_xz_m":[[-13.0,0.0],[-10.0,-2.0],[-38.0,31.0],[12.0,2.0]]});
        let preview = call(
            &mut session,
            "tools/call",
            json!({"name":"foreplay/terrain_preview","arguments":input}),
        );
        assert!(preview.get("error").is_none(), "{preview}");
        let payload = &preview["result"]["structuredContent"];
        assert!(payload["commit_ready"].as_bool().unwrap());
        assert!(payload["changed_sample_count"].as_u64().unwrap() > 100);
        assert_eq!(payload["outlets"][0]["outlet_id"], "estuary");
        assert_eq!(
            payload["samples"][1]["before_y_m"],
            payload["samples"][1]["after_y_m"]
        );
        assert_eq!(payload["samples"][1]["influence"], 0.0);
        assert_eq!(
            payload["samples"][2]["before_y_m"],
            payload["samples"][2]["after_y_m"]
        );
        assert_eq!(session.tree.active_scene.to_fscn_string(), before);

        let committed = call(&mut session, "foreplay/terrain_commit", input);
        assert!(committed.get("error").is_none(), "{committed}");
        let id: NodeId = serde_json::from_value(committed["result"]["node_id"].clone()).unwrap();
        assert_eq!(payload["terrain"], committed["result"]["terrain"]);
        let old = TerrainRecipeBinding::from_node(&session.tree.active_scene.nodes[&id]).unwrap();
        let saved = session.tree.active_scene.to_fscn_string();
        let reopened = IrScene::from_fscn_str(&saved).unwrap();
        assert_eq!(
            old,
            TerrainRecipeBinding::from_node(&reopened.nodes[&id]).unwrap()
        );

        let mut replacement = recipe.clone();
        replacement["features"][1]["outlet_id"] = json!("different-outlet");
        let invalid = call(
            &mut session,
            "foreplay/terrain_commit",
            json!({"node_id":id,"recipe":replacement}),
        );
        assert!(invalid.get("error").is_some(), "{invalid}");
        assert_eq!(session.tree.active_scene.to_fscn_string(), saved);

        let mut scoped = recipe;
        scoped["seed"] = json!(512);
        scoped["footprint_xz_m"] = json!([[0.0, -24.0], [25.0, -24.0], [25.0, 24.0], [0.0, 24.0]]);
        let rerolled = call(
            &mut session,
            "foreplay/terrain_commit",
            json!({"node_id":id,"recipe":scoped}),
        );
        assert!(rerolled.get("error").is_none(), "{rerolled}");
        let new = TerrainRecipeBinding::from_node(&session.tree.active_scene.nodes[&id]).unwrap();
        assert_eq!(new.source, old.terrain);
        assert_eq!(new.residual_m, Some(residual));
        assert_eq!(
            new.terrain.heights_m[27 + 32 * 81],
            old.terrain.heights_m[27 + 32 * 81]
        );
        assert!(session.undo().unwrap());
        assert_eq!(session.tree.active_scene.to_fscn_string(), saved);
        assert!(session.undo().unwrap());
        assert_eq!(session.tree.active_scene.to_fscn_string(), before);
    }
}
