// SPDX-License-Identifier: GPL-3.0-only
//! Road authoring through the same scene transaction used by the editor.

use crate::{HarnessSession, rpc::RpcError};
use bevy_math::{Vec2, Vec3};
use foreplay_core::surface_water::SurfaceWater;
use foreplay_ir::{
    EditorCommand, IrNode, IrValue, NodeId,
    road::{
        BmxTrailProfile, ROAD_CLASS, ROAD_CROSSING_CLASS, ROAD_JUNCTION_PROPERTY,
        ROAD_MARKINGS_PROPERTY, ROAD_NEPTUNE_STATE_PROPERTY, ROAD_SURFACE_STATE_PROPERTY,
        ROAD_TERRAIN_PROPERTY, RoadCrossingSpec, RoadSpec, RoadTJunction, RoadTerrain,
    },
};
use foreplay_player::road_neptune::{
    RoadNeptuneGridSnapshot, RoadNeptuneGridSpec, RoadNeptuneReceiver,
};
use foreplay_terrain::roads::{
    authored::{AuthoredRoadNetwork, suggest_bmx_route},
    crossing::{RoadSupportLayer, cook_bound_crossing, cook_scene_crossing},
    road_family::RoadFamily,
    scene::{SceneRoad, cook_scene_roads, read_surface_checkpoint},
    surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState, RoadWearEvent},
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

const ROAD_FAMILY_SUPPORT_PROPERTY: &str = "road_family_support_id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    name: String,
    spec: RoadSpec,
    parent: Option<NodeId>,
    terrain: Option<RoadTerrain>,
    junction: Option<RoadTJunction>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    node_id: NodeId,
    spec: RoadSpec,
    terrain: Option<RoadTerrain>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Remove {
    node_id: NodeId,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateCrossing {
    name: String,
    spec: RoadCrossingSpec,
    terrain: RoadTerrain,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeCrossing {
    node_id: NodeId,
    points_m: Vec<[f32; 3]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evolve {
    node_id: NodeId,
    #[serde(default)]
    commit: bool,
    #[serde(default)]
    reset: bool,
    outlets: Option<Vec<RoadDrainOutlet>>,
    #[serde(default)]
    rain_steps: Vec<RoadRainStep>,
    #[serde(default)]
    wear_events: Vec<RoadWearEvent>,
    #[serde(default)]
    sample_xz_m: Vec<[f32; 2]>,
    neptune: Option<NeptuneTransfer>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NeptuneTransfer {
    grid: Option<RoadNeptuneGridSpec>,
    outlet_index: usize,
    owned_cell: [u32; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cook {
    node_id: Option<NodeId>,
    spec: Option<RoadSpec>,
    terrain: Option<RoadTerrain>,
    junction: Option<RoadTJunction>,
    #[serde(default)]
    sample_xz_m: Vec<[f32; 2]>,
    #[serde(default)]
    mesh: bool,
    #[serde(default)]
    roadside: bool,
    /// Normalized rainfall used by the terrain tile's open-boundary equilibrium preview.
    rain: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RouteBmx {
    terrain: RoadTerrain,
    start_xz_m: [f32; 2],
    goal_xz_m: [f32; 2],
    #[serde(default)]
    protected_cells: Vec<[u32; 2]>,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    bmx: BmxTrailProfile,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanFamily {
    name: String,
    corridor_key: u64,
    family: RoadFamily,
    points_m: Vec<[f32; 3]>,
    terrain: RoadTerrain,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    commit: bool,
}

fn decode<T: DeserializeOwned>(params: &Value) -> Result<T, RpcError> {
    serde_json::from_value(params.clone()).map_err(|e| RpcError::invalid_params(e.to_string()))
}

pub(crate) fn dispatch(
    session: &mut HarnessSession,
    method: &str,
    params: &Value,
) -> Result<Value, RpcError> {
    match method {
        "foreplay/road_list" => Ok(list(session)),
        "foreplay/road_create" => create(session, decode(params)?),
        "foreplay/road_update" => update(session, decode(params)?),
        "foreplay/road_remove" => remove(session, decode(params)?),
        "foreplay/road_cook" => cook(session, decode(params)?),
        "foreplay/road_route_bmx" => route_bmx(decode(params)?),
        "foreplay/road_plan_family" => plan_family(session, decode(params)?),
        "foreplay/road_crossing_create" => create_crossing(session, decode(params)?),
        "foreplay/road_crossing_probe" => probe_crossing(session, decode(params)?),
        "foreplay/road_evolve" => evolve(session, decode(params)?),
        _ => Err(RpcError::method_not_found(method)),
    }
}

fn route_bmx(input: RouteBmx) -> Result<Value, RpcError> {
    let spec = suggest_bmx_route(
        &input.terrain,
        Vec2::from_array(input.start_xz_m),
        Vec2::from_array(input.goal_xz_m),
        &input.protected_cells,
        input.seed,
        input.bmx,
    )
    .map_err(RpcError::invalid_params)?;
    Ok(json!({"spec":spec,"protected_count":input.protected_cells.len()}))
}

fn plan_family(session: &mut HarnessSession, input: PlanFamily) -> Result<Value, RpcError> {
    if input.name.trim().is_empty() {
        return Err(RpcError::invalid_params("provide a corridor family name"));
    }
    let plan = input
        .family
        .plan(input.corridor_key, &input.points_m, input.seed)
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    let (first, _) = allocate_road_id(session)?;
    let terrain_value = input.terrain.to_value().map_err(RpcError::invalid_params)?;
    let mut commands = Vec::new();
    let mut pending = Vec::new();
    let mut bindings = Vec::new();
    let mut next = first.index;
    for road in &plan.carriageways {
        let id = NodeId::new(next, 1).expect("nonzero generation");
        next = next
            .checked_add(1)
            .ok_or_else(|| RpcError::invalid_params("scene node IDs are exhausted"))?;
        // Causeway and Foreplay share the serialized RoadSpec contract.
        let spec: RoadSpec = decode(&json!(road.spec))?;
        let side = json!(road.support_id.carriageway);
        let side = side.as_str().expect("serialized carriageway name");
        let support_key = IrValue::String(format!("{}:{side}", input.corridor_key));
        if session
            .tree
            .active_scene
            .nodes
            .values()
            .any(|node| node.properties.get(ROAD_FAMILY_SUPPORT_PROPERTY) == Some(&support_key))
        {
            return Err(RpcError::invalid_params(
                "this corridor support is already bound in the scene",
            ));
        }
        let name = if plan.carriageways.len() == 1 {
            input.name.clone()
        } else {
            format!("{} ({side})", input.name)
        };
        let mut command = spec
            .insert_command(id, name, None)
            .map_err(RpcError::invalid_params)?;
        if let EditorCommand::InsertNode { node } = &mut command {
            node.properties
                .insert(ROAD_TERRAIN_PROPERTY.into(), terrain_value.clone());
            node.properties
                .insert(ROAD_FAMILY_SUPPORT_PROPERTY.into(), support_key);
            let paint = serde_json::to_string(&road.markings)
                .map_err(|error| RpcError::invalid_params(error.to_string()))?;
            node.properties
                .insert(ROAD_MARKINGS_PROPERTY.into(), IrValue::String(paint));
        }
        commands.push(command);
        pending.push(SceneRoad {
            id,
            spec,
            junction: None,
        });
        bindings.push(json!({
            "support_id": road.support_id,
            "node_id": input.commit.then_some(id),
        }));
    }
    bake_tile_with_roads(session, &input.terrain, pending)?;
    if input.commit {
        commit(
            session,
            EditorCommand::Batch {
                label: "Create road family".into(),
                commands,
            },
        )?;
        session.next_road_index = next;
    }
    Ok(json!({ "committed": input.commit, "plan": plan, "support_bindings": bindings }))
}

fn list(session: &HarnessSession) -> Value {
    let roads: Vec<_> = session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|node| node.class_name == ROAD_CLASS)
        .map(|node| match SceneRoad::from_node(node) {
            Ok(road) => json!({
                "node_id": node.id, "name": node.name, "spec": road.spec, "junction": road.junction,
                "terrain_bound": node.properties.contains_key(ROAD_TERRAIN_PROPERTY),
                "has_surface_checkpoint": node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY),
            }),
            Err(reason) => json!({"node_id": node.id, "name": node.name, "error": reason}),
        })
        .collect();
    let crossings: Vec<_> = session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|node| node.class_name == ROAD_CROSSING_CLASS)
        .map(|node| match RoadCrossingSpec::from_node(node) {
            Ok(spec) => json!({"node_id":node.id,"name":node.name,"spec":spec}),
            Err(reason) => json!({"node_id":node.id,"name":node.name,"error":reason}),
        })
        .collect();
    json!({"roads": roads, "crossings": crossings})
}

fn road_node(session: &HarnessSession, id: NodeId) -> Result<&IrNode, RpcError> {
    session
        .tree
        .active_scene
        .nodes
        .get(&id)
        .filter(|node| node.class_name == ROAD_CLASS)
        .ok_or_else(|| RpcError::invalid_params(format!("unknown road node {id:?}")))
}

fn bake_tile(
    session: &HarnessSession,
    terrain: &RoadTerrain,
    pending: SceneRoad,
) -> Result<AuthoredRoadNetwork, RpcError> {
    bake_tile_with_roads(session, terrain, vec![pending])
}

fn bake_tile_with_roads(
    session: &HarnessSession,
    terrain: &RoadTerrain,
    mut roads: Vec<SceneRoad>,
) -> Result<AuthoredRoadNetwork, RpcError> {
    terrain.validate().map_err(RpcError::invalid_params)?;
    let pending_ids: Vec<_> = roads.iter().map(|road| road.id).collect();
    for node in session.tree.active_scene.nodes.values() {
        if !matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS)
            || pending_ids.contains(&node.id)
        {
            continue;
        }
        let attached = RoadTJunction::from_node(node)
            .map_err(RpcError::invalid_params)?
            .is_some_and(|junction| pending_ids.contains(&junction.through));
        let Some(other) = RoadTerrain::from_node(node).map_err(RpcError::invalid_params)? else {
            if attached {
                return Err(RpcError::invalid_params(
                    "the attached branch needs a shared terrain binding",
                ));
            }
            continue;
        };
        if &other == terrain && node.class_name == ROAD_CLASS {
            if node.properties.contains_key(ROAD_SURFACE_STATE_PROPERTY) {
                return Err(RpcError::invalid_params(
                    "a tile with a saved road-surface checkpoint currently supports one authored road",
                ));
            }
            roads.push(SceneRoad::from_node(node).map_err(RpcError::invalid_params)?);
        } else if attached {
            return Err(RpcError::invalid_params(
                "the attached branch and through road must share terrain",
            ));
        } else if &other != terrain && other.overlaps_interior(terrain) {
            return Err(RpcError::invalid_params(format!(
                "road terrain overlaps the binding for {}; use a shared terrain tile or a disjoint one",
                node.name,
            )));
        }
    }
    let network = cook_scene_roads(terrain, &roads).map_err(RpcError::invalid_params)?;
    validate_crossings_on_tile(session, terrain, &network)?;
    Ok(network)
}

fn validate_crossings_on_tile(
    session: &HarnessSession,
    terrain: &RoadTerrain,
    network: &AuthoredRoadNetwork,
) -> Result<(), RpcError> {
    for node in session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|node| node.class_name == ROAD_CROSSING_CLASS)
    {
        if RoadTerrain::from_node(node)
            .map_err(RpcError::invalid_params)?
            .as_ref()
            == Some(terrain)
        {
            let spec = RoadCrossingSpec::from_node(node).map_err(RpcError::invalid_params)?;
            cook_scene_crossing(terrain, network, &spec)
                .map_err(|error| RpcError::invalid_params(format!("{}: {error}", node.name)))?;
        }
    }
    Ok(())
}

fn commit(session: &mut HarnessSession, command: EditorCommand) -> Result<(), RpcError> {
    session
        .execute(command)
        .map_err(|e| RpcError::invalid_params(e.to_string()))?;
    session.tree.rebuild_world_from_ir();
    Ok(())
}

fn allocate_road_id(session: &HarnessSession) -> Result<(NodeId, u32), RpcError> {
    let index = session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|key| key.index)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| RpcError::invalid_params("scene node IDs are exhausted"))?
        .max(session.next_road_index);
    let next = index
        .checked_add(1)
        .ok_or_else(|| RpcError::invalid_params("scene node IDs are exhausted"))?;
    Ok((NodeId::new(index, 1).expect("nonzero generation"), next))
}

fn create_crossing(session: &mut HarnessSession, input: CreateCrossing) -> Result<Value, RpcError> {
    if input.name.trim().is_empty() {
        return Err(RpcError::invalid_params("provide a crossing name"));
    }
    let mut roads = Vec::new();
    let mut checkpoint = None;
    for node in session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
    {
        if let Some(terrain) = RoadTerrain::from_node(node).map_err(RpcError::invalid_params)? {
            if terrain == input.terrain && node.class_name == ROAD_CLASS {
                roads.push(SceneRoad::from_node(node).map_err(RpcError::invalid_params)?);
                if let Some(state) =
                    read_surface_checkpoint(node).map_err(RpcError::invalid_params)?
                {
                    checkpoint = Some(state);
                }
            } else if terrain != input.terrain && terrain.overlaps_interior(&input.terrain) {
                return Err(RpcError::invalid_params(format!(
                    "crossing overlaps the distinct terrain binding for {}",
                    node.name
                )));
            }
        }
        if node.class_name == ROAD_CROSSING_CLASS
            && RoadCrossingSpec::from_node(node).is_ok_and(|spec| spec == input.spec)
        {
            return Err(RpcError::invalid_params("this crossing already exists"));
        }
    }
    let base = cook_scene_roads(&input.terrain, &roads).map_err(RpcError::invalid_params)?;
    let network = match checkpoint {
        Some(state) => state
            .deformed_network(&base)
            .map_err(|error| RpcError::invalid_params(error.to_string()))?,
        None => base,
    };
    let crossing = cook_scene_crossing(&input.terrain, &network, &input.spec)
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    let (id, next) = allocate_road_id(session)?;
    let command = input
        .spec
        .insert_command(id, input.name, &input.terrain)
        .map_err(RpcError::invalid_params)?;
    commit(session, command)?;
    session.next_road_index = next;
    Ok(json!({"node_id":id,"separate_deck":crossing.deck_mesh().is_some()}))
}

fn probe_crossing(session: &HarnessSession, input: ProbeCrossing) -> Result<Value, RpcError> {
    if input.points_m.len() > 1024 || input.points_m.iter().flatten().any(|v| !v.is_finite()) {
        return Err(RpcError::invalid_params(
            "provide up to 1024 finite XYZ sample points",
        ));
    }
    let node = session
        .tree
        .active_scene
        .nodes
        .get(&input.node_id)
        .filter(|node| node.class_name == ROAD_CROSSING_CLASS)
        .ok_or_else(|| RpcError::invalid_params("unknown crossing"))?;
    let terrain = RoadTerrain::from_node(node)
        .map_err(RpcError::invalid_params)?
        .ok_or_else(|| RpcError::invalid_params("crossing requires bound terrain"))?;
    let spec = RoadCrossingSpec::from_node(node).map_err(RpcError::invalid_params)?;
    let crossing = cook_bound_crossing(&terrain, &spec)
        .map_err(|err| RpcError::invalid_params(err.to_string()))?;
    let bed = foreplay_terrain::field::HeightField::from_data(
        terrain.width,
        terrain.height,
        Vec2::from_array(terrain.origin_xz_m),
        terrain.cell_size_m,
        terrain.heights_m,
    )
    .map_err(|err| RpcError::invalid_params(err.to_string()))?;
    let support: Vec<_> = input.points_m.into_iter().map(|p| {
        crossing.surface_below(&bed, Vec3::from_array(p)).map(|sample| json!({
            "layer":match sample.layer { RoadSupportLayer::Bed => "bed", RoadSupportLayer::Deck => "deck" },
            "height_m":sample.height_m,"normal":sample.normal.to_array(),
        }))
    }).collect();
    Ok(json!({"node_id":node.id,"spec":spec,"base_support_below":support}))
}

fn through_terrain(
    session: &HarnessSession,
    junction: Option<&RoadTJunction>,
) -> Result<Option<RoadTerrain>, RpcError> {
    let Some(junction) = junction else {
        return Ok(None);
    };
    let through = road_node(session, junction.through)?;
    let terrain = RoadTerrain::from_node(through)
        .map_err(RpcError::invalid_params)?
        .ok_or_else(|| {
            RpcError::invalid_params("bind terrain to the through road before adding a branch")
        })?;
    Ok(Some(terrain))
}

fn create(session: &mut HarnessSession, input: Create) -> Result<Value, RpcError> {
    let nodes = &session.tree.active_scene.nodes;
    if input.name.trim().is_empty() {
        return Err(RpcError::invalid_params("provide a road name"));
    }
    if input
        .parent
        .is_some_and(|parent| !nodes.contains_key(&parent))
    {
        return Err(RpcError::invalid_params("unknown road parent"));
    }
    let (id, next_index) = allocate_road_id(session)?;
    let mut command = input
        .spec
        .insert_command(id, input.name, input.parent)
        .map_err(RpcError::invalid_params)?;
    let terrain = match input.terrain {
        Some(terrain) => Some(terrain),
        None => through_terrain(session, input.junction.as_ref())?,
    };
    if let Some(terrain) = &terrain {
        bake_tile(
            session,
            terrain,
            SceneRoad {
                id,
                spec: input.spec,
                junction: input.junction.clone(),
            },
        )?;
        if let EditorCommand::InsertNode { node } = &mut command {
            node.properties.insert(
                ROAD_TERRAIN_PROPERTY.into(),
                terrain.to_value().map_err(RpcError::invalid_params)?,
            );
            if let Some(junction) = input.junction {
                node.properties.insert(
                    ROAD_JUNCTION_PROPERTY.into(),
                    junction.to_value().map_err(RpcError::invalid_params)?,
                );
            }
        }
    }
    commit(session, command)?;
    session.next_road_index = next_index;
    Ok(json!({"node_id": id, "terrain_bound": terrain.is_some()}))
}

fn update(session: &mut HarnessSession, input: Update) -> Result<Value, RpcError> {
    let node = road_node(session, input.node_id)?;
    let spec_command = input
        .spec
        .update_command(node)
        .map_err(RpcError::invalid_params)?;
    let old_terrain = RoadTerrain::from_node(node).map_err(RpcError::invalid_params)?;
    let current_terrain = input.terrain.as_ref().or(old_terrain.as_ref());
    if let Some(terrain) = current_terrain {
        let junction = RoadTJunction::from_node(node).map_err(RpcError::invalid_params)?;
        bake_tile(
            session,
            terrain,
            SceneRoad {
                id: input.node_id,
                spec: input.spec,
                junction,
            },
        )?;
    }
    let command = if let Some(terrain) = &input.terrain {
        EditorCommand::Batch {
            label: "Update road corridor".into(),
            commands: vec![
                spec_command,
                EditorCommand::SetProperty {
                    node_id: input.node_id,
                    key: ROAD_TERRAIN_PROPERTY.into(),
                    old_value: node.properties.get(ROAD_TERRAIN_PROPERTY).cloned(),
                    new_value: Some(terrain.to_value().map_err(RpcError::invalid_params)?),
                },
            ],
        }
    } else {
        spec_command
    };
    commit(session, command)?;
    Ok(json!({"node_id": input.node_id, "terrain_bound": current_terrain.is_some()}))
}

fn remove(session: &mut HarnessSession, input: Remove) -> Result<Value, RpcError> {
    let scene = &session.tree.active_scene;
    let node = scene
        .nodes
        .get(&input.node_id)
        .filter(|node| matches!(node.class_name.as_str(), ROAD_CLASS | ROAD_CROSSING_CLASS))
        .ok_or_else(|| RpcError::invalid_params("unknown road or crossing"))?
        .clone();
    if scene
        .nodes
        .values()
        .any(|candidate| candidate.parent == Some(node.id))
        || scene
            .connections
            .iter()
            .any(|connection| connection.from_node == node.id || connection.to_node == node.id)
    {
        return Err(RpcError::invalid_params(
            "detach the road's children and signal connections before removal",
        ));
    }
    commit(session, EditorCommand::RemoveNode { node })?;
    Ok(json!({"node_id": input.node_id}))
}

fn cook(session: &HarnessSession, input: Cook) -> Result<Value, RpcError> {
    let (pending, binding) = match (input.node_id, input.spec) {
        (Some(id), None) => {
            if input.junction.is_some() {
                return Err(RpcError::invalid_params(
                    "junction override is only available for a draft spec",
                ));
            }
            let node = road_node(session, id)?;
            (
                SceneRoad::from_node(node).map_err(RpcError::invalid_params)?,
                RoadTerrain::from_node(node).map_err(RpcError::invalid_params)?,
            )
        }
        (None, Some(spec)) => {
            let binding = if input.terrain.is_none() {
                through_terrain(session, input.junction.as_ref())?
            } else {
                None
            };
            (
                SceneRoad {
                    id: NodeId::new(u32::MAX, u32::MAX).unwrap(),
                    spec,
                    junction: input.junction,
                },
                binding,
            )
        }
        _ => {
            return Err(RpcError::invalid_params(
                "provide exactly one of node_id or spec",
            ));
        }
    };
    let terrain = input.terrain.or(binding).ok_or_else(|| {
        RpcError::invalid_params(
            "provide a terrain tile with the cook request or bind terrain to the road",
        )
    })?;
    if input.sample_xz_m.len() > 1024
        || input
            .sample_xz_m
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(RpcError::invalid_params(
            "provide up to 1024 finite XZ sample points",
        ));
    }
    let spec = pending.spec.clone();
    let base = bake_tile(session, &terrain, pending)?;
    let checkpoint = input
        .node_id
        .map(|id| {
            let node = road_node(session, id)?;
            read_surface_checkpoint(node).map_err(RpcError::invalid_params)
        })
        .transpose()?
        .flatten();
    let network = match &checkpoint {
        Some(state) => state
            .deformed_network(&base)
            .map_err(|error| RpcError::invalid_params(error.to_string()))?,
        None => base,
    };
    let line = &network.centerlines[0];
    let sample_heights_m: Vec<_> = input
        .sample_xz_m
        .iter()
        .map(|point| network.sample_height(Vec2::from_array(*point)))
        .collect();
    let stations: Vec<_> = line
        .stations
        .iter()
        .map(|station| {
            json!({
                "station_m": station.arc_length,
                "position_m": [station.position.x, station.elevation, station.position.y],
                "grade": station.grade,
                "crossfall_rad": station.superelevation_rad,
            })
        })
        .collect();
    let mut result = json!({
        "spec": spec,
        "length_m": line.total_length,
        "refined_cell_count": network.patches.len(),
        "stations": stations,
        "sample_heights_m": sample_heights_m,
    });
    if input.mesh {
        let surface = network.surface_mesh();
        result["mesh"] = json!({
            "positions_m": surface.positions_m,
            "triangle_indices": surface.triangle_indices,
        });
    }
    if input.roadside {
        result["roadside"] = json!(&network.ecology);
    }
    if let Some(state) = &checkpoint {
        result["surface_state"] = json!({
            "stored_water_m3":state.stored_water_m3(),
            "queued_outflow_m3":state.queued_outflow_m3(),
            "sample_wetness":input.sample_xz_m.iter().map(|p| state.wetness_at(Vec2::from_array(*p))).collect::<Vec<_>>(),
        });
    }
    if let Some(rain) = input.rain {
        if !(0.0..=1.0).contains(&rain) {
            return Err(RpcError::invalid_params(
                "rain must be between zero and one",
            ));
        }
        let width = terrain.width as usize;
        let height = terrain.height as usize;
        let mesh_factor = network
            .patches
            .iter()
            .map(|patch| patch.subdivisions as usize)
            .max()
            .unwrap_or(1);
        let query_budget = 512_000.0_f64;
        let factor =
            ((query_budget / (width * height) as f64).sqrt() as usize).clamp(1, mesh_factor);
        let spacing = terrain.cell_size_m / factor as f32;
        let water = SurfaceWater::bake(
            (width - 1) * factor + 1,
            (height - 1) * factor + 1,
            Vec2::from_array(terrain.origin_xz_m),
            spacing,
            |x, z| {
                let point =
                    Vec2::new(x, z).clamp(network.surface.bounds_min, network.surface.bounds_max());
                network.sample_height(point).unwrap_or(f32::NAN)
            },
        )
        .map_err(RpcError::invalid_params)?;
        let samples: Vec<_> = input.sample_xz_m.iter().zip(sample_heights_m).map(|(&[x,z], height)| {
            height.map(|_| {
                let sample = water.sample(x, z, rain, 0.0);
                json!({"wetness":sample.wetness,"depth_m":sample.depth,"flow_xz_mps":sample.flow.to_array()})
            })
        }).collect();
        result["drainage_preview"] = json!({
            "model":"open_boundary_equilibrium","sample_spacing_m":spacing,"rain":rain,"samples":samples
        });
    }
    Ok(result)
}

fn evolve(session: &mut HarnessSession, input: Evolve) -> Result<Value, RpcError> {
    if input.rain_steps.len() > 1024
        || input.wear_events.len() > 4096
        || input.sample_xz_m.len() > 1024
        || input.sample_xz_m.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(RpcError::invalid_params(
            "road evolution input exceeds the event or sample budget",
        ));
    }
    let node = road_node(session, input.node_id)?;
    let old_state = node.properties.get(ROAD_SURFACE_STATE_PROPERTY).cloned();
    let old_neptune = node.properties.get(ROAD_NEPTUNE_STATE_PROPERTY).cloned();
    let terrain = RoadTerrain::from_node(node)
        .map_err(RpcError::invalid_params)?
        .ok_or_else(|| RpcError::invalid_params("road evolution requires bound terrain"))?;
    let road = SceneRoad::from_node(node).map_err(RpcError::invalid_params)?;
    let clear = input.reset
        && input.outlets.is_none()
        && input.wear_events.is_empty()
        && input.rain_steps.is_empty()
        && input.neptune.is_none();
    if clear {
        if input.commit && old_state.is_some() {
            let mut commands = Vec::new();
            if old_neptune.is_some() {
                commands.push(EditorCommand::SetProperty {
                    node_id: input.node_id,
                    key: ROAD_NEPTUNE_STATE_PROPERTY.into(),
                    old_value: old_neptune,
                    new_value: None,
                });
            }
            commands.push(EditorCommand::SetProperty {
                node_id: input.node_id,
                key: ROAD_SURFACE_STATE_PROPERTY.into(),
                old_value: old_state,
                new_value: None,
            });
            commit(
                session,
                EditorCommand::Batch {
                    label: "Clear road surface checkpoint".into(),
                    commands,
                },
            )?;
        }
        return Ok(json!({"node_id":input.node_id,"checkpoint_cleared":input.commit}));
    }
    let network = bake_tile(session, &terrain, road)?;
    if network.centerlines.len() != 1 {
        return Err(RpcError::invalid_params(
            "road evolution currently requires one authored road on the tile",
        ));
    }
    let saved = if input.reset {
        None
    } else {
        read_surface_checkpoint(node).map_err(RpcError::invalid_params)?
    };
    let mut state = match saved {
        Some(state) => {
            if let Some(outlets) = &input.outlets
                && !outlets
                    .iter()
                    .eq(state.outlets().iter().map(|outlet| &outlet.outlet))
            {
                return Err(RpcError::invalid_params(
                    "reset the road state before changing saved outlets",
                ));
            }
            state
                .validate_against(&network)
                .map_err(|err| RpcError::invalid_params(err.to_string()))?;
            state
        }
        None => RoadSurfaceState::from_network(&network, input.outlets.as_deref().unwrap_or(&[]))
            .map_err(|err| RpcError::invalid_params(err.to_string()))?,
    };
    let mut rain = Vec::with_capacity(input.rain_steps.len());
    for step in input.rain_steps {
        rain.push(
            state
                .step_water(step)
                .map_err(|err| RpcError::invalid_params(err.to_string()))?,
        );
    }
    let mut wear = Vec::with_capacity(input.wear_events.len());
    for event in input.wear_events {
        wear.push(
            state
                .apply_wear(event)
                .map_err(|err| RpcError::invalid_params(err.to_string()))?,
        );
    }
    let mut receiver_checkpoint = if input.reset {
        None
    } else {
        old_neptune.clone()
    };
    let transfer = input
        .neptune
        .map(|transfer| {
            let mut receiver = match &receiver_checkpoint {
                Some(foreplay_ir::IrValue::String(saved)) => {
                    let saved = serde_json::from_str::<RoadNeptuneGridSnapshot>(saved)
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    if transfer.grid.is_some_and(|grid| grid != saved.spec) {
                        return Err(RpcError::invalid_params(
                            "reset the road and receiver before replacing the Neptune grid",
                        ));
                    }
                    RoadNeptuneReceiver::restore(saved).map_err(RpcError::invalid_params)?
                }
                Some(_) => return Err(RpcError::invalid_params("invalid saved Neptune receiver")),
                None => RoadNeptuneReceiver::new(transfer.grid.ok_or_else(|| {
                    RpcError::invalid_params(
                        "provide an explicit Neptune grid for the first transfer",
                    )
                })?)
                .map_err(RpcError::invalid_params)?,
            };
            let receipt = receiver
                .transfer_outlet(&mut state, transfer.outlet_index, transfer.owned_cell)
                .map_err(RpcError::invalid_params)?;
            receiver_checkpoint = Some(foreplay_ir::IrValue::String(
                serde_json::to_string(&receiver.snapshot())
                    .map_err(|error| RpcError::internal(error.to_string()))?,
            ));
            Ok(receipt)
        })
        .transpose()?;
    let deformed = state
        .deformed_network(&network)
        .map_err(|err| RpcError::invalid_params(err.to_string()))?;
    validate_crossings_on_tile(session, &terrain, &deformed)?;
    let heights: Vec<_> = input
        .sample_xz_m
        .iter()
        .map(|p| deformed.sample_height(Vec2::from_array(*p)))
        .collect();
    let max_rut_m = state
        .samples()
        .iter()
        .map(|s| s.rut_m)
        .fold(0.0_f32, f32::max);
    if input.commit {
        let snapshot =
            serde_json::to_string(&state).map_err(|err| RpcError::internal(err.to_string()))?;
        let mut commands = vec![EditorCommand::SetProperty {
            node_id: input.node_id,
            key: ROAD_SURFACE_STATE_PROPERTY.into(),
            old_value: old_state,
            new_value: Some(foreplay_ir::IrValue::String(snapshot)),
        }];
        if receiver_checkpoint != old_neptune {
            commands.push(EditorCommand::SetProperty {
                node_id: input.node_id,
                key: ROAD_NEPTUNE_STATE_PROPERTY.into(),
                old_value: old_neptune,
                new_value: receiver_checkpoint,
            });
        }
        commit(
            session,
            EditorCommand::Batch {
                label: "Commit road water and wear".into(),
                commands,
            },
        )?;
    }
    Ok(json!({
        "node_id":input.node_id,"committed":input.commit,"rain_receipts":rain,"wear_receipts":wear,
        "stored_water_m3":state.stored_water_m3(),"queued_outflow_m3":state.queued_outflow_m3(),
        "outlets":state.outlets(),"max_rut_m":max_rut_m,"sample_heights_m":heights,
        "neptune_transfer":transfer,
    }))
}

pub(crate) fn schemas() -> Vec<Value> {
    let node_id = json!({
        "type": "object", "required": ["index", "generation"], "additionalProperties": false,
        "properties": {
            "index": {"type": "integer", "minimum": 0, "maximum": u32::MAX},
            "generation": {"type": "integer", "minimum": 1, "maximum": u32::MAX}
        }
    });
    let coordinates =
        |n| json!({"type": "array", "minItems": n, "maxItems": n, "items": {"type": "number"}});
    let bmx = json!({"type": "object", "additionalProperties": false, "properties": {
        "spacing_m":{"type":"number","minimum":5,"maximum":25},
        "roller_height_m":{"type":"number","minimum":0,"maximum":0.65},
        "dip_depth_m":{"type":"number","minimum":0,"maximum":0.30},
        "berm_height_m":{"type":"number","minimum":0,"maximum":0.60}
    }});
    let spec = json!({
        "type": "object", "additionalProperties": false, "required": ["points_m"],
        "properties": {
            "points_m": {"type": "array", "minItems": 2, "maxItems": foreplay_ir::road::MAX_ROAD_POINTS, "items": coordinates(3)},
            "material": {"enum": ["dirt", "gravel", "cobblestone", "cracked_concrete", "asphalt"]},
            "edges": {"type": "array", "minItems": 2, "maxItems": 2,
                "items": {"enum": ["soft_verge", "raised_bank", "angled_ditch", "divider"]}},
            "half_width_m": {"type": "number", "minimum": 0.5},
            "shoulder_m": {"type": "number", "minimum": 0},
            "apron_m": {"type": "number", "exclusiveMinimum": 0},
            "bmx": bmx,
            "seed": {"type": "integer", "minimum": 0}
        }
    });
    let terrain = json!({
        "type": "object", "additionalProperties": false,
        "required": ["width", "height", "origin_xz_m", "cell_size_m", "heights_m"],
        "properties": {
            "width": {"type": "integer", "minimum": 2},
            "height": {"type": "integer", "minimum": 2},
            "origin_xz_m": coordinates(2),
            "cell_size_m": {"type": "number", "exclusiveMinimum": 0},
            "heights_m": {"type": "array", "maxItems": foreplay_ir::road::MAX_ROAD_TERRAIN_SAMPLES, "items": {"type": "number"}}
        }
    });
    let junction = json!({
        "type": "object", "additionalProperties": false,
        "required": ["through", "position_xz_m", "pinned_height_m"],
        "properties": {
            "through": node_id, "position_xz_m": coordinates(2), "pinned_height_m": {"type": "number"}
        }
    });
    let tool = |name, description, required: &[&str], properties| {
        json!({
            "name":name, "description":description,
            "inputSchema":{"type":"object","additionalProperties":false,"required":required,"properties":properties}
        })
    };
    let crossing_spec = json!({
        "type":"object","additionalProperties":false,
        "required":["start_m","end_m","half_width_m","kind"],
        "properties":{
            "start_m":coordinates(3),"end_m":coordinates(3),
            "half_width_m":{"type":"number","minimum":0.5},
            "kind":{"oneOf":[{"const":"ford"},{"type":"object","additionalProperties":false,
                "required":["bridge"],"properties":{"bridge":{"type":"object","additionalProperties":false,
                    "required":["thickness_m"],"properties":{"thickness_m":{"type":"number","minimum":0.05,"maximum":5}}}}}]}
        }
    });
    let cell =
        json!({"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer","minimum":0}});
    let neptune = json!({
        "type":"object","additionalProperties":false,"required":["outlet_index","owned_cell"],
        "properties":{
            "outlet_index":{"type":"integer","minimum":0},"owned_cell":cell,
            "grid":{"type":"object","additionalProperties":false,
                "required":["dimensions","origin_xz_m","cell_size_m","bed_y_m","initial_depth_m","max_depth_m"],
                "properties":{"dimensions":cell,"origin_xz_m":coordinates(2),"cell_size_m":{"type":"number","minimum":0.01},
                    "bed_y_m":{"type":"number"},"initial_depth_m":{"type":"number","minimum":0},
                    "max_depth_m":{"type":"number","minimum":0}}}
        }
    });
    let evolve_schema = json!({
        "node_id":node_id,"commit":{"type":"boolean"},"reset":{"type":"boolean"},
        "outlets":{"type":"array","items":{"type":"object","required":["inlet_xz_m","receiver_xyz_m"],
            "additionalProperties":false,"properties":{"inlet_xz_m":coordinates(2),"receiver_xyz_m":coordinates(3)}}},
        "rain_steps":{"type":"array","maxItems":1024,"items":{"type":"object",
            "additionalProperties":false,"required":["dt_s","rain_m_per_s","infiltration_m_per_s","evaporation_m_per_s"],
            "properties":{"dt_s":{"type":"number","exclusiveMinimum":0},"rain_m_per_s":{"type":"number","minimum":0},
                "infiltration_m_per_s":{"type":"number","minimum":0},"evaporation_m_per_s":{"type":"number","minimum":0}}}},
        "wear_events":{"type":"array","maxItems":4096,"items":{"type":"object",
            "additionalProperties":false,"required":["position_xz_m","slip_work_j"],
            "properties":{"position_xz_m":coordinates(2),"slip_work_j":{"type":"number","minimum":0,"maximum":1000000}}}},
        "sample_xz_m":{"type":"array","maxItems":1024,"items":coordinates(2)},
        "neptune":neptune
    });
    let mut tools = vec![
        tool(
            "foreplay/road_list",
            "List scene roads and their authored specifications.",
            &[],
            json!({}),
        ),
        tool(
            "foreplay/road_create",
            "Create an undoable road or BMX singletrack. For BMX use dirt with an optional bmx feature profile. Bind a base terrain tile to make it playable in native scenes.",
            &["name", "spec"],
            json!({"name":{"type":"string","minLength":1},"spec":spec,"parent":node_id,"terrain":terrain,"junction":junction}),
        ),
        tool(
            "foreplay/road_update",
            "Replace a road specification. Revalidate its saved terrain before committing.",
            &["node_id", "spec"],
            json!({"node_id":node_id,"spec":spec,"terrain":terrain}),
        ),
        tool(
            "foreplay/road_remove",
            "Remove a road as one undoable scene command.",
            &["node_id"],
            json!({"node_id":node_id}),
        ),
        tool(
            "foreplay/road_cook",
            "Preview a draft or saved road against terrain. Sample support, optional drainage, mesh and deterministic roadside placement.",
            &[],
            json!({"node_id":node_id,"spec":spec,"terrain":terrain,"junction":junction,"mesh":{"type":"boolean"},"roadside":{"type":"boolean"},
                "rain":{"type":"number","minimum":0,"maximum":1},
                "sample_xz_m":{"type":"array","maxItems":1024,"items":coordinates(2)}}),
        ),
    ];
    if let Some(cook) = tools.last_mut() {
        cook["inputSchema"]["oneOf"] = json!([{"required":["node_id"]},{"required":["spec"]}]);
    }
    tools.extend([
        tool(
            "foreplay/road_plan_family",
            "Preview or atomically create terrain-bound carriageways and paint with stable support IDs.",
            &["name", "corridor_key", "family", "points_m", "terrain"],
            json!({
                "name":{"type":"string","minLength":1},
                "corridor_key":{"type":"integer","minimum":0},
                "seed":{"type":"integer","minimum":0},
                "family":{"enum":["rural_two_lane","town_street","divided_highway","freeway","concrete_service","cobbled_access"]},
                "points_m":{"type":"array","minItems":2,"maxItems":foreplay_ir::road::MAX_ROAD_POINTS,"items":coordinates(3)},
                "terrain":terrain,
                "commit":{"type":"boolean","default":false}
            }),
        ),
        tool(
            "foreplay/road_route_bmx",
            "Suggest a BMX singletrack over a terrain tile, optionally protecting supplied stream, rock, or existing corridor grid vertices. Returns a spec for road_create.",
            &["terrain","start_xz_m","goal_xz_m"],
            json!({"terrain":terrain,"start_xz_m":coordinates(2),"goal_xz_m":coordinates(2),
                "protected_cells":{"type":"array","maxItems":4096,"items":cell},
                "seed":{"type":"integer","minimum":0},"bmx":bmx}),
        ),
        tool(
            "foreplay/road_crossing_create",
            "Create an explicit bridge deck or bind a ford to an existing bed.",
            &["name","spec","terrain"],
            json!({"name":{"type":"string","minLength":1},"spec":crossing_spec,"terrain":terrain}),
        ),
        tool(
            "foreplay/road_crossing_probe",
            "Sample deck or original bed support below the specified XYZ points.",
            &["node_id","points_m"],
            json!({"node_id":node_id,"points_m":{"type":"array","maxItems":1024,"items":coordinates(3)}}),
        ),
        tool(
            "foreplay/road_evolve",
            "Preview or commit road rain, measured slip work, and an explicit conserved transfer to a saved Neptune receiver.",
            &["node_id"], evolve_schema,
        ),
    ]);
    tools
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpc::HarnessRpcServer;
    use foreplay_ir::IrScene;

    fn rpc(session: &mut HarnessSession, method: &str, params: Value) -> Value {
        let request = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
        serde_json::from_str(&HarnessRpcServer::handle_json(
            session,
            &request.to_string(),
        ))
        .unwrap()
    }

    #[test]
    fn routed_bmx_profile_uses_the_existing_create_and_save_path() {
        let mut session = HarnessSession::new(IrScene::new("Causeway BMX"));
        let terrain = RoadTerrain {
            width: 37,
            height: 37,
            origin_xz_m: [-18.0, -18.0],
            cell_size_m: 1.0,
            heights_m: (0..37 * 37).map(|i| 0.025 * (i / 37) as f32).collect(),
        };
        let candidate = rpc(
            &mut session,
            "foreplay/road_route_bmx",
            json!({
                "terrain":terrain,"start_xz_m":[-10.0,0.0],"goal_xz_m":[10.0,0.0],
                "protected_cells":[[9,28]],"bmx":{"roller_height_m":0.30}
            }),
        );
        let spec = &candidate["result"]["spec"];
        assert_eq!(spec["material"], "dirt", "{candidate}");
        assert_eq!(
            spec["bmx"]["roller_height_m"].as_f64().unwrap() as f32,
            0.30
        );
        assert!(session.tree.active_scene.nodes.is_empty());
        let created = rpc(
            &mut session,
            "foreplay/road_create",
            json!({"name":"BMX singletrack","spec":spec,"terrain":terrain}),
        );
        let id = &created["result"]["node_id"];
        let saved = session.tree.active_scene.to_fscn_string();
        let mut reopened = HarnessSession::new(IrScene::from_fscn_str(&saved).unwrap());
        let cooked = rpc(
            &mut reopened,
            "foreplay/road_cook",
            json!({"node_id":id,"sample_xz_m":[[-4.0,0.0],[4.0,0.0]]}),
        );
        assert_eq!(
            cooked["result"]["sample_heights_m"]
                .as_array()
                .map(Vec::len),
            Some(2),
            "{cooked}"
        );
    }

    #[test]
    fn divided_family_preview_and_commit_keep_separate_persisted_support_ids() {
        let mut session = HarnessSession::new(IrScene::new("Divided highway"));
        let terrain = RoadTerrain {
            width: 60,
            height: 62,
            origin_xz_m: [-30.0, -31.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 60 * 62],
        };
        let mut request = json!({
            "name":"Coastal highway","corridor_key":18,"family":"divided_highway","seed":42,
            "points_m":[[-14.0,0.0,0.0],[0.0,0.0,1.0],[14.0,0.0,1.0]],"terrain":terrain
        });
        let preview = rpc(&mut session, "foreplay/road_plan_family", request.clone());
        assert_eq!(preview["result"]["committed"], false, "{preview}");
        assert_eq!(preview["result"]["plan"]["median_clear_m"], 8.0);
        assert!(session.tree.active_scene.nodes.is_empty());

        request["commit"] = json!(true);
        let result = rpc(&mut session, "foreplay/road_plan_family", request.clone());
        assert_eq!(result["result"]["committed"], true, "{result}");
        assert_eq!(
            result["result"]["support_bindings"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        let saved = session.tree.active_scene.to_fscn_string();
        let reopened = IrScene::from_fscn_str(&saved).unwrap();
        for side in ["negative", "positive"] {
            assert!(reopened.nodes.values().any(|node| {
                node.properties.get(ROAD_FAMILY_SUPPORT_PROPERTY)
                    == Some(&IrValue::String(format!("18:{side}")))
            }));
        }
        let repeated = rpc(&mut session, "foreplay/road_plan_family", request);
        assert!(repeated["error"].is_object(), "{repeated}");
        assert_eq!(session.tree.active_scene.to_fscn_string(), saved);
        let undo = rpc(&mut session, "foreplay/undo", json!({}));
        assert!(undo["error"].is_null(), "{undo}");
        assert!(session.tree.active_scene.nodes.is_empty());
    }

    #[test]
    fn road_crossing_bridge_and_ford_reopen_with_explicit_layers() {
        let mut session = HarnessSession::new(IrScene::new("Crossing"));
        let terrain = RoadTerrain {
            width: 31,
            height: 31,
            origin_xz_m: [-15.0, -15.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 31 * 31],
        };
        let bridge = rpc(
            &mut session,
            "foreplay/road_crossing_create",
            json!({
                "name":"Bridge","terrain":terrain,
                "spec":{"kind":{"bridge":{"thickness_m":0.35}},"start_m":[-7.0,2.0,0.0],"end_m":[7.0,2.0,0.0],"half_width_m":2.0}
            }),
        );
        assert_eq!(bridge["result"]["separate_deck"], true, "{bridge}");
        let ford = rpc(
            &mut session,
            "foreplay/road_crossing_create",
            json!({
                "name":"Ford","terrain":terrain,
                "spec":{"kind":"ford","start_m":[-7.0,0.0,7.0],"end_m":[7.0,0.0,7.0],"half_width_m":2.0}
            }),
        );
        assert_eq!(ford["result"]["separate_deck"], false, "{ford}");
        let scene = IrScene::from_fscn_str(&session.tree.active_scene.to_fscn_string()).unwrap();
        let mut restored = HarnessSession::new(scene);
        let probe = rpc(
            &mut restored,
            "foreplay/road_crossing_probe",
            json!({
                "node_id":bridge["result"]["node_id"],"points_m":[[0.0,3.0,0.0],[0.0,1.0,0.0]]
            }),
        );
        assert_eq!(probe["result"]["base_support_below"][0]["layer"], "deck");
        assert_eq!(probe["result"]["base_support_below"][0]["height_m"], 2.0);
        assert_eq!(probe["result"]["base_support_below"][1]["layer"], "bed");
        let probe = rpc(
            &mut restored,
            "foreplay/road_crossing_probe",
            json!({
                "node_id":ford["result"]["node_id"],"points_m":[[0.0,1.0,7.0]]
            }),
        );
        assert_eq!(probe["result"]["base_support_below"][0]["height_m"], 0.0);
        let blocked = rpc(
            &mut restored,
            "foreplay/road_create",
            json!({
                "name":"Invalid graded overlap","terrain":terrain,
            "spec":{"points_m":[[0.0,0.0,4.0],[0.0,0.0,9.0]],"half_width_m":2.0,"apron_m":2.0}
            }),
        );
        assert!(
            blocked["error"]["message"]
                .as_str()
                .is_some_and(|msg| msg.contains("ford bed")),
            "{blocked}"
        );
        assert_eq!(restored.tree.active_scene.nodes.len(), 2);
    }

    #[test]
    fn road_evolve_saves_worn_support_and_neptune_receiver_atomically() {
        let mut session = HarnessSession::new(IrScene::new("Persistent road"));
        let terrain = RoadTerrain {
            width: 49,
            height: 41,
            origin_xz_m: [-24.0, -20.0],
            cell_size_m: 1.0,
            heights_m: (0..41)
                .flat_map(|_| (0..49).map(|x| (24.0 - x as f32) * 0.04))
                .collect(),
        };
        let spec = RoadSpec {
            points_m: vec![[-6.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
            ..RoadSpec::default()
        };
        let create = rpc(
            &mut session,
            "foreplay/road_create",
            json!({"name":"Persistent road","spec":spec,"terrain":terrain}),
        );
        let id = &create["result"]["node_id"];
        assert!(!id.is_null(), "{create}");
        let before_scene = session.tree.active_scene.to_fscn_string();
        let probes = [[0.25, -0.75], [4.25, 1.75]];
        let before = rpc(
            &mut session,
            "foreplay/road_cook",
            json!({"node_id":id,"sample_xz_m":probes}),
        );
        let before_height = before["result"]["sample_heights_m"][0].as_f64().unwrap();
        let rainfall = json!({"dt_s":0.25,"rain_m_per_s":0.02,"infiltration_m_per_s":0.0,"evaporation_m_per_s":0.0});
        let evolve = rpc(
            &mut session,
            "foreplay/road_evolve",
            json!({
                "node_id":id,"commit":true,"sample_xz_m":probes,
                "outlets":[{"inlet_xz_m":[4.25,1.75],"receiver_xyz_m":[6.5,-1.3,3.5]}],
                "rain_steps":vec![rainfall;16],
                "wear_events":[{"position_xz_m":[0.25,-0.75],"slip_work_j":65_000.0}],
                "neptune":{"outlet_index":0,"owned_cell":[1,1],
                    "grid":{"dimensions":[5,4],"origin_xz_m":[5.0,2.0],"cell_size_m":1.0,
                        "bed_y_m":-1.5,"initial_depth_m":0.01,"max_depth_m":0.02}}
            }),
        );
        let result = &evolve["result"];
        assert_eq!(result["committed"], true, "{evolve}");
        let after_height = result["sample_heights_m"][0].as_f64().unwrap();
        assert!(
            before_height - after_height > 0.001,
            "{before_height} -> {after_height}"
        );
        let accepted = result["neptune_transfer"]["accepted_m3"].as_f64().unwrap();
        assert!((accepted - 0.01).abs() < 1e-6, "{evolve}");
        let contents = session.tree.active_scene.to_fscn_string();
        assert!(contents.contains("road_neptune_state"));
        let mut restored = HarnessSession::new(IrScene::from_fscn_str(&contents).unwrap());
        let after = rpc(
            &mut restored,
            "foreplay/road_cook",
            json!({"node_id":id,"sample_xz_m":probes}),
        );
        assert_eq!(
            after["result"]["sample_heights_m"],
            result["sample_heights_m"]
        );
        let full = rpc(
            &mut restored,
            "foreplay/road_evolve",
            json!({
                "node_id":id,"neptune":{"outlet_index":0,"owned_cell":[1,1]}
            }),
        );
        assert_eq!(full["result"]["neptune_transfer"]["accepted_m3"], 0.0);
        assert_eq!(restored.tree.active_scene.to_fscn_string(), contents);
        rpc(&mut session, "foreplay/undo", json!({}));
        assert_eq!(session.tree.active_scene.to_fscn_string(), before_scene);
        println!(
            "Road checkpoint: depression {:.3} mm, Neptune accepted {:.9} m³; saved, reopened and undone",
            (before_height - after_height) * 1000.0,
            accepted
        );
    }

    #[test]
    fn road_tool_mcp_preview_edit_undo_and_fscn_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("Road tools"));
        let tools = rpc(&mut session, "tools/list", json!({}));
        assert!(
            tools["result"]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| { tool["name"] == "foreplay/road_create" })
        );
        let terrain = RoadTerrain {
            width: 33,
            height: 33,
            origin_xz_m: [-16.0, -16.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 1089],
        };
        let spec = RoadSpec {
            points_m: vec![[-6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
            seed: 27,
            ..RoadSpec::default()
        };
        let created = rpc(
            &mut session,
            "tools/call",
            json!({
                "name":"foreplay/road_create",
                "arguments":{"name":"Logging road","spec":spec,"terrain":terrain}
            }),
        );
        let id = created["result"]["structuredContent"]["node_id"].clone();
        assert!(!id.is_null(), "{created}");
        let before = session.tree.active_scene.to_fscn_string();
        let loaded = IrScene::from_fscn_str(&before).unwrap();
        let mut reopened = HarnessSession::new(loaded);

        let preview = rpc(
            &mut reopened,
            "foreplay/road_cook",
            json!({
            "node_id":id,"sample_xz_m":[[0.0,-0.85],[0.0,0.0],[0.0,0.85],[32.0,0.0]], "roadside":true, "rain":0.5
            }),
        );
        let result = &preview["result"];
        let samples = result["sample_heights_m"]
            .as_array()
            .unwrap_or_else(|| panic!("{preview}"));
        assert_eq!(samples.len(), 4);
        assert!(samples[0].as_f64().unwrap() < samples[1].as_f64().unwrap());
        assert!(samples[2].as_f64().unwrap() < samples[1].as_f64().unwrap());
        assert!(samples[3].is_null());
        assert!(result["roadside"]["decal_anchors"].is_array());
        assert!(
            result["drainage_preview"]["samples"][0]["wetness"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert!(result["drainage_preview"]["samples"][3].is_null());
        assert_eq!(reopened.tree.active_scene.to_fscn_string(), before);

        let invalid = rpc(
            &mut reopened,
            "foreplay/road_update",
            json!({
                "node_id":id,"spec":{"points_m":[[50.0,0.0,0.0],[70.0,0.0,1.0]]}
            }),
        );
        assert_eq!(invalid["error"]["code"], -32602);
        assert_eq!(reopened.tree.active_scene.to_fscn_string(), before);

        let updated = rpc(
            &mut reopened,
            "foreplay/road_update",
            json!({
                "node_id":id,"spec":{"points_m":spec.points_m,"material":"dirt"}
            }),
        );
        assert_eq!(updated["result"]["node_id"], id);
        assert_ne!(reopened.tree.active_scene.to_fscn_string(), before);
        rpc(&mut reopened, "foreplay/undo", json!({}));
        assert_eq!(reopened.tree.active_scene.to_fscn_string(), before);
        let removed = rpc(&mut reopened, "foreplay/road_remove", json!({"node_id":id}));
        assert_eq!(removed["result"]["node_id"], id);
        assert!(reopened.tree.active_scene.nodes.is_empty());
        rpc(&mut reopened, "foreplay/undo", json!({}));
        assert_eq!(reopened.tree.active_scene.to_fscn_string(), before);
    }

    #[test]
    fn road_tool_requires_explicit_t_junction_and_reopens_the_shared_support() {
        let mut session = HarnessSession::new(IrScene::new("Road junction"));
        let terrain = RoadTerrain {
            width: 47,
            height: 47,
            origin_xz_m: [-23.0, -23.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 47 * 47],
        };
        let through = json!({
            "points_m":[[-14.0,0.0,0.0],[14.0,0.0,0.0]], "edges":["soft_verge","soft_verge"],"apron_m":2.0
        });
        let created = rpc(
            &mut session,
            "foreplay/road_create",
            json!({
                "name":"Main", "spec":through, "terrain":terrain
            }),
        );
        let through_id = &created["result"]["node_id"];
        assert!(!through_id.is_null(), "{created}");
        let branch = json!({
            "points_m":[[0.0,0.0,13.0],[0.0,0.0,0.0]], "edges":["soft_verge","soft_verge"],"apron_m":2.0
        });
        let implicit = rpc(
            &mut session,
            "foreplay/road_create",
            json!({
                "name":"Branch", "spec":branch, "terrain":terrain
            }),
        );
        assert_eq!(implicit["error"]["code"], -32602);
        assert_eq!(session.tree.active_scene.nodes.len(), 1);
        let explicit = rpc(
            &mut session,
            "foreplay/road_create",
            json!({
                "name":"Branch", "spec":branch,
                "junction":{"through":through_id,"position_xz_m":[0.0,0.0],"pinned_height_m":0.09}
            }),
        );
        let branch_id = &explicit["result"]["node_id"];
        assert!(!branch_id.is_null(), "{explicit}");
        let contents = session.tree.active_scene.to_fscn_string();
        let mut reopened = HarnessSession::new(IrScene::from_fscn_str(&contents).unwrap());
        let baked = rpc(
            &mut reopened,
            "foreplay/road_cook",
            json!({
                "node_id":branch_id, "sample_xz_m":[[0.0,0.0]]
            }),
        );
        let result = &baked["result"];
        assert!(
            (result["sample_heights_m"][0].as_f64().unwrap_or(-1.0) - 0.09).abs() < 1e-6,
            "{baked}"
        );
        assert!((result["length_m"].as_f64().unwrap() - 13.0).abs() < 0.01);
        let blocked = rpc(
            &mut reopened,
            "foreplay/road_remove",
            json!({"node_id":through_id}),
        );
        assert_eq!(blocked["error"]["code"], -32602);
        assert_eq!(reopened.tree.active_scene.to_fscn_string(), contents);
    }
}
