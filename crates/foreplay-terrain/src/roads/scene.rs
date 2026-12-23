// SPDX-License-Identifier: MPL-2.0
//! Resolve authored scene road references before invoking the terrain cooker.

use foreplay_ir::{
    IrNode, IrValue, NodeId,
    road::{ROAD_SURFACE_STATE_PROPERTY, RoadSpec, RoadTJunction, RoadTerrain},
};

use super::authored::{
    AtGradeTJunction, AuthoredRoadNetwork, cook_bound_network, cook_bound_t_junction,
};
use super::surface_state::RoadSurfaceState;

pub fn read_surface_checkpoint(node: &IrNode) -> Result<Option<RoadSurfaceState>, String> {
    match node.properties.get(ROAD_SURFACE_STATE_PROPERTY) {
        None => Ok(None),
        Some(IrValue::String(snapshot)) => serde_json::from_str(snapshot)
            .map(Some)
            .map_err(|error| format!("invalid road surface checkpoint for {}: {error}", node.name)),
        Some(_) => Err(format!("invalid road surface checkpoint for {}", node.name)),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneRoad {
    pub id: NodeId,
    pub spec: RoadSpec,
    pub junction: Option<RoadTJunction>,
}

impl SceneRoad {
    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        Ok(Self {
            id: node.id,
            spec: RoadSpec::from_node(node)?,
            junction: RoadTJunction::from_node(node)?,
        })
    }
}

/// Cook all corridors attached to a single saved terrain tile.
pub fn cook_scene_roads(
    terrain: &RoadTerrain,
    jobs: &[SceneRoad],
) -> Result<AuthoredRoadNetwork, String> {
    let mut attached = jobs
        .iter()
        .filter_map(|road| road.junction.as_ref().map(|j| (road, j)));
    let Some((branch, junction)) = attached.next() else {
        let specs: Vec<_> = jobs.iter().map(|road| road.spec.clone()).collect();
        return cook_bound_network(terrain, &specs).map_err(|e| e.to_string());
    };
    if jobs.len() != 2 || attached.next().is_some() {
        return Err(
            "an explicit T-junction tile requires exactly one through road and one branch".into(),
        );
    }
    let through = jobs
        .iter()
        .find(|road| road.id == junction.through && road.id != branch.id)
        .ok_or("the T-junction through road must share the branch's terrain tile")?;
    junction.validate()?;
    let mut network = cook_bound_t_junction(
        terrain,
        &through.spec,
        &branch.spec,
        AtGradeTJunction {
            position_xz_m: junction.position_xz_m,
            pinned_height_m: junction.pinned_height_m,
        },
    )
    .map_err(|e| e.to_string())?;
    if jobs[0].id == branch.id {
        network.centerlines.swap(0, 1);
        for prop in &mut network.ecology.furniture {
            if prop.road_index < 2 {
                prop.road_index = 1 - prop.road_index;
            }
        }
    }
    Ok(network)
}
