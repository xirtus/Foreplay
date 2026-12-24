// SPDX-License-Identifier: GPL-3.0-only

//! Preview grade-separated Causeway support without mutating the scene.

use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_terrain::roads::interchange::{CookedInterchange, InterchangeSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::rpc::RpcError;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Preview {
    spec: InterchangeSpec,
    #[serde(default)]
    probes_m: Vec<[f32; 3]>,
    #[serde(default)]
    include_route_knots: bool,
}

pub(crate) fn preview(params: &Value) -> Result<Value, RpcError> {
    let input: Preview = serde_json::from_value(params.clone())
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    if input.probes_m.len() > 128 || input.probes_m.iter().flatten().any(|n| !n.is_finite()) {
        return Err(RpcError::invalid_params(
            "provide up to 128 finite XYZ support probes in metres",
        ));
    }
    let cooked = CookedInterchange::cook(input.spec)
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    let supports = cooked
        .surfaces
        .iter()
        .map(|surface| {
            json!({
                "id": surface.id,
                "vertices": surface.vertices.len(),
                "triangles": surface.indices.len() / 3,
            })
        })
        .collect::<Vec<_>>();
    let routes = cooked
        .routes
        .iter()
        .map(|route| {
            let distance_m: f32 = route
                .knots
                .windows(2)
                .map(|pair| pair[0].position_m.distance(pair[1].position_m))
                .sum();
            let mut result = json!({
                "id": route.id,
                "distance_m": distance_m,
                "start_m": route.knots.first().map(|knot| knot.position_m.to_array()),
                "finish_m": route.knots.last().map(|knot| knot.position_m.to_array()),
                "support_sequence": route.knots.iter().map(|knot| knot.support).fold(
                    Vec::new(), |mut sequence, support| {
                        if sequence.last() != Some(&support) {
                            sequence.push(support);
                        }
                        sequence
                    },
                ),
            });
            if input.include_route_knots {
                result["knots"] = json!(route.knots);
            }
            result
        })
        .collect::<Vec<_>>();
    let probes = input
        .probes_m
        .into_iter()
        .map(|probe| {
            let p = Vec3::from_array(probe);
            cooked.sample_below(p.xz(), p.y).map(|hit| {
                json!({
                    "id": hit.id,
                    "position_m": hit.position_m.to_array(),
                    "normal": hit.normal.to_array(),
                })
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "through_lanes_per_direction": cooked.through_lanes_per_direction,
        "shoulder": cooked.shoulder,
        "supports": supports,
        "routes": routes,
        "connections": cooked.connections,
        "support_below": probes,
    }))
}

pub(crate) fn schema() -> Value {
    let point = json!({"type":"array", "minItems":3, "maxItems":3, "items":{"type":"number"}});
    json!({
        "name": "foreplay/road_plan_interchange",
        "description": "Cook and preview a diamond interchange with directed ramp movements. XYZ probes return the highest support at or below the supplied Y coordinate.",
        "inputSchema": {
            "type": "object",
            "required": ["spec"],
            "additionalProperties": false,
            "properties": {
                "spec": {
                    "type": "object",
                    "required": ["family", "origin_m", "heading_rad"],
                    "additionalProperties": false,
                    "properties": {
                        "family": {"enum": ["divided_highway", "freeway"]},
                        "origin_m": point,
                        "heading_rad": {"type":"number"}
                    }
                },
                "probes_m": {"type":"array", "maxItems":128, "items":point},
                "include_route_knots": {"type":"boolean", "default":false}
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HarnessSession, rpc::HarnessRpcServer};
    use foreplay_ir::IrScene;

    #[test]
    fn freeway_preview_keeps_both_levels_and_directed_ramps() {
        let mut session = HarnessSession::new(IrScene::new("Causeway freeway"));
        let request = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {
                "name": "foreplay/road_plan_interchange",
                "arguments": {
                    "spec": {"family":"freeway", "origin_m":[0.0,0.0,0.0], "heading_rad":0.0},
                    "probes_m":[[0.0,3.0,12.0],[0.0,16.0,12.0]]
                }
            }
        });
        let response: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &request.to_string(),
        ))
        .unwrap();
        let result = &response["result"]["structuredContent"];
        assert!(result.is_object(), "{response}");
        assert_eq!(result["through_lanes_per_direction"], 3);
        assert_eq!(result["shoulder"]["rumble_pitch_m"], 0.75);
        assert_eq!(result["shoulder"]["total_width_m"], 2.5);
        let routes = result["routes"].as_array().unwrap();
        for id in [
            "eastbound_through",
            "westbound_through",
            "eastbound_entry",
            "westbound_entry",
            "eastbound_exit",
            "westbound_exit",
            "overpass",
        ] {
            assert!(routes.iter().any(|route| route["id"] == id), "{id}");
        }
        assert_eq!(result["support_below"][1]["id"], "overpass");
        assert_eq!(result["support_below"][0]["id"], "westbound");
        let connections = result["connections"].as_array().unwrap();
        assert_eq!(
            connections
                .iter()
                .filter(|edge| edge["kind"] == "merge")
                .count(),
            2
        );
        assert_eq!(
            connections
                .iter()
                .filter(|edge| edge["kind"] == "diverge")
                .count(),
            2
        );
    }
}
