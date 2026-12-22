// SPDX-License-Identifier: GPL-3.0-only

//! Read-only contact trail geometry, grip and micro-runoff preview.

use foreplay_terrain::contact_trail::{
    ContactStamp, ContactTrail, ContactTrailConfig, TrailMaterial, TrailRain,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::rpc::RpcError;

pub(crate) const TOOL_NAME: &str = "foreplay/terrain_contact_trail_preview";
const MAX_STAMPS: usize = 64;
const MAX_RAIN_STEPS: usize = 8;
const MAX_PROBES: usize = 128;
const MAX_PREVIEW_CELLS: usize = 65_536;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Preview {
    #[serde(default = "default_cell_size")]
    cell_size_m: f32,
    stamps: Vec<ContactStamp>,
    #[serde(default)]
    rain: Vec<SupportRain>,
    #[serde(default)]
    probes: Vec<TrailProbe>,
}

fn default_cell_size() -> f32 {
    ContactTrailConfig::default().cell_size_m
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SupportRain {
    support_id: u64,
    step: TrailRain,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrailProbe {
    support_id: u64,
    position_xz_m: [f32; 2],
    material: TrailMaterial,
    base_wetness: f32,
}

pub(crate) fn preview(params: &Value) -> Result<Value, RpcError> {
    let input: Preview = serde_json::from_value(params.clone())
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    if input.stamps.len() > MAX_STAMPS
        || input.rain.len() > MAX_RAIN_STEPS
        || input.probes.len() > MAX_PROBES
    {
        return Err(RpcError::invalid_params(format!(
            "provide up to {MAX_STAMPS} stamps, {MAX_RAIN_STEPS} rain steps and {MAX_PROBES} probes"
        )));
    }
    if input.probes.iter().any(|probe| {
        !probe.position_xz_m.iter().all(|axis| axis.is_finite())
            || !(0.0..=1.0).contains(&probe.base_wetness)
    }) {
        return Err(RpcError::invalid_params(
            "probes need finite XZ coordinates in metres and base wetness in [0, 1]",
        ));
    }

    let config = ContactTrailConfig {
        cell_size_m: input.cell_size_m,
        max_cells: MAX_PREVIEW_CELLS,
    };
    let mut trail =
        ContactTrail::new(config).map_err(|error| RpcError::invalid_params(error.to_string()))?;

    let stamp_receipts = input
        .stamps
        .into_iter()
        .enumerate()
        .map(|(index, stamp)| {
            let receipt = trail
                .apply_stamp(stamp)
                .map_err(|error| RpcError::invalid_params(format!("stamp {index}: {error}")))?;
            Ok(json!({"support_id": stamp.support_id, "ledger": receipt}))
        })
        .collect::<Result<Vec<_>, RpcError>>()?;

    let before_rain: Vec<_> = input
        .probes
        .iter()
        .map(|probe| measure(&trail, probe))
        .collect();
    let water_receipts = input
        .rain
        .into_iter()
        .enumerate()
        .map(|(index, rain)| {
            let receipt = trail
                .step_water(rain.support_id, rain.step)
                .map_err(|error| RpcError::invalid_params(format!("rain step {index}: {error}")))?;
            Ok(json!({"support_id": rain.support_id, "ledger": receipt}))
        })
        .collect::<Result<Vec<_>, RpcError>>()?;

    let probes: Vec<_> = input
        .probes
        .iter()
        .zip(before_rain)
        .map(|(probe, before)| {
            json!({
                "support_id": probe.support_id,
                "position_xz_m": probe.position_xz_m,
                "material": probe.material,
                "base_wetness": probe.base_wetness,
                "before_rain": before,
                "after_rain": measure(&trail, probe),
            })
        })
        .collect();
    Ok(json!({
        "cell_size_m": config.cell_size_m,
        "cell_count": trail.cell_count(),
        "stamp_receipts": stamp_receipts,
        "water_receipts": water_receipts,
        "probes": probes,
    }))
}

fn measure(trail: &ContactTrail, probe: &TrailProbe) -> Value {
    let sample = trail.sample(probe.support_id, probe.position_xz_m);
    json!({
        "depth_m": sample.depth_m,
        "rim_m": sample.rim_m,
        "height_delta_m": sample.height_delta_m(),
        "compaction": sample.compaction,
        "shear": sample.shear,
        "pigment": sample.pigment,
        "water_depth_m": sample.water_depth_m,
        "grip_multiplier": sample.grip_multiplier(probe.material, probe.base_wetness),
    })
}

pub(crate) fn schema() -> Value {
    let point = json!({"type":"array", "minItems":2, "maxItems":2, "items":{"type":"number"}});
    let unit_interval = json!({"type":"number", "minimum":0, "maximum":1});
    let half_extent = json!({"type":"number", "minimum":0.01, "maximum":2.0});
    let contact_input = json!({"type":"number", "minimum":0, "maximum":1_000_000});
    let support_id = json!({"type":"integer", "minimum":0});
    let material = json!({"enum":["snow","sand","mud"]});
    json!({
        "name": TOOL_NAME,
        "description": "Preview world-space foot, tire and slide marks. Apply optional local rain steps and compare depth, rim, pooled water and grip at each probe before and after rain.",
        "annotations": {"readOnlyHint": true, "idempotentHint": true, "openWorldHint": false},
        "inputSchema": {
            "type": "object",
            "required": ["stamps"],
            "additionalProperties": false,
            "properties": {
                "cell_size_m": {"type":"number", "minimum":0.01, "maximum":1, "default":0.04},
                "stamps": {
                    "type": "array",
                    "maxItems": MAX_STAMPS,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": [
                            "support_id", "start_xz_m", "end_xz_m", "direction_xz",
                            "half_length_m", "half_width_m", "load_n", "slip_work_j",
                            "kind", "material", "wetness"
                        ],
                        "properties": {
                            "support_id": support_id,
                            "start_xz_m": point,
                            "end_xz_m": point,
                            "direction_xz": point,
                            "half_length_m": half_extent,
                            "half_width_m": half_extent,
                            "load_n": contact_input,
                            "slip_work_j": contact_input,
                            "kind": {"enum": ["boot", "tire", "slide"]},
                            "material": material,
                            "wetness": unit_interval
                        }
                    }
                },
                "rain": {
                    "type":"array",
                    "maxItems": MAX_RAIN_STEPS,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["support_id", "step"],
                        "properties": {
                            "support_id": support_id,
                            "step": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["rainfall_m", "infiltration_m", "evaporation_m"],
                                "properties": {
                                    "rainfall_m": unit_interval,
                                    "infiltration_m": unit_interval,
                                    "evaporation_m": unit_interval
                                }
                            }
                        }
                    }
                },
                "probes": {
                    "type":"array",
                    "maxItems": MAX_PROBES,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["support_id", "position_xz_m", "material", "base_wetness"],
                        "properties": {
                            "support_id": support_id,
                            "position_xz_m": point,
                            "material": material,
                            "base_wetness": unit_interval
                        }
                    }
                }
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
    fn mcp_contact_trail_is_listed_read_only_and_reports_wet_grip() {
        let mut session = HarnessSession::new(IrScene::new("Contact trail preview"));
        let original_scene = session.tree.active_scene.to_fscn_string();
        let list = json!({"jsonrpc":"2.0", "id":1, "method":"tools/list", "params":{}});
        let response: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &list.to_string(),
        ))
        .unwrap();
        let tool = response["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == TOOL_NAME)
            .unwrap();
        assert_eq!(tool["annotations"]["readOnlyHint"], true);
        assert_eq!(
            tool["inputSchema"]["properties"]["stamps"]["maxItems"],
            MAX_STAMPS
        );

        let request = json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": TOOL_NAME,
                "arguments": {
                    "stamps": [{
                        "support_id":7, "start_xz_m":[-1.0,0.0], "end_xz_m":[1.0,0.0],
                        "direction_xz":[1.0,0.0], "half_length_m":0.24, "half_width_m":0.16,
                        "kind":"tire", "material":"mud", "load_n":3400.0, "slip_work_j":420.0,
                        "wetness":0.72
                    }],
                    "rain": [{
                        "support_id":7, "step":{"rainfall_m":0.014,"infiltration_m":0.002,"evaporation_m":0.001}
                    }],
                    "probes": [
                        {"support_id":7,"position_xz_m":[0.0,0.0],"material":"mud","base_wetness":0.72},
                        {"support_id":8,"position_xz_m":[0.0,0.0],"material":"mud","base_wetness":0.72}
                    ]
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
        assert!(
            result["stamp_receipts"][0]["ledger"]["rim_added_m3"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert!(
            result["water_receipts"][0]["ledger"]["stored_m3"]
                .as_f64()
                .unwrap()
                > 0.0
        );

        let before = &result["probes"][0]["before_rain"];
        let after = &result["probes"][0]["after_rain"];
        assert!(before["depth_m"].as_f64().unwrap() > 0.0);
        assert_eq!(before["water_depth_m"], 0.0);
        assert!(after["water_depth_m"].as_f64().unwrap() > 0.0);
        assert!(
            after["grip_multiplier"].as_f64().unwrap()
                < before["grip_multiplier"].as_f64().unwrap()
        );
        assert_eq!(result["probes"][1]["after_rain"]["depth_m"], 0.0);
        assert_eq!(result["probes"][1]["after_rain"]["grip_multiplier"], 1.0);
        assert_eq!(session.tree.active_scene.to_fscn_string(), original_scene);
    }
}
