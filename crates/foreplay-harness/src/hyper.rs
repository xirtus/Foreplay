// SPDX-License-Identifier: GPL-3.0-only
//! Read-only, embedded Hyper trial tools. The CLI and MCP use the same handlers.
//! There is no path, executable, source text or editable scene argument.
mod context;
use crate::rpc::RpcError;
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::HydratedGameSession;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const BEACON: &str = include_str!("../../../templates/hyper-rpg/last_beacon.fscn");
const ARENA: &str = include_str!("../../../templates/hyper-rpg/combat_arena.fscn");
const SCORE: &str = "hyper.scorecard";
const INSPECT: &str = "hyper.inspect";
const SMOKE: &str = "hyper.smoke";
const CAPABILITIES: &str = "project.capabilities";
const PARITY: &str = include_str!("../../../docs/ports/hyper-gamedev-suite/parity.json");
const SKILL: &str = "ga_skill_ground_pound";

fn fields<'a>(
    params: &'a Value,
    allowed: &[&str],
) -> Result<&'a serde_json::Map<String, Value>, RpcError> {
    let args = params
        .as_object()
        .ok_or_else(|| RpcError::invalid_params("expected an object"))?;
    if args.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err(RpcError::invalid_params("unsupported argument"));
    }
    Ok(args)
}

fn scorecard(raw: &str, filter: Option<u64>) -> Result<Value, String> {
    let mut data: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let version = match data["schema"].as_str() {
        Some("foreplay.hyper_benchmark/1") => 1,
        Some("foreplay.hyper_benchmark/2") => 2,
        _ => return Err("unknown scorecard schema".into()),
    };
    let rows = data
        .get_mut("rows")
        .and_then(Value::as_array_mut)
        .ok_or("expected scorecard rows")?;
    let mut ids = BTreeSet::new();
    let mut totals = BTreeMap::<String, usize>::new();
    for row in rows.iter() {
        let id = row["id"].as_u64().ok_or("missing numeric ID")?;
        let status = row["status"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("missing row status")?;
        if !(1..=93).contains(&id)
            || !ids.insert(id)
            || row["name"].as_str().is_none_or(|s| s.is_empty())
        {
            return Err("invalid scorecard row".into());
        }
        if version == 2
            && !matches!(
                status,
                "partial" | "indexed" | "needs_mapping" | "equivalent"
            )
        {
            return Err("unknown parity status".into());
        }
        *totals.entry(status.into()).or_default() += 1;
    }
    if ids.len() != 93 {
        return Err("incomplete scorecard".into());
    }
    if let Some(id) = filter {
        rows.retain(|r| r["id"] == id);
    }
    if data["totals"] != json!(totals)
        || (version == 2
            && data["equivalent"] != json!(totals.get("equivalent").copied().unwrap_or(0)))
    {
        return Err("scorecard schema or totals disagree".into());
    }
    Ok(data)
}

fn unique(scene: &IrScene, group: &str) -> Result<NodeId, String> {
    let mut found = scene
        .nodes
        .values()
        .filter(|n| n.groups.iter().any(|g| g == group));
    let id = found.next().ok_or_else(|| format!("missing {group}"))?.id;
    if found.next().is_some() {
        return Err(format!("ambiguous {group}"));
    }
    Ok(id)
}

fn validate(scene: &IrScene, campaign: bool) -> Result<(), String> {
    if scene.nodes.values().filter(|n| n.parent.is_none()).count() != 1 {
        return Err("expected one root".into());
    }
    for (&id, n) in &scene.nodes {
        let mut ancestors = BTreeSet::from([id]);
        let mut parent = n.parent;
        while let Some(p) = parent {
            if !ancestors.insert(p) {
                return Err("parent cycle".into());
            }
            parent = scene.nodes.get(&p).ok_or("missing parent")?.parent;
        }
        if let Some(v) = n.properties.get("position")
            && !matches!(v,IrValue::Vec3(p) if p.iter().all(|v|v.is_finite()))
        {
            return Err("invalid position".into());
        }
    }
    if scene
        .connections
        .iter()
        .any(|c| !scene.nodes.contains_key(&c.from_node) || !scene.nodes.contains_key(&c.to_node))
    {
        return Err("dangling signal".into());
    }
    let player = unique(scene, "players")?;
    if campaign {
        for group in [
            "campaign",
            "quest",
            "spellbook",
            "workshop",
            "beacon",
            "guild",
        ] {
            unique(scene, group)?;
        }
    } else {
        unique(scene, "boss")?;
        let abilities = scene.nodes[&player].properties.get("gas_abilities");
        if !matches!(abilities,Some(IrValue::Array(a)) if a.iter().any(|v|matches!(v,IrValue::String(s) if s==SKILL)))
        {
            return Err("missing authored arena ability".into());
        }
    }
    Ok(())
}

fn load(name: &str) -> Result<HydratedGameSession, String> {
    let raw = match name {
        "last_beacon" => BEACON,
        "combat_arena" => ARENA,
        _ => return Err("unknown fixture".into()),
    };
    let scene = IrScene::from_fscn_str(raw).map_err(|e| e.to_string())?;
    validate(&scene, name == "last_beacon")?;
    HydratedGameSession::try_from_ir_scene(scene).map_err(|e| e.to_string())
}

fn inspect(name: &str) -> Result<Value, String> {
    let game = load(name)?;
    let scene = &game.scene;
    let telemetry = game.telemetry_receipt();
    let nodes: Vec<_> = scene
        .nodes
        .values()
        .map(|node| {
            let mut node_summary = json!({"id":format!("{}:{}",node.id.index,node.id.generation),
            "name":node.name,"class":node.class_name,"groups":node.groups,
            "parent":node.parent.map(|p|format!("{}:{}",p.index,p.generation))});
            let mut tuning = BTreeMap::new();
            for (key, v) in &node.properties {
                if !matches!(
                    key.as_str(),
                    "gas_mana"
                        | "gas_health"
                        | "spell_cost"
                        | "spell_cooldown_ticks"
                        | "ore_cost"
                        | "ore_required"
                        | "required"
                        | "reward_xp"
                        | "reward_gold"
                        | "move_speed"
                        | "interact_radius"
                ) {
                    continue;
                }
                match v {
                    IrValue::I64(x) => {
                        tuning.insert(key, json!(x));
                    }
                    IrValue::F64(x) if x.is_finite() => {
                        tuning.insert(key, json!(x));
                    }
                    _ => {}
                }
            }
            if !tuning.is_empty() {
                node_summary["authored"] = json!(tuning)
            }
            node_summary
        })
        .collect();
    Ok(
        json!({"scene":name,"title":scene.name,"nodes":nodes,"node_count":nodes.len(),
        "signal_count":scene.connections.len(),"feel_controls":scene.feel_overrides.len(),
        "active_subsystems":telemetry.active_subsystems,"combatants":game.combatants.len(),
        "initial_hash":format!("{:016x}",telemetry.state_hash_u64)}),
    )
}

fn arena_check() -> Result<Value, String> {
    let mut game = load("combat_arena")?;
    let hero = unique(&game.scene, "players")?;
    let boss = unique(&game.scene, "boss")?;
    let sample = |g: &HydratedGameSession| -> Result<(f64, f64), String> {
        let mana = g
            .combatants
            .get(&hero)
            .and_then(|p| p.abilities.attributes.current("Mana"))
            .ok_or("missing mana")?;
        let hp = g.combatants.get(&boss).ok_or("missing boss")?.duel.hp;
        Ok((mana, hp))
    };
    let (mana, hp) = sample(&game)?;
    game.use_encounter_ability(SKILL)?;
    let (after, remaining) = sample(&game)?;
    if !(after < mana && remaining < hp && remaining > 0.) {
        return Err("missing arena consequence".into());
    }
    let previous = game.combatants.clone();
    let refusal = game
        .use_encounter_ability(SKILL)
        .err()
        .is_some_and(|e| e.contains("cooldown"));
    if !refusal || previous != game.combatants {
        return Err("cooldown failed".into());
    }
    let cooldown = game.combatants[&hero].abilities.granted_abilities[SKILL].cooldown_ticks;
    let receipt = game.run_headless_ticks(cooldown);
    game.use_encounter_ability(SKILL)?;
    let (second, health) = sample(&game)?;
    if !(second < after && health < remaining) {
        return Err("ability did not recover".into());
    }
    Ok(
        json!({"scene":"combat_arena","ability":SKILL,"mana":[mana,after,second],
        "target_health":[hp,remaining,health],"refused_during_cooldown":refusal,
        "recovery_ticks":receipt.frame_count}),
    )
}

fn smoke() -> Result<Value, String> {
    use foreplay_player::showcase::{Game, verify_game};
    let campaign = verify_game(Game::Hyper)?;
    let arena = arena_check()?;
    let run = foreplay_net::harbor_match::benchmark()
        .map_err(|e| format!("network benchmark failed: {e:?}"))?;
    Ok(json!({"campaign":campaign,"arena":arena,
        "multiplayer":{"transport":"in-process","ticks":run.ticks,"deliveries":run.deliveries,"scores":run.scores,
         "winner":run.winner,"host":run.host,"guild_leader":run.guild_leader,"trace":format!("{:016x}",run.replay_hash)}}))
}

fn execute(name: &str, args: &Value) -> Result<Value, RpcError> {
    let result = match name {
        SCORE => {
            let args = fields(args, &["id"])?;
            let filter = args
                .get("id")
                .map(|id| {
                    id.as_u64()
                        .filter(|n| (1..=93).contains(n))
                        .ok_or_else(|| RpcError::invalid_params("id must be an integer in 1..=93"))
                })
                .transpose()?;
            scorecard(PARITY, filter)
        }
        INSPECT => {
            let name = fields(args, &["scene"])?
                .get("scene")
                .and_then(Value::as_str)
                .filter(|s| matches!(*s, "last_beacon" | "combat_arena"))
                .ok_or_else(|| {
                    RpcError::invalid_params("scene must be last_beacon or combat_arena")
                })?;
            inspect(name)
        }
        CAPABILITIES => {
            fields(args, &[])?;
            Ok(json!(foreplay_player::hyper::provider::report()))
        }
        SMOKE => {
            fields(args, &[])?;
            smoke()
        }
        _ => return Err(RpcError::invalid_params("unknown tool")),
    };
    result.map_err(RpcError::internal)
}

pub fn cli(args: &[String]) -> Result<Value, RpcError> {
    match args {
        [op, scene, rest @ ..] if op == "context" => context::cli_preview(scene, rest),
        [op, exhibit, ticks] if op == "run-context" => context::call(
            context::RUN,
            &json!({"exhibit":exhibit,"ticks":ticks.parse::<u16>().map_err(|_| RpcError::invalid_params("invalid ticks"))?}),
            None,
        ),
        [op] if op == "scorecard" => execute(SCORE, &json!({})),
        [op, id] if op == "scorecard" => execute(
            SCORE,
            &json!({"id":id.parse::<u64>().map_err(|_|RpcError::invalid_params("invalid ID"))?}),
        ),
        [op, scene] if op == "inspect" => execute(INSPECT, &json!({"scene":scene})),
        [op] if op == "capabilities" => execute(CAPABILITIES, &json!({})),
        [op] if op == "smoke" => execute(SMOKE, &json!({})),
        _ => Err(RpcError::invalid_params(
            "hyper scorecard [ID] | hyper inspect last_beacon|combat_arena | hyper smoke | project context SCENE [ID ...] [--links] [--details] | project run-context EXHIBIT TICKS | project capabilities",
        )),
    }
}

pub(crate) fn mcp(
    method: &str,
    params: &Value,
    active: Option<&IrScene>,
) -> Result<Value, RpcError> {
    match method {
        "initialize" => {
            let requested = params["protocolVersion"].as_str();
            let protocol = match requested {
                Some("2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25") => {
                    requested.unwrap()
                }
                _ => "2025-06-18",
            };
            Ok(
                json!({"protocolVersion":protocol,"capabilities":{"tools":{}},
                "serverInfo":{"name":"foreplay-harness","version":env!("CARGO_PKG_VERSION")}}),
            )
        }
        "ping" => Ok(json!({})),
        "tools/list" => {
            let mut list = json!({"tools":[
                {"name":SCORE,"description":"Read the 93-row Hyper implementation scorecard, optionally filtering one ID.",
                 "inputSchema":{"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":93}},"additionalProperties":false}},
                {"name":INSPECT,"description":"Parse, validate and inspect one embedded Hyper IR scene without changing the editor.",
                 "inputSchema":{"type":"object","properties":{"scene":{"type":"string","enum":["last_beacon","combat_arena"]}},
                    "required":["scene"],"additionalProperties":false}},
                {"name":CAPABILITIES,"description":"Local room operations and unsupported services. Does not list live players, bind sockets or contact services.",
                 "inputSchema":{"type":"object","properties":{},"additionalProperties":false}},
                {"name":SMOKE,"description":"Run deterministic headless Hyper gameplay and two-client session checks.",
                 "inputSchema":{"type":"object","properties":{},"additionalProperties":false}}
            ]});
            list["tools"]
                .as_array_mut()
                .unwrap()
                .extend(context::tools(active.is_some()));
            Ok(list)
        }
        "tools/call" => {
            let params = fields(params, &["name", "arguments", "_meta"])?;
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| RpcError::invalid_params("expected a tool name"))?;
            let empty = json!({});
            let args = params.get("arguments").unwrap_or(&empty);
            let result = match name {
                context::CONTEXT | context::RUN => context::call(name, args, active),
                _ => execute(name, args),
            };
            match result {
                Ok(value) => {
                    let text = if name == context::CONTEXT {
                        value["markdown"].as_str().unwrap_or_default().to_owned()
                    } else {
                        value.to_string()
                    };
                    Ok(
                        json!({"content":[{"type":"text","text":text}],"structuredContent":value,"isError":false}),
                    )
                }
                Err(e) if e.code == -32603 => {
                    Ok(json!({"isError":true,"content":[{"type":"text","text":e.message}]}))
                }
                Err(e) => Err(e),
            }
        }
        _ => Err(RpcError::method_not_found(method)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HarnessRpcServer, HarnessSession};

    fn request(method: &str, params: Value) -> Value {
        let input = json!({"jsonrpc":"2.0","id":31,"method":method,"params":params});
        let response: Value =
            serde_json::from_str(&HarnessRpcServer::handle_hyper_json(&input.to_string())).unwrap();
        assert_eq!(response["id"], 31);
        response
    }

    #[test]
    fn provider_only_discloses_static_local_support() {
        let local = cli(&["capabilities".into()]).unwrap();
        assert_eq!(local["scope"], "this_computer");
        assert_eq!(local["players_per_room"], 2);
        assert_eq!(local["available"].as_array().unwrap().len(), 2);
        assert_eq!(local["unavailable"].as_array().unwrap().len(), 14);
        let denied = request(
            "tools/call",
            json!({"name":CAPABILITIES,"arguments":{"provider":"external"}}),
        );
        assert_eq!(denied["error"]["code"], -32602);
    }

    #[test]
    fn tools_work_from_both_transports_without_changing_the_workspace() {
        let init = request("initialize", json!({"protocolVersion":"2025-06-18"}));
        assert!(init["result"]["capabilities"]["tools"].is_object());
        assert!(
            HarnessRpcServer::handle_hyper_json(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
            )
            .is_empty()
        );
        assert_eq!(
            request("tools/list", json!({}))["result"]["tools"]
                .as_array()
                .unwrap()
                .len(),
            6
        );
        let mut session = HarnessSession::new(IrScene::new("Keep"));
        let previous = session.tree.active_scene.clone();
        for name in ["last_beacon", "combat_arena"] {
            let args = json!({"name":INSPECT,"arguments":{"scene":name}});
            let response = request("tools/call", args.clone());
            let cli_value = cli(&["inspect".into(), name.into()]).unwrap();
            assert_eq!(response["result"]["structuredContent"], cli_value);
            assert!(cli_value["node_count"].as_u64().unwrap() > 10);
            let raw = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":args});
            let full: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
                &mut session,
                &raw.to_string(),
            ))
            .unwrap();
            assert_eq!(full["result"], response["result"]);
        }
        assert_eq!(session.tree.active_scene, previous);
    }

    #[test]
    fn scorecard_validates_all_rows_even_when_filtered() {
        assert!(scorecard("[]", None).is_err());
        let one = request("tools/call", json!({"name":SCORE,"arguments":{"id":93}}));
        let rows = one["result"]["structuredContent"]["rows"]
            .as_array()
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["name"], "HyperAIStudioLite");
        let mut data = cli(&["scorecard".into()]).unwrap();
        assert_eq!(data["rows"].as_array().unwrap().len(), 93);
        let mut inconsistent = data.clone();
        inconsistent["equivalent"] = json!(93);
        assert!(scorecard(&inconsistent.to_string(), Some(93)).is_err());
        let mut legacy = data.clone();
        legacy["schema"] = json!("foreplay.hyper_benchmark/1");
        assert!(scorecard(&legacy.to_string(), None).is_ok());
        data["rows"][1]["id"] = data["rows"][0]["id"].clone();
        assert!(scorecard(&data.to_string(), Some(93)).is_err());
    }

    #[test]
    fn paths_scripts_bad_ids_and_missing_abilities_are_rejected() {
        for args in [
            json!({"name":INSPECT,"arguments":{"scene":"../../other"}}),
            json!({"name":SCORE,"arguments":{"id":94}}),
            json!({"name":SMOKE,"arguments":{"script":"test"}}),
            json!({"name":"foreplay/run_gdscript_ticks"}),
        ] {
            assert_eq!(request("tools/call", args)["error"]["code"], -32602);
        }
        assert_eq!(
            request("foreplay/export_project", json!({}))["error"]["code"],
            -32601
        );
        let mut scene = IrScene::from_fscn_str(ARENA).unwrap();
        let id = unique(&scene, "players").unwrap();
        scene
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .remove("gas_abilities");
        assert!(validate(&scene, false).is_err());
    }

    #[test]
    fn smoke_checks_real_state_changes() {
        let reply = request("tools/call", json!({"name":SMOKE}));
        let run = &reply["result"]["structuredContent"];
        let campaign = &run["campaign"];
        assert_eq!(
            campaign["game"],
            foreplay_player::showcase::Game::Hyper.title()
        );
        assert!(campaign["completion_tick"].as_u64().unwrap() > 0);
        assert_eq!(campaign["ticks"], campaign["frame_checks"]);
        assert_eq!(run["arena"]["mana"], json!([80., 60., 40.]));
        assert_eq!(run["arena"]["recovery_ticks"], 60);
        assert_eq!(run["arena"]["target_health"], json!([2100., 2062., 2024.]));
        assert_eq!(run["multiplayer"]["trace"], "b1c1a8a01d87290c");
        assert_eq!(*run, cli(&["smoke".into()]).unwrap());
    }
}
