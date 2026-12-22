// SPDX-License-Identifier: GPL-3.0-only
//! Mirrors FSelectionCaptureOptions, AddActorDataToContext, AddAssetDataToContext,
//! AddBlueprintNodesToContext and AppendSelectionMarkdown
//! (HyperAIStudioFramework.h/.cpp). IR signal connections stand in for pin links.
//! The read-only bridge never imports editor config or opens a supplied URL.
use super::*;
use foreplay_player::hyper::workbench::{self, Exhibit};
use serde::Deserialize;
use std::{fmt::Write, path::Path};

pub(super) const CONTEXT: &str = "project.context";
pub(super) const RUN: &str = "project.run_context";

pub(super) fn tools(active: bool) -> [Value; 2] {
    let mut scenes = vec!["last_beacon", "combat_arena"];
    if active {
        scenes.push("active")
    }
    [
        json!({"name":CONTEXT,"description":"Preview selected IR actors, referenced resource names and optional bounded signal links. Omitting nodes previews the first items in IR order.",
        "inputSchema":{"type":"object","additionalProperties":false,"required":["scene"],"properties":{
            "scene":{"type":"string","enum":scenes},
            "nodes":{"type":"array","items":{"type":"string","pattern":"^[0-9]{1,10}:[0-9]{1,10}$"},"uniqueItems":true,"minItems":1,"maxItems":64},
            "limit":{"type":"integer","minimum":1,"maximum":16,"default":8},
            "details":{"type":"boolean","default":false},
            "links":{"type":"boolean","default":false},
            "link_limit":{"type":"integer","minimum":1,"maximum":8,"default":4}
        }}}),
        json!({"name":RUN,"description":"Run a short isolated approach in the locally mounted project. Returns measured before and after states without saving the campaign.",
        "inputSchema":{"type":"object","additionalProperties":false,"required":["exhibit","ticks"],"properties":{
            "exhibit":{"type":"string","enum":["relay","hints","bubbles","residents"]},
            "ticks":{"type":"integer","minimum":1,"maximum":workbench::MAX_TICKS}
        }}}),
    ]
}

fn key(n: NodeId) -> String {
    format!("{}:{}", n.index, n.generation)
}
fn parse_id(s: &str) -> Option<NodeId> {
    let (i, g) = s.split_once(':')?;
    if ![i, g]
        .iter()
        .all(|v| v.len() <= 10 && v.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    NodeId::new(i.parse().ok()?, g.parse().ok()?)
}
fn label(s: &str) -> &str {
    if !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|ch| ch.is_alphanumeric() || " _-.".contains(ch))
    {
        s
    } else {
        "(omitted)"
    }
}
fn asset(path: &str) -> Option<&str> {
    let tail = path.strip_prefix("res://")?;
    if tail.contains("..") || tail.contains(['\\', '?', ':', '#']) || tail.starts_with('/') {
        return None;
    }
    let file = tail.rsplit('/').next()?;
    (label(file) == file).then_some(file)
}
fn details(n: &foreplay_ir::IrNode) -> Value {
    let mut fields = BTreeMap::new();
    for name in [
        "position",
        "move_speed",
        "interact_radius",
        "required",
        "gas_health",
        "gas_mana",
        "spell_cost",
        "spell_cooldown_ticks",
        "ore_cost",
        "reward_xp",
        "reward_gold",
    ] {
        let value = match n.properties.get(name) {
            Some(IrValue::Vec3(v)) if name == "position" && v.iter().all(|v| v.is_finite()) => {
                json!(v)
            }
            Some(IrValue::F64(v)) if v.is_finite() => json!(v),
            Some(IrValue::I64(v)) => json!(v),
            Some(IrValue::Bool(v)) => json!(v),
            _ => continue,
        };
        fields.insert(name, value);
    }
    json!(fields)
}
fn preview(scene: &IrScene, args: &Value) -> Result<Value, RpcError> {
    let fields = fields(
        args,
        &["scene", "nodes", "limit", "details", "links", "link_limit"],
    )?;
    let option = |k| {
        fields.get(k).map_or(Ok(false), |v| {
            v.as_bool()
                .ok_or_else(|| RpcError::invalid_params("Expected a boolean"))
        })
    };
    let limit = |k, default, max| {
        fields.get(k).map_or(Ok(default), |v| {
            v.as_u64()
                .filter(|x| (1..=max).contains(x))
                .map(|x| x as usize)
                .ok_or_else(|| RpcError::invalid_params("Invalid capture limit"))
        })
    };
    let count = limit("limit", 8, 16)?;
    let link_limit = limit("link_limit", 4, 8)?;
    let with_details = option("details")?;
    let with_links = option("links")?;
    if with_links && scene.connections.len() > 100_000 {
        return Err(RpcError::invalid_params(
            "Too many links for an interactive capture",
        ));
    }
    let mut selected = vec![];
    let requested = if let Some(value) = fields.get("nodes") {
        let ids = value
            .as_array()
            .filter(|v| (1..=64).contains(&v.len()))
            .ok_or_else(|| RpcError::invalid_params("Select 1–64 nodes"))?;
        let mut seen = BTreeSet::new();
        for id in ids {
            let id = id
                .as_str()
                .and_then(parse_id)
                .filter(|x| scene.nodes.contains_key(x) && seen.insert(*x))
                .ok_or_else(|| RpcError::invalid_params("Stale, invalid or repeated node"))?;
            selected.push(id);
        }
        ids.len()
    } else {
        selected.extend(scene.nodes.keys().take(count).copied());
        scene.nodes.len()
    };
    selected.truncate(count);
    let mut items = vec![];
    let mut markdown = String::from("## Scene selection\n");
    let mut truncated = requested > selected.len();
    for (i, &id) in selected.iter().enumerate() {
        let n = &scene.nodes[&id];
        let root = workbench::top_level(scene, id)
            .ok_or_else(|| RpcError::invalid_params("Broken or excessively deep parent chain"))?;
        let mut assets = BTreeSet::new();
        if let Some(name) = n.instance_scene.as_deref().and_then(asset) {
            assets.insert(name);
        }
        for k in ["model", "texture", "mesh", "material", "animation", "audio"] {
            if let Some(IrValue::ResourcePath(p) | IrValue::String(p)) = n.properties.get(k)
                && let Some(name) = asset(p)
            {
                assets.insert(name);
            }
        }
        let mut item = json!({"id":key(id),"name":label(&n.name),"class":label(&n.class_name),
            "top":key(root),"parent":n.parent.map(key),"assets":assets,
            "next":workbench::next_index(&selected,i).map(|j|key(selected[j]))});
        let _ = writeln!(
            markdown,
            "- {} · {} ({})",
            key(id),
            label(&n.name),
            label(&n.class_name)
        );
        for name in assets {
            let _ = writeln!(markdown, "  - Asset `{name}`");
        }
        if with_details {
            item["details"] = details(n);
            let _ = writeln!(markdown, "  - Values `{}`", item["details"]);
        }
        if with_links {
            let mut links = Vec::new();
            let mut more = false;
            for s in scene
                .connections
                .iter()
                .filter(|s| s.from_node == id || s.to_node == id)
            {
                if links.len() == link_limit {
                    more = true;
                    break;
                }
                if !scene.nodes.contains_key(&s.from_node) || !scene.nodes.contains_key(&s.to_node)
                {
                    return Err(RpcError::invalid_params("Dangling connection"));
                }
                let signal = label(&s.signal_name);
                let method = label(&s.method_name);
                links.push(json!({"from":key(s.from_node),"to":key(s.to_node),"signal":signal,"method":method}));
                let _ = writeln!(
                    markdown,
                    "  - `{}.{signal}` → `{}.{method}`",
                    key(s.from_node),
                    key(s.to_node)
                );
            }
            item["links"] = json!(links);
            item["links_truncated"] = json!(more);
            truncated |= more;
        }
        items.push(item);
    }
    if truncated {
        markdown.push_str("\nSelection or links limited.\n");
    }
    Ok(
        json!({"scene":args["scene"],"requested":requested,"items":items,"truncated":truncated,"markdown":markdown}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    exhibit: Exhibit,
    ticks: u16,
}
pub(super) fn call(name: &str, args: &Value, active: Option<&IrScene>) -> Result<Value, RpcError> {
    if name == RUN {
        fields(args, &["exhibit", "ticks"])?;
        let run = serde_json::from_value::<Run>(args.clone())
            .map_err(|_| RpcError::invalid_params("Expected an exhibit and tick count"))?;
        if !(1..=workbench::MAX_TICKS).contains(&run.ticks) {
            return Err(RpcError::invalid_params("Expected 1–600 ticks"));
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let run = workbench::run_context(&dir, run.exhibit, run.ticks)
            .map_err(|_| RpcError::internal("Mounted trial unavailable or inconsistent"))?;
        return Ok(json!(run));
    }
    match args["scene"].as_str() {
        Some("active") => preview(
            active.ok_or_else(|| {
                RpcError::invalid_params("Active scene requires a harness session")
            })?,
            args,
        ),
        Some(scene @ ("last_beacon" | "combat_arena")) => {
            preview(&load(scene).map_err(RpcError::internal)?.scene, args)
        }
        _ => Err(RpcError::invalid_params("Unknown scene")),
    }
}

pub(super) fn cli_preview(scene: &str, rest: &[String]) -> Result<Value, RpcError> {
    let mut args = json!({"scene":scene});
    let mut ids = vec![];
    for arg in rest {
        match arg.as_str() {
            "--links" => args["links"] = json!(true),
            "--details" => args["details"] = json!(true),
            _ if parse_id(arg).is_some() => ids.push(arg),
            _ => {
                return Err(RpcError::invalid_params(
                    "Expected node ID or --details / --links",
                ));
            }
        }
    }
    if !ids.is_empty() {
        args["nodes"] = json!(ids);
    }
    call(CONTEXT, &args, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HarnessRpcServer, HarnessSession};

    fn invoke(name: &str, args: Value, session: Option<&mut HarnessSession>) -> Value {
        let line=json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":name,"arguments":args}}).to_string();
        let raw = match session {
            Some(s) => HarnessRpcServer::handle_json(s, &line),
            None => HarnessRpcServer::handle_hyper_json(&line),
        };
        serde_json::from_str(&raw).unwrap()
    }
    #[test]
    fn read_selection() {
        let output = invoke(
            CONTEXT,
            json!({"scene":"last_beacon","nodes":["2:1","3:1"],"details":true}),
            None,
        );
        let selection = &output["result"]["structuredContent"];
        assert_eq!(
            selection["items"][0]["assets"],
            json!(["orchard-keeper.glb"])
        );
        assert_eq!(selection["items"][0]["top"], "1:1");
        assert_eq!(selection["items"][1]["next"], "2:1");
        assert_eq!(selection["items"][0]["details"]["gas_mana"], 65);
        assert!(!selection.to_string().contains("Lantern Treaty"));
        assert_eq!(
            output["result"]["content"][0]["text"],
            selection["markdown"]
        );
        assert_eq!(
            *selection,
            cli(&["context", "last_beacon", "2:1", "3:1", "--details"].map(String::from)).unwrap()
        );
        let few = call(CONTEXT, &json!({"scene":"combat_arena","limit":1}), None).unwrap();
        assert_eq!(few["truncated"], true);
        assert_eq!(few["items"].as_array().unwrap().len(), 1);
        assert!(few["items"][0].get("details").is_none());
        assert!(few["items"][0].get("links").is_none());
    }

    #[test]
    fn active_links_omit_payloads_and_bound_traversal() {
        let mut scene = load("last_beacon").unwrap().scene;
        let source = parse_id("2:1").unwrap();
        let to = parse_id("3:1").unwrap();
        scene.nodes.get_mut(&source).unwrap().properties.insert(
            "model".into(),
            IrValue::ResourcePath("res://../hidden".into()),
        );
        scene.connections = (0..2)
            .map(|i| foreplay_ir::SignalConnection {
                from_node: source,
                to_node: to,
                signal_name: format!("event_{i}"),
                method_name: "examine".into(),
            })
            .collect();
        let mut session = HarnessSession::new(scene.clone());
        let args = json!({"scene":"active","nodes":["2:1"],"links":true,"link_limit":1});
        let result = invoke(CONTEXT, args.clone(), Some(&mut session));
        let item = &result["result"]["structuredContent"]["items"][0];
        assert_eq!(item["links_truncated"], true);
        assert_eq!(item["links"][0]["signal"], "event_0");
        assert_eq!(item["links"].as_array().unwrap().len(), 1);
        assert_eq!(item["assets"], json!([]));
        assert_eq!(scene, session.tree.active_scene);
        scene.nodes.get_mut(&source).unwrap().parent = Some(source);
        assert!(call(CONTEXT, &args, Some(&scene)).is_err());
        scene.nodes.get_mut(&source).unwrap().parent = parse_id("2:9");
        assert!(call(CONTEXT, &args, Some(&scene)).is_err());
    }

    #[test]
    fn reject_unbounded_or_ambiguous_input() {
        for arg in [
            json!({"scene":"active"}),
            json!({"scene":"../test"}),
            json!({"scene":"last_beacon","nodes":["2:2"]}),
            json!({"scene":"last_beacon","nodes":["2:1","2:1"]}),
            json!({"scene":"last_beacon","nodes":[]}),
            json!({"scene":"last_beacon","limit":17}),
            json!({"scene":"last_beacon","links":1}),
            json!({"scene":"last_beacon","link_limit":9}),
            json!({"scene":"last_beacon","source":"test"}),
        ] {
            assert_eq!(invoke(CONTEXT, arg, None)["error"]["code"], -32602);
        }
        for arg in [
            json!({"exhibit":"relay","ticks":0}),
            json!({"exhibit":"relay","ticks":601}),
            json!({"exhibit":"relay","ticks":0.5}),
            json!(["relay", 3]),
            json!({"exhibit":"all","ticks":3}),
            json!({"exhibit":"relay","ticks":1,"path":"/tmp"}),
        ] {
            assert_eq!(invoke(RUN, arg, None)["error"]["code"], -32602);
        }
    }

    #[test]
    #[ignore = "requires local mounted project"]
    fn mounted_context_via_cli_and_mcp() {
        let run = cli(&["run-context", "relay", "300"].map(String::from)).unwrap();
        assert_eq!(run["after"]["tick"], 300);
        assert!(run["after"]["sun_pitch"].is_number());
        assert_eq!(
            invoke(RUN, json!({"exhibit":"relay","ticks":300}), None)["result"]["structuredContent"],
            run
        );
    }
}
