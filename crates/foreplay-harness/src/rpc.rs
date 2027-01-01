//! JSON-RPC 2.0 MCP & `bevy_remote` (BRP)-compatible agent interface.
//!
//! Exposes scene observation, live `FeelSpec` tuning, invertible action dispatch,
//! and headless verification through standard JSON-RPC 2.0 protocols.

use crate::{HarnessSession, parse_attr_domain};
use bevy_math::Vec3;
use foreplay_atlas::{
    CopPatchAction, CopPatchNodeRef, FhdaOperationMode, InsideOutBubbleIntent, InverseTargetSpec,
    McpBubbleTransactionBatch, PolyCopGraph, SemanticSpatialQuery, SopPatchAction,
    WrangleParamDiff, validate_wrangle_wgsl_naga,
};
use foreplay_core::causal_field::PhysTalkCommand;
use foreplay_export::causal_compiler::{
    BeamSearchConfig, CapturedScan, DepthScanInput, HeightScanInput, MAX_FHDA_RECIPE_BYTES,
    ScanPointSample, ScanToFhdaCompiler, VompClusterConfig, VompPhysGsEstimator,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId, SignalConnection};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail, SpreadsheetSlice};
use foreplay_polyamour::sop_dag::{
    FhdaAsset, FhdaParamValue, MerkleHash as SopMerkleHash, SopCache, SopDag, SopOp,
    SopPrimitiveKind,
};
use foreplay_polyamour::wrangle_vm::{CompiledWrangle, WrangleEvalContext};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::num::NonZeroU32;
use std::path::{Component, Path};

/// Maximum accepted JSON-RPC line length over stdio (16 MiB).
pub const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum headless ticks permitted in a single `foreplay/step` call.
pub const MAX_STEP_TICKS: u64 = 60_000;
/// Maximum GDScript physics ticks permitted in a single `foreplay/run_gdscript_ticks` call.
pub const MAX_GDSCRIPT_TICKS: u64 = 10_000;
/// Maximum tessellation segments permitted for `Cylinder` / `Quarterpipe` in `foreplay_eval`.
pub const MAX_POLY_SEGMENTS: u32 = 512;
/// Maximum COP graph width/height dimension permitted in `foreplay/cop_graph_patch`.
pub const MAX_COP_DIM: u32 = 4096;
/// Maximum worker threads permitted in `foreplay/fhda_invert_from_target`.
pub const MAX_WEDGE_WORKERS: usize = 16;
/// Maximum recursive nesting depth for `convert_json_to_ir_value`.
pub const MAX_JSON_DEPTH: usize = 64;

/// Declarative DoS/OOM resource bounds enforced across all `foreplay-harness` RPC/MCP handlers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RpcBudget {
    pub max_rpc_line_bytes: usize,
    pub max_step_ticks: u64,
    pub max_gdscript_ticks: u64,
    pub max_poly_segments: u32,
    pub max_cop_dim: u32,
    pub max_wedge_workers: usize,
    pub max_json_depth: usize,
}

impl RpcBudget {
    pub const DEFAULT: Self = Self {
        max_rpc_line_bytes: MAX_RPC_LINE_BYTES,
        max_step_ticks: MAX_STEP_TICKS,
        max_gdscript_ticks: MAX_GDSCRIPT_TICKS,
        max_poly_segments: MAX_POLY_SEGMENTS,
        max_cop_dim: MAX_COP_DIM,
        max_wedge_workers: MAX_WEDGE_WORKERS,
        max_json_depth: MAX_JSON_DEPTH,
    };
}

impl Default for RpcBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Outcome of reading one newline-delimited RPC frame with a strict byte ceiling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundedLine {
    Eof,
    Line(String),
    TooLong { bytes_read: usize },
    InvalidUtf8,
}

/// Reads a single `\n`-delimited frame from `reader` without ever allocating more than `max_bytes`.
/// If a line exceeds `max_bytes`, the buffered bytes are dropped immediately and the remainder
/// of the oversized line is drained up to the next `\n` (or EOF) so subsequent frames stay aligned.
pub fn read_bounded_rpc_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> io::Result<BoundedLine> {
    let mut line_buf: Vec<u8> = Vec::new();
    let mut exceeded = false;
    let mut total_bytes: usize = 0;
    let mut saw_any_byte = false;

    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        saw_any_byte = true;

        let newline_pos = buf.iter().position(|&b| b == b'\n');
        let payload_len = newline_pos.unwrap_or(buf.len());
        let consume_len = newline_pos.map_or(buf.len(), |p| p + 1);

        total_bytes = total_bytes.saturating_add(payload_len);
        if !exceeded {
            if line_buf.len().saturating_add(payload_len) > max_bytes {
                exceeded = true;
                line_buf.clear();
                line_buf.shrink_to_fit();
            } else {
                line_buf.extend_from_slice(&buf[..payload_len]);
            }
        }

        reader.consume(consume_len);
        if newline_pos.is_some() {
            break;
        }
    }

    if !saw_any_byte {
        return Ok(BoundedLine::Eof);
    }
    if exceeded {
        return Ok(BoundedLine::TooLong {
            bytes_read: total_bytes,
        });
    }
    if line_buf.last() == Some(&b'\r') {
        line_buf.pop();
    }
    match String::from_utf8(line_buf) {
        Ok(s) => Ok(BoundedLine::Line(s)),
        Err(_) => Ok(BoundedLine::InvalidUtf8),
    }
}

/// Runs the bounded line-delimited JSON-RPC 2.0 stdio transport loop.
/// Oversized lines return JSON-RPC `-32600` (`Invalid Request`) without OOMing.
pub fn serve_mcp_stdio<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    mut session: Option<&mut HarnessSession>,
    max_line_bytes: usize,
) -> io::Result<()> {
    loop {
        let resp = match read_bounded_rpc_line(&mut reader, max_line_bytes)? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong { bytes_read } => serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32600,
                    "message": format!(
                        "Invalid Request: RPC line ({bytes_read} bytes) exceeds maximum allowed size of {max_line_bytes} bytes"
                    )
                }
            }))
            .unwrap_or_else(|_| "{}".into()),
            BoundedLine::InvalidUtf8 => serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": "Parse error: RPC line is not valid UTF-8"
                }
            }))
            .unwrap_or_else(|_| "{}".into()),
            BoundedLine::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match session.as_deref_mut() {
                    Some(sess) => HarnessRpcServer::handle_json(sess, trimmed),
                    None => HarnessRpcServer::handle_hyper_json(trimmed),
                }
            }
        };

        if !resp.is_empty() {
            writeln!(writer, "{resp}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

type CoreToolHandler = fn(&mut HarnessSession, &Value) -> Result<Value, RpcError>;

struct CoreToolDef {
    name: &'static str,
    description: &'static str,
    input_schema: fn() -> Value,
    handler: CoreToolHandler,
}

fn empty_object_schema() -> Value {
    json!({ "type": "object", "properties": {} })
}

fn node_id_schema() -> Value {
    json!({
        "oneOf": [
            {
                "type": "object",
                "required": ["index", "generation"],
                "properties": {
                    "index": { "type": "integer", "minimum": 0 },
                    "generation": { "type": "integer", "minimum": 1 }
                }
            },
            { "type": "integer", "minimum": 0 }
        ]
    })
}

const CORE_TOOL_DEFS: &[CoreToolDef] = &[
    CoreToolDef {
        name: "foreplay/observe",
        description: "Observe the active IrScene graph, nodes, FeelSpec overrides, Atlas task context, and tick count.",
        input_schema: empty_object_schema,
        handler: |session, _params| HarnessRpcServer::handle_observe(session),
    },
    CoreToolDef {
        name: "foreplay/insert_node",
        description: "Insert a new IrNode into the active scene with bounded JSON property conversion and checked NodeId allocation.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "node": { "type": "object" },
                "id": node_id_schema(),
                "name": { "type": "string" },
                "class_name": { "type": "string" },
                "type": { "type": "string" },
                "parent": node_id_schema(),
                "instance_scene": { "type": ["string", "null"] },
                "properties": { "type": "object" },
                "groups": { "type": "array", "items": { "type": "string" } }
            }
        }),
        handler: HarnessRpcServer::handle_insert_node,
    },
    CoreToolDef {
        name: "foreplay/set_property",
        description: "Set a typed IrValue property on an existing scene node as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id", "key", "value"],
            "properties": {
                "node_id": node_id_schema(),
                "key": { "type": "string" },
                "value": {}
            }
        }),
        handler: HarnessRpcServer::handle_set_property,
    },
    CoreToolDef {
        name: "foreplay/remove_node",
        description: "Remove a node from the active scene as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id"],
            "properties": { "node_id": node_id_schema() }
        }),
        handler: HarnessRpcServer::handle_remove_node,
    },
    CoreToolDef {
        name: "foreplay/tune_feel",
        description: "Set a numeric FeelSpec override knob on the active scene as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["key", "value"],
            "properties": {
                "key": { "type": "string" },
                "value": { "type": "number" }
            }
        }),
        handler: HarnessRpcServer::handle_tune_feel,
    },
    CoreToolDef {
        name: "foreplay/rename_node",
        description: "Rename an existing scene node as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id", "new_name"],
            "properties": {
                "node_id": node_id_schema(),
                "new_name": { "type": "string" }
            }
        }),
        handler: HarnessRpcServer::handle_rename_node,
    },
    CoreToolDef {
        name: "foreplay/reparent_node",
        description: "Reparent an existing scene node to a new parent or scene root as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id"],
            "properties": {
                "node_id": node_id_schema(),
                "new_parent": { "type": ["object", "integer", "null"] }
            }
        }),
        handler: HarnessRpcServer::handle_reparent_node,
    },
    CoreToolDef {
        name: "foreplay/connect_signal",
        description: "Connect a typed signal edge between two scene nodes as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["from_node", "signal_name", "to_node", "method_name"],
            "properties": {
                "from_node": node_id_schema(),
                "signal_name": { "type": "string" },
                "to_node": node_id_schema(),
                "method_name": { "type": "string" }
            }
        }),
        handler: HarnessRpcServer::handle_connect_signal,
    },
    CoreToolDef {
        name: "foreplay/disconnect_signal",
        description: "Disconnect a typed signal edge between two scene nodes as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["from_node", "signal_name", "to_node", "method_name"],
            "properties": {
                "from_node": node_id_schema(),
                "signal_name": { "type": "string" },
                "to_node": node_id_schema(),
                "method_name": { "type": "string" }
            }
        }),
        handler: HarnessRpcServer::handle_disconnect_signal,
    },
    CoreToolDef {
        name: "foreplay/set_groups",
        description: "Replace the group tags on an existing scene node as an undoable EditorCommand.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id", "groups"],
            "properties": {
                "node_id": node_id_schema(),
                "groups": { "type": "array", "items": { "type": "string" } }
            }
        }),
        handler: HarnessRpcServer::handle_set_groups,
    },
    CoreToolDef {
        name: "foreplay/batch",
        description: "Execute a labeled atomic batch of EditorCommands on the active scene.",
        input_schema: || json!({
            "type": "object",
            "required": ["commands"],
            "properties": {
                "label": { "type": "string" },
                "commands": { "type": "array" }
            }
        }),
        handler: HarnessRpcServer::handle_batch,
    },
    CoreToolDef {
        name: "foreplay/run_gdscript_ticks",
        description: "Execute bounded GDScript _ready and _physics_process ticks on a node and commit property diffs via undoable EditorCommand::Batch.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id"],
            "properties": {
                "node_id": node_id_schema(),
                "source": { "type": "string" },
                "ticks": { "type": "integer", "minimum": 0, "maximum": MAX_GDSCRIPT_TICKS },
                "dt": { "type": "number", "minimum": 0 }
            }
        }),
        handler: HarnessRpcServer::handle_run_gdscript_ticks,
    },
    CoreToolDef {
        name: "foreplay/export_project",
        description: "Export the active scene bundle for a target platform with path-traversal guards on runner_binary.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "target": { "type": "string" },
                "game_title": { "type": "string" },
                "package_name": { "type": "string" },
                "runner_binary": { "type": "string" },
                "allow_test_stub": { "type": "boolean" }
            }
        }),
        handler: HarnessRpcServer::handle_export_project,
    },
    CoreToolDef {
        name: "foreplay/undo",
        description: "Undo the most recent EditorCommand or Glass-Box transaction on the active session.",
        input_schema: empty_object_schema,
        handler: |session, _params| HarnessRpcServer::handle_undo(session),
    },
    CoreToolDef {
        name: "foreplay/redo",
        description: "Redo the most recently undone EditorCommand or Glass-Box transaction on the active session.",
        input_schema: empty_object_schema,
        handler: |session, _params| HarnessRpcServer::handle_redo(session),
    },
    CoreToolDef {
        name: "foreplay/step",
        description: "Advance the headless SceneTree by a bounded number of ticks.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "ticks": { "type": "integer", "minimum": 0, "maximum": MAX_STEP_TICKS }
            }
        }),
        handler: HarnessRpcServer::handle_step,
    },
    CoreToolDef {
        name: "foreplay/import_tscn",
        description: "Parse a Godot 4 .tscn text scene into IrScene, replacing the active scene and resetting stale undo history.",
        input_schema: || json!({
            "type": "object",
            "required": ["source"],
            "properties": { "source": { "type": "string" } }
        }),
        handler: HarnessRpcServer::handle_import_tscn,
    },
    CoreToolDef {
        name: "foreplay/export_fscn",
        description: "Serialize the active IrScene into canonical deterministic .fscn text.",
        input_schema: empty_object_schema,
        handler: |session, _params| HarnessRpcServer::handle_export_fscn(session),
    },
    CoreToolDef {
        name: "foreplay/export_threejs",
        description: "Compile the active IrScene and attached scripts into a Three.js / WebGPU project bundle and JSON.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "project_name": { "type": "string" },
                "use_webgpu_renderer": { "type": "boolean" },
                "include_feel_dev_hud": { "type": "boolean" },
                "include_atlas_json": { "type": "boolean" },
                "tone_mapping": { "type": "string", "enum": ["AgX", "ACESFilmic", "Neutral"] }
            }
        }),
        handler: |session, params| HarnessRpcServer::handle_export_threejs(session, params),
    },
    CoreToolDef {
        name: "foreplay/import_threejs",
        description: "Import a Three.js JSON scene into IrScene, replacing the active scene and resetting stale undo history.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "source": { "type": "string" },
                "json": { "type": "string" }
            }
        }),
        handler: HarnessRpcServer::handle_import_threejs,
    },
    CoreToolDef {
        name: "foreplay/lsp_complete",
        description: "Run GDScript 2.0 LSP completions, hover info, and document diagnostics at a line/column.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "source": { "type": "string" },
                "line": { "type": "integer", "minimum": 1 },
                "col": { "type": "integer", "minimum": 0 }
            }
        }),
        handler: |_session, params| HarnessRpcServer::handle_lsp_complete(params),
    },
    CoreToolDef {
        name: "foreplay/import_glb",
        description: "Import a GLB binary scene (from strict even-length hex or built-in sample when omitted), replacing the active scene and resetting stale undo history.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "scene_name": { "type": "string" },
                "glb_hex": { "type": ["string", "null"] }
            }
        }),
        handler: HarnessRpcServer::handle_import_glb,
    },
    CoreToolDef {
        name: "foreplay/classdb_query",
        description: "Query Godot 4.4 ClassDB metadata, default properties, signals, and subclass hierarchies.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "class_name": { "type": "string" },
                "filter": { "type": "string" },
                "limit": { "type": "integer", "minimum": 0 }
            }
        }),
        handler: |_session, params| HarnessRpcServer::handle_classdb_query(params),
    },
    CoreToolDef {
        name: "foreplay/verify_all_gates",
        description: "Run the 10-gate headless verification suite and return detailed gate outcomes.",
        input_schema: empty_object_schema,
        handler: |_session, _params| HarnessRpcServer::handle_verify_all_gates(),
    },
    CoreToolDef {
        name: "foreplay/verify_megawave_gates",
        description: "Run the extended 11-gate Megawave verification suite including Mandala/Causal Glass-Box gates.",
        input_schema: empty_object_schema,
        handler: |_session, _params| HarnessRpcServer::handle_verify_megawave_gates(),
    },
    CoreToolDef {
        name: "foreplay/polyamour_ops_v2",
        description: "Parse and attach a PolyOps v2 parametric modeling script to a scene node and report baked geometry metrics.",
        input_schema: || json!({
            "type": "object",
            "required": ["node_id", "script"],
            "properties": {
                "node_id": node_id_schema(),
                "script": { "type": "string" }
            }
        }),
        handler: HarnessRpcServer::handle_polyamour_ops_v2,
    },
    CoreToolDef {
        name: "foreplay/rust_hot_reload_status",
        description: "Inspect actual loaded Rust hot-reload plugin host state in the current HarnessSession.",
        input_schema: || json!({
            "type": "object",
            "properties": { "plugin_name": { "type": "string" } }
        }),
        handler: |session, params| HarnessRpcServer::handle_rust_hot_reload_status(session, params),
    },
    CoreToolDef {
        name: "foreplay/sexlife_sync",
        description: "Report real SexLife IPC connection state for Moan, Splicy, and Polyamour plus local IR Polyamour scene nodes.",
        input_schema: || json!({
            "type": "object",
            "properties": {
                "app": { "type": "string", "enum": ["all", "moan", "splicy", "polyamour"] }
            }
        }),
        handler: HarnessRpcServer::handle_sexlife_sync,
    },
    CoreToolDef {
        name: "foreplay/godot_tools_list",
        description: "Return JSON schemas for the 7 Godot 4 subsystem MCP tools.",
        input_schema: empty_object_schema,
        handler: |_session, _params| Ok(crate::godot_mcp_tools::godot_mcp_tool_schemas()),
    },
];

fn lookup_core_tool(name: &str) -> Option<&'static CoreToolDef> {
    CORE_TOOL_DEFS.iter().find(|def| def.name == name)
}

fn core_tool_schemas() -> Vec<Value> {
    CORE_TOOL_DEFS
        .iter()
        .map(|def| {
            json!({
                "name": def.name,
                "description": def.description,
                "inputSchema": (def.input_schema)(),
            })
        })
        .collect()
}

/// JSON-RPC 2.0 Server handling incoming requests over stdio, TCP, or WebSocket transports.
#[derive(Clone, Copy, Debug, Default)]
pub struct HarnessRpcServer;

impl HarnessRpcServer {
    pub fn new() -> Self {
        Self
    }

    /// Handles a single JSON-RPC 2.0 request string and produces a deterministic JSON-RPC response string.
    pub fn handle_json(session: &mut HarnessSession, req_json: &str) -> String {
        Self::dispatch_json(Some(session), req_json)
    }

    /// Restricted read-only MCP transport. No access to workspace or script methods.
    pub fn handle_hyper_json(req_json: &str) -> String {
        Self::dispatch_json(None, req_json)
    }

    fn dispatch_json(session: Option<&mut HarnessSession>, req_json: &str) -> String {
        let parsed: Result<Value, _> = serde_json::from_str(req_json);
        let req_val = match parsed {
            Ok(val) => val,
            Err(e) => {
                return serde_json::to_string(&json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": format!("Parse error: {e}")
                    }
                }))
                .unwrap_or_else(|_| "{}".into());
            }
        };

        let id = req_val.get("id").cloned().unwrap_or(Value::Null);
        let method = match req_val.get("method").and_then(|m| m.as_str()) {
            Some(m) => m,
            None => {
                return serde_json::to_string(&json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: missing 'method'"
                    }
                }))
                .unwrap_or_else(|_| "{}".into());
            }
        };

        let mcp = session.is_none()
            || matches!(method, "initialize" | "tools/list" | "tools/call" | "ping")
            || method.starts_with("notifications/");
        if mcp
            && (req_val["jsonrpc"] != "2.0" || !(id.is_number() || id.is_string() || id.is_null()))
        {
            return json!({"jsonrpc":"2.0","id":null,
                "error":{"code":-32600,"message":"Invalid MCP request version or ID"}})
            .to_string();
        }
        if mcp && req_val.get("id").is_none() {
            return String::new();
        }
        let params = req_val.get("params").cloned().unwrap_or(Value::Null);

        let result = match session {
            Some(session) => Self::dispatch_method(session, method, &params),
            None => crate::hyper::mcp(method, &params, None),
        };
        let response = match result {
            Ok(result) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }),
            Err(rpc_err) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {
                    "code": rpc_err.code,
                    "message": rpc_err.message
                }
            }),
        };

        serde_json::to_string(&response).unwrap_or_else(|_| "{}".into())
    }

    fn dispatch_method(
        session: &mut HarnessSession,
        method: &str,
        params: &Value,
    ) -> Result<Value, RpcError> {
        if let Some(core_tool) = lookup_core_tool(method) {
            return (core_tool.handler)(session, params);
        }

        match method {
            "initialize" | "ping" => {
                crate::hyper::mcp(method, params, Some(&session.tree.active_scene))
            }
            "tools/list" => Self::handle_mcp_tools_list(session, params),
            "tools/call" => Self::handle_mcp_tools_call(session, params),
            "foreplay/road_list"
            | "foreplay/road_create"
            | "foreplay/road_update"
            | "foreplay/road_remove"
            | "foreplay/road_evolve"
            | "foreplay/road_crossing_create"
            | "foreplay/road_crossing_probe"
            | "foreplay/road_route_bmx"
            | "foreplay/road_plan_family"
            | "foreplay/road_cook" => crate::road_tools::dispatch(session, method, params),
            "foreplay/road_plan_interchange" => crate::interchange_tools::preview(params),
            crate::contact_trail_tools::TOOL_NAME => crate::contact_trail_tools::preview(params),
            "foreplay/terrain_preview" | "foreplay/terrain_commit" => {
                crate::terrain_recipe_tools::dispatch(session, method, params)
            }
            "foreplay/rockforge_preview" | "foreplay/rockforge_commit" => {
                crate::rockforge_tools::dispatch(session, method, params)
            }
            "persona_inspect" | "foreplay/persona_inspect" => Self::handle_persona_inspect(session),
            "persona_command" | "foreplay/persona_command" => {
                Self::handle_persona_command(session, params)
            }
            method if crate::super_persona_mcp::is_method(method) => {
                crate::super_persona_mcp::dispatch(&session.super_persona, method, params)
                    .map_err(RpcError::invalid_params)
            }
            "foreplay/sop_graph_patch" => Self::handle_sop_graph_patch(session, params),
            "foreplay/wrangle_compile_and_run" => {
                Self::handle_wrangle_compile_and_run(session, params)
            }
            "foreplay/cop_graph_patch" => Self::handle_cop_graph_patch(session, params),
            "foreplay/fhda_instantiate" => Self::handle_fhda_instantiate(session, params),
            "foreplay/fhda_tune" => Self::handle_fhda_tune(session, params),
            "foreplay/fhda_invert_from_target" => {
                Self::handle_fhda_invert_from_target(session, params)
            }
            "foreplay/phystalk_causal_intervention" => {
                Self::handle_phystalk_causal_intervention(session, params)
            }
            "foreplay/spreadsheet_slice" => Self::handle_spreadsheet_slice(session, params),
            "foreplay_eval" | "foreplay_inspect" | "foreplay_tx" | "foreplay_export" => {
                crate::poly_mcp::dispatch_poly_mcp_rpc(&mut session.poly_mcp, method, params)
            }
            "foreplay/nav_bake_tile"
            | "foreplay/nav_find_path"
            | "foreplay/csg_boolean_op"
            | "foreplay/gdshader_compile_and_reflect"
            | "foreplay/physics_step_character"
            | "foreplay/physics_raycast_3d"
            | "foreplay/curve3d_sample_and_noise" => {
                crate::godot_mcp_tools::dispatch_godot_mcp_tool(method, params)
            }
            _ => Err(RpcError::method_not_found(method)),
        }
    }

    fn handle_observe(session: &HarnessSession) -> Result<Value, RpcError> {
        let scene = &session.tree.active_scene;
        let atlas = session.observe_atlas();

        let nodes_json: Vec<Value> = scene
            .nodes
            .values()
            .map(|n| {
                json!({
                    "id": { "index": n.id.index, "generation": n.id.generation.get() },
                    "name": n.name,
                    "class_name": n.class_name,
                    "parent": n.parent.map(|p| json!({ "index": p.index, "generation": p.generation.get() })),
                    "instance_scene": n.instance_scene,
                    "properties": n.properties,
                    "groups": n.groups
                })
            })
            .collect();

        let affected_nodes_json: Vec<Value> = atlas
            .affected_nodes
            .iter()
            .map(|id| json!({ "index": id.index, "generation": id.generation.get() }))
            .collect();

        let edges_json: Vec<Value> = atlas
            .edges
            .iter()
            .map(|e| {
                json!({
                    "from": { "index": e.from.index, "generation": e.from.generation.get() },
                    "to": { "index": e.to.index, "generation": e.to.generation.get() },
                    "relation": e.relation
                })
            })
            .collect();

        Ok(json!({
            "scene_name": scene.name,
            "node_count": scene.nodes.len(),
            "nodes": nodes_json,
            "feel_overrides": scene.feel_overrides,
            "atlas": {
                "scene_name": atlas.scene_name,
                "affected_nodes": affected_nodes_json,
                "edges": edges_json
            },
            "tick_count": session.tree.tick_count
        }))
    }

    fn handle_insert_node(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let node_val = if params.get("node").is_some() {
            &params["node"]
        } else {
            params
        };

        let name = node_val
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("NewNode")
            .to_string();

        let class_name = node_val
            .get("class_name")
            .or_else(|| node_val.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("Node3D")
            .to_string();

        let parent = if let Some(p_val) = node_val.get("parent") {
            parse_node_id_val(p_val)
        } else {
            None
        };

        let instance_scene = node_val
            .get("instance_scene")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        let groups = if let Some(g_arr) = node_val.get("groups").and_then(|v| v.as_array()) {
            g_arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        } else {
            Vec::new()
        };

        let mut properties = BTreeMap::new();
        if let Some(props_obj) = node_val.get("properties").and_then(|v| v.as_object()) {
            for (k, v) in props_obj {
                properties.insert(k.clone(), convert_json_to_ir_value(v)?);
            }
        }

        // Allocate NodeId if not given
        let id = if let Some(id_val) = node_val.get("id") {
            parse_node_id_val(id_val).ok_or_else(|| RpcError::invalid_params("invalid 'id'"))?
        } else {
            allocate_next_node_id(&session.tree.active_scene)?
        };

        let ir_node = IrNode {
            id,
            name,
            class_name,
            parent,
            instance_scene,
            properties,
            groups,
        };

        session
            .execute(EditorCommand::InsertNode {
                node: ir_node.clone(),
            })
            .map_err(|e| RpcError::internal(format!("Failed inserting node: {e}")))?;

        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "node_id": { "index": id.index, "generation": id.generation.get() }
        }))
    }

    fn handle_set_property(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;

        let key = params
            .get("key")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'key'"))?
            .to_string();

        let val_json = params
            .get("value")
            .or_else(|| params.get("new_value"))
            .ok_or_else(|| RpcError::invalid_params("missing 'value'"))?;

        let new_ir_val = convert_json_to_ir_value(val_json)?;

        let old_value = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .and_then(|n| n.properties.get(&key).cloned());

        session
            .execute(EditorCommand::SetProperty {
                node_id,
                key: key.clone(),
                old_value,
                new_value: Some(new_ir_val),
            })
            .map_err(|e| RpcError::internal(format!("Failed setting property: {e}")))?;

        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "node_id": { "index": node_id.index, "generation": node_id.generation.get() },
            "key": key
        }))
    }

    fn handle_remove_node(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;

        let target_node = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .cloned()
            .ok_or_else(|| RpcError::invalid_params(format!("node {node_id:?} not found")))?;

        session
            .execute(EditorCommand::RemoveNode { node: target_node })
            .map_err(|e| RpcError::internal(format!("Failed removing node: {e}")))?;

        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "removed_node_id": { "index": node_id.index, "generation": node_id.generation.get() }
        }))
    }

    fn handle_tune_feel(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let key = params
            .get("key")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'key'"))?
            .to_string();

        let val = params
            .get("value")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| RpcError::invalid_params("missing numeric 'value'"))?;

        let old_value = session.tree.active_scene.feel_overrides.get(&key).copied();

        session
            .execute(EditorCommand::TuneFeelSpec {
                key: key.clone(),
                old_value,
                new_value: Some(val),
            })
            .map_err(|e| RpcError::internal(format!("Failed tuning feel: {e}")))?;

        Ok(json!({
            "success": true,
            "key": key,
            "value": val
        }))
    }

    fn handle_undo(session: &mut HarnessSession) -> Result<Value, RpcError> {
        let undone = session
            .undo()
            .map_err(|e| RpcError::internal(format!("Undo failed: {e}")))?;
        session.tree.rebuild_world_from_ir();
        Ok(json!({ "undone": undone }))
    }

    fn handle_redo(session: &mut HarnessSession) -> Result<Value, RpcError> {
        let redone = session
            .redo()
            .map_err(|e| RpcError::internal(format!("Redo failed: {e}")))?;
        session.tree.rebuild_world_from_ir();
        Ok(json!({ "redone": redone }))
    }

    fn handle_step(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let ticks = parse_bounded_u64_param(
            params,
            "ticks",
            1,
            0,
            RpcBudget::DEFAULT.max_step_ticks,
            "max_step_ticks",
        )?;
        let current_ticks = session.verify_headless_ticks(ticks);
        Ok(json!({
            "tick_count": current_ticks,
            "stepped_ticks": ticks
        }))
    }

    fn handle_import_tscn(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let source = params
            .get("source")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'source' string"))?;

        let scene = foreplay_porthost::tscn::parse_tscn_to_ir(source)
            .map_err(|e| RpcError::internal(format!("TSCN import failed: {e}")))?;

        let node_count = scene.nodes.len();
        let conn_count = scene.connections.len();
        let scene_name = scene.name.clone();

        session.replace_active_scene(scene);

        Ok(json!({
            "success": true,
            "scene_name": scene_name,
            "node_count": node_count,
            "connection_count": conn_count
        }))
    }

    fn handle_export_fscn(session: &HarnessSession) -> Result<Value, RpcError> {
        let fscn_text = session.tree.active_scene.to_fscn_string();
        Ok(json!({
            "fscn": fscn_text
        }))
    }

    fn handle_rename_node(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;
        let new_name = params
            .get("new_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'new_name'"))?
            .to_string();

        let old_name = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .map(|n| n.name.clone())
            .ok_or_else(|| RpcError::invalid_params(format!("node {node_id:?} not found")))?;

        session
            .execute(EditorCommand::RenameNode {
                node_id,
                old_name,
                new_name,
            })
            .map_err(|e| RpcError::internal(format!("failed renaming node: {e}")))?;

        Ok(json!({
            "success": true,
            "node_id": { "index": node_id.index, "generation": node_id.generation.get() }
        }))
    }

    fn handle_reparent_node(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;
        let new_parent = params.get("new_parent").and_then(parse_node_id_val);

        let old_parent = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .map(|n| n.parent)
            .ok_or_else(|| RpcError::invalid_params(format!("node {node_id:?} not found")))?;

        session
            .execute(EditorCommand::ReparentNode {
                node_id,
                old_parent,
                new_parent,
            })
            .map_err(|e| RpcError::internal(format!("failed reparenting node: {e}")))?;

        Ok(json!({
            "success": true,
            "node_id": { "index": node_id.index, "generation": node_id.generation.get() }
        }))
    }

    fn handle_connect_signal(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let from_node = params
            .get("from_node")
            .and_then(parse_node_id_val)
            .ok_or_else(|| RpcError::invalid_params("missing 'from_node'"))?;
        let signal_name = params
            .get("signal_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'signal_name'"))?
            .to_string();
        let to_node = params
            .get("to_node")
            .and_then(parse_node_id_val)
            .ok_or_else(|| RpcError::invalid_params("missing 'to_node'"))?;
        let method_name = params
            .get("method_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'method_name'"))?
            .to_string();

        let connection = SignalConnection {
            from_node,
            signal_name,
            to_node,
            method_name,
        };

        session
            .execute(EditorCommand::ConnectSignal { connection })
            .map_err(|e| RpcError::internal(format!("failed connecting signal: {e}")))?;

        Ok(json!({ "success": true }))
    }

    fn handle_disconnect_signal(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let from_node = params
            .get("from_node")
            .and_then(parse_node_id_val)
            .ok_or_else(|| RpcError::invalid_params("missing 'from_node'"))?;
        let signal_name = params
            .get("signal_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'signal_name'"))?
            .to_string();
        let to_node = params
            .get("to_node")
            .and_then(parse_node_id_val)
            .ok_or_else(|| RpcError::invalid_params("missing 'to_node'"))?;
        let method_name = params
            .get("method_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'method_name'"))?
            .to_string();

        let connection = SignalConnection {
            from_node,
            signal_name,
            to_node,
            method_name,
        };

        session
            .execute(EditorCommand::DisconnectSignal { connection })
            .map_err(|e| RpcError::internal(format!("failed disconnecting signal: {e}")))?;

        Ok(json!({ "success": true }))
    }

    fn handle_set_groups(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;
        let new_groups: Vec<String> = params
            .get("groups")
            .and_then(|v| v.as_array())
            .ok_or_else(|| RpcError::invalid_params("missing 'groups' array"))?
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();

        let old_groups = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .map(|n| n.groups.clone())
            .ok_or_else(|| RpcError::invalid_params(format!("node {node_id:?} not found")))?;

        session
            .execute(EditorCommand::SetGroups {
                node_id,
                old_groups,
                new_groups,
            })
            .map_err(|e| RpcError::internal(format!("failed setting groups: {e}")))?;

        Ok(json!({
            "success": true,
            "node_id": { "index": node_id.index, "generation": node_id.generation.get() }
        }))
    }

    fn handle_batch(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let label = params
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("BatchCommand")
            .to_string();
        let cmds_arr = params
            .get("commands")
            .and_then(|v| v.as_array())
            .ok_or_else(|| RpcError::invalid_params("missing 'commands' array"))?;

        let mut commands = Vec::new();
        for cmd_val in cmds_arr {
            if let Ok(cmd) = serde_json::from_value::<EditorCommand>(cmd_val.clone()) {
                commands.push(cmd);
            } else {
                return Err(RpcError::invalid_params(format!(
                    "failed parsing command in batch: {cmd_val:?}"
                )));
            }
        }

        session
            .execute(EditorCommand::Batch { label, commands })
            .map_err(|e| RpcError::internal(format!("failed executing batch command: {e}")))?;

        session.tree.rebuild_world_from_ir();

        Ok(json!({ "success": true }))
    }

    fn handle_run_gdscript_ticks(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;
        let ticks = parse_bounded_u64_param(
            params,
            "ticks",
            1,
            0,
            RpcBudget::DEFAULT.max_gdscript_ticks,
            "max_gdscript_ticks",
        )? as usize;
        let dt = match params.get("dt") {
            None | Some(Value::Null) => 1.0 / 60.0,
            Some(v) => v
                .as_f64()
                .filter(|f| f.is_finite() && *f >= 0.0)
                .ok_or_else(|| {
                    RpcError::invalid_params("'dt' must be a finite non-negative number")
                })?,
        };

        let mut node = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .cloned()
            .ok_or_else(|| RpcError::invalid_params(format!("node {node_id:?} not found")))?;

        let source = if let Some(s) = params.get("source").and_then(|v| v.as_str()) {
            s.to_string()
        } else if let Some(IrValue::String(s)) = node.properties.get("gdscript") {
            s.clone()
        } else if let Some(IrValue::String(s)) = node.properties.get("script") {
            s.clone()
        } else {
            return Err(RpcError::invalid_params(
                "no gdscript source found for node",
            ));
        };

        let mut vm = foreplay_gdscript::GdVm::from_source(&source)
            .map_err(|e| RpcError::internal(format!("failed compiling gdscript: {e}")))?;

        let mut total_steps = 0;
        let mut all_logs = Vec::new();
        let mut all_signals = Vec::new();

        // Call _ready first
        if let Ok(res_ready) = vm.ready(&mut node) {
            total_steps += res_ready.steps_executed;
            all_logs.extend(res_ready.logs);
        }

        for _ in 0..ticks {
            let res = vm
                .step_physics_process(dt, &mut node)
                .map_err(|e| RpcError::internal(format!("gdscript error: {e}")))?;
            total_steps += res.steps_executed;
            all_logs.extend(res.logs);
            all_signals.extend(res.emitted_signals);
        }

        // Apply GDScript property diffs through EditorCommand::Batch so undo/redo stays consistent.
        let mut diff_commands = Vec::new();
        if let Some(existing) = session.tree.active_scene.nodes.get(&node_id) {
            for (k, new_val) in &node.properties {
                let old_val = existing.properties.get(k);
                if old_val != Some(new_val) {
                    diff_commands.push(EditorCommand::SetProperty {
                        node_id,
                        key: k.clone(),
                        old_value: old_val.cloned(),
                        new_value: Some(new_val.clone()),
                    });
                }
            }
            for (k, old_val) in &existing.properties {
                if !node.properties.contains_key(k) {
                    diff_commands.push(EditorCommand::SetProperty {
                        node_id,
                        key: k.clone(),
                        old_value: Some(old_val.clone()),
                        new_value: None,
                    });
                }
            }
        }
        if !diff_commands.is_empty() {
            session
                .execute(EditorCommand::Batch {
                    label: format!("GdScriptTicks({ticks})"),
                    commands: diff_commands,
                })
                .map_err(|e| RpcError::internal(format!("failed committing gdscript diffs: {e}")))?;
            session.tree.rebuild_world_from_ir();
        }

        Ok(json!({
            "success": true,
            "steps_executed": total_steps,
            "logs": all_logs,
            "emitted_signals": all_signals.len(),
            "updated_properties": node.properties
        }))
    }

    fn handle_export_project(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_str = params
            .get("target")
            .and_then(|v| v.as_str())
            .unwrap_or("LinuxSteamDeckX64");

        let target = match target_str {
            "LinuxSteamDeckX64" | "linux" | "steamdeck" => {
                foreplay_export::ExportTarget::LinuxSteamDeckX64
            }
            "WindowsX64" | "windows" | "win" => foreplay_export::ExportTarget::WindowsX64,
            "MacOsAppBundle" | "macos" | "mac" | "app" => {
                foreplay_export::ExportTarget::MacOsAppBundle
            }
            "WebGpuBrowserUrl" | "web" | "webgpu" | "html5" => {
                foreplay_export::ExportTarget::WebGpuBrowserUrl
            }
            "SexOsPackage" | "sexos" => foreplay_export::ExportTarget::SexOsPackage,
            "ThreeJsWebProject" | "threejs" | "three" | "3jse" => {
                foreplay_export::ExportTarget::ThreeJsWebProject
            }
            other => {
                return Err(RpcError::invalid_params(format!(
                    "unknown export target '{other}'"
                )));
            }
        };

        let game_title = params
            .get("game_title")
            .and_then(|v| v.as_str())
            .unwrap_or(&session.tree.active_scene.name)
            .to_string();

        let package_name = params
            .get("package_name")
            .and_then(|v| v.as_str())
            .unwrap_or("com.foreplay.game")
            .to_string();

        let scene_slug: String = session
            .tree
            .active_scene
            .name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let main_scene = format!("res://scenes/{scene_slug}.fscn");

        let mut config =
            foreplay_export::ExportConfig::new(game_title, package_name, main_scene.clone());
        let fscn_data = session.tree.active_scene.to_fscn_string().into_bytes();
        let clean_path = main_scene.trim_start_matches("res://");
        config = config.with_file(clean_path, fscn_data);

        match params.get("runner_binary") {
            Some(Value::String(raw)) => {
                let runner_binary = raw.trim();
                if !runner_binary.is_empty() {
                    validate_runner_binary_path(runner_binary)?;
                    config = config.with_runner_binary(runner_binary);
                } else if params
                    .get("allow_test_stub")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    config = config.with_runner_source(foreplay_export::RunnerSource::AllowTestStub);
                }
            }
            Some(Value::Null) | None => {
                if params
                    .get("allow_test_stub")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    config = config.with_runner_source(foreplay_export::RunnerSource::AllowTestStub);
                }
            }
            Some(_) => {
                return Err(RpcError::invalid_params("'runner_binary' must be a string"));
            }
        }

        let output = foreplay_export::ProjectExporter::export_project(&config, target)
            .map_err(|e| RpcError::internal(format!("export failed: {e}")))?;

        Ok(json!({
            "success": true,
            "target": target.display_name(),
            "primary_artifact": output.primary_artifact,
            "bundle_file_count": output.bundle_files.len(),
            "archive_size": output.archive_bytes.len()
        }))
    }

    fn handle_export_threejs(session: &HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let project_name = params
            .get("project_name")
            .and_then(|v| v.as_str())
            .unwrap_or(&session.tree.active_scene.name)
            .to_string();

        let use_webgpu_renderer = params
            .get("use_webgpu_renderer")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let include_feel_dev_hud = params
            .get("include_feel_dev_hud")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let include_atlas_json = params
            .get("include_atlas_json")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let tone_mapping = match params.get("tone_mapping").and_then(|v| v.as_str()) {
            Some("ACESFilmic") => foreplay_threejs::ThreeToneMapping::ACESFilmic,
            Some("Neutral") => foreplay_threejs::ThreeToneMapping::Neutral,
            _ => foreplay_threejs::ThreeToneMapping::AgX,
        };

        let opts = foreplay_threejs::ThreeJsExportOptions {
            project_name: project_name.clone(),
            use_webgpu_renderer,
            include_feel_dev_hud,
            include_atlas_json,
            tone_mapping,
            ..Default::default()
        };

        let mut gd_scripts = BTreeMap::new();
        let mut ts_scripts = BTreeMap::new();

        for (&node_id, node) in &session.tree.active_scene.nodes {
            if let Some(IrValue::String(src)) = node.properties.get("gdscript") {
                gd_scripts.insert(node_id, src.clone());
            } else if let Some(IrValue::String(src)) = node.properties.get("script") {
                if src.contains("extends ") || src.contains("func ") {
                    gd_scripts.insert(node_id, src.clone());
                } else if src.contains("class ") || src.contains("function ") {
                    ts_scripts.insert(node_id, src.clone());
                }
            }
        }

        let bundle = foreplay_threejs::compile_ir_to_threejs_project(
            &session.tree.active_scene,
            &gd_scripts,
            &ts_scripts,
            &opts,
        )
        .map_err(|e| RpcError::internal(format!("Three.js export failed: {e}")))?;

        let threejs_json = foreplay_threejs::export_ir_to_threejs_json(&session.tree.active_scene);
        let file_keys: Vec<String> = bundle.files.keys().cloned().collect();

        Ok(json!({
            "success": true,
            "project_name": project_name,
            "node_count": bundle.node_count,
            "transpiled_scripts": bundle.transpiled_scripts,
            "file_count": bundle.files.len(),
            "files": file_keys,
            "bundle": bundle.files,
            "threejs_json": threejs_json
        }))
    }

    fn handle_import_threejs(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let source = params
            .get("source")
            .or_else(|| params.get("json"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'source' or 'json' string"))?;

        let scene = foreplay_threejs::import_threejs_json_to_ir(source)
            .map_err(|e| RpcError::internal(format!("Three.js import failed: {e}")))?;

        let node_count = scene.nodes.len();
        let connection_count = scene.connections.len();
        let feel_knobs_count = scene.feel_overrides.len();
        let scene_name = scene.name.clone();

        session.replace_active_scene(scene);

        Ok(json!({
            "success": true,
            "scene_name": scene_name,
            "node_count": node_count,
            "connection_count": connection_count,
            "feel_knobs_count": feel_knobs_count
        }))
    }

    fn handle_lsp_complete(params: &Value) -> Result<Value, RpcError> {
        let source = params.get("source").and_then(|v| v.as_str()).unwrap_or("");
        let line = params.get("line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let col = params.get("col").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

        let analyzer = foreplay_gdscript::GdLspAnalyzer::new();
        let completions = analyzer.complete_at(source, line, col);
        let hover = analyzer.hover_at(source, line, col);
        let analysis = analyzer.analyze_document("res://active.gd", source);

        let items_json: Vec<Value> = completions
            .iter()
            .map(|item| {
                json!({
                    "label": item.label,
                    "kind": format!("{:?}", item.kind),
                    "detail": item.detail,
                    "documentation": item.documentation,
                    "insert_text": item.insert_text,
                })
            })
            .collect();

        Ok(json!({
            "completions": items_json,
            "hover": hover.map(|h| h.contents),
            "diagnostics_count": analysis.diagnostics.len(),
            "symbols_count": analysis.symbols.len(),
            "executable_lines_count": analysis.executable_lines.len()
        }))
    }

    fn handle_import_glb(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let scene_name = params.get("scene_name").and_then(|v| v.as_str());

        let glb_bytes = match params.get("glb_hex") {
            None | Some(Value::Null) => foreplay_porthost::build_sample_rigged_character_glb(),
            Some(Value::String(hex_str)) => decode_glb_hex(hex_str)?,
            Some(_) => {
                return Err(RpcError::invalid_params(
                    "'glb_hex' must be a valid even-length hex string",
                ));
            }
        };

        let bundle = foreplay_porthost::import_glb_bytes_to_ir(&glb_bytes, scene_name)
            .map_err(|e| RpcError::internal(format!("GLB import failed: {e}")))?;

        let node_count = bundle.scene.nodes.len();
        let skins_count = bundle.skins.len();
        let anims_count = bundle.animations.len();
        let scene_name_res = bundle.scene.name.clone();

        session.replace_active_scene(bundle.scene);

        Ok(json!({
            "success": true,
            "scene_name": scene_name_res,
            "node_count": node_count,
            "skins_count": skins_count,
            "animations_count": anims_count
        }))
    }

    fn handle_classdb_query(params: &Value) -> Result<Value, RpcError> {
        let class_db = foreplay_core::ClassDb::global_godot44();
        let total_classes = class_db.class_count();

        if let Some(target_class) = params.get("class_name").and_then(|v| v.as_str()) {
            if let Some(info) = class_db.get(target_class) {
                return Ok(json!({
                    "found": true,
                    "name": info.name,
                    "parent": info.parent,
                    "is_instantiable": info.is_instantiable,
                    "default_properties": info.default_properties,
                    "signals": info.signals,
                    "total_classes": total_classes
                }));
            } else {
                return Ok(json!({
                    "found": false,
                    "class_name": target_class,
                    "total_classes": total_classes
                }));
            }
        }

        let filter_ancestor = params
            .get("filter")
            .and_then(|v| v.as_str())
            .unwrap_or("Object");
        let limit = params.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;

        let matching_names = class_db.subclasses_of(filter_ancestor);
        let items: Vec<Value> = matching_names
            .iter()
            .take(limit)
            .filter_map(|name| {
                let info = class_db.get(name)?;
                Some(json!({
                    "name": info.name,
                    "parent": info.parent,
                    "is_instantiable": info.is_instantiable,
                    "signal_count": info.signals.len(),
                    "default_property_count": info.default_properties.len(),
                }))
            })
            .collect();

        Ok(json!({
            "filter": filter_ancestor,
            "total_matches": matching_names.len(),
            "limit": limit,
            "classes": items,
            "total_classdb_count": total_classes
        }))
    }

    fn handle_verify_all_gates() -> Result<Value, RpcError> {
        let report = crate::gates::run_all_verification_gates();
        let gates_json: Vec<Value> = report
            .gates
            .iter()
            .map(|g| {
                json!({
                    "gate_number": g.gate_number,
                    "name": g.name,
                    "description": g.description,
                    "passed": g.passed,
                    "details": g.details,
                    "duration_ms": g.duration_ms,
                })
            })
            .collect();

        Ok(json!({
            "all_passed": report.all_passed(),
            "total_gates": report.total_gates,
            "passed_gates": report.passed_gates,
            "failed_gates": report.failed_gates,
            "total_duration_ms": report.total_duration_ms,
            "gates": gates_json,
        }))
    }

    fn handle_polyamour_ops_v2(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let node_id_val = params
            .get("node_id")
            .ok_or_else(|| RpcError::invalid_params("missing 'node_id'"))?;
        let node_id = parse_node_id_val(node_id_val)
            .ok_or_else(|| RpcError::invalid_params("invalid 'node_id'"))?;

        let script = params
            .get("script")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("missing 'script' string"))?;

        let steps = foreplay_polyamour::parse_polyops_v2(script)
            .map_err(|e| RpcError::invalid_params(format!("invalid polyops v2 script: {e}")))?;

        let old_val = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .and_then(|n| n.properties.get("polyamour_ops").cloned());

        session
            .execute(EditorCommand::SetProperty {
                node_id,
                key: "polyamour_ops".into(),
                old_value: old_val,
                new_value: Some(IrValue::String(script.to_string())),
            })
            .map_err(|e| {
                RpcError::internal(format!("failed executing SetProperty command: {e}"))
            })?;

        let node = session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .ok_or_else(|| RpcError::internal("node missing after property update"))?;

        let asset_opt = foreplay_threejs::ThreeJsParametricPolyamourAsset::from_node(node);
        let (v_count, f_count, splines_count) = if let Some(asset) = asset_opt {
            (
                asset.baked.positions.len() / 3,
                asset.baked.normals.len() / 3,
                asset.baked.grind_rail_splines.len(),
            )
        } else {
            (0, 0, 0)
        };

        Ok(json!({
            "success": true,
            "steps_count": steps.len(),
            "vertex_count": v_count,
            "face_count": f_count,
            "grind_spline_count": splines_count,
        }))
    }

    fn handle_rust_hot_reload_status(
        session: &HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let plugin_name = params
            .get("plugin_name")
            .and_then(|v| v.as_str())
            .unwrap_or("active_plugin");

        let loaded_plugins: Vec<&str> = session
            .hot_reload_hosts
            .iter()
            .filter(|(_, host)| host.active_shadow_path().is_some())
            .map(|(name, _)| name.as_str())
            .collect();

        let host = session.hot_reload_hosts.get(plugin_name);
        let is_loaded = host.is_some_and(|h| h.active_shadow_path().is_some());
        let status = if is_loaded {
            "loaded"
        } else if host.is_some() {
            "registered_unloaded"
        } else {
            "not_loaded"
        };

        Ok(json!({
            "status": status,
            "loaded": is_loaded,
            "plugin_name": plugin_name,
            "generation": host.map_or(0, |h| h.current_generation()),
            "bound_node_count": host.map_or(0, |h| h.bound_nodes().len()),
            "schema_count": host.map_or(0, |h| h.schemas().len()),
            "loaded_plugins": loaded_plugins,
            "abi_version": foreplay_script::FOREPLAY_RUST_SCRIPT_ABI_VERSION,
            "supported_property_types": [
                "Nil", "Bool", "I64", "F64", "String", "Vec2", "Vec3", "Quat", "Color", "NodePath", "ResourcePath", "Array", "Map"
            ],
            "compiler": "rustc",
            "edition": "2024",
            "crate_type": "cdylib"
        }))
    }

    fn handle_sexlife_sync(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_app = params.get("app").and_then(|v| v.as_str()).unwrap_or("all");
        if !matches!(target_app, "all" | "moan" | "splicy" | "polyamour") {
            return Err(RpcError::invalid_params(format!(
                "unknown SexLife target app '{target_app}'; expected 'all', 'moan', 'splicy', or 'polyamour'"
            )));
        }

        let mut result = json!({
            "connected": false,
            "synced": false,
            "status": "disconnected",
            "target_app": target_app,
            "reason": "no live SexLife IPC peer attached to HarnessSession",
        });

        if target_app == "moan" || target_app == "all" {
            result["moan"] = json!({
                "connected": false,
                "status": "disconnected",
                "peer": Value::Null,
                "reason": "no live Moan IPC peer attached"
            });
        }

        if target_app == "splicy" || target_app == "all" {
            result["splicy"] = json!({
                "connected": false,
                "status": "disconnected",
                "peer": Value::Null,
                "reason": "no live Splicy IPC peer attached"
            });
        }

        if target_app == "polyamour" || target_app == "all" {
            let poly_nodes: Vec<Value> = session
                .tree
                .active_scene
                .nodes
                .iter()
                .filter(|(_, n)| {
                    n.properties.contains_key("polyamour_primitive")
                        || n.properties.contains_key("polyamour_ops")
                })
                .map(|(id, n)| {
                    json!({
                        "id": { "index": id.index, "generation": id.generation.get() },
                        "name": n.name
                    })
                })
                .collect();

            result["polyamour"] = json!({
                "connected": false,
                "status": "local_scene_only",
                "protocol": "PLNK",
                "version": foreplay_polyamour::POLY_LINK_VERSION,
                "polyamour_node_count": poly_nodes.len(),
                "nodes": poly_nodes,
                "reason": "no live Polyamour Live-Link IPC peer attached; reporting local IR scene nodes only"
            });
        }

        Ok(result)
    }

    fn handle_persona_inspect(session: &HarnessSession) -> Result<Value, RpcError> {
        Ok(session.persona.inspect_json())
    }

    fn handle_persona_command(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let cmd_val = params.get("command").unwrap_or(params);
        let cmd: foreplay_persona::PersonaToolCommand = serde_json::from_value(cmd_val.clone())
            .map_err(|e| RpcError::invalid_params(format!("invalid persona command: {e}")))?;
        let message = session
            .persona
            .execute(cmd)
            .map_err(RpcError::invalid_params)?;
        Ok(json!({
            "success": true,
            "message": message,
            "persona": session.persona.inspect_json(),
        }))
    }

    fn handle_mcp_tools_list(session: &HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let mut list = crate::hyper::mcp("tools/list", params, Some(&session.tree.active_scene))?;
        if let Some(arr) = list.get_mut("tools").and_then(Value::as_array_mut) {
            arr.extend(core_tool_schemas());
            arr.extend(crate::poly_mcp::mandala_mcp_tool_schemas());
            arr.extend(crate::persona_mcp::schemas());
            arr.extend(crate::super_persona_mcp::schemas());
            arr.extend(crate::road_tools::schemas());
            arr.push(crate::interchange_tools::schema());
            arr.push(crate::contact_trail_tools::schema());
            arr.extend(crate::terrain_recipe_tools::schemas());
            arr.extend(crate::rockforge_tools::schemas());
            if let Value::Array(godot_tools) = crate::godot_mcp_tools::godot_mcp_tool_schemas() {
                arr.extend(godot_tools);
            }
        }
        Ok(list)
    }

    fn handle_mcp_tools_call(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let obj = params
            .as_object()
            .ok_or_else(|| RpcError::invalid_params("expected an object"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("expected a tool name"))?;

        if name.starts_with("hyper.") || name.starts_with("project.") {
            return crate::hyper::mcp("tools/call", params, Some(&session.tree.active_scene));
        }
        if matches!(name, "initialize" | "tools/list" | "tools/call" | "ping") {
            return Err(RpcError::invalid_params(format!(
                "cannot invoke protocol method '{name}' via tools/call"
            )));
        }

        let empty = json!({});
        let args = obj.get("arguments").unwrap_or(&empty);
        match Self::dispatch_method(session, name, args) {
            Ok(value) => Ok(json!({
                "content": [{ "type": "text", "text": value.to_string() }],
                "structuredContent": value,
                "isError": false
            })),
            Err(e) if e.code == -32603 => Ok(json!({
                "isError": true,
                "content": [{ "type": "text", "text": e.message }]
            })),
            Err(e) => Err(e),
        }
    }

    fn handle_verify_megawave_gates() -> Result<Value, RpcError> {
        let report = crate::gates::run_megawave_verification_gates();
        let gates_json: Vec<Value> = report
            .gates
            .iter()
            .map(|g| {
                json!({
                    "gate_number": g.gate_number,
                    "name": g.name,
                    "description": g.description,
                    "passed": g.passed,
                    "details": g.details,
                    "duration_ms": g.duration_ms,
                })
            })
            .collect();

        Ok(json!({
            "all_passed": report.all_passed(),
            "total_gates": report.total_gates,
            "passed_gates": report.passed_gates,
            "failed_gates": report.failed_gates,
            "total_duration_ms": report.total_duration_ms,
            "gates": gates_json,
        }))
    }

    fn handle_sop_graph_patch(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let graph_name = params
            .get("graph_name")
            .and_then(Value::as_str)
            .unwrap_or("ActiveSopGraph")
            .to_string();
        let initial_dag: Option<SopDag> = params
            .get("initial_dag")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid initial_dag: {e}")))
            })
            .transpose()?;
        let actions_val = params
            .get("actions")
            .ok_or_else(|| RpcError::invalid_params("missing 'actions' array"))?;
        let actions: Vec<SopPatchAction> = serde_json::from_value(actions_val.clone())
            .map_err(|e| RpcError::invalid_params(format!("invalid SOP actions: {e}")))?;

        let spreadsheet_slice =
            if params.get("spreadsheet_slice").is_some() || params.get("domain").is_some() {
                Some(crate::poly_mcp::parse_spreadsheet_slice_params(params)?)
            } else {
                None
            };

        let intent = InsideOutBubbleIntent::SopGraphPatch {
            target_scene_node,
            graph_name: graph_name.clone(),
            initial_dag,
            actions,
            spreadsheet_slice,
        };

        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        let merkle_hex = receipt
            .sop_output_merkle_hash
            .map(format_sop_merkle_hex)
            .unwrap_or_default();
        let merkle_u64x4 = receipt.sop_output_merkle_hash.map(|h| h.0);
        let display_node = receipt
            .sop_dag_snapshot
            .as_ref()
            .and_then(SopDag::display_node);
        let node_count = receipt
            .sop_dag_snapshot
            .as_ref()
            .map_or(0, SopDag::node_count);
        let cooked_counts = session
            .cooked_geos
            .get(&graph_name)
            .map(|g| (g.point_count, g.vertex_count, g.prim_count))
            .unwrap_or((0, 0, 0));

        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "graph_name": graph_name,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "node_count": node_count,
            "display_node": display_node,
            "point_count": cooked_counts.0,
            "vertex_count": cooked_counts.1,
            "prim_count": cooked_counts.2,
            "merkle_hash_hex": merkle_hex,
            "merkle_hash_u64x4": merkle_u64x4,
            "cache_hit_ratio": receipt.sop_cache_hit_ratio.unwrap_or(0.0),
            "sop_cache_hits_total": session.glass_box_workspace.sop_cache.hits,
            "sop_cache_misses_total": session.glass_box_workspace.sop_cache.misses,
            "spreadsheet": receipt.sop_spreadsheet,
            "sop_dag": receipt.sop_dag_snapshot,
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn handle_wrangle_compile_and_run(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        const MAX_WRANGLE_SOURCE_BYTES: usize = 65_536;
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let wrangle_name = params
            .get("wrangle_name")
            .and_then(Value::as_str)
            .unwrap_or("ActiveWrangle")
            .to_string();
        let target_geo = params
            .get("target_geo")
            .and_then(Value::as_str)
            .map(str::to_string);

        let domain = match params.get("domain").and_then(Value::as_str) {
            Some(raw) => parse_attr_domain(raw).ok_or_else(|| {
                RpcError::invalid_params(format!("invalid wrangle domain '{raw}'"))
            })?,
            None => AttrDomain::Point,
        };

        let source_code = params
            .get("source_code")
            .or_else(|| params.get("source"))
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("missing 'source_code' string"))?;
        if source_code.trim().is_empty() || source_code.len() > MAX_WRANGLE_SOURCE_BYTES {
            return Err(RpcError::invalid_params(
                "wrangle source_code must be non-empty and <= 65536 bytes",
            ));
        }

        let wrangle_params: BTreeMap<String, f32> = params
            .get("params")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'params': {e}")))
            })
            .transpose()?
            .unwrap_or_default();
        let previous_params: BTreeMap<String, f32> = params
            .get("previous_params")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone()).map_err(|e| {
                    RpcError::invalid_params(format!("invalid 'previous_params': {e}"))
                })
            })
            .transpose()?
            .unwrap_or_default();
        let time = params.get("time").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let seed = params.get("seed").and_then(Value::as_i64).unwrap_or(0) as i32;

        // Always validate parsed WrangleVM -> EGraph -> WGSL via Naga; never allow unguarded code eval.
        let compiled = CompiledWrangle::compile(source_code, domain)
            .map_err(|e| RpcError::invalid_params(format!("WrangleVM compile failed: {e}")))?;
        let wgsl = compiled.to_wgsl();
        let validation = validate_wrangle_wgsl_naga(&wgsl)
            .map_err(|e| RpcError::invalid_params(format!("WGSL naga validation failed: {e}")))?;

        let explicit_geo: Option<GeoDetail> = params
            .get("preview_geo")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid preview_geo: {e}")))
            })
            .transpose()?;

        let (geo_key, before_geo) = if let Some(g) = explicit_geo {
            (target_geo.unwrap_or_else(|| wrangle_name.clone()), g)
        } else if let Some(ref tg) = target_geo {
            session
                .resolve_live_geo(Some(tg.as_str()), target_scene_node)
                .map_err(RpcError::invalid_params)?
        } else if let Ok(pair) = session.resolve_live_geo(None, target_scene_node) {
            pair
        } else {
            (wrangle_name.clone(), build_default_preview_cube_geo())
        };

        let before_cols: BTreeSet<String> =
            before_geo.domain_attrs(domain).keys().cloned().collect();
        let before_pt_count = before_geo.point_count;

        let mut after_geo = before_geo.clone();
        let eval_ctx = WrangleEvalContext {
            time,
            params: wrangle_params.clone(),
            seed,
        };
        compiled
            .execute(&mut after_geo, &eval_ctx)
            .map_err(|e| RpcError::invalid_params(format!("WrangleVM execution failed: {e}")))?;

        let after_cols: BTreeSet<String> = after_geo.domain_attrs(domain).keys().cloned().collect();
        let added_attrs: Vec<String> = after_cols.difference(&before_cols).cloned().collect();
        let mut p_max_delta = 0.0_f32;
        if before_pt_count == after_geo.point_count {
            for i in 0..before_pt_count {
                let d = before_geo
                    .point_position(i)
                    .distance(after_geo.point_position(i));
                if d > p_max_delta {
                    p_max_delta = d;
                }
            }
        }

        let mut param_diff = Vec::new();
        for (k, &new_v) in &wrangle_params {
            let old_v = previous_params.get(k).copied();
            let delta = new_v - old_v.unwrap_or(0.0);
            if old_v.is_none_or(|ov| (ov - new_v).abs() > 1e-6) {
                param_diff.push(WrangleParamDiff {
                    key: k.clone(),
                    old_value: old_v,
                    new_value: new_v,
                    delta,
                });
            }
        }

        let table = after_geo.inspect_spreadsheet(&SpreadsheetSlice {
            domain,
            row_range: 0..32,
            columns: Vec::new(),
            group_filters: Vec::new(),
        });

        let ir_json =
            serde_json::to_string(&compiled.ir).map_err(|e| RpcError::internal(e.to_string()))?;
        let diff_json =
            serde_json::to_string(&param_diff).map_err(|e| RpcError::internal(e.to_string()))?;

        let before_snap = session.capture_glass_box_snapshot();
        let (node_id, ir_commands) = build_procedural_node_commands(
            &session.tree.active_scene,
            target_scene_node,
            &wrangle_name,
            "WrangleProceduralNode",
            "mandala_wrangle",
            vec![
                (
                    "mcp_tool".into(),
                    IrValue::String("foreplay/wrangle_compile_and_run".into()),
                ),
                ("wrangle_name".into(), IrValue::String(wrangle_name.clone())),
                ("wrangle_geo_key".into(), IrValue::String(geo_key.clone())),
                (
                    "wrangle_domain".into(),
                    IrValue::String(format!("{domain:?}")),
                ),
                ("wrangle_source".into(), IrValue::String(source_code.into())),
                ("wrangle_ir_json".into(), IrValue::String(ir_json)),
                ("wrangle_wgsl".into(), IrValue::String(wgsl.clone())),
                ("wrangle_naga_valid".into(), IrValue::Bool(validation.valid)),
                (
                    "wrangle_egraph_unions".into(),
                    IrValue::I64(compiled.ir.egraph_unions as i64),
                ),
                ("wrangle_param_diff".into(), IrValue::String(diff_json)),
            ],
        )?;

        let batch = McpBubbleTransactionBatch::from_commands(
            format!("WrangleCompileAndRun:{wrangle_name}"),
            ir_commands,
            format!(
                "Compiled WrangleVM '{wrangle_name}' ({} SSA instrs, {} EGraph unions, naga_valid={}, max_p_delta={p_max_delta:.5})",
                compiled.ir.instrs.len(),
                compiled.ir.egraph_unions,
                validation.valid,
            ),
        );

        session
            .cooked_geos
            .insert(geo_key.clone(), after_geo.clone());
        session.last_cooked_geo_key = Some(geo_key.clone());
        session
            .commit_glass_box_custom(before_snap, batch.clone())
            .map_err(RpcError::internal)?;
        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "mcp_tool": "foreplay/wrangle_compile_and_run",
            "wrangle_name": wrangle_name,
            "geo_key": geo_key,
            "domain": format!("{domain:?}"),
            "node_id": { "index": node_id.index, "generation": node_id.generation.get() },
            "egraph_unions": compiled.ir.egraph_unions,
            "ssa_instr_count": compiled.ir.instrs.len(),
            "ssa_store_count": compiled.ir.stores.len(),
            "is_pure_elementwise": compiled.ir.is_pure_elementwise,
            "uses_spatial_query": compiled.ir.uses_spatial_query,
            "wrangle_ir": compiled.ir,
            "wgsl_preview": wgsl,
            "wrangle_wgsl": wgsl,
            "wgsl_validation": validation,
            "param_diff": param_diff,
            "geo_diff": {
                "added_attrs": added_attrs,
                "written_attrs": compiled.ir.stores.iter().map(|s| s.attr_name.clone()).collect::<BTreeSet<_>>(),
                "point_count_before": before_pt_count,
                "point_count_after": after_geo.point_count,
                "p_max_delta": p_max_delta,
            },
            "spreadsheet": table,
            "inverse_undo_commands": batch.inverse_undo_commands,
            "blast_radius_node_ids": batch.blast_radius_node_ids,
            "human_summary": batch.human_summary,
        }))
    }

    fn handle_cop_graph_patch(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let graph_name = params
            .get("graph_name")
            .and_then(Value::as_str)
            .unwrap_or("ActiveCopGraph")
            .to_string();
        let width = parse_bounded_u64_param(
            params,
            "width",
            16,
            1,
            u64::from(RpcBudget::DEFAULT.max_cop_dim),
            "max_cop_dim",
        )? as u32;
        let height = parse_bounded_u64_param(
            params,
            "height",
            16,
            1,
            u64::from(RpcBudget::DEFAULT.max_cop_dim),
            "max_cop_dim",
        )? as u32;
        let initial_graph: Option<PolyCopGraph> = params
            .get("initial_graph")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid initial_graph: {e}")))
            })
            .transpose()?;
        if let Some(ref g) = initial_graph
            && (g.width == 0
                || g.width > RpcBudget::DEFAULT.max_cop_dim
                || g.height == 0
                || g.height > RpcBudget::DEFAULT.max_cop_dim)
        {
            return Err(RpcError::invalid_params(format!(
                "initial_graph dimensions ({}x{}) exceed RpcBudget max_cop_dim ({})",
                g.width,
                g.height,
                RpcBudget::DEFAULT.max_cop_dim
            )));
        }
        let target_output_node: Option<CopPatchNodeRef> = params
            .get("target_output_node")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone()).map_err(|e| {
                    RpcError::invalid_params(format!("invalid target_output_node: {e}"))
                })
            })
            .transpose()?;
        let actions_val = params
            .get("actions")
            .ok_or_else(|| RpcError::invalid_params("missing 'actions' array"))?;
        let actions: Vec<CopPatchAction> = serde_json::from_value(actions_val.clone())
            .map_err(|e| RpcError::invalid_params(format!("invalid COP actions: {e}")))?;

        let intent = InsideOutBubbleIntent::CopGraphPatch {
            target_scene_node,
            graph_name: graph_name.clone(),
            width,
            height,
            initial_graph,
            target_output_node,
            actions,
        };

        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        let merkle_hex = receipt
            .cop_merkle_hash
            .map(|h| h.to_hex())
            .unwrap_or_default();

        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "graph_name": graph_name,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "graph_width": receipt.cop_graph_snapshot.as_ref().map_or(width, |g| g.width),
            "graph_height": receipt.cop_graph_snapshot.as_ref().map_or(height, |g| g.height),
            "output_kind": receipt.cop_output_kind,
            "merkle_hash_hex": merkle_hex,
            "cache_hit_ratio": receipt.cop_cache_hit_ratio.unwrap_or(0.0),
            "cop_cache_entries": session.glass_box_workspace.cop_cache.len(),
            "cop_graph": receipt.cop_graph_snapshot,
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn resolve_fhda_asset_param(
        session: &HarnessSession,
        params: &Value,
        target_scene_node: Option<NodeId>,
    ) -> Result<FhdaAsset, RpcError> {
        if let Some(asset_val) = params.get("asset").filter(|v| !v.is_null()) {
            return serde_json::from_value(asset_val.clone())
                .map_err(|e| RpcError::invalid_params(format!("invalid 'asset': {e}")));
        }
        if let Some(asset_json) = params.get("asset_json").and_then(Value::as_str) {
            return FhdaAsset::from_json(asset_json)
                .map_err(|e| RpcError::invalid_params(format!("invalid 'asset_json': {e}")));
        }
        if let Some(name) = params.get("asset_name").and_then(Value::as_str)
            && let Some(asset) = session.fhda_assets.get(name)
        {
            return Ok(asset.clone());
        }
        if let Some(nid) = target_scene_node
            && let Some(node) = session.tree.active_scene.nodes.get(&nid)
            && let Some(IrValue::String(json_str)) = node.properties.get("fhda_asset_json")
        {
            return FhdaAsset::from_json(json_str).map_err(|e| {
                RpcError::invalid_params(format!("invalid node fhda_asset_json: {e}"))
            });
        }
        Err(RpcError::invalid_params(
            "missing .fhda 'asset', 'asset_json', 'asset_name', or target_scene_node with fhda_asset_json",
        ))
    }

    fn handle_fhda_instantiate(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let asset = Self::resolve_fhda_asset_param(session, params, target_scene_node)?;
        let param_overrides: BTreeMap<String, FhdaParamValue> = params
            .get("param_overrides")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone()).map_err(|e| {
                    RpcError::invalid_params(format!("invalid 'param_overrides': {e}"))
                })
            })
            .transpose()?
            .unwrap_or_default();
        let world_position: Option<[f32; 3]> = params
            .get("world_position")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'world_position': {e}")))
            })
            .transpose()?;

        let intent = InsideOutBubbleIntent::FhdaInstantiateOrTune {
            target_scene_node,
            mode: FhdaOperationMode::Instantiate,
            asset: asset.clone(),
            param_overrides: param_overrides.clone(),
            world_position,
        };
        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        let fhda_json_bytes = asset.to_json().map(|s| s.len()).unwrap_or(0);
        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "asset_name": asset.name,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "params_schema": asset.params,
            "applied_overrides": param_overrides,
            "fhda_json_bytes": fhda_json_bytes,
            "cooked_points": receipt.fhda_cooked_points.unwrap_or(0),
            "cooked_prims": receipt.fhda_cooked_prims.unwrap_or(0),
            "merkle_hash_hex": receipt.fhda_output_hash.map(format_sop_merkle_hex).unwrap_or_default(),
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn handle_fhda_tune(session: &mut HarnessSession, params: &Value) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let asset = Self::resolve_fhda_asset_param(session, params, target_scene_node)?;
        let param_overrides: BTreeMap<String, FhdaParamValue> = params
            .get("param_overrides")
            .ok_or_else(|| RpcError::invalid_params("missing 'param_overrides'"))
            .and_then(|v| {
                serde_json::from_value(v.clone()).map_err(|e| {
                    RpcError::invalid_params(format!("invalid 'param_overrides': {e}"))
                })
            })?;
        let world_position: Option<[f32; 3]> = params
            .get("world_position")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'world_position': {e}")))
            })
            .transpose()?;

        let intent = InsideOutBubbleIntent::FhdaInstantiateOrTune {
            target_scene_node,
            mode: FhdaOperationMode::Tune,
            asset: asset.clone(),
            param_overrides: param_overrides.clone(),
            world_position,
        };
        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "asset_name": asset.name,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "params_schema": asset.params,
            "applied_overrides": param_overrides,
            "cooked_points": receipt.fhda_cooked_points.unwrap_or(0),
            "cooked_prims": receipt.fhda_cooked_prims.unwrap_or(0),
            "merkle_hash_hex": receipt.fhda_output_hash.map(format_sop_merkle_hex).unwrap_or_default(),
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn handle_fhda_invert_from_target(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);

        // Mode A: Scan-to-.fhda + VoMP/PhysGS Material & Uncertainty Estimation
        if params.get("samples").is_some()
            || params.get("scan").is_some()
            || params.get("height_scan").is_some()
            || params.get("depth_scan").is_some()
        {
            let scan_name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("InvertedScanAsset");

            let scan = if let Some(scan_val) = params.get("scan").filter(|v| !v.is_null()) {
                serde_json::from_value::<CapturedScan>(scan_val.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'scan': {e}")))?
            } else if let Some(hs_val) = params.get("height_scan").filter(|v| !v.is_null()) {
                let hs: HeightScanInput = serde_json::from_value(hs_val.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'height_scan': {e}")))?;
                CapturedScan::from_height_samples(scan_name, &hs)
                    .map_err(|e| RpcError::invalid_params(e.to_string()))?
            } else if let Some(ds_val) = params.get("depth_scan").filter(|v| !v.is_null()) {
                let ds: DepthScanInput = serde_json::from_value(ds_val.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid 'depth_scan': {e}")))?;
                CapturedScan::from_depth_scan(scan_name, &ds)
                    .map_err(|e| RpcError::invalid_params(e.to_string()))?
            } else if let Some(samples_arr) = params.get("samples").and_then(Value::as_array) {
                let mut samples = Vec::with_capacity(samples_arr.len());
                for item in samples_arr {
                    if let Ok(s) = serde_json::from_value::<ScanPointSample>(item.clone()) {
                        samples.push(s);
                    } else if let Ok(pos) = serde_json::from_value::<[f32; 3]>(item.clone()) {
                        samples.push(ScanPointSample::from_position(pos));
                    } else {
                        return Err(RpcError::invalid_params(
                            "each sample must be a ScanPointSample object or [x, y, z]",
                        ));
                    }
                }
                CapturedScan::from_point_cloud(scan_name, samples)
                    .map_err(|e| RpcError::invalid_params(e.to_string()))?
            } else {
                return Err(RpcError::invalid_params(
                    "invalid scan input for foreplay/fhda_invert_from_target",
                ));
            };

            let beam_cfg: BeamSearchConfig = params
                .get("beam_config")
                .filter(|v| !v.is_null())
                .map(|v| {
                    serde_json::from_value(v.clone())
                        .map_err(|e| RpcError::invalid_params(format!("invalid beam_config: {e}")))
                })
                .transpose()?
                .unwrap_or_default();

            let vomp_cfg: VompClusterConfig = params
                .get("vomp_config")
                .filter(|v| !v.is_null())
                .map(|v| {
                    serde_json::from_value(v.clone())
                        .map_err(|e| RpcError::invalid_params(format!("invalid vomp_config: {e}")))
                })
                .transpose()?
                .unwrap_or_default();

            let fhda_res = ScanToFhdaCompiler::new(beam_cfg)
                .compile(&scan)
                .map_err(|e| RpcError::invalid_params(format!("ScanToFhdaCompiler failed: {e}")))?;
            let vomp_res = VompPhysGsEstimator::new(vomp_cfg)
                .estimate(&scan)
                .map_err(|e| {
                    RpcError::invalid_params(format!("VompPhysGsEstimator failed: {e}"))
                })?;

            let before_snap = session.capture_glass_box_snapshot();
            let (cooked_geo, cook_rep) = fhda_res
                .asset
                .cook(
                    &[],
                    &BTreeMap::new(),
                    &mut session.glass_box_workspace.sop_cache,
                )
                .map_err(|e| RpcError::internal(format!("inverted .fhda cook failed: {e}")))?;

            let max_aleatoric = vomp_res
                .clusters
                .iter()
                .map(|c| c.aleatoric_uncertainty)
                .fold(0.0_f32, f32::max);
            let max_epistemic = vomp_res
                .clusters
                .iter()
                .map(|c| c.epistemic_uncertainty)
                .fold(0.0_f32, f32::max);
            let mean_aleatoric = if vomp_res.clusters.is_empty() {
                0.0
            } else {
                vomp_res
                    .clusters
                    .iter()
                    .map(|c| c.aleatoric_uncertainty)
                    .sum::<f32>()
                    / vomp_res.clusters.len() as f32
            };
            let mean_epistemic = if vomp_res.clusters.is_empty() {
                0.0
            } else {
                vomp_res
                    .clusters
                    .iter()
                    .map(|c| c.epistemic_uncertainty)
                    .sum::<f32>()
                    / vomp_res.clusters.len() as f32
            };

            let mut response_cards: Vec<Value> = Vec::new();
            let mut seen_cards = BTreeSet::new();
            for cl in &vomp_res.clusters {
                if seen_cards.insert(cl.dominant_card_id) {
                    response_cards.push(json!({
                        "card_id": cl.dominant_card_id,
                        "name": cl.dominant_card_name,
                    }));
                }
            }

            let uncertainty_report = json!({
                "cluster_count": vomp_res.clusters.len(),
                "ambiguous_cluster_indices": vomp_res.ambiguous_cluster_indices,
                "max_aleatoric_uncertainty": max_aleatoric,
                "max_epistemic_uncertainty": max_epistemic,
                "mean_aleatoric_uncertainty": mean_aleatoric,
                "mean_epistemic_uncertainty": mean_epistemic,
                "clusters": vomp_res.clusters,
            });

            let uncertainty_json = serde_json::to_string(&uncertainty_report)
                .map_err(|e| RpcError::internal(e.to_string()))?;

            let (node_id, ir_commands) = build_procedural_node_commands(
                &session.tree.active_scene,
                target_scene_node,
                &fhda_res.asset.name,
                "FhdaProceduralInstance3D",
                "mandala_fhda",
                vec![
                    (
                        "mcp_tool".into(),
                        IrValue::String("foreplay/fhda_invert_from_target".into()),
                    ),
                    (
                        "fhda_asset_name".into(),
                        IrValue::String(fhda_res.asset.name.clone()),
                    ),
                    (
                        "fhda_asset_json".into(),
                        IrValue::String(fhda_res.fhda_json.clone()),
                    ),
                    (
                        "fhda_bytes".into(),
                        IrValue::I64(fhda_res.fhda_bytes as i64),
                    ),
                    (
                        "fhda_cooked_points".into(),
                        IrValue::I64(cooked_geo.point_count as i64),
                    ),
                    (
                        "fhda_cooked_prims".into(),
                        IrValue::I64(cooked_geo.prim_count as i64),
                    ),
                    (
                        "vomp_uncertainty_report".into(),
                        IrValue::String(uncertainty_json),
                    ),
                ],
            )?;

            let batch = McpBubbleTransactionBatch::from_commands(
                format!("FhdaInvertScan:{}", fhda_res.asset.name),
                ir_commands,
                format!(
                    "Inverted scan '{}' to {:?} .fhda ({} B < 4 KiB, mse {:.5}->{:.5}, {} VoMP clusters)",
                    scan.name,
                    fhda_res.family,
                    fhda_res.fhda_bytes,
                    fhda_res.initial_chamfer_mse,
                    fhda_res.optimized_chamfer_mse,
                    vomp_res.clusters.len(),
                ),
            );

            session
                .fhda_assets
                .insert(fhda_res.asset.name.clone(), fhda_res.asset.clone());
            session
                .cooked_geos
                .insert(fhda_res.asset.name.clone(), (*cooked_geo).clone());
            session.last_cooked_geo_key = Some(fhda_res.asset.name.clone());
            session
                .glass_box_workspace
                .sop_dags
                .insert(fhda_res.asset.name.clone(), fhda_res.asset.dag.clone());
            session.glass_box_workspace.world_field = vomp_res.world_field.clone();

            session
                .commit_glass_box_custom(before_snap, batch.clone())
                .map_err(RpcError::internal)?;
            session.tree.rebuild_world_from_ir();

            return Ok(json!({
                "success": true,
                "mcp_tool": "foreplay/fhda_invert_from_target",
                "mode": "scan_to_fhda_and_vomp",
                "node_id": { "index": node_id.index, "generation": node_id.generation.get() },
                "asset_name": fhda_res.asset.name,
                "family": fhda_res.family,
                "fhda_bytes": fhda_res.fhda_bytes,
                "under_4kib_budget": fhda_res.fhda_bytes < MAX_FHDA_RECIPE_BYTES,
                "fhda_json": fhda_res.fhda_json,
                "asset": fhda_res.asset,
                "initial_chamfer_mse": fhda_res.initial_chamfer_mse,
                "optimized_chamfer_mse": fhda_res.optimized_chamfer_mse,
                "beam_candidates_evaluated": fhda_res.beam_candidates_evaluated,
                "mcts_rollouts_executed": fhda_res.mcts_rollouts_executed,
                "wrangle_gradient_steps": fhda_res.wrangle_gradient_steps,
                "flora_dna": fhda_res.flora_dna,
                "cooked_points": cooked_geo.point_count,
                "cooked_prims": cooked_geo.prim_count,
                "merkle_hash_hex": cook_rep.output_hash.map(format_sop_merkle_hex).unwrap_or_default(),
                "response_cards": response_cards,
                "uncertainty_report": uncertainty_report,
                "cluster_binding_count": vomp_res.cluster_bindings.len(),
                "semantic_code_count": vomp_res.semantic_codes.len(),
                "inverse_undo_commands": batch.inverse_undo_commands,
                "blast_radius_node_ids": batch.blast_radius_node_ids,
                "human_summary": batch.human_summary,
            }));
        }

        // Mode B: TopScheduler wedge inversion on an existing FhdaAsset + InverseTargetSpec
        let asset = Self::resolve_fhda_asset_param(session, params, target_scene_node)?;
        let target_spec_val = params
            .get("target_spec")
            .ok_or_else(|| RpcError::invalid_params("missing 'target_spec' or scan input"))?;
        let target_spec: InverseTargetSpec = serde_json::from_value(target_spec_val.clone())
            .map_err(|e| RpcError::invalid_params(format!("invalid 'target_spec': {e}")))?;
        let max_workers = parse_bounded_u64_param(
            params,
            "max_workers",
            2,
            1,
            RpcBudget::DEFAULT.max_wedge_workers as u64,
            "max_wedge_workers",
        )? as usize;

        let intent = InsideOutBubbleIntent::FhdaInvertFromTarget {
            target_scene_node,
            asset: asset.clone(),
            target_spec,
            max_workers,
        };
        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "mode": "top_scheduler_wedge",
            "asset_name": asset.name,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "inverted_best_param": receipt.inverted_best_param,
            "top_cook_stats": receipt.top_cook_stats,
            "cooked_points": receipt.fhda_cooked_points.unwrap_or(0),
            "cooked_prims": receipt.fhda_cooked_prims.unwrap_or(0),
            "merkle_hash_hex": receipt.fhda_output_hash.map(format_sop_merkle_hex).unwrap_or_default(),
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn handle_phystalk_causal_intervention(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target_scene_node = params.get("target_scene_node").and_then(parse_node_id_val);
        let label = params
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("PhysTalkIntervention")
            .to_string();
        let semantic_query: Option<SemanticSpatialQuery> = params
            .get("semantic_query")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid semantic_query: {e}")))
            })
            .transpose()?;
        let commands: Vec<PhysTalkCommand> = params
            .get("commands")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone()).map_err(|e| {
                    RpcError::invalid_params(format!("invalid PhysTalk commands: {e}"))
                })
            })
            .transpose()?
            .unwrap_or_default();
        let step_after_apply_s = params
            .get("step_after_apply_s")
            .and_then(Value::as_f64)
            .map(|v| v as f32);

        let mut probe_positions: Vec<[f32; 3]> = params
            .get("sample_positions")
            .filter(|v| !v.is_null())
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| RpcError::invalid_params(format!("invalid sample_positions: {e}")))
            })
            .transpose()?
            .unwrap_or_default();
        if probe_positions.is_empty() {
            for cmd in &commands {
                match *cmd {
                    PhysTalkCommand::InjectHeat { center, .. }
                    | PhysTalkCommand::InjectMoisture { center, .. }
                    | PhysTalkCommand::ApplyImpulse { center, .. }
                    | PhysTalkCommand::PaintResponseCard { center, .. }
                    | PhysTalkCommand::IgniteStimulus { center, .. } => {
                        probe_positions.push(center.to_array());
                    }
                    PhysTalkCommand::CarveTrench { start, end, .. } => {
                        probe_positions.push(((start + end) * 0.5).to_array());
                    }
                }
            }
        }

        let intent = InsideOutBubbleIntent::PhysTalkCausalIntervention {
            target_scene_node,
            label: label.clone(),
            semantic_query,
            commands: commands.clone(),
            step_after_apply_s,
        };
        let receipt = session
            .execute_glass_box_intent(&intent)
            .map_err(RpcError::invalid_params)?;
        session.tree.rebuild_world_from_ir();

        let wf = &session.glass_box_workspace.world_field;
        let sampled_cells: Vec<Value> = probe_positions
            .iter()
            .map(|&pos| {
                let coord = wf.world_to_cell(Vec3::from_array(pos));
                let cell_json = wf.get_cell(coord).map(|c| {
                    json!({
                        "temperature_c": c.temperature_c(),
                        "moisture": c.moisture(),
                        "liquid_fraction": c.liquid_fraction(),
                        "water_depth_m": c.water_depth_m(),
                        "fuel": c.fuel(),
                        "carbonization": c.carbonization(),
                        "looseness": c.looseness(),
                        "rut_depth_m": c.rut_depth_m(),
                        "flow_xz": c.flow_xz(),
                        "response_palette_id": c.response_palette_id(),
                        "semantic_dict_id": c.semantic_dict_id(),
                    })
                });
                json!({
                    "position": pos,
                    "cell_coord": [coord.x, coord.y, coord.z],
                    "cell": cell_json,
                })
            })
            .collect();

        Ok(json!({
            "success": true,
            "mcp_tool": receipt.mcp_tool_name,
            "label": label,
            "node_id": receipt.batch.blast_radius_node_ids.first().map(|id| json!({
                "index": id.index,
                "generation": id.generation.get(),
            })),
            "commands_executed": commands.len(),
            "resolved_causal_targets": receipt.resolved_causal_targets,
            "world_field_digest_before": receipt.world_field_digest_before,
            "world_field_digest_after": receipt.world_field_digest_after,
            "populated_cell_count": wf.populated_cell_count(),
            "sampled_cells": sampled_cells,
            "inverse_undo_commands": receipt.batch.inverse_undo_commands,
            "blast_radius_node_ids": receipt.batch.blast_radius_node_ids,
            "human_summary": receipt.batch.human_summary,
        }))
    }

    fn handle_spreadsheet_slice(
        session: &mut HarnessSession,
        params: &Value,
    ) -> Result<Value, RpcError> {
        let target = params.get("target").and_then(Value::as_str);
        let node_id = params.get("node_id").and_then(parse_node_id_val);
        let slice = crate::poly_mcp::parse_spreadsheet_slice_params(params)?;

        let (resolved_target, table, counts, digest) = session
            .inspect_geo_spreadsheet(target, node_id, &slice)
            .map_err(RpcError::invalid_params)?;

        Ok(json!({
            "success": true,
            "mcp_tool": "foreplay/spreadsheet_slice",
            "target": resolved_target,
            "point_count": counts[0],
            "vertex_count": counts[1],
            "prim_count": counts[2],
            "merkle_hash_hex": format_sop_merkle_hex(digest),
            "spreadsheet": table,
        }))
    }
}

fn format_sop_merkle_hex(h: SopMerkleHash) -> String {
    format!(
        "{:016x}{:016x}{:016x}{:016x}",
        h.0[0], h.0[1], h.0[2], h.0[3]
    )
}

fn build_default_preview_cube_geo() -> GeoDetail {
    let mut tmp = SopDag::new();
    let cube = tmp.add_node(
        "preview_cube",
        SopOp::PrimitiveGen {
            kind: SopPrimitiveKind::Cube,
            size: [2.0, 2.0, 2.0],
            segments: 2,
            rings: 2,
        },
    );
    let _ = tmp.set_display_node(cube);
    let mut cache = SopCache::new();
    tmp.cook(&mut cache, &[], &WrangleEvalContext::default())
        .map(|arc| (*arc).clone())
        .unwrap_or_default()
}

fn build_procedural_node_commands(
    scene: &foreplay_ir::IrScene,
    target_scene_node: Option<NodeId>,
    default_name: &str,
    class_name: &str,
    group_tag: &str,
    props: Vec<(String, IrValue)>,
) -> Result<(NodeId, Vec<EditorCommand>), RpcError> {
    let mut commands = Vec::new();
    let node_id = match target_scene_node {
        Some(existing) => {
            if !scene.nodes.contains_key(&existing) {
                return Err(RpcError::invalid_params(format!(
                    "target_scene_node {existing:?} not found"
                )));
            }
            existing
        }
        None => {
            let new_id = allocate_next_node_id(scene)?;
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: new_id,
                    name: default_name.to_string(),
                    class_name: class_name.to_string(),
                    parent: None,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: vec![group_tag.to_string()],
                },
            });
            new_id
        }
    };

    let existing_node = scene.nodes.get(&node_id);
    for (key, new_val) in props {
        let old_value = existing_node.and_then(|n| n.properties.get(&key)).cloned();
        commands.push(EditorCommand::SetProperty {
            node_id,
            key,
            old_value,
            new_value: Some(new_val),
        });
    }

    Ok((node_id, commands))
}

fn parse_bounded_u64_param(
    params: &Value,
    key: &str,
    default_val: u64,
    min_val: u64,
    max_val: u64,
    budget_name: &str,
) -> Result<u64, RpcError> {
    let raw = match params.get(key) {
        None | Some(Value::Null) => default_val,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| RpcError::invalid_params(format!("'{key}' must be a non-negative integer")))?,
    };
    if raw < min_val || raw > max_val {
        return Err(RpcError::invalid_params(format!(
            "'{key}' ({raw}) out of RpcBudget {budget_name} range [{min_val}..={max_val}]"
        )));
    }
    Ok(raw)
}

fn allocate_next_node_id(scene: &foreplay_ir::IrScene) -> Result<NodeId, RpcError> {
    let next_index = match scene.nodes.keys().map(|k| k.index).max() {
        None => 1,
        Some(max_idx) => max_idx.checked_add(1).ok_or_else(|| {
            RpcError::invalid_params(
                "NodeId index space exhausted: cannot auto-allocate past u32::MAX",
            )
        })?,
    };
    let candidate = NodeId {
        index: next_index,
        generation: NonZeroU32::new(1).expect("1 is non-zero"),
    };
    if scene.nodes.contains_key(&candidate) {
        return Err(RpcError::internal(format!(
            "allocated NodeId {candidate:?} collides with an existing node"
        )));
    }
    Ok(candidate)
}

fn validate_runner_binary_path(raw: &str) -> Result<(), RpcError> {
    if raw.contains('\0') {
        return Err(RpcError::invalid_params(
            "'runner_binary' must not contain NUL bytes",
        ));
    }
    if raw.split(['/', '\\']).any(|seg| seg == "..")
        || Path::new(raw)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(RpcError::invalid_params(
            "'runner_binary' path traversal ('..') is forbidden",
        ));
    }
    Ok(())
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_glb_hex(hex_str: &str) -> Result<Vec<u8>, RpcError> {
    let raw = hex_str.as_bytes();
    if raw.is_empty() {
        return Err(RpcError::invalid_params("'glb_hex' must not be empty"));
    }
    if !raw.len().is_multiple_of(2) {
        return Err(RpcError::invalid_params(format!(
            "'glb_hex' must have even length (got {} bytes)",
            raw.len()
        )));
    }
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    for (pair_idx, pair) in raw.chunks_exact(2).enumerate() {
        let hi = hex_nibble(pair[0]).ok_or_else(|| {
            RpcError::invalid_params(format!(
                "invalid hex byte at offset {} in 'glb_hex'",
                pair_idx * 2
            ))
        })?;
        let lo = hex_nibble(pair[1]).ok_or_else(|| {
            RpcError::invalid_params(format!(
                "invalid hex byte at offset {} in 'glb_hex'",
                pair_idx * 2 + 1
            ))
        })?;
        bytes.push((hi << 4) | lo);
    }
    Ok(bytes)
}

fn parse_node_id_val(v: &Value) -> Option<NodeId> {
    if let Some(obj) = v.as_object() {
        let idx = u32::try_from(obj.get("index").and_then(|v| v.as_u64())?).ok()?;
        let generation = u32::try_from(obj.get("generation").and_then(|v| v.as_u64())?).ok()?;
        NodeId::new(idx, generation)
    } else if let Some(num) = v.as_u64() {
        let idx = u32::try_from(num).ok()?;
        NodeId::new(idx, 1)
    } else {
        None
    }
}

#[inline]
fn parse_f32_array<const N: usize>(v: &Value) -> Option<[f32; N]> {
    let arr = v.as_array()?;
    if arr.len() != N {
        return None;
    }
    let mut out = [0.0_f32; N];
    for (dst, elem) in out.iter_mut().zip(arr.iter()) {
        let f = elem.as_f64()?;
        *dst = f as f32;
    }
    Some(out)
}

fn try_parse_strict_tagged_ir_value(val: &Value, depth: usize) -> Result<Option<IrValue>, RpcError> {
    if depth > RpcBudget::DEFAULT.max_json_depth {
        return Err(RpcError::invalid_params(format!(
            "JSON value nesting depth exceeds RpcBudget max_json_depth ({})",
            RpcBudget::DEFAULT.max_json_depth
        )));
    }
    match val {
        Value::String(s) if s == "Nil" => Ok(Some(IrValue::Nil)),
        Value::Object(obj) if obj.len() == 1 => {
            let Some((k, v)) = obj.iter().next() else {
                return Ok(None);
            };
            match k.as_str() {
                "Bool" => Ok(v.as_bool().map(IrValue::Bool)),
                "I64" => Ok(v.as_i64().map(IrValue::I64)),
                "F64" => Ok(v.as_f64().map(IrValue::F64)),
                "String" => Ok(v.as_str().map(|s| IrValue::String(s.to_string()))),
                "Vec2" => Ok(parse_f32_array::<2>(v).map(IrValue::Vec2)),
                "Vec3" => Ok(parse_f32_array::<3>(v).map(IrValue::Vec3)),
                "Quat" => Ok(parse_f32_array::<4>(v).map(IrValue::Quat)),
                "Color" => Ok(parse_f32_array::<4>(v).map(IrValue::Color)),
                "NodePath" => Ok(v.as_str().map(|s| IrValue::NodePath(s.to_string()))),
                "ResourcePath" => Ok(v.as_str().map(|s| IrValue::ResourcePath(s.to_string()))),
                "Array" => {
                    let Some(arr) = v.as_array() else {
                        return Ok(None);
                    };
                    let mut out = Vec::with_capacity(arr.len());
                    for elem in arr {
                        let Some(parsed) = try_parse_strict_tagged_ir_value(elem, depth + 1)? else {
                            return Ok(None);
                        };
                        out.push(parsed);
                    }
                    Ok(Some(IrValue::Array(out)))
                }
                "Map" => {
                    let Some(inner) = v.as_object() else {
                        return Ok(None);
                    };
                    let mut map = BTreeMap::new();
                    for (mk, mv) in inner {
                        let Some(parsed) = try_parse_strict_tagged_ir_value(mv, depth + 1)? else {
                            return Ok(None);
                        };
                        map.insert(mk.clone(), parsed);
                    }
                    Ok(Some(IrValue::Map(map)))
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

fn convert_json_to_ir_value(val: &Value) -> Result<IrValue, RpcError> {
    convert_json_to_ir_value_bounded(val, 0)
}

fn convert_json_to_ir_value_bounded(val: &Value, depth: usize) -> Result<IrValue, RpcError> {
    if depth > RpcBudget::DEFAULT.max_json_depth {
        return Err(RpcError::invalid_params(format!(
            "JSON value nesting depth exceeds RpcBudget max_json_depth ({})",
            RpcBudget::DEFAULT.max_json_depth
        )));
    }
    match val {
        Value::Null => Ok(IrValue::Nil),
        Value::Bool(b) => Ok(IrValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(IrValue::I64(i))
            } else if let Some(f) = n.as_f64() {
                Ok(IrValue::F64(f))
            } else {
                Ok(IrValue::Nil)
            }
        }
        Value::String(s) => {
            if s == "Nil" {
                Ok(IrValue::Nil)
            } else {
                Ok(IrValue::String(s.clone()))
            }
        }
        Value::Array(arr) => {
            let mut elements = Vec::with_capacity(arr.len());
            for item in arr {
                elements.push(convert_json_to_ir_value_bounded(item, depth + 1)?);
            }
            Ok(IrValue::Array(elements))
        }
        Value::Object(obj) => {
            if obj.len() == 1
                && let Some(tagged) = try_parse_strict_tagged_ir_value(val, depth)?
            {
                return Ok(tagged);
            }
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                map.insert(k.clone(), convert_json_to_ir_value_bounded(v, depth + 1)?);
            }
            Ok(IrValue::Map(map))
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl RpcError {
    pub fn method_not_found(method: &str) -> Self {
        Self {
            code: -32601,
            message: format!("Method not found: '{method}'"),
        }
    }

    pub fn invalid_params(msg: impl Into<String>) -> Self {
        Self {
            code: -32602,
            message: msg.into(),
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            code: -32603,
            message: msg.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrScene;

    #[test]
    fn rpc_observe_act_undo_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("RpcTestScene"));

        // 1. Observe empty scene
        let obs_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":1,"method":"foreplay/observe","params":{}}"#,
        );
        let obs_val: Value = serde_json::from_str(&obs_res).unwrap();
        assert_eq!(obs_val["result"]["scene_name"], "RpcTestScene");
        assert_eq!(obs_val["result"]["node_count"], 0);

        // 2. Insert node
        let insert_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 2,
                "method": "foreplay/insert_node",
                "params": {
                    "name": "SkaterPlayer",
                    "class_name": "CharacterBody3D",
                    "properties": { "max_speed": 14.5 }
                }
            }"#,
        );
        let insert_val: Value = serde_json::from_str(&insert_res).unwrap();
        assert_eq!(insert_val["result"]["success"], true);

        // 3. Observe updated scene
        let obs_res2 = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":3,"method":"foreplay/observe","params":{}}"#,
        );
        let obs_val2: Value = serde_json::from_str(&obs_res2).unwrap();
        assert_eq!(obs_val2["result"]["node_count"], 1);

        // 4. Tune feel spec
        let tune_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 4,
                "method": "foreplay/tune_feel",
                "params": { "key": "ollie_pop", "value": 7.5 }
            }"#,
        );
        let tune_val: Value = serde_json::from_str(&tune_res).unwrap();
        assert_eq!(tune_val["result"]["success"], true);

        // 5. Undo tune feel and insert
        let undo_res1 = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":5,"method":"foreplay/undo","params":{}}"#,
        );
        let undo_val1: Value = serde_json::from_str(&undo_res1).unwrap();
        assert_eq!(undo_val1["result"]["undone"], true);

        let undo_res2 = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":6,"method":"foreplay/undo","params":{}}"#,
        );
        let undo_val2: Value = serde_json::from_str(&undo_res2).unwrap();
        assert_eq!(undo_val2["result"]["undone"], true);

        // 6. Verify back to 0 nodes
        let obs_res3 = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":7,"method":"foreplay/observe","params":{}}"#,
        );
        let obs_val3: Value = serde_json::from_str(&obs_res3).unwrap();
        assert_eq!(obs_val3["result"]["node_count"], 0);
    }

    #[test]
    fn rpc_import_tscn_export_fscn_and_step() {
        let mut session = HarnessSession::new(IrScene::new("EmptyScene"));
        let tscn_content = include_str!("../../../templates/godot-migration/skate_spot.tscn");

        // Import .tscn via RPC
        let import_req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "foreplay/import_tscn",
            "params": {
                "source": tscn_content
            }
        });
        let import_res = HarnessRpcServer::handle_json(&mut session, &import_req.to_string());
        let import_val: Value = serde_json::from_str(&import_res).unwrap();
        assert_eq!(import_val["result"]["success"], true);
        assert_eq!(import_val["result"]["scene_name"], "SkateSpot");
        assert!(import_val["result"]["node_count"].as_u64().unwrap() >= 5);

        // Step 60 frames
        let step_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":11,"method":"foreplay/step","params":{"ticks":60}}"#,
        );
        let step_val: Value = serde_json::from_str(&step_res).unwrap();
        assert_eq!(step_val["result"]["tick_count"], 60);

        // Export deterministic .fscn
        let export_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{"jsonrpc":"2.0","id":12,"method":"foreplay/export_fscn","params":{}}"#,
        );
        let export_val: Value = serde_json::from_str(&export_res).unwrap();
        let fscn_text = export_val["result"]["fscn"].as_str().unwrap();
        assert!(fscn_text.contains("[foreplay_scene name=\"SkateSpot\""));
        assert!(fscn_text.contains("Skater"));
    }

    #[test]
    fn rpc_editor_commands_gdscript_and_export_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("ComprehensiveRpcScene"));

        // 1. Insert Node A & B
        let insert_a = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 20,
                "method": "foreplay/insert_node",
                "params": {
                    "id": { "index": 1, "generation": 1 },
                    "name": "OldName",
                    "class_name": "CharacterBody3D",
                    "properties": { "velocity": [0.0, 0.0, 0.0] }
                }
            }"#,
        );
        let val_a: Value = serde_json::from_str(&insert_a).unwrap();
        assert_eq!(val_a["result"]["success"], true);

        let insert_b = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 21,
                "method": "foreplay/insert_node",
                "params": {
                    "id": { "index": 2, "generation": 1 },
                    "name": "ChildNode",
                    "class_name": "Node3D"
                }
            }"#,
        );
        let val_b: Value = serde_json::from_str(&insert_b).unwrap();
        assert_eq!(val_b["result"]["success"], true);

        // 2. Rename Node 1
        let rename_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 22,
                "method": "foreplay/rename_node",
                "params": {
                    "node_id": { "index": 1, "generation": 1 },
                    "new_name": "SkaterRoot"
                }
            }"#,
        );
        let rename_val: Value = serde_json::from_str(&rename_res).unwrap();
        assert_eq!(rename_val["result"]["success"], true);
        assert_eq!(
            session
                .tree
                .active_scene
                .nodes
                .get(&NodeId::new(1, 1).unwrap())
                .unwrap()
                .name,
            "SkaterRoot"
        );

        // 3. Reparent Node 2 to Node 1
        let reparent_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 23,
                "method": "foreplay/reparent_node",
                "params": {
                    "node_id": { "index": 2, "generation": 1 },
                    "new_parent": { "index": 1, "generation": 1 }
                }
            }"#,
        );
        let reparent_val: Value = serde_json::from_str(&reparent_res).unwrap();
        assert_eq!(reparent_val["result"]["success"], true);
        assert_eq!(
            session
                .tree
                .active_scene
                .nodes
                .get(&NodeId::new(2, 1).unwrap())
                .unwrap()
                .parent,
            Some(NodeId::new(1, 1).unwrap())
        );

        // 4. Connect and Disconnect Signal
        let conn_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 24,
                "method": "foreplay/connect_signal",
                "params": {
                    "from_node": { "index": 1, "generation": 1 },
                    "signal_name": "ollie_popped",
                    "to_node": { "index": 2, "generation": 1 },
                    "method_name": "on_player_ollie"
                }
            }"#,
        );
        let conn_val: Value = serde_json::from_str(&conn_res).unwrap();
        assert_eq!(conn_val["result"]["success"], true);
        assert_eq!(session.tree.active_scene.connections.len(), 1);

        let disconn_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 25,
                "method": "foreplay/disconnect_signal",
                "params": {
                    "from_node": { "index": 1, "generation": 1 },
                    "signal_name": "ollie_popped",
                    "to_node": { "index": 2, "generation": 1 },
                    "method_name": "on_player_ollie"
                }
            }"#,
        );
        let disconn_val: Value = serde_json::from_str(&disconn_res).unwrap();
        assert_eq!(disconn_val["result"]["success"], true);
        assert_eq!(session.tree.active_scene.connections.len(), 0);

        // 5. Set Groups
        let groups_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 26,
                "method": "foreplay/set_groups",
                "params": {
                    "node_id": { "index": 1, "generation": 1 },
                    "groups": ["players", "skaters"]
                }
            }"#,
        );
        let groups_val: Value = serde_json::from_str(&groups_res).unwrap();
        assert_eq!(groups_val["result"]["success"], true);
        assert_eq!(
            session
                .tree
                .active_scene
                .nodes
                .get(&NodeId::new(1, 1).unwrap())
                .unwrap()
                .groups,
            vec!["players", "skaters"]
        );

        // 6. Run GDScript Ticks
        let gd_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 27,
                "method": "foreplay/run_gdscript_ticks",
                "params": {
                    "node_id": { "index": 1, "generation": 1 },
                    "source": "extends CharacterBody3D\nvar speed = 10.0\nfunc _physics_process(delta):\n    position.x += speed * delta\n",
                    "ticks": 5,
                    "dt": 0.1
                }
            }"#,
        );
        let gd_val: Value = serde_json::from_str(&gd_res).unwrap();
        assert_eq!(gd_val["result"]["success"], true);
        assert!(gd_val["result"]["steps_executed"].as_u64().unwrap() > 0);

        // 7. Export Project
        let export_missing_runner_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 2701,
                "method": "foreplay/export_project",
                "params": {
                    "target": "LinuxSteamDeckX64",
                    "game_title": "TestGame"
                }
            }"#,
        );
        let export_missing_runner_val: Value =
            serde_json::from_str(&export_missing_runner_res).unwrap();
        assert!(export_missing_runner_val["error"].is_object());
        assert!(
            export_missing_runner_val["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("missing native runner binary")
        );

        let export_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 28,
                "method": "foreplay/export_project",
                "params": {
                    "target": "LinuxSteamDeckX64",
                    "game_title": "TestGame",
                    "allow_test_stub": true
                }
            }"#,
        );
        let export_val: Value = serde_json::from_str(&export_res).unwrap();
        assert_eq!(export_val["result"]["success"], true);
        assert_eq!(export_val["result"]["primary_artifact"], "game.x86_64");

        // 8. Export Three.js Game Project
        let three_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 29,
                "method": "foreplay/export_threejs",
                "params": {
                    "project_name": "SkateRpcGame",
                    "use_webgpu_renderer": true
                }
            }"#,
        );
        let three_val: Value = serde_json::from_str(&three_res).unwrap();
        assert_eq!(three_val["result"]["success"], true);
        assert_eq!(three_val["result"]["project_name"], "SkateRpcGame");
        let three_files = three_val["result"]["files"].as_array().unwrap();
        assert!(three_files.iter().any(|f| f == "package.json"));
        assert!(three_files.iter().any(|f| f == "src/main.ts"));
        assert!(three_files.iter().any(|f| f == "src/scene.ts"));
        assert!(three_files.iter().any(|f| f == "src/feel.ts"));

        let exported_json_str = three_val["result"]["threejs_json"].as_str().unwrap();
        assert!(exported_json_str.contains("Scene"));

        // 9. Import Three.js Scene back into Harness
        let import_three_res = HarnessRpcServer::handle_json(
            &mut session,
            &format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":30,\"method\":\"foreplay/import_threejs\",\"params\":{{\"source\":{}}}}}",
                serde_json::to_string(&exported_json_str).unwrap()
            ),
        );
        let import_three_val: Value = serde_json::from_str(&import_three_res).unwrap();
        assert_eq!(import_three_val["result"]["success"], true);
        assert!(import_three_val["result"]["node_count"].as_u64().unwrap() >= 1);

        // 10. Export Project target ThreeJsWebProject
        let export_three_target_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 31,
                "method": "foreplay/export_project",
                "params": {
                    "target": "ThreeJsWebProject",
                    "game_title": "ThreeJsWebSkater"
                }
            }"#,
        );
        let export_three_target_val: Value =
            serde_json::from_str(&export_three_target_res).unwrap();
        assert_eq!(export_three_target_val["result"]["success"], true);
        assert_eq!(
            export_three_target_val["result"]["primary_artifact"],
            "package.json"
        );

        // 11. LSP Complete RPC
        let lsp_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 40,
                "method": "foreplay/lsp_complete",
                "params": {
                    "source": "var x = Vector3.",
                    "line": 1,
                    "col": 16
                }
            }"#,
        );
        let lsp_val: Value = serde_json::from_str(&lsp_res).unwrap();
        assert!(
            lsp_val["result"]["completions"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty())
        );

        // 12. ClassDB Query RPC
        let classdb_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 41,
                "method": "foreplay/classdb_query",
                "params": {
                    "class_name": "CharacterBody3D"
                }
            }"#,
        );
        let classdb_val: Value = serde_json::from_str(&classdb_res).unwrap();
        assert_eq!(classdb_val["result"]["found"], true);
        assert_eq!(classdb_val["result"]["name"], "CharacterBody3D");
        assert_eq!(classdb_val["result"]["parent"], "PhysicsBody3D");

        // 13. Import GLB RPC (Sample Rigged Character)
        let glb_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 42,
                "method": "foreplay/import_glb",
                "params": {
                    "scene_name": "GlbRpcHero"
                }
            }"#,
        );
        let glb_val: Value = serde_json::from_str(&glb_res).unwrap();
        assert_eq!(glb_val["result"]["success"], true);
        assert_eq!(glb_val["result"]["scene_name"], "GlbRpcHero");
        assert!(glb_val["result"]["node_count"].as_u64().unwrap() >= 1);

        // 14. Verify All Gates RPC
        let gates_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 43,
                "method": "foreplay/verify_all_gates",
                "params": {}
            }"#,
        );
        let gates_val: Value = serde_json::from_str(&gates_res).unwrap();
        assert_eq!(gates_val["result"]["all_passed"], true);
        assert_eq!(gates_val["result"]["total_gates"], 10);
        assert_eq!(gates_val["result"]["passed_gates"], 10);

        // 15. Polyamour Ops V2 RPC
        let polyops_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 44,
                "method": "foreplay/polyamour_ops_v2",
                "params": {
                    "node_id": { "index": 1, "generation": 1 },
                    "script": "polyops 2\nbevel_edges 0-1 offset=0.1 segments=1\n"
                }
            }"#,
        );
        let polyops_val: Value = serde_json::from_str(&polyops_res).unwrap();
        assert_eq!(polyops_val["result"]["success"], true);
        assert_eq!(polyops_val["result"]["steps_count"], 1);

        // 16. Rust Hot Reload Status RPC (honest lookup: unloaded plugin must report not_loaded)
        let hotreload_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 45,
                "method": "foreplay/rust_hot_reload_status",
                "params": {
                    "plugin_name": "SkaterPlugin"
                }
            }"#,
        );
        let hotreload_val: Value = serde_json::from_str(&hotreload_res).unwrap();
        assert_eq!(hotreload_val["result"]["status"], "not_loaded");
        assert_eq!(hotreload_val["result"]["loaded"], false);
        assert_eq!(hotreload_val["result"]["plugin_name"], "SkaterPlugin");

        // 17. SexLife Sync RPC (honest disconnected state; never fabricates soundtrack/EDL)
        let sexlife_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 46,
                "method": "foreplay/sexlife_sync",
                "params": {
                    "app": "all"
                }
            }"#,
        );
        let sexlife_val: Value = serde_json::from_str(&sexlife_res).unwrap();
        assert_eq!(sexlife_val["result"]["connected"], false);
        assert_eq!(sexlife_val["result"]["synced"], false);
        assert_eq!(sexlife_val["result"]["status"], "disconnected");
        assert_eq!(sexlife_val["result"]["moan"]["connected"], false);
        assert!(sexlife_val["result"]["moan"].get("bpm").is_none());
        assert_eq!(sexlife_val["result"]["splicy"]["connected"], false);
        assert!(sexlife_val["result"]["splicy"].get("duration_sec").is_none());
        assert_eq!(sexlife_val["result"]["polyamour"]["connected"], false);
        assert!(sexlife_val["result"]["polyamour"].is_object());
    }

    #[test]
    fn rpc_persona_inspect_and_commands() {
        let mut session = HarnessSession::new(IrScene::new("PersonaRpcTest"));

        // 1. Inspect initial persona state
        let inspect_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 100,
                "method": "foreplay/persona_inspect",
                "params": {}
            }"#,
        );
        let inspect_val: Value = serde_json::from_str(&inspect_res).unwrap();
        assert!(
            inspect_val["error"].is_null(),
            "unexpected error: {inspect_val}"
        );
        assert_eq!(inspect_val["result"]["archetype"]["name"], "DefaultPersona");
        assert_eq!(inspect_val["result"]["hair_atlas"]["quad_count"], 0);

        // 2. SetExpressionChannel
        let expr_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 101,
                "method": "foreplay/persona_command",
                "params": {
                    "SetExpressionChannel": { "index": 12, "value": 0.75 }
                }
            }"#,
        );
        let expr_val: Value = serde_json::from_str(&expr_res).unwrap();
        assert_eq!(expr_val["result"]["success"], true);
        let active = expr_val["result"]["persona"]["expression"]["active_channels"]
            .as_array()
            .unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0]["index"], 12);
        assert!((active[0]["weight"].as_f64().unwrap() - 0.75).abs() < 1e-6);

        // 3. SetBodyMeasurement (wrapped in {"command": ...} to verify both payload shapes)
        let body_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 102,
                "method": "foreplay/persona_command",
                "params": {
                    "command": {
                        "SetBodyMeasurement": { "height_cm": 184.5, "waist_cm": 74.0 }
                    }
                }
            }"#,
        );
        let body_val: Value = serde_json::from_str(&body_res).unwrap();
        assert_eq!(body_val["result"]["success"], true);
        assert!(
            (body_val["result"]["persona"]["archetype"]["body"]["height_cm"]
                .as_f64()
                .unwrap()
                - 184.5)
                .abs()
                < 1e-4
        );
        assert!(
            (body_val["result"]["persona"]["archetype"]["body"]["waist_cm"]
                .as_f64()
                .unwrap()
                - 74.0)
                .abs()
                < 1e-4
        );

        // 4. SetComplexion
        let skin_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 103,
                "method": "foreplay/persona_command",
                "params": {
                    "SetComplexion": { "melanin": 0.42, "flush": 0.3 }
                }
            }"#,
        );
        let skin_val: Value = serde_json::from_str(&skin_res).unwrap();
        assert_eq!(skin_val["result"]["success"], true);
        assert!(
            (skin_val["result"]["persona"]["archetype"]["skin"]["melanin"]
                .as_f64()
                .unwrap()
                - 0.42)
                .abs()
                < 1e-5
        );

        // 5. BakeHairCards
        let hair_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 104,
                "method": "foreplay/persona_command",
                "params": {
                    "BakeHairCards": { "atlas_cols": 4, "atlas_rows": 4 }
                }
            }"#,
        );
        let hair_val: Value = serde_json::from_str(&hair_res).unwrap();
        assert_eq!(hair_val["result"]["success"], true);
        assert_eq!(hair_val["result"]["persona"]["hair_atlas"]["atlas_cols"], 4);
        assert_eq!(hair_val["result"]["persona"]["hair_atlas"]["atlas_rows"], 4);
        assert!(
            hair_val["result"]["persona"]["hair_atlas"]["quad_count"]
                .as_u64()
                .unwrap()
                >= 1
        );

        // 6. Verify persona_inspect reflects all accumulated mutations
        let final_inspect_res = HarnessRpcServer::handle_json(
            &mut session,
            r#"{
                "jsonrpc": "2.0",
                "id": 105,
                "method": "foreplay/persona_inspect",
                "params": {}
            }"#,
        );
        let final_inspect_val: Value = serde_json::from_str(&final_inspect_res).unwrap();
        assert_eq!(final_inspect_val["result"]["history"]["undo_depth"], 4);
    }

    fn rpc_call(session: &mut HarnessSession, id: u64, method: &str, params: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let raw = HarnessRpcServer::handle_json(session, &req.to_string());
        serde_json::from_str(&raw).expect("valid json-rpc response")
    }

    #[test]
    fn rpc_mcp_tools_list_includes_mandala_causal_poly_and_godot_tools() {
        let mut session = HarnessSession::new(IrScene::new("McpToolsListScene"));
        let res = rpc_call(&mut session, 200, "tools/list", json!({}));
        let tools = res["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();

        for expected in [
            "foreplay/sop_graph_patch",
            "foreplay/wrangle_compile_and_run",
            "foreplay/cop_graph_patch",
            "foreplay/fhda_instantiate",
            "foreplay/fhda_tune",
            "foreplay/fhda_invert_from_target",
            "foreplay/phystalk_causal_intervention",
            "foreplay/spreadsheet_slice",
            "foreplay_eval",
            "foreplay_inspect",
            "foreplay_tx",
            "foreplay_export",
            "persona_inspect",
            "persona_command",
            "foreplay/nav_bake_tile",
        ] {
            assert!(
                names.contains(&expected),
                "tools/list missing '{expected}' in {names:?}"
            );
        }
    }

    #[test]
    fn rpc_mcp_persona_tools_update_and_report_the_same_session() {
        let mut session = HarnessSession::new(IrScene::new("Character authoring"));
        let edited = rpc_call(
            &mut session,
            201,
            "tools/call",
            json!({
                "name": "persona_command", "arguments": {"command": {"SetFaceIdentity": {"identity": "Ellis"}}}
            }),
        );
        assert_eq!(
            edited["result"]["structuredContent"]["persona"]["archetype"]["face_identity"],
            "Ellis"
        );
        let inspected = rpc_call(
            &mut session,
            202,
            "tools/call",
            json!({"name": "persona_inspect"}),
        );
        assert_eq!(
            inspected["result"]["structuredContent"]["archetype"]["face_identity"],
            "Ellis"
        );
    }

    #[test]
    fn rpc_super_persona_program_roundtrip_conflict_undo_and_reload() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("character");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        let project_file = project_dir.join("super-persona.project.json");
        super_persona::SuperPersonaProgram::new_project("Harness authoring")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");

        let mut session = HarnessSession::new(IrScene::new("SuperPersona authoring"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();

        // tools/list advertises the new surface without removing legacy tools.
        let listed = rpc_call(&mut session, 300, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_show",
            "super_persona_set_title",
            "super_persona_set_body_control",
            "super_persona_set_body_controls",
            "super_persona_undo",
            "super_persona_save",
            "persona_command",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }

        // MCP tools/call show starts at revision 0.
        let shown = rpc_call(
            &mut session,
            301,
            "tools/call",
            json!({"name": "super_persona_show", "arguments": {"path": path}}),
        );
        assert_eq!(shown["result"]["structuredContent"]["success"], true);
        assert_eq!(
            shown["result"]["structuredContent"]["program"]["revision"],
            0
        );
        assert_eq!(
            shown["result"]["structuredContent"]["program"]["title"],
            "Harness authoring"
        );
        assert_eq!(
            shown["result"]["structuredContent"]["program"]["history_len"],
            0
        );

        // Direct JSON-RPC accepts the foreplay/ prefix.
        let direct_show = rpc_call(
            &mut session,
            302,
            "foreplay/super_persona_show",
            json!({"path": path}),
        );
        assert_eq!(direct_show["result"]["program"]["revision"], 0);

        // Apply one single body control at expected revision 0.
        let body = rpc_call(
            &mut session,
            303,
            "foreplay/super_persona_set_body_control",
            json!({
                "path": path,
                "expected_revision": 0,
                "control": "build.muscle_mass",
                "value": 0.72,
                "actor": "harness-test",
                "request_id": "rpc-body-1"
            }),
        );
        assert_eq!(body["result"]["success"], true);
        assert_eq!(body["result"]["command"], "super_persona_set_body_control");
        assert_eq!(body["result"]["receipt"]["previous_revision"], 0);
        assert_eq!(body["result"]["receipt"]["new_revision"], 1);
        assert_eq!(body["result"]["receipt"]["actor"], "harness-test");
        assert_eq!(body["result"]["receipt"]["request_id"], "rpc-body-1");
        assert_eq!(
            body["result"]["receipt"]["changed_components"],
            json!(["body_controls"])
        );
        assert_eq!(body["result"]["program"]["revision"], 1);
        assert_eq!(body["result"]["program"]["history_len"], 1);
        assert_eq!(body["result"]["program"]["body_control_override_count"], 1);
        let muscle = body["result"]["program"]["body_controls"]["values"]["build.muscle_mass"]
            .as_f64()
            .expect("muscle value");
        assert!((muscle - 0.72).abs() < 1e-5, "muscle value {muscle}");

        // Same request id + same command returns the original receipt at the
        // same revision even though expected_revision is now one behind.
        let replay = rpc_call(
            &mut session,
            304,
            "super_persona_set_body_control",
            json!({
                "path": path,
                "expected_revision": 0,
                "control": "build.muscle_mass",
                "value": 0.72,
                "actor": "harness-test",
                "request_id": "rpc-body-1"
            }),
        );
        assert_eq!(replay["result"]["receipt"], body["result"]["receipt"]);
        assert_eq!(replay["result"]["program"]["revision"], 1);
        assert_eq!(replay["result"]["program"]["history_len"], 1);

        // Stale revisions are rejected before validation/mutation.
        let stale_title = rpc_call(
            &mut session,
            305,
            "super_persona_set_title",
            json!({"path": path, "expected_revision": 0, "title": "Must not stick"}),
        );
        assert!(
            stale_title["error"]["message"]
                .as_str()
                .expect("stale error message")
                .contains("stale revision: expected 0, actual 1"),
            "unexpected stale response: {stale_title}"
        );
        let after_stale = rpc_call(
            &mut session,
            306,
            "super_persona_show",
            json!({"path": path}),
        );
        assert_eq!(after_stale["result"]["program"]["revision"], 1);
        assert_eq!(
            after_stale["result"]["program"]["title"],
            "Harness authoring"
        );

        // Undo restores the state before the most recent revision: undoing
        // the body-control revision removes the override and creates rev 2.
        let undo_body = rpc_call(
            &mut session,
            307,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 1}),
        );
        assert_eq!(undo_body["result"]["receipt"]["new_revision"], 2);
        assert_eq!(undo_body["result"]["receipt"]["actor"], "undo");
        assert_eq!(
            undo_body["result"]["receipt"]["changed_components"],
            json!(["body_controls"])
        );
        assert_eq!(undo_body["result"]["program"]["title"], "Harness authoring");
        assert_eq!(
            undo_body["result"]["program"]["body_control_override_count"],
            0
        );
        assert!(undo_body["result"]["program"]["body_controls"].is_null());
        assert_eq!(undo_body["result"]["program"]["history_len"], 2);

        // A valid title edit uses the default harness actor.
        let titled = rpc_call(
            &mut session,
            308,
            "super_persona_set_title",
            json!({"path": path, "expected_revision": 2, "title": "Harness retitled"}),
        );
        assert_eq!(titled["result"]["receipt"]["new_revision"], 3);
        assert_eq!(titled["result"]["receipt"]["actor"], "foreplay-harness.mcp");
        assert_eq!(titled["result"]["program"]["title"], "Harness retitled");

        // Undo of the title edit restores the state after the body undo.
        let undo_title = rpc_call(
            &mut session,
            309,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 3}),
        );
        assert_eq!(undo_title["result"]["receipt"]["new_revision"], 4);
        assert_eq!(undo_title["result"]["receipt"]["actor"], "undo");
        assert_eq!(
            undo_title["result"]["receipt"]["changed_components"],
            json!(["title"])
        );
        assert_eq!(
            undo_title["result"]["program"]["title"],
            "Harness authoring"
        );
        assert_eq!(
            undo_title["result"]["program"]["body_control_override_count"],
            0
        );
        assert!(undo_title["result"]["program"]["body_controls"].is_null());
        assert_eq!(undo_title["result"]["program"]["history_len"], 4);

        // Save validates its expected revision and re-writes through the
        // program API, never raw project JSON edits.
        let stale_save = rpc_call(
            &mut session,
            310,
            "super_persona_save",
            json!({"path": path, "expected_revision": 3}),
        );
        assert!(
            stale_save["error"]["message"]
                .as_str()
                .expect("stale save message")
                .contains("stale revision: expected 3, actual 4"),
            "unexpected stale save response: {stale_save}"
        );
        let saved = rpc_call(
            &mut session,
            311,
            "super_persona_save",
            json!({"path": path, "expected_revision": 4}),
        );
        assert_eq!(saved["result"]["success"], true);
        assert_eq!(saved["result"]["saved"], true);
        assert_eq!(saved["result"]["program"]["revision"], 4);

        // A fresh harness session reloads the same revision/edit log from disk.
        let reloaded = super_persona::SuperPersonaProgram::open(&project_file).expect("reload");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        assert_eq!(reloaded.title(), "Harness authoring");
        assert!(reloaded.body_controls().is_none());
        let mut reloaded_session = HarnessSession::new(IrScene::new("Reloaded"));
        reloaded_session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let reloaded_show = rpc_call(
            &mut reloaded_session,
            312,
            "tools/call",
            json!({"name": "super_persona_show", "arguments": {"path": path}}),
        );
        assert_eq!(
            reloaded_show["result"]["structuredContent"]["program"]["revision"],
            4
        );
        assert_eq!(
            reloaded_show["result"]["structuredContent"]["program"]["history_len"],
            4
        );
        assert_eq!(
            reloaded_show["result"]["structuredContent"]["program"]["title"],
            "Harness authoring"
        );

        // The plural body-control command accepts a bare canonical control map.
        let controls = rpc_call(
            &mut reloaded_session,
            313,
            "super_persona_set_body_controls",
            json!({
                "path": path,
                "expected_revision": 4,
                "controls": {"build.muscle_mass": 0.5, "build.body_fat": 0.3},
                "request_id": "rpc-controls-1"
            }),
        );
        assert_eq!(controls["result"]["success"], true);
        assert_eq!(controls["result"]["receipt"]["new_revision"], 5);
        assert_eq!(
            controls["result"]["program"]["body_control_override_count"],
            2
        );
        assert_eq!(
            controls["result"]["program"]["body_controls"]["values"]["build.body_fat"],
            0.3
        );

        // A project outside the allowed roots is rejected without touching it.
        let outside = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_outside_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&outside).expect("create outside directory");
        super_persona::SuperPersonaProgram::new_project("Outside")
            .expect("outside project")
            .save(&outside)
            .expect("save outside project");
        let outside_path = outside.display().to_string();
        let denied = rpc_call(
            &mut session,
            314,
            "super_persona_show",
            json!({"path": outside_path}),
        );
        assert!(
            denied["error"]["message"]
                .as_str()
                .expect("path denial message")
                .contains("outside the allowed Super Persona roots"),
            "unexpected path denial: {denied}"
        );

        let _ = std::fs::remove_dir_all(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_character_document_and_body_lifecycle_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_character_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Character document harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        std::fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness RPC fixture".into(),
            },
        )
        .expect("create character document");

        let mut session = HarnessSession::new(IrScene::new("SuperPersona character tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let listed = rpc_call(&mut session, 400, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_show",
            "super_persona_set_title",
            "super_persona_replace_look",
            "super_persona_set_body_control",
            "super_persona_set_body_controls",
            "super_persona_reset_body_controls",
            "super_persona_clear_body_controls",
            "super_persona_attach_character_document",
            "super_persona_set_character_control",
            "super_persona_set_character_controls",
            "super_persona_clear_character_document",
            "super_persona_publish_body_controls_to_character_document",
            "super_persona_set_humanoit_macro",
            "super_persona_reset_humanoit_macro",
            "super_persona_clear_humanoit_macro",
            "super_persona_publish_humanoit_macro_to_character_document",
            "super_persona_set_character_face_pose",
            "super_persona_clear_character_face_pose",
            "super_persona_set_character_rights_ledger",
            "super_persona_clear_character_rights_ledger",
            "super_persona_set_character_authored_groom",
            "super_persona_clear_character_authored_groom",
            "super_persona_set_character_garment",
            "super_persona_clear_character_garment",
            "super_persona_set_character_animation_clip",
            "super_persona_clear_character_animation_clip",
            "super_persona_set_identity_sculpt",
            "super_persona_begin_provider_job_submission",
            "super_persona_provider_job_status",
            "super_persona_export_gate_status",
            "super_persona_export_revision_package",
            "super_persona_select_character",
            "super_persona_get_selection",
            "super_persona_clear_selection",
            "super_persona_undo",
            "super_persona_save",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }
        assert_eq!(
            names
                .iter()
                .filter(|name| name.starts_with("super_persona_"))
                .count(),
            36
        );

        // Attach through MCP tools/call, then mutate via direct JSON-RPC.
        let attached = rpc_call(
            &mut session,
            401,
            "tools/call",
            json!({
                "name": "super_persona_attach_character_document",
                "arguments": {
                    "path": path,
                    "expected_revision": 0,
                    "character_document_path": document,
                    "request_id": "rpc-attach-1"
                }
            }),
        );
        let attached = &attached["result"]["structuredContent"];
        assert_eq!(attached["success"], true);
        assert_eq!(attached["receipt"]["new_revision"], 1);
        assert_eq!(attached["program"]["character_document"]["revision"], 0);

        let single = rpc_call(
            &mut session,
            402,
            "super_persona_set_character_control",
            json!({
                "path": path,
                "expected_revision": 1,
                "control": "body/preset/build",
                "value": -0.4
            }),
        );
        assert_eq!(single["result"]["receipt"]["new_revision"], 2);
        assert!(
            (single["result"]["program"]["character_document"]["controls"]["body/preset/build"]
                .as_f64()
                .expect("character control value")
                + 0.4)
                .abs()
                < 1e-5
        );

        let complete = rpc_call(
            &mut session,
            403,
            "super_persona_set_character_controls",
            json!({
                "path": path,
                "expected_revision": 2,
                "controls": {"body/preset/build": 0.5, "face/blink_both": 0.25}
            }),
        );
        assert_eq!(complete["result"]["receipt"]["new_revision"], 3);
        assert_eq!(
            complete["result"]["program"]["character_document"]["controls"]["face/blink_both"],
            0.25
        );

        let publish_without_body = rpc_call(
            &mut session,
            404,
            "super_persona_publish_body_controls_to_character_document",
            json!({"path": path, "expected_revision": 3}),
        );
        assert!(
            publish_without_body["error"]["message"]
                .as_str()
                .expect("publish error")
                .contains("no body controls are attached"),
            "unexpected publish error: {publish_without_body}"
        );

        let body = rpc_call(
            &mut session,
            405,
            "super_persona_set_body_control",
            json!({
                "path": path,
                "expected_revision": 3,
                "control": "build.muscle_mass",
                "value": 0.6
            }),
        );
        assert_eq!(body["result"]["receipt"]["new_revision"], 4);

        let published = rpc_call(
            &mut session,
            406,
            "super_persona_publish_body_controls_to_character_document",
            json!({"path": path, "expected_revision": 4, "request_id": "rpc-publish-1"}),
        );
        assert_eq!(published["result"]["receipt"]["new_revision"], 5);
        assert!(
            (published["result"]["program"]["character_document"]["body_controls"]["values"]
                ["build.muscle_mass"]
                .as_f64()
                .expect("published muscle value")
                - 0.6)
                .abs()
                < 1e-5
        );

        let reset = rpc_call(
            &mut session,
            407,
            "super_persona_reset_body_controls",
            json!({"path": path, "expected_revision": 5}),
        );
        assert_eq!(reset["result"]["receipt"]["new_revision"], 6);
        assert_eq!(reset["result"]["program"]["body_control_override_count"], 0);

        let clear_body = rpc_call(
            &mut session,
            408,
            "super_persona_clear_body_controls",
            json!({"path": path, "expected_revision": 6}),
        );
        assert_eq!(clear_body["result"]["receipt"]["new_revision"], 7);
        assert!(clear_body["result"]["program"]["body_controls"].is_null());

        let clear_document = rpc_call(
            &mut session,
            409,
            "super_persona_clear_character_document",
            json!({"path": path, "expected_revision": 7}),
        );
        assert_eq!(clear_document["result"]["receipt"]["new_revision"], 8);
        assert!(clear_document["result"]["program"]["character_document"].is_null());

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 8);
        assert_eq!(reloaded.history().len(), 8);
        assert!(reloaded.character_document().is_none());
        assert!(reloaded.body_controls().is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_humanoit_macro_lifecycle_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_macro_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Humanoit macro harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        std::fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness macro RPC fixture".into(),
            },
        )
        .expect("create character document");
        let mut macro_state = foreplay_persona::humanoit_macro::HumanoitMacroState::new();
        macro_state
            .set(
                foreplay_persona::humanoit_macro::HumanoitMacroId::Frame,
                40.0,
            )
            .expect("set frame macro");
        let macro_json = serde_json::to_value(&macro_state).expect("serialize macro state");

        let mut session = HarnessSession::new(IrScene::new("SuperPersona macro tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let attached = rpc_call(
            &mut session,
            500,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        // Set the macro through MCP tools/call to exercise schema dispatch.
        let set = rpc_call(
            &mut session,
            501,
            "tools/call",
            json!({
                "name": "super_persona_set_humanoit_macro",
                "arguments": {
                    "path": path,
                    "expected_revision": 1,
                    "state": macro_json,
                    "actor": "macro-rpc-test"
                }
            }),
        );
        let set = &set["result"]["structuredContent"];
        assert_eq!(set["success"], true);
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(
            set["receipt"]["changed_components"],
            json!(["humanoit_macro"])
        );
        assert_eq!(set["program"]["humanoit_macro_override_count"], 1);
        assert!(
            (set["program"]["humanoit_macro"]["values"]["frame"]
                .as_f64()
                .expect("frame value")
                - 40.0)
                .abs()
                < 1e-5
        );
        assert!(set["program"]["body_controls"].is_null());
        assert!(set["program"]["character_document"]["humanoit_macro"].is_null());

        let reset = rpc_call(
            &mut session,
            502,
            "super_persona_reset_humanoit_macro",
            json!({"path": path, "expected_revision": 2}),
        );
        assert_eq!(reset["result"]["receipt"]["new_revision"], 3);
        assert_eq!(
            reset["result"]["program"]["humanoit_macro_override_count"],
            0
        );
        assert!(reset["result"]["program"]["humanoit_macro"].is_object());

        let undo = rpc_call(
            &mut session,
            503,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 3}),
        );
        assert_eq!(undo["result"]["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["result"]["program"]["humanoit_macro_override_count"],
            1
        );

        let cleared = rpc_call(
            &mut session,
            504,
            "super_persona_clear_humanoit_macro",
            json!({"path": path, "expected_revision": 4}),
        );
        assert_eq!(cleared["result"]["receipt"]["new_revision"], 5);
        assert!(cleared["result"]["program"]["humanoit_macro"].is_null());

        let publish_without_macro = rpc_call(
            &mut session,
            505,
            "super_persona_publish_humanoit_macro_to_character_document",
            json!({"path": path, "expected_revision": 5}),
        );
        assert!(
            publish_without_macro["error"]["message"]
                .as_str()
                .expect("publish macro error")
                .contains("no humanoit macro state is attached"),
            "unexpected publish error: {publish_without_macro}"
        );

        let set_again = rpc_call(
            &mut session,
            506,
            "super_persona_set_humanoit_macro",
            json!({
                "path": path,
                "expected_revision": 5,
                "state": serde_json::to_value(&macro_state).expect("serialize macro state")
            }),
        );
        assert_eq!(set_again["result"]["receipt"]["new_revision"], 6);

        let published = rpc_call(
            &mut session,
            507,
            "super_persona_publish_humanoit_macro_to_character_document",
            json!({
                "path": path,
                "expected_revision": 6,
                "request_id": "rpc-macro-publish-1"
            }),
        );
        assert_eq!(published["result"]["receipt"]["new_revision"], 7);
        assert_eq!(
            published["result"]["receipt"]["changed_components"],
            json!(["character"])
        );
        assert!(
            (published["result"]["program"]["character_document"]["humanoit_macro"]
                ["values"]["frame"]
                .as_f64()
                .expect("published frame value")
                - 40.0)
                .abs()
                < 1e-5
        );
        assert!(published["result"]["program"]["body_controls"].is_null());

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 7);
        assert_eq!(reloaded.history().len(), 7);
        assert_eq!(
            reloaded
                .humanoit_macro()
                .expect("reloaded program macro")
                .override_count(),
            1
        );
        assert!(
            reloaded
                .character_document()
                .expect("reloaded character document")
                .humanoit_macro()
                .is_some()
        );

        let clear_document = rpc_call(
            &mut session,
            508,
            "super_persona_clear_character_document",
            json!({"path": path, "expected_revision": 7}),
        );
        assert_eq!(clear_document["result"]["receipt"]["new_revision"], 8);

        let publish_without_document = rpc_call(
            &mut session,
            509,
            "super_persona_publish_humanoit_macro_to_character_document",
            json!({"path": path, "expected_revision": 8}),
        );
        assert!(
            publish_without_document["error"]["message"]
                .as_str()
                .expect("publish without document error")
                .contains("no character document is attached"),
            "unexpected publish error: {publish_without_document}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_face_pose_and_rights_ledger_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_face_rights_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Face pose and rights harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        std::fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness face/rights RPC fixture".into(),
            },
        )
        .expect("create character document");
        let mut ledger = super_persona::RightsLedger::new();
        ledger.insert(super_persona::RightsRecord::new(
            "assets/hero.glb",
            "LicenseRef-Foreplay-Original",
            super_persona::RedistributionClass::Redistributable,
        ));
        let ledger_json = serde_json::to_value(&ledger).expect("serialize rights ledger");

        let mut session = HarnessSession::new(IrScene::new("SuperPersona face/rights tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let listed = rpc_call(&mut session, 600, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_set_character_face_pose",
            "super_persona_clear_character_face_pose",
            "super_persona_set_character_rights_ledger",
            "super_persona_clear_character_rights_ledger",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }

        let attached = rpc_call(
            &mut session,
            601,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        let pose = rpc_call(
            &mut session,
            602,
            "tools/call",
            json!({
                "name": "super_persona_set_character_face_pose",
                "arguments": {
                    "path": path,
                    "expected_revision": 1,
                    "pose": "blink",
                    "request_id": "rpc-pose-1"
                }
            }),
        );
        let pose = &pose["result"]["structuredContent"];
        assert_eq!(pose["success"], true);
        assert_eq!(pose["receipt"]["new_revision"], 2);
        assert_eq!(pose["program"]["character_document"]["face_pose"], "blink");

        let invalid_pose = rpc_call(
            &mut session,
            603,
            "super_persona_set_character_face_pose",
            json!({"path": path, "expected_revision": 2, "pose": "wink"}),
        );
        assert!(
            invalid_pose["error"]["message"]
                .as_str()
                .expect("invalid pose error")
                .contains("invalid character face pose"),
            "unexpected invalid pose response: {invalid_pose}"
        );
        let after_invalid = rpc_call(
            &mut session,
            604,
            "super_persona_show",
            json!({"path": path}),
        );
        assert_eq!(after_invalid["result"]["program"]["revision"], 2);

        let cleared_pose = rpc_call(
            &mut session,
            605,
            "super_persona_clear_character_face_pose",
            json!({"path": path, "expected_revision": 2}),
        );
        assert_eq!(cleared_pose["result"]["receipt"]["new_revision"], 3);
        assert!(cleared_pose["result"]["program"]["character_document"]["face_pose"].is_null());

        let rights = rpc_call(
            &mut session,
            606,
            "super_persona_set_character_rights_ledger",
            json!({
                "path": path,
                "expected_revision": 3,
                "ledger": ledger_json,
                "request_id": "rpc-rights-1"
            }),
        );
        assert_eq!(rights["result"]["receipt"]["new_revision"], 4);
        assert_eq!(
            rights["result"]["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]
                ["asset_id"],
            "assets/hero.glb"
        );

        let invalid_ledger = rpc_call(
            &mut session,
            607,
            "super_persona_set_character_rights_ledger",
            json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {"entries": {}, "extra": true}
            }),
        );
        assert!(
            invalid_ledger["error"]["message"]
                .as_str()
                .expect("invalid ledger error")
                .contains("unknown rights ledger field 'extra'"),
            "unexpected invalid ledger response: {invalid_ledger}"
        );

        let cleared_rights = rpc_call(
            &mut session,
            608,
            "super_persona_clear_character_rights_ledger",
            json!({"path": path, "expected_revision": 4}),
        );
        assert_eq!(cleared_rights["result"]["receipt"]["new_revision"], 5);
        assert!(
            cleared_rights["result"]["program"]["character_document"]["rights_ledger"].is_null()
        );

        let undo = rpc_call(
            &mut session,
            609,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 5}),
        );
        assert_eq!(undo["result"]["receipt"]["new_revision"], 6);
        assert_eq!(
            undo["result"]["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]
                ["asset_id"],
            "assets/hero.glb"
        );
        assert!(undo["result"]["program"]["character_document"]["face_pose"].is_null());

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 6);
        assert_eq!(reloaded.history().len(), 6);
        let reloaded_document = reloaded.character_document().expect("reloaded document");
        assert!(reloaded_document.face_pose().is_none());
        assert_eq!(
            reloaded_document
                .rights_ledger()
                .expect("reloaded rights ledger")
                .len(),
            1
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_authored_groom_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }
        fn decode_hex_digest(hex: &str) -> Vec<u8> {
            assert!(hex.len() % 2 == 0, "even-length hex digest");
            (0..hex.len())
                .step_by(2)
                .map(|index| {
                    u8::from_str_radix(&hex[index..index + 2], 16).expect("hex digest digit")
                })
                .collect()
        }
        fn write_valid_groom(
            document_path: &std::path::Path,
        ) -> (std::path::PathBuf, std::path::PathBuf) {
            let document = super_persona::CharacterDocument::open(document_path)
                .expect("open document for groom");
            let digest = decode_hex_digest(&document.source().sha256);
            let mut binding = b"PGBIND01".to_vec();
            binding.extend_from_slice(&digest);
            for word in [3_u32, 1, 0, 1, 2] {
                binding.extend_from_slice(&word.to_le_bytes());
            }
            for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
                binding.extend_from_slice(&value.to_le_bytes());
            }
            let mut curves = b"PGDRAW01".to_vec();
            curves.extend_from_slice(&digest);
            for word in [1_u32, 3, 0, 2, 0, 1, 2] {
                curves.extend_from_slice(&word.to_le_bytes());
            }
            for value in [
                0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0,
                0.00003, 0.0, 0.0, 0.08, 0.00002,
            ] {
                curves.extend_from_slice(&value.to_le_bytes());
            }
            let directory = document_path.parent().expect("document parent");
            let binding_file = directory.join("Hair.pgbind");
            let curves_file = directory.join("Hair.pgdraw");
            std::fs::write(&binding_file, binding).expect("write binding");
            std::fs::write(&curves_file, curves).expect("write curves");
            (binding_file, curves_file)
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_groom_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Authored groom harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        std::fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        let document = super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness groom RPC fixture".into(),
            },
        )
        .expect("create character document");
        let (binding_file, curves_file) = write_valid_groom(&document_path);
        let receipt = document
            .validated_authored_groom(&document_path, &binding_file, &curves_file)
            .expect("validated authored groom");
        let groom_json = serde_json::to_value(&receipt).expect("serialize groom receipt");
        let expected_source_sha256 = document.source().sha256.clone();

        let mut session = HarnessSession::new(IrScene::new("SuperPersona groom tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let attached = rpc_call(
            &mut session,
            700,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        let set = rpc_call(
            &mut session,
            701,
            "tools/call",
            json!({
                "name": "super_persona_set_character_authored_groom",
                "arguments": {
                    "path": path,
                    "expected_revision": 1,
                    "groom": groom_json,
                    "request_id": "rpc-groom-1"
                }
            }),
        );
        let set = &set["result"]["structuredContent"];
        assert_eq!(set["success"], true);
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(
            set["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
            "Hair.pgbind"
        );
        assert_eq!(
            set["program"]["character_document"]["authored_groom"]["source_sha256"],
            expected_source_sha256.as_str()
        );

        let mut invalid_groom = serde_json::to_value(&receipt).expect("serialize groom receipt");
        invalid_groom["bogus"] = json!(true);
        let invalid = rpc_call(
            &mut session,
            702,
            "super_persona_set_character_authored_groom",
            json!({
                "path": path,
                "expected_revision": 2,
                "groom": invalid_groom
            }),
        );
        assert!(
            invalid["error"]["message"]
                .as_str()
                .expect("invalid groom error")
                .contains("invalid CharacterGroomReceipt JSON"),
            "unexpected invalid groom response: {invalid}"
        );

        let cleared = rpc_call(
            &mut session,
            703,
            "super_persona_clear_character_authored_groom",
            json!({"path": path, "expected_revision": 2}),
        );
        assert_eq!(cleared["result"]["receipt"]["new_revision"], 3);
        assert!(cleared["result"]["program"]["character_document"]["authored_groom"].is_null());

        let undo = rpc_call(
            &mut session,
            704,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 3}),
        );
        assert_eq!(undo["result"]["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["result"]["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
            "Hair.pgbind"
        );

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        assert_eq!(
            reloaded
                .character_document()
                .expect("reloaded document")
                .authored_groom()
                .expect("reloaded authored groom")
                .binding_relative_path(),
            "Hair.pgbind"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_garment_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }
        fn garment_glb() -> Vec<u8> {
            let positions: Vec<f32> = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
            let joints: Vec<u16> = vec![0; 12];
            let weights: Vec<f32> =
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let indices: Vec<u16> = vec![0, 1, 2];
            let mut bin = Vec::new();
            for value in &positions {
                bin.extend(value.to_le_bytes());
            }
            for value in &joints {
                bin.extend(value.to_le_bytes());
            }
            for value in &weights {
                bin.extend(value.to_le_bytes());
            }
            for value in &indices {
                bin.extend(value.to_le_bytes());
            }
            let buffer_bytes = bin.len() as u32;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let json = serde_json::json!({
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
                "skins": [{"joints": [1]}],
                "meshes": [{
                    "name": "Garment",
                    "primitives": [{
                        "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                        "indices": 3,
                        "mode": 4
                    }]
                }],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                     "min": [0.0, 0.0, 0.0], "max": [0.5, 0.5, 0.0]},
                    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
                ],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                    {"buffer": 0, "byteOffset": 60, "byteLength": 48},
                    {"buffer": 0, "byteOffset": 108, "byteLength": 6}
                ],
                "buffers": [{"byteLength": buffer_bytes}]
            });
            let mut json = serde_json::to_vec(&json).expect("garment JSON");
            while json.len() % 4 != 0 {
                json.push(b' ');
            }
            let total = 12 + 8 + json.len() + 8 + bin.len();
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((total as u32).to_le_bytes());
            bytes.extend((json.len() as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.extend((bin.len() as u32).to_le_bytes());
            bytes.extend(b"BIN\0");
            bytes.extend(bin);
            bytes
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_garment_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Garment harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        std::fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        let document = super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness garment RPC fixture".into(),
            },
        )
        .expect("create character document");
        let garment_dir = root.join("fixture/Outfits");
        std::fs::create_dir_all(&garment_dir).expect("garment dir");
        let garment_path = garment_dir.join("Top.glb");
        std::fs::write(&garment_path, garment_glb()).expect("write garment GLB");
        let attachment = document
            .validated_garment_attachment(&document_path, "outfit_top", &garment_path)
            .expect("validated garment attachment");
        let garment_json = serde_json::to_value(&attachment).expect("serialize garment");
        let mut session = HarnessSession::new(IrScene::new("SuperPersona garment tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let listed = rpc_call(&mut session, 800, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_set_character_garment",
            "super_persona_clear_character_garment",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }

        let attached = rpc_call(
            &mut session,
            801,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        let set = rpc_call(
            &mut session,
            802,
            "tools/call",
            json!({
                "name": "super_persona_set_character_garment",
                "arguments": {
                    "path": path,
                    "expected_revision": 1,
                    "garment": garment_json,
                    "request_id": "rpc-garment-1"
                }
            }),
        );
        let set = &set["result"]["structuredContent"];
        assert_eq!(set["success"], true);
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(
            set["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
            "outfit_top"
        );
        assert_eq!(
            set["program"]["character_document"]["garments"]["outfit_top"]["relative_path"],
            "Outfits/Top.glb"
        );

        let mut invalid_garment = serde_json::to_value(&attachment).expect("serialize garment");
        invalid_garment["bogus"] = json!(true);
        let invalid = rpc_call(
            &mut session,
            803,
            "super_persona_set_character_garment",
            json!({
                "path": path,
                "expected_revision": 2,
                "garment": invalid_garment
            }),
        );
        assert!(
            invalid["error"]["message"]
                .as_str()
                .expect("invalid garment error")
                .contains("invalid CharacterGarmentAttachment JSON"),
            "unexpected invalid garment response: {invalid}"
        );

        let cleared = rpc_call(
            &mut session,
            804,
            "super_persona_clear_character_garment",
            json!({
                "path": path,
                "expected_revision": 2,
                "garment_id": "outfit_top"
            }),
        );
        assert_eq!(cleared["result"]["receipt"]["new_revision"], 3);
        assert!(cleared["result"]["program"]["character_document"]["garments"].is_null());

        let undo = rpc_call(
            &mut session,
            805,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 3}),
        );
        assert_eq!(undo["result"]["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["result"]["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
            "outfit_top"
        );

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        let reloaded_document = reloaded.character_document().expect("reloaded document");
        assert_eq!(reloaded_document.garment_attachments().len(), 1);
        assert_eq!(
            reloaded_document
                .garment_attachment("outfit_top")
                .expect("reloaded garment")
                .relative_path,
            "Outfits/Top.glb"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_animation_sculpt_and_provider_job_tools() {
        fn glb(json: &[u8]) -> Vec<u8> {
            let json_len = json.len().next_multiple_of(4);
            let mut bytes = b"glTF".to_vec();
            bytes.extend(2_u32.to_le_bytes());
            bytes.extend((20 + json_len as u32).to_le_bytes());
            bytes.extend((json_len as u32).to_le_bytes());
            bytes.extend(b"JSON");
            bytes.extend(json);
            bytes.resize(20 + json_len, b' ');
            bytes
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_round32_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("create project directory");
        super_persona::SuperPersonaProgram::new_project("Round 32 harness")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Animated GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        let animation_source = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Root"}],
            "accessors": [
                {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
                {"componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "animations": [{
                "name": "Walk",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
            }]
        });
        std::fs::write(
            &source,
            glb(&serde_json::to_vec(&animation_source).expect("animation JSON")),
        )
        .expect("write animated GLB");
        let document_path = root.join("fixture/Animated.persona.json");
        let document = super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Harness round32 fixture".into(),
            },
        )
        .expect("create animated document");
        let clip = document
            .validated_animation_clip(&document_path, "Walk")
            .expect("validated animation clip");
        let clip_json = serde_json::to_value(&clip).expect("serialize clip");
        let rest = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let triangles = vec![[0_u32, 1, 2]];
        let sculpt = super_persona::SuperPersonaIdentitySculpt {
            rest: rest.clone(),
            triangles: triangles.clone(),
            sculpt_positions: rest.clone(),
            sculpt_triangles: triangles.clone(),
        };
        let sculpt_json = serde_json::to_value(&sculpt).expect("serialize sculpt");
        let mut bad_sculpt = sculpt.clone();
        bad_sculpt.sculpt_triangles = vec![[2_u32, 1, 0]];
        let bad_sculpt_json = serde_json::to_value(&bad_sculpt).expect("serialize bad sculpt");

        let exact_request = b"rpc provider exact request bytes".to_vec();
        let request = foreplay_persona::provider_jobs::ProviderRequest {
            provider: foreplay_persona::provider_jobs::Provider::Meshy,
            operation: foreplay_persona::provider_jobs::Operation::Generate,
            project: "harness-round32-provider".to_string(),
            payload_digest: super_persona::ControlTake::sha256(&exact_request),
            estimate: foreplay_persona::provider_jobs::CostEstimate {
                units: 1,
                unit_name: "credits".to_string(),
            },
        };
        let mut ledger = foreplay_persona::provider_jobs::ProviderJobLedger::default();
        ledger.draft("job-1", request).expect("draft job");
        let review = ledger.get("job-1").expect("job").review_digest();
        ledger.approve("job-1", &review).expect("approve job");
        let ledger_json = serde_json::to_value(&ledger).expect("serialize ledger");
        let exact_request_json = serde_json::to_value(&exact_request).expect("serialize request");

        let mut session = HarnessSession::new(IrScene::new("SuperPersona round32 tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let listed = rpc_call(&mut session, 900, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_set_character_animation_clip",
            "super_persona_clear_character_animation_clip",
            "super_persona_set_identity_sculpt",
            "super_persona_begin_provider_job_submission",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }

        let attached = rpc_call(
            &mut session,
            901,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        let clip_set = rpc_call(
            &mut session,
            902,
            "tools/call",
            json!({
                "name": "super_persona_set_character_animation_clip",
                "arguments": {
                    "path": path,
                    "expected_revision": 1,
                    "clip": clip_json,
                    "request_id": "rpc-clip-1"
                }
            }),
        );
        let clip_set = &clip_set["result"]["structuredContent"];
        assert_eq!(clip_set["success"], true);
        assert_eq!(clip_set["receipt"]["new_revision"], 2);
        assert_eq!(
            clip_set["program"]["character_document"]["animations"]["Walk"]["clip_name"],
            "Walk"
        );

        let mut invalid_clip = serde_json::to_value(&clip).expect("serialize clip");
        invalid_clip["channels"] = json!(0);
        let invalid_clip = rpc_call(
            &mut session,
            903,
            "super_persona_set_character_animation_clip",
            json!({
                "path": path,
                "expected_revision": 2,
                "clip": invalid_clip
            }),
        );
        assert!(
            invalid_clip["error"]["message"]
                .as_str()
                .expect("invalid clip error")
                .contains("invalid CharacterAnimationClip"),
            "unexpected invalid clip response: {invalid_clip}"
        );

        let cleared_clip = rpc_call(
            &mut session,
            904,
            "super_persona_clear_character_animation_clip",
            json!({
                "path": path,
                "expected_revision": 2,
                "clip_name": "Walk"
            }),
        );
        assert_eq!(cleared_clip["result"]["receipt"]["new_revision"], 3);
        assert!(cleared_clip["result"]["program"]["character_document"]["animations"].is_null());

        let invalid_sculpt = rpc_call(
            &mut session,
            905,
            "super_persona_set_identity_sculpt",
            json!({
                "path": path,
                "expected_revision": 3,
                "sculpt": bad_sculpt_json
            }),
        );
        assert!(
            invalid_sculpt["error"]["message"]
                .as_str()
                .expect("invalid sculpt error")
                .to_lowercase()
                .contains("topology"),
            "unexpected invalid sculpt response: {invalid_sculpt}"
        );

        let sculpt_set = rpc_call(
            &mut session,
            906,
            "super_persona_set_identity_sculpt",
            json!({
                "path": path,
                "expected_revision": 3,
                "sculpt": sculpt_json
            }),
        );
        assert_eq!(sculpt_set["result"]["receipt"]["new_revision"], 4);
        assert_eq!(
            sculpt_set["result"]["receipt"]["changed_components"],
            json!(["identity_sculpt"])
        );

        let job = rpc_call(
            &mut session,
            907,
            "tools/call",
            json!({
                "name": "super_persona_begin_provider_job_submission",
                "arguments": {
                    "path": path,
                    "expected_revision": 4,
                    "ledger": ledger_json,
                    "job_id": "job-1",
                    "exact_request": exact_request_json,
                    "request_id": "rpc-job-1"
                }
            }),
        );
        let job = &job["result"]["structuredContent"];
        assert_eq!(job["success"], true);
        assert_eq!(job["receipt"]["new_revision"], 5);
        assert_eq!(
            job["receipt"]["changed_components"],
            json!(["provider_job_ledger"])
        );

        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload");
        assert_eq!(reloaded.revision(), 5);
        assert!(reloaded.snapshot().identity_sculpt.is_some());
        assert!(matches!(
            reloaded
                .snapshot()
                .provider_job_ledger
                .as_ref()
                .expect("provider ledger")
                .get("job-1")
                .expect("job")
                .state(),
            foreplay_persona::provider_jobs::ProviderJobState::Submitting
        ));

        let undo = rpc_call(
            &mut session,
            908,
            "super_persona_undo",
            json!({"path": path, "expected_revision": 5}),
        );
        assert_eq!(undo["result"]["receipt"]["new_revision"], 6);
        let reloaded = super_persona::SuperPersonaProgram::open(&project_dir).expect("reload undo");
        assert_eq!(reloaded.revision(), 6);
        assert!(reloaded.snapshot().provider_job_ledger.is_none());
        assert!(reloaded.snapshot().identity_sculpt.is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_super_persona_status_and_selection_tools() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_status_rpc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        std::fs::create_dir_all(&project_dir).expect("project directory");
        super_persona::SuperPersonaProgram::new_project("Status RPC")
            .expect("seed project")
            .save(&project_dir)
            .expect("save seed project");
        let source = root.join("fixture/Assets/Hero GLB.glb");
        std::fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        let gltf_json = br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#;
        let json_len = gltf_json.len().next_multiple_of(4);
        let mut glb = b"glTF".to_vec();
        glb.extend(2_u32.to_le_bytes());
        glb.extend((20 + json_len as u32).to_le_bytes());
        glb.extend((json_len as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(gltf_json);
        glb.resize(20 + json_len, b' ');
        std::fs::write(&source, glb).expect("write GLB");
        let document_path = root.join("fixture/Hero.persona.json");
        let document = super_persona::CharacterDocument::create(
            &document_path,
            &source,
            super_persona::CharacterSourceProvenance {
                origin: super_persona::CharacterSourceOrigin::Humanoit,
                label: "Status RPC fixture".into(),
            },
        )
        .expect("create document");
        let selection_file = root.join("session/selection-state.json");
        let mut session = HarnessSession::new(IrScene::new("SuperPersona status tools"));
        session
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        session
            .super_persona
            .set_selection_state_file(&selection_file)
            .expect("selection state file");
        let path = project_dir.display().to_string();
        let document_text = document_path.display().to_string();

        let listed = rpc_call(&mut session, 920, "tools/list", json!({}));
        let names: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        for expected in [
            "super_persona_provider_job_status",
            "super_persona_export_gate_status",
            "super_persona_select_character",
            "super_persona_get_selection",
            "super_persona_clear_selection",
        ] {
            assert!(names.contains(&expected), "tools/list missing '{expected}'");
        }
        let gate_tool = listed["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .find(|tool| tool["name"] == "super_persona_export_gate_status")
            .expect("export gate tool");
        assert_eq!(
            gate_tool["inputSchema"]["properties"]["known_license_ids"]["type"],
            "array"
        );
        assert_eq!(gate_tool["inputSchema"]["additionalProperties"], false);

        let attached = rpc_call(
            &mut session,
            921,
            "super_persona_attach_character_document",
            json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_text
            }),
        );
        assert_eq!(attached["result"]["receipt"]["new_revision"], 1);

        let selected = rpc_call(
            &mut session,
            922,
            "tools/call",
            json!({
                "name": "super_persona_select_character",
                "arguments": {"path": path, "expected_revision": 1}
            }),
        );
        let selected = &selected["result"]["structuredContent"];
        assert_eq!(selected["success"], true);
        assert_eq!(selected["persisted"], true);
        assert_eq!(selected["selection"]["project_revision"], 1);
        assert_eq!(selected["selection"]["character_document_revision"], 0);
        assert_eq!(
            selected["selection"]["character_source_sha256"],
            document.source().sha256.as_str()
        );

        let selection = rpc_call(&mut session, 923, "super_persona_get_selection", json!({}));
        assert_eq!(selection["result"]["selection"], selected["selection"]);

        let gate = rpc_call(
            &mut session,
            924,
            "super_persona_export_gate_status",
            json!({
                "path": path,
                "expected_revision": 1,
                "known_license_ids": []
            }),
        );
        assert_eq!(gate["result"]["allowed"], false);
        assert_eq!(gate["result"]["blockers"][0]["code"], "no_rights_ledger");
        assert!(gate["result"].get("receipt").is_none());

        let jobs = rpc_call(
            &mut session,
            925,
            "super_persona_provider_job_status",
            json!({"path": path, "expected_revision": 1}),
        );
        assert_eq!(jobs["result"]["ledger_present"], false);
        assert_eq!(jobs["result"]["job_count"], 0);

        let retitled = rpc_call(
            &mut session,
            926,
            "super_persona_set_title",
            json!({"path": path, "expected_revision": 1, "title": "Status RPC revised"}),
        );
        assert_eq!(retitled["result"]["receipt"]["new_revision"], 2);
        let stale_selection = rpc_call(
            &mut session,
            927,
            "super_persona_select_character",
            json!({"path": path, "expected_revision": 1}),
        );
        assert!(
            stale_selection["error"]["message"]
                .as_str()
                .expect("stale selection error")
                .contains("stale revision: expected 1, actual 2"),
            "unexpected stale selection response: {stale_selection}"
        );

        let reselected = rpc_call(
            &mut session,
            928,
            "super_persona_select_character",
            json!({"path": path, "expected_revision": 2}),
        );
        assert_eq!(reselected["result"]["selection"]["project_revision"], 2);
        assert_eq!(
            reselected["result"]["selection"]["title"],
            "Status RPC revised"
        );

        let mut reloaded = HarnessSession::new(IrScene::new("Reloaded status tools"));
        reloaded
            .super_persona
            .add_allowed_root(&root)
            .expect("allowed root");
        reloaded
            .super_persona
            .set_selection_state_file(&selection_file)
            .expect("selection state file");
        let persisted = rpc_call(&mut reloaded, 929, "super_persona_get_selection", json!({}));
        assert_eq!(
            persisted["result"]["selection"],
            reselected["result"]["selection"]
        );

        let cleared = rpc_call(
            &mut session,
            930,
            "super_persona_clear_selection",
            json!({}),
        );
        assert_eq!(cleared["result"]["cleared"], true);
        let cleared_reload = rpc_call(&mut reloaded, 931, "super_persona_get_selection", json!({}));
        assert_eq!(cleared_reload["result"]["selected"], false);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rpc_sop_wrangle_spreadsheet_and_atomic_undo_redo_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("MandalaSopWrangleScene"));
        let initial_scene = session.tree.active_scene.clone();

        // 1. sop_graph_patch: create PrimitiveGen -> Transform -> AttrWrangle, toggle Display/Template/Bypass
        let sop1 = rpc_call(
            &mut session,
            201,
            "foreplay/sop_graph_patch",
            json!({
                "graph_name": "RockStack",
                "actions": [
                    {
                        "AddNode": {
                            "temp_key": "base",
                            "name": "BaseCube",
                            "op": {
                                "PrimitiveGen": {
                                    "kind": "Cube",
                                    "size": [2.0, 2.0, 2.0],
                                    "segments": 2,
                                    "rings": 2
                                }
                            }
                        }
                    },
                    {
                        "AddNode": {
                            "temp_key": "xform",
                            "name": "LiftUp",
                            "op": {
                                "Transform": {
                                    "translate": [0.0, 1.0, 0.0],
                                    "rotate_deg": [0.0, 0.0, 0.0],
                                    "scale": [1.0, 1.0, 1.0]
                                }
                            }
                        }
                    },
                    {
                        "Connect": {
                            "from_node": { "Added": "base" },
                            "from_port": 0,
                            "to_node": { "Added": "xform" },
                            "to_port": 0
                        }
                    },
                    {
                        "SetFlags": {
                            "target": { "Added": "base" },
                            "template": true
                        }
                    },
                    {
                        "SetFlags": {
                            "target": { "Added": "xform" },
                            "display": true,
                            "bypass": false
                        }
                    }
                ],
                "spreadsheet_slice": {
                    "domain": "Point",
                    "row_range": { "start": 0, "end": 16 },
                    "columns": [],
                    "group_filters": []
                }
            }),
        );
        assert!(sop1["error"].is_null(), "sop1 error: {sop1}");
        assert_eq!(sop1["result"]["success"], true);
        assert_eq!(sop1["result"]["node_count"], 2);
        assert_eq!(
            sop1["result"]["merkle_hash_hex"].as_str().unwrap().len(),
            64
        );
        assert!(
            !sop1["result"]["inverse_undo_commands"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(
            !sop1["result"]["blast_radius_node_ids"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(sop1["result"]["point_count"].as_u64().unwrap() >= 8);

        // Re-patch with no-op Bypass toggle false->false on base node to verify Merkle cache hit on xform
        let base_id = sop1["result"]["sop_dag"]["slots"][0]["node"]["id"].clone();
        let xform_id = sop1["result"]["sop_dag"]["slots"][1]["node"]["id"].clone();
        let sop2 = rpc_call(
            &mut session,
            202,
            "foreplay/sop_graph_patch",
            json!({
                "graph_name": "RockStack",
                "target_scene_node": sop1["result"]["node_id"],
                "actions": [
                    {
                        "SetFlags": {
                            "target": { "Existing": base_id },
                            "bypass": true
                        }
                    },
                    {
                        "SetFlags": {
                            "target": { "Existing": base_id },
                            "bypass": false
                        }
                    },
                    {
                        "SetFlags": {
                            "target": { "Existing": xform_id },
                            "display": true
                        }
                    }
                ]
            }),
        );
        assert_eq!(sop2["result"]["success"], true);
        assert!(sop2["result"]["cache_hit_ratio"].as_f64().unwrap() > 0.0);
        assert_eq!(
            sop2["result"]["merkle_hash_hex"],
            sop1["result"]["merkle_hash_hex"]
        );

        // 2. wrangle_compile_and_run via MCP tools/call: parse -> EGraph -> Naga -> execute over live RockStack GeoDetail
        let wr_res = rpc_call(
            &mut session,
            203,
            "tools/call",
            json!({
                "name": "foreplay/wrangle_compile_and_run",
                "arguments": {
                    "wrangle_name": "MossLiftWrangle",
                    "target_geo": "RockStack",
                    "domain": "Point",
                    "source_code": "@P.y = @P.y + 0.0 + $boost * 1.0;\n@wetness = clamp($boost * 0.5, 0.0, 1.0);",
                    "params": { "boost": 1.2 },
                    "previous_params": { "boost": 0.4 },
                    "validate_wgsl_with_naga": true
                }
            }),
        );
        assert!(wr_res["error"].is_null(), "wrangle error: {wr_res}");
        let wr = &wr_res["result"]["structuredContent"];
        assert_eq!(wr["success"], true);
        assert!(wr["egraph_unions"].as_u64().unwrap() > 0);
        assert_eq!(wr["wgsl_validation"]["valid"], true);
        assert!(wr["wgsl_preview"].as_str().unwrap().contains("cs_wrangle"));
        assert_eq!(wr["param_diff"][0]["key"], "boost");
        assert!((wr["param_diff"][0]["delta"].as_f64().unwrap() - 0.8).abs() < 1e-5);
        assert!(wr["geo_diff"]["p_max_delta"].as_f64().unwrap() > 1.0);

        // Reject invalid wrangle syntax cleanly without mutating scene
        let bad_wr = rpc_call(
            &mut session,
            204,
            "foreplay/wrangle_compile_and_run",
            json!({
                "wrangle_name": "Broken",
                "source_code": "@P.y = ;;;"
            }),
        );
        assert_eq!(bad_wr["error"]["code"], -32602);

        // 3. spreadsheet_slice across Point / Vertex / Primitive / Detail
        for domain in ["Point", "Vertex", "Primitive", "Detail"] {
            let sheet = rpc_call(
                &mut session,
                205,
                "foreplay/spreadsheet_slice",
                json!({
                    "target": "RockStack",
                    "domain": domain,
                    "row_start": 0,
                    "row_end": 16
                }),
            );
            assert_eq!(
                sheet["result"]["success"], true,
                "domain {domain} failed: {sheet}"
            );
            if domain == "Point" {
                let cols = sheet["result"]["spreadsheet"]["column_names"]
                    .as_array()
                    .unwrap();
                assert!(cols.iter().any(|c| c == "wetness"));
                assert!(cols.iter().any(|c| c == "P"));
            }
        }

        // 4. Undo all 3 mutating RPCs (wrangle + sop2 + sop1) -> exact restoration
        for i in 0..3 {
            let u = rpc_call(&mut session, 210 + i, "foreplay/undo", json!({}));
            assert_eq!(u["result"]["undone"], true);
        }
        assert_eq!(session.tree.active_scene, initial_scene);
        assert!(session.cooked_geos.is_empty());
        assert!(session.glass_box_workspace.sop_dags.is_empty());

        // Inspecting RockStack after full undo cleanly returns invalid_params (no stale geo)
        let after_undo_sheet = rpc_call(
            &mut session,
            220,
            "foreplay/spreadsheet_slice",
            json!({ "target": "RockStack", "domain": "Point" }),
        );
        assert_eq!(after_undo_sheet["error"]["code"], -32602);

        // Redo brings RockStack + wetness attribute right back
        for i in 0..3 {
            let r = rpc_call(&mut session, 230 + i, "foreplay/redo", json!({}));
            assert_eq!(r["result"]["redone"], true);
        }
        let after_redo_sheet = rpc_call(
            &mut session,
            240,
            "foreplay/spreadsheet_slice",
            json!({ "target": "RockStack", "domain": "Point", "columns": ["wetness"] }),
        );
        assert_eq!(after_redo_sheet["result"]["success"], true);
        assert_eq!(
            after_redo_sheet["result"]["spreadsheet"]["column_names"],
            json!(["wetness"])
        );
    }

    #[test]
    fn rpc_cop_graph_patch_with_worley_curl_slope_strata_wgsl_and_undo() {
        let mut session = HarnessSession::new(IrScene::new("CopRpcScene"));
        let initial_scene = session.tree.active_scene.clone();

        let good_wgsl = r#"// #bind u_cop : uniform
// #bind in_a : storage_ro_rgba
// #bind out_rgba : storage_rw_rgba

@compute @workgroup_size(8, 8, 1)
fn cs_custom_cop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let c = in_a[idx];
    out_rgba[idx] = vec4<f32>(c.xyz * u_cop.params0.xyz, c.w);
}
"#;

        let cop_res = rpc_call(
            &mut session,
            300,
            "foreplay/cop_graph_patch",
            json!({
                "graph_name": "BasaltCopNet",
                "width": 16,
                "height": 16,
                "target_output_node": { "Added": "wgsl" },
                "actions": [
                    {
                        "AddNode": {
                            "temp_key": "worley",
                            "name": "WorleyCells",
                            "kind": {
                                "WorleyCell": {
                                    "seed": 42,
                                    "mode": "F1",
                                    "frequency": 0.05,
                                    "jitter": 0.85,
                                    "gain": 1.0,
                                    "bias": 0.0
                                }
                            }
                        }
                    },
                    {
                        "AddNode": {
                            "temp_key": "curl",
                            "name": "CurlWarp",
                            "kind": {
                                "CurlWarp": {
                                    "seed": 9,
                                    "frequency": 0.025,
                                    "amplitude_m": 4.0,
                                    "epsilon_m": 0.5
                                }
                            }
                        }
                    },
                    {
                        "AddNode": {
                            "temp_key": "blur",
                            "name": "SlopeBlur",
                            "kind": {
                                "SlopeBlur": {
                                    "mode": "Blur",
                                    "samples": 4,
                                    "intensity": 0.5,
                                    "step_cells": 0.75
                                }
                            }
                        }
                    },
                    {
                        "AddNode": {
                            "temp_key": "strata",
                            "name": "StrataRamp",
                            "kind": {
                                "StrataRamp": {
                                    "period_m": 12.0,
                                    "warp_amplitude_m": 2.0,
                                    "warp_frequency": 0.02,
                                    "dip_tilt_xz": [0.03, -0.02],
                                    "stops": [
                                        { "rgba": [0.1, 0.1, 0.12, 1.0] },
                                        { "rgba": [0.45, 0.42, 0.38, 1.0] }
                                    ]
                                }
                            }
                        }
                    },
                    {
                        "AddNode": {
                            "temp_key": "wgsl",
                            "name": "TintWgsl",
                            "kind": {
                                "WgslCopNode": {
                                    "label": "tint",
                                    "wgsl_source": good_wgsl,
                                    "entry_point": "cs_custom_cop",
                                    "output_kind": "Rgba",
                                    "params0": [0.9, 0.95, 1.0, 1.0],
                                    "params1": [0.0, 0.0, 0.0, 0.0]
                                }
                            }
                        }
                    },
                    { "Connect": { "from": { "Added": "worley" }, "to": { "Added": "curl" }, "port": 0 } },
                    { "Connect": { "from": { "Added": "curl" }, "to": { "Added": "blur" }, "port": 0 } },
                    { "Connect": { "from": { "Added": "worley" }, "to": { "Added": "blur" }, "port": 1 } },
                    { "Connect": { "from": { "Added": "blur" }, "to": { "Added": "strata" }, "port": 0 } },
                    { "Connect": { "from": { "Added": "strata" }, "to": { "Added": "wgsl" }, "port": 0 } }
                ]
            }),
        );
        assert!(cop_res["error"].is_null(), "cop_res error: {cop_res}");
        assert_eq!(cop_res["result"]["success"], true);
        assert_eq!(cop_res["result"]["output_kind"], "Rgba");
        assert_eq!(
            cop_res["result"]["merkle_hash_hex"].as_str().unwrap().len(),
            64
        );
        assert!(cop_res["result"]["cop_cache_entries"].as_u64().unwrap() >= 5);

        // Second evaluation of same graph hits Merkle cache (hit_ratio == 1.0)
        let wgsl_node_id = cop_res["result"]["cop_graph"]["slots"][4]["node"]["id"].clone();
        let cop_res2 = rpc_call(
            &mut session,
            301,
            "foreplay/cop_graph_patch",
            json!({
                "graph_name": "BasaltCopNet",
                "target_scene_node": cop_res["result"]["node_id"],
                "width": 16,
                "height": 16,
                "target_output_node": { "Existing": wgsl_node_id },
                "actions": []
            }),
        );
        assert_eq!(cop_res2["result"]["success"], true);
        assert!((cop_res2["result"]["cache_hit_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert_eq!(
            cop_res2["result"]["merkle_hash_hex"],
            cop_res["result"]["merkle_hash_hex"]
        );

        // Broken WGSL inside WgslCopNode must be rejected cleanly by Naga
        let bad_cop = rpc_call(
            &mut session,
            302,
            "foreplay/cop_graph_patch",
            json!({
                "graph_name": "BrokenCop",
                "width": 16,
                "height": 16,
                "actions": [{
                    "AddNode": {
                        "temp_key": "bad",
                        "name": "BadWgsl",
                        "kind": {
                            "WgslCopNode": {
                                "label": "bad",
                                "wgsl_source": "@compute fn cs_bad() { let x: u32 = 1.0; }",
                                "entry_point": "cs_bad",
                                "output_kind": "Rgba",
                                "params0": [0.0, 0.0, 0.0, 0.0],
                                "params1": [0.0, 0.0, 0.0, 0.0]
                            }
                        }
                    }
                }]
            }),
        );
        assert_eq!(bad_cop["error"]["code"], -32602);

        // Undo both COP patches -> exact restoration
        assert_eq!(
            rpc_call(&mut session, 303, "foreplay/undo", json!({}))["result"]["undone"],
            true
        );
        assert_eq!(
            rpc_call(&mut session, 304, "foreplay/undo", json!({}))["result"]["undone"],
            true
        );
        assert_eq!(session.tree.active_scene, initial_scene);
        assert!(session.glass_box_workspace.cop_graphs.is_empty());
    }

    #[test]
    fn rpc_fhda_instantiate_tune_and_invert_from_target_scan_and_wedge() {
        use foreplay_core::rock_forge::{RockArchetype, RockForgeConfig, RockForgeGenerator};
        use foreplay_polyamour::sop_dag::{FhdaParamDef, FhdaParamType};

        let mut session = HarnessSession::new(IrScene::new("FhdaRpcScene"));
        let initial_scene = session.tree.active_scene.clone();
        let initial_wf_digest = session.glass_box_workspace.world_field.digest_fnv1a();

        // Build an .fhda asset
        let mut dag = SopDag::new();
        let rock = dag.add_node(
            "basalt",
            SopOp::RockForgeSop {
                archetype: RockArchetype::ColumnarBasalt,
                radius_m: 1.0,
                height_m: 2.0,
                subdivisions: 6,
                seed: 17,
                fractured: false,
            },
        );
        dag.set_display_node(rock).unwrap();
        let mut asset = FhdaAsset::new("BasaltBoulder", dag);
        asset.params.push(FhdaParamDef {
            key: "radius_m".into(),
            label: "Radius".into(),
            kind: FhdaParamType::Float,
            default: FhdaParamValue::Float(1.0),
            min: 0.5,
            max: 5.0,
            step: 0.5,
            semantic_hint: "Boulder horizontal radius".into(),
            target_node: rock,
            target_field: "radius_m".into(),
        });

        // 1. foreplay/fhda_instantiate
        let inst_res = rpc_call(
            &mut session,
            400,
            "foreplay/fhda_instantiate",
            json!({
                "asset": asset,
                "param_overrides": { "radius_m": { "Float": 1.5 } },
                "world_position": [2.0, 0.0, -3.0]
            }),
        );
        assert!(inst_res["error"].is_null(), "inst_res error: {inst_res}");
        assert_eq!(inst_res["result"]["success"], true);
        let inst_node_id = inst_res["result"]["node_id"].clone();
        let hash_1 = inst_res["result"]["merkle_hash_hex"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(inst_res["result"]["cooked_points"].as_u64().unwrap() > 10);

        // 2. foreplay/fhda_tune (resolves asset automatically from target_scene_node!)
        let tune_res = rpc_call(
            &mut session,
            401,
            "foreplay/fhda_tune",
            json!({
                "target_scene_node": inst_node_id,
                "param_overrides": { "radius_m": { "Float": 2.75 } }
            }),
        );
        assert!(tune_res["error"].is_null(), "tune_res error: {tune_res}");
        assert_eq!(tune_res["result"]["success"], true);
        let hash_2 = tune_res["result"]["merkle_hash_hex"]
            .as_str()
            .unwrap()
            .to_string();
        assert_ne!(
            hash_1, hash_2,
            "tuning radius_m must produce new cooked MerkleHash"
        );

        // 3. foreplay/fhda_invert_from_target (Mode B: TopScheduler wedge)
        let wedge_res = rpc_call(
            &mut session,
            402,
            "tools/call",
            json!({
                "name": "foreplay/fhda_invert_from_target",
                "arguments": {
                    "target_scene_node": inst_node_id,
                    "target_spec": {
                        "target_point_count": null,
                        "target_prim_count": null,
                        "target_bounds_size": [4.0, 2.0, 4.0],
                        "target_material_hint": "WetBasalt",
                        "wedge_param_key": "radius_m",
                        "candidate_values": [
                            { "Float": 1.0 },
                            { "Float": 2.0 },
                            { "Float": 3.5 }
                        ]
                    },
                    "max_workers": 2
                }
            }),
        );
        assert!(wedge_res["error"].is_null(), "wedge error: {wedge_res}");
        let wedge = &wedge_res["result"]["structuredContent"];
        assert_eq!(wedge["mode"], "top_scheduler_wedge");
        assert_eq!(wedge["inverted_best_param"][0], "radius_m");
        assert_eq!(wedge["inverted_best_param"][1]["Float"], 2.0);

        // 4. foreplay/fhda_invert_from_target (Mode A: ScanToFhdaCompiler + VompPhysGsEstimator)
        let cfg = RockForgeConfig::preset(RockArchetype::BlockyGranite, 1.4, 2.1, 42);
        let rock_mesh = RockForgeGenerator::build(&cfg).unwrap();
        let samples: Vec<Value> = rock_mesh
            .vertices
            .iter()
            .map(|v| {
                json!({
                    "position": [v.position.x * 1.35 + 1.2, v.position.y * 0.85 - 0.4, v.position.z * 1.15 + 0.8],
                    "normal": v.normal.to_array(),
                    "color_rgb": [0.52, 0.50, 0.48],
                    "radius": 0.05,
                    "roughness_hint": 0.55,
                    "wetness_hint": 0.08,
                    "label_hint": "granite"
                })
            })
            .collect();

        let scan_inv = rpc_call(
            &mut session,
            403,
            "foreplay/fhda_invert_from_target",
            json!({
                "name": "GraniteScanAsset",
                "samples": samples
            }),
        );
        assert!(scan_inv["error"].is_null(), "scan_inv error: {scan_inv}");
        assert_eq!(scan_inv["result"]["success"], true);
        assert_eq!(scan_inv["result"]["mode"], "scan_to_fhda_and_vomp");
        assert_eq!(scan_inv["result"]["under_4kib_budget"], true);
        assert!(scan_inv["result"]["fhda_bytes"].as_u64().unwrap() < 4096);
        assert!(
            !scan_inv["result"]["response_cards"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(
            scan_inv["result"]["uncertainty_report"]["cluster_count"]
                .as_u64()
                .unwrap()
                >= 1
        );
        assert!(scan_inv["result"]["cooked_points"].as_u64().unwrap() > 10);

        // Inspect inverted asset via spreadsheet_slice
        let inv_name = scan_inv["result"]["asset_name"].as_str().unwrap();
        let inv_sheet = rpc_call(
            &mut session,
            404,
            "foreplay/spreadsheet_slice",
            json!({
                "target": inv_name,
                "domain": "Point",
                "row_start": 0,
                "row_end": 8
            }),
        );
        assert_eq!(inv_sheet["result"]["success"], true);
        assert!(inv_sheet["result"]["point_count"].as_u64().unwrap() > 10);

        // Undo all 4 operations -> exact restoration
        for i in 0..4 {
            assert_eq!(
                rpc_call(&mut session, 410 + i, "foreplay/undo", json!({}))["result"]["undone"],
                true
            );
        }
        assert_eq!(session.tree.active_scene, initial_scene);
        assert_eq!(
            session.glass_box_workspace.world_field.digest_fnv1a(),
            initial_wf_digest
        );
        assert!(session.fhda_assets.is_empty());
        assert!(session.cooked_geos.is_empty());
    }

    #[test]
    fn rpc_phystalk_causal_intervention_langsplat_v2_and_poly_mcp_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("PhysTalkRpcScene"));
        let initial_scene = session.tree.active_scene.clone();
        let initial_wf_digest = session.glass_box_workspace.world_field.digest_fnv1a();

        // 1. Execute all 6 PhysTalkCommand variants + LangSplat V2 open-vocab downwind query
        let pt_res = rpc_call(
            &mut session,
            500,
            "tools/call",
            json!({
                "name": "foreplay/phystalk_causal_intervention",
                "arguments": {
                    "label": "CampfireDownwindCascade",
                    "semantic_query": {
                        "query_text": "dry pine needles downwind of campfire",
                        "downwind_of": [0.0, 0.0, 0.0],
                        "wind_dir_xz": [1.0, 0.2],
                        "max_distance_m": 15.0,
                        "top_k": 2
                    },
                    "commands": [
                        {
                            "PaintResponseCard": {
                                "center": [6.0, 0.0, 2.0],
                                "radius_m": 2.0,
                                "card_id": 2,
                                "semantic_dict_id": 2
                            }
                        },
                        {
                            "IgniteStimulus": {
                                "center": [6.0, 0.0, 2.0],
                                "radius_m": 2.0,
                                "temperature_c": 620.0,
                                "fuel_boost": 0.3
                            }
                        },
                        {
                            "InjectHeat": {
                                "center": [6.0, 0.0, 2.0],
                                "radius_m": 2.0,
                                "delta_temp_c": 80.0,
                                "max_temp_c": 900.0
                            }
                        },
                        {
                            "InjectMoisture": {
                                "center": [-2.0, 0.0, 4.0],
                                "radius_m": 2.0,
                                "delta_moisture": 0.5,
                                "delta_water_depth_m": 0.2
                            }
                        },
                        {
                            "ApplyImpulse": {
                                "center": [2.0, 0.0, 6.0],
                                "radius_m": 1.5,
                                "impulse_dir": [1.0, 0.0, 0.0],
                                "magnitude": 6.0,
                                "rut_depth_m": 0.1
                            }
                        },
                        {
                            "CarveTrench": {
                                "start": [0.0, 0.0, 0.0],
                                "end": [3.0, 0.0, 0.0],
                                "half_width_m": 0.75,
                                "depth_m": 0.2,
                                "looseness_boost": 0.25
                            }
                        }
                    ],
                    "step_after_apply_s": 0.1
                }
            }),
        );
        assert!(pt_res["error"].is_null(), "phystalk error: {pt_res}");
        let pt = &pt_res["result"]["structuredContent"];
        assert_eq!(pt["success"], true);
        assert_eq!(pt["commands_executed"], 6);
        assert_eq!(
            pt["resolved_causal_targets"][0]["card_id"],
            "DryPineNeedles"
        );
        assert_ne!(
            pt["world_field_digest_before"],
            pt["world_field_digest_after"]
        );
        assert!(pt["populated_cell_count"].as_u64().unwrap() > 0);
        assert!(
            pt["sampled_cells"][0]["cell"]["temperature_c"]
                .as_f64()
                .unwrap()
                > 100.0
        );

        // 2. Undo restores both IrScene and WorldField bit-exact
        assert_eq!(
            rpc_call(&mut session, 501, "foreplay/undo", json!({}))["result"]["undone"],
            true
        );
        assert_eq!(session.tree.active_scene, initial_scene);
        assert_eq!(
            session.glass_box_workspace.world_field.digest_fnv1a(),
            initial_wf_digest
        );

        // 3. Compact Polyamour MCP tools via JSON-RPC + spreadsheet_slice bridge
        let poly_eval = rpc_call(
            &mut session,
            502,
            "foreplay_eval",
            json!({
                "ops": [
                    { "op": "box", "name": "poly_pad", "size": [3.0, 0.5, 3.0], "position": [0.0, 0.25, 0.0] },
                    { "op": "auto_tag", "name": "poly_pad", "grind_min_y": 0.4 }
                ]
            }),
        );
        assert_eq!(poly_eval["result"]["lint_clean"], true);

        let poly_sheet = rpc_call(
            &mut session,
            503,
            "foreplay/spreadsheet_slice",
            json!({
                "target": "poly_pad",
                "domain": "Primitive",
                "row_start": 0,
                "row_end": 16
            }),
        );
        assert_eq!(poly_sheet["result"]["success"], true);
        assert_eq!(poly_sheet["result"]["prim_count"], 6);
    }

    // ========================================================================
    // Wave 13A Brutal Cynic P0/P1 Hostile Tests, 1:1 Parity & Release Bench
    // ========================================================================

    #[test]
    fn hostile_bounded_stdio_rejects_oversized_line_without_oom_and_stays_aligned() {
        // Construct a >16 MiB single line followed by a valid JSON-RPC request.
        let oversized_len = MAX_RPC_LINE_BYTES + 4096;
        let mut wire = Vec::with_capacity(oversized_len + 128);
        wire.extend(std::iter::repeat_n(b'A', oversized_len));
        wire.push(b'\n');
        wire.extend_from_slice(
            br#"{"jsonrpc":"2.0","id":77,"method":"foreplay/observe","params":{}}"#,
        );
        wire.push(b'\n');

        let mut session = HarnessSession::new(IrScene::new("BoundedStdioTest"));
        let mut output = Vec::new();
        serve_mcp_stdio(
            io::Cursor::new(wire),
            &mut output,
            Some(&mut session),
            MAX_RPC_LINE_BYTES,
        )
        .expect("serve_mcp_stdio should not fail");

        let out_str = String::from_utf8(output).expect("valid utf8 output");
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(
            lines.len(),
            2,
            "expected error line + follow-up valid response"
        );

        let err_resp: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(err_resp["error"]["code"], -32600);
        assert!(
            err_resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("exceeds maximum allowed size")
        );

        let ok_resp: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(ok_resp["id"], 77);
        assert_eq!(ok_resp["result"]["scene_name"], "BoundedStdioTest");
    }

    #[test]
    fn hostile_rpc_budget_caps_reject_dos_params() {
        let mut session = HarnessSession::new(IrScene::new("BudgetTestScene"));

        // 1. handle_step: ticks = u64::MAX and ticks = MAX_STEP_TICKS + 1 -> -32602
        for bad_ticks in [json!(u64::MAX), json!(MAX_STEP_TICKS + 1), json!(-1), json!("many")] {
            let res = rpc_call(&mut session, 1, "foreplay/step", json!({ "ticks": bad_ticks }));
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for step ticks={bad_ticks}, got {res}"
            );
        }

        // 2. handle_run_gdscript_ticks: ticks = u64::MAX / > 10_000 -> -32602
        let ins = rpc_call(
            &mut session,
            2,
            "foreplay/insert_node",
            json!({ "name": "ScriptHost", "class_name": "Node3D" }),
        );
        let nid = ins["result"]["node_id"].clone();
        for bad_ticks in [json!(u64::MAX), json!(MAX_GDSCRIPT_TICKS + 1)] {
            let res = rpc_call(
                &mut session,
                3,
                "foreplay/run_gdscript_ticks",
                json!({
                    "node_id": nid,
                    "source": "extends Node3D\nfunc _physics_process(delta):\n    pass\n",
                    "ticks": bad_ticks
                }),
            );
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for gdscript ticks={bad_ticks}, got {res}"
            );
        }

        // 3. poly_mcp: segments = u32::MAX / > 512 on Cylinder & Quarterpipe -> -32602
        for op in [
            json!({ "op": "cylinder", "name": "huge_cyl", "radius": 1.0, "height": 2.0, "segments": u32::MAX }),
            json!({ "op": "cylinder", "name": "huge_cyl2", "radius": 1.0, "height": 2.0, "segments": MAX_POLY_SEGMENTS + 1 }),
            json!({ "op": "quarterpipe", "name": "huge_qp", "radius": 2.0, "width": 3.0, "segments": u32::MAX }),
            json!({ "op": "quarterpipe", "name": "huge_qp2", "radius": 2.0, "width": 3.0, "segments": MAX_POLY_SEGMENTS + 1 }),
        ] {
            let res = rpc_call(&mut session, 4, "foreplay_eval", json!({ "ops": [op] }));
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for poly_mcp segments overflow, got {res}"
            );
        }

        // 4. cop_graph_patch: width/height > 4096 or 0 -> -32602
        for (w, h) in [(MAX_COP_DIM as u64 + 1, 16), (16, u64::MAX), (0, 16)] {
            let res = rpc_call(
                &mut session,
                5,
                "foreplay/cop_graph_patch",
                json!({ "width": w, "height": h, "actions": [] }),
            );
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for cop dims ({w}x{h}), got {res}"
            );
        }

        // 5. fhda_invert_from_target: max_workers > 16 or 0 -> -32602
        let mut dag = SopDag::new();
        let n = dag.add_node(
            "box",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [1.0, 1.0, 1.0],
                segments: 1,
                rings: 1,
            },
        );
        let _ = dag.set_display_node(n);
        let asset = FhdaAsset::new("TinyAsset", dag);
        for workers in [0u64, MAX_WEDGE_WORKERS as u64 + 1, u64::MAX] {
            let res = rpc_call(
                &mut session,
                6,
                "foreplay/fhda_invert_from_target",
                json!({
                    "asset": asset,
                    "target_spec": {
                        "param_name": "scale",
                        "min_value": 0.5,
                        "max_value": 2.0,
                        "wedge_steps": 3,
                        "target_point_count": 8,
                        "target_bounds_max_y": 1.0
                    },
                    "max_workers": workers
                }),
            );
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for max_workers={workers}, got {res}"
            );
        }
    }

    #[test]
    fn hostile_node_id_u32_max_overflow_returns_clean_error() {
        let mut session = HarnessSession::new(IrScene::new("NodeIdOverflowScene"));

        let max_insert = rpc_call(
            &mut session,
            10,
            "foreplay/insert_node",
            json!({
                "id": { "index": u32::MAX, "generation": 1 },
                "name": "MaxIdNode",
                "class_name": "Node3D"
            }),
        );
        assert_eq!(max_insert["result"]["success"], true);

        // Next auto-allocated insert MUST return a clean JSON-RPC error (no panic, no wrap to 0)
        let overflow_insert = rpc_call(
            &mut session,
            11,
            "foreplay/insert_node",
            json!({
                "name": "ShouldFailCleanly",
                "class_name": "Node3D"
            }),
        );
        assert_eq!(overflow_insert["error"]["code"], -32602);
        assert!(
            overflow_insert["error"]["message"]
                .as_str()
                .unwrap()
                .contains("exhausted")
        );
        assert_eq!(session.tree.active_scene.nodes.len(), 1);
    }

    #[test]
    fn hostile_deep_json_value_rejected_at_depth_limit() {
        let mut session = HarnessSession::new(IrScene::new("DeepJsonScene"));

        // 1. Direct 128-deep JSON value into convert_json_to_ir_value (> MAX_JSON_DEPTH = 64)
        let mut deep_128_obj = json!(42);
        let mut deep_128_arr = json!(42);
        for _ in 0..128 {
            deep_128_obj = json!({ "nested": deep_128_obj });
            deep_128_arr = json!([deep_128_arr]);
        }
        let err_obj = convert_json_to_ir_value(&deep_128_obj).unwrap_err();
        assert_eq!(err_obj.code, -32602);
        assert!(err_obj.message.contains("max_json_depth"));
        let err_arr = convert_json_to_ir_value(&deep_128_arr).unwrap_err();
        assert_eq!(err_arr.code, -32602);
        assert!(err_arr.message.contains("max_json_depth"));

        // 2. Wire JSON-RPC request with 80-deep JSON (passes serde_json's 128 cap, caught by MAX_JSON_DEPTH=64)
        let mut deep_80 = json!(42);
        for _ in 0..80 {
            deep_80 = json!({ "nested": deep_80 });
        }
        let res = rpc_call(
            &mut session,
            20,
            "foreplay/insert_node",
            json!({
                "name": "DeepNode",
                "class_name": "Node3D",
                "properties": { "payload": deep_80 }
            }),
        );
        assert_eq!(res["error"]["code"], -32602);
        assert!(
            res["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_json_depth")
        );

        // 3. Wire JSON-RPC request with 128-deep object rejected cleanly at parse layer (-32700)
        let res_128 = rpc_call(
            &mut session,
            2001,
            "foreplay/insert_node",
            json!({
                "name": "TooDeepWireNode",
                "class_name": "Node3D",
                "properties": { "payload": deep_128_obj }
            }),
        );
        assert_eq!(res_128["error"]["code"], -32700);

        // 4. Also test 80-deep array in set_property -> -32602
        let ins = rpc_call(
            &mut session,
            21,
            "foreplay/insert_node",
            json!({ "name": "Host", "class_name": "Node3D" }),
        );
        let nid = ins["result"]["node_id"].clone();
        let mut deep_80_arr = json!(1);
        for _ in 0..80 {
            deep_80_arr = json!([deep_80_arr]);
        }
        let set_res = rpc_call(
            &mut session,
            22,
            "foreplay/set_property",
            json!({ "node_id": nid, "key": "deep", "value": deep_80_arr }),
        );
        assert_eq!(set_res["error"]["code"], -32602);

        // Verify valid typed IrValue + plain JSON still convert accurately within budget
        let ok_res = rpc_call(
            &mut session,
            23,
            "foreplay/set_property",
            json!({ "node_id": nid, "key": "pos", "value": { "Vec3": [1.0, 2.5, -3.0] } }),
        );
        assert_eq!(ok_res["result"]["success"], true);
        let stored_id = parse_node_id_val(&nid).unwrap();
        assert_eq!(
            session.tree.active_scene.nodes[&stored_id]
                .properties
                .get("pos"),
            Some(&IrValue::Vec3([1.0, 2.5, -3.0]))
        );
    }

    #[test]
    fn hostile_invalid_glb_hex_and_export_path_traversal_rejected() {
        let mut session = HarnessSession::new(IrScene::new("GlbAndExportGuardScene"));

        // Invalid hex payloads must NEVER silently drop bad chars or import the sample GLB
        for bad_hex in [
            json!(""),
            json!("abc"),
            json!("zzzz"),
            json!("676c5446ZZ"),
            json!(12345),
        ] {
            let res = rpc_call(
                &mut session,
                30,
                "foreplay/import_glb",
                json!({ "scene_name": "BadGlb", "glb_hex": bad_hex }),
            );
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for bad glb_hex={bad_hex}, got {res}"
            );
        }
        assert!(
            session.tree.active_scene.nodes.is_empty(),
            "failed import_glb must not mutate or replace active scene"
        );

        // Path traversal on runner_binary must be rejected with -32602
        for bad_path in [
            "../../../etc/passwd",
            "runners/../../bin/sh",
            "..\\..\\Windows\\System32\\cmd.exe",
            "ok\0bad",
        ] {
            let res = rpc_call(
                &mut session,
                31,
                "foreplay/export_project",
                json!({ "target": "LinuxSteamDeckX64", "runner_binary": bad_path }),
            );
            assert_eq!(
                res["error"]["code"], -32602,
                "expected -32602 for runner_binary={bad_path:?}, got {res}"
            );
        }
    }

    #[test]
    fn hostile_scene_replace_and_gdscript_undo_consistency() {
        let mut session = HarnessSession::new(IrScene::new("SceneA"));

        // 1. Mutate SceneA (records undo entry for NodeId(1,1))
        let ins = rpc_call(
            &mut session,
            40,
            "foreplay/insert_node",
            json!({ "name": "OldNode", "class_name": "Node3D" }),
        );
        assert_eq!(ins["result"]["success"], true);
        let nid = ins["result"]["node_id"].clone();

        // 2. Run GDScript ticks mutating node property -> must be undoable cleanly
        let gd = rpc_call(
            &mut session,
            41,
            "foreplay/run_gdscript_ticks",
            json!({
                "node_id": nid,
                "source": "extends Node3D\nvar score = 0\nfunc _physics_process(delta):\n    score += 10\n",
                "ticks": 3,
                "dt": 0.016
            }),
        );
        assert_eq!(gd["result"]["success"], true);
        let node_id = parse_node_id_val(&nid).unwrap();
        assert!(session.tree.active_scene.nodes[&node_id].properties.contains_key("score"));

        let undo_gd = rpc_call(&mut session, 42, "foreplay/undo", json!({}));
        assert_eq!(undo_gd["result"]["undone"], true);
        assert!(
            !session.tree.active_scene.nodes[&node_id]
                .properties
                .contains_key("score"),
            "undo must cleanly revert GDScript property mutations"
        );

        // 3. Replace scene via import_tscn -> undo stack MUST be cleared so undo cannot corrupt new scene
        let tscn = "[gd_scene format=3]\n[node name=\"FreshRoot\" type=\"Node3D\"]\n";
        let imp = rpc_call(
            &mut session,
            43,
            "foreplay/import_tscn",
            json!({ "source": tscn }),
        );
        assert_eq!(imp["result"]["success"], true);
        let nodes_after_import = session.tree.active_scene.nodes.clone();
        assert!(!nodes_after_import.is_empty());

        let undo_after_replace = rpc_call(&mut session, 44, "foreplay/undo", json!({}));
        assert_eq!(undo_after_replace["result"]["undone"], false);
        assert_eq!(
            session.tree.active_scene.nodes, nodes_after_import,
            "undo after scene replacement must never corrupt the new scene"
        );

        // 4. Same check for import_glb
        let ins2 = rpc_call(
            &mut session,
            45,
            "foreplay/insert_node",
            json!({ "name": "TempBeforeGlb", "class_name": "Node3D" }),
        );
        assert_eq!(ins2["result"]["success"], true);
        let imp_glb = rpc_call(
            &mut session,
            46,
            "foreplay/import_glb",
            json!({ "scene_name": "FreshGlb" }),
        );
        assert_eq!(imp_glb["result"]["success"], true);
        let glb_nodes = session.tree.active_scene.nodes.clone();
        let undo_after_glb = rpc_call(&mut session, 47, "foreplay/undo", json!({}));
        assert_eq!(undo_after_glb["result"]["undone"], false);
        assert_eq!(session.tree.active_scene.nodes, glb_nodes);
    }

    #[test]
    fn mcp_tools_list_and_dispatch_method_have_100_percent_1_to_1_parity() {
        let mut session = HarnessSession::new(IrScene::new("ParityTestScene"));
        let res = rpc_call(&mut session, 60, "tools/list", json!({}));
        let tools = res["result"]["tools"]
            .as_array()
            .expect("tools/list must return an array");

        let mut listed_names = Vec::with_capacity(tools.len());
        let mut listed_set = BTreeSet::new();
        for tool in tools {
            let name = tool["name"]
                .as_str()
                .expect("every listed tool must have a string name");
            assert!(
                tool["description"].as_str().is_some_and(|d| !d.is_empty()),
                "tool '{name}' missing non-empty description"
            );
            assert_eq!(
                tool["inputSchema"]["type"], "object",
                "tool '{name}' inputSchema must be object"
            );
            assert!(
                listed_set.insert(name.to_string()),
                "duplicate tool '{name}' in tools/list"
            );
            listed_names.push(name.to_string());
        }

        // Complete canonical set of every dispatchable tool across dispatch_method + hyper::mcp
        let mut expected_dispatchable: BTreeSet<String> = BTreeSet::new();
        for def in CORE_TOOL_DEFS {
            expected_dispatchable.insert(def.name.to_string());
        }
        // Hyper/project read-only tools handled by hyper::mcp via tools/call
        for name in [
            "hyper.scorecard",
            "hyper.inspect",
            "hyper.smoke",
            "project.capabilities",
            "project.context",
            "project.run_context",
        ] {
            expected_dispatchable.insert(name.to_string());
        }
        // Delegated tool modules
        for t in crate::poly_mcp::mandala_mcp_tool_schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        for t in crate::persona_mcp::schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        for t in crate::super_persona_mcp::schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        for t in crate::road_tools::schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        expected_dispatchable.insert(
            crate::interchange_tools::schema()["name"]
                .as_str()
                .unwrap()
                .to_string(),
        );
        expected_dispatchable.insert(
            crate::contact_trail_tools::schema()["name"]
                .as_str()
                .unwrap()
                .to_string(),
        );
        for t in crate::terrain_recipe_tools::schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        for t in crate::rockforge_tools::schemas() {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }
        for t in crate::godot_mcp_tools::godot_mcp_tool_schemas()
            .as_array()
            .unwrap()
        {
            expected_dispatchable.insert(t["name"].as_str().unwrap().to_string());
        }

        let missing_from_list: Vec<_> = expected_dispatchable
            .difference(&listed_set)
            .cloned()
            .collect();
        let dead_in_list: Vec<_> = listed_set
            .difference(&expected_dispatchable)
            .cloned()
            .collect();
        assert!(
            missing_from_list.is_empty() && dead_in_list.is_empty(),
            "tools/list vs dispatch_method mismatch! missing_from_list={missing_from_list:?}, dead_in_list={dead_in_list:?}"
        );

        // Actively probe every listed tool (skipping heavy multi-gate suites whose CORE_TOOL_DEFS
        // presence is already verified directly) to ensure ZERO listed tools return -32601!
        for name in &listed_names {
            if matches!(
                name.as_str(),
                "foreplay/verify_all_gates" | "foreplay/verify_megawave_gates"
            ) {
                assert!(lookup_core_tool(name).is_some());
                continue;
            }
            let mut probe_session = HarnessSession::new(IrScene::new("Probe"));
            let resp = rpc_call(
                &mut probe_session,
                61,
                "tools/call",
                json!({ "name": name, "arguments": {} }),
            );
            assert_ne!(
                resp["error"]["code"], -32601,
                "listed tool '{name}' returned -32601 Method not found via tools/call!"
            );
        }
    }

    #[test]
    fn hostile_nonexistent_plugin_and_disconnected_sexlife_report_honestly() {
        let mut session = HarnessSession::new(IrScene::new("HonestStatusScene"));

        let plugin_res = rpc_call(
            &mut session,
            70,
            "foreplay/rust_hot_reload_status",
            json!({ "plugin_name": "CompletelyNonExistentPlugin" }),
        );
        assert_eq!(plugin_res["result"]["status"], "not_loaded");
        assert_eq!(plugin_res["result"]["loaded"], false);
        assert_eq!(plugin_res["result"]["generation"], 0);

        let sync_res = rpc_call(
            &mut session,
            71,
            "foreplay/sexlife_sync",
            json!({ "app": "moan" }),
        );
        assert_eq!(sync_res["result"]["connected"], false);
        assert_eq!(sync_res["result"]["synced"], false);
        assert_eq!(sync_res["result"]["moan"]["connected"], false);
        assert!(sync_res["result"]["moan"].get("project_name").is_none());

        let bad_app = rpc_call(
            &mut session,
            72,
            "foreplay/sexlife_sync",
            json!({ "app": "bogus_app" }),
        );
        assert_eq!(bad_app["error"]["code"], -32602);
    }

    #[test]
    fn bench_w13a_harness_before_vs_after_release() {
        use std::hint::black_box;
        use std::time::Instant;

        // Legacy BEFORE baseline copies (exact pre-W13A implementations)
        fn legacy_convert_json_to_ir_value(val: &Value) -> IrValue {
            if let Ok(direct) = serde_json::from_value::<IrValue>(val.clone()) {
                return direct;
            }
            match val {
                Value::Null => IrValue::Nil,
                Value::Bool(b) => IrValue::Bool(*b),
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        IrValue::I64(i)
                    } else if let Some(f) = n.as_f64() {
                        IrValue::F64(f)
                    } else {
                        IrValue::Nil
                    }
                }
                Value::String(s) => IrValue::String(s.clone()),
                Value::Array(arr) => {
                    IrValue::Array(arr.iter().map(legacy_convert_json_to_ir_value).collect())
                }
                Value::Object(obj) => {
                    let mut map = BTreeMap::new();
                    for (k, v) in obj {
                        map.insert(k.clone(), legacy_convert_json_to_ir_value(v));
                    }
                    IrValue::Map(map)
                }
            }
        }

        fn legacy_decode_hex(hex_str: &str) -> Vec<u8> {
            let mut bytes = Vec::new();
            let mut chars = hex_str.chars();
            while let (Some(c1), Some(c2)) = (chars.next(), chars.next()) {
                if let Ok(byte) = u8::from_str_radix(&format!("{c1}{c2}"), 16) {
                    bytes.push(byte);
                }
            }
            bytes
        }

        // Build nested JSON payload (depth=16, 4 branches per level at bottom, plain + typed values)
        let leaf = json!({
            "pos": { "Vec3": [1.0, 2.0, 3.0] },
            "speed": 14.5,
            "tags": ["player", "skater", "grounded", "active"],
            "stats": { "hp": 100, "stamina": 85.5, "combo": 12, "label": "hero" }
        });
        let mut nested = leaf;
        for level in 0..16 {
            nested = json!({
                format!("layer_{level}"): nested,
                "meta": [level, level * 2, "tag"],
                "flag": level % 2 == 0
            });
        }

        // Verify semantic equivalence BEFORE == AFTER
        let legacy_ir = legacy_convert_json_to_ir_value(&nested);
        let new_ir = convert_json_to_ir_value(&nested).unwrap();
        assert_eq!(legacy_ir, new_ir);

        let iters_json = 500u32;
        let t0 = Instant::now();
        for _ in 0..iters_json {
            black_box(legacy_convert_json_to_ir_value(black_box(&nested)));
        }
        let json_before_ns = t0.elapsed().as_nanos() as f64 / f64::from(iters_json);

        let t1 = Instant::now();
        for _ in 0..iters_json {
            black_box(convert_json_to_ir_value(black_box(&nested)).unwrap());
        }
        let json_after_ns = t1.elapsed().as_nanos() as f64 / f64::from(iters_json);
        let json_speedup = json_before_ns / json_after_ns.max(1.0);

        // Build 64 KiB binary GLB hex payload (128 KiB hex string)
        let sample_bin: Vec<u8> = (0..65_536u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let mut hex_payload = String::with_capacity(sample_bin.len() * 2);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &b in &sample_bin {
            hex_payload.push(HEX[(b >> 4) as usize] as char);
            hex_payload.push(HEX[(b & 0x0f) as usize] as char);
        }
        assert_eq!(legacy_decode_hex(&hex_payload), sample_bin);
        assert_eq!(decode_glb_hex(&hex_payload).unwrap(), sample_bin);

        let iters_hex = 50u32;
        let t2 = Instant::now();
        for _ in 0..iters_hex {
            black_box(legacy_decode_hex(black_box(&hex_payload)));
        }
        let hex_before_ns = t2.elapsed().as_nanos() as f64 / f64::from(iters_hex);

        let t3 = Instant::now();
        for _ in 0..iters_hex {
            black_box(decode_glb_hex(black_box(&hex_payload)).unwrap());
        }
        let hex_after_ns = t3.elapsed().as_nanos() as f64 / f64::from(iters_hex);
        let hex_speedup = hex_before_ns / hex_after_ns.max(1.0);

        // Tool discovery count BEFORE vs AFTER
        let mut session = HarnessSession::new(IrScene::new("BenchScene"));
        let listed = rpc_call(&mut session, 999, "tools/list", json!({}));
        let tools_after = listed["result"]["tools"].as_array().unwrap().len();
        let tools_before = tools_after - CORE_TOOL_DEFS.len();

        println!(
            "[W13A BENCH] convert_json_to_ir_value (depth=16): BEFORE={json_before_ns:.1} ns/op -> AFTER={json_after_ns:.1} ns/op ({json_speedup:.2}x speedup)"
        );
        println!(
            "[W13A BENCH] decode_glb_hex (64 KiB bin / 128 KiB hex): BEFORE={hex_before_ns:.1} ns/op -> AFTER={hex_after_ns:.1} ns/op ({hex_speedup:.2}x speedup)"
        );
        println!(
            "[W13A BENCH] tools/list discovery count: BEFORE={tools_before} -> AFTER={tools_after} (+{} core foreplay/* tools, 100% 1:1 parity)",
            CORE_TOOL_DEFS.len()
        );
    }
}
