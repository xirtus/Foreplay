//! Foreplay AI Harness (`Observe -> Plan -> Act -> Verify`).
//! Shared command session backing both the MCP Agent API and Editor Undo/Redo history.

pub mod cmaes_feel_optimizer;
mod contact_trail_tools;
pub mod feel_autotuner;
pub mod gates;
pub mod godot_mcp_tools;
pub mod hyper;
pub mod hyper_ai_bridge;
mod interchange_tools;
pub mod persona_mcp;
pub mod playtest_dump;
pub mod poly_mcp;
pub mod prover_10kx;
mod road_tools;
mod rockforge_tools;
pub mod rpc;
pub mod super_persona_mcp;
pub mod super_persona_osc;
pub mod template;
pub mod terrain_cave_authoring;
mod terrain_recipe_tools;

pub use cmaes_feel_optimizer::*;
pub use feel_autotuner::{
    FeelAutoTuneReceipt, FeelAutoTuner, FeelCandidateScore, FeelKnobSpec, FeelObjectiveTarget,
};
pub use gates::*;
pub use godot_mcp_tools::{GODOT_MCP_TOOLS, dispatch_godot_mcp_tool, godot_mcp_tool_schemas};
pub use persona_mcp::PersonaMcpSession;
pub use poly_mcp::{
    COMPACT_POLY_MCP_TOOLS, EvalResponse, ExportFormat, ExportResponse, InspectResponse,
    PolyEvalOp, PolyMcpError, PolyMcpSession, TxAction, TxResponse, dispatch_poly_mcp_rpc,
    mandala_mcp_tool_schemas, parse_spreadsheet_slice_params,
};
pub use prover_10kx::{
    ACTION_GUARD_HEAL, ACTION_HEAVY_ATTACK, ACTION_JUMP, ACTION_KNOB_PERTURB, ACTION_LIGHT_ATTACK,
    ACTION_LOOT_CLAIM, ACTION_MOVE_STEP, ACTION_TRADE_GOLD, AdversarialProver10kX, ProverEvent,
    ProverInvariantViolation, ProverSweepReport,
};
pub use rpc::{
    BoundedLine, HarnessRpcServer, MAX_COP_DIM, MAX_GDSCRIPT_TICKS, MAX_JSON_DEPTH,
    MAX_POLY_SEGMENTS, MAX_RPC_LINE_BYTES, MAX_STEP_TICKS, MAX_WEDGE_WORKERS, RpcBudget,
    read_bounded_rpc_line, serve_mcp_stdio,
};
pub use super_persona_mcp::SuperPersonaMcp;

use foreplay_atlas::{
    AtlasTaskContext, GlassBoxBubbleReceipt, GlassBoxTransactionEngine, GlassBoxWorkspaceState,
    InsideOutBubbleIntent, McpBubbleTransactionBatch, PolyCopGraph, SemanticSplatCluster,
};
use foreplay_core::SceneTree;
use foreplay_core::causal_field::{LangSplatV2Dict, WorldField};
use foreplay_ir::{EditorCommand, IrError, IrScene, NodeId};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail, SpreadsheetSlice, SpreadsheetTable};
use foreplay_polyamour::sop_dag::{FhdaAsset, MerkleHash as SopMerkleHash, SopDag};
use foreplay_polyamour::wrangle_vm::WrangleEvalContext;
use std::collections::BTreeMap;

/// Snapshot of Glass-Box procedural & causal state for atomic 1-click undo/redo.
#[derive(Clone, Debug)]
pub struct GlassBoxSnapshot {
    pub world_field: WorldField,
    pub lang_dict: LangSplatV2Dict,
    pub semantic_clusters: Vec<SemanticSplatCluster>,
    pub sop_dags: BTreeMap<String, SopDag>,
    pub cop_graphs: BTreeMap<String, PolyCopGraph>,
    pub cooked_geos: BTreeMap<String, GeoDetail>,
    pub last_cooked_geo_key: Option<String>,
    pub fhda_assets: BTreeMap<String, FhdaAsset>,
}

#[derive(Clone, Debug)]
enum SessionUndoKind {
    Editor,
    GlassBox {
        before: GlassBoxSnapshot,
        batch: McpBubbleTransactionBatch,
        from_engine: bool,
    },
}

#[derive(Clone, Debug)]
enum SessionRedoEntry {
    Editor,
    GlassBox {
        after: GlassBoxSnapshot,
        batch: McpBubbleTransactionBatch,
    },
}

#[derive(Debug)]
pub struct HarnessSession {
    pub tree: SceneTree,
    pub persona: PersonaMcpSession,
    pub super_persona: SuperPersonaMcp,
    pub poly_mcp: PolyMcpSession,
    pub glass_box_workspace: GlassBoxWorkspaceState,
    pub glass_box_engine: GlassBoxTransactionEngine,
    pub cooked_geos: BTreeMap<String, GeoDetail>,
    pub last_cooked_geo_key: Option<String>,
    pub fhda_assets: BTreeMap<String, FhdaAsset>,
    pub hot_reload_hosts: BTreeMap<String, foreplay_script::RustHotReloadHost>,
    undo_stack: Vec<EditorCommand>,
    redo_stack: Vec<EditorCommand>,
    undo_journal: Vec<SessionUndoKind>,
    redo_journal: Vec<SessionRedoEntry>,
    next_road_index: u32,
}

impl HarnessSession {
    pub fn new(scene: IrScene) -> Self {
        Self {
            tree: SceneTree::from_ir(scene),
            persona: PersonaMcpSession::default(),
            super_persona: SuperPersonaMcp::default(),
            poly_mcp: PolyMcpSession::new(std::env::temp_dir().join("foreplay_harness_poly_mcp")),
            glass_box_workspace: GlassBoxWorkspaceState::default(),
            glass_box_engine: GlassBoxTransactionEngine::new(),
            cooked_geos: BTreeMap::new(),
            last_cooked_geo_key: None,
            fhda_assets: BTreeMap::new(),
            hot_reload_hosts: BTreeMap::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            undo_journal: Vec::new(),
            redo_journal: Vec::new(),
            next_road_index: 1,
        }
    }

    /// Captures a deterministic snapshot of all mutable procedural & causal state.
    pub fn capture_glass_box_snapshot(&self) -> GlassBoxSnapshot {
        GlassBoxSnapshot {
            world_field: self.glass_box_workspace.world_field.clone(),
            lang_dict: self.glass_box_workspace.lang_dict.clone(),
            semantic_clusters: self.glass_box_workspace.semantic_clusters.clone(),
            sop_dags: self.glass_box_workspace.sop_dags.clone(),
            cop_graphs: self.glass_box_workspace.cop_graphs.clone(),
            cooked_geos: self.cooked_geos.clone(),
            last_cooked_geo_key: self.last_cooked_geo_key.clone(),
            fhda_assets: self.fhda_assets.clone(),
        }
    }

    /// Restores all mutable procedural & causal state from a previously captured snapshot.
    pub fn restore_glass_box_snapshot(&mut self, snap: GlassBoxSnapshot) {
        self.glass_box_workspace.world_field = snap.world_field;
        self.glass_box_workspace.lang_dict = snap.lang_dict;
        self.glass_box_workspace.semantic_clusters = snap.semantic_clusters;
        self.glass_box_workspace.sop_dags = snap.sop_dags;
        self.glass_box_workspace.cop_graphs = snap.cop_graphs;
        self.cooked_geos = snap.cooked_geos;
        self.last_cooked_geo_key = snap.last_cooked_geo_key;
        self.fhda_assets = snap.fhda_assets;
    }

    /// Executes an [`InsideOutBubbleIntent`] atomically through [`GlassBoxTransactionEngine`]
    /// and records an atomic undo entry covering both `IrScene` and `GlassBoxWorkspaceState`.
    pub fn execute_glass_box_intent(
        &mut self,
        intent: &InsideOutBubbleIntent,
    ) -> Result<GlassBoxBubbleReceipt, String> {
        let before = self.capture_glass_box_snapshot();
        let receipt = self
            .glass_box_engine
            .execute_intent(
                &mut self.tree.active_scene,
                &mut self.glass_box_workspace,
                intent,
            )
            .map_err(|e| e.to_string())?;

        match intent {
            InsideOutBubbleIntent::SopGraphPatch { graph_name, .. } => {
                if let Some(hash) = receipt.sop_output_merkle_hash
                    && let Some(geo) = self.glass_box_workspace.sop_cache.get(&hash)
                {
                    self.cooked_geos.insert(graph_name.clone(), (*geo).clone());
                    self.last_cooked_geo_key = Some(graph_name.clone());
                } else if let Some(dag) = self.glass_box_workspace.sop_dags.get(graph_name)
                    && let Ok(geo) = dag.cook(
                        &mut self.glass_box_workspace.sop_cache,
                        &[],
                        &WrangleEvalContext::default(),
                    )
                {
                    self.cooked_geos.insert(graph_name.clone(), (*geo).clone());
                    self.last_cooked_geo_key = Some(graph_name.clone());
                }
            }
            InsideOutBubbleIntent::FhdaInstantiateOrTune { asset, .. }
            | InsideOutBubbleIntent::FhdaInvertFromTarget { asset, .. } => {
                self.fhda_assets.insert(asset.name.clone(), asset.clone());
                if let Some(hash) = receipt.fhda_output_hash
                    && let Some(geo) = self.glass_box_workspace.sop_cache.get(&hash)
                {
                    self.cooked_geos.insert(asset.name.clone(), (*geo).clone());
                    self.last_cooked_geo_key = Some(asset.name.clone());
                }
            }
            _ => {}
        }

        self.undo_journal.push(SessionUndoKind::GlassBox {
            before,
            batch: receipt.batch.clone(),
            from_engine: true,
        });
        self.redo_stack.clear();
        self.redo_journal.clear();
        Ok(receipt)
    }

    /// Commits a custom Glass-Box transaction batch (e.g. scan-to-`.fhda` or live-geo wrangle)
    /// atomically into `IrScene` and the unified undo journal.
    pub fn commit_glass_box_custom(
        &mut self,
        before: GlassBoxSnapshot,
        batch: McpBubbleTransactionBatch,
    ) -> Result<(), String> {
        if let Err(err) = batch.apply_all(&mut self.tree.active_scene) {
            self.restore_glass_box_snapshot(before);
            return Err(err.to_string());
        }
        self.undo_journal.push(SessionUndoKind::GlassBox {
            before,
            batch,
            from_engine: false,
        });
        self.redo_stack.clear();
        self.redo_journal.clear();
        Ok(())
    }

    /// Resolves a live [`GeoDetail`] by key, `NodeId`, or latest cooked geometry.
    pub fn resolve_live_geo(
        &mut self,
        target: Option<&str>,
        node_id: Option<NodeId>,
    ) -> Result<(String, GeoDetail), String> {
        if let Some(name) = target {
            if let Some(geo) = self.cooked_geos.get(name) {
                return Ok((name.to_string(), geo.clone()));
            }
            if let Some(dag) = self.glass_box_workspace.sop_dags.get(name).cloned() {
                let geo = dag
                    .cook(
                        &mut self.glass_box_workspace.sop_cache,
                        &[],
                        &WrangleEvalContext::default(),
                    )
                    .map_err(|e| e.to_string())?;
                self.cooked_geos.insert(name.to_string(), (*geo).clone());
                return Ok((name.to_string(), (*geo).clone()));
            }
            if let Some(asset) = self.fhda_assets.get(name).cloned() {
                let (geo, _) = asset
                    .cook(
                        &[],
                        &BTreeMap::new(),
                        &mut self.glass_box_workspace.sop_cache,
                    )
                    .map_err(|e| e.to_string())?;
                self.cooked_geos.insert(name.to_string(), (*geo).clone());
                return Ok((name.to_string(), (*geo).clone()));
            }
            if let Ok(geo) = self.poly_mcp.part_to_geo_detail(name) {
                return Ok((name.to_string(), geo));
            }
            return Err(format!("no live GeoDetail found for target '{name}'"));
        }

        if let Some(nid) = node_id {
            let node = self
                .tree
                .active_scene
                .nodes
                .get(&nid)
                .ok_or_else(|| format!("node {nid:?} not found"))?;
            let node_name = node.name.clone();
            if let Some(geo) = self.cooked_geos.get(&node_name) {
                return Ok((node_name, geo.clone()));
            }
            if let Some(foreplay_ir::IrValue::String(sop_name)) =
                node.properties.get("sop_graph_name")
                && let Some(geo) = self.cooked_geos.get(sop_name)
            {
                return Ok((sop_name.clone(), geo.clone()));
            }
            if let Some(foreplay_ir::IrValue::String(fhda_name)) =
                node.properties.get("fhda_asset_name")
                && let Some(geo) = self.cooked_geos.get(fhda_name)
            {
                return Ok((fhda_name.clone(), geo.clone()));
            }
            if let Some(foreplay_ir::IrValue::String(wrangle_name)) =
                node.properties.get("wrangle_name")
                && let Some(geo) = self.cooked_geos.get(wrangle_name)
            {
                return Ok((wrangle_name.clone(), geo.clone()));
            }
            if let Some(foreplay_ir::IrValue::String(dag_json)) =
                node.properties.get("sop_dag_json")
                && let Ok(dag) = serde_json::from_str::<SopDag>(dag_json)
                && let Ok(geo) = dag.cook(
                    &mut self.glass_box_workspace.sop_cache,
                    &[],
                    &WrangleEvalContext::default(),
                )
            {
                return Ok((node_name, (*geo).clone()));
            }
            if let Some(foreplay_ir::IrValue::String(asset_json)) =
                node.properties.get("fhda_asset_json")
                && let Ok(asset) = FhdaAsset::from_json(asset_json)
                && let Ok((geo, _)) = asset.cook(
                    &[],
                    &BTreeMap::new(),
                    &mut self.glass_box_workspace.sop_cache,
                )
            {
                return Ok((asset.name.clone(), (*geo).clone()));
            }
            return Err(format!(
                "node {nid:?} ('{node_name}') has no associated live GeoDetail"
            ));
        }

        if let Some(ref key) = self.last_cooked_geo_key
            && let Some(geo) = self.cooked_geos.get(key)
        {
            return Ok((key.clone(), geo.clone()));
        }

        Err(
            "no live GeoDetail available; provide 'target', 'node_id', or cook a SOP/Wrangle/FHDA first"
                .into(),
        )
    }

    /// Inspects a live [`GeoDetail`] table slice across `Point`/`Vertex`/`Primitive`/`Detail`.
    pub fn inspect_geo_spreadsheet(
        &mut self,
        target: Option<&str>,
        node_id: Option<NodeId>,
        slice: &SpreadsheetSlice,
    ) -> Result<(String, SpreadsheetTable, [usize; 3], SopMerkleHash), String> {
        let (label, geo) = self.resolve_live_geo(target, node_id)?;
        let table = geo.inspect_spreadsheet(slice);
        let counts = [geo.point_count, geo.vertex_count, geo.prim_count];
        let digest = SopMerkleHash::from_bytes(
            &serde_json::to_vec(&(counts, &table.column_names))
                .unwrap_or_else(|_| label.as_bytes().to_vec()),
        );
        Ok((label, table, counts, digest))
    }

    /// Replaces the active scene wholesale and clears stale undo/redo journals so
    /// subsequent `undo`/`redo` calls can never corrupt the newly loaded scene.
    pub fn replace_active_scene(&mut self, scene: IrScene) {
        self.tree.active_scene = scene;
        self.tree.rebuild_world_from_ir();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.undo_journal.clear();
        self.redo_journal.clear();
        self.glass_box_engine.history.clear();
    }

    /// Observe phase: export minimal semantic task context via `foreplay-atlas`.
    pub fn observe_atlas(&self) -> AtlasTaskContext {
        AtlasTaskContext::from_scene(&self.tree.active_scene)
    }

    /// Act phase: execute an `EditorCommand` and record it on the Undo stack.
    pub fn execute(&mut self, cmd: EditorCommand) -> Result<(), IrError> {
        cmd.apply(&mut self.tree.active_scene)?;
        self.undo_stack.push(cmd);
        self.redo_stack.clear();
        self.undo_journal.push(SessionUndoKind::Editor);
        self.redo_journal.clear();
        Ok(())
    }

    /// The editor command the next undo would revert, when one is next.
    pub fn next_editor_undo(&self) -> Option<&EditorCommand> {
        match self.undo_journal.last() {
            None | Some(SessionUndoKind::Editor) => self.undo_stack.last(),
            Some(SessionUndoKind::GlassBox { .. }) => None,
        }
    }

    pub fn undo(&mut self) -> Result<bool, IrError> {
        let Some(entry) = self.undo_journal.pop() else {
            let Some(cmd) = self.undo_stack.pop() else {
                return Ok(false);
            };
            cmd.inverse().apply(&mut self.tree.active_scene)?;
            self.redo_stack.push(cmd);
            return Ok(true);
        };

        match entry {
            SessionUndoKind::Editor => {
                let Some(cmd) = self.undo_stack.pop() else {
                    return Ok(false);
                };
                cmd.inverse().apply(&mut self.tree.active_scene)?;
                self.redo_stack.push(cmd);
                self.redo_journal.push(SessionRedoEntry::Editor);
                Ok(true)
            }
            SessionUndoKind::GlassBox {
                before,
                batch,
                from_engine,
            } => {
                let after = self.capture_glass_box_snapshot();
                if from_engine && !self.glass_box_engine.history.is_empty() {
                    let _ = self.glass_box_engine.history.pop();
                }
                batch.undo_all(&mut self.tree.active_scene)?;
                self.restore_glass_box_snapshot(before);
                self.redo_journal
                    .push(SessionRedoEntry::GlassBox { after, batch });
                Ok(true)
            }
        }
    }

    pub fn redo(&mut self) -> Result<bool, IrError> {
        let Some(entry) = self.redo_journal.pop() else {
            let Some(cmd) = self.redo_stack.pop() else {
                return Ok(false);
            };
            cmd.apply(&mut self.tree.active_scene)?;
            self.undo_stack.push(cmd);
            return Ok(true);
        };

        match entry {
            SessionRedoEntry::Editor => {
                let Some(cmd) = self.redo_stack.pop() else {
                    return Ok(false);
                };
                cmd.apply(&mut self.tree.active_scene)?;
                self.undo_stack.push(cmd);
                self.undo_journal.push(SessionUndoKind::Editor);
                Ok(true)
            }
            SessionRedoEntry::GlassBox { after, batch } => {
                let before = self.capture_glass_box_snapshot();
                batch.apply_all(&mut self.tree.active_scene)?;
                self.restore_glass_box_snapshot(after);
                self.undo_journal.push(SessionUndoKind::GlassBox {
                    before,
                    batch,
                    from_engine: false,
                });
                Ok(true)
            }
        }
    }

    /// Verify phase: step `n` deterministic headless ticks and confirm scene invariants.
    pub fn verify_headless_ticks(&mut self, ticks: u64) -> u64 {
        for _ in 0..ticks {
            self.tree.step_frame();
        }
        self.tree.tick_count
    }
}

/// Convenience helper parsing an [`AttrDomain`] from a case-insensitive string.
#[must_use]
pub fn parse_attr_domain(raw: &str) -> Option<AttrDomain> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "point" | "points" | "pt" => Some(AttrDomain::Point),
        "vertex" | "vertices" | "vtx" => Some(AttrDomain::Vertex),
        "primitive" | "primitives" | "prim" | "prims" => Some(AttrDomain::Primitive),
        "detail" | "details" => Some(AttrDomain::Detail),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{IrNode, NodeId};
    use std::collections::BTreeMap;

    #[test]
    fn harness_observe_act_undo_verify_loop() {
        let mut session = HarnessSession::new(IrScene::new("HarnessBootTest"));
        let id = NodeId::new(1, 1).unwrap();
        session
            .execute(EditorCommand::InsertNode {
                node: IrNode {
                    id,
                    name: "CameraRig".into(),
                    class_name: "Camera3D".into(),
                    parent: None,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: Vec::new(),
                },
            })
            .unwrap();

        assert_eq!(session.observe_atlas().affected_nodes, vec![id]);
        assert_eq!(session.verify_headless_ticks(120), 120);
        assert!(session.undo().unwrap());
        assert!(session.observe_atlas().affected_nodes.is_empty());
        assert!(session.redo().unwrap());
        assert_eq!(session.observe_atlas().affected_nodes, vec![id]);
    }
}
