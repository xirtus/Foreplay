// SPDX-License-Identifier: GPL-3.0-only
//! Live `CausalField` & `PhysTalk` Director Strip (`foreplay-editor`).
//!
//! Inspects and paints `WorldFieldCell32` (`temperature`, `moisture`, `liquid_fraction`,
//! `compaction`, `fuel`, `carbonization`) and triggers bounded `PhysTalkCommand` +
//! `LangSplat V2` spatial queries in live preview.
//!
//! CRITICAL `AGENTS.md` §1 RULE: Every scene mutation routes strictly through
//! `ForeplayEditorApp::execute_command(EditorCommand)` / `McpBubbleTransactionBatch`.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use egui::{Color32, DragValue, RichText, Slider, Ui};
use foreplay_atlas::diegetic_mcp_director::{
    InsideOutBubbleIntent, ResolvedCausalTarget, SemanticSpatialQuery, SemanticSplatCluster,
    build_default_causal_semantic_dict, plan_inside_out_mcp_intent,
    resolve_langsplat_spatial_query,
};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_ALL, FIELD_CHUNK_CELLS, FieldCellCoord, FieldChunk3D, LangSplatV2Dict,
    PhysTalkCommand, ResponseCardId, ResponseEnv, ResponseEvaluation, ResponsePalette, WorldField,
    WorldFieldCell32, WorldFieldCellUnpacked,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use serde::{Deserialize, Serialize};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI,
    STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_TEXT_MUTED,
};

/// Legacy region snapshot entry accepted when opening an older scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CausalFieldSnapshotEntry {
    pub coord: [i32; 3],
    pub unpacked: WorldFieldCellUnpacked,
}

#[derive(Serialize, Deserialize)]
struct CausalFieldSnapshot {
    cell_size_m: f32,
    epoch: u16,
    tick_count: u64,
    chunks: Vec<FieldChunk3D>,
}

impl CausalFieldSnapshot {
    fn into_field(self) -> Option<WorldField> {
        if !self.cell_size_m.is_finite()
            || self.cell_size_m <= 0.0
            || self
                .chunks
                .iter()
                .any(|chunk| chunk.cells.len() != FIELD_CHUNK_CELLS)
        {
            return None;
        }
        let count = self.chunks.len();
        let chunks: BTreeMap<_, _> = self
            .chunks
            .into_iter()
            .map(|chunk| (chunk.coord, chunk))
            .collect();
        (chunks.len() == count).then_some(WorldField {
            cell_size_m: self.cell_size_m,
            epoch: self.epoch,
            tick_count: self.tick_count,
            chunks,
        })
    }
}

fn seed_world_field(clusters: &[SemanticSplatCluster]) -> WorldField {
    let mut field = WorldField::new(1.0);
    for cluster in clusters {
        let coord = field.world_to_cell(Vec3::from_array(cluster.position));
        field.set_cell(coord, WorldFieldCell32::with_card(cluster.card_id, 18.0));
    }
    field.set_cell(
        FieldCellCoord { x: 0, y: 0, z: 0 },
        WorldFieldCell32::with_card(ResponseCardId::DryTimber, 20.0),
    );
    field
}

/// Persistent editor state for the live `CausalField` & `PhysTalk` Director Strip.
#[derive(Clone, Debug)]
pub struct CausalFieldDirectorState {
    pub world_field: WorldField,
    pub palette: ResponsePalette,
    pub env: ResponseEnv,
    pub lang_dict: LangSplatV2Dict,
    pub semantic_clusters: Vec<SemanticSplatCluster>,
    pub selected_coord: FieldCellCoord,
    pub brush_card: ResponseCardId,
    pub brush_radius_m: f32,
    pub paint_temperature_c: f32,
    pub paint_moisture: f32,
    pub paint_liquid_fraction: f32,
    pub paint_compaction: f32,
    pub paint_fuel: f32,
    pub paint_carbonization: f32,
    pub step_dt_s: f32,
    pub langsplat_query: String,
    pub langsplat_downwind_origin: [f32; 3],
    pub langsplat_wind_xz: [f32; 2],
    pub langsplat_max_distance_m: f32,
    pub last_resolved_targets: Vec<ResolvedCausalTarget>,
    pub last_causal_node_id: Option<NodeId>,
    pub last_synced_digest_prop: Option<i64>,
    pub last_status: String,
}

impl Default for CausalFieldDirectorState {
    fn default() -> Self {
        let palette = ResponsePalette::curated_default();
        let (lang_dict, semantic_clusters) = build_default_causal_semantic_dict();
        let world_field = seed_world_field(&semantic_clusters);
        let origin_coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        let origin_cell = world_field
            .get_cell(origin_coord)
            .expect("field origin is seeded");
        let u = origin_cell.unpack_all();
        let digest = world_field.digest_fnv1a();

        Self {
            world_field,
            palette,
            env: ResponseEnv::default(),
            lang_dict,
            semantic_clusters,
            selected_coord: origin_coord,
            brush_card: ResponseCardId::DryTimber,
            brush_radius_m: 1.5,
            paint_temperature_c: u.temperature_c,
            paint_moisture: u.moisture,
            paint_liquid_fraction: u.liquid_fraction,
            paint_compaction: u.compaction,
            paint_fuel: u.fuel,
            paint_carbonization: u.carbonization,
            step_dt_s: 0.25,
            langsplat_query: "dry pine needles downwind of campfire".into(),
            langsplat_downwind_origin: [0.0, 0.0, 0.0],
            langsplat_wind_xz: [1.0, 0.25],
            langsplat_max_distance_m: 25.0,
            last_resolved_targets: Vec::new(),
            last_causal_node_id: None,
            last_synced_digest_prop: None,
            last_status: format!("CausalField ready (digest {:016x})", digest),
        }
    }
}

impl CausalFieldDirectorState {
    /// Reads the currently selected cell (or default cell) and its evaluated constitutive/optical/acoustic response.
    pub fn inspect_selected_cell(&self) -> (WorldFieldCellUnpacked, ResponseEvaluation) {
        let cell = self
            .world_field
            .get_cell(self.selected_coord)
            .copied()
            .unwrap_or_else(|| WorldFieldCell32::with_card(self.brush_card, 18.0));
        let card = self.palette.get(cell.response_palette_id());
        let eval = card.evaluate(&cell, &self.env);
        (cell.unpack_all(), eval)
    }

    /// Pulls editor brush sliders from the currently inspected cell.
    pub fn load_brush_from_selected_cell(&mut self) {
        let (u, _) = self.inspect_selected_cell();
        self.paint_temperature_c = u.temperature_c;
        self.paint_moisture = u.moisture;
        self.paint_liquid_fraction = u.liquid_fraction;
        self.paint_compaction = u.compaction;
        self.paint_fuel = u.fuel;
        self.paint_carbonization = u.carbonization;
        if let Some(card) = ResponseCardId::from_u16(u.response_palette_id) {
            self.brush_card = card;
        }
    }

    /// Serializes the packed, sparse field so command history restores its exact state.
    fn encode_snapshot_json(&self) -> String {
        serde_json::to_string(&CausalFieldSnapshot {
            cell_size_m: self.world_field.cell_size_m,
            epoch: self.world_field.epoch,
            tick_count: self.world_field.tick_count,
            chunks: self.world_field.chunks.values().cloned().collect(),
        })
        .expect("packed world field serializes to JSON")
    }
}

/// Synchronizes `app.causal_field_state.world_field` when Undo/Redo changes `"CausalFieldVolume"` properties.
pub fn sync_causal_field_from_scene(app: &mut ForeplayEditorApp) {
    let causal_node = app
        .causal_field_state
        .last_causal_node_id
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .or_else(|| {
            app.session
                .tree
                .active_scene
                .nodes
                .values()
                .find(|n| n.class_name == "CausalFieldVolume")
        });

    let Some(node) = causal_node else {
        if app.causal_field_state.last_causal_node_id.take().is_some() {
            app.causal_field_state.world_field =
                seed_world_field(&app.causal_field_state.semantic_clusters);
            app.causal_field_state.last_synced_digest_prop = None;
        }
        return;
    };
    let digest_prop = match node.properties.get("world_field_digest_after") {
        Some(IrValue::I64(d)) => Some(*d),
        _ => None,
    };
    if Some(node.id) == app.causal_field_state.last_causal_node_id
        && digest_prop == app.causal_field_state.last_synced_digest_prop
    {
        return;
    }

    let field = match node.properties.get("causal_cells_snapshot_json") {
        Some(IrValue::String(json)) => serde_json::from_str::<CausalFieldSnapshot>(json)
            .ok()
            .and_then(CausalFieldSnapshot::into_field)
            .or_else(|| {
                let entries = serde_json::from_str::<Vec<CausalFieldSnapshotEntry>>(json).ok()?;
                let mut field = seed_world_field(&app.causal_field_state.semantic_clusters);
                for entry in entries {
                    let [x, y, z] = entry.coord;
                    field.set_cell(
                        FieldCellCoord { x, y, z },
                        WorldFieldCell32::from_unpacked(&entry.unpacked),
                    );
                }
                Some(field)
            }),
        _ => Some(seed_world_field(&app.causal_field_state.semantic_clusters)),
    };
    if let Some(field) = field {
        app.causal_field_state.world_field = field;
        app.causal_field_state.last_synced_digest_prop = digest_prop;
        app.causal_field_state.last_causal_node_id = Some(node.id);
    }
}

fn ensure_causal_volume_node_commands(
    app: &ForeplayEditorApp,
    props: Vec<(String, IrValue)>,
) -> (NodeId, Vec<EditorCommand>) {
    let existing = app
        .causal_field_state
        .last_causal_node_id
        .filter(|id| app.session.tree.active_scene.nodes.contains_key(id))
        .or_else(|| {
            app.session
                .tree
                .active_scene
                .nodes
                .values()
                .find(|n| n.class_name == "CausalFieldVolume")
                .map(|n| n.id)
        });

    let mut commands = Vec::new();
    let node_id = match existing {
        Some(id) => id,
        None => {
            let next_idx = app
                .session
                .tree
                .active_scene
                .nodes
                .keys()
                .map(|k| k.index)
                .max()
                .unwrap_or(0)
                + 1;
            let new_id = NodeId::new(next_idx, 1).expect("valid causal node id");
            let mut base_props = BTreeMap::new();
            base_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
            base_props.insert("scale".into(), IrValue::Vec3([8.0, 2.0, 8.0]));
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: new_id,
                    name: "CausalFieldVolume".into(),
                    class_name: "CausalFieldVolume".into(),
                    parent: None,
                    instance_scene: None,
                    properties: base_props,
                    groups: vec!["causal_field".into()],
                },
            });
            new_id
        }
    };

    let existing_node = app.session.tree.active_scene.nodes.get(&node_id);
    for (key, val) in props {
        let old_value = existing_node.and_then(|n| n.properties.get(&key)).cloned();
        commands.push(EditorCommand::SetProperty {
            node_id,
            key,
            old_value,
            new_value: Some(val),
        });
    }
    (node_id, commands)
}

/// Paints `WorldFieldCell32` channels (`temperature`, `moisture`, `liquid_fraction`,
/// `compaction`, `fuel`, `carbonization`) at `coord` and commits atomically via `EditorCommand`.
pub fn paint_world_field_cell(
    app: &mut ForeplayEditorApp,
    coord: FieldCellCoord,
    card: ResponseCardId,
    temperature_c: f32,
    moisture: f32,
    liquid_fraction: f32,
    compaction: f32,
    fuel: f32,
    carbonization: f32,
) -> Result<WorldFieldCell32, String> {
    if !temperature_c.is_finite()
        || !moisture.is_finite()
        || !liquid_fraction.is_finite()
        || !compaction.is_finite()
        || !fuel.is_finite()
        || !carbonization.is_finite()
    {
        return Err("CausalField channel values must be finite".into());
    }

    sync_causal_field_from_scene(app);

    let digest_before = app.causal_field_state.world_field.digest_fnv1a();

    let mut unpacked = app
        .causal_field_state
        .world_field
        .get_cell(coord)
        .copied()
        .unwrap_or_else(|| WorldFieldCell32::with_card(card, temperature_c))
        .unpack_all();

    unpacked.temperature_c = temperature_c.clamp(-200.0, 3500.0);
    unpacked.moisture = moisture.clamp(0.0, 1.0);
    unpacked.liquid_fraction = liquid_fraction.clamp(0.0, 1.0);
    unpacked.compaction = compaction.clamp(0.0, 1.0);
    unpacked.fuel = fuel.clamp(0.0, 1.0);
    unpacked.carbonization = carbonization.clamp(0.0, 1.0);
    unpacked.response_palette_id = card.as_u16();
    unpacked.semantic_dict_id = card.as_u16();
    unpacked.active_tier = ActiveTier::Hz30;
    unpacked.dirty_bits = DIRTY_ALL;

    let cell = WorldFieldCell32::from_unpacked(&unpacked);
    app.causal_field_state.world_field.set_cell(coord, cell);
    app.causal_field_state.selected_coord = coord;
    app.causal_field_state.brush_card = card;

    let digest_after = app.causal_field_state.world_field.digest_fnv1a();
    let next_snapshot_json = app.causal_field_state.encode_snapshot_json();

    let props = vec![
        (
            "causal_cells_snapshot_json".into(),
            IrValue::String(next_snapshot_json),
        ),
        (
            "causal_painted_coord".into(),
            IrValue::String(format!("{},{},{}", coord.x, coord.y, coord.z)),
        ),
        (
            "causal_painted_card".into(),
            IrValue::String(card.name().into()),
        ),
        (
            "world_field_digest_before".into(),
            IrValue::I64(digest_before as i64),
        ),
        (
            "world_field_digest_after".into(),
            IrValue::I64(digest_after as i64),
        ),
    ];

    let (node_id, commands) = ensure_causal_volume_node_commands(app, props);

    app.execute_command(EditorCommand::Batch {
        label: format!("PaintCausalCell({},{},{})", coord.x, coord.y, coord.z),
        commands,
    });
    app.causal_field_state.last_causal_node_id = Some(node_id);
    app.causal_field_state.last_synced_digest_prop = Some(digest_after as i64);
    app.causal_field_state.last_status = format!(
        "Painted {} @ ({},{},{}) T={:.1}°C M={:.2} L={:.2} C={:.2} F={:.2} Char={:.2}",
        card.name(),
        coord.x,
        coord.y,
        coord.z,
        cell.temperature_c(),
        cell.moisture(),
        cell.liquid_fraction(),
        cell.compaction(),
        cell.fuel(),
        cell.carbonization()
    );
    Ok(cell)
}

/// Executes a bounded `PhysTalkCommand` + optional `LangSplat V2` spatial query via
/// `InsideOutBubbleIntent::PhysTalkCausalIntervention` and commits atomically via `EditorCommand`.
pub fn dispatch_phystalk_intervention(
    app: &mut ForeplayEditorApp,
    label: &str,
    cmd: PhysTalkCommand,
    semantic_query: Option<SemanticSpatialQuery>,
    step_after_apply_s: Option<f32>,
) -> Result<Vec<ResolvedCausalTarget>, String> {
    sync_causal_field_from_scene(app);

    let digest_before = app.causal_field_state.world_field.digest_fnv1a();

    let resolved = match semantic_query.as_ref() {
        Some(q) => resolve_langsplat_spatial_query(
            &app.causal_field_state.lang_dict,
            None,
            q,
            &app.causal_field_state.semantic_clusters,
        ),
        None => Vec::new(),
    };

    app.causal_field_state.world_field.apply_command(&cmd);
    if let Some(dt_s) = step_after_apply_s
        && dt_s.is_finite()
        && dt_s > 0.0
    {
        app.causal_field_state.world_field.step(
            dt_s,
            &app.causal_field_state.palette,
            &app.causal_field_state.env,
        );
    }

    let digest_after = app.causal_field_state.world_field.digest_fnv1a();
    let next_snapshot_json = app.causal_field_state.encode_snapshot_json();

    let target_node = app
        .causal_field_state
        .last_causal_node_id
        .filter(|id| app.session.tree.active_scene.nodes.contains_key(id));

    let intent = InsideOutBubbleIntent::PhysTalkCausalIntervention {
        target_scene_node: target_node,
        label: label.to_string(),
        semantic_query,
        commands: vec![cmd],
        step_after_apply_s,
    };

    let mut batch = plan_inside_out_mcp_intent(&app.session.tree.active_scene, &intent)
        .map_err(|e| e.to_string())?;

    let causal_node_id = target_node.unwrap_or_else(|| {
        batch
            .blast_radius_node_ids
            .first()
            .copied()
            .unwrap_or_else(|| NodeId::new(1, 1).expect("valid id"))
    });

    let old_snap_prop = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&causal_node_id)
        .and_then(|n| n.properties.get("causal_cells_snapshot_json").cloned());

    let old_digest_prop = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&causal_node_id)
        .and_then(|n| n.properties.get("world_field_digest_after").cloned());

    batch.commands.push(EditorCommand::SetProperty {
        node_id: causal_node_id,
        key: "causal_cells_snapshot_json".into(),
        old_value: old_snap_prop,
        new_value: Some(IrValue::String(next_snapshot_json)),
    });
    batch.commands.push(EditorCommand::SetProperty {
        node_id: causal_node_id,
        key: "world_field_digest_after".into(),
        old_value: old_digest_prop,
        new_value: Some(IrValue::I64(digest_after as i64)),
    });

    app.execute_command(batch.as_editor_batch());
    app.causal_field_state.last_causal_node_id = Some(causal_node_id);
    app.causal_field_state.last_synced_digest_prop = Some(digest_after as i64);
    app.causal_field_state.last_resolved_targets = resolved.clone();
    app.causal_field_state.load_brush_from_selected_cell();
    app.causal_field_state.last_status = format!(
        "PhysTalk '{label}' applied ({} LangSplat hits, digest {:016x} -> {:016x})",
        resolved.len(),
        digest_before,
        digest_after
    );
    app.log(
        LogLevel::Command,
        app.causal_field_state.last_status.clone(),
    );
    Ok(resolved)
}

/// Runs a read-only `LangSplat V2` open-vocabulary spatial query against the current clusters.
pub fn run_langsplat_spatial_query(
    app: &mut ForeplayEditorApp,
    query_text: &str,
) -> Vec<ResolvedCausalTarget> {
    let query = SemanticSpatialQuery {
        query_text: query_text.to_string(),
        downwind_of: Some(app.causal_field_state.langsplat_downwind_origin),
        wind_dir_xz: app.causal_field_state.langsplat_wind_xz,
        max_distance_m: app.causal_field_state.langsplat_max_distance_m,
        top_k: 4,
    };
    let hits = resolve_langsplat_spatial_query(
        &app.causal_field_state.lang_dict,
        None,
        &query,
        &app.causal_field_state.semantic_clusters,
    );
    app.causal_field_state.last_resolved_targets = hits.clone();
    if let Some(top) = hits.first() {
        let c = app
            .causal_field_state
            .world_field
            .world_to_cell(Vec3::from_array(top.position));
        app.causal_field_state.selected_coord = c;
        app.causal_field_state.load_brush_from_selected_cell();
        app.causal_field_state.last_status = format!(
            "LangSplat V2 top hit: '{}' ({:?}) @ [{:.1}, {:.1}, {:.1}] score={:.3}",
            top.label, top.card_id, top.position[0], top.position[1], top.position[2], top.score
        );
    } else {
        app.causal_field_state.last_status =
            "LangSplat V2 query returned 0 downwind clusters".into();
    }
    hits
}

/// Renders the compact/interactive `CausalField` & `PhysTalk` Director Strip inside any dock.
pub fn show_director_strip(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    sync_causal_field_from_scene(app);

    egui::Frame::group(ui.style())
        .fill(STUDIO_OBSIDIAN_CARD)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🔥 CausalField & PhysTalk Director Strip")
                        .strong()
                        .color(CHROMA_GOLD_POLYAMOUR),
                );
                let digest = app.causal_field_state.world_field.digest_fnv1a();
                ui.colored_label(
                    CHROMA_CYAN_2D,
                    format!("Digest: {:012x}", digest & 0xFFFF_FFFF_FFFF),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    &app.causal_field_state.last_status,
                );
            });

            let (cell_u, eval) = app.causal_field_state.inspect_selected_cell();
            let card_name = ResponseCardId::from_u16(cell_u.response_palette_id)
                .map_or("Unknown", ResponseCardId::name);

            // Row 1: Cell coordinate & live WorldFieldCell32 readout
            ui.horizontal_wrapped(|ui| {
                ui.label("Cell:");
                let mut cx = app.causal_field_state.selected_coord.x;
                let mut cy = app.causal_field_state.selected_coord.y;
                let mut cz = app.causal_field_state.selected_coord.z;
                let rx = ui.add(DragValue::new(&mut cx).speed(1).prefix("X:"));
                let ry = ui.add(DragValue::new(&mut cy).speed(1).prefix("Y:"));
                let rz = ui.add(DragValue::new(&mut cz).speed(1).prefix("Z:"));
                if rx.changed() || ry.changed() || rz.changed() {
                    app.causal_field_state.selected_coord = FieldCellCoord {
                        x: cx,
                        y: cy,
                        z: cz,
                    };
                    app.causal_field_state.load_brush_from_selected_cell();
                }

                ui.colored_label(CHROMA_MINT_UI, format!("Card: {card_name}"));
                ui.colored_label(
                    CHROMA_CORAL_3D,
                    format!(
                        "μ={:.2} | Wet={:.2} | Coat={:.2} | Emit={:.2}",
                        eval.friction_mu,
                        eval.wetness,
                        eval.clearcoat_strength,
                        eval.emissive_intensity
                    ),
                );
            });

            // Row 2: Paintable WorldFieldCell32 channels
            ui.horizontal_wrapped(|ui| {
                ui.label("Card:");
                egui::ComboBox::from_id_salt("causal_card_combo")
                    .selected_text(app.causal_field_state.brush_card.name())
                    .show_ui(ui, |ui| {
                        for &c in &ResponseCardId::ALL {
                            ui.selectable_value(
                                &mut app.causal_field_state.brush_card,
                                c,
                                c.name(),
                            );
                        }
                    });
                ui.add(
                    Slider::new(
                        &mut app.causal_field_state.paint_temperature_c,
                        -40.0..=900.0,
                    )
                    .text("Temp°C"),
                );
                ui.add(
                    Slider::new(&mut app.causal_field_state.paint_moisture, 0.0..=1.0)
                        .text("Moist"),
                );
                ui.add(
                    Slider::new(&mut app.causal_field_state.paint_liquid_fraction, 0.0..=1.0)
                        .text("Liq"),
                );
                ui.add(
                    Slider::new(&mut app.causal_field_state.paint_compaction, 0.0..=1.0)
                        .text("Comp"),
                );
                ui.add(Slider::new(&mut app.causal_field_state.paint_fuel, 0.0..=1.0).text("Fuel"));
                ui.add(
                    Slider::new(&mut app.causal_field_state.paint_carbonization, 0.0..=1.0)
                        .text("Char"),
                );

                if ui.button("🎨 Paint Cell").clicked() {
                    let coord = app.causal_field_state.selected_coord;
                    let card = app.causal_field_state.brush_card;
                    let t = app.causal_field_state.paint_temperature_c;
                    let m = app.causal_field_state.paint_moisture;
                    let l = app.causal_field_state.paint_liquid_fraction;
                    let c = app.causal_field_state.paint_compaction;
                    let f = app.causal_field_state.paint_fuel;
                    let ch = app.causal_field_state.paint_carbonization;
                    let _ = paint_world_field_cell(app, coord, card, t, m, l, c, f, ch);
                }
            });

            // Row 3: Bounded PhysTalkCommand verbs + LangSplat V2 spatial query
            let center = app
                .causal_field_state
                .world_field
                .cell_center(app.causal_field_state.selected_coord);
            let radius_m = app.causal_field_state.brush_radius_m;
            let dt_s = app.causal_field_state.step_dt_s;

            ui.horizontal_wrapped(|ui| {
                ui.label("Radius:");
                ui.add(
                    DragValue::new(&mut app.causal_field_state.brush_radius_m)
                        .speed(0.1)
                        .range(0.25..=25.0)
                        .suffix("m"),
                );

                if ui.button("🔥 Ignite").clicked() {
                    let _ = dispatch_phystalk_intervention(
                        app,
                        "IgniteStimulus",
                        PhysTalkCommand::IgniteStimulus {
                            center,
                            radius_m,
                            temperature_c: 480.0,
                            fuel_boost: 0.45,
                        },
                        None,
                        Some(dt_s),
                    );
                }
                if ui.button("💧 Inject Moisture").clicked() {
                    let _ = dispatch_phystalk_intervention(
                        app,
                        "InjectMoisture",
                        PhysTalkCommand::InjectMoisture {
                            center,
                            radius_m,
                            delta_moisture: 0.45,
                            delta_water_depth_m: 0.15,
                        },
                        None,
                        Some(dt_s),
                    );
                }
                if ui.button("☀ Heat +120°C").clicked() {
                    let _ = dispatch_phystalk_intervention(
                        app,
                        "InjectHeat",
                        PhysTalkCommand::InjectHeat {
                            center,
                            radius_m,
                            delta_temp_c: 120.0,
                            max_temp_c: 900.0,
                        },
                        None,
                        Some(dt_s),
                    );
                }
                if ui.button("⛏ Carve Trench").clicked() {
                    let _ = dispatch_phystalk_intervention(
                        app,
                        "CarveTrench",
                        PhysTalkCommand::CarveTrench {
                            start: center - Vec3::new(radius_m, 0.0, 0.0),
                            end: center + Vec3::new(radius_m, 0.0, 0.0),
                            half_width_m: 0.75,
                            depth_m: 0.35,
                            looseness_boost: 0.4,
                        },
                        None,
                        Some(dt_s),
                    );
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.colored_label(CHROMA_MAGENTA_AI, "LangSplat V2:");
                ui.text_edit_singleline(&mut app.causal_field_state.langsplat_query);
                if ui.button("🔎 Query Spatial").clicked() {
                    let q = app.causal_field_state.langsplat_query.clone();
                    run_langsplat_spatial_query(app, &q);
                }
                if ui.button("⚡ Query + Ignite Target").clicked() {
                    let q_text = app.causal_field_state.langsplat_query.clone();
                    let hits = run_langsplat_spatial_query(app, &q_text);
                    if let Some(hit) = hits.first() {
                        let query = SemanticSpatialQuery {
                            query_text: q_text,
                            downwind_of: Some(app.causal_field_state.langsplat_downwind_origin),
                            wind_dir_xz: app.causal_field_state.langsplat_wind_xz,
                            max_distance_m: app.causal_field_state.langsplat_max_distance_m,
                            top_k: 4,
                        };
                        let _ = dispatch_phystalk_intervention(
                            app,
                            "LangSplatIgnite",
                            PhysTalkCommand::IgniteStimulus {
                                center: Vec3::from_array(hit.position),
                                radius_m: 2.0,
                                temperature_c: 420.0,
                                fuel_boost: 0.3,
                            },
                            Some(query),
                            Some(dt_s),
                        );
                    }
                }
            });

            if !app.causal_field_state.last_resolved_targets.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for hit in &app.causal_field_state.last_resolved_targets {
                        ui.colored_label(
                            Color32::from_rgb(0x9b, 0xe7, 0xff),
                            format!(
                                "• {} ({:?}, {:.2}) @ [{:.1},{:.1},{:.1}]",
                                hit.label,
                                hit.card_id,
                                hit.score,
                                hit.position[0],
                                hit.position[1],
                                hit.position[2]
                            ),
                        );
                    }
                });
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_field_cell32_paint_phystalk_and_langsplat_v2_round_trip_via_editor_command() {
        let mut app = ForeplayEditorApp::new("CausalFieldDirectorTest");
        app.populate_starter_scene();

        let digest_initial = app.causal_field_state.world_field.digest_fnv1a();
        let coord = FieldCellCoord { x: 2, y: 0, z: -1 };
        let painted = paint_world_field_cell(
            &mut app,
            coord,
            ResponseCardId::DryPineNeedles,
            180.0,
            0.08,
            0.02,
            0.65,
            0.90,
            0.12,
        )
        .expect("paint WorldFieldCell32");
        assert!(painted.fuel() > 0.7);
        assert!(painted.temperature_c() > 100.0);
        let painted_digest = app.causal_field_state.world_field.digest_fnv1a();

        let causal_node_id = app
            .causal_field_state
            .last_causal_node_id
            .expect("causal node inserted");
        assert!(
            app.session
                .tree
                .active_scene
                .nodes
                .get(&causal_node_id)
                .and_then(|n| n.properties.get("causal_cells_snapshot_json"))
                .is_some()
        );

        let hits = run_langsplat_spatial_query(&mut app, "dry pine litter");
        assert!(
            !hits.is_empty(),
            "LangSplat V2 query should match seeded downwind pine cluster"
        );

        let query = SemanticSpatialQuery {
            query_text: "dry pine".into(),
            downwind_of: Some(app.causal_field_state.langsplat_downwind_origin),
            wind_dir_xz: app.causal_field_state.langsplat_wind_xz,
            max_distance_m: 120.0,
            top_k: 4,
        };
        let resolved = dispatch_phystalk_intervention(
            &mut app,
            "TestIgnite",
            PhysTalkCommand::IgniteStimulus {
                center: Vec3::from_array(hits[0].position),
                radius_m: 3.0,
                temperature_c: 420.0,
                fuel_boost: 0.2,
            },
            Some(query),
            Some(0.05),
        )
        .expect("PhysTalk intervention succeeds");
        assert!(!resolved.is_empty());

        // Undo restores WorldField snapshot cleanly
        app.undo();
        sync_causal_field_from_scene(&mut app);
        assert_eq!(
            app.causal_field_state.world_field.digest_fnv1a(),
            painted_digest
        );
        app.undo();
        sync_causal_field_from_scene(&mut app);
        assert_eq!(
            app.causal_field_state.world_field.digest_fnv1a(),
            digest_initial
        );
    }
}
