// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay Canvas & Visual Node-Graph Dock (`foreplay-editor`).
//!
//! Surfaces `foreplay_atlas::foreplay_canvas::CanvasWorkspace` inside the editor
//! with Studio Obsidian Pro liquid-glass progressive disclosure (`<= 5` primary
//! toolshelf pills), interactive 2D card/deck/DAG node-graph visualization with
//! directed cubic-Bezier edges, 3D spatial pin list, MCP tool catalog summary,
//! and 1-click atomic Undo/Redo transactions bridged to `foreplay_ir::IrScene`.

use std::collections::BTreeMap;

use egui::epaint::CubicBezierShape;
use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, TextEdit, Ui, Vec2,
};
use foreplay_atlas::arbor_canvas::{
    compile_arbor_canvas_to_commands, compile_arbor_canvas_to_commands_in_scene,
};
use foreplay_atlas::foreplay_canvas::{
    CameraPose3D, CanvasAgentAction, CanvasCard, CanvasCardId, CanvasCardKind, CanvasError,
    CanvasLink, CanvasLinkId, CanvasWorkspace, GeneratedAssetKind, SpatialPin3D, SpatialPinId,
    ViewportPassKind, canvas_mcp_tool_catalog,
};
use foreplay_ir::{EditorCommand, IrScene};

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM,
    COLOR_ACCENT_BLUE, COLOR_BORDER, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED,
    COLOR_WARN_YELLOW, SEXOS_GLASS_CARD, STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_BORDER,
    STUDIO_OBSIDIAN_CANVAS, STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Hard progressive-disclosure cap on primary liquid-glass toolshelf pills.
pub const MAX_PRIMARY_TOOL_PILLS: usize = 5;

/// Primary liquid-glass toolshelf pills surfaced on the Foreplay Canvas dock.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CanvasPrimaryToolPill {
    Prompt,
    Capture,
    Pin3D,
    Place,
    UndoRedo,
}

impl CanvasPrimaryToolPill {
    /// Canonical ordered set of primary toolshelf pills (`<= 5`).
    pub const ALL: [Self; MAX_PRIMARY_TOOL_PILLS] = [
        Self::Prompt,
        Self::Capture,
        Self::Pin3D,
        Self::Place,
        Self::UndoRedo,
    ];

    /// Human-readable short label rendered inside the liquid-glass pill.
    pub fn label(self) -> &'static str {
        match self {
            Self::Prompt => "Prompt",
            Self::Capture => "Capture",
            Self::Pin3D => "Pin 3D",
            Self::Place => "Place",
            Self::UndoRedo => "Undo/Redo",
        }
    }

    /// Semantic accent chroma associated with this primary tool pill.
    pub fn accent(self) -> Color32 {
        match self {
            Self::Prompt => CHROMA_MAGENTA_AI,
            Self::Capture => CHROMA_CORAL_3D,
            Self::Pin3D => CHROMA_GOLD_POLYAMOUR,
            Self::Place => CHROMA_EMERALD_THREEJS,
            Self::UndoRedo => STUDIO_OBSIDIAN_ACCENT,
        }
    }
}

/// Persistent UI and workspace state for the Foreplay Canvas & Visual Node-Graph Dock.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasDockState {
    pub workspace: CanvasWorkspace,
    pub selected_card: Option<u64>,
    pub zoom: f32,
    pub pan: [f32; 2],
    pub prompt_draft: String,
    pub status_toast: Option<String>,
    pub selected_pin: Option<u64>,
    pub prompt_drawer_open: bool,
    pub last_primary_pill_count: usize,
}

impl Default for CanvasDockState {
    fn default() -> Self {
        Self::new(CanvasWorkspace::new("foreplay-canvas", "Foreplay Canvas"))
    }
}

impl CanvasDockState {
    /// Creates dock state wrapping an existing `CanvasWorkspace`.
    pub fn new(workspace: CanvasWorkspace) -> Self {
        Self {
            workspace,
            selected_card: None,
            zoom: 1.0,
            pan: [0.0, 0.0],
            prompt_draft: "Weathered timber watchtower overlooking pine ridge".into(),
            status_toast: None,
            selected_pin: None,
            prompt_drawer_open: false,
            last_primary_pill_count: 0,
        }
    }

    /// Allocates the next deterministic unused `CanvasCardId` across all boards.
    fn next_card_id(&self) -> CanvasCardId {
        let max_id = self
            .workspace
            .boards
            .values()
            .flat_map(|b| b.cards.keys().map(|id| id.0))
            .max()
            .unwrap_or(0);
        CanvasCardId(max_id.saturating_add(1))
    }

    /// Allocates the next deterministic unused `CanvasLinkId` across all boards.
    fn next_link_id(&self) -> CanvasLinkId {
        let max_id = self
            .workspace
            .boards
            .values()
            .flat_map(|b| b.links.keys().map(|id| id.0))
            .max()
            .unwrap_or(0);
        CanvasLinkId(max_id.saturating_add(1))
    }

    /// Allocates the next deterministic unused `SpatialPinId` across all boards.
    fn next_pin_id(&self) -> SpatialPinId {
        let max_id = self
            .workspace
            .boards
            .values()
            .flat_map(|b| b.spatial_pins.keys().map(|id| id.0))
            .max()
            .unwrap_or(0);
        SpatialPinId(max_id.saturating_add(1))
    }

    /// Computes a staggered 2D position for newly added cards on the active board.
    fn next_card_position(&self) -> [f32; 2] {
        let count = self
            .workspace
            .active_board()
            .map_or(0, |board| board.cards.len());
        let col = (count % 3) as f32;
        let row = (count / 3) as f32;
        [36.0 + col * 320.0, 36.0 + row * 210.0]
    }

    /// Commits a `Prompt` card from `self.prompt_draft` into the active board.
    pub fn add_prompt_card(&mut self) -> Result<CanvasCardId, CanvasError> {
        let board_id = self.workspace.active_board_id;
        let card_id = self.next_card_id();
        let prompt_text = if self.prompt_draft.trim().is_empty() {
            "Untitled concept prompt".to_string()
        } else {
            self.prompt_draft.trim().to_string()
        };
        let mut card = CanvasCard::new(
            card_id,
            format!("Prompt #{}", card_id.0),
            self.next_card_position(),
            CanvasCardKind::Prompt {
                text: prompt_text,
                negative_prompt: None,
                model_hint: Some("local-concept-v1".into()),
            },
        );
        card.provenance.tool_id = Some("gen.prompt_to_image".into());

        let tx = self.workspace.plan_transaction(
            format!("Add Prompt #{}", card_id.0),
            &[CanvasAgentAction::AddCard { board_id, card }],
            None,
        )?;
        self.workspace.commit_transaction(tx, None)?;
        self.selected_card = Some(card_id.0);
        self.status_toast = Some(format!("Added Prompt card #{}", card_id.0));
        Ok(card_id)
    }

    /// Captures a 3D viewport pass + spatial pin + linked annotation card in one atomic transaction.
    pub fn capture_viewport_with_annotation(
        &mut self,
    ) -> Result<(SpatialPinId, CanvasCardId, CanvasCardId), CanvasError> {
        let board_id = self.workspace.active_board_id;
        let pin_id = self.next_pin_id();
        let capture_card_id = self.next_card_id();
        let annotation_card_id = CanvasCardId(capture_card_id.0.saturating_add(1));
        let link_id = self.next_link_id();

        let pin = SpatialPin3D {
            id: pin_id,
            label: format!("Viewport Pin #{}", pin_id.0),
            world_position: [pin_id.0 as f32 * 2.0, 1.5, -3.0],
            world_normal: [0.0, 1.0, 0.0],
            camera_pose: CameraPose3D::default(),
            pass_type: ViewportPassKind::Lit,
            target_node_id: None,
        };

        let tx = self.workspace.plan_transaction(
            format!("Capture Viewport Pass #{}", pin_id.0),
            &[CanvasAgentAction::CaptureViewportWithAnnotation {
                board_id,
                pin,
                capture_card_id,
                annotation_card_id,
                link_id,
                capture_title: format!("Viewport Lit #{}", pin_id.0),
                capture_uri: format!("canvas://captures/lit_{}.png", pin_id.0),
                resolution: [1280, 720],
                annotation_label: format!("Spatial Mask #{}", pin_id.0),
                prompt_override: Some(self.prompt_draft.clone()),
                mask_radius_m: 2.5,
                group: "viewport_capture".into(),
            }],
            None,
        )?;
        self.workspace.commit_transaction(tx, None)?;
        self.selected_card = Some(annotation_card_id.0);
        self.selected_pin = Some(pin_id.0);
        self.status_toast = Some(format!(
            "Captured viewport pass -> cards #{} & #{}",
            capture_card_id.0, annotation_card_id.0
        ));
        Ok((pin_id, capture_card_id, annotation_card_id))
    }

    /// Adds a 3D spatial pin anchor on the active board.
    pub fn add_spatial_pin(
        &mut self,
        label: impl Into<String>,
        world_position: [f32; 3],
        pass_type: ViewportPassKind,
    ) -> Result<SpatialPinId, CanvasError> {
        let board_id = self.workspace.active_board_id;
        let pin_id = self.next_pin_id();
        let pin_label = label.into();
        let pin = SpatialPin3D {
            id: pin_id,
            label: pin_label.clone(),
            world_position,
            world_normal: [0.0, 1.0, 0.0],
            camera_pose: CameraPose3D::default(),
            pass_type,
            target_node_id: None,
        };
        let tx = self.workspace.plan_transaction(
            format!("Pin 3D '{}'", pin_label),
            &[CanvasAgentAction::AddSpatialPin { board_id, pin }],
            None,
        )?;
        self.workspace.commit_transaction(tx, None)?;
        self.selected_pin = Some(pin_id.0);
        self.status_toast = Some(format!("Pinned 3D anchor '{}' (#{})", pin_label, pin_id.0));
        Ok(pin_id)
    }

    /// Places the currently selected `GeneratedAsset` card (or creates and places a new generated prop card)
    /// into `scene` via an atomic, 1-click-undoable `CanvasTransaction`.
    pub fn place_prop_in_scene(
        &mut self,
        scene: &mut IrScene,
    ) -> Result<CanvasCardId, CanvasError> {
        let board_id = self.workspace.active_board_id;
        let selected_generated = self.selected_card.and_then(|raw_id| {
            let cid = CanvasCardId(raw_id);
            let card = self.workspace.active_board()?.cards.get(&cid)?;
            match &card.kind {
                CanvasCardKind::GeneratedAsset { uri, .. } => {
                    Some((cid, card.title.clone(), uri.clone()))
                }
                _ => None,
            }
        });

        let world_position = self
            .selected_pin
            .and_then(|pid| {
                self.workspace
                    .active_board()?
                    .spatial_pins
                    .get(&SpatialPinId(pid))
                    .map(|p| p.world_position)
            })
            .unwrap_or([0.0, 0.0, 0.0]);

        let (card_id, actions, label) = if let Some((cid, title, uri)) = selected_generated {
            (
                cid,
                vec![CanvasAgentAction::PlaceGeneratedPropInScene {
                    board_id,
                    card_id: cid,
                    prop_name: title.replace(' ', "_"),
                    class_name: "StaticBody3D".into(),
                    world_position,
                    world_normal: [0.0, 1.0, 0.0],
                    parent: None,
                    asset_uri: uri,
                }],
                format!("Place Prop #{}", cid.0),
            )
        } else {
            let cid = self.next_card_id();
            let asset_uri = format!("res://generated/canvas_prop_{}.glb", cid.0);
            let mut card = CanvasCard::new(
                cid,
                format!("Generated Prop #{}", cid.0),
                self.next_card_position(),
                CanvasCardKind::GeneratedAsset {
                    asset_kind: GeneratedAssetKind::Mesh,
                    uri: asset_uri.clone(),
                    seed: cid.0.wrapping_mul(0x9e37_79b9),
                    placed_node_id: None,
                    world_position: None,
                },
            );
            card.provenance.tool_id = Some("world.place_prop".into());
            let mut actions = vec![CanvasAgentAction::AddCard { board_id, card }];
            if let Some(prev_selected) = self.selected_card {
                let from_card = CanvasCardId(prev_selected);
                if self
                    .workspace
                    .active_board()
                    .is_some_and(|b| b.cards.contains_key(&from_card))
                {
                    actions.push(CanvasAgentAction::ConnectCards {
                        board_id,
                        link: CanvasLink {
                            id: self.next_link_id(),
                            from_card,
                            from_port: "output".into(),
                            to_card: cid,
                            to_port: "mesh_asset".into(),
                            label: "generates".into(),
                        },
                    });
                }
            }
            actions.push(CanvasAgentAction::PlaceGeneratedPropInScene {
                board_id,
                card_id: cid,
                prop_name: format!("CanvasProp_{}", cid.0),
                class_name: "StaticBody3D".into(),
                world_position,
                world_normal: [0.0, 1.0, 0.0],
                parent: None,
                asset_uri,
            });
            (cid, actions, format!("Generate & Place Prop #{}", cid.0))
        };

        let tx = self
            .workspace
            .plan_transaction(label, &actions, Some(scene))?;
        self.workspace.commit_transaction(tx, Some(scene))?;
        self.selected_card = Some(card_id.0);
        self.status_toast = Some(format!(
            "Placed prop card #{} into IrScene '{}' ({} nodes)",
            card_id.0,
            scene.name,
            scene.nodes.len()
        ));
        Ok(card_id)
    }

    /// Undoes the latest `CanvasTransaction` atomically across canvas state and `IrScene`.
    pub fn undo_transaction(&mut self, scene: &mut IrScene) -> Result<bool, CanvasError> {
        match self.workspace.undo(Some(scene))? {
            Some(tx) => {
                if let Some(sel) = self.selected_card {
                    let exists = self
                        .workspace
                        .active_board()
                        .is_some_and(|b| b.cards.contains_key(&CanvasCardId(sel)));
                    if !exists {
                        self.selected_card = None;
                    }
                }
                self.status_toast = Some(format!("Undid '{}'", tx.label));
                Ok(true)
            }
            None => {
                self.status_toast = Some("Nothing to undo".into());
                Ok(false)
            }
        }
    }

    /// Redoes the most recently undone `CanvasTransaction` atomically across canvas state and `IrScene`.
    pub fn redo_transaction(&mut self, scene: &mut IrScene) -> Result<bool, CanvasError> {
        match self.workspace.redo(Some(scene))? {
            Some(tx) => {
                self.status_toast = Some(format!("Redid '{}'", tx.label));
                Ok(true)
            }
            None => {
                self.status_toast = Some("Nothing to redo".into());
                Ok(false)
            }
        }
    }

    /// Compiles the active `CanvasBoard`'s Arbor cards (`ArborGenome`, `StandBiomeGraph`,
    /// `NiagaraModuleGraph`, `GenesisEpochTimeline`, `PhotoToDnaExtract`) into a deterministic
    /// `EditorCommand::Batch`.
    pub fn compile_arbor_commands(&self, scene: &IrScene) -> Result<EditorCommand, CanvasError> {
        let board = self
            .workspace
            .active_board()
            .ok_or_else(|| CanvasError::IrFailed("no active CanvasBoard".into()))?;
        if scene.nodes.is_empty() {
            compile_arbor_canvas_to_commands(board)
        } else {
            compile_arbor_canvas_to_commands_in_scene(board, scene, None)
        }
    }

    /// Compiles the active `CanvasBoard` via `arbor_canvas` and applies the resulting
    /// `EditorCommand::Batch` to `scene`, returning the number of emitted sub-commands.
    pub fn compile_and_apply_arbor_to_scene(
        &mut self,
        scene: &mut IrScene,
    ) -> Result<usize, CanvasError> {
        let cmd = self.compile_arbor_commands(scene)?;
        let count = match &cmd {
            EditorCommand::Batch { commands, .. } => commands.len(),
            _ => 1,
        };
        cmd.apply(scene)
            .map_err(|e| CanvasError::IrFailed(e.to_string()))?;
        self.status_toast = Some(format!(
            "Compiled Arbor Canvas -> EditorCommand::Batch ({count} cmds, {} nodes in '{}')",
            scene.nodes.len(),
            scene.name
        ));
        Ok(count)
    }
}

/// Renders the live Foreplay Canvas & Visual Node-Graph Dock into `ui`.
pub fn draw_canvas_dock(ui: &mut Ui, state: &mut CanvasDockState, scene: &mut IrScene) {
    // 1. Header & Progressive-Disclosure Liquid-Glass Toolshelf (<= 5 primary pills).
    draw_toolshelf_header(ui, state, scene);

    if state.prompt_drawer_open {
        ui.add_space(4.0);
        Frame::new()
            .fill(STUDIO_OBSIDIAN_CARD)
            .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Prompt Draft")
                            .strong()
                            .color(CHROMA_MAGENTA_AI),
                    );
                    let width = (ui.available_width() - 96.0).max(120.0);
                    ui.add(
                        TextEdit::singleline(&mut state.prompt_draft)
                            .desired_width(width)
                            .hint_text("Describe prop, biome, or mood…"),
                    );
                    if ui.button("Add Card").clicked()
                        && let Err(err) = state.add_prompt_card()
                    {
                        state.status_toast = Some(format!("Error: {err}"));
                    }
                });
            });
    }

    if let Some(toast) = state.status_toast.clone() {
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            let color = if toast.starts_with("Error:") {
                COLOR_ERROR_RED
            } else {
                COLOR_SUCCESS_GREEN
            };
            ui.label(RichText::new(toast).small().color(color));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Dismiss").clicked() {
                    state.status_toast = None;
                }
            });
        });
    }

    ui.separator();

    // 2. Main Split View: 2D Node-Graph Canvas (left) + Side Inspector (right).
    let total_width = ui.available_width().max(320.0);
    let inspector_width = (total_width * 0.30).clamp(240.0, 340.0);
    let canvas_width = (total_width - inspector_width - 12.0).max(160.0);
    let avail_height = ui.available_height().max(200.0);

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(canvas_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                draw_node_graph_canvas(ui, state);
            },
        );

        ui.separator();

        ui.allocate_ui_with_layout(
            Vec2::new(inspector_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                draw_side_inspector(ui, state, scene);
            },
        );
    });
}

fn draw_toolshelf_header(ui: &mut Ui, state: &mut CanvasDockState, scene: &mut IrScene) {
    let mut rendered_pills = 0usize;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Foreplay Canvas")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );

        let (card_count, link_count, pin_count, deck_count) = state
            .workspace
            .active_board()
            .map_or((0, 0, 0, 0), |b| {
                (
                    b.cards.len(),
                    b.links.len(),
                    b.spatial_pins.len(),
                    b.decks.len(),
                )
            });

        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            format!(
                "Cards: {card_count} | Decks: {deck_count} | DAG Links: {link_count} | 3D Pins: {pin_count} | Digest: {:08x}",
                state.workspace.digest() as u32
            ),
        );
    });

    ui.add_space(4.0);

    // Liquid-glass primary toolshelf pill strip (strictly <= 5 primary pills).
    ui.horizontal_wrapped(|ui| {
        for pill in CanvasPrimaryToolPill::ALL {
            rendered_pills += 1;
            let accent = pill.accent();
            let pill_frame = Frame::new()
                .fill(SEXOS_GLASS_CARD)
                .stroke(Stroke::new(1.0, accent.gamma_multiply(0.65)))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(10, 4));

            pill_frame.show(ui, |ui| match pill {
                CanvasPrimaryToolPill::Prompt => {
                    let resp = ui
                        .selectable_label(
                            state.prompt_drawer_open,
                            RichText::new(pill.label()).strong().color(accent),
                        )
                        .on_hover_text("Toggle prompt composer or create a Prompt card");
                    if resp.clicked() {
                        state.prompt_drawer_open = !state.prompt_drawer_open;
                    }
                }
                CanvasPrimaryToolPill::Capture => {
                    if ui
                        .button(RichText::new(pill.label()).strong().color(accent))
                        .on_hover_text(
                            "Capture 3D viewport pass + SpatialPin3D + linked SpatialAnnotation",
                        )
                        .clicked()
                        && let Err(err) = state.capture_viewport_with_annotation()
                    {
                        state.status_toast = Some(format!("Error: {err}"));
                    }
                }
                CanvasPrimaryToolPill::Pin3D => {
                    if ui
                        .button(RichText::new(pill.label()).strong().color(accent))
                        .on_hover_text("Drop a 3D world-space spatial anchor pin")
                        .clicked()
                    {
                        let next_idx = state.next_pin_id().0;
                        let pos = [next_idx as f32 * 1.5, 0.0, -(next_idx as f32)];
                        if let Err(err) = state.add_spatial_pin(
                            format!("Anchor #{next_idx}"),
                            pos,
                            ViewportPassKind::Depth,
                        ) {
                            state.status_toast = Some(format!("Error: {err}"));
                        }
                    }
                }
                CanvasPrimaryToolPill::Place => {
                    if ui
                        .button(RichText::new(pill.label()).strong().color(accent))
                        .on_hover_text(
                            "Place selected (or new) GeneratedAsset prop into IrScene atomically",
                        )
                        .clicked()
                        && let Err(err) = state.place_prop_in_scene(scene)
                    {
                        state.status_toast = Some(format!("Error: {err}"));
                    }
                }
                CanvasPrimaryToolPill::UndoRedo => {
                    ui.horizontal(|ui| {
                        let undo_n = state.workspace.undo_stack.len();
                        let redo_n = state.workspace.redo_stack.len();
                        if ui
                            .add_enabled(
                                undo_n > 0,
                                egui::Button::new(
                                    RichText::new(format!("Undo ({undo_n})"))
                                        .strong()
                                        .color(accent),
                                ),
                            )
                            .on_hover_text("Atomically undo latest Canvas + IrScene transaction")
                            .clicked()
                            && let Err(err) = state.undo_transaction(scene)
                        {
                            state.status_toast = Some(format!("Error: {err}"));
                        }
                        if ui
                            .add_enabled(
                                redo_n > 0,
                                egui::Button::new(
                                    RichText::new(format!("Redo ({redo_n})"))
                                        .strong()
                                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                                ),
                            )
                            .on_hover_text("Atomically redo undone Canvas + IrScene transaction")
                            .clicked()
                            && let Err(err) = state.redo_transaction(scene)
                        {
                            state.status_toast = Some(format!("Error: {err}"));
                        }
                    });
                }
            });
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Reset View").clicked() {
                state.zoom = 1.0;
                state.pan = [0.0, 0.0];
            }
            ui.colored_label(COLOR_TEXT_MUTED, format!("Zoom {:.0}%", state.zoom * 100.0));
        });
    });

    debug_assert!(rendered_pills <= MAX_PRIMARY_TOOL_PILLS);
    state.last_primary_pill_count = rendered_pills;
}

fn draw_node_graph_canvas(ui: &mut Ui, state: &mut CanvasDockState) {
    let avail = ui.available_size();
    let canvas_size = Vec2::new(avail.x.max(160.0), avail.y.max(180.0));
    let (rect, response) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Pan & Zoom interactions
    if response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle)
    {
        let delta = response.drag_delta();
        state.pan[0] += delta.x;
        state.pan[1] += delta.y;
    }
    if response.hovered() {
        let (pinch, scroll, ctrl_or_cmd) = ui.input(|i| {
            (
                i.zoom_delta(),
                i.smooth_scroll_delta,
                i.modifiers.command || i.modifiers.ctrl,
            )
        });
        if (pinch - 1.0).abs() > 0.001 {
            state.zoom = (state.zoom * pinch).clamp(0.25, 3.0);
        }
        if scroll != Vec2::ZERO && !response.dragged() {
            if ctrl_or_cmd {
                state.zoom = (state.zoom * (1.0 + scroll.y * 0.002)).clamp(0.25, 3.0);
            } else {
                state.pan[0] += scroll.x;
                state.pan[1] += scroll.y;
            }
        }
    }

    // Canvas obsidian backdrop & subtle grid
    painter.rect_filled(rect, CornerRadius::same(8), STUDIO_OBSIDIAN_CANVAS);
    draw_canvas_grid(&painter, rect, state.pan, state.zoom);

    let Some(board) = state.workspace.active_board() else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "No active CanvasBoard",
            FontId::proportional(14.0),
            STUDIO_OBSIDIAN_TEXT_MUTED,
        );
        return;
    };

    let zoom = state.zoom.clamp(0.25, 3.0);
    let pan = Vec2::new(state.pan[0], state.pan[1]);
    let to_screen = |world_pos: [f32; 2]| -> Pos2 {
        rect.min + pan + Vec2::new(world_pos[0] * zoom, world_pos[1] * zoom)
    };

    // Draw ordered Decks (stacked card groups)
    for deck in board.decks.values() {
        let pos = to_screen(deck.position);
        let size = Vec2::new(260.0 * zoom, 56.0 * zoom);
        let shadow_rect = Rect::from_min_size(pos + Vec2::new(6.0, 6.0), size);
        let deck_rect = Rect::from_min_size(pos, size);
        painter.rect(
            shadow_rect,
            CornerRadius::same(8),
            STUDIO_OBSIDIAN_PANEL,
            Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
            StrokeKind::Inside,
        );
        painter.rect(
            deck_rect,
            CornerRadius::same(8),
            STUDIO_OBSIDIAN_CARD,
            Stroke::new(1.5, CHROMA_VIOLET_ANIM.gamma_multiply(0.8)),
            StrokeKind::Inside,
        );
        painter.text(
            deck_rect.min + Vec2::new(10.0 * zoom, 8.0 * zoom),
            Align2::LEFT_TOP,
            format!("Deck: {}", deck.name),
            FontId::proportional((12.0 * zoom).clamp(9.0, 18.0)),
            Color32::WHITE,
        );
        painter.text(
            deck_rect.min + Vec2::new(10.0 * zoom, 28.0 * zoom),
            Align2::LEFT_TOP,
            format!(
                "{} cards (active #{})",
                deck.card_ids.len(),
                deck.active_index + 1
            ),
            FontId::proportional((10.5 * zoom).clamp(8.0, 15.0)),
            STUDIO_OBSIDIAN_TEXT_MUTED,
        );
    }

    // Compute screen rects for all cards
    let mut card_rects: BTreeMap<CanvasCardId, Rect> = BTreeMap::new();
    for card in board.cards.values() {
        let min = to_screen(card.position);
        let size = Vec2::new(
            card.size[0].max(180.0) * zoom,
            card.size[1].max(96.0) * zoom,
        );
        card_rects.insert(card.id, Rect::from_min_size(min, size));
    }

    // Draw directed DAG cubic-Bezier edges behind cards
    for link in board.links.values() {
        let (Some(&from_rect), Some(&to_rect)) = (
            card_rects.get(&link.from_card),
            card_rects.get(&link.to_card),
        ) else {
            continue;
        };
        let start = from_rect.right_center();
        let end = to_rect.left_center();
        let dx = ((end.x - start.x).abs() * 0.45).max(48.0 * zoom);
        let c1 = start + Vec2::new(dx, 0.0);
        let c2 = end - Vec2::new(dx, 0.0);

        let bezier = CubicBezierShape::from_points_stroke(
            [start, c1, c2, end],
            false,
            Color32::TRANSPARENT,
            Stroke::new((2.2 * zoom).clamp(1.2, 4.0), COLOR_ACCENT_BLUE),
        );
        painter.add(bezier);

        // Directional arrowhead at target input port
        let arrow = 6.0 * zoom;
        painter.line_segment(
            [end, end + Vec2::new(-arrow, -arrow * 0.65)],
            Stroke::new(1.8, COLOR_ACCENT_BLUE),
        );
        painter.line_segment(
            [end, end + Vec2::new(-arrow, arrow * 0.65)],
            Stroke::new(1.8, COLOR_ACCENT_BLUE),
        );

        // Edge label badge at cubic midpoint (t = 0.5)
        if !link.label.is_empty() {
            let mid = Pos2::new(
                0.125 * start.x + 0.375 * c1.x + 0.375 * c2.x + 0.125 * end.x,
                0.125 * start.y + 0.375 * c1.y + 0.375 * c2.y + 0.125 * end.y,
            );
            painter.text(
                mid + Vec2::new(0.0, -8.0 * zoom),
                Align2::CENTER_CENTER,
                &link.label,
                FontId::proportional((10.0 * zoom).clamp(8.0, 14.0)),
                STUDIO_OBSIDIAN_TEXT_MUTED,
            );
        }
    }

    // Draw cards & handle click selection
    let click_pos = if response.clicked() {
        response.interact_pointer_pos()
    } else {
        None
    };
    let mut newly_selected: Option<u64> = None;

    for card in board.cards.values() {
        let Some(&card_rect) = card_rects.get(&card.id) else {
            continue;
        };

        if let Some(pos) = click_pos
            && card_rect.contains(pos)
        {
            newly_selected = Some(card.id.0);
        }

        let is_selected = state.selected_card == Some(card.id.0);
        let accent = card_kind_accent(&card.kind);
        let bg = if is_selected {
            Color32::from_rgb(0x25, 0x2e, 0x45)
        } else {
            STUDIO_OBSIDIAN_CARD
        };
        let border = if is_selected {
            Stroke::new(2.0, COLOR_WARN_YELLOW)
        } else {
            Stroke::new(1.0, COLOR_BORDER)
        };

        painter.rect(
            card_rect,
            CornerRadius::same(8),
            bg,
            border,
            StrokeKind::Inside,
        );

        // Header bar with semantic chroma accent stripe
        let header_h = 26.0 * zoom;
        let header_rect =
            Rect::from_min_size(card_rect.min, Vec2::new(card_rect.width(), header_h));
        painter.rect_filled(
            header_rect,
            CornerRadius {
                nw: 8,
                ne: 8,
                sw: 0,
                se: 0,
            },
            STUDIO_OBSIDIAN_PANEL,
        );
        let stripe_rect = Rect::from_min_size(card_rect.min, Vec2::new(4.0 * zoom, header_h));
        painter.rect_filled(stripe_rect, CornerRadius::same(2), accent);

        painter.text(
            header_rect.min + Vec2::new(10.0 * zoom, 5.0 * zoom),
            Align2::LEFT_TOP,
            &card.title,
            FontId::proportional((12.0 * zoom).clamp(9.0, 18.0)),
            if is_selected {
                COLOR_WARN_YELLOW
            } else {
                STUDIO_OBSIDIAN_TEXT_NORMAL
            },
        );

        painter.text(
            card_rect.min + Vec2::new(10.0 * zoom, header_h + 6.0 * zoom),
            Align2::LEFT_TOP,
            card_kind_badge(&card.kind),
            FontId::proportional((10.5 * zoom).clamp(8.0, 15.0)),
            accent,
        );

        painter.text(
            card_rect.min + Vec2::new(10.0 * zoom, header_h + 24.0 * zoom),
            Align2::LEFT_TOP,
            card_kind_summary(&card.kind),
            FontId::proportional((10.5 * zoom).clamp(8.0, 15.0)),
            STUDIO_OBSIDIAN_TEXT_MUTED,
        );

        painter.text(
            Pos2::new(card_rect.min.x + 10.0 * zoom, card_rect.max.y - 16.0 * zoom),
            Align2::LEFT_TOP,
            format!("Card #{} · rev {}", card.id.0, card.provenance.revision),
            FontId::proportional((9.5 * zoom).clamp(7.5, 13.0)),
            COLOR_TEXT_MUTED,
        );

        // Input / Output DAG ports
        let port_r = (4.5 * zoom).clamp(2.5, 7.0);
        painter.circle_filled(card_rect.left_center(), port_r, COLOR_ACCENT_BLUE);
        painter.circle_filled(card_rect.right_center(), port_r, accent);
    }

    if let Some(selected_id) = newly_selected {
        state.selected_card = Some(selected_id);
    }

    if board.cards.is_empty() && board.decks.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Empty Foreplay Canvas — click Prompt, Capture, Pin 3D, or Place above",
            FontId::proportional(13.0),
            STUDIO_OBSIDIAN_TEXT_MUTED,
        );
    }
}

fn draw_side_inspector(ui: &mut Ui, state: &mut CanvasDockState, scene: &mut IrScene) {
    ScrollArea::vertical().show(ui, |ui| {
        // Section A: Selected Card Inspector
        ui.label(
            RichText::new("Card Inspector")
                .strong()
                .color(STUDIO_OBSIDIAN_ACCENT),
        );
        ui.add_space(4.0);

        let selected_snapshot = state.selected_card.and_then(|id| {
            state
                .workspace
                .active_board()?
                .cards
                .get(&CanvasCardId(id))
                .cloned()
        });

        if let Some(card) = selected_snapshot {
            Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!("{} (#{})", card.title, card.id.0))
                            .strong()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.colored_label(card_kind_accent(&card.kind), card_kind_badge(&card.kind));
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        format!(
                            "Pos: [{:.1}, {:.1}] | Author: {} | Rev {}",
                            card.position[0],
                            card.position[1],
                            card.provenance.author,
                            card.provenance.revision
                        ),
                    );
                    if let Some(tool) = &card.provenance.tool_id {
                        ui.colored_label(COLOR_TEXT_MUTED, format!("Tool: {tool}"));
                    }
                    ui.separator();
                    ui.label(card_kind_summary(&card.kind));
                    draw_arbor_card_inspector_fields(ui, &card.kind);

                    if matches!(card.kind, CanvasCardKind::GeneratedAsset { .. }) {
                        ui.add_space(4.0);
                        if ui.button("Place Selected Prop in IrScene").clicked()
                            && let Err(err) = state.place_prop_in_scene(scene)
                        {
                            state.status_toast = Some(format!("Error: {err}"));
                        }
                    }

                    if is_arbor_card_kind(&card.kind) {
                        ui.add_space(4.0);
                        if ui
                            .button("Compile Arbor -> EditorCommand")
                            .on_hover_text(
                                "Compile Arbor Canvas DAG into EditorCommand::Batch and apply to IrScene",
                            )
                            .clicked()
                            && let Err(err) = state.compile_and_apply_arbor_to_scene(scene)
                        {
                            state.status_toast = Some(format!("Error: {err}"));
                        }
                    }
                });
        } else {
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                "Click a card on the canvas to inspect its payload and provenance.",
            );
        }

        let has_arbor_cards = state.workspace.active_board().is_some_and(|b| {
            b.cards.values().any(|c| is_arbor_card_kind(&c.kind))
        });
        if has_arbor_cards {
            ui.add_space(4.0);
            if ui
                .button("Compile Board Arbor DAG -> EditorCommand")
                .on_hover_text(
                    "Compile all Arbor cards on the active board via compile_arbor_canvas_to_commands",
                )
                .clicked()
                && let Err(err) = state.compile_and_apply_arbor_to_scene(scene)
            {
                state.status_toast = Some(format!("Error: {err}"));
            }
        }

        ui.separator();

        // Section B: 3D Spatial Pins List
        let pins: Vec<SpatialPin3D> = state
            .workspace
            .active_board()
            .map(|b| b.spatial_pins.values().cloned().collect())
            .unwrap_or_default();

        ui.label(
            RichText::new(format!("3D Spatial Pins ({})", pins.len()))
                .strong()
                .color(CHROMA_GOLD_POLYAMOUR),
        );
        if pins.is_empty() {
            ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "No 3D spatial pins anchored.");
        } else {
            for pin in &pins {
                let is_selected = state.selected_pin == Some(pin.id.0);
                let label = format!(
                    "#{} {} [{}] ({:.1}, {:.1}, {:.1})",
                    pin.id.0,
                    pin.label,
                    pin.pass_type.as_str(),
                    pin.world_position[0],
                    pin.world_position[1],
                    pin.world_position[2]
                );
                if ui.selectable_label(is_selected, label).clicked() {
                    state.selected_pin = Some(pin.id.0);
                }
            }
        }

        ui.separator();

        // Section C: MCP Tool Catalog Summary
        let catalog = canvas_mcp_tool_catalog();
        egui::CollapsingHeader::new(
            RichText::new(format!("MCP Tool Catalog ({})", catalog.len()))
                .strong()
                .color(CHROMA_CYAN_2D),
        )
        .default_open(true)
        .show(ui, |ui| {
            for tool in &catalog {
                let gate = if tool.requires_approval {
                    "approval"
                } else {
                    "auto"
                };
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(&tool.name)
                            .monospace()
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.colored_label(
                        if tool.requires_approval {
                            COLOR_WARN_YELLOW
                        } else {
                            COLOR_SUCCESS_GREEN
                        },
                        format!("[{} · {}]", tool.category, gate),
                    );
                });
            }
        });
    });
}

fn draw_canvas_grid(painter: &egui::Painter, rect: Rect, pan: [f32; 2], zoom: f32) {
    let spacing = (32.0 * zoom).clamp(14.0, 96.0);
    let color = Color32::from_rgb(0x18, 0x1e, 0x2a);
    let offset_x = pan[0].rem_euclid(spacing);
    let offset_y = pan[1].rem_euclid(spacing);

    let mut x = rect.min.x + offset_x;
    while x < rect.max.x {
        painter.line_segment(
            [Pos2::new(x, rect.min.y), Pos2::new(x, rect.max.y)],
            Stroke::new(1.0, color),
        );
        x += spacing;
    }

    let mut y = rect.min.y + offset_y;
    while y < rect.max.y {
        painter.line_segment(
            [Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)],
            Stroke::new(1.0, color),
        );
        y += spacing;
    }
}

fn is_arbor_card_kind(kind: &CanvasCardKind) -> bool {
    matches!(
        kind,
        CanvasCardKind::ArborGenome { .. }
            | CanvasCardKind::StandBiomeGraph { .. }
            | CanvasCardKind::NiagaraModuleGraph { .. }
            | CanvasCardKind::GenesisEpochTimeline { .. }
            | CanvasCardKind::PhotoToDnaExtract { .. }
    )
}

fn draw_arbor_card_inspector_fields(ui: &mut Ui, kind: &CanvasCardKind) {
    match kind {
        CanvasCardKind::ArborGenome {
            species_id,
            seed,
            genome_uri,
            crown_shyness,
            apical_dominance,
            phototropism,
            max_age_years,
            parameters,
        } => {
            ui.add_space(4.0);
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Species: {species_id} (seed {seed})"),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Genome URI: {genome_uri}"),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Shyness: {crown_shyness:.2} | Apical: {apical_dominance:.2} | Photo: {phototropism:.2} | Max Age: {max_age_years:.0}y"
                ),
            );
            if !parameters.is_empty() {
                ui.colored_label(
                    COLOR_TEXT_MUTED,
                    format!("Parameters: {} overrides", parameters.len()),
                );
            }
        }
        CanvasCardKind::StandBiomeGraph {
            biome_id,
            sector_bounds_min,
            sector_bounds_max,
            density_per_ha,
            canopy_layers,
            soil_moisture,
            slope_limit_deg,
        } => {
            ui.add_space(4.0);
            ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, format!("Biome: {biome_id}"));
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Bounds: [{:.0},{:.0},{:.0}]..[{:.0},{:.0},{:.0}]",
                    sector_bounds_min[0],
                    sector_bounds_min[1],
                    sector_bounds_min[2],
                    sector_bounds_max[0],
                    sector_bounds_max[1],
                    sector_bounds_max[2],
                ),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Density: {density_per_ha:.1}/ha | Layers: {canopy_layers} | Moisture: {soil_moisture:.2} | Slope <= {slope_limit_deg:.1}°"
                ),
            );
        }
        CanvasCardKind::NiagaraModuleGraph {
            emitter_name,
            module_stage,
            wind_velocity,
            turbulence_strength,
            grid_resolution,
            bytecode_hash,
        } => {
            ui.add_space(4.0);
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Emitter: {emitter_name} ({module_stage})"),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Wind: [{:.1}, {:.1}, {:.1}] m/s | Turb: {turbulence_strength:.2}",
                    wind_velocity[0], wind_velocity[1], wind_velocity[2]
                ),
            );
            ui.colored_label(
                COLOR_TEXT_MUTED,
                format!(
                    "Grid: {}x{}x{} | Bytecode: 0x{bytecode_hash:016x}",
                    grid_resolution[0], grid_resolution[1], grid_resolution[2]
                ),
            );
        }
        CanvasCardKind::GenesisEpochTimeline {
            epoch_label,
            epoch_years,
            climate_moisture,
            fire_disturbance_rate,
            pinned,
            target_stand_node,
        } => {
            ui.add_space(4.0);
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Epoch: {epoch_label} ({epoch_years:.0} yrs) | Pinned: {pinned}"),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Moisture: {climate_moisture:.2} | Fire Rate: {fire_disturbance_rate:.3}"),
            );
            if let Some(nid) = target_stand_node {
                ui.colored_label(
                    COLOR_TEXT_MUTED,
                    format!("Target Stand: IrNode({}:{})", nid.index, nid.generation),
                );
            }
        }
        CanvasCardKind::PhotoToDnaExtract {
            source_image_card,
            sam_mask_model,
            depth_model,
            extracted_species,
            confidence,
            recipe_uri,
        } => {
            ui.add_space(4.0);
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!(
                    "Extracted: {extracted_species} ({:.1}% conf)",
                    confidence * 100.0
                ),
            );
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("SAM: {sam_mask_model} | Depth: {depth_model}"),
            );
            ui.colored_label(COLOR_TEXT_MUTED, format!("Recipe: {recipe_uri}"));
            if let Some(src) = source_image_card {
                ui.colored_label(COLOR_TEXT_MUTED, format!("Source Card: #{}", src.0));
            }
        }
        _ => {}
    }
}

fn card_kind_accent(kind: &CanvasCardKind) -> Color32 {
    match kind {
        CanvasCardKind::Prompt { .. } => CHROMA_MAGENTA_AI,
        CanvasCardKind::ReferenceImage { .. } => CHROMA_CYAN_2D,
        CanvasCardKind::ViewportCapture { .. } => CHROMA_CORAL_3D,
        CanvasCardKind::SpatialAnnotation { .. } => CHROMA_GOLD_POLYAMOUR,
        CanvasCardKind::GeneratedAsset { .. } => CHROMA_EMERALD_THREEJS,
        CanvasCardKind::PcgRule { .. } => CHROMA_MINT_UI,
        CanvasCardKind::AgentTask { .. } => CHROMA_VIOLET_ANIM,
        CanvasCardKind::ArborGenome { .. } => CHROMA_EMERALD_THREEJS,
        CanvasCardKind::StandBiomeGraph { .. } => CHROMA_MINT_UI,
        CanvasCardKind::NiagaraModuleGraph { .. } => CHROMA_CYAN_2D,
        CanvasCardKind::GenesisEpochTimeline { .. } => CHROMA_AMBER_AUDIO,
        CanvasCardKind::PhotoToDnaExtract { .. } => CHROMA_MAGENTA_AI,
    }
}

fn card_kind_badge(kind: &CanvasCardKind) -> &'static str {
    match kind {
        CanvasCardKind::Prompt { .. } => "PROMPT",
        CanvasCardKind::ReferenceImage { .. } => "REFERENCE IMAGE",
        CanvasCardKind::ViewportCapture { .. } => "VIEWPORT CAPTURE",
        CanvasCardKind::SpatialAnnotation { .. } => "SPATIAL ANNOTATION",
        CanvasCardKind::GeneratedAsset { .. } => "GENERATED ASSET",
        CanvasCardKind::PcgRule { .. } => "PCG RULE",
        CanvasCardKind::AgentTask { .. } => "AGENT TASK",
        CanvasCardKind::ArborGenome { .. } => "ARBOR GENOME",
        CanvasCardKind::StandBiomeGraph { .. } => "STAND BIOME GRAPH",
        CanvasCardKind::NiagaraModuleGraph { .. } => "NIAGARA MODULE GRAPH",
        CanvasCardKind::GenesisEpochTimeline { .. } => "GENESIS EPOCH TIMELINE",
        CanvasCardKind::PhotoToDnaExtract { .. } => "PHOTO-TO-DNA EXTRACT",
    }
}

fn card_kind_summary(kind: &CanvasCardKind) -> String {
    match kind {
        CanvasCardKind::Prompt { text, .. } => truncate_summary(text, 34),
        CanvasCardKind::ReferenceImage {
            asset_path,
            width,
            height,
            ..
        } => format!(
            "{}x{} · {}",
            width,
            height,
            truncate_summary(asset_path, 22)
        ),
        CanvasCardKind::ViewportCapture {
            pass, resolution, ..
        } => format!(
            "{} pass · {}x{}",
            pass.as_str(),
            resolution[0],
            resolution[1]
        ),
        CanvasCardKind::SpatialAnnotation {
            label,
            mask_radius_m,
            ..
        } => format!("{} (r={:.1}m)", truncate_summary(label, 22), mask_radius_m),
        CanvasCardKind::GeneratedAsset {
            asset_kind,
            placed_node_id,
            ..
        } => match placed_node_id {
            Some(nid) => format!(
                "{} · IrNode({}:{})",
                asset_kind.as_str(),
                nid.index,
                nid.generation
            ),
            None => format!("{} · unplaced", asset_kind.as_str()),
        },
        CanvasCardKind::PcgRule {
            rule_name, density, ..
        } => format!("{} (d={:.2})", truncate_summary(rule_name, 20), density),
        CanvasCardKind::AgentTask {
            agent_role, status, ..
        } => format!("{} · {}", truncate_summary(agent_role, 18), status.as_str()),
        CanvasCardKind::ArborGenome {
            species_id,
            seed,
            max_age_years,
            ..
        } => format!(
            "{} · #{} ({:.0}y)",
            truncate_summary(species_id, 18),
            seed % 10_000,
            max_age_years
        ),
        CanvasCardKind::StandBiomeGraph {
            biome_id,
            density_per_ha,
            canopy_layers,
            ..
        } => format!(
            "{} · {:.0}/ha · {}L",
            truncate_summary(biome_id, 16),
            density_per_ha,
            canopy_layers
        ),
        CanvasCardKind::NiagaraModuleGraph {
            emitter_name,
            module_stage,
            turbulence_strength,
            ..
        } => format!(
            "{} [{}] · t={:.2}",
            truncate_summary(emitter_name, 14),
            truncate_summary(module_stage, 10),
            turbulence_strength
        ),
        CanvasCardKind::GenesisEpochTimeline {
            epoch_label,
            epoch_years,
            pinned,
            ..
        } => format!(
            "{} ({:.0}y){}",
            truncate_summary(epoch_label, 18),
            epoch_years,
            if *pinned { " ★" } else { "" }
        ),
        CanvasCardKind::PhotoToDnaExtract {
            extracted_species,
            confidence,
            ..
        } => format!(
            "{} ({:.0}%)",
            truncate_summary(extracted_species, 20),
            confidence * 100.0
        ),
    }
}

fn truncate_summary(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{EditorThemePreset, apply_theme};

    fn run_dock_headless(state: &mut CanvasDockState, scene: &mut IrScene) -> egui::FullOutput {
        let ctx = egui::Context::default();
        apply_theme(&ctx, EditorThemePreset::StudioObsidianPro);
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            draw_canvas_dock(ui, state, scene);
        });
        out.textures_delta.clear();
        out
    }

    #[test]
    fn canvas_dock_renders_headlessly_without_panic() {
        let mut state = CanvasDockState::default();
        let mut scene = IrScene::new("CanvasDockSmokeScene");

        state
            .add_prompt_card()
            .expect("adding initial prompt card should succeed");
        state
            .capture_viewport_with_annotation()
            .expect("capturing viewport with annotation should succeed");

        let out = run_dock_headless(&mut state, &mut scene);
        assert!(
            !out.shapes.is_empty(),
            "headless canvas dock should emit epaint shapes for cards, Bezier DAG links, and inspector"
        );
        assert_eq!(
            state.workspace.active_board().unwrap().cards.len(),
            3,
            "prompt + viewport capture + spatial annotation cards should be present"
        );
        assert_eq!(
            state.workspace.active_board().unwrap().links.len(),
            1,
            "viewport capture should link to spatial annotation"
        );
    }

    #[test]
    fn canvas_dock_enforces_max_five_primary_tool_pills() {
        assert!(
            CanvasPrimaryToolPill::ALL.len() <= MAX_PRIMARY_TOOL_PILLS,
            "static primary toolshelf pill count must stay <= 5"
        );
        assert_eq!(MAX_PRIMARY_TOOL_PILLS, 5);

        let mut state = CanvasDockState::default();
        let mut scene = IrScene::new("PillBudgetScene");

        let _out = run_dock_headless(&mut state, &mut scene);
        assert!(
            state.last_primary_pill_count > 0
                && state.last_primary_pill_count <= MAX_PRIMARY_TOOL_PILLS,
            "rendered primary tool pills ({}) must stay within progressive-disclosure budget 1..=5",
            state.last_primary_pill_count
        );
    }

    #[test]
    fn canvas_dock_undo_redo_mutates_ir_scene_atomically() {
        let mut state = CanvasDockState::default();
        let mut scene = IrScene::new("AtomicUndoRedoScene");
        let initial_node_count = scene.nodes.len();
        let initial_digest = state.workspace.digest();

        // Place a generated prop into IrScene atomically.
        let placed_card_id = state
            .place_prop_in_scene(&mut scene)
            .expect("placing generated prop into IrScene should succeed");
        assert_eq!(scene.nodes.len(), initial_node_count + 1);
        assert_ne!(state.workspace.digest(), initial_digest);
        assert_eq!(state.selected_card, Some(placed_card_id.0));

        // Render after placement to verify inspector + placed NodeId badge render cleanly.
        let _ = run_dock_headless(&mut state, &mut scene);

        // 1-click Undo must roll back both CanvasWorkspace and IrScene atomically.
        let undone = state
            .undo_transaction(&mut scene)
            .expect("atomic undo should succeed");
        assert!(undone);
        assert_eq!(scene.nodes.len(), initial_node_count);
        assert_eq!(state.workspace.digest(), initial_digest);
        assert_eq!(state.workspace.redo_stack.len(), 1);

        // 1-click Redo must restore both CanvasWorkspace and IrScene atomically.
        let redone = state
            .redo_transaction(&mut scene)
            .expect("atomic redo should succeed");
        assert!(redone);
        assert_eq!(scene.nodes.len(), initial_node_count + 1);
        assert_eq!(state.workspace.undo_stack.len(), 1);

        // Render after redo to ensure UI stays consistent.
        let _ = run_dock_headless(&mut state, &mut scene);
    }

    #[test]
    fn canvas_dock_renders_and_compiles_five_arbor_card_kinds() {
        let mut state = CanvasDockState::default();
        let mut scene = IrScene::new("ArborCanvasDockScene");
        let board_id = state.workspace.active_board_id;

        let cards = [
            (
                101,
                "Oak Genome",
                [40.0, 40.0],
                CanvasCardKind::ArborGenome {
                    species_id: "urban_street_oak".into(),
                    seed: 42059,
                    genome_uri: "arbor://genomes/oak.json".into(),
                    crown_shyness: 0.72,
                    apical_dominance: 0.65,
                    phototropism: 0.45,
                    max_age_years: 120.0,
                    parameters: BTreeMap::new(),
                },
            ),
            (
                102,
                "Ravine Stand",
                [340.0, 40.0],
                CanvasCardKind::StandBiomeGraph {
                    biome_id: "temperate_ravine".into(),
                    sector_bounds_min: [-32.0, 0.0, -32.0],
                    sector_bounds_max: [32.0, 40.0, 32.0],
                    density_per_ha: 240.0,
                    canopy_layers: 3,
                    soil_moisture: 0.68,
                    slope_limit_deg: 38.0,
                },
            ),
            (
                103,
                "Falling Leaves",
                [640.0, 40.0],
                CanvasCardKind::NiagaraModuleGraph {
                    emitter_name: "NS_Leaves_Falling_Frustum_01".into(),
                    module_stage: "ParticleUpdate".into(),
                    wind_velocity: [3.2, 0.1, 1.4],
                    turbulence_strength: 0.42,
                    grid_resolution: [64, 32, 64],
                    bytecode_hash: 0x1234_5678_9abc_def0,
                },
            ),
            (
                104,
                "Century Epoch",
                [40.0, 260.0],
                CanvasCardKind::GenesisEpochTimeline {
                    epoch_label: "100-Yr Climax".into(),
                    epoch_years: 100.0,
                    climate_moisture: 0.74,
                    fire_disturbance_rate: 0.02,
                    pinned: true,
                    target_stand_node: None,
                },
            ),
            (
                105,
                "Photo DNA",
                [340.0, 260.0],
                CanvasCardKind::PhotoToDnaExtract {
                    source_image_card: None,
                    sam_mask_model: "sam-2.1-onnx".into(),
                    depth_model: "depth-anything-3-onnx".into(),
                    extracted_species: "Hornbeam".into(),
                    confidence: 0.94,
                    recipe_uri: "arbor://recipes/hornbeam.json".into(),
                },
            ),
        ];

        for (id, title, pos, kind) in cards {
            let card = CanvasCard::new(CanvasCardId(id), title, pos, kind);
            let tx = state
                .workspace
                .plan_transaction(
                    format!("Add {title}"),
                    &[CanvasAgentAction::AddCard { board_id, card }],
                    None,
                )
                .expect("plan arbor card");
            state
                .workspace
                .commit_transaction(tx, None)
                .expect("commit arbor card");
        }
        state.selected_card = Some(101);

        let out = run_dock_headless(&mut state, &mut scene);
        assert!(!out.shapes.is_empty());

        let emitted = state
            .compile_and_apply_arbor_to_scene(&mut scene)
            .expect("compile arbor canvas to EditorCommand::Batch");
        assert!(emitted >= 5);
        assert!(scene.nodes.len() >= 5);
    }
}
