// SPDX-License-Identifier: GPL-3.0-only
//! Neptune Shore Builder (`foreplay-editor`).
//!
//! The report's F18 rule: transient tool state is egui state, while durable
//! shoreline intent is the `neptune_shore_recipe` property in `foreplay-ir`.
//! Every accepted edit is an invertible `EditorCommand::SetProperty`; Undo/Redo
//! and redo through `HarnessSession` are the only history. The field snapshot
//! below is read-only and always shows its source: this editor has no live
//! Surf Cove connection, so its fallback is a clearly-labelled sample fixture.

use egui::{DragValue, RichText, ScrollArea, Slider, TextEdit, Ui};
use foreplay_ir::shore_recipe::{
    SHORE_MAX_BUDGET_NOTES_BYTES, SHORE_MAX_ID_BYTES, SHORE_MAX_LABEL_BYTES,
    SHORE_MAX_RESOLUTION_AXIS, SHORE_MAX_SEED, SHORE_RECIPE_PROPERTY, ShoreCommitPlan,
    ShoreInspection, ShoreRecipe,
};
use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId};
use foreplay_terrain::shore_recipe_runtime::{
    ShoreInspectionSample, ShoreRecipeReceipt, ShoreRuntimeRecipe, apply_recipe_to_runtime,
    shore_inspection_from_runtime,
};

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_CYAN_2D, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_WARN_YELLOW,
};

/// The offline source label is intentionally explicit: no live field is read here.
pub const SAMPLE_INSPECTION_SOURCE: &str =
    "Sample fixture — offline display data, not a live Surf Cove / Neptune query";
pub const SAMPLE_INSPECTION_DOMAIN: &str = "surf-cove";

/// A read-only field snapshot from an external reader (a Surf Cove adapter, a
/// harness query, a recorded capture). `source` is always rendered verbatim.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreInspectionSnapshot {
    /// Where these numbers came from. The UI shows this next to the values.
    pub source: String,
    pub inspection: ShoreInspection,
}

impl ShoreInspectionSnapshot {
    pub fn new(source: impl Into<String>, inspection: ShoreInspection) -> Self {
        Self {
            source: source.into(),
            inspection,
        }
    }
}

/// Deterministic sample values for tests and for the offline panel. These are
/// fixture values, not a measurement of the Foreplay runtime or of Surf Cove.
pub fn sample_inspection_snapshot() -> ShoreInspectionSnapshot {
    ShoreInspectionSnapshot {
        source: SAMPLE_INSPECTION_SOURCE.into(),
        inspection: ShoreInspection {
            domain_id: SAMPLE_INSPECTION_DOMAIN.into(),
            revision: 7,
            depth_m: 0.62,
            water_table_m: -0.18,
            flow_speed_mps: 1.35,
            breaking: 0.68,
            film: 0.74,
            pore: 0.31,
            foam_density: 0.46,
            foam_age_s: 5.5,
            packing: 0.58,
        },
    }
}

/// Convert runtime samples (via the `foreplay-terrain` inspection producer)
/// into the read-only snapshot this panel draws. The caller-supplied `source`
/// label is preserved verbatim; this never applies the offline fixture label.
pub fn inspection_from_runtime(
    source: impl Into<String>,
    sample: &ShoreInspectionSample,
) -> Result<ShoreInspectionSnapshot, String> {
    let report =
        shore_inspection_from_runtime(source, sample).map_err(|error| error.to_string())?;
    Ok(ShoreInspectionSnapshot::new(
        report.source,
        report.inspection,
    ))
}

/// Result message shown beneath the authoring controls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuilderStatus {
    pub is_error: bool,
    pub text: String,
}

impl BuilderStatus {
    pub fn info(text: impl Into<String>) -> Self {
        Self {
            is_error: false,
            text: text.into(),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            is_error: true,
            text: text.into(),
        }
    }
}

/// Editor-only authoring state. It is never serialized into the scene: only the
/// validated `ShoreRecipe` written through `EditorCommand` is durable.
#[derive(Clone, Debug)]
pub struct NeptuneBuilderState {
    /// Recipe draft. Its `revision` is the revision last loaded (or last
    /// committed); `plan_commit` writes the next revision.
    pub draft: Option<ShoreRecipe>,
    /// Node whose durable property the draft was loaded from. `None` means the
    /// draft is unbound (and committing fails closed).
    pub loaded_node: Option<NodeId>,
    /// Exact property value observed at load time. `None` means the property was
    /// absent. This is the stale-revision guard.
    pub loaded_value: Option<IrValue>,
    /// Optional snapshot supplied by a field reader; `None` uses the labelled sample.
    pub inspection: Option<ShoreInspectionSnapshot>,
    /// Receipt of the last explicit `apply_recipe_to_runtime` preview. Cleared
    /// whenever the draft is reloaded or committed so it cannot go stale.
    pub runtime_preview: Option<ShoreRecipeReceipt>,
    pub status: Option<BuilderStatus>,
}

impl Default for NeptuneBuilderState {
    fn default() -> Self {
        Self {
            draft: Some(ShoreRecipe::default()),
            loaded_node: None,
            loaded_value: None,
            inspection: None,
            runtime_preview: None,
            status: None,
        }
    }
}

impl NeptuneBuilderState {
    /// Replaces the draft with the durable recipe on `node`, or the default
    /// draft for `None`. Malformed properties return an error and leave the
    /// previous draft untouched.
    pub fn load_from_node(&mut self, node: Option<&IrNode>) -> Result<(), String> {
        match node {
            None => {
                self.draft = Some(ShoreRecipe::default());
                self.loaded_node = None;
                self.loaded_value = None;
                self.runtime_preview = None;
            }
            Some(node) => {
                let value = node.properties.get(SHORE_RECIPE_PROPERTY).cloned();
                let recipe = match &value {
                    Some(value) => ShoreRecipe::from_value(value)?,
                    None => ShoreRecipe::default(),
                };
                self.draft = Some(recipe);
                self.loaded_node = Some(node.id);
                self.loaded_value = value;
                self.runtime_preview = None;
            }
        }
        Ok(())
    }

    /// True when the node's property no longer matches the bytes this draft was loaded from.
    pub fn is_stale(&self, node: &IrNode) -> bool {
        self.loaded_node == Some(node.id)
            && self.loaded_value.as_ref() != node.properties.get(SHORE_RECIPE_PROPERTY)
    }

    /// The snapshot the panel draws: an explicitly supplied reader snapshot,
    /// otherwise the labelled offline sample fixture.
    pub fn inspection_snapshot(&self) -> ShoreInspectionSnapshot {
        self.inspection
            .clone()
            .unwrap_or_else(sample_inspection_snapshot)
    }

    /// Install a snapshot built from real runtime samples. This is the seam a
    /// Surf Cove / harness reader calls; `source` is kept exactly as supplied.
    pub fn set_inspection_from_runtime(
        &mut self,
        source: impl Into<String>,
        sample: &ShoreInspectionSample,
    ) -> Result<(), String> {
        self.inspection = Some(inspection_from_runtime(source, sample)?);
        Ok(())
    }

    /// Validates and plans the next commit against `node` without mutating anything.
    pub fn plan_commit(&self, node: &IrNode) -> Result<ShoreCommitPlan, String> {
        if self.loaded_node != Some(node.id) {
            return Err(
                "the shore draft is not loaded from this node — use Reset / load from node".into(),
            );
        }
        let draft = self
            .draft
            .as_ref()
            .ok_or_else(|| "no shore recipe draft is loaded".to_owned())?;
        draft
            .validate()
            .map_err(|error| format!("invalid shore recipe: {error}"))?;
        draft.plan_commit(node, self.loaded_value.as_ref())
    }

    /// Applies a planned commit to a scene directly (tests, headless tools).
    /// The panel instead routes through [`commit_to_app`] so Undo/Redo receives it.
    pub fn commit_to_scene(
        &mut self,
        scene: &mut IrScene,
        node_id: NodeId,
    ) -> Result<ShoreCommitPlan, String> {
        let node = scene
            .nodes
            .get(&node_id)
            .cloned()
            .ok_or_else(|| format!("node {node_id:?} is not in the scene"))?;
        let plan = self.plan_commit(&node)?;
        plan.command
            .apply(scene)
            .map_err(|error| format!("commit rejected by foreplay-ir: {error}"))?;
        self.finish_commit(&plan);
        Ok(plan)
    }

    fn finish_commit(&mut self, plan: &ShoreCommitPlan) {
        if let EditorCommand::SetProperty {
            node_id, new_value, ..
        } = &plan.command
        {
            self.loaded_node = Some(*node_id);
            self.loaded_value = new_value.clone();
        }
        self.draft = Some(plan.recipe.clone());
        self.runtime_preview = None;
    }
}

/// Validates the draft, preflights the command on a cloned scene, then dispatches
/// it through `ForeplayEditorApp::execute_command` so the existing Undo/Redo
/// authority records it. Any refusal leaves the scene, history and draft untouched.
pub fn commit_to_app(
    app: &mut ForeplayEditorApp,
    state: &mut NeptuneBuilderState,
) -> Result<ShoreCommitPlan, String> {
    let Some(node_id) = app.selected_node else {
        return Err("select a node in the Scene Hierarchy before committing a shore recipe".into());
    };
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .cloned()
        .ok_or_else(|| format!("selected node {node_id:?} is not in the active scene"))?;
    let plan = state.plan_commit(&node)?;

    // Fail closed before touching the undo stack: apply the exact command to a
    // throw-away copy of the scene. Only an accepted command reaches the app.
    let mut probe = app.session.tree.active_scene.clone();
    plan.command
        .apply(&mut probe)
        .map_err(|error| format!("commit rejected by foreplay-ir: {error}"))?;

    app.execute_command(plan.command.clone());

    // Read the durable value back through the same decoder used by load.
    let current = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .ok_or_else(|| format!("node {node_id:?} vanished after commit"))?;
    let readback = ShoreRecipe::from_node(current)
        .map_err(|error| format!("shore recipe readback failed: {error}"))?;
    if readback.as_ref() != Some(&plan.recipe) {
        return Err("shore recipe readback does not match the committed recipe".into());
    }

    state.finish_commit(&plan);
    Ok(plan)
}

/// Draws the Neptune Shore Builder tab. The durable recipe lives on the selected
/// node's `neptune_shore_recipe` property; everything else here is ephemeral.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let mut state = std::mem::take(&mut app.neptune_builder);
    show_with_state(app, ui, &mut state);
    app.neptune_builder = state;
}

fn show_with_state(app: &mut ForeplayEditorApp, ui: &mut Ui, state: &mut NeptuneBuilderState) {
    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("NEPTUNE SHORE BUILDER")
                    .strong()
                    .color(CHROMA_CYAN_2D),
            );
            ui.separator();
            ui.label(
                RichText::new("T3 / T5 shoreline authoring · foreplay-ir is the single source of truth")
                    .small()
                    .color(COLOR_TEXT_MUTED),
            );
        });
        ui.label(
            "Transient tool state is not scene state. One serializable recipe feeds preview, \
             validation and commit; an accepted edit is an invertible EditorCommand::SetProperty \
             so Undo/Redo owns the history.",
        );
        ui.separator();

        show_inspection_section(ui, &state.inspection_snapshot());
        ui.separator();

        let selected = app
            .selected_node
            .and_then(|id| app.session.tree.active_scene.nodes.get(&id).cloned());
        if state.loaded_node != app.selected_node {
            match state.load_from_node(selected.as_ref()) {
                Ok(()) => {
                    state.status = Some(BuilderStatus::info(match (&selected, &state.loaded_value) {
                        (Some(node), Some(_)) => format!(
                            "Loaded shore recipe from node '{}' ({}).",
                            node.name, node.class_name
                        ),
                        (Some(node), None) => format!(
                            "Node '{}' has no shore recipe yet — editing a default draft; the first commit writes revision 1.",
                            node.name
                        ),
                        (None, _) => {
                            "No node selected — editing an unbound default draft. Select a node to commit."
                                .into()
                        }
                    }));
                }
                Err(error) => {
                    state.draft = None;
                    state.loaded_node = app.selected_node;
                    state.loaded_value = None;
                    state.runtime_preview = None;
                    state.status = Some(BuilderStatus::error(format!(
                        "Cannot load shore recipe: {error}"
                    )));
                }
            }
        }

        if let Some(node) = &selected {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Bound node").strong());
                ui.label(format!(
                    "{} · {} · {:?}",
                    node.name, node.class_name, node.id
                ));
            });
            match ShoreRecipe::from_node(node) {
                Ok(Some(recipe)) => {
                    ui.label(format!(
                        "Durable recipe revision: {} · an accepted commit writes revision {}.",
                        recipe.revision,
                        recipe.revision.saturating_add(1)
                    ));
                }
                Ok(None) => {
                    ui.label(
                        "Durable recipe: none on this node yet · the first commit writes revision 1.",
                    );
                }
                Err(error) => {
                    ui.colored_label(
                        COLOR_ERROR_RED,
                        format!("Durable shore recipe is unreadable: {error}"),
                    );
                }
            }
            if state.is_stale(node) {
                ui.colored_label(
                    COLOR_WARN_YELLOW,
                    "Stale: this node's shore recipe changed since the draft was loaded. \
                     Use “Reset / load from node” before committing.",
                );
            }
        } else {
            ui.colored_label(
                COLOR_WARN_YELLOW,
                "No node selected — select a node in the Scene Hierarchy to bind the recipe. \
                 Commit fails closed without a node.",
            );
        }

        if ui
            .add_enabled(
                selected.is_some(),
                egui::Button::new("Reset / load from node"),
            )
            .on_hover_text(
                "Discard the draft and re-read the neptune_shore_recipe property from the selected node",
            )
            .clicked()
        {
            match state.load_from_node(selected.as_ref()) {
                Ok(()) => {
                    state.status = Some(BuilderStatus::info(match &state.loaded_value {
                        Some(_) => "Reloaded the shore recipe from the selected node.".to_owned(),
                        None => "No recipe on the selected node — reset to the default draft."
                            .to_owned(),
                    }));
                }
                Err(error) => {
                    state.draft = None;
                    state.loaded_value = None;
                    state.runtime_preview = None;
                    state.status = Some(BuilderStatus::error(format!(
                        "Cannot load shore recipe: {error}"
                    )));
                }
            }
        }

        ui.separator();
        if let Some(draft) = state.draft.as_mut() {
            authoring_controls(ui, draft);
        } else {
            ui.colored_label(
                COLOR_ERROR_RED,
                "No shore recipe draft is loaded. Select a node, then use “Reset / load from node”.",
            );
        }
        // Runtime bridge preview: the same draft mapped through the real
        // foreplay-terrain consumer. It never writes the scene or a live field.
        let runtime_draft = state.draft.clone();
        if let Some(recipe) = runtime_draft.as_ref() {
            runtime_bridge_preview(ui, recipe, &mut state.runtime_preview);
        }
        let mut commit_clicked = false;
        if state.draft.is_some() {
            ui.add_space(4.0);
            commit_clicked = ui
                .button("Commit recipe")
                .on_hover_text(
                    "Validate the drafting recipe, then apply an invertible EditorCommand::SetProperty to the selected node",
                )
                .clicked();
        }
        if commit_clicked {
            match commit_to_app(app, state) {
                Ok(plan) => {
                    state.status = Some(BuilderStatus::info(format!(
                        "Committed shore recipe revision {} to node {:?}. Undo/Redo reverts this exact property edit.",
                        plan.recipe.revision, app.selected_node
                    )));
                }
                Err(error) => {
                    state.status = Some(BuilderStatus::error(format!("Commit refused: {error}")));
                }
            }
        }

        if let Some(status) = &state.status {
            let color = if status.is_error {
                COLOR_ERROR_RED
            } else {
                COLOR_SUCCESS_GREEN
            };
            ui.colored_label(color, &status.text);
        }

        ui.separator();
        show_field_legend(ui);
    });
}

fn show_inspection_section(ui: &mut Ui, snapshot: &ShoreInspectionSnapshot) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Field snapshot — read only").strong());
            ui.separator();
            ui.label(
                RichText::new(format!("Source: {}", snapshot.source))
                    .small()
                    .color(COLOR_TEXT_MUTED),
            );
        });
        let inspection = &snapshot.inspection;
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "Snapshot domain: {} · field revision: {}",
                if inspection.domain_id.is_empty() {
                    "(unspecified)"
                } else {
                    inspection.domain_id.as_str()
                },
                inspection.revision
            ));
        });
        if let Err(error) = inspection.validate() {
            ui.colored_label(COLOR_ERROR_RED, format!("Snapshot rejected: {error}"));
        }
        egui::Grid::new("neptune_builder_snapshot")
            .num_columns(4)
            .striped(true)
            .show(ui, |ui| {
                snapshot_value(ui, "Depth", inspection.depth_m, "m");
                snapshot_value(ui, "Flow speed", inspection.flow_speed_mps, "m/s");
                ui.end_row();
                snapshot_value(ui, "Breaking", inspection.breaking, "");
                snapshot_value(ui, "Water table", inspection.water_table_m, "m");
                ui.end_row();
                snapshot_value(ui, "Film", inspection.film, "");
                snapshot_value(ui, "Pore", inspection.pore, "");
                ui.end_row();
                snapshot_value(ui, "Foam density", inspection.foam_density, "");
                snapshot_value(ui, "Foam age", inspection.foam_age_s, "s");
                ui.end_row();
                snapshot_value(ui, "Packing", inspection.packing, "");
                ui.end_row();
            });
        ui.label(
            RichText::new(if snapshot.source == SAMPLE_INSPECTION_SOURCE {
                "Offline sample fixture — not loaded from a runtime field. This editor has no live \
                 Surf Cove link; a reader can replace it via inspection_from_runtime(source, sample)."
            } else {
                "Caller-supplied runtime snapshot — the source label above is preserved verbatim. \
                 The panel does not verify liveness; the caller owns the label's accuracy."
            })
            .small()
            .color(COLOR_TEXT_MUTED),
        );
    });
}

fn snapshot_value(ui: &mut Ui, label: &str, value: f32, unit: &str) {
    ui.label(RichText::new(label).strong());
    if unit.is_empty() {
        ui.label(format!("{value:.3}"));
    } else {
        ui.label(format!("{value:.3} {unit}"));
    }
}

/// Shows the real `foreplay-terrain` mapping of the current draft. This is a
/// pure, zero-bed preview: it never touches the node property, the scene or a
/// live field. The explicit button runs `apply_recipe_to_runtime` on a zero bed
/// and stores only its receipt.
fn runtime_bridge_preview(
    ui: &mut Ui,
    draft: &ShoreRecipe,
    preview: &mut Option<ShoreRecipeReceipt>,
) {
    ui.collapsing(
        "Runtime bridge — foreplay-terrain mapping (preview only)",
        |ui| match ShoreRuntimeRecipe::from_recipe(draft) {
            Err(error) => {
                ui.colored_label(
                    COLOR_ERROR_RED,
                    format!("Runtime mapping refused: {error}"),
                );
            }
            Ok(runtime) => {
                let contact = &runtime.contact;
                let foam = &runtime.foam;
                ui.label(format!(
                    "Mapped ShoreContactConfig: {} × {} cells at {:.3} m, origin ({:.2}, {:.2}) m · \
                     bounds/resolution match recipe: {}",
                    contact.width,
                    contact.height,
                    contact.cell_size_m,
                    contact.origin_m[0],
                    contact.origin_m[1],
                    if runtime.matches_contact_config(contact) {
                        "yes"
                    } else {
                        "no"
                    }
                ));
                ui.label(format!(
                    "Contact: coverage {:.4} m · film fill {:.2}/s · drain {:.3}/s · \
                     pore fill {:.2}/s · drain {:.4}/s · packed floor {:.3}",
                    contact.coverage_depth_m,
                    contact.film_fill_per_s,
                    contact.film_drain_per_s,
                    contact.pore_fill_per_s,
                    contact.pore_drain_per_s,
                    contact.packed_pore_floor
                ));
                ui.label(format!(
                    "Foam: strand {:.3} · max density {:.2} · decay {:.4} + {:.4}×density /s · \
                     resuspend {:.2}/s · max age {:.1} s",
                    foam.strand_fraction,
                    foam.max_density,
                    foam.dry_decay_base_per_s,
                    foam.dry_decay_thickness_per_s,
                    foam.wet_resuspend_per_s,
                    foam.max_age_s
                ));
                ui.label(format!(
                    "Enabled lanes: film {} · pores {} · foam {} · packing {} · erosion {}",
                    runtime.tuning.enabled.film,
                    runtime.tuning.enabled.pores,
                    runtime.tuning.enabled.foam,
                    runtime.tuning.enabled.packing,
                    runtime.tuning.enabled.erosion
                ));

                // A preview from an older draft must not be presented as current.
                if preview
                    .as_ref()
                    .is_some_and(|receipt| receipt.recipe_hash != runtime.recipe_hash)
                {
                    *preview = None;
                }
                if ui
                    .button("Apply recipe to runtime preview (zero bed)")
                    .on_hover_text(
                        "Instantiate a preview ShoreContactField + ShoreFoamField on a zero bed and show the deterministic receipt; no scene write",
                    )
                    .clicked()
                {
                    let bed = vec![0.0; draft.cell_count() as usize];
                    match apply_recipe_to_runtime(draft, &bed) {
                        Ok(application) => {
                            *preview = Some(application.receipt);
                        }
                        Err(error) => {
                            *preview = None;
                            ui.colored_label(
                                COLOR_ERROR_RED,
                                format!("Runtime apply refused: {error}"),
                            );
                        }
                    }
                }
                if let Some(receipt) = preview.as_ref() {
                    ui.label(format!(
                        "Applied receipt: recipe r{} · runtime {} · contact state {} · \
                         foam state {} · combined state {}",
                        receipt.recipe_revision,
                        receipt.runtime_hash,
                        receipt.contact_state_hash,
                        receipt.foam_state_hash,
                        receipt.state_hash
                    ));
                }
                ui.label(
                    RichText::new(
                        "Derived only from the current draft through foreplay-terrain's real \
                         ShoreContactConfig/ShoreFoamConfig mapping; no live field or node write.",
                    )
                    .small()
                    .color(COLOR_TEXT_MUTED),
                );
            }
        },
    );
}

fn authoring_controls(ui: &mut Ui, draft: &mut ShoreRecipe) {
    ui.label(RichText::new("Authoring draft (transient)").strong());

    ui.collapsing("Domain & footprint", |ui| {
        ui.horizontal(|ui| {
            ui.label("Domain id");
            ui.add(
                TextEdit::singleline(&mut draft.domain_id)
                    .desired_width(130.0)
                    .char_limit(SHORE_MAX_ID_BYTES),
            )
            .on_hover_text("Neptune domain this shoreline support belongs to");
            ui.label("Label");
            ui.add(
                TextEdit::singleline(&mut draft.label)
                    .desired_width(230.0)
                    .char_limit(SHORE_MAX_LABEL_BYTES),
            );
        });
        egui::Grid::new("neptune_builder_bounds")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Min X / Z");
                ui.horizontal(|ui| {
                    for value in &mut draft.bounds_min_xz_m {
                        ui.add(
                            DragValue::new(value)
                                .range(-1_000_000.0..=1_000_000.0)
                                .speed(0.1)
                                .suffix(" m"),
                        );
                    }
                });
                ui.end_row();
                ui.label("Max X / Z");
                ui.horizontal(|ui| {
                    for value in &mut draft.bounds_max_xz_m {
                        ui.add(
                            DragValue::new(value)
                                .range(-1_000_000.0..=1_000_000.0)
                                .speed(0.1)
                                .suffix(" m"),
                        );
                    }
                });
                ui.end_row();
                ui.label("Resolution X / Z");
                ui.horizontal(|ui| {
                    for value in &mut draft.resolution {
                        ui.add(
                            DragValue::new(value).range(1..=SHORE_MAX_RESOLUTION_AXIS),
                        );
                    }
                    ui.label("cells");
                });
                ui.end_row();
            });
        let footprint = draft.footprint_m();
        let cell = draft.cell_size_xz_m();
        ui.label(
            RichText::new(format!(
                "World footprint: X {:.2} … {:.2} m · Z {:.2} … {:.2} m",
                draft.bounds_min_xz_m[0],
                draft.bounds_max_xz_m[0],
                draft.bounds_min_xz_m[1],
                draft.bounds_max_xz_m[1]
            ))
            .strong(),
        );
        ui.label(format!(
            "Resolution: {} × {} = {} cells · footprint {:.2} × {:.2} m · cell size {:.3} × {:.3} m",
            draft.resolution[0],
            draft.resolution[1],
            draft.cell_count(),
            footprint[0],
            footprint[1],
            cell[0],
            cell[1]
        ));
    });

    ui.collapsing("Wetting — film and pore bias", |ui| {
        ui.add(Slider::new(&mut draft.wet.wetting_bias, 0.0..=1.0).text("Wetting bias"));
        ui.add(Slider::new(&mut draft.wet.film_bias, 0.0..=1.0).text("Film bias"));
        ui.add(Slider::new(&mut draft.wet.pore_bias, 0.0..=1.0).text("Pore bias"));
        ui.add(
            Slider::new(&mut draft.wet.film_retention_scale, 0.25..=4.0)
                .logarithmic(true)
                .text("Film retention ×"),
        );
        ui.add(
            Slider::new(&mut draft.wet.pore_retention_scale, 0.25..=4.0)
                .logarithmic(true)
                .text("Pore retention ×"),
        );
    });

    ui.collapsing("Foam — source, film adhesion, seed, aging", |ui| {
        ui.add(Slider::new(&mut draft.foam.source, 0.0..=1.0).text("Foam source"));
        ui.add(Slider::new(&mut draft.foam.density_bias, 0.0..=1.0).text("Density bias"));
        ui.add(Slider::new(&mut draft.foam.film_adhesion, 0.0..=1.0).text("Film adhesion"));
        ui.horizontal(|ui| {
            ui.label("Seed");
            ui.add(
                DragValue::new(&mut draft.foam.seed)
                    .speed(1.0)
                    .range(0..=SHORE_MAX_SEED),
            );
        });
        ui.add(
            Slider::new(&mut draft.foam.aging_s, 0.25..=600.0)
                .logarithmic(true)
                .text("Aging (s)"),
        );
    });

    ui.collapsing("Packing & erosion", |ui| {
        ui.add(
            Slider::new(&mut draft.sediment.packing_strength, 0.0..=1.0).text("Packing strength"),
        );
        ui.add(
            Slider::new(&mut draft.sediment.erosion_strength, 0.0..=1.0).text("Erosion strength"),
        );
    });

    ui.collapsing("Enabled field lanes", |ui| {
        ui.checkbox(&mut draft.enabled.film, "Film — fast surface wetness");
        ui.checkbox(&mut draft.enabled.pores, "Pores — slow retained water");
        ui.checkbox(&mut draft.enabled.foam, "Foam — source and aging");
        ui.checkbox(&mut draft.enabled.packing, "Packing — sediment support");
        ui.checkbox(&mut draft.enabled.erosion, "Erosion — sediment loss");
    });

    ui.collapsing("Budget notes", |ui| {
        ui.add(
            TextEdit::multiline(&mut draft.budget_notes)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .char_limit(SHORE_MAX_BUDGET_NOTES_BYTES),
        );
        ui.label(
            RichText::new("Bounded authoring note for review; not a runtime setting.")
                .small()
                .color(COLOR_TEXT_MUTED),
        );
    });

    match draft.validate() {
        Ok(()) => {
            ui.colored_label(
                COLOR_SUCCESS_GREEN,
                format!(
                    "Valid. Recipe hash {}.",
                    draft.stable_hash_hex().unwrap_or_default()
                ),
            );
        }
        Err(error) => {
            ui.colored_label(COLOR_ERROR_RED, format!("Invalid: {error}"));
        }
    }

    ui.collapsing("Derived preview — same recipe as commit", |ui| {
        if let Err(error) = draft.validate() {
            ui.colored_label(COLOR_ERROR_RED, format!("No preview: {error}"));
            return;
        }
        for line in preview_lines(draft) {
            ui.label(line);
        }
        ui.label(
            RichText::new(
                "Derived from the validated recipe only; no GPU field, water state or world write.",
            )
            .small()
            .color(COLOR_TEXT_MUTED),
        );
    });
}

/// Deterministic summary of the recipe fields that would be cooked. Kept pure
/// so the same recipe object, not a second state, drives preview and commit.
pub fn preview_lines(recipe: &ShoreRecipe) -> Vec<String> {
    let cell = recipe.cell_size_xz_m();
    let footprint = recipe.footprint_m();
    let mut lines = vec![format!(
        "Footprint {:.2} × {:.2} m: X {:.2}…{:.2} m, Z {:.2}…{:.2} m at {} × {} cells ({:.3} × {:.3} m/cell).",
        footprint[0],
        footprint[1],
        recipe.bounds_min_xz_m[0],
        recipe.bounds_max_xz_m[0],
        recipe.bounds_min_xz_m[1],
        recipe.bounds_max_xz_m[1],
        recipe.resolution[0],
        recipe.resolution[1],
        cell[0],
        cell[1]
    )];
    lines.push(if recipe.enabled.film {
        format!(
            "Film lane ON: wetting bias {:.2}, film bias {:.2}, retention ×{:.2}.",
            recipe.wet.wetting_bias, recipe.wet.film_bias, recipe.wet.film_retention_scale
        )
    } else {
        "Film lane OFF.".to_owned()
    });
    lines.push(if recipe.enabled.pores {
        format!(
            "Pore lane ON: pore bias {:.2}, retention ×{:.2}.",
            recipe.wet.pore_bias, recipe.wet.pore_retention_scale
        )
    } else {
        "Pore lane OFF.".to_owned()
    });
    lines.push(if recipe.enabled.foam {
        format!(
            "Foam ON: source {:.2}, density bias {:.2}, film adhesion {:.2}, seed {}, aging {:.2} s.",
            recipe.foam.source,
            recipe.foam.density_bias,
            recipe.foam.film_adhesion,
            recipe.foam.seed,
            recipe.foam.aging_s
        )
    } else {
        "Foam lane OFF.".to_owned()
    });
    lines.push(format!(
        "Packing {} ({:.2}) · erosion {} ({:.2}).",
        if recipe.enabled.packing { "ON" } else { "OFF" },
        recipe.sediment.packing_strength,
        if recipe.enabled.erosion { "ON" } else { "OFF" },
        recipe.sediment.erosion_strength
    ));
    lines
}

fn show_field_legend(ui: &mut Ui) {
    ui.collapsing("Field state legend", |ui| {
        egui::Grid::new("neptune_builder_legend")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                legend_row(
                    ui,
                    "Film",
                    "Fast surface wetness; dries in seconds. 0 dry … 1 saturated.",
                );
                legend_row(
                    ui,
                    "Pore",
                    "Slow retained water inside the bed. 0 dry … 1 saturated.",
                );
                legend_row(
                    ui,
                    "Foam",
                    "Residue density. Aging is the lifetime driving its decay.",
                );
                legend_row(
                    ui,
                    "Packing",
                    "Grain support/cohesion in the sediment field, 0..1.",
                );
                legend_row(
                    ui,
                    "Breaking",
                    "Breaker activity from the shared Neptune sample, 0..1.",
                );
            });
    });
    ui.collapsing("How this slice is bounded", |ui| {
        ui.label(
            "• No Dig / Pour / Wall buttons: the sand/packing authority is not wired into this panel, \
             so those tools would pretend to edit state.",
        );
        ui.label(
            "• No live field link: the snapshot above is a read-only source or the labelled offline sample fixture.",
        );
        ui.label(
            "• Validation, preview lines, hashing and commit all read the same serializable ShoreRecipe \
             stored at neptune_shore_recipe; the editor keeps no second wetness or foam state.",
        );
        ui.label(
            "• Stale edits fail closed: the loaded property bytes are compared with the node before \
             EditorCommand::SetProperty is built, and foreplay-ir rejects a mismatched old_value.",
        );
    });
}

fn legend_row(ui: &mut Ui, state: &str, meaning: &str) {
    ui.label(RichText::new(state).strong());
    ui.label(meaning);
    ui.end_row();
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::shore_recipe::ShoreWetControls;
    use std::collections::BTreeMap;

    fn fixture_node(id: u32, name: &str) -> IrNode {
        IrNode {
            id: NodeId::new(id, 1).unwrap(),
            name: name.into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        }
    }

    fn app_with_node() -> (ForeplayEditorApp, NodeId) {
        let mut app = ForeplayEditorApp::new("NeptuneBuilderTest");
        let id = NodeId::new(1, 1).unwrap();
        app.execute_command(EditorCommand::InsertNode {
            node: fixture_node(1, "Surf Cove shore support"),
        });
        app.selected_node = Some(id);
        (app, id)
    }

    #[test]
    fn sample_inspection_is_labelled_as_an_offline_fixture() {
        let snapshot = sample_inspection_snapshot();
        assert!(snapshot.source.contains("Sample fixture"));
        assert!(snapshot.source.contains("not a live Surf Cove"));
        snapshot.inspection.validate().unwrap();
        assert!(snapshot.inspection.film > 0.0 && snapshot.inspection.pore > 0.0);
        assert!(snapshot.inspection.foam_density > 0.0 && snapshot.inspection.packing > 0.0);
        assert!(snapshot.inspection.revision > 0);

        let mut state = NeptuneBuilderState::default();
        assert_eq!(state.inspection_snapshot(), snapshot);
        let supplied = ShoreInspectionSnapshot::new(
            "test adapter",
            ShoreInspection {
                domain_id: "surf-cove".into(),
                ..ShoreInspection::default()
            },
        );
        state.inspection = Some(supplied.clone());
        assert_eq!(state.inspection_snapshot(), supplied);
    }

    #[test]
    fn commit_readback_undo_roundtrip_uses_invertible_editor_command() {
        let (mut app, id) = app_with_node();
        let before = app.session.tree.active_scene.clone();
        let mut state = NeptuneBuilderState::default();
        state.load_from_node(Some(&before.nodes[&id])).unwrap();
        assert_eq!(state.loaded_node, Some(id));
        assert_eq!(state.loaded_value, None);
        state.draft.as_mut().unwrap().wet.wetting_bias = 0.77;
        state.draft.as_mut().unwrap().foam.seed = 91;
        state.draft.as_mut().unwrap().budget_notes = "T3/S0 48 × 32 m at 0.40 m".into();

        let history_before_commit = app.command_history_count;
        let plan = commit_to_app(&mut app, &mut state).unwrap();
        assert_eq!(plan.recipe.revision, 1);
        let committed = app.session.tree.active_scene.nodes[&id].clone();
        let readback = ShoreRecipe::from_node(&committed).unwrap().unwrap();
        assert_eq!(readback, plan.recipe);
        assert_eq!(readback.wet.wetting_bias, 0.77);
        assert_eq!(readback.foam.seed, 91);
        assert_eq!(state.draft.as_ref().unwrap().revision, 1);
        assert_eq!(
            state.loaded_value.as_ref(),
            committed.properties.get(SHORE_RECIPE_PROPERTY)
        );
        assert_eq!(app.command_history_count, history_before_commit + 1);

        // The exact inverse of the emitted command restores the old scene.
        let mut inverse_scene = app.session.tree.active_scene.clone();
        plan.command.inverse().apply(&mut inverse_scene).unwrap();
        assert_eq!(inverse_scene, before);

        // HarnessSession Undo/Redo now owns the same edit.
        app.undo();
        assert_eq!(
            app.session.tree.active_scene.nodes[&id]
                .properties
                .get(SHORE_RECIPE_PROPERTY),
            None
        );
        app.redo();
        let redone = app.session.tree.active_scene.nodes[&id].clone();
        assert_eq!(
            ShoreRecipe::from_node(&redone).unwrap(),
            Some(plan.recipe.clone())
        );
    }

    #[test]
    fn stale_revision_and_missing_node_fail_closed_without_history_change() {
        let (mut app, id) = app_with_node();
        let mut state = NeptuneBuilderState::default();
        state
            .load_from_node(Some(&app.session.tree.active_scene.nodes[&id]))
            .unwrap();
        state.draft.as_mut().unwrap().wet = ShoreWetControls {
            wetting_bias: 0.6,
            ..ShoreWetControls::default()
        };

        // Another writer commits revision 1 under this draft.
        let mut other_state = NeptuneBuilderState::default();
        other_state
            .load_from_node(Some(&app.session.tree.active_scene.nodes[&id]))
            .unwrap();
        other_state.draft.as_mut().unwrap().label = "Other writer".into();
        let other_plan = commit_to_app(&mut app, &mut other_state).unwrap();
        assert_eq!(other_plan.recipe.revision, 1);
        let history_before_stale = app.command_history_count;
        let scene_before_stale = app.session.tree.active_scene.clone();

        assert!(state.is_stale(&app.session.tree.active_scene.nodes[&id]));
        let error = commit_to_app(&mut app, &mut state).unwrap_err();
        assert!(error.contains("stale"), "{error}");
        assert_eq!(app.command_history_count, history_before_stale);
        assert_eq!(app.session.tree.active_scene, scene_before_stale);
        assert_eq!(
            ShoreRecipe::from_node(&app.session.tree.active_scene.nodes[&id])
                .unwrap()
                .unwrap()
                .label,
            "Other writer"
        );

        // Explicit reload sees revision 1 and the next accepted commit is revision 2.
        state
            .load_from_node(Some(&app.session.tree.active_scene.nodes[&id]))
            .unwrap();
        assert!(!state.is_stale(&app.session.tree.active_scene.nodes[&id]));
        let second = commit_to_app(&mut app, &mut state).unwrap();
        assert_eq!(second.recipe.revision, 2);

        // No selected node: nothing is written and the message says why.
        let history_before_no_node = app.command_history_count;
        let scene_before_no_node = app.session.tree.active_scene.clone();
        app.selected_node = None;
        let error = commit_to_app(&mut app, &mut state).unwrap_err();
        assert!(error.contains("select a node"), "{error}");
        assert_eq!(app.command_history_count, history_before_no_node);
        assert_eq!(app.session.tree.active_scene, scene_before_no_node);
    }

    #[test]
    fn invalid_draft_fails_closed_and_keeps_ir_unchanged() {
        let (mut app, id) = app_with_node();
        let mut state = NeptuneBuilderState::default();
        state
            .load_from_node(Some(&app.session.tree.active_scene.nodes[&id]))
            .unwrap();
        state.draft.as_mut().unwrap().wet.wetting_bias = f32::NAN;
        let history = app.command_history_count;
        let scene = app.session.tree.active_scene.clone();
        let error = commit_to_app(&mut app, &mut state).unwrap_err();
        assert!(
            error.contains("finite") || error.contains("wetting_bias"),
            "{error}"
        );
        assert_eq!(app.command_history_count, history);
        assert_eq!(app.session.tree.active_scene, scene);
        assert!(state.loaded_value.is_none());

        // A malformed durable property on a node is rejected on load, never guessed.
        let mut bad_scene = scene.clone();
        bad_scene.nodes.get_mut(&id).unwrap().properties.insert(
            SHORE_RECIPE_PROPERTY.into(),
            IrValue::String("not a shore recipe".into()),
        );
        let mut bad_state = NeptuneBuilderState::default();
        assert!(
            bad_state
                .load_from_node(Some(&bad_scene.nodes[&id]))
                .is_err()
        );
        assert_eq!(bad_state.loaded_node, None);
    }

    #[test]
    fn preview_lines_follow_the_recipe_and_its_enabled_flags() {
        let recipe = ShoreRecipe::default();
        let lines = preview_lines(&recipe);
        assert!(lines[0].contains("48.00") && lines[0].contains("120 × 80"));
        assert!(lines[1].contains("Film lane ON"));
        assert!(lines[3].starts_with("Foam ON"));
        assert!(lines[4].contains("erosion OFF"));
        let mut disabled = recipe.clone();
        disabled.enabled.foam = false;
        assert_eq!(preview_lines(&disabled)[3], "Foam lane OFF.");
    }

    #[test]
    fn neptune_builder_renders_headlessly_and_tracks_selected_node() {
        let (mut app, id) = app_with_node();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| show(&mut app, ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
        assert_eq!(app.neptune_builder.loaded_node, Some(id));
        assert!(app.neptune_builder.draft.is_some());
    }

    #[test]
    fn inspection_from_runtime_preserves_caller_source_and_samples() {
        let sample = ShoreInspectionSample {
            domain_id: "surf-cove".into(),
            tick: 4321,
            revision: 9,
            depth_m: 0.62,
            water_table_m: -0.18,
            flow_speed_mps: 1.35,
            breaking: 0.68,
            film: 0.74,
            pore: 0.31,
            foam_density: 0.46,
            foam_age_s: 5.5,
            packing: 0.58,
        };
        let snapshot =
            inspection_from_runtime("test Surf Cove adapter (caller-supplied label)", &sample)
                .unwrap();
        assert_eq!(
            snapshot.source,
            "test Surf Cove adapter (caller-supplied label)"
        );
        assert_eq!(snapshot.inspection.domain_id, "surf-cove");
        assert_eq!(snapshot.inspection.revision, 9);
        assert_eq!(snapshot.inspection.depth_m, 0.62);
        assert_eq!(snapshot.inspection.foam_density, 0.46);
        assert_eq!(snapshot.inspection.packing, 0.58);

        // The state seam installs the same snapshot and keeps the source.
        let mut state = NeptuneBuilderState::default();
        state
            .set_inspection_from_runtime("another caller label", &sample)
            .unwrap();
        assert_eq!(
            state.inspection.as_ref().unwrap().source,
            "another caller label"
        );
        assert_ne!(
            state.inspection_snapshot().source,
            SAMPLE_INSPECTION_SOURCE.to_owned()
        );

        // Empty source and an out-of-range sample are refused, not relabelled.
        assert!(inspection_from_runtime("  ", &sample).is_err());
        let mut bad = sample;
        bad.breaking = 2.0;
        assert!(inspection_from_runtime("test", &bad).is_err());
    }

    #[test]
    fn loaded_node_recipe_roundtrips_into_the_terrain_runtime_consumer() {
        let (mut app, id) = app_with_node();
        let mut state = NeptuneBuilderState::default();
        state
            .load_from_node(Some(&app.session.tree.active_scene.nodes[&id]))
            .unwrap();
        state.draft.as_mut().unwrap().wet.wetting_bias = 0.8;
        state.draft.as_mut().unwrap().foam.aging_s = 3.0;

        // A recipe read back from the node after commit is the exact input the
        // terrain runtime consumes.
        let plan = commit_to_app(&mut app, &mut state).unwrap();
        let node = app.session.tree.active_scene.nodes[&id].clone();
        let loaded = ShoreRecipe::from_node(&node).unwrap().unwrap();
        assert_eq!(loaded, plan.recipe);

        let bed = vec![0.0; loaded.cell_count() as usize];
        let application =
            foreplay_terrain::shore_recipe_runtime::apply_recipe_to_runtime(&loaded, &bed).unwrap();
        assert_eq!(application.receipt.recipe_revision, loaded.revision);
        assert_eq!(
            application.receipt.recipe_hash,
            loaded.stable_hash_hex().unwrap()
        );
        assert_eq!(application.contact.width(), 120);
        assert_eq!(application.contact.height(), 80);
        assert_eq!(application.contact.config().cell_size_m, 0.4);
        assert_eq!(application.contact.config().origin_m, [-24.0, -16.0]);
        assert!(
            application.contact.config().film_fill_per_s
                > foreplay_terrain::shore_contact::ShoreContactConfig::default().film_fill_per_s
        );
        // A preview receipt is invalidated by the accepted commit.
        assert!(state.runtime_preview.is_none());
        assert_eq!(
            foreplay_terrain::shore_recipe_runtime::apply_recipe_to_runtime(&loaded, &bed)
                .unwrap()
                .receipt,
            application.receipt
        );
    }
}
