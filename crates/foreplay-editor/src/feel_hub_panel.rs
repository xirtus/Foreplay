//! Live Feel Hub panel (`F8`): a floating window over the editor (and PIE) with five tabs
//! (Combat, Movement, Stealth, Mount, Presets), per-target sliders, A/B slots (`F9` flips),
//! reset to originals and a changed-only export copied to the clipboard.
//!
//! All edits go through `ForeplayEditorApp::execute_command` (`EditorCommand::TuneFeelSpec`),
//! so they are undoable, recorded by the Atlas time-travel recorder, and discarded when PIE
//! stops (the pre-play snapshot is restored). Nothing becomes a real default until the
//! exported values are written back on purpose.

use crate::theme::{COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_WARN_YELLOW};
use crate::{ForeplayEditorApp, LogLevel};
use egui::{RichText, ScrollArea, Ui};
use foreplay_core::feel_hub::{
    effective_value, preset_command, tune_command, Confidence, FeelSlot, FeelTab, FeelTuner, FEEL_DIALS,
    FEEL_PRESETS,
};

/// Which tab of the hub is showing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FeelHubTab {
    Dials(FeelTab),
    Presets,
}

/// Per-scene tuning state stored on [`crate::scene_doc::OpenSceneDoc`] so switching scenes
/// never leaks baselines, A/B slots, or export text across scenes.
#[derive(Clone, Debug, Default)]
pub struct FeelHubSceneState {
    pub tuner: FeelTuner,
    pub last_slot: Option<FeelSlot>,
    pub last_export: String,
}

/// Persistent panel state (survives PIE stop so A/B slots and the export stay available;
/// `tuner`, `last_slot`, and `last_export` are swapped per scene on document switches).
#[derive(Debug)]
pub struct FeelHubState {
    pub open: bool,
    pub tab: FeelHubTab,
    /// Who the sliders and presets act on (`player`, `npc`, a node name...).
    pub target: String,
    pub tuner: FeelTuner,
    pub last_slot: Option<FeelSlot>,
    pub last_export: String,
}

impl FeelHubState {
    /// Moves the active scene's Feel Hub tuning state out for storage on its `OpenSceneDoc`.
    pub fn take_scene_state(&mut self) -> FeelHubSceneState {
        FeelHubSceneState {
            tuner: std::mem::take(&mut self.tuner),
            last_slot: self.last_slot.take(),
            last_export: std::mem::take(&mut self.last_export),
        }
    }

    /// Loads a scene document's Feel Hub tuning state into the active panel.
    pub fn set_scene_state(&mut self, scene: FeelHubSceneState) {
        self.tuner = scene.tuner;
        self.last_slot = scene.last_slot;
        self.last_export = scene.last_export;
    }
}

impl Default for FeelHubState {
    fn default() -> Self {
        Self {
            open: false,
            tab: FeelHubTab::Dials(FeelTab::Combat),
            target: "player".to_string(),
            tuner: FeelTuner::new(),
            last_slot: None,
            last_export: String::new(),
        }
    }
}

/// Handles the hub hotkeys. Call once per frame before drawing.
pub fn handle_hotkeys(app: &mut ForeplayEditorApp, input: &egui::InputState) {
    if input.key_pressed(egui::Key::F8) {
        app.feel_hub_state.open = !app.feel_hub_state.open;
    }
    if input.key_pressed(egui::Key::F9) {
        toggle_ab(app);
    }
}

fn toggle_ab(app: &mut ForeplayEditorApp) {
    let next = match app.feel_hub_state.last_slot {
        Some(FeelSlot::A) => FeelSlot::B,
        _ => FeelSlot::A,
    };
    recall(app, next);
}

fn recall(app: &mut ForeplayEditorApp, slot: FeelSlot) {
    let cmd = app.feel_hub_state.tuner.recall_slot_command(&app.session.tree.active_scene, slot);
    match cmd {
        Some(cmd) => {
            app.execute_command(cmd);
            app.feel_hub_state.last_slot = Some(slot);
            app.log(LogLevel::Info, format!("Feel Hub: switched to slot {slot:?}"));
        }
        None => app.log(LogLevel::Warn, format!("Feel Hub: slot {slot:?} is empty, save it first")),
    }
}

/// Draws the hub window when open.
pub fn render(app: &mut ForeplayEditorApp, ctx: &egui::Context) {
    if !app.feel_hub_state.open {
        return;
    }
    let target = app.feel_hub_state.target.clone();
    app.feel_hub_state.tuner.track_target(&app.session.tree.active_scene, &target);

    let mut open = true;
    egui::Window::new("Feel Hub (F8)")
        .open(&mut open)
        .resizable(true)
        .default_size([460.0, 520.0])
        .show(ctx, |ui| show(app, ui));
    if !open {
        app.feel_hub_state.open = false;
    }
}

/// Panel body (public so headless tests can draw it inside any `Ui`).
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    // Target picker
    ui.horizontal(|ui| {
        ui.label("Target:");
        let mut target = app.feel_hub_state.target.clone();
        if ui.text_edit_singleline(&mut target).changed() && !target.trim().is_empty() {
            app.feel_hub_state.target = target.trim().to_string();
        }
        for quick in ["player", "npc"] {
            if ui.selectable_label(app.feel_hub_state.target == quick, quick).clicked() {
                app.feel_hub_state.target = quick.to_string();
            }
        }
    });
    let target = app.feel_hub_state.target.clone();
    app.feel_hub_state.tuner.track_target(&app.session.tree.active_scene, &target);
    if app.play_in_editor_running {
        ui.colored_label(COLOR_SUCCESS_GREEN, "Live in PIE: changes apply now and are dropped on Stop unless exported.");
    }

    // Tabs
    ui.horizontal(|ui| {
        for tab in FeelTab::ALL {
            let t = FeelHubTab::Dials(tab);
            if ui.selectable_label(app.feel_hub_state.tab == t, tab.label()).clicked() {
                app.feel_hub_state.tab = t;
            }
        }
        if ui.selectable_label(app.feel_hub_state.tab == FeelHubTab::Presets, "Presets").clicked() {
            app.feel_hub_state.tab = FeelHubTab::Presets;
        }
    });
    ui.separator();

    ScrollArea::vertical().max_height(320.0).show(ui, |ui| match app.feel_hub_state.tab {
        FeelHubTab::Dials(tab) => show_dials(app, ui, tab, &target),
        FeelHubTab::Presets => show_presets(app, ui, &target),
    });

    ui.separator();
    show_footer(app, ui);
}

fn show_dials(app: &mut ForeplayEditorApp, ui: &mut Ui, tab: FeelTab, target: &str) {
    let mut pending = None;
    egui::Grid::new(("feel_hub_dials", tab.label())).striped(true).num_columns(2).show(ui, |ui| {
        for dial in FEEL_DIALS.iter().filter(|d| d.tab == tab) {
            let current = effective_value(&app.session.tree.active_scene, target, dial);
            let mut v = current;
            ui.label(dial.label).on_hover_text(format!("{target}.{}", dial.key));
            let resp = ui.add(
                egui::Slider::new(&mut v, dial.min..=dial.max)
                    .step_by(dial.step)
                    .suffix(format!(" {}", dial.unit)),
            );
            if resp.changed() && (v - current).abs() > f64::EPSILON {
                pending = Some((dial, v));
            }
            ui.end_row();
        }
    });
    if let Some((dial, v)) = pending {
        let cmd = tune_command(&app.session.tree.active_scene, target, dial, v);
        app.execute_command(cmd);
    }
    if tab == FeelTab::Movement {
        ui.add_space(4.0);
        ui.label(
            RichText::new("Scene knobs that already exist (skate, platformer) stay in Debugger > FeelKnobs.")
                .small()
                .color(COLOR_TEXT_MUTED),
        );
    }
}

fn show_presets(app: &mut ForeplayEditorApp, ui: &mut Ui, target: &str) {
    ui.label(
        RichText::new("A preset only changes the dials it lists, so you can stack a movement preset on a combat one.")
            .small()
            .color(COLOR_TEXT_MUTED),
    );
    let mut chosen = None;
    for preset in FEEL_PRESETS {
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(preset.name).strong().color(COLOR_ACCENT_BLUE));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(format!("Apply to {target}")).clicked() {
                        chosen = Some(preset);
                    }
                });
            });
            ui.label(RichText::new(preset.blurb).small());
            let counts = |c: Confidence| preset.values.iter().filter(|v| v.confidence == c).count();
            let text = format!(
                "{} values: {} documented, {} measured, {} estimated",
                preset.values.len(),
                counts(Confidence::Documented),
                counts(Confidence::Measured),
                counts(Confidence::Estimated)
            );
            ui.label(RichText::new(text).small().color(COLOR_TEXT_MUTED)).on_hover_ui(|ui| {
                for v in preset.values {
                    ui.label(format!("{} = {} ({})", v.dial, v.value, v.confidence.label()));
                }
            });
        });
    }
    if let Some(preset) = chosen {
        let cmd = preset_command(&app.session.tree.active_scene, target, preset);
        app.execute_command(cmd);
        app.log(LogLevel::Info, format!("Feel Hub: applied preset '{}' to {target}", preset.name));
    }
}

fn show_footer(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        for slot in [FeelSlot::A, FeelSlot::B] {
            if ui.button(format!("Save {slot:?}")).clicked() {
                app.feel_hub_state.tuner.save_slot(&app.session.tree.active_scene, slot);
                app.feel_hub_state.last_slot = Some(slot);
            }
        }
        let ready = app.feel_hub_state.tuner.has_slot(FeelSlot::A) && app.feel_hub_state.tuner.has_slot(FeelSlot::B);
        if ui.add_enabled(ready, egui::Button::new("Flip A/B (F9)")).clicked() {
            toggle_ab(app);
        }
        if let Some(slot) = app.feel_hub_state.last_slot {
            ui.colored_label(COLOR_SUCCESS_GREEN, format!("on {slot:?}"));
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Reset to originals").clicked() {
            let cmd = app.feel_hub_state.tuner.reset_command(&app.session.tree.active_scene);
            app.execute_command(cmd);
            app.feel_hub_state.last_slot = None;
        }
        let changed = app.feel_hub_state.tuner.changed(&app.session.tree.active_scene).len();
        if ui.button(format!("Copy changes ({changed})")).clicked() {
            let text = app.feel_hub_state.tuner.export_changed(&app.session.tree.active_scene);
            ui.ctx().copy_text(text.clone());
            app.feel_hub_state.last_export = text;
            app.log(LogLevel::Info, format!("Feel Hub: copied {changed} changed value(s) to clipboard"));
        }
        if changed > 0 {
            ui.colored_label(COLOR_WARN_YELLOW, "not saved as defaults yet");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_window_renders_headless_on_every_tab_and_preset_applies() {
        let mut app = ForeplayEditorApp::new("FeelHubSmoke");
        app.populate_starter_scene();
        app.feel_hub_state.open = true;
        let tabs = FeelTab::ALL.map(FeelHubTab::Dials).into_iter().chain([FeelHubTab::Presets]);
        for tab in tabs {
            app.feel_hub_state.tab = tab;
            let output = app.run_headless_frame([1280.0, 720.0]);
            assert!(!output.shapes.is_empty());
        }

        let preset = foreplay_core::feel_hub::find_preset("parry_duel").unwrap();
        let cmd = preset_command(&app.session.tree.active_scene, "player", preset);
        app.execute_command(cmd);
        let export = app.feel_hub_state.tuner.export_changed(&app.session.tree.active_scene);
        assert!(export.contains("player.combat.parry_window_ms = 200 ms  # was 150"));

        // PIE stop drops live tuning, so defaults never change by accident.
        app.pie_play();
        let hs = foreplay_core::feel_hub::find_dial("combat.hit_stop_ms").unwrap();
        let cmd = tune_command(&app.session.tree.active_scene, "player", hs, 250.0);
        app.execute_command(cmd);
        app.pie_stop();
        assert_eq!(app.session.tree.active_scene.feel_overrides["player.combat.hit_stop_ms"], 70.0);
    }

    #[test]
    fn batched_preset_ab_and_reset_record_feel_changes_and_undo_in_one_step() {
        let mut app = ForeplayEditorApp::new("FeelHubBatchAtlas");
        let hs = foreplay_core::feel_hub::find_dial("combat.hit_stop_ms").unwrap();
        let seed_cmd = tune_command(&app.session.tree.active_scene, "player", hs, 80.0);
        app.execute_command(seed_cmd);
        app.feel_hub_state.tuner.track_target(&app.session.tree.active_scene, "player");

        let before_preset = app.session.tree.active_scene.feel_overrides.clone();
        let preset = foreplay_core::feel_hub::find_preset("parry_duel").unwrap();
        app.execute_command(preset_command(&app.session.tree.active_scene, "player", preset));

        let preset_tick = app.atlas_recorder.latest_tick().expect("preset tick recorded");
        let preset_view = app.atlas_recorder.scrub_to_tick(preset_tick).expect("preset frame exists");
        assert_eq!(preset_view.active_feel_changes.len(), preset.values.len());
        assert!(preset_view.active_feel_changes.iter().any(|c| {
            c.key == "player.combat.parry_window_ms" && c.old_value.is_none() && c.new_value == 200.0
        }));
        assert!(preset_view.active_feel_changes.iter().any(|c| {
            c.key == "player.combat.hit_stop_ms" && c.old_value == Some(80.0) && c.new_value == 70.0
        }));

        // One preset must remain one undo step.
        app.undo();
        assert_eq!(app.session.tree.active_scene.feel_overrides, before_preset);

        // Re-apply parry_duel into slot A, heavyweight into slot B, then recall slot A via Batch.
        app.execute_command(preset_command(&app.session.tree.active_scene, "player", preset));
        app.feel_hub_state.tuner.save_slot(&app.session.tree.active_scene, FeelSlot::A);
        let heavy = foreplay_core::feel_hub::find_preset("heavyweight").unwrap();
        app.execute_command(preset_command(&app.session.tree.active_scene, "player", heavy));
        app.feel_hub_state.tuner.save_slot(&app.session.tree.active_scene, FeelSlot::B);

        let recall_a = app
            .feel_hub_state
            .tuner
            .recall_slot_command(&app.session.tree.active_scene, FeelSlot::A)
            .expect("slot A command");
        app.execute_command(recall_a);
        let ab_tick = app.atlas_recorder.latest_tick().expect("A/B tick recorded");
        let ab_view = app.atlas_recorder.scrub_to_tick(ab_tick).expect("A/B frame exists");
        assert!(ab_view.active_feel_changes.iter().any(|c| {
            c.key == "player.combat.hit_stop_ms" && c.old_value == Some(200.0) && c.new_value == 70.0
        }));

        // Reset via Batch records keys whose baseline is Some(value).
        let reset_cmd = app.feel_hub_state.tuner.reset_command(&app.session.tree.active_scene);
        app.execute_command(reset_cmd);
        let reset_tick = app.atlas_recorder.latest_tick().expect("reset tick recorded");
        let reset_view = app.atlas_recorder.scrub_to_tick(reset_tick).expect("reset frame exists");
        assert!(reset_view.active_feel_changes.iter().any(|c| {
            c.key == "player.combat.hit_stop_ms" && c.old_value == Some(70.0) && c.new_value == 80.0
        }));
    }

    #[test]
    fn feel_hub_state_is_scoped_per_scene_on_switch() {
        let mut app = ForeplayEditorApp::new("SceneA");
        let hs = foreplay_core::feel_hub::find_dial("combat.hit_stop_ms").unwrap();

        // Scene A starts at 110 ms, gets tuned to 220 ms, saves slot A and export text.
        app.execute_command(tune_command(&app.session.tree.active_scene, "player", hs, 110.0));
        app.feel_hub_state.tuner.track_target(&app.session.tree.active_scene, "player");
        app.execute_command(tune_command(&app.session.tree.active_scene, "player", hs, 220.0));
        app.feel_hub_state.tuner.save_slot(&app.session.tree.active_scene, FeelSlot::A);
        app.feel_hub_state.last_slot = Some(FeelSlot::A);
        app.feel_hub_state.last_export = "scene A export".to_string();

        // Switch to a new Scene B: no baseline, A/B slot, or export from Scene A may leak.
        app.open_or_switch_scene("SceneB", None);
        assert!(!app.feel_hub_state.tuner.has_slot(FeelSlot::A));
        assert!(app.feel_hub_state.last_slot.is_none());
        assert!(app.feel_hub_state.last_export.is_empty());

        // Reset before tracking Scene B must be a no-op (never writes Scene A's 110 ms).
        let noop_reset = app.feel_hub_state.tuner.reset_command(&app.session.tree.active_scene);
        app.execute_command(noop_reset);
        assert!(app.session.tree.active_scene.feel_overrides.is_empty());

        // Track and tune Scene B (original 45 ms -> 190 ms); Reset must restore 45 ms.
        app.execute_command(tune_command(&app.session.tree.active_scene, "player", hs, 45.0));
        app.feel_hub_state.tuner.track_target(&app.session.tree.active_scene, "player");
        app.execute_command(tune_command(&app.session.tree.active_scene, "player", hs, 190.0));
        let reset_b = app.feel_hub_state.tuner.reset_command(&app.session.tree.active_scene);
        app.execute_command(reset_b);
        assert_eq!(app.session.tree.active_scene.feel_overrides["player.combat.hit_stop_ms"], 45.0);

        // Switching back to Scene A restores Scene A's tuner, slot A, export, and 110 ms baseline.
        app.switch_to_scene_index(0);
        assert!(app.feel_hub_state.tuner.has_slot(FeelSlot::A));
        assert_eq!(app.feel_hub_state.last_slot, Some(FeelSlot::A));
        assert_eq!(app.feel_hub_state.last_export, "scene A export");
        let reset_a = app.feel_hub_state.tuner.reset_command(&app.session.tree.active_scene);
        app.execute_command(reset_a);
        assert_eq!(app.session.tree.active_scene.feel_overrides["player.combat.hit_stop_ms"], 110.0);
    }
}
