//! Project creation uses the same sandbox as fpkit and the harness.
//! Explicit scene starters remain available for IR work.
mod game;

use crate::ForeplayEditorApp;
use crate::theme::{COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED};
use egui::{RichText, ScrollArea, Ui};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectRenderer {
    ForwardPlusWgpu,
    Mobile,
    CompatibilitySexOs,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectTemplate {
    Sandbox,
    SkatePark3D,
    Platformer2D,
    UiMenu,
    Empty,
}

#[derive(Debug)]
pub struct ProjectManagerState {
    pub active_tab: ProjectManagerTab,
    game: Option<game::Game>,
    player: Option<std::process::Child>,
    open_path: String,
    pub new_project_name: String,
    pub new_project_path: String,
    pub selected_renderer: ProjectRenderer,
    pub selected_template: ProjectTemplate,
    pub tscn_import_buffer: String,
    pub status_message: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectManagerTab {
    Projects,
    NewProject,
    ImportTscn,
}

// Desktop launchers can start in / or in the application bundle. Offer
// a writable location and show the absolute destination before creating it.
fn suggested_folder(name: &str) -> String {
    let slug = name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .to_lowercase();
    std::env::home_dir()
        .unwrap_or_default()
        .join("Foreplay Games")
        .join(if slug.is_empty() { "my-game" } else { &slug })
        .display()
        .to_string()
}

impl Default for ProjectManagerState {
    fn default() -> Self {
        Self {
            active_tab: ProjectManagerTab::NewProject,
            game: None,
            player: None,
            open_path: String::new(),
            new_project_name: "My Game".into(),
            new_project_path: suggested_folder("My Game"),
            selected_renderer: ProjectRenderer::ForwardPlusWgpu,
            selected_template: ProjectTemplate::Sandbox,
            tscn_import_buffer: r#"[gd_scene format=3]
[node name="SkaterPlazaRoot" type="Node3D"]
[node name="Skater" type="CharacterBody3D" parent="."]
[node name="Camera3D" type="Camera3D" parent="Skater"]
"#
            .into(),
            status_message: None,
        }
    }
}

/// Keep the launch manifest separate from the scene workspace. A project
/// opened here must never appear to be a skate demo or a blank world.
pub(crate) fn launcher(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    egui::CentralPanel::default().show(ui, |ui| {
        let available = ui.available_size();
        ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(((available.y - 440.) / 2.).max(8.));
            ui.horizontal(|ui| {
                let margin = ((available.x - 700.) / 2.).max(0.);
                ui.add_space(margin);
                egui::Frame::new()
                    .fill(crate::theme::SEXOS_GLASS_BG)
                    .corner_radius(14.)
                    .inner_margin(22.)
                    .show(ui, |ui| {
                        ui.set_width((available.x - 2. * margin - 60.).max(180.));
                        ui.vertical(|ui| show(app, ui));
                    });
            });
        });
    });
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Foreplay Project Manager")
                .strong()
                .size(16.0)
                .color(COLOR_ACCENT_BLUE),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Scene workspace").clicked() {
                app.active_modal = None;
            }
        });
    });

    ui.separator();

    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut app.project_manager_state.active_tab,
            ProjectManagerTab::Projects,
            "Local game",
        );
        ui.selectable_value(
            &mut app.project_manager_state.active_tab,
            ProjectManagerTab::NewProject,
            "New project",
        );
        ui.selectable_value(
            &mut app.project_manager_state.active_tab,
            ProjectManagerTab::ImportTscn,
            "Import Godot .tscn",
        );
    });

    ui.separator();

    match app.project_manager_state.active_tab {
        ProjectManagerTab::Projects => app.project_manager_state.show_game(ui),
        ProjectManagerTab::NewProject => show_new_project(app, ui),
        ProjectManagerTab::ImportTscn => show_import_tscn(app, ui),
    }

    if let Some(ref msg) = app.project_manager_state.status_message {
        ui.separator();
        ui.label(msg);
    }
}

fn show_new_project(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let state = &mut app.project_manager_state;
    ui.label(RichText::new("Game name").strong());
    let old_name = state.new_project_name.clone();
    if ui
        .text_edit_singleline(&mut state.new_project_name)
        .changed()
        && state.new_project_path == suggested_folder(&old_name)
    {
        state.new_project_path = suggested_folder(&state.new_project_name);
    }
    ui.add_space(8.);
    ui.horizontal_wrapped(|ui| {
        for (choice, label) in [
            (ProjectTemplate::Sandbox, "Sandbox"),
            (ProjectTemplate::SkatePark3D, "3D Skate Park"),
            (ProjectTemplate::Platformer2D, "2D Platformer"),
            (ProjectTemplate::UiMenu, "UI Menu"),
            (ProjectTemplate::Empty, "Empty scene"),
        ] {
            ui.selectable_value(&mut state.selected_template, choice, label);
        }
    });
    ui.add_space(8.);
    let native = state.selected_template == ProjectTemplate::Sandbox;
    if native {
        egui::Frame::new()
            .fill(crate::theme::SEXOS_GLASS_CARD)
            .corner_radius(10.)
            .inner_margin(14.)
            .show(ui, |ui| {
                ui.label(RichText::new("Trail Island").strong().size(18.));
                ui.label("Walk through woodland, climb, swim or drive to the harbor.");
                ui.add_space(5.);
                ui.colored_label(
                    COLOR_SUCCESS_GREEN,
                    "TerrainForge  ·  Flora  ·  Genny  ·  Neptune  ·  Instinct",
                );
            });
        ui.add_space(8.);
        ui.label("New folder");
        ui.add(
            egui::TextEdit::singleline(&mut state.new_project_path).desired_width(f32::INFINITY),
        );
        ui.weak("Use a new directory. The editor will open its Game.fpproject.");
    } else {
        ui.weak("Create an unsaved scene tab in Studio. No game folder will be written.");
    }
    ui.add_space(10.);
    let label = if native {
        "Create and open game"
    } else {
        "Create scene"
    };
    if ui.button(RichText::new(label).strong()).clicked() {
        let name = state.new_project_name.trim().to_owned();
        if name.is_empty() {
            state.status_message = Some("Enter a name.".into());
            return;
        }
        let template = state.selected_template;
        app.create_new_project_scene(&name, template);
        if !native {
            app.project_manager_state.status_message = None;
            app.active_modal = None;
        }
    }
}

fn show_import_tscn(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(RichText::new("Godot 4 .tscn Scene Importer").strong());
    ui.label(
        RichText::new("Paste or inspect Godot 4 .tscn text to convert into canonical Foreplay IR:")
            .small()
            .color(COLOR_TEXT_MUTED),
    );
    ui.add_space(4.0);

    ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
        ui.text_edit_multiline(&mut app.project_manager_state.tscn_import_buffer);
    });

    ui.add_space(6.0);
    if ui.button("📥 Parse & Import into Active Scene").clicked() {
        let count = app.import_tscn_buffer(&app.project_manager_state.tscn_import_buffer.clone());
        app.project_manager_state.status_message =
            Some(format!("Successfully imported {count} nodes from .tscn"));
        app.active_modal = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_scene_templates_open_separate_tabs_without_creating_games() {
        let mut app = ForeplayEditorApp::new("ProjectManager");
        assert_eq!(
            app.project_manager_state.selected_template,
            ProjectTemplate::Sandbox
        );
        for (template, nodes) in [
            (ProjectTemplate::Platformer2D, 2),
            (ProjectTemplate::UiMenu, 2),
            (ProjectTemplate::SkatePark3D, 9),
            (ProjectTemplate::Empty, 0),
        ] {
            let count = app.open_scenes.len();
            app.create_new_project_scene("Scene", template);
            assert_eq!(app.open_scenes.len(), count + 1);
            assert_eq!(app.session.tree.active_scene.nodes.len(), nodes);
            assert!(app.project_manager_state.game_path().is_none());
        }
    }
}
