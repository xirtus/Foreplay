//! Project Manager Modal (`foreplay-editor`).
//!
//! Mirrors Godot 4's Project Manager startup screen & project creator:
//! - Recent project cards with renderer tagging (`Forward+ (wgpu)`, `Mobile`, `Compatibility / SexOS Scanout`)
//! - Template selectors (`3D Skate Park`, `2D Platformer`, `UI Menu`, `Empty`)
//! - Import Godot `.tscn` scene loader.

use egui::{RichText, ScrollArea, Ui};
use foreplay_kit::{Catalog, scaffold, systems};
use std::{collections::BTreeMap, path::PathBuf};
use crate::ForeplayEditorApp;
use crate::theme::{COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectRenderer {
    ForwardPlusWgpu,
    Mobile,
    CompatibilitySexOs,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectTemplate {
    SkatePark3D,
    Platformer2D,
    UiMenu,
    Empty,
}

#[derive(Debug)]
pub struct ProjectManagerState {
    pub active_tab: ProjectManagerTab,
    pub new_project_name: String,
    pub new_project_path: String,
    pub selected_renderer: ProjectRenderer,
    pub selected_template: ProjectTemplate,
    pub tscn_import_buffer: String,
    pub status_message: Option<String>,
    pub rust_template: String,
    pub rust_project_path: String,
    pub rust_system_overrides: BTreeMap<String, bool>,
    pub rust_catalog: Option<Result<Catalog, String>>,
    pub rust_result: Option<Result<scaffold::NewGame, String>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProjectManagerTab {
    Projects,
    NewProject,
    SceneDraft,
    ImportTscn,
}

impl Default for ProjectManagerState {
    fn default() -> Self {
        Self {
            active_tab: ProjectManagerTab::Projects,
            new_project_name: "ForeplaySkatePlaza".into(),
            new_project_path: "res://projects/ForeplaySkatePlaza/".into(),
            selected_renderer: ProjectRenderer::ForwardPlusWgpu,
            selected_template: ProjectTemplate::SkatePark3D,
            tscn_import_buffer: r#"[gd_scene format=3]
[node name="SkaterPlazaRoot" type="Node3D"]
[node name="Skater" type="CharacterBody3D" parent="."]
[node name="Camera3D" type="Camera3D" parent="Skater"]
"#.into(),
            status_message: None,
            rust_template: "sandbox".into(),
            rust_project_path: String::new(),
            rust_system_overrides: BTreeMap::new(),
            rust_catalog: None,
            rust_result: None,
        }
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Foreplay Project Manager").strong().size(16.0).color(COLOR_ACCENT_BLUE));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("✖ Close").clicked() {
                app.active_modal = None;
            }
        });
    });

    ui.separator();

    ui.horizontal(|ui| {
        ui.selectable_value(&mut app.project_manager_state.active_tab, ProjectManagerTab::Projects, "📁 Local Projects");
        ui.selectable_value(&mut app.project_manager_state.active_tab, ProjectManagerTab::NewProject, "➕ New Project");
        ui.selectable_value(&mut app.project_manager_state.active_tab, ProjectManagerTab::SceneDraft, "Scene Draft");
        ui.selectable_value(&mut app.project_manager_state.active_tab, ProjectManagerTab::ImportTscn, "📥 Import Godot .tscn");
    });

    ui.separator();

    match app.project_manager_state.active_tab {
        ProjectManagerTab::Projects => show_recent_projects(app, ui),
        ProjectManagerTab::NewProject => show_new_project(&mut app.project_manager_state, ui),
        ProjectManagerTab::SceneDraft => show_scene_draft(app, ui),
        ProjectManagerTab::ImportTscn => show_import_tscn(app, ui),
    }

    if let Some(ref msg) = app.project_manager_state.status_message {
        ui.separator();
        ui.colored_label(COLOR_SUCCESS_GREEN, msg);
    }
}

fn show_recent_projects(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ScrollArea::vertical().show(ui, |ui| {
        let projects = [
            ("ForeplayParkDemo", "res://scenes/park_demo.fscn", "Forward+ (wgpu)", "2 mins ago"),
            ("SanVanelonaMegaRamp", "port://skate2/megaramp.geo", "Compatibility / SexOS Scanout", "1 hour ago"),
            ("KenneyPlatformer2D", "res://scenes/platformer_level1.fscn", "Forward+ (wgpu)", "Yesterday"),
            ("SexOS_SilkUI_HUD", "res://scenes/hud.fscn", "Mobile", "3 days ago"),
        ];

        for (name, path, renderer, modified) in projects {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).strong().size(14.0).color(COLOR_ACCENT_BLUE));
                    ui.colored_label(COLOR_TEXT_MUTED, format!("({renderer})"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Open / Edit").clicked() {
                            app.open_or_switch_scene(name, Some(path.to_string()));
                            app.active_modal = None;
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.colored_label(COLOR_SUCCESS_GREEN, path);
                    ui.colored_label(COLOR_TEXT_MUTED, format!("• Modified {modified}"));
                });
            });
            ui.add_space(4.0);
        }
    });
}

fn show_new_project(state: &mut ProjectManagerState, ui: &mut Ui) {
    let catalog = state.rust_catalog.get_or_insert_with(|| {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let current = std::env::current_dir().ok();
        let root = current.as_deref().and_then(foreplay_kit::find_root)
            .filter(|root| root.join("templates/sandbox/template.fptemplate").is_file())
            .or_else(|| foreplay_kit::find_root(&source))
            .ok_or("Open Studio from a Foreplay source checkout to create Rust projects.")?;
        Catalog::load(&root)
    });
    let catalog = match catalog {
        Ok(catalog) => catalog,
        Err(error) => {
            ui.colored_label(egui::Color32::LIGHT_RED, error.as_str());
            return;
        }
    };
    ui.label("Project name");
    ui.text_edit_singleline(&mut state.new_project_name);
    let default_dir = catalog.root.join("games").join(scaffold::crate_name(&state.new_project_name));
    ui.label("Project folder");
    ui.add(egui::TextEdit::singleline(&mut state.rust_project_path)
        .desired_width(f32::INFINITY)
        .hint_text(default_dir.display().to_string()));

    let previous = state.rust_template.clone();
    egui::ComboBox::from_label("Rust template")
        .selected_text(catalog.template(&state.rust_template).map_or("Choose a template", |t| t.name.as_str()))
        .show_ui(ui, |ui| {
            for t in &catalog.templates {
                ui.selectable_value(&mut state.rust_template, t.id.clone(), &t.name);
            }
        });
    if previous != state.rust_template {
        state.rust_system_overrides.clear();
    }
    let Some(template) = catalog.template(&state.rust_template) else { return };
    let (defaults, _) = match catalog.resolve(&template.plugins) {
        Ok(defaults) => defaults,
        Err(error) => {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
            return;
        }
    };
    ui.separator();
    ui.strong("Systems");
    ScrollArea::vertical().max_height(245.0).show(ui, |ui| {
        for choice in systems::FEATURED {
            let Some(card) = catalog.plugin(choice.source) else { continue };
            let default = defaults.iter().any(|id| id == choice.primary);
            let mut selected = state.rust_system_overrides.get(choice.id).copied().unwrap_or(default);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut selected, choice.name).on_hover_text(&card.summary).changed() {
                    if selected == default {
                        state.rust_system_overrides.remove(choice.id);
                    } else {
                        state.rust_system_overrides.insert(choice.id.into(), selected);
                    }
                }
                if let Some(source) = &card.source {
                    let version = source.release.as_deref()
                        .or_else(|| source.revision.get(..8))
                        .unwrap_or(&source.version);
                    let url = format!("{}/tree/{}", card.repo.trim_end_matches(".git"), source.revision);
                    ui.hyperlink_to(version, url).on_hover_text(&source.revision);
                    ui.colored_label(COLOR_TEXT_MUTED, source.integration.label());
                } else {
                    ui.colored_label(COLOR_TEXT_MUTED, if card.repo.is_empty() { "Engine source" } else { "Catalog entry" });
                }
            });
        }
    });
    ui.separator();
    if ui.add_enabled(!state.new_project_name.trim().is_empty(), egui::Button::new("Create Rust Project")).clicked() {
        let dest = if state.rust_project_path.trim().is_empty() {
            default_dir
        } else {
            catalog.root.join(state.rust_project_path.trim())
        };
        let (mut additions, mut removals) = (Vec::new(), Vec::new());
        for (id, enabled) in &state.rust_system_overrides {
            if *enabled {
                additions.push(id.clone());
            } else {
                removals.push(id.clone());
            }
        }
        state.rust_result = Some(scaffold::new_game_with_selection(
            catalog, &state.rust_template, state.new_project_name.trim(), &dest, &additions, &removals,
        ));
    }
    match &state.rust_result {
        Some(Ok(game)) => {
            ui.colored_label(COLOR_SUCCESS_GREEN, format!("Created {}", game.dir.display()));
            ui.label("Game.fpproject, Game.system-map.json and src/systems.rs");
            if ui.button("Copy Project Path").clicked() {
                ui.ctx().copy_text(game.dir.display().to_string());
            }
            if !game.missing.is_empty() {
                ui.label(format!("Systems unavailable in this checkout: {}", game.missing.join(", ")));
            }
        }
        Some(Err(error)) => { ui.colored_label(egui::Color32::LIGHT_RED, error); }
        None => {}
    }
}

fn show_scene_draft(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(RichText::new("Create New Project").strong());
    ui.add_space(6.0);

    ui.horizontal(|ui| {
        ui.label("Project Name:");
        ui.text_edit_singleline(&mut app.project_manager_state.new_project_name);
    });

    ui.horizontal(|ui| {
        ui.label("Project Path:");
        ui.text_edit_singleline(&mut app.project_manager_state.new_project_path);
    });

    ui.separator();

    ui.label(RichText::new("Renderer:").strong());
    ui.horizontal(|ui| {
        ui.radio_value(&mut app.project_manager_state.selected_renderer, ProjectRenderer::ForwardPlusWgpu, "Forward+ (wgpu high-end)");
        ui.radio_value(&mut app.project_manager_state.selected_renderer, ProjectRenderer::Mobile, "Mobile (tiled / low bandwidth)");
        ui.radio_value(&mut app.project_manager_state.selected_renderer, ProjectRenderer::CompatibilitySexOs, "Compatibility / SexOS Scanout");
    });

    ui.separator();

    ui.label(RichText::new("Starter Template:").strong());
    ui.horizontal(|ui| {
        ui.radio_value(&mut app.project_manager_state.selected_template, ProjectTemplate::SkatePark3D, "🛹 3D Skate Park");
        ui.radio_value(&mut app.project_manager_state.selected_template, ProjectTemplate::Platformer2D, "🎮 2D Platformer");
        ui.radio_value(&mut app.project_manager_state.selected_template, ProjectTemplate::UiMenu, "🖥 UI Menu");
        ui.radio_value(&mut app.project_manager_state.selected_template, ProjectTemplate::Empty, "📄 Empty Scene");
    });

    ui.add_space(10.0);

    if ui.button(RichText::new("🚀 Create & Edit Project").strong()).clicked() {
        let name = app.project_manager_state.new_project_name.clone();
        app.create_new_project_scene(&name, app.project_manager_state.selected_template);
        app.project_manager_state.status_message = Some(format!("Created and opened project '{name}'"));
        app.active_modal = None;
    }
}

fn show_import_tscn(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(RichText::new("Godot 4 .tscn Scene Importer").strong());
    ui.label(RichText::new("Paste or inspect Godot 4 .tscn text to convert into canonical Foreplay IR:").small().color(COLOR_TEXT_MUTED));
    ui.add_space(4.0);

    ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
        ui.text_edit_multiline(&mut app.project_manager_state.tscn_import_buffer);
    });

    ui.add_space(6.0);
    if ui.button("📥 Parse & Import into Active Scene").clicked() {
        let count = app.import_tscn_buffer(&app.project_manager_state.tscn_import_buffer.clone());
        app.project_manager_state.status_message = Some(format!("Successfully imported {count} nodes from .tscn"));
        app.active_modal = None;
    }
}
