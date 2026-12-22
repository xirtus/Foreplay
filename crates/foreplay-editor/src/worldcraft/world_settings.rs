//! UE5 World Settings & World Partition Data Layers Panel (`foreplay-editor` Worldcraft Phase 2).
//!
//! Renders a floating borderless SexOS Dark Glass card (`width: 285.0`) anchored near the top-left
//! of the viewport when `app.worldcraft.world_settings_open` is active:
//! - **World Settings:** `GameMode`, `Default Pawn`, and scrubbable horizontal bars for
//!   `Gravity (m/s²)` (dispatches `EditorCommand::TuneFeelSpec { key: "world_gravity", ... }`),
//!   `KillZ`, `Fog Density`, and `Sun Time`.
//! - **Data Layers:** UE5-style toggleable World Partition Data Layers (`Base World`,
//!   `Daytime Market`, `Night Raid`, `Destruction State`, plus `+ Add Layer`) that log to console
//!   and update matching scene node visibility strictly via `EditorCommand::SetProperty`.

use super::{
    icon,
    symbolic_widgets::{control_text, named},
};
use egui::{
    Color32, CornerRadius, Frame, Margin, Order, Pos2, RichText, ScrollArea, Sense, Stroke,
    TextEdit, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrValue};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, SEXOS_GLASS_BG, SEXOS_GLASS_CARD,
    SEXOS_GLASS_HOVER, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::DataLayerEntry;
use crate::worldcraft::symbolic_widgets::{FieldLabel, feelspec_scrub_bar, sexos_glass_frame};

const LAYER_PALETTE_HEX: [&str; 6] = [
    "#38bdf8", "#f59e0b", "#a855f7", "#ff6b6b", "#34d399", "#fbbf24",
];

/// Parses a `#RRGGBB` hex string into an `egui::Color32`, falling back to `CHROMA_CYAN_2D`.
fn parse_hex_color(hex: &str) -> Color32 {
    let trimmed = hex.trim().trim_start_matches('#');
    if trimmed.len() == 6
        && let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&trimmed[0..2], 16),
            u8::from_str_radix(&trimmed[2..4], 16),
            u8::from_str_radix(&trimmed[4..6], 16),
        )
    {
        return Color32::from_rgb(r, g, b);
    }
    CHROMA_CYAN_2D
}

/// Renders the floating UE5 World Settings & Data Layers card when `world_settings_open` is true.
pub fn render_world_settings_panel(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    viewport_rect: egui::Rect,
) {
    if !app.worldcraft.world_settings_open {
        return;
    }

    let symbolic = app.worldcraft.symbolic;
    let anchor_pos = Pos2::new(
        super::panel_layout(app, viewport_rect).world_left,
        viewport_rect.top() + 56.0,
    );
    let panel_width = super::WORLD_WIDTH;
    let max_height = (viewport_rect.height()
        - 84.0
        - super::studio_tray::reserved_height(app.worldcraft.active_tray, viewport_rect.height()))
    .max(145.0);

    egui::Area::new(egui::Id::new("worldcraft_world_settings_panel"))
        .order(Order::Foreground)
        .fixed_pos(anchor_pos)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            sexos_glass_frame()
                .fill(SEXOS_GLASS_BG)
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(12))
                .show(ui, |ui| {
                    ui.set_width(panel_width - 20.0);
                    ui.set_max_height(max_height);

                    // --- Header ---
                    ui.horizontal(|ui| {
                        ui.label(
                            control_text(symbolic, icon("globe"), "World Settings & Data Layers")
                                .strong()
                                .size(13.0)
                                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                RichText::new(icon("x"))
                                    .size(11.5)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            )
                            .fill(SEXOS_GLASS_CARD)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8));
                            if named(ui.add(close_btn), "Close world settings").clicked() {
                                app.worldcraft.world_settings_open = false;
                            }
                        });
                    });

                    ui.add_space(6.0);

                    ScrollArea::vertical()
                        .id_salt("world_settings_scroll")
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            // =========================================================
                            // 1. World Settings Section
                            // =========================================================
                            ui.label(
                                control_text(symbolic, icon("settings-2"), "WORLD SETTINGS")
                                    .size(10.0)
                                    .strong()
                                    .color(CHROMA_CYAN_2D),
                            );
                            ui.add_space(4.0);

                            // GameMode field
                            ui.horizontal(|ui| {
                                ui.label(
                                    control_text(symbolic, icon("gamepad-2"), "GameMode")
                                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                )
                                .on_hover_text("GameMode");
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        Frame::NONE
                                            .fill(SEXOS_GLASS_CARD)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(8))
                                            .inner_margin(Margin::symmetric(7, 3))
                                            .show(ui, |ui| {
                                                ui.add(
                                                    TextEdit::singleline(
                                                        &mut app.worldcraft.world_game_mode,
                                                    )
                                                    .frame(egui::Frame::NONE)
                                                    .desired_width(155.0),
                                                );
                                            });
                                    },
                                );
                            });
                            ui.add_space(3.0);

                            // Default Pawn field
                            ui.horizontal(|ui| {
                                ui.label(
                                    control_text(symbolic, icon("person-standing"), "Default Pawn")
                                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                )
                                .on_hover_text("Default Pawn");
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        Frame::NONE
                                            .fill(SEXOS_GLASS_CARD)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(8))
                                            .inner_margin(Margin::symmetric(7, 3))
                                            .show(ui, |ui| {
                                                ui.add(
                                                    TextEdit::singleline(
                                                        &mut app.worldcraft.world_default_pawn,
                                                    )
                                                    .frame(egui::Frame::NONE)
                                                    .desired_width(155.0),
                                                );
                                            });
                                    },
                                );
                            });

                            ui.add_space(6.0);

                            // Scrubbable horizontal bars (zero rotary knobs)
                            let mut grav = f64::from(app.worldcraft.world_gravity);
                            if feelspec_scrub_bar(
                                ui,
                                FieldLabel::new("Gravity", icon("arrow-down-to-line"), symbolic),
                                &mut grav,
                                -30.0,
                                0.0,
                                -9.81,
                                " m/s²",
                                CHROMA_CORAL_3D,
                            ) {
                                let old_val = app
                                    .session
                                    .tree
                                    .active_scene
                                    .feel_overrides
                                    .get("world_gravity")
                                    .copied();
                                app.worldcraft.world_gravity = grav as f32;
                                app.execute_command(EditorCommand::TuneFeelSpec {
                                    key: "world_gravity".into(),
                                    old_value: old_val,
                                    new_value: Some(grav),
                                });
                            }
                            ui.add_space(3.0);

                            let mut kill_z = f64::from(app.worldcraft.world_kill_z);
                            if feelspec_scrub_bar(
                                ui,
                                FieldLabel::new("KillZ", icon("move-down"), symbolic),
                                &mut kill_z,
                                -1000.0,
                                0.0,
                                -100.0,
                                " m",
                                CHROMA_AMBER_AUDIO,
                            ) {
                                let old_val = app
                                    .session
                                    .tree
                                    .active_scene
                                    .feel_overrides
                                    .get("world_kill_z")
                                    .copied();
                                app.worldcraft.world_kill_z = kill_z as f32;
                                app.execute_command(EditorCommand::TuneFeelSpec {
                                    key: "world_kill_z".into(),
                                    old_value: old_val,
                                    new_value: Some(kill_z),
                                });
                            }
                            ui.add_space(3.0);

                            let mut fog = f64::from(app.worldcraft.world_fog_density);
                            if feelspec_scrub_bar(
                                ui,
                                FieldLabel::new("Fog Density", icon("cloud-fog"), symbolic),
                                &mut fog,
                                0.0,
                                0.25,
                                0.015,
                                "",
                                CHROMA_VIOLET_ANIM,
                            ) {
                                let old_val = app
                                    .session
                                    .tree
                                    .active_scene
                                    .feel_overrides
                                    .get("world_fog_density")
                                    .copied();
                                app.worldcraft.world_fog_density = fog as f32;
                                app.execute_command(EditorCommand::TuneFeelSpec {
                                    key: "world_fog_density".into(),
                                    old_value: old_val,
                                    new_value: Some(fog),
                                });
                            }
                            ui.add_space(3.0);

                            let mut sun = f64::from(app.worldcraft.sun_time_of_day);
                            if feelspec_scrub_bar(
                                ui,
                                FieldLabel::new("Sun Time", icon("sun"), symbolic),
                                &mut sun,
                                0.0,
                                24.0,
                                16.5,
                                "h",
                                CHROMA_GOLD_POLYAMOUR,
                            ) {
                                let old_val = app
                                    .session
                                    .tree
                                    .active_scene
                                    .feel_overrides
                                    .get("sun_time_of_day")
                                    .copied();
                                app.worldcraft.sun_time_of_day = sun as f32;
                                app.execute_command(EditorCommand::TuneFeelSpec {
                                    key: "sun_time_of_day".into(),
                                    old_value: old_val,
                                    new_value: Some(sun),
                                });
                            }

                            ui.add_space(10.0);

                            // =========================================================
                            // 2. UE5 World Partition Data Layers Section
                            // =========================================================
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{}  {}",
                                        if symbolic {
                                            icon("layers")
                                        } else {
                                            "DATA LAYERS"
                                        },
                                        app.worldcraft.data_layers.len()
                                    ))
                                    .size(10.0)
                                    .strong()
                                    .color(CHROMA_MINT_UI),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let add_btn = egui::Button::new(
                                            control_text(symbolic, icon("plus"), "Add Layer")
                                                .size(10.5)
                                                .color(CHROMA_MINT_UI),
                                        )
                                        .fill(Color32::from_rgba_unmultiplied(
                                            CHROMA_MINT_UI.r(),
                                            CHROMA_MINT_UI.g(),
                                            CHROMA_MINT_UI.b(),
                                            30,
                                        ))
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(8));
                                        if named(ui.add(add_btn), "Add data layer").clicked() {
                                            let idx = app.worldcraft.data_layers.len();
                                            let accent_hex =
                                                LAYER_PALETTE_HEX[idx % LAYER_PALETTE_HEX.len()];
                                            let name = format!("Custom Layer {}", idx + 1);
                                            app.worldcraft.data_layers.push(DataLayerEntry {
                                                name: name.clone(),
                                                loaded: true,
                                                visible: true,
                                                accent_hex,
                                            });
                                            app.log(
                                                LogLevel::Info,
                                                format!("Added Data Layer '{name}'"),
                                            );
                                        }
                                    },
                                );
                            });

                            ui.add_space(4.0);

                            // Track any toggled layer so we can dispatch EditorCommands cleanly after iteration.
                            let mut pending_layer_sync: Option<(String, bool, bool)> = None;

                            for layer in &mut app.worldcraft.data_layers {
                                let dot_color = parse_hex_color(layer.accent_hex);
                                Frame::NONE
                                    .fill(SEXOS_GLASS_CARD)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(9))
                                    .inner_margin(Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            // Accent color dot
                                            let (dot_rect, _) = ui.allocate_exact_size(
                                                Vec2::splat(9.0),
                                                Sense::hover(),
                                            );
                                            ui.painter().circle_filled(
                                                dot_rect.center(),
                                                4.2,
                                                Color32::from_rgba_unmultiplied(
                                                    dot_color.r(),
                                                    dot_color.g(),
                                                    dot_color.b(),
                                                    54,
                                                ),
                                            );
                                            ui.painter().circle_filled(
                                                dot_rect.center(),
                                                2.6,
                                                dot_color,
                                            );

                                            let name_color = if layer.loaded && layer.visible {
                                                STUDIO_OBSIDIAN_TEXT_NORMAL
                                            } else {
                                                STUDIO_OBSIDIAN_TEXT_MUTED
                                            };
                                            ui.label(
                                                RichText::new(&layer.name)
                                                    .size(11.5)
                                                    .color(name_color),
                                            );

                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    // Eye Visible toggle
                                                    let vis_text = if layer.visible {
                                                        icon("eye")
                                                    } else {
                                                        icon("eye-off")
                                                    };
                                                    let vis_color = if layer.visible {
                                                        dot_color
                                                    } else {
                                                        STUDIO_OBSIDIAN_TEXT_MUTED
                                                    };
                                                    let vis_btn = egui::Button::new(
                                                        RichText::new(vis_text)
                                                            .size(11.5)
                                                            .color(vis_color),
                                                    )
                                                    .fill(if layer.visible {
                                                        Color32::from_rgba_unmultiplied(
                                                            dot_color.r(),
                                                            dot_color.g(),
                                                            dot_color.b(),
                                                            34,
                                                        )
                                                    } else {
                                                        Color32::TRANSPARENT
                                                    })
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(7));
                                                    if ui
                                                        .add(vis_btn)
                                                        .on_hover_text("Toggle layer visibility")
                                                        .clicked()
                                                    {
                                                        layer.visible = !layer.visible;
                                                        if layer.visible {
                                                            layer.loaded = true;
                                                        }
                                                        pending_layer_sync = Some((
                                                            layer.name.clone(),
                                                            layer.loaded,
                                                            layer.visible,
                                                        ));
                                                    }

                                                    // Loaded pill toggle
                                                    let loaded_label = if symbolic {
                                                        if layer.loaded {
                                                            icon("database")
                                                        } else {
                                                            icon("database-zap")
                                                        }
                                                    } else if layer.loaded {
                                                        "Loaded"
                                                    } else {
                                                        "Unloaded"
                                                    };
                                                    let loaded_fill = if layer.loaded {
                                                        Color32::from_rgba_unmultiplied(
                                                            CHROMA_EMERALD_THREEJS.r(),
                                                            CHROMA_EMERALD_THREEJS.g(),
                                                            CHROMA_EMERALD_THREEJS.b(),
                                                            42,
                                                        )
                                                    } else {
                                                        SEXOS_GLASS_HOVER
                                                    };
                                                    let loaded_btn = egui::Button::new(
                                                        RichText::new(loaded_label)
                                                            .size(if symbolic {
                                                                15.0
                                                            } else {
                                                                10.0
                                                            })
                                                            .color(if layer.loaded {
                                                                CHROMA_EMERALD_THREEJS
                                                            } else {
                                                                STUDIO_OBSIDIAN_TEXT_MUTED
                                                            }),
                                                    )
                                                    .fill(loaded_fill)
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(8));
                                                    if ui
                                                        .add(loaded_btn)
                                                        .on_hover_text(if layer.loaded {
                                                            "Unload data layer"
                                                        } else {
                                                            "Load data layer"
                                                        })
                                                        .clicked()
                                                    {
                                                        layer.loaded = !layer.loaded;
                                                        if !layer.loaded {
                                                            layer.visible = false;
                                                        }
                                                        pending_layer_sync = Some((
                                                            layer.name.clone(),
                                                            layer.loaded,
                                                            layer.visible,
                                                        ));
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(3.0);
                            }

                            if let Some((layer_name, loaded, visible)) = pending_layer_sync {
                                apply_data_layer_toggle(app, &layer_name, loaded, visible);
                            }
                        });
                });
        });
}

/// Logs a Data Layer toggle to the console and updates visibility of any matching scene nodes
/// strictly via `EditorCommand::SetProperty`.
fn apply_data_layer_toggle(
    app: &mut ForeplayEditorApp,
    layer_name: &str,
    loaded: bool,
    visible: bool,
) {
    let effective_visible = loaded && visible;
    let name_lc = layer_name.to_ascii_lowercase();
    let slug = name_lc.replace(' ', "_");
    let prefixed = format!("layer:{slug}");

    let mut commands = Vec::new();
    for node in app.session.tree.active_scene.nodes.values() {
        let group_matches = node.groups.iter().any(|g| {
            let glc = g.to_ascii_lowercase();
            glc == name_lc || glc == slug || glc == prefixed
        });
        let prop_matches = match node.properties.get("data_layer") {
            Some(IrValue::String(s)) => {
                let slc = s.to_ascii_lowercase();
                slc == name_lc || slc == slug
            }
            _ => false,
        };
        if group_matches || prop_matches {
            let old_val = node.properties.get("visible").cloned();
            let new_val = IrValue::Bool(effective_visible);
            if old_val.as_ref() != Some(&new_val) {
                commands.push(EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "visible".into(),
                    old_value: old_val,
                    new_value: Some(new_val),
                });
            }
        }
    }

    let updated = commands.len();
    if updated == 1 {
        if let Some(cmd) = commands.pop() {
            app.execute_command(cmd);
        }
    } else if updated > 1 {
        app.execute_command(EditorCommand::Batch {
            label: format!("Data Layer '{layer_name}' -> visible={effective_visible}"),
            commands,
        });
    }

    app.log(
        LogLevel::Info,
        format!(
            "Data Layer '{layer_name}' updated (loaded={loaded}, visible={visible}, nodes_synced={updated})"
        ),
    );
}
