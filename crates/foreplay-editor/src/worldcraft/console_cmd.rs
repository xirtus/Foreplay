//! UE5-Style Live `>_ Cmd` Console Bar & Command Executor (`worldcraft/console_cmd.rs`).
//!
//! Supports instant developer console commands (`stat unit`, `r.gi 0|1`, `r.meshlets 0|1`,
//! `r.colliders 0|1`, `slomo <f32>`, `gravity <f32>`, `eject`, `quad`, `hud`, `spawn <name>`,
//! `clear`, `help`) with every scene/FeelSpec mutation routed strictly through `EditorCommand`.

use super::{
    icon,
    symbolic_widgets::{control_text, named},
};
use std::collections::BTreeMap;

use egui::{
    Align2, Area, Color32, CornerRadius, Frame, Id, Key, Margin, Order, Pos2, Rect, RichText,
    Stroke, TextEdit, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_MINT_UI, SEXOS_GLASS_CARD, SEXOS_GLASS_HOVER,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::StudioTrayTab;
use crate::worldcraft::symbolic_widgets::sexos_glass_frame;

/// Quick-command hint chips shown next to the `>_ Cmd` input bar.
const QUICK_CMD_CHIPS: [&str; 5] = ["stat unit", "slomo 0.25", "r.meshlets 1", "quad", "help"];

/// Parses `0`/`1`/`true`/`false`/`on`/`off`, or toggles `current` when no argument is supplied.
fn parse_bool_toggle(arg: Option<&str>, current: bool) -> Result<bool, String> {
    match arg.map(|s| s.to_ascii_lowercase()).as_deref() {
        None => Ok(!current),
        Some("1" | "true" | "on" | "yes") => Ok(true),
        Some("0" | "false" | "off" | "no") => Ok(false),
        Some(other) => Err(format!("Expected 0 or 1, got '{other}'")),
    }
}

/// Allocates a collision-free generational `NodeId` for console `spawn`.
fn alloc_console_node_id(app: &mut ForeplayEditorApp) -> NodeId {
    let max_existing = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|k| k.index)
        .max()
        .unwrap_or(0);
    let next_idx = max_existing
        .max(app.worldcraft.spawn_counter)
        .saturating_add(1);
    app.worldcraft.spawn_counter = next_idx;
    NodeId::new(next_idx, 1).expect("non-zero generation")
}

/// Parses and executes a UE5-style console command, recording history and logging to `app.console_logs`.
pub fn execute_console_command(app: &mut ForeplayEditorApp, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    app.worldcraft.cmd_history.push(trimmed.to_string());
    if app.worldcraft.cmd_history.len() > 128 {
        let excess = app.worldcraft.cmd_history.len() - 128;
        app.worldcraft.cmd_history.drain(0..excess);
    }

    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let verb = parts[0].to_ascii_lowercase();
    let arg1 = parts.get(1).copied();

    let (level, result) = match verb.as_str() {
        "help" => (
            LogLevel::Info,
            "Commands: help | stat fps | stat unit | r.gi 0|1 | r.meshlets 0|1 | r.colliders 0|1 | slomo <f32> | gravity <f32> | eject | quad | hud | spawn <name> | clear".to_string(),
        ),

        "stat" => match arg1.map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("fps") | Some("unit") | None => {
                app.worldcraft.active_tray = Some(StudioTrayTab::Debug);
                let fps = app.fps.max(1.0);
                let frame_ms = 1000.0 / fps;
                let nodes = app.session.tree.active_scene.nodes.len();
                (
                    LogLevel::Info,
                    format!(
                        "STAT UNIT: {:.1} FPS | {:.2} ms/frame | {} nodes | slomo {:.2}x",
                        fps, frame_ms, nodes, app.worldcraft.pie_slomo
                    ),
                )
            }
            Some(other) => (
                LogLevel::Warn,
                format!("Unknown stat category '{other}'. Try 'stat fps' or 'stat unit'."),
            ),
        },

        "r.gi" => match parse_bool_toggle(arg1, app.worldcraft.lenses.lit_path_trace) {
            Ok(enabled) => {
                app.worldcraft.lenses.lit_path_trace = enabled;
                (
                    LogLevel::Info,
                    format!("r.gi = {} (Path-Trace GI {})", usize::from(enabled), if enabled { "ON" } else { "OFF" }),
                )
            }
            Err(e) => (LogLevel::Warn, format!("r.gi: {e}")),
        },

        "r.meshlets" => match parse_bool_toggle(arg1, app.worldcraft.lenses.wire_meshlets) {
            Ok(enabled) => {
                app.worldcraft.lenses.wire_meshlets = enabled;
                (
                    LogLevel::Info,
                    format!("r.meshlets = {} (Meshlet Wireframe {})", usize::from(enabled), if enabled { "ON" } else { "OFF" }),
                )
            }
            Err(e) => (LogLevel::Warn, format!("r.meshlets: {e}")),
        },

        "r.colliders" => match parse_bool_toggle(arg1, app.worldcraft.lenses.colliders) {
            Ok(enabled) => {
                app.worldcraft.lenses.colliders = enabled;
                (
                    LogLevel::Info,
                    format!("r.colliders = {} (Collision Lens {})", usize::from(enabled), if enabled { "ON" } else { "OFF" }),
                )
            }
            Err(e) => (LogLevel::Warn, format!("r.colliders: {e}")),
        },

        "slomo" => match arg1.and_then(|s| s.parse::<f32>().ok()) {
            Some(val) => {
                let clamped = val.clamp(0.05, 4.0);
                app.worldcraft.pie_slomo = clamped;
                let old_value = app
                    .session
                    .tree
                    .active_scene
                    .feel_overrides
                    .get("time_scale")
                    .copied();
                app.execute_command(EditorCommand::TuneFeelSpec {
                    key: "time_scale".into(),
                    old_value,
                    new_value: Some(clamped as f64),
                });
                (
                    LogLevel::Info,
                    format!("Time dilation set to {:.2}x (FeelSpec time_scale updated)", clamped),
                )
            }
            None => (
                LogLevel::Warn,
                "Usage: slomo <f32> (clamped 0.05..=4.0, e.g. 'slomo 0.25')".to_string(),
            ),
        },

        "gravity" => match arg1.and_then(|s| s.parse::<f32>().ok()) {
            Some(val) => {
                app.worldcraft.world_gravity = val;
                let old_value = app
                    .session
                    .tree
                    .active_scene
                    .feel_overrides
                    .get("world_gravity")
                    .copied();
                app.execute_command(EditorCommand::TuneFeelSpec {
                    key: "world_gravity".into(),
                    old_value,
                    new_value: Some(val as f64),
                });
                (
                    LogLevel::Info,
                    format!("World gravity set to {:.2} m/s² (FeelSpec world_gravity updated)", val),
                )
            }
            None => (
                LogLevel::Warn,
                "Usage: gravity <f32> (e.g. 'gravity -9.81' or 'gravity -1.62')".to_string(),
            ),
        },

        "eject" => {
            app.worldcraft.pie_ejected = !app.worldcraft.pie_ejected;
            (
                LogLevel::Info,
                if app.worldcraft.pie_ejected {
                    "PIE camera EJECTED (free-fly inspection enabled)".to_string()
                } else {
                    "PIE camera POSSESSED (returned to player pawn)".to_string()
                },
            )
        }

        "quad" => {
            app.worldcraft.quad_viewport = !app.worldcraft.quad_viewport;
            (
                LogLevel::Info,
                if app.worldcraft.quad_viewport {
                    "Quad Orthographic Viewport enabled (Perspective / XZ / XY / ZY)".to_string()
                } else {
                    "Single Perspective Viewport restored".to_string()
                },
            )
        }

        "hud" => {
            app.worldcraft.hud_designer_open = !app.worldcraft.hud_designer_open;
            (
                LogLevel::Info,
                if app.worldcraft.hud_designer_open {
                    "HUD Designer overlay opened".to_string()
                } else {
                    "HUD Designer overlay closed".to_string()
                },
            )
        }

        "spawn" => {
            let name = if parts.len() > 1 {
                parts[1..].join(" ")
            } else {
                format!("Actor_{}", app.worldcraft.spawn_counter)
            };
            let id = alloc_console_node_id(app);
            let target = app.camera_3d.target;
            let mut properties = BTreeMap::new();
            properties.insert("position".into(), IrValue::Vec3([target.x, 0.0, target.z]));
            properties.insert("scale".into(), IrValue::Vec3([1.0, 1.0, 1.0]));

            let node = IrNode {
                id,
                name: name.clone(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties,
                groups: Vec::new(),
            };
            app.execute_command(EditorCommand::InsertNode { node });
            app.selected_node = Some(id);
            (
                LogLevel::Info,
                format!("Spawned Node3D '{name}' (#{} at [{:.1}, 0.0, {:.1}])", id.index, target.x, target.z),
            )
        }

        "clear" => {
            app.console_logs.clear();
            return "Console logs cleared.".to_string();
        }

        _ => (
            LogLevel::Warn,
            format!("Unknown command '{trimmed}'. Type 'help' for available commands."),
        ),
    };

    app.log(level, format!("> {trimmed}  →  {result}"));
    result
}

/// Shared inner input row + quick-command hint chips used by both inline and floating `>_ Cmd` bars.
fn render_cmd_bar_contents(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    request_focus: bool,
    show_close_btn: bool,
) {
    let symbolic = app.worldcraft.symbolic;
    let mut cmd_to_run: Option<String> = None;
    let mut should_close = false;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        ui.label(
            control_text(symbolic, icon("terminal"), "Cmd")
                .monospace()
                .strong()
                .size(11.5)
                .color(CHROMA_CYAN_2D),
        );

        let edit_width =
            (ui.available_width() - if show_close_btn { 128.0 } else { 96.0 }).max(140.0);
        Frame::NONE
            .fill(SEXOS_GLASS_CARD)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                let response = ui.add_sized(
                    Vec2::new(edit_width, 20.0),
                    TextEdit::singleline(&mut app.worldcraft.cmd_input)
                        .id(Id::new(("worldcraft_console_input", show_close_btn)))
                        .frame(Frame::NONE)
                        .font(egui::FontId::monospace(11.5))
                        .hint_text("stat unit, slomo 0.25, r.meshlets 1, spawn Crate, help..."),
                );
                if request_focus {
                    response.request_focus();
                }
                let enter_pressed =
                    response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                if enter_pressed {
                    let raw = app.worldcraft.cmd_input.clone();
                    if !raw.trim().is_empty() {
                        cmd_to_run = Some(raw);
                    }
                    app.worldcraft.cmd_input.clear();
                    response.request_focus();
                }
            });

        let run_btn = egui::Button::new(
            control_text(symbolic, icon("play"), "Run")
                .strong()
                .size(11.0)
                .color(Color32::from_rgb(0x06, 0x16, 0x10)),
        )
        .fill(CHROMA_EMERALD_THREEJS)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(8));

        if named(
            ui.add_sized(Vec2::new(if symbolic { 32.0 } else { 54.0 }, 26.0), run_btn),
            "Run command",
        )
        .clicked()
        {
            let raw = app.worldcraft.cmd_input.clone();
            if !raw.trim().is_empty() {
                cmd_to_run = Some(raw);
                app.worldcraft.cmd_input.clear();
            }
        }

        if show_close_btn {
            let close_btn = egui::Button::new(
                RichText::new(icon("x"))
                    .size(11.0)
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            )
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8));
            if ui
                .add_sized(Vec2::new(24.0, 26.0), close_btn)
                .on_hover_text("Close Console Bar (`)")
                .clicked()
            {
                should_close = true;
            }
        }
    });

    ui.add_space(4.0);

    // Quick-command hint chips
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
        let glyphs = [
            icon("activity"),
            icon("timer"),
            icon("boxes"),
            icon("grid-2x2"),
            icon("circle-help"),
        ];
        for (chip, glyph) in QUICK_CMD_CHIPS.into_iter().zip(glyphs) {
            let btn = egui::Button::new(
                control_text(symbolic, glyph, chip)
                    .monospace()
                    .size(10.5)
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
            )
            .fill(SEXOS_GLASS_CARD)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8));

            if named(ui.add(btn), &format!("Run '{chip}'")).clicked() {
                cmd_to_run = Some(chip.to_string());
            }
        }

        if let Some(last) = app.worldcraft.cmd_history.last() {
            ui.label(
                RichText::new(format!("Last: {last}"))
                    .monospace()
                    .size(10.0)
                    .color(CHROMA_MINT_UI),
            );
        }
    });

    if let Some(cmd) = cmd_to_run {
        execute_console_command(app, &cmd);
    }
    if should_close {
        app.worldcraft.cmd_bar_open = false;
    }
}

/// Renders the compact borderless smoked-glass `>_ Cmd` bar inline (for embedding in `StudioTrayTab::Debug`).
pub fn render_cmd_bar_inline(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    Frame::NONE
        .fill(SEXOS_GLASS_HOVER.linear_multiply(0.55))
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            render_cmd_bar_contents(app, ui, false, false);
        });
}

/// Renders the sleek floating `>_ Cmd` bar at the bottom-center of `viewport_rect` when `cmd_bar_open` is true.
pub fn render_floating_cmd_bar(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    if !app.worldcraft.cmd_bar_open {
        return;
    }

    let canvas = super::canvas_bounds(app, viewport_rect);
    let bar_width = (canvas.width() - 36.0).clamp(320.0, 620.0);
    let anchor_pos = Pos2::new(canvas.center().x, canvas.bottom() - 4.0);

    Area::new(Id::new("worldcraft_floating_cmd_bar"))
        .order(Order::Foreground)
        .movable(false)
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(anchor_pos)
        .show(ui.ctx(), |ui| {
            sexos_glass_frame().show(ui, |ui| {
                ui.set_width(bar_width);
                render_cmd_bar_contents(app, ui, false, true);
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_commands_mutate_state_and_dispatch_editor_commands() {
        let mut app = ForeplayEditorApp::new("ConsoleCmdTest");
        let initial_nodes = app.session.tree.active_scene.nodes.len();

        let help = execute_console_command(&mut app, "help");
        assert!(help.contains("slomo"));
        assert!(help.contains("r.meshlets"));

        let stat = execute_console_command(&mut app, "stat unit");
        assert!(stat.contains("FPS"));
        assert_eq!(app.worldcraft.active_tray, Some(StudioTrayTab::Debug));

        execute_console_command(&mut app, "r.gi 0");
        assert!(!app.worldcraft.lenses.lit_path_trace);
        execute_console_command(&mut app, "r.meshlets 1");
        assert!(app.worldcraft.lenses.wire_meshlets);
        execute_console_command(&mut app, "r.colliders 1");
        assert!(app.worldcraft.lenses.colliders);

        execute_console_command(&mut app, "slomo 0.25");
        assert!((app.worldcraft.pie_slomo - 0.25).abs() < 1e-5);
        assert_eq!(
            app.session
                .tree
                .active_scene
                .feel_overrides
                .get("time_scale"),
            Some(&0.25)
        );

        execute_console_command(&mut app, "gravity -1.62");
        assert!((app.worldcraft.world_gravity - (-1.62)).abs() < 1e-4);

        execute_console_command(&mut app, "eject");
        assert!(app.worldcraft.pie_ejected);

        execute_console_command(&mut app, "quad");
        assert!(app.worldcraft.quad_viewport);

        execute_console_command(&mut app, "hud");
        assert!(app.worldcraft.hud_designer_open);

        execute_console_command(&mut app, "spawn NeonCrate");
        assert_eq!(app.session.tree.active_scene.nodes.len(), initial_nodes + 1);
        assert!(app.selected_node.is_some());

        execute_console_command(&mut app, "clear");
        assert!(app.console_logs.is_empty());
        assert!(app.worldcraft.cmd_history.len() >= 10);
    }
}
