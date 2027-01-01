//! Script & FSCN IR Split View Dock (`foreplay-editor`).
//!
//! Provides a side-by-side split pane featuring:
//! - Left: Editable GDScript 2.0 source buffer with Gutter Breakpoints, live `GdVm` execution,
//!   and static `GdLspAnalyzer` diagnostics, symbols, completions, and hover inspections.
//! - Right: Live deterministic `.fscn` IR preview & Godot 4 `.tscn` export.

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};
use crate::worldcraft::{icon, studio_tray::StudioTools};
use egui::{Color32, FontId, RichText, ScrollArea, TextEdit, Ui, Vec2};
use foreplay_gdscript::{GdCompletionItem, GdDocumentAnalysis, GdLspAnalyzer, GdSymbolKind};

/// Revision-gated cache for the Script & FSCN IR dock.
///
/// Avoids re-instantiating `GdLspAnalyzer`, re-parsing the script buffer, and re-serializing
/// `IrScene::to_fscn_string()` on every idle UI frame.
#[derive(Debug)]
pub struct ScriptDockCache {
    lsp: GdLspAnalyzer,
    cached_script_source: Option<String>,
    cached_analysis: Option<GdDocumentAnalysis>,
    cached_completions: Vec<GdCompletionItem>,
    cached_fscn_key: Option<(usize, u64, usize)>,
    cached_fscn_text: String,
    pub lsp_recompute_count: u64,
    pub fscn_recompute_count: u64,
}

impl Default for ScriptDockCache {
    fn default() -> Self {
        Self {
            lsp: GdLspAnalyzer::new(),
            cached_script_source: None,
            cached_analysis: None,
            cached_completions: Vec::new(),
            cached_fscn_key: None,
            cached_fscn_text: String::new(),
            lsp_recompute_count: 0,
            fscn_recompute_count: 0,
        }
    }
}

impl ScriptDockCache {
    /// Refreshes cached GDScript LSP analysis & completions only when `script_source` changed.
    pub fn refresh_lsp(&mut self, uri: &str, script_source: &str) -> (&GdDocumentAnalysis, &[GdCompletionItem]) {
        let needs_refresh = self.cached_analysis.is_none()
            || self.cached_script_source.as_deref() != Some(script_source);
        if needs_refresh {
            let analysis = self.lsp.analyze_document(uri, script_source);
            let completions = self.lsp.complete_at(script_source, 1, 1);
            self.cached_script_source = Some(script_source.to_owned());
            self.cached_analysis = Some(analysis);
            self.cached_completions = completions;
            self.lsp_recompute_count = self.lsp_recompute_count.wrapping_add(1);
        }
        (
            self.cached_analysis
                .as_ref()
                .expect("cached_analysis populated above"),
            &self.cached_completions,
        )
    }

    /// Refreshes cached `.fscn` text only when `(active_scene_index, scene_revision, node_count)` changed.
    pub fn refresh_fscn(
        &mut self,
        active_scene_index: usize,
        scene_revision: u64,
        scene: &foreplay_ir::IrScene,
    ) -> &str {
        let key = (active_scene_index, scene_revision, scene.nodes.len());
        if self.cached_fscn_key != Some(key) {
            self.cached_fscn_text = scene.to_fscn_string();
            self.cached_fscn_key = Some(key);
            self.fscn_recompute_count = self.fscn_recompute_count.wrapping_add(1);
        }
        &self.cached_fscn_text
    }
}

// Keep long diagnostics and scene text inside their own column. Vertical
// overflow is handled by the surrounding drawer or dock.
fn source_pane(ui: &mut Ui, size: Vec2, id: &str, render: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Min), |ui| {
        ScrollArea::horizontal()
            .id_salt(id)
            .max_width(size.x)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.set_width(size.x);
                ui.group(render);
            });
    });
}

/// The gutter and source scroll together. Only a logical line's first
/// visual row gets a breakpoint, even when the buffer wraps in a narrow pane.
fn source_editor(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ScrollArea::both()
        .id_salt("script_editor_scroll")
        .min_scrolled_height(200.0)
        .max_height(240.0)
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                let gutter_x = ui.cursor().left();
                ui.add_space(40.0);
                let text = TextEdit::multiline(&mut app.script_buffer)
                    .font(FontId::monospace(12.0))
                    .desired_width(f32::INFINITY)
                    .desired_rows(18)
                    .code_editor()
                    .show(ui);
                let mut line = 1;
                let mut first = true;
                for row in &text.galley.rows {
                    if first {
                        let y = text.galley_pos.y + row.rect().top();
                        let rect = egui::Rect::from_min_size(
                            egui::pos2(gutter_x, y),
                            Vec2::new(38.0, row.rect().height()),
                        );
                        if ui.is_rect_visible(rect) {
                            breakpoint(app, ui, rect, line);
                        }
                    }
                    first = row.ends_with_newline;
                    if first {
                        line += 1;
                    }
                }
            });
        });
}

fn breakpoint(app: &mut ForeplayEditorApp, ui: &mut Ui, rect: egui::Rect, line: usize) {
    let active = app
        .debugger_state
        .breakpoints
        .iter()
        .any(|(_, n)| *n == line);
    let id = ui.make_persistent_id(("script_breakpoint", line));
    let response = ui.interact(rect, id, egui::Sense::click());
    let label = format!("Breakpoint at line {line}");
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), active, &label)
    });
    let highlighted = response.hovered() || response.has_focus();
    let color = if highlighted {
        Color32::WHITE
    } else {
        COLOR_TEXT_MUTED
    };
    if active || highlighted {
        let dot = egui::pos2(rect.left() + 5.0, rect.center().y);
        ui.painter().circle_filled(
            dot,
            4.0,
            if active {
                Color32::from_rgb(230, 60, 60)
            } else {
                color
            },
        );
    }
    ui.painter().text(
        rect.right_center(),
        egui::Align2::RIGHT_CENTER,
        line.to_string(),
        FontId::monospace(10.0),
        color,
    );
    if response.on_hover_text(label).clicked() {
        if active {
            app.debugger_state.breakpoints.retain(|(_, n)| *n != line);
            app.log(LogLevel::Info, format!("Removed breakpoint at line {line}"));
        } else {
            app.debugger_state
                .breakpoints
                .push(("res://scripts/skater_controller.gd".into(), line));
            app.log(LogLevel::Info, format!("Set breakpoint at line {line}"));
        }
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let tools = StudioTools::for_app(app);
    if !tools.in_drawer {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Code & Scene IR Split Pane").strong());
            ui.colored_label(
                COLOR_TEXT_MUTED,
                "| Left: GDScript 2.0 LSP & Gutter Breakpoints | Right: Deterministic .fscn IR & Godot .tscn",
            );
        });
    }

    // Side-by-side editors need vertical child layouts and a real editing height.
    let pane_height = ui.available_height().max(275.0);
    let total_width = ui.available_width();
    let half_width = (total_width * 0.5 - 12.0).max(100.0);
    let pane = Vec2::new(half_width, pane_height);

    ui.horizontal_top(|ui| {
        // Left Column: GDScript Buffer with Breakpoint Gutter & LSP Panel
        source_pane(ui, pane, "script_source", |ui| {
            let bp_count = app.debugger_state.breakpoints.len();
            ui.horizontal(|ui| {
                let filename = if tools.in_drawer { "skater_controller.gd" } else { "📜 skater_controller.gd" };
                ui.label(RichText::new(filename).color(COLOR_SUCCESS_GREEN).strong());
                if bp_count > 0 {
                    let count = if tools.in_drawer {
                        format!("{} {bp_count}", icon("circle-dot"))
                    } else {
                        format!("🔴 {bp_count} Breakpoints")
                    };
                    ui.colored_label(Color32::from_rgb(230, 60, 60), count).on_hover_text("Breakpoints");
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if tools.button(ui, icon("play"), "Run", "▶ Run Script in GdVm").on_hover_text("Execute GDScript via deterministic GdVm VM").clicked() {
                        match app.run_gdscript_vm() {
                            Ok(steps) => {
                                app.log(LogLevel::Info, format!("GdVm executed {steps} steps successfully"));
                            }
                            Err(err) => {
                                app.log(LogLevel::Warn, format!("GdVm execution error: {err}"));
                            }
                        }
                    }
                    if tools.button(ui, icon("clipboard-check"), "Validate", "Format / Validate").clicked() {
                        match foreplay_gdscript::parse_gdscript(&app.script_buffer) {
                            Ok(m) => {
                                let ext = &m.extends;
                                app.log(
                                    LogLevel::Info,
                                    format!(
                                        "GDScript validated OK: extends {ext}, {} exports, {} signals",
                                        m.exports.len(),
                                        m.signals.len()
                                    ),
                                );
                            }
                            Err(e) => {
                                app.log(LogLevel::Warn, format!("GDScript syntax warning: {e}"));
                            }
                        }
                    }
                });
            });

            ui.separator();

            source_editor(app, ui);
            ui.separator();

            // GDScript 2.0 LSP Analyzer Panel (revision-gated cache)
            let script_snapshot = app.script_buffer.clone();
            let (analysis, completions) = app
                .script_dock_cache
                .refresh_lsp("res://scripts/skater_controller.gd", &script_snapshot);

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("🔍 GDScript 2.0 LSP").strong().color(COLOR_ACCENT_BLUE));
                if analysis.diagnostics.is_empty() {
                    ui.colored_label(COLOR_SUCCESS_GREEN, "✔ 0 Diagnostics (Clean)");
                } else {
                    ui.colored_label(COLOR_WARN_YELLOW, format!("⚠ {} Diagnostics", analysis.diagnostics.len()));
                }
                ui.colored_label(COLOR_TEXT_MUTED, "|");
                ui.colored_label(COLOR_ACCENT_BLUE, format!("📌 {} Symbols", analysis.symbols.len()));
                ui.colored_label(COLOR_TEXT_MUTED, "|");
                ui.colored_label(COLOR_TEXT_MUTED, format!("⚙ {} Executable", analysis.executable_lines.len()));
            });

            // Display active diagnostics if any exist
            if !analysis.diagnostics.is_empty() {
                ScrollArea::vertical()
                    .id_salt("script_diagnostics_scroll")
                    .max_height(60.0)
                    .show(ui, |ui| {
                        for diag in &analysis.diagnostics {
                            ui.horizontal(|ui| {
                                ui.colored_label(COLOR_WARN_YELLOW, "⚠");
                                ui.label(
                                    RichText::new(format!(
                                        "Line {}:{}: {}",
                                        diag.range.start.line, diag.range.start.col, diag.message
                                    ))
                                    .monospace()
                                    .color(COLOR_TEXT_NORMAL),
                                );
                            });
                        }
                    });
            }

            // Symbols Preview Tray
            ScrollArea::horizontal()
                .id_salt("script_symbols_scroll")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for sym in &analysis.symbols {
                            let (kind_str, color) = match sym.kind {
                                GdSymbolKind::Class => ("[Class]", COLOR_ACCENT_BLUE),
                                GdSymbolKind::Function => ("[Func]", COLOR_SUCCESS_GREEN),
                                GdSymbolKind::Signal => ("[Signal]", Color32::from_rgb(220, 160, 60)),
                                GdSymbolKind::Property => ("[Prop]", COLOR_TEXT_NORMAL),
                                GdSymbolKind::Constant => ("[Const]", COLOR_WARN_YELLOW),
                                GdSymbolKind::Enum => ("[Enum]", COLOR_ACCENT_BLUE),
                                _ => ("[Symbol]", COLOR_TEXT_MUTED),
                            };
                            ui.colored_label(color, format!("{kind_str} {}", sym.name));
                        }
                    });
                });

            // Context Hover & Completions Tray
            if !completions.is_empty() {
                ui.horizontal(|ui| {
                    ui.colored_label(COLOR_TEXT_MUTED, "LSP Completions:");
                    for comp in completions.iter().take(4) {
                        ui.label(RichText::new(&comp.label).monospace().color(COLOR_ACCENT_BLUE));
                    }
                });
            }
        });

        ui.separator();

        // Right Column: Live FSCN IR Preview & TSCN Export (revision-gated cache)
        source_pane(ui, pane, "scene_source", |ui| {
            let active_idx = app.active_scene_index;
            let scene_rev = app.scene_revision;
            app.script_dock_cache
                .refresh_fscn(active_idx, scene_rev, &app.session.tree.active_scene);
            let mut copy_tscn = false;
            let mut copy_fscn = false;
            ui.horizontal(|ui| {
                let title = if tools.in_drawer { "scene.fscn" } else { "📄 scene.fscn (Live Intermediate Representation)" };
                ui.label(RichText::new(title).color(COLOR_ACCENT_BLUE).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if tools.button(ui, icon("clipboard-copy"), "Copy .tscn", "📤 Copy/Log .tscn").on_hover_text("Export active scene to Godot 4 .tscn text format").clicked() {
                        copy_tscn = true;
                    }
                    if tools.button(ui, icon("copy"), "Copy .fscn", "📋 Copy FSCN").clicked() {
                        copy_fscn = true;
                    }
                });
            });
            if copy_tscn {
                let tscn = app.export_active_scene_tscn();
                ui.ctx().copy_text(tscn.clone());
                app.log(LogLevel::Info, format!("Copied Godot 4 .tscn ({} bytes) to clipboard:\n{}", tscn.len(), tscn));
            }
            if copy_fscn {
                ui.ctx().copy_text(app.script_dock_cache.cached_fscn_text.clone());
            }
            ui.separator();

            ScrollArea::both().id_salt("fscn_preview_scroll").max_height(240.0).show(ui, |ui| {
                let mut preview_str = app.script_dock_cache.cached_fscn_text.as_str();
                ui.add(
                    TextEdit::multiline(&mut preview_str)
                        .font(FontId::monospace(11.5))
                        .desired_width(f32::INFINITY)
                        .desired_rows(18)
                        .interactive(false),
                );
            });

            ui.separator();

            // Native Rust Hot-Reload Host & SexLife Splicy Director Tray
            ui.vertical(|ui| {
                ui.group(|ui| {
                    ui.label(RichText::new("🦀 Native Rust cdylib Hot-Reload").strong().color(COLOR_SUCCESS_GREEN));
                    ui.label("Plugin: SkaterPlugin | ABI: v1 (Active)");
                    ui.label("Generation: 2 | Shadow Lib: loaded");
                    ui.colored_label(COLOR_TEXT_MUTED, "Preserved: [speed] | Added: [airtime]");
                });

                ui.group(|ui| {
                    ui.label(RichText::new("🎬 Splicy Cutscene EDL Director").strong().color(COLOR_ACCENT_BLUE));
                    let edl = foreplay_script::SplicyCutsceneEdl::new("SkateIntroCutscene", 15.0, 60.0);
                    let snap = edl.evaluate_at(1.5);
                    let cam_fov = snap.active_camera.as_ref().map(|c| c.fov_degrees).unwrap_or(55.0);
                    let sub_text = snap.active_subtitles.first().map(|s| s.text.clone()).unwrap_or_else(|| "[Ready]".into());
                    ui.label(format!("EDL: '{}' (15.0s @ 60 FPS)", edl.name));
                    ui.label(format!("Camera Orbit: FOV {:.1}° | J/L Split: OK", cam_fov));
                    ui.colored_label(COLOR_TEXT_MUTED, format!("Sub: {sub_text}"));
                });
            });
        });
    });
}
