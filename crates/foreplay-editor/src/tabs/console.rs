//! Console & Undo/Redo History Dock (`foreplay-editor`).
//!
//! Displays a clickable log stream with timestamped command executions,
//! Undo/Redo stack depth readouts, and quick action buttons.

use crate::ForeplayEditorApp;
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};
use crate::worldcraft::{icon, studio_tray::StudioTools};
use egui::{RichText, ScrollArea, Ui};

/// Hard ring-buffer cap on `ForeplayEditorApp::console_logs` to prevent unbounded memory growth.
pub const MAX_CONSOLE_LOGS: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct ConsoleLogEntry {
    pub timestamp_ms: u64,
    pub level: LogLevel,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Command,
    Pie,
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let tools = StudioTools::for_app(app);
    ui.horizontal(|ui| {
        if tools.in_drawer {
            let title = if tools.symbolic {
                icon("terminal")
            } else {
                "Console"
            };
            ui.label(format!("{title}  {}", app.command_history_count))
                .on_hover_text("Console · executed commands");
        } else {
            ui.label(RichText::new("Editor Console & Undo/Redo Command Bus").strong());
            ui.colored_label(
                COLOR_TEXT_MUTED,
                format!("(Executed Commands: {})", app.command_history_count),
            );
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if tools
                .button(ui, icon("trash-2"), "Clear log", "Clear Log")
                .clicked()
            {
                app.console_logs.clear();
            }
            if tools
                .button(ui, icon("redo-2"), "Redo", "Redo (Ctrl+Y)")
                .on_hover_text("Ctrl+Y")
                .clicked()
            {
                app.redo();
            }
            if tools
                .button(ui, icon("undo-2"), "Undo", "Undo (Ctrl+Z)")
                .on_hover_text("Ctrl+Z")
                .clicked()
            {
                app.undo();
            }
        });
    });

    if !tools.in_drawer {
        ui.separator();
    }

    if app.console_logs.is_empty() {
        ScrollArea::vertical()
            .min_scrolled_height(if tools.in_drawer { 16.0 } else { 64.0 })
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.colored_label(
                    COLOR_TEXT_MUTED,
                    "Console is idle. Actions will be logged here.",
                );
            });
        return;
    }

    let row_height = ui.text_style_height(&egui::TextStyle::Body) + ui.spacing().item_spacing.y;
    let total_rows = app.console_logs.len();
    ScrollArea::vertical()
        .min_scrolled_height(if tools.in_drawer { 16.0 } else { 64.0 })
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show_rows(ui, row_height, total_rows, |ui, row_range| {
            for idx in row_range {
                let Some(entry) = app.console_logs.get(idx) else {
                    continue;
                };
                ui.horizontal(|ui| {
                    let secs = entry.timestamp_ms / 1000;
                    let ms = entry.timestamp_ms % 1000;
                    ui.colored_label(COLOR_TEXT_MUTED, format!("[{secs:04}.{ms:03}]"));

                    let (tag, color) = match entry.level {
                        LogLevel::Info => ("[INFO]", COLOR_TEXT_NORMAL),
                        LogLevel::Warn => ("[WARN]", COLOR_WARN_YELLOW),
                        LogLevel::Command => ("[CMD]", COLOR_ACCENT_BLUE),
                        LogLevel::Pie => ("[PIE]", COLOR_SUCCESS_GREEN),
                    };
                    ui.colored_label(color, tag);
                    if tools.in_drawer {
                        ui.add(egui::Label::new(&entry.message).truncate())
                            .on_hover_text(&entry.message);
                    } else {
                        ui.label(&entry.message);
                    }
                });
            }
        });
}
