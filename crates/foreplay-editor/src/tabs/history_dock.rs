//! History Dock (`foreplay-editor`).
//!
//! Mirrors Godot 4's History dock beside the Inspector:
//! Displays an interactive timeline of all executed commands on the Undo/Redo stack.

use crate::ForeplayEditorApp;
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};
use egui::{RichText, ScrollArea, Ui};

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Action History (Undo/Redo Stack)").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("↪ Redo").clicked() {
                app.redo();
            }
            if ui.button("↩ Undo").clicked() {
                app.undo();
            }
        });
    });

    ui.separator();

    let command_indices: Vec<usize> = app
        .console_logs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.level == crate::tabs::console::LogLevel::Command).then_some(i))
        .collect();

    if command_indices.is_empty() {
        ScrollArea::vertical().show(ui, |ui| {
            ui.colored_label(COLOR_TEXT_MUTED, "No commands recorded yet in history.");
        });
        return;
    }

    let row_height = ui.text_style_height(&egui::TextStyle::Body) + ui.spacing().item_spacing.y;
    let total_rows = command_indices.len();
    ScrollArea::vertical().show_rows(ui, row_height, total_rows, |ui, row_range| {
        for display_row in row_range {
            let cmd_idx = total_rows - 1 - display_row;
            let Some(&log_idx) = command_indices.get(cmd_idx) else {
                continue;
            };
            let Some(entry) = app.console_logs.get(log_idx) else {
                continue;
            };
            ui.horizontal(|ui| {
                ui.colored_label(COLOR_TEXT_MUTED, format!("#{cmd_idx:03}"));
                let secs = entry.timestamp_ms / 1000;
                let ms = entry.timestamp_ms % 1000;
                ui.colored_label(COLOR_TEXT_MUTED, format!("[{secs:02}.{ms:03}]"));

                if entry.message.contains("Undo") {
                    ui.colored_label(COLOR_WARN_YELLOW, "↩ Undo");
                } else if entry.message.contains("Redo") {
                    ui.colored_label(COLOR_SUCCESS_GREEN, "↪ Redo");
                } else {
                    ui.colored_label(COLOR_ACCENT_BLUE, "⚡ Act");
                }

                ui.label(RichText::new(&entry.message).color(COLOR_TEXT_NORMAL));
            });
        }
    });
}
