// SPDX-License-Identifier: GPL-3.0-only

//! Face Studio in a window of its own.
//!
//! `cargo run --release -p foreplay-face-studio [-- FACE_FILE]`

use foreplay_face_studio::FaceStudioPanel;

struct App(FaceStudioPanel);

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Frame::new()
            .inner_margin(8.0)
            .show(ui, |ui| self.0.ui(ui));
    }
}

fn main() -> eframe::Result {
    let mut panel = FaceStudioPanel::default();
    if let Some(path) = std::env::args().nth(1) {
        panel.open(path);
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 860.0]),
        ..eframe::NativeOptions::default()
    };
    eframe::run_native(
        "Face Studio",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(App(panel)))
        }),
    )
}
