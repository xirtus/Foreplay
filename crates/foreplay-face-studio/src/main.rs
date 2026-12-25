// SPDX-License-Identifier: GPL-3.0-only

//! Persona in a window of its own.
//!
//! `cargo run --release -p foreplay-face-studio [-- PERSON_FILE]`

use foreplay_face_studio::FaceStudioPanel;

struct App(FaceStudioPanel);

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.0.ui(ui);
    }
}

fn main() -> eframe::Result {
    let mut panel = FaceStudioPanel::default();
    if let Some(path) = std::env::args().nth(1) {
        panel.open(path);
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1440.0, 900.0]),
        ..eframe::NativeOptions::default()
    };
    eframe::run_native(
        "Persona",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(App(panel)))
        }),
    )
}
