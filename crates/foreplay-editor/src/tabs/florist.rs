//! Florist in a tab: pick anything Foreplay can build, paint it on a map, and change it.
//!
//! The tool is `foreplay-florist` itself, the same as its own window, drawn with the graphics
//! device of the editor.

use crate::ForeplayEditorApp;
use foreplay_florist::map::Start;
use foreplay_florist::stock::shelf;
use foreplay_florist::tool::{Card, Tool, clothes};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// The tool, once somebody has opened its tab.
#[derive(Default)]
pub enum FloristTab {
    #[default]
    Closed,
    /// Its first map is growing.
    Coming(Receiver<Result<Box<Tool>, String>>),
    Open(Box<Tool>),
    Failed(String),
}

impl std::fmt::Debug for FloristTab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => f.write_str("Closed"),
            Self::Coming(_) => f.write_str("Coming"),
            Self::Open(tool) => tool.fmt(f),
            Self::Failed(why) => write!(f, "Failed({why})"),
        }
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut egui::Ui) {
    let Some(host) = app.tessera_egui_wgpu_host.clone() else {
        ui.label("Florist needs a graphics card. Its own window is: cargo run --release -p foreplay-florist --features app");
        return;
    };
    let tab = &mut app.florist;
    if let FloristTab::Closed = tab {
        let (send, get) = channel();
        let dev = host.device.clone();
        std::thread::spawn(move || {
            let tool = Tool::new(&dev, shelf(), Start::default(), 7).map(Box::new);
            // the editor may be gone by now
            let _ = send.send(tool);
        });
        *tab = FloristTab::Coming(get);
    }
    if let FloristTab::Coming(get) = tab {
        match get.try_recv() {
            Ok(Ok(tool)) => *tab = FloristTab::Open(tool),
            Ok(Err(why)) => *tab = FloristTab::Failed(why),
            Err(TryRecvError::Disconnected) => *tab = FloristTab::Failed("the map could not be grown".into()),
            Err(TryRecvError::Empty) => {}
        }
    }
    match tab {
        FloristTab::Open(tool) => {
            clothes(ui.style_mut());
            let mut paint = host.renderer.write();
            tool.show(ui, Card { dev: &host.device, queue: &host.queue }, &mut paint);
        }
        FloristTab::Failed(why) => {
            ui.label(format!("Florist could not start: {why}"));
            if ui.button("Try again").clicked() {
                *tab = FloristTab::Closed;
            }
        }
        _ => {
            ui.centered_and_justified(|ui| ui.label("Growing the first map"));
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}
