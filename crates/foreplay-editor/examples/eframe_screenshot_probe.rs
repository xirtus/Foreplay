// SPDX-License-Identifier: GPL-3.0-only
//! Diagnostic probe for Wave I G3o: does the stock eframe 0.36.2 wgpu window in this repo's
//! dependency graph deliver `egui::Event::Screenshot` for a `ViewportCommand::Screenshot`?
//!
//! Tiny, default-feature eframe app (no foreplay state). Requests one screenshot after 3 UI
//! frames, logs whether the event arrives, and closes one frame after it does.
//!
//! Run: `cargo run -p foreplay-editor --example eframe_screenshot_probe`

use eframe::egui;

struct ProbeLogger;

impl log::Log for ProbeLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Trace
            && (metadata.target().starts_with("eframe") || metadata.target().starts_with("egui_wgpu"))
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!(
                "LOG [{}] {}: {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }

    fn flush(&self) {}
}

static PROBE_LOGGER: ProbeLogger = ProbeLogger;

struct ProbeApp {
    frames: u64,
    requested_at: Option<u64>,
    event_seen: bool,
    close_after: u64,
    device: Option<eframe::wgpu::Device>,
}

impl eframe::App for ProbeApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let screenshot = ctx.input(|input| {
            input
                .events
                .iter()
                .any(|event| matches!(event, egui::Event::Screenshot { .. }))
        });
        if screenshot && !self.event_seen {
            self.event_seen = true;
            eprintln!(
                "PROBE: Event::Screenshot received at ui frame {} (requested at {})",
                self.frames,
                self.requested_at.unwrap_or(0)
            );
            self.close_after = self.frames + 1;
            ctx.request_repaint();
        }
        if self.event_seen && self.frames >= self.close_after {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.requested_at.is_some() && !self.event_seen {
            if let Some(device) = self.device.as_ref() {
                // Same idea as egui-wgpu 0.38.1's screenshot readback waiter: block until the
                // readback submission completes so its map callback runs.
                if let Err(error) = device.poll(eframe::wgpu::PollType::wait_indefinitely()) {
                    static ONCE: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("PROBE: wgpu poll wait error: {error:?}");
                    }
                }
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.frames += 1;
        ui.label("eframe screenshot probe");
        if self.frames >= 3 && self.requested_at.is_none() {
            self.requested_at = Some(self.frames);
            eprintln!("PROBE: requesting Screenshot at ui frame {}", self.frames);
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Screenshot(
                egui::UserData::default(),
            ));
        }
        if self.frames % 100 == 0 {
            eprintln!(
                "PROBE: ui frame {} event_seen={} requested={}",
                self.frames,
                self.event_seen,
                self.requested_at.is_some()
            );
        }
        ui.ctx().request_repaint();
    }
}

fn main() -> eframe::Result {
    let _ = log::set_logger(&PROBE_LOGGER);
    log::set_max_level(log::LevelFilter::Trace);
    eframe::run_native(
        "eframe screenshot probe",
        eframe::NativeOptions::default(),
        Box::new(|cc| {
            Ok(Box::new(ProbeApp {
                frames: 0,
                requested_at: None,
                event_seen: false,
                close_after: 0,
                device: cc
                    .wgpu_render_state
                    .as_ref()
                    .map(|state| state.device.clone()),
            }))
        }),
    )
}
