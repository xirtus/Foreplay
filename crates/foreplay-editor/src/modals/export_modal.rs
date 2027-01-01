//! One-Click Project Export Modal (`foreplay-editor`).
//!
//! Mirrors Godot 4's Export dialog:
//! - Platform presets: Linux/SteamDeck, Windows, macOS Game Mode, WebGPU Browser, SexOS Package (.sexpkg)
//! - Export PCK/FPCK and Export Project release bundles powered by `foreplay_export::ProjectExporter`.
//! - Live receipt log stream with checksum verification and bundle file introspection.

use crate::ForeplayEditorApp;
use crate::theme::{COLOR_ACCENT_BLUE, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED};
use egui::{RichText, ScrollArea, Ui};
use foreplay_export::{ExportConfig, ExportTarget, FpckArchive, ProjectExporter};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExportPlatformPreset {
    LinuxSteamDeck,
    WindowsDesktop,
    MacOsApp,
    WebGpuBrowser,
    SexOsPackage,
    ThreeJsWebProject,
}

impl ExportPlatformPreset {
    pub fn to_export_target(self) -> ExportTarget {
        match self {
            Self::LinuxSteamDeck => ExportTarget::LinuxSteamDeckX64,
            Self::WindowsDesktop => ExportTarget::WindowsX64,
            Self::MacOsApp => ExportTarget::MacOsAppBundle,
            Self::WebGpuBrowser => ExportTarget::WebGpuBrowserUrl,
            Self::SexOsPackage => ExportTarget::SexOsPackage,
            Self::ThreeJsWebProject => ExportTarget::ThreeJsWebProject,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportModalState {
    pub selected_preset: ExportPlatformPreset,
    pub export_path: String,
    pub runner_binary_path: String,
    pub debug_build: bool,
    pub embed_pck: bool,
    pub strip_symbols: bool,
    pub export_receipt_logs: Vec<String>,
    pub is_exporting: bool,
    pub last_export_archive_bytes: usize,
    pub last_export_bundle_files: Vec<String>,
}

impl Default for ExportModalState {
    fn default() -> Self {
        Self {
            selected_preset: ExportPlatformPreset::LinuxSteamDeck,
            export_path: "build/linux/ForeplayParkDemo.x86_64".into(),
            runner_binary_path: String::new(),
            debug_build: true,
            embed_pck: true,
            strip_symbols: false,
            export_receipt_logs: Vec::new(),
            is_exporting: false,
            last_export_archive_bytes: 0,
            last_export_bundle_files: Vec::new(),
        }
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Export Project")
                .strong()
                .size(16.0)
                .color(COLOR_ACCENT_BLUE),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("✖ Close").clicked() {
                app.active_modal = None;
            }
        });
    });

    ui.separator();

    let presets = [
        (
            ExportPlatformPreset::LinuxSteamDeck,
            "🐧 Linux / Steam Deck (x86_64)",
        ),
        (
            ExportPlatformPreset::WindowsDesktop,
            "🪟 Windows Desktop (x86_64)",
        ),
        (
            ExportPlatformPreset::MacOsApp,
            "🍎 macOS .app (Game Mode / ARM64)",
        ),
        (
            ExportPlatformPreset::WebGpuBrowser,
            "🌐 WebGPU Browser URL (Wasm)",
        ),
        (
            ExportPlatformPreset::SexOsPackage,
            "⚡ SexOS sexlife Package (.sexpkg)",
        ),
        (
            ExportPlatformPreset::ThreeJsWebProject,
            "🚀 3JSE / Three.js Project (Vite + TS)",
        ),
    ];

    ui.horizontal(|ui| {
        // Left Column: Platform Presets
        ui.allocate_ui(egui::vec2(220.0, 320.0), |ui| {
            ui.group(|ui| {
                ui.label(RichText::new("Presets").strong());
                for (preset, label) in presets {
                    let is_selected = app.export_modal_state.selected_preset == preset;
                    if ui.selectable_label(is_selected, label).clicked() {
                        app.export_modal_state.selected_preset = preset;
                        app.export_modal_state.export_path = match preset {
                            ExportPlatformPreset::LinuxSteamDeck => {
                                "build/linux/ForeplayParkDemo.x86_64".into()
                            }
                            ExportPlatformPreset::WindowsDesktop => {
                                "build/windows/ForeplayParkDemo.exe".into()
                            }
                            ExportPlatformPreset::MacOsApp => {
                                "build/macos/ForeplayParkDemo.app".into()
                            }
                            ExportPlatformPreset::WebGpuBrowser => "build/web/index.html".into(),
                            ExportPlatformPreset::SexOsPackage => {
                                "build/sexos/ForeplayParkDemo.sexpkg".into()
                            }
                            ExportPlatformPreset::ThreeJsWebProject => {
                                "build/threejs/index.html".into()
                            }
                        };
                    }
                }
            });
        });

        ui.separator();

        // Right Column: Export Options & Receipts
        ui.allocate_ui(egui::vec2(ui.available_width(), 320.0), |ui| {
            ui.label(RichText::new("Target Export Configuration").strong());
            ui.horizontal(|ui| {
                ui.label("Export Path:");
                ui.text_edit_singleline(&mut app.export_modal_state.export_path);
            });
            ui.horizontal(|ui| {
                ui.label("Runner Binary:");
                ui.text_edit_singleline(&mut app.export_modal_state.runner_binary_path);
            });

            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut app.export_modal_state.debug_build,
                    "Export with Debug (Profiler & Console)",
                );
                ui.checkbox(
                    &mut app.export_modal_state.embed_pck,
                    "Embed PCK/FPCK Package",
                );
                ui.checkbox(&mut app.export_modal_state.strip_symbols, "Strip Symbols");
            });

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui
                    .button(RichText::new("📦 Export PCK/FPCK").strong())
                    .clicked()
                {
                    run_real_export(app, false);
                }
                if ui
                    .button(
                        RichText::new("🚀 Export Project Binary")
                            .strong()
                            .color(COLOR_SUCCESS_GREEN),
                    )
                    .clicked()
                {
                    run_real_export(app, true);
                }
            });

            ui.separator();
            ui.label(RichText::new("Export Receipt Log:").strong());

            ScrollArea::vertical()
                .max_height(160.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if app.export_modal_state.export_receipt_logs.is_empty() {
                        ui.colored_label(
                            COLOR_TEXT_MUTED,
                            "Click Export to build and package target release.",
                        );
                    } else {
                        for log in &app.export_modal_state.export_receipt_logs {
                            if log.contains("ERROR") || log.contains("failed") {
                                ui.colored_label(COLOR_ERROR_RED, log);
                            } else {
                                ui.colored_label(COLOR_SUCCESS_GREEN, log);
                            }
                        }
                    }
                });
        });
    });
}

fn is_executable_bundle_artifact(target: ExportTarget, bundle_rel: &str) -> bool {
    match target {
        ExportTarget::LinuxSteamDeckX64 => {
            matches!(bundle_rel, "game.x86_64" | "launch.sh" | "foreplay_runner")
        }
        ExportTarget::MacOsAppBundle => {
            bundle_rel.ends_with("/Contents/MacOS/launcher")
                || bundle_rel.ends_with("/Contents/MacOS/foreplay_mac")
        }
        ExportTarget::SexOsPackage => {
            bundle_rel == "game.bin" || bundle_rel.ends_with(".sexpkg.bin")
        }
        ExportTarget::WindowsX64
        | ExportTarget::WebGpuBrowserUrl
        | ExportTarget::ThreeJsWebProject => false,
    }
}

/// Executes release export using `foreplay_export::ProjectExporter` and `FpckArchive`,
/// atomically writing the resulting archive or release bundle files to disk.
pub fn run_real_export(app: &mut ForeplayEditorApp, full_binary: bool) {
    let preset = app.export_modal_state.selected_preset;
    let target = preset.to_export_target();
    let path = app.export_modal_state.export_path.trim().to_string();
    let scene_name = app.session.tree.active_scene.name.clone();
    let node_count = app.session.tree.active_scene.nodes.len();

    let mut logs = Vec::new();
    logs.push(format!(
        "[Export] Target platform: {:?} ({})",
        target,
        target.display_name()
    ));
    logs.push(format!(
        "[Export] Active scene: '{scene_name}' with {node_count} nodes"
    ));

    if path.is_empty() {
        let msg = "ERROR: Export path is empty; choose a destination path before exporting.";
        logs.push(msg.to_string());
        app.export_modal_state.last_export_archive_bytes = 0;
        app.export_modal_state.last_export_bundle_files.clear();
        app.export_modal_state.export_receipt_logs = logs;
        app.log(crate::tabs::console::LogLevel::Warn, msg);
        return;
    }

    // Build real FSCN, Godot TSCN, and GDScript byte payloads
    let fscn_bytes = app.session.tree.active_scene.to_fscn_string().into_bytes();
    let tscn_bytes =
        foreplay_porthost::export_ir_to_tscn(&app.session.tree.active_scene).into_bytes();
    let script_bytes = app.script_buffer.as_bytes().to_vec();

    let runner_binary_path = app.export_modal_state.runner_binary_path.trim().to_string();
    let mut config = ExportConfig::new(&scene_name, "foreplay_game", "res://scenes/main.fscn")
        .with_file("scenes/main.fscn", fscn_bytes)
        .with_file("scenes/main.tscn", tscn_bytes)
        .with_file("scripts/main.gd", script_bytes);
    if !runner_binary_path.is_empty() {
        config = config.with_runner_binary(runner_binary_path);
    }

    let mut succeeded = false;
    let mut written_summary = String::new();

    if !full_binary {
        // Pure FPCK Archive packaging + real atomic disk write
        let archive_path = if path.ends_with(".fpck") {
            std::path::PathBuf::from(&path)
        } else {
            std::path::PathBuf::from(format!("{path}.fpck"))
        };

        match FpckArchive::pack_bytes(&config.files) {
            Ok(archive_bytes) => match FpckArchive::unpack_bytes(&archive_bytes) {
                Ok(unpacked) => {
                    let size_bytes = archive_bytes.len();
                    match crate::atomic_write_bytes(&archive_path, &archive_bytes) {
                        Ok(()) => {
                            app.export_modal_state.last_export_archive_bytes = size_bytes;
                            app.export_modal_state.last_export_bundle_files =
                                unpacked.keys().cloned().collect();

                            logs.push(format!(
                                "✓ Packed FPCK archive: {size_bytes} bytes across {} TOC entries",
                                unpacked.len()
                            ));
                            for file_name in unpacked.keys() {
                                logs.push(format!("  • TocEntry: {file_name}"));
                            }
                            logs.push(format!(
                                "✓ Checksum verified! Wrote standalone archive ({size_bytes} bytes) to '{}'",
                                archive_path.display()
                            ));
                            written_summary = format!(
                                "Exported FPCK archive ({size_bytes} bytes) to '{}'",
                                archive_path.display()
                            );
                            succeeded = true;
                        }
                        Err(err) => {
                            app.export_modal_state.last_export_archive_bytes = 0;
                            app.export_modal_state.last_export_bundle_files.clear();
                            logs.push(format!(
                                "ERROR: Failed to write FPCK archive to '{}': {err}",
                                archive_path.display()
                            ));
                        }
                    }
                }
                Err(err) => {
                    app.export_modal_state.last_export_archive_bytes = 0;
                    app.export_modal_state.last_export_bundle_files.clear();
                    logs.push(format!("ERROR: Archive unpack verification failed: {err}"));
                }
            },
            Err(err) => {
                app.export_modal_state.last_export_archive_bytes = 0;
                app.export_modal_state.last_export_bundle_files.clear();
                logs.push(format!("ERROR: Archive packing failed: {err}"));
            }
        }
    } else {
        // Full Platform Release Bundling via ProjectExporter + real atomic disk writes
        match ProjectExporter::export_project(&config, target) {
            Ok(output) => {
                let size_bytes = output.archive_bytes.len();
                let target_path = std::path::Path::new(&path);
                let bundle_dir = if path.ends_with('/')
                    || path.ends_with('\\')
                    || target_path.is_dir()
                    || target_path.extension().is_none()
                {
                    target_path.to_path_buf()
                } else {
                    target_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| std::path::Path::new("."))
                        .to_path_buf()
                };

                if let Err(err) = std::fs::create_dir_all(&bundle_dir) {
                    app.export_modal_state.last_export_archive_bytes = 0;
                    app.export_modal_state.last_export_bundle_files.clear();
                    logs.push(format!(
                        "ERROR: Failed to create export directory '{}': {err}",
                        bundle_dir.display()
                    ));
                } else {
                    // Verify archive integrity
                    match FpckArchive::unpack_bytes(&output.archive_bytes) {
                        Ok(unpacked) => {
                            logs.push(format!(
                                "✓ Embedded .fpck archive verified: {size_bytes} bytes ({} entries)",
                                unpacked.len()
                            ));
                        }
                        Err(err) => {
                            logs.push(format!("⚠️ Fpck archive integrity warning: {err}"));
                        }
                    }

                    let mut write_error: Option<String> = None;
                    let mut total_written_bytes: usize = 0;
                    let mut written_files: Vec<String> = Vec::with_capacity(output.bundle_files.len());

                    for (bundle_rel, data) in &output.bundle_files {
                        let rel = std::path::Path::new(bundle_rel);
                        if rel.is_absolute()
                            || rel.components().any(|c| {
                                matches!(
                                    c,
                                    std::path::Component::ParentDir
                                        | std::path::Component::RootDir
                                        | std::path::Component::Prefix(_)
                                )
                            })
                        {
                            write_error = Some(format!(
                                "Refusing unsafe relative bundle path '{bundle_rel}'"
                            ));
                            break;
                        }
                        let dest = bundle_dir.join(rel);
                        let executable = is_executable_bundle_artifact(target, bundle_rel);
                        if let Err(err) =
                            crate::atomic_write_bytes_with_mode(&dest, data, executable)
                        {
                            write_error = Some(format!(
                                "Failed to write bundle file '{}': {err}",
                                dest.display()
                            ));
                            break;
                        }
                        total_written_bytes += data.len();
                        written_files.push(bundle_rel.clone());
                    }

                    if let Some(err) = write_error {
                        app.export_modal_state.last_export_archive_bytes = 0;
                        app.export_modal_state.last_export_bundle_files.clear();
                        logs.push(format!("ERROR: Project export write failed: {err}"));
                    } else {
                        app.export_modal_state.last_export_archive_bytes = size_bytes;
                        app.export_modal_state.last_export_bundle_files = written_files;

                        logs.push(format!("✓ Primary Artifact: '{}'", output.primary_artifact));
                        logs.push(format!(
                            "✓ Wrote {} release bundle files ({total_written_bytes} bytes total):",
                            output.bundle_files.len()
                        ));

                        for (bundle_path, data) in &output.bundle_files {
                            logs.push(format!("  • {} ({} bytes)", bundle_path, data.len()));
                        }

                        logs.push(format!(
                            "✓ Release Bundle for {} written successfully to '{}'",
                            target.display_name(),
                            bundle_dir.display()
                        ));
                        written_summary = format!(
                            "Exported {} release bundle ({} files, {total_written_bytes} bytes) to '{}'",
                            target.display_name(),
                            output.bundle_files.len(),
                            bundle_dir.display()
                        );
                        succeeded = true;
                    }
                }
            }
            Err(err) => {
                app.export_modal_state.last_export_archive_bytes = 0;
                app.export_modal_state.last_export_bundle_files.clear();
                logs.push(format!("ERROR: Project export failed: {err}"));
            }
        }
    }

    if succeeded {
        app.log(crate::tabs::console::LogLevel::Info, written_summary);
    } else {
        let err_line = logs
            .iter()
            .rev()
            .find(|l| l.contains("ERROR") || l.contains("failed"))
            .cloned()
            .unwrap_or_else(|| format!("Export failed for '{path}'"));
        app.log(crate::tabs::console::LogLevel::Warn, err_line);
    }
    app.export_modal_state.export_receipt_logs = logs;
}
