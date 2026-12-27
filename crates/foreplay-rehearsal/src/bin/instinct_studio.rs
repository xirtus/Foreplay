// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Instinct Studio: one-stop batch animation trainer and `.fipack` inspector.
//!
//! ```text
//! cargo run --release -p foreplay-rehearsal --features app --bin instinct-studio
//! ```

use eframe::egui;
use foreplay_motion::pack::{InstinctPack, PackLicense, PackMetadata};
use foreplay_rehearsal::pack::{
    FitStatus, PackConfig, PackOutput, PipelineProgress, RigMode, ScanOptions, ScanResult, Stage,
    default_pack_dir, in_a_repository, scan_and_fit, slugify, train_and_export,
};
use foreplay_rehearsal::rights::Right;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Build,
    Inspect,
}

enum WorkerEvent {
    Progress(PipelineProgress),
    ScanDone(Result<ScanResult, String>),
    TrainDone(Result<PackOutput, String>),
    PickedFolder(Option<PathBuf>),
    PickedPack(Option<PathBuf>),
}

struct InspectState {
    path_input: String,
    loaded_path: Option<PathBuf>,
    file_size: u64,
    checksum: Option<u64>,
    metadata: Option<PackMetadata>,
    error: Option<String>,
}

impl Default for InspectState {
    fn default() -> Self {
        Self {
            path_input: String::new(),
            loaded_path: None,
            file_size: 0,
            checksum: None,
            metadata: None,
            error: None,
        }
    }
}

struct StudioApp {
    tab: Tab,
    folders: Vec<PathBuf>,
    folder_enabled: Vec<bool>,
    folder_input: String,
    include_filter: String,
    exclude_filter: String,
    rig_mode: RigMode,
    aux_bones_input: String,
    tips_input: String,

    scan: Option<ScanResult>,
    selected: Vec<bool>,

    name: String,
    author: String,
    version: String,
    description: String,
    license: PackLicense,
    hidden_width: usize,
    minutes: f32,
    out_dir_input: String,
    out_dir_touched: bool,

    stage: Option<Stage>,
    progress: f32,
    status: String,
    last_loss: Option<f32>,
    error: Option<String>,
    result: Option<PackOutput>,

    busy_scan: bool,
    busy_train: bool,
    cancel: Arc<AtomicBool>,
    rx: Option<mpsc::Receiver<WorkerEvent>>,
    inspect: InspectState,
}

impl Default for StudioApp {
    fn default() -> Self {
        let name = "My Instinct Pack".to_string();
        let out_dir_input = default_pack_dir(&name).to_string_lossy().into_owned();
        Self {
            tab: Tab::Build,
            folders: Vec::new(),
            folder_enabled: Vec::new(),
            folder_input: String::new(),
            include_filter: String::new(),
            exclude_filter: String::new(),
            rig_mode: RigMode::Auto,
            aux_bones_input: String::new(),
            tips_input: String::new(),
            scan: None,
            selected: Vec::new(),
            name,
            author: String::new(),
            version: "1.0.0".into(),
            description: String::new(),
            license: PackLicense::Private,
            hidden_width: 128,
            minutes: 2.0,
            out_dir_input,
            out_dir_touched: false,
            stage: None,
            progress: 0.0,
            status: "Add one or more animation folders (or drag & drop them here) to begin.".into(),
            last_loss: None,
            error: None,
            result: None,
            busy_scan: false,
            busy_train: false,
            cancel: Arc::new(AtomicBool::new(false)),
            rx: None,
            inspect: InspectState::default(),
        }
    }
}

impl StudioApp {
    fn poll_worker(&mut self) {
        let Some(rx) = self.rx.take() else {
            return;
        };
        let mut keep = true;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                WorkerEvent::Progress(p) => {
                    self.stage = Some(p.stage);
                    self.progress = p.fraction;
                    self.status = p.message;
                    if p.loss.is_some() {
                        self.last_loss = p.loss;
                    }
                }
                WorkerEvent::ScanDone(res) => {
                    self.busy_scan = false;
                    keep = false;
                    match res {
                        Ok(scan) => {
                            self.selected = scan.default_selection();
                            self.status = format!(
                                "Scanned {} folder(s): {} clip(s), {} fitted, {} trainable.",
                                scan.folders.len(),
                                scan.clips.len(),
                                scan.ready_count(),
                                scan.trainable_count()
                            );
                            self.stage = Some(Stage::Done);
                            self.progress = 1.0;
                            self.error = None;
                            self.scan = Some(scan);
                        }
                        Err(e) => {
                            self.error = Some(e);
                            self.stage = None;
                            self.progress = 0.0;
                        }
                    }
                }
                WorkerEvent::TrainDone(res) => {
                    self.busy_train = false;
                    keep = false;
                    match res {
                        Ok(out) => {
                            self.status = format!(
                                "Exported {} ({} unique clips, holdout {:.2}°).",
                                out.pack_path.display(),
                                out.manifest.unique_clip_count,
                                out.manifest.holdout_err_deg
                            );
                            self.stage = Some(Stage::Done);
                            self.progress = 1.0;
                            self.error = None;
                            self.result = Some(out);
                        }
                        Err(e) => {
                            self.error = Some(e);
                            self.stage = None;
                        }
                    }
                }
                WorkerEvent::PickedFolder(Some(path)) => {
                    keep = false;
                    self.add_folder(path);
                }
                WorkerEvent::PickedFolder(None) | WorkerEvent::PickedPack(None) => {
                    keep = false;
                }
                WorkerEvent::PickedPack(Some(path)) => {
                    keep = false;
                    self.inspect.path_input = path.to_string_lossy().into_owned();
                    self.load_inspect(&path);
                }
            }
        }
        if keep {
            self.rx = Some(rx);
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in dropped {
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("fipack"))
            {
                self.tab = Tab::Inspect;
                self.inspect.path_input = p.to_string_lossy().into_owned();
                self.load_inspect(&p);
            } else if p.is_dir() {
                self.tab = Tab::Build;
                self.add_folder(p);
            }
        }
    }

    fn add_folder(&mut self, path: PathBuf) {
        if !path.is_dir() {
            self.error = Some(format!("Not a folder: {}", path.display()));
            return;
        }
        if self.folders.iter().any(|f| f == &path) {
            return;
        }
        self.folders.push(path);
        self.folder_enabled.push(true);
        self.error = None;
    }

    fn parse_filters(text: &str) -> Vec<String> {
        text.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }

    fn start_scan(&mut self, ctx: egui::Context) {
        let active: Vec<PathBuf> = self
            .folders
            .iter()
            .zip(&self.folder_enabled)
            .filter(|(_, on)| **on)
            .map(|(p, _)| p.clone())
            .collect();
        if active.is_empty() {
            self.error = Some("Add and enable at least one folder before scanning.".into());
            return;
        }
        let opts = ScanOptions {
            include: Self::parse_filters(&self.include_filter),
            exclude: Self::parse_filters(&self.exclude_filter),
            rig_mode: self.rig_mode,
            aux_bones: Self::parse_filters(&self.aux_bones_input),
            tips: Self::parse_filters(&self.tips_input),
        };
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy_scan = true;
        self.error = None;
        self.result = None;
        self.stage = Some(Stage::Scanning);
        self.progress = 0.05;
        self.status = format!("Scanning {} folder(s)...", active.len());

        thread::spawn(move || {
            let tx_p = tx.clone();
            let ctx_p = ctx.clone();
            let res = scan_and_fit(&active, &opts, move |p| {
                let _ = tx_p.send(WorkerEvent::Progress(p));
                ctx_p.request_repaint();
            });
            let _ = tx.send(WorkerEvent::ScanDone(res));
            ctx.request_repaint();
        });
    }

    fn start_train(&mut self, ctx: egui::Context) {
        let Some(scan) = self.scan.clone() else {
            self.error = Some("Scan folders before training.".into());
            return;
        };
        let out_dir = PathBuf::from(self.out_dir_input.trim());
        if in_a_repository(&out_dir) {
            self.error = Some(format!(
                "{} is inside a git repository. Choose an output directory outside any repo.",
                out_dir.display()
            ));
            return;
        }
        let config = PackConfig {
            name: self.name.trim().to_string(),
            author: self.author.trim().to_string(),
            version: self.version.trim().to_string(),
            description: self.description.trim().to_string(),
            license: self.license,
            out_dir,
            minutes: self.minutes,
            size: self.hidden_width,
            against: None,
            include: Self::parse_filters(&self.include_filter),
            exclude: Self::parse_filters(&self.exclude_filter),
            rig_mode: self.rig_mode,
            aux_bones: Self::parse_filters(&self.aux_bones_input),
            tips: Self::parse_filters(&self.tips_input),
            ..PackConfig::default()
        };
        let selected = self.selected.clone();
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = Arc::clone(&self.cancel);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy_train = true;
        self.error = None;
        self.result = None;
        self.last_loss = None;
        self.stage = Some(Stage::Deduplicating);
        self.progress = 0.02;

        thread::spawn(move || {
            let tx_p = tx.clone();
            let ctx_p = ctx.clone();
            let res = train_and_export(&scan, &selected, &config, Some(&cancel), move |p| {
                let _ = tx_p.send(WorkerEvent::Progress(p));
                ctx_p.request_repaint();
            });
            let _ = tx.send(WorkerEvent::TrainDone(res));
            ctx.request_repaint();
        });
    }

    fn spawn_folder_picker(&mut self, ctx: egui::Context) {
        if self.rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            let picked = pick_folder_native();
            let _ = tx.send(WorkerEvent::PickedFolder(picked));
            ctx.request_repaint();
        });
    }

    fn spawn_pack_picker(&mut self, ctx: egui::Context) {
        if self.rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            let picked = pick_pack_native();
            let _ = tx.send(WorkerEvent::PickedPack(picked));
            ctx.request_repaint();
        });
    }

    fn load_inspect(&mut self, path: &Path) {
        self.inspect.loaded_path = Some(path.to_path_buf());
        self.inspect.checksum = None;
        self.inspect.metadata = None;
        self.inspect.error = None;
        match std::fs::read(path) {
            Ok(bytes) => {
                self.inspect.file_size = bytes.len() as u64;
                match InstinctPack::inspect_bytes(&bytes) {
                    Ok((meta, cs)) => {
                        self.inspect.metadata = Some(meta);
                        self.inspect.checksum = Some(cs);
                    }
                    Err(e) => {
                        self.inspect.error = Some(e.to_string());
                    }
                }
            }
            Err(e) => {
                self.inspect.file_size = 0;
                self.inspect.error = Some(e.to_string());
            }
        }
    }

    fn set_folder_selection(&mut self, folder_idx: usize, checked: bool) {
        let Some(scan) = &self.scan else {
            return;
        };
        if folder_idx >= scan.folders.len() {
            return;
        }
        for (i, clip) in scan.clips.iter().enumerate() {
            if clip.full_path.starts_with(&scan.folders[folder_idx]) && clip.fit_status == FitStatus::Ready {
                if let Some(slot) = self.selected.get_mut(i) {
                    *slot = checked && clip.right > Right::Study;
                }
            }
        }
    }

    fn ui_build(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy = self.busy_scan || self.busy_train;

        // Step 1: Folders & Filters
        ui.group(|ui| {
            ui.heading("1. Load Animation Folders");
            ui.horizontal(|ui| {
                ui.label("Folder path:");
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.folder_input)
                        .desired_width(380.0)
                        .hint_text("/path/to/animations (or drag & drop folder)"),
                );
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.add_enabled(!busy, egui::Button::new("Add")).clicked() || enter {
                    let p = PathBuf::from(self.folder_input.trim());
                    if !self.folder_input.trim().is_empty() {
                        self.add_folder(p);
                        self.folder_input.clear();
                    }
                }
                if ui.add_enabled(!busy, egui::Button::new("Browse...")).clicked() {
                    self.spawn_folder_picker(ctx.clone());
                }
            });

            if !self.folders.is_empty() {
                let mut remove_idx = None;
                for i in 0..self.folders.len() {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.folder_enabled[i], "");
                        ui.monospace(self.folders[i].display().to_string());
                        if ui.small_button("All").clicked() {
                            self.set_folder_selection(i, true);
                        }
                        if ui.small_button("None").clicked() {
                            self.set_folder_selection(i, false);
                        }
                        if ui.add_enabled(!busy, egui::Button::new("Remove").small()).clicked() {
                            remove_idx = Some(i);
                        }
                    });
                }
                if let Some(i) = remove_idx {
                    self.folders.remove(i);
                    self.folder_enabled.remove(i);
                }
            }

            ui.horizontal(|ui| {
                ui.label("Include:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.include_filter)
                        .desired_width(140.0)
                        .hint_text("walk, run"),
                );
                ui.label("Exclude:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.exclude_filter)
                        .desired_width(140.0)
                        .hint_text("injured, test"),
                );
                ui.label("Rig:");
                ui.selectable_value(&mut self.rig_mode, RigMode::Auto, "Auto");
                ui.selectable_value(&mut self.rig_mode, RigMode::Humanoid, "Humanoid");
                ui.selectable_value(&mut self.rig_mode, RigMode::Universal, "Universal");
                if ui
                    .add_enabled(!busy && !self.folders.is_empty(), egui::Button::new("Scan Folders"))
                    .clicked()
                {
                    self.start_scan(ctx.clone());
                }
            });
            ui.horizontal(|ui| {
                ui.label("Aux bones:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.aux_bones_input)
                        .desired_width(190.0)
                        .hint_text("optional force-include CSV"),
                );
                ui.label("Tips override:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.tips_input)
                        .desired_width(190.0)
                        .hint_text("universal end-effectors CSV"),
                );
            });
        });

        ui.add_space(6.0);

        // Clip table
        if let Some(scan) = &self.scan {
            let sel_count = scan
                .clips
                .iter()
                .enumerate()
                .filter(|(i, c)| self.selected.get(*i).copied().unwrap_or(false) && c.is_trainable())
                .count();
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!(
                        "Clips: {} total | {} ready | {} trainable | {} selected | Rig: {}",
                        scan.clips.len(),
                        scan.ready_count(),
                        scan.trainable_count(),
                        sel_count,
                        if scan.universal_specs.len() > 1 {
                            format!("Multi-bus ({} universal)", scan.universal_specs.len())
                        } else if let Some(ref spec) = scan.universal_spec {
                            format!(
                                "{} ({} tips, {} ch)",
                                spec.schema.namespace,
                                spec.schema.tips.len(),
                                spec.schema.channels.len()
                            )
                        } else if !scan.aux_channel_names.is_empty() {
                            format!("Humanoid + {} aux/anatomy bones", scan.aux_channel_names.len())
                        } else {
                            "Humanoid".into()
                        }
                    ));
                    if ui.small_button("Select All Trainable").clicked() {
                        for (i, c) in scan.clips.iter().enumerate() {
                            if let Some(s) = self.selected.get_mut(i) {
                                *s = c.is_trainable();
                            }
                        }
                    }
                    if ui.small_button("Clear Selection").clicked() {
                        self.selected.fill(false);
                    }
                });
                egui::ScrollArea::vertical()
                    .max_height(210.0)
                    .show(ui, |ui| {
                        egui::Grid::new("clips_grid")
                            .striped(true)
                            .num_columns(6)
                            .show(ui, |ui| {
                                ui.strong("Use");
                                ui.strong("Move");
                                ui.strong("Duration");
                                ui.strong("Frames");
                                ui.strong("Rights");
                                ui.strong("Skeleton Status");
                                ui.end_row();
                                for (i, clip) in scan.clips.iter().enumerate() {
                                    let trainable = clip.is_trainable();
                                    let slot = self.selected.get_mut(i);
                                    if let Some(checked) = slot {
                                        ui.add_enabled(trainable && !busy, egui::Checkbox::without_text(checked));
                                    } else {
                                        ui.label("-");
                                    }
                                    ui.label(&clip.name);
                                    ui.label(format!("{:.1} s", clip.duration_s));
                                    ui.label(format!("{}", clip.frame_count));
                                    let (right_text, right_color) = match clip.right {
                                        Right::Open => ("Open", egui::Color32::from_rgb(90, 210, 120)),
                                        Right::Private => ("Private", egui::Color32::from_rgb(240, 185, 75)),
                                        Right::Study => ("Study", egui::Color32::from_rgb(160, 165, 180)),
                                    };
                                    ui.colored_label(right_color, right_text);
                                    match &clip.fit_status {
                                        FitStatus::Ready => {
                                            ui.label(format!("Ready ({:.1} cm)", clip.fit_off_cm));
                                        }
                                        FitStatus::Skipped(reason) => {
                                            ui.colored_label(egui::Color32::from_rgb(230, 110, 100), format!("Skipped: {reason}"));
                                        }
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            });
            ui.add_space(6.0);
        }

        // Step 2: Pack Settings
        let out_in_repo = in_a_repository(Path::new(self.out_dir_input.trim()));
        ui.group(|ui| {
            ui.heading("2. Pack Settings");
            egui::Grid::new("pack_settings_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Name:");
                    if ui
                        .add(egui::TextEdit::singleline(&mut self.name).desired_width(300.0))
                        .changed()
                        && !self.out_dir_touched
                    {
                        self.out_dir_input = default_pack_dir(&self.name).to_string_lossy().into_owned();
                    }
                    ui.end_row();

                    ui.label("Author:");
                    ui.add(egui::TextEdit::singleline(&mut self.author).desired_width(300.0));
                    ui.end_row();

                    ui.label("Version:");
                    ui.add(egui::TextEdit::singleline(&mut self.version).desired_width(120.0));
                    ui.end_row();

                    ui.label("Description:");
                    ui.add(egui::TextEdit::singleline(&mut self.description).desired_width(420.0));
                    ui.end_row();

                    ui.label("License:");
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.license, PackLicense::Private, "Private (do not redistribute)");
                        ui.radio_value(&mut self.license, PackLicense::Open, "Open (shareable only if all sources are open)");
                    });
                    ui.end_row();

                    ui.label("Hidden Width:");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.hidden_width, 128, "128 (compact)");
                        ui.selectable_value(&mut self.hidden_width, 256, "256 (large)");
                    });
                    ui.end_row();

                    ui.label("Training Minutes:");
                    ui.add(egui::Slider::new(&mut self.minutes, 0.25..=15.0).suffix(" min"));
                    ui.end_row();

                    ui.label("Output Dir:");
                    ui.horizontal(|ui| {
                        if ui
                            .add(egui::TextEdit::singleline(&mut self.out_dir_input).desired_width(380.0))
                            .changed()
                        {
                            self.out_dir_touched = true;
                        }
                        if ui.small_button("Reset").clicked() {
                            self.out_dir_touched = false;
                            self.out_dir_input = default_pack_dir(&self.name).to_string_lossy().into_owned();
                        }
                        ui.monospace(format!("{}.fipack", slugify(&self.name)));
                    });
                    ui.end_row();
                });

            if out_in_repo {
                ui.colored_label(
                    egui::Color32::from_rgb(245, 110, 95),
                    "Output directory is inside a git repository — choose a folder outside any repo!",
                );
            }
        });

        ui.add_space(6.0);

        // Step 3: Train & Export
        ui.group(|ui| {
            ui.heading("3. Train & Export .fipack");
            ui.horizontal(|ui| {
                let can_train = !busy && self.scan.is_some() && !self.name.trim().is_empty() && !out_in_repo;
                if ui
                    .add_enabled(can_train, egui::Button::new("Train & Export .fipack"))
                    .clicked()
                {
                    self.start_train(ctx.clone());
                }
                if self.busy_train && ui.button("Cancel").clicked() {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                if let Some(stage) = self.stage {
                    ui.strong(format!("[{}]", stage.label()));
                }
                if let Some(loss) = self.last_loss {
                    ui.label(format!("loss: {loss:.4}"));
                }
            });

            if busy || self.stage.is_some() {
                ui.add(
                    egui::ProgressBar::new(self.progress.clamp(0.0, 1.0))
                        .text(&self.status)
                        .animate(busy),
                );
            } else {
                ui.label(&self.status);
            }

            if let Some(err) = &self.error {
                ui.colored_label(egui::Color32::from_rgb(245, 100, 95), err);
            }

            if let Some(out) = &self.result {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.strong(format!("Exported: {}", out.pack_path.display()));
                    if ui.button("Reveal Output").clicked() {
                        reveal_in_file_manager(&out.pack_path);
                    }
                });
                ui.label(format!("Rig mode: {}", out.pack.metadata().rig_summary()));
                if out.manifest.universal_channel_count > 0 {
                    ui.label(format!(
                        "Universal holdout error: {:.2}° avg ({} tips, {} channels)",
                        out.manifest.universal_holdout_err_deg,
                        out.manifest.universal_tip_count,
                        out.manifest.universal_channel_count
                    ));
                } else {
                    ui.label(format!(
                        "Holdout error: {:.2}° avg | elbows {:.1} cm (baseline {:.1}) | knees {:.1} cm | shoulders {:.1} cm",
                        out.manifest.holdout_err_deg,
                        out.manifest.holdout_elbows_cm,
                        out.manifest.baseline_elbows_cm,
                        out.manifest.holdout_knees_cm,
                        out.manifest.holdout_shoulders_cm
                    ));
                    if out.manifest.aux_channel_count > 0 {
                        ui.label(format!(
                            "Aux holdout error: {:.2}° ({} extra bones)",
                            out.manifest.aux_holdout_err_deg,
                            out.manifest.aux_channel_count
                        ));
                    }
                }
                let share_color = if out.manifest.shareable {
                    egui::Color32::from_rgb(90, 210, 120)
                } else {
                    egui::Color32::from_rgb(240, 185, 75)
                };
                ui.colored_label(
                    share_color,
                    format!(
                        "Shareable: {} | License: {} | {} unique clips ({} train / {} holdout), {} frames",
                        out.manifest.shareable,
                        out.manifest.license,
                        out.manifest.unique_clip_count,
                        out.manifest.train_clip_count,
                        out.manifest.holdout_clip_count,
                        out.manifest.frame_count
                    ),
                );
                for w in &out.manifest.warnings {
                    ui.colored_label(egui::Color32::from_rgb(245, 185, 75), format!("Warning: {w}"));
                }
            }
        });
    }

    fn ui_inspect(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.group(|ui| {
            ui.heading("Inspect .fipack");
            ui.horizontal(|ui| {
                ui.label("Pack path:");
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.inspect.path_input)
                        .desired_width(420.0)
                        .hint_text("/path/to/pack.fipack (or drag & drop)"),
                );
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Inspect").clicked() || enter {
                    let p = PathBuf::from(self.inspect.path_input.trim());
                    if !self.inspect.path_input.trim().is_empty() {
                        self.load_inspect(&p);
                    }
                }
                if ui.button("Browse...").clicked() {
                    self.spawn_pack_picker(ctx.clone());
                }
            });
        });

        ui.add_space(6.0);

        if let Some(err) = &self.inspect.error {
            ui.colored_label(egui::Color32::from_rgb(245, 100, 95), format!("Checksum / Read: BAD — {err}"));
        }

        if let Some(meta) = &self.inspect.metadata {
            ui.group(|ui| {
                if let Some(cs) = self.inspect.checksum {
                    ui.colored_label(
                        egui::Color32::from_rgb(90, 210, 120),
                        format!("Integrity: OK (FNV-1a64 {cs:016x}, {} bytes)", self.inspect.file_size),
                    );
                }
                egui::Grid::new("inspect_grid")
                    .num_columns(2)
                    .spacing([16.0, 5.0])
                    .show(ui, |ui| {
                        ui.strong("Name:");
                        ui.label(&meta.name);
                        ui.end_row();
                        ui.strong("Author:");
                        ui.label(&meta.author);
                        ui.end_row();
                        ui.strong("Version:");
                        ui.label(&meta.version);
                        ui.end_row();
                        ui.strong("Description:");
                        ui.label(&meta.description);
                        ui.end_row();
                        ui.strong("Created UTC:");
                        ui.label(&meta.created_utc);
                        ui.end_row();
                        ui.strong("License:");
                        ui.label(&meta.license);
                        ui.end_row();
                        ui.strong("Shareable:");
                        let c = if meta.shareable {
                            egui::Color32::from_rgb(90, 210, 120)
                        } else {
                            egui::Color32::from_rgb(240, 185, 75)
                        };
                        ui.colored_label(c, if meta.shareable { "Yes (open)" } else { "No (private)" });
                        ui.end_row();
                        ui.strong("Clips / Frames:");
                        ui.label(format!("{} clips, {} frames", meta.clip_count, meta.frame_count));
                        ui.end_row();
                        ui.strong("Hidden Width:");
                        ui.label(format!("{}", meta.hidden_width));
                        ui.end_row();
                        ui.strong("Holdout Error:");
                        ui.label(format!("{:.2} deg", meta.holdout_err_deg));
                        ui.end_row();
                        ui.strong("Rig Mode:");
                        ui.label(meta.rig_summary());
                        ui.end_row();
                        if meta.aux_channel_count > 0 {
                            ui.strong("Aux Error:");
                            ui.label(format!(
                                "{:.2} deg ({} channels)",
                                meta.aux_holdout_err_deg, meta.aux_channel_count
                            ));
                            ui.end_row();
                        }
                        if meta.universal_channel_count > 0 {
                            ui.strong("Universal Error:");
                            ui.label(format!(
                                "{:.2} deg ({} tips, {} channels)",
                                meta.universal_holdout_err_deg,
                                meta.universal_tip_count,
                                meta.universal_channel_count
                            ));
                            ui.end_row();
                        }
                    });
                if !meta.buses.is_empty() {
                    ui.separator();
                    ui.strong(format!("Isolated Rig Buses ({}):", meta.buses.len()));
                    for b in &meta.buses {
                        ui.monospace(format!(
                            "{} [class={}, schema={:016x}, tips={}, ch={}, err={:.2} deg]",
                            b.namespace,
                            b.rig_class,
                            b.schema_hash,
                            b.tip_count,
                            b.channel_count,
                            b.holdout_err_deg
                        ));
                    }
                } else {
                    if !meta.aux_channels.is_empty() {
                        ui.separator();
                        ui.strong(format!("Aux Channels ({}):", meta.aux_channels.len()));
                        ui.monospace(meta.aux_channels.join(", "));
                    }
                    if !meta.universal_tips.is_empty() {
                        ui.separator();
                        ui.strong(format!("Universal Tips ({}):", meta.universal_tips.len()));
                        ui.monospace(meta.universal_tips.join(", "));
                    }
                }
                ui.separator();
                ui.strong(format!("Sources ({}):", meta.sources.len()));
                egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                    for s in &meta.sources {
                        ui.monospace(s);
                    }
                });
            });
        }
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.handle_dropped_files(&ctx);

        egui::Panel::top("instinct_studio_top").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Instinct Studio");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Build, "Build Pack");
                ui.selectable_value(&mut self.tab, Tab::Inspect, "Inspect .fipack");
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                Tab::Build => self.ui_build(ui, &ctx),
                Tab::Inspect => self.ui_inspect(ui, &ctx),
            });
        });
    }
}

fn reveal_in_file_manager(path: &Path) {
    let target = if path.is_file() {
        path.parent().unwrap_or(path)
    } else {
        path
    };
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(target).spawn();
    #[cfg(target_os = "linux")]
    let _ = Command::new("xdg-open").arg(target).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer").arg(target).spawn();
}

fn pick_folder_native() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("osascript")
            .args(["-e", "POSIX path of (choose folder with prompt \"Select Animation Folder\")"])
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!s.is_empty()).then(|| PathBuf::from(s));
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let out = Command::new("zenity")
            .args(["--file-selection", "--directory"])
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!s.is_empty()).then(|| PathBuf::from(s));
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

fn pick_pack_native() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("osascript")
            .args(["-e", "POSIX path of (choose file with prompt \"Select .fipack file\")"])
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!s.is_empty()).then(|| PathBuf::from(s));
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let out = Command::new("zenity")
            .args(["--file-selection", "--file-filter=*.fipack"])
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!s.is_empty()).then(|| PathBuf::from(s));
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

fn main() -> eframe::Result {
    let mut app = StudioApp::default();
    if let Some(arg) = std::env::args().nth(1) {
        let p = PathBuf::from(arg);
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("fipack"))
        {
            app.tab = Tab::Inspect;
            app.inspect.path_input = p.to_string_lossy().into_owned();
            app.load_inspect(&p);
        } else if p.is_dir() {
            app.add_folder(p);
        }
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1024.0, 760.0]),
        ..eframe::NativeOptions::default()
    };
    eframe::run_native(
        "Instinct Studio",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(app))
        }),
    )
}
