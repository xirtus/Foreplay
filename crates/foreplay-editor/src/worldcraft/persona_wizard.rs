//! The native wizard uses the same portable review file as the provider CLI.

use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, Receiver, TryRecvError};

use super_persona::{
    CharacterSourceOrigin, CharacterSourceProvenance,
    wizard::{PersonaWizard, Review, Stage, WizardError},
};

#[cfg(not(target_arch = "wasm32"))]
mod provider_panel;

const STAGES: [(Stage, &str); 8] = [
    (Stage::Front, "Front reference"),
    (Stage::Profile, "Profile reference"),
    (Stage::Preview, "Image preview"),
    (Stage::Body, "Body"),
    (Stage::Face, "Head"),
    (Stage::Hair, "Hair"),
    (Stage::Outfit, "Outfit"),
    (Stage::Assembly, "Final assembly"),
];

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct FaceFitJob {
    project: PathBuf,
    result: Receiver<Result<PersonaWizard, WizardError>>,
}

#[derive(Debug, Default)]
pub(super) struct WizardPanel {
    pub(super) open: bool,
    path: String,
    title: String,
    current: Option<(PathBuf, PersonaWizard)>,
    stage: Option<Stage>,
    source: String,
    fit: String,
    #[cfg(not(target_arch = "wasm32"))]
    fit_job: Option<FaceFitJob>,
    output: String,
    published: Option<PathBuf>,
    status: Option<Result<String, String>>,
    #[cfg(not(target_arch = "wasm32"))]
    providers: provider_panel::ProviderPanel,
}

#[cfg(test)]
mod tests {
    use super::*;
    use super_persona::CharacterDocument;

    pub(super) fn click(
        ctx: &egui::Context,
        panel: &mut WizardPanel,
        label: &str,
    ) -> Option<PathBuf> {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let mut placed = None;
        let mut frame = |events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(rect),
                    events,
                    ..Default::default()
                },
                |_| {
                    placed = panel.draw(ctx).or(placed.take());
                },
            );
            output.textures_delta.clear();
            output
        };
        let mut position = None;
        for _ in 0..4 {
            if let Some(update) = frame(vec![]).platform_output.accesskit_update {
                position = update
                    .nodes
                    .iter()
                    .filter(|(_, node)| node.label() == Some(label))
                    .find_map(|(_, node)| node.bounds())
                    .map(|bounds| {
                        egui::pos2(
                            (bounds.x0 + bounds.x1) as f32 * 0.5,
                            (bounds.y0 + bounds.y1) as f32 * 0.5,
                        )
                    });
            }
            if position.is_some() {
                break;
            }
        }
        let pos = position.unwrap_or_else(|| panic!("Missing wizard control {label}"));
        frame(vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            frame(vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            }]);
        }
        placed
    }

    #[test]
    #[ignore = "uses a local MHR reference and fitted assembly fixture"]
    fn native_wizard_reviews_and_publishes_the_fitted_mhr_study() {
        let folder = PathBuf::from(std::env::var_os("PERSONA_OFFLINE_WIZARD_STUDY").unwrap());
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let wizard_path = folder.join("Offline Study.wizard.json");
        let mut panel = WizardPanel {
            open: true,
            path: wizard_path.to_string_lossy().into_owned(),
            title: "Offline MHR Study".into(),
            output: "Fitted MHR.persona.json".into(),
            ..Default::default()
        };
        click(&ctx, &mut panel, "Create wizard");
        assert!(wizard_path.is_file());
        for (stage, input, label) in [
            (Stage::Front, "references/Front.png", "Front reference"),
            (
                Stage::Profile,
                "references/Profile.png",
                "Profile reference",
            ),
            (Stage::Preview, "references/Assembly.png", "Image preview"),
            (Stage::Body, "assets/MHR with training shorts.glb", "Body"),
            (Stage::Face, "assets/MHR with training shorts.glb", "Head"),
            (Stage::Hair, "assets/Cropped hair.glb", "Hair"),
            (Stage::Outfit, "assets/Training shorts.glb", "Outfit"),
            (
                Stage::Assembly,
                "assets/MHR wizard assembly.glb",
                "Final assembly",
            ),
        ] {
            click(&ctx, &mut panel, label);
            panel.source = input.into();
            click(&ctx, &mut panel, "Add candidate");
            if stage != Stage::Assembly {
                click(&ctx, &mut panel, "Approve");
            }
            let wizard = PersonaWizard::open(&wizard_path).unwrap();
            assert_eq!(wizard.stages[&stage].relative_path, input);
            if stage != Stage::Assembly {
                assert_eq!(wizard.stages[&stage].review, Review::Approved);
            }
        }
        panel.fit = "references/Face Fit.json".into();
        click(&ctx, &mut panel, "Attach face fit");
        let attached = PersonaWizard::open(&wizard_path).unwrap();
        assert_eq!(attached.face_fit.as_ref().unwrap().review, Review::Pending);
        click(&ctx, &mut panel, "Approve");
        assert!(
            matches!(panel.status.as_ref(), Some(Err(text)) if text.contains("review the fitted controls"))
        );
        click(&ctx, &mut panel, "Approve face fit");
        click(&ctx, &mut panel, "Approve");
        let approved = PersonaWizard::open(&wizard_path).unwrap();
        assert_eq!(approved.face_fit.as_ref().unwrap().review, Review::Approved);
        assert_eq!(approved.stages[&Stage::Assembly].review, Review::Approved);
        click(&ctx, &mut panel, "Publish character");
        let path = folder.join("Fitted MHR.persona.json");
        let document = CharacterDocument::open(&path)
            .unwrap_or_else(|error| panic!("{error}; wizard status {:?}", panel.status));
        assert_eq!(
            document.source().sha256,
            approved.stages[&Stage::Assembly].sha256
        );
        assert_eq!(document.controls().len(), 5);
        assert!(
            document
                .controls()
                .get("face/mhr_head_01")
                .is_some_and(|&weight| weight > 0.5)
        );
        assert_eq!(click(&ctx, &mut panel, "Place in scene"), Some(path));
        println!(
            "Published wizard revision {} with {} approved inputs and {} live face controls",
            approved.revision,
            approved.stages.len(),
            document.controls().len()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "uses the local registered HSRD camera fixture"]
    fn native_wizard_generates_and_reviews_registered_photo_fit() {
        use std::{
            fs,
            time::{Duration, Instant},
        };

        let folder = PathBuf::from(std::env::var_os("PERSONA_REGISTERED_PHOTO_STUDY").unwrap());
        let wizard_path = folder.join("Camera QA.wizard.json");
        let original = PersonaWizard::open(&wizard_path).unwrap();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut panel = WizardPanel {
            open: true,
            path: wizard_path.to_string_lossy().into_owned(),
            stage: Some(Stage::Assembly),
            fit: "references/Registered Landmarks.json".into(),
            output: "Fitted HSRD QA.persona.json".into(),
            ..Default::default()
        };
        click(&ctx, &mut panel, "Open wizard");
        assert!(matches!(
            PersonaWizard::generate_face_fit(
                &wizard_path,
                original.revision - 1,
                &folder.join(&panel.fit)
            ),
            Err(WizardError::Conflict { .. })
        ));
        click(&ctx, &mut panel, "Fit calibrated landmarks");
        assert!(panel.fit_job.is_some());
        let deadline = Instant::now() + Duration::from_secs(15);
        while panel.fit_job.is_some() && Instant::now() < deadline {
            panel.poll_face_fit();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(panel.fit_job.is_none(), "fit did not complete");
        let generated = PersonaWizard::open(&wizard_path).unwrap();
        let fit = generated.face_fit.as_ref().unwrap();
        assert_eq!(
            generated.revision,
            original.revision + 1,
            "{:?}",
            panel.status
        );
        assert_eq!(fit.review, Review::Pending);
        assert_eq!(fit.authored_prior_pixels, Some(16.0));
        assert_eq!(fit.controls_at_bounds, Some(0));
        assert_eq!(
            fit.holdout
                .values()
                .map(|metric| metric.samples)
                .sum::<usize>(),
            7
        );
        assert!(
            fit.holdout
                .values()
                .all(|metric| metric.fitted_rms_pixels < metric.baseline_rms_pixels)
        );
        let read = |file| -> serde_json::Value {
            serde_json::from_slice(&fs::read(folder.join(file)).unwrap()).unwrap()
        };
        let actual = read(fit.relative_path.as_str());
        let expected = read("references/Registered Expected Proposal.json");
        for key in ["source_sha256", "reference_sha256", "rejected_marks"] {
            assert_eq!(actual[key], expected[key]);
        }
        let actual_controls = actual["controls"].as_object().unwrap();
        let expected_controls = expected["controls"].as_object().unwrap();
        assert_eq!(actual_controls.len(), expected_controls.len());
        for (control, expected) in expected_controls {
            let error = actual_controls[control].as_f64().unwrap() - expected.as_f64().unwrap();
            assert!(error.abs() < 1e-9, "{control} differed by {error}");
        }
        for (view, metric) in &fit.holdout {
            let expected = &expected["views"][view]["holdout"];
            assert_eq!(
                metric.samples,
                expected["samples"].as_u64().unwrap() as usize
            );
            assert!(
                (metric.baseline_rms_pixels - expected["baseline_rms_pixels"].as_f64().unwrap())
                    .abs()
                    < 1e-9
            );
            assert!(
                (metric.fitted_rms_pixels - expected["fitted_rms_pixels"].as_f64().unwrap()).abs()
                    < 1e-9
            );
        }

        click(&ctx, &mut panel, "Approve");
        assert!(
            matches!(panel.status.as_ref(), Some(Err(error)) if error.contains("review the fitted controls"))
        );
        click(&ctx, &mut panel, "Approve face fit");
        click(&ctx, &mut panel, "Approve");
        let reviewed = PersonaWizard::open(&wizard_path).unwrap();
        let repeated = PersonaWizard::generate_face_fit(
            &wizard_path,
            reviewed.revision,
            &folder.join(&panel.fit),
        )
        .unwrap();
        assert_eq!(reviewed, repeated);
        click(&ctx, &mut panel, "Publish character");
        let document_path = folder.join(&panel.output);
        let document = CharacterDocument::open(&document_path).unwrap();
        assert_eq!(document.controls().len(), 8);
        assert_eq!(
            document.source().sha256,
            original.stages[&Stage::Assembly].sha256
        );
        assert_eq!(
            click(&ctx, &mut panel, "Place in scene"),
            Some(document_path)
        );
        println!(
            "Native Wizard generated, reviewed, and placed eight registered real-photo controls"
        );
    }
}

impl WizardPanel {
    pub(super) fn set_status(&mut self, result: Result<String, String>) {
        self.status = Some(result);
    }

    fn set_project(&mut self, path: PathBuf, result: Result<PersonaWizard, WizardError>) {
        match result {
            Ok(wizard) => {
                self.current = Some((path, wizard));
                self.status = None;
            }
            Err(error) => self.status = Some(Err(error.to_string())),
        }
    }

    pub(super) fn draw(&mut self, ctx: &egui::Context) -> Option<PathBuf> {
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_face_fit();
        if !self.open {
            return None;
        }
        let mut open = true;
        let mut placement = None;
        egui::Window::new("Character Wizard")
            .open(&mut open)
            .default_width(500.0)
            .default_height(650.0)
            .vscroll(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.path)
                        .hint_text("Wizard project path (.wizard.json)")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    if ui.button("Open wizard").clicked() {
                        let path = PathBuf::from(self.path.trim());
                        let loaded = PersonaWizard::open(&path);
                        self.published = None;
                        self.current = None;
                        self.set_project(path, loaded);
                    }
                    ui.add(egui::TextEdit::singleline(&mut self.title).hint_text("Character name"));
                    if ui.button("Create wizard").clicked() {
                        let path = PathBuf::from(self.path.trim());
                        let result = PersonaWizard::create(&path, self.title.trim());
                        self.published = None;
                        self.current = None;
                        self.set_project(path, result);
                    }
                });
                if let Some((path, project)) = self.current.clone() {
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(updated) = self.providers.draw(ui, &path, &project) {
                        self.set_project(path.clone(), Ok(updated));
                    }
                    let chosen = self.stage.get_or_insert(Stage::Front);
                    ui.separator();
                    ui.strong(&project.title);
                    ui.horizontal_wrapped(|ui| {
                        for (stage, label) in STAGES {
                            let caption = match project.stages.get(&stage).map(|value| value.review)
                            {
                                Some(Review::Approved) => format!("{label} ✓"),
                                Some(Review::Pending) => format!("{label} · Review"),
                                Some(Review::ChangesRequested) => format!("{label} · Revise"),
                                None => label.to_owned(),
                            };
                            ui.selectable_value(chosen, stage, caption);
                        }
                    });
                    let stage = *chosen;
                    let candidate = project.stages.get(&stage);
                    if let Some(candidate) = candidate {
                        ui.label(&candidate.relative_path);
                        ui.label(&candidate.provenance.label);
                        ui.horizontal(|ui| {
                            for (label, review) in [
                                ("Approve", Review::Approved),
                                ("Request changes", Review::ChangesRequested),
                            ] {
                                if ui.button(label).clicked() {
                                    let result = PersonaWizard::review(
                                        &path,
                                        project.revision,
                                        stage,
                                        review,
                                    );
                                    self.set_project(path.clone(), result);
                                }
                            }
                            if ui.button("Remove candidate").clicked() {
                                let result = PersonaWizard::clear(&path, project.revision, stage);
                                self.set_project(path.clone(), result);
                            }
                        });
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.source)
                            .hint_text("Candidate file in the wizard folder")
                            .desired_width(f32::INFINITY),
                    );
                    if ui.button("Add candidate").clicked() {
                        let source = path.with_file_name(Path::new(self.source.trim()));
                        let label = source
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("Local candidate");
                        let result = PersonaWizard::record_local(
                            &path,
                            project.revision,
                            stage,
                            &source,
                            CharacterSourceProvenance {
                                origin: CharacterSourceOrigin::Local,
                                label: label.into(),
                            },
                        );
                        self.set_project(path.clone(), result);
                    }
                    if matches!(stage, Stage::Face | Stage::Assembly) {
                        self.draw_face_fit(ui, &path, &project);
                    }
                    ui.separator();
                    ui.add(
                        egui::TextEdit::singleline(&mut self.output)
                            .hint_text("New character document path (.persona.json)")
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("Publish character").clicked() {
                            let output = path.with_file_name(Path::new(self.output.trim()));
                            match PersonaWizard::publish(&path, project.revision, &output) {
                                Ok(_) => {
                                    self.status =
                                        Some(Ok(format!("Published {}.", output.display())));
                                    self.published = Some(output);
                                }
                                Err(error) => self.status = Some(Err(error.to_string())),
                            }
                        }
                        if let Some(path) = &self.published
                            && ui.button("Place in scene").clicked()
                        {
                            placement = Some(path.clone());
                        }
                    });
                }
                if let Some(status) = &self.status {
                    match status {
                        Ok(message) => {
                            ui.label(message);
                        }
                        Err(message) => {
                            ui.colored_label(ui.visuals().error_fg_color, message);
                        }
                    }
                }
            });
        self.open = open;
        placement
    }

    fn draw_face_fit(&mut self, ui: &mut egui::Ui, path: &Path, project: &PersonaWizard) {
        ui.separator();
        ui.strong("Calibrated face fit");
        if let Some(fit) = &project.face_fit {
            let review = match fit.review {
                Review::Pending => "Review required",
                Review::Approved => "Approved",
                Review::ChangesRequested => "Changes requested",
            };
            ui.label(format!("{} editable controls · {review}", fit.controls));
            if let Some(prior) = fit.authored_prior_pixels.filter(|&pixels| pixels > 0.0) {
                ui.label(format!("Authored-default prior · {prior} px"));
            }
            if let Some(at_bounds) = fit.controls_at_bounds.filter(|&count| count > 0) {
                ui.label(format!(
                    "{at_bounds} of {} controls at a limit",
                    fit.controls
                ));
            }
            for (key, view) in [("front", "Front"), ("profile", "Profile")] {
                let Some(residual) = fit.holdout.get(key) else {
                    continue;
                };
                let measurement = format!(
                    "{:.2} → {:.2} px ({} landmarks)",
                    residual.baseline_rms_pixels, residual.fitted_rms_pixels, residual.samples,
                );
                if residual.fitted_rms_pixels > residual.baseline_rms_pixels {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!("{view} holdout got worse · {measurement}"),
                    );
                } else {
                    ui.label(format!("{view} held-out RMS · {measurement}"));
                }
                if let Some(count) = fit.rejected_by_view.get(key) {
                    ui.label(format!("{view} excluded {count} unsupported landmarks"));
                }
            }
            ui.horizontal(|ui| {
                for (label, review) in [
                    ("Approve face fit", Review::Approved),
                    ("Request fit changes", Review::ChangesRequested),
                ] {
                    if ui.button(label).clicked() {
                        let result = PersonaWizard::review_face_fit(path, project.revision, review);
                        self.set_project(path.into(), result);
                    }
                }
                if ui.button("Remove face fit").clicked() {
                    let result = PersonaWizard::clear_face_fit(path, project.revision);
                    self.set_project(path.into(), result);
                }
            });
        }
        ui.add(
            egui::TextEdit::singleline(&mut self.fit)
                .hint_text("Calibrated landmarks or proposal JSON in the wizard folder")
                .desired_width(f32::INFINITY),
        );
        ui.horizontal_wrapped(|ui| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ready = !self.fit.trim().is_empty()
                    && self.fit_job.is_none()
                    && project.stages.contains_key(&Stage::Assembly)
                    && [Stage::Front, Stage::Profile].iter().all(|stage| {
                        project
                            .stages
                            .get(stage)
                            .is_some_and(|input| input.review == Review::Approved)
                    });
                if ui
                    .add_enabled(ready, egui::Button::new("Fit calibrated landmarks"))
                    .clicked()
                {
                    self.start_face_fit(ui.ctx(), path, project.revision);
                }
                if self.fit_job.is_some() {
                    ui.spinner();
                }
            }
            if ui.button("Attach face fit").clicked() {
                let file = path.with_file_name(Path::new(self.fit.trim()));
                let result = PersonaWizard::record_face_fit(path, project.revision, &file);
                self.set_project(path.into(), result);
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn start_face_fit(&mut self, ctx: &egui::Context, path: &Path, revision: u64) {
        let project = path.to_path_buf();
        let request = path.with_file_name(Path::new(self.fit.trim()));
        let ctx = ctx.clone();
        let (send, receive) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("Persona face fit".into())
            .spawn(move || {
                let result = PersonaWizard::generate_face_fit(&project, revision, &request);
                let _ = send.send(result);
                ctx.request_repaint();
            });
        match worker {
            Ok(_) => {
                self.fit_job = Some(FaceFitJob {
                    project: path.into(),
                    result: receive,
                });
                self.status = None;
            }
            Err(error) => self.status = Some(Err(error.to_string())),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_face_fit(&mut self) {
        let Some(job) = &self.fit_job else {
            return;
        };
        let result = match job.result.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                Err(WizardError::LandmarkFit("fit worker stopped".into()))
            }
        };
        let path = job.project.clone();
        self.fit_job = None;
        if self
            .current
            .as_ref()
            .is_some_and(|(project, _)| *project == path)
        {
            self.set_project(
                path.clone(),
                result.and_then(|_| PersonaWizard::open(&path)),
            );
        }
    }
}
