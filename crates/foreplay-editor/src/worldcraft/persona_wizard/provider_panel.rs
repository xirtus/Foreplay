//! Native Wizard provider jobs and their explicit paid request review.

use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
};

use foreplay_persona::provider_jobs::{ArtifactFormat, ProviderJobState};
use super_persona::{
    provider_http::{
        Generator, ProviderClient, ProviderHttpError, ProviderHttpReceipt, ProviderJobs,
        ReferenceView,
        nano_banana::{NanoBananaClient, NanoBananaJobs},
    },
    wizard::{PersonaWizard, Review, Stage},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Service {
    #[default]
    Meshy,
    Tripo,
    Nano,
}

impl Service {
    fn name(self) -> &'static str {
        match self {
            Self::Meshy => "Meshy",
            Self::Tripo => "Tripo",
            Self::Nano => "Nano Banana",
        }
    }

    fn default_model(self) -> &'static str {
        match self {
            Self::Meshy => "meshy-7.5",
            Self::Tripo => "v3.1-20260211",
            Self::Nano => "gemini-3.1-flash-image",
        }
    }

    fn operation(self) -> &'static str {
        match self {
            Self::Meshy => "Multi-image to textured GLB · Meshy 7 textures",
            Self::Tripo => "Multiview to textured GLB · PBR",
            Self::Nano => "Reference image generation",
        }
    }

    fn generator(self) -> Option<Generator> {
        match self {
            Self::Meshy => Some(Generator::Meshy),
            Self::Tripo => Some(Generator::Tripo),
            Self::Nano => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Form {
    service: Service,
    job: String,
    model: String,
    prompt: String,
    estimate: String,
    front: bool,
    profile: Option<ReferenceView>,
}

impl Default for Form {
    fn default() -> Self {
        Self {
            service: Service::Meshy,
            job: String::new(),
            model: Service::Meshy.default_model().into(),
            prompt: String::new(),
            estimate: String::new(),
            front: true,
            profile: None,
        }
    }
}

impl Form {
    fn request(&self) -> Vec<u8> {
        let views = self
            .front
            .then_some(ReferenceView::Front)
            .into_iter()
            .chain(self.profile)
            .collect::<Vec<_>>();
        let model = self.model.trim();
        let request = match self.service {
            Service::Meshy => serde_json::json!({
                "ai_model": model, "reference_views": views, "should_texture": true, "texture_model": "meshy-7"
            }),
            Service::Tripo => serde_json::json!({
                "model": model, "reference_views": views, "texture": true, "pbr": true
            }),
            Service::Nano => serde_json::json!({
                "model": model, "reference_views": views, "prompt": self.prompt
            }),
        };
        serde_json::to_vec(&request).expect("provider request is JSON")
    }

    fn has_views(&self) -> bool {
        match self.service {
            Service::Meshy => self.front,
            Service::Tripo => self.front && self.profile.is_some(),
            Service::Nano => self.front || self.profile.is_some(),
        }
    }
}

enum Action {
    Plan {
        request: Vec<u8>,
        estimate: u64,
    },
    Status,
    Approve(String),
    Submit(Vec<u8>),
    Poll,
    Recover {
        request: Vec<u8>,
        remote_task: String,
    },
    Save(PathBuf),
    Attach {
        path: PathBuf,
        stage: Stage,
        revision: u64,
    },
}

#[derive(Debug)]
enum Updated {
    Receipt(ProviderHttpReceipt),
    Attached(PersonaWizard),
}

type Completion = (Result<Updated, String>, Option<ProviderHttpReceipt>);

#[derive(Clone, Copy, Debug, Default)]
struct JobClients {
    #[cfg(test)]
    loopback: Option<std::net::SocketAddr>,
}

impl JobClients {
    fn model(self, generator: Generator) -> Result<ProviderClient, ProviderHttpError> {
        #[cfg(test)]
        if let Some(address) = self.loopback {
            return ProviderClient::loopback_fixture(generator, address);
        }
        ProviderClient::new(generator, &credential(generator.credential_env())?)
    }
}

#[derive(Debug, Default)]
pub(super) struct ProviderPanel {
    project: Option<(PathBuf, String)>,
    form: Form,
    current: Option<ProviderHttpReceipt>,
    planned: Option<(Form, ProviderHttpReceipt)>,
    shown_job: Option<(Service, String)>,
    charge_reviewed: bool,
    remote_task: String,
    output: String,
    output_stage: Option<Stage>,
    status: Option<Result<String, String>>,
    pending: Option<Receiver<Completion>>,
    clients: JobClients,
}

impl ProviderPanel {
    pub(super) fn draw(
        &mut self,
        ui: &mut egui::Ui,
        path: &Path,
        project: &PersonaWizard,
    ) -> Option<PersonaWizard> {
        if self
            .project
            .as_ref()
            .is_none_or(|(current, id)| current != path || id != &project.project_id)
        {
            *self = Self {
                project: Some((path.into(), project.project_id.clone())),
                ..Default::default()
            };
        }
        let attached = self.collect();
        ui.collapsing("Provider generation", |ui| {
            let busy = self.pending.is_some();
            let mut action = None;
            ui.add_enabled_ui(!busy, |ui| {
                self.draw_form(ui, project);
                let have_id = !self.form.job.trim().is_empty();
                let estimate = self.form.estimate.trim().parse::<u64>().ok();
                let can_plan = have_id
                    && self.form.has_views()
                    && estimate.is_some()
                    && (!self.form.front || reviewed(project, Stage::Front))
                    && (self.form.profile.is_none() || reviewed(project, Stage::Profile));
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(can_plan, egui::Button::new("Plan provider request"))
                        .clicked()
                        && let Some(estimate) = estimate
                    {
                        self.planned = None;
                        self.charge_reviewed = false;
                        action = Some(Action::Plan {
                            request: self.form.request(),
                            estimate,
                        });
                    }
                    if ui
                        .add_enabled(have_id, egui::Button::new("Open provider job"))
                        .clicked()
                    {
                        action = Some(Action::Status);
                    }
                });
                if self.shown_job.as_ref().is_some_and(|(service, job)| {
                    *service == self.form.service && job == self.form.job.trim()
                }) {
                    self.draw_receipt(ui, path, project, &mut action);
                }
            });
            if let Some(action) = action {
                self.start(ui.ctx(), path, action);
            }
            if busy {
                ui.spinner();
                ui.label("Working on provider job");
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
        attached
    }

    fn draw_form(&mut self, ui: &mut egui::Ui, project: &PersonaWizard) {
        let old = self.form.clone();
        egui::ComboBox::from_id_salt("wizard-provider")
            .selected_text(self.form.service.name())
            .show_ui(ui, |ui| {
                for service in [Service::Meshy, Service::Tripo, Service::Nano] {
                    ui.selectable_value(&mut self.form.service, service, service.name());
                }
            });
        if self.form.service != old.service {
            self.form.model = self.form.service.default_model().into();
            self.form.front = true;
            self.form.estimate.clear();
            self.output.clear();
        }
        let service = self.form.service;
        ui.label(service.operation());
        text_field(ui, "Job ID", &mut self.form.job);
        text_field(ui, "Model", &mut self.form.model);
        ui.horizontal(|ui| {
            let front = reviewed(project, Stage::Front);
            let profile = reviewed(project, Stage::Profile);
            ui.add_enabled(
                front && service == Service::Nano,
                egui::Checkbox::new(&mut self.form.front, "Front"),
            );
            let side = match self.form.profile {
                Some(ReferenceView::Left) => "Left profile",
                Some(ReferenceView::Right) => "Right profile",
                _ => "Profile omitted",
            };
            ui.add_enabled_ui(profile, |ui| {
                egui::ComboBox::from_id_salt("wizard-provider-profile")
                    .selected_text(side)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.form.profile, None, "Profile omitted");
                        ui.selectable_value(
                            &mut self.form.profile,
                            Some(ReferenceView::Left),
                            "Left profile",
                        );
                        ui.selectable_value(
                            &mut self.form.profile,
                            Some(ReferenceView::Right),
                            "Right profile",
                        );
                    });
            });
            if !front || !profile {
                ui.label("Only reviewed references can be sent");
            }
        });
        if service == Service::Tripo && self.form.profile.is_none() {
            ui.label("Tripo requires front and one profile.");
        }
        if service == Service::Nano {
            ui.label("Prompt");
            ui.add(
                egui::TextEdit::multiline(&mut self.form.prompt)
                    .char_limit(8_192)
                    .desired_rows(2),
            );
        }
        text_field(
            ui,
            if service == Service::Nano {
                "Account estimate in US cents"
            } else {
                "Account estimate in credits"
            },
            &mut self.form.estimate,
        );
        if self.form != old {
            self.charge_reviewed = false;
        }
    }

    fn draw_receipt(
        &mut self,
        ui: &mut egui::Ui,
        path: &Path,
        project: &PersonaWizard,
        action: &mut Option<Action>,
    ) {
        let Some(current) = self.current.as_ref() else {
            return;
        };
        let state = current.state.clone();
        let plan = self
            .planned
            .as_ref()
            .filter(|(form, plan)| {
                form == &self.form && plan.review_digest == current.review_digest
            })
            .map(|(_, plan)| plan);
        let references_current = plan.is_some_and(|plan| {
            plan.references.iter().all(|reference| {
                let stage = match reference.view {
                    ReferenceView::Front => Stage::Front,
                    _ => Stage::Profile,
                };
                project.stages.get(&stage).is_some_and(|candidate| {
                    candidate.review == Review::Approved
                        && candidate.sha256 == reference.sha256
                        && candidate.bytes == reference.bytes
                })
            })
        });
        ui.separator();
        let estimate = &current.request.estimate;
        ui.label(format!(
            "{} · {} {} (entered from account)",
            self.form.service.name(),
            estimate.units,
            estimate.unit_name
        ));
        if let Some(plan) = plan {
            if !references_current {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "Reviewed references changed. Plan a new job for new files.",
                );
            }
            if let Some(model) = &plan.model {
                ui.label(format!("Model {model}"));
            }
            if self.form.service == Service::Nano {
                ui.label(format!("Prompt · {}", self.form.prompt));
            }
            for reference in &plan.references {
                let view = match reference.view {
                    ReferenceView::Front => "Front",
                    ReferenceView::Left => "Left profile",
                    ReferenceView::Right => "Right profile",
                };
                ui.label(format!("{view} · {} bytes", reference.bytes));
                ui.add(
                    egui::Label::new(egui::RichText::new(&reference.sha256).monospace())
                        .selectable(true),
                );
            }
            if let Some(tag) = &plan.external_task_id {
                ui.label("Tripo task lookup ID");
                ui.add(egui::Label::new(tag).selectable(true));
            }
        }
        match state {
            ProviderJobState::Draft => {
                if let Some(plan) = plan {
                    ui.label("Submitting sends the reviewed files to the provider and can incur charges.");
                    ui.checkbox(
                        &mut self.charge_reviewed,
                        "I reviewed the charge in my provider account",
                    );
                    if ui
                        .add_enabled(
                            self.charge_reviewed && references_current,
                            egui::Button::new("Approve provider request"),
                        )
                        .clicked()
                    {
                        *action = Some(Action::Approve(plan.review_digest.clone()));
                    }
                } else {
                    ui.label("Plan the exact request to review and approve it.");
                }
            }
            ProviderJobState::Approved => {
                ui.label("Request approved");
                if ui
                    .add_enabled(
                        references_current,
                        egui::Button::new("Submit provider request"),
                    )
                    .clicked()
                {
                    *action = Some(Action::Submit(self.form.request()));
                }
            }
            ProviderJobState::Submitting => {
                ui.label("Submission needs recovery");
                let nano = self.form.service == Service::Nano;
                if !nano {
                    text_field(ui, "Provider task ID", &mut self.remote_task);
                }
                if ui
                    .add_enabled(
                        nano || (plan.is_some() && !self.remote_task.trim().is_empty()),
                        egui::Button::new("Recover provider job"),
                    )
                    .clicked()
                {
                    *action = Some(Action::Recover {
                        request: self.form.request(),
                        remote_task: self.remote_task.trim().into(),
                    });
                }
            }
            ProviderJobState::InProgress { task } => {
                ui.label(format!("Running · {task}"));
                if let Some(seconds) = current.retry_after_seconds {
                    ui.label(format!("Suggested poll interval {seconds}s"));
                }
                if ui.button("Poll provider job").clicked() {
                    *action = Some(Action::Poll);
                }
            }
            ProviderJobState::OutputAvailable { .. }
            | ProviderJobState::Ready { .. }
            | ProviderJobState::ResponseReady { .. } => {
                self.draw_output(ui, path, project, state, action);
            }
            ProviderJobState::Failed { task } => {
                ui.label(format!("Provider reported failure · {task}"));
            }
            ProviderJobState::Cancelled { task } => {
                ui.label(format!("Provider cancelled · {task}"));
            }
        }
    }

    fn draw_output(
        &mut self,
        ui: &mut egui::Ui,
        wizard: &Path,
        project: &PersonaWizard,
        state: ProviderJobState,
        action: &mut Option<Action>,
    ) {
        let image = self.form.service == Service::Nano;
        let format = match &state {
            ProviderJobState::ResponseReady { artifact, .. } => match artifact.format {
                ArtifactFormat::Png => "PNG",
                ArtifactFormat::Jpeg => "JPEG",
                _ => "Image",
            },
            _ => "GLB",
        };
        ui.label(format!("{format} ready to save"));
        text_field(
            ui,
            if image {
                "Image filename in Wizard folder"
            } else {
                "GLB filename in Wizard folder"
            },
            &mut self.output,
        );
        let present = !self.output.trim().is_empty();
        let path = wizard.with_file_name(Path::new(self.output.trim()));
        if ui
            .add_enabled(present, egui::Button::new("Save provider result"))
            .clicked()
        {
            *action = Some(Action::Save(path.clone()));
        }
        let stages: &[Stage] = if image {
            &[Stage::Preview, Stage::Front, Stage::Profile]
        } else {
            &[
                Stage::Body,
                Stage::Face,
                Stage::Hair,
                Stage::Outfit,
                Stage::Assembly,
            ]
        };
        let mut stage = self
            .output_stage
            .filter(|candidate| stages.contains(candidate))
            .unwrap_or(stages[0]);
        egui::ComboBox::from_id_salt("wizard-provider-output-stage")
            .selected_text(stage_label(stage))
            .show_ui(ui, |ui| {
                for &value in stages {
                    ui.selectable_value(&mut stage, value, stage_label(value));
                }
            });
        self.output_stage = Some(stage);
        let ready = matches!(
            state,
            ProviderJobState::Ready { .. } | ProviderJobState::ResponseReady { .. }
        );
        if ui
            .add_enabled(present && ready, egui::Button::new("Add result for review"))
            .clicked()
        {
            *action = Some(Action::Attach {
                path,
                stage,
                revision: project.revision,
            });
        }
    }

    fn start(&mut self, ctx: &egui::Context, path: &Path, action: Action) {
        let form = self.form.clone();
        let path = path.to_owned();
        let (send, receive) = mpsc::sync_channel(1);
        let ctx = ctx.clone();
        let clients = self.clients;
        let worker = std::thread::Builder::new().name("persona-provider-job".into());
        match worker.spawn(move || {
            let result = run(&path, &form, action, clients).map_err(|error| error.to_string());
            let status = if result.is_err() {
                match run(&path, &form, Action::Status, clients) {
                    Ok(Updated::Receipt(receipt)) => Some(receipt),
                    _ => None,
                }
            } else {
                None
            };
            let _ = send.send((result, status));
            ctx.request_repaint();
        }) {
            Ok(_) => {
                let target = (self.form.service, self.form.job.trim().into());
                if self.shown_job.as_ref() != Some(&target) {
                    self.current = None;
                }
                self.shown_job = Some(target);
                self.status = None;
                self.pending = Some(receive);
            }
            Err(error) => self.status = Some(Err(error.to_string())),
        }
    }

    fn collect(&mut self) -> Option<PersonaWizard> {
        let (result, status) = match self.pending.as_ref()?.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => (
                Err("Provider worker stopped. Reopen the job to check its saved state.".into()),
                None,
            ),
        };
        self.pending = None;
        match result {
            Ok(Updated::Receipt(receipt)) => {
                if receipt.model.is_some() {
                    self.planned = Some((self.form.clone(), receipt.clone()));
                }
                self.current = Some(receipt);
            }
            Ok(Updated::Attached(project)) => {
                self.status = Some(Ok("Result added as a candidate for review.".into()));
                return Some(project);
            }
            Err(error) => {
                self.current = status;
                self.status = Some(Err(error));
            }
        }
        None
    }
}

fn reviewed(project: &PersonaWizard, stage: Stage) -> bool {
    project
        .stages
        .get(&stage)
        .is_some_and(|candidate| candidate.review == Review::Approved)
}

fn text_field(ui: &mut egui::Ui, label: &str, value: &mut String) {
    ui.horizontal(|ui| {
        let caption = ui.label(label);
        ui.add(
            egui::TextEdit::singleline(value)
                .desired_width(230.0)
                .char_limit(4096),
        )
        .labelled_by(caption.id);
    });
}

fn stage_label(stage: Stage) -> &'static str {
    super::STAGES
        .iter()
        .find_map(|&(value, label)| (value == stage).then_some(label))
        .unwrap_or("Candidate")
}

fn credential(name: &'static str) -> Result<String, ProviderHttpError> {
    std::env::var(name).map_err(|_| ProviderHttpError::Credential(name))
}

fn run(
    wizard: &Path,
    form: &Form,
    action: Action,
    clients: JobClients,
) -> Result<Updated, ProviderHttpError> {
    let job = form.job.trim();
    let receipt = if let Some(generator) = form.service.generator() {
        let jobs = ProviderJobs::open(wizard, generator)?;
        let client = || clients.model(generator);
        match action {
            Action::Plan { request, estimate } => jobs.plan_request(job, &request, estimate)?,
            Action::Status => jobs.status(job)?,
            Action::Approve(review) => jobs.approve(job, &review)?,
            Action::Submit(request) => jobs.submit_request(&client()?, job, &request)?,
            Action::Poll => jobs.poll(&client()?, job)?,
            Action::Recover {
                request,
                remote_task,
            } => jobs.recover_request(&client()?, job, &request, &remote_task)?,
            Action::Save(path) => jobs.download(&client()?, job, &path)?,
            Action::Attach {
                path,
                stage,
                revision,
            } => return Ok(Updated::Attached(jobs.attach(job, revision, stage, &path)?)),
        }
    } else {
        let jobs = NanoBananaJobs::open(wizard)?;
        match action {
            Action::Plan { request, estimate } => jobs.plan_request(job, &request, estimate)?,
            Action::Status => jobs.status(job)?,
            Action::Approve(review) => jobs.approve(job, &review)?,
            Action::Submit(request) => jobs.submit_request(
                &NanoBananaClient::new(&credential("GEMINI_API_KEY")?)?,
                job,
                &request,
            )?,
            Action::Recover { .. } => jobs.recover(job)?,
            Action::Save(path) => jobs.export(job, &path)?,
            Action::Attach {
                path,
                stage,
                revision,
            } => return Ok(Updated::Attached(jobs.attach(job, revision, stage, &path)?)),
            Action::Poll => jobs.status(job)?,
        }
    };
    Ok(Updated::Receipt(receipt))
}

#[cfg(test)]
mod tests;
