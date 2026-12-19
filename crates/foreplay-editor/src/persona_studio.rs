//! Foreplay Persona Studio panel (`foreplay-editor`, GPL-3.0-only).
//!
//! Wraps [`PersonaMcpSession`] from `foreplay_harness::persona_mcp` and renders
//! `egui` controls across 6 tabs (`Body`, `Face`, `Hair`, `Clothing`, `Skin`,
//! `ReaImport`) that strictly dispatch [`PersonaToolCommand`]s rather than
//! mutating Persona state directly.

use egui::{RichText, Ui};
use std::sync::{OnceLock, mpsc};
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_harness::persona_mcp::PersonaMcpSession;
use foreplay_persona::{
    PersonaToolCommand, RAW_EXPRESSION_COUNT, ReaBudgetTarget, ReaCharacterSpec,
    ReaExtractionPlan, ReaIngestStatus, ReaSourceKind, TOTAL_PSD_CHANNELS,
    SkinComplexionParams,
    face_library::{PersonaFaceId, PersonaFacePose},
};
use foreplay_render::{WgpuRenderDevice, persona_portrait::render_library_face};

use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_MAGENTA_AI, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Active sub-tab inside [`PersonaStudioPanel`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum PersonaStudioTab {
    #[default]
    Body,
    Face,
    Hair,
    Clothing,
    Skin,
    ReaImport,
}

impl PersonaStudioTab {
    /// Ordered list of all 6 Persona Studio tabs.
    pub const ALL: [Self; 6] = [
        Self::Body,
        Self::Face,
        Self::Hair,
        Self::Clothing,
        Self::Skin,
        Self::ReaImport,
    ];

    /// Human-readable tab title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Body => "Body",
            Self::Face => "Face",
            Self::Hair => "Hair",
            Self::Clothing => "Clothing",
            Self::Skin => "Skin",
            Self::ReaImport => "REA Import",
        }
    }
}

/// Quick-pose and scan-calibration presets for the Persona `FaceBoard`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum FaceBoardPreset {
    #[default]
    Neutral,
    Smile,
    Blink,
    JawOpen,
    Surprise,
    Frown,
    VisemeAA,
    VisemeOO,
    ScanCalibrationAPose,
}

impl FaceBoardPreset {
    /// Ordered list of all FaceBoard presets.
    pub const ALL: [Self; 9] = [
        Self::Neutral,
        Self::Blink,
        Self::Smile,
        Self::JawOpen,
        Self::Surprise,
        Self::Frown,
        Self::VisemeAA,
        Self::VisemeOO,
        Self::ScanCalibrationAPose,
    ];

    /// Human-readable button label for the preset.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral",
            Self::Smile => "Smile",
            Self::Blink => "Blink",
            Self::JawOpen => "Jaw open",
            Self::Surprise => "Surprise",
            Self::Frown => "Frown",
            Self::VisemeAA => "Viseme AA",
            Self::VisemeOO => "Viseme OO",
            Self::ScanCalibrationAPose => "Scan Calibration A-Pose",
        }
    }

    /// Target FACS channel weights for this preset.
    #[must_use]
    pub const fn channels(self) -> &'static [(FacsControl, f32)] {
        match self {
            Self::Neutral | Self::ScanCalibrationAPose => &[],
            Self::Blink => PersonaFacePose::Blink.channels(),
            Self::JawOpen => PersonaFacePose::JawOpen.channels(),
            Self::Smile => PersonaFacePose::Smile.channels(),
            Self::Surprise => &[
                (FacsControl::JawOpen, 0.70),
                (FacsControl::BrowInnerUp, 0.85),
                (FacsControl::BrowOuterUpLeft, 0.75),
                (FacsControl::BrowOuterUpRight, 0.75),
                (FacsControl::EyeWideLeft, 0.60),
                (FacsControl::EyeWideRight, 0.60),
            ],
            Self::Frown => &[
                (FacsControl::MouthFrownLeft, 0.80),
                (FacsControl::MouthFrownRight, 0.80),
                (FacsControl::BrowDownLeft, 0.65),
                (FacsControl::BrowDownRight, 0.65),
            ],
            Self::VisemeAA => &[
                (FacsControl::JawOpen, 0.75),
                (FacsControl::MouthLowerDownLeft, 0.30),
                (FacsControl::MouthLowerDownRight, 0.30),
            ],
            Self::VisemeOO => &[
                (FacsControl::JawOpen, 0.35),
                (FacsControl::MouthPucker, 0.85),
                (FacsControl::MouthFunnel, 0.65),
            ],
        }
    }
}

/// Dockable Persona Studio editor panel backed by [`PersonaMcpSession`].
#[derive(Debug)]
pub struct PersonaStudioPanel {
    pub session: PersonaMcpSession,
    pub active_tab: PersonaStudioTab,
    pub selected_expression_index: usize,
    pub draft_atlas_cols: u32,
    pub draft_atlas_rows: u32,
    pub draft_garment_stiffness: f32,
    pub draft_garment_damping: f32,
    pub selected_rea_source: ReaSourceKind,
    pub rea_budget: ReaBudgetTarget,
    pub last_rea_plan: Option<ReaExtractionPlan>,
    pub last_status: Option<String>,
    portrait: FacePreview,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PortraitRequest {
    identity: PersonaFaceId,
    weights: [f32; RAW_EXPRESSION_COUNT],
    skin: SkinComplexionParams,
}

#[derive(Default)]
struct FacePreview {
    pending: Option<(PortraitRequest, mpsc::Receiver<Result<Vec<u8>, String>>)>,
    completed: Option<PortraitRequest>,
    texture: Option<egui::TextureHandle>,
    error: Option<String>,
}

impl std::fmt::Debug for FacePreview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FacePreview")
            .field("pending", &self.pending.is_some())
            .field("error", &self.error)
            .finish()
    }
}

impl FacePreview {
    fn draw(&mut self, request: PortraitRequest, ui: &mut Ui) {
        const SIZE: u32 = 384;
        if let Some((sample, receiver)) = &self.pending {
            let reply = match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("Portrait render stopped".into())),
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(reply) = reply {
                self.completed = Some(*sample);
                self.pending = None;
                self.error = None;
                match reply {
                    Ok(rgba) => {
                        let image = egui::ColorImage::from_rgba_unmultiplied([SIZE as usize; 2], &rgba);
                        self.texture = Some(ui.ctx().load_texture("persona-live-face", image, egui::TextureOptions::LINEAR));
                    }
                    Err(error) => {
                        self.texture = None;
                        self.error = Some(error);
                    }
                }
            }
        }
        if self.pending.is_none() && self.completed != Some(request) {
            let (sender, receiver) = mpsc::sync_channel(1);
            self.pending = Some((request, receiver));
            let context = ui.ctx().clone();
            std::thread::spawn(move || {
                static GPU: OnceLock<WgpuRenderDevice> = OnceLock::new();
                let gpu = GPU.get_or_init(WgpuRenderDevice::new_or_fallback);
                let result = render_library_face(
                    gpu, request.identity, &request.weights, &request.skin, SIZE, SIZE,
                );
                let _ = sender.send(result);
                context.request_repaint();
            });
        }
        if let Some(texture) = &self.texture
            && self.completed.is_some_and(|sample| sample.identity == request.identity)
        {
            let size = ui.available_width().min(ui.available_height()).clamp(32.0, 320.0);
            ui.add(egui::Image::new((texture.id(), egui::Vec2::splat(size))));
        }
        if self.pending.is_some() {
            ui.spinner();
        } else if let Some(error) = &self.error {
            ui.label(error);
        }
    }
}

impl Default for PersonaStudioPanel {
    fn default() -> Self {
        Self::new("HeroPersona")
    }
}

impl PersonaStudioPanel {
    /// Creates a new [`PersonaStudioPanel`] with a fresh [`PersonaMcpSession`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            session: PersonaMcpSession::new(name),
            active_tab: PersonaStudioTab::Body,
            selected_expression_index: 0,
            draft_atlas_cols: 4,
            draft_atlas_rows: 4,
            draft_garment_stiffness: 0.85,
            draft_garment_damping: 0.12,
            selected_rea_source: ReaSourceKind::UeMetaHumanDna,
            rea_budget: ReaBudgetTarget::default(),
            last_rea_plan: None,
            last_status: None,
            portrait: FacePreview::default(),
        }
    }

    /// Switches the active Persona Studio tab.
    pub fn select_tab(&mut self, tab: PersonaStudioTab) {
        self.active_tab = tab;
    }

    /// Dispatches a [`PersonaToolCommand`] through [`PersonaMcpSession::execute`]
    /// and records the resulting status message.
    pub fn dispatch(&mut self, cmd: PersonaToolCommand) -> Result<String, String> {
        let result = self.session.execute(cmd);
        match &result {
            Ok(msg) => self.last_status = Some(msg.clone()),
            Err(err) => self.last_status = Some(format!("Error: {err}")),
        }
        result
    }

    /// Undoes the last dispatched [`PersonaToolCommand`].
    pub fn undo(&mut self) -> bool {
        let ok = self.session.undo();
        if ok {
            self.last_status = Some("Undid last Persona command".to_string());
        }
        ok
    }

    /// Redoes the last undone [`PersonaToolCommand`].
    pub fn redo(&mut self) -> bool {
        let ok = self.session.redo();
        if ok {
            self.last_status = Some("Redid Persona command".to_string());
        }
        ok
    }

    /// Applies a [`FaceBoardPreset`] by dispatching undoable
    /// [`PersonaToolCommand::SetExpressionChannel`] commands through [`Self::dispatch`].
    pub fn apply_face_board_preset(&mut self, preset: FaceBoardPreset) {
        let target_channels = preset.channels();

        for idx in 0..RAW_EXPRESSION_COUNT {
            let current = self.session.expression.raw_expressions[idx];
            if current.abs() > f32::EPSILON
                && !target_channels.iter().any(|(ctrl, _)| ctrl.index() == idx)
            {
                let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                    index: idx,
                    value: 0.0,
                });
            }
        }

        for &(ctrl, value) in target_channels {
            let idx = ctrl.index();
            let current = self.session.expression.raw_expressions[idx];
            if (current - value).abs() > f32::EPSILON {
                let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                    index: idx,
                    value,
                });
            }
        }

        self.last_status = Some(format!("Applied FaceBoard preset: {}", preset.label()));
    }

    /// Generates a clean-room [`ReaExtractionPlan`] for the currently selected source kind.
    pub fn build_rea_plan(&mut self) -> &ReaExtractionPlan {
        let (joint_count, has_808_psd, status) = match self.selected_rea_source {
            ReaSourceKind::UeMetaHumanDna => (256, true, ReaIngestStatus::NeedsAssetRemap),
            ReaSourceKind::HumanoitProject => (128, false, ReaIngestStatus::CleanRoomVerified),
            ReaSourceKind::MhrParametricBody => (96, false, ReaIngestStatus::CleanRoomVerified),
            ReaSourceKind::GlbCharacterScan => (64, false, ReaIngestStatus::CleanRoomVerified),
        };
        let spec = ReaCharacterSpec {
            name: self.session.archetype.name.clone(),
            source_kind: self.selected_rea_source,
            joint_count,
            has_808_psd,
            skin_bytes_per_vertex: 2,
            status,
            notes: vec!["Generated from Persona Studio REA Import".to_string()],
        };
        self.last_rea_plan = Some(ReaExtractionPlan::new(spec, self.rea_budget));
        self.last_status = Some(format!(
            "Built REA extraction plan for {:?}",
            self.selected_rea_source
        ));
        self.last_rea_plan
            .as_ref()
            .expect("last_rea_plan was just set")
    }

    /// Renders the Persona Studio panel UI, dispatching [`PersonaToolCommand`]s
    /// for all state mutations.
    pub fn draw(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Persona Studio — {}", self.session.archetype.name))
                    .strong()
                    .color(CHROMA_CYAN_2D),
            );
            ui.separator();
            ui.label(
                RichText::new(format!("ID 0x{:016x}", self.session.archetype.identity_hash))
                    .monospace()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(self.session.can_redo(), egui::Button::new("Redo"))
                    .clicked()
                {
                    self.redo();
                }
                if ui
                    .add_enabled(self.session.can_undo(), egui::Button::new("Undo"))
                    .clicked()
                {
                    self.undo();
                }
            });
        });

        ui.separator();

        ui.horizontal_wrapped(|ui| {
            for tab in PersonaStudioTab::ALL {
                let selected = self.active_tab == tab;
                if ui.selectable_label(selected, tab.title()).clicked() {
                    self.select_tab(tab);
                }
            }
        });

        ui.separator();

        match self.active_tab {
            PersonaStudioTab::Body => self.draw_body_tab(ui),
            PersonaStudioTab::Face => self.draw_face_tab(ui),
            PersonaStudioTab::Hair => self.draw_hair_tab(ui),
            PersonaStudioTab::Clothing => self.draw_clothing_tab(ui),
            PersonaStudioTab::Skin => self.draw_skin_tab(ui),
            PersonaStudioTab::ReaImport => self.draw_rea_import_tab(ui),
        }

        if let Some(status) = &self.last_status {
            ui.separator();
            ui.label(
                RichText::new(status)
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
    }

    fn draw_body_tab(&mut self, ui: &mut Ui) {
        let mut height = self.session.archetype.body.measurements.height_cm;
        let mut waist = self.session.archetype.body.measurements.waist_cm;

        ui.label(
            RichText::new("MHR Parametric Body")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let height_changed = ui
            .add(egui::Slider::new(&mut height, 120.0..=220.0).text("Height (cm)"))
            .changed();
        let waist_changed = ui
            .add(egui::Slider::new(&mut waist, 50.0..=140.0).text("Waist (cm)"))
            .changed();
        if height_changed || waist_changed {
            let _ = self.dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: height,
                waist_cm: waist,
            });
        }
    }

    fn draw_face_tab(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for identity in PersonaFaceId::ALL {
                let selected = self.session.archetype.face_identity == Some(identity);
                if ui.selectable_label(selected, identity.name()).clicked() && !selected {
                    let _ = self.dispatch(PersonaToolCommand::SetFaceIdentity { identity });
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            for preset in FaceBoardPreset::ALL {
                if ui.button(preset.label()).clicked() {
                    self.apply_face_board_preset(preset);
                }
            }
        });
        ui.collapsing("Expression channels", |ui| self.draw_expression_channels(ui));
        if let Some(identity) = self.session.archetype.face_identity {
            self.portrait.draw(PortraitRequest {
                identity, weights: self.session.expression.raw_expressions, skin: self.session.archetype.skin,
            }, ui);
        }
    }

    fn draw_expression_channels(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Expression channels")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let max_idx = RAW_EXPRESSION_COUNT.saturating_sub(1);
        ui.add(
            egui::Slider::new(&mut self.selected_expression_index, 0..=max_idx)
                .text("Channel Index"),
        );

        let idx = self.selected_expression_index.min(max_idx);
        let mut weight = self.session.expression.raw_expressions[idx];
        if ui
            .add(egui::Slider::new(&mut weight, 0.0..=1.0).text("Weight"))
            .changed()
        {
            let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                index: idx,
                value: weight,
            });
        }

        for (ctrl, label) in [
            (FacsControl::JawOpen, "JawOpen"),
            (FacsControl::MouthSmileLeft, "MouthSmileLeft"),
            (FacsControl::MouthSmileRight, "MouthSmileRight"),
            (FacsControl::BrowInnerUp, "BrowInnerUp"),
            (FacsControl::EyeBlinkLeft, "EyeBlinkLeft"),
            (FacsControl::EyeBlinkRight, "EyeBlinkRight"),
        ] {
            let ch_idx = ctrl.index();
            let mut val = self.session.expression.raw_expressions[ch_idx];
            if ui
                .add(egui::Slider::new(&mut val, 0.0..=1.0).text(label))
                .changed()
            {
                let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                    index: ch_idx,
                    value: val,
                });
            }
        }

        ui.separator();
        let active_channels = self
            .session
            .expression
            .raw_expressions
            .iter()
            .filter(|&&w| w.abs() > f32::EPSILON)
            .count();
        ui.label(
            RichText::new("RBF / PSD Corrective & Kan-Fascia Summary")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(format!(
                "Active FACS: {active_channels}/{RAW_EXPRESSION_COUNT} raw -> {TOTAL_PSD_CHANNELS} PSD channels | Kan-Fascia: 38,672 B vs 180 MB MLDeformer"
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
    }

    fn draw_hair_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Strand-to-Card Atlas Baker")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut self.draft_atlas_cols).range(1..=16).prefix("Cols: "));
            ui.add(egui::DragValue::new(&mut self.draft_atlas_rows).range(1..=16).prefix("Rows: "));
            if ui.button("Bake Hair Cards").clicked() {
                let _ = self.dispatch(PersonaToolCommand::BakeHairCards {
                    atlas_cols: self.draft_atlas_cols,
                    atlas_rows: self.draft_atlas_rows,
                });
            }
        });
        ui.label(format!(
            "Baked Quads: {} ({}x{}, {} bytes)",
            self.session.hair_atlas.quads.len(),
            self.session.hair_atlas.atlas_cols,
            self.session.hair_atlas.atlas_rows,
            self.session.hair_atlas.byte_footprint()
        ));
    }

    fn draw_clothing_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("2D-to-3D Garment Drape & XPBD")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.add(
            egui::Slider::new(&mut self.draft_garment_stiffness, 0.1..=1.0).text("Seam Stiffness"),
        );
        ui.add(egui::Slider::new(&mut self.draft_garment_damping, 0.0..=0.5).text("Drape Damping"));
        if ui.button("Reset Garment Defaults").clicked() {
            self.draft_garment_stiffness = 0.85;
            self.draft_garment_damping = 0.12;
            self.last_status = Some("Reset garment XPBD defaults".to_string());
        }
    }

    fn draw_skin_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Separable SSS Skin Optics")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let mut melanin = self.session.archetype.skin.melanin;
        let mut flush = self.session.archetype.skin.hemoglobin_flush;
        let m_changed = ui
            .add(egui::Slider::new(&mut melanin, 0.0..=1.0).text("Melanin"))
            .changed();
        let f_changed = ui
            .add(egui::Slider::new(&mut flush, 0.0..=1.0).text("Hemoglobin Flush"))
            .changed();
        if m_changed || f_changed {
            let _ = self.dispatch(PersonaToolCommand::SetComplexion { melanin, flush });
        }
    }

    fn draw_rea_import_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("REA Clean-Room Character Ingestion")
                .strong()
                .color(CHROMA_MAGENTA_AI),
        );
        ui.horizontal_wrapped(|ui| {
            for (kind, label) in [
                (ReaSourceKind::UeMetaHumanDna, "UE MetaHuman DNA"),
                (ReaSourceKind::HumanoitProject, "Humanoit"),
                (ReaSourceKind::MhrParametricBody, "MHR Body"),
                (ReaSourceKind::GlbCharacterScan, "GLB Scan"),
            ] {
                if ui
                    .selectable_label(self.selected_rea_source == kind, label)
                    .clicked()
                {
                    self.selected_rea_source = kind;
                }
            }
        });
        ui.label(format!(
            "Budget: <= {} bones, {} B/vert skin, <= {} tris @ {} us",
            self.rea_budget.max_bone_count,
            self.rea_budget.max_skin_bytes_per_vertex,
            self.rea_budget.max_lod0_triangles,
            self.rea_budget.target_eval_us
        ));
        if ui.button("Build REA Extraction Plan").clicked() {
            self.build_rea_plan();
        }
        if let Some(plan) = &self.last_rea_plan {
            ui.label(format!("Status: {:?}", plan.spec.status));
            for step in &plan.steps {
                ui.label(format!("• {step}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_transitions_and_rea_plan_generation() {
        let mut panel = PersonaStudioPanel::new("StudioHero");
        assert_eq!(panel.active_tab, PersonaStudioTab::Body);

        for tab in PersonaStudioTab::ALL {
            panel.select_tab(tab);
            assert_eq!(panel.active_tab, tab);
        }

        panel.select_tab(PersonaStudioTab::ReaImport);
        panel.selected_rea_source = ReaSourceKind::HumanoitProject;
        let plan = panel.build_rea_plan();
        assert_eq!(plan.spec.name, "StudioHero");
        assert_eq!(plan.spec.status, ReaIngestStatus::CleanRoomVerified);
        assert!(!plan.steps.is_empty());
    }

    #[test]
    fn command_dispatch_and_undo_redo_update_session() {
        let mut panel = PersonaStudioPanel::new("DispatchHero");
        let initial_height = panel.session.archetype.body.measurements.height_cm;

        panel
            .dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 192.0,
                waist_cm: 78.0,
            })
            .expect("body command should succeed");
        assert_eq!(panel.session.archetype.body.measurements.height_cm, 192.0);
        assert!(panel.session.can_undo());
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("192.0cm")
        );

        panel
            .dispatch(PersonaToolCommand::SetExpressionChannel {
                index: 10,
                value: 0.65,
            })
            .expect("expression command should succeed");
        assert_eq!(panel.session.expression.raw_expressions[10], 0.65);

        panel
            .dispatch(PersonaToolCommand::SetComplexion {
                melanin: 0.72,
                flush: 0.4,
            })
            .expect("complexion command should succeed");
        assert_eq!(panel.session.archetype.skin.melanin, 0.72);

        panel
            .dispatch(PersonaToolCommand::BakeHairCards {
                atlas_cols: 4,
                atlas_rows: 4,
            })
            .expect("bake command should succeed");
        assert_eq!(panel.session.hair_atlas.atlas_cols, 4);
        assert_eq!(panel.session.hair_atlas.atlas_rows, 4);

        // Undo back to initial height
        assert!(panel.undo());
        assert!(panel.undo());
        assert!(panel.undo());
        assert!(panel.undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            initial_height
        );
        assert!(panel.session.can_redo());

        // Redo first command
        assert!(panel.redo());
        assert_eq!(panel.session.archetype.body.measurements.height_cm, 192.0);
    }

    #[test]
    fn draw_renders_all_tabs_headlessly() {
        let mut panel = PersonaStudioPanel::new("HeadlessUiHero");
        let ctx = egui::Context::default();

        for tab in PersonaStudioTab::ALL {
            panel.select_tab(tab);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                panel.draw(ui);
            });
            assert!(!out.shapes.is_empty());
            out.textures_delta.clear();
        }
    }

    #[test]
    fn face_board_presets_dispatch_undoable_commands() {
        use foreplay_persona::PersonaExpressionState;

        let mut panel = PersonaStudioPanel::new("FaceBoardHero");
        assert_eq!(panel.session.expression, PersonaExpressionState::default());

        panel.apply_face_board_preset(FaceBoardPreset::Smile);
        assert!(panel.session.expression.raw_expressions[FacsControl::MouthSmileLeft.index()] > 0.5);
        assert!(panel.session.expression.raw_expressions[FacsControl::MouthSmileRight.index()] > 0.5);
        assert!(panel.session.can_undo());

        assert!(panel.session.undo());
        while panel.session.undo() {}
        assert_eq!(panel.session.expression, PersonaExpressionState::default());
    }
}
