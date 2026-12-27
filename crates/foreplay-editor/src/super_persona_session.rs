// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Editor-owned session over a saved [`SuperPersonaProgram`] project.
//!
//! Persona Studio's existing live [`foreplay_harness::persona_mcp::PersonaMcpSession`]
//! path is untouched. This module adds the revisioned character-authoring path:
//! Studio never mutates `SuperPersonaProject` fields directly. Every edit is a
//! [`SuperPersonaCommand`] dispatched through [`SuperPersonaProgram::apply`]
//! with the program's current revision, and the returned [`CommitReceipt`] is
//! kept for the Studio status line.
//!
//! The session owns the only mutable handle to the program, exposes it only
//! immutably, and persists the full project JSON (including the append-only
//! edit log) through [`SuperPersonaProgram::save`].
//!
//! Undo/redo walk a session-owned history of body-control snapshots, seeded
//! from the ledger's recorded `before` states when a project is opened. Each
//! undo/redo step is dispatched as a new `SetBodyControls` / `ClearBodyControls`
//! revision through [`SuperPersonaProgram::apply`], so the append-only ledger
//! stays the record of truth and every step gets a fresh receipt/revision.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId};
use foreplay_persona::body_controls::{BodyControlId, BodyControlState, BodyControlSymmetry};
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use foreplay_persona::provider_jobs::ProviderJobLedger;
use foreplay_persona::PersonaLodTier;
use super_persona::{
    CharacterAnimationClip, CharacterDocument, CharacterFacePose, CharacterGarmentAttachment,
    CharacterGroomReceipt, CommitReceipt, RightsLedger, SUPER_PERSONA_PROJECT_FILE,
    SuperPersonaChange, SuperPersonaCommand, SuperPersonaEditableState, SuperPersonaIdentitySculpt,
    SuperPersonaProgram, SuperPersonaProject, SuperPersonaRevisionRecord,
};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use bevy_math::{Quat, Vec3};
use foreplay_motion::face_instinct::FaceInstinct;
use foreplay_people::{FaceMuscles, RestingFace};
use foreplay_persona::{LivingFaceTickOutput, LivingPersonaFace};

use crate::super_persona_instinct::derive_posed_root_and_tips;
use crate::super_persona_physiology::{
    SuperPersonaPhysiologyDriver, SuperPersonaPhysiologySummary,
};
use crate::super_persona_preview::{
    MHR_LOD1_NPZ_ENV, MHR_RIG_NPZ_ENV, MhrPreviewBase, MhrStaticPreviewModel,
    SuperPersonaMacroPreview, SuperPersonaPreview, evaluate_humanoit_macro_preview,
    mhr_static_env_paths,
};

/// Actor written to the project's append-only revision ledger for Studio edits.
pub const STUDIO_ACTOR: &str = "foreplay-editor.persona-studio";

/// Representative body control used by the original one-control adoption tests.
/// The Studio Body tab now exposes the full registry through
/// `BodyControlRegistry`, not just this control.
pub const STUDIO_BODY_CONTROL: BodyControlId = BodyControlId::BuildMuscleMass;

/// Scene node property carrying the selected LOD tier of a placed Super
/// Persona character (`HeroLod0` / `NearLod1` / `CrowdLod2` / `ImpostorLod3`).
/// It is part of the stable scene reference alongside `persona_document` and
/// `persona_document_revision`; absence means the default `HeroLod0`.
pub const SCENE_LOD_TIER: &str = "persona_lod_tier";

/// The wire name written into `SCENE_LOD_TIER` for a selected tier.
#[must_use]
pub const fn selected_lod_tier_name(tier: PersonaLodTier) -> &'static str {
    match tier {
        PersonaLodTier::HeroLod0 => "HeroLod0",
        PersonaLodTier::NearLod1 => "NearLod1",
        PersonaLodTier::CrowdLod2 => "CrowdLod2",
        PersonaLodTier::ImpostorLod3 => "ImpostorLod3",
    }
}

/// How the body-control state the derived Studio preview evaluates relates
/// to the attached [`CharacterDocument`]'s published `body_controls`.
///
/// The preview always evaluates the program-level authored snapshot
/// (`SuperPersonaProgram::body_controls()`). The Player consumes the attached
/// document snapshot; `PublishBodyControlsToCharacterDocument` copies the
/// program snapshot into it. After that command this reports
/// [`Self::Matches`]; a subsequent unpublished program edit reports
/// [`Self::Differs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewDocumentAgreement {
    /// No CharacterDocument is attached to the program.
    NoDocument,
    /// A CharacterDocument is attached but carries no `body_controls`
    /// snapshot (the Player's legacy document path); publish to copy the
    /// program snapshot.
    DocumentHasNoBodyControls,
    /// The evaluated program snapshot equals the attached CharacterDocument's
    /// published `body_controls` snapshot.
    Matches,
    /// The evaluated program snapshot differs from the attached document's
    /// `body_controls` snapshot (unpublished draft or stale document).
    Differs,
}

/// Which persisted state the derived Studio preview evaluates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreviewGeometrySource {
    /// The program-level `body_controls` snapshot through the shared
    /// 128-control solver (`BodyControlBaseMesh::evaluate`).
    #[default]
    BodyControls,
    /// The program-level `humanoit_macro` snapshot through the native MHR
    /// v1.2.2 static evaluator (`MhrStaticModel`), mapped into the 19,455
    /// Studio GLB vertex order.
    HumanoitMacro,
}

/// Session-owned live facial controller coupled to [`SuperPersonaPhysiologyDriver`]
/// via `LivingPersonaFace::step_with_vitals`.
#[derive(Clone, Debug)]
pub struct SuperPersonaLivingFace {
    pub face: LivingPersonaFace,
    pub muscles: FaceMuscles,
    pub resting: RestingFace,
    pub last_output: Option<LivingFaceTickOutput>,
    /// True while this session is running on a lightweight neutral placeholder
    /// waiting for the process-wide background starter `FaceInstinct` to finish
    /// training. Cleared once mounted or if the caller installs a custom
    /// `.fipack` controller via [`SuperPersonaSession::set_face_instinct`].
    pub awaiting_starter: bool,
}

static STARTER_FACE_INSTINCT: OnceLock<FaceInstinct> = OnceLock::new();
static STARTER_FACE_SPAWNED: AtomicBool = AtomicBool::new(false);

struct StarterFaceSpawnGuard {
    completed: bool,
}

impl Drop for StarterFaceSpawnGuard {
    fn drop(&mut self) {
        if !self.completed {
            STARTER_FACE_SPAWNED.store(false, Ordering::Release);
        }
    }
}

/// Ensures at most one process-wide background thread trains the default
/// starter [`FaceInstinct`]. Returns immediately (`< 1 ms`) without blocking.
fn ensure_starter_face_instinct_loading() {
    if STARTER_FACE_INSTINCT.get().is_some() {
        return;
    }
    if STARTER_FACE_SPAWNED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let spawn_res = std::thread::Builder::new()
        .name("super-persona-face-starter".into())
        .spawn(|| {
            let mut guard = StarterFaceSpawnGuard { completed: false };
            let trained = FaceInstinct::train_default_starter();
            let _ = STARTER_FACE_INSTINCT.set(trained);
            guard.completed = true;
        });
    if spawn_res.is_err() {
        STARTER_FACE_SPAWNED.store(false, Ordering::Release);
    }
}

impl Default for SuperPersonaLivingFace {
    fn default() -> Self {
        let (instinct, awaiting_starter) = if let Some(ready) = STARTER_FACE_INSTINCT.get() {
            (ready.clone(), false)
        } else {
            ensure_starter_face_instinct_loading();
            (FaceInstinct::neutral("super-persona-pending-starter"), true)
        };
        let face = LivingPersonaFace::new(
            foreplay_persona::face_cast::default_cast_member(),
            instinct,
            0x5F1E_2036,
        );
        let resting = face.resting;
        Self {
            face,
            muscles: FaceMuscles::default(),
            resting,
            last_output: None,
            awaiting_starter,
        }
    }
}

/// An open saved project plus the last dispatch outcome.
#[derive(Clone, Debug, Default)]
pub struct SuperPersonaSession {
    program: Option<SuperPersonaProgram>,
    path: Option<PathBuf>,
    last_receipt: Option<CommitReceipt>,
    last_error: Option<String>,
    dirty: bool,
    /// Full editable states (title, look, character document, body controls,
    /// Humanoit macro) before each undoable Studio step.
    undo_stack: Vec<SuperPersonaEditableState>,
    /// Full editable states after each undone step, newest last.
    redo_stack: Vec<SuperPersonaEditableState>,
    /// Local MHR rest-pose base used for the derived Studio preview. The
    /// preview never reads or writes the project; this is editor memory only.
    preview_base: Option<MhrPreviewBase>,
    /// Last derived preview frame for this project (never persisted).
    preview: Option<SuperPersonaPreview>,
    /// Last derived Humanoit-macro preview frame (never persisted).
    macro_preview: Option<SuperPersonaMacroPreview>,
    /// Loaded official MHR v1.2.2 static evaluator + GLB-order vertex map.
    /// Loaded on demand from caller-supplied local NPZ files; never persisted.
    mhr_static_model: Option<Arc<MhrStaticPreviewModel>>,
    /// Which persisted state the derived preview currently evaluates.
    preview_geometry_source: PreviewGeometrySource,
    /// Last preview-load/evaluation error (separate from program errors).
    preview_error: Option<String>,
    /// On-disk CharacterDocument file the attached snapshot was opened from.
    /// Not persisted: after reopening a project the document must be attached
    /// again before a scene placement can be built from it.
    character_document_path: Option<PathBuf>,
    /// Selected LOD tier for the NEXT Super Persona scene placement. It is
    /// written into the placed node's `persona_lod_tier` scene-reference
    /// property; the scene, not this editor preference, is the persisted source
    /// of truth. Defaults to `HeroLod0`.
    selected_lod: PersonaLodTier,
    /// Whole-body physiology & muscle-rig tension driver (`LivingBody` +
    /// `FlexingBody`) with an optional regional plugin slot (`&mut []` by
    /// default; populated when `genny-pelvis` is enabled). Single source of
    /// truth shared with Persona Studio UI.
    physiology: SuperPersonaPhysiologyDriver,
    /// Live facial-muscle controller driven from `physiology` vitals.
    living_face: SuperPersonaLivingFace,
}

/// Full editable state of an open program.
fn current_editable_state(program: &SuperPersonaProgram) -> SuperPersonaEditableState {
    SuperPersonaEditableState {
        title: program.title().to_owned(),
        look: program.look().cloned(),
        character_document: program.character_document().cloned(),
        body_controls: program.body_controls().cloned(),
        humanoit_macro: program.humanoit_macro().cloned(),
        identity_sculpt: program.snapshot().identity_sculpt.clone(),
        provider_job_ledger: program.snapshot().provider_job_ledger.clone(),
    }
}

/// Changed component names, mirroring the program's receipt vocabulary.
fn changed_components(
    before: &SuperPersonaEditableState,
    after: &SuperPersonaEditableState,
) -> Vec<String> {
    let mut changed = Vec::new();
    if before.title != after.title {
        changed.push("title".to_string());
    }
    if before.look != after.look {
        changed.push("look".to_string());
    }
    if before.character_document != after.character_document {
        changed.push("character".to_string());
    }
    if before.body_controls != after.body_controls {
        changed.push("body_controls".to_string());
    }
    if before.humanoit_macro != after.humanoit_macro {
        changed.push("humanoit_macro".to_string());
    }
    if before.identity_sculpt != after.identity_sculpt {
        changed.push("identity_sculpt".to_string());
    }
    if before.provider_job_ledger != after.provider_job_ledger {
        changed.push("provider_job_ledger".to_string());
    }
    changed
}

/// Resolves the project file for an `open`/`save` path the way the program
/// does: directories (and non-JSON paths) use the default project filename.
fn project_file_path(path: &Path) -> PathBuf {
    let looks_like_json_file = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if path.is_dir() || !looks_like_json_file {
        path.join(SUPER_PERSONA_PROJECT_FILE)
    } else {
        path.to_path_buf()
    }
}

/// Rebuilds the full-state undo stack from the append-only ledger after `open`.
///
/// Every revision record stores the editable state before it, so walking the
/// records backwards yields the previous complete snapshots without a
/// side-car history file. Consecutive equal snapshots are skipped.
fn ledger_undo_stack(program: &SuperPersonaProgram) -> Vec<SuperPersonaEditableState> {
    let mut stack = Vec::new();
    let mut next = current_editable_state(program);
    for record in program.history().iter().rev() {
        let state = record.before.clone();
        if state != next {
            stack.push(state.clone());
            next = state;
        }
    }
    stack.reverse();
    stack
}

impl SuperPersonaSession {
    /// Opens a saved Super Persona project (a directory containing the default
    /// project file, or an explicit JSON file) for revisioned authoring.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let program = SuperPersonaProgram::open(path).map_err(|error| {
            format!(
                "could not open Super Persona project '{}': {error}",
                path.display()
            )
        })?;
        let undo_stack = ledger_undo_stack(&program);
        Ok(Self {
            program: Some(program),
            path: Some(path.to_path_buf()),
            last_receipt: None,
            last_error: None,
            dirty: false,
            undo_stack,
            redo_stack: Vec::new(),
            preview_base: None,
            preview: None,
            macro_preview: None,
            mhr_static_model: None,
            preview_geometry_source: PreviewGeometrySource::BodyControls,
            preview_error: None,
            character_document_path: None,
            selected_lod: PersonaLodTier::HeroLod0,
            physiology: SuperPersonaPhysiologyDriver::default(),
            living_face: SuperPersonaLivingFace::default(),
        })
    }

    /// Read-only view of the live whole-body physiology driver.
    #[must_use]
    pub fn physiology(&self) -> &SuperPersonaPhysiologyDriver {
        &self.physiology
    }

    /// Mutable view of the live whole-body physiology driver.
    pub fn physiology_mut(&mut self) -> &mut SuperPersonaPhysiologyDriver {
        &mut self.physiology
    }

    /// Resets both the unified physiology driver and coupled living face state.
    pub fn reset_physiology(&mut self) {
        self.physiology = SuperPersonaPhysiologyDriver::default();
        self.living_face = SuperPersonaLivingFace::default();
    }

    /// Hot-swaps the loaded `.fipack` `FPFACE01` controller into the live face bridge.
    ///
    /// Clears `awaiting_starter` so background starter completion can never
    /// overwrite an explicitly installed face controller.
    pub fn set_face_instinct(&mut self, instinct: FaceInstinct) {
        self.living_face.face.instinct = instinct;
        self.living_face.awaiting_starter = false;
    }

    /// Non-blocking poll for the process-wide background starter [`FaceInstinct`].
    ///
    /// If this session is still waiting on the starter and background training
    /// has finished, swaps the trained starter into `self.living_face.face.instinct`,
    /// clears `awaiting_starter`, and returns `true`. Never overwrites a custom
    /// controller installed via [`Self::set_face_instinct`].
    pub fn poll_face_starter(&mut self) -> bool {
        if !self.living_face.awaiting_starter {
            return false;
        }
        if let Some(ready) = STARTER_FACE_INSTINCT.get() {
            self.living_face.face.instinct = ready.clone();
            self.living_face.awaiting_starter = false;
            true
        } else {
            ensure_starter_face_instinct_loading();
            false
        }
    }

    /// Returns `true` when this session is no longer waiting on background
    /// starter training (either the starter is ready/mounted or a custom
    /// controller was installed via [`Self::set_face_instinct`]).
    #[must_use]
    pub fn is_face_starter_ready(&self) -> bool {
        !self.living_face.awaiting_starter || STARTER_FACE_INSTINCT.get().is_some()
    }

    /// Read-only view of the live facial controller.
    #[must_use]
    pub fn living_face(&self) -> &LivingPersonaFace {
        &self.living_face.face
    }

    /// Latest output from `LivingPersonaFace::step_with_vitals`.
    #[must_use]
    pub fn living_face_output(&self) -> Option<&LivingFaceTickOutput> {
        self.living_face.last_output.as_ref()
    }

    /// Latest composited facial muscles driven by live physiology vitals.
    #[must_use]
    pub fn face_muscles(&self) -> &FaceMuscles {
        &self.living_face.muscles
    }

    /// Derives real posed `(hips_pos, hips_rot)` and 5 tip targets from the
    /// active preview mesh (macro or body-controls or rest base), falling back
    /// to anatomical standing proportions when no mesh is loaded yet.
    #[must_use]
    pub fn posed_root_and_tips(&self) -> ((Vec3, Quat), [Vec3; 5]) {
        let verts = match self.preview_geometry_source {
            PreviewGeometrySource::HumanoitMacro => self
                .macro_preview
                .as_ref()
                .map(|p| p.vertices.as_slice())
                .or_else(|| self.preview.as_ref().map(|p| p.vertices.as_slice())),
            PreviewGeometrySource::BodyControls => self
                .preview
                .as_ref()
                .map(|p| p.vertices.as_slice())
                .or_else(|| self.macro_preview.as_ref().map(|p| p.vertices.as_slice())),
        }
        .or_else(|| self.preview_base.as_ref().map(|b| b.rest_vertices()));
        derive_posed_root_and_tips(verts.unwrap_or(&[]))
    }

    fn sync_living_face(&mut self, dt: f32) {
        let _ = self.poll_face_starter();
        let input = self.physiology.living_vitals_input();
        let steps = if dt.is_finite() && dt > 0.0 {
            ((dt / 0.25).ceil() as usize).clamp(1, 24)
        } else {
            1
        };
        let sub_dt = if dt.is_finite() && dt > 0.0 {
            (dt / steps as f32).min(0.25)
        } else {
            0.0
        };
        let mut last = None;
        for _ in 0..steps {
            last = Some(self.living_face.face.step_with_vitals(
                sub_dt,
                &self.physiology.living_body.skin,
                &input,
                None,
                &mut self.living_face.muscles,
                &mut self.living_face.resting,
            ));
        }
        self.living_face.last_output = last;
    }

    /// Steps whole-body physiology (`LivingBody`) with an optional slice of
    /// [`foreplay_physiology::RegionalPlugin`]s and updates `LivingPersonaFace`.
    pub fn step_physiology(
        &mut self,
        dt: f32,
        plugins: &mut [&mut dyn foreplay_physiology::RegionalPlugin],
    ) -> Option<foreplay_physiology::PelvicTissueDrive> {
        let drive = self.physiology.step(dt, plugins);
        self.sync_living_face(dt);
        drive
    }

    /// Steps whole-body physiology using the Studio preset/altitude/fear and
    /// optional `/rig/biped/anatomy` bus prediction, then updates `LivingPersonaFace`.
    pub fn step_physiology_with_anatomy_bus(
        &mut self,
        dt: f32,
        anatomy_bus_prediction: Option<&[(Quat, Option<Vec3>)]>,
    ) -> Option<foreplay_physiology::PelvicTissueDrive> {
        let drive = self
            .physiology
            .step_with_anatomy_bus(dt, anatomy_bus_prediction);
        self.sync_living_face(dt);
        drive
    }

    /// Returns a compact physiological & muscle-tension summary for Studio UI.
    #[must_use]
    pub fn physiology_summary(&self) -> SuperPersonaPhysiologySummary {
        self.physiology.summary()
    }

    /// Modulates `base` skin complexion with the current [`LivingBody`] flush,
    /// sweat, surface veins, and core temperature.
    #[must_use]
    pub fn physiology_skin_complexion(
        &self,
        base: &foreplay_persona::SkinComplexionParams,
    ) -> foreplay_persona::SkinComplexionParams {
        self.physiology.apply_to_skin_complexion(base)
    }

    /// Immutable view of the open program, if any.
    #[must_use]
    pub fn program(&self) -> Option<&SuperPersonaProgram> {
        self.program.as_ref()
    }

    /// Path the project was opened from; also the save target.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Current title of the open project, if any.
    #[must_use]
    pub fn title(&self) -> Option<&str> {
        self.program.as_ref().map(SuperPersonaProgram::title)
    }

    /// Current revision of the open project, if any.
    #[must_use]
    pub fn revision(&self) -> Option<u64> {
        self.program.as_ref().map(SuperPersonaProgram::revision)
    }

    /// Receipt returned by the most recent successful `apply`.
    #[must_use]
    pub fn last_receipt(&self) -> Option<&CommitReceipt> {
        self.last_receipt.as_ref()
    }

    /// Most recent error from an open/apply/save attempt.
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Whether a committed change has not been saved yet.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Effective value of one body control (registry default when the project
    /// has no body-control snapshot or no override for that control).
    #[must_use]
    pub fn body_control_value(&self, control: BodyControlId) -> f32 {
        self.program
            .as_ref()
            .and_then(SuperPersonaProgram::body_controls)
            .map_or_else(|| control.spec().default, |state| state.value(control))
    }

    /// Dispatches one command through [`SuperPersonaProgram::apply`] using the
    /// program's current revision as `expected_revision`. The receipt and
    /// revision are exactly what the program returned; nothing is fabricated.
    pub fn apply(
        &mut self,
        command: SuperPersonaCommand,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, String> {
        let Some(program) = self.program.as_ref() else {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let expected = program.revision();
        self.apply_at(expected, command, request_id)
    }

    /// Dispatches one command through [`SuperPersonaProgram::apply`] with the
    /// caller's `expected_revision`, so optimistic-concurrency rejections
    /// (`SuperPersonaError::StaleRevision`) reach Studio as errors instead of
    /// mutating the document.
    ///
    /// A newly committed revision records the full previous editable state
    /// (title, look, CharacterDocument, body controls, Humanoit macro) on the
    /// session's undo stack and clears the redo branch.
    pub fn apply_at(
        &mut self,
        expected_revision: u64,
        command: SuperPersonaCommand,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, String> {
        let prior_revision = self.program.as_ref().map(SuperPersonaProgram::revision);
        let prior_state = self.editable_state();
        let receipt = self.dispatch_at(expected_revision, command, request_id)?;
        if prior_revision.is_some_and(|prior| receipt.new_revision > prior) {
            // Any newly committed revision invalidates the redo branch.
            self.redo_stack.clear();
            if let Some(prior_state) = prior_state
                && self.editable_state() != Some(prior_state.clone())
            {
                self.undo_stack.push(prior_state);
            }
        }
        Ok(receipt)
    }

    /// Full editable state of the open program: title, look, CharacterDocument,
    /// body controls and Humanoit macro. This is the snapshot Studio undo/redo
    /// restores.
    #[must_use]
    pub fn editable_state(&self) -> Option<SuperPersonaEditableState> {
        self.program.as_ref().map(current_editable_state)
    }

    /// Dispatches one command through [`SuperPersonaProgram::apply`] without
    /// touching the session's undo/redo stacks. Callers that create a new
    /// revision are responsible for history bookkeeping.
    fn dispatch_at(
        &mut self,
        expected_revision: u64,
        command: SuperPersonaCommand,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, String> {
        let outcome = match self.program.as_mut() {
            Some(program) => program
                .apply(expected_revision, command, STUDIO_ACTOR, request_id)
                .map(|receipt| (expected_revision, receipt)),
            None => {
                let message = "no Super Persona project is open".to_string();
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        match outcome {
            Ok((expected, receipt)) => {
                // An idempotent replay returns the old receipt without a new
                // revision; only a genuinely new revision is unsaved state.
                if receipt.new_revision != expected {
                    self.dirty = true;
                }
                self.last_error = None;
                self.last_receipt = Some(receipt.clone());
                // Derived preview follows every committed revision (apply,
                // undo and redo all pass through here). A preview failure is
                // recorded separately and never changes the commit receipt.
                self.refresh_preview_after_commit();
                Ok(receipt)
            }
            Err(error) => {
                let message = error.to_string();
                self.last_error = Some(message.clone());
                Err(message)
            }
        }
    }

    /// Body-control snapshot stored in the program, if one is attached.
    fn body_controls_snapshot(&self) -> Option<BodyControlState> {
        self.program
            .as_ref()
            .and_then(SuperPersonaProgram::body_controls)
            .cloned()
    }

    /// Loads a local MHR starter GLB (read-only) as this session's derived
    /// preview base and evaluates the current body controls against it.
    ///
    /// The base path is canonicalised and validated by
    /// [`MhrPreviewBase::load`]; nothing is written to it. Loading a base
    /// never changes the program, its revision or its dirty flag. If no
    /// project is open yet the base is kept and `refresh_preview` produces
    /// the frame once a project is present (the Studio panel preserves the
    /// base across a project reopen).
    pub fn load_preview_base(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let base = match MhrPreviewBase::load(path) {
            Ok(base) => base,
            Err(error) => {
                self.preview_error = Some(error.clone());
                return Err(error);
            }
        };
        self.preview_base = Some(base);
        self.preview = None;
        self.macro_preview = None;
        // The derived GLB→LOD1 vertex map belongs to the previous base shape.
        self.mhr_static_model = None;
        self.preview_error = None;
        if self.program.is_some() {
            self.refresh_preview()
        } else {
            Ok(())
        }
    }

    /// Installs an already-loaded preview base (used when a Studio panel
    /// reopens a project while keeping its selected MHR base).
    pub fn set_preview_base(&mut self, base: MhrPreviewBase) -> Result<(), String> {
        self.preview_base = Some(base);
        self.preview = None;
        self.macro_preview = None;
        self.mhr_static_model = None;
        self.preview_error = None;
        if self.program.is_some() {
            self.refresh_preview()
        } else {
            Ok(())
        }
    }

    /// Drops the derived preview base/frames and the loaded MHR static model.
    /// Never touches the project.
    pub fn clear_preview(&mut self) {
        self.preview_base = None;
        self.preview = None;
        self.macro_preview = None;
        self.mhr_static_model = None;
        self.preview_error = None;
    }

    /// The loaded MHR preview base, if any.
    #[must_use]
    pub fn preview_base(&self) -> Option<&MhrPreviewBase> {
        self.preview_base.as_ref()
    }

    /// The last derived preview frame, if a base is loaded and evaluation
    /// succeeded. Never persisted; derived from the current program snapshot.
    #[must_use]
    pub fn preview(&self) -> Option<&SuperPersonaPreview> {
        self.preview.as_ref()
    }

    /// Last preview-load or preview-evaluation error, if any.
    #[must_use]
    pub fn preview_error(&self) -> Option<&str> {
        self.preview_error.as_deref()
    }

    /// Relates the state the preview evaluates (the program's `body_controls`)
    /// to the attached CharacterDocument's published `body_controls` snapshot
    /// that the Player consumes.
    ///
    /// After `PublishBodyControlsToCharacterDocument` this is
    /// [`PreviewDocumentAgreement::Matches`] (the preview source and the
    /// runtime document snapshot are identical); after a program-only edit it
    /// reports [`PreviewDocumentAgreement::Differs`] until the draft is
    /// published.
    #[must_use]
    pub fn preview_document_agreement(&self) -> PreviewDocumentAgreement {
        let Some(program) = self.program.as_ref() else {
            return PreviewDocumentAgreement::NoDocument;
        };
        let Some(document) = program.character_document() else {
            return PreviewDocumentAgreement::NoDocument;
        };
        let Some(document_state) = document.body_controls() else {
            return PreviewDocumentAgreement::DocumentHasNoBodyControls;
        };
        let program_state = program.body_controls().cloned().unwrap_or_default();
        if &program_state == document_state {
            PreviewDocumentAgreement::Matches
        } else {
            PreviewDocumentAgreement::Differs
        }
    }

    /// The loaded official MHR v1.2.2 static evaluator for the Humanoit-macro
    /// preview, if any.
    #[must_use]
    pub fn mhr_static_model(&self) -> Option<&MhrStaticPreviewModel> {
        self.mhr_static_model.as_deref()
    }

    /// Which persisted state the derived preview evaluates.
    #[must_use]
    pub fn preview_geometry_source(&self) -> PreviewGeometrySource {
        self.preview_geometry_source
    }

    /// The last derived Humanoit-macro preview frame, if the macro geometry
    /// source is active and evaluation succeeded. Never persisted.
    #[must_use]
    pub fn macro_preview(&self) -> Option<&SuperPersonaMacroPreview> {
        self.macro_preview.as_ref()
    }

    /// Loads the official MHR v1.2.2 static evaluator arrays (caller-supplied
    /// local `rig.npz` / `lod1.npz`) and derives the Studio GLB-order vertex
    /// map against the currently loaded preview base. Requires the preview
    /// base; nothing is written.
    pub fn load_mhr_static_model(
        &mut self,
        rig_npz: impl AsRef<Path>,
        lod1_npz: impl AsRef<Path>,
    ) -> Result<(), String> {
        let Some(base) = self.preview_base.as_ref() else {
            let message =
                "load the MHR preview base before loading the MHR static model".to_string();
            self.preview_error = Some(message.clone());
            return Err(message);
        };
        match MhrStaticPreviewModel::load(rig_npz, lod1_npz, base) {
            Ok(model) => {
                self.mhr_static_model = Some(Arc::new(model));
                self.preview_error = None;
                if self.program.is_some() {
                    self.refresh_preview()
                } else {
                    Ok(())
                }
            }
            Err(error) => {
                self.preview_error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Loads the official MHR v1.2.2 static arrays from the
    /// `FOREPLAY_MHR_RIG_NPZ` / `FOREPLAY_MHR_LOD1_NPZ` environment paths.
    ///
    /// Returns `Ok(false)` without changing state when either variable is
    /// unset (skip gracefully); a set path that fails to load is an error.
    pub fn load_mhr_static_model_from_env(&mut self) -> Result<bool, String> {
        match mhr_static_env_paths() {
            None => Ok(false),
            Some((rig_npz, lod1_npz)) => {
                self.load_mhr_static_model(rig_npz, lod1_npz)?;
                Ok(true)
            }
        }
    }

    /// Chooses which persisted state the derived preview evaluates and
    /// refreshes the frame. This is a pure derivation (no program change).
    pub fn set_preview_geometry_source(
        &mut self,
        source: PreviewGeometrySource,
    ) -> Result<(), String> {
        self.preview_geometry_source = source;
        self.refresh_preview()
    }

    /// Re-evaluates the currently selected persisted state (`body_controls`
    /// by default, or `humanoit_macro` when that geometry source is active)
    /// against the loaded preview base / static evaluator. This is a pure
    /// derivation: it does not call `SuperPersonaProgram::apply`, does not
    /// create a revision and does not set `dirty`.
    pub fn refresh_preview(&mut self) -> Result<(), String> {
        enum Computed {
            Body(SuperPersonaPreview),
            Macro(SuperPersonaMacroPreview),
        }
        let computed = {
            let Some(base) = self.preview_base.as_ref() else {
                self.preview = None;
                self.macro_preview = None;
                self.preview_error = None;
                return Ok(());
            };
            let Some(program) = self.program.as_ref() else {
                self.preview = None;
                self.macro_preview = None;
                let message = "no Super Persona project is open".to_string();
                self.preview_error = Some(message.clone());
                return Err(message);
            };
            let revision = program.revision();
            match self.preview_geometry_source {
                PreviewGeometrySource::BodyControls => {
                    let state = program.body_controls().cloned().unwrap_or_default();
                    base.evaluate_preview(&state, revision).map(Computed::Body)
                }
                PreviewGeometrySource::HumanoitMacro => {
                    match (program.humanoit_macro(), self.mhr_static_model.as_ref()) {
                        (None, _) => Err(
                            "Humanoit macro preview needs a persisted humanoit_macro state \
                         (set one, or switch back to the body-controls preview)"
                                .to_string(),
                        ),
                        (_, None) => Err(format!(
                            "Humanoit macro preview needs the official MHR static NPZ model; \
                         set {MHR_RIG_NPZ_ENV} and {MHR_LOD1_NPZ_ENV} and load it"
                        )),
                        (Some(state), Some(model)) => {
                            evaluate_humanoit_macro_preview(base, model, state, revision)
                                .map(Computed::Macro)
                        }
                    }
                }
            }
        };
        match computed {
            Ok(Computed::Body(preview)) => {
                self.preview = Some(preview);
                self.macro_preview = None;
                self.preview_error = None;
                Ok(())
            }
            Ok(Computed::Macro(preview)) => {
                self.preview = None;
                self.macro_preview = Some(preview);
                self.preview_error = None;
                Ok(())
            }
            Err(error) => {
                self.preview = None;
                self.macro_preview = None;
                self.preview_error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Refresh after a successful `dispatch_at`: an evaluation failure is
    /// recorded on `preview_error` but must not fail the commit.
    fn refresh_preview_after_commit(&mut self) {
        if self.preview_base.is_some() {
            let _ = self.refresh_preview();
        }
    }

    /// Whether the session has a body-control step to undo.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether the session has an undone body-control step to redo.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Current bilateral editing policy (Linked when no snapshot is attached).
    #[must_use]
    pub fn body_symmetry(&self) -> BodyControlSymmetry {
        self.program
            .as_ref()
            .and_then(SuperPersonaProgram::body_controls)
            .map_or(BodyControlSymmetry::Linked, BodyControlState::symmetry)
    }

    /// Changes the bilateral policy through a new `SetBodyControls` revision.
    /// Switching back to Linked fails (without a revision) while a pair is
    /// asymmetric.
    pub fn set_body_symmetry(
        &mut self,
        symmetry: BodyControlSymmetry,
    ) -> Result<CommitReceipt, String> {
        let mut controls = self.body_controls_snapshot().unwrap_or_default();
        if let Err(error) = controls.set_symmetry(symmetry) {
            let message = error.to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(SuperPersonaCommand::SetBodyControls { controls }, None)
    }

    /// Dispatches `SuperPersonaCommand::SetTitle` (validation lives in the
    /// program: empty/whitespace-only or >200-scalar titles are rejected
    /// without a revision).
    pub fn set_title(&mut self, title: &str) -> Result<CommitReceipt, String> {
        self.apply(
            SuperPersonaCommand::SetTitle {
                title: title.to_owned(),
            },
            None,
        )
    }

    /// Opens and source-verifies a CharacterDocument (`CharacterDocument::open`)
    /// and dispatches `SuperPersonaCommand::AttachCharacterDocument`. A missing
    /// document/GLB or a mismatched GLB receipt is reported before any revision.
    pub fn attach_character_document(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let path = path.as_ref();
        let document = match CharacterDocument::open(path) {
            Ok(document) => document,
            Err(error) => {
                let message = format!(
                    "could not open CharacterDocument '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let receipt = self.apply(
            SuperPersonaCommand::AttachCharacterDocument { document },
            None,
        )?;
        self.character_document_path =
            Some(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
        Ok(receipt)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterDocument`.
    pub fn clear_character_document(&mut self) -> Result<CommitReceipt, String> {
        let receipt = self.apply(SuperPersonaCommand::ClearCharacterDocument, None)?;
        self.character_document_path = None;
        Ok(receipt)
    }

    /// Current face-pose preset stored on the attached CharacterDocument, if any.
    #[must_use]
    pub fn character_face_pose(&self) -> Option<CharacterFacePose> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .and_then(CharacterDocument::face_pose)
    }

    /// Current rights ledger stored on the attached CharacterDocument, if any.
    #[must_use]
    pub fn character_rights_ledger(&self) -> Option<&RightsLedger> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .and_then(|document| document.rights_ledger())
    }

    /// Dispatches `SuperPersonaCommand::SetCharacterFacePose` with one of the
    /// four typed named presets (`CharacterFacePose::ALL`). Requires an attached
    /// CharacterDocument.
    pub fn set_character_face_pose(
        &mut self,
        pose: CharacterFacePose,
    ) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::SetCharacterFacePose { pose }, None)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterFacePose`.
    pub fn clear_character_face_pose(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ClearCharacterFacePose, None)
    }

    /// Parses a `RightsLedger` JSON document into the typed ledger and
    /// dispatches `SuperPersonaCommand::SetCharacterRightsLedger`. The program
    /// validates ledger integrity (map key vs record asset id, asset-id syntax)
    /// before commit; licence ids are stored as authored and judged by the
    /// export gate, not rejected here.
    pub fn set_character_rights_ledger_json(
        &mut self,
        json: &str,
    ) -> Result<CommitReceipt, String> {
        let ledger: RightsLedger = match serde_json::from_str(json) {
            Ok(ledger) => ledger,
            Err(error) => {
                let message = format!("could not parse character rights ledger JSON: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(
            SuperPersonaCommand::SetCharacterRightsLedger { ledger },
            None,
        )
    }

    /// Reads a rights ledger JSON file, parses it into the typed
    /// `RightsLedger`, and dispatches `SetCharacterRightsLedger`.
    pub fn set_character_rights_ledger_from_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let path = path.as_ref();
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(error) => {
                let message = format!(
                    "could not read character rights ledger JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let ledger: RightsLedger = match serde_json::from_str(&json) {
            Ok(ledger) => ledger,
            Err(error) => {
                let message = format!(
                    "could not parse character rights ledger JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(
            SuperPersonaCommand::SetCharacterRightsLedger { ledger },
            None,
        )
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterRightsLedger`.
    pub fn clear_character_rights_ledger(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ClearCharacterRightsLedger, None)
    }

    /// The validated authored-groom receipt attached to the CharacterDocument,
    /// if any.
    #[must_use]
    pub fn character_authored_groom(&self) -> Option<&CharacterGroomReceipt> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .and_then(|document| document.authored_groom())
    }

    /// Validates the two authored-groom sidecar files through
    /// [`CharacterDocument::validated_authored_groom`] and dispatches
    /// `SuperPersonaCommand::SetCharacterAuthoredGroom` with the resulting
    /// receipt.
    ///
    /// The paths are **relative to the attached CharacterDocument's folder**
    /// (the document file must have been attached through
    /// `attach_character_document`). Validation reads the actual `pgbind` and
    /// `pgdraw` bytes, requires both to resolve inside the document folder,
    /// checks the document's source GLB digest and decodes the authored groom
    /// packet. Any failure returns an error and leaves the program revision,
    /// document and ledger unchanged. No files are written.
    pub fn set_character_authored_groom(
        &mut self,
        binding_relative_path: &str,
        curves_relative_path: &str,
    ) -> Result<CommitReceipt, String> {
        let Some(program) = self.program.as_ref() else {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document) = program.character_document().cloned() else {
            let message = "no CharacterDocument is attached".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document_file) = self.character_document_path.clone() else {
            let message =
                "attach the CharacterDocument from its file before setting an authored groom"
                    .to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let binding_relative_path = binding_relative_path.trim();
        let curves_relative_path = curves_relative_path.trim();
        if binding_relative_path.is_empty() || curves_relative_path.is_empty() {
            let message =
                "enter a .pgbind and a .pgdraw path relative to the CharacterDocument folder"
                    .to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let binding = Path::new(binding_relative_path);
        let curves = Path::new(curves_relative_path);
        if binding.is_absolute() || curves.is_absolute() {
            let message =
                "authored groom paths must be relative to the CharacterDocument folder".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let Some(base) = document_file.parent() else {
            let message =
                "the CharacterDocument path has no folder for authored groom sidecars".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let receipt = match document.validated_authored_groom(
            &document_file,
            &base.join(binding),
            &base.join(curves),
        ) {
            Ok(receipt) => receipt,
            Err(error) => {
                let message = format!("could not validate authored groom: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(
            SuperPersonaCommand::SetCharacterAuthoredGroom { groom: receipt },
            None,
        )
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterAuthoredGroom`.
    pub fn clear_character_authored_groom(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ClearCharacterAuthoredGroom, None)
    }

    /// All validated garment attachments on the attached CharacterDocument by
    /// garment id, if a document is attached.
    #[must_use]
    pub fn character_garments(&self) -> Option<&BTreeMap<String, CharacterGarmentAttachment>> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .map(CharacterDocument::garment_attachments)
    }

    /// One validated garment attachment by garment id.
    #[must_use]
    pub fn character_garment(&self, garment_id: &str) -> Option<&CharacterGarmentAttachment> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .and_then(|document| document.garment_attachment(garment_id))
    }

    /// Validates one garment GLB sidecar through
    /// [`CharacterDocument::validated_garment_attachment`] and dispatches
    /// `SuperPersonaCommand::SetCharacterGarment` with the resulting receipt.
    ///
    /// The path is **relative to the attached CharacterDocument's folder** (the
    /// document file must have been attached through
    /// `attach_character_document`). Validation reads the actual GLB bytes,
    /// requires the canonical sidecar to resolve inside the document folder,
    /// checks the skinned-triangle garment GLB structure and garment-id syntax,
    /// then pins relative path, SHA-256 and byte count. Any failure returns an
    /// error and leaves the program revision, document and ledger unchanged.
    /// No files are written.
    pub fn set_character_garment(
        &mut self,
        garment_id: &str,
        garment_glb_relative_path: &str,
    ) -> Result<CommitReceipt, String> {
        let Some(program) = self.program.as_ref() else {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document) = program.character_document().cloned() else {
            let message = "no CharacterDocument is attached".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document_file) = self.character_document_path.clone() else {
            let message =
                "attach the CharacterDocument from its file before setting a garment".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let garment_id = garment_id.trim();
        let garment_glb_relative_path = garment_glb_relative_path.trim();
        if garment_id.is_empty() {
            let message = "enter a garment id".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        if garment_glb_relative_path.is_empty() {
            let message = "enter a .glb path relative to the CharacterDocument folder".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let garment_path = Path::new(garment_glb_relative_path);
        if garment_path.is_absolute() {
            let message =
                "garment .glb path must be relative to the CharacterDocument folder".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let Some(base) = document_file.parent() else {
            let message =
                "the CharacterDocument path has no folder for garment sidecars".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let attachment = match document.validated_garment_attachment(
            &document_file,
            garment_id,
            &base.join(garment_path),
        ) {
            Ok(attachment) => attachment,
            Err(error) => {
                let message = format!("could not validate garment attachment: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(
            SuperPersonaCommand::SetCharacterGarment {
                garment: attachment,
            },
            None,
        )
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterGarment { garment_id }`.
    /// An unknown id is a program validation error; the sidecar file is not
    /// deleted.
    pub fn clear_character_garment(&mut self, garment_id: &str) -> Result<CommitReceipt, String> {
        let garment_id = garment_id.trim();
        if garment_id.is_empty() {
            let message = "enter a garment id to clear".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(
            SuperPersonaCommand::ClearCharacterGarment {
                garment_id: garment_id.to_string(),
            },
            None,
        )
    }

    /// Validated animation clip attachments on the attached CharacterDocument,
    /// by exact source clip name.
    #[must_use]
    pub fn animation_clips(&self) -> Option<&BTreeMap<String, CharacterAnimationClip>> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .map(CharacterDocument::animation_clips)
    }

    /// One validated animation clip by its exact source clip name.
    #[must_use]
    pub fn animation_clip(&self, clip_name: &str) -> Option<&CharacterAnimationClip> {
        self.program
            .as_ref()
            .and_then(|program| program.character_document())
            .and_then(|document| document.animation_clip(clip_name))
    }

    /// Validates a named animation clip of the attached CharacterDocument's
    /// source GLB through `CharacterDocument::validated_animation_clip` and
    /// dispatches `SetCharacterAnimationClip { clip }`.
    ///
    /// Requires an attached CharacterDocument and the document file path
    /// recorded by `attach_character_document`. A missing/duplicate name or a
    /// broken clip structure fails with an error and no revision change.
    pub fn set_character_animation_clip(
        &mut self,
        clip_name: &str,
    ) -> Result<CommitReceipt, String> {
        let Some(program) = self.program.as_ref() else {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document) = program.character_document().cloned() else {
            let message = "no CharacterDocument is attached".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(document_file) = self.character_document_path.clone() else {
            let message =
                "attach the CharacterDocument from its file before validating an animation clip"
                    .to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let clip_name = clip_name.trim();
        if clip_name.is_empty() {
            let message = "enter an animation clip name".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let clip = match document.validated_animation_clip(&document_file, clip_name) {
            Ok(clip) => clip,
            Err(error) => {
                let message = format!("could not validate animation clip: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(
            SuperPersonaCommand::SetCharacterAnimationClip { clip },
            None,
        )
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterAnimationClip
    /// { clip_name }`. An unknown name is a program validation error.
    pub fn clear_character_animation_clip(
        &mut self,
        clip_name: &str,
    ) -> Result<CommitReceipt, String> {
        let clip_name = clip_name.trim();
        if clip_name.is_empty() {
            let message = "enter an animation clip name to clear".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(
            SuperPersonaCommand::ClearCharacterAnimationClip {
                clip_name: clip_name.to_string(),
            },
            None,
        )
    }

    /// The topology-validated identity sculpt snapshot stored on the project, if
    /// any.
    #[must_use]
    pub fn identity_sculpt(&self) -> Option<&SuperPersonaIdentitySculpt> {
        self.program
            .as_ref()
            .and_then(|program| program.snapshot().identity_sculpt.as_ref())
    }

    /// Parses a `SuperPersonaIdentitySculpt` JSON object (four arrays: `rest`,
    /// `triangles`, `sculpt_positions`, `sculpt_triangles`) and dispatches
    /// `SuperPersonaCommand::SetIdentitySculpt`. The program validates the
    /// topology contract before commit; a mismatch is a typed
    /// `TopologyMismatch` error with no revision change.
    pub fn set_identity_sculpt_json(&mut self, json: &str) -> Result<CommitReceipt, String> {
        let sculpt: SuperPersonaIdentitySculpt = match serde_json::from_str(json) {
            Ok(sculpt) => sculpt,
            Err(error) => {
                let message = format!("could not parse identity sculpt JSON: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::SetIdentitySculpt { sculpt }, None)
    }

    /// Reads a `SuperPersonaIdentitySculpt` JSON file and dispatches
    /// `SuperPersonaCommand::SetIdentitySculpt`.
    pub fn set_identity_sculpt_from_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let path = path.as_ref();
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(error) => {
                let message = format!(
                    "could not read identity sculpt JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let sculpt: SuperPersonaIdentitySculpt = match serde_json::from_str(&json) {
            Ok(sculpt) => sculpt,
            Err(error) => {
                let message = format!(
                    "could not parse identity sculpt JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::SetIdentitySculpt { sculpt }, None)
    }

    /// The document-local provider job ledger stored on the project, if any.
    #[must_use]
    pub fn provider_job_ledger(&self) -> Option<&ProviderJobLedger> {
        self.program
            .as_ref()
            .and_then(|program| program.snapshot().provider_job_ledger.as_ref())
    }

    /// Parses a `ProviderJobLedger` JSON object and dispatches
    /// `SuperPersonaCommand::BeginProviderJobSubmission { ledger, job_id,
    /// exact_request }`, with `exact_request.as_bytes()` as the exact request
    /// bytes. The program requires the ledger's job to be Approved and the
    /// request bytes to match its `payload_digest`.
    pub fn begin_provider_job_submission_json(
        &mut self,
        ledger_json: &str,
        job_id: &str,
        exact_request: &str,
    ) -> Result<CommitReceipt, String> {
        let ledger: ProviderJobLedger = match serde_json::from_str(ledger_json) {
            Ok(ledger) => ledger,
            Err(error) => {
                let message = format!("could not parse provider job ledger JSON: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let job_id = job_id.trim();
        if job_id.is_empty() {
            let message = "enter a provider job id".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger,
                job_id: job_id.to_string(),
                exact_request: exact_request.as_bytes().to_vec(),
            },
            None,
        )
    }

    /// Reads a `ProviderJobLedger` JSON file and dispatches
    /// `BeginProviderJobSubmission` with the job id and exact request text.
    pub fn begin_provider_job_submission_from_path(
        &mut self,
        ledger_path: impl AsRef<Path>,
        job_id: &str,
        exact_request: &str,
    ) -> Result<CommitReceipt, String> {
        let ledger_path = ledger_path.as_ref();
        let ledger_json = match std::fs::read_to_string(ledger_path) {
            Ok(json) => json,
            Err(error) => {
                let message = format!(
                    "could not read provider job ledger JSON '{}': {error}",
                    ledger_path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let ledger: ProviderJobLedger = match serde_json::from_str(&ledger_json) {
            Ok(ledger) => ledger,
            Err(error) => {
                let message = format!(
                    "could not parse provider job ledger JSON '{}': {error}",
                    ledger_path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let job_id = job_id.trim();
        if job_id.is_empty() {
            let message = "enter a provider job id".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger,
                job_id: job_id.to_string(),
                exact_request: exact_request.as_bytes().to_vec(),
            },
            None,
        )
    }

    /// The on-disk CharacterDocument file last attached through
    /// `attach_character_document` (the source of the pinned scene reference).
    #[must_use]
    pub fn character_document_path(&self) -> Option<&Path> {
        self.character_document_path.as_deref()
    }

    /// The LOD tier the next Super Persona scene placement will pin.
    #[must_use]
    pub fn selected_lod(&self) -> PersonaLodTier {
        self.selected_lod
    }

    /// Chooses the LOD tier the next scene placement writes into the node's
    /// `persona_lod_tier` scene-reference property. This is an editor-level
    /// placement preference, not a SuperPersonaProgram revision.
    pub fn set_selected_lod(&mut self, tier: PersonaLodTier) {
        self.selected_lod = tier;
    }

    /// Whether an attached CharacterDocument (and the file path it was opened
    /// from) is available for a scene placement command.
    #[must_use]
    pub fn can_place_character_in_scene(&self) -> bool {
        self.program
            .as_ref()
            .is_some_and(|program| program.character_document().is_some())
            && self.character_document_path.is_some()
    }

    /// Builds the `EditorCommand::InsertNode` that places the attached
    /// CharacterDocument revision in `scene` as a stable scene reference.
    ///
    /// The node carries the existing scene-reference properties
    /// `persona_document` (the document path relative to the scene file) and
    /// `persona_document_revision` (the CharacterDocument revision), plus
    /// `persona_lod_tier` from [`SuperPersonaSession::selected_lod`] (the
    /// default `HeroLod0` survives reloads as that exact wire name). The
    /// command is checked with `CharacterDocument::resolve_scene_reference`:
    /// the exact pinned revision must resolve from the scene folder and equal
    /// the attached snapshot. The document must live inside the scene folder.
    ///
    /// Building the command does not mutate the scene, the program or the
    /// document. The caller must dispatch it through the editor's existing
    /// `EditorCommand` journal (`ForeplayEditorApp::execute_command`).
    pub fn scene_placement_command(
        &self,
        scene: &IrScene,
        scene_file: &Path,
    ) -> Result<EditorCommand, String> {
        let Some(program) = self.program.as_ref() else {
            return Err("no Super Persona project is open".to_string());
        };
        let Some(document) = program.character_document() else {
            return Err("no CharacterDocument is attached".to_string());
        };
        let Some(document_path) = self.character_document_path.as_deref() else {
            return Err(
                "the CharacterDocument path is not recorded (re-attach the document from its file)"
                    .to_string(),
            );
        };
        let directory = scene_file
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|error| format!("could not resolve the scene folder: {error}"))?;
        let canonical = document_path
            .canonicalize()
            .map_err(|error| format!("could not resolve the CharacterDocument: {error}"))?;
        let relative = canonical.strip_prefix(&directory).map_err(|_| {
            "place the CharacterDocument inside the scene folder to keep the reference portable"
                .to_string()
        })?;
        let relative = relative
            .iter()
            .map(|part| part.to_str())
            .collect::<Option<Vec<_>>>()
            .ok_or("the CharacterDocument path must be valid Unicode")?
            .join("/");
        let revision = document.revision();
        let (resolved, _) =
            CharacterDocument::resolve_scene_reference(scene_file, &relative, revision).map_err(
                |error| {
                    format!(
                        "the attached CharacterDocument revision {revision} is not published at '{relative}' in the scene folder: {error}. Publish that revision to the document file (or re-attach the current file) before placing it."
                    )
                },
            )?;
        if &resolved != document {
            return Err(format!(
                "the attached CharacterDocument snapshot does not match the published revision {revision} at '{relative}'"
            ));
        }
        let index = scene
            .nodes
            .keys()
            .map(|node| node.index)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or("scene has no free node IDs")?;
        let id = NodeId::new(index, 1).ok_or("invalid character node ID")?;
        let offset = scene
            .nodes
            .values()
            .filter(|node| crate::worldcraft::persona_sandbox::is_person(node))
            .count() as f32
            * 1.3;
        let properties = BTreeMap::from([
            (
                crate::worldcraft::persona_sandbox::DOCUMENT.to_string(),
                IrValue::String(relative),
            ),
            (
                crate::worldcraft::persona_sandbox::DOCUMENT_REVISION.to_string(),
                IrValue::I64(revision as i64),
            ),
            (
                SCENE_LOD_TIER.to_string(),
                IrValue::String(selected_lod_tier_name(self.selected_lod).to_string()),
            ),
            (
                "position".to_string(),
                IrValue::Vec3([offset, 1.78 * 0.5, 1.5]),
            ),
            ("scale".to_string(), IrValue::Vec3([1.78; 3])),
        ]);
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name: document.source().provenance.label.clone(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties,
                groups: vec!["persona".into()],
            },
        })
    }

    /// Current embedded look specification, if any.
    #[must_use]
    pub fn look(&self) -> Option<&MhpkgLookSpec> {
        self.program.as_ref().and_then(SuperPersonaProgram::look)
    }

    /// Reads a look-settings JSON file, parses it into the typed
    /// [`MhpkgLookSpec`] with `MhpkgLookSpec::from_json_str` (rejecting missing
    /// or wrong fields and any schema other than `foreplay.mhpkg-look/1`), then
    /// dispatches `SuperPersonaCommand::ReplaceLook`.
    ///
    /// The program validates the schema again before committing. A missing
    /// file, invalid JSON or wrong schema returns the error and creates no
    /// revision.
    pub fn replace_look_from_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let path = path.as_ref();
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(error) => {
                let message = format!("could not read look JSON '{}': {error}", path.display());
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let look = match MhpkgLookSpec::from_json_str(&json) {
            Ok(look) => look,
            Err(error) => {
                let message = format!("could not parse look JSON '{}': {error}", path.display());
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::ReplaceLook { look }, None)
    }

    /// Current Humanoit 29-control MHR macro snapshot, if any. It is a
    /// separate state from the 128-control `body_controls` snapshot.
    #[must_use]
    pub fn humanoit_macro(&self) -> Option<&HumanoitMacroState> {
        self.program
            .as_ref()
            .and_then(SuperPersonaProgram::humanoit_macro)
    }

    /// Parses a `foreplay.persona.humanoit-body-macro/1` JSON document into the
    /// typed [`HumanoitMacroState`] (unknown schema tags and out-of-range
    /// override values are rejected by its deserializer) and dispatches
    /// `SuperPersonaCommand::SetHumanoitMacro`.
    pub fn set_humanoit_macro_json(&mut self, json: &str) -> Result<CommitReceipt, String> {
        let state: HumanoitMacroState = match serde_json::from_str(json) {
            Ok(state) => state,
            Err(error) => {
                let message = format!("could not parse Humanoit macro JSON: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::SetHumanoitMacro { state }, None)
    }

    /// Reads a Humanoit macro state JSON file (schema
    /// `foreplay.persona.humanoit-body-macro/1`, sparse `values` overrides),
    /// parses it into [`HumanoitMacroState`] and dispatches
    /// `SuperPersonaCommand::SetHumanoitMacro`. A missing/invalid file or a
    /// wrong schema leaves the program unchanged.
    pub fn set_humanoit_macro_from_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let path = path.as_ref();
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(error) => {
                let message = format!(
                    "could not read Humanoit macro JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        let state: HumanoitMacroState = match serde_json::from_str(&json) {
            Ok(state) => state,
            Err(error) => {
                let message = format!(
                    "could not parse Humanoit macro JSON '{}': {error}",
                    path.display()
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::SetHumanoitMacro { state }, None)
    }

    /// Dispatches `SuperPersonaCommand::ResetHumanoitMacro` (upstream defaults:
    /// `height=173`, all others 0) while keeping the macro snapshot attached.
    pub fn reset_humanoit_macro(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ResetHumanoitMacro, None)
    }

    /// Dispatches `SuperPersonaCommand::ClearHumanoitMacro` (removes the
    /// program-level Humanoit macro snapshot; all macros become absent).
    pub fn clear_humanoit_macro(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ClearHumanoitMacro, None)
    }

    /// Dispatches `SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument`:
    /// the program copies its Humanoit macro snapshot into the attached
    /// CharacterDocument (it requires both; `body_controls`, the legacy control
    /// map and the project-level macro snapshot are left untouched).
    pub fn publish_humanoit_macro_to_character_document(
        &mut self,
    ) -> Result<CommitReceipt, String> {
        self.apply(
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument,
            None,
        )
    }

    /// Parses a JSON object of `control/name -> number` and dispatches
    /// `SuperPersonaCommand::SetCharacterControls` (the program rejects it
    /// without an attached CharacterDocument; the document validates key/value
    /// syntax and revision-bumps the embedded snapshot).
    pub fn set_character_controls_json(&mut self, json: &str) -> Result<CommitReceipt, String> {
        let controls: BTreeMap<String, f32> = match serde_json::from_str(json) {
            Ok(controls) => controls,
            Err(error) => {
                let message = format!(
                    "character controls JSON must be an object of control name -> number: {error}"
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.apply(SuperPersonaCommand::SetCharacterControls { controls }, None)
    }

    /// Dispatches `SuperPersonaCommand::PublishBodyControlsToCharacterDocument`:
    /// the program copies its current body-control snapshot into the attached
    /// CharacterDocument via `CharacterDocument::with_revised_body_controls`
    /// (program validation requires both to be attached; the project's own
    /// body-control snapshot is unchanged).
    pub fn publish_body_controls_to_character_document(&mut self) -> Result<CommitReceipt, String> {
        self.apply(
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
            None,
        )
    }

    /// Commits a full editable-state snapshot as the next revision on the
    /// append-only ledger and persists it.
    ///
    /// The target is validated through the program's own loader before any
    /// write. The current on-disk revision is checked with
    /// `check_file_freshness` and then re-checked under the same publication
    /// lock `SuperPersonaProgram::save` uses, so an external writer is never
    /// overwritten (a mismatch returns a stale-revision error and leaves both
    /// the file and the session state unchanged). The restored project is
    /// reopened so the session again holds a file-bound program.
    fn restore_editable_state(
        &mut self,
        target: SuperPersonaEditableState,
    ) -> Result<CommitReceipt, String> {
        if self.program.is_none() {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let Some(path) = self.path.clone() else {
            let message = "no Super Persona project path to restore".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let project_file = project_file_path(&path);
        // Flush the current in-memory revision through the program's own save
        // first. Its freshness check rejects an external writer, and the
        // on-disk revision then equals `previous_revision` for the lock recheck
        // below even when the Studio had not saved the latest command yet.
        if let Err(error) = self.save() {
            let message = format!("could not undo: {error}");
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let program = self.program.as_ref().expect("checked just above");
        let before_project = program.snapshot().clone();
        let before = current_editable_state(program);
        let previous_revision = before_project.revision;
        let Some(new_revision) = previous_revision.checked_add(1) else {
            let message = "Super Persona revision overflow".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let changed = changed_components(&before, &target);
        let invalidated_derived: Vec<String> = changed
            .iter()
            .filter(|part| {
                matches!(
                    part.as_str(),
                    "look" | "character" | "body_controls" | "humanoit_macro" | "identity_sculpt"
                )
            })
            .cloned()
            .collect();
        let receipt = CommitReceipt {
            previous_revision,
            new_revision,
            actor: "undo".to_string(),
            request_id: None,
            changed_components: changed,
            invalidated_derived,
            evaluation_digest: None,
            warnings: before_project.warnings.clone(),
            unresolved: Vec::new(),
            evidence_id: format!("{}@{new_revision}", before_project.project_id),
        };
        let record = SuperPersonaRevisionRecord {
            revision: new_revision,
            parent_revision: Some(previous_revision),
            change: SuperPersonaChange::Undo {
                undone_revision: previous_revision,
            },
            actor: "undo".to_string(),
            request_id: None,
            before,
            receipt: receipt.clone(),
        };
        let mut project = before_project;
        project.title = target.title;
        project.look = target.look;
        project.character_document = target.character_document;
        project.body_controls = target.body_controls;
        project.humanoit_macro = target.humanoit_macro;
        project.identity_sculpt = target.identity_sculpt;
        project.provider_job_ledger = target.provider_job_ledger;
        project.revision = new_revision;
        project.parent_revision = Some(previous_revision);
        project.edit_log.commands.push(record);

        if let Err(error) = SuperPersonaProgram::from_project(project.clone()) {
            let message = format!("could not restore Super Persona state: {error}");
            self.last_error = Some(message.clone());
            return Err(message);
        }
        let text = match project.to_json_pretty() {
            Ok(text) => text,
            Err(error) => {
                let message = format!("could not serialize restored Super Persona state: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };

        let parent = project_file
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let lock_path = parent.join(".super-persona-publication.lock");
        let lock = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(lock) => lock,
            Err(error) => {
                let message = format!("could not lock the Super Persona project: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        if let Err(error) = lock.lock() {
            let message = format!("could not lock the Super Persona project: {error}");
            self.last_error = Some(message.clone());
            return Err(message);
        }
        match SuperPersonaProject::from_json_path(&project_file) {
            Ok(on_disk) if on_disk.revision == previous_revision => {}
            Ok(on_disk) => {
                let message = format!(
                    "could not undo: stale revision: expected {previous_revision}, actual {}",
                    on_disk.revision
                );
                self.last_error = Some(message.clone());
                return Err(message);
            }
            Err(error) => {
                let message =
                    format!("could not read the Super Persona project before undo: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        }
        if let Err(error) = std::fs::write(&project_file, text) {
            let message = format!("could not write the restored Super Persona project: {error}");
            self.last_error = Some(message.clone());
            return Err(message);
        }
        drop(lock);

        let reopened = match SuperPersonaProgram::open(&project_file) {
            Ok(reopened) => reopened,
            Err(error) => {
                let message =
                    format!("could not reopen the restored Super Persona project: {error}");
                self.last_error = Some(message.clone());
                return Err(message);
            }
        };
        self.program = Some(reopened);
        self.last_receipt = Some(receipt.clone());
        self.last_error = None;
        self.dirty = false;
        self.refresh_preview_after_commit();
        Ok(receipt)
    }

    /// Undoes the most recent Studio step over the whole editable state
    /// (title, look, CharacterDocument, body controls, Humanoit macro) as a new
    /// revision on the append-only ledger. History is never rewritten.
    pub fn undo(&mut self) -> Result<CommitReceipt, String> {
        let Some(target) = self.undo_stack.pop() else {
            let message = "nothing to undo".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(current) = self.editable_state() else {
            self.undo_stack.push(target);
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        match self.restore_editable_state(target.clone()) {
            Ok(receipt) => {
                self.redo_stack.push(current);
                Ok(receipt)
            }
            Err(error) => {
                self.undo_stack.push(target);
                Err(error)
            }
        }
    }

    /// Redoes the most recently undone Studio step by restoring its full
    /// editable-state snapshot as a new revision through the ledger.
    pub fn redo(&mut self) -> Result<CommitReceipt, String> {
        let Some(target) = self.redo_stack.pop() else {
            let message = "nothing to redo".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(current) = self.editable_state() else {
            self.redo_stack.push(target);
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        match self.restore_editable_state(target.clone()) {
            Ok(receipt) => {
                self.undo_stack.push(current);
                Ok(receipt)
            }
            Err(error) => {
                self.redo_stack.push(target);
                Err(error)
            }
        }
    }

    /// Dispatches `SetBodyControls` with the open project's body controls
    /// updated for `control`. Returns the program's commit receipt.
    pub fn apply_body_control(
        &mut self,
        control: BodyControlId,
        value: f32,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, String> {
        let mut controls: BodyControlState = self
            .program
            .as_ref()
            .and_then(SuperPersonaProgram::body_controls)
            .cloned()
            .unwrap_or_default();
        if let Err(error) = controls.set(control, value) {
            let message = error.to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        }
        self.apply(
            SuperPersonaCommand::SetBodyControls { controls },
            request_id,
        )
    }

    /// Dispatches `ResetBodyControls` (all-neutral, linked snapshot).
    pub fn reset_body_controls(
        &mut self,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ResetBodyControls, request_id)
    }

    /// Dispatches `ClearBodyControls` (removes the attached body-control
    /// snapshot; every control falls back to its registry default).
    pub fn clear_body_controls(&mut self) -> Result<CommitReceipt, String> {
        self.apply(SuperPersonaCommand::ClearBodyControls, None)
    }

    /// Writes the full project (revision, parent, edit log) back to the path
    /// it was opened from.
    pub fn save(&mut self) -> Result<PathBuf, String> {
        let Some(program) = self.program.as_ref() else {
            let message = "no Super Persona project is open".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        let Some(path) = self.path.clone() else {
            let message = "no Super Persona project path to save to".to_string();
            self.last_error = Some(message.clone());
            return Err(message);
        };
        match program.save(&path) {
            Ok(written) => {
                self.dirty = false;
                self.last_error = None;
                Ok(written)
            }
            Err(error) => {
                let message = format!("could not save Super Persona project: {error}");
                self.last_error = Some(message.clone());
                Err(message)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    const LOOK_FIXTURE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mhpkg_look_valid.json"
    ));

    const RIGHTS_LEDGER_JSON: &str = r#"{"entries":{"assets/hero.glb":{"asset_id":"assets/hero.glb","license_id":"LicenseRef-Foreplay-Original","redistribution":"redistributable"}}}"#;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "foreplay-editor-super-persona-{}-{label}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn saved_project(label: &str) -> (TempDir, PathBuf) {
        let dir = TempDir::new(label);
        let program = SuperPersonaProgram::new_project("Studio Adoption").unwrap();
        let file = program.save(&dir.path).unwrap();
        (dir, file)
    }

    #[test]
    fn studio_session_opens_applies_and_persists_the_programs_receipt() {
        let (_dir, file) = saved_project("roundtrip");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        assert_eq!(session.revision(), Some(0));
        assert_eq!(session.title(), Some("Studio Adoption"));
        assert!(!session.is_dirty());
        assert_eq!(
            session.body_control_value(STUDIO_BODY_CONTROL),
            STUDIO_BODY_CONTROL.spec().default
        );

        let receipt = session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.8, Some("studio-muscle-1"))
            .unwrap();
        assert_eq!(receipt.previous_revision, 0);
        assert_eq!(receipt.new_revision, 1);
        assert_eq!(receipt.actor, STUDIO_ACTOR);
        assert_eq!(receipt.request_id.as_deref(), Some("studio-muscle-1"));
        assert_eq!(
            receipt.changed_components,
            vec!["body_controls".to_string()]
        );
        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.body_control_value(STUDIO_BODY_CONTROL), 0.8);
        assert_eq!(session.last_receipt(), Some(&receipt));
        assert!(session.is_dirty());

        // Same request id + same command returns the original receipt and
        // does not create another revision.
        let replay = session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.8, Some("studio-muscle-1"))
            .unwrap();
        assert_eq!(replay, receipt);
        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.program().unwrap().history().len(), 1);

        let written = session.save().unwrap();
        assert_eq!(written, file);
        assert!(!session.is_dirty());

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 1);
        assert_eq!(reloaded.project().title, "Studio Adoption");
        assert_eq!(
            reloaded.body_controls().unwrap().value(STUDIO_BODY_CONTROL),
            0.8
        );
        let record = reloaded.history().last().unwrap();
        assert_eq!(record.actor, STUDIO_ACTOR);
        assert_eq!(record.request_id.as_deref(), Some("studio-muscle-1"));
        assert_eq!(record.receipt, receipt);

        let reset = session.reset_body_controls(Some("studio-reset-1")).unwrap();
        assert_eq!(reset.previous_revision, 1);
        assert_eq!(reset.new_revision, 2);
        assert_eq!(session.revision(), Some(2));
        assert_eq!(
            session.body_control_value(STUDIO_BODY_CONTROL),
            STUDIO_BODY_CONTROL.spec().default
        );
        assert_eq!(
            session
                .program()
                .unwrap()
                .body_controls()
                .unwrap()
                .override_count(),
            0
        );
        session.save().unwrap();
        assert_eq!(SuperPersonaProgram::open(&file).unwrap().revision(), 2);
    }

    #[test]
    fn stale_expected_revision_is_rejected_without_mutating_the_project() {
        let (_dir, file) = saved_project("stale");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.8, None)
            .unwrap();
        assert_eq!(session.revision(), Some(1));
        let before = session.program().unwrap().snapshot().clone();

        let mut controls = session.program().unwrap().body_controls().cloned().unwrap();
        controls.set(STUDIO_BODY_CONTROL, 0.9).unwrap();
        let error = session
            .apply_at(0, SuperPersonaCommand::SetBodyControls { controls }, None)
            .unwrap_err();
        assert!(error.contains("stale revision"), "{error}");
        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.body_control_value(STUDIO_BODY_CONTROL), 0.8);
        assert_eq!(session.program().unwrap().snapshot(), &before);
        assert_eq!(session.last_error(), Some(error.as_str()));

        // Retrying against the fresh revision succeeds and reports a receipt.
        let receipt = session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.9, None)
            .unwrap();
        assert_eq!(receipt.previous_revision, 1);
        assert_eq!(receipt.new_revision, 2);
    }

    #[test]
    fn applying_without_an_open_project_reports_the_error() {
        let mut session = SuperPersonaSession::default();
        let error = session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.8, None)
            .unwrap_err();
        assert!(
            error.contains("no Super Persona project is open"),
            "{error}"
        );
        assert_eq!(session.revision(), None);
        assert!(session.save().is_err());
    }

    #[test]
    fn undo_redo_walk_body_control_revisions_and_survive_reload() {
        use super_persona::SuperPersonaChange;

        let (_dir, file) = saved_project("undo-redo");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        assert!(!session.can_undo());
        assert!(!session.can_redo());

        let first = session
            .apply_body_control(BodyControlId::BuildMuscleMass, 0.8, None)
            .unwrap();
        let second = session
            .apply_body_control(BodyControlId::ProportionHeight, 5.0, None)
            .unwrap();
        let third = session
            .apply_body_control(BodyControlId::HandLeftLength, 1.0, None)
            .unwrap();
        assert_eq!(
            [first.new_revision, second.new_revision, third.new_revision],
            [1, 2, 3]
        );
        assert_eq!(session.revision(), Some(3));
        assert!(session.can_undo());
        assert!(!session.can_redo());

        // Linked symmetry mirrors the left control onto its right partner.
        assert_eq!(
            session.body_control_value(BodyControlId::HandRightLength),
            1.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandLeftLength),
            1.0
        );

        // Undo reverts one full editable-state step per new revision.
        let undo = session.undo().unwrap();
        assert_eq!((undo.previous_revision, undo.new_revision), (3, 4));
        assert_eq!(undo.actor, "undo");
        assert_eq!(undo.changed_components, vec!["body_controls".to_string()]);
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            5.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::BuildMuscleMass),
            0.8
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandLeftLength),
            0.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandRightLength),
            0.0
        );
        assert!(matches!(
            &session.program().unwrap().history()[3].change,
            SuperPersonaChange::Undo { undone_revision: 3 }
        ));

        let undo = session.undo().unwrap();
        assert_eq!((undo.previous_revision, undo.new_revision), (4, 5));
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            0.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::BuildMuscleMass),
            0.8
        );

        let undo = session.undo().unwrap();
        assert_eq!((undo.previous_revision, undo.new_revision), (5, 6));
        assert_eq!(session.program().unwrap().body_controls(), None);
        assert_eq!(
            session.body_control_value(BodyControlId::BuildMuscleMass),
            BodyControlId::BuildMuscleMass.spec().default
        );
        assert!(!session.can_undo());
        let error = session.undo().unwrap_err();
        assert!(error.contains("nothing to undo"), "{error}");
        assert_eq!(session.revision(), Some(6));
        assert!(session.can_redo());

        // Redo restores each undone step as its own new revision.
        let redo = session.redo().unwrap();
        assert_eq!((redo.previous_revision, redo.new_revision), (6, 7));
        assert_eq!(
            session.body_control_value(BodyControlId::BuildMuscleMass),
            0.8
        );
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            0.0
        );
        let redo = session.redo().unwrap();
        assert_eq!((redo.previous_revision, redo.new_revision), (7, 8));
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            5.0
        );
        let redo = session.redo().unwrap();
        assert_eq!((redo.previous_revision, redo.new_revision), (8, 9));
        assert_eq!(
            session.body_control_value(BodyControlId::HandLeftLength),
            1.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandRightLength),
            1.0
        );
        assert!(!session.can_redo());
        let error = session.redo().unwrap_err();
        assert!(error.contains("nothing to redo"), "{error}");

        // The append-only ledger holds every step; undo/redo never rewrote it.
        assert_eq!(session.program().unwrap().history().len(), 9);
        assert_eq!(session.revision(), Some(9));

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 9);
        let controls = reloaded.body_controls().unwrap();
        assert_eq!(controls.value(BodyControlId::BuildMuscleMass), 0.8);
        assert_eq!(controls.value(BodyControlId::ProportionHeight), 5.0);
        assert_eq!(controls.value(BodyControlId::HandLeftLength), 1.0);
        assert_eq!(controls.value(BodyControlId::HandRightLength), 1.0);

        // Reopening rebuilds the undo stack from the ledger's `before` states.
        let mut reopened = SuperPersonaSession::open(&file).unwrap();
        assert!(reopened.can_undo());
        assert!(!reopened.can_redo());
        let undo = reopened.undo().unwrap();
        assert_eq!(undo.new_revision, 10);
        assert_eq!(
            reopened.body_control_value(BodyControlId::ProportionHeight),
            5.0
        );
        assert_eq!(
            reopened.body_control_value(BodyControlId::HandLeftLength),
            0.0
        );
        assert_eq!(
            reopened.body_control_value(BodyControlId::BuildMuscleMass),
            0.8
        );
    }

    #[test]
    fn bilateral_controls_follow_the_symmetry_policy() {
        let (_dir, file) = saved_project("symmetry");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        assert_eq!(session.body_symmetry(), BodyControlSymmetry::Linked);

        session
            .apply_body_control(BodyControlId::HandLeftLength, 1.0, None)
            .unwrap();
        assert_eq!(
            session.body_control_value(BodyControlId::HandLeftLength),
            1.0
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandRightLength),
            1.0
        );

        let receipt = session
            .set_body_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(session.body_symmetry(), BodyControlSymmetry::Independent);

        session
            .apply_body_control(BodyControlId::HandLeftLength, 1.5, None)
            .unwrap();
        assert_eq!(
            session.body_control_value(BodyControlId::HandLeftLength),
            1.5
        );
        assert_eq!(
            session.body_control_value(BodyControlId::HandRightLength),
            1.0
        );

        let error = session
            .set_body_symmetry(BodyControlSymmetry::Linked)
            .unwrap_err();
        assert!(error.contains("linked symmetry requires"), "{error}");
        assert_eq!(session.revision(), Some(3));
        assert_eq!(session.body_symmetry(), BodyControlSymmetry::Independent);
    }

    fn local_mhr_starter() -> Option<PathBuf> {
        match crate::super_persona_preview::locate_local_mhr_starter() {
            Some(path) => Some(path),
            None => {
                eprintln!(
                    "skipping real MHR starter preview test: no local \
                     persona/Persona-Native-Starter/MHR Full Body Starter.glb"
                );
                None
            }
        }
    }

    #[test]
    fn preview_evaluates_the_current_body_controls_without_touching_the_revision_ledger() {
        let Some(base_path) = local_mhr_starter() else {
            return;
        };
        let (_dir, file) = saved_project("preview-derived");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        let project_bytes_before = fs::read(&file).unwrap();

        // Loading the base and evaluating a default state is a derivation:
        // no revision is created, dirty stays false, and the project file
        // is byte-identical.
        session.load_preview_base(&base_path).unwrap();
        assert_eq!(session.revision(), Some(0));
        assert!(!session.is_dirty());
        assert_eq!(fs::read(&file).unwrap(), project_bytes_before);
        assert_eq!(session.program().unwrap().history().len(), 0);
        let preview = session.preview().unwrap();
        assert_eq!(preview.revision, 0);
        assert_eq!(preview.vertices.len(), 19_455);
        assert_eq!(preview.triangle_count, 36_874);
        assert_eq!(preview.moved_vertices, 0);
        assert_eq!(preview.max_displacement_m, 0.0);
        assert_eq!(preview.override_count, 0);

        // A committed body-control revision is followed by a derived preview
        // frame carrying the same revision and non-zero geometry deltas.
        let receipt = session
            .apply_body_control(STUDIO_BODY_CONTROL, 0.8, None)
            .unwrap();
        assert_eq!(receipt.new_revision, 1);
        let preview = session.preview().unwrap();
        assert_eq!(preview.revision, 1);
        assert_eq!(preview.override_count, 1);
        assert!(preview.moved_vertices > 0);
        assert!(preview.max_displacement_m > 0.0);
        let moved_after_apply = preview.moved_vertices;
        let max_after_apply = preview.max_displacement_m;
        assert_eq!(
            session.revision(),
            Some(1),
            "preview must not bump the revision"
        );

        // Undo commits a new revision whose body-control snapshot is neutral;
        // the derived preview now reports the neutral geometry.
        let undo = session.undo().unwrap();
        assert_eq!(undo.new_revision, 2);
        let preview = session.preview().unwrap();
        assert_eq!(preview.revision, 2);
        assert_eq!(preview.override_count, 0);
        assert_eq!(preview.moved_vertices, 0);
        assert_eq!(preview.max_displacement_m, 0.0);
        assert_eq!(
            preview.vertices,
            *session.preview_base().unwrap().rest_vertices()
        );

        // Redo re-applies the control as revision 3 and the preview follows.
        let redo = session.redo().unwrap();
        assert_eq!(redo.new_revision, 3);
        let preview = session.preview().unwrap();
        assert_eq!(preview.revision, 3);
        assert_eq!(preview.moved_vertices, moved_after_apply);
        assert_eq!(preview.max_displacement_m, max_after_apply);

        // Saving writes the canonical program only; the preview is not in
        // the project JSON and reopening reproduces the same derived frame.
        session.save().unwrap();
        let json = fs::read_to_string(&file).unwrap();
        assert!(
            !json.contains("\"preview\""),
            "preview must not be persisted"
        );
        let mut reopened = SuperPersonaSession::open(&file).unwrap();
        assert_eq!(reopened.revision(), Some(3));
        assert!(
            reopened.preview().is_none(),
            "a fresh session has no preview"
        );
        reopened.load_preview_base(&base_path).unwrap();
        let reopened_preview = reopened.preview().unwrap();
        assert_eq!(reopened_preview.revision, 3);
        assert_eq!(reopened_preview.moved_vertices, moved_after_apply);
        assert_eq!(reopened_preview.max_displacement_m, max_after_apply);
    }

    #[test]
    fn invalid_preview_base_is_rejected_and_keeps_the_program_untouched() {
        let (_dir, file) = saved_project("preview-invalid");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        let before = fs::read(&file).unwrap();
        let missing = std::env::temp_dir().join("foreplay-preview-missing-base.glb");
        let error = session.load_preview_base(&missing).unwrap_err();
        assert!(error.contains("preview base"), "{error}");
        assert!(session.preview_base().is_none());
        assert!(session.preview().is_none());
        assert!(session.preview_error().is_some());
        assert_eq!(session.revision(), Some(0));
        assert!(!session.is_dirty());
        assert_eq!(fs::read(&file).unwrap(), before);
    }

    fn studio_character_document(dir: &Path) -> PathBuf {
        use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

        let source = dir.join("Assets").join("Hero.glb");
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        let json = br#"{"asset":{"version":"2.0"}}"#;
        let json_len = json.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.resize(20 + json_len, b' ');
        fs::write(&source, bytes).unwrap();

        let document = dir.join("Hero.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Studio test".into(),
            },
        )
        .unwrap();
        document
    }

    /// SHA-256 of the three-line GLB both Studio test fixtures write
    /// (`{"asset":{"version":"2.0"}}`, padded to a 4-byte boundary).
    const STUDIO_GLB_SHA256: &str =
        "d52ea15ab28b6a8dbc5a7623dd23c044eaa0f6460322c22030cc6b976e365637";

    /// The minimal valid one-curve PGBIND01/PGDRAW01 packet pair bound to the
    /// Studio fixture GLB digest (same packet shape as the super-persona
    /// authored-groom test). Returns (binding bytes, curve packet bytes).
    fn studio_groom_bytes() -> (Vec<u8>, Vec<u8>) {
        let digest: Vec<u8> = STUDIO_GLB_SHA256
            .as_bytes()
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        let mut binding = b"PGBIND01".to_vec();
        binding.extend_from_slice(&digest);
        for value in [3_u32, 1, 0, 1, 2] {
            binding.extend(value.to_le_bytes());
        }
        for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
            binding.extend(value.to_le_bytes());
        }
        let mut curves = b"PGDRAW01".to_vec();
        curves.extend_from_slice(&digest);
        for value in [1_u32, 3, 0, 2, 0, 1, 2] {
            curves.extend(value.to_le_bytes());
        }
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.00003,
            0.0, 0.0, 0.08, 0.00002,
        ] {
            curves.extend(value.to_le_bytes());
        }
        (binding, curves)
    }

    fn write_studio_groom(dir: &Path) -> (PathBuf, PathBuf, Vec<u8>, Vec<u8>) {
        let (binding, curves) = studio_groom_bytes();
        let binding_path = dir.join("Hair.pgbind");
        let curves_path = dir.join("Hair.pgdraw");
        fs::write(&binding_path, &binding).unwrap();
        fs::write(&curves_path, &curves).unwrap();
        (binding_path, curves_path, binding, curves)
    }

    #[test]
    fn program_commands_cover_title_character_document_controls_and_publish() {
        let (dir, file) = saved_project("commands");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        let title = session.set_title("Adopted Hero").unwrap();
        assert_eq!((title.previous_revision, title.new_revision), (0, 1));
        assert_eq!(title.changed_components, vec!["title".to_string()]);
        assert_eq!(session.title(), Some("Adopted Hero"));

        let empty_title = session.set_title("   ").unwrap_err();
        assert!(empty_title.contains("title"), "{empty_title}");
        assert_eq!(session.revision(), Some(1));

        let missing = session
            .attach_character_document(dir.path.join("missing.persona.json"))
            .unwrap_err();
        assert!(
            missing.contains("could not open CharacterDocument"),
            "{missing}"
        );
        assert_eq!(session.revision(), Some(1));

        let attach = session.attach_character_document(&document_path).unwrap();
        assert_eq!((attach.previous_revision, attach.new_revision), (1, 2));
        assert_eq!(attach.changed_components, vec!["character".to_string()]);
        assert_eq!(session.program().unwrap().character_revision(), Some(0));
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_controls()
                .unwrap()
                .len(),
            0
        );

        let controls = session
            .set_character_controls_json(r#"{"body/preset/build": 0.5, "face/blink_both": 0.25}"#)
            .unwrap();
        assert_eq!(controls.new_revision, 3);
        assert_eq!(controls.changed_components, vec!["character".to_string()]);
        assert_eq!(session.program().unwrap().character_revision(), Some(1));
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_controls()
                .unwrap()
                .get("body/preset/build"),
            Some(&0.5)
        );

        let bad_json = session.set_character_controls_json("not json").unwrap_err();
        assert!(bad_json.contains("character controls JSON"), "{bad_json}");
        assert_eq!(session.revision(), Some(3));
        let bad_key = session
            .set_character_controls_json(r#"{"bad key": 0.5}"#)
            .unwrap_err();
        assert!(!bad_key.is_empty());
        assert_eq!(session.revision(), Some(3));

        let body = session
            .apply_body_control(BodyControlId::ProportionHeight, 5.0, None)
            .unwrap();
        assert_eq!(body.new_revision, 4);

        let publish = session
            .publish_body_controls_to_character_document()
            .unwrap();
        assert_eq!((publish.previous_revision, publish.new_revision), (4, 5));
        assert_eq!(publish.changed_components, vec!["character".to_string()]);
        let document = session
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        assert_eq!(document.revision(), 2);
        assert_eq!(
            document
                .body_controls()
                .unwrap()
                .value(BodyControlId::ProportionHeight),
            5.0
        );
        assert_eq!(session.program().unwrap().character_revision(), Some(2));

        let clear = session.clear_character_document().unwrap();
        assert_eq!((clear.previous_revision, clear.new_revision), (5, 6));
        assert!(session.program().unwrap().character_document().is_none());
        let missing_doc = session
            .publish_body_controls_to_character_document()
            .unwrap_err();
        assert!(
            missing_doc.contains("no character document is attached"),
            "{missing_doc}"
        );
        assert_eq!(session.revision(), Some(6));

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 6);
        assert_eq!(reloaded.title(), "Adopted Hero");
        assert!(reloaded.character_document().is_none());
        assert_eq!(
            reloaded
                .body_controls()
                .unwrap()
                .value(BodyControlId::ProportionHeight),
            5.0
        );

        // ClearBodyControls is a new revision; the body-control undo stack
        // still restores the prior snapshot.
        let clear_body = session.clear_body_controls().unwrap();
        assert_eq!(clear_body.new_revision, 7);
        assert!(session.program().unwrap().body_controls().is_none());
        let undo = session.undo().unwrap();
        assert_eq!(undo.new_revision, 8);
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            5.0
        );

        // ReplaceLook completes the 9-command Studio surface.
        let look_path = dir.path.join("studio-look.json");
        fs::write(&look_path, LOOK_FIXTURE).unwrap();
        let look = session.replace_look_from_path(&look_path).unwrap();
        assert_eq!((look.previous_revision, look.new_revision), (8, 9));
        assert_eq!(look.changed_components, vec!["look".to_string()]);
        assert_eq!(
            session.look().unwrap().schema,
            foreplay_persona::mhpkg_look::MHPKG_LOOK_SCHEMA
        );

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 9);
        assert_eq!(
            reloaded.look().unwrap().schema,
            foreplay_persona::mhpkg_look::MHPKG_LOOK_SCHEMA
        );
    }

    #[test]
    fn replace_look_from_path_rejects_missing_invalid_and_bad_schema_files() {
        let (dir, file) = saved_project("look-errors");
        let mut session = SuperPersonaSession::open(&file).unwrap();

        let missing = session
            .replace_look_from_path(dir.path.join("missing-look.json"))
            .unwrap_err();
        assert!(missing.contains("could not read look JSON"), "{missing}");
        assert_eq!(session.revision(), Some(0));
        assert!(session.look().is_none());

        let invalid = dir.path.join("invalid-look.json");
        fs::write(&invalid, "{not json").unwrap();
        let error = session.replace_look_from_path(&invalid).unwrap_err();
        assert!(error.contains("could not parse look JSON"), "{error}");
        assert_eq!(session.revision(), Some(0));
        assert!(session.look().is_none());

        // Valid JSON shape but a schema tag this build does not understand.
        let bad_schema = dir.path.join("bad-schema-look.json");
        fs::write(
            &bad_schema,
            LOOK_FIXTURE.replacen("foreplay.mhpkg-look/1", "foreplay.mhpkg-look/999", 1),
        )
        .unwrap();
        let error = session.replace_look_from_path(&bad_schema).unwrap_err();
        assert!(error.contains("schema"), "{error}");
        assert_eq!(session.revision(), Some(0));
        assert!(session.look().is_none());

        // Valid JSON with the look schema but missing required fields is also
        // rejected (typed MhpkgLookSpec parsing, not a raw JSON blob).
        let incomplete = dir.path.join("incomplete-look.json");
        fs::write(&incomplete, r#"{"schema":"foreplay.mhpkg-look/1"}"#).unwrap();
        let error = session.replace_look_from_path(&incomplete).unwrap_err();
        assert!(error.contains("could not parse look JSON"), "{error}");
        assert_eq!(session.revision(), Some(0));
        assert!(session.look().is_none());

        let valid = dir.path.join("valid-look.json");
        fs::write(&valid, LOOK_FIXTURE).unwrap();
        let receipt = session.replace_look_from_path(&valid).unwrap();
        assert_eq!(receipt.new_revision, 1);
        assert_eq!(receipt.changed_components, vec!["look".to_string()]);
    }

    #[test]
    fn preview_source_matches_the_published_character_document_body_controls() {
        use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

        let Some(starter) = local_mhr_starter() else {
            return;
        };
        let dir = TempDir::new("preview-publish-source");
        let project_file = SuperPersonaProgram::new_project("Publish Source")
            .unwrap()
            .save(&dir.path)
            .unwrap();
        let glb_path = dir.path.join("Hero.glb");
        fs::copy(&starter, &glb_path).unwrap();
        let document_path = dir.path.join("Hero.persona.json");
        CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "Studio publish source test".into(),
            },
        )
        .unwrap();

        let mut session = SuperPersonaSession::open(&project_file).unwrap();
        session.attach_character_document(&document_path).unwrap();
        session.load_preview_base(&glb_path).unwrap();
        assert_eq!(
            session.preview_document_agreement(),
            PreviewDocumentAgreement::DocumentHasNoBodyControls,
            "an attached document without body_controls is the Player legacy path"
        );

        let apply = session
            .apply_body_control(BodyControlId::BuildMuscleMass, 1.0, None)
            .unwrap();
        assert_eq!(
            session.preview_document_agreement(),
            PreviewDocumentAgreement::DocumentHasNoBodyControls,
            "a program-only edit is not published yet"
        );
        let draft_vertices = session.preview().unwrap().vertices.clone();
        assert_eq!(session.preview().unwrap().revision, apply.new_revision);

        // PublishBodyControlsToCharacterDocument copies the program snapshot
        // into the attached document. The preview (which evaluates the
        // program snapshot) now claims the same state the document holds.
        let publish = session
            .publish_body_controls_to_character_document()
            .unwrap();
        assert_eq!(publish.new_revision, apply.new_revision + 1);
        assert_eq!(publish.changed_components, vec!["character".to_string()]);
        assert_eq!(
            session.preview_document_agreement(),
            PreviewDocumentAgreement::Matches
        );
        let document = session
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        let document_state = document.body_controls().expect("published document state");
        assert_eq!(
            Some(document_state),
            session.program().unwrap().body_controls()
        );

        // The preview frame is exactly the evaluation of the document state
        // (same shared base/evaluator), at the program revision it reports.
        let preview = session.preview().unwrap().clone();
        assert_eq!(preview.revision, publish.new_revision);
        assert_eq!(preview.vertices, draft_vertices);
        let expected = session
            .preview_base()
            .unwrap()
            .evaluate_preview(document_state, publish.new_revision)
            .unwrap();
        assert_eq!(preview.vertices, expected.vertices);
        assert_eq!(preview.moved_vertices, expected.moved_vertices);
        assert_eq!(
            preview.max_displacement_m.to_bits(),
            expected.max_displacement_m.to_bits()
        );

        // A later program-only edit is a draft: the preview follows the
        // authored program state while the attached document is still the
        // previously published snapshot (Player would see the old state).
        let draft = session
            .apply_body_control(BodyControlId::ProportionHeight, 4.0, None)
            .unwrap();
        assert_eq!(
            session.preview_document_agreement(),
            PreviewDocumentAgreement::Differs
        );
        assert_eq!(session.preview().unwrap().revision, draft.new_revision);
        assert_eq!(
            document_state.value(BodyControlId::ProportionHeight),
            0.0,
            "the document still holds the previously published state"
        );
        assert_ne!(session.preview().unwrap().vertices, draft_vertices);

        // Publishing the draft re-syncs the document and the agreement.
        session
            .publish_body_controls_to_character_document()
            .unwrap();
        assert_eq!(
            session.preview_document_agreement(),
            PreviewDocumentAgreement::Matches
        );
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .body_controls()
                .unwrap()
                .value(BodyControlId::ProportionHeight),
            4.0
        );

        // Round-trip through the saved project keeps both snapshots aligned.
        session.save().unwrap();
        let reopened = SuperPersonaSession::open(&project_file).unwrap();
        let program = reopened.program().unwrap();
        assert_eq!(
            program.character_document().unwrap().body_controls(),
            program.body_controls()
        );
    }

    #[test]
    fn humanoit_macro_commands_cover_set_reset_clear_publish_and_validation() {
        use foreplay_persona::humanoit_macro::HumanoitMacroId;

        let (dir, file) = saved_project("humanoit-macro");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();
        assert!(session.humanoit_macro().is_none());

        let valid = dir.path.join("humanoit-macro.json");
        fs::write(
            &valid,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50.0,"height":180.0}}"#,
        )
        .unwrap();
        let set = session.set_humanoit_macro_from_path(&valid).unwrap();
        assert_eq!((set.previous_revision, set.new_revision), (0, 1));
        assert_eq!(set.changed_components, vec!["humanoit_macro".to_string()]);
        let state = session.humanoit_macro().unwrap();
        assert_eq!(state.schema(), "foreplay.persona.humanoit-body-macro/1");
        assert_eq!(state.override_count(), 2);
        assert_eq!(state.value(HumanoitMacroId::Frame), 50.0);
        assert_eq!(state.value(HumanoitMacroId::Height), 180.0);
        assert!(
            session.program().unwrap().body_controls().is_none(),
            "the 29-macro state is separate from the 128 body controls"
        );

        let bad_schema = dir.path.join("humanoit-macro-bad-schema.json");
        fs::write(
            &bad_schema,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/999","values":{"frame":50.0}}"#,
        )
        .unwrap();
        let error = session
            .set_humanoit_macro_from_path(&bad_schema)
            .unwrap_err();
        assert!(error.contains("schema"), "{error}");

        let invalid = dir.path.join("humanoit-macro-invalid.json");
        fs::write(&invalid, "{not json").unwrap();
        let error = session.set_humanoit_macro_from_path(&invalid).unwrap_err();
        assert!(
            error.contains("could not parse Humanoit macro JSON"),
            "{error}"
        );

        let out_of_range = dir.path.join("humanoit-macro-out-of-range.json");
        fs::write(
            &out_of_range,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":150.0}}"#,
        )
        .unwrap();
        let error = session
            .set_humanoit_macro_from_path(&out_of_range)
            .unwrap_err();
        assert!(error.contains("outside"), "{error}");

        let error = session
            .set_humanoit_macro_from_path(dir.path.join("missing-macro.json"))
            .unwrap_err();
        assert!(
            error.contains("could not read Humanoit macro JSON"),
            "{error}"
        );

        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.humanoit_macro().unwrap().override_count(), 2);

        let reset = session.reset_humanoit_macro().unwrap();
        assert_eq!((reset.previous_revision, reset.new_revision), (1, 2));
        let state = session.humanoit_macro().unwrap();
        assert_eq!(state.override_count(), 0);
        assert_eq!(state.value(HumanoitMacroId::Height), 173.0);
        let error = session
            .publish_humanoit_macro_to_character_document()
            .unwrap_err();
        assert!(
            error.contains("no character document is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(2));

        let set_again = session.set_humanoit_macro_from_path(&valid).unwrap();
        assert_eq!(set_again.new_revision, 3);
        let attach = session.attach_character_document(&document_path).unwrap();
        assert_eq!(attach.new_revision, 4);
        let body = session
            .apply_body_control(BodyControlId::ProportionHeight, 4.0, None)
            .unwrap();
        assert_eq!(body.new_revision, 5);

        let publish = session
            .publish_humanoit_macro_to_character_document()
            .unwrap();
        assert_eq!((publish.previous_revision, publish.new_revision), (5, 6));
        assert_eq!(publish.changed_components, vec!["character".to_string()]);
        let document = session
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        assert_eq!(document.revision(), 1);
        assert_eq!(
            document
                .humanoit_macro()
                .unwrap()
                .value(HumanoitMacroId::Frame),
            50.0
        );
        assert_eq!(
            document
                .humanoit_macro()
                .unwrap()
                .value(HumanoitMacroId::Height),
            180.0
        );
        assert!(document.body_controls().is_none());
        assert_eq!(
            session.body_control_value(BodyControlId::ProportionHeight),
            4.0
        );

        let clear = session.clear_humanoit_macro().unwrap();
        assert_eq!((clear.previous_revision, clear.new_revision), (6, 7));
        assert!(session.humanoit_macro().is_none());
        assert!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .humanoit_macro()
                .is_some(),
            "clearing the program snapshot leaves the published document copy"
        );
        let error = session
            .publish_humanoit_macro_to_character_document()
            .unwrap_err();
        assert!(
            error.contains("no humanoit macro state is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(7));

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 7);
        assert!(reloaded.humanoit_macro().is_none());
        assert!(
            reloaded
                .character_document()
                .unwrap()
                .humanoit_macro()
                .is_some()
        );
        assert_eq!(
            reloaded
                .body_controls()
                .unwrap()
                .value(BodyControlId::ProportionHeight),
            4.0
        );
    }

    #[test]
    fn scene_placement_command_pins_the_attached_character_document_revision() {
        use foreplay_ir::{EditorCommand, IrScene, IrValue};

        let (dir, file) = saved_project("placement-command");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();
        let scene = IrScene::new("Placement Scene");
        let scene_file = dir.path.join("Scene.fscn");

        let error = session
            .scene_placement_command(&scene, &scene_file)
            .unwrap_err();
        assert!(
            error.contains("no CharacterDocument is attached"),
            "{error}"
        );
        assert!(!session.can_place_character_in_scene());

        session.attach_character_document(&document_path).unwrap();
        assert!(session.can_place_character_in_scene());
        assert_eq!(
            session.character_document_path(),
            Some(document_path.canonicalize().unwrap().as_path())
        );

        let revision_before = session.revision();
        let snapshot_before = session.program().unwrap().snapshot().clone();
        let command = session
            .scene_placement_command(&scene, &scene_file)
            .unwrap();
        let EditorCommand::InsertNode { node } = &command else {
            panic!("Super Persona placement must be an EditorCommand::InsertNode");
        };
        assert_eq!(
            node.properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT),
            Some(&IrValue::String("Hero.persona.json".to_string()))
        );
        assert_eq!(
            node.properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT_REVISION),
            Some(&IrValue::I64(0))
        );
        assert!(
            scene.nodes.is_empty(),
            "the builder must not mutate the scene"
        );
        assert_eq!(session.revision(), revision_before);
        assert_eq!(session.program().unwrap().snapshot(), &snapshot_before);

        // A document outside the scene folder cannot keep a portable relative ref.
        let nested = dir.path.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let error = session
            .scene_placement_command(&scene, &nested.join("Scene.fscn"))
            .unwrap_err();
        assert!(error.contains("inside the scene folder"), "{error}");

        session.clear_character_document().unwrap();
        assert!(!session.can_place_character_in_scene());
        assert_eq!(session.character_document_path(), None);
    }

    #[test]
    fn general_undo_redo_restores_every_program_field_and_survives_reopen() {
        let (dir, file) = saved_project("general-undo");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        let mut states = vec![session.editable_state().unwrap()];

        session.set_title("Round 23 Title").unwrap();
        states.push(session.editable_state().unwrap());

        // look goes from None to Some; undo must restore the absent look.
        let look_path = dir.path.join("look.json");
        fs::write(&look_path, LOOK_FIXTURE).unwrap();
        session.replace_look_from_path(&look_path).unwrap();
        states.push(session.editable_state().unwrap());

        session.attach_character_document(&document_path).unwrap();
        states.push(session.editable_state().unwrap());

        session
            .set_character_controls_json(r#"{"body/preset/build": 0.5}"#)
            .unwrap();
        states.push(session.editable_state().unwrap());

        session
            .apply_body_control(BodyControlId::ProportionHeight, 4.0, None)
            .unwrap();
        states.push(session.editable_state().unwrap());

        session
            .publish_body_controls_to_character_document()
            .unwrap();
        states.push(session.editable_state().unwrap());

        let macro_path = dir.path.join("macro.json");
        fs::write(
            &macro_path,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50.0,"height":180.0}}"#,
        )
        .unwrap();
        session.set_humanoit_macro_from_path(&macro_path).unwrap();
        states.push(session.editable_state().unwrap());

        session.reset_humanoit_macro().unwrap();
        states.push(session.editable_state().unwrap());

        session
            .publish_humanoit_macro_to_character_document()
            .unwrap();
        states.push(session.editable_state().unwrap());

        session.clear_character_document().unwrap();
        states.push(session.editable_state().unwrap());

        assert_eq!(states.len(), 11);
        assert_eq!(session.revision(), Some(10));
        session.save().unwrap();

        // Undo every varied command back to the initial state. Each undo is a
        // new ledger revision and restores the complete editable state,
        // including removing a look and a CharacterDocument that were absent
        // before the sequence.
        let mut expected_revision = 10u64;
        for target in states[..10].iter().rev() {
            expected_revision += 1;
            let receipt = session.undo().unwrap();
            assert_eq!(receipt.previous_revision, expected_revision - 1);
            assert_eq!(receipt.new_revision, expected_revision);
            assert_eq!(
                session.editable_state().as_ref(),
                Some(target),
                "undo state mismatch at revision {expected_revision}"
            );
        }
        assert_eq!(session.editable_state().as_ref(), Some(&states[0]));
        assert_eq!(session.look(), None);
        assert_eq!(session.editable_state().unwrap().look, None);
        assert!(
            session
                .editable_state()
                .unwrap()
                .character_document
                .is_none()
        );
        assert_eq!(session.title(), Some("Studio Adoption"));
        assert!(!session.can_undo());
        assert!(session.can_redo());

        // Redo the whole sequence; all five editable fields come back.
        for target in states.iter().skip(1) {
            expected_revision += 1;
            let receipt = session.redo().unwrap();
            assert_eq!(receipt.previous_revision, expected_revision - 1);
            assert_eq!(receipt.new_revision, expected_revision);
            assert_eq!(
                session.editable_state().as_ref(),
                Some(target),
                "redo state mismatch at revision {expected_revision}"
            );
        }
        assert_eq!(session.editable_state().as_ref(), Some(&states[10]));
        assert_eq!(expected_revision, 30);
        assert!(!session.can_redo());
        assert!(session.can_undo());

        // Save/reopen remains valid and the reopened page can undo again from
        // the ledger-seeded history.
        session.save().unwrap();
        let reopened = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reopened.revision(), 30);
        assert_eq!(reopened.title(), "Round 23 Title");
        assert!(reopened.look().is_some());
        assert!(reopened.character_document().is_none());
        assert!(reopened.body_controls().is_some());
        assert!(reopened.humanoit_macro().is_some());

        let mut reopened_session = SuperPersonaSession::open(&file).unwrap();
        assert_eq!(reopened_session.revision(), Some(30));
        assert_eq!(
            reopened_session.editable_state().as_ref(),
            Some(&states[10])
        );
        assert!(reopened_session.can_undo());
        let undo = reopened_session.undo().unwrap();
        assert_eq!(undo.new_revision, 31);
        assert_eq!(
            reopened_session.editable_state().as_ref(),
            Some(&states[9]),
            "reopened session undo restores the state before the last command"
        );
        assert_eq!(reopened_session.revision(), Some(31));
    }

    #[test]
    fn general_undo_refuses_a_stale_file_and_leaves_state_and_bytes_unchanged() {
        let (_dir, file) = saved_project("undo-stale");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        session.set_title("Studio Title").unwrap();
        session.save().unwrap();
        assert_eq!(session.revision(), Some(1));
        assert!(session.can_undo());

        // Another writer advances the bound file.
        let mut other = SuperPersonaProgram::open(&file).unwrap();
        other
            .apply(
                1,
                SuperPersonaCommand::SetTitle {
                    title: "Other writer".to_string(),
                },
                "other writer",
                None,
            )
            .unwrap();
        other.save(&file).unwrap();

        let bytes_before = fs::read(&file).unwrap();
        let state_before = session.editable_state().unwrap();
        let error = session.undo().unwrap_err();
        assert!(error.contains("stale revision"), "{error}");
        assert_eq!(session.editable_state().as_ref(), Some(&state_before));
        assert_eq!(session.revision(), Some(1));
        assert_eq!(fs::read(&file).unwrap(), bytes_before);
        assert!(
            session.can_undo(),
            "the failed undo keeps the history entry"
        );
    }

    fn local_mhr_static_paths() -> Option<(PathBuf, PathBuf)> {
        match crate::super_persona_preview::mhr_static_env_paths() {
            Some(paths) => Some(paths),
            None => {
                eprintln!(
                    "skipping Humanoit macro preview session test: set {} and {} to the \
                     local official MHR v1.2.2 NPZ files",
                    crate::super_persona_preview::MHR_RIG_NPZ_ENV,
                    crate::super_persona_preview::MHR_LOD1_NPZ_ENV
                );
                None
            }
        }
    }

    #[test]
    fn humanoit_macro_preview_source_follows_macro_state_revisions() {
        let Some(base_path) = local_mhr_starter() else {
            return;
        };
        let Some((rig_npz, lod1_npz)) = local_mhr_static_paths() else {
            return;
        };
        let (_dir, file) = saved_project("macro-preview-source");
        let mut session = SuperPersonaSession::open(&file).unwrap();
        session.load_preview_base(&base_path).unwrap();

        // A macro state is required for the macro geometry source: enabling it
        // without one is an explicit error, not a silent body-controls frame.
        let error = session
            .set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)
            .unwrap_err();
        assert!(error.contains("humanoit_macro"), "{error}");
        assert!(session.macro_preview().is_none());
        assert_eq!(
            session.preview_geometry_source(),
            PreviewGeometrySource::HumanoitMacro
        );

        // Persist a macro state through the canonical command, load the local
        // official static arrays, then evaluate the macro geometry source.
        let receipt = session
            .set_humanoit_macro_json(
                r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50,"muscle":30}}"#,
            )
            .unwrap();
        assert_eq!(receipt.new_revision, 1);
        let loaded = session.load_mhr_static_model_from_env().unwrap();
        assert!(loaded, "test runs only with the NPZ env paths set");
        session
            .set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)
            .unwrap();
        let frame50 = session.macro_preview().cloned().unwrap();
        assert_eq!(frame50.revision, 1);
        assert_eq!(frame50.override_count, 2);
        assert_eq!(frame50.vertices.len(), 19_455);
        assert_eq!(frame50.triangle_count, 36_874);
        assert!(frame50.moved_vertices > 0);
        assert!(session.preview().is_none());
        assert_eq!(session.revision(), Some(1));
        // The derived frame is exactly the shared evaluator + mapping used by
        // the stand-alone preview module (no second geometry implementation).
        let direct = crate::super_persona_preview::evaluate_humanoit_macro_preview(
            session.preview_base().unwrap(),
            session.mhr_static_model().unwrap(),
            session.humanoit_macro().unwrap(),
            1,
        )
        .unwrap();
        assert_eq!(frame50.vertices, direct.vertices);

        // A new macro command refreshes the derived frame and revision without
        // being persisted into the project.
        let receipt = session
            .set_humanoit_macro_json(
                r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":80}}"#,
            )
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        let frame80 = session.macro_preview().cloned().unwrap();
        assert_eq!(frame80.revision, 2);
        assert_eq!(frame80.override_count, 1);
        assert_ne!(frame80.vertices, frame50.vertices);

        let undo = session.undo().unwrap();
        assert_eq!(undo.new_revision, 3);
        let after_undo = session.macro_preview().cloned().unwrap();
        assert_eq!(after_undo.revision, 3);
        assert_eq!(after_undo.override_count, 2);
        assert_eq!(after_undo.vertices, frame50.vertices);

        let reset = session.reset_humanoit_macro().unwrap();
        assert_eq!(reset.new_revision, 4);
        let after_reset = session.macro_preview().cloned().unwrap();
        assert_eq!(after_reset.revision, 4);
        assert_eq!(after_reset.override_count, 0);
        assert_ne!(after_reset.vertices, frame50.vertices);

        let json = fs::read_to_string(&file).unwrap();
        assert!(!json.contains("macro_preview"));
        assert!(!json.contains("\"preview\""));

        // Clearing the macro state removes the derived macro frame and keeps
        // the error explicit; switching back restores the body-controls path.
        let cleared = session.clear_humanoit_macro().unwrap();
        assert_eq!(cleared.new_revision, 5);
        assert!(session.macro_preview().is_none());
        assert!(
            session
                .preview_error()
                .is_some_and(|error| error.contains("humanoit_macro")),
            "missing macro state must be reported: {:?}",
            session.preview_error()
        );
        session
            .set_preview_geometry_source(PreviewGeometrySource::BodyControls)
            .unwrap();
        assert!(session.preview().is_some());
        assert!(session.macro_preview().is_none());
    }

    #[test]
    fn character_face_pose_and_rights_ledger_commands_round_trip_with_validation() {
        let (dir, file) = saved_project("face-rights");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        // Both command families require an attached CharacterDocument.
        let error = session
            .set_character_face_pose(CharacterFacePose::Smile)
            .unwrap_err();
        assert!(
            error.contains("no character document is attached"),
            "{error}"
        );
        let error = session
            .set_character_rights_ledger_json(RIGHTS_LEDGER_JSON)
            .unwrap_err();
        assert!(
            error.contains("no character document is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(0));

        session.attach_character_document(&document_path).unwrap();
        assert_eq!(session.revision(), Some(1));

        let pose = session
            .set_character_face_pose(CharacterFacePose::Smile)
            .unwrap();
        assert_eq!(pose.new_revision, 2);
        assert_eq!(pose.changed_components, vec!["character".to_string()]);
        assert_eq!(
            session.character_face_pose(),
            Some(CharacterFacePose::Smile)
        );
        let document = session
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        assert_eq!(document.revision(), 1);
        assert_eq!(document.face_pose(), Some(CharacterFacePose::Smile));
        assert_eq!(
            document.face_pose_weights().unwrap(),
            CharacterFacePose::Smile.weights()
        );

        let pose = session
            .set_character_face_pose(CharacterFacePose::Blink)
            .unwrap();
        assert_eq!(pose.new_revision, 3);
        assert_eq!(
            session.character_face_pose(),
            Some(CharacterFacePose::Blink)
        );

        // An identical set is an accepted program revision with no changed
        // components and no document revision bump.
        let same = session
            .set_character_face_pose(CharacterFacePose::Blink)
            .unwrap();
        assert_eq!(same.new_revision, 4);
        assert!(same.changed_components.is_empty());
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            2
        );

        let cleared = session.clear_character_face_pose().unwrap();
        assert_eq!(cleared.new_revision, 5);
        assert_eq!(cleared.changed_components, vec!["character".to_string()]);
        assert_eq!(session.character_face_pose(), None);
        let noop = session.clear_character_face_pose().unwrap();
        assert!(noop.changed_components.is_empty());
        assert_eq!(session.revision(), Some(6));

        // Typed JSON parse failure and program ledger validation both leave the
        // revision and attached document unchanged.
        let error = session
            .set_character_rights_ledger_json("{not json")
            .unwrap_err();
        assert!(
            error.contains("could not parse character rights ledger JSON"),
            "{error}"
        );
        let mismatch = r#"{"entries":{"assets/other.glb":{"asset_id":"assets/hero.glb","license_id":"LicenseRef-Foreplay-Original","redistribution":"redistributable"}}}"#;
        let error = session
            .set_character_rights_ledger_json(mismatch)
            .unwrap_err();
        assert!(error.contains("does not match record asset_id"), "{error}");
        assert_eq!(session.revision(), Some(6));

        let ledger = session
            .set_character_rights_ledger_json(RIGHTS_LEDGER_JSON)
            .unwrap();
        assert_eq!(ledger.new_revision, 7);
        assert_eq!(ledger.changed_components, vec!["character".to_string()]);
        let rights = session.character_rights_ledger().unwrap();
        assert_eq!(rights.len(), 1);
        let record = rights.get("assets/hero.glb").unwrap();
        assert_eq!(
            record.license_id.as_deref(),
            Some("LicenseRef-Foreplay-Original")
        );
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            4
        );

        let cleared = session.clear_character_rights_ledger().unwrap();
        assert_eq!(cleared.new_revision, 8);
        assert!(session.character_rights_ledger().is_none());

        let error = session
            .set_character_rights_ledger_from_path(dir.path.join("missing-ledger.json"))
            .unwrap_err();
        assert!(
            error.contains("could not read character rights ledger JSON"),
            "{error}"
        );
        let ledger_path = dir.path.join("rights-ledger.json");
        fs::write(&ledger_path, RIGHTS_LEDGER_JSON).unwrap();
        let from_path = session
            .set_character_rights_ledger_from_path(&ledger_path)
            .unwrap();
        assert_eq!(from_path.new_revision, 9);
        assert_eq!(session.character_rights_ledger().unwrap().len(), 1);

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 9);
        let document = reloaded.character_document().unwrap();
        assert_eq!(document.face_pose(), None);
        assert_eq!(document.rights_ledger().unwrap().len(), 1);
        assert_eq!(
            document
                .rights_ledger()
                .unwrap()
                .get("assets/hero.glb")
                .unwrap()
                .license_id
                .as_deref(),
            Some("LicenseRef-Foreplay-Original")
        );
    }

    #[test]
    fn character_authored_groom_commands_round_trip_with_validation() {
        let (dir, file) = saved_project("authored-groom");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        let error = session
            .set_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap_err();
        assert!(
            error.contains("no CharacterDocument is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(0));

        session.attach_character_document(&document_path).unwrap();
        assert_eq!(session.revision(), Some(1));
        assert!(session.character_authored_groom().is_none());

        // Missing sidecars / empty fields fail before any revision is created.
        let error = session
            .set_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap_err();
        assert!(
            error.contains("could not validate authored groom"),
            "{error}"
        );
        let error = session
            .set_character_authored_groom("", "Hair.pgdraw")
            .unwrap_err();
        assert!(error.contains("enter a .pgbind"), "{error}");
        assert_eq!(session.revision(), Some(1));

        let (_binding_path, _curves_path, binding_bytes, curve_bytes) =
            write_studio_groom(&dir.path);
        let receipt = session
            .set_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(receipt.changed_components, vec!["character".to_string()]);
        let groom = session.character_authored_groom().unwrap().clone();
        assert_eq!(groom.binding_relative_path(), "Hair.pgbind");
        assert_eq!(groom.curves_relative_path(), "Hair.pgdraw");
        assert_eq!(groom.binding_bytes(), binding_bytes.len() as u64);
        assert_eq!(groom.curves_bytes(), curve_bytes.len() as u64);
        assert_eq!(
            groom.binding_sha256(),
            "abc289582696c2b1283279b148d19294377e0b65284b05cac66b088b7a65087b"
        );
        assert_eq!(
            groom.curves_sha256(),
            "2bce795e62c58edbd2ef929ee2b86d131676f709d6b9934d8495db186efecf10"
        );
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            1
        );

        // Identical set (with surrounding whitespace trimmed) is a new program
        // revision with no changed components and no document bump.
        let same = session
            .set_character_authored_groom(" Hair.pgbind ", " Hair.pgdraw ")
            .unwrap();
        assert_eq!(same.new_revision, 3);
        assert!(same.changed_components.is_empty());
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            1
        );

        // A sibling file outside the document folder is rejected atomically:
        // relative escape and an absolute path both fail with no revision.
        let outside = dir.path.parent().unwrap().join(format!(
            "outside-groom-{}-{}.pgbind",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&outside, &binding_bytes).unwrap();
        let escaped = format!("../{}", outside.file_name().unwrap().to_string_lossy());
        let error = session
            .set_character_authored_groom(&escaped, "Hair.pgdraw")
            .unwrap_err();
        assert!(error.contains("under the document folder"), "{error}");
        assert_eq!(session.revision(), Some(3));
        let error = session
            .set_character_authored_groom(outside.to_string_lossy().as_ref(), "Hair.pgdraw")
            .unwrap_err();
        assert!(error.contains("must be relative"), "{error}");
        assert_eq!(session.revision(), Some(3));

        // A tampered curve packet is rejected atomically and the attached
        // groom receipt stays at the previously validated value.
        let curves_path = dir.path.join("Hair.pgdraw");
        let mut tampered = fs::read(&curves_path).unwrap();
        tampered.extend_from_slice(b"x");
        fs::write(&curves_path, tampered).unwrap();
        let error = session
            .set_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap_err();
        assert!(
            error.contains("could not validate authored groom"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(3));
        assert_eq!(
            session
                .character_authored_groom()
                .unwrap()
                .curves_relative_path(),
            "Hair.pgdraw"
        );
        let _ = fs::remove_file(&outside);

        let cleared = session.clear_character_authored_groom().unwrap();
        assert_eq!(cleared.new_revision, 4);
        assert!(session.character_authored_groom().is_none());
        let noop = session.clear_character_authored_groom().unwrap();
        assert!(noop.changed_components.is_empty());
        assert_eq!(session.revision(), Some(5));

        // Rewrite the valid sidecars, set again, save and reopen: the receipt
        // is persisted with its relative paths, byte counts and hashes.
        write_studio_groom(&dir.path);
        let set_again = session
            .set_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap();
        assert_eq!(set_again.new_revision, 6);
        assert_eq!(set_again.changed_components, vec!["character".to_string()]);
        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 6);
        let groom = reloaded
            .character_document()
            .unwrap()
            .authored_groom()
            .unwrap();
        assert_eq!(groom.binding_relative_path(), "Hair.pgbind");
        assert_eq!(groom.curves_relative_path(), "Hair.pgdraw");
        assert_eq!(groom.curves_bytes(), curve_bytes.len() as u64);
        assert_eq!(
            groom.curves_sha256(),
            "2bce795e62c58edbd2ef929ee2b86d131676f709d6b9934d8495db186efecf10"
        );

        // Whole-state undo restores the state before the set (groom absent).
        let undo = session.undo().unwrap();
        assert_eq!(undo.new_revision, 7);
        assert!(session.character_authored_groom().is_none());
        let redo = session.redo().unwrap();
        assert_eq!(redo.new_revision, 8);
        assert!(session.character_authored_groom().is_some());
    }

    /// A small, structurally valid, self-contained glTF 2.0 garment GLB with
    /// one skinned triangle (POSITION / JOINTS_0 / WEIGHTS_0 / indices in an
    /// embedded BIN buffer) — the same fixture shape as the super-persona
    /// garment test.
    fn studio_garment_glb() -> Vec<u8> {
        let positions: Vec<f32> = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
        let joints: Vec<u16> = vec![0; 12];
        let weights: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let indices: Vec<u16> = vec![0, 1, 2];
        let mut bin = Vec::new();
        for value in &positions {
            bin.extend(value.to_le_bytes());
        }
        for value in &joints {
            bin.extend(value.to_le_bytes());
        }
        for value in &weights {
            bin.extend(value.to_le_bytes());
        }
        for value in &indices {
            bin.extend(value.to_le_bytes());
        }
        let buffer_bytes = bin.len() as u32;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
            "skins": [{"joints": [1]}],
            "meshes": [{
                "name": "Garment",
                "primitives": [{
                    "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                    "indices": 3,
                    "mode": 4
                }]
            }],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [0.5, 0.5, 0.0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": 48},
                {"buffer": 0, "byteOffset": 108, "byteLength": 6}
            ],
            "buffers": [{"byteLength": buffer_bytes}]
        });
        let mut json = serde_json::to_vec(&json).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((total as u32).to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.extend((bin.len() as u32).to_le_bytes());
        bytes.extend(b"BIN\0");
        bytes.extend(bin);
        bytes
    }

    fn write_studio_garment(dir: &Path, relative: &str) -> PathBuf {
        let path = dir.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, studio_garment_glb()).unwrap();
        path
    }

    #[test]
    fn character_garment_commands_round_trip_with_validation() {
        let (dir, file) = saved_project("garment");
        let document_path = studio_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        let error = session
            .set_character_garment("coat", "Garments/Coat.glb")
            .unwrap_err();
        assert!(
            error.contains("no CharacterDocument is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(0));
        assert!(session.character_garments().is_none());

        session.attach_character_document(&document_path).unwrap();
        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.character_garments().unwrap().len(), 0);

        let error = session
            .set_character_garment("", "Garments/Coat.glb")
            .unwrap_err();
        assert!(error.contains("enter a garment id"), "{error}");
        let error = session.set_character_garment("coat", "  ").unwrap_err();
        assert!(error.contains("enter a .glb path"), "{error}");
        let error = session
            .set_character_garment("coat", "Garments/Coat.glb")
            .unwrap_err();
        assert!(
            error.contains("could not validate garment attachment"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(1));

        let glb_path = write_studio_garment(&dir.path, "Garments/Coat.glb");
        let glb_bytes = fs::read(&glb_path).unwrap();
        let error = session
            .set_character_garment("bad id", "Garments/Coat.glb")
            .unwrap_err();
        assert!(error.contains("garment id must be"), "{error}");
        assert_eq!(session.revision(), Some(1));

        let receipt = session
            .set_character_garment("coat", "Garments/Coat.glb")
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(receipt.changed_components, vec!["character".to_string()]);
        let attachment = session.character_garment("coat").unwrap().clone();
        assert_eq!(attachment.garment_id, "coat");
        assert_eq!(attachment.relative_path, "Garments/Coat.glb");
        assert_eq!(attachment.bytes, glb_bytes.len() as u64);
        assert_eq!(attachment.sha256.len(), 64);
        assert!(attachment.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            1
        );

        let same = session
            .set_character_garment(" coat ", " Garments/Coat.glb ")
            .unwrap();
        assert_eq!(same.new_revision, 3);
        assert!(same.changed_components.is_empty());

        write_studio_garment(&dir.path, "Garments/Boots.glb");
        let second = session
            .set_character_garment("boots", "Garments/Boots.glb")
            .unwrap();
        assert_eq!(second.new_revision, 4);
        assert_eq!(second.changed_components, vec!["character".to_string()]);
        assert_eq!(session.character_garments().unwrap().len(), 2);
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            2
        );

        // A non-GLB / non-skinned file inside the folder is rejected atomically.
        let invalid_path = dir.path.join("Garments/Plain.glb");
        fs::write(&invalid_path, b"not a real garment glb").unwrap();
        let error = session
            .set_character_garment("plain", "Garments/Plain.glb")
            .unwrap_err();
        assert!(
            error.contains("could not validate garment attachment"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(4));
        assert_eq!(session.character_garments().unwrap().len(), 2);

        // Absolute and outside-folder paths never reach the program.
        let error = session
            .set_character_garment("boots", glb_path.to_string_lossy().as_ref())
            .unwrap_err();
        assert!(error.contains("must be relative"), "{error}");
        let outside = dir.path.parent().unwrap().join(format!(
            "outside-garment-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&outside, &glb_bytes).unwrap();
        let escaped = format!("../{}", outside.file_name().unwrap().to_string_lossy());
        let error = session
            .set_character_garment("escaped", &escaped)
            .unwrap_err();
        assert!(error.contains("under the document folder"), "{error}");
        assert_eq!(session.revision(), Some(4));
        let _ = fs::remove_file(&outside);

        // Clearing an unknown id is a typed validation error (no silent no-op).
        let error = session.clear_character_garment("unknown").unwrap_err();
        assert!(error.contains("is not attached"), "{error}");
        assert_eq!(session.revision(), Some(4));

        let cleared = session.clear_character_garment("coat").unwrap();
        assert_eq!(cleared.new_revision, 5);
        assert_eq!(cleared.changed_components, vec!["character".to_string()]);
        assert!(session.character_garment("coat").is_none());
        assert!(session.character_garment("boots").is_some());
        assert!(glb_path.exists(), "clear does not delete the sidecar file");
        let error = session.clear_character_garment("coat").unwrap_err();
        assert!(error.contains("is not attached"), "{error}");
        assert_eq!(session.revision(), Some(5));
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            3
        );

        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 5);
        let document = reloaded.character_document().unwrap();
        assert!(document.garment_attachment("coat").is_none());
        let boots = document.garment_attachment("boots").unwrap();
        assert_eq!(boots.relative_path, "Garments/Boots.glb");
        assert_eq!(boots.sha256, attachment.sha256);

        // Whole-state undo brings the cleared garment back; redo clears it.
        let undo = session.undo().unwrap();
        assert_eq!(undo.new_revision, 6);
        assert!(session.character_garment("coat").is_some());
        let redo = session.redo().unwrap();
        assert_eq!(redo.new_revision, 7);
        assert!(session.character_garment("coat").is_none());
    }

    /// Studio CharacterDocument fixture whose source GLB has one named animation
    /// clip ("Walk"). Returns (document path, source GLB byte length).
    fn studio_animated_character_document(dir: &Path) -> (PathBuf, u64) {
        use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

        let source = dir.join("Assets").join("AnimHero.glb");
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Root"}],
            "accessors": [
                {"componentType": 5126, "count": 2, "type": "SCALAR",
                 "min": [0.0], "max": [1.0]},
                {"componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "animations": [{
                "name": "Walk",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
            }]
        });
        let json_bytes = serde_json::to_vec(&json).unwrap();
        let json_len = json_bytes.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(&json_bytes);
        bytes.resize(20 + json_len, b' ');
        let source_bytes = bytes.len() as u64;
        fs::write(&source, &bytes).unwrap();

        let document = dir.join("AnimHero.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Studio animation test".into(),
            },
        )
        .unwrap();
        (document, source_bytes)
    }

    fn studio_provider_ledger_json(state: &str) -> String {
        serde_json::json!({
            "jobs": {
                "job-1": {
                    "request": {
                        "provider": "meshy",
                        "operation": "generate",
                        "project": "studio-provider-jobs",
                        "payload_digest": "bfe073ddeba8ee18e3160e6379abd7eaa9d4d34ab63c745cb5f8eda6621bf829",
                        "estimate": {"units": 1, "unit_name": "credits"}
                    },
                    "state": {"state": state}
                }
            }
        })
        .to_string()
    }

    #[test]
    fn newest_animation_identity_sculpt_and_provider_job_commands_round_trip() {
        use foreplay_persona::provider_jobs::ProviderJobState;

        let (dir, file) = saved_project("round32-commands");
        let (document_path, source_bytes) = studio_animated_character_document(&dir.path);
        let mut session = SuperPersonaSession::open(&file).unwrap();

        // All four commands require an attached document (provider submission
        // needs no document, but is checked after the sculpt below).
        let error = session.set_character_animation_clip("Walk").unwrap_err();
        assert!(
            error.contains("no CharacterDocument is attached"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(0));

        session.attach_character_document(&document_path).unwrap();
        assert_eq!(session.revision(), Some(1));
        assert_eq!(session.animation_clips().unwrap().len(), 0);

        // --- animation clips -------------------------------------------------
        let clip = session.set_character_animation_clip("Walk").unwrap();
        assert_eq!(clip.new_revision, 2);
        assert_eq!(clip.changed_components, vec!["character".to_string()]);
        let walk = session.animation_clip("Walk").unwrap().clone();
        assert_eq!(walk.clip_name, "Walk");
        assert_eq!(walk.source_bytes, source_bytes);
        assert_eq!(walk.source_sha256.len(), 64);
        assert_eq!(walk.clip_sha256.len(), 64);
        assert_eq!((walk.channels, walk.samplers), (1, 1));
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            1
        );

        let same = session.set_character_animation_clip(" Walk ").unwrap();
        assert_eq!(same.new_revision, 3);
        assert!(same.changed_components.is_empty());
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            1
        );

        let error = session.set_character_animation_clip("Missing").unwrap_err();
        assert!(
            error.contains("could not validate animation clip"),
            "{error}"
        );
        assert!(error.contains("no animation named 'Missing'"), "{error}");
        let error = session.set_character_animation_clip(" ").unwrap_err();
        assert!(error.contains("enter an animation clip name"), "{error}");
        let error = session
            .clear_character_animation_clip("Missing")
            .unwrap_err();
        assert!(error.contains("is not attached"), "{error}");
        assert_eq!(session.revision(), Some(3));

        let cleared = session.clear_character_animation_clip("Walk").unwrap();
        assert_eq!(cleared.new_revision, 4);
        assert_eq!(cleared.changed_components, vec!["character".to_string()]);
        assert!(session.animation_clip("Walk").is_none());
        assert_eq!(
            session
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .revision(),
            2
        );
        // Re-attach the validated clip for the save/reopen check.
        let reset = session.set_character_animation_clip("Walk").unwrap();
        assert_eq!(reset.new_revision, 5);

        // --- identity sculpt -------------------------------------------------
        let sculpt = serde_json::json!({
            "rest": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "triangles": [[0, 1, 2]],
            "sculpt_positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "sculpt_triangles": [[0, 1, 2]]
        });
        let sculpt_receipt = session
            .set_identity_sculpt_json(&sculpt.to_string())
            .unwrap();
        assert_eq!(sculpt_receipt.new_revision, 6);
        assert_eq!(
            sculpt_receipt.changed_components,
            vec!["identity_sculpt".to_string()]
        );
        let stored = session.identity_sculpt().unwrap();
        assert_eq!(stored.rest.len(), 3);
        assert_eq!(stored.triangles.len(), 1);
        assert_eq!(stored.sculpt_positions.len(), 3);
        assert_eq!(stored.sculpt_triangles.len(), 1);

        let mut bad = sculpt.clone();
        bad["sculpt_triangles"] = serde_json::json!([[2, 1, 0]]);
        let error = session
            .set_identity_sculpt_json(&bad.to_string())
            .unwrap_err();
        assert!(error.contains("topology mismatch"), "{error}");
        assert_eq!(session.revision(), Some(6));
        assert_eq!(
            session.identity_sculpt().unwrap().sculpt_triangles,
            vec![[0_u32, 1, 2]]
        );
        let error = session.set_identity_sculpt_json("{not json").unwrap_err();
        assert!(
            error.contains("could not parse identity sculpt JSON"),
            "{error}"
        );
        assert_eq!(session.revision(), Some(6));

        // A valid JSON file with a changed sculpt position is accepted.
        let mut moved = sculpt.clone();
        moved["sculpt_positions"] =
            serde_json::json!([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.05]]);
        let sculpt_path = dir.path.join("identity-sculpt.json");
        fs::write(&sculpt_path, moved.to_string()).unwrap();
        let from_path = session.set_identity_sculpt_from_path(&sculpt_path).unwrap();
        assert_eq!(from_path.new_revision, 7);
        assert_eq!(
            from_path.changed_components,
            vec!["identity_sculpt".to_string()]
        );

        // --- provider job submission ----------------------------------------
        let draft = studio_provider_ledger_json("draft");
        let error = session
            .begin_provider_job_submission_json(&draft, "job-1", "provider exact request bytes")
            .unwrap_err();
        assert!(error.contains("job not approved"), "{error}");
        assert_eq!(session.revision(), Some(7));
        assert!(session.provider_job_ledger().is_none());

        let approved = studio_provider_ledger_json("approved");
        let submitted = session
            .begin_provider_job_submission_json(&approved, "job-1", "provider exact request bytes")
            .unwrap();
        assert_eq!(submitted.new_revision, 8);
        assert_eq!(
            submitted.changed_components,
            vec!["provider_job_ledger".to_string()]
        );
        let ledger = session.provider_job_ledger().unwrap();
        assert!(matches!(
            ledger.get("job-1").unwrap().state(),
            ProviderJobState::Submitting
        ));

        let error = session
            .begin_provider_job_submission_json(&approved, "job-1", "different request bytes")
            .unwrap_err();
        assert!(error.contains("job not approved"), "{error}");
        let error = session
            .begin_provider_job_submission_json(&approved, "nope", "provider exact request bytes")
            .unwrap_err();
        assert!(error.contains("no provider job with this ID"), "{error}");
        let error = session
            .begin_provider_job_submission_json(&approved, " ", "provider exact request bytes")
            .unwrap_err();
        assert!(error.contains("enter a provider job id"), "{error}");
        assert_eq!(session.revision(), Some(8));

        // The ledger can also come from a JSON file path.
        let ledger_path = dir.path.join("provider-ledger.json");
        fs::write(&ledger_path, &approved).unwrap();
        let from_path = session
            .begin_provider_job_submission_from_path(
                &ledger_path,
                "job-1",
                "provider exact request bytes",
            )
            .unwrap();
        assert_eq!(from_path.new_revision, 9);
        assert!(from_path.changed_components.is_empty());

        // --- save / reopen ---------------------------------------------------
        session.save().unwrap();
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 9);
        let snapshot = reloaded.snapshot();
        let clip = snapshot
            .character_document
            .as_ref()
            .unwrap()
            .animation_clip("Walk")
            .unwrap();
        assert_eq!(clip.clip_name, "Walk");
        assert_eq!((clip.channels, clip.samplers), (1, 1));
        let stored_sculpt = snapshot.identity_sculpt.as_ref().unwrap();
        assert_eq!(stored_sculpt.sculpt_positions[2], [0.0, 1.0, 0.05]);
        assert!(matches!(
            snapshot
                .provider_job_ledger
                .as_ref()
                .unwrap()
                .get("job-1")
                .unwrap()
                .state(),
            ProviderJobState::Submitting
        ));
    }

    #[test]
    fn super_persona_session_unifies_physiology_skin_living_face_and_posed_tips() {
        let mut session = SuperPersonaSession::default();
        let base_skin = foreplay_persona::SkinComplexionParams::default();

        // Standing fallback root + 5 tips are real anatomical positions, never Vec3::ZERO.
        let ((hips, rot), tips) = session.posed_root_and_tips();
        assert!(hips.y > 0.7 && hips.y < 1.1, "expected hip height ~0.92m, got {hips:?}");
        assert!(rot.is_finite());
        assert!(tips[4].y > 1.5, "expected head tip >1.5m, got {:?}", tips[4]);

        // Rest baseline via LivingPersonaFace::step_with_vitals.
        session.step_physiology_with_anatomy_bus(0.25, None);
        let rest_face = session
            .living_face_output()
            .expect("living face output after rest step")
            .clone();
        let rest_muscles = session.face_muscles().clone();

        // Hard run + fear + opt-in anatomy bus prediction (13 channels) on the SAME session driver.
        session.physiology_mut().preset =
            crate::super_persona_physiology::PhysiologyActivityPreset::Run;
        session.physiology_mut().fear = 0.85;
        session.physiology_mut().surroundings = foreplay_skin::Surroundings::at(30.0);
        session.physiology_mut().regional_plugin_enabled = true;
        session.physiology_mut().pelvic_config.enabled = true;
        let fake_anat_bus = vec![(Quat::from_rotation_x(0.2), Some(Vec3::new(0.0, 0.01, 0.0))); 13];
        for _ in 0..90 {
            let _ = session.step_physiology_with_anatomy_bus(1.0, Some(&fake_anat_bus));
        }

        // Skin complexion flush + sweat shift cleanly upward.
        let live_skin = session.physiology_skin_complexion(&base_skin);
        assert!(
            live_skin.hemoglobin_flush != base_skin.hemoglobin_flush,
            "expected flush delta, got {} vs {}",
            live_skin.hemoglobin_flush,
            base_skin.hemoglobin_flush
        );
        assert!(live_skin.sweat_amount > base_skin.sweat_amount);

        // LivingPersonaFace context + muscles respond strongly to exertion + fear.
        let hot_face = session
            .living_face_output()
            .expect("living face output after run step")
            .clone();
        assert!(hot_face.context.effort > rest_face.context.effort + 0.15);
        assert!(hot_face.context.fear > rest_face.context.fear + 0.5);
        assert!(hot_face.dermal_sweat > rest_face.dermal_sweat);
        assert_ne!(session.face_muscles(), &rest_muscles);

        // Re-evaluating with dt=0.0 (slider drag) preserves all 13 anatomy bus channels.
        let _ = session.step_physiology_with_anatomy_bus(0.0, Some(&fake_anat_bus));
        assert_eq!(
            session.physiology_summary().pelvic_surface.anatomy_bus_channels,
            13
        );

        // Hot-swapping a custom FaceInstinct replaces the live controller.
        let custom_face = FaceInstinct::neutral("studio-hot-swap-test");
        session.set_face_instinct(custom_face);
        assert_eq!(session.living_face().instinct.sources, "studio-hot-swap-test");

        // Reset restores calm baseline.
        session.reset_physiology();
        assert!(session.living_face_output().is_none());
        assert!(!session.physiology().regional_plugin_enabled);
    }

    #[test]
    fn super_persona_session_default_is_non_blocking_async_face_starter() {
        let t0 = std::time::Instant::now();
        let mut session = SuperPersonaSession::default();
        let elapsed = t0.elapsed();
        let elapsed_us = elapsed.as_micros();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        eprintln!(
            "[MV-2 G8] SuperPersonaSession::default() latency: {elapsed_us} µs ({elapsed_ms:.3} ms), starter_ready_immediately={}",
            session.is_face_starter_ready()
        );
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "SuperPersonaSession::default() blocked main thread for {elapsed:?} (limit < 50 ms)"
        );

        // Poll until background starter training completes cleanly and swaps in.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !session.is_face_starter_ready() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            session.is_face_starter_ready(),
            "background starter FaceInstinct failed to finish within timeout"
        );
        let _ = session.poll_face_starter();
        assert!(
            !session.living_face.awaiting_starter,
            "awaiting_starter must clear after poll_face_starter()"
        );
        assert_ne!(
            session.living_face().instinct.sources,
            "super-persona-pending-starter",
            "trained starter FaceInstinct must replace the neutral placeholder"
        );
        // Subsequent polls are idempotent no-ops.
        assert!(!session.poll_face_starter());
    }

    #[test]
    fn super_persona_set_face_instinct_never_clobbered_by_async_starter() {
        let mut session = SuperPersonaSession::default();
        // Force awaiting_starter = true to simulate calling set_face_instinct
        // before background starter training completes, even if another test in
        // this process already populated STARTER_FACE_INSTINCT.
        session.living_face.awaiting_starter = true;

        let custom = FaceInstinct::neutral("custom-hot-swapped-fipack");
        session.set_face_instinct(custom);
        assert!(!session.living_face.awaiting_starter);
        assert!(session.is_face_starter_ready());

        // Wait until process-wide starter is definitely ready, then poll + step.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while STARTER_FACE_INSTINCT.get().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(STARTER_FACE_INSTINCT.get().is_some());
        assert!(
            !session.poll_face_starter(),
            "poll_face_starter() must not replace an explicitly installed FaceInstinct"
        );
        session.step_physiology_with_anatomy_bus(0.1, None);
        assert_eq!(
            session.living_face().instinct.sources,
            "custom-hot-swapped-fipack",
            "explicitly hot-swapped FaceInstinct was clobbered by background starter"
        );
    }
}
