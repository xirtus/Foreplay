// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Revisioned authoring façade for Super Persona projects.
//!
//! [`SuperPersonaProgram`] wraps one owned [`SuperPersonaProject`] and only
//! permits mutation through [`SuperPersonaProgram::apply`] or
//! [`SuperPersonaProgram::undo`]. Revisions are monotonic: revision 0 is the
//! initial document, every accepted command creates the next revision with
//! `parent_revision` pointing at its predecessor, and the append-only
//! [`SuperPersonaEditLog`] records the command, actor, optional request id,
//! pre-command state and the original receipt.
//!
//! Optimistic concurrency is mandatory: a mismatched `expected_revision`
//! returns [`SuperPersonaError::StaleRevision`] without mutation. If a caller
//! retries the same non-empty request id with the same command, the original
//! receipt is returned without creating another revision. Reusing a request
//! id for a different command is an error. Validation happens before any
//! state or ledger mutation, so a rejected command is atomic.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

use foreplay_persona::body_controls::{BodyControlError, BodyControlState};
use foreplay_persona::humanoit_macro::{HumanoitMacroError, HumanoitMacroState};
use foreplay_persona::identity_morph::{
    PersonaMorphError, validate_identity_sculpt_topology as validate_sculpt_topology,
};
use foreplay_persona::mhpkg_look::{MHPKG_LOOK_SCHEMA, MhpkgLookSpec};
use foreplay_persona::provider_jobs::{ProviderJobError, ProviderJobLedger, ProviderJobState};
use serde::{Deserialize, Serialize};

use crate::character::{
    CharacterAnimationClip, CharacterDocument, CharacterDocumentError, CharacterFacePose,
    CharacterGarmentAttachment, CharacterGroomReceipt,
};
use crate::project::{
    SUPER_PERSONA_PROJECT_FILE, SUPER_PERSONA_PROJECT_SCHEMA, SuperPersonaError,
    SuperPersonaProject, SuperPersonaSource, deterministic_project_id,
    unresolved_look_texture_warnings,
};
use crate::rights::{RedistributableExport, RightsLedger, RightsPolicy};

/// An authoring command that can be applied to a project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SuperPersonaCommand {
    /// Changes the working title. Empty/whitespace-only titles are rejected.
    SetTitle { title: String },
    /// Replaces the project's embedded look specification. The look schema is
    /// checked before commit; the data is stored verbatim (no silent lookup).
    ReplaceLook { look: MhpkgLookSpec },
    /// Attaches a complete validated CharacterDocument snapshot (source GLB
    /// receipt, character revision and complete control map).
    ///
    /// This is structural validation only: the referenced GLB and its digest
    /// were already checked by `CharacterDocument::open`; no filesystem access
    /// happens inside the program commit.
    AttachCharacterDocument { document: CharacterDocument },
    /// Replaces the attached CharacterDocument's complete control map. The
    /// current document must exist; validation and revision bump use
    /// [`CharacterDocument::with_revised_controls`].
    SetCharacterControls { controls: BTreeMap<String, f32> },
    /// Removes the attached CharacterDocument snapshot from the current state.
    ClearCharacterDocument,
    /// Replaces the complete sparse full-body control state. The state is
    /// validated with `BodyControlState::validate` before commit.
    SetBodyControls { controls: BodyControlState },
    /// Resets body controls to the canonical all-neutral, linked state while
    /// keeping a body-control snapshot attached.
    ResetBodyControls,
    /// Removes the attached body-control snapshot (all controls are absent).
    ClearBodyControls,
    /// Copies the program's current `body_controls` snapshot into the
    /// attached `CharacterDocument` through
    /// [`CharacterDocument::with_revised_body_controls`].
    ///
    /// Requires both an attached CharacterDocument and an attached
    /// program-level body-control snapshot; otherwise validation fails
    /// without changing state. The command leaves `project.body_controls`
    /// itself unchanged and does not touch the filesystem. The embedded
    /// document's own `revision` advances by one only when its body-control
    /// state actually changed, exactly like every other
    /// `CharacterDocument::with_revised_*` edit; the program revision always
    /// advances by one for an accepted command (a content-identical publish
    /// reports no changed components). Undo restores the previous embedded
    /// document state (and revision), including its previous body controls.
    PublishBodyControlsToCharacterDocument,
    /// Replaces the complete Humanoit 29-control MHR macro snapshot. The state
    /// is validated with `HumanoitMacroState::validate` before commit. It is
    /// separate from `body_controls` (the 128-control registry), and neither
    /// overwrites the other.
    SetHumanoitMacro { state: HumanoitMacroState },
    /// Resets Humanoit macros to their upstream defaults (`height=173`, other
    /// values 0) while keeping a macro snapshot attached.
    ResetHumanoitMacro,
    /// Removes the attached Humanoit macro snapshot (all macros absent).
    ClearHumanoitMacro,
    /// Copies the program-level `humanoit_macro` snapshot into the attached
    /// `CharacterDocument` through
    /// [`CharacterDocument::with_revised_humanoit_macro`].
    ///
    /// Requires both an attached CharacterDocument and a program-level
    /// Humanoit macro snapshot; otherwise validation fails without changing
    /// state. Leaves `body_controls` and the legacy control map untouched.
    PublishHumanoitMacroToCharacterDocument,
    /// Sets a named face-pose preset on the attached `CharacterDocument`
    /// through [`CharacterDocument::with_revised_face_pose`].
    ///
    /// Requires an attached CharacterDocument; otherwise validation fails
    /// without changing state. The command updates the embedded document's
    /// `face_pose` field (and its own revision when the preset changes) and
    /// leaves the controls, body controls and Humanoit macro untouched. The
    /// stored preset maps to real 263-entry raw-expression weights through
    /// [`CharacterDocument::face_pose_weights`]. This is a face-pose preset
    /// slice, not a full skeletal pose or skinned-geometry evaluation.
    SetCharacterFacePose { pose: CharacterFacePose },
    /// Clears the attached `CharacterDocument`'s face-pose preset.
    ///
    /// Requires an attached CharacterDocument. A no-op clear (preset already
    /// absent) is accepted as a program revision with no changed components.
    ClearCharacterFacePose,
    /// Replaces the attached `CharacterDocument`'s per-asset
    /// provenance/rights ledger through
    /// [`CharacterDocument::with_revised_rights_ledger`].
    ///
    /// Requires an attached CharacterDocument. The ledger is validated with
    /// [`RightsLedger::validate`] before commit; a malformed ledger is
    /// rejected atomically. Licence ids are not judged here: a missing or
    /// unknown licence stays in the snapshot and the export precondition
    /// [`SuperPersonaProgram::gate_character_redistributable_export`] refuses
    /// it with a typed `RightsViolation`. Other document fields are preserved;
    /// the document's own revision advances only when the ledger changes.
    SetCharacterRightsLedger { ledger: RightsLedger },
    /// Clears the attached `CharacterDocument`'s rights ledger.
    ///
    /// Requires an attached CharacterDocument. A missing ledger makes the
    /// export precondition refuse; a no-op clear is an accepted program
    /// revision with no changed components.
    ClearCharacterRightsLedger,
    /// Attaches a validated authored-groom receipt to the attached
    /// `CharacterDocument` through
    /// [`CharacterDocument::with_revised_authored_groom`].
    ///
    /// Requires an attached CharacterDocument. The receipt must come from
    /// [`CharacterDocument::validated_authored_groom`] (or a document created
    /// with `create_with_authored_groom`), so it pins the exact binding and
    /// curve bytes plus the source GLB digest they were validated against.
    /// `with_revised_authored_groom` re-checks the receipt structure and its
    /// source binding against the attached document before the document
    /// revision advances by one. An identical receipt is an accepted program
    /// revision with no changed components and no document revision bump.
    SetCharacterAuthoredGroom { groom: CharacterGroomReceipt },
    /// Removes the attached `CharacterDocument`'s authored-groom receipt.
    ///
    /// Requires an attached CharacterDocument. Sidecar files on disk are not
    /// deleted; a no-op clear is accepted with no changed components.
    ClearCharacterAuthoredGroom,
    /// Adds or replaces one validated garment GLB attachment on the attached
    /// `CharacterDocument` through
    /// [`CharacterDocument::with_revised_garment_attachment`].
    ///
    /// Requires an attached CharacterDocument. Build the receipt with
    /// [`CharacterDocument::validated_garment_attachment`]: it pins a
    /// self-contained skinned garment GLB sidecar under the document folder
    /// by relative path, SHA-256 and byte count and validates the actual GLB
    /// bytes. The receipt is validated again on commit (structure, garment id
    /// and attachment-count bounds). Replacing the same id with a different
    /// receipt, or adding a new id, advances the document revision by one;
    /// an identical receipt is an accepted program revision with no changed
    /// components and no document revision bump.
    SetCharacterGarment { garment: CharacterGarmentAttachment },
    /// Removes the named garment attachment from the attached
    /// `CharacterDocument` through
    /// [`CharacterDocument::with_removed_garment_attachment`].
    ///
    /// Requires an attached CharacterDocument. An unknown `garment_id` is a
    /// validation error (not a silent no-op); success advances the document
    /// revision by one. The sidecar file on disk is not deleted.
    ClearCharacterGarment { garment_id: String },
    /// Adds or replaces one validated animation clip attachment on the
    /// attached `CharacterDocument` through
    /// [`CharacterDocument::with_revised_animation_clip`].
    ///
    /// Requires an attached CharacterDocument. Build the receipt with
    /// [`CharacterDocument::validated_animation_clip`]: it pins a named glTF
    /// animation of the document's source GLB by source SHA-256/byte count,
    /// compact clip-definition digest and channel/sampler counts. The receipt
    /// is re-validated for structure and source binding on commit. Adding or
    /// replacing advances the document revision by one; an identical receipt
    /// is an accepted program revision with no changed components.
    SetCharacterAnimationClip { clip: CharacterAnimationClip },
    /// Removes the named animation clip attachment from the attached
    /// `CharacterDocument` through
    /// [`CharacterDocument::with_removed_animation_clip`].
    ///
    /// Requires an attached CharacterDocument. An unknown `clip_name` is a
    /// validation error (not a silent no-op); success advances the document
    /// revision by one.
    ClearCharacterAnimationClip { clip_name: String },
    /// Stores a topology-validated identity sculpt snapshot on the project.
    ///
    /// The four arrays are validated through the real
    /// `PersonaMorphSpace::add_sculpt` topology contract before commit: a
    /// reordered/short triangle list returns typed
    /// [`SuperPersonaError::TopologyMismatch`] and leaves the snapshot,
    /// revision and history untouched. This is the mutating command owner of
    /// the G2-3 wrong-topology precondition; it stores the authored snapshot
    /// only (no geometry evaluation or skinning is implied).
    SetIdentitySculpt { sculpt: SuperPersonaIdentitySculpt },
    /// Advances a document-local provider-job ledger from Approved to
    /// Submitting after checking the exact request bytes.
    ///
    /// Draft (or otherwise non-approved) jobs return typed
    /// [`SuperPersonaError::JobNotApproved`] without mutating the program.
    /// The command stores the updated ledger on the project, so the provider
    /// state also participates in revisions, undo/redo and save/reopen.
    BeginProviderJobSubmission {
        ledger: ProviderJobLedger,
        job_id: String,
        exact_request: Vec<u8>,
    },
}

/// The recorded kind of edit-log entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SuperPersonaChange {
    Command(SuperPersonaCommand),
    /// An undo creates a new revision equal to the state before
    /// `undone_revision`; history itself is never rewritten.
    Undo {
        undone_revision: u64,
    },
    /// A redo re-applies an undone editable state and creates a new
    /// revision; the undo/redo records are never rewritten. `redone_revision`
    /// is the revision the redo was applied from (the previous undo
    /// revision), mirroring `Undo::undone_revision`.
    Redo {
        redone_revision: u64,
    },
}

/// Topology-validated identity sculpt snapshot stored by
/// [`SuperPersonaCommand::SetIdentitySculpt`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaIdentitySculpt {
    pub rest: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub sculpt_positions: Vec<[f32; 3]>,
    pub sculpt_triangles: Vec<[u32; 3]>,
}

/// The mutable slice of a project covered by the current command set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaEditableState {
    pub title: String,
    #[serde(default)]
    pub look: Option<MhpkgLookSpec>,
    /// Complete embedded CharacterDocument snapshot, including its own
    /// revision/source receipt/controls. Kept in every ledger entry's `before`
    /// state so undo and reload restore the prior controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_document: Option<CharacterDocument>,
    /// Complete sparse BodyControlState snapshot, retained in each ledger
    /// entry's `before` state for undo and persistence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_controls: Option<BodyControlState>,
    /// Complete validated Humanoit 29-control macro snapshot, retained in
    /// each ledger entry's `before` state for undo and persistence. Separate
    /// from `body_controls`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub humanoit_macro: Option<HumanoitMacroState>,
    /// Topology-validated identity sculpt snapshot (see
    /// [`SuperPersonaCommand::SetIdentitySculpt`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_sculpt: Option<SuperPersonaIdentitySculpt>,
    /// Document-local provider job state advanced by
    /// [`SuperPersonaCommand::BeginProviderJobSubmission`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_job_ledger: Option<ProviderJobLedger>,
}

/// Receipt returned by `apply`/`undo` and retained in the edit log for
/// idempotent replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommitReceipt {
    pub previous_revision: u64,
    pub new_revision: u64,
    pub actor: String,
    pub request_id: Option<String>,
    pub changed_components: Vec<String>,
    pub invalidated_derived: Vec<String>,
    pub evaluation_digest: Option<String>,
    pub warnings: Vec<String>,
    pub unresolved: Vec<String>,
    pub evidence_id: String,
}

/// Result of [`SuperPersonaProgram::export_character_document`]: the
/// rights-gate-cleared asset ids plus the exact project revision and digest
/// the export was allowed for. The operation returns no receipt/asset list
/// when the policy refuses the ledger (typed `RightsViolation`), so a failed
/// export has no payload to write.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaExportReceipt {
    pub revision: u64,
    pub canonical_digest: String,
    pub asset_ids: Vec<String>,
}

/// One append-only revision-ledger entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaRevisionRecord {
    pub revision: u64,
    pub parent_revision: Option<u64>,
    pub change: SuperPersonaChange,
    pub actor: String,
    pub request_id: Option<String>,
    /// State before the command/undo, retained so undo works after reload.
    pub before: SuperPersonaEditableState,
    /// The original receipt; idempotent retry returns this exact value.
    pub receipt: CommitReceipt,
}

/// Persistent revision ledger stored in the project JSON.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaEditLog {
    #[serde(default)]
    pub base_revision: u64,
    #[serde(default)]
    pub commands: Vec<SuperPersonaRevisionRecord>,
}

/// One open, owned project with optimistic-concurrency authoring.
#[derive(Clone, Debug, PartialEq)]
pub struct SuperPersonaProgram {
    project: SuperPersonaProject,
    /// Revision this program was opened from (or last saved to) and the file
    /// it came from. `None` for a fresh in-memory project.
    persisted: RefCell<Option<PersistedProgramFile>>,
    /// Editable-state snapshots that [`Self::undo`] can restore, oldest
    /// first. Rebuilt from the append-only edit log when a program is opened,
    /// so undo history survives save/reopen without a side-car file.
    undo_stack: Vec<SuperPersonaEditableState>,
    /// Editable-state snapshots that [`Self::redo`] can restore after one or
    /// more undos, with the next redo target on top. Rebuilt best-effort from
    /// the edit log on open; a new accepted command clears this branch.
    redo_stack: Vec<SuperPersonaEditableState>,
}

#[derive(Clone, Debug, PartialEq)]
struct PersistedProgramFile {
    path: PathBuf,
    revision: u64,
}

impl SuperPersonaProgram {
    /// Wraps a decoded project after filling backward-compatible metadata
    /// fields (stable project id, default title) and checking its schema.
    pub fn from_project(mut project: SuperPersonaProject) -> Result<Self, SuperPersonaError> {
        if project.schema != SUPER_PERSONA_PROJECT_SCHEMA {
            return Err(SuperPersonaError::UnsupportedSchema {
                found: project.schema,
                expected: SUPER_PERSONA_PROJECT_SCHEMA,
            });
        }
        project.normalize_runtime_metadata();
        if let Some(document) = &project.character_document {
            document
                .validate_in_memory()
                .map_err(character_validation_error)?;
        }
        if let Some(controls) = &project.body_controls {
            controls.validate().map_err(body_control_validation_error)?;
        }
        if let Some(state) = &project.humanoit_macro {
            state.validate().map_err(humanoit_macro_validation_error)?;
        }
        let (undo_stack, redo_stack) = reconstruct_history_stacks(&project);
        Ok(Self {
            project,
            persisted: RefCell::new(None),
            undo_stack,
            redo_stack,
        })
    }

    /// Creates an authored, source-less project with revision 0 and a
    /// deterministic id derived from its title.
    pub fn new_project(title: &str) -> Result<Self, SuperPersonaError> {
        validate_title(title)?;
        let source = SuperPersonaSource {
            package_path: None,
            package_file_bytes: None,
            package_sha256: None,
            look_path: None,
            look_sha256: None,
            package_name: title.to_string(),
            object_path: String::new(),
            asset_type: "authored".to_string(),
            engine_version: String::new(),
            face_dna_sha256: None,
            body_dna_sha256: None,
        };
        let project = SuperPersonaProject {
            schema: SUPER_PERSONA_PROJECT_SCHEMA.to_string(),
            project_id: deterministic_project_id(&source),
            revision: 0,
            parent_revision: None,
            title: title.to_string(),
            source,
            inspection: None,
            plan: None,
            look: None,
            look_import_report: None,
            character_document: None,
            body_controls: None,
            humanoit_macro: None,
            identity_sculpt: None,
            provider_job_ledger: None,
            identity: None,
            face_dna: None,
            body_dna: None,
            edit_log: SuperPersonaEditLog::default(),
            warnings: Vec::new(),
        };
        Ok(Self {
            project,
            persisted: RefCell::new(None),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        })
    }

    /// Loads a program from `super-persona.project.json` or an explicit JSON
    /// file. If `path` is a directory it is joined with the default filename.
    pub fn open(path: &Path) -> Result<Self, SuperPersonaError> {
        let file = if path.is_dir() {
            path.join(SUPER_PERSONA_PROJECT_FILE)
        } else {
            path.to_path_buf()
        };
        let project = SuperPersonaProject::from_json_path(&file)?;
        let opened_revision = project.revision;
        let program = Self::from_project(project)?;
        *program.persisted.borrow_mut() = Some(PersistedProgramFile {
            path: file,
            revision: opened_revision,
        });
        Ok(program)
    }

    /// Saves the full project (including revision, parent and edit log) under
    /// an exclusive publication lock, after checking that the file on disk is
    /// still at the revision this program was opened from (or last saved to).
    ///
    /// A directory path writes `<dir>/super-persona.project.json`; a file path
    /// (for example one ending in `.json`) is written directly. If another
    /// writer advanced the file since this program last read/saved it, the
    /// save returns [`SuperPersonaError::StaleRevision`] and leaves the file
    /// untouched.
    pub fn save(&self, path: &Path) -> Result<PathBuf, SuperPersonaError> {
        let destination = super_persona_save_destination(path)?;
        let expected = self
            .persisted
            .borrow()
            .as_ref()
            .map_or(0, |persisted| persisted.revision);
        let _lock = lock_super_persona_publication(&destination)?;
        if let Some(actual) = current_project_revision(&destination)? {
            if actual != expected {
                return Err(SuperPersonaError::StaleRevision { expected, actual });
            }
        }
        let text = self.project.to_json_pretty()?;
        std::fs::write(&destination, text)?;
        *self.persisted.borrow_mut() = Some(PersistedProgramFile {
            path: destination.clone(),
            revision: self.project.revision,
        });
        Ok(destination)
    }

    /// Checks that the bound file on disk is still at the revision this
    /// program was opened from (or last saved to). A fileless in-memory
    /// project is always fresh. A missing bound file is treated as fresh so
    /// the next save can recreate it.
    pub fn check_file_freshness(&self) -> Result<(), SuperPersonaError> {
        let persisted = self
            .persisted
            .borrow()
            .as_ref()
            .map(|persisted| (persisted.path.clone(), persisted.revision));
        let Some((path, expected)) = persisted else {
            return Ok(());
        };
        if let Some(actual) = current_project_revision(&path)? {
            if actual != expected {
                return Err(SuperPersonaError::StaleRevision { expected, actual });
            }
        }
        Ok(())
    }

    /// Runs the source-rights redistribution gate through this facade and
    /// maps [`RightsPolicyError`] into the typed
    /// [`SuperPersonaError::RightsViolation`] precondition.
    pub fn gate_redistributable_export(
        &self,
        policy: &RightsPolicy,
        ledger: &RightsLedger,
    ) -> Result<RedistributableExport, SuperPersonaError> {
        Ok(ledger.gate_redistributable_export(policy)?)
    }

    /// Export precondition using the rights ledger stored on the attached
    /// `CharacterDocument`.
    ///
    /// Runs the same [`RightsPolicy::gate_redistributable_export`] gate as
    /// [`Self::gate_redistributable_export`], but reads the ledger from the
    /// current document snapshot, so `SetCharacterRightsLedger` /
    /// `ClearCharacterRightsLedger`, undo/redo and save/open control what may
    /// be exported. Returns a typed [`SuperPersonaError::RightsViolation`]
    /// for an unknown or non-redistributable licence record, or when no
    /// character document / no rights ledger is attached. Pure: nothing is
    /// mutated.
    pub fn gate_character_redistributable_export(
        &self,
        policy: &RightsPolicy,
    ) -> Result<RedistributableExport, SuperPersonaError> {
        let Some(document) = self.project.character_document.as_ref() else {
            return Err(SuperPersonaError::RightsViolation(
                "cannot gate redistributable export: no character document is attached"
                    .to_string(),
            ));
        };
        let Some(ledger) = document.rights_ledger() else {
            return Err(SuperPersonaError::RightsViolation(
                "cannot gate redistributable export: no character rights ledger is attached"
                    .to_string(),
            ));
        };
        Ok(ledger.gate_redistributable_export(policy)?)
    }

    /// Actual redistributable character export: refuses with typed
    /// [`SuperPersonaError::RightsViolation`] when the attached document has
    /// no cleared ledger (unknown licence, non-redistributable class, missing
    /// document/ledger), and only on success returns the cleared asset ids
    /// together with the exact revision and canonical digest authorized.
    ///
    /// Pure: no project state is changed and no bytes are written on either
    /// path. The returned [`SuperPersonaExportReceipt`] is the payload a
    /// caller may serialize; a failed call returns no payload.
    pub fn export_character_document(
        &self,
        policy: &RightsPolicy,
    ) -> Result<SuperPersonaExportReceipt, SuperPersonaError> {
        let cleared = self.gate_character_redistributable_export(policy)?;
        Ok(SuperPersonaExportReceipt {
            revision: self.project.revision,
            canonical_digest: self.project.canonical_digest()?,
            asset_ids: cleared.asset_ids,
        })
    }

    /// Validates an identity sculpt's vertex order and triangle list against
    /// its body base before an anatomy/sculpt edit could be proposed.
    ///
    /// The real `PersonaMorphError::TopologyMismatch` precondition maps to
    /// [`SuperPersonaError::TopologyMismatch`]; other geometry/input errors
    /// stay [`SuperPersonaError::Validation`]. This is the shared validator
    /// called by the mutating [`SuperPersonaCommand::SetIdentitySculpt`]
    /// owner; it can also be used directly to check a proposal.
    pub fn validate_identity_sculpt_topology(
        rest: &[[f32; 3]],
        triangles: &[[u32; 3]],
        sculpt_positions: &[[f32; 3]],
        sculpt_triangles: &[[u32; 3]],
    ) -> Result<(), SuperPersonaError> {
        validate_sculpt_topology(rest, triangles, sculpt_positions, sculpt_triangles).map_err(
            |error| match error {
                PersonaMorphError::TopologyMismatch => SuperPersonaError::TopologyMismatch(
                    "identity sculpt vertex order/triangles do not match the body topology"
                        .to_string(),
                ),
                other => {
                    SuperPersonaError::Validation(format!("invalid identity sculpt: {other}"))
                }
            },
        )
    }

    /// Reports [`SuperPersonaError::UnsupportedCapability`] when `setting`
    /// is one of the look settings the current pipeline retains but cannot
    /// consume (per [`MhpkgLookSpec::import_report`]).
    ///
    /// Active fields pass, unsupported fields are rejected with the typed
    /// capability error, and unknown names remain a plain validation error.
    pub fn check_look_setting_capability(
        look: &MhpkgLookSpec,
        setting: &str,
    ) -> Result<(), SuperPersonaError> {
        let report = look.import_report();
        if report.active_fields.iter().any(|field| field == setting) {
            return Ok(());
        }
        if report.unsupported_fields.iter().any(|field| field == setting) {
            return Err(SuperPersonaError::UnsupportedCapability(format!(
                "look setting '{setting}' is retained but not supported by the current Persona pipeline"
            )));
        }
        Err(SuperPersonaError::Validation(format!(
            "unknown look setting '{setting}'"
        )))
    }

    /// Fails with [`SuperPersonaError::DeterminismMismatch`] when the current
    /// canonical document digest differs from `expected` (lower-case hex).
    pub fn require_canonical_digest(&self, expected: &str) -> Result<(), SuperPersonaError> {
        let actual = self.project.canonical_digest()?;
        if actual != expected {
            return Err(SuperPersonaError::DeterminismMismatch(format!(
                "canonical digest {actual} does not match expected {expected}"
            )));
        }
        Ok(())
    }

    /// Content/equivalence digest of the current editable project state.
    ///
    /// Delegates to [`SuperPersonaProject::editable_digest`]: every serialized
    /// project field except `revision`, `parent_revision` and `edit_log`.
    /// Undo/redo that restore the same editable state reproduce this digest
    /// even though [`Self::require_canonical_digest`] (the all-fields digest)
    /// advances with the ledger.
    pub fn editable_digest(&self) -> Result<String, SuperPersonaError> {
        self.project.editable_digest()
    }

    /// Requires a provider job to be in [`ProviderJobState::Approved`] before
    /// it may be submitted. Draft or later states return the typed
    /// [`SuperPersonaError::JobNotApproved`] precondition; unknown job ids
    /// stay a plain validation error.
    pub fn require_provider_job_approved(
        ledger: &ProviderJobLedger,
        job_id: &str,
    ) -> Result<(), SuperPersonaError> {
        let job = ledger.get(job_id).map_err(|error| {
            SuperPersonaError::Validation(format!("provider job '{job_id}': {error}"))
        })?;
        if matches!(job.state(), ProviderJobState::Approved) {
            return Ok(());
        }
        Err(SuperPersonaError::JobNotApproved(format!(
            "provider job '{job_id}' is not approved (state {:?})",
            job.state()
        )))
    }

    /// Immutable current project snapshot.
    #[must_use]
    pub fn snapshot(&self) -> &SuperPersonaProject {
        &self.project
    }

    /// Alias for [`Self::snapshot`].
    #[must_use]
    pub fn project(&self) -> &SuperPersonaProject {
        &self.project
    }

    /// Consumes the program and returns its current project.
    #[must_use]
    pub fn into_project(self) -> SuperPersonaProject {
        self.project
    }

    #[must_use]
    pub fn project_id(&self) -> &str {
        &self.project.project_id
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.project.revision
    }

    #[must_use]
    pub fn parent_revision(&self) -> Option<u64> {
        self.project.parent_revision
    }

    #[must_use]
    pub fn title(&self) -> &str {
        &self.project.title
    }

    #[must_use]
    pub fn look(&self) -> Option<&MhpkgLookSpec> {
        self.project.look.as_ref()
    }

    /// The attached CharacterDocument snapshot, if any.
    #[must_use]
    pub fn character_document(&self) -> Option<&CharacterDocument> {
        self.project.character_document.as_ref()
    }

    /// The attached character's complete authored control map, if any.
    #[must_use]
    pub fn character_controls(&self) -> Option<&BTreeMap<String, f32>> {
        self.character_document().map(CharacterDocument::controls)
    }

    /// The attached CharacterDocument's own revision, if any.
    #[must_use]
    pub fn character_revision(&self) -> Option<u64> {
        self.character_document().map(CharacterDocument::revision)
    }

    /// The attached sparse full-body control state, if any.
    #[must_use]
    pub fn body_controls(&self) -> Option<&BodyControlState> {
        self.project.body_controls.as_ref()
    }

    /// The attached Humanoit 29-control macro snapshot, if any.
    ///
    /// This is separate from [`Self::body_controls`]; both may be attached
    /// independently.
    #[must_use]
    pub fn humanoit_macro(&self) -> Option<&HumanoitMacroState> {
        self.project.humanoit_macro.as_ref()
    }

    /// Append-only revision history, oldest first.
    #[must_use]
    pub fn history(&self) -> &[SuperPersonaRevisionRecord] {
        &self.project.edit_log.commands
    }

    /// Whether [`Self::undo`] has an editable-state snapshot to restore.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether [`Self::redo`] has an undone editable-state snapshot to restore.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Applies one command optimistically.
    ///
    /// Ordering: an existing request id is checked first (idempotent replay
    /// returns the original receipt; a different command with the same id is
    /// rejected), then `expected_revision` is checked against the current
    /// revision, then the command is validated, and only then is state/ledger
    /// mutated atomically.
    pub fn apply(
        &mut self,
        expected_revision: u64,
        command: SuperPersonaCommand,
        actor: &str,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, SuperPersonaError> {
        if let Some(request_id) = request_id
            && let Some(record) = self
                .project
                .edit_log
                .commands
                .iter()
                .rev()
                .find(|record| record.request_id.as_deref() == Some(request_id))
        {
            if record.change == SuperPersonaChange::Command(command.clone()) {
                return Ok(record.receipt.clone());
            }
            return Err(SuperPersonaError::IdempotencyConflict {
                request_id: request_id.to_string(),
            });
        }
        if let Some(request_id) = request_id
            && request_id.is_empty()
        {
            return Err(SuperPersonaError::Validation(
                "request_id must not be empty".to_string(),
            ));
        }
        self.check_file_freshness()?;
        if expected_revision != self.project.revision {
            return Err(SuperPersonaError::StaleRevision {
                expected: expected_revision,
                actual: self.project.revision,
            });
        }

        let before = current_state(&self.project);
        let mut after = before.clone();
        match &command {
            SuperPersonaCommand::SetTitle { title } => {
                validate_title(title)?;
                after.title = title.clone();
            }
            SuperPersonaCommand::ReplaceLook { look } => {
                validate_look(look)?;
                if let Some(plan) = self.project.plan.as_ref() {
                    let unresolved = unresolved_look_texture_warnings(plan, look);
                    if !unresolved.is_empty() {
                        return Err(SuperPersonaError::UnresolvedRefs(
                            unresolved.join("; "),
                        ));
                    }
                }
                after.look = Some(look.clone());
            }
            SuperPersonaCommand::AttachCharacterDocument { document } => {
                document
                    .validate_in_memory()
                    .map_err(character_validation_error)?;
                after.character_document = Some(document.clone());
            }
            SuperPersonaCommand::SetCharacterControls { controls } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character controls: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_controls(controls.clone())
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterDocument => {
                after.character_document = None;
            }
            SuperPersonaCommand::SetBodyControls { controls } => {
                controls.validate().map_err(body_control_validation_error)?;
                after.body_controls = Some(controls.clone());
            }
            SuperPersonaCommand::ResetBodyControls => {
                after.body_controls = Some(BodyControlState::new());
            }
            SuperPersonaCommand::ClearBodyControls => {
                after.body_controls = None;
            }
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot publish body controls: no character document is attached"
                            .to_string(),
                    )
                })?;
                let controls = before.body_controls.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot publish body controls: no body controls are attached".to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_body_controls(controls.clone())
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetHumanoitMacro { state } => {
                state.validate().map_err(humanoit_macro_validation_error)?;
                after.humanoit_macro = Some(state.clone());
            }
            SuperPersonaCommand::ResetHumanoitMacro => {
                after.humanoit_macro = Some(HumanoitMacroState::new());
            }
            SuperPersonaCommand::ClearHumanoitMacro => {
                after.humanoit_macro = None;
            }
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot publish humanoit macro: no character document is attached"
                            .to_string(),
                    )
                })?;
                let state = before.humanoit_macro.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot publish humanoit macro: no humanoit macro state is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_humanoit_macro(state.clone())
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetCharacterFacePose { pose } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character face pose: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_face_pose(Some(*pose))
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterFacePose => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot clear character face pose: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_face_pose(None)
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetCharacterRightsLedger { ledger } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character rights ledger: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_rights_ledger(Some(ledger.clone()))
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterRightsLedger => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot clear character rights ledger: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_rights_ledger(None)
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetCharacterAuthoredGroom { groom } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character authored groom: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_authored_groom(Some(groom.clone()))
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterAuthoredGroom => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot clear character authored groom: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_authored_groom(None)
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetCharacterGarment { garment } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character garment: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_garment_attachment(garment.clone())
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterGarment { garment_id } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot clear character garment: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_removed_garment_attachment(garment_id)
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetCharacterAnimationClip { clip } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot set character animation clip: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_revised_animation_clip(clip.clone())
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::ClearCharacterAnimationClip { clip_name } => {
                let current = before.character_document.as_ref().ok_or_else(|| {
                    SuperPersonaError::Validation(
                        "cannot clear character animation clip: no character document is attached"
                            .to_string(),
                    )
                })?;
                after.character_document = Some(
                    current
                        .with_removed_animation_clip(clip_name)
                        .map_err(character_validation_error)?,
                );
            }
            SuperPersonaCommand::SetIdentitySculpt { sculpt } => {
                Self::validate_identity_sculpt_topology(
                    &sculpt.rest,
                    &sculpt.triangles,
                    &sculpt.sculpt_positions,
                    &sculpt.sculpt_triangles,
                )?;
                after.identity_sculpt = Some(sculpt.clone());
            }
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger,
                job_id,
                exact_request,
            } => {
                Self::require_provider_job_approved(ledger, job_id)?;
                let mut submitted = ledger.clone();
                submitted
                    .begin_submission(job_id, exact_request)
                    .map_err(provider_job_command_error)?;
                after.provider_job_ledger = Some(submitted);
            }
        }
        let new_revision = self
            .project
            .revision
            .checked_add(1)
            .ok_or(SuperPersonaError::RevisionOverflow)?;
        let receipt = build_receipt(
            &self.project,
            &before,
            &after,
            new_revision,
            actor,
            request_id,
        );
        let record = SuperPersonaRevisionRecord {
            revision: new_revision,
            parent_revision: Some(self.project.revision),
            change: SuperPersonaChange::Command(command),
            actor: actor.to_string(),
            request_id: request_id.map(str::to_owned),
            before: before.clone(),
            receipt: receipt.clone(),
        };
        self.project.title = after.title;
        self.project.look = after.look;
        self.project.character_document = after.character_document;
        self.project.body_controls = after.body_controls;
        self.project.humanoit_macro = after.humanoit_macro;
        self.project.identity_sculpt = after.identity_sculpt;
        self.project.provider_job_ledger = after.provider_job_ledger;
        self.project.revision = new_revision;
        self.project.parent_revision = record.parent_revision;
        self.project.edit_log.commands.push(record);
        self.undo_stack.push(before);
        self.redo_stack.clear();
        Ok(receipt)
    }

    /// Publishes the program's current body-control snapshot into the
    /// attached [`CharacterDocument`] through a normal revisioned command.
    ///
    /// Equivalent to applying
    /// [`SuperPersonaCommand::PublishBodyControlsToCharacterDocument`] and
    /// therefore inherits expected-revision checking, request-id idempotency
    /// and undo. Both an attached CharacterDocument and an attached
    /// program-level `body_controls` snapshot are required.
    pub fn publish_body_controls_to_character_document(
        &mut self,
        expected_revision: u64,
        actor: &str,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, SuperPersonaError> {
        self.apply(
            expected_revision,
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
            actor,
            request_id,
        )
    }

    /// Publishes the program's current Humanoit macro snapshot into the
    /// attached [`CharacterDocument`] through a normal revisioned command.
    ///
    /// Equivalent to applying
    /// [`SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument`] and
    /// therefore inherits expected-revision checking, request-id idempotency
    /// and undo. Both an attached CharacterDocument and an attached
    /// program-level `humanoit_macro` snapshot are required. The document's
    /// `body_controls` and legacy control map are left untouched.
    pub fn publish_humanoit_macro_to_character_document(
        &mut self,
        expected_revision: u64,
        actor: &str,
        request_id: Option<&str>,
    ) -> Result<CommitReceipt, SuperPersonaError> {
        self.apply(
            expected_revision,
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument,
            actor,
            request_id,
        )
    }

    /// Undoes the most recent undoable edit by restoring the previous
    /// editable-state snapshot as a new revision.
    ///
    /// The undo stack is seeded from committed commands (each accepted
    /// [`Self::apply`] pushes the pre-command state) and is rebuilt from the
    /// append-only edit log on open. Each undo pushes the state it leaves onto
    /// the redo stack, so repeated undos walk backwards one edit at a time.
    /// History is never rewritten; the new revision records
    /// [`SuperPersonaChange::Undo`]. An empty undo stack returns
    /// [`SuperPersonaError::NothingToUndo`] without mutation.
    pub fn undo(&mut self, expected_revision: u64) -> Result<CommitReceipt, SuperPersonaError> {
        if expected_revision != self.project.revision {
            return Err(SuperPersonaError::StaleRevision {
                expected: expected_revision,
                actual: self.project.revision,
            });
        }
        self.check_file_freshness()?;
        self.validate_history_head()?;
        let Some(after) = self.undo_stack.last().cloned() else {
            return Err(SuperPersonaError::NothingToUndo {
                revision: self.project.revision,
            });
        };
        let before = current_state(&self.project);
        let previous_revision = self.project.revision;
        let new_revision = previous_revision
            .checked_add(1)
            .ok_or(SuperPersonaError::RevisionOverflow)?;
        let receipt = build_receipt(&self.project, &before, &after, new_revision, "undo", None);
        let record = SuperPersonaRevisionRecord {
            revision: new_revision,
            parent_revision: Some(previous_revision),
            change: SuperPersonaChange::Undo {
                undone_revision: previous_revision,
            },
            actor: "undo".to_string(),
            request_id: None,
            before: before.clone(),
            receipt: receipt.clone(),
        };
        self.undo_stack.pop();
        self.redo_stack.push(before);
        restore_editable_state(&mut self.project, after);
        self.project.revision = new_revision;
        self.project.parent_revision = Some(previous_revision);
        self.project.edit_log.commands.push(record);
        Ok(receipt)
    }

    /// Redoes the most recently undone edit by restoring its editable-state
    /// snapshot as a new revision.
    ///
    /// [`Self::undo`] pushes the state it leaves onto the redo stack; each
    /// accepted redo pops one snapshot, pushes the state it leaves back onto
    /// the undo stack and records [`SuperPersonaChange::Redo`] in the
    /// append-only ledger. An accepted command clears the redo branch. The
    /// stacks are rebuilt from the edit log by [`Self::open`], so undo/redo
    /// pairs keep working after save/reopen. An empty redo stack returns
    /// [`SuperPersonaError::NothingToRedo`] without mutation. Revisions stay
    /// monotonic and the expected-revision CAS and file-freshness checks apply
    /// exactly as for other mutations.
    pub fn redo(&mut self, expected_revision: u64) -> Result<CommitReceipt, SuperPersonaError> {
        if expected_revision != self.project.revision {
            return Err(SuperPersonaError::StaleRevision {
                expected: expected_revision,
                actual: self.project.revision,
            });
        }
        self.check_file_freshness()?;
        self.validate_history_head()?;
        let Some(after) = self.redo_stack.last().cloned() else {
            return Err(SuperPersonaError::NothingToRedo {
                revision: self.project.revision,
            });
        };
        let before = current_state(&self.project);
        let previous_revision = self.project.revision;
        let new_revision = previous_revision
            .checked_add(1)
            .ok_or(SuperPersonaError::RevisionOverflow)?;
        let receipt = build_receipt(&self.project, &before, &after, new_revision, "redo", None);
        let record = SuperPersonaRevisionRecord {
            revision: new_revision,
            parent_revision: Some(previous_revision),
            change: SuperPersonaChange::Redo {
                redone_revision: previous_revision,
            },
            actor: "redo".to_string(),
            request_id: None,
            before: before.clone(),
            receipt: receipt.clone(),
        };
        self.redo_stack.pop();
        self.undo_stack.push(before);
        restore_editable_state(&mut self.project, after);
        self.project.revision = new_revision;
        self.project.parent_revision = Some(previous_revision);
        self.project.edit_log.commands.push(record);
        Ok(receipt)
    }

    fn validate_history_head(&self) -> Result<(), SuperPersonaError> {
        if let Some(last) = self.project.edit_log.commands.last()
            && last.revision != self.project.revision
        {
            return Err(SuperPersonaError::Validation(format!(
                "edit log head revision {} does not match document revision {}",
                last.revision, self.project.revision
            )));
        }
        Ok(())
    }
}

fn restore_editable_state(project: &mut SuperPersonaProject, state: SuperPersonaEditableState) {
    project.title = state.title;
    project.look = state.look;
    project.character_document = state.character_document;
    project.body_controls = state.body_controls;
    project.humanoit_macro = state.humanoit_macro;
    project.identity_sculpt = state.identity_sculpt;
    project.provider_job_ledger = state.provider_job_ledger;
}

fn reconstruct_history_stacks(
    project: &SuperPersonaProject,
) -> (
    Vec<SuperPersonaEditableState>,
    Vec<SuperPersonaEditableState>,
) {
    let mut undo_stack = Vec::new();
    let mut redo_stack = Vec::new();
    for record in &project.edit_log.commands {
        match record.change {
            SuperPersonaChange::Command(_) => {
                undo_stack.push(record.before.clone());
                redo_stack.clear();
            }
            SuperPersonaChange::Undo { .. } => {
                if undo_stack.pop().is_some() {
                    redo_stack.push(record.before.clone());
                }
            }
            SuperPersonaChange::Redo { .. } => {
                if redo_stack.pop().is_some() {
                    undo_stack.push(record.before.clone());
                }
            }
        }
    }
    (undo_stack, redo_stack)
}

fn super_persona_save_destination(path: &Path) -> Result<PathBuf, SuperPersonaError> {
    let looks_like_json_file = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if path.is_dir() || !looks_like_json_file {
        std::fs::create_dir_all(path)?;
        Ok(path.join(SUPER_PERSONA_PROJECT_FILE))
    } else {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        if let Some(parent) = parent {
            std::fs::create_dir_all(parent)?;
        }
        Ok(path.to_path_buf())
    }
}

fn lock_super_persona_publication(
    project_file: &Path,
) -> Result<std::fs::File, SuperPersonaError> {
    let parent = project_file
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let lock_path = parent.join(".super-persona-publication.lock");
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    lock.lock()?;
    Ok(lock)
}

fn current_project_revision(path: &Path) -> Result<Option<u64>, SuperPersonaError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(SuperPersonaProject::from_json_str(&text)?.revision)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn character_validation_error(error: CharacterDocumentError) -> SuperPersonaError {
    match error {
        CharacterDocumentError::SourcePath => SuperPersonaError::UnsupportedCapability(format!(
            "character source is outside the portable document-folder scope: {error}"
        )),
        CharacterDocumentError::SourceChanged => SuperPersonaError::DeterminismMismatch(format!(
            "character source digest no longer matches its recorded bytes: {error}"
        )),
        other => SuperPersonaError::Validation(format!("invalid character document: {other}")),
    }
}

fn body_control_validation_error(error: BodyControlError) -> SuperPersonaError {
    SuperPersonaError::Validation(format!("invalid body controls: {error}"))
}

fn humanoit_macro_validation_error(error: HumanoitMacroError) -> SuperPersonaError {
    SuperPersonaError::Validation(format!("invalid humanoit macro: {error}"))
}

fn provider_job_command_error(error: ProviderJobError) -> SuperPersonaError {
    match error {
        ProviderJobError::InvalidTransition | ProviderJobError::ApprovalMismatch => {
            SuperPersonaError::JobNotApproved(format!(
                "provider job submission precondition failed: {error}"
            ))
        }
        other => SuperPersonaError::Validation(format!("provider job submission failed: {other}")),
    }
}

fn current_state(project: &SuperPersonaProject) -> SuperPersonaEditableState {
    SuperPersonaEditableState {
        title: project.title.clone(),
        look: project.look.clone(),
        character_document: project.character_document.clone(),
        body_controls: project.body_controls.clone(),
        humanoit_macro: project.humanoit_macro.clone(),
        identity_sculpt: project.identity_sculpt.clone(),
        provider_job_ledger: project.provider_job_ledger.clone(),
    }
}

fn validate_title(title: &str) -> Result<(), SuperPersonaError> {
    if title.trim().is_empty() {
        return Err(SuperPersonaError::Validation(
            "title must not be empty or whitespace-only".to_string(),
        ));
    }
    if title.chars().count() > 200 {
        return Err(SuperPersonaError::Validation(
            "title must be at most 200 Unicode scalar values".to_string(),
        ));
    }
    Ok(())
}

fn validate_look(look: &MhpkgLookSpec) -> Result<(), SuperPersonaError> {
    if look.schema != MHPKG_LOOK_SCHEMA {
        return Err(SuperPersonaError::Validation(format!(
            "look schema '{}' is not '{}'",
            look.schema, MHPKG_LOOK_SCHEMA
        )));
    }
    Ok(())
}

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

fn build_receipt(
    project: &SuperPersonaProject,
    before: &SuperPersonaEditableState,
    after: &SuperPersonaEditableState,
    new_revision: u64,
    actor: &str,
    request_id: Option<&str>,
) -> CommitReceipt {
    let changed = changed_components(before, after);
    let invalidated_derived = changed
        .iter()
        .filter(|part| {
            *part == "look"
                || *part == "character"
                || *part == "body_controls"
                || *part == "humanoit_macro"
                || *part == "identity_sculpt"
        })
        .cloned()
        .collect();
    CommitReceipt {
        previous_revision: project.revision,
        new_revision,
        actor: actor.to_string(),
        request_id: request_id.map(str::to_owned),
        changed_components: changed,
        invalidated_derived,
        evaluation_digest: None,
        warnings: project.warnings.clone(),
        unresolved: Vec::new(),
        evidence_id: format!("{}@{new_revision}", project.project_id),
    }
}
