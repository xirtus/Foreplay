// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Super Persona project foundation.
//!
//! This crate is a versioned, serializable project layer over the clean-room
//! `foreplay-persona` stack: a reference-character `.mhpkg` inspection/plan,
//! optional typed look and identity resolution, and small decoded DNA 2.8 summaries.
//! It does not embed decoded geometry arrays or claim to be a full replacement
//! for the existing Persona runtime.
//!
//! Use [`SuperPersonaProject::from_package_path`] to build a project from a
//! package, [`SuperPersonaProject::to_json_pretty`] /
//! [`SuperPersonaProject::from_json_str`] for a versioned JSON round-trip, or
//! the `super-persona` CLI for `inspect` and `write-project`.
//!
//! For authoring, wrap the project in [`SuperPersonaProgram`] and apply
//! [`SuperPersonaCommand`] values with optimistic revisions, idempotent
//! requests, undo and the append-only `edit_log` ledger.

#![forbid(unsafe_code)]

mod character;
mod control_take;
mod controls;
pub mod export_package;
pub mod humanoit_handoff;
mod landmark_fit;
pub mod look_import;
pub mod mhr_static_report;
mod program;
pub mod program_cli;
mod project;
#[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
pub mod provider_http;
pub mod reference_bytes;
pub mod rights;
pub mod wizard;

pub use character::{
    CHARACTER_DOCUMENT_SCHEMA, CharacterAnimationClip, CharacterDocument, CharacterDocumentError,
    CharacterFacePose, CharacterGarmentAttachment, CharacterGroomReceipt, CharacterSource,
    CharacterSourceOrigin, CharacterSourceProvenance, GroomCardsPhysicsState, GroomCardsReceipt, GroomRenderConfig,
    MAX_CHARACTER_ANIMATION_CLIPS, MAX_CHARACTER_GARMENT_ATTACHMENTS,
    MAX_CHARACTER_GARMENT_GLB_BYTES,
};
pub use control_take::ControlTake;
pub use controls::{CharacterControl, authored_morph_control};
pub use export_package::{
    SUPER_PERSONA_EXPORT_CHARACTER_DOCUMENT_FILE, SUPER_PERSONA_EXPORT_COOKED_PACK_DIRECTORY,
    SUPER_PERSONA_EXPORT_MANIFEST_FILE, SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA,
    SUPER_PERSONA_EXPORT_PROJECT_FILE, SUPER_PERSONA_MATERIAL_DIGEST_SCHEMA,
    SuperPersonaCookInputs, SuperPersonaCookedPackProvenance, SuperPersonaCookedProvenance,
    SuperPersonaCookedRole, SuperPersonaEvaluationRole, SuperPersonaEvaluationSummary,
    SuperPersonaExportFile, SuperPersonaExportFileRole, SuperPersonaExportManifest,
    SuperPersonaLoadedPackage, SuperPersonaMaterialCounts, SuperPersonaMaterialDigest,
    evaluation_summary, export_revision_package, export_revision_package_with_cook,
    load_revision_package, material_digest,
};
pub use landmark_fit::fit_landmarks_to_proposal;
pub use look_import::{
    BODY_LOGICAL_TEXTURE_KEYS, FACE_LOGICAL_TEXTURE_KEYS, LookFinalTextureKey,
    LookFinalTextureSource, LookTextureKeyResolution, LookTextureSide,
    LookUnsupportedTextureParameter, LookVtParameter, resolve_look_texture_keys,
};

pub use program::{
    CommitReceipt, SuperPersonaChange, SuperPersonaCommand, SuperPersonaEditLog,
    SuperPersonaEditableState, SuperPersonaExportReceipt, SuperPersonaIdentitySculpt,
    SuperPersonaProgram, SuperPersonaRevisionRecord,
};
pub use project::{
    MAX_DNA_STREAM_BYTES, SUPER_PERSONA_PROJECT_FILE, SUPER_PERSONA_PROJECT_SCHEMA,
    SuperPersonaCapabilities, SuperPersonaControlLayout, SuperPersonaDnaLayerSummary,
    SuperPersonaDnaLodSummary, SuperPersonaDnaRole, SuperPersonaDnaSummary, SuperPersonaError,
    SuperPersonaProject, SuperPersonaSource, default_project_title, deterministic_project_id,
};
pub use reference_bytes::{
    REFERENCE_BYTE_LEDGER_SCHEMA, ReferenceByteAudit, ReferenceByteLedger,
    ReferenceByteLedgerEntry, ReferenceByteMatch, audit_export_package_reference_bytes,
    builtin_reference_byte_ledger, enforce_export_package_reference_bytes,
};
pub use rights::{
    RedistributableExport, RedistributionClass, RightsLedger, RightsLedgerError, RightsPolicy,
    RightsPolicyError, RightsRecord,
};
