// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal self-contained Super Persona export package.
//!
//! An export is a directory written from the current saved project snapshot
//! (one revision) after the existing rights gate clears it. The package holds
//! the project JSON, the embedded CharacterDocument snapshot, the source GLB
//! and all referenced authored-groom/garment sidecars, plus a hash-pinned
//! provenance manifest. [`load_revision_package`] reads only the package
//! directory; it never resolves the original project/document paths.
//!
//! Scope: this is a validated release artifact and load/evaluation-summary
//! parity check, not a character evaluator or a replacement for
//! `PersonaCookedPack` binary cooking.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use foreplay_assets::{PERSONA_PACK_VERSION, PersonaCookedPack, cook_persona_pack_from_dna_v28};
use foreplay_persona::runtime_look::{RuntimeLookDocument, RuntimeLookPreviewSummary};

use crate::character::{CharacterDocument, CharacterDocumentError};
use crate::look_import::{
    LookFinalTextureSource, LookTextureKeyResolution, resolve_look_texture_keys,
};
use crate::program::SuperPersonaProgram;
use crate::project::{
    SuperPersonaCapabilities, SuperPersonaDnaSummary, SuperPersonaError, SuperPersonaProject,
};
use crate::rights::RightsPolicy;

/// Export package manifest schema.
pub const SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA: &str = "foreplay.super-persona.export-package/2";
/// File name of the package manifest at the package root.
pub const SUPER_PERSONA_EXPORT_MANIFEST_FILE: &str = "super-persona.export.json";
/// Relative path of the saved project JSON inside the package.
pub const SUPER_PERSONA_EXPORT_PROJECT_FILE: &str = "project/super-persona.project.json";
/// Relative path of the exported CharacterDocument snapshot inside the package.
pub const SUPER_PERSONA_EXPORT_CHARACTER_DOCUMENT_FILE: &str = "project/Character.persona.json";
/// Prefix of a cooked FPPERS01 artifact relative to the package root.
pub const SUPER_PERSONA_EXPORT_COOKED_PACK_DIRECTORY: &str = "cooked";
/// Schema tag for the logical material-input digest.
pub const SUPER_PERSONA_MATERIAL_DIGEST_SCHEMA: &str = "foreplay.super-persona.material-digest/1";
const PROJECT_DIRECTORY: &str = "project";
const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;
static NEXT_STAGING: AtomicU64 = AtomicU64::new(0);

/// Role of one file listed by the provenance manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuperPersonaExportFileRole {
    Project,
    CharacterDocument,
    SourceGlb,
    AuthoredGroomBinding,
    AuthoredGroomCurves,
    GarmentGlb,
    CookedPersonaPack,
}

/// One manifest file entry. `relative_path` is portable and relative to the
/// package root; `sha256` is the exact byte digest, `bytes` the byte count.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaExportFile {
    pub relative_path: String,
    pub sha256: String,
    pub bytes: u64,
    pub role: SuperPersonaExportFileRole,
}

/// Counts and capability report for one decoded DNA role, derived only from
/// the project's stored evaluation summaries.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaEvaluationRole {
    pub joint_count: usize,
    pub mesh_count: usize,
    pub raw_control_count: usize,
    pub gui_control_count: usize,
    pub blend_shape_channel_count: usize,
    pub animated_map_count: usize,
    pub rbf_solver_count: usize,
    pub rbf_pose_count: usize,
    pub twist_count: usize,
    pub swing_count: usize,
    pub vertex_position_count: Option<usize>,
    pub face_count: Option<usize>,
    /// SHA-256 of the canonical geometry fingerprint (counts + per-channel
    /// hashes) when decoded geometry is present.
    pub geometry_digest: Option<String>,
    pub capabilities: Option<SuperPersonaCapabilities>,
}

/// Export/import evaluation-summary equality payload.
///
/// `evaluated_digest` is SHA-256 over the compact JSON of `{face, body}`
/// (the two role summaries below). It covers the stored decoded-geometry
/// fingerprints (via `geometry_digest`), all summary counts, and the evaluator
/// capability report. No raw geometry is re-evaluated by the loader.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaEvaluationSummary {
    pub face: Option<SuperPersonaEvaluationRole>,
    pub body: Option<SuperPersonaEvaluationRole>,
    pub evaluated_digest: String,
}

/// Counts of the evaluated/compiled logical look and final texture-key inputs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaMaterialCounts {
    pub look_layers: usize,
    pub texture_roles: usize,
    pub active_fields: usize,
    pub inactive_fields: usize,
    pub unavailable_groups: usize,
    pub face_logical_keys: usize,
    pub body_logical_keys: usize,
    pub explicit_overrides: usize,
    pub high_resolution_slots: usize,
    pub unresolved_high_resolution_slots: usize,
    pub unsupported_parameters: usize,
    pub preview_applied_fields: usize,
    pub preview_unsupported_fields: usize,
}

/// Material-input digest for a project look.
///
/// Computed only from evaluated/compiled logical look material inputs:
/// - the exact parsed `MhpkgLookSpec` JSON;
/// - `MhpkgLookSpec::to_runtime_look()` → typed `RuntimeLookDocument`
///   layers/values/masks/texture roles;
/// - the existing `RuntimeLookPreviewParams` / `RuntimeLookPreviewSummary`;
/// - the G4-3 final 9-face/11-body texture-key resolver result.
///
/// `material_digest` is SHA-256 over compact JSON of those digests plus
/// `counts`. It is not a rendered-pixel or GPU material-buffer digest: the
/// project snapshot stores no texture bytes, so SRMF/Scatter/micro-mask pixel
/// channels are not hashed here.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaMaterialDigest {
    pub schema: String,
    pub material_digest: String,
    pub look_spec_digest: String,
    pub runtime_look_digest: String,
    pub preview_params_digest: String,
    pub preview_summary_digest: String,
    pub texture_key_resolution_digest: String,
    pub counts: SuperPersonaMaterialCounts,
    pub limitations: Vec<String>,
}

/// Which DNA 2.8 role a cooked FPPERS01 pack was produced from.
#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuperPersonaCookedRole {
    Face,
    Body,
}

impl SuperPersonaCookedRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Body => "body",
        }
    }
}

/// Optional raw DNA 2.8 bytes supplied by the exporter.
///
/// A saved project holds only bounded DNA evaluation summaries, not the raw
/// DNA. Callers that still have the original face/body DNA 2.8 bytes can pass
/// them here; each one is hash-checked against the saved source and cooked
/// with the existing `cook_persona_pack_from_dna_v28` path. Without DNA bytes
/// no FPPERS01 file is written and the manifest records the explicit reason.
#[derive(Clone, Copy, Debug, Default)]
pub struct SuperPersonaCookInputs<'a> {
    pub face_dna_v28: Option<&'a [u8]>,
    pub body_dna_v28: Option<&'a [u8]>,
}

/// Provenance recorded for one native FPPERS01 pack cooked from DNA 2.8.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaCookedPackProvenance {
    pub role: SuperPersonaCookedRole,
    pub archetype_name: String,
    pub pack_file: String,
    pub pack_sha256: String,
    pub pack_bytes: u64,
    pub format_version: u32,
    pub pack_identity_hash: u64,
    pub source_dna_sha256: String,
    pub source_dna_bytes: u64,
    pub joint_count: usize,
    pub mesh_count: usize,
    pub mesh_vertex_counts: Vec<u32>,
    pub blendshape_delta_count: usize,
    /// Flags from the pack's own `PersonaProvenanceMetadata`, written by the
    /// existing cook path. These are metadata flags, not an independent
    /// zero-UE-EULA/reference-byte verification or a legal conclusion.
    pub pack_metadata_clean_room_verified: bool,
    pub pack_metadata_zero_ue_eula: bool,
    /// Result of the existing metadata/token `verify_zero_ue_eula_provenance`
    /// check on the cooked pack. This is not a byte-level proof.
    pub metadata_provenance_check_passed: bool,
}

/// Cooked FPPERS01 provenance section of the export manifest.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaCookedProvenance {
    /// One native FPPERS01 pack per supplied, hash-matched DNA 2.8 stream.
    pub packs: Vec<SuperPersonaCookedPackProvenance>,
    /// Why no pack was produced. `Some` when `packs` is empty; `None` when at
    /// least one native pack was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_reason: Option<String>,
    /// Fixed, explicit limits of the metadata/reference-byte evidence.
    pub limitations: Vec<String>,
    /// Always false for this export: the pack metadata flags and remaining
    /// whole-file deny ledger are not an independent byte-level zero-UE-EULA
    /// proof. A manifest claiming otherwise is rejected on load.
    pub byte_level_zero_ue_eula_verified: bool,
}

/// Package provenance manifest (`super-persona.export.json`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaExportManifest {
    pub schema: String,
    pub project_id: String,
    pub revision: u64,
    pub canonical_digest: String,
    pub editable_digest: String,
    pub project_file: String,
    pub project_sha256: String,
    pub project_bytes: u64,
    pub character_document_file: String,
    pub character_document_sha256: String,
    pub character_document_bytes: u64,
    /// Rights policy used for the export gate; re-run on load.
    pub rights_policy: RightsPolicy,
    /// Asset ids cleared by the rights gate for this revision.
    pub cleared_asset_ids: Vec<String>,
    pub evaluation: SuperPersonaEvaluationSummary,
    /// Real evaluated logical material-input digest, present when the saved
    /// project has a look (and its plan for final texture keys).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<SuperPersonaMaterialDigest>,
    /// Native FPPERS01 cooked provenance. `packs` is empty when no raw DNA
    /// 2.8 bytes were supplied; `unavailable_reason` then says why.
    #[serde(default)]
    pub cooked: SuperPersonaCookedProvenance,
    /// Every file in the package except the manifest itself, sorted by path.
    pub files: Vec<SuperPersonaExportFile>,
    /// SHA-256 of the compact JSON of `files`.
    pub provenance_digest: String,
    /// SHA-256 of the built-in reference-byte deny ledger that gated this
    /// export. Absent in packages written before the byte ledger existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_byte_ledger_sha256: Option<String>,
}

/// A package loaded and validated by [`load_revision_package`].
#[derive(Clone, Debug, PartialEq)]
pub struct SuperPersonaLoadedPackage {
    pub manifest: SuperPersonaExportManifest,
    pub program: SuperPersonaProgram,
    pub package_root: PathBuf,
    pub project_path: PathBuf,
    pub character_document_path: PathBuf,
    pub source_glb_path: PathBuf,
}

impl SuperPersonaLoadedPackage {
    /// The loaded program snapshot at the manifest revision.
    #[must_use]
    pub fn program(&self) -> &SuperPersonaProgram {
        &self.program
    }

    /// Consume the loaded package and return its program.
    #[must_use]
    pub fn into_program(self) -> SuperPersonaProgram {
        self.program
    }
}

impl SuperPersonaProgram {
    /// Writes the current saved revision as a self-contained export package.
    ///
    /// `document_file` supplies the document-folder context for the referenced
    /// source GLB/sidecars (its content is not embedded; the program's own
    /// saved CharacterDocument snapshot is exported). The destination must not
    /// exist; files are staged and renamed into place only after every check
    /// succeeds. The rights gate runs before any package file is written.
    pub fn export_revision_package(
        &self,
        policy: &RightsPolicy,
        document_file: &Path,
        destination: &Path,
    ) -> Result<SuperPersonaExportManifest, SuperPersonaError> {
        export_revision_package(self, policy, document_file, destination)
    }

    /// Like [`Self::export_revision_package`], additionally cooking native
    /// FPPERS01 pack(s) when raw DNA 2.8 bytes are supplied and hash-match the
    /// saved project source.
    pub fn export_revision_package_with_cook(
        &self,
        policy: &RightsPolicy,
        document_file: &Path,
        destination: &Path,
        cook_inputs: SuperPersonaCookInputs<'_>,
    ) -> Result<SuperPersonaExportManifest, SuperPersonaError> {
        export_revision_package_with_cook(self, policy, document_file, destination, cook_inputs)
    }
}

/// Builds `evaluation_summary` from the project's stored DNA summaries.
pub fn evaluation_summary(
    project: &SuperPersonaProject,
) -> Result<SuperPersonaEvaluationSummary, SuperPersonaError> {
    let face = project.face_dna.as_ref().map(evaluation_role).transpose()?;
    let body = project.body_dna.as_ref().map(evaluation_role).transpose()?;
    let evaluated_digest = evaluation_digest(&face, &body)?;
    Ok(SuperPersonaEvaluationSummary {
        face,
        body,
        evaluated_digest,
    })
}

fn evaluation_role(
    summary: &SuperPersonaDnaSummary,
) -> Result<SuperPersonaEvaluationRole, SuperPersonaError> {
    let geometry_digest = summary
        .geometry
        .as_ref()
        .map(serde_json::to_vec)
        .transpose()?
        .map(|bytes| sha256_hex(&bytes));
    Ok(SuperPersonaEvaluationRole {
        joint_count: summary.joint_count,
        mesh_count: summary.mesh_count,
        raw_control_count: summary.raw_control_count,
        gui_control_count: summary.gui_control_count,
        blend_shape_channel_count: summary.blend_shape_channel_count,
        animated_map_count: summary.animated_map_count,
        rbf_solver_count: summary.rbf_solver_count,
        rbf_pose_count: summary.rbf_pose_count,
        twist_count: summary.twist_count,
        swing_count: summary.swing_count,
        vertex_position_count: summary
            .geometry
            .as_ref()
            .map(|geometry| geometry.position_count),
        face_count: summary
            .geometry
            .as_ref()
            .map(|geometry| geometry.face_count),
        geometry_digest,
        capabilities: summary.capabilities.clone(),
    })
}

fn evaluation_digest(
    face: &Option<SuperPersonaEvaluationRole>,
    body: &Option<SuperPersonaEvaluationRole>,
) -> Result<String, SuperPersonaError> {
    #[derive(Serialize)]
    struct Payload<'a> {
        face: &'a Option<SuperPersonaEvaluationRole>,
        body: &'a Option<SuperPersonaEvaluationRole>,
    }
    let bytes = serde_json::to_vec(&Payload { face, body })?;
    Ok(sha256_hex(&bytes))
}

fn sha256_json<T: Serialize + ?Sized>(value: &T) -> Result<String, SuperPersonaError> {
    Ok(sha256_hex(&serde_json::to_vec(value)?))
}

const MATERIAL_DIGEST_LIMITATIONS: [&str; 2] = [
    "material digest covers evaluated logical material inputs (parsed look, RuntimeLookDocument layers/values/masks/texture roles, preview inputs, final 9-face/11-body logical texture keys); it is not a rendered-pixel or GPU material-buffer digest",
    "saved projects contain no texture bytes, so SRMF/Scatter/micro-mask pixel channels are not hashed; no full G4-4 material receipt is claimed",
];

const COOKED_PROVENANCE_LIMITATIONS: [&str; 3] = [
    "FPPERS01 is produced by the existing PersonaCookedPack DNA 2.8 cook path from caller-supplied raw DNA bytes whose SHA-256 matches the saved project's source DNA hash",
    "pack_metadata_clean_room_verified and pack_metadata_zero_ue_eula are flags written by the cook path and checked by PersonaCookedPack::verify_zero_ue_eula_provenance; they are metadata-token checks, not an independent byte-level UE-EULA/reference proof or legal clearance",
    "the package reference-byte ledger is a whole-file exact-digest deny list; a pass does not prove the absence of derived reference content",
];

/// Builds the real evaluated logical material digest for a project look.
///
/// Returns `Ok(None)` when the project has no `look` (no material inputs to
/// hash). A look without its plan cannot resolve final texture keys and is a
/// `Validation` error rather than a fabricated digest.
pub fn material_digest(
    project: &SuperPersonaProject,
) -> Result<Option<SuperPersonaMaterialDigest>, SuperPersonaError> {
    let Some(look) = project.look.as_ref() else {
        return Ok(None);
    };
    let plan = project.plan.as_ref().ok_or_else(|| {
        SuperPersonaError::Validation(
            "cannot evaluate material digest: project has a look but no plan for final texture-key resolution"
                .to_string(),
        )
    })?;
    let runtime_look = look.to_runtime_look();
    let preview_params = runtime_look.preview_params();
    let preview_summary = runtime_look.preview_summary();
    let resolution = resolve_look_texture_keys(look, plan);
    let counts = material_counts(&runtime_look, &resolution, &preview_summary);

    let look_spec_digest = sha256_json(look)?;
    let runtime_look_digest = sha256_json(&runtime_look)?;
    let preview_params_digest = sha256_json(&preview_params)?;
    let preview_summary_digest = sha256_json(&preview_summary)?;
    let texture_key_resolution_digest = sha256_json(&resolution)?;

    #[derive(Serialize)]
    struct Payload<'a> {
        look_spec_digest: &'a str,
        runtime_look_digest: &'a str,
        preview_params_digest: &'a str,
        preview_summary_digest: &'a str,
        texture_key_resolution_digest: &'a str,
        counts: &'a SuperPersonaMaterialCounts,
    }
    let material_digest = sha256_json(&Payload {
        look_spec_digest: &look_spec_digest,
        runtime_look_digest: &runtime_look_digest,
        preview_params_digest: &preview_params_digest,
        preview_summary_digest: &preview_summary_digest,
        texture_key_resolution_digest: &texture_key_resolution_digest,
        counts: &counts,
    })?;
    Ok(Some(SuperPersonaMaterialDigest {
        schema: SUPER_PERSONA_MATERIAL_DIGEST_SCHEMA.to_string(),
        material_digest,
        look_spec_digest,
        runtime_look_digest,
        preview_params_digest,
        preview_summary_digest,
        texture_key_resolution_digest,
        counts,
        limitations: MATERIAL_DIGEST_LIMITATIONS
            .iter()
            .map(|line| (*line).to_string())
            .collect(),
    }))
}

fn material_counts(
    runtime_look: &RuntimeLookDocument,
    resolution: &LookTextureKeyResolution,
    preview_summary: &RuntimeLookPreviewSummary,
) -> SuperPersonaMaterialCounts {
    let final_sources = resolution
        .face
        .iter()
        .chain(&resolution.body)
        .map(|key| &key.source);
    let mut explicit_overrides = 0;
    let mut high_resolution_slots = 0;
    let mut unresolved_high_resolution_slots = 0;
    for source in final_sources {
        match source {
            LookFinalTextureSource::ExplicitOverride { .. } => explicit_overrides += 1,
            LookFinalTextureSource::HighResolution { .. } => high_resolution_slots += 1,
            LookFinalTextureSource::UnresolvedHighResolution => {
                unresolved_high_resolution_slots += 1;
            }
        }
    }
    SuperPersonaMaterialCounts {
        look_layers: runtime_look.layers.len(),
        texture_roles: runtime_look.texture_roles.len(),
        active_fields: runtime_look.active_fields.len(),
        inactive_fields: runtime_look.inactive_fields.len(),
        unavailable_groups: runtime_look.unavailable.len(),
        face_logical_keys: resolution.face.len(),
        body_logical_keys: resolution.body.len(),
        explicit_overrides,
        high_resolution_slots,
        unresolved_high_resolution_slots,
        unsupported_parameters: resolution.unsupported_parameters.len(),
        preview_applied_fields: preview_summary.applied.len(),
        preview_unsupported_fields: preview_summary.unsupported_source_fields.len(),
    }
}

/// Exports the program's current saved revision as a self-contained package.
///
/// Requires `check_file_freshness` to pass and the existing
/// [`SuperPersonaProgram::export_character_document`] rights gate to return a
/// receipt (attached CharacterDocument with a redistributable rights ledger).
/// The package includes the project JSON, the CharacterDocument snapshot,
/// the source GLB, all authored-groom/garment sidecars, and the hash-pinned
/// manifest. `document_file` only supplies the original document-folder
/// context to verify/copy the referenced bytes; the loader never uses it.
pub fn export_revision_package(
    program: &SuperPersonaProgram,
    policy: &RightsPolicy,
    document_file: &Path,
    destination: &Path,
) -> Result<SuperPersonaExportManifest, SuperPersonaError> {
    export_revision_package_with_cook(
        program,
        policy,
        document_file,
        destination,
        SuperPersonaCookInputs::default(),
    )
}

/// Exports the program's current saved revision, optionally cooking native
/// FPPERS01 artifact(s) from supplied raw DNA 2.8 bytes.
///
/// Each supplied DNA stream is SHA-256-checked against the saved project's
/// `source.face_dna_sha256` / `source.body_dna_sha256` before the existing
/// `cook_persona_pack_from_dna_v28` path is called. The pack has a
/// `cooked_persona_pack` manifest file role and appears in
/// `manifest.cooked.packs`; its own metadata flags are recorded as metadata
/// only (no independent zero-EULA claim). Without DNA bytes, no pack is
/// written and `manifest.cooked.unavailable_reason` records why.
pub fn export_revision_package_with_cook(
    program: &SuperPersonaProgram,
    policy: &RightsPolicy,
    document_file: &Path,
    destination: &Path,
    cook_inputs: SuperPersonaCookInputs<'_>,
) -> Result<SuperPersonaExportManifest, SuperPersonaError> {
    program.check_file_freshness()?;
    let gate_receipt = program.export_character_document(policy)?;
    let project = program.project();
    if project.revision != gate_receipt.revision {
        return Err(SuperPersonaError::Validation(
            "export rights receipt revision does not match the project revision".to_string(),
        ));
    }
    if let Some(existing) = fs::symlink_metadata(destination).ok() {
        if existing.is_dir() || existing.is_file() {
            return Err(SuperPersonaError::Validation(format!(
                "export destination already exists: {}",
                destination.display()
            )));
        }
    }

    let document = project.character_document.as_ref().ok_or_else(|| {
        SuperPersonaError::Validation(
            "cannot export a package without an attached character document".to_string(),
        )
    })?;
    let source_path = document
        .verified_source_path(document_file)
        .map_err(package_document_error)?;
    let document_folder = document_file
        .parent()
        .ok_or_else(|| SuperPersonaError::Validation("document path has no folder".to_string()))?
        .canonicalize()?;
    let source_bytes = fs::read(&source_path)?;

    let project_bytes = project.to_json_pretty()?.into_bytes();
    let document_bytes = serde_json::to_vec_pretty(document)?;
    let editable_digest = project.editable_digest()?;
    let evaluation = evaluation_summary(project)?;
    let material = material_digest(project)?;

    let mut files: BTreeMap<String, (SuperPersonaExportFileRole, Vec<u8>)> = BTreeMap::new();
    let mut add_file = |relative: String, role: SuperPersonaExportFileRole, bytes: Vec<u8>| {
        if !is_safe_relative_path(&relative) {
            return Err(SuperPersonaError::Validation(format!(
                "export file path is not portable: '{relative}'"
            )));
        }
        match files.get(&relative) {
            Some((_, existing)) if *existing != bytes => Err(SuperPersonaError::Validation(
                format!("export file path '{relative}' has conflicting bytes"),
            )),
            Some(_) => Ok(()),
            None => {
                files.insert(relative, (role, bytes));
                Ok(())
            }
        }
    };
    add_file(
        SUPER_PERSONA_EXPORT_PROJECT_FILE.to_string(),
        SuperPersonaExportFileRole::Project,
        project_bytes.clone(),
    )?;
    add_file(
        SUPER_PERSONA_EXPORT_CHARACTER_DOCUMENT_FILE.to_string(),
        SuperPersonaExportFileRole::CharacterDocument,
        document_bytes.clone(),
    )?;
    add_file(
        package_path(&document.source().relative_path),
        SuperPersonaExportFileRole::SourceGlb,
        source_bytes.clone(),
    )?;

    // Verify and embed every externally referenced sidecar of the document.
    if document.authored_groom().is_some() {
        document
            .verified_authored_groom(document_file, &source_bytes)
            .map_err(package_document_error)?;
        let receipt = document.authored_groom().expect("checked just above");
        for (relative, role) in [
            (
                receipt.binding_relative_path(),
                SuperPersonaExportFileRole::AuthoredGroomBinding,
            ),
            (
                receipt.curves_relative_path(),
                SuperPersonaExportFileRole::AuthoredGroomCurves,
            ),
        ] {
            let bytes = read_contained(&document_folder, relative)?;
            add_file(package_path(relative), role, bytes)?;
        }
    }
    for attachment in document.garment_attachments().values() {
        document
            .verify_garment_attachment(document_file, attachment)
            .map_err(package_document_error)?;
        let bytes = read_contained(&document_folder, &attachment.relative_path)?;
        add_file(
            package_path(&attachment.relative_path),
            SuperPersonaExportFileRole::GarmentGlb,
            bytes,
        )?;
    }
    // Animation clips reference the source GLB; verify the exported source
    // still satisfies every stored clip receipt (no extra sidecar).
    for clip in document.animation_clips().values() {
        document
            .verify_animation_clip(document_file, clip)
            .map_err(package_document_error)?;
    }

    let mut cooked_packs = Vec::new();
    for (role, dna_bytes) in [
        (SuperPersonaCookedRole::Face, cook_inputs.face_dna_v28),
        (SuperPersonaCookedRole::Body, cook_inputs.body_dna_v28),
    ] {
        let Some(dna_bytes) = dna_bytes else {
            continue;
        };
        let saved_sha256 = match role {
            SuperPersonaCookedRole::Face => project.source.face_dna_sha256.as_deref(),
            SuperPersonaCookedRole::Body => project.source.body_dna_sha256.as_deref(),
        };
        let Some(saved_sha256) = saved_sha256 else {
            return Err(SuperPersonaError::Validation(format!(
                "cannot bind supplied {} DNA 2.8 bytes to the saved revision: source.{}_dna_sha256 is absent",
                role.as_str(),
                role.as_str()
            )));
        };
        let dna_sha256 = sha256_hex(dna_bytes);
        if saved_sha256 != dna_sha256 {
            return Err(SuperPersonaError::DeterminismMismatch(format!(
                "supplied {} DNA 2.8 bytes sha256 {dna_sha256} do not match saved source.{}_dna_sha256 {saved_sha256}",
                role.as_str(),
                role.as_str()
            )));
        }
        let pack =
            cook_persona_pack_from_dna_v28(&project.project_id, dna_bytes).map_err(|error| {
                SuperPersonaError::Validation(format!(
                    "cook_persona_pack_from_dna_v28 failed for {} DNA: {error}",
                    role.as_str()
                ))
            })?;
        pack.verify_zero_ue_eula_provenance().map_err(|error| {
            SuperPersonaError::Validation(format!(
                "cooked {} FPPERS01 metadata provenance check failed: {error}",
                role.as_str()
            ))
        })?;
        let pack_bytes = pack.to_bytes();
        let format_version = pack_bytes
            .get(8..12)
            .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| {
                SuperPersonaError::Validation(
                    "cooked FPPERS01 header is shorter than 12 bytes".to_string(),
                )
            })?;
        if format_version != PERSONA_PACK_VERSION {
            return Err(SuperPersonaError::Validation(format!(
                "unexpected cooked FPPERS01 format version {format_version}"
            )));
        }
        let pack_file = cooked_pack_file_path(role);
        let entry = SuperPersonaCookedPackProvenance {
            role,
            archetype_name: pack.archetype_name.clone(),
            pack_file: pack_file.clone(),
            pack_sha256: sha256_hex(&pack_bytes),
            pack_bytes: pack_bytes.len() as u64,
            format_version,
            pack_identity_hash: pack.identity_hash,
            source_dna_sha256: dna_sha256,
            source_dna_bytes: dna_bytes.len() as u64,
            joint_count: pack.provenance.joint_names.len(),
            mesh_count: pack.provenance.mesh_names.len(),
            mesh_vertex_counts: pack.provenance.mesh_vertex_counts.clone(),
            blendshape_delta_count: pack.provenance.blendshape_delta_count,
            pack_metadata_clean_room_verified: pack.provenance.clean_room_verified,
            pack_metadata_zero_ue_eula: pack.provenance.zero_ue_eula,
            metadata_provenance_check_passed: true,
        };
        add_file(
            pack_file,
            SuperPersonaExportFileRole::CookedPersonaPack,
            pack_bytes,
        )?;
        cooked_packs.push(entry);
    }
    let cooked = SuperPersonaCookedProvenance {
        unavailable_reason: cooked_packs.is_empty().then(|| {
            "no raw DNA 2.8 bytes were supplied to this export; a saved Super Persona project stores only bounded DNA evaluation summaries, so no FPPERS01 pack was written".to_string()
        }),
        packs: cooked_packs,
        limitations: COOKED_PROVENANCE_LIMITATIONS
            .iter()
            .map(|line| (*line).to_string())
            .collect(),
        byte_level_zero_ue_eula_verified: false,
    };

    let file_entries: Vec<SuperPersonaExportFile> = files
        .iter()
        .map(|(relative_path, (role, bytes))| SuperPersonaExportFile {
            relative_path: relative_path.clone(),
            sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64,
            role: *role,
        })
        .collect();
    let provenance_digest = provenance_digest(&file_entries)?;
    let project_sha256 = sha256_hex(&project_bytes);
    let character_document_sha256 = sha256_hex(&document_bytes);
    let manifest = SuperPersonaExportManifest {
        schema: SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA.to_string(),
        project_id: project.project_id.clone(),
        revision: project.revision,
        canonical_digest: gate_receipt.canonical_digest.clone(),
        editable_digest,
        project_file: SUPER_PERSONA_EXPORT_PROJECT_FILE.to_string(),
        project_sha256: project_sha256.clone(),
        project_bytes: project_bytes.len() as u64,
        character_document_file: SUPER_PERSONA_EXPORT_CHARACTER_DOCUMENT_FILE.to_string(),
        character_document_sha256,
        character_document_bytes: document_bytes.len() as u64,
        rights_policy: policy.clone(),
        cleared_asset_ids: gate_receipt.asset_ids.clone(),
        evaluation,
        material,
        cooked,
        files: file_entries,
        provenance_digest,
        reference_byte_ledger_sha256: Some(
            crate::reference_bytes::builtin_reference_byte_ledger()
                .json_sha256()
                .to_string(),
        ),
    };

    // Stage every byte and only then rename the complete directory into place.
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| {
            SuperPersonaError::Validation("export destination has no parent folder".to_string())
        })?;
    fs::create_dir_all(parent)?;
    let file_name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            SuperPersonaError::Validation("export destination file name is not text".to_string())
        })?;
    let staging = parent.join(format!(
        ".{file_name}.staging-{}-{}",
        std::process::id(),
        NEXT_STAGING.fetch_add(1, Ordering::Relaxed)
    ));
    if let Err(error) = write_export_staging(&staging, &files, &manifest) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    if let Err(error) = crate::reference_bytes::enforce_export_package_reference_bytes(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    if let Err(error) = fs::rename(&staging, destination) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error.into());
    }
    Ok(manifest)
}

fn write_export_staging(
    staging: &Path,
    files: &BTreeMap<String, (SuperPersonaExportFileRole, Vec<u8>)>,
    manifest: &SuperPersonaExportManifest,
) -> Result<(), SuperPersonaError> {
    fs::create_dir_all(staging.join(PROJECT_DIRECTORY))?;
    for (relative_path, (_role, bytes)) in files {
        let destination = staging.join(relative_path);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&destination, bytes)?;
    }
    fs::write(
        staging.join(SUPER_PERSONA_EXPORT_MANIFEST_FILE),
        serde_json::to_vec_pretty(manifest)?,
    )?;
    Ok(())
}

/// Loads and validates an export package using only the package directory.
///
/// Every manifest file is re-hashed inside the package root; the project is
/// parsed without resolving its old source paths, revision/digests and the
/// evaluation summary are compared, the rights gate is re-run with the
/// manifest policy over the embedded ledger, and the exported CharacterDocument
/// is reopened from the package (verifying its source GLB and every groom /
/// garment / animation reference in the package).
pub fn load_revision_package(
    package_dir: &Path,
) -> Result<SuperPersonaLoadedPackage, SuperPersonaError> {
    let root = package_dir.canonicalize()?;
    if !root.is_dir() {
        return Err(SuperPersonaError::Validation(
            "export package directory is missing".to_string(),
        ));
    }
    let manifest_path = root.join(SUPER_PERSONA_EXPORT_MANIFEST_FILE);
    let meta = fs::metadata(&manifest_path)?;
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err(SuperPersonaError::Validation(
            "export manifest exceeds its byte limit".to_string(),
        ));
    }
    let manifest: SuperPersonaExportManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    if manifest.schema != SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA {
        return Err(SuperPersonaError::Validation(format!(
            "unsupported export package schema '{}'",
            manifest.schema
        )));
    }
    if let Some(recorded_ledger_sha256) = &manifest.reference_byte_ledger_sha256 {
        let current_ledger_sha256 =
            crate::reference_bytes::builtin_reference_byte_ledger().json_sha256();
        if recorded_ledger_sha256 != current_ledger_sha256 {
            return Err(SuperPersonaError::Validation(
                "export manifest reference-byte ledger digest does not match the built-in ledger"
                    .to_string(),
            ));
        }
    }
    if provenance_digest(&manifest.files)? != manifest.provenance_digest {
        return Err(SuperPersonaError::Validation(
            "export manifest provenance digest does not match its file list".to_string(),
        ));
    }
    if manifest.files.len() > 100_000 {
        return Err(SuperPersonaError::Validation(
            "export manifest has too many files".to_string(),
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for file in &manifest.files {
        if !is_safe_relative_path(&file.relative_path) {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest file path is not portable: '{}'",
                file.relative_path
            )));
        }
        if !seen.insert(file.relative_path.as_str()) {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest lists '{}' more than once",
                file.relative_path
            )));
        }
        let path = root.join(&file.relative_path);
        let canonical = path.canonicalize()?;
        if !canonical.starts_with(&root) {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest file escapes the package root: '{}'",
                file.relative_path
            )));
        }
        let metadata = fs::metadata(&canonical)?;
        if !metadata.is_file() {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest entry is not a regular file: '{}'",
                file.relative_path
            )));
        }
        let bytes = fs::read(&canonical)?;
        if bytes.len() as u64 != file.bytes || sha256_hex(&bytes) != file.sha256 {
            return Err(SuperPersonaError::Validation(format!(
                "export file '{}' does not match its manifest sha256/bytes",
                file.relative_path
            )));
        }
    }
    crate::reference_bytes::enforce_export_package_reference_bytes(&root)?;

    let project_file = file_entry(
        &manifest.files,
        &manifest.project_file,
        SuperPersonaExportFileRole::Project,
    )?;
    if project_file.sha256 != manifest.project_sha256
        || project_file.bytes != manifest.project_bytes
    {
        return Err(SuperPersonaError::Validation(
            "export manifest project digest fields disagree with its file list".to_string(),
        ));
    }
    let document_file = file_entry(
        &manifest.files,
        &manifest.character_document_file,
        SuperPersonaExportFileRole::CharacterDocument,
    )?;
    if document_file.sha256 != manifest.character_document_sha256
        || document_file.bytes != manifest.character_document_bytes
    {
        return Err(SuperPersonaError::Validation(
            "export manifest document digest fields disagree with its file list".to_string(),
        ));
    }

    let project_bytes = fs::read(root.join(&manifest.project_file))?;
    let project_text = std::str::from_utf8(&project_bytes).map_err(|error| {
        SuperPersonaError::Validation(format!("export project is not UTF-8: {error}"))
    })?;
    let project = SuperPersonaProject::from_json_str(project_text)?;
    if project.project_id != manifest.project_id
        || project.revision != manifest.revision
        || project.canonical_digest()? != manifest.canonical_digest
        || project.editable_digest()? != manifest.editable_digest
    {
        return Err(SuperPersonaError::Validation(
            "export project revision/digests do not match the manifest".to_string(),
        ));
    }
    if evaluation_summary(&project)? != manifest.evaluation {
        return Err(SuperPersonaError::Validation(
            "export evaluation summary (hash/counts/capabilities) does not match the manifest"
                .to_string(),
        ));
    }
    if material_digest(&project)? != manifest.material {
        return Err(SuperPersonaError::Validation(
            "export material digest does not match the evaluated look/material inputs of the project"
                .to_string(),
        ));
    }
    let program = SuperPersonaProgram::from_project(project.clone())?;
    let cleared = program.gate_character_redistributable_export(&manifest.rights_policy)?;
    if cleared.asset_ids != manifest.cleared_asset_ids {
        return Err(SuperPersonaError::Validation(
            "export rights gate does not reproduce the manifest cleared asset ids".to_string(),
        ));
    }
    verify_cooked_provenance(&project, &manifest, &root)?;

    let document = project.character_document.as_ref().ok_or_else(|| {
        SuperPersonaError::Validation(
            "export package project has no attached character document".to_string(),
        )
    })?;
    let document_path = root.join(&manifest.character_document_file);
    let document_canonical = document_path.canonicalize()?;
    if !document_canonical.starts_with(&root) {
        return Err(SuperPersonaError::Validation(
            "exported character document escapes the package root".to_string(),
        ));
    }
    let opened = CharacterDocument::open(&document_canonical).map_err(package_document_error)?;
    if opened != *document {
        return Err(SuperPersonaError::Validation(
            "exported character document file does not match the project snapshot".to_string(),
        ));
    }
    let document_folder = document_canonical.parent().ok_or_else(|| {
        SuperPersonaError::Validation("exported document has no folder".to_string())
    })?;
    let source_path = document_folder.join(&document.source().relative_path);
    let source_path = source_path.canonicalize()?;
    if !source_path.starts_with(&root) {
        return Err(SuperPersonaError::Validation(
            "exported source GLB escapes the package root".to_string(),
        ));
    }
    let source_bytes = fs::read(&source_path)?;
    require_export_file(
        &manifest.files,
        &package_path(&document.source().relative_path),
        SuperPersonaExportFileRole::SourceGlb,
    )?;
    if document.authored_groom().is_some() {
        document
            .verified_authored_groom(&document_canonical, &source_bytes)
            .map_err(package_document_error)?;
        let receipt = document.authored_groom().expect("checked just above");
        require_export_file(
            &manifest.files,
            &package_path(receipt.binding_relative_path()),
            SuperPersonaExportFileRole::AuthoredGroomBinding,
        )?;
        require_export_file(
            &manifest.files,
            &package_path(receipt.curves_relative_path()),
            SuperPersonaExportFileRole::AuthoredGroomCurves,
        )?;
    }
    for attachment in document.garment_attachments().values() {
        document
            .verify_garment_attachment(&document_canonical, attachment)
            .map_err(package_document_error)?;
        require_export_file(
            &manifest.files,
            &package_path(&attachment.relative_path),
            SuperPersonaExportFileRole::GarmentGlb,
        )?;
    }
    for clip in document.animation_clips().values() {
        document
            .verify_animation_clip(&document_canonical, clip)
            .map_err(package_document_error)?;
    }

    let project_path = root.join(&manifest.project_file);
    Ok(SuperPersonaLoadedPackage {
        manifest,
        program,
        package_root: root,
        project_path,
        character_document_path: document_canonical,
        source_glb_path: source_path,
    })
}

fn cooked_pack_file_path(role: SuperPersonaCookedRole) -> String {
    format!(
        "{SUPER_PERSONA_EXPORT_COOKED_PACK_DIRECTORY}/{}.fppers",
        role.as_str()
    )
}

fn verify_cooked_provenance(
    project: &SuperPersonaProject,
    manifest: &SuperPersonaExportManifest,
    root: &Path,
) -> Result<(), SuperPersonaError> {
    if manifest.cooked.byte_level_zero_ue_eula_verified {
        return Err(SuperPersonaError::Validation(
            "export manifest claims byte-level zero-UE-EULA verification, which this package does not provide"
                .to_string(),
        ));
    }
    let cooked_files = manifest
        .files
        .iter()
        .filter(|file| file.role == SuperPersonaExportFileRole::CookedPersonaPack)
        .count();
    if cooked_files != manifest.cooked.packs.len() {
        return Err(SuperPersonaError::Validation(
            "export manifest cooked provenance section does not match its cooked_persona_pack files"
                .to_string(),
        ));
    }
    let mut seen_roles = std::collections::BTreeSet::new();
    for entry in &manifest.cooked.packs {
        if !seen_roles.insert(entry.role) {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest lists more than one cooked pack for role {}",
                entry.role.as_str()
            )));
        }
        if entry.pack_file != cooked_pack_file_path(entry.role) {
            return Err(SuperPersonaError::Validation(format!(
                "export manifest has unexpected cooked pack path '{}' for role {}",
                entry.pack_file,
                entry.role.as_str()
            )));
        }
        let file = file_entry(
            &manifest.files,
            &entry.pack_file,
            SuperPersonaExportFileRole::CookedPersonaPack,
        )?;
        if file.sha256 != entry.pack_sha256 || file.bytes != entry.pack_bytes {
            return Err(SuperPersonaError::Validation(
                "export manifest cooked pack digest fields disagree with its file list".to_string(),
            ));
        }
        let bytes = fs::read(root.join(&entry.pack_file))?;
        if sha256_hex(&bytes) != entry.pack_sha256 {
            return Err(SuperPersonaError::Validation(
                "exported cooked FPPERS01 sha256 does not match the manifest".to_string(),
            ));
        }
        let pack = PersonaCookedPack::from_bytes(&bytes).map_err(|error| {
            SuperPersonaError::Validation(format!("exported FPPERS01 pack is invalid: {error}"))
        })?;
        pack.verify_zero_ue_eula_provenance().map_err(|error| {
            SuperPersonaError::Validation(format!(
                "exported FPPERS01 metadata provenance check failed: {error}"
            ))
        })?;
        let dna = pack.dna_v28.as_deref().ok_or_else(|| {
            SuperPersonaError::Validation(
                "exported FPPERS01 pack has no embedded DNA 2.8 payload".to_string(),
            )
        })?;
        let dna_sha256 = sha256_hex(dna);
        let saved_sha256 = match entry.role {
            SuperPersonaCookedRole::Face => project.source.face_dna_sha256.as_deref(),
            SuperPersonaCookedRole::Body => project.source.body_dna_sha256.as_deref(),
        };
        let consistent = pack.archetype_name == entry.archetype_name
            && pack.identity_hash == entry.pack_identity_hash
            && dna_sha256 == entry.source_dna_sha256
            && dna.len() as u64 == entry.source_dna_bytes
            && saved_sha256 == Some(entry.source_dna_sha256.as_str())
            && pack.provenance.source_dna_sha256 == entry.source_dna_sha256
            && pack.provenance.joint_names.len() == entry.joint_count
            && pack.provenance.mesh_names.len() == entry.mesh_count
            && pack.provenance.mesh_vertex_counts == entry.mesh_vertex_counts
            && pack.provenance.blendshape_delta_count == entry.blendshape_delta_count
            && pack.provenance.clean_room_verified == entry.pack_metadata_clean_room_verified
            && pack.provenance.zero_ue_eula == entry.pack_metadata_zero_ue_eula
            && entry.metadata_provenance_check_passed;
        if !consistent {
            return Err(SuperPersonaError::Validation(format!(
                "exported {} FPPERS01 provenance fields do not match the manifest",
                entry.role.as_str()
            )));
        }
        // Re-run the existing deterministic cook path from the embedded DNA
        // bytes and require byte-identical FPPERS01 output.
        let recooked =
            cook_persona_pack_from_dna_v28(&entry.archetype_name, dna).map_err(|error| {
                SuperPersonaError::Validation(format!(
                    "re-cooking exported {} DNA failed: {error}",
                    entry.role.as_str()
                ))
            })?;
        if recooked.to_bytes() != bytes {
            return Err(SuperPersonaError::Validation(format!(
                "exported {} FPPERS01 bytes do not reproduce from the existing cook path",
                entry.role.as_str()
            )));
        }
    }
    if manifest.cooked.packs.is_empty() && manifest.cooked.unavailable_reason.is_none() {
        return Err(SuperPersonaError::Validation(
            "export manifest has no cooked pack and no explicit unavailable reason".to_string(),
        ));
    }
    Ok(())
}

fn file_entry<'a>(
    files: &'a [SuperPersonaExportFile],
    relative_path: &str,
    role: SuperPersonaExportFileRole,
) -> Result<&'a SuperPersonaExportFile, SuperPersonaError> {
    files
        .iter()
        .find(|file| file.relative_path == relative_path && file.role == role)
        .ok_or_else(|| {
            SuperPersonaError::Validation(format!(
                "export manifest is missing the {role:?} file '{relative_path}'"
            ))
        })
}

fn require_export_file(
    files: &[SuperPersonaExportFile],
    relative_path: &str,
    role: SuperPersonaExportFileRole,
) -> Result<(), SuperPersonaError> {
    file_entry(files, relative_path, role)?;
    Ok(())
}

fn provenance_digest(files: &[SuperPersonaExportFile]) -> Result<String, SuperPersonaError> {
    Ok(sha256_hex(&serde_json::to_vec(&files)?))
}

fn package_path(relative: &str) -> String {
    format!("{PROJECT_DIRECTORY}/{relative}")
}

fn is_safe_relative_path(relative: &str) -> bool {
    if relative.is_empty() || relative.starts_with('/') || relative.contains('\\') {
        return false;
    }
    let path = Path::new(relative);
    !path.is_absolute()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
}

fn read_contained(folder: &Path, relative: &str) -> Result<Vec<u8>, SuperPersonaError> {
    if !is_safe_relative_path(relative) {
        return Err(SuperPersonaError::Validation(format!(
            "export sidecar path is not portable: '{relative}'"
        )));
    }
    let path = folder.join(relative).canonicalize()?;
    if !path.starts_with(folder) {
        return Err(SuperPersonaError::Validation(format!(
            "export sidecar escapes the document folder: '{relative}'"
        )));
    }
    Ok(fs::read(path)?)
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn package_document_error(error: CharacterDocumentError) -> SuperPersonaError {
    match error {
        CharacterDocumentError::SourceChanged => {
            SuperPersonaError::DeterminismMismatch(error.to_string())
        }
        CharacterDocumentError::SourcePath => {
            SuperPersonaError::UnsupportedCapability(error.to_string())
        }
        other => {
            SuperPersonaError::Validation(format!("invalid exported character document: {other}"))
        }
    }
}
