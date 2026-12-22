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

use crate::character::{CharacterDocument, CharacterDocumentError};
use crate::program::SuperPersonaProgram;
use crate::project::{
    SuperPersonaCapabilities, SuperPersonaDnaSummary, SuperPersonaError, SuperPersonaProject,
};
use crate::rights::RightsPolicy;

/// Export package manifest schema.
pub const SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA: &str = "foreplay.super-persona.export-package/1";
/// File name of the package manifest at the package root.
pub const SUPER_PERSONA_EXPORT_MANIFEST_FILE: &str = "super-persona.export.json";
/// Relative path of the saved project JSON inside the package.
pub const SUPER_PERSONA_EXPORT_PROJECT_FILE: &str = "project/super-persona.project.json";
/// Relative path of the exported CharacterDocument snapshot inside the package.
pub const SUPER_PERSONA_EXPORT_CHARACTER_DOCUMENT_FILE: &str = "project/Character.persona.json";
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
    let program = SuperPersonaProgram::from_project(project.clone())?;
    let cleared = program.gate_character_redistributable_export(&manifest.rights_policy)?;
    if cleared.asset_ids != manifest.cleared_asset_ids {
        return Err(SuperPersonaError::Validation(
            "export rights gate does not reproduce the manifest cleared asset ids".to_string(),
        ));
    }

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
