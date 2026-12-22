// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

use foreplay_persona::body_controls::BodyControlState;
use foreplay_persona::dna_v28::{
    DnaV28Document, DnaV28Error, DnaV28GeometryFingerprint, DnaV28LodSummary,
};
use foreplay_persona::dna_v28_eval::{DnaV28Capabilities, DnaV28ControlLayout, DnaV28Evaluator};
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use foreplay_persona::mhpkg::{
    MhpkgArchiveIndex, MhpkgDnaStream, MhpkgError, MhpkgInspection, inspect_mhpkg,
};
use foreplay_persona::mhpkg_look::{LookImportReport, MhpkgLookError, MhpkgLookSpec};
use foreplay_persona::mhpkg_plan::{
    MhpkgCharacterPlan, MhpkgDnaAssetPlan, MhpkgIdentityResolution,
};
use foreplay_persona::provider_jobs::ProviderJobLedger;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::character::CharacterDocument;

/// Schema tag written into every [`SuperPersonaProject`].
pub const SUPER_PERSONA_PROJECT_SCHEMA: &str = "foreplay.super-persona/1";

/// Default file name written by `write-project` into an output directory.
pub const SUPER_PERSONA_PROJECT_FILE: &str = "super-persona.project.json";

/// Bounds the amount of DNA bytes the project builder will decode/extract.
pub const MAX_DNA_STREAM_BYTES: usize = 64 * 1024 * 1024;

/// Errors from project construction, JSON I/O, or DNA extraction.
#[derive(Debug, Error)]
pub enum SuperPersonaError {
    /// Filesystem error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// `.mhpkg` archive/UAsset inspection error.
    #[error("mhpkg error: {0}")]
    Mhpkg(#[from] MhpkgError),
    /// Look JSON/schema error.
    #[error("look spec error: {0}")]
    Look(#[from] MhpkgLookError),
    /// Project JSON error.
    #[error("project JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// A decoded DNA stream failed validation/parsing.
    #[error("failed to decode {role} DNA: {source}")]
    Dna {
        role: &'static str,
        #[source]
        source: DnaV28Error,
    },
    /// Project JSON named an unsupported schema tag.
    #[error("unsupported super-persona project schema '{found}' (expected '{expected}')")]
    UnsupportedSchema {
        found: String,
        expected: &'static str,
    },
    /// The plan names a DNA asset but inspection has no matching stream.
    #[error("DNA stream for {role} ('{asset_path}') is missing from inspection.dna_streams")]
    MissingDnaStream {
        role: &'static str,
        asset_path: String,
    },
    /// A DNA stream is larger than the bounded extraction limit.
    #[error("DNA stream for {role} ('{asset_path}') is {byte_len} bytes, exceeding limit {limit}")]
    DnaStreamTooLarge {
        role: &'static str,
        asset_path: String,
        byte_len: usize,
        limit: usize,
    },
    /// The advertised stream range does not fit inside its UAsset payload.
    #[error("DNA range {offset}..{end} lies outside '{asset_path}' ({asset_len} bytes)")]
    DnaRangeOutOfBounds {
        asset_path: String,
        offset: usize,
        end: usize,
        asset_len: usize,
    },
    /// The command was based on an older revision; nothing was mutated.
    #[error("stale revision: expected {expected}, actual {actual}")]
    StaleRevision { expected: u64, actual: u64 },
    /// A command failed validation before state was changed.
    #[error("validation failed: {0}")]
    Validation(String),
    /// A precondition that depends on the target body/source topology failed.
    #[error("topology mismatch: {0}")]
    TopologyMismatch(String),
    /// A source-rights policy denied the operation.
    #[error("rights violation: {0}")]
    RightsViolation(String),
    /// The target does not support the requested capability.
    #[error("unsupported capability: {0}")]
    UnsupportedCapability(String),
    /// A referenced object could not be resolved.
    #[error("unresolved references: {0}")]
    UnresolvedRefs(String),
    /// A deterministic digest/result did not match its recorded value.
    #[error("determinism mismatch: {0}")]
    DeterminismMismatch(String),
    /// A provider job has not been approved for this action.
    #[error("job not approved: {0}")]
    JobNotApproved(String),
    /// A request id was already used for a different command.
    #[error("request id '{request_id}' was already used for a different command")]
    IdempotencyConflict { request_id: String },
    /// Undo was requested on a revision with no parent state in the ledger.
    #[error("revision {revision} has no previous state to undo")]
    NothingToUndo { revision: u64 },
    /// Redo was requested while the redo stack is empty.
    #[error("revision {revision} has no undone state to redo")]
    NothingToRedo { revision: u64 },
    /// The monotonic revision counter overflowed.
    #[error("revision counter overflow")]
    RevisionOverflow,
}

/// Information about the package/inspection that produced a project.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaSource {
    /// `.mhpkg` path supplied to [`SuperPersonaProject::from_package_path`], if any.
    pub package_path: Option<String>,
    /// Byte length of that package file, if any.
    pub package_file_bytes: Option<u64>,
    /// SHA-256 of the `.mhpkg` source file, when imported from its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_sha256: Option<String>,
    /// Look JSON path supplied to the builder/CLI, if any.
    pub look_path: Option<String>,
    /// SHA-256 of the look JSON source file, when imported from its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_sha256: Option<String>,
    pub package_name: String,
    pub object_path: String,
    pub asset_type: String,
    pub engine_version: String,
    /// SHA-256 of the embedded decoded face DNA stream, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_dna_sha256: Option<String>,
    /// SHA-256 of the embedded decoded body DNA stream, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_dna_sha256: Option<String>,
}

/// Whether a DNA summary describes the face or body stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuperPersonaDnaRole {
    Face,
    Body,
}

impl SuperPersonaDnaRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Body => "body",
        }
    }
}

/// One DNA 2.8 layer entry (tag/version/length), without layer payload bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaDnaLayerSummary {
    pub tag: String,
    pub version: [u16; 2],
    pub byte_len: usize,
}

/// Control block layout copied from the evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaControlLayout {
    pub raw_controls: usize,
    pub psd_controls: usize,
    pub ml_controls: usize,
    pub rbf_controls: usize,
}

impl From<DnaV28ControlLayout> for SuperPersonaControlLayout {
    fn from(value: DnaV28ControlLayout) -> Self {
        Self {
            raw_controls: value.raw_controls,
            psd_controls: value.psd_controls,
            ml_controls: value.ml_controls,
            rbf_controls: value.rbf_controls,
        }
    }
}

/// Capability flags copied from the clean-room DNA 2.8 evaluator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaCapabilities {
    pub psd: bool,
    pub rbf: bool,
    pub joints: bool,
    pub blend_shapes: bool,
    pub animated_maps: bool,
    pub limitations: Vec<String>,
}

impl From<DnaV28Capabilities> for SuperPersonaCapabilities {
    fn from(value: DnaV28Capabilities) -> Self {
        Self {
            psd: value.psd,
            rbf: value.rbf,
            joints: value.joints,
            blend_shapes: value.blend_shapes,
            animated_maps: value.animated_maps,
            limitations: value.limitations.into_iter().map(str::to_owned).collect(),
        }
    }
}

/// Compact per-LOD count summary (no joint/mesh index lists).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperPersonaDnaLodSummary {
    pub lod: u16,
    pub joint_count: usize,
    pub mesh_count: usize,
    pub blend_shape_channel_count: usize,
    pub animated_map_count: usize,
    pub vertex_position_count: Option<usize>,
    pub face_count: Option<usize>,
}

impl From<DnaV28LodSummary> for SuperPersonaDnaLodSummary {
    fn from(value: DnaV28LodSummary) -> Self {
        Self {
            lod: value.lod,
            joint_count: value.joint_count,
            mesh_count: value.mesh_count,
            blend_shape_channel_count: value.blend_shape_channel_count,
            animated_map_count: value.animated_map_count,
            vertex_position_count: value.vertex_position_count,
            face_count: value.face_count,
        }
    }
}

/// A bounded, serializable summary of one decoded DNA 2.8 stream.
///
/// Geometry is represented by [`DnaV28GeometryFingerprint`] (counts and hash
/// digests only); raw positions, normals, UVs, faces, skin weights and
/// blend-shape targets are never embedded in the project JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaDnaSummary {
    pub role: SuperPersonaDnaRole,
    /// Archive member asset path of the DNA UAsset, when known.
    pub asset_path: Option<String>,
    /// Offset/byte length of the indexed DNA stream inside that asset.
    pub stream_offset: Option<usize>,
    pub stream_byte_len: Option<usize>,
    pub layer_count: usize,
    pub layers: Vec<SuperPersonaDnaLayerSummary>,
    pub version: [u16; 2],
    pub descriptor_name: String,
    pub lod_count: u16,
    pub max_lod: u16,
    pub joint_count: usize,
    pub raw_control_count: usize,
    pub gui_control_count: usize,
    pub blend_shape_channel_count: usize,
    pub animated_map_count: usize,
    pub mesh_count: usize,
    pub rbf_solver_count: usize,
    pub rbf_pose_count: usize,
    pub twist_count: usize,
    pub swing_count: usize,
    pub control_layout: Option<SuperPersonaControlLayout>,
    pub capabilities: Option<SuperPersonaCapabilities>,
    pub geometry: Option<DnaV28GeometryFingerprint>,
    pub lod_summaries: Vec<SuperPersonaDnaLodSummary>,
    pub warnings: Vec<String>,
}

impl SuperPersonaDnaSummary {
    /// Summarizes an already decoded document. `stream` supplies the archive
    /// path/range/layer metadata when the document came from an `.mhpkg`
    /// stream; it is optional for documents decoded from standalone DNA files.
    #[must_use]
    pub fn from_document(
        document: &DnaV28Document,
        role: SuperPersonaDnaRole,
        stream: Option<&MhpkgDnaStream>,
    ) -> Self {
        let definition = &document.definition;
        let mut warnings = Vec::new();
        let (control_layout, capabilities) = match DnaV28Evaluator::new(document) {
            Ok(evaluator) => (
                Some(evaluator.control_layout().into()),
                Some(evaluator.capabilities().into()),
            ),
            Err(error) => {
                warnings.push(format!("evaluator could not be built: {error}"));
                (None, None)
            }
        };
        let geometry = document
            .geometry
            .as_ref()
            .map(|geometry| geometry.fingerprint());
        if geometry.is_none() {
            warnings.push("document has no decoded geometry payload".to_string());
        }
        if let Some(stream) = stream
            && stream.version != document.version
        {
            warnings.push(format!(
                "stream version {:?} differs from decoded document version {:?}",
                stream.version, document.version
            ));
        }
        let layers: Vec<SuperPersonaDnaLayerSummary> = stream
            .map(|stream| {
                stream
                    .layers
                    .iter()
                    .map(|layer| SuperPersonaDnaLayerSummary {
                        tag: layer.tag.clone(),
                        version: layer.version,
                        byte_len: layer.bytes.end.saturating_sub(layer.bytes.start),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mesh_count = document
            .geometry
            .as_ref()
            .map_or(definition.mesh_names.len(), |geometry| {
                geometry.meshes.len()
            });

        Self {
            role,
            asset_path: stream.map(|stream| stream.asset_path.clone()),
            stream_offset: stream.map(|stream| stream.offset),
            stream_byte_len: stream.map(|stream| stream.byte_len),
            layer_count: layers.len(),
            layers,
            version: document.version,
            descriptor_name: document.descriptor.name.clone(),
            lod_count: document.descriptor.lod_count,
            max_lod: document.descriptor.max_lod,
            joint_count: definition.joint_names.len(),
            raw_control_count: definition.raw_control_names.len(),
            gui_control_count: definition.gui_control_names.len(),
            blend_shape_channel_count: definition.blend_shape_channel_names.len(),
            animated_map_count: definition.animated_map_names.len(),
            mesh_count,
            rbf_solver_count: document.rbf.as_ref().map_or(0, |rbf| rbf.solvers.len()),
            rbf_pose_count: document.rbf.as_ref().map_or(0, |rbf| rbf.poses.len()),
            twist_count: document
                .twist_swing
                .as_ref()
                .map_or(0, |twist_swing| twist_swing.twists.len()),
            swing_count: document
                .twist_swing
                .as_ref()
                .map_or(0, |twist_swing| twist_swing.swings.len()),
            control_layout,
            capabilities,
            geometry,
            lod_summaries: document
                .lod_summaries()
                .into_iter()
                .map(SuperPersonaDnaLodSummary::from)
                .collect(),
            warnings,
        }
    }
}

/// Versioned Super Persona project document.
///
/// `inspection`, `plan`, `look`, `identity`, `face_dna` and `body_dna` are
/// optional so a hand-authored or partial project can be represented. Built
/// projects include the inspection/plan and the face/body summaries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperPersonaProject {
    pub schema: String,
    /// Stable deterministic project identifier (derived from source metadata).
    #[serde(default)]
    pub project_id: String,
    /// Current monotonic revision (0 for the initial document).
    #[serde(default)]
    pub revision: u64,
    /// Revision this document was derived from (`None` for revision 0).
    #[serde(default)]
    pub parent_revision: Option<u64>,
    /// Mutable working title (set with [`crate::SuperPersonaProgram::apply`]).
    #[serde(default)]
    pub title: String,
    pub source: SuperPersonaSource,
    #[serde(default)]
    pub inspection: Option<MhpkgInspection>,
    #[serde(default)]
    pub plan: Option<MhpkgCharacterPlan>,
    #[serde(default)]
    pub look: Option<MhpkgLookSpec>,
    /// Active-vs-unsupported look-setting report derived from `look`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_import_report: Option<LookImportReport>,
    /// Optional embedded CharacterDocument snapshot: local GLB source receipt,
    /// its own revision counter, and the complete authored control map. The
    /// Super Persona revision ledger records changes to this snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_document: Option<CharacterDocument>,
    /// Optional sparse full-body control state (115 possible controls, schema
    /// `foreplay.persona.body-controls/1`). `None` means no body-control
    /// snapshot is attached; a default `BodyControlState` is all-neutral.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_controls: Option<BodyControlState>,
    /// Optional validated Humanoit 29-control MHR macro snapshot, separate
    /// from the 128-control `body_controls` registry. `None` means no macro
    /// state is attached; a default `HumanoitMacroState` is attached but
    /// uses Humanoit's own defaults (`height=173`, others 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub humanoit_macro: Option<HumanoitMacroState>,
    /// Optional topology-validated identity sculpt snapshot. Written only by
    /// [`crate::SuperPersonaProgram::apply`] through the sculpt command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_sculpt: Option<super::program::SuperPersonaIdentitySculpt>,
    /// Optional document-local provider job ledger. Written only by
    /// [`crate::SuperPersonaProgram::apply`] through the provider job command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_job_ledger: Option<ProviderJobLedger>,
    #[serde(default)]
    pub identity: Option<MhpkgIdentityResolution>,
    #[serde(default)]
    pub face_dna: Option<SuperPersonaDnaSummary>,
    #[serde(default)]
    pub body_dna: Option<SuperPersonaDnaSummary>,
    /// Append-only revision ledger for the [`crate::SuperPersonaProgram`] façade.
    #[serde(default)]
    pub edit_log: super::program::SuperPersonaEditLog,
    #[serde(default)]
    pub warnings: Vec<String>,
}

fn find_dna_stream<'a>(
    inspection: &'a MhpkgInspection,
    plan: &MhpkgDnaAssetPlan,
) -> Option<&'a MhpkgDnaStream> {
    if let Some(stream_plan) = plan.stream.as_ref()
        && let Some(found) = inspection.dna_streams.iter().find(|stream| {
            stream.asset_path == plan.asset.path
                && stream.offset == stream_plan.offset
                && stream.byte_len == stream_plan.byte_len
                && stream.version == stream_plan.version
        })
    {
        return Some(found);
    }
    inspection
        .dna_streams
        .iter()
        .find(|stream| stream.asset_path == plan.asset.path)
}

#[allow(clippy::too_many_arguments)]
fn summarize_role(
    role: SuperPersonaDnaRole,
    plan_entry: Option<&MhpkgDnaAssetPlan>,
    stream: Option<&MhpkgDnaStream>,
    bytes: Option<&[u8]>,
    warnings: &mut Vec<String>,
) -> Result<Option<SuperPersonaDnaSummary>, SuperPersonaError> {
    let role_name = role.as_str();
    let Some(bytes) = bytes else {
        if plan_entry.is_some() {
            warnings.push(format!(
                "{role_name}: DNA bytes are absent; no summary produced"
            ));
        }
        return Ok(None);
    };
    let asset_path = stream
        .map(|stream| stream.asset_path.clone())
        .or_else(|| plan_entry.map(|plan| plan.asset.path.clone()))
        .unwrap_or_else(|| format!("<{role_name} DNA bytes>"));
    let byte_len = stream.map_or(bytes.len(), |stream| stream.byte_len);
    if bytes.len() > MAX_DNA_STREAM_BYTES || byte_len > MAX_DNA_STREAM_BYTES {
        return Err(SuperPersonaError::DnaStreamTooLarge {
            role: role_name,
            asset_path,
            byte_len: bytes.len().max(byte_len),
            limit: MAX_DNA_STREAM_BYTES,
        });
    }
    let document = DnaV28Document::parse(bytes).map_err(|source| SuperPersonaError::Dna {
        role: role_name,
        source,
    })?;
    let summary = SuperPersonaDnaSummary::from_document(&document, role, stream);
    for warning in &summary.warnings {
        warnings.push(format!("{role_name}: {warning}"));
    }
    Ok(Some(summary))
}

fn read_role_dna<R: Read + Seek>(
    reader: &mut R,
    archive: &MhpkgArchiveIndex,
    inspection: &MhpkgInspection,
    plan_entry: Option<&MhpkgDnaAssetPlan>,
    role: &'static str,
) -> Result<Option<Vec<u8>>, SuperPersonaError> {
    let Some(plan_entry) = plan_entry else {
        return Ok(None);
    };
    let Some(stream) = find_dna_stream(inspection, plan_entry) else {
        return Err(SuperPersonaError::MissingDnaStream {
            role,
            asset_path: plan_entry.asset.path.clone(),
        });
    };
    if stream.byte_len > MAX_DNA_STREAM_BYTES {
        return Err(SuperPersonaError::DnaStreamTooLarge {
            role,
            asset_path: stream.asset_path.clone(),
            byte_len: stream.byte_len,
            limit: MAX_DNA_STREAM_BYTES,
        });
    }
    let asset = archive.read_entry(reader, &stream.asset_path)?;
    let end = stream.offset.checked_add(stream.byte_len).ok_or_else(|| {
        SuperPersonaError::DnaRangeOutOfBounds {
            asset_path: stream.asset_path.clone(),
            offset: stream.offset,
            end: usize::MAX,
            asset_len: asset.len(),
        }
    })?;
    let Some(dna) = asset.get(stream.offset..end) else {
        return Err(SuperPersonaError::DnaRangeOutOfBounds {
            asset_path: stream.asset_path.clone(),
            offset: stream.offset,
            end,
            asset_len: asset.len(),
        });
    };
    Ok(Some(dna.to_vec()))
}

fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 14_695_981_039_346_656_037_u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Warn explicitly when a look texture-override path does not match any asset
/// retained by the plan. These paths are authored references, so an unmatched
/// path (including an external engine resource) is unresolved, not silently
/// accepted.
pub(crate) fn unresolved_look_texture_warnings(
    plan: &MhpkgCharacterPlan,
    look: &MhpkgLookSpec,
) -> Vec<String> {
    let overrides = &look
        .skin_settings
        .texture_material_overrides
        .texture_overrides;
    let mut warnings = Vec::new();
    for (side, entries) in [("face", &overrides.face), ("body", &overrides.body)] {
        for (slot, path) in entries {
            let Some(path) = path.as_deref() else {
                continue;
            };
            if path.trim().is_empty() {
                continue;
            }
            match plan.match_identity_asset(path) {
                Ok(Some(_)) => {}
                Ok(None) => warnings.push(format!(
                    "unresolved look texture override {side}.{slot}: '{path}' does not match any plan asset"
                )),
                Err(message) => warnings.push(format!(
                    "unresolved look texture override {side}.{slot}: {message}"
                )),
            }
        }
    }
    warnings
}

/// Derives the stable project id from source metadata without randomness.
///
/// The id depends on package name, object path and asset type; changing the
/// mutable title or look therefore keeps the id stable.
#[must_use]
pub fn deterministic_project_id(source: &SuperPersonaSource) -> String {
    let mut key = Vec::new();
    key.extend_from_slice(source.package_name.as_bytes());
    key.push(0);
    key.extend_from_slice(source.object_path.as_bytes());
    key.push(0);
    key.extend_from_slice(source.asset_type.as_bytes());
    format!("sp_{:016x}", fnv1a64_bytes(&key))
}

/// Default title for a newly built project.
#[must_use]
pub fn default_project_title(source: &SuperPersonaSource) -> String {
    if source.package_name.is_empty() {
        "Untitled Super Persona".to_string()
    } else {
        source.package_name.clone()
    }
}

impl SuperPersonaProject {
    /// Builds a project from a `.mhpkg` package path.
    ///
    /// Opens and inspects the package with [`inspect_mhpkg`], builds an
    /// [`MhpkgCharacterPlan`], optionally parses `look_json_path`, resolves
    /// identity against the plan, extracts and decodes the face/body DNA
    /// streams with [`DnaV28Document`], and stores compact summaries.
    pub fn from_package_path(
        package_path: &Path,
        look_json_path: Option<&Path>,
    ) -> Result<Self, SuperPersonaError> {
        let metadata = std::fs::metadata(package_path)?;
        let package_sha256 = sha256_file(package_path)?;
        let file = File::open(package_path)?;
        let mut reader = BufReader::new(file);
        let inspection = inspect_mhpkg(&mut reader)?;
        let plan = MhpkgCharacterPlan::from_inspection(&inspection);
        let (look, look_sha256) = match look_json_path {
            Some(path) => {
                let look_text = std::fs::read_to_string(path)?;
                let look_sha256 = sha256_hex(look_text.as_bytes());
                (
                    Some(MhpkgLookSpec::from_json_str(&look_text)?),
                    Some(look_sha256),
                )
            }
            None => (None, None),
        };
        let archive = MhpkgArchiveIndex::open(&mut reader)?;
        let face_bytes = read_role_dna(
            &mut reader,
            &archive,
            &inspection,
            plan.face_dna.as_ref(),
            "face",
        )?;
        let body_bytes = read_role_dna(
            &mut reader,
            &archive,
            &inspection,
            plan.body_dna.as_ref(),
            "body",
        )?;
        let mut project = Self::from_inspection(
            inspection,
            look,
            face_bytes.as_deref(),
            body_bytes.as_deref(),
        )?;
        project.source.package_path = Some(package_path.display().to_string());
        project.source.package_file_bytes = Some(metadata.len());
        project.source.package_sha256 = Some(package_sha256);
        project.source.look_path = look_json_path.map(|path| path.display().to_string());
        project.source.look_sha256 = look_sha256;
        Ok(project)
    }

    /// Builds a project from an already-parsed inspection plus optional look
    /// spec and optional face/body DNA byte buffers.
    ///
    /// This is the package-free entry point used for saved inspection JSON
    /// workflows and integration tests. `face_dna`/`body_dna` are the indexed
    /// DNA stream bytes (the same bytes embedded in the package DNA UAsset,
    /// not the whole UAsset).
    pub fn from_inspection(
        inspection: MhpkgInspection,
        look: Option<MhpkgLookSpec>,
        face_dna: Option<&[u8]>,
        body_dna: Option<&[u8]>,
    ) -> Result<Self, SuperPersonaError> {
        let plan = MhpkgCharacterPlan::from_inspection(&inspection);
        let face_dna_sha256 = face_dna.map(sha256_hex);
        let body_dna_sha256 = body_dna.map(sha256_hex);
        let look_import_report = look.as_ref().map(MhpkgLookSpec::import_report);
        let mut warnings = plan.warnings.clone();
        if let Some(look) = look.as_ref() {
            warnings.extend(unresolved_look_texture_warnings(&plan, look));
        }
        let identity = match look.as_ref() {
            Some(look) => match plan.resolve_identity(look) {
                Ok(resolved) => {
                    warnings.extend(resolved.warnings.iter().cloned());
                    Some(resolved)
                }
                Err(error) => {
                    warnings.push(format!("look identity resolution unavailable: {error}"));
                    None
                }
            },
            None => None,
        };
        let face_stream = plan
            .face_dna
            .as_ref()
            .and_then(|entry| find_dna_stream(&inspection, entry));
        let body_stream = plan
            .body_dna
            .as_ref()
            .and_then(|entry| find_dna_stream(&inspection, entry));
        let face_dna = summarize_role(
            SuperPersonaDnaRole::Face,
            plan.face_dna.as_ref(),
            face_stream,
            face_dna,
            &mut warnings,
        )?;
        let body_dna = summarize_role(
            SuperPersonaDnaRole::Body,
            plan.body_dna.as_ref(),
            body_stream,
            body_dna,
            &mut warnings,
        )?;
        let source = SuperPersonaSource {
            package_path: None,
            package_file_bytes: None,
            package_sha256: None,
            look_path: None,
            look_sha256: None,
            package_name: inspection.name.clone(),
            object_path: inspection.object_path.clone(),
            asset_type: inspection.asset_type.clone(),
            engine_version: inspection.engine_version.clone(),
            face_dna_sha256,
            body_dna_sha256,
        };
        let mut project = Self {
            schema: SUPER_PERSONA_PROJECT_SCHEMA.to_string(),
            project_id: String::new(),
            revision: 0,
            parent_revision: None,
            title: String::new(),
            source,
            inspection: Some(inspection),
            plan: Some(plan),
            look,
            look_import_report,
            character_document: None,
            body_controls: None,
            humanoit_macro: None,
            identity_sculpt: None,
            provider_job_ledger: None,
            identity,
            face_dna,
            body_dna,
            edit_log: super::program::SuperPersonaEditLog::default(),
            warnings,
        };
        project.normalize_runtime_metadata();
        Ok(project)
    }

    /// Parses a versioned project JSON string, rejecting unknown schema tags.
    pub fn from_json_str(json: &str) -> Result<Self, SuperPersonaError> {
        let mut project: Self = serde_json::from_str(json)?;
        if project.schema != SUPER_PERSONA_PROJECT_SCHEMA {
            return Err(SuperPersonaError::UnsupportedSchema {
                found: project.schema,
                expected: SUPER_PERSONA_PROJECT_SCHEMA,
            });
        }
        project.normalize_runtime_metadata();
        Ok(project)
    }

    /// Fills fields absent from pre-revision project JSON: deterministic
    /// project id from source metadata and a default title. It never changes
    /// an existing id/title or the revision/ledger numbers.
    pub fn normalize_runtime_metadata(&mut self) {
        if self.project_id.is_empty() {
            self.project_id = deterministic_project_id(&self.source);
        }
        if self.title.is_empty() {
            self.title = default_project_title(&self.source);
        }
    }

    /// Reads and validates a project JSON file.
    pub fn from_json_path(path: &Path) -> Result<Self, SuperPersonaError> {
        Self::from_json_str(&std::fs::read_to_string(path)?)
    }

    /// Serializes the project as pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, SuperPersonaError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deterministic SHA-256 digest of the compact JSON serialization of every
    /// serialized project field (the canonical-document digest).
    pub fn canonical_digest(&self) -> Result<String, SuperPersonaError> {
        Ok(sha256_hex(serde_json::to_string(self)?.as_bytes()))
    }

    /// Deterministic SHA-256 digest of the project's content/equivalence
    /// state, independent of revision bookkeeping.
    ///
    /// Covers **every serialized project field except** `revision`,
    /// `parent_revision` and `edit_log` (including `edit_log.base_revision`
    /// and `edit_log.commands`). In particular it covers: `schema`,
    /// `project_id`, `title`, `source`, `inspection`, `plan`, `look`,
    /// `look_import_report`, `character_document`, `body_controls`,
    /// `humanoit_macro`, `identity`, `face_dna`, `body_dna` and `warnings`.
    ///
    /// The digest is the SHA-256 of the compact JSON of those remaining
    /// fields. Two projects with the same content state therefore share a
    /// digest even when their revisions, parents or edit logs differ, so an
    /// undo or redo that restores the same editable state reproduces the
    /// earlier digest. [`Self::canonical_digest`] remains the digest over all
    /// serialized fields (and is expected to change when the ledger advances).
    pub fn editable_digest(&self) -> Result<String, SuperPersonaError> {
        let mut value = serde_json::to_value(self)?;
        let object = value.as_object_mut().ok_or_else(|| {
            SuperPersonaError::Validation(
                "project serialization did not produce a JSON object".to_string(),
            )
        })?;
        object.remove("revision");
        object.remove("parent_revision");
        object.remove("edit_log");
        Ok(sha256_hex(serde_json::to_string(&value)?.as_bytes()))
    }

    /// Writes `super-persona.project.json` into `output_dir` (which is created
    /// if absent) and returns the written path.
    pub fn write_project_file(&self, output_dir: &Path) -> Result<PathBuf, SuperPersonaError> {
        std::fs::create_dir_all(output_dir)?;
        let path = output_dir.join(SUPER_PERSONA_PROJECT_FILE);
        std::fs::write(&path, self.to_json_pretty()?)?;
        Ok(path)
    }

    /// Returns the summary for the requested DNA role, if present.
    #[must_use]
    pub fn dna_summary(&self, role: SuperPersonaDnaRole) -> Option<&SuperPersonaDnaSummary> {
        match role {
            SuperPersonaDnaRole::Face => self.face_dna.as_ref(),
            SuperPersonaDnaRole::Body => self.body_dna.as_ref(),
        }
    }

    /// Renders a readable, bounded project summary.
    #[must_use]
    pub fn render_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("Super Persona project\n");
        out.push_str(&format!("  schema: {}\n", self.schema));
        out.push_str(&format!(
            "  source: {} ({}) {} engine {}\n",
            self.source.package_name,
            self.source.asset_type,
            self.source.object_path,
            self.source.engine_version
        ));
        if let Some(path) = &self.source.package_path {
            out.push_str(&format!("  package: {path}\n"));
        }
        if let Some(bytes) = self.source.package_file_bytes {
            out.push_str(&format!("  package bytes: {bytes}\n"));
        }
        if let Some(path) = &self.source.look_path {
            out.push_str(&format!("  look JSON: {path}\n"));
        }
        if let Some(inspection) = &self.inspection {
            out.push_str(&format!(
                "  inspection: {} UAssets, {} classes, {} DNA streams, {} archive entries\n",
                inspection.uasset_entry_count,
                inspection.class_counts.len(),
                inspection.dna_streams.len(),
                inspection.archive_entry_count
            ));
        }
        if let Some(plan) = &self.plan {
            out.push_str(&format!(
                "  plan: {} DNA assets, {} grooms, {} outfits, {} textures\n",
                plan.dna_assets.len(),
                plan.grooms.len(),
                plan.outfits.len(),
                plan.textures.len()
            ));
        }
        if let Some(identity) = &self.identity {
            out.push_str(&format!(
                "  identity: {}/{} live selections resolved, {} unresolved collection items\n",
                identity.resolved_live_selection_count(),
                identity.live_selection_count(),
                identity.unresolved_collection_items.len()
            ));
        }
        for summary in [self.face_dna.as_ref(), self.body_dna.as_ref()]
            .into_iter()
            .flatten()
        {
            out.push_str(&format!(
                "  {} DNA: {} LODs, {} joints, raw controls {}, PSD {}, ML {}, RBF {}, {} meshes, {} geometry positions, {} faces\n",
                summary.role.as_str(),
                summary.lod_count,
                summary.joint_count,
                summary.raw_control_count,
                summary.control_layout.map_or(0, |layout| layout.psd_controls),
                summary.control_layout.map_or(0, |layout| layout.ml_controls),
                summary.control_layout.map_or(0, |layout| layout.rbf_controls),
                summary.mesh_count,
                summary.geometry.as_ref().map_or(0, |geometry| geometry.position_count),
                summary.geometry.as_ref().map_or(0, |geometry| geometry.face_count),
            ));
            if let Some(capabilities) = &summary.capabilities {
                out.push_str(&format!(
                    "    capabilities: psd={} rbf={} joints={} blend_shapes={} animated_maps={}\n",
                    capabilities.psd,
                    capabilities.rbf,
                    capabilities.joints,
                    capabilities.blend_shapes,
                    capabilities.animated_maps
                ));
            }
            for lod in &summary.lod_summaries {
                out.push_str(&format!(
                    "    lod {}: {} joints, {} meshes, {} positions, {} faces, {} animated maps\n",
                    lod.lod,
                    lod.joint_count,
                    lod.mesh_count,
                    lod.vertex_position_count.unwrap_or(0),
                    lod.face_count.unwrap_or(0),
                    lod.animated_map_count
                ));
            }
            for warning in &summary.warnings {
                out.push_str(&format!("    warning: {warning}\n"));
            }
        }
        if self.warnings.is_empty() {
            out.push_str("  warnings: none\n");
        } else {
            out.push_str(&format!("  warnings: {}\n", self.warnings.len()));
            for warning in &self.warnings {
                out.push_str(&format!("    - {warning}\n"));
            }
        }
        out
    }
}

impl fmt::Display for SuperPersonaProject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.render_summary())
    }
}
