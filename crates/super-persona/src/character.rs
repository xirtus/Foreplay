// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Portable, revisioned control edits on an immutable local character GLB.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use foreplay_persona::body_controls::{BodyControlError, BodyControlState};
use foreplay_persona::face_library::PersonaFacePose;
use foreplay_persona::humanoit_macro::{
    HumanoitMacroError, HumanoitMacroState, HumanoitMhrMapping,
};
use foreplay_persona::mhr_static::{MhrStaticEvaluation, MhrStaticModel};
use foreplay_persona::rig_eval::RAW_EXPRESSION_COUNT;
use foreplay_persona::secondary_motion::SecondaryMotionProfile;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::rights::{RightsLedger, RightsLedgerError};

mod animation;
mod garment;
mod groom;
pub use animation::{CharacterAnimationClip, MAX_CHARACTER_ANIMATION_CLIPS};
pub use garment::{
    CharacterGarmentAttachment, MAX_CHARACTER_GARMENT_ATTACHMENTS, MAX_CHARACTER_GARMENT_GLB_BYTES,
};
pub use groom::{GroomCardsPhysicsState, GroomCardsReceipt, GroomReceipt as CharacterGroomReceipt, GroomRenderConfig};

pub const CHARACTER_DOCUMENT_SCHEMA: &str = "foreplay.persona.character/1";
const MAX_DOCUMENT_BYTES: u64 = 1024 * 1024;
const MAX_GLB_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GLB_JSON: u64 = 16 * 1024 * 1024;
const MAX_CONTROLS: usize = 4096;
static NEXT_SAVE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum CharacterDocumentError {
    #[error("character document I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid character document JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported character document schema: {0}")]
    Schema(String),
    #[error("expected a .persona.json document path")]
    DocumentPath,
    #[error("character source must be a relative, portable GLB path under the document folder")]
    SourcePath,
    #[error("expected a self-contained GLB 2.0 source within the character import limits")]
    Glb,
    #[error("the source GLB changed; import it into a new character document")]
    SourceChanged,
    #[error("authored groom: {0}")]
    Groom(String),
    #[error("character garment: {0}")]
    Garment(String),
    #[error("character animation: {0}")]
    Animation(String),
    #[error("secondary motion: {0}")]
    SecondaryMotion(String),
    #[error("character provenance label is missing or too long")]
    Provenance,
    #[error("too many character control overrides")]
    ControlCount,
    #[error("invalid character control name or value: {0}")]
    Control(String),
    #[error("body controls: {0}")]
    BodyControls(#[from] BodyControlError),
    #[error("character rights ledger: {0}")]
    Rights(#[from] RightsLedgerError),
    #[error("humanoit macro: {0}")]
    HumanoitMacro(#[from] HumanoitMacroError),
    #[error("MHR static evaluation: {0}")]
    MhrStatic(String),
    #[error("expected character revision {expected}, current revision is {current}")]
    Conflict { expected: u64, current: u64 },
    #[error("character document revision exhausted")]
    Revision,
    #[error("character document already exists")]
    Exists,
    #[error("character document exceeds its byte budget")]
    Size,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterSourceOrigin {
    Local,
    Humanoit,
    /// Persisted origin token `"metahuman"` from existing character documents.
    /// Kept unchanged for wire/schema compatibility; product copy describes this
    /// source as a commercial software reference.
    MetaHuman,
    Tripo,
    Meshy,
    Persona,
    Other,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterSourceProvenance {
    pub origin: CharacterSourceOrigin,
    pub label: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterSource {
    pub relative_path: String,
    pub provenance: CharacterSourceProvenance,
    pub sha256: String,
    pub bytes: u64,
}

/// Named face-pose preset carried by a [`CharacterDocument`].
///
/// The four presets are the existing legacy-rig expression inputs from
/// `foreplay_persona::face_library::PersonaFacePose`; [`Self::weights`]
/// returns their real [`RAW_EXPRESSION_COUNT`]-entry raw-expression vector,
/// not a placeholder. The stored preset is a small typed rig/pose slice; it
/// is not a full skeletal pose or a skinned-geometry evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterFacePose {
    Neutral,
    Blink,
    Smile,
    JawOpen,
}

impl CharacterFacePose {
    /// All presets in their authoring order.
    pub const ALL: [Self; 4] = [Self::Neutral, Self::Blink, Self::Smile, Self::JawOpen];

    /// The existing legacy-rig preset this document token maps to.
    #[must_use]
    pub const fn to_persona(self) -> PersonaFacePose {
        match self {
            Self::Neutral => PersonaFacePose::Neutral,
            Self::Blink => PersonaFacePose::Blink,
            Self::Smile => PersonaFacePose::Smile,
            Self::JawOpen => PersonaFacePose::JawOpen,
        }
    }

    /// The preset's canonical label from the existing face library.
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.to_persona().label()
    }

    /// The preset's real 263-entry raw-expression weights, ready for
    /// `foreplay_persona::rig_eval::PersonaRigSolver::evaluate`.
    #[must_use]
    pub fn weights(self) -> [f32; RAW_EXPRESSION_COUNT] {
        self.to_persona().weights()
    }
}

/// The latest committed control snapshot. The source rig, morphs, and materials
/// continue to live in the referenced asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterDocument {
    schema: String,
    revision: u64,
    source: CharacterSource,
    controls: BTreeMap<String, f32>,
    /// Optional validated full-body control snapshot. Older documents omit
    /// this field and reopen with `None` (no body-control state attached).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    body_controls: Option<BodyControlState>,
    /// Optional validated Humanoit 29-control macro snapshot. This is a
    /// separate state from `body_controls` (the 128-control registry): it
    /// carries the plain Humanoit upstream ids and maps to MHR identity-45 /
    /// model-parameters-204. Older documents omit the field and reopen with
    /// `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    humanoit_macro: Option<HumanoitMacroState>,
    /// Optional named face-pose preset. Older documents omit the field and
    /// reopen with `None` (no preset attached).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    face_pose: Option<CharacterFacePose>,
    /// Optional per-asset provenance/rights ledger. Older documents omit the
    /// field and reopen with `None`; a missing ledger is never treated as a
    /// redistributable export clearance by the rights gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rights_ledger: Option<RightsLedger>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    authored_groom: Option<groom::GroomReceipt>,
    /// Optional validated garment GLB attachments by stable garment id. Older
    /// documents omit the field and reopen with an empty map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    garments: BTreeMap<String, CharacterGarmentAttachment>,
    /// Optional validated named animation clips of the source GLB, keyed by
    /// exact glTF animation name. Older documents omit the field.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    animations: BTreeMap<String, CharacterAnimationClip>,
}

impl CharacterDocument {
    /// Create revision zero alongside an existing GLB. The original is read
    /// to establish its receipt, and stays at its current path.
    pub fn create(
        path: &Path,
        source_glb: &Path,
        provenance: CharacterSourceProvenance,
    ) -> Result<Self, CharacterDocumentError> {
        Self::create_internal(path, source_glb, provenance, None, BTreeMap::new(), None)
    }

    /// Create a document only if the source still matches the reviewed bytes.
    pub fn create_verified(
        path: &Path,
        source_glb: &Path,
        provenance: CharacterSourceProvenance,
        expected_sha256: &str,
        expected_bytes: u64,
    ) -> Result<Self, CharacterDocumentError> {
        Self::create_verified_with_controls(
            path,
            source_glb,
            provenance,
            expected_sha256,
            expected_bytes,
            BTreeMap::new(),
        )
    }

    pub(crate) fn create_verified_with_controls(
        path: &Path,
        source_glb: &Path,
        provenance: CharacterSourceProvenance,
        expected_sha256: &str,
        expected_bytes: u64,
        controls: BTreeMap<String, f32>,
    ) -> Result<Self, CharacterDocumentError> {
        Self::create_internal(
            path,
            source_glb,
            provenance,
            Some((expected_sha256, expected_bytes)),
            controls,
            None,
        )
    }

    fn create_internal(
        path: &Path,
        source_glb: &Path,
        provenance: CharacterSourceProvenance,
        expected_source: Option<(&str, u64)>,
        controls: BTreeMap<String, f32>,
        groom_paths: Option<(&Path, &Path)>,
    ) -> Result<Self, CharacterDocumentError> {
        validate_controls(&controls)?;
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(CharacterDocumentError::Exists),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let base = path.parent().ok_or(CharacterDocumentError::DocumentPath)?;
        let source_glb = source_glb.canonicalize()?;
        let relative = source_glb
            .strip_prefix(base)
            .map_err(|_| CharacterDocumentError::SourcePath)?;
        let relative_path = relative
            .components()
            .map(|component| component.as_os_str().to_str())
            .collect::<Option<Vec<_>>>()
            .ok_or(CharacterDocumentError::SourcePath)?
            .join("/");
        validate_relative_path(&relative_path)?;
        validate_provenance(&provenance)?;
        let (sha256, bytes) = glb_receipt(&source_glb)?;
        if expected_source.is_some_and(|expected| expected != (sha256.as_str(), bytes)) {
            return Err(CharacterDocumentError::SourceChanged);
        }
        let authored_groom = groom_paths
            .map(|(binding, curves)| {
                groom::GroomReceipt::new(base, &source_glb, &sha256, bytes, binding, curves)
            })
            .transpose()?;
        let document = Self {
            schema: CHARACTER_DOCUMENT_SCHEMA.into(),
            revision: 0,
            source: CharacterSource {
                relative_path,
                provenance,
                sha256,
                bytes,
            },
            controls,
            body_controls: None,
            humanoit_macro: None,
            face_pose: None,
            rights_ledger: None,
            authored_groom,
            garments: BTreeMap::new(),
            animations: BTreeMap::new(),
        };
        document.save(&path)?;
        Ok(document)
    }

    /// Open and verify a snapshot against the referenced GLB.
    pub fn open(path: &Path) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let document = Self::read(&path)?;
        document.verify_source(&path)?;
        Ok(document)
    }

    /// Export a self-contained copy into a new folder, retaining every revision.
    pub fn copy_history_to(path: &Path, folder: &Path) -> Result<PathBuf, CharacterDocumentError> {
        let path = document_path(path)?;
        let latest = Self::read(&path)?;
        let source = latest.verify_source(&path)?;
        fs::create_dir(folder)?;
        let result = (|| {
            let document = folder.join("Character.persona.json");
            let asset = folder.join(&latest.source.relative_path);
            fs::create_dir_all(asset.parent().ok_or(CharacterDocumentError::SourcePath)?)?;
            fs::copy(source, &asset)?;
            latest.verify_source(&document_path(&document)?)?;
            if let Some(groom) = &latest.authored_groom {
                groom.copy_to(
                    path.parent().ok_or(CharacterDocumentError::DocumentPath)?,
                    folder,
                )?;
            }
            for revision in 0..latest.revision {
                let previous = Self::read(&revision_path(&path, revision)?)?;
                if previous.revision != revision
                    || previous.source != latest.source
                    || previous.authored_groom != latest.authored_groom
                {
                    return Err(CharacterDocumentError::SourceChanged);
                }
                previous.save(&revision_path(&document, revision)?)?;
            }
            latest.save(&document)?;
            Ok(document)
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(folder);
        }
        result
    }

    /// Resolve the exact character revision referenced by a scene file.
    pub fn resolve_scene_reference(
        scene_path: &Path,
        relative: &str,
        revision: u64,
    ) -> Result<(Self, PathBuf), CharacterDocumentError> {
        let (document, path) = Self::read_scene_revision(scene_path, relative, revision)?;
        let source = document.verify_source(&path)?;
        document.verify_scene_groom(&path)?;
        Ok((document, source))
    }

    /// Read and verify the exact GLB bytes the renderer will decode.
    pub fn read_scene_source(
        scene_path: &Path,
        relative: &str,
        revision: u64,
    ) -> Result<(Self, Vec<u8>), CharacterDocumentError> {
        let (document, path, bytes) = Self::read_scene_asset(scene_path, relative, revision)?;
        document.verify_scene_groom(&path)?;
        Ok((document, bytes))
    }

    /// Resolve a scene revision and decode its optional groom from the same verified asset bytes.
    pub fn read_scene_source_with_groom(
        scene_path: &Path,
        relative: &str,
        revision: u64,
    ) -> Result<
        (
            Self,
            Vec<u8>,
            Option<foreplay_persona::authored_groom::AuthoredGroom>,
        ),
        CharacterDocumentError,
    > {
        let (document, path, bytes) = Self::read_scene_asset(scene_path, relative, revision)?;
        let groom = document.read_groom_for_verified_source(&path, &bytes)?;
        Ok((document, bytes, groom))
    }

    fn read_scene_asset(
        scene_path: &Path,
        relative: &str,
        revision: u64,
    ) -> Result<(Self, PathBuf, Vec<u8>), CharacterDocumentError> {
        let (document, path) = Self::read_scene_revision(scene_path, relative, revision)?;
        let source = document.source_path(&path)?;
        let file = File::open(source)?;
        let metadata = file.metadata()?;
        let expected = document.source.bytes;
        if !metadata.is_file() || !(24..=MAX_GLB_BYTES).contains(&expected) {
            return Err(CharacterDocumentError::Glb);
        }
        if metadata.len() != expected {
            return Err(CharacterDocumentError::SourceChanged);
        }
        let mut bytes = Vec::new();
        file.take(expected + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != expected {
            return Err(CharacterDocumentError::SourceChanged);
        }
        glb_preamble(&mut bytes.as_slice(), expected)?;
        if format!("{:x}", Sha256::digest(&bytes)) != document.source.sha256 {
            return Err(CharacterDocumentError::SourceChanged);
        }
        Ok((document, path, bytes))
    }

    fn read_scene_revision(
        scene_path: &Path,
        relative: &str,
        revision: u64,
    ) -> Result<(Self, PathBuf), CharacterDocumentError> {
        validate_portable_path(relative)?;
        let root = scene_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        let path = document_path(&root.join(relative))?;
        if !path.starts_with(&root) {
            return Err(CharacterDocumentError::DocumentPath);
        }
        let latest = Self::read(&path)?;
        let document = if latest.revision == revision {
            latest
        } else {
            if revision > latest.revision {
                return Err(CharacterDocumentError::Conflict {
                    expected: revision,
                    current: latest.revision,
                });
            }
            let saved = Self::read(&revision_path(&path, revision)?)?;
            if saved.revision != revision
                || saved.source != latest.source
                || saved.authored_groom != latest.authored_groom
            {
                return Err(CharacterDocumentError::SourceChanged);
            }
            saved
        };
        Ok((document, path))
    }

    /// Atomically publish the complete set of committed overrides if the
    /// expected revision still matches. An identical update is idempotent.
    pub fn publish_controls(
        path: &Path,
        expected_revision: u64,
        controls: BTreeMap<String, f32>,
    ) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        let mut document = Self::read(&path)?;
        if document.revision != expected_revision {
            return Err(CharacterDocumentError::Conflict {
                expected: expected_revision,
                current: document.revision,
            });
        }
        validate_controls(&controls)?;
        document.verify_source(&path)?;
        if document.controls != controls {
            let next_revision = document
                .revision
                .checked_add(1)
                .ok_or(CharacterDocumentError::Revision)?;
            let previous_path = revision_path(&path, document.revision)?;
            match Self::read(&previous_path) {
                Ok(previous) if previous == document => {}
                Ok(_) => return Err(CharacterDocumentError::SourceChanged),
                Err(CharacterDocumentError::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    document.save(&previous_path)?;
                }
                Err(error) => return Err(error),
            }
            document.revision = next_revision;
            document.controls = controls;
            document.save(&path)?;
        }
        Ok(document)
    }

    /// Atomically publish a complete full-body control snapshot if the
    /// expected revision still matches.
    ///
    /// The state is validated with [`BodyControlState::validate`] before any
    /// revision is written; a stale expected revision returns
    /// [`CharacterDocumentError::Conflict`] without changing the document.
    /// An identical snapshot is idempotent and keeps the current revision.
    /// Attaching a neutral state where none was attached is a change (some
    /// versus absent). A changed snapshot writes the prior revision to the
    /// same sibling revision file as [`Self::publish_controls`], advances the
    /// revision by one and leaves the existing control map untouched. The
    /// source GLB receipt is re-verified before the write, as in
    /// [`Self::publish_controls`].
    pub fn publish_body_controls(
        path: &Path,
        expected_revision: u64,
        body_controls: BodyControlState,
    ) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        let mut document = Self::read(&path)?;
        if document.revision != expected_revision {
            return Err(CharacterDocumentError::Conflict {
                expected: expected_revision,
                current: document.revision,
            });
        }
        body_controls.validate()?;
        document.verify_source(&path)?;
        if document.body_controls.as_ref() != Some(&body_controls) {
            let next_revision = document
                .revision
                .checked_add(1)
                .ok_or(CharacterDocumentError::Revision)?;
            let previous_path = revision_path(&path, document.revision)?;
            match Self::read(&previous_path) {
                Ok(previous) if previous == document => {}
                Ok(_) => return Err(CharacterDocumentError::SourceChanged),
                Err(CharacterDocumentError::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    document.save(&previous_path)?;
                }
                Err(error) => return Err(error),
            }
            document.revision = next_revision;
            document.body_controls = Some(body_controls);
            document.save(&path)?;
        }
        Ok(document)
    }

    /// Atomically publish a complete Humanoit macro snapshot if the expected
    /// revision still matches.
    ///
    /// The state is validated with [`HumanoitMacroState::validate`] before
    /// any revision is written; a stale expected revision returns
    /// [`CharacterDocumentError::Conflict`] without changing the document.
    /// An identical snapshot is idempotent and keeps the current revision.
    /// Attaching a default state where none was attached is a change (some
    /// versus absent). A changed snapshot writes the prior revision to the
    /// same sibling revision file as [`Self::publish_body_controls`], advances
    /// the revision by one and leaves the existing control map and
    /// `body_controls` untouched. The source GLB receipt is re-verified before
    /// the write.
    pub fn publish_humanoit_macro(
        path: &Path,
        expected_revision: u64,
        humanoit_macro: HumanoitMacroState,
    ) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        let mut document = Self::read(&path)?;
        if document.revision != expected_revision {
            return Err(CharacterDocumentError::Conflict {
                expected: expected_revision,
                current: document.revision,
            });
        }
        humanoit_macro.validate()?;
        document.verify_source(&path)?;
        if document.humanoit_macro.as_ref() != Some(&humanoit_macro) {
            let next_revision = document
                .revision
                .checked_add(1)
                .ok_or(CharacterDocumentError::Revision)?;
            let previous_path = revision_path(&path, document.revision)?;
            match Self::read(&previous_path) {
                Ok(previous) if previous == document => {}
                Ok(_) => return Err(CharacterDocumentError::SourceChanged),
                Err(CharacterDocumentError::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    document.save(&previous_path)?;
                }
                Err(error) => return Err(error),
            }
            document.revision = next_revision;
            document.humanoit_macro = Some(humanoit_macro);
            document.save(&path)?;
        }
        Ok(document)
    }

    /// Atomically publish (or clear, with `None`) the face-pose preset if the
    /// expected revision still matches.
    ///
    /// Mirrors [`Self::publish_body_controls`]: the state is a typed
    /// [`CharacterFacePose`], so it cannot be out of range; an identical
    /// preset (including `None`) is idempotent, a change writes the previous
    /// revision file, advances the document revision by one and leaves the
    /// control map, `body_controls` and `humanoit_macro` untouched. The source
    /// GLB receipt is re-verified before the write.
    pub fn publish_face_pose(
        path: &Path,
        expected_revision: u64,
        face_pose: Option<CharacterFacePose>,
    ) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        let mut document = Self::read(&path)?;
        if document.revision != expected_revision {
            return Err(CharacterDocumentError::Conflict {
                expected: expected_revision,
                current: document.revision,
            });
        }
        document.verify_source(&path)?;
        if document.face_pose != face_pose {
            let next_revision = document
                .revision
                .checked_add(1)
                .ok_or(CharacterDocumentError::Revision)?;
            let previous_path = revision_path(&path, document.revision)?;
            match Self::read(&previous_path) {
                Ok(previous) if previous == document => {}
                Ok(_) => return Err(CharacterDocumentError::SourceChanged),
                Err(CharacterDocumentError::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    document.save(&previous_path)?;
                }
                Err(error) => return Err(error),
            }
            document.revision = next_revision;
            document.face_pose = face_pose;
            document.save(&path)?;
        }
        Ok(document)
    }

    /// Atomically publish (or clear, with `None`) the per-asset rights ledger
    /// if the expected revision still matches.
    ///
    /// The ledger is validated with [`RightsLedger::validate`] before any
    /// write; a malformed ledger returns
    /// [`CharacterDocumentError::Rights`] without changing the document.
    /// Licence contents are not rejected here: missing or unknown licences
    /// stay in the ledger so the existing rights gate can refuse export with
    /// a typed `RightsPolicyError`. An identical ledger (including `None`) is
    /// idempotent; a change writes the prior revision file and advances the
    /// document revision by one. Other fields are preserved.
    pub fn publish_rights_ledger(
        path: &Path,
        expected_revision: u64,
        rights_ledger: Option<RightsLedger>,
    ) -> Result<Self, CharacterDocumentError> {
        let path = document_path(path)?;
        let _lock = lock_directory(&path)?;
        let mut document = Self::read(&path)?;
        if document.revision != expected_revision {
            return Err(CharacterDocumentError::Conflict {
                expected: expected_revision,
                current: document.revision,
            });
        }
        if let Some(ledger) = &rights_ledger {
            ledger.validate()?;
        }
        document.verify_source(&path)?;
        if document.rights_ledger != rights_ledger {
            let next_revision = document
                .revision
                .checked_add(1)
                .ok_or(CharacterDocumentError::Revision)?;
            let previous_path = revision_path(&path, document.revision)?;
            match Self::read(&previous_path) {
                Ok(previous) if previous == document => {}
                Ok(_) => return Err(CharacterDocumentError::SourceChanged),
                Err(CharacterDocumentError::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    document.save(&previous_path)?;
                }
                Err(error) => return Err(error),
            }
            document.revision = next_revision;
            document.rights_ledger = rights_ledger;
            document.save(&path)?;
        }
        Ok(document)
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The attached validated full-body control snapshot, if any.
    ///
    /// `None` means no body-control state is attached; `Some` with an empty
    /// override map is an explicitly attached, all-neutral state.
    pub fn body_controls(&self) -> Option<&BodyControlState> {
        self.body_controls.as_ref()
    }

    /// The attached validated Humanoit 29-control macro snapshot, if any.
    ///
    /// This is independent of [`Self::body_controls`]: both may be attached,
    /// and neither is derived from the other. `None` means no macro state is
    /// attached; `Some` with no overrides is an explicitly attached Humanoit
    /// default state (`height=173`, other values 0 → `identity[0] = -0.1`).
    pub fn humanoit_macro(&self) -> Option<&HumanoitMacroState> {
        self.humanoit_macro.as_ref()
    }

    /// The attached named face-pose preset, if any.
    #[must_use]
    pub fn face_pose(&self) -> Option<CharacterFacePose> {
        self.face_pose
    }

    /// The attached face-pose preset's real 263-entry raw-expression weights,
    /// if any. These are the values the existing legacy `PersonaRigSolver`
    /// consumes; the document only stores the typed preset token.
    #[must_use]
    pub fn face_pose_weights(&self) -> Option<[f32; RAW_EXPRESSION_COUNT]> {
        self.face_pose.map(CharacterFacePose::weights)
    }

    /// The attached per-asset provenance/rights ledger, if any.
    ///
    /// `None` means no rights ledger is attached; the export gate treats that
    /// as a refusal, never as cleared rights.
    #[must_use]
    pub fn rights_ledger(&self) -> Option<&RightsLedger> {
        self.rights_ledger.as_ref()
    }

    /// The MHR identity-45 / model-parameters-204 mapping of the attached
    /// Humanoit macro snapshot, if any. Pure; needs no MHR asset files.
    pub fn humanoit_macro_mapping(&self) -> Option<HumanoitMhrMapping> {
        self.humanoit_macro
            .as_ref()
            .map(HumanoitMacroState::mhr_mapping)
    }

    /// Evaluates the attached Humanoit macro snapshot with a caller-loaded
    /// native MHR v1.2.2 static model.
    ///
    /// The official MHR NPZ assets are not shipped; the caller loads them
    /// into [`MhrStaticModel`] from local files. Returns `Ok(None)` when no
    /// macro state is attached. This does not evaluate `body_controls` (the
    /// 128-control path); the two states remain separate.
    pub fn evaluate_humanoit_macro(
        &self,
        model: &MhrStaticModel,
    ) -> Result<Option<MhrStaticEvaluation>, CharacterDocumentError> {
        match &self.humanoit_macro {
            None => Ok(None),
            Some(state) => model
                .evaluate_mapping(&state.mhr_mapping())
                .map(Some)
                .map_err(CharacterDocumentError::MhrStatic),
        }
    }

    pub fn source(&self) -> &CharacterSource {
        &self.source
    }

    pub fn controls(&self) -> &BTreeMap<String, f32> {
        &self.controls
    }

    /// Validates this in-memory snapshot with the same schema, portable-path,
    /// provenance and control rules used when reading a character document
    /// from disk. It does not touch the filesystem or verify the source GLB;
    /// use [`Self::open`] or [`Self::verified_source_path`] for that.
    pub fn validate_in_memory(&self) -> Result<(), CharacterDocumentError> {
        if self.schema != CHARACTER_DOCUMENT_SCHEMA {
            return Err(CharacterDocumentError::Schema(self.schema.clone()));
        }
        validate_relative_path(&self.source.relative_path)?;
        validate_provenance(&self.source.provenance)?;
        validate_controls(&self.controls)?;
        if let Some(body_controls) = &self.body_controls {
            body_controls.validate()?;
        }
        if let Some(humanoit_macro) = &self.humanoit_macro {
            humanoit_macro.validate()?;
        }
        if let Some(rights_ledger) = &self.rights_ledger {
            rights_ledger.validate()?;
        }
        if let Some(groom) = &self.authored_groom {
            groom.validate()?;
            groom.verify_source(&self.source)?;
        }
        garment::validate_garment_map(&self.garments)?;
        animation::validate_animation_map(&self.animations, &self.source)?;
        Ok(())
    }

    /// Returns a validated in-memory snapshot with a replacement control map.
    ///
    /// No files are written and the source GLB is not re-read. The source
    /// receipt, relative path and provenance are preserved. An identical
    /// control map returns an unchanged snapshot; a changed map advances the
    /// embedded character revision by one. This uses the same
    /// `validate_controls` rules as [`Self::publish_controls`].
    pub fn with_revised_controls(
        &self,
        controls: BTreeMap<String, f32>,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        validate_controls(&controls)?;
        let mut revised = self.clone();
        if revised.controls == controls {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.controls = controls;
        Ok(revised)
    }

    /// Returns a validated in-memory snapshot with a replacement full-body
    /// control state.
    ///
    /// No files are written and the source GLB is not re-read. This mirrors
    /// [`Self::with_revised_controls`]: an identical snapshot (including
    /// absence) returns an unchanged document, while a changed snapshot
    /// advances the embedded revision by one. Attaching a neutral state where
    /// none was attached counts as a change.
    pub fn with_revised_body_controls(
        &self,
        body_controls: BodyControlState,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        body_controls.validate()?;
        let mut revised = self.clone();
        if revised.body_controls.as_ref() == Some(&body_controls) {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.body_controls = Some(body_controls);
        Ok(revised)
    }

    /// Returns a validated in-memory snapshot with a replacement Humanoit
    /// macro state.
    ///
    /// No files are written and the source GLB is not re-read. This mirrors
    /// [`Self::with_revised_body_controls`]: an identical snapshot (including
    /// absence) returns an unchanged document, while a changed snapshot
    /// advances the embedded revision by one. Attaching a default state where
    /// none was attached counts as a change. `body_controls` and the legacy
    /// control map are preserved untouched.
    pub fn with_revised_humanoit_macro(
        &self,
        humanoit_macro: HumanoitMacroState,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        humanoit_macro.validate()?;
        let mut revised = self.clone();
        if revised.humanoit_macro.as_ref() == Some(&humanoit_macro) {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.humanoit_macro = Some(humanoit_macro);
        Ok(revised)
    }

    /// Returns a validated in-memory snapshot with a replacement face-pose
    /// preset (`None` clears it).
    ///
    /// No files are written and the source GLB is not re-read. An identical
    /// preset (including `None`) returns an unchanged snapshot; a change
    /// advances the document revision by one. All other document fields are
    /// preserved.
    pub fn with_revised_face_pose(
        &self,
        face_pose: Option<CharacterFacePose>,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        let mut revised = self.clone();
        if revised.face_pose == face_pose {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.face_pose = face_pose;
        Ok(revised)
    }

    /// Returns a validated in-memory snapshot with a replacement
    /// provenance/rights ledger (`None` clears it).
    ///
    /// The ledger is checked with [`RightsLedger::validate`]; malformed asset
    /// ids or key/record mismatches return [`CharacterDocumentError::Rights`].
    /// Unknown or missing licences are preserved for the rights gate to
    /// refuse. An identical ledger (including `None`) returns an unchanged
    /// snapshot; a change advances the document revision by one and preserves
    /// every other field. No files are written and the GLB is not re-read.
    pub fn with_revised_rights_ledger(
        &self,
        rights_ledger: Option<RightsLedger>,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        if let Some(ledger) = &rights_ledger {
            ledger.validate()?;
        }
        let mut revised = self.clone();
        if revised.rights_ledger == rights_ledger {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.rights_ledger = rights_ledger;
        Ok(revised)
    }

    /// Find and verify the source asset relative to a saved document.
    pub fn verified_source_path(&self, path: &Path) -> Result<PathBuf, CharacterDocumentError> {
        self.verify_source(&document_path(path)?)
    }

    fn read(path: &Path) -> Result<Self, CharacterDocumentError> {
        if !fs::symlink_metadata(path)?.file_type().is_file() {
            return Err(CharacterDocumentError::DocumentPath);
        }
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_DOCUMENT_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
            return Err(CharacterDocumentError::Size);
        }
        let document: Self = serde_json::from_slice(&bytes)?;
        document.validate_in_memory()?;
        Ok(document)
    }

    fn source_path(&self, document_path: &Path) -> Result<PathBuf, CharacterDocumentError> {
        let base = document_path
            .parent()
            .ok_or(CharacterDocumentError::DocumentPath)?;
        let source = base.join(&self.source.relative_path).canonicalize()?;
        if !source.starts_with(base) {
            return Err(CharacterDocumentError::SourcePath);
        }
        Ok(source)
    }

    fn verify_source(&self, document_path: &Path) -> Result<PathBuf, CharacterDocumentError> {
        let source = self.source_path(document_path)?;
        let (sha256, bytes) = glb_receipt(&source)?;
        if bytes != self.source.bytes || sha256 != self.source.sha256 {
            return Err(CharacterDocumentError::SourceChanged);
        }
        Ok(source)
    }

    fn save(&self, path: &Path) -> Result<(), CharacterDocumentError> {
        let bytes = serde_json::to_vec_pretty(self)?;
        if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
            return Err(CharacterDocumentError::Size);
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let sequence = NEXT_SAVE.fetch_add(1, Ordering::Relaxed);
        let staging = path.with_file_name(format!(
            ".persona-{}-{stamp:x}-{sequence}.tmp",
            std::process::id()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)?;
        let written = file.write_all(&bytes).and_then(|()| file.sync_all());
        drop(file);
        let written = written.and_then(|()| fs::rename(&staging, path));
        if written.is_err() {
            let _ = fs::remove_file(&staging);
        }
        written?;
        #[cfg(unix)]
        File::open(path.parent().ok_or(CharacterDocumentError::DocumentPath)?)?.sync_all()?;
        Ok(())
    }
}

fn revision_path(path: &Path, revision: u64) -> Result<PathBuf, CharacterDocumentError> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(CharacterDocumentError::DocumentPath)?;
    Ok(path.with_file_name(format!(".{name}.revision-{revision}.persona.json")))
}

fn document_path(path: &Path) -> Result<PathBuf, CharacterDocumentError> {
    let file = path
        .file_name()
        .filter(|name| {
            name.to_str().is_some_and(|name| {
                name.ends_with(".persona.json") && name.len() > ".persona.json".len()
            })
        })
        .ok_or(CharacterDocumentError::DocumentPath)?;
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(parent.canonicalize()?.join(file))
}

fn lock_directory(path: &Path) -> Result<File, CharacterDocumentError> {
    let lock_path = path.with_file_name(".persona-publication.lock");
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    lock.lock()?;
    Ok(lock)
}

fn validate_relative_path(path: &str) -> Result<(), CharacterDocumentError> {
    validate_portable_path(path)?;
    if !Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
    {
        return Err(CharacterDocumentError::SourcePath);
    }
    Ok(())
}

pub(crate) fn validate_portable_path(path: &str) -> Result<(), CharacterDocumentError> {
    if path.len() > 1024
        || path.split('/').any(|part| {
            part.is_empty()
                || part == "."
                || part == ".."
                || part.ends_with([' ', '.'])
                || part.contains(['\\', ':', '*', '?', '"', '<', '>', '|'])
                || part.chars().any(char::is_control)
        })
        || !Path::new(path)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(CharacterDocumentError::SourcePath);
    }
    Ok(())
}

fn validate_provenance(
    provenance: &CharacterSourceProvenance,
) -> Result<(), CharacterDocumentError> {
    if provenance.label.trim().is_empty() || provenance.label.len() > 512 {
        return Err(CharacterDocumentError::Provenance);
    }
    Ok(())
}

fn validate_controls(controls: &BTreeMap<String, f32>) -> Result<(), CharacterDocumentError> {
    if controls.len() > MAX_CONTROLS {
        return Err(CharacterDocumentError::ControlCount);
    }
    for (name, value) in controls {
        if !value.is_finite()
            || name.len() > 128
            || !name.contains('/')
            || name.split('/').any(|part| {
                part.is_empty()
                    || !part
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
            })
        {
            return Err(CharacterDocumentError::Control(name.clone()));
        }
    }
    Ok(())
}

pub(crate) fn glb_receipt(path: &Path) -> Result<(String, u64), CharacterDocumentError> {
    let metadata = fs::metadata(path)?;
    let byte_len = metadata.len();
    if !metadata.is_file() || !(24..=MAX_GLB_BYTES).contains(&byte_len) {
        return Err(CharacterDocumentError::Glb);
    }
    let mut file = File::open(path)?;
    let (header, json) = glb_preamble(&mut file, byte_len)?;
    let tail = byte_len - header.len() as u64 - json.len() as u64;
    let mut digest = Sha256::new();
    digest.update(header);
    digest.update(json);
    let mut remaining = file.take(tail + 1);
    let mut hashed = 0;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = remaining.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        digest.update(&chunk[..read]);
        hashed += read as u64;
    }
    if hashed != tail {
        return Err(CharacterDocumentError::Glb);
    }
    Ok((format!("{:x}", digest.finalize()), byte_len))
}

fn glb_preamble(
    file: &mut impl Read,
    byte_len: u64,
) -> Result<([u8; 20], Vec<u8>), CharacterDocumentError> {
    let mut header = [0u8; 20];
    file.read_exact(&mut header)?;
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let declared = u32::from_le_bytes(header[8..12].try_into().unwrap()) as u64;
    let json_len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as u64;
    if &header[..4] != b"glTF"
        || version != 2
        || declared != byte_len
        || &header[16..] != b"JSON"
        || json_len == 0
        || json_len % 4 != 0
        || json_len > MAX_GLB_JSON.min(byte_len - 20)
    {
        return Err(CharacterDocumentError::Glb);
    }

    let mut json = vec![0; json_len as usize];
    file.read_exact(&mut json)?;
    let mut info: serde_json::Value =
        serde_json::from_slice(&json).map_err(|_| CharacterDocumentError::Glb)?;
    if info["asset"]["version"].as_str() != Some("2.0")
        || ["buffers", "images"].iter().any(|section| {
            info[section].as_array().is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry.get("uri").is_some_and(|uri| {
                        !uri.as_str().is_some_and(|uri| uri.starts_with("data:"))
                    })
                })
            })
        })
    {
        return Err(CharacterDocumentError::Glb);
    }
    let motion = SecondaryMotionProfile::from_glb_extras_value(
        info.get_mut("extras")
            .map_or(serde_json::Value::Null, std::mem::take),
    )
    .map_err(CharacterDocumentError::SecondaryMotion)?;
    if let Some(profile) = motion {
        profile
            .validate_glb_json_bindings(&json)
            .map_err(CharacterDocumentError::SecondaryMotion)?;
    }

    Ok((header, json))
}
