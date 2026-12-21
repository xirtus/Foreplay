// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Validated garment GLB attachments on a character document.
//!
//! The receipt references a self-contained glTF 2.0 binary (`.glb`) garment
//! sidecar under the document folder and pins its portable relative path,
//! SHA-256 and byte count. Validation reads the exact bytes and requires an
//! embedded-BIN document with at least one skinned triangle primitive
//! (`POSITION`, `JOINTS_0`, `WEIGHTS_0`, indices) and non-empty `skins`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{CharacterDocument, CharacterDocumentError, document_path, validate_portable_path};

/// Upper bound on a single garment GLB sidecar.
pub const MAX_CHARACTER_GARMENT_GLB_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on garment attachments stored on one document.
pub const MAX_CHARACTER_GARMENT_ATTACHMENTS: usize = 64;
const MAX_GARMENT_ID_BYTES: usize = 128;
const MIN_GLB_BYTES: u64 = 20;

/// One validated garment attachment.
///
/// `garment_id` is a stable slot/instance id (ASCII letters, digits, `.`,
/// `_`, `-`); `relative_path` is a portable path to a `.glb` under the
/// document folder. The receipt records the exact sidecar bytes by SHA-256
/// and byte length. In a document map the key must equal `garment_id`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterGarmentAttachment {
    pub garment_id: String,
    pub relative_path: String,
    pub sha256: String,
    pub bytes: u64,
}

impl CharacterGarmentAttachment {
    /// Structural checks on the receipt fields (no filesystem access).
    pub fn validate(&self) -> Result<(), CharacterDocumentError> {
        if self.garment_id.is_empty()
            || self.garment_id.len() > MAX_GARMENT_ID_BYTES
            || !self
                .garment_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            return Err(garment_error(
                "garment id must be 1..=128 ASCII letters, digits, '.', '_' or '-'",
            ));
        }
        validate_portable_path(&self.relative_path)
            .map_err(|error| garment_error(error.to_string()))?;
        if !self.relative_path.to_ascii_lowercase().ends_with(".glb") {
            return Err(garment_error("garment sidecar path must end in .glb"));
        }
        if self.bytes < MIN_GLB_BYTES || self.bytes > MAX_CHARACTER_GARMENT_GLB_BYTES {
            return Err(garment_error("garment sidecar byte count is out of bounds"));
        }
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
        {
            return Err(garment_error(
                "garment sidecar sha256 must be lowercase hex",
            ));
        }
        Ok(())
    }
}

impl CharacterDocument {
    /// All validated garment attachments by `garment_id`, in deterministic
    /// key order.
    #[must_use]
    pub fn garment_attachments(&self) -> &BTreeMap<String, CharacterGarmentAttachment> {
        &self.garments
    }

    /// One garment attachment by id.
    #[must_use]
    pub fn garment_attachment(&self, garment_id: &str) -> Option<&CharacterGarmentAttachment> {
        self.garments.get(garment_id)
    }

    /// Validate a garment GLB sidecar under this document's folder and return
    /// its receipt without changing the document.
    ///
    /// Reads the sidecar bounded by
    /// [`MAX_CHARACTER_GARMENT_GLB_BYTES`], requires it to resolve under the
    /// document folder as a portable `.glb` path, pins its SHA-256 and byte
    /// count, and validates the GLB container plus its skinned triangle
    /// primitive. Nothing is written and the revision is unchanged.
    pub fn validated_garment_attachment(
        &self,
        document_file: &Path,
        garment_id: &str,
        garment_glb: &Path,
    ) -> Result<CharacterGarmentAttachment, CharacterDocumentError> {
        self.validate_in_memory()?;
        let document_file = document_path(document_file)?;
        let base = document_file
            .parent()
            .ok_or(CharacterDocumentError::DocumentPath)?;
        let path = garment_glb
            .canonicalize()
            .map_err(|error| garment_error(format!("garment sidecar: {error}")))?;
        if !path.starts_with(base) {
            return Err(garment_error(
                "garment sidecar must resolve under the document folder",
            ));
        }
        let relative = path
            .strip_prefix(base)
            .map_err(|_| garment_error("garment sidecar must be under the document folder"))?;
        let relative_path = relative
            .components()
            .map(|part| part.as_os_str().to_str())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| garment_error("garment sidecar path is not portable text"))?
            .join("/");
        let bytes = read_bounded(&path, MAX_CHARACTER_GARMENT_GLB_BYTES)?;
        validate_garment_glb(&bytes)?;
        let attachment = CharacterGarmentAttachment {
            garment_id: garment_id.to_string(),
            relative_path,
            sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64,
        };
        attachment.validate()?;
        Ok(attachment)
    }

    /// Re-verify a stored garment attachment's sidecar bytes against its
    /// receipt (path scope, exact SHA-256, byte count and GLB structure).
    pub fn verify_garment_attachment(
        &self,
        document_file: &Path,
        attachment: &CharacterGarmentAttachment,
    ) -> Result<(), CharacterDocumentError> {
        self.validate_in_memory()?;
        attachment.validate()?;
        let document_file = document_path(document_file)?;
        let base = document_file
            .parent()
            .ok_or(CharacterDocumentError::DocumentPath)?;
        let path = base
            .join(&attachment.relative_path)
            .canonicalize()
            .map_err(|error| {
                garment_error(format!(
                    "garment sidecar '{}': {error}",
                    attachment.relative_path
                ))
            })?;
        if !path.starts_with(base) {
            return Err(garment_error(
                "garment sidecar must resolve under the document folder",
            ));
        }
        let bytes = read_bounded(&path, attachment.bytes)?;
        if bytes.len() as u64 != attachment.bytes || sha256_hex(&bytes) != attachment.sha256 {
            return Err(garment_error(format!(
                "garment sidecar '{}' changed since attachment",
                attachment.relative_path
            )));
        }
        validate_garment_glb(&bytes)
    }

    /// Returns an in-memory snapshot with one garment attachment added or
    /// replaced by its `garment_id`.
    ///
    /// The receipt is structurally validated and the attachment count is
    /// bounded by [`MAX_CHARACTER_GARMENT_ATTACHMENTS`]. An identical receipt
    /// for the same id returns an unchanged snapshot; any change advances the
    /// document revision by one. No files are read or written here: build the
    /// receipt with [`Self::validated_garment_attachment`].
    pub fn with_revised_garment_attachment(
        &self,
        attachment: CharacterGarmentAttachment,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        attachment.validate()?;
        let mut revised = self.clone();
        if revised.garments.get(&attachment.garment_id) == Some(&attachment) {
            return Ok(revised);
        }
        if !revised.garments.contains_key(&attachment.garment_id)
            && revised.garments.len() >= MAX_CHARACTER_GARMENT_ATTACHMENTS
        {
            return Err(garment_error("too many garment attachments"));
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised
            .garments
            .insert(attachment.garment_id.clone(), attachment);
        Ok(revised)
    }

    /// Returns an in-memory snapshot with the named garment attachment removed.
    ///
    /// A missing `garment_id` is an error (never a silent no-op); success
    /// advances the document revision by one.
    pub fn with_removed_garment_attachment(
        &self,
        garment_id: &str,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        if !self.garments.contains_key(garment_id) {
            return Err(garment_error(format!(
                "garment '{garment_id}' is not attached"
            )));
        }
        let mut revised = self.clone();
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.garments.remove(garment_id);
        Ok(revised)
    }
}

pub(super) fn validate_garment_map(
    garments: &BTreeMap<String, CharacterGarmentAttachment>,
) -> Result<(), CharacterDocumentError> {
    if garments.len() > MAX_CHARACTER_GARMENT_ATTACHMENTS {
        return Err(garment_error("too many garment attachments"));
    }
    for (key, attachment) in garments {
        if attachment.garment_id != *key {
            return Err(garment_error(format!(
                "garment map key '{key}' does not match garment_id '{}'",
                attachment.garment_id
            )));
        }
        attachment.validate()?;
    }
    Ok(())
}

fn garment_error(error: impl std::fmt::Display) -> CharacterDocumentError {
    CharacterDocumentError::Garment(error.to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, CharacterDocumentError> {
    if !fs::metadata(path)?.is_file() {
        return Err(garment_error("expected a regular garment sidecar file"));
    }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(garment_error("garment sidecar exceeds its byte limit"));
    }
    Ok(bytes)
}

fn validate_garment_glb(bytes: &[u8]) -> Result<(), CharacterDocumentError> {
    if bytes.len() < MIN_GLB_BYTES as usize || bytes.len() as u64 > MAX_CHARACTER_GARMENT_GLB_BYTES
    {
        return Err(garment_error("garment GLB is outside its byte bounds"));
    }
    if &bytes[..4] != b"glTF" {
        return Err(garment_error("garment GLB has no glTF magic"));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let declared = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    if version != 2
        || declared != bytes.len()
        || &bytes[16..20] != b"JSON"
        || json_len == 0
        || json_len % 4 != 0
        || 20 + json_len > bytes.len()
    {
        return Err(garment_error("invalid garment GLB container"));
    }
    let json: Value = serde_json::from_slice(&bytes[20..20 + json_len])
        .map_err(|error| garment_error(format!("garment GLB JSON: {error}")))?;

    // Walk the remaining chunks; the sidecar must include exactly one BIN
    // chunk and no trailing junk.
    let mut bin_length: Option<usize> = None;
    let mut position = 20 + json_len;
    while position < bytes.len() {
        if position + 8 > bytes.len() {
            return Err(garment_error("truncated garment GLB chunk header"));
        }
        let length = u32::from_le_bytes(bytes[position..position + 4].try_into().unwrap()) as usize;
        if length % 4 != 0 || position + 8 + length > bytes.len() {
            return Err(garment_error("invalid garment GLB chunk length"));
        }
        if &bytes[position + 4..position + 8] == b"BIN\0" {
            if bin_length.is_some() {
                return Err(garment_error("garment GLB has more than one BIN chunk"));
            }
            bin_length = Some(length);
        }
        position += 8 + length;
    }
    let Some(bin_length) = bin_length else {
        return Err(garment_error("garment GLB has no embedded BIN chunk"));
    };

    if json["asset"]["version"].as_str() != Some("2.0") {
        return Err(garment_error("garment GLB asset.version must be 2.0"));
    }
    if json["images"].as_array().is_some_and(|images| {
        images.iter().any(|image| {
            image
                .get("uri")
                .is_some_and(|uri| !uri.as_str().is_some_and(|uri| uri.starts_with("data:")))
        })
    }) {
        return Err(garment_error(
            "garment GLB must be self-contained (no external image URIs)",
        ));
    }
    let Some(buffers) = json["buffers"].as_array() else {
        return Err(garment_error("garment GLB has no buffers"));
    };
    if buffers.len() != 1 {
        return Err(garment_error(
            "garment GLB must have exactly one embedded buffer",
        ));
    }
    if buffers[0].get("uri").is_some() {
        return Err(garment_error("garment GLB buffer must not use a URI"));
    }
    let Some(buffer_bytes) = buffers[0]["byteLength"].as_u64() else {
        return Err(garment_error("garment GLB buffer has no byteLength"));
    };
    if buffer_bytes == 0 || buffer_bytes as usize > bin_length {
        return Err(garment_error(
            "garment GLB buffer byteLength does not fit its BIN chunk",
        ));
    }

    let Some(skins) = json["skins"].as_array() else {
        return Err(garment_error("garment GLB has no skins"));
    };
    if skins.is_empty()
        || skins.iter().any(|skin| {
            skin["joints"]
                .as_array()
                .is_none_or(|joints| joints.is_empty())
        })
    {
        return Err(garment_error(
            "garment GLB must carry at least one non-empty skin",
        ));
    }
    let Some(accessors) = json["accessors"].as_array() else {
        return Err(garment_error("garment GLB has no accessors"));
    };
    let mut found_skinned_triangle = false;
    if let Some(meshes) = json["meshes"].as_array() {
        'meshes: for mesh in meshes {
            let Some(primitives) = mesh["primitives"].as_array() else {
                continue;
            };
            for primitive in primitives {
                if primitive.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                    continue;
                }
                let Some(attributes) = primitive.get("attributes") else {
                    continue;
                };
                let Some(position) = attributes["POSITION"].as_u64() else {
                    continue;
                };
                let Some(joints) = attributes["JOINTS_0"].as_u64() else {
                    continue;
                };
                let Some(weights) = attributes["WEIGHTS_0"].as_u64() else {
                    continue;
                };
                let Some(indices) = primitive["indices"].as_u64() else {
                    continue;
                };
                let mut vertex_count = 0;
                for (kind, index) in [
                    ("POSITION", position),
                    ("JOINTS_0", joints),
                    ("WEIGHTS_0", weights),
                    ("indices", indices),
                ] {
                    let Some(accessor) = accessors.get(index as usize) else {
                        return Err(garment_error(format!(
                            "garment {kind} accessor {index} is out of range"
                        )));
                    };
                    let Some(count) = accessor["count"].as_u64().filter(|count| *count > 0) else {
                        return Err(garment_error(format!(
                            "garment {kind} accessor has no vertices"
                        )));
                    };
                    if kind != "indices" {
                        if kind == "POSITION" {
                            vertex_count = count;
                        } else if count != vertex_count {
                            return Err(garment_error(
                                "garment skin attribute accessor counts differ",
                            ));
                        }
                    }
                }
                if accessors[position as usize]["type"].as_str() != Some("VEC3")
                    || accessors[joints as usize]["type"].as_str() != Some("VEC4")
                    || accessors[weights as usize]["type"].as_str() != Some("VEC4")
                {
                    return Err(garment_error(
                        "garment skin attribute accessor types are invalid",
                    ));
                }
                found_skinned_triangle = true;
                break 'meshes;
            }
        }
    }
    if !found_skinned_triangle {
        return Err(garment_error(
            "garment GLB must contain a skinned triangle primitive with POSITION, JOINTS_0, WEIGHTS_0 and indices",
        ));
    }
    Ok(())
}
