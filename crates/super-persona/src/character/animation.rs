// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Validated source-GLB animation clip attachments on a character document.
//!
//! A receipt pins one named glTF animation clip of the document's source GLB:
//! the source GLB SHA-256/byte count, the canonical clip-definition digest,
//! and its channel/sampler counts. Validation reads the source GLB, verifies
//! its receipt, finds exactly one animation with the requested name, checks
//! the channel/sampler/accessor structure, and derives the receipt. No
//! animation editor or keyframe playback is added here.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    CharacterDocument, CharacterDocumentError, CharacterSource, document_path, glb_preamble,
};

/// Upper bound on stored animation clip receipts per document.
pub const MAX_CHARACTER_ANIMATION_CLIPS: usize = 64;
const MAX_CLIP_NAME_BYTES: usize = 256;

/// One validated named animation clip of the document's source GLB.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterAnimationClip {
    /// Exact glTF `animation.name` in the source GLB.
    pub clip_name: String,
    /// SHA-256 of the complete source GLB bytes the clip was validated from.
    pub source_sha256: String,
    /// Byte count of that source GLB.
    pub source_bytes: u64,
    /// SHA-256 of the compact JSON of the selected glTF `animation` object
    /// (name, channels, samplers). This pins the clip definition metadata; the
    /// source GLB digest pins the complete source bytes including the
    /// keyframe accessor data.
    pub clip_sha256: String,
    /// Number of glTF animation channels in the clip.
    pub channels: u32,
    /// Number of glTF animation samplers in the clip.
    pub samplers: u32,
}

impl CharacterAnimationClip {
    /// Structural checks on the receipt fields (no filesystem access).
    pub fn validate(&self) -> Result<(), CharacterDocumentError> {
        if self.clip_name.trim().is_empty()
            || self.clip_name.len() > MAX_CLIP_NAME_BYTES
            || self.clip_name.chars().any(char::is_control)
        {
            return Err(animation_error(
                "animation clip name must be non-empty, at most 256 bytes and without control characters",
            ));
        }
        if !is_sha256(&self.source_sha256) || !is_sha256(&self.clip_sha256) {
            return Err(animation_error(
                "animation clip hashes must be lowercase hex",
            ));
        }
        if self.source_bytes == 0 {
            return Err(animation_error("animation clip source byte count is zero"));
        }
        if self.channels == 0 || self.samplers == 0 {
            return Err(animation_error(
                "animation clip must have at least one channel and one sampler",
            ));
        }
        Ok(())
    }

    pub(super) fn verify_source(
        &self,
        source: &CharacterSource,
    ) -> Result<(), CharacterDocumentError> {
        if self.source_sha256 != source.sha256 || self.source_bytes != source.bytes {
            return Err(CharacterDocumentError::SourceChanged);
        }
        Ok(())
    }
}

impl CharacterDocument {
    /// All validated animation clip attachments by clip name, in deterministic
    /// key order.
    #[must_use]
    pub fn animation_clips(&self) -> &BTreeMap<String, CharacterAnimationClip> {
        &self.animations
    }

    /// One animation clip attachment by its exact source clip name.
    #[must_use]
    pub fn animation_clip(&self, clip_name: &str) -> Option<&CharacterAnimationClip> {
        self.animations.get(clip_name)
    }

    /// Validate a named glTF animation clip of this document's source GLB and
    /// return its receipt without changing the document.
    ///
    /// Reads the source GLB, verifies its byte count and SHA-256 against the
    /// document's source receipt, requires exactly one animation whose `name`
    /// equals `clip_name`, and validates the clip's channels (`sampler` index,
    /// `target.node`, `target.path` in translation/rotation/scale/weights),
    /// samplers (`input`/`output` accessor indices, interpolation mode) and
    /// referenced accessors (must exist with `count > 0`). The returned
    /// receipt pins the source digest, the compact-JSON digest of the selected
    /// `animation` object and the channel/sampler counts.
    pub fn validated_animation_clip(
        &self,
        document_file: &Path,
        clip_name: &str,
    ) -> Result<CharacterAnimationClip, CharacterDocumentError> {
        self.validate_in_memory()?;
        let document_file = document_path(document_file)?;
        let source_path = self.source_path(&document_file)?;
        let source_bytes = read_source(&source_path, self.source.bytes)?;
        if source_bytes.len() as u64 != self.source.bytes
            || sha256_hex(&source_bytes) != self.source.sha256
        {
            return Err(CharacterDocumentError::SourceChanged);
        }
        let mut cursor = Cursor::new(source_bytes.as_slice());
        let (_header, json) = glb_preamble(&mut cursor, self.source.bytes)?;
        let info: Value = serde_json::from_slice(&json).map_err(|error| {
            animation_error(format!("source GLB JSON for animation clip: {error}"))
        })?;
        let clip = clip_receipt(&info, clip_name, &self.source)?;
        clip.validate()?;
        Ok(clip)
    }

    /// Re-verify a stored animation clip attachment against the current source
    /// GLB bytes and clip definition (source digest, clip name, structure,
    /// clip digest and channel/sampler counts).
    pub fn verify_animation_clip(
        &self,
        document_file: &Path,
        clip: &CharacterAnimationClip,
    ) -> Result<(), CharacterDocumentError> {
        self.validate_in_memory()?;
        clip.validate()?;
        let derived = self.validated_animation_clip(document_file, &clip.clip_name)?;
        if derived != *clip {
            return Err(animation_error(
                "animation clip receipt does not match the source GLB",
            ));
        }
        Ok(())
    }

    /// Returns an in-memory snapshot with one animation clip added or
    /// replaced by its `clip_name`.
    ///
    /// Validates the receipt structure, its source digest/byte binding against
    /// this document's source, and the clip-count bound. An identical receipt
    /// returns an unchanged snapshot; a change advances the document revision
    /// by one. No source file is read here: build the receipt with
    /// [`Self::validated_animation_clip`].
    pub fn with_revised_animation_clip(
        &self,
        clip: CharacterAnimationClip,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        clip.validate()?;
        clip.verify_source(&self.source)?;
        let mut revised = self.clone();
        if revised.animations.get(&clip.clip_name) == Some(&clip) {
            return Ok(revised);
        }
        if !revised.animations.contains_key(&clip.clip_name)
            && revised.animations.len() >= MAX_CHARACTER_ANIMATION_CLIPS
        {
            return Err(animation_error("too many animation clip attachments"));
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.animations.insert(clip.clip_name.clone(), clip);
        Ok(revised)
    }

    /// Returns an in-memory snapshot with the named animation clip removed.
    ///
    /// A missing `clip_name` is an error (never a silent no-op); success
    /// advances the document revision by one.
    pub fn with_removed_animation_clip(
        &self,
        clip_name: &str,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        if !self.animations.contains_key(clip_name) {
            return Err(animation_error(format!(
                "animation clip '{clip_name}' is not attached"
            )));
        }
        let mut revised = self.clone();
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.animations.remove(clip_name);
        Ok(revised)
    }
}

pub(super) fn validate_animation_map(
    animations: &BTreeMap<String, CharacterAnimationClip>,
    source: &CharacterSource,
) -> Result<(), CharacterDocumentError> {
    if animations.len() > MAX_CHARACTER_ANIMATION_CLIPS {
        return Err(animation_error("too many animation clip attachments"));
    }
    for (key, clip) in animations {
        if clip.clip_name != *key {
            return Err(animation_error(format!(
                "animation map key '{key}' does not match clip_name '{}'",
                clip.clip_name
            )));
        }
        clip.validate()?;
        clip.verify_source(source)?;
    }
    Ok(())
}

fn clip_receipt(
    info: &Value,
    clip_name: &str,
    source: &CharacterSource,
) -> Result<CharacterAnimationClip, CharacterDocumentError> {
    let Some(animations) = info["animations"].as_array() else {
        return Err(animation_error("source GLB has no animations"));
    };
    let mut matching = animations
        .iter()
        .filter(|animation| animation["name"].as_str() == Some(clip_name));
    let Some(animation) = matching.next() else {
        return Err(animation_error(format!(
            "source GLB has no animation named '{clip_name}'"
        )));
    };
    if matching.next().is_some() {
        return Err(animation_error(format!(
            "source GLB animation name '{clip_name}' is ambiguous"
        )));
    }
    let Some(accessors) = info["accessors"].as_array() else {
        return Err(animation_error("source GLB has no accessors"));
    };
    let Some(channels) = animation["channels"].as_array() else {
        return Err(animation_error("animation has no channels"));
    };
    let Some(samplers) = animation["samplers"].as_array() else {
        return Err(animation_error("animation has no samplers"));
    };
    if channels.is_empty() || samplers.is_empty() {
        return Err(animation_error(
            "animation must have at least one channel and one sampler",
        ));
    }
    for channel in channels {
        let Some(sampler) = channel["sampler"].as_u64() else {
            return Err(animation_error("animation channel has no sampler index"));
        };
        if sampler as usize >= samplers.len() {
            return Err(animation_error(
                "animation channel sampler index is out of range",
            ));
        }
        let Some(node) = channel["target"]["node"].as_u64() else {
            return Err(animation_error("animation channel has no target node"));
        };
        let Some(path) = channel["target"]["path"].as_str() else {
            return Err(animation_error("animation channel has no target path"));
        };
        if node > u32::MAX as u64
            || !matches!(path, "translation" | "rotation" | "scale" | "weights")
        {
            return Err(animation_error("animation channel target is invalid"));
        }
    }
    for sampler in samplers {
        for field in ["input", "output"] {
            let Some(index) = sampler[field].as_u64() else {
                return Err(animation_error(format!(
                    "animation sampler has no {field} accessor"
                )));
            };
            let Some(accessor) = accessors.get(index as usize) else {
                return Err(animation_error(format!(
                    "animation sampler {field} accessor {index} is out of range"
                )));
            };
            if accessor["count"].as_u64().is_none_or(|count| count == 0) {
                return Err(animation_error(format!(
                    "animation sampler {field} accessor has no samples"
                )));
            }
        }
        if let Some(interpolation) = sampler.get("interpolation").and_then(Value::as_str)
            && !matches!(interpolation, "LINEAR" | "STEP" | "CUBICSPLINE")
        {
            return Err(animation_error(
                "animation sampler interpolation mode is invalid",
            ));
        }
    }
    let clip_bytes = serde_json::to_vec(animation)
        .map_err(|error| animation_error(format!("animation clip JSON: {error}")))?;
    Ok(CharacterAnimationClip {
        clip_name: clip_name.to_string(),
        source_sha256: source.sha256.clone(),
        source_bytes: source.bytes,
        clip_sha256: sha256_hex(&clip_bytes),
        channels: u32::try_from(channels.len())
            .map_err(|_| animation_error("animation has too many channels"))?,
        samplers: u32::try_from(samplers.len())
            .map_err(|_| animation_error("animation has too many samplers"))?,
    })
}

fn animation_error(error: impl std::fmt::Display) -> CharacterDocumentError {
    CharacterDocumentError::Animation(error.to_string())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_source(path: &Path, expected: u64) -> Result<Vec<u8>, CharacterDocumentError> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(CharacterDocumentError::from)?
        .take(expected.saturating_add(1))
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}
