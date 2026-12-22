// SPDX-License-Identifier: MPL-2.0

//! Bounded sampled-control interchange shared by Persona authoring and Player.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::character::validate_portable_path;

const MAX_TAKE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_FRAMES: usize = 10_000;

/// An absolute sampled control track using the Houdini and GNM envelope.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ControlTake {
    schema: String,
    pub fps: f64,
    pub first_frame: i32,
    pub samples: Vec<BTreeMap<String, f32>>,
}

impl ControlTake {
    /// Read a user-selected take outside a portable scene.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&Self::read_bytes(path)?)
    }

    /// Read the exact bytes of a regular take file for validation or publication.
    pub fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
        let metadata = fs::metadata(path).map_err(|error| format!("Open Persona take: {error}"))?;
        if !metadata.is_file() {
            return Err("Persona take source must be a regular file.".into());
        }
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|file| file.take(MAX_TAKE_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|error| format!("Read Persona take: {error}"))?;
        if bytes.len() as u64 > MAX_TAKE_BYTES {
            return Err("Persona take exceeds 32 MiB.".into());
        }
        Ok(bytes)
    }

    /// Lowercase scene receipt for exact take bytes.
    pub fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// Verify, parse and validate the exact bytes pinned by a scene or export.
    pub fn from_verified_bytes(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        if bytes.len() as u64 > MAX_TAKE_BYTES {
            return Err("Persona take exceeds 32 MiB.".into());
        }
        if sha256.len() != 64
            || !sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        {
            return Err("Persona take requires a lowercase SHA-256 digest.".into());
        }
        if Self::sha256(bytes) != sha256 {
            return Err("Persona take SHA-256 does not match the scene.".into());
        }
        Self::from_bytes(bytes)
    }

    /// Resolve a scene-relative take file, rejecting path and symlink escapes.
    pub fn resolve_scene_reference(
        scene_path: &Path,
        relative: &str,
        sha256: &str,
    ) -> Result<(Self, PathBuf), String> {
        validate_portable_path(relative)
            .map_err(|_| "Persona take must use a scene-relative path.")?;
        let root = scene_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|error| format!("Resolve Persona scene folder: {error}"))?;
        let source = root
            .join(relative)
            .canonicalize()
            .map_err(|error| format!("Resolve Persona take: {error}"))?;
        if !source.starts_with(&root) {
            return Err("Persona take must stay inside the scene folder.".into());
        }
        Ok((
            Self::from_verified_bytes(&Self::read_bytes(&source)?, sha256)?,
            source,
        ))
    }

    /// Parse a take from local bytes before selecting it for playback.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() as u64 > MAX_TAKE_BYTES {
            return Err("Persona take exceeds 32 MiB.".into());
        }
        let take: Self =
            serde_json::from_slice(bytes).map_err(|error| format!("Read Persona take: {error}"))?;
        take.validate()?;
        Ok(take)
    }

    /// Encode authoring changes with the same constraints as imported takes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let bytes =
            serde_json::to_vec(self).map_err(|error| format!("Write Persona take: {error}"))?;
        if bytes.len() as u64 > MAX_TAKE_BYTES {
            return Err("Persona take exceeds 32 MiB.".into());
        }
        Ok(bytes)
    }

    fn validate(&self) -> Result<(), String> {
        if self.schema != "persona.houdini.control-take/1" {
            return Err("Unsupported Persona control take version.".into());
        }
        if !(0.01..=1000.0).contains(&self.fps)
            || !(1..=MAX_FRAMES).contains(&self.samples.len())
            || self
                .first_frame
                .checked_add(self.samples.len() as i32 - 1)
                .is_none()
        {
            return Err("The take has an invalid frame rate or frame range.".into());
        }
        let first = &self.samples[0];
        if !(1..=64).contains(&first.len())
            || self.samples.iter().any(|sample| {
                sample.keys().ne(first.keys()) || sample.values().any(|value| !value.is_finite())
            })
        {
            return Err("Every frame must use the same 1–64 finite control values.".into());
        }
        Ok(())
    }

    /// Select the same held frame used by the authoring preview.
    pub fn frame_at(&self, elapsed: f64) -> usize {
        ((elapsed.max(0.0) * self.fps).floor() as usize).min(self.samples.len() - 1)
    }

    /// The scene clock starts at the first saved sample, independent of its label.
    pub fn sample_at(&self, elapsed: f64, looping: bool) -> &BTreeMap<String, f32> {
        if looping {
            let frame = (elapsed.max(0.0) * self.fps).floor();
            let index = frame.rem_euclid(self.samples.len() as f64) as usize;
            &self.samples[index]
        } else {
            &self.samples[self.frame_at(elapsed)]
        }
    }
}
