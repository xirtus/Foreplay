// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

use foreplay_persona::authored_groom::{
    AuthoredGroom, MAX_GROOM_BINDING_BYTES, MAX_GROOM_CURVE_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    CharacterDocument, CharacterDocumentError, CharacterSourceProvenance, document_path,
    validate_portable_path,
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GroomReceipt {
    binding: Payload,
    curves: Payload,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    relative_path: String,
    sha256: String,
    bytes: u64,
}

impl CharacterDocument {
    /// Create a new revision chain with an immutable, authored groom. All three
    /// assets must be located under the document's directory before publishing.
    pub fn create_with_authored_groom(
        path: &Path,
        source: &Path,
        provenance: CharacterSourceProvenance,
        binding: &Path,
        curves: &Path,
    ) -> Result<Self, CharacterDocumentError> {
        Self::create_internal(
            path,
            source,
            provenance,
            None,
            BTreeMap::new(),
            Some((binding, curves)),
        )
    }

    /// Verify the exact sidecar bytes that will be used for rendering.
    pub fn verified_authored_groom(
        &self,
        path: &Path,
        source: &[u8],
    ) -> Result<Option<AuthoredGroom>, CharacterDocumentError> {
        if self.authored_groom.is_none() {
            return Ok(None);
        }
        if source.len() as u64 != self.source.bytes || digest(source) != self.source.sha256 {
            return Err(CharacterDocumentError::SourceChanged);
        }
        let path = document_path(path)?;
        self.read_groom_for_verified_source(&path, source)
    }

    pub(super) fn read_groom_for_verified_source(
        &self,
        path: &Path,
        source: &[u8],
    ) -> Result<Option<AuthoredGroom>, CharacterDocumentError> {
        let Some(receipt) = &self.authored_groom else {
            return Ok(None);
        };
        let base = path.parent().ok_or(CharacterDocumentError::DocumentPath)?;
        let [binding, curves] = receipt.read(base)?;
        let groom = AuthoredGroom::from_bytes(source, &binding, &curves).map_err(groom_error)?;
        Ok(Some(groom))
    }

    pub(super) fn verify_scene_groom(
        &self,
        document_path: &Path,
    ) -> Result<(), CharacterDocumentError> {
        if let Some(receipt) = &self.authored_groom {
            let base = document_path
                .parent()
                .ok_or(CharacterDocumentError::DocumentPath)?;
            receipt.binding.verify(base)?;
            receipt.curves.verify(base)?;
        }
        Ok(())
    }
}

impl GroomReceipt {
    pub(super) fn new(
        base: &Path,
        source: &Path,
        expected_digest: &str,
        expected_bytes: u64,
        binding: &Path,
        curves: &Path,
    ) -> Result<Self, CharacterDocumentError> {
        let (binding, binding_bytes) = Payload::create(base, binding, MAX_GROOM_BINDING_BYTES)?;
        let (curves, curve_bytes) = Payload::create(base, curves, MAX_GROOM_CURVE_BYTES)?;
        let source = read_bounded(source, expected_bytes)?;
        if source.len() as u64 != expected_bytes || digest(&source) != expected_digest {
            return Err(CharacterDocumentError::SourceChanged);
        }
        AuthoredGroom::from_bytes(&source, &binding_bytes, &curve_bytes).map_err(groom_error)?;
        let receipt = Self { binding, curves };
        receipt.validate()?;
        Ok(receipt)
    }

    pub(super) fn validate(&self) -> Result<(), CharacterDocumentError> {
        self.binding.validate("pgbind", MAX_GROOM_BINDING_BYTES)?;
        self.curves.validate("pgdraw", MAX_GROOM_CURVE_BYTES)
    }

    fn read(&self, base: &Path) -> Result<[Vec<u8>; 2], CharacterDocumentError> {
        self.validate()?;
        Ok([self.binding.read(base)?, self.curves.read(base)?])
    }

    pub(super) fn copy_to(&self, base: &Path, target: &Path) -> Result<(), CharacterDocumentError> {
        let bytes = self.read(base)?;
        for (payload, bytes) in [&self.binding, &self.curves].into_iter().zip(bytes) {
            let target = target.join(&payload.relative_path);
            fs::create_dir_all(
                target
                    .parent()
                    .ok_or(CharacterDocumentError::DocumentPath)?,
            )?;
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(target)?
                .write_all(&bytes)?;
        }
        Ok(())
    }
}

impl Payload {
    fn create(
        base: &Path,
        path: &Path,
        limit: u64,
    ) -> Result<(Self, Vec<u8>), CharacterDocumentError> {
        let path = path.canonicalize()?;
        let relative = path
            .strip_prefix(base)
            .map_err(|_| groom_error("sidecars must be under the document folder"))?;
        let relative_path = relative
            .components()
            .map(|part| part.as_os_str().to_str())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| groom_error("sidecar path is not portable text"))?
            .join("/");
        validate_portable_path(&relative_path)?;
        let bytes = read_bounded(&path, limit)?;
        let receipt = Self {
            relative_path,
            sha256: digest(&bytes),
            bytes: bytes.len() as u64,
        };
        Ok((receipt, bytes))
    }

    fn validate(&self, extension: &str, limit: u64) -> Result<(), CharacterDocumentError> {
        validate_portable_path(&self.relative_path)?;
        if self.bytes == 0
            || self.bytes > limit
            || self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
            || Path::new(&self.relative_path)
                .extension()
                .is_none_or(|actual| !actual.eq_ignore_ascii_case(extension))
        {
            return Err(groom_error("invalid sidecar receipt"));
        }
        Ok(())
    }

    fn source_path(&self, base: &Path) -> Result<PathBuf, CharacterDocumentError> {
        let path = base
            .join(&self.relative_path)
            .canonicalize()
            .map_err(|error| groom_error(format!("sidecar '{}': {error}", self.relative_path)))?;
        if !path.starts_with(base) {
            return Err(groom_error(
                "sidecar must resolve under the document folder",
            ));
        }
        Ok(path)
    }

    fn read(&self, base: &Path) -> Result<Vec<u8>, CharacterDocumentError> {
        let path = self.source_path(base)?;
        let bytes = read_bounded(&path, self.bytes)?;
        if bytes.len() as u64 != self.bytes || digest(&bytes) != self.sha256 {
            return Err(self.changed());
        }
        Ok(bytes)
    }

    fn verify(&self, base: &Path) -> Result<(), CharacterDocumentError> {
        let file = File::open(self.source_path(base)?)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() != self.bytes {
            return Err(self.changed());
        }
        let mut hash = Sha256::new();
        let bytes = std::io::copy(&mut file.take(self.bytes + 1), &mut hash)?;
        if bytes != self.bytes || format!("{:x}", hash.finalize()) != self.sha256 {
            return Err(self.changed());
        }
        Ok(())
    }

    fn changed(&self) -> CharacterDocumentError {
        groom_error(format!(
            "sidecar '{}' changed since publication",
            self.relative_path
        ))
    }
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, CharacterDocumentError> {
    if !fs::metadata(path)?.is_file() {
        return Err(groom_error("expected a regular file"));
    }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(groom_error("asset exceeds its pinned byte limit"));
    }
    Ok(bytes)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn groom_error(error: impl std::fmt::Display) -> CharacterDocumentError {
    CharacterDocumentError::Groom(error.to_string())
}
