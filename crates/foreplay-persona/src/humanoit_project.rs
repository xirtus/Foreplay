// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Source-preserving interchange for local Humanoit project bundles.
//!
//! The archive layout follows Humanoit revision 29ef3b4d, src/app/storage.js
//! and src/platform/project-file.js. Serialized recipes and their embedded
//! attachments stay independent of Persona's native controls and topology.

use std::{
    collections::BTreeMap,
    io::{Cursor, Read, Seek, SeekFrom, Write},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use serde_json::{
    Value,
    value::{RawValue, to_raw_value},
};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zip::{CompressionMethod, ZipArchive, ZipWriter, result::ZipError, write::SimpleFileOptions};

use crate::dna_interchange::DnaInterchangeIndex;

#[path = "humanoit_recipe.rs"]
mod recipe;
pub use recipe::{
    HumanoitBodyControl, HumanoitFaceControl, HumanoitGroomPreset, HumanoitHairEdits,
    HumanoitNeckFitEdits, HumanoitRecipeEdits,
};

const PROJECT_LIMIT: u64 = 2_700_000;
const ARCHIVE_LIMIT: u64 = 256_000_000;
const UNPACKED_LIMIT: u64 = 350_000_000;
const MAX_ENTRIES: usize = 256;

#[derive(Debug, Error)]
pub enum HumanoitProjectError {
    #[error("Humanoit project I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("Humanoit ZIP: {0}")]
    Zip(#[from] ZipError),
    #[error("invalid Humanoit JSON in {member}: {source}")]
    Json {
        member: String,
        source: serde_json::Error,
    },
    #[error("invalid Humanoit project: {0}")]
    Invalid(String),
    #[error("Humanoit member '{0}' exceeds its size limit")]
    Size(String),
    #[error("Humanoit member '{0}' does not match its recorded SHA-256 digest")]
    Digest(String),
    #[error("Humanoit member '{0}' is missing")]
    Missing(String),
}

/// Verified format family of an embedded source, independent of its label.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HumanoitAttachmentKind {
    Glb,
    Dna { version: [u16; 2] },
    Other,
}

#[derive(Clone, Debug)]
pub struct HumanoitAttachment {
    pub id: String,
    pub name: String,
    pub kind: HumanoitAttachmentKind,
    content: Arc<[u8]>,
}

impl HumanoitAttachment {
    /// Original bytes, verified against the attachment identifier in the project.
    pub fn bytes(&self) -> &[u8] {
        &self.content
    }
}

/// Document snapshot and embedded sources. A project with separate face and
/// body attachments still requires Humanoit's fitted-model export to reproduce
/// the exact assembled appearance.
#[derive(Debug)]
pub struct HumanoitProject {
    /// Authored project JSON, including unknown fields and original presets.
    pub document: Value,
    /// Map by the slot recorded in the project, for example `face` or `referenceFront`.
    pub attachments: BTreeMap<String, HumanoitAttachment>,
    pub wardrobe: Option<Value>,
    pub faces: Option<Value>,
    pub lips: Option<Value>,
    pub thumbnail: Option<Vec<u8>>,
}

#[derive(Deserialize)]
struct AttachmentRecord {
    id: String,
    name: String,
}

impl HumanoitProject {
    /// Write a derivative with replacement semantic expression values.
    /// Every other project field and ZIP member retains its original content.
    pub fn rewrite_expression(
        source: &[u8],
        edits: &BTreeMap<String, f32>,
    ) -> Result<Vec<u8>, HumanoitProjectError> {
        Self::rewrite_document(source, edits.is_empty(), |bytes| {
            rewrite_expression_document(bytes, edits)
        })
    }

    /// Applies explicitly supported rig recipe fields to a source-preserving copy.
    pub fn rewrite_recipe(
        source: &[u8],
        edits: &HumanoitRecipeEdits,
    ) -> Result<Vec<u8>, HumanoitProjectError> {
        Self::rewrite_document(source, edits == &HumanoitRecipeEdits::default(), |bytes| {
            recipe::rewrite(bytes, edits)
        })
    }

    fn rewrite_document(
        source: &[u8],
        unchanged: bool,
        update: impl FnOnce(&[u8]) -> Result<Vec<u8>, HumanoitProjectError>,
    ) -> Result<Vec<u8>, HumanoitProjectError> {
        Self::read(Cursor::new(source))?;
        if unchanged {
            return Ok(source.to_vec());
        }
        if !source.starts_with(b"PK") {
            let document = update(source)?;
            Self::read(Cursor::new(&document))?;
            return Ok(document);
        }
        let mut archive = ZipArchive::new(Cursor::new(source))?;
        let document = update(&read_member(&mut archive, "project.json")?)?;
        let mut output = ZipWriter::new(Cursor::new(Vec::new()));
        for index in 0..archive.len() {
            let entry = archive.by_index_raw(index)?;
            if entry.name()? == "project.json" {
                output.start_file("project.json", SimpleFileOptions::default())?;
                output.write_all(&document)?;
            } else {
                output.raw_copy_file(entry)?;
            }
        }
        let output = output.finish()?.into_inner();
        Self::read(Cursor::new(&output))?;
        Ok(output)
    }

    /// Opens a ZIP project or a legacy standalone JSON recipe. Reads only the
    /// supplied stream, with a bounded expansion budget and no file extraction.
    pub fn read(mut reader: impl Read + Seek) -> Result<Self, HumanoitProjectError> {
        let len = reader.seek(SeekFrom::End(0))?;
        if len > ARCHIVE_LIMIT {
            return Err(HumanoitProjectError::Size("archive".into()));
        }
        reader.rewind()?;
        let mut magic = [0; 2];
        reader.read_exact(&mut magic)?;
        reader.rewind()?;
        if magic != *b"PK" {
            return Self::read_legacy(reader, len);
        }

        let mut archive = ZipArchive::new(reader)?;
        if archive.len() > MAX_ENTRIES || archive.offset() != 0 {
            return Err(HumanoitProjectError::Invalid(
                "unexpected archive layout".into(),
            ));
        }
        archive.validate_header_consistency()?;
        let mut uncompressed = 0;
        for index in 0..archive.len() {
            let entry = archive.by_index_data(index)?;
            let name = entry.name()?;
            let limit = member_limit(&name).ok_or_else(|| {
                HumanoitProjectError::Invalid(format!("unexpected archive member '{name}'"))
            })?;
            if !entry.is_file()
                || entry.encrypted()
                || !matches!(
                    entry.compression(),
                    CompressionMethod::Stored | CompressionMethod::Deflated
                )
            {
                return Err(HumanoitProjectError::Invalid(format!(
                    "unsupported archive member '{name}'"
                )));
            }
            if entry.size() > limit {
                return Err(HumanoitProjectError::Size(name.into_owned()));
            }
            uncompressed += entry.size();
            if uncompressed > UNPACKED_LIMIT {
                return Err(HumanoitProjectError::Size("unpacked archive".into()));
            }
        }

        let document = parse_document(&read_member(&mut archive, "project.json")?)?;
        let wardrobe = read_sidecar(
            &mut archive,
            &document,
            "wardrobe",
            "wardrobeHash",
            "wardrobe.json",
        )?;
        let faces = read_sidecar(
            &mut archive,
            &document,
            "faceLibrary",
            "faceLibraryHash",
            "faces.json",
        )?;
        let lips = read_sidecar(
            &mut archive,
            &document,
            "lipLibrary",
            "lipLibraryHash",
            "lips.json",
        )?;
        let thumbnail = if archive.index_for_name("thumbnail.jpg").is_some() {
            let bytes = read_member(&mut archive, "thumbnail.jpg")?;
            if !bytes.starts_with(&[0xff, 0xd8]) {
                return Err(HumanoitProjectError::Invalid(
                    "thumbnail is not a JPEG".into(),
                ));
            }
            Some(bytes)
        } else {
            None
        };

        let mut attachments = BTreeMap::new();
        let mut resolved = BTreeMap::<String, (HumanoitAttachmentKind, Arc<[u8]>)>::new();
        for (slot, record) in attachment_records(&document)? {
            if !is_digest(&record.id) || record.name.trim().is_empty() || record.name.contains('\0')
            {
                return Err(HumanoitProjectError::Invalid(format!(
                    "invalid attachment record for '{slot}'"
                )));
            }
            if !resolved.contains_key(&record.id) {
                let name = format!("assets/{}", record.id);
                let bytes = read_member(&mut archive, &name)?;
                verify_digest(&name, &bytes, &record.id)?;
                let kind = identify_attachment(&name, &bytes)?;
                resolved.insert(record.id.clone(), (kind, bytes.into()));
            }
            let (kind, content) = &resolved[&record.id];
            attachments.insert(
                slot,
                HumanoitAttachment {
                    id: record.id,
                    name: record.name,
                    kind: *kind,
                    content: Arc::clone(content),
                },
            );
        }
        Ok(Self {
            document,
            attachments,
            wardrobe,
            faces,
            lips,
            thumbnail,
        })
    }

    fn read_legacy(reader: impl Read, len: u64) -> Result<Self, HumanoitProjectError> {
        let bytes = read_bounded(reader, "project.json", len.min(PROJECT_LIMIT))?;
        let document = parse_document(&bytes)?;
        if !attachment_records(&document)?.is_empty() {
            return Err(HumanoitProjectError::Invalid(
                "embedded attachments require a ZIP project".into(),
            ));
        }
        for hash in ["wardrobeHash", "faceLibraryHash", "lipLibraryHash"] {
            if document.get(hash).is_some() {
                return Err(HumanoitProjectError::Invalid(format!(
                    "'{hash}' requires a ZIP project"
                )));
            }
        }
        Ok(Self {
            wardrobe: document.get("wardrobe").cloned(),
            faces: document.get("faceLibrary").cloned(),
            lips: document.get("lipLibrary").cloned(),
            document,
            attachments: BTreeMap::new(),
            thumbnail: None,
        })
    }
}

type RawFields = BTreeMap<String, Box<RawValue>>;

fn rewrite_expression_document(
    bytes: &[u8],
    edits: &BTreeMap<String, f32>,
) -> Result<Vec<u8>, HumanoitProjectError> {
    let json_error = |source| HumanoitProjectError::Json {
        member: "project.json".into(),
        source,
    };
    let mut document: RawFields = serde_json::from_slice(bytes).map_err(json_error)?;
    let mut head = raw_object_field(&document, "head").map_err(json_error)?;
    let mut expression = raw_object_field(&head, "expression").map_err(json_error)?;
    for (setting, value) in edits {
        if !(-1.0..=1.0).contains(value) {
            return Err(HumanoitProjectError::Invalid(format!(
                "invalid expression weight for '{setting}'"
            )));
        }
        expression.insert(setting.clone(), to_raw_value(value).map_err(json_error)?);
    }
    head.insert(
        "expression".into(),
        to_raw_value(&expression).map_err(json_error)?,
    );
    document.insert("head".into(), to_raw_value(&head).map_err(json_error)?);
    let bytes = serde_json::to_vec(&document).map_err(json_error)?;
    if bytes.len() as u64 > PROJECT_LIMIT {
        return Err(HumanoitProjectError::Size("project.json".into()));
    }
    Ok(bytes)
}

fn raw_object_field(fields: &RawFields, key: &str) -> serde_json::Result<RawFields> {
    fields
        .get(key)
        .map(|value| serde_json::from_str(value.get()))
        .transpose()
        .map(|field| field.unwrap_or_default())
}

fn member_limit(name: &str) -> Option<u64> {
    match name {
        "project.json" => Some(PROJECT_LIMIT),
        "wardrobe.json" => Some(32_000_000),
        "faces.json" => Some(48_000_000),
        "lips.json" => Some(25_000_000),
        "thumbnail.jpg" => Some(512_000),
        _ => name
            .strip_prefix("assets/")
            .filter(|id| is_digest(id))
            .map(|_| UNPACKED_LIMIT),
    }
}

fn is_digest(id: &str) -> bool {
    id.len() == 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn verify_digest(name: &str, content: &[u8], id: &str) -> Result<(), HumanoitProjectError> {
    if format!("{:x}", Sha256::digest(content)) != id {
        return Err(HumanoitProjectError::Digest(name.into()));
    }
    Ok(())
}

fn read_bounded(reader: impl Read, name: &str, size: u64) -> Result<Vec<u8>, HumanoitProjectError> {
    let mut bytes = Vec::new();
    reader.take(size + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != size {
        return Err(HumanoitProjectError::Size(name.into()));
    }
    Ok(bytes)
}

fn read_member(
    archive: &mut ZipArchive<impl Read + Seek>,
    name: &str,
) -> Result<Vec<u8>, HumanoitProjectError> {
    let entry = archive.by_name(name).map_err(|error| match error {
        ZipError::FileNotFound => HumanoitProjectError::Missing(name.into()),
        other => other.into(),
    })?;
    let size = entry.size();
    read_bounded(entry, name, size)
}

fn parse_value(bytes: &[u8], member: &str) -> Result<Value, HumanoitProjectError> {
    serde_json::from_slice(bytes).map_err(|source| HumanoitProjectError::Json {
        member: member.into(),
        source,
    })
}

fn parse_document(bytes: &[u8]) -> Result<Value, HumanoitProjectError> {
    let document = parse_value(bytes, "project.json")?;
    if !document
        .get("preset")
        .and_then(Value::as_str)
        .is_some_and(|preset| !preset.trim().is_empty())
        && !document.get("targets").is_some_and(Value::is_object)
    {
        return Err(HumanoitProjectError::Invalid(
            "expected an authored preset or target map".into(),
        ));
    }
    Ok(document)
}

fn attachment_records(
    document: &Value,
) -> Result<BTreeMap<String, AttachmentRecord>, HumanoitProjectError> {
    document
        .get("attachments")
        .map(|value| {
            BTreeMap::deserialize(value).map_err(|source| HumanoitProjectError::Json {
                member: "project.json attachments".into(),
                source,
            })
        })
        .unwrap_or_else(|| Ok(BTreeMap::new()))
}

fn read_sidecar(
    archive: &mut ZipArchive<impl Read + Seek>,
    document: &Value,
    inline_key: &str,
    hash_key: &str,
    name: &str,
) -> Result<Option<Value>, HumanoitProjectError> {
    let has_file = archive.index_for_name(name).is_some();
    if !has_file && document.get(hash_key).is_none() {
        return Ok(document.get(inline_key).cloned());
    }
    let digest = document[hash_key]
        .as_str()
        .filter(|id| is_digest(id))
        .ok_or_else(|| HumanoitProjectError::Invalid(format!("missing or invalid {hash_key}")))?;
    let bytes = read_member(archive, name)?;
    verify_digest(name, &bytes, digest)?;
    parse_value(&bytes, name).map(Some)
}

fn identify_attachment(
    name: &str,
    bytes: &[u8],
) -> Result<HumanoitAttachmentKind, HumanoitProjectError> {
    if bytes.starts_with(b"glTF") {
        let valid_header = bytes.len() >= 20
            && bytes[4..8] == 2_u32.to_le_bytes()
            && u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize == bytes.len()
            && u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize <= bytes.len() - 20
            && &bytes[16..20] == b"JSON";
        if !valid_header {
            return Err(HumanoitProjectError::Invalid(format!(
                "malformed GLB attachment '{name}'"
            )));
        }
        return Ok(HumanoitAttachmentKind::Glb);
    }
    if bytes.starts_with(b"DNA\0") {
        let dna = DnaInterchangeIndex::read(bytes).map_err(|error| {
            HumanoitProjectError::Invalid(format!("DNA attachment '{name}': {error}"))
        })?;
        return Ok(HumanoitAttachmentKind::Dna {
            version: dna.version,
        });
    }
    Ok(HumanoitAttachmentKind::Other)
}
