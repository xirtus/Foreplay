// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust inspection of UE 5.8 reference-character `.mhpkg` packages.
//!
//! A `.mhpkg` is a stored ZIP archive containing `Manifest.json`,
//! `FileList.json`, one root character package, and its dependent
//! `.uasset` packages. This module reads the ZIP central directory directly
//! (no `zip` crate and no unsafe code), parses the class summaries in the
//! UAsset headers, and locates validated indexed DNA streams inside `DNA`
//! packages. The stream index itself lives in
//! [`crate::dna_interchange::DnaInterchangeIndex`].
//!
//! Asset roles in [`crate::rea_ingest::audit_mhpkg_manifest_and_filelist`]
//! are path estimates. This module is the authoritative inventory route: it
//! reads each UAsset's import/export summary and classifies by exported class.
//! Unknown UAsset versions return a typed error instead of silently guessing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::dna_interchange::{DnaInterchangeIndex, DnaInterchangeLayer};

const EOCD_SIGNATURE: [u8; 4] = *b"PK\x05\x06";
const CENTRAL_FILE_SIGNATURE: [u8; 4] = *b"PK\x01\x02";
const LOCAL_FILE_SIGNATURE: [u8; 4] = *b"PK\x03\x04";
const ZIP64_EXTRA_ID: u16 = 0x0001;
const MAX_EOCD_COMMENT: usize = 65_535;
const MAX_CENTRAL_DIRECTORY_BYTES: u64 = 256 * 1024 * 1024;
const MAX_UASSET_HEADER_BYTES: usize = 64 * 1024 * 1024;

const UASSET_TAG: u32 = 0x9e2a_83c1;

/// Errors produced while reading `.mhpkg` archives, manifests, UAsset headers,
/// or embedded DNA.
#[derive(Debug, Error)]
pub enum MhpkgError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid ZIP archive: {0}")]
    InvalidArchive(String),
    #[error("ZIP feature is not supported by the mhpkg reader: {0}")]
    UnsupportedZip(String),
    #[error("missing archive member '{0}'")]
    MissingEntry(String),
    #[error("duplicate archive member path '{0}'")]
    DuplicateEntry(String),
    #[error("archive member '{0}' is not stored; compression method {1} is not supported")]
    UnsupportedCompression(String, u16),
    #[error("archive member '{path}' has CRC-32 {actual:#010x}, expected {expected:#010x}")]
    CrcMismatch {
        path: String,
        expected: u32,
        actual: u32,
    },
    #[error("invalid manifest or file list JSON: {0}")]
    InvalidJson(String),
    #[error("malformed UAsset '{path}': {reason}")]
    MalformedUAsset { path: String, reason: String },
}

/// One member from the ZIP central directory. Sizes and CRC always come from
/// the central directory; local-header values are not trusted for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MhpkgEntry {
    pub path: String,
    pub method: u16,
    pub flags: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
}

/// An opened `.mhpkg` central directory. It borrows nothing; the caller keeps
/// its reader and passes it back to [`Self::read_entry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MhpkgArchiveIndex {
    pub entries: Vec<MhpkgEntry>,
    pub archive_bytes: u64,
    pub central_directory_offset: u64,
    pub central_directory_bytes: u64,
}

impl MhpkgArchiveIndex {
    /// Parses a ZIP end-of-central-directory record and every central-directory
    /// entry from the current reader position.
    pub fn open<R: Read + Seek>(reader: &mut R) -> Result<Self, MhpkgError> {
        let archive_bytes = reader.seek(SeekFrom::End(0))?;
        if archive_bytes < 22 {
            return Err(MhpkgError::InvalidArchive(
                "file is shorter than an end-of-central-directory record".to_string(),
            ));
        }
        let tail_len = usize::try_from(archive_bytes.min((MAX_EOCD_COMMENT + 22) as u64))
            .map_err(|_| MhpkgError::InvalidArchive("archive is too large".to_string()))?;
        reader.seek(SeekFrom::Start(archive_bytes - tail_len as u64))?;
        let mut tail = vec![0_u8; tail_len];
        reader.read_exact(&mut tail)?;
        let eocd_rel = find_eocd(&tail).ok_or_else(|| {
            MhpkgError::InvalidArchive(
                "no end-of-central-directory record with a matching comment length".to_string(),
            )
        })?;
        let eocd = SliceReader::new(&tail[eocd_rel..]);
        let _disk_number = eocd.u16_at(4)?;
        let central_disk = eocd.u16_at(6)?;
        let entries_on_disk_16 = eocd.u16_at(8)?;
        let entries_total_16 = eocd.u16_at(10)?;
        let central_size_32 = eocd.u32_at(12)?;
        let central_offset_32 = eocd.u32_at(16)?;
        let needs_zip64 = entries_on_disk_16 == u16::MAX
            || entries_total_16 == u16::MAX
            || central_size_32 == u32::MAX
            || central_offset_32 == u32::MAX;
        let (entries_total, central_size, central_offset) = if needs_zip64 {
            let eocd_absolute = archive_bytes - tail_len as u64 + eocd_rel as u64;
            let locator_offset = eocd_absolute.checked_sub(20).ok_or_else(|| {
                MhpkgError::InvalidArchive("ZIP64 locator does not fit before EOCD".to_string())
            })?;
            reader.seek(SeekFrom::Start(locator_offset))?;
            let mut locator = [0_u8; 20];
            reader.read_exact(&mut locator)?;
            if locator[0..4] != *b"PK\x06\x07" {
                return Err(MhpkgError::UnsupportedZip(
                    "EOCD uses ZIP64 sentinels but the ZIP64 locator is missing".to_string(),
                ));
            }
            if u32::from_le_bytes([locator[16], locator[17], locator[18], locator[19]]) != 1 {
                return Err(MhpkgError::InvalidArchive(
                    "multi-disk ZIP64 archives are not supported".to_string(),
                ));
            }
            let zip64_eocd_offset =
                u64::from_le_bytes(locator[8..16].try_into().expect("eight-byte slice"));
            if zip64_eocd_offset
                .checked_add(56)
                .is_none_or(|end| end > archive_bytes)
            {
                return Err(MhpkgError::InvalidArchive(
                    "ZIP64 end-of-central-directory record lies outside the archive".to_string(),
                ));
            }
            reader.seek(SeekFrom::Start(zip64_eocd_offset))?;
            let mut record = [0_u8; 56];
            reader.read_exact(&mut record)?;
            if record[0..4] != *b"PK\x06\x06" {
                return Err(MhpkgError::InvalidArchive(
                    "bad ZIP64 end-of-central-directory signature".to_string(),
                ));
            }
            let record_size =
                u64::from_le_bytes(record[4..12].try_into().expect("eight-byte slice"));
            let disks = u32::from_le_bytes(record[16..20].try_into().expect("four-byte slice"));
            let cd_disk = u32::from_le_bytes(record[20..24].try_into().expect("four-byte slice"));
            let disk_entries =
                u64::from_le_bytes(record[24..32].try_into().expect("eight-byte slice"));
            let total_entries =
                u64::from_le_bytes(record[32..40].try_into().expect("eight-byte slice"));
            let size = u64::from_le_bytes(record[40..48].try_into().expect("eight-byte slice"));
            let offset = u64::from_le_bytes(record[48..56].try_into().expect("eight-byte slice"));
            if record_size < 44 || disks != 0 || cd_disk != 0 || disk_entries != total_entries {
                return Err(MhpkgError::InvalidArchive(
                    "invalid or multi-disk ZIP64 end-of-central-directory record".to_string(),
                ));
            }
            (total_entries, size, offset)
        } else {
            if entries_on_disk_16 != entries_total_16 || central_disk != 0 {
                return Err(MhpkgError::InvalidArchive(
                    "multi-disk ZIP archives are not supported".to_string(),
                ));
            }
            (
                u64::from(entries_total_16),
                u64::from(central_size_32),
                u64::from(central_offset_32),
            )
        };
        if entries_total > 1_000_000 {
            return Err(MhpkgError::InvalidArchive(
                "central directory has more than 1,000,000 entries".to_string(),
            ));
        }
        let entries_total = usize::try_from(entries_total)
            .map_err(|_| MhpkgError::InvalidArchive("entry count is too large".to_string()))?;
        if central_size > MAX_CENTRAL_DIRECTORY_BYTES
            || central_offset
                .checked_add(central_size)
                .is_none_or(|end| end > archive_bytes)
        {
            return Err(MhpkgError::InvalidArchive(
                "central directory range lies outside the archive or exceeds the safety cap"
                    .to_string(),
            ));
        }
        reader.seek(SeekFrom::Start(central_offset))?;
        let mut central = vec![0_u8; central_size as usize];
        reader.read_exact(&mut central)?;

        let mut entries = Vec::with_capacity(entries_total);
        let mut seen_paths = BTreeSet::new();
        let mut pos = 0_usize;
        for index in 0..entries_total {
            let start = pos;
            let entry_data = central.get(pos..).ok_or_else(|| {
                MhpkgError::InvalidArchive(
                    "central-directory position is out of bounds".to_string(),
                )
            })?;
            let cursor = SliceReader::new(entry_data);
            if cursor.bytes_at(0, 4)? != CENTRAL_FILE_SIGNATURE {
                return Err(MhpkgError::InvalidArchive(format!(
                    "central-directory entry {index} at {start} has a bad signature"
                )));
            }
            let flags = cursor.u16_at(8)?;
            let method = cursor.u16_at(10)?;
            let crc32 = cursor.u32_at(16)?;
            let mut compressed_size = u64::from(cursor.u32_at(20)?);
            let mut uncompressed_size = u64::from(cursor.u32_at(24)?);
            let name_len = usize::from(cursor.u16_at(28)?);
            let extra_len = usize::from(cursor.u16_at(30)?);
            let comment_len = usize::from(cursor.u16_at(32)?);
            let disk_start = cursor.u16_at(34)?;
            let mut local_header_offset = u64::from(cursor.u32_at(42)?);
            let end = 46_usize
                .checked_add(name_len)
                .and_then(|n| n.checked_add(extra_len))
                .and_then(|n| n.checked_add(comment_len))
                .ok_or_else(|| MhpkgError::InvalidArchive("entry length overflow".to_string()))?;
            let entry_slice = cursor.bytes_at(0, end)?;
            let raw_name = &entry_slice[46..46 + name_len];
            let path = String::from_utf8_lossy(raw_name).into_owned();
            if !seen_paths.insert(normalize_member_path(&path)) {
                return Err(MhpkgError::DuplicateEntry(path));
            }
            if flags & 0x0001 != 0 {
                return Err(MhpkgError::UnsupportedZip(format!(
                    "entry '{path}' is encrypted"
                )));
            }
            if disk_start == u16::MAX
                || compressed_size == u64::from(u32::MAX)
                || uncompressed_size == u64::from(u32::MAX)
                || local_header_offset == u64::from(u32::MAX)
            {
                let extra = &entry_slice[46 + name_len..46 + name_len + extra_len];
                let mut extra_pos = 0_usize;
                let mut zip64: Option<[u64; 4]> = None;
                while extra_pos + 4 <= extra.len() {
                    let id = u16::from_le_bytes([extra[extra_pos], extra[extra_pos + 1]]);
                    let size = usize::from(u16::from_le_bytes([
                        extra[extra_pos + 2],
                        extra[extra_pos + 3],
                    ]));
                    extra_pos += 4;
                    if extra_pos + size > extra.len() {
                        break;
                    }
                    if id == ZIP64_EXTRA_ID {
                        let data = &extra[extra_pos..extra_pos + size];
                        let mut fields = [0_u64; 4];
                        let mut at = 0_usize;
                        for field in &mut fields {
                            if at + 8 <= data.len() {
                                *field = read_u64_le(data, at).unwrap_or(0);
                                at += 8;
                            } else {
                                break;
                            }
                        }
                        zip64 = Some(fields);
                    }
                    extra_pos += size;
                }
                let Some(fields) = zip64 else {
                    return Err(MhpkgError::InvalidArchive(format!(
                        "entry '{path}' uses ZIP64 sentinels without a ZIP64 extra field"
                    )));
                };
                let mut field = 0_usize;
                if uncompressed_size == u64::from(u32::MAX) {
                    uncompressed_size = fields[field];
                    field += 1;
                }
                if compressed_size == u64::from(u32::MAX) {
                    compressed_size = fields[field];
                    field += 1;
                }
                if local_header_offset == u64::from(u32::MAX) {
                    local_header_offset = fields[field];
                }
            }
            if method != 0 {
                // The format currently observed on Fab stores every member. Keep
                // the index readable so callers can report unsupported methods per
                // entry instead of failing the whole package.
            }
            entries.push(MhpkgEntry {
                path,
                method,
                flags,
                crc32,
                compressed_size,
                uncompressed_size,
                local_header_offset,
            });
            pos = pos.checked_add(end).ok_or_else(|| {
                MhpkgError::InvalidArchive("central directory overflow".to_string())
            })?;
        }
        if pos > central.len() {
            return Err(MhpkgError::InvalidArchive(
                "central-directory entries overrun their declared range".to_string(),
            ));
        }
        Ok(Self {
            entries,
            archive_bytes,
            central_directory_offset: central_offset,
            central_directory_bytes: central_size,
        })
    }

    /// Finds an archive member by exact path.
    #[must_use]
    pub fn entry(&self, path: &str) -> Option<&MhpkgEntry> {
        self.entries.iter().find(|entry| entry.path == path)
    }

    /// Reads the complete stored payload and verifies its CRC-32.
    pub fn read_entry<R: Read + Seek>(
        &self,
        reader: &mut R,
        path: &str,
    ) -> Result<Vec<u8>, MhpkgError> {
        let entry = self
            .entry(path)
            .ok_or_else(|| MhpkgError::MissingEntry(path.to_string()))?;
        if entry.method != 0 {
            return Err(MhpkgError::UnsupportedCompression(
                path.to_string(),
                entry.method,
            ));
        }
        let data_offset = self.data_offset(reader, entry)?;
        let length = usize::try_from(entry.uncompressed_size).map_err(|_| {
            MhpkgError::InvalidArchive(format!("entry '{path}' is too large for this host"))
        })?;
        reader.seek(SeekFrom::Start(data_offset))?;
        let mut bytes = vec![0_u8; length];
        reader.read_exact(&mut bytes)?;
        let actual = crc32_ieee(&bytes);
        if actual != entry.crc32 {
            return Err(MhpkgError::CrcMismatch {
                path: path.to_string(),
                expected: entry.crc32,
                actual,
            });
        }
        Ok(bytes)
    }

    /// Reads at most `max_len` bytes from a stored member without validating
    /// the CRC of the omitted tail. Use it for bounded UAsset header reads.
    pub fn read_entry_prefix<R: Read + Seek>(
        &self,
        reader: &mut R,
        path: &str,
        max_len: usize,
    ) -> Result<Vec<u8>, MhpkgError> {
        let entry = self
            .entry(path)
            .ok_or_else(|| MhpkgError::MissingEntry(path.to_string()))?;
        if entry.method != 0 {
            return Err(MhpkgError::UnsupportedCompression(
                path.to_string(),
                entry.method,
            ));
        }
        let data_offset = self.data_offset(reader, entry)?;
        let length = usize::try_from(entry.uncompressed_size)
            .unwrap_or(usize::MAX)
            .min(max_len);
        reader.seek(SeekFrom::Start(data_offset))?;
        let mut bytes = vec![0_u8; length];
        reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn data_offset<R: Read + Seek>(
        &self,
        reader: &mut R,
        entry: &MhpkgEntry,
    ) -> Result<u64, MhpkgError> {
        reader.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut local = [0_u8; 30];
        reader.read_exact(&mut local)?;
        if local[0..4] != LOCAL_FILE_SIGNATURE {
            return Err(MhpkgError::InvalidArchive(format!(
                "local header for '{}' has a bad signature",
                entry.path
            )));
        }
        let name_len = u64::from(u16::from_le_bytes([local[26], local[27]]));
        let extra_len = u64::from(u16::from_le_bytes([local[28], local[29]]));
        let method = u16::from_le_bytes([local[8], local[9]]);
        if method != entry.method {
            return Err(MhpkgError::InvalidArchive(format!(
                "local/central compression method mismatch for '{}'",
                entry.path
            )));
        }
        if entry.method == 0 && entry.compressed_size != entry.uncompressed_size {
            return Err(MhpkgError::InvalidArchive(format!(
                "stored entry '{}' has different compressed and uncompressed sizes",
                entry.path
            )));
        }
        let data_offset = entry
            .local_header_offset
            .checked_add(30)
            .and_then(|n| n.checked_add(name_len))
            .and_then(|n| n.checked_add(extra_len))
            .ok_or_else(|| {
                MhpkgError::InvalidArchive("local-header offset overflow".to_string())
            })?;
        if data_offset
            .checked_add(entry.compressed_size)
            .is_none_or(|end| end > self.archive_bytes)
        {
            return Err(MhpkgError::InvalidArchive(format!(
                "payload for '{}' lies outside the archive",
                entry.path
            )));
        }
        Ok(data_offset)
    }
}

fn find_eocd(tail: &[u8]) -> Option<usize> {
    if tail.len() < 22 {
        return None;
    }
    let mut at = tail.len() - 22;
    loop {
        if tail[at..at + 4] == EOCD_SIGNATURE {
            let comment_len = usize::from(u16::from_le_bytes([tail[at + 20], tail[at + 21]]));
            if at + 22 + comment_len == tail.len() {
                return Some(at);
            }
        }
        if at == 0 {
            return None;
        }
        at -= 1;
    }
}

/// Standard IEEE CRC-32 (reflected polynomial `0xEDB88320`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = make_crc32_table();
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc = TABLE[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0_usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Manifest fields consumed by Persona. Unknown manifest keys are ignored by
/// serde; the original compatibility counters from the UE exporter are kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhpkgManifest {
    pub name: String,
    #[serde(rename = "assetType")]
    pub asset_type: String,
    #[serde(rename = "assetData")]
    pub asset_data: MhpkgAssetData,
    #[serde(rename = "dependentPackages", default)]
    pub dependent_packages: Vec<String>,
    #[serde(default)]
    pub details: MhpkgCharacterDetails,
    #[serde(rename = "totalSize", default)]
    pub total_size: u64,
    #[serde(rename = "verificationReport", default)]
    pub verification_report: MhpkgVerificationReport,
    #[serde(rename = "packageRedirects", default)]
    pub package_redirects: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgAssetData {
    #[serde(rename = "objectPath")]
    pub object_path: String,
}

/// Export counters copied from the package manifest. Several counters in the
/// MC_Tina package (LOD count, groom count, clothing count, material count) are
/// zero while real assets exist; use [`MhpkgInspection::class_counts`] for truth.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MhpkgCharacterDetails {
    #[serde(rename = "engineVersion", default)]
    pub engine_version: String,
    #[serde(rename = "bIsEditableCharacter", default)]
    pub is_editable_character: bool,
    #[serde(rename = "bContainsGrooms", default)]
    pub contains_grooms: bool,
    #[serde(rename = "bContainsClothing", default)]
    pub contains_clothing: bool,
    #[serde(rename = "bHasLods", default)]
    pub has_lods: bool,
    #[serde(rename = "bPhysics", default)]
    pub physics: bool,
    #[serde(rename = "includedLods", default)]
    pub included_lods: u32,
    #[serde(rename = "lod0VertCount", default)]
    pub lod0_vert_count: u32,
    #[serde(rename = "numUniqueCharacters", default)]
    pub unique_characters: u32,
    #[serde(rename = "numUniqueClothingItems", default)]
    pub unique_clothing_items: u32,
    #[serde(rename = "numUniqueGrooms", default)]
    pub unique_grooms: u32,
    #[serde(rename = "numMaterials", default)]
    pub materials: u32,
    #[serde(rename = "strandsCount", default)]
    pub strands_count: u32,
    #[serde(rename = "strandsPointCount", default)]
    pub strands_point_count: u32,
    #[serde(rename = "cardMeshCount", default)]
    pub card_mesh_count: u32,
    #[serde(rename = "cardMeshVertices", default)]
    pub card_mesh_vertices: u32,
    #[serde(rename = "volumeMeshCount", default)]
    pub volume_mesh_count: u32,
    #[serde(rename = "volumeMeshVertices", default)]
    pub volume_mesh_vertices: u32,
    #[serde(rename = "numVirtualTextures", default)]
    pub virtual_textures: u32,
    #[serde(rename = "numSubstrateMaterials", default)]
    pub substrate_materials: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MhpkgVerificationReport {
    #[serde(default)]
    pub subject: String,
    #[serde(default)]
    pub infos: Vec<serde_json::Value>,
    #[serde(default)]
    pub warnings: Vec<serde_json::Value>,
    #[serde(default)]
    pub errors: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgFileListEntry {
    pub path: String,
    #[serde(default)]
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MhpkgFileList {
    #[serde(default)]
    pub files: Vec<MhpkgFileListEntry>,
}

/// One UAsset member with its resolved root-export class. This is the
/// per-member companion to [`MhpkgInspection::class_counts`] and lets callers
/// associate rig, groom, outfit and material packages without path guesses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgUAssetRecord {
    pub path: String,
    pub package_class: String,
    pub bytes: u64,
    pub header_bytes: u32,
}

/// A minimal, version-aware UAsset header summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgUAssetSummary {
    pub package_class: String,
    pub legacy_version: i32,
    pub ue4_version: i32,
    pub ue5_version: i32,
    pub header_bytes: u32,
    pub export_count: usize,
    pub import_count: usize,
    pub name_count: usize,
}

/// A validated indexed DNA stream embedded in a UAsset. `offset` is relative to
/// the beginning of the containing UAsset, and every layer range is relative to
/// `offset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgDnaLayer {
    pub tag: String,
    pub version: [u16; 2],
    pub bytes: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgDnaStream {
    pub asset_path: String,
    pub offset: usize,
    pub byte_len: usize,
    pub version: [u16; 2],
    pub layers: Vec<MhpkgDnaLayer>,
}

/// Full package inspection produced by [`inspect_mhpkg`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhpkgInspection {
    pub name: String,
    pub asset_type: String,
    pub object_path: String,
    pub engine_version: String,
    pub archive_entry_count: usize,
    pub uasset_entry_count: usize,
    pub file_list_entry_count: usize,
    pub archive_total_bytes: u64,
    pub uasset_total_bytes: u64,
    pub manifest_total_size: u64,
    pub manifest_total_matches_uasset_sum: bool,
    pub file_list_matches_archive_uassets: bool,
    pub class_counts: BTreeMap<String, usize>,
    pub uassets: Vec<MhpkgUAssetRecord>,
    pub dna_streams: Vec<MhpkgDnaStream>,
    pub manifest: MhpkgManifest,
    pub file_list: MhpkgFileList,
}

impl MhpkgInspection {
    /// Number of UAssets of an exact class name, e.g. `"GroomAsset"`.
    #[must_use]
    pub fn class_count(&self, class_name: &str) -> usize {
        self.class_counts.get(class_name).copied().unwrap_or(0)
    }

    /// Iterates the UAssets whose resolved root-export class equals `class_name`.
    pub fn assets_of_class<'a>(
        &'a self,
        class_name: &'a str,
    ) -> impl Iterator<Item = &'a MhpkgUAssetRecord> + 'a {
        self.uassets
            .iter()
            .filter(move |asset| asset.package_class == class_name)
    }
}

/// Reads a `.mhpkg` from an open reader and builds a class-backed inventory.
/// Only UAsset headers are read for ordinary members; full payloads are read
/// only for `DNA`-class packages so their indexed streams can be validated.
pub fn inspect_mhpkg<R: Read + Seek>(reader: &mut R) -> Result<MhpkgInspection, MhpkgError> {
    let archive = MhpkgArchiveIndex::open(reader)?;
    let manifest_bytes = archive.read_entry(reader, "Manifest.json")?;
    let manifest: MhpkgManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| MhpkgError::InvalidJson(error.to_string()))?;
    let file_list_bytes = archive.read_entry(reader, "FileList.json")?;
    let file_list: MhpkgFileList = serde_json::from_slice(&file_list_bytes)
        .map_err(|error| MhpkgError::InvalidJson(error.to_string()))?;

    let mut class_counts = BTreeMap::new();
    let mut uassets = Vec::new();
    let mut dna_streams = Vec::new();
    let mut uasset_entry_count = 0_usize;
    let mut uasset_total_bytes = 0_u64;
    let mut archive_uassets = BTreeSet::new();

    for entry in &archive.entries {
        if !entry.path.ends_with(".uasset") {
            continue;
        }
        uasset_entry_count += 1;
        uasset_total_bytes = uasset_total_bytes.saturating_add(entry.uncompressed_size);
        archive_uassets.insert(normalize_member_path(&entry.path));

        let prefix = archive.read_entry_prefix(reader, &entry.path, 64 * 1024)?;
        let declared_header = uasset_header_size(&entry.path, &prefix)?;
        if declared_header > MAX_UASSET_HEADER_BYTES {
            return Err(MhpkgError::MalformedUAsset {
                path: entry.path.clone(),
                reason: format!("declared header of {declared_header} bytes exceeds safety cap"),
            });
        }
        let header = if declared_header <= prefix.len() {
            prefix
        } else {
            archive.read_entry_prefix(reader, &entry.path, declared_header)?
        };
        let summary = parse_uasset_summary(&entry.path, &header)?;
        *class_counts
            .entry(summary.package_class.clone())
            .or_insert(0) += 1;
        uassets.push(MhpkgUAssetRecord {
            path: entry.path.clone(),
            package_class: summary.package_class.clone(),
            bytes: entry.uncompressed_size,
            header_bytes: summary.header_bytes,
        });

        if summary.package_class == "DNA" {
            let bytes = archive.read_entry(reader, &entry.path)?;
            for (offset, index) in DnaInterchangeIndex::find_all(&bytes) {
                dna_streams.push(dna_stream_from_index(&entry.path, offset, &index));
            }
        }
    }

    let file_list_uassets: BTreeSet<String> = file_list
        .files
        .iter()
        .filter(|entry| entry.path.ends_with(".uasset"))
        .map(|entry| normalize_member_path(&entry.path))
        .collect();
    let file_list_matches_archive_uassets =
        file_list.files.len() == uasset_entry_count && file_list_uassets == archive_uassets;

    Ok(MhpkgInspection {
        name: manifest.name.clone(),
        asset_type: manifest.asset_type.clone(),
        object_path: manifest.asset_data.object_path.clone(),
        engine_version: manifest.details.engine_version.clone(),
        archive_entry_count: archive.entries.len(),
        uasset_entry_count,
        file_list_entry_count: file_list.files.len(),
        archive_total_bytes: archive.archive_bytes,
        uasset_total_bytes,
        manifest_total_size: manifest.total_size,
        manifest_total_matches_uasset_sum: manifest.total_size == uasset_total_bytes,
        file_list_matches_archive_uassets,
        class_counts,
        uassets,
        dna_streams,
        manifest,
        file_list,
    })
}

fn normalize_member_path(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

fn dna_stream_from_index(path: &str, offset: usize, index: &DnaInterchangeIndex) -> MhpkgDnaStream {
    MhpkgDnaStream {
        asset_path: path.to_string(),
        offset,
        byte_len: index.byte_len,
        version: index.version,
        layers: index
            .layers
            .iter()
            .map(layer_to_summary)
            .collect::<Vec<MhpkgDnaLayer>>(),
    }
}

fn layer_to_summary(layer: &DnaInterchangeLayer) -> MhpkgDnaLayer {
    MhpkgDnaLayer {
        tag: String::from_utf8_lossy(&layer.tag).into_owned(),
        version: layer.version,
        bytes: layer.bytes.clone(),
    }
}

fn uasset_header_size(path: &str, prefix: &[u8]) -> Result<usize, MhpkgError> {
    let mut cursor = SliceReader::new(prefix);
    let tag = cursor.u32()?;
    if tag != UASSET_TAG {
        return Err(MhpkgError::MalformedUAsset {
            path: path.to_string(),
            reason: format!("bad package tag {tag:#010x}"),
        });
    }
    let legacy_version = cursor.i32()?;
    let _legacy_ue3 = cursor.i32()?;
    let _ue4_version = cursor.i32()?;
    if legacy_version <= -8 {
        let _ue5_version = cursor.i32()?;
    }
    let _licensee_version = cursor.i32()?;
    let header_bytes = if legacy_version <= -9 {
        cursor.take(20)?; // SavedHash (FIoHash)
        let header_bytes = cursor.i32()?;
        let custom_version_count = cursor.i32()?;
        if custom_version_count < 0 {
            return Err(MhpkgError::MalformedUAsset {
                path: path.to_string(),
                reason: "negative custom-version count".to_string(),
            });
        }
        cursor.take(custom_version_count as usize * 20)?;
        header_bytes
    } else {
        let custom_version_count = cursor.i32()?;
        if custom_version_count < 0 {
            return Err(MhpkgError::MalformedUAsset {
                path: path.to_string(),
                reason: "negative custom-version count".to_string(),
            });
        }
        cursor.take(custom_version_count as usize * 20)?;
        cursor.i32()?
    };
    if header_bytes <= 0 {
        return Err(MhpkgError::MalformedUAsset {
            path: path.to_string(),
            reason: format!("invalid header size {header_bytes}"),
        });
    }
    Ok(header_bytes as usize)
}

#[derive(Debug, Clone)]
struct UAssetImport {
    object_name: String,
}

#[derive(Debug, Clone)]
struct UAssetExport {
    class_index: i32,
    super_index: i32,
    object_name: String,
    outer_index: i32,
}

fn parse_uasset_summary(path: &str, bytes: &[u8]) -> Result<MhpkgUAssetSummary, MhpkgError> {
    let malformed = |reason: &str| MhpkgError::MalformedUAsset {
        path: path.to_string(),
        reason: reason.to_string(),
    };
    let mut cursor = SliceReader::new(bytes);
    let tag = cursor
        .u32()
        .map_err(|_| malformed("cannot read package tag"))?;
    if tag != UASSET_TAG {
        return Err(malformed("bad package tag"));
    }
    let legacy_version = cursor.i32().map_err(|_| malformed("truncated preamble"))?;
    let _legacy_ue3 = cursor.i32().map_err(|_| malformed("truncated preamble"))?;
    let ue4_version = cursor.i32().map_err(|_| malformed("truncated preamble"))?;
    let ue5_version = if legacy_version <= -8 {
        cursor
            .i32()
            .map_err(|_| malformed("truncated UE5 version"))?
    } else {
        0
    };
    let _licensee_version = cursor
        .i32()
        .map_err(|_| malformed("truncated licensee version"))?;
    let header_bytes = if legacy_version <= -9 {
        cursor
            .take(20)
            .map_err(|_| malformed("truncated saved hash"))?;
        let header_bytes = cursor
            .i32()
            .map_err(|_| malformed("truncated header size"))?;
        let custom_version_count = cursor
            .i32()
            .map_err(|_| malformed("truncated custom versions"))?;
        if custom_version_count < 0 {
            return Err(malformed("negative custom-version count"));
        }
        cursor
            .take(custom_version_count as usize * 20)
            .map_err(|_| malformed("custom-version region out of bounds"))?;
        header_bytes
    } else {
        let custom_version_count = cursor
            .i32()
            .map_err(|_| malformed("truncated custom versions"))?;
        if custom_version_count < 0 {
            return Err(malformed("negative custom-version count"));
        }
        cursor
            .take(custom_version_count as usize * 20)
            .map_err(|_| malformed("custom-version region out of bounds"))?;
        cursor
            .i32()
            .map_err(|_| malformed("truncated header size"))?
    };
    if header_bytes <= 0 || header_bytes as usize > bytes.len() {
        return Err(malformed(
            "declared header size exceeds the supplied header bytes",
        ));
    }
    let _folder = parse_fstring(&mut cursor).map_err(|_| malformed("bad folder FString"))?;
    let package_flags = cursor
        .u32()
        .map_err(|_| malformed("truncated package flags"))?;
    let name_count = cursor.i32().map_err(|_| malformed("truncated name map"))?;
    let name_offset = cursor.i32().map_err(|_| malformed("truncated name map"))?;
    if ue5_version >= 1008 {
        let _soft_object_paths_count = cursor
            .i32()
            .map_err(|_| malformed("truncated soft path count"))?;
        let _soft_object_paths_offset = cursor
            .i32()
            .map_err(|_| malformed("truncated soft path offset"))?;
    }
    let editor_data = package_flags & 0x8000_0000 == 0;
    if editor_data && (ue4_version >= 516 || ue5_version >= 1000) {
        let _localization_id =
            parse_fstring(&mut cursor).map_err(|_| malformed("bad localization id"))?;
    }
    let _gather_count = cursor
        .i32()
        .map_err(|_| malformed("truncated gather map"))?;
    let _gather_offset = cursor
        .i32()
        .map_err(|_| malformed("truncated gather map"))?;
    let export_count = checked_count(
        cursor
            .i32()
            .map_err(|_| malformed("truncated export count"))?,
        "export",
    )?;
    let export_offset = checked_offset(
        cursor
            .i32()
            .map_err(|_| malformed("truncated export offset"))?,
    )?;
    let import_count = checked_count(
        cursor
            .i32()
            .map_err(|_| malformed("truncated import count"))?,
        "import",
    )?;
    let import_offset = checked_offset(
        cursor
            .i32()
            .map_err(|_| malformed("truncated import offset"))?,
    )?;
    if name_count < 0 || name_offset < 0 {
        return Err(malformed("negative name-map count or offset"));
    }
    let name_count = name_count as usize;
    let name_offset = name_offset as usize;
    if name_offset > bytes.len() || name_count > 1_000_000 {
        return Err(malformed("name map lies outside the header"));
    }

    let mut names = Vec::with_capacity(name_count);
    let mut name_cursor =
        SliceReader::new_at(bytes, name_offset).map_err(|_| malformed("bad name offset"))?;
    for _ in 0..name_count {
        let name =
            parse_fstring(&mut name_cursor).map_err(|_| malformed("truncated name map entry"))?;
        name_cursor
            .take(4)
            .map_err(|_| malformed("truncated name-map hash"))?;
        names.push(name);
    }
    let get_name = |index: i32| -> &str {
        if index < 0 {
            ""
        } else {
            names.get(index as usize).map_or("", String::as_str)
        }
    };

    let mut imports = Vec::with_capacity(import_count);
    if import_count > 0 && import_offset < bytes.len() {
        let mut stride = 28_usize
            + if editor_data && ue4_version >= 520 {
                8
            } else {
                0
            }
            + if ue5_version >= 1000 { 4 } else { 0 };
        if export_offset > import_offset && (export_offset - import_offset) % import_count == 0 {
            let candidate = (export_offset - import_offset) / import_count;
            if (28..=44).contains(&candidate) {
                stride = candidate;
            }
        }
        if import_offset + stride * import_count > bytes.len() {
            return Err(malformed("import map overruns header"));
        }
        for index in 0..import_count {
            let record = SliceReader::new_at(bytes, import_offset + index * stride)
                .map_err(|_| malformed("bad import record"))?;
            let object_name = get_name(
                record
                    .i32_at(20)
                    .map_err(|_| malformed("truncated import"))?,
            );
            imports.push(UAssetImport {
                object_name: object_name.to_string(),
            });
        }
    }

    let mut exports = Vec::with_capacity(export_count);
    let export_stride = if ue5_version >= 1008 {
        112
    } else if ue5_version >= 1000 {
        108
    } else {
        104
    };
    if export_count > 0 && export_offset + export_stride * export_count <= bytes.len() {
        for index in 0..export_count {
            let record = SliceReader::new_at(bytes, export_offset + index * export_stride)
                .map_err(|_| malformed("bad export record"))?;
            let class_index = record
                .i32_at(0)
                .map_err(|_| malformed("truncated export"))?;
            let super_index = record
                .i32_at(4)
                .map_err(|_| malformed("truncated export"))?;
            let _template_index = record
                .i32_at(8)
                .map_err(|_| malformed("truncated export"))?;
            let outer_index = record
                .i32_at(12)
                .map_err(|_| malformed("truncated export"))?;
            let object_index = record
                .i32_at(16)
                .map_err(|_| malformed("truncated export"))?;
            let object_name = get_name(object_index).to_string();
            exports.push(UAssetExport {
                class_index,
                super_index,
                object_name,
                outer_index,
            });
        }
    } else if export_count > 0 {
        return Err(malformed("export map overruns header"));
    }

    let resolve = |class_index: i32| -> String {
        if class_index < 0 {
            imports
                .get(((-i64::from(class_index)) - 1) as usize)
                .map_or_else(String::new, |import| import.object_name.clone())
        } else if class_index > 0 {
            exports
                .get((class_index - 1) as usize)
                .map_or_else(String::new, |export| export.object_name.clone())
        } else {
            String::new()
        }
    };

    let mut primary_class = String::new();
    for export in &exports {
        let class_name = resolve(export.class_index);
        if class_name.is_empty()
            || is_skipped_import_class(&class_name)
            || export.object_name.starts_with("Default__")
            || export.object_name.starts_with("SKEL_")
        {
            continue;
        }
        if export.outer_index == 0
            && !matches!(
                class_name.as_str(),
                "BlueprintGeneratedClass"
                    | "WidgetBlueprintGeneratedClass"
                    | "AnimBlueprintGeneratedClass"
            )
        {
            primary_class = class_name;
            break;
        }
    }
    if primary_class.is_empty() {
        for export in &exports {
            let class_name = resolve(export.class_index);
            if !class_name.is_empty()
                && !is_skipped_import_class(&class_name)
                && !export.object_name.starts_with("Default__")
                && !export.object_name.starts_with("SKEL_")
            {
                primary_class = class_name;
                break;
            }
        }
    }
    if primary_class.is_empty() {
        for export in &exports {
            let class_name = resolve(export.class_index);
            if export.super_index != 0
                && (matches!(
                    class_name.as_str(),
                    "BlueprintGeneratedClass"
                        | "WidgetBlueprintGeneratedClass"
                        | "AnimBlueprintGeneratedClass"
                ) || (export.object_name.ends_with("_C")
                    && !export.object_name.starts_with("Default__")
                    && !export.object_name.starts_with("SKEL_")))
            {
                let parent = resolve(export.super_index);
                if !parent.is_empty() {
                    primary_class = parent;
                    break;
                }
            }
        }
    }
    if primary_class.is_empty() {
        primary_class = "Unknown".to_string();
    }

    Ok(MhpkgUAssetSummary {
        package_class: primary_class,
        legacy_version,
        ue4_version,
        ue5_version,
        header_bytes: header_bytes as u32,
        export_count,
        import_count,
        name_count,
    })
}

fn is_skipped_import_class(class_name: &str) -> bool {
    matches!(
        class_name,
        "Package"
            | "Class"
            | "MetaData"
            | "PackageMetaData"
            | "AssetImportData"
            | "EdGraph"
            | "EdGraphSchema_K2"
            | "SCS_Node"
            | "SimpleConstructionScript"
            | "InheritableComponentHandler"
            | "SceneThumbnailInfo"
            | "BlueprintThumbnailInfo"
            | "UserDefinedStructEditorData"
    )
}

fn checked_count(value: i32, name: &str) -> Result<usize, MhpkgError> {
    if !(0..=1_000_000).contains(&value) {
        return Err(MhpkgError::MalformedUAsset {
            path: "<package>".to_string(),
            reason: format!("invalid {name} count {value}"),
        });
    }
    Ok(value as usize)
}

fn checked_offset(value: i32) -> Result<usize, MhpkgError> {
    if value < 0 {
        return Err(MhpkgError::MalformedUAsset {
            path: "<package>".to_string(),
            reason: format!("negative map offset {value}"),
        });
    }
    Ok(value as usize)
}

struct SliceReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn new_at(bytes: &'a [u8], pos: usize) -> Result<Self, MhpkgError> {
        if pos > bytes.len() {
            Err(MhpkgError::InvalidArchive(
                "slice offset lies outside the archive data".to_string(),
            ))
        } else {
            Ok(Self { bytes, pos })
        }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], MhpkgError> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| MhpkgError::InvalidArchive("slice range overflow".to_string()))?;
        let value = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| MhpkgError::InvalidArchive("truncated archive data".to_string()))?;
        self.pos = end;
        Ok(value)
    }

    fn i32(&mut self) -> Result<i32, MhpkgError> {
        let bytes = self.take(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u32(&mut self) -> Result<u32, MhpkgError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn bytes_at(&self, at: usize, count: usize) -> Result<&'a [u8], MhpkgError> {
        let end = at
            .checked_add(count)
            .ok_or_else(|| MhpkgError::InvalidArchive("slice range overflow".to_string()))?;
        self.bytes.get(at..end).ok_or_else(|| {
            MhpkgError::InvalidArchive("slice range lies outside the central directory".to_string())
        })
    }

    fn u16_at(&self, at: usize) -> Result<u16, MhpkgError> {
        let bytes = self.bytes_at(at, 2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32_at(&self, at: usize) -> Result<u32, MhpkgError> {
        let bytes = self.bytes_at(at, 4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn i32_at(&self, at: usize) -> Result<i32, MhpkgError> {
        let bytes = self.bytes_at(self.pos.saturating_add(at), 4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

fn read_u64_le(bytes: &[u8], at: usize) -> Option<u64> {
    let value = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes([
        value[0], value[1], value[2], value[3], value[4], value[5], value[6], value[7],
    ]))
}

fn parse_fstring(cursor: &mut SliceReader<'_>) -> Result<String, MhpkgError> {
    let length = cursor.i32()?;
    if length == 0 {
        return Ok(String::new());
    }
    if length > 0 {
        let count = length as usize;
        if count > 1_048_576 {
            return Err(MhpkgError::InvalidArchive(
                "invalid FString length".to_string(),
            ));
        }
        let bytes = cursor.take(count)?;
        let end = bytes.len().saturating_sub(1);
        Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
    } else {
        let units = length.unsigned_abs() as usize;
        if units > 1_048_576 {
            return Err(MhpkgError::InvalidArchive(
                "invalid FString length".to_string(),
            ));
        }
        let bytes = cursor.take(units * 2)?;
        let mut utf16 = Vec::with_capacity(units.saturating_sub(1));
        for pair in bytes.chunks_exact(2).take(units.saturating_sub(1)) {
            utf16.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        Ok(String::from_utf16_lossy(&utf16))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn crc32_matches_the_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32_ieee(b""), 0);
        assert_eq!(crc32_ieee(b"hello"), 0x3610_a686);
    }

    fn push_u16(bytes: &mut Vec<u8>, value: u16) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn push_i32(bytes: &mut Vec<u8>, value: i32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn patch_u32(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn fstring(value: &str) -> Vec<u8> {
        if value.is_empty() {
            return 0_i32.to_le_bytes().to_vec();
        }
        let mut bytes = Vec::new();
        push_i32(&mut bytes, (value.len() + 1) as i32);
        bytes.extend_from_slice(value.as_bytes());
        bytes.push(0);
        bytes
    }

    fn make_uasset() -> Vec<u8> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, UASSET_TAG);
        push_i32(&mut bytes, -9); // legacy
        push_i32(&mut bytes, 864); // legacy UE3
        push_i32(&mut bytes, 522); // UE4
        push_i32(&mut bytes, 1018); // UE5
        push_i32(&mut bytes, 0); // licensee
        bytes.extend_from_slice(&[0_u8; 20]); // saved hash
        let header_size_at = bytes.len();
        push_i32(&mut bytes, 0);
        push_i32(&mut bytes, 0); // custom version count
        bytes.extend_from_slice(&fstring(""));
        push_u32(&mut bytes, 0); // package flags (editor data)
        let name_count_at = bytes.len();
        push_i32(&mut bytes, 0);
        let name_offset_at = bytes.len();
        push_i32(&mut bytes, 0);
        push_i32(&mut bytes, 0); // soft object paths count
        push_i32(&mut bytes, 0); // soft object paths offset
        bytes.extend_from_slice(&fstring("")); // localization id
        push_i32(&mut bytes, 0); // gather count
        push_i32(&mut bytes, 0); // gather offset
        let export_count_at = bytes.len();
        push_i32(&mut bytes, 0);
        let export_offset_at = bytes.len();
        push_i32(&mut bytes, 0);
        push_i32(&mut bytes, 1); // import count
        let import_offset_at = bytes.len();
        push_i32(&mut bytes, 0);

        let names = [
            "/Script/MetaHumanCharacter",
            "MetaHumanCharacter",
            "MC_Synthetic",
            "Package",
        ];
        let name_offset = bytes.len();
        for name in names {
            bytes.extend_from_slice(&fstring(name));
            push_u32(&mut bytes, 0);
        }
        let import_offset = bytes.len();
        push_i32(&mut bytes, 0); // class package
        push_i32(&mut bytes, 0); // class package number
        push_i32(&mut bytes, 1); // class name
        push_i32(&mut bytes, 0); // class name number
        push_i32(&mut bytes, 0); // outer
        push_i32(&mut bytes, 1); // object name
        push_i32(&mut bytes, 0); // object name number
        bytes.extend_from_slice(&[0_u8; 12]); // remaining import stride bytes (40 total)
        let export_offset = bytes.len();
        push_i32(&mut bytes, -1); // class index -> first import
        push_i32(&mut bytes, 0); // super
        push_i32(&mut bytes, 0); // template
        push_i32(&mut bytes, 0); // outer
        push_i32(&mut bytes, 2); // object name
        push_i32(&mut bytes, 0); // object number
        bytes.extend_from_slice(&[0_u8; 112 - 24]);
        let header_size = bytes.len() as u32;
        patch_u32(&mut bytes, header_size_at, header_size);
        patch_u32(&mut bytes, name_count_at, names.len() as u32);
        patch_u32(&mut bytes, name_offset_at, name_offset as u32);
        patch_u32(&mut bytes, export_count_at, 1);
        patch_u32(&mut bytes, export_offset_at, export_offset as u32);
        patch_u32(&mut bytes, import_offset_at, import_offset as u32);
        bytes
    }

    fn make_zip(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (path, data) in entries {
            let offset = out.len() as u32;
            push_u32(&mut out, 0x0403_4b50);
            push_u16(&mut out, 20);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u32(&mut out, crc32_ieee(data));
            push_u32(&mut out, data.len() as u32);
            push_u32(&mut out, data.len() as u32);
            push_u16(&mut out, path.len() as u16);
            push_u16(&mut out, 0);
            out.extend_from_slice(path.as_bytes());
            out.extend_from_slice(data);

            push_u32(&mut central, 0x0201_4b50);
            push_u16(&mut central, 0x031e); // made by / version
            push_u16(&mut central, 20);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, crc32_ieee(data));
            push_u32(&mut central, data.len() as u32);
            push_u32(&mut central, data.len() as u32);
            push_u16(&mut central, path.len() as u16);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, 0); // attributes
            push_u32(&mut central, offset);
            central.extend_from_slice(path.as_bytes());
        }
        let central_offset = out.len() as u32;
        out.extend_from_slice(&central);
        push_u32(&mut out, 0x0605_4b50);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, entries.len() as u16);
        push_u16(&mut out, entries.len() as u16);
        push_u32(&mut out, central.len() as u32);
        push_u32(&mut out, central_offset);
        push_u16(&mut out, 0);
        out
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Wrap the same stored member layout in a ZIP64 end record and locator.
    fn make_zip64(path: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let offset = out.len() as u32;
        push_u32(&mut out, 0x0403_4b50);
        push_u16(&mut out, 20);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u32(&mut out, crc32_ieee(data));
        push_u32(&mut out, data.len() as u32);
        push_u32(&mut out, data.len() as u32);
        push_u16(&mut out, path.len() as u16);
        push_u16(&mut out, 0);
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(data);

        let mut central = Vec::new();
        push_u32(&mut central, 0x0201_4b50);
        push_u16(&mut central, 0x031e);
        push_u16(&mut central, 20);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, crc32_ieee(data));
        push_u32(&mut central, data.len() as u32);
        push_u32(&mut central, data.len() as u32);
        push_u16(&mut central, path.len() as u16);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, 0);
        push_u32(&mut central, offset);
        central.extend_from_slice(path.as_bytes());

        let central_offset = out.len() as u64;
        out.extend_from_slice(&central);
        let zip64_eocd_offset = out.len() as u64;
        push_u32(&mut out, 0x0606_4b50);
        push_u64(&mut out, 44); // size of the remaining ZIP64 EOCD record
        push_u16(&mut out, 63);
        push_u16(&mut out, 45);
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
        push_u64(&mut out, 1);
        push_u64(&mut out, 1);
        push_u64(&mut out, central.len() as u64);
        push_u64(&mut out, central_offset);
        push_u32(&mut out, 0x0706_4b50);
        push_u32(&mut out, 0);
        push_u64(&mut out, zip64_eocd_offset);
        push_u32(&mut out, 1);
        push_u32(&mut out, 0x0605_4b50);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, u16::MAX);
        push_u16(&mut out, u16::MAX);
        push_u32(&mut out, u32::MAX);
        push_u32(&mut out, u32::MAX);
        push_u16(&mut out, 0);
        out
    }

    #[test]
    fn zip64_end_record_opens_and_reads_a_stored_member() {
        let data = b"zip64 mhpkg".to_vec();
        let mut cursor = Cursor::new(make_zip64("a.txt", &data));
        let index = MhpkgArchiveIndex::open(&mut cursor).unwrap();
        assert_eq!(index.entries.len(), 1);
        assert_eq!(index.entry("a.txt").unwrap().uncompressed_size, 11);
        assert_eq!(index.read_entry(&mut cursor, "a.txt").unwrap(), data);
    }

    fn manifest_json() -> Vec<u8> {
        br#"{"name":"Synthetic","assetData":{"objectPath":"/Game/Tina/Synthetic.Synthetic"},"dependentPackages":["/Game/Tina/Synthetic"],"assetType":"Character","details":{"engineVersion":"5.8","bIsEditableCharacter":true,"bContainsGrooms":true,"numUniqueGrooms":0},"totalSize":0,"verificationReport":{"subject":"Synthetic","infos":[],"warnings":[],"errors":[]}}"#
            .to_vec()
    }

    #[test]
    fn archive_index_reads_and_verifies_a_stored_member() {
        let data = b"hello mhpkg".to_vec();
        let zip = make_zip(&[("a.txt", data.clone())]);
        let mut cursor = Cursor::new(zip);
        let index = MhpkgArchiveIndex::open(&mut cursor).unwrap();
        assert_eq!(index.entries.len(), 1);
        assert_eq!(index.entry("a.txt").unwrap().uncompressed_size, 11);
        assert_eq!(index.read_entry(&mut cursor, "a.txt").unwrap(), data);
        assert!(matches!(
            index.read_entry(&mut cursor, "missing"),
            Err(MhpkgError::MissingEntry(_))
        ));
    }

    #[test]
    fn archive_index_rejects_duplicate_member_paths() {
        let zip = make_zip(&[
            ("dup.txt", b"first".to_vec()),
            ("./dup.txt", b"second".to_vec()),
        ]);
        let mut cursor = Cursor::new(zip);
        assert!(matches!(
            MhpkgArchiveIndex::open(&mut cursor),
            Err(MhpkgError::DuplicateEntry(path)) if path == "./dup.txt"
        ));
    }

    #[test]
    fn uasset_summary_reads_a_synthetic_metahuman_character() {
        let bytes = make_uasset();
        let summary = parse_uasset_summary("synthetic.uasset", &bytes).unwrap();
        assert_eq!(summary.package_class, "MetaHumanCharacter");
        assert_eq!(summary.export_count, 1);
        assert_eq!(summary.import_count, 1);
        assert_eq!(summary.ue5_version, 1018);
    }

    #[test]
    fn inspect_mhpkg_builds_class_backed_inventory() {
        let uasset = make_uasset();
        let mut json = String::from_utf8(manifest_json()).unwrap();
        json = json.replace(
            "\"totalSize\":0",
            &format!("\"totalSize\":{}", uasset.len()),
        );
        let file_list = br#"{"files":[{"path":"Synthetic.uasset","version":"5.8"}]}"#.to_vec();
        let zip = make_zip(&[
            ("Manifest.json", json.into_bytes()),
            ("FileList.json", file_list),
            ("Synthetic.uasset", uasset),
        ]);
        let mut cursor = Cursor::new(zip);
        let inspection = inspect_mhpkg(&mut cursor).unwrap();
        assert_eq!(inspection.name, "Synthetic");
        assert_eq!(inspection.asset_type, "Character");
        assert_eq!(inspection.uasset_entry_count, 1);
        assert_eq!(inspection.class_count("MetaHumanCharacter"), 1);
        assert_eq!(inspection.uassets.len(), 1);
        assert_eq!(inspection.uassets[0].package_class, "MetaHumanCharacter");
        assert_eq!(inspection.assets_of_class("MetaHumanCharacter").count(), 1);
        assert!(inspection.manifest_total_matches_uasset_sum);
        assert!(inspection.file_list_matches_archive_uassets);
        assert!(inspection.dna_streams.is_empty());
    }
}
