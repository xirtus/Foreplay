//! Clean-room game port binary cursor and VFS archive mounts.
//!
//! Provides zero-panic endian-aware binary parsing for Xbox 360 PowerPC (`Endian::Big`)
//! and PC x86/x64 (`Endian::Little`) assets, plus `port://` VFS mounts.

use foreplay_ir::PortArchiveMount;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// Minimum serialized TOC record size in `SPAK`: `name_len (u16) + offset (u32) + size (u32)`.
const SPAK_MIN_TOC_ENTRY_BYTES: usize = 10;

/// Maximum recursive directory depth for [`DirectoryPortMount::list_entries`].
pub const MAX_DIR_DEPTH: usize = 64;

/// Endianness for binary reading.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Endian {
    Little,
    Big,
}

/// Errors occurring during binary parsing.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum BinaryReadError {
    #[error(
        "unexpected end of file: requested {requested} bytes, but only {available} available at offset {position}"
    )]
    UnexpectedEof {
        requested: usize,
        available: usize,
        position: usize,
    },
    #[error("invalid alignment {alignment} at offset {position}")]
    InvalidAlignment { alignment: usize, position: usize },
    #[error("invalid UTF-8 data at offset {position}")]
    InvalidUtf8 { position: usize },
    #[error("null terminator not found for C string starting at offset {position}")]
    NullTerminatorNotFound { position: usize },
    #[error("corrupt archive format: {0}")]
    CorruptArchive(String),
}

/// Safe zero-panic binary reader cursor supporting both Big-Endian (Xbox 360 PowerPC)
/// and Little-Endian (PC) game archives and ROM assets.
#[derive(Clone, PartialEq, Debug)]
pub struct BinaryReader<'a> {
    data: &'a [u8],
    cursor: usize,
    endian: Endian,
}

impl<'a> BinaryReader<'a> {
    pub fn new(data: &'a [u8], endian: Endian) -> Self {
        Self {
            data,
            cursor: 0,
            endian,
        }
    }

    #[inline]
    pub fn endian(&self) -> Endian {
        self.endian
    }

    #[inline]
    pub fn set_endian(&mut self, endian: Endian) {
        self.endian = endian;
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.cursor)
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.cursor >= self.data.len()
    }

    pub fn seek(&mut self, pos: usize) -> Result<(), BinaryReadError> {
        if pos > self.data.len() {
            return Err(BinaryReadError::UnexpectedEof {
                requested: pos.saturating_sub(self.cursor),
                available: self.remaining(),
                position: self.cursor,
            });
        }
        self.cursor = pos;
        Ok(())
    }

    pub fn skip(&mut self, count: usize) -> Result<(), BinaryReadError> {
        let new_pos =
            self.cursor
                .checked_add(count)
                .ok_or_else(|| BinaryReadError::UnexpectedEof {
                    requested: count,
                    available: self.remaining(),
                    position: self.cursor,
                })?;
        self.seek(new_pos)
    }

    /// Skips padding bytes until the cursor is aligned to `alignment` bytes.
    pub fn align(&mut self, alignment: usize) -> Result<(), BinaryReadError> {
        if alignment == 0 || (alignment & (alignment - 1)) != 0 {
            return Err(BinaryReadError::InvalidAlignment {
                alignment,
                position: self.cursor,
            });
        }
        let remainder = self.cursor % alignment;
        if remainder != 0 {
            let padding = alignment - remainder;
            self.skip(padding)?;
        }
        Ok(())
    }

    pub fn read_slice(&mut self, len: usize) -> Result<&'a [u8], BinaryReadError> {
        if self.remaining() < len {
            return Err(BinaryReadError::UnexpectedEof {
                requested: len,
                available: self.remaining(),
                position: self.cursor,
            });
        }
        let start = self.cursor;
        self.cursor += len;
        Ok(&self.data[start..start + len])
    }

    pub fn read_u8(&mut self) -> Result<u8, BinaryReadError> {
        let slice = self.read_slice(1)?;
        Ok(slice[0])
    }

    pub fn read_i8(&mut self) -> Result<i8, BinaryReadError> {
        let b = self.read_u8()?;
        Ok(b as i8)
    }

    pub fn read_u16(&mut self) -> Result<u16, BinaryReadError> {
        let bytes = self.read_slice(2)?;
        let arr = [bytes[0], bytes[1]];
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes(arr),
            Endian::Big => u16::from_be_bytes(arr),
        })
    }

    pub fn read_i16(&mut self) -> Result<i16, BinaryReadError> {
        let bytes = self.read_slice(2)?;
        let arr = [bytes[0], bytes[1]];
        Ok(match self.endian {
            Endian::Little => i16::from_le_bytes(arr),
            Endian::Big => i16::from_be_bytes(arr),
        })
    }

    pub fn read_u32(&mut self) -> Result<u32, BinaryReadError> {
        let bytes = self.read_slice(4)?;
        let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(arr),
            Endian::Big => u32::from_be_bytes(arr),
        })
    }

    pub fn read_i32(&mut self) -> Result<i32, BinaryReadError> {
        let bytes = self.read_slice(4)?;
        let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
        Ok(match self.endian {
            Endian::Little => i32::from_le_bytes(arr),
            Endian::Big => i32::from_be_bytes(arr),
        })
    }

    pub fn read_u64(&mut self) -> Result<u64, BinaryReadError> {
        let bytes = self.read_slice(8)?;
        let arr: [u8; 8] = bytes
            .try_into()
            .map_err(|_| BinaryReadError::UnexpectedEof {
                requested: 8,
                available: self.remaining(),
                position: self.cursor,
            })?;
        Ok(match self.endian {
            Endian::Little => u64::from_le_bytes(arr),
            Endian::Big => u64::from_be_bytes(arr),
        })
    }

    pub fn read_i64(&mut self) -> Result<i64, BinaryReadError> {
        let bytes = self.read_slice(8)?;
        let arr: [u8; 8] = bytes
            .try_into()
            .map_err(|_| BinaryReadError::UnexpectedEof {
                requested: 8,
                available: self.remaining(),
                position: self.cursor,
            })?;
        Ok(match self.endian {
            Endian::Little => i64::from_le_bytes(arr),
            Endian::Big => i64::from_be_bytes(arr),
        })
    }

    pub fn read_f32(&mut self) -> Result<f32, BinaryReadError> {
        let bits = self.read_u32()?;
        Ok(f32::from_bits(bits))
    }

    pub fn read_f64(&mut self) -> Result<f64, BinaryReadError> {
        let bits = self.read_u64()?;
        Ok(f64::from_bits(bits))
    }

    pub fn read_vec2(&mut self) -> Result<[f32; 2], BinaryReadError> {
        Ok([self.read_f32()?, self.read_f32()?])
    }

    pub fn read_vec3(&mut self) -> Result<[f32; 3], BinaryReadError> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    pub fn read_quat(&mut self) -> Result<[f32; 4], BinaryReadError> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    pub fn read_fourcc(&mut self) -> Result<[u8; 4], BinaryReadError> {
        let slice = self.read_slice(4)?;
        Ok([slice[0], slice[1], slice[2], slice[3]])
    }

    pub fn read_c_string(&mut self) -> Result<&'a str, BinaryReadError> {
        let start = self.cursor;
        let mut idx = start;
        while idx < self.data.len() {
            if self.data[idx] == 0 {
                let slice = &self.data[start..idx];
                self.cursor = idx + 1;
                return std::str::from_utf8(slice)
                    .map_err(|_| BinaryReadError::InvalidUtf8 { position: start });
            }
            idx += 1;
        }
        Err(BinaryReadError::NullTerminatorNotFound { position: start })
    }
}

/// In-memory or serialized `.pak` archive mount implementing `foreplay_ir::PortArchiveMount`.
///
/// Backed by zero-copy `Arc<[u8]>` + validated byte ranges (`BTreeMap<String, Range<usize>>`)
/// when deserialized via [`SimplePakMount::from_bytes`] / [`SimplePakMount::from_arc`],
/// preventing overlapping-TOC RAM amplification bombs.
#[derive(Clone, Debug)]
pub struct SimplePakMount {
    backing: Arc<[u8]>,
    slices: BTreeMap<String, Range<usize>>,
    owned: BTreeMap<String, Vec<u8>>,
}

impl Default for SimplePakMount {
    fn default() -> Self {
        Self {
            backing: Arc::from([]),
            slices: BTreeMap::new(),
            owned: BTreeMap::new(),
        }
    }
}

impl PartialEq for SimplePakMount {
    fn eq(&self, other: &Self) -> bool {
        let keys_a = self.list_entries();
        let keys_b = other.list_entries();
        if keys_a != keys_b {
            return false;
        }
        keys_a.iter().all(|k| self.get(k) == other.get(k))
    }
}

const SPAK_MAGIC: &[u8; 4] = b"SPAK";

impl SimplePakMount {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_entries(entries: impl IntoIterator<Item = (String, Vec<u8>)>) -> Self {
        let mut owned = BTreeMap::new();
        for (path, bytes) in entries {
            let normalized = Self::normalize_path(&path);
            owned.insert(normalized, bytes);
        }
        Self {
            backing: Arc::from([]),
            slices: BTreeMap::new(),
            owned,
        }
    }

    pub fn insert(&mut self, path: impl Into<String>, bytes: Vec<u8>) {
        let norm = Self::normalize_path(&path.into());
        self.slices.remove(&norm);
        self.owned.insert(norm, bytes);
    }

    pub fn contains(&self, path: &str) -> bool {
        let norm = Self::normalize_path(path);
        self.slices.contains_key(&norm) || self.owned.contains_key(&norm)
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        let norm = Self::normalize_path(path);
        if let Some(range) = self.slices.get(&norm) {
            self.backing.get(range.clone())
        } else {
            self.owned.get(&norm).map(Vec::as_slice)
        }
    }

    /// Returns the total size in bytes of the shared zero-copy backing buffer.
    #[must_use]
    pub fn backing_len(&self) -> usize {
        self.backing.len()
    }

    fn normalize_path(path: &str) -> String {
        let mut s = path.trim();
        if let Some(stripped) = s.strip_prefix("port://") {
            s = stripped;
        }
        s.trim_start_matches('/').to_string()
    }

    fn collect_sorted_entries(&self) -> Vec<(&str, &[u8])> {
        let mut combined: BTreeMap<&str, &[u8]> = BTreeMap::new();
        for (name, range) in &self.slices {
            if let Some(slice) = self.backing.get(range.clone()) {
                combined.insert(name.as_str(), slice);
            }
        }
        for (name, data) in &self.owned {
            combined.insert(name.as_str(), data.as_slice());
        }
        combined.into_iter().collect()
    }

    /// Serializes entries into binary `.pak` format with header, table of contents, and payloads.
    pub fn build_pak(&self, endian: Endian) -> Vec<u8> {
        let entries = self.collect_sorted_entries();
        let mut out = Vec::new();
        out.extend_from_slice(SPAK_MAGIC);
        match endian {
            Endian::Little => out.push(1),
            Endian::Big => out.push(2),
        }
        out.push(0); // reserved
        out.push(0); // reserved
        out.push(0); // reserved

        let entry_count = u32::try_from(entries.len()).unwrap_or(u32::MAX);
        let count_bytes = match endian {
            Endian::Little => entry_count.to_le_bytes(),
            Endian::Big => entry_count.to_be_bytes(),
        };
        out.extend_from_slice(&count_bytes);

        let mut toc_size = 0usize;
        for (name, _) in &entries {
            toc_size = toc_size.saturating_add(SPAK_MIN_TOC_ENTRY_BYTES + name.len());
        }

        let payload_base = out.len().saturating_add(toc_size);
        let mut current_offset = u32::try_from(payload_base).unwrap_or(u32::MAX);

        let mut payloads = Vec::new();

        for (name, data) in entries {
            let name_bytes = name.as_bytes();
            let name_len = u16::try_from(name_bytes.len()).unwrap_or(u16::MAX);
            let name_len_bytes = match endian {
                Endian::Little => name_len.to_le_bytes(),
                Endian::Big => name_len.to_be_bytes(),
            };
            out.extend_from_slice(&name_len_bytes);
            out.extend_from_slice(&name_bytes[..usize::from(name_len)]);

            let offset_bytes = match endian {
                Endian::Little => current_offset.to_le_bytes(),
                Endian::Big => current_offset.to_be_bytes(),
            };
            out.extend_from_slice(&offset_bytes);

            let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
            let size_bytes = match endian {
                Endian::Little => size.to_le_bytes(),
                Endian::Big => size.to_be_bytes(),
            };
            out.extend_from_slice(&size_bytes);

            payloads.extend_from_slice(data);
            current_offset = current_offset.saturating_add(size);
        }

        out.extend_from_slice(&payloads);
        out
    }

    /// Deserializes a `.pak` binary byte stream into a zero-copy `SimplePakMount`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BinaryReadError> {
        Self::from_arc(Arc::from(bytes))
    }

    /// Deserializes a `.pak` from an existing shared `Arc<[u8]>` with zero payload copies.
    pub fn from_arc(backing: Arc<[u8]>) -> Result<Self, BinaryReadError> {
        let bytes: &[u8] = &backing;
        let mut reader = BinaryReader::new(bytes, Endian::Little);
        let magic = reader.read_fourcc()?;
        if &magic != SPAK_MAGIC {
            return Err(BinaryReadError::CorruptArchive(format!(
                "invalid magic {magic:?}, expected {SPAK_MAGIC:?}"
            )));
        }

        let endian_flag = reader.read_u8()?;
        let endian = match endian_flag {
            1 => Endian::Little,
            2 => Endian::Big,
            other => {
                return Err(BinaryReadError::CorruptArchive(format!(
                    "unknown endian flag {other}"
                )));
            }
        };
        reader.set_endian(endian);

        // Skip 3 reserved bytes
        reader.skip(3)?;

        let raw_entry_count = reader.read_u32()?;
        let entry_count = usize::try_from(raw_entry_count).map_err(|_| {
            BinaryReadError::UnexpectedEof {
                requested: usize::MAX,
                available: reader.remaining(),
                position: reader.position(),
            }
        })?;
        let max_possible_entries = reader.remaining() / SPAK_MIN_TOC_ENTRY_BYTES;
        if entry_count > max_possible_entries {
            return Err(BinaryReadError::UnexpectedEof {
                requested: entry_count.saturating_mul(SPAK_MIN_TOC_ENTRY_BYTES),
                available: reader.remaining(),
                position: reader.position(),
            });
        }

        let mut slices: BTreeMap<String, Range<usize>> = BTreeMap::new();
        for _ in 0..entry_count {
            let name_len = usize::from(reader.read_u16()?);
            let name_bytes = reader.read_slice(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| BinaryReadError::CorruptArchive("invalid utf-8 entry name".into()))?;
            let offset_u32 = reader.read_u32()?;
            let size_u32 = reader.read_u32()?;
            let offset = usize::try_from(offset_u32).map_err(|_| {
                BinaryReadError::CorruptArchive(format!(
                    "entry '{name}' offset {offset_u32} overflows usize"
                ))
            })?;
            let size = usize::try_from(size_u32).map_err(|_| {
                BinaryReadError::CorruptArchive(format!(
                    "entry '{name}' size {size_u32} overflows usize"
                ))
            })?;
            let end = offset.checked_add(size).ok_or_else(|| {
                BinaryReadError::CorruptArchive(format!(
                    "entry '{name}' offset+size overflow ({offset}+{size})"
                ))
            })?;
            if end > bytes.len() {
                return Err(BinaryReadError::CorruptArchive(format!(
                    "entry '{name}' payload out of bounds ({offset}+{size} > {})",
                    bytes.len()
                )));
            }
            slices.insert(Self::normalize_path(name), offset..end);
        }

        Ok(Self {
            backing,
            slices,
            owned: BTreeMap::new(),
        })
    }
}

impl PortArchiveMount for SimplePakMount {
    fn scheme_prefix(&self) -> &str {
        "port://"
    }

    fn list_entries(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .slices
            .keys()
            .chain(self.owned.keys())
            .cloned()
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    fn read_bytes(&self, virtual_path: &str) -> Result<Vec<u8>, String> {
        let norm = Self::normalize_path(virtual_path);
        self.get(&norm)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| format!("file not found in pak: '{norm}'"))
    }
}

/// Filesystem directory-backed clean-room archive mount (`port://`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DirectoryPortMount {
    base_dir: PathBuf,
}

impl DirectoryPortMount {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
        }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    fn sanitize_relative_path(&self, virtual_path: &str) -> Result<PathBuf, String> {
        let mut s = virtual_path.trim();
        if let Some(stripped) = s.strip_prefix("port://") {
            s = stripped;
        }
        let stripped = s.trim_start_matches('/');
        let rel_path = Path::new(stripped);

        // Lexical traversal check
        for component in rel_path.components() {
            match component {
                Component::Normal(_) | Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("path traversal rejected: '{virtual_path}'"));
                }
            }
        }

        // Canonicalize both root and target to defeat symlink escapes
        let canonical_root = std::fs::canonicalize(&self.base_dir).map_err(|err| {
            format!(
                "failed to canonicalize mount root {:?}: {err}",
                self.base_dir
            )
        })?;
        let candidate = self.base_dir.join(rel_path);
        let canonical_target = std::fs::canonicalize(&candidate)
            .map_err(|err| format!("failed resolving {candidate:?}: {err}"))?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(format!(
                "symlink escape rejected for '{virtual_path}': target leaves mount root"
            ));
        }

        Ok(canonical_target)
    }

    fn collect_files_recursive(
        dir: &Path,
        canonical_base: &Path,
        depth: usize,
        ancestry: &mut BTreeSet<PathBuf>,
        list: &mut Vec<String>,
    ) {
        if depth > MAX_DIR_DEPTH {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_symlink() {
                // Only follow symlinks that resolve strictly inside canonical_base and are not
                // already on the current recursion ancestry (rejects true cycles while still
                // enumerating valid non-cyclic symlink aliases under their virtual paths).
                let Ok(canonical_target) = std::fs::canonicalize(&p) else {
                    continue;
                };
                if !canonical_target.starts_with(canonical_base) {
                    continue;
                }
                if canonical_target.is_dir() {
                    if ancestry.insert(canonical_target.clone()) {
                        Self::collect_files_recursive(
                            &p,
                            canonical_base,
                            depth + 1,
                            ancestry,
                            list,
                        );
                        ancestry.remove(&canonical_target);
                    }
                } else if canonical_target.is_file()
                    && let Ok(rel) = p.strip_prefix(canonical_base)
                {
                    list.push(rel.to_string_lossy().to_string());
                }
            } else if ft.is_dir() {
                if let Ok(canonical_dir) = std::fs::canonicalize(&p)
                    && canonical_dir.starts_with(canonical_base)
                    && ancestry.insert(canonical_dir.clone())
                {
                    Self::collect_files_recursive(
                        &p,
                        canonical_base,
                        depth + 1,
                        ancestry,
                        list,
                    );
                    ancestry.remove(&canonical_dir);
                }
            } else if ft.is_file()
                && let Ok(rel) = p.strip_prefix(canonical_base)
            {
                list.push(rel.to_string_lossy().to_string());
            }
        }
    }
}

impl PortArchiveMount for DirectoryPortMount {
    fn scheme_prefix(&self) -> &str {
        "port://"
    }

    fn list_entries(&self) -> Vec<String> {
        let Ok(canonical_root) = std::fs::canonicalize(&self.base_dir) else {
            return Vec::new();
        };
        let mut ancestry = BTreeSet::new();
        ancestry.insert(canonical_root.clone());
        let mut list = Vec::new();
        Self::collect_files_recursive(
            &canonical_root,
            &canonical_root,
            0,
            &mut ancestry,
            &mut list,
        );
        list.sort();
        list
    }

    fn read_bytes(&self, virtual_path: &str) -> Result<Vec<u8>, String> {
        let full_path = self.sanitize_relative_path(virtual_path)?;
        std::fs::read(&full_path).map_err(|err| format!("failed reading {full_path:?}: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_reader_little_and_big_endian() {
        let data = [
            0x01, 0x02, 0x03, 0x04, // u32
            0x42, 0x2a, 0x00, 0x00, // f32: 42.5 in BE
            0x48, 0x65, 0x6c, 0x6c, 0x6f, 0x00, // "Hello\0"
            0xaa, 0xbb, // trailing
        ];

        // Little endian
        let mut r_le = BinaryReader::new(&data, Endian::Little);
        assert_eq!(r_le.read_u32().unwrap(), 0x04030201);

        // Big endian (PowerPC / Xbox 360)
        let mut r_be = BinaryReader::new(&data, Endian::Big);
        assert_eq!(r_be.read_u32().unwrap(), 0x01020304);
        let f = r_be.read_f32().unwrap();
        assert_eq!(f, 42.5);
        let s = r_be.read_c_string().unwrap();
        assert_eq!(s, "Hello");
    }

    #[test]
    fn binary_reader_alignment_and_bounds_check() {
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut reader = BinaryReader::new(&data, Endian::Little);
        assert_eq!(reader.read_u8().unwrap(), 1);
        assert_eq!(reader.position(), 1);
        reader.align(4).unwrap();
        assert_eq!(reader.position(), 4);
        assert_eq!(reader.read_u32().unwrap(), 0x08070605);
        assert!(reader.is_eof());
        assert!(reader.read_u8().is_err());
    }

    #[test]
    fn simple_pak_mount_roundtrip() {
        let mut mount = SimplePakMount::new();
        mount.insert("tracks/plaza.fscn", b"scene plaza".to_vec());
        mount.insert("models/skater.glb", b"glTF binary dummy".to_vec());

        // Test PortArchiveMount interface
        assert_eq!(mount.scheme_prefix(), "port://");
        let entries = mount.list_entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            mount.read_bytes("port://tracks/plaza.fscn").unwrap(),
            b"scene plaza"
        );

        // Build and parse PAK (test big-endian format)
        let pak_bytes = mount.build_pak(Endian::Big);
        let parsed_mount = SimplePakMount::from_bytes(&pak_bytes).unwrap();
        assert_eq!(
            parsed_mount.read_bytes("tracks/plaza.fscn").unwrap(),
            b"scene plaza"
        );
        assert_eq!(
            parsed_mount.read_bytes("models/skater.glb").unwrap(),
            b"glTF binary dummy"
        );
    }

    #[test]
    fn binary_reader_hostile_and_truncated_inputs_never_panic() {
        // Truncated buffer
        let truncated = [0xde, 0xad];
        let mut reader = BinaryReader::new(&truncated, Endian::Big);
        assert_eq!(reader.read_u16().unwrap(), 0xdead);
        // Expecting u32 when only 0 bytes remaining
        assert!(matches!(
            reader.read_u32(),
            Err(BinaryReadError::UnexpectedEof { .. })
        ));
        assert!(matches!(
            reader.read_vec3(),
            Err(BinaryReadError::UnexpectedEof { .. })
        ));

        // Unclosed C string
        let no_null = b"NotTerminated";
        let mut str_reader = BinaryReader::new(no_null, Endian::Big);
        assert!(matches!(
            str_reader.read_c_string(),
            Err(BinaryReadError::NullTerminatorNotFound { .. })
        ));

        // Corrupt PAK magic
        let bad_magic = b"NOPE\x02\0\0\0\x00\x00\x00\x01";
        assert!(matches!(
            SimplePakMount::from_bytes(bad_magic),
            Err(BinaryReadError::CorruptArchive(_))
        ));

        // Corrupt PAK with out-of-bounds payload offset
        let mut pak_bytes =
            SimplePakMount::from_entries(vec![("test.txt".into(), b"data".to_vec())])
                .build_pak(Endian::Big);
        // Tamper with data length to truncate
        pak_bytes.truncate(pak_bytes.len() - 3);
        assert!(SimplePakMount::from_bytes(&pak_bytes).is_err());
    }

    #[test]
    fn hostile_12_byte_u32_max_pak_rejected_without_oom() {
        // 12-byte SPAK with entry_count = u32::MAX (previously triggered ~160 GB Vec::with_capacity OOM)
        // Must return UnexpectedEof (matching foreplay-verifier's archive_pak_binary_reader_fuzz contract).
        let bomb_le: [u8; 12] = [
            b'S', b'P', b'A', b'K', 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff,
        ];
        assert!(matches!(
            SimplePakMount::from_bytes(&bomb_le),
            Err(BinaryReadError::UnexpectedEof {
                available: 0,
                position: 12,
                ..
            })
        ));

        let bomb_be: [u8; 12] = [
            b'S', b'P', b'A', b'K', 2, 0, 0, 0, 0xff, 0xff, 0xff, 0xff,
        ];
        assert!(matches!(
            SimplePakMount::from_bytes(&bomb_be),
            Err(BinaryReadError::UnexpectedEof {
                available: 0,
                position: 12,
                ..
            })
        ));

        // 1M-entry short buffer (exact archive_pak_binary_reader_fuzz case)
        let mut bomb_1m = Vec::new();
        bomb_1m.extend_from_slice(SPAK_MAGIC);
        bomb_1m.push(1);
        bomb_1m.extend_from_slice(&[0, 0, 0]);
        bomb_1m.extend_from_slice(&1_000_000u32.to_le_bytes());
        assert!(matches!(
            SimplePakMount::from_bytes(&bomb_1m),
            Err(BinaryReadError::UnexpectedEof {
                requested: 10_000_000,
                available: 0,
                position: 12,
            })
        ));
    }

    #[test]
    fn hostile_overlapping_toc_pak_zero_copy_no_ram_amplification() {
        // Craft a ~1.1 MiB archive whose 4,096 TOC entries all alias the same 1 MiB payload.
        // Old implementation copied 4,096 x 1 MiB = 4 GiB; zero-copy Arc<[u8]> keeps ~1.1 MiB total.
        let payload_len: usize = 1024 * 1024;
        let entry_count: usize = 4096;
        let names: Vec<String> = (0..entry_count).map(|i| format!("e{i:04}.bin")).collect();
        let toc_bytes: usize = names
            .iter()
            .map(|n| SPAK_MIN_TOC_ENTRY_BYTES + n.len())
            .sum();
        let payload_offset = 12 + toc_bytes;

        let mut buf = Vec::with_capacity(payload_offset + payload_len);
        buf.extend_from_slice(SPAK_MAGIC);
        buf.push(1); // little-endian
        buf.extend_from_slice(&[0, 0, 0]);
        buf.extend_from_slice(&(entry_count as u32).to_le_bytes());

        for name in &names {
            buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(payload_offset as u32).to_le_bytes());
            buf.extend_from_slice(&(payload_len as u32).to_le_bytes());
        }
        buf.resize(payload_offset + payload_len, 0xAB);

        let mount = SimplePakMount::from_bytes(&buf).expect("overlapping zero-copy pak loads");
        assert_eq!(mount.backing_len(), buf.len());
        let s0 = mount.get("e0000.bin").expect("entry 0 present");
        let s_last = mount.get("e4095.bin").expect("last entry present");
        assert_eq!(s0.len(), payload_len);
        assert!(std::ptr::eq(s0.as_ptr(), s_last.as_ptr()));
    }

    #[cfg(unix)]
    #[test]
    fn directory_port_mount_rejects_symlink_escape_and_symlink_cycles() {
        use std::os::unix::fs::symlink;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "foreplay_dir_mount_sec_{}_{}",
            std::process::id(),
            nanos
        ));
        let root = base.join("mount_root");
        let outside = base.join("outside_secret.txt");
        std::fs::create_dir_all(root.join("sub")).expect("mkdir");
        std::fs::write(root.join("legit.txt"), b"ok").expect("write legit");
        std::fs::write(&outside, b"TOP_SECRET").expect("write secret");

        // Escape symlink pointing outside root
        symlink(&outside, root.join("escape.txt")).expect("escape symlink");
        // Directory cycle symlink pointing back to root
        symlink(&root, root.join("sub/loop_to_root")).expect("cycle symlink");

        let mount = DirectoryPortMount::new(&root);
        assert_eq!(mount.read_bytes("port://legit.txt").unwrap(), b"ok");
        assert!(
            mount.read_bytes("port://escape.txt").is_err(),
            "symlink escaping mount root must be rejected"
        );
        assert!(
            mount.read_bytes("port://../outside_secret.txt").is_err(),
            "parent traversal must be rejected"
        );

        let entries = mount.list_entries();
        assert!(entries.contains(&"legit.txt".to_string()));
        assert!(
            !entries.contains(&"escape.txt".to_string()),
            "escaping symlink must not be enumerated"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn directory_port_mount_enumerates_non_cyclic_symlink_aliases_and_rejects_cycles() {
        use std::os::unix::fs::symlink;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "foreplay_dir_mount_alias_{}_{}",
            std::process::id(),
            nanos
        ));
        let root = base.join("mount_root");
        std::fs::create_dir_all(root.join("real")).expect("mkdir");
        std::fs::write(root.join("real/file.txt"), b"payload").expect("write real file");

        // Valid internal alias pointing to sibling directory
        symlink(root.join("real"), root.join("alias")).expect("alias symlink");
        // True cycle inside real/ back to itself and back to root
        symlink(root.join("real"), root.join("real/self_loop")).expect("self loop");
        symlink(&root, root.join("real/loop_to_root")).expect("root loop");

        let mount = DirectoryPortMount::new(&root);
        let entries = mount.list_entries();
        assert!(
            entries.contains(&"real/file.txt".to_string()),
            "real/file.txt must be listed, got {entries:?}"
        );
        assert!(
            entries.contains(&"alias/file.txt".to_string()),
            "alias/file.txt must be listed alongside real/file.txt, got {entries:?}"
        );
        assert_eq!(mount.read_bytes("port://real/file.txt").unwrap(), b"payload");
        assert_eq!(
            mount.read_bytes("port://alias/file.txt").unwrap(),
            b"payload"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
