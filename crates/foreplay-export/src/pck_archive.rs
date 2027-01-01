// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3 only.

//! Godot 4 `.pck` (`GDPC` v2 & v3) Binary Pack Codec, Multi-Pack DLC/Mod Overlay VFS,
//! Pure-Rust MD5/SHA-256 Integrity Verification, and Godot `ConfigFile` / `export_presets.cfg`
//! INI Variant Serializer.
//!
//! - `Mirrors PCKPacker / FileAccessPack / PackedData (core/io/file_access_pack.h/.cpp)`
//! - `Mirrors ConfigFile (core/io/config_file.h/.cpp)`
//! - `Mirrors VariantParser / VariantWriter (core/variant/variant_parser.cpp)`

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// Primary Godot `.pck` header magic (`"GDPC"`, `0x43504447` little-endian).
pub const GDPC_MAGIC: &[u8; 4] = b"GDPC";
/// Self-contained executable embedded pack footer magic (`"PACK"`).
pub const PCK_EMBEDDED_TRAILER_MAGIC_PACK: &[u8; 4] = b"PACK";
/// Upstream Godot self-contained executable embedded pack footer magic (`"GDPC"`).
pub const PCK_EMBEDDED_TRAILER_MAGIC_GDPC: &[u8; 4] = b"GDPC";

/// Pack header flag: directory table is encrypted.
pub const PACK_DIR_ENCRYPTED: u32 = 1 << 0;
/// Pack header flag: `file_base` is relative to the pack header start.
pub const PACK_REL_FILEBASE: u32 = 1 << 1;
/// Pack header flag: sparse / patch overlay bundle.
pub const PACK_SPARSE_BUNDLE: u32 = 1 << 2;

/// Entry flag: file payload is encrypted.
pub const PACK_FILE_ENCRYPTED: u32 = 1 << 0;
/// Entry flag: sparse patch removal tombstone (deletes file from lower overlay layers).
pub const PACK_FILE_REMOVAL: u32 = 1 << 1;
/// Entry flag: explicit sparse directory marker (zero-length payload).
pub const PACK_FILE_SPARSE_DIR: u32 = 1 << 2;

/// Size in bytes of a `GDPC` v2 header (`magic + 5*u32 + file_base:u64 + 16*u32`).
pub const PCK_V2_HEADER_SIZE: usize = 96;
/// Size in bytes of a `GDPC` v3 header (`v2 + dir_offset:u64`).
pub const PCK_V3_HEADER_SIZE: usize = 104;
/// Size in bytes of the embedded executable trailer (`pck_size:u64 + magic:4`).
pub const PCK_EMBEDDED_TRAILER_SIZE: usize = 12;

/// Supported Godot `.pck` format revisions.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PckFormatVersion {
    /// Godot 4.0–4.4 `.pck` format v2 (directory immediately follows header).
    #[default]
    V2 = 2,
    /// Godot 4.5+ `.pck` format v3 (relocatable `dir_offset`, streaming-friendly layout).
    V3 = 3,
}

impl PckFormatVersion {
    /// Parse raw `u32` version number from binary header.
    pub fn from_u32(v: u32) -> Result<Self, PckError> {
        match v {
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            other => Err(PckError::UnsupportedVersion(other)),
        }
    }
}

/// Footer magic written at the end of a self-contained embedded executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EmbeddedTrailerMagic {
    /// Explicit `"PACK"` 4-byte trailer magic.
    #[default]
    Pack,
    /// Upstream Godot `"GDPC"` 4-byte trailer magic.
    Gdpc,
}

impl EmbeddedTrailerMagic {
    /// Return the exact 4-byte trailer magic slice.
    #[must_use]
    pub const fn as_bytes(self) -> &'static [u8; 4] {
        match self {
            Self::Pack => PCK_EMBEDDED_TRAILER_MAGIC_PACK,
            Self::Gdpc => PCK_EMBEDDED_TRAILER_MAGIC_GDPC,
        }
    }
}

/// Errors produced by `.pck` binary packing, unpacking, integrity checking, or VFS operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum PckError {
    #[error("invalid GDPC magic bytes: expected 'GDPC', got {0:?}")]
    InvalidMagic(Vec<u8>),
    #[error("unsupported .pck format version: {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),
    #[error("unexpected end of .pck stream at offset {offset} (needed {needed} bytes)")]
    UnexpectedEof { offset: usize, needed: usize },
    #[error("invalid or unsafe resource path: '{0}'")]
    InvalidPath(String),
    #[error("corrupt .pck archive: {0}")]
    CorruptArchive(String),
    #[error("MD5 integrity mismatch for '{path}': expected {expected}, actual {actual}")]
    Md5Mismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("SHA-256 integrity mismatch for '{path}': expected {expected}, actual {actual}")]
    Sha256Mismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("resource not found in VFS: '{0}'")]
    NotFound(String),
    #[error("encrypted .pck directory or entry is not supported without key: '{0}'")]
    EncryptedUnsupported(String),
    #[error("I/O error: {0}")]
    Io(String),
}

// ----------------------------------------------------------------------------
// Zero-Dependency Pure-Rust Cryptographic Hashes (RFC 1321 MD5 & FIPS 180-4 SHA-256)
// ----------------------------------------------------------------------------

/// Encode bytes as lowercase hexadecimal string.
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[inline]
fn finish_digest_tail<const BE_LEN: bool>(input: &[u8], mut compress_block: impl FnMut(&[u8])) {
    let mut chunks = input.chunks_exact(64);
    for chunk in &mut chunks {
        compress_block(chunk);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let two_blocks = rem.len() >= 56;
    let len_off = if two_blocks { 120 } else { 56 };
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let len_bytes = if BE_LEN {
        bit_len.to_be_bytes()
    } else {
        bit_len.to_le_bytes()
    };
    tail[len_off..len_off + 8].copy_from_slice(&len_bytes);
    compress_block(&tail[..64]);
    if two_blocks {
        compress_block(&tail[64..128]);
    }
}

/// Pure-Rust RFC 1321 MD5 digest (`16` bytes) used for Godot `.pck` entry verification.
#[must_use]
pub fn md5_digest(input: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76a_a478,
        0xe8c7_b756,
        0x2420_70db,
        0xc1bd_ceee,
        0xf57c_0faf,
        0x4787_c62a,
        0xa830_4613,
        0xfd46_9501,
        0x6980_98d8,
        0x8b44_f7af,
        0xffff_5bb1,
        0x895c_d7be,
        0x6b90_1122,
        0xfd98_7193,
        0xa679_438e,
        0x49b4_0821,
        0xf61e_2562,
        0xc040_b340,
        0x265e_5a51,
        0xe9b6_c7aa,
        0xd62f_105d,
        0x0244_1453,
        0xd8a1_e681,
        0xe7d3_fbc8,
        0x21e1_cde6,
        0xc337_07d6,
        0xf4d5_0d87,
        0x455a_14ed,
        0xa9e3_e905,
        0xfcef_a3f8,
        0x676f_02d9,
        0x8d2a_4c8a,
        0xfffa_3942,
        0x8771_f681,
        0x6d9d_6122,
        0xfde5_380c,
        0xa4be_ea44,
        0x4bde_cfa9,
        0xf6bb_4b60,
        0xbebf_bc70,
        0x289b_7ec6,
        0xeaa1_27fa,
        0xd4ef_3085,
        0x0488_1d05,
        0xd9d4_d039,
        0xe6db_99e5,
        0x1fa2_7cf8,
        0xc4ac_5665,
        0xf429_2244,
        0x432a_ff97,
        0xab94_23a7,
        0xfc93_a039,
        0x655b_59c3,
        0x8f0c_cc92,
        0xffef_f47d,
        0x8584_5dd1,
        0x6fa8_7e4f,
        0xfe2c_e6e0,
        0xa301_4314,
        0x4e08_11a1,
        0xf753_7e82,
        0xbd3a_f235,
        0x2ad7_d2bb,
        0xeb86_d391,
    ];

    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    finish_digest_tail::<false>(input, |chunk| {
        let mut m = [0u32; 16];
        for (slot, word) in m.iter_mut().zip(chunk.chunks_exact(4)) {
            *slot = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        }

        let mut a = a0;
        let mut b = b0;
        let mut c = c0;
        let mut d = d0;

        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    });

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (`32` bytes) for cryptographic pack & VFS integrity.
#[must_use]
pub fn sha256_digest(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    finish_digest_tail::<true>(input, |chunk| {
        let mut w = [0u32; 64];
        for (slot, word) in w[..16].iter_mut().zip(chunk.chunks_exact(4)) {
            *slot = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    });

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ----------------------------------------------------------------------------
// Godot .pck (`GDPC` v2 & v3) Binary Pack Codec
// ----------------------------------------------------------------------------

/// Normalize and validate a Godot resource path (`res://foo/bar` -> `foo/bar`).
pub fn normalize_pck_path(raw: &str) -> Result<String, PckError> {
    let trimmed = raw
        .trim()
        .strip_prefix("res://")
        .unwrap_or(raw.trim())
        .trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('\\') {
        return Err(PckError::InvalidPath(raw.to_string()));
    }
    let mut out = String::with_capacity(trimmed.len());
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(PckError::InvalidPath(raw.to_string()));
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(seg);
    }
    if out.is_empty() {
        return Err(PckError::InvalidPath(raw.to_string()));
    }
    Ok(out)
}

/// Parsed Godot `.pck` binary header (`GDPC` v2 or v3).
///
/// `Mirrors PackedSourcePCK::try_open_pack (core/io/file_access_pack.cpp)`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PckHeader {
    pub format_version: PckFormatVersion,
    pub engine_version: [u32; 3],
    pub flags: u32,
    pub file_base: u64,
    /// Directory byte offset relative to pack start (`96` for v2, explicit `u64` for v3).
    pub dir_offset: u64,
    /// Start offset of the `GDPC` magic within the enclosing file/executable.
    pub pack_start_offset: u64,
}

/// Single entry inside a Godot `.pck` directory table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PckFileEntry {
    /// Canonical relative resource path (without `res://` prefix).
    pub path: String,
    /// Byte offset relative to `file_base` (or absolute if `PACK_REL_FILEBASE` is unset).
    pub offset: u64,
    /// Exact byte length of payload.
    pub size: u64,
    /// 16-byte RFC 1321 MD5 digest of payload bytes.
    pub md5: [u8; 16],
    /// Entry flags (`PACK_FILE_ENCRYPTED`, `PACK_FILE_REMOVAL`, `PACK_FILE_SPARSE_DIR`).
    pub flags: u32,
}

impl PckFileEntry {
    /// Returns `true` if this entry marks a sparse removal tombstone.
    #[must_use]
    pub const fn is_removal(&self) -> bool {
        (self.flags & PACK_FILE_REMOVAL) != 0
    }

    /// Returns `true` if this entry marks an explicit sparse directory.
    #[must_use]
    pub const fn is_sparse_dir(&self) -> bool {
        (self.flags & PACK_FILE_SPARSE_DIR) != 0
    }

    /// Returns `true` if this entry is flagged as encrypted.
    #[must_use]
    pub const fn is_encrypted(&self) -> bool {
        (self.flags & PACK_FILE_ENCRYPTED) != 0
    }
}

/// Options controlling deterministic `.pck` serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PckPackOptions {
    pub format_version: PckFormatVersion,
    pub engine_version: [u32; 3],
    /// Byte alignment for `file_base` and every entry payload (power-of-two, default `32`).
    pub alignment: u64,
    /// Emit `PACK_REL_FILEBASE` header flag (default `true`).
    pub relative_filebase: bool,
    /// Emit `PACK_SPARSE_BUNDLE` header flag when pack contains sparse dirs/tombstones.
    pub sparse_bundle: bool,
}

impl Default for PckPackOptions {
    fn default() -> Self {
        Self {
            format_version: PckFormatVersion::V2,
            engine_version: [4, 4, 0],
            alignment: 32,
            relative_filebase: true,
            sparse_bundle: false,
        }
    }
}

/// Pending file, removal tombstone, or sparse directory queued inside [`PckPacker`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingEntry {
    File { data: Vec<u8>, flags: u32 },
    Removal,
    SparseDir,
}

/// Deterministic Godot 4 `.pck` archive writer (`GDPC` v2 & v3 + embedded executable trailer).
///
/// `Mirrors PCKPacker (core/io/pck_packer.h/.cpp)`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PckPacker {
    options: PckPackOptions,
    entries: BTreeMap<String, PendingEntry>,
}

impl Default for PckPacker {
    fn default() -> Self {
        Self::new(PckPackOptions::default())
    }
}

impl PckPacker {
    /// Create a new `.pck` packer with the given format options.
    #[must_use]
    pub fn new(options: PckPackOptions) -> Self {
        Self {
            options,
            entries: BTreeMap::new(),
        }
    }

    /// Add a file payload under a `res://`-normalized virtual path.
    pub fn add_file_bytes(&mut self, pck_path: &str, data: Vec<u8>) -> Result<(), PckError> {
        let norm = normalize_pck_path(pck_path)?;
        self.entries
            .insert(norm, PendingEntry::File { data, flags: 0 });
        Ok(())
    }

    /// Add a file from disk under a `res://`-normalized virtual path.
    pub fn add_file(&mut self, pck_path: &str, source_path: &Path) -> Result<(), PckError> {
        let data = std::fs::read(source_path).map_err(|e| PckError::Io(e.to_string()))?;
        self.add_file_bytes(pck_path, data)
    }

    /// Add a sparse patch removal tombstone (`PACK_FILE_REMOVAL`) that deletes `pck_path`
    /// from lower-priority packs when mounted in [`PackOverlayVfs`].
    pub fn add_removal_tombstone(&mut self, pck_path: &str) -> Result<(), PckError> {
        let norm = normalize_pck_path(pck_path)?;
        self.entries.insert(norm, PendingEntry::Removal);
        Ok(())
    }

    /// Add an explicit sparse directory marker (`PACK_FILE_SPARSE_DIR`).
    pub fn add_sparse_directory(&mut self, dir_path: &str) -> Result<(), PckError> {
        let norm = normalize_pck_path(dir_path)?;
        self.entries.insert(norm, PendingEntry::SparseDir);
        Ok(())
    }

    /// Serialize the deterministic `.pck` archive into bytes (reproducible across runs).
    pub fn flush_to_bytes(&self) -> Result<Vec<u8>, PckError> {
        let align = self.options.alignment.max(1);
        let align_up = |val: u64| -> u64 {
            let rem = val % align;
            if rem == 0 { val } else { val + (align - rem) }
        };

        let mut flags = 0u32;
        if self.options.relative_filebase || self.options.format_version == PckFormatVersion::V3 {
            flags |= PACK_REL_FILEBASE;
        }
        let has_sparse = self.options.sparse_bundle
            || self
                .entries
                .values()
                .any(|e| matches!(e, PendingEntry::Removal | PendingEntry::SparseDir));
        if has_sparse {
            flags |= PACK_SPARSE_BUNDLE;
        }

        // Precompute exact padded entry paths and metadata in deterministic sorted order.
        struct PreparedEntry<'a> {
            path: &'a [u8],
            padded_len: usize,
            payload: &'a [u8],
            md5: [u8; 16],
            entry_flags: u32,
            rel_offset: u64,
        }

        fn write_dir_table(out: &mut Vec<u8>, prepared: &[PreparedEntry<'_>]) {
            out.extend_from_slice(&(prepared.len() as u32).to_le_bytes());
            for p in prepared {
                out.extend_from_slice(&(p.padded_len as u32).to_le_bytes());
                out.extend_from_slice(p.path);
                let pad = p.padded_len - p.path.len();
                if pad > 0 {
                    out.resize(out.len() + pad, 0);
                }
                out.extend_from_slice(&p.rel_offset.to_le_bytes());
                out.extend_from_slice(&(p.payload.len() as u64).to_le_bytes());
                out.extend_from_slice(&p.md5);
                out.extend_from_slice(&p.entry_flags.to_le_bytes());
            }
        }

        fn write_payloads(out: &mut Vec<u8>, file_base: u64, prepared: &[PreparedEntry<'_>]) {
            out.resize(file_base as usize, 0);
            for p in prepared {
                if p.payload.is_empty() {
                    continue;
                }
                out.resize((file_base + p.rel_offset) as usize, 0);
                out.extend_from_slice(p.payload);
            }
        }

        let mut prepared = Vec::with_capacity(self.entries.len());
        let mut cursor_rel_data = 0u64;
        let mut dir_table_size: u64 = 4;
        for (path, entry) in &self.entries {
            let raw_bytes = path.as_bytes();
            let padded_len = (raw_bytes.len() + 3) & !3;

            let (payload, entry_flags): (&[u8], u32) = match entry {
                PendingEntry::File { data, flags } => (data.as_slice(), *flags),
                PendingEntry::Removal => (&[], PACK_FILE_REMOVAL),
                PendingEntry::SparseDir => (&[], PACK_FILE_SPARSE_DIR),
            };
            let md5 = md5_digest(payload);
            let rel_offset = if payload.is_empty() {
                0
            } else {
                let off = align_up(cursor_rel_data);
                cursor_rel_data = off + payload.len() as u64;
                off
            };

            dir_table_size += 4 + padded_len as u64 + 8 + 8 + 16 + 4;
            prepared.push(PreparedEntry {
                path: raw_bytes,
                padded_len,
                payload,
                md5,
                entry_flags,
                rel_offset,
            });
        }

        let out = match self.options.format_version {
            PckFormatVersion::V2 => {
                let file_base = align_up(PCK_V2_HEADER_SIZE as u64 + dir_table_size);
                let mut buf = Vec::with_capacity((file_base + cursor_rel_data) as usize);

                // Header (96 bytes)
                buf.extend_from_slice(GDPC_MAGIC);
                buf.extend_from_slice(&(PckFormatVersion::V2 as u32).to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[0].to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[1].to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[2].to_le_bytes());
                buf.extend_from_slice(&flags.to_le_bytes());
                buf.extend_from_slice(&file_base.to_le_bytes());
                buf.extend_from_slice(&[0u8; 64]); // 16 reserved u32s
                debug_assert_eq!(buf.len(), PCK_V2_HEADER_SIZE);

                write_dir_table(&mut buf, &prepared);
                write_payloads(&mut buf, file_base, &prepared);
                buf
            }
            PckFormatVersion::V3 => {
                // In v3, file data begins right after the 104-byte header (aligned),
                // and the directory table lives at `dir_offset` after the data section!
                let file_base = align_up(PCK_V3_HEADER_SIZE as u64);
                let dir_offset = align_up(file_base + cursor_rel_data);
                let mut buf = Vec::with_capacity((dir_offset + dir_table_size) as usize);

                // Header (104 bytes)
                buf.extend_from_slice(GDPC_MAGIC);
                buf.extend_from_slice(&(PckFormatVersion::V3 as u32).to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[0].to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[1].to_le_bytes());
                buf.extend_from_slice(&self.options.engine_version[2].to_le_bytes());
                buf.extend_from_slice(&flags.to_le_bytes());
                buf.extend_from_slice(&file_base.to_le_bytes());
                buf.extend_from_slice(&dir_offset.to_le_bytes());
                buf.extend_from_slice(&[0u8; 64]); // 16 reserved u32s
                debug_assert_eq!(buf.len(), PCK_V3_HEADER_SIZE);

                write_payloads(&mut buf, file_base, &prepared);
                buf.resize(dir_offset as usize, 0);
                write_dir_table(&mut buf, &prepared);
                buf
            }
        };

        Ok(out)
    }

    /// Write the `.pck` archive directly to a file path on disk.
    pub fn flush_to_file(&self, output_path: &Path) -> Result<[u8; 32], PckError> {
        let bytes = self.flush_to_bytes()?;
        let digest = sha256_digest(&bytes);
        std::fs::write(output_path, &bytes).map_err(|e| PckError::Io(e.to_string()))?;
        Ok(digest)
    }

    /// Embed this `.pck` archive into a self-contained native executable binary by appending
    /// `[pck_bytes][pck_size: u64 LE][trailer_magic: 4 bytes]`.
    pub fn embed_in_executable(
        &self,
        executable_bytes: &[u8],
        trailer_magic: EmbeddedTrailerMagic,
    ) -> Result<Vec<u8>, PckError> {
        let pck_bytes = self.flush_to_bytes()?;
        let mut combined = Vec::with_capacity(
            executable_bytes.len() + pck_bytes.len() + PCK_EMBEDDED_TRAILER_SIZE,
        );
        combined.extend_from_slice(executable_bytes);
        combined.extend_from_slice(&pck_bytes);
        combined.extend_from_slice(&(pck_bytes.len() as u64).to_le_bytes());
        combined.extend_from_slice(trailer_magic.as_bytes());
        Ok(combined)
    }
}

/// Detect whether `bytes` contains an embedded `.pck` trailer (`"PACK"` or `"GDPC"` footer)
/// and return `(pck_start_offset, pck_byte_len, trailer_magic)`.
#[must_use]
pub fn detect_embedded_pck_trailer(bytes: &[u8]) -> Option<(u64, u64, EmbeddedTrailerMagic)> {
    if bytes.len() < PCK_EMBEDDED_TRAILER_SIZE + PCK_V2_HEADER_SIZE {
        return None;
    }
    let footer = &bytes[bytes.len() - 4..];
    let magic = if footer == PCK_EMBEDDED_TRAILER_MAGIC_PACK {
        EmbeddedTrailerMagic::Pack
    } else if footer == PCK_EMBEDDED_TRAILER_MAGIC_GDPC {
        EmbeddedTrailerMagic::Gdpc
    } else {
        return None;
    };

    let size_slice = &bytes[bytes.len() - PCK_EMBEDDED_TRAILER_SIZE..bytes.len() - 4];
    let pck_size = u64::from_le_bytes(size_slice.try_into().ok()?);
    let total_without_trailer = (bytes.len() - PCK_EMBEDDED_TRAILER_SIZE) as u64;
    if pck_size < PCK_V2_HEADER_SIZE as u64 || pck_size > total_without_trailer {
        return None;
    }
    let start = total_without_trailer - pck_size;
    let start_usize = usize::try_from(start).ok()?;
    let magic_end = start_usize.checked_add(4)?;
    if bytes.get(start_usize..magic_end)? != GDPC_MAGIC {
        return None;
    }
    Some((start, pck_size, magic))
}

/// Parsed `.pck` archive view providing zero-copy header/entry inspection and verified extraction.
///
/// `Mirrors PackedSourcePCK (core/io/file_access_pack.h/.cpp)`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PckArchive {
    pub header: PckHeader,
    pub entries: Vec<PckFileEntry>,
    pub pack_sha256: [u8; 32],
    raw: Vec<u8>,
}

impl PckArchive {
    /// Parse a standalone `.pck` OR a self-contained embedded executable binary from `bytes`.
    ///
    /// If `explicit_offset > 0`, reads starting directly at `explicit_offset`.
    /// Otherwise checks offset `0` for `GDPC`, falling back to `PACK`/`GDPC` EOF trailer detection.
    pub fn from_bytes(bytes: Vec<u8>, explicit_offset: u64) -> Result<Self, PckError> {
        let (pack_start, pack_end) = if explicit_offset > 0 {
            let s = usize::try_from(explicit_offset)
                .map_err(|_| PckError::CorruptArchive("explicit_offset overflow".into()))?;
            let s_end = s
                .checked_add(4)
                .ok_or_else(|| PckError::CorruptArchive("explicit_offset + 4 overflow".into()))?;
            if s_end > bytes.len() {
                return Err(PckError::UnexpectedEof {
                    offset: s,
                    needed: 4,
                });
            }
            (s, bytes.len())
        } else if bytes.len() >= 4 && &bytes[0..4] == GDPC_MAGIC {
            (0usize, bytes.len())
        } else if let Some((start, size, _)) = detect_embedded_pck_trailer(&bytes) {
            let s = usize::try_from(start)
                .map_err(|_| PckError::CorruptArchive("embedded pack start overflow".into()))?;
            let sz = usize::try_from(size)
                .map_err(|_| PckError::CorruptArchive("embedded pack size overflow".into()))?;
            let end = s
                .checked_add(sz)
                .ok_or_else(|| PckError::CorruptArchive("embedded pack end overflow".into()))?;
            if end > bytes.len() {
                return Err(PckError::UnexpectedEof {
                    offset: s,
                    needed: sz,
                });
            }
            (s, end)
        } else {
            let got = bytes.get(0..4).unwrap_or(&bytes).to_vec();
            return Err(PckError::InvalidMagic(got));
        };

        let slice = &bytes[pack_start..pack_end];
        let read_u32 = |off: usize| -> Result<u32, PckError> {
            let end = off
                .checked_add(4)
                .ok_or_else(|| PckError::CorruptArchive("u32 offset overflow".into()))?;
            let b = slice.get(off..end).ok_or(PckError::UnexpectedEof {
                offset: pack_start.saturating_add(off),
                needed: 4,
            })?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let read_u64 = |off: usize| -> Result<u64, PckError> {
            let end = off
                .checked_add(8)
                .ok_or_else(|| PckError::CorruptArchive("u64 offset overflow".into()))?;
            let b = slice.get(off..end).ok_or(PckError::UnexpectedEof {
                offset: pack_start.saturating_add(off),
                needed: 8,
            })?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };

        if slice.get(0..4) != Some(GDPC_MAGIC.as_slice()) {
            return Err(PckError::InvalidMagic(
                slice.get(0..4).unwrap_or(slice).to_vec(),
            ));
        }

        let format_version = PckFormatVersion::from_u32(read_u32(4)?)?;
        let engine_version = [read_u32(8)?, read_u32(12)?, read_u32(16)?];
        let flags = read_u32(20)?;
        if (flags & PACK_DIR_ENCRYPTED) != 0 {
            return Err(PckError::EncryptedUnsupported("directory".into()));
        }
        let file_base = read_u64(24)?;
        let (dir_offset, header_size) = match format_version {
            PckFormatVersion::V2 => (PCK_V2_HEADER_SIZE as u64, PCK_V2_HEADER_SIZE),
            PckFormatVersion::V3 => (read_u64(32)?, PCK_V3_HEADER_SIZE),
        };
        if slice.len() < header_size {
            return Err(PckError::UnexpectedEof {
                offset: pack_start,
                needed: header_size,
            });
        }

        let header = PckHeader {
            format_version,
            engine_version,
            flags,
            file_base,
            dir_offset,
            pack_start_offset: pack_start as u64,
        };

        let mut cursor = usize::try_from(dir_offset)
            .map_err(|_| PckError::CorruptArchive("dir_offset overflow".into()))?;
        let file_count = read_u32(cursor)? as usize;
        cursor = cursor
            .checked_add(4)
            .ok_or_else(|| PckError::CorruptArchive("dir cursor overflow".into()))?;

        // Minimum serialized size per PCK entry: path_len(4) + offset(8) + size(8) + md5(16) + flags(4) = 40 B.
        const MIN_PCK_ENTRY_BYTES: usize = 40;
        let max_possible_entries = slice.len().saturating_sub(cursor) / MIN_PCK_ENTRY_BYTES;
        if file_count > max_possible_entries {
            return Err(PckError::UnexpectedEof {
                offset: pack_start.saturating_add(cursor),
                needed: file_count.saturating_mul(MIN_PCK_ENTRY_BYTES),
            });
        }

        let mut entries = Vec::with_capacity(file_count.min(max_possible_entries).min(4096));
        for _ in 0..file_count {
            let path_len = read_u32(cursor)? as usize;
            cursor = cursor
                .checked_add(4)
                .ok_or_else(|| PckError::CorruptArchive("path_len cursor overflow".into()))?;
            let path_end = cursor
                .checked_add(path_len)
                .ok_or_else(|| PckError::CorruptArchive("entry path_len overflow".into()))?;
            let raw_path = slice.get(cursor..path_end).ok_or(PckError::UnexpectedEof {
                offset: pack_start.saturating_add(cursor),
                needed: path_len,
            })?;
            cursor = path_end;
            let trimmed = raw_path
                .iter()
                .position(|&b| b == 0)
                .map_or(raw_path, |z| &raw_path[..z]);
            let path_str = std::str::from_utf8(trimmed)
                .map_err(|_| PckError::CorruptArchive("invalid UTF-8 entry path".into()))?;
            let path = normalize_pck_path(path_str)?;

            let offset = read_u64(cursor)?;
            cursor = cursor
                .checked_add(8)
                .ok_or_else(|| PckError::CorruptArchive("entry offset cursor overflow".into()))?;
            let size = read_u64(cursor)?;
            cursor = cursor
                .checked_add(8)
                .ok_or_else(|| PckError::CorruptArchive("entry size cursor overflow".into()))?;

            let md5_end = cursor
                .checked_add(16)
                .ok_or_else(|| PckError::CorruptArchive("entry md5 cursor overflow".into()))?;
            let md5_slice = slice.get(cursor..md5_end).ok_or(PckError::UnexpectedEof {
                offset: pack_start.saturating_add(cursor),
                needed: 16,
            })?;
            let mut md5 = [0u8; 16];
            md5.copy_from_slice(md5_slice);
            cursor = md5_end;

            let entry_flags = read_u32(cursor)?;
            cursor = cursor
                .checked_add(4)
                .ok_or_else(|| PckError::CorruptArchive("entry flags cursor overflow".into()))?;

            entries.push(PckFileEntry {
                path,
                offset,
                size,
                md5,
                flags: entry_flags,
            });
        }

        let pack_sha256 = sha256_digest(slice);
        Ok(Self {
            header,
            entries,
            pack_sha256,
            raw: bytes,
        })
    }

    /// Open a `.pck` or self-contained executable from disk.
    pub fn from_file(path: &Path, explicit_offset: u64) -> Result<Self, PckError> {
        let bytes = std::fs::read(path).map_err(|e| PckError::Io(e.to_string()))?;
        Self::from_bytes(bytes, explicit_offset)
    }

    /// Resolve an entry's raw payload slice and verify its 16-byte MD5 checksum.
    pub fn read_entry_verified(&self, entry: &PckFileEntry) -> Result<&[u8], PckError> {
        if entry.is_encrypted() {
            return Err(PckError::EncryptedUnsupported(entry.path.clone()));
        }
        if entry.is_removal() || entry.is_sparse_dir() || entry.size == 0 {
            let empty: &[u8] = &[];
            let actual = md5_digest(empty);
            if entry.md5 != [0u8; 16] && actual != entry.md5 {
                return Err(PckError::Md5Mismatch {
                    path: entry.path.clone(),
                    expected: hex_encode(&entry.md5),
                    actual: hex_encode(&actual),
                });
            }
            return Ok(empty);
        }

        let base = if (self.header.flags & PACK_REL_FILEBASE) != 0
            || self.header.format_version == PckFormatVersion::V3
        {
            self.header
                .pack_start_offset
                .checked_add(self.header.file_base)
        } else {
            Some(self.header.file_base)
        }
        .and_then(|b| b.checked_add(entry.offset))
        .ok_or_else(|| PckError::CorruptArchive(format!("offset overflow for '{}'", entry.path)))?;

        let start = usize::try_from(base)
            .map_err(|_| PckError::CorruptArchive("offset exceeds usize".into()))?;
        let len = usize::try_from(entry.size)
            .map_err(|_| PckError::CorruptArchive("size exceeds usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| PckError::CorruptArchive("end offset overflow".into()))?;
        let data = self.raw.get(start..end).ok_or(PckError::UnexpectedEof {
            offset: start,
            needed: len,
        })?;

        let actual_md5 = md5_digest(data);
        if actual_md5 != entry.md5 {
            return Err(PckError::Md5Mismatch {
                path: entry.path.clone(),
                expected: hex_encode(&entry.md5),
                actual: hex_encode(&actual_md5),
            });
        }
        Ok(data)
    }

    /// Look up and read a resource by path (with MD5 integrity check).
    pub fn read_file(&self, pck_path: &str) -> Result<&[u8], PckError> {
        let norm = normalize_pck_path(pck_path)?;
        let Some(entry) = self.entries.iter().find(|e| e.path == norm) else {
            return Err(PckError::NotFound(norm));
        };
        self.read_entry_verified(entry)
    }

    /// Verify MD5 integrity of every file entry in this archive.
    pub fn verify_all_entries(&self) -> Result<usize, PckError> {
        let mut verified = 0usize;
        for entry in &self.entries {
            let _ = self.read_entry_verified(entry)?;
            verified += 1;
        }
        Ok(verified)
    }
}

// ----------------------------------------------------------------------------
// Multi-Pack DLC / Mod Patch Overlay VFS
// ----------------------------------------------------------------------------

/// Summary returned when mounting a resource pack into [`PackOverlayVfs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountedPackSummary {
    pub name: String,
    pub format_version: PckFormatVersion,
    pub files_added: usize,
    pub files_replaced: usize,
    pub files_removed: usize,
    pub sparse_dirs_added: usize,
    pub pack_sha256_hex: String,
}

/// Cryptographic integrity report for all active entries in [`PackOverlayVfs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsIntegrityReport {
    pub mounted_pack_count: usize,
    pub active_file_count: usize,
    pub active_directory_count: usize,
    pub total_verified_bytes: u64,
    pub combined_sha256_hex: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MountedPack {
    name: String,
    archive: PckArchive,
    replace_files: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VfsEntryRef {
    pack_index: usize,
    entry_index: usize,
}

/// Multi-pack Virtual File System supporting base + DLC + mod patch overlays,
/// `replace_files` priority rules, sparse removal tombstones, and MD5/SHA-256 verification.
///
/// `Mirrors PackedData / ProjectSettings::load_resource_pack (core/io/file_access_pack.cpp)`
#[derive(Clone, Debug, Default)]
pub struct PackOverlayVfs {
    packs: Vec<MountedPack>,
    files: BTreeMap<String, VfsEntryRef>,
    directories: BTreeSet<String>,
}

impl PackOverlayVfs {
    /// Construct an empty overlay VFS.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount an in-memory `.pck` or embedded executable into the VFS overlay.
    pub fn load_resource_pack_bytes(
        &mut self,
        name: impl Into<String>,
        bytes: Vec<u8>,
        replace_files: bool,
        offset: u64,
    ) -> Result<MountedPackSummary, PckError> {
        let pack_name = name.into();
        let archive = PckArchive::from_bytes(bytes, offset)?;
        let pack_sha256_hex = hex_encode(&archive.pack_sha256);
        let format_version = archive.header.format_version;
        let pack_index = self.packs.len();

        let mut files_added = 0usize;
        let mut files_replaced = 0usize;
        let mut files_removed = 0usize;
        let mut sparse_dirs_added = 0usize;

        for (entry_index, entry) in archive.entries.iter().enumerate() {
            if entry.is_removal() {
                if replace_files && self.files.remove(&entry.path).is_some() {
                    files_removed += 1;
                }
                continue;
            }
            if entry.is_sparse_dir() {
                if !self.directories.contains(&entry.path) {
                    self.directories.insert(entry.path.clone());
                    sparse_dirs_added += 1;
                }
                continue;
            }

            // Record implicit parent directories for directory listings
            let mut slash_pos = 0;
            while let Some(rel) = entry.path[slash_pos..].find('/') {
                let end = slash_pos + rel;
                let dir = &entry.path[..end];
                if !self.directories.contains(dir) {
                    self.directories.insert(dir.to_string());
                }
                slash_pos = end + 1;
            }

            let target_ref = VfsEntryRef {
                pack_index,
                entry_index,
            };
            if let Some(existing) = self.files.get_mut(&entry.path) {
                if replace_files {
                    *existing = target_ref;
                    files_replaced += 1;
                }
            } else {
                self.files.insert(entry.path.clone(), target_ref);
                files_added += 1;
            }
        }

        self.packs.push(MountedPack {
            name: pack_name.clone(),
            archive,
            replace_files,
        });

        Ok(MountedPackSummary {
            name: pack_name,
            format_version,
            files_added,
            files_replaced,
            files_removed,
            sparse_dirs_added,
            pack_sha256_hex,
        })
    }

    /// Mount a `.pck` or embedded executable from disk into the VFS overlay.
    pub fn load_resource_pack(
        &mut self,
        path: &Path,
        replace_files: bool,
        offset: u64,
    ) -> Result<MountedPackSummary, PckError> {
        let bytes = std::fs::read(path).map_err(|e| PckError::Io(e.to_string()))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pack.pck")
            .to_string();
        self.load_resource_pack_bytes(name, bytes, replace_files, offset)
    }

    /// Check whether a virtual file exists in the active overlay.
    #[must_use]
    pub fn file_exists(&self, path: &str) -> bool {
        normalize_pck_path(path)
            .map(|p| self.files.contains_key(&p))
            .unwrap_or(false)
    }

    /// Check whether a virtual directory exists (implicitly or via `PACK_FILE_SPARSE_DIR`).
    #[must_use]
    pub fn dir_exists(&self, dir_path: &str) -> bool {
        normalize_pck_path(dir_path)
            .map(|p| self.directories.contains(&p))
            .unwrap_or(false)
    }

    /// Return the name of the mounted pack currently supplying `path`.
    #[must_use]
    pub fn entry_source_pack(&self, path: &str) -> Option<&str> {
        let norm = normalize_pck_path(path).ok()?;
        let r = self.files.get(&norm)?;
        Some(self.packs[r.pack_index].name.as_str())
    }

    /// Return all active file paths in deterministic sorted order.
    #[must_use]
    pub fn list_files(&self) -> Vec<String> {
        self.files.keys().cloned().collect()
    }

    /// List direct file & subdirectory names inside `dir_path` (empty string for root).
    #[must_use]
    pub fn list_dir(&self, dir_path: &str) -> Vec<String> {
        let prefix = if dir_path.trim().is_empty() || dir_path.trim() == "res://" {
            String::new()
        } else {
            match normalize_pck_path(dir_path) {
                Ok(p) => format!("{p}/"),
                Err(_) => return Vec::new(),
            }
        };

        let mut children: BTreeSet<&str> = BTreeSet::new();
        for path in self.files.keys().chain(self.directories.iter()) {
            if let Some(rest) = path.strip_prefix(&prefix) {
                if rest.is_empty() {
                    continue;
                }
                let child = rest.split('/').next().unwrap_or(rest);
                if !child.is_empty() {
                    children.insert(child);
                }
            }
        }
        children.into_iter().map(str::to_string).collect()
    }

    /// Read a virtual file from the active overlay and verify its MD5 digest.
    pub fn read_file(&self, path: &str) -> Result<Vec<u8>, PckError> {
        let norm = normalize_pck_path(path)?;
        let r = self.files.get(&norm).ok_or(PckError::NotFound(norm))?;
        let pack = &self.packs[r.pack_index];
        let entry = &pack.archive.entries[r.entry_index];
        let slice = pack.archive.read_entry_verified(entry)?;
        Ok(slice.to_vec())
    }

    /// Read a virtual file and additionally verify an expected SHA-256 digest.
    pub fn read_file_verified_sha256(
        &self,
        path: &str,
        expected_sha256: &[u8; 32],
    ) -> Result<Vec<u8>, PckError> {
        let data = self.read_file(path)?;
        let actual = sha256_digest(&data);
        if &actual != expected_sha256 {
            return Err(PckError::Sha256Mismatch {
                path: path.to_string(),
                expected: hex_encode(expected_sha256),
                actual: hex_encode(&actual),
            });
        }
        Ok(data)
    }

    /// Verify MD5 integrity of every active file across all mounted packs and produce a
    /// deterministic combined SHA-256 manifest digest.
    pub fn verify_all(&self) -> Result<VfsIntegrityReport, PckError> {
        let mut total_bytes = 0u64;
        let mut manifest_acc = Vec::with_capacity(self.files.len() * 64);
        for (path, r) in &self.files {
            let pack = &self.packs[r.pack_index];
            let entry = &pack.archive.entries[r.entry_index];
            let slice = pack.archive.read_entry_verified(entry)?;
            total_bytes += slice.len() as u64;
            manifest_acc.extend_from_slice(path.as_bytes());
            manifest_acc.push(0);
            manifest_acc.extend_from_slice(&sha256_digest(slice));
        }

        let combined_sha256_hex = hex_encode(&sha256_digest(&manifest_acc));
        Ok(VfsIntegrityReport {
            mounted_pack_count: self.packs.len(),
            active_file_count: self.files.len(),
            active_directory_count: self.directories.len(),
            total_verified_bytes: total_bytes,
            combined_sha256_hex,
        })
    }

    /// Number of currently mounted packs.
    #[must_use]
    pub fn mounted_pack_count(&self) -> usize {
        self.packs.len()
    }

    /// Returns whether the last mounted pack used `replace_files`.
    #[must_use]
    pub fn last_pack_replaces_files(&self) -> Option<bool> {
        self.packs.last().map(|p| p.replace_files)
    }
}

// ----------------------------------------------------------------------------
// Godot ConfigFile & export_presets.cfg INI Variant Parser / Serializer
// ----------------------------------------------------------------------------

/// Errors produced when parsing or saving Godot `ConfigFile` / `project.godot` / `export_presets.cfg`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum ConfigFileError {
    #[error("parse error on line {line}: {message}")]
    ParseError { line: usize, message: String },
    #[error("I/O error: {0}")]
    Io(String),
}

/// Typed Godot INI variant values supported by [`GodotConfigFile`].
///
/// `Mirrors VariantParser / VariantWriter (core/variant/variant_parser.cpp)`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConfigVariant {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    StringName(String),
    NodePath(String),
    Vector2(f32, f32),
    Vector2i(i32, i32),
    Vector3(f32, f32, f32),
    Vector3i(i32, i32, i32),
    Vector4(f32, f32, f32, f32),
    Rect2 { x: f32, y: f32, w: f32, h: f32 },
    Color { r: f32, g: f32, b: f32, a: f32 },
    PackedStringArray(Vec<String>),
    PackedInt32Array(Vec<i32>),
    PackedFloat32Array(Vec<f32>),
    Array(Vec<ConfigVariant>),
    Dictionary(BTreeMap<String, ConfigVariant>),
}

impl ConfigVariant {
    /// Encode this variant in exact Godot `ConfigFile` textual representation.
    #[must_use]
    pub fn encode(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => format_godot_f64(*f),
            Self::String(s) => format!("\"{}\"", escape_godot_string(s)),
            Self::StringName(s) => format!("&\"{}\"", escape_godot_string(s)),
            Self::NodePath(s) => format!("NodePath(\"{}\")", escape_godot_string(s)),
            Self::Vector2(x, y) => {
                format!(
                    "Vector2({}, {})",
                    format_godot_f32(*x),
                    format_godot_f32(*y)
                )
            }
            Self::Vector2i(x, y) => format!("Vector2i({x}, {y})"),
            Self::Vector3(x, y, z) => format!(
                "Vector3({}, {}, {})",
                format_godot_f32(*x),
                format_godot_f32(*y),
                format_godot_f32(*z)
            ),
            Self::Vector3i(x, y, z) => format!("Vector3i({x}, {y}, {z})"),
            Self::Vector4(x, y, z, w) => format!(
                "Vector4({}, {}, {}, {})",
                format_godot_f32(*x),
                format_godot_f32(*y),
                format_godot_f32(*z),
                format_godot_f32(*w)
            ),
            Self::Rect2 { x, y, w, h } => format!(
                "Rect2({}, {}, {}, {})",
                format_godot_f32(*x),
                format_godot_f32(*y),
                format_godot_f32(*w),
                format_godot_f32(*h)
            ),
            Self::Color { r, g, b, a } => format!(
                "Color({}, {}, {}, {})",
                format_godot_f32(*r),
                format_godot_f32(*g),
                format_godot_f32(*b),
                format_godot_f32(*a)
            ),
            Self::PackedStringArray(items) => {
                let inner: Vec<String> = items
                    .iter()
                    .map(|s| format!("\"{}\"", escape_godot_string(s)))
                    .collect();
                format!("PackedStringArray({})", inner.join(", "))
            }
            Self::PackedInt32Array(items) => {
                let inner: Vec<String> = items.iter().map(ToString::to_string).collect();
                format!("PackedInt32Array({})", inner.join(", "))
            }
            Self::PackedFloat32Array(items) => {
                let inner: Vec<String> = items.iter().map(|&f| format_godot_f32(f)).collect();
                format!("PackedFloat32Array({})", inner.join(", "))
            }
            Self::Array(items) => {
                let inner: Vec<String> = items.iter().map(Self::encode).collect();
                format!("[{}]", inner.join(", "))
            }
            Self::Dictionary(map) => {
                let inner: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("\"{}\": {}", escape_godot_string(k), v.encode()))
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
        }
    }
}

fn format_godot_f64(v: f64) -> String {
    if v.fract() == 0.0 && v.is_finite() {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

fn format_godot_f32(v: f32) -> String {
    if v.fract() == 0.0 && v.is_finite() {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

fn escape_godot_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Godot `ConfigFile` INI container (`project.godot` & `export_presets.cfg` roundtrip compatible).
///
/// `Mirrors ConfigFile (core/io/config_file.h/.cpp)`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GodotConfigFile {
    /// Leading comment lines preserved on roundtrip (without leading `; `).
    pub header_comments: Vec<String>,
    /// Sections mapped to key -> typed `ConfigVariant`.
    /// Empty section `""` holds root unsectioned entries such as `config_version=5`.
    sections: BTreeMap<String, BTreeMap<String, ConfigVariant>>,
}

impl GodotConfigFile {
    /// Create an empty `GodotConfigFile`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a key's value inside `section` (`""` for root unsectioned keys).
    pub fn set_value(&mut self, section: &str, key: &str, value: ConfigVariant) {
        self.sections
            .entry(section.to_string())
            .or_default()
            .insert(key.to_string(), value);
    }

    /// Retrieve a key's value from `section`.
    #[must_use]
    pub fn get_value(&self, section: &str, key: &str) -> Option<&ConfigVariant> {
        self.sections.get(section)?.get(key)
    }

    /// Check whether `section` exists.
    #[must_use]
    pub fn has_section(&self, section: &str) -> bool {
        self.sections.contains_key(section)
    }

    /// Check whether `key` exists inside `section`.
    #[must_use]
    pub fn has_section_key(&self, section: &str, key: &str) -> bool {
        self.sections
            .get(section)
            .is_some_and(|m| m.contains_key(key))
    }

    /// Return all section names (excluding `""` unless queried directly via `get_value("", ...)`).
    #[must_use]
    pub fn get_sections(&self) -> Vec<&str> {
        self.sections
            .keys()
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .collect()
    }

    /// Return all keys in `section` in sorted order.
    #[must_use]
    pub fn get_section_keys(&self, section: &str) -> Vec<&str> {
        self.sections
            .get(section)
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default()
    }

    /// Remove an entire section.
    pub fn erase_section(&mut self, section: &str) {
        self.sections.remove(section);
    }

    /// Remove a single key from `section`.
    pub fn erase_section_key(&mut self, section: &str, key: &str) {
        if let Some(m) = self.sections.get_mut(section) {
            m.remove(key);
        }
    }

    /// Parse Godot `ConfigFile` / `project.godot` / `export_presets.cfg` INI text.
    pub fn parse(text: &str) -> Result<Self, ConfigFileError> {
        let mut cfg = Self::new();
        let mut current_section = String::new();
        let mut seen_any_entry = false;

        let lines: Vec<&str> = text.lines().collect();
        let mut idx = 0usize;

        while idx < lines.len() {
            let line_no = idx + 1;
            let raw = lines[idx];
            let trimmed = raw.trim();
            idx += 1;

            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with(';') || trimmed.starts_with('#') {
                if !seen_any_entry && current_section.is_empty() {
                    let comment = trimmed
                        .trim_start_matches(';')
                        .trim_start_matches('#')
                        .trim();
                    cfg.header_comments.push(comment.to_string());
                }
                continue;
            }

            if trimmed.starts_with('[') {
                let header = strip_inline_comment(trimmed).trim();
                if !header.ends_with(']') || header.len() < 2 {
                    return Err(ConfigFileError::ParseError {
                        line: line_no,
                        message: format!("malformed section header '{header}'"),
                    });
                }
                let sec_name = header[1..header.len() - 1].trim();
                let sec_unquoted = if sec_name.starts_with('"')
                    && sec_name.ends_with('"')
                    && sec_name.len() >= 2
                {
                    unescape_godot_string(&sec_name[1..sec_name.len() - 1], line_no)?
                } else {
                    sec_name.to_string()
                };
                current_section = sec_unquoted;
                cfg.sections.entry(current_section.clone()).or_default();
                seen_any_entry = true;
                continue;
            }

            // Key = Value (supports multi-line brackets/braces/parens/strings)
            let eq_pos =
                find_key_value_equals(trimmed).ok_or_else(|| ConfigFileError::ParseError {
                    line: line_no,
                    message: format!("expected 'key=value' assignment, got '{trimmed}'"),
                })?;
            let raw_key = trimmed[..eq_pos].trim();
            let key = if raw_key.starts_with('"') && raw_key.ends_with('"') && raw_key.len() >= 2 {
                unescape_godot_string(&raw_key[1..raw_key.len() - 1], line_no)?
            } else {
                raw_key.to_string()
            };
            if key.is_empty() {
                return Err(ConfigFileError::ParseError {
                    line: line_no,
                    message: "empty key name".into(),
                });
            }

            let mut val_buf = trimmed[eq_pos + 1..].to_string();
            while !is_balanced_variant_expr(&val_buf) {
                if idx >= lines.len() {
                    return Err(ConfigFileError::ParseError {
                        line: line_no,
                        message: format!("unterminated multiline value for key '{key}'"),
                    });
                }
                val_buf.push('\n');
                val_buf.push_str(lines[idx]);
                idx += 1;
            }

            let val_clean = strip_inline_comment(&val_buf);
            let mut parser = VariantParser::new(val_clean, line_no);
            let value = parser.parse_value()?;
            parser.expect_eof()?;

            cfg.set_value(&current_section, &key, value);
            seen_any_entry = true;
        }

        Ok(cfg)
    }

    /// Encode this config file cleanly in Godot 4 INI format (`project.godot` / `export_presets.cfg`).
    #[must_use]
    pub fn encode_to_text(&self) -> String {
        let mut out = String::new();
        for c in &self.header_comments {
            if c.is_empty() {
                out.push_str(";\n");
            } else {
                let _ = writeln!(&mut out, "; {c}");
            }
        }
        if !self.header_comments.is_empty() {
            out.push('\n');
        }

        // Root unsectioned keys first (e.g. `config_version=5`)
        if let Some(root) = self.sections.get("") {
            for (k, v) in root {
                let _ = writeln!(&mut out, "{}={}", format_ini_key(k), v.encode());
            }
            if !root.is_empty() && self.sections.len() > 1 {
                out.push('\n');
            }
        }

        let mut first_section = true;
        for (sec, keys) in &self.sections {
            if sec.is_empty() {
                continue;
            }
            if !first_section {
                out.push('\n');
            }
            first_section = false;
            let _ = writeln!(&mut out, "[{sec}]");
            for (k, v) in keys {
                let _ = writeln!(&mut out, "{}={}", format_ini_key(k), v.encode());
            }
        }
        out
    }

    /// Load and parse a Godot `.cfg` / `project.godot` file from disk.
    pub fn load(path: &Path) -> Result<Self, ConfigFileError> {
        let text = std::fs::read_to_string(path).map_err(|e| ConfigFileError::Io(e.to_string()))?;
        Self::parse(&text)
    }

    /// Encode and save this config file to disk.
    pub fn save(&self, path: &Path) -> Result<(), ConfigFileError> {
        let text = self.encode_to_text();
        std::fs::write(path, text).map_err(|e| ConfigFileError::Io(e.to_string()))
    }
}

/// Structured helper representing a single Godot `export_presets.cfg` preset entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportPresetRecord {
    pub index: usize,
    pub name: String,
    pub platform: String,
    pub runnable: bool,
    pub export_path: String,
    pub include_filter: String,
    pub exclude_filter: String,
    pub custom_features: Vec<String>,
    pub options: BTreeMap<String, ConfigVariant>,
}

impl ExportPresetRecord {
    /// Write this export preset into a [`GodotConfigFile`] under `[preset.{index}]` and `[preset.{index}.options]`.
    pub fn write_to_config(&self, cfg: &mut GodotConfigFile) {
        let sec = format!("preset.{}", self.index);
        cfg.set_value(&sec, "name", ConfigVariant::String(self.name.clone()));
        cfg.set_value(
            &sec,
            "platform",
            ConfigVariant::String(self.platform.clone()),
        );
        cfg.set_value(&sec, "runnable", ConfigVariant::Bool(self.runnable));
        cfg.set_value(
            &sec,
            "export_path",
            ConfigVariant::String(self.export_path.clone()),
        );
        cfg.set_value(
            &sec,
            "include_filter",
            ConfigVariant::String(self.include_filter.clone()),
        );
        cfg.set_value(
            &sec,
            "exclude_filter",
            ConfigVariant::String(self.exclude_filter.clone()),
        );
        cfg.set_value(
            &sec,
            "custom_features",
            ConfigVariant::PackedStringArray(self.custom_features.clone()),
        );

        let opt_sec = format!("preset.{}.options", self.index);
        for (k, v) in &self.options {
            cfg.set_value(&opt_sec, k, v.clone());
        }
    }

    /// Read a preset entry `[preset.{index}]` + `[preset.{index}.options]` from a [`GodotConfigFile`].
    #[must_use]
    pub fn read_from_config(cfg: &GodotConfigFile, index: usize) -> Option<Self> {
        let sec = format!("preset.{index}");
        if !cfg.has_section(&sec) {
            return None;
        }
        let get_str = |k: &str| match cfg.get_value(&sec, k) {
            Some(ConfigVariant::String(s)) => s.clone(),
            _ => String::new(),
        };
        let runnable = matches!(
            cfg.get_value(&sec, "runnable"),
            Some(ConfigVariant::Bool(true))
        );
        let custom_features = match cfg.get_value(&sec, "custom_features") {
            Some(ConfigVariant::PackedStringArray(v)) => v.clone(),
            _ => Vec::new(),
        };

        let opt_sec = format!("preset.{index}.options");
        let mut options = BTreeMap::new();
        for k in cfg.get_section_keys(&opt_sec) {
            if let Some(v) = cfg.get_value(&opt_sec, k) {
                options.insert(k.to_string(), v.clone());
            }
        }

        Some(Self {
            index,
            name: get_str("name"),
            platform: get_str("platform"),
            runnable,
            export_path: get_str("export_path"),
            include_filter: get_str("include_filter"),
            exclude_filter: get_str("exclude_filter"),
            custom_features,
            options,
        })
    }
}

fn format_ini_key(key: &str) -> String {
    if key.contains('=') || key.contains(' ') || key.contains('"') || key.contains(';') {
        format!("\"{}\"", escape_godot_string(key))
    } else {
        key.to_string()
    }
}

fn find_key_value_equals(line: &str) -> Option<usize> {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if ch == '=' && !in_quotes {
            return Some(idx);
        }
    }
    None
}

fn strip_inline_comment(s: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if !in_quotes && (ch == ';' || ch == '#') {
            return s[..idx].trim_end();
        }
    }
    s.trim()
}

fn is_balanced_variant_expr(s: &str) -> bool {
    let mut in_quotes = false;
    let mut escaped = false;
    let mut depth_paren = 0i32;
    let mut depth_bracket = 0i32;
    let mut depth_brace = 0i32;

    for ch in s.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if in_quotes {
            continue;
        }
        match ch {
            ';' | '#' => break,
            '(' => depth_paren += 1,
            ')' => depth_paren -= 1,
            '[' => depth_bracket += 1,
            ']' => depth_bracket -= 1,
            '{' => depth_brace += 1,
            '}' => depth_brace -= 1,
            _ => {}
        }
    }
    !in_quotes && depth_paren <= 0 && depth_bracket <= 0 && depth_brace <= 0
}

fn unescape_godot_string(raw: &str, line: usize) -> Result<String, ConfigFileError> {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('u') => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        if let Some(h) = chars.next() {
                            hex.push(h);
                        }
                    }
                    let code =
                        u32::from_str_radix(&hex, 16).map_err(|_| ConfigFileError::ParseError {
                            line,
                            message: format!("invalid \\u escape '\\u{hex}'"),
                        })?;
                    let decoded =
                        char::from_u32(code).ok_or_else(|| ConfigFileError::ParseError {
                            line,
                            message: format!("invalid unicode scalar U+{code:04X}"),
                        })?;
                    out.push(decoded);
                }
                Some(other) => out.push(other),
                None => {
                    return Err(ConfigFileError::ParseError {
                        line,
                        message: "trailing backslash in string literal".into(),
                    });
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

struct VariantParser<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
}

impl<'a> VariantParser<'a> {
    fn new(src: &'a str, line: usize) -> Self {
        Self { src, pos: 0, line }
    }

    fn err(&self, msg: impl Into<String>) -> ConfigFileError {
        ConfigFileError::ParseError {
            line: self.line,
            message: msg.into(),
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn consume_char(&mut self, expected: char) -> Result<(), ConfigFileError> {
        self.skip_ws();
        if self.peek() == Some(expected) {
            self.pos += expected.len_utf8();
            Ok(())
        } else {
            Err(self.err(format!(
                "expected '{expected}', found '{}'",
                self.rest().chars().take(12).collect::<String>()
            )))
        }
    }

    fn expect_eof(&mut self) -> Result<(), ConfigFileError> {
        self.skip_ws();
        if self.pos < self.src.len() {
            Err(self.err(format!("unexpected trailing tokens '{}'", self.rest())))
        } else {
            Ok(())
        }
    }

    fn parse_quoted_string(&mut self) -> Result<String, ConfigFileError> {
        self.consume_char('"')?;
        let start = self.pos;
        let mut escaped = false;
        while let Some(ch) = self.peek() {
            let len = ch.len_utf8();
            if escaped {
                escaped = false;
                self.pos += len;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                self.pos += len;
                continue;
            }
            if ch == '"' {
                let inner = &self.src[start..self.pos];
                self.pos += len;
                return unescape_godot_string(inner, self.line);
            }
            self.pos += len;
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_ident(&mut self) -> &'a str {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }

    fn parse_number(&mut self) -> Result<ConfigVariant, ConfigFileError> {
        self.skip_ws();
        let start = self.pos;
        let mut is_float = false;
        if matches!(self.peek(), Some('+' | '-')) {
            self.pos += 1;
        }
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.pos += 1;
            } else if ch == '.' || ch == 'e' || ch == 'E' {
                is_float = true;
                self.pos += 1;
                if matches!(ch, 'e' | 'E') && matches!(self.peek(), Some('+' | '-')) {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        let token = &self.src[start..self.pos];
        if token.is_empty() {
            return Err(self.err("expected numeric literal"));
        }
        if is_float {
            let f = token
                .parse::<f64>()
                .map_err(|_| self.err(format!("invalid float '{token}'")))?;
            Ok(ConfigVariant::Float(f))
        } else {
            let i = token
                .parse::<i64>()
                .map_err(|_| self.err(format!("invalid integer '{token}'")))?;
            Ok(ConfigVariant::Int(i))
        }
    }

    fn parse_f32_args(&mut self, expected: usize) -> Result<Vec<f32>, ConfigFileError> {
        self.consume_char('(')?;
        let mut args = Vec::with_capacity(expected);
        self.skip_ws();
        if self.peek() != Some(')') {
            loop {
                let v = self.parse_number()?;
                let f = match v {
                    ConfigVariant::Float(x) => x as f32,
                    ConfigVariant::Int(x) => x as f32,
                    _ => return Err(self.err("expected numeric constructor argument")),
                };
                args.push(f);
                self.skip_ws();
                if self.peek() == Some(',') {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(')') {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.consume_char(')')?;
        if expected > 0 && args.len() != expected {
            return Err(self.err(format!(
                "expected {expected} numeric args, got {}",
                args.len()
            )));
        }
        Ok(args)
    }

    fn parse_i32_args(&mut self, expected: usize) -> Result<Vec<i32>, ConfigFileError> {
        self.consume_char('(')?;
        let mut args = Vec::with_capacity(expected);
        self.skip_ws();
        if self.peek() != Some(')') {
            loop {
                let v = self.parse_number()?;
                let i = match v {
                    ConfigVariant::Int(x) => x as i32,
                    ConfigVariant::Float(x) => x as i32,
                    _ => return Err(self.err("expected integer constructor argument")),
                };
                args.push(i);
                self.skip_ws();
                if self.peek() == Some(',') {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(')') {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.consume_char(')')?;
        if expected > 0 && args.len() != expected {
            return Err(self.err(format!(
                "expected {expected} integer args, got {}",
                args.len()
            )));
        }
        Ok(args)
    }

    fn parse_value(&mut self) -> Result<ConfigVariant, ConfigFileError> {
        self.skip_ws();
        let ch = self
            .peek()
            .ok_or_else(|| self.err("unexpected end of value"))?;
        match ch {
            '"' => Ok(ConfigVariant::String(self.parse_quoted_string()?)),
            '&' => {
                self.pos += 1;
                Ok(ConfigVariant::StringName(self.parse_quoted_string()?))
            }
            '^' => {
                self.pos += 1;
                Ok(ConfigVariant::NodePath(self.parse_quoted_string()?))
            }
            '[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                while self.peek() != Some(']') {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    if self.peek() == Some(',') {
                        self.pos += 1;
                        self.skip_ws();
                    } else {
                        break;
                    }
                }
                self.consume_char(']')?;
                Ok(ConfigVariant::Array(items))
            }
            '{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                while self.peek() != Some('}') {
                    let key = if self.peek() == Some('"') {
                        self.parse_quoted_string()?
                    } else {
                        self.parse_ident().to_string()
                    };
                    self.consume_char(':')?;
                    let val = self.parse_value()?;
                    map.insert(key, val);
                    self.skip_ws();
                    if self.peek() == Some(',') {
                        self.pos += 1;
                        self.skip_ws();
                    } else {
                        break;
                    }
                }
                self.consume_char('}')?;
                Ok(ConfigVariant::Dictionary(map))
            }
            '-' | '+' | '0'..='9' => self.parse_number(),
            _ => {
                let ident = self.parse_ident();
                match ident {
                    "null" => Ok(ConfigVariant::Null),
                    "true" => Ok(ConfigVariant::Bool(true)),
                    "false" => Ok(ConfigVariant::Bool(false)),
                    "Vector2" => {
                        let a = self.parse_f32_args(2)?;
                        Ok(ConfigVariant::Vector2(a[0], a[1]))
                    }
                    "Vector2i" => {
                        let a = self.parse_i32_args(2)?;
                        Ok(ConfigVariant::Vector2i(a[0], a[1]))
                    }
                    "Vector3" => {
                        let a = self.parse_f32_args(3)?;
                        Ok(ConfigVariant::Vector3(a[0], a[1], a[2]))
                    }
                    "Vector3i" => {
                        let a = self.parse_i32_args(3)?;
                        Ok(ConfigVariant::Vector3i(a[0], a[1], a[2]))
                    }
                    "Vector4" => {
                        let a = self.parse_f32_args(4)?;
                        Ok(ConfigVariant::Vector4(a[0], a[1], a[2], a[3]))
                    }
                    "Rect2" => {
                        let a = self.parse_f32_args(4)?;
                        Ok(ConfigVariant::Rect2 {
                            x: a[0],
                            y: a[1],
                            w: a[2],
                            h: a[3],
                        })
                    }
                    "Color" => {
                        let a = self.parse_f32_args(0)?;
                        match a.len() {
                            3 => Ok(ConfigVariant::Color {
                                r: a[0],
                                g: a[1],
                                b: a[2],
                                a: 1.0,
                            }),
                            4 => Ok(ConfigVariant::Color {
                                r: a[0],
                                g: a[1],
                                b: a[2],
                                a: a[3],
                            }),
                            other => {
                                Err(self.err(format!("Color expects 3 or 4 args, got {other}")))
                            }
                        }
                    }
                    "NodePath" => {
                        self.consume_char('(')?;
                        let s = self.parse_quoted_string()?;
                        self.consume_char(')')?;
                        Ok(ConfigVariant::NodePath(s))
                    }
                    "StringName" => {
                        self.consume_char('(')?;
                        let s = self.parse_quoted_string()?;
                        self.consume_char(')')?;
                        Ok(ConfigVariant::StringName(s))
                    }
                    "PackedStringArray" | "PoolStringArray" => {
                        self.consume_char('(')?;
                        let mut items = Vec::new();
                        self.skip_ws();
                        while self.peek() != Some(')') {
                            items.push(self.parse_quoted_string()?);
                            self.skip_ws();
                            if self.peek() == Some(',') {
                                self.pos += 1;
                                self.skip_ws();
                            } else {
                                break;
                            }
                        }
                        self.consume_char(')')?;
                        Ok(ConfigVariant::PackedStringArray(items))
                    }
                    "PackedInt32Array" => {
                        let items = self.parse_i32_args(0)?;
                        Ok(ConfigVariant::PackedInt32Array(items))
                    }
                    "PackedFloat32Array" => {
                        let items = self.parse_f32_args(0)?;
                        Ok(ConfigVariant::PackedFloat32Array(items))
                    }
                    other => Err(self.err(format!("unknown variant token '{other}'"))),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_and_sha256_match_rfc1321_and_nist_test_vectors() {
        // RFC 1321 MD5 test vectors
        assert_eq!(
            hex_encode(&md5_digest(b"")),
            "d41d8cd98f00b204e9800998ecf8427e"
        );
        assert_eq!(
            hex_encode(&md5_digest(b"a")),
            "0cc175b9c0f1b6a831c399e269772661"
        );
        assert_eq!(
            hex_encode(&md5_digest(b"abc")),
            "900150983cd24fb0d6963f7d28e17f72"
        );
        assert_eq!(
            hex_encode(&md5_digest(b"message digest")),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            hex_encode(&md5_digest(b"abcdefghijklmnopqrstuvwxyz")),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );

        // FIPS 180-4 SHA-256 test vectors
        assert_eq!(
            hex_encode(&sha256_digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256_digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256_digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn pck_v2_and_v3_deterministic_roundtrip_alignment_and_md5_tamper_detection() {
        for version in [PckFormatVersion::V2, PckFormatVersion::V3] {
            let mut packer = PckPacker::new(PckPackOptions {
                format_version: version,
                engine_version: [4, 5, 1],
                alignment: 64,
                relative_filebase: true,
                sparse_bundle: false,
            });
            packer
                .add_file_bytes("res://scenes/main.tscn", b"[gd_scene format=3]\n".to_vec())
                .unwrap();
            packer
                .add_file_bytes("scripts/player.gd", b"extends CharacterBody3D\n".to_vec())
                .unwrap();
            packer.add_sparse_directory("res://empty_cache").unwrap();

            let bytes_a = packer.flush_to_bytes().unwrap();
            let bytes_b = packer.flush_to_bytes().unwrap();
            assert_eq!(
                bytes_a, bytes_b,
                "reproducible builds must be byte-identical"
            );
            assert_eq!(&bytes_a[0..4], GDPC_MAGIC);

            let archive = PckArchive::from_bytes(bytes_a.clone(), 0).unwrap();
            assert_eq!(archive.header.format_version, version);
            assert_eq!(archive.header.engine_version, [4, 5, 1]);
            assert_eq!(
                archive.header.file_base % 64,
                0,
                "file_base must respect 64B alignment"
            );
            assert_eq!(archive.verify_all_entries().unwrap(), 3);
            assert_eq!(
                archive.read_file("scenes/main.tscn").unwrap(),
                b"[gd_scene format=3]\n"
            );
            assert_eq!(
                archive.read_file("res://scripts/player.gd").unwrap(),
                b"extends CharacterBody3D\n"
            );

            // Corrupt 1 payload byte and assert MD5 detection catches it
            let mut tampered = bytes_a;
            let main_entry = archive
                .entries
                .iter()
                .find(|e| e.path == "scenes/main.tscn")
                .unwrap();
            let byte_pos = (archive.header.file_base + main_entry.offset) as usize;
            tampered[byte_pos] ^= 0xFF;
            let tampered_arch = PckArchive::from_bytes(tampered, 0).unwrap();
            let err = tampered_arch.read_file("scenes/main.tscn").unwrap_err();
            assert!(
                matches!(err, PckError::Md5Mismatch { .. }),
                "expected Md5Mismatch, got {err:?}"
            );
        }
    }

    #[test]
    fn self_contained_embedded_executable_pack_and_gdpc_footer_detection() {
        let fake_elf = vec![
            0x7F, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00, 0xAA, 0xBB, 0xCC, 0xDD,
        ];
        let mut packer = PckPacker::new(PckPackOptions {
            format_version: PckFormatVersion::V3,
            ..Default::default()
        });
        packer
            .add_file_bytes("res://project.godot", b"config_version=5\n".to_vec())
            .unwrap();

        for footer in [EmbeddedTrailerMagic::Pack, EmbeddedTrailerMagic::Gdpc] {
            let embedded = packer.embed_in_executable(&fake_elf, footer).unwrap();
            let (start, size, detected_magic) =
                detect_embedded_pck_trailer(&embedded).expect("trailer detected");
            assert_eq!(start, fake_elf.len() as u64);
            assert_eq!(detected_magic, footer);
            assert_eq!(
                start + size + PCK_EMBEDDED_TRAILER_SIZE as u64,
                embedded.len() as u64
            );

            let archive = PckArchive::from_bytes(embedded, 0).unwrap();
            assert_eq!(
                archive.read_file("project.godot").unwrap(),
                b"config_version=5\n"
            );
        }
    }

    #[test]
    fn pack_overlay_vfs_dlc_override_no_replace_and_sparse_removal_tombstone() {
        // Base game pack (v2)
        let mut base = PckPacker::new(PckPackOptions::default());
        base.add_file_bytes("res://data/config.cfg", b"version=1".to_vec())
            .unwrap();
        base.add_file_bytes("res://data/obsolete.bin", b"old_asset".to_vec())
            .unwrap();
        base.add_file_bytes("res://data/shared.txt", b"base_shared".to_vec())
            .unwrap();
        let base_bytes = base.flush_to_bytes().unwrap();

        // DLC patch pack (v3, sparse): overrides config.cfg, deletes obsolete.bin, adds new DLC map
        let mut dlc = PckPacker::new(PckPackOptions {
            format_version: PckFormatVersion::V3,
            sparse_bundle: true,
            ..Default::default()
        });
        dlc.add_file_bytes("res://data/config.cfg", b"version=2_dlc".to_vec())
            .unwrap();
        dlc.add_file_bytes("res://dlc/island.tscn", b"dlc_island".to_vec())
            .unwrap();
        dlc.add_removal_tombstone("res://data/obsolete.bin")
            .unwrap();
        dlc.add_sparse_directory("res://dlc/screenshots").unwrap();
        let dlc_bytes = dlc.flush_to_bytes().unwrap();

        // Non-replacing mod pack: attempts to overwrite shared.txt with replace_files=false
        let mut mod_pack = PckPacker::new(PckPackOptions::default());
        mod_pack
            .add_file_bytes("res://data/shared.txt", b"mod_should_not_override".to_vec())
            .unwrap();
        mod_pack
            .add_file_bytes("res://mods/extra.txt", b"mod_extra".to_vec())
            .unwrap();
        let mod_bytes = mod_pack.flush_to_bytes().unwrap();

        let mut vfs = PackOverlayVfs::new();
        let s0 = vfs
            .load_resource_pack_bytes("base.pck", base_bytes, true, 0)
            .unwrap();
        assert_eq!(s0.files_added, 3);

        let s1 = vfs
            .load_resource_pack_bytes("dlc_patch.pck", dlc_bytes, true, 0)
            .unwrap();
        assert_eq!(s1.files_replaced, 1);
        assert_eq!(s1.files_added, 1);
        assert_eq!(s1.files_removed, 1);
        assert_eq!(s1.sparse_dirs_added, 1);

        let s2 = vfs
            .load_resource_pack_bytes("soft_mod.pck", mod_bytes, false, 0)
            .unwrap();
        assert_eq!(s2.files_replaced, 0);
        assert_eq!(s2.files_added, 1);

        // Verify resolution
        assert_eq!(
            vfs.read_file("res://data/config.cfg").unwrap(),
            b"version=2_dlc"
        );
        assert_eq!(
            vfs.entry_source_pack("data/config.cfg"),
            Some("dlc_patch.pck")
        );
        assert!(!vfs.file_exists("res://data/obsolete.bin"));
        assert_eq!(vfs.read_file("data/shared.txt").unwrap(), b"base_shared");
        assert_eq!(vfs.read_file("mods/extra.txt").unwrap(), b"mod_extra");
        assert!(vfs.dir_exists("res://dlc/screenshots"));

        // Verify SHA-256 single-file check & full VFS integrity report
        let expected_sha = sha256_digest(b"dlc_island");
        assert_eq!(
            vfs.read_file_verified_sha256("dlc/island.tscn", &expected_sha)
                .unwrap(),
            b"dlc_island"
        );
        let report = vfs.verify_all().unwrap();
        assert_eq!(report.mounted_pack_count, 3);
        assert_eq!(report.active_file_count, 4);
        assert_eq!(report.combined_sha256_hex.len(), 64);

        // Path traversal rejected
        assert!(matches!(
            normalize_pck_path("res://../../etc/passwd"),
            Err(PckError::InvalidPath(_))
        ));
    }

    #[test]
    fn godot_config_file_project_godot_and_export_presets_roundtrip() {
        let sample = r#"; Engine configuration file.
; Generated by Foreplay Export Suite.

config_version=5

[application]
config/name="Foreplay \"Noir\"\nDemo"
config/features=PackedStringArray("4.4", "Forward Plus", "Vulkan")
boot_splash/bg_color=Color(0.08, 0.09, 0.12, 1.0) ; inline comment

[display]
window/size/viewport_width=1920
window/size/viewport_height=1080
window/size/bounds=Rect2(0.0, 0.0, 1920.0, 1080.0)
window/stretch/scale=1.25

[physics]
common/gravity_vector=Vector3(0.0, -9.81, 0.0)
2d/default_gravity_vector=Vector2(0.0, 1.0)
custom/quat_hint=Vector4(0.0, 0.0, 0.0, 1.0)
camera/node=NodePath("World/Player/Camera3D")
meta/tags={
    "genre": &"action",
    "weights": PackedFloat32Array(0.5, 1.0),
    "ids": PackedInt32Array(10, 20, 30)
}
"#;

        let parsed = GodotConfigFile::parse(sample).expect("parse sample project.godot");
        assert_eq!(
            parsed.get_value("", "config_version"),
            Some(&ConfigVariant::Int(5))
        );
        assert_eq!(
            parsed.get_value("application", "config/name"),
            Some(&ConfigVariant::String("Foreplay \"Noir\"\nDemo".into()))
        );
        assert_eq!(
            parsed.get_value("application", "config/features"),
            Some(&ConfigVariant::PackedStringArray(vec![
                "4.4".into(),
                "Forward Plus".into(),
                "Vulkan".into(),
            ]))
        );
        assert_eq!(
            parsed.get_value("display", "window/size/bounds"),
            Some(&ConfigVariant::Rect2 {
                x: 0.0,
                y: 0.0,
                w: 1920.0,
                h: 1080.0,
            })
        );
        assert_eq!(
            parsed.get_value("physics", "common/gravity_vector"),
            Some(&ConfigVariant::Vector3(0.0, -9.81, 0.0))
        );
        assert_eq!(
            parsed.get_value("physics", "camera/node"),
            Some(&ConfigVariant::NodePath("World/Player/Camera3D".into()))
        );

        // Re-encode and re-parse for exact AST roundtrip fidelity
        let encoded = parsed.encode_to_text();
        let reparsed = GodotConfigFile::parse(&encoded).expect("reparse encoded config");
        assert_eq!(parsed, reparsed);

        // Verify export_presets.cfg structured preset roundtrip
        let mut preset_cfg = GodotConfigFile::new();
        let mut opts = BTreeMap::new();
        opts.insert(
            "binary_format/architecture".to_string(),
            ConfigVariant::String("universal".into()),
        );
        opts.insert(
            "codesign/entitlements/allow_jit".to_string(),
            ConfigVariant::Bool(true),
        );
        opts.insert("texture_format/bptc".to_string(), ConfigVariant::Bool(true));
        let preset = ExportPresetRecord {
            index: 0,
            name: "macOS".into(),
            platform: "macOS".into(),
            runnable: true,
            export_path: "dist/Foreplay.app".into(),
            include_filter: "*.wgsl,*.pck".into(),
            exclude_filter: "*.tmp".into(),
            custom_features: vec!["metal".into(), "arm64".into()],
            options: opts,
        };
        preset.write_to_config(&mut preset_cfg);
        let cfg_text = preset_cfg.encode_to_text();
        let parsed_preset_cfg = GodotConfigFile::parse(&cfg_text).unwrap();
        let restored = ExportPresetRecord::read_from_config(&parsed_preset_cfg, 0).unwrap();
        assert_eq!(preset, restored);
    }

    #[test]
    fn pck_from_bytes_rejects_u32_max_path_len_dir_offset_and_file_count_overflow() {
        // 1. V3 header with dir_offset = u64::MAX (previously panicked at off + 4).
        let mut dir_ovf = vec![0_u8; PCK_V3_HEADER_SIZE + 16];
        dir_ovf[0..4].copy_from_slice(GDPC_MAGIC);
        dir_ovf[4..8].copy_from_slice(&3_u32.to_le_bytes()); // V3
        dir_ovf[32..40].copy_from_slice(&u64::MAX.to_le_bytes()); // dir_offset = u64::MAX
        assert!(PckArchive::from_bytes(dir_ovf, 0).is_err());

        // 2. V2 header with file_count = u32::MAX on tiny buffer (must not OOM).
        let mut count_oom = vec![0_u8; PCK_V2_HEADER_SIZE + 16];
        count_oom[0..4].copy_from_slice(GDPC_MAGIC);
        count_oom[4..8].copy_from_slice(&2_u32.to_le_bytes()); // V2
        count_oom[PCK_V2_HEADER_SIZE..PCK_V2_HEADER_SIZE + 4]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            PckArchive::from_bytes(count_oom, 0),
            Err(PckError::UnexpectedEof { .. })
        ));

        // 3. V2 header with file_count = 1 and path_len = u32::MAX (checked_add prevents wrap).
        let mut path_ovf = vec![0_u8; PCK_V2_HEADER_SIZE + 64];
        path_ovf[0..4].copy_from_slice(GDPC_MAGIC);
        path_ovf[4..8].copy_from_slice(&2_u32.to_le_bytes()); // V2
        path_ovf[PCK_V2_HEADER_SIZE..PCK_V2_HEADER_SIZE + 4].copy_from_slice(&1_u32.to_le_bytes());
        path_ovf[PCK_V2_HEADER_SIZE + 4..PCK_V2_HEADER_SIZE + 8]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(PckArchive::from_bytes(path_ovf, 0).is_err());

        // 4. explicit_offset = u64::MAX -> Err cleanly without panic.
        assert!(PckArchive::from_bytes(vec![0_u8; 64], u64::MAX).is_err());
    }
}
