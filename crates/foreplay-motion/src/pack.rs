// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shareable Instinct Pack (`.fipack`) binary container format.
//!
//! Layout:
//! - Magic: `FPACK01` (7 bytes)
//! - Version: `1u8` (1 byte)
//! - Metadata JSON length: `u32` LE
//! - Metadata JSON bytes (UTF-8, [`PackMetadata`])
//! - Instinct payload length: `u32` LE
//! - Embedded `FPINST01` bytes ([`Instinct::to_bytes`])
//! - Integrity checksum: `u64` LE FNV-1a 64-bit over all preceding bytes
//!
//! A `.fipack` stores only metadata and learned network weights — never raw
//! animation clips or third-party keyframes.

use crate::instinct::Instinct;
use std::fmt;
use std::path::Path;

/// Container magic bytes.
pub const PACK_MAGIC: &[u8; 7] = b"FPACK01";
/// Current container format version.
pub const PACK_VERSION: u8 = 1;
/// Hard bound on JSON metadata header size (4 MiB).
const MAX_META_BYTES: usize = 4 * 1024 * 1024;
/// Hard bound on embedded `FPINST01` payload size (256 MiB).
const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
/// Minimum container size: magic + version + meta_len + payload_len + checksum.
const MIN_PACK_BYTES: usize = 7 + 1 + 4 + 4 + 8;

/// FNV-1a 64-bit checksum over `bytes`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Pack license classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackLicense {
    Open,
    Private,
}

impl PackLicense {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Private => "private",
        }
    }

    /// Parses `"open"` or `"private"` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, PackError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "open" => Ok(Self::Open),
            "private" => Ok(Self::Private),
            other => Err(PackError::InvalidMetadata(format!(
                "license must be \"open\" or \"private\", got \"{other}\""
            ))),
        }
    }
}

impl fmt::Display for PackLicense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata header stored in a `.fipack` container.
///
/// Contains provenance and quality summary only — never raw clips or keyframes.
#[derive(Clone, Debug, PartialEq)]
pub struct PackMetadata {
    pub name: String,
    pub author: String,
    pub version: String,
    pub description: String,
    pub created_utc: String,
    pub license: String,
    pub shareable: bool,
    pub clip_count: usize,
    pub frame_count: usize,
    pub holdout_err_deg: f32,
    pub hidden_width: usize,
    pub sources: Vec<String>,
}

impl Default for PackMetadata {
    fn default() -> Self {
        Self {
            name: String::new(),
            author: String::new(),
            version: "1.0.0".into(),
            description: String::new(),
            created_utc: String::new(),
            license: PackLicense::Private.as_str().into(),
            shareable: false,
            clip_count: 0,
            frame_count: 0,
            holdout_err_deg: 0.0,
            hidden_width: 0,
            sources: Vec::new(),
        }
    }
}

impl PackMetadata {
    /// Serializes metadata to a compact UTF-8 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        push_kv_str(&mut out, "name", &self.name, true);
        push_kv_str(&mut out, "author", &self.author, false);
        push_kv_str(&mut out, "version", &self.version, false);
        push_kv_str(&mut out, "description", &self.description, false);
        push_kv_str(&mut out, "created_utc", &self.created_utc, false);
        push_kv_str(&mut out, "license", &self.license, false);
        out.push_str(&format!(",\"shareable\":{}", self.shareable));
        out.push_str(&format!(",\"clip_count\":{}", self.clip_count));
        out.push_str(&format!(",\"frame_count\":{}", self.frame_count));
        let err = if self.holdout_err_deg.is_finite() {
            self.holdout_err_deg
        } else {
            0.0
        };
        out.push_str(&format!(",\"holdout_err_deg\":{err:.4}"));
        out.push_str(&format!(",\"hidden_width\":{}", self.hidden_width));
        out.push_str(",\"sources\":[");
        for (i, s) in self.sources.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, s);
        }
        out.push_str("]}");
        out
    }

    /// Parses metadata from a UTF-8 JSON object.
    pub fn from_json(text: &str) -> Result<Self, PackError> {
        let mut p = JsonParser::new(text);
        let mut meta = PackMetadata::default();
        p.skip_ws();
        p.expect_byte(b'{')?;
        p.skip_ws();
        if p.peek() == Some(b'}') {
            p.pos += 1;
            p.skip_ws();
            if p.pos != p.bytes.len() {
                return Err(PackError::InvalidMetadata("trailing data after JSON object".into()));
            }
            return Ok(meta);
        }
        loop {
            p.skip_ws();
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect_byte(b':')?;
            p.skip_ws();
            match key.as_str() {
                "name" => meta.name = p.parse_string()?,
                "author" => meta.author = p.parse_string()?,
                "version" => meta.version = p.parse_string()?,
                "description" => meta.description = p.parse_string()?,
                "created_utc" => meta.created_utc = p.parse_string()?,
                "license" => {
                    let lic = p.parse_string()?;
                    let parsed = PackLicense::parse(&lic)?;
                    meta.license = parsed.as_str().into();
                }
                "shareable" => meta.shareable = p.parse_bool()?,
                "clip_count" => meta.clip_count = p.parse_u64()? as usize,
                "frame_count" => meta.frame_count = p.parse_u64()? as usize,
                "holdout_err_deg" => {
                    let v = p.parse_f64()? as f32;
                    if !v.is_finite() {
                        return Err(PackError::InvalidMetadata("holdout_err_deg must be finite".into()));
                    }
                    meta.holdout_err_deg = v;
                }
                "hidden_width" => meta.hidden_width = p.parse_u64()? as usize,
                "sources" => meta.sources = p.parse_string_array()?,
                _ => p.skip_value()?,
            }
            p.skip_ws();
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => {
                    return Err(PackError::InvalidMetadata("expected ',' or '}' in JSON object".into()));
                }
            }
        }
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(PackError::InvalidMetadata("trailing data after JSON object".into()));
        }
        Ok(meta)
    }
}

/// Errors produced when reading, verifying, or writing a `.fipack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u8),
    LengthOverflow,
    ChecksumMismatch { expected: u64, actual: u64 },
    InvalidMetadata(String),
    InvalidInstinct,
    Io(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "pack file is too short to be a valid .fipack"),
            Self::BadMagic => write!(f, "invalid magic header (expected FPACK01)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .fipack version {v}"),
            Self::LengthOverflow => write!(f, "pack header or payload length is out of bounds"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "checksum mismatch: expected {expected:016x}, got {actual:016x}")
            }
            Self::InvalidMetadata(msg) => write!(f, "invalid metadata JSON: {msg}"),
            Self::InvalidInstinct => write!(f, "embedded FPINST01 payload is invalid"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for PackError {}

/// A shareable trained [`Instinct`] wrapped with metadata and integrity checksum.
#[derive(Clone, Debug, PartialEq)]
pub struct InstinctPack {
    metadata: PackMetadata,
    instinct: Instinct,
}

impl InstinctPack {
    /// Creates a new pack from metadata and a trained [`Instinct`].
    #[must_use]
    pub fn new(metadata: PackMetadata, instinct: Instinct) -> Self {
        Self { metadata, instinct }
    }

    /// Borrow pack metadata.
    #[must_use]
    pub fn metadata(&self) -> &PackMetadata {
        &self.metadata
    }

    /// Borrow embedded [`Instinct`].
    #[must_use]
    pub fn instinct(&self) -> &Instinct {
        &self.instinct
    }

    /// Unwraps and returns the embedded [`Instinct`].
    #[must_use]
    pub fn into_instinct(self) -> Instinct {
        self.instinct
    }

    /// Encodes this pack to the `.fipack` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let meta_json = self.metadata.to_json();
        let meta_bytes = meta_json.as_bytes();
        let payload = self.instinct.to_bytes();
        let mut out = Vec::with_capacity(
            PACK_MAGIC.len() + 1 + 4 + meta_bytes.len() + 4 + payload.len() + 8,
        );
        out.extend_from_slice(PACK_MAGIC);
        out.push(PACK_VERSION);
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(meta_bytes);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Decodes and verifies a `.fipack` byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PackError> {
        let (meta_bytes, payload_bytes, _checksum) = split_and_verify(bytes)?;
        let meta_str = std::str::from_utf8(meta_bytes)
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
        let metadata = PackMetadata::from_json(meta_str)?;
        let instinct = Instinct::from_bytes(payload_bytes).ok_or(PackError::InvalidInstinct)?;
        Ok(Self { metadata, instinct })
    }

    /// Verifies container framing, version, and checksum without decoding the weights.
    ///
    /// Returns `(metadata, checksum_fnv1a64)`.
    pub fn inspect_bytes(bytes: &[u8]) -> Result<(PackMetadata, u64), PackError> {
        let (meta_bytes, payload_bytes, checksum) = split_and_verify(bytes)?;
        let meta_str = std::str::from_utf8(meta_bytes)
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
        let metadata = PackMetadata::from_json(meta_str)?;
        if !payload_bytes.starts_with(b"FPINST01") {
            return Err(PackError::InvalidInstinct);
        }
        Ok((metadata, checksum))
    }

    /// Saves this pack to disk at `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PackError> {
        std::fs::write(path, self.to_bytes()).map_err(|e| PackError::Io(e.to_string()))
    }

    /// Loads and verifies a pack from disk at `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PackError> {
        let bytes = std::fs::read(path).map_err(|e| PackError::Io(e.to_string()))?;
        Self::from_bytes(&bytes)
    }
}

fn split_and_verify(bytes: &[u8]) -> Result<(&[u8], &[u8], u64), PackError> {
    if bytes.len() < MIN_PACK_BYTES {
        return Err(PackError::TooShort);
    }
    if &bytes[..7] != PACK_MAGIC {
        return Err(PackError::BadMagic);
    }
    let version = bytes[7];
    if version != PACK_VERSION {
        return Err(PackError::UnsupportedVersion(version));
    }
    let body_end = bytes.len() - 8;
    let body = &bytes[..body_end];
    let expected = u64::from_le_bytes(bytes[body_end..].try_into().map_err(|_| PackError::TooShort)?);
    let actual = fnv1a_64(body);
    if expected != actual {
        return Err(PackError::ChecksumMismatch { expected, actual });
    }
    let mut cursor = 8usize;
    let meta_len = u32::from_le_bytes(
        body.get(cursor..cursor + 4)
            .ok_or(PackError::LengthOverflow)?
            .try_into()
            .map_err(|_| PackError::LengthOverflow)?,
    ) as usize;
    cursor += 4;
    if meta_len > MAX_META_BYTES {
        return Err(PackError::LengthOverflow);
    }
    let meta_end = cursor.checked_add(meta_len).ok_or(PackError::LengthOverflow)?;
    let meta_bytes = body.get(cursor..meta_end).ok_or(PackError::LengthOverflow)?;
    cursor = meta_end;

    let payload_len = u32::from_le_bytes(
        body.get(cursor..cursor + 4)
            .ok_or(PackError::LengthOverflow)?
            .try_into()
            .map_err(|_| PackError::LengthOverflow)?,
    ) as usize;
    cursor += 4;
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(PackError::LengthOverflow);
    }
    let payload_end = cursor
        .checked_add(payload_len)
        .ok_or(PackError::LengthOverflow)?;
    if payload_end != body.len() {
        return Err(PackError::LengthOverflow);
    }
    let payload_bytes = &body[cursor..payload_end];
    Ok((meta_bytes, payload_bytes, actual))
}

fn push_kv_str(out: &mut String, key: &str, value: &str, first: bool) {
    if !first {
        out.push(',');
    }
    push_json_str(out, key);
    out.push(':');
    push_json_str(out, value);
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), PackError> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(PackError::InvalidMetadata(format!(
                "expected '{}' at byte {}",
                b as char, self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, PackError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| PackError::InvalidMetadata("unterminated escape".into()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(PackError::InvalidMetadata(
                                        "missing low surrogate in \\u escape".into(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(PackError::InvalidMetadata(
                                        "invalid low surrogate in \\u escape".into(),
                                    ));
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp).ok_or_else(|| {
                                    PackError::InvalidMetadata("invalid unicode scalar".into())
                                })?
                            } else {
                                char::from_u32(u32::from(code)).ok_or_else(|| {
                                    PackError::InvalidMetadata("invalid unicode scalar".into())
                                })?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(PackError::InvalidMetadata(format!(
                                "invalid escape \\{}",
                                other as char
                            )));
                        }
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    let start = self.pos - 1;
                    while let Some(c) = self.peek() {
                        if c < 0x80 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| PackError::InvalidMetadata(e.to_string()))?;
                    out.push_str(slice);
                }
            }
        }
        Err(PackError::InvalidMetadata("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, PackError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| PackError::InvalidMetadata("truncated \\u escape".into()))?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| PackError::InvalidMetadata("non-ASCII \\u escape".into()))?;
        self.pos += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| PackError::InvalidMetadata("invalid hex in \\u escape".into()))
    }

    fn parse_bool(&mut self) -> Result<bool, PackError> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(PackError::InvalidMetadata("expected boolean".into()))
        }
    }

    fn parse_number_token(&mut self) -> Result<&'a str, PackError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if start == self.pos {
            return Err(PackError::InvalidMetadata("expected number".into()));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_u64(&mut self) -> Result<u64, PackError> {
        self.parse_number_token()?
            .parse::<u64>()
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_f64(&mut self) -> Result<f64, PackError> {
        self.parse_number_token()?
            .parse::<f64>()
            .map_err(|e| PackError::InvalidMetadata(e.to_string()))
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, PackError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            out.push(self.parse_string()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(PackError::InvalidMetadata(
                        "expected ',' or ']' in string array".into(),
                    ));
                }
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), PackError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b't' | b'f') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'n') => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(PackError::InvalidMetadata("invalid literal".into()))
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(PackError::InvalidMetadata("unterminated array".into())),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(PackError::InvalidMetadata("unterminated object".into())),
                    }
                }
            }
            Some(_) => {
                let _ = self.parse_number_token()?;
                Ok(())
            }
            None => Err(PackError::InvalidMetadata("unexpected end of JSON".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comfort::Body;
    use crate::instinct::{IN, OUT};
    use crate::skeleton::Globals;
    use bevy_math::{Quat, Vec3};

    fn sample_instinct() -> Instinct {
        let sizes = vec![IN, 16, OUT];
        let mut s = 42u32;
        let mut rng = |n: usize| {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (s >> 16) as f32 / 65536.0 - 0.5
                })
                .collect::<Vec<_>>()
        };
        let layers = sizes
            .windows(2)
            .map(|w| (rng(w[0] * w[1]), rng(w[1])))
            .collect();
        Instinct {
            mean: [0.05; IN],
            scale: [1.2; IN],
            sizes,
            layers,
            sources: "open test-set".into(),
        }
    }

    fn sample_meta() -> PackMetadata {
        PackMetadata {
            name: "Locomotion \"Alpha\"\nPack".into(),
            author: "Andreas & Team".into(),
            version: "1.2.3".into(),
            description: "Test pack with unicode: café & C:\\path".into(),
            created_utc: "2026-12-23T21:00:00Z".into(),
            license: PackLicense::Open.as_str().into(),
            shareable: true,
            clip_count: 120,
            frame_count: 14_400,
            holdout_err_deg: 7.25,
            hidden_width: 128,
            sources: vec!["Open locomotion".into(), "Open gestures\\waves".into()],
        }
    }

    #[test]
    fn round_trip_bytes_and_file() {
        let pack = InstinctPack::new(sample_meta(), sample_instinct());
        let bytes = pack.to_bytes();
        assert_eq!(&bytes[..7], PACK_MAGIC);
        assert_eq!(bytes[7], PACK_VERSION);

        let decoded = InstinctPack::from_bytes(&bytes).expect("round-trip decode");
        assert_eq!(decoded, pack);

        let tmp = std::env::temp_dir().join(format!("fp_instinct_pack_test_{}.fipack", std::process::id()));
        pack.save(&tmp).expect("save pack");
        let loaded = InstinctPack::load(&tmp).expect("load pack");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded, pack);

        let (inspected, checksum) = InstinctPack::inspect_bytes(&bytes).expect("inspect pack");
        assert_eq!(inspected, sample_meta());
        assert_ne!(checksum, 0);
    }

    #[test]
    fn rejects_checksum_tampering_and_bad_magic() {
        let pack = InstinctPack::new(sample_meta(), sample_instinct());
        let bytes = pack.to_bytes();

        // Tamper metadata byte
        let mut tampered_meta = bytes.clone();
        tampered_meta[16] ^= 0x01;
        assert!(matches!(
            InstinctPack::from_bytes(&tampered_meta),
            Err(PackError::ChecksumMismatch { .. })
        ));

        // Tamper payload byte
        let mut tampered_payload = bytes.clone();
        let mid = bytes.len() - 16;
        tampered_payload[mid] ^= 0x80;
        assert!(matches!(
            InstinctPack::from_bytes(&tampered_payload),
            Err(PackError::ChecksumMismatch { .. })
        ));

        // Tamper checksum byte
        let mut tampered_cs = bytes.clone();
        *tampered_cs.last_mut().unwrap() ^= 0xff;
        assert!(matches!(
            InstinctPack::from_bytes(&tampered_cs),
            Err(PackError::ChecksumMismatch { .. })
        ));

        // Bad magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(InstinctPack::from_bytes(&bad_magic), Err(PackError::BadMagic)));

        // Unsupported version
        let mut bad_ver = bytes.clone();
        bad_ver[7] = 99;
        assert!(matches!(
            InstinctPack::from_bytes(&bad_ver),
            Err(PackError::UnsupportedVersion(99))
        ));

        // Truncated
        assert!(matches!(
            InstinctPack::from_bytes(&bytes[..10]),
            Err(PackError::TooShort)
        ));
    }

    #[test]
    fn loaded_pack_executes_instinct_fill() {
        let pack = InstinctPack::new(sample_meta(), sample_instinct());
        let bytes = pack.to_bytes();
        let loaded = InstinctPack::from_bytes(&bytes).expect("decode pack");
        let sk = crate::own::skeleton();
        let body = Body::human(&sk);
        let tips = [
            Vec3::new(0.3, 1.15, 0.25),
            Vec3::new(-0.3, 1.15, 0.25),
            Vec3::new(0.12, 0.08, 0.1),
            Vec3::new(-0.12, 0.08, -0.1),
            Vec3::new(0.0, 1.62, 0.02),
        ];
        let mut g = Globals::default();
        loaded
            .instinct()
            .fill(&sk, &body, (Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY), tips, &mut g);
        assert_eq!(g.pos.len(), sk.len());
        assert!(g.pos.iter().all(|p| p.is_finite()));
        assert!(g.rot.iter().all(|q| q.is_finite()));
    }

    #[test]
    fn metadata_json_handles_unknown_fields_and_license_validation() {
        let json = r#"{"name":"A","extra":{"nested":[1,2,true,null]},"license":"open","shareable":true,"clip_count":5}"#;
        let meta = PackMetadata::from_json(json).expect("parse with extra field");
        assert_eq!(meta.name, "A");
        assert_eq!(meta.license, "open");
        assert!(meta.shareable);
        assert_eq!(meta.clip_count, 5);

        let bad_lic = r#"{"license":"apache2"}"#;
        assert!(matches!(
            PackMetadata::from_json(bad_lic),
            Err(PackError::InvalidMetadata(_))
        ));
    }
}
