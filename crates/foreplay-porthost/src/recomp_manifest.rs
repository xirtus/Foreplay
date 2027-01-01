//! `z-rust`-inspired Recomp Manifest (`recomp.json`), Permit-Based `OracleClock`,
//! and First-Divergent-Frame `DifferentialTraceReport` (`foreplay-porthost::recomp_manifest`).
//!
//! Enforces strict BYO-ROM clean-room discipline:
//! - User-owned retail binaries are verified via FNV-1a 64-bit or FIPS 180-4 SHA-256 hex digests.
//! - Virtual filesystem (`port://`) mount rules map read-only paths with traversal protection.
//! - `bundles_copyrighted_assets` is strictly required to be `false`.
//! - [`OracleClock`] enforces exact `60 Hz` input frame -> `2 × 120 Hz` fixed physics step permits.
//! - [`DifferentialTraceReport`] pinpoints the exact first-divergent frame against upstream traces.
//!
//! Licensed under `GPL-3.0-only`.

use crate::oracle::OracleFrameSample;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

/// Default upstream console/game input cadence (`60 Hz`).
pub const DEFAULT_INPUT_HZ: u32 = 60;
/// Default fixed physics simulation cadence (`120 Hz` = `2 × 60 Hz`).
pub const DEFAULT_PHYSICS_HZ: u32 = 120;
/// Fixed chunk size (`64 KiB`) used when streaming binary verification digests from disk.
pub const STREAM_HASH_CHUNK_BYTES: usize = 64 * 1024;

/// Errors returned during `recomp.json` parsing, policy validation, binary verification,
/// or [`OracleClock`] permit scheduling.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RecompManifestError {
    #[error("failed to parse recomp.json: {0}")]
    JsonParse(String),
    #[error("unsupported recomp manifest schema version: {0}")]
    UnsupportedSchemaVersion(u32),
    #[error(
        "copyrighted asset bundling is strictly forbidden (bundles_copyrighted_assets must be false)"
    )]
    CopyrightedAssetsForbidden,
    #[error("recomp manifest must declare at least one user-owned binary")]
    NoBinariesDeclared,
    #[error("invalid digest hex for binary '{binary_id}': {reason}")]
    InvalidDigestHex { binary_id: String, reason: String },
    #[error("invalid relative path '{0}' (traversal or absolute path forbidden)")]
    InvalidRelativePath(String),
    #[error("invalid virtual mount point '{0}' (must start with 'port://')")]
    InvalidMountPoint(String),
    #[error("binary '{0}' not found in recomp manifest")]
    BinaryNotFound(String),
    #[error("I/O error reading '{path}': {message}")]
    Io { path: String, message: String },
    #[error("invalid oracle clock cadence: input_hz={input_hz}, physics_hz={physics_hz}")]
    InvalidClockCadence { input_hz: u32, physics_hz: u32 },
    #[error("cannot begin next input frame while {remaining} physics permit(s) remain unconsumed")]
    UnconsumedPhysicsPermits { remaining: u32 },
}

/// Supported hash algorithms for verifying user-owned retail binaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DigestAlgorithm {
    Fnv1a64,
    Sha256,
}

impl DigestAlgorithm {
    /// Expected lowercase hex string length for this digest algorithm.
    #[must_use]
    pub const fn expected_hex_len(self) -> usize {
        match self {
            Self::Fnv1a64 => 16,
            Self::Sha256 => 64,
        }
    }

    /// Computes the lowercase hexadecimal digest of `bytes`.
    #[must_use]
    pub fn compute_hex(self, bytes: &[u8]) -> String {
        match self {
            Self::Fnv1a64 => fnv1a_64_hex(bytes),
            Self::Sha256 => sha256_hex(bytes),
        }
    }
}

/// Hex digest specification attached to a user-owned binary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryDigest {
    pub algorithm: DigestAlgorithm,
    pub hex: String,
}

impl BinaryDigest {
    /// Constructs a new [`BinaryDigest`].
    #[must_use]
    pub fn new(algorithm: DigestAlgorithm, hex: impl Into<String>) -> Self {
        Self {
            algorithm,
            hex: hex.into(),
        }
    }

    /// Computes a [`BinaryDigest`] directly from raw bytes.
    #[must_use]
    pub fn from_bytes(algorithm: DigestAlgorithm, bytes: &[u8]) -> Self {
        Self {
            algorithm,
            hex: algorithm.compute_hex(bytes),
        }
    }

    /// Verifies `bytes` against this expected digest (case-insensitive hex).
    #[must_use]
    pub fn verify(&self, bytes: &[u8]) -> bool {
        self.algorithm
            .compute_hex(bytes)
            .eq_ignore_ascii_case(&self.hex)
    }
}

/// User-owned retail binary entry in `recomp.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryVerificationSpec {
    pub id: String,
    pub relative_path: String,
    #[serde(default)]
    pub expected_size_bytes: Option<u64>,
    pub digest: BinaryDigest,
}

fn default_true() -> bool {
    true
}

/// Virtual filesystem (`port://`) mount rule mapping a logical prefix into a user-supplied dump.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualMountRule {
    pub mount_point: String,
    pub source_relative_path: String,
    #[serde(default = "default_true")]
    pub read_only: bool,
    #[serde(default = "default_true")]
    pub required: bool,
}

/// Outcome of verifying a single user-owned binary against its manifest entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryVerificationOutcome {
    pub binary_id: String,
    pub algorithm: DigestAlgorithm,
    pub expected_hex: String,
    pub actual_hex: String,
    pub actual_size_bytes: u64,
    pub size_matched: bool,
    pub digest_matched: bool,
}

impl BinaryVerificationOutcome {
    /// Returns true if both size (when specified) and digest matched.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.size_matched && self.digest_matched
    }
}

/// `z-rust`-inspired `recomp.json` manifest schema for clean-room BYO-ROM game ports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecompManifest {
    pub schema_version: u32,
    pub title: String,
    pub target_platform: String,
    /// Must always be `false`; Foreplay ports never bundle copyrighted retail assets.
    #[serde(default)]
    pub bundles_copyrighted_assets: bool,
    pub binaries: Vec<BinaryVerificationSpec>,
    #[serde(default)]
    pub mounts: Vec<VirtualMountRule>,
}

impl RecompManifest {
    /// Parses a `recomp.json` document and validates its clean-room policy invariants.
    pub fn from_json(json_str: &str) -> Result<Self, RecompManifestError> {
        let manifest: Self = serde_json::from_str(json_str)
            .map_err(|e| RecompManifestError::JsonParse(e.to_string()))?;
        manifest.validate_policy()?;
        Ok(manifest)
    }

    /// Serializes this manifest to pretty-printed `recomp.json`.
    pub fn to_json_pretty(&self) -> Result<String, RecompManifestError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| RecompManifestError::JsonParse(e.to_string()))
    }

    /// Enforces clean-room policy: schema v1, zero copyrighted asset bundling,
    /// well-formed hex digests, safe relative paths, and valid `port://` mounts.
    pub fn validate_policy(&self) -> Result<(), RecompManifestError> {
        if self.schema_version != 1 {
            return Err(RecompManifestError::UnsupportedSchemaVersion(
                self.schema_version,
            ));
        }
        if self.bundles_copyrighted_assets {
            return Err(RecompManifestError::CopyrightedAssetsForbidden);
        }
        if self.binaries.is_empty() {
            return Err(RecompManifestError::NoBinariesDeclared);
        }

        for bin in &self.binaries {
            validate_safe_relative_path(&bin.relative_path)?;
            let expected_len = bin.digest.algorithm.expected_hex_len();
            if bin.digest.hex.len() != expected_len
                || !bin.digest.hex.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(RecompManifestError::InvalidDigestHex {
                    binary_id: bin.id.clone(),
                    reason: format!(
                        "expected {expected_len} hex chars for {:?}",
                        bin.digest.algorithm
                    ),
                });
            }
        }

        for mount in &self.mounts {
            if !mount.mount_point.starts_with("port://") || mount.mount_point.len() <= 7 {
                return Err(RecompManifestError::InvalidMountPoint(
                    mount.mount_point.clone(),
                ));
            }
            validate_safe_relative_path(&mount.source_relative_path)?;
        }

        Ok(())
    }

    /// Verifies in-memory bytes for a declared binary `id`.
    pub fn verify_binary_bytes(
        &self,
        binary_id: &str,
        bytes: &[u8],
    ) -> Result<BinaryVerificationOutcome, RecompManifestError> {
        let spec = self
            .binaries
            .iter()
            .find(|b| b.id == binary_id)
            .ok_or_else(|| RecompManifestError::BinaryNotFound(binary_id.to_string()))?;

        let actual_hex = spec.digest.algorithm.compute_hex(bytes);
        let actual_size = bytes.len() as u64;
        let size_matched = spec
            .expected_size_bytes
            .map(|expected| expected == actual_size)
            .unwrap_or(true);
        let digest_matched = actual_hex.eq_ignore_ascii_case(&spec.digest.hex);

        Ok(BinaryVerificationOutcome {
            binary_id: spec.id.clone(),
            algorithm: spec.digest.algorithm,
            expected_hex: spec.digest.hex.clone(),
            actual_hex,
            actual_size_bytes: actual_size,
            size_matched,
            digest_matched,
        })
    }

    /// Verifies a single declared binary `binary_id` on disk under `user_rom_dir` using
    /// `canonicalize()` root-confinement and constant-memory 64 KiB streaming hashing.
    pub fn verify_binary_in_dir(
        &self,
        binary_id: &str,
        user_rom_dir: &Path,
    ) -> Result<BinaryVerificationOutcome, RecompManifestError> {
        self.validate_policy()?;
        let canonical_root = fs::canonicalize(user_rom_dir).map_err(|e| RecompManifestError::Io {
            path: user_rom_dir.display().to_string(),
            message: e.to_string(),
        })?;
        let spec = self
            .binaries
            .iter()
            .find(|b| b.id == binary_id)
            .ok_or_else(|| RecompManifestError::BinaryNotFound(binary_id.to_string()))?;
        Self::verify_spec_streaming_confined(spec, user_rom_dir, &canonical_root)
    }

    /// Verifies every declared binary on disk under the user's retail dump directory `user_rom_dir`
    /// using `canonicalize()` root-confinement and constant-memory 64 KiB streaming hashing.
    pub fn verify_all_in_dir(
        &self,
        user_rom_dir: &Path,
    ) -> Result<Vec<BinaryVerificationOutcome>, RecompManifestError> {
        self.validate_policy()?;
        let canonical_root = fs::canonicalize(user_rom_dir).map_err(|e| RecompManifestError::Io {
            path: user_rom_dir.display().to_string(),
            message: e.to_string(),
        })?;
        let mut outcomes = Vec::with_capacity(self.binaries.len());
        for spec in &self.binaries {
            outcomes.push(Self::verify_spec_streaming_confined(
                spec,
                user_rom_dir,
                &canonical_root,
            )?);
        }
        Ok(outcomes)
    }

    fn verify_spec_streaming_confined(
        spec: &BinaryVerificationSpec,
        user_rom_dir: &Path,
        canonical_root: &Path,
    ) -> Result<BinaryVerificationOutcome, RecompManifestError> {
        let full_path = user_rom_dir.join(&spec.relative_path);
        let canonical_target = fs::canonicalize(&full_path).map_err(|e| RecompManifestError::Io {
            path: full_path.display().to_string(),
            message: e.to_string(),
        })?;
        if !canonical_target.starts_with(canonical_root) {
            return Err(RecompManifestError::InvalidRelativePath(format!(
                "{} (symlink escapes ROM root)",
                spec.relative_path
            )));
        }

        let file = File::open(&canonical_target).map_err(|e| RecompManifestError::Io {
            path: canonical_target.display().to_string(),
            message: e.to_string(),
        })?;
        let mut reader = BufReader::with_capacity(STREAM_HASH_CHUNK_BYTES, file);
        let mut chunk = vec![0u8; STREAM_HASH_CHUNK_BYTES];
        let mut actual_size = 0u64;

        let actual_hex = match spec.digest.algorithm {
            DigestAlgorithm::Sha256 => {
                let mut hasher = Sha256Hasher::new();
                loop {
                    let read_len = reader.read(&mut chunk).map_err(|e| RecompManifestError::Io {
                        path: canonical_target.display().to_string(),
                        message: e.to_string(),
                    })?;
                    if read_len == 0 {
                        break;
                    }
                    actual_size = actual_size.saturating_add(read_len as u64);
                    hasher.update(&chunk[..read_len]);
                }
                hasher.finalize_hex()
            }
            DigestAlgorithm::Fnv1a64 => {
                let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
                loop {
                    let read_len = reader.read(&mut chunk).map_err(|e| RecompManifestError::Io {
                        path: canonical_target.display().to_string(),
                        message: e.to_string(),
                    })?;
                    if read_len == 0 {
                        break;
                    }
                    actual_size = actual_size.saturating_add(read_len as u64);
                    for &b in &chunk[..read_len] {
                        hash ^= u64::from(b);
                        hash = hash.wrapping_mul(0x0100_0000_01b3);
                    }
                }
                format!("{hash:016x}")
            }
        };

        let size_matched = spec
            .expected_size_bytes
            .map(|expected| expected == actual_size)
            .unwrap_or(true);
        let digest_matched = actual_hex.eq_ignore_ascii_case(&spec.digest.hex);

        Ok(BinaryVerificationOutcome {
            binary_id: spec.id.clone(),
            algorithm: spec.digest.algorithm,
            expected_hex: spec.digest.hex.clone(),
            actual_hex,
            actual_size_bytes: actual_size,
            size_matched,
            digest_matched,
        })
    }

    /// Resolves a `port://...` virtual path through the longest matching [`VirtualMountRule`],
    /// returning a safe relative path under the user's ROM directory.
    #[must_use]
    pub fn resolve_virtual_path(&self, virtual_path: &str) -> Option<PathBuf> {
        if !virtual_path.starts_with("port://") {
            return None;
        }
        let best_rule = self
            .mounts
            .iter()
            .filter(|rule| {
                let prefix = rule.mount_point.trim_end_matches('/');
                virtual_path == prefix
                    || virtual_path
                        .strip_prefix(prefix)
                        .is_some_and(|rest| rest.starts_with('/'))
            })
            .max_by_key(|rule| rule.mount_point.len())?;

        let prefix = best_rule.mount_point.trim_end_matches('/');
        let tail = virtual_path
            .strip_prefix(prefix)
            .unwrap_or("")
            .trim_start_matches('/');

        if !tail.is_empty() && validate_safe_relative_path(tail).is_err() {
            return None;
        }

        let mut out = PathBuf::from(&best_rule.source_relative_path);
        if !tail.is_empty() {
            out.push(tail);
        }
        Some(out)
    }
}

fn validate_safe_relative_path(raw: &str) -> Result<(), RecompManifestError> {
    if raw.trim().is_empty() {
        return Err(RecompManifestError::InvalidRelativePath(raw.to_string()));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(RecompManifestError::InvalidRelativePath(raw.to_string()));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(RecompManifestError::InvalidRelativePath(raw.to_string()));
            }
        }
    }
    Ok(())
}

/// Computes the 64-bit FNV-1a hash of `bytes` as 16 lowercase hexadecimal characters.
#[must_use]
pub fn fnv1a_64_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Constant-memory streaming FIPS 180-4 SHA-256 hasher operating on 64-byte blocks.
#[derive(Clone, Debug)]
pub struct Sha256Hasher {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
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

    /// Creates a new streaming SHA-256 hasher initialized to the FIPS 180-4 IV.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds an arbitrary chunk of bytes into the SHA-256 state with zero heap allocation.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                Self::compress_block(&mut self.state, &block);
                self.block_len = 0;
            }
        }

        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            let block: &[u8; 64] = chunk.try_into().expect("64-byte chunk");
            Self::compress_block(&mut self.state, block);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.block[..rem.len()].copy_from_slice(rem);
            self.block_len = rem.len();
        }
    }

    /// Finalizes padding and returns the raw 32-byte SHA-256 digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let block = self.block;
            Self::compress_block(&mut self.state, &block);
            self.block_len = 0;
        }

        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        Self::compress_block(&mut self.state, &block);

        let mut digest = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            digest[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    /// Finalizes and encodes the digest as 64 lowercase hexadecimal characters.
    #[must_use]
    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut out = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }

    #[inline]
    fn compress_block(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, word_bytes) in w.iter_mut().take(16).zip(chunk.chunks_exact(4)) {
            *slot =
                u32::from_be_bytes([word_bytes[0], word_bytes[1], word_bytes[2], word_bytes[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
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
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `bytes` as 64 lowercase hexadecimal characters
/// using zero-copy streaming 64-byte compression blocks.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(bytes);
    hasher.finalize_hex()
}

/// Single fixed-timestep physics permit issued by [`OracleClock`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsPermit {
    pub input_frame: u64,
    pub sub_step_index: u32,
    pub global_physics_step: u64,
    pub fixed_dt_secs: f32,
}

/// Permit-based deterministic simulation clock enforcing `60 Hz` input frames = `2 × 120 Hz`
/// fixed physics step permits without wall-clock jitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleClock {
    input_hz: u32,
    physics_hz: u32,
    permits_per_input_frame: u32,
    input_frame: u64,
    pending_physics_permits: u32,
    executed_physics_steps: u64,
}

impl Default for OracleClock {
    fn default() -> Self {
        Self::new_60_120()
    }
}

impl OracleClock {
    /// Creates the canonical `60 Hz` input -> `2 × 120 Hz` physics permit clock.
    #[must_use]
    pub const fn new_60_120() -> Self {
        Self {
            input_hz: DEFAULT_INPUT_HZ,
            physics_hz: DEFAULT_PHYSICS_HZ,
            permits_per_input_frame: DEFAULT_PHYSICS_HZ / DEFAULT_INPUT_HZ,
            input_frame: 0,
            pending_physics_permits: 0,
            executed_physics_steps: 0,
        }
    }

    /// Creates a custom permit clock where `physics_hz` must be an exact positive multiple of `input_hz`.
    pub fn new(input_hz: u32, physics_hz: u32) -> Result<Self, RecompManifestError> {
        if input_hz == 0 || physics_hz == 0 || !physics_hz.is_multiple_of(input_hz) {
            return Err(RecompManifestError::InvalidClockCadence {
                input_hz,
                physics_hz,
            });
        }
        Ok(Self {
            input_hz,
            physics_hz,
            permits_per_input_frame: physics_hz / input_hz,
            input_frame: 0,
            pending_physics_permits: 0,
            executed_physics_steps: 0,
        })
    }

    /// Begins the next input frame and issues `permits_per_input_frame` fixed physics permits.
    /// Fails if any permits from the previous input frame remain unconsumed.
    pub fn begin_input_frame(&mut self) -> Result<u64, RecompManifestError> {
        if self.pending_physics_permits > 0 {
            return Err(RecompManifestError::UnconsumedPhysicsPermits {
                remaining: self.pending_physics_permits,
            });
        }
        self.input_frame += 1;
        self.pending_physics_permits = self.permits_per_input_frame;
        Ok(self.input_frame)
    }

    /// Consumes a single fixed-timestep physics permit for the current input frame.
    pub fn consume_physics_permit(&mut self) -> Option<PhysicsPermit> {
        if self.pending_physics_permits == 0 {
            return None;
        }
        let sub_step_index = self.permits_per_input_frame - self.pending_physics_permits;
        self.pending_physics_permits -= 1;
        self.executed_physics_steps += 1;
        Some(PhysicsPermit {
            input_frame: self.input_frame,
            sub_step_index,
            global_physics_step: self.executed_physics_steps,
            fixed_dt_secs: 1.0 / (self.physics_hz as f32),
        })
    }

    #[must_use]
    pub const fn input_hz(&self) -> u32 {
        self.input_hz
    }

    #[must_use]
    pub const fn physics_hz(&self) -> u32 {
        self.physics_hz
    }

    #[must_use]
    pub const fn permits_per_input_frame(&self) -> u32 {
        self.permits_per_input_frame
    }

    #[must_use]
    pub const fn input_frame(&self) -> u64 {
        self.input_frame
    }

    #[must_use]
    pub const fn pending_permits(&self) -> u32 {
        self.pending_physics_permits
    }

    #[must_use]
    pub const fn executed_physics_steps(&self) -> u64 {
        self.executed_physics_steps
    }

    #[must_use]
    pub const fn is_frame_complete(&self) -> bool {
        self.pending_physics_permits == 0
    }
}

/// Detailed diagnostic for the first frame where candidate simulation diverged from upstream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstDivergence {
    pub frame_index: u64,
    pub position_delta_m: f32,
    pub velocity_delta_mps: f32,
    pub upstream_state_tag: Option<String>,
    pub candidate_state_tag: Option<String>,
    pub reason: String,
}

/// Differential trace report pinpointing the exact first-divergent frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DifferentialTraceReport {
    pub total_frames: usize,
    pub matched_frames: usize,
    pub epsilon: f32,
    pub first_divergent_frame: Option<u64>,
    pub first_divergence: Option<FirstDivergence>,
    pub max_position_drift_m: f32,
    pub max_velocity_drift_mps: f32,
    pub passed: bool,
}

impl DifferentialTraceReport {
    /// Compares `upstream` and `candidate` traces frame-by-frame, reporting the exact
    /// first-divergent frame when position/velocity drift exceeds `epsilon` or state tags disagree.
    #[must_use]
    pub fn compare(
        upstream: &[OracleFrameSample],
        candidate: &[OracleFrameSample],
        epsilon: f32,
    ) -> Self {
        let common_len = upstream.len().min(candidate.len());
        let total_frames = upstream.len().max(candidate.len());
        let mut matched_frames = 0usize;
        let mut first_divergence: Option<FirstDivergence> = None;
        let mut max_pos = 0.0f32;
        let mut max_vel = 0.0f32;

        for i in 0..common_len {
            let u = &upstream[i];
            let c = &candidate[i];

            let dx = u.position[0] - c.position[0];
            let dy = u.position[1] - c.position[1];
            let dz = u.position[2] - c.position[2];
            let pos_delta = (dx * dx + dy * dy + dz * dz).sqrt();

            let dvx = u.velocity[0] - c.velocity[0];
            let dvy = u.velocity[1] - c.velocity[1];
            let dvz = u.velocity[2] - c.velocity[2];
            let vel_delta = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();

            if pos_delta > max_pos {
                max_pos = pos_delta;
            }
            if vel_delta > max_vel {
                max_vel = vel_delta;
            }

            let tag_mismatch = u.state_tag != c.state_tag;
            let numeric_ok = pos_delta.is_finite()
                && vel_delta.is_finite()
                && pos_delta <= epsilon
                && vel_delta <= epsilon;

            if numeric_ok && !tag_mismatch {
                matched_frames += 1;
            } else if first_divergence.is_none() {
                let reason = if !numeric_ok {
                    format!(
                        "frame {} exceeded epsilon ({epsilon}): pos_delta={pos_delta:.6}m, vel_delta={vel_delta:.6}m/s",
                        u.frame_index
                    )
                } else {
                    format!(
                        "frame {} state tag diverged: upstream={:?} vs candidate={:?}",
                        u.frame_index, u.state_tag, c.state_tag
                    )
                };
                first_divergence = Some(FirstDivergence {
                    frame_index: u.frame_index,
                    position_delta_m: pos_delta,
                    velocity_delta_mps: vel_delta,
                    upstream_state_tag: u.state_tag.clone(),
                    candidate_state_tag: c.state_tag.clone(),
                    reason,
                });
            }
        }

        if first_divergence.is_none() && upstream.len() != candidate.len() {
            let missing_frame = upstream
                .get(common_len)
                .or_else(|| candidate.get(common_len))
                .map_or(common_len as u64, |s| s.frame_index);
            first_divergence = Some(FirstDivergence {
                frame_index: missing_frame,
                position_delta_m: 0.0,
                velocity_delta_mps: 0.0,
                upstream_state_tag: upstream.get(common_len).and_then(|s| s.state_tag.clone()),
                candidate_state_tag: candidate.get(common_len).and_then(|s| s.state_tag.clone()),
                reason: format!(
                    "trace length mismatch: upstream={} vs candidate={}",
                    upstream.len(),
                    candidate.len()
                ),
            });
        }

        let first_divergent_frame = first_divergence.as_ref().map(|d| d.frame_index);
        let passed = first_divergence.is_none() && total_frames > 0;

        Self {
            total_frames,
            matched_frames,
            epsilon,
            first_divergent_frame,
            first_divergence,
            max_position_drift_m: max_pos,
            max_velocity_drift_mps: max_vel,
            passed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "foreplay_recomp_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(fnv1a_64_hex(b""), "cbf29ce484222325");
    }

    #[test]
    fn recomp_manifest_verifies_user_owned_binaries_and_virtual_mounts() {
        let dir = unique_temp_dir("manifest");
        let rom_bytes = b"USER_OWNED_RETAIL_BINARY_IMAGE_V1";
        let patch_bytes = b"BIGFILE_TOC_HEADER";
        fs::create_dir_all(dir.join("disc/assets")).expect("mkdir");
        fs::write(dir.join("disc/default.xex"), rom_bytes).expect("write rom");
        fs::write(dir.join("disc/assets/toc.bin"), patch_bytes).expect("write toc");

        let manifest = RecompManifest {
            schema_version: 1,
            title: "CleanRoomSkatePort".into(),
            target_platform: "xbox360".into(),
            bundles_copyrighted_assets: false,
            binaries: vec![
                BinaryVerificationSpec {
                    id: "main_xex".into(),
                    relative_path: "disc/default.xex".into(),
                    expected_size_bytes: Some(rom_bytes.len() as u64),
                    digest: BinaryDigest::from_bytes(DigestAlgorithm::Sha256, rom_bytes),
                },
                BinaryVerificationSpec {
                    id: "asset_toc".into(),
                    relative_path: "disc/assets/toc.bin".into(),
                    expected_size_bytes: Some(patch_bytes.len() as u64),
                    digest: BinaryDigest::from_bytes(DigestAlgorithm::Fnv1a64, patch_bytes),
                },
            ],
            mounts: vec![VirtualMountRule {
                mount_point: "port://rom/assets".into(),
                source_relative_path: "disc/assets".into(),
                read_only: true,
                required: true,
            }],
        };

        let json_str = manifest.to_json_pretty().expect("serialize");
        let parsed = RecompManifest::from_json(&json_str).expect("parse & validate");

        let outcomes = parsed.verify_all_in_dir(&dir).expect("verify all");
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes.iter().all(BinaryVerificationOutcome::is_valid));

        // Tampered bytes fail verification cleanly
        let tampered = parsed
            .verify_binary_bytes("main_xex", b"TAMPERED_BYTES")
            .expect("verify tampered");
        assert!(!tampered.is_valid());
        assert!(!tampered.digest_matched);

        // Virtual FS mount resolution + traversal rejection
        assert_eq!(
            parsed.resolve_virtual_path("port://rom/assets/maps/plaza.big"),
            Some(PathBuf::from("disc/assets/maps/plaza.big"))
        );
        assert_eq!(
            parsed.resolve_virtual_path("port://rom/assets/../../etc/passwd"),
            None
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recomp_manifest_rejects_copyrighted_asset_bundling_and_traversal() {
        let bad_json = r#"{
            "schema_version": 1,
            "title": "BadPort",
            "target_platform": "n64",
            "bundles_copyrighted_assets": true,
            "binaries": [{
                "id": "rom",
                "relative_path": "game.z64",
                "digest": { "algorithm": "fnv1a64", "hex": "cbf29ce484222325" }
            }]
        }"#;
        assert!(matches!(
            RecompManifest::from_json(bad_json),
            Err(RecompManifestError::CopyrightedAssetsForbidden)
        ));

        let traversal_json = r#"{
            "schema_version": 1,
            "title": "TraversalPort",
            "target_platform": "n64",
            "bundles_copyrighted_assets": false,
            "binaries": [{
                "id": "rom",
                "relative_path": "../secret.bin",
                "digest": { "algorithm": "fnv1a64", "hex": "cbf29ce484222325" }
            }]
        }"#;
        assert!(matches!(
            RecompManifest::from_json(traversal_json),
            Err(RecompManifestError::InvalidRelativePath(_))
        ));
    }

    #[test]
    fn oracle_clock_issues_two_120hz_permits_per_60hz_input_frame() {
        let mut clock = OracleClock::new_60_120();
        assert_eq!(clock.input_hz(), 60);
        assert_eq!(clock.physics_hz(), 120);
        assert_eq!(clock.permits_per_input_frame(), 2);

        // No permits before frame begins
        assert!(clock.consume_physics_permit().is_none());

        for frame in 1..=10 {
            assert_eq!(clock.begin_input_frame().expect("begin frame"), frame);
            assert_eq!(clock.pending_permits(), 2);

            // Cannot skip ahead while permits remain unconsumed
            assert!(matches!(
                clock.begin_input_frame(),
                Err(RecompManifestError::UnconsumedPhysicsPermits { remaining: 2 })
            ));

            let p0 = clock.consume_physics_permit().expect("permit 0");
            assert_eq!(p0.input_frame, frame);
            assert_eq!(p0.sub_step_index, 0);
            assert!((p0.fixed_dt_secs - (1.0 / 120.0)).abs() < 1e-6);

            let p1 = clock.consume_physics_permit().expect("permit 1");
            assert_eq!(p1.input_frame, frame);
            assert_eq!(p1.sub_step_index, 1);

            assert!(clock.consume_physics_permit().is_none());
            assert!(clock.is_frame_complete());
        }

        assert_eq!(clock.input_frame(), 10);
        assert_eq!(clock.executed_physics_steps(), 20);
    }

    #[test]
    fn differential_trace_report_pinpoints_exact_first_divergent_frame() {
        let upstream = vec![
            OracleFrameSample::new(0, [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]),
            OracleFrameSample::new(1, [0.08, 0.0, 0.0], [5.0, 0.0, 0.0]),
            OracleFrameSample::new(2, [0.16, 0.1, 0.0], [5.0, 4.0, 0.0]),
            OracleFrameSample::new(3, [0.24, 0.2, 0.0], [5.0, 3.8, 0.0]),
        ];

        // Exact match
        let ok = DifferentialTraceReport::compare(&upstream, &upstream, 1e-4);
        assert!(ok.passed);
        assert_eq!(ok.first_divergent_frame, None);
        assert_eq!(ok.matched_frames, 4);

        // Diverges at frame 2 and frame 3 -> report must pinpoint exact first-divergent frame 2
        let mut candidate = upstream.clone();
        candidate[2].position[1] += 0.025;
        candidate[3].position[1] += 0.090;

        let report = DifferentialTraceReport::compare(&upstream, &candidate, 0.005);
        assert!(!report.passed);
        assert_eq!(report.first_divergent_frame, Some(2));
        assert_eq!(report.matched_frames, 2);
        let div = report.first_divergence.expect("first divergence present");
        assert_eq!(div.frame_index, 2);
        assert!((div.position_delta_m - 0.025).abs() < 1e-4);
        assert!((report.max_position_drift_m - 0.090).abs() < 1e-4);
    }

    #[test]
    fn streaming_sha256_matches_nist_and_rfc_vectors_across_arbitrary_chunk_sizes() {
        // NIST FIPS 180-4 / RFC 6234 vectors
        let cases: &[(&[u8], &str)] = &[
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];

        for &(input, expected) in cases {
            assert_eq!(sha256_hex(input), expected);
            for chunk_size in [1usize, 3, 7, 55, 56, 63, 64, 65] {
                let mut h = Sha256Hasher::new();
                for part in input.chunks(chunk_size) {
                    h.update(part);
                }
                assert_eq!(h.finalize_hex(), expected);
            }
        }

        // NIST 1,000,000 x 'a' vector (tests multi-chunk streaming across 64 KiB boundaries)
        let mut h_million = Sha256Hasher::new();
        let block = [b'a'; 1000];
        for _ in 0..1000 {
            h_million.update(&block);
        }
        assert_eq!(
            h_million.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[cfg(unix)]
    #[test]
    fn recomp_manifest_verify_in_dir_rejects_symlink_escape() {
        use std::os::unix::fs::symlink;

        let base = unique_temp_dir("symlink_escape");
        let rom_dir = base.join("rom_root");
        let secret_file = base.join("host_secret.bin");
        fs::create_dir_all(&rom_dir).expect("mkdir rom_dir");
        fs::write(&secret_file, b"HOST_SECRET_PAYLOAD").expect("write secret");
        symlink(&secret_file, rom_dir.join("escape.bin")).expect("symlink");

        let manifest = RecompManifest {
            schema_version: 1,
            title: "SymlinkEscapeTest".into(),
            target_platform: "test".into(),
            bundles_copyrighted_assets: false,
            binaries: vec![BinaryVerificationSpec {
                id: "escape".into(),
                relative_path: "escape.bin".into(),
                expected_size_bytes: None,
                digest: BinaryDigest::from_bytes(DigestAlgorithm::Sha256, b"HOST_SECRET_PAYLOAD"),
            }],
            mounts: Vec::new(),
        };

        assert!(matches!(
            manifest.verify_binary_in_dir("escape", &rom_dir),
            Err(RecompManifestError::InvalidRelativePath(_))
        ));
        assert!(matches!(
            manifest.verify_all_in_dir(&rom_dir),
            Err(RecompManifestError::InvalidRelativePath(_))
        ));

        let _ = fs::remove_dir_all(&base);
    }
}
