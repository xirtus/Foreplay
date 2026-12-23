// SPDX-License-Identifier: GPL-3.0-only
//! Immutable cooked-artifact manifests and a content-addressed cache seed for
//! [`ContinuumRecipe`] and [`TesseraGeometryRecipe`] (closure board Wave I P-03).
//!
//! This module is the **artifact contract seed** for recipe cooking. It does not
//! compile geometry clusters or particle bytecode, and nothing in the editor,
//! Tessera or Continuum runtime consumes it. What it does provide:
//!
//! * a versioned, self-describing [`CookManifest`] with a canonical source digest,
//!   compiler identity + version, settings hash, payload digest/size and units;
//! * a stable [`ContentAddress`]: `sha256(canonical manifest preimage)` where the
//!   preimage binds every semantic input (format, kind, asset, source, compiler,
//!   settings, payload, units) and excludes timestamps and filesystem paths;
//! * a deterministic seed "compiler" per recipe kind that validates the IR recipe
//!   and emits a canonical JSON payload envelope ([`CookPayloadEnvelope`]);
//! * a [`CookArtifactCache`] that stores payloads/manifests by digest under a
//!   caller-supplied root (tests use a temp dir), is idempotent for duplicates,
//!   keeps every old revision, and only advances a per-asset "last good" pointer
//!   after a verified write completed.
//!
//! # Cache layout
//!
//! ```text
//! <root>/blobs/sha256/<payload-digest-hex>       payload bytes (content addressed)
//! <root>/manifests/sha256/<address-hex>.json     CookManifest (content addressed)
//! <root>/refs/<kind>/<asset-id-hash>.json        LastGoodRef for one (kind, asset id)
//! ```
//!
//! # Invalidation
//!
//! Changing the source recipe, the compiler version or the settings changes the
//! manifest input and therefore the [`ContentAddress`]. A cache lookup by the old
//! address cannot match a new cook. Old manifests and blobs are never deleted or
//! rewritten; `store`/`publish` return [`StoreOutcome::Duplicate`] for identical
//! bytes and fail closed on a digest conflict. A failed cook or a failed artifact
//! verification never writes anything and never moves the last-good pointer.
//!
//! # Honest limits
//!
//! The seed compiler is a *recipe canonicalizer*: its payload is the validated
//! recipe (or a derived summary) wrapped in a versioned envelope. It is not the
//! Tessera cluster DAG/visbuf encoder and not the Continuum GPU particle program.
//! Real binary cookers can later implement the same manifest/cache contract by
//! supplying their compiler id/version and payload bytes; the manifest and content
//! address rules here are independent of the payload encoding.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_ir::continuum_recipe::{self, ContinuumRecipe};
use foreplay_ir::tessera_recipe::{self, TesseraGeometryRecipe};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::pck_archive::sha256_digest;

/// Version written into every [`CookManifest`] and payload envelope.
pub const COOK_ARTIFACT_FORMAT_VERSION: u32 = 1;
/// Version written into [`CookSettings`].
pub const COOK_SETTINGS_FORMAT_VERSION: u32 = 1;
/// Schema label of the immutable manifest document.
pub const COOK_MANIFEST_SCHEMA: &str = "foreplay.cook-manifest/v1";
/// Schema label of the cooked payload envelope.
pub const COOK_PAYLOAD_SCHEMA: &str = "foreplay.cook-payload/v1";
/// Schema label of the per-asset last-good pointer.
pub const COOK_LAST_GOOD_SCHEMA: &str = "foreplay.cook-last-good/v1";

/// Default compiler identity for Continuum recipe payloads.
pub const CONTINUUM_COOK_COMPILER_ID: &str = "foreplay.continuum.recipe-canonicalizer";
/// Default compiler version for Continuum recipe payloads.
pub const CONTINUUM_COOK_COMPILER_VERSION: &str = "1.0.0";
/// Default compiler identity for Tessera recipe payloads.
pub const TESSERA_COOK_COMPILER_ID: &str = "foreplay.tessera.recipe-canonicalizer";
/// Default compiler version for Tessera recipe payloads.
pub const TESSERA_COOK_COMPILER_VERSION: &str = "1.0.0";

/// Relative directory holding payload blobs, keyed by payload digest.
pub const CACHE_BLOBS_DIR: &str = "blobs/sha256";
/// Relative directory holding manifests, keyed by content address.
pub const CACHE_MANIFESTS_DIR: &str = "manifests/sha256";
/// Relative directory holding per-asset last-good pointers.
pub const CACHE_REFS_DIR: &str = "refs";

// ---------------------------------------------------------------------------
// Digests and content addresses
// ---------------------------------------------------------------------------

/// A SHA-256 digest serialized as `"sha256:<64 lowercase hex>"`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// Wrap existing digest bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Hash `bytes` with the pure-Rust FIPS 180-4 SHA-256 already used by the
    /// export archive layer.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(sha256_digest(bytes))
    }

    /// Raw digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hex without the `sha256:` prefix (used for cache file names).
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.0 {
            out.push(char::from(b"0123456789abcdef"[(byte >> 4) as usize]));
            out.push(char::from(b"0123456789abcdef"[(byte & 0x0f) as usize]));
        }
        out
    }

    /// Parse a `sha256:<64 hex>` string. Uppercase hex is accepted but never
    /// emitted, so manifests and paths stay canonical.
    pub fn parse_prefixed(text: &str) -> Result<Self, CookArtifactError> {
        let hex = text.strip_prefix("sha256:").ok_or_else(|| {
            CookArtifactError::InvalidDigest(format!("expected `sha256:<64 hex>`, got {text:?}"))
        })?;
        if hex.len() != 64 {
            return Err(CookArtifactError::InvalidDigest(format!(
                "expected 64 hex digits, got {}",
                hex.len()
            )));
        }
        let mut bytes = [0u8; 32];
        for (index, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
            let pair = std::str::from_utf8(chunk)
                .map_err(|_| CookArtifactError::InvalidDigest("digest is not ASCII".to_owned()))?;
            bytes[index] = u8::from_str_radix(pair, 16)
                .map_err(|_| CookArtifactError::InvalidDigest(format!("bad hex `{pair}`")))?;
        }
        Ok(Self(bytes))
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "sha256:{}", self.to_hex())
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self)
    }
}

impl Serialize for Sha256Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Sha256Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Self::parse_prefixed(&text).map_err(D::Error::custom)
    }
}

/// Stable content address of one immutable cooked artifact.
///
/// It is the SHA-256 of the canonical (compact JSON, declaration field order)
/// [`CookManifest`] address preimage. The preimage binds the manifest schema and
/// format version, kind, asset id, source schema/revision/digest, compiler id and
/// version, settings digest, payload schema/digest/size and units. It excludes
/// timestamps and paths, so the address is reproducible across machines.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContentAddress(Sha256Digest);

impl ContentAddress {
    /// Wrap an already computed hash.
    pub const fn from_digest(digest: Sha256Digest) -> Self {
        Self(digest)
    }

    /// The underlying SHA-256 bytes.
    #[must_use]
    pub const fn digest(&self) -> &Sha256Digest {
        &self.0
    }

    /// Lowercase hex without the `sha256:` prefix.
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.0.to_hex()
    }

    /// Parse `sha256:<64 hex>`.
    pub fn parse_prefixed(text: &str) -> Result<Self, CookArtifactError> {
        Ok(Self(Sha256Digest::parse_prefixed(text)?))
    }
}

impl fmt::Display for ContentAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "sha256:{}", self.to_hex())
    }
}

impl fmt::Debug for ContentAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self)
    }
}

impl Serialize for ContentAddress {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ContentAddress {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(Sha256Digest::deserialize(deserializer)?))
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Which authored IR recipe kind an artifact was cooked from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CookKind {
    ContinuumRecipe,
    TesseraGeometryRecipe,
}

impl CookKind {
    /// Stable serialized spelling, also used as a cache directory name.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::ContinuumRecipe => "continuum_recipe",
            Self::TesseraGeometryRecipe => "tessera_geometry_recipe",
        }
    }

    /// Source IR schema identifier the manifest records.
    #[must_use]
    pub const fn source_schema(self) -> &'static str {
        match self {
            Self::ContinuumRecipe => continuum_recipe::SCHEMA,
            Self::TesseraGeometryRecipe => tessera_recipe::SCHEMA,
        }
    }

    /// Compiler id that the seed cooker requires for this kind.
    #[must_use]
    pub const fn default_compiler_id(self) -> &'static str {
        match self {
            Self::ContinuumRecipe => CONTINUUM_COOK_COMPILER_ID,
            Self::TesseraGeometryRecipe => TESSERA_COOK_COMPILER_ID,
        }
    }

    /// Current seed compiler version for this kind.
    #[must_use]
    pub const fn default_compiler_version(self) -> &'static str {
        match self {
            Self::ContinuumRecipe => CONTINUUM_COOK_COMPILER_VERSION,
            Self::TesseraGeometryRecipe => TESSERA_COOK_COMPILER_VERSION,
        }
    }

    /// Units carried from the recipe schema into the manifest.
    #[must_use]
    pub const fn units(self) -> CookUnits {
        match self {
            Self::ContinuumRecipe => CookUnits::ContinuumMetersSeconds,
            Self::TesseraGeometryRecipe => CookUnits::TesseraMetersPixels,
        }
    }

    /// Parse the CLI spelling (`continuum` / `tessera`).
    pub fn from_short_name(name: &str) -> Result<Self, CookArtifactError> {
        match name {
            "continuum" | "continuum_recipe" => Ok(Self::ContinuumRecipe),
            "tessera" | "tessera_geometry_recipe" => Ok(Self::TesseraGeometryRecipe),
            other => Err(CookArtifactError::InvalidConfig(format!(
                "unknown recipe kind {other:?}; expected `continuum` or `tessera`"
            ))),
        }
    }
}

/// Units recorded in the manifest, mirroring the IR recipe unit pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CookUnits {
    /// Continuum lengths in metres, time in seconds.
    ContinuumMetersSeconds,
    /// Tessera lengths in metres, screen thresholds in pixels.
    TesseraMetersPixels,
}

impl CookUnits {
    /// Human spelling for receipts.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ContinuumMetersSeconds => "m,s",
            Self::TesseraMetersPixels => "m,px",
        }
    }
}

/// How much of the validated recipe the seed payload embeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CookDetail {
    /// Embed the complete validated recipe document.
    Full,
    /// Embed only a compact derived summary (no full recipe).
    Summary,
}

/// Versioned settings that participate in the settings hash and content address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CookSettings {
    /// Must equal [`COOK_SETTINGS_FORMAT_VERSION`].
    pub format_version: u32,
    /// Payload detail level.
    pub detail: CookDetail,
}

impl Default for CookSettings {
    fn default() -> Self {
        Self {
            format_version: COOK_SETTINGS_FORMAT_VERSION,
            detail: CookDetail::Full,
        }
    }
}

impl CookSettings {
    /// Settings with a chosen detail level and the current format version.
    #[must_use]
    pub const fn with_detail(detail: CookDetail) -> Self {
        Self {
            format_version: COOK_SETTINGS_FORMAT_VERSION,
            detail,
        }
    }

    /// Fail on a settings document from an unsupported version.
    pub fn validate(&self) -> Result<(), CookArtifactError> {
        if self.format_version != COOK_SETTINGS_FORMAT_VERSION {
            return Err(CookArtifactError::UnsupportedSettingsVersion {
                found: self.format_version,
                expected: COOK_SETTINGS_FORMAT_VERSION,
            });
        }
        Ok(())
    }

    /// Canonical compact JSON bytes hashed by [`Self::hash`].
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, CookArtifactError> {
        self.validate()?;
        serde_json::to_vec(self).map_err(CookArtifactError::json)
    }

    /// SHA-256 of the canonical settings JSON.
    pub fn hash(&self) -> Result<Sha256Digest, CookArtifactError> {
        Ok(Sha256Digest::of(&self.canonical_bytes()?))
    }
}

/// Compiler identity, version and settings for one cook.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookConfig {
    /// Kind this config cooks.
    pub kind: CookKind,
    /// Compiler id; must equal [`CookKind::default_compiler_id`].
    pub compiler_id: String,
    /// Compiler version; change it whenever the seed payload rules change.
    pub compiler_version: String,
    /// Settings hashed into the manifest.
    pub settings: CookSettings,
}

impl CookConfig {
    /// Default config for `kind`.
    #[must_use]
    pub fn for_kind(kind: CookKind) -> Self {
        Self {
            kind,
            compiler_id: kind.default_compiler_id().to_owned(),
            compiler_version: kind.default_compiler_version().to_owned(),
            settings: CookSettings::default(),
        }
    }

    /// Default Continuum cook config.
    #[must_use]
    pub fn continuum() -> Self {
        Self::for_kind(CookKind::ContinuumRecipe)
    }

    /// Default Tessera cook config.
    #[must_use]
    pub fn tessera() -> Self {
        Self::for_kind(CookKind::TesseraGeometryRecipe)
    }

    /// Replace the compiler version (invalidation evidence / compiler bumps).
    #[must_use]
    pub fn with_compiler_version(mut self, version: impl Into<String>) -> Self {
        self.compiler_version = version.into();
        self
    }

    /// Replace the settings (invalidation evidence / settings bumps).
    #[must_use]
    pub fn with_settings(mut self, settings: CookSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Reject a config that cannot honestly describe this seed compiler.
    pub fn validate(&self) -> Result<(), CookArtifactError> {
        let expected = self.kind.default_compiler_id();
        if self.compiler_id != expected {
            return Err(CookArtifactError::InvalidConfig(format!(
                "compiler id {:?} does not match the {:?} seed compiler {:?}",
                self.compiler_id, self.kind, expected
            )));
        }
        if self.compiler_version.is_empty() || self.compiler_version.len() > 128 {
            return Err(CookArtifactError::InvalidConfig(
                "compiler_version must be 1..=128 bytes".to_owned(),
            ));
        }
        self.settings.validate()
    }

    /// SHA-256 of the canonical settings JSON.
    pub fn settings_hash(&self) -> Result<Sha256Digest, CookArtifactError> {
        self.validate()?;
        self.settings.hash()
    }
}

/// Versioned immutable record of one cooked artifact.
///
/// `content_address` is computed from [`CookManifest::address_preimage_bytes`];
/// it is not a timestamped id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CookManifest {
    /// Must equal [`COOK_MANIFEST_SCHEMA`].
    pub schema: String,
    /// Must equal [`COOK_ARTIFACT_FORMAT_VERSION`].
    pub format_version: u32,
    /// Authored recipe kind.
    pub kind: CookKind,
    /// Stable asset id from the IR recipe.
    pub asset_id: String,
    /// Source IR schema label.
    pub source_schema: String,
    /// Authored source revision label from the IR recipe.
    pub source_revision: String,
    /// SHA-256 of the canonical validated source recipe JSON.
    pub source_digest: Sha256Digest,
    /// Compiler identity that produced the payload.
    pub compiler_id: String,
    /// Compiler version that produced the payload.
    pub compiler_version: String,
    /// SHA-256 of the canonical settings JSON.
    pub settings_hash: Sha256Digest,
    /// Payload envelope schema label.
    pub payload_schema: String,
    /// SHA-256 of the exact payload bytes.
    pub payload_digest: Sha256Digest,
    /// Exact payload length in bytes.
    pub payload_bytes: u64,
    /// Units declared by the recipe.
    pub units: CookUnits,
    /// SHA-256 content address of this manifest.
    pub content_address: ContentAddress,
}

#[derive(Serialize)]
struct CookAddressPreimage<'a> {
    schema: &'a str,
    format_version: u32,
    kind: CookKind,
    asset_id: &'a str,
    source_schema: &'a str,
    source_revision: &'a str,
    source_digest: Sha256Digest,
    compiler_id: &'a str,
    compiler_version: &'a str,
    settings_hash: Sha256Digest,
    payload_schema: &'a str,
    payload_digest: Sha256Digest,
    payload_bytes: u64,
    units: CookUnits,
}

impl CookManifest {
    /// Canonical compact JSON of the address preimage: the manifest without
    /// `content_address`. This is the exact byte string that `content_address`
    /// hashes, exposed for auditing and cross-language implementations.
    pub fn address_preimage_bytes(&self) -> Result<Vec<u8>, CookArtifactError> {
        let preimage = CookAddressPreimage {
            schema: &self.schema,
            format_version: self.format_version,
            kind: self.kind,
            asset_id: &self.asset_id,
            source_schema: &self.source_schema,
            source_revision: &self.source_revision,
            source_digest: self.source_digest,
            compiler_id: &self.compiler_id,
            compiler_version: &self.compiler_version,
            settings_hash: self.settings_hash,
            payload_schema: &self.payload_schema,
            payload_digest: self.payload_digest,
            payload_bytes: self.payload_bytes,
            units: self.units,
        };
        serde_json::to_vec(&preimage).map_err(CookArtifactError::json)
    }

    /// Recompute the content address from the manifest fields.
    pub fn computed_address(&self) -> Result<ContentAddress, CookArtifactError> {
        Ok(ContentAddress(Sha256Digest::of(
            &self.address_preimage_bytes()?,
        )))
    }

    /// Check the version/schema fields, the declared address, and whether the
    /// manifest is internally consistent with its kind and units.
    pub fn verify(&self) -> Result<(), CookArtifactError> {
        if self.schema != COOK_MANIFEST_SCHEMA {
            return Err(CookArtifactError::InvalidManifest(format!(
                "schema {:?}, expected {:?}",
                self.schema, COOK_MANIFEST_SCHEMA
            )));
        }
        if self.format_version != COOK_ARTIFACT_FORMAT_VERSION {
            return Err(CookArtifactError::InvalidManifest(format!(
                "format_version {}, expected {}",
                self.format_version, COOK_ARTIFACT_FORMAT_VERSION
            )));
        }
        if self.payload_schema != COOK_PAYLOAD_SCHEMA {
            return Err(CookArtifactError::InvalidManifest(format!(
                "payload_schema {:?}, expected {:?}",
                self.payload_schema, COOK_PAYLOAD_SCHEMA
            )));
        }
        if self.source_schema != self.kind.source_schema() {
            return Err(CookArtifactError::InvalidManifest(format!(
                "source_schema {:?} does not match kind {:?}",
                self.source_schema, self.kind
            )));
        }
        if self.source_revision.is_empty() {
            return Err(CookArtifactError::InvalidManifest(
                "source_revision is empty".to_owned(),
            ));
        }
        if self.compiler_id != self.kind.default_compiler_id() {
            return Err(CookArtifactError::InvalidManifest(format!(
                "compiler_id {:?} does not match kind {:?}",
                self.compiler_id, self.kind
            )));
        }
        if self.compiler_version.is_empty() {
            return Err(CookArtifactError::InvalidManifest(
                "compiler_version is empty".to_owned(),
            ));
        }
        if self.units != self.kind.units() {
            return Err(CookArtifactError::InvalidManifest(format!(
                "units {:?} do not match kind {:?}",
                self.units, self.kind
            )));
        }
        let computed = self.computed_address()?;
        if computed != self.content_address {
            return Err(CookArtifactError::AddressMismatch {
                declared: self.content_address,
                computed,
            });
        }
        Ok(())
    }
}

/// Cooked payload envelope written by the seed compilers.
///
/// `detail == Full` carries `recipe` and no `summary`; `detail == Summary`
/// carries `summary` and no `recipe`. The envelope repeats the manifest's
/// semantic hashes so a reader can detect a manifest/payload mismatch without
/// re-reading the source recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CookPayloadEnvelope {
    pub schema: String,
    pub format_version: u32,
    pub kind: CookKind,
    pub asset_id: String,
    pub source_schema: String,
    pub source_digest: Sha256Digest,
    pub compiler_id: String,
    pub compiler_version: String,
    pub settings: CookSettings,
    pub settings_hash: Sha256Digest,
    pub units: CookUnits,
    pub detail: CookDetail,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Value>,
}

impl CookPayloadEnvelope {
    /// Check that the envelope describes the same artifact as `manifest`.
    pub fn verify_against(&self, manifest: &CookManifest) -> Result<(), CookArtifactError> {
        let fail = |field: &str| {
            Err(CookArtifactError::PayloadMismatch(format!(
                "payload field `{field}` does not match manifest"
            )))
        };
        if self.schema != COOK_PAYLOAD_SCHEMA {
            return fail("schema");
        }
        if self.format_version != COOK_ARTIFACT_FORMAT_VERSION {
            return fail("format_version");
        }
        if self.kind != manifest.kind {
            return fail("kind");
        }
        if self.asset_id != manifest.asset_id {
            return fail("asset_id");
        }
        if self.source_schema != manifest.source_schema {
            return fail("source_schema");
        }
        if self.source_digest != manifest.source_digest {
            return fail("source_digest");
        }
        if self.compiler_id != manifest.compiler_id {
            return fail("compiler_id");
        }
        if self.compiler_version != manifest.compiler_version {
            return fail("compiler_version");
        }
        if self.settings_hash != manifest.settings_hash {
            return fail("settings_hash");
        }
        if self.settings.hash()? != manifest.settings_hash {
            return fail("settings");
        }
        if self.detail != self.settings.detail {
            return fail("detail");
        }
        if self.units != manifest.units {
            return fail("units");
        }
        match self.detail {
            CookDetail::Full if self.recipe.is_some() && self.summary.is_none() => {}
            CookDetail::Summary if self.recipe.is_none() && self.summary.is_some() => {}
            _ => {
                return Err(CookArtifactError::PayloadMismatch(
                    "payload detail does not match its body".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// A verified-by-construction pair of manifest and exact payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedArtifact {
    /// Immutable manifest.
    pub manifest: CookManifest,
    /// Exact payload bytes whose digest is `manifest.payload_digest`.
    pub payload: Vec<u8>,
}

impl CookedArtifact {
    /// The artifact content address (from the manifest).
    #[must_use]
    pub fn address(&self) -> ContentAddress {
        self.manifest.content_address
    }

    /// Parse the payload envelope from the exact payload bytes.
    pub fn payload_envelope(&self) -> Result<CookPayloadEnvelope, CookArtifactError> {
        let envelope: CookPayloadEnvelope = serde_json::from_slice(&self.payload)
            .map_err(|error| CookArtifactError::InvalidPayload(error.to_string()))?;
        if envelope.schema != COOK_PAYLOAD_SCHEMA {
            return Err(CookArtifactError::InvalidPayload(format!(
                "payload schema {:?}, expected {:?}",
                envelope.schema, COOK_PAYLOAD_SCHEMA
            )));
        }
        Ok(envelope)
    }

    /// Verify the manifest address, payload digest/size, and envelope agreement.
    pub fn verify(&self) -> Result<(), CookArtifactError> {
        self.manifest.verify()?;
        let declared = self.manifest.payload_digest;
        let actual = Sha256Digest::of(&self.payload);
        if declared != actual {
            return Err(CookArtifactError::PayloadDigestMismatch { declared, actual });
        }
        let length = self.payload.len() as u64;
        if self.manifest.payload_bytes != length {
            return Err(CookArtifactError::PayloadSizeMismatch {
                declared: self.manifest.payload_bytes,
                actual: length,
            });
        }
        let envelope = self.payload_envelope()?;
        envelope.verify_against(&self.manifest)
    }
}

/// Outcome of storing an artifact in [`CookArtifactCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOutcome {
    /// At least one content-addressed file was newly written.
    Inserted,
    /// Both manifest and payload already existed byte-identically.
    Duplicate,
}

impl StoreOutcome {
    /// Lowercase label for CLI JSON.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Inserted => "inserted",
            Self::Duplicate => "duplicate",
        }
    }
}

/// Report returned by a successful [`CookArtifactCache::publish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishReport {
    /// Whether content was newly inserted or already present.
    pub store: StoreOutcome,
    /// Last-good address before this publish, if any.
    pub previous_last_good: Option<ContentAddress>,
    /// Last-good address after this publish.
    pub last_good: ContentAddress,
}

/// Pointer to the last successfully published artifact for one asset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LastGoodRef {
    /// Must equal [`COOK_LAST_GOOD_SCHEMA`].
    pub schema: String,
    /// Recipe kind.
    pub kind: CookKind,
    /// Asset id.
    pub asset_id: String,
    /// Source revision of the referenced artifact.
    pub source_revision: String,
    /// Source digest of the referenced artifact.
    pub source_digest: Sha256Digest,
    /// Content address of the referenced artifact.
    pub content_address: ContentAddress,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Error type for cooking, verification and cache operations.
#[derive(Debug, thiserror::Error)]
pub enum CookArtifactError {
    /// The source IR recipe failed its own validation.
    #[error("invalid {kind:?} source recipe: {message}")]
    InvalidRecipe {
        /// Recipe kind.
        kind: CookKind,
        /// Original validation error text.
        message: String,
    },
    /// The cook config is not the seed compiler for its kind, or is malformed.
    #[error("invalid cook config: {0}")]
    InvalidConfig(String),
    /// Settings document version is unsupported.
    #[error("cook settings format_version is {found}, expected {expected}")]
    UnsupportedSettingsVersion {
        /// Found version.
        found: u32,
        /// Expected version.
        expected: u32,
    },
    /// Invalid digest string.
    #[error("invalid sha256 digest: {0}")]
    InvalidDigest(String),
    /// JSON serialization failure.
    #[error("cook artifact JSON: {0}")]
    Json(String),
    /// Manifest schema/field problem.
    #[error("invalid cook manifest: {0}")]
    InvalidManifest(String),
    /// Payload envelope problem.
    #[error("invalid cook payload: {0}")]
    InvalidPayload(String),
    /// Declared content address does not equal the recomputed address.
    #[error("content address mismatch: declared {declared}, computed {computed}")]
    AddressMismatch {
        /// Address declared by the manifest.
        declared: ContentAddress,
        /// Address recomputed from the manifest fields.
        computed: ContentAddress,
    },
    /// Payload bytes do not hash to the manifest digest.
    #[error("payload digest mismatch: manifest declares {declared}, bytes hash to {actual}")]
    PayloadDigestMismatch {
        /// Digest declared by the manifest.
        declared: Sha256Digest,
        /// Digest of the actual payload bytes.
        actual: Sha256Digest,
    },
    /// Payload byte length does not equal the manifest size.
    #[error("manifest payload size is {declared} bytes but payload is {actual} bytes")]
    PayloadSizeMismatch {
        /// Declared size.
        declared: u64,
        /// Actual size.
        actual: u64,
    },
    /// Payload envelope disagrees with the manifest.
    #[error("payload does not match manifest: {0}")]
    PayloadMismatch(String),
    /// Existing cache content conflicts with new content at the same key.
    #[error("cache conflict at {path}: {message}")]
    CacheConflict {
        /// Conflicting path.
        path: PathBuf,
        /// What conflicted.
        message: String,
    },
    /// Filesystem error with the path that failed.
    #[error("cache I/O at {path}: {source}")]
    Io {
        /// Failing path.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// Artifact address is not present in the cache.
    #[error("cook artifact not found: {0}")]
    NotFound(ContentAddress),
    /// Last-good pointer is inconsistent with the artifact or the query.
    #[error("last-good pointer inconsistent: {0}")]
    PointerInconsistent(String),
}

impl CookArtifactError {
    fn json(error: serde_json::Error) -> Self {
        Self::Json(error.to_string())
    }

    fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

// ---------------------------------------------------------------------------
// Seed cookers
// ---------------------------------------------------------------------------

fn invalid_recipe(kind: CookKind, error: impl fmt::Display) -> CookArtifactError {
    CookArtifactError::InvalidRecipe {
        kind,
        message: error.to_string(),
    }
}

fn expect_kind(config: &CookConfig, kind: CookKind) -> Result<(), CookArtifactError> {
    if config.kind != kind {
        return Err(CookArtifactError::InvalidConfig(format!(
            "config kind {:?} cannot cook {:?}",
            config.kind, kind
        )));
    }
    config.validate()
}

#[allow(clippy::too_many_arguments)]
fn assemble_artifact(
    kind: CookKind,
    asset_id: &str,
    source_revision: &str,
    source_digest: Sha256Digest,
    config: &CookConfig,
    settings_hash: Sha256Digest,
    recipe: Option<Value>,
    summary: Option<Value>,
) -> Result<CookedArtifact, CookArtifactError> {
    let envelope = CookPayloadEnvelope {
        schema: COOK_PAYLOAD_SCHEMA.to_owned(),
        format_version: COOK_ARTIFACT_FORMAT_VERSION,
        kind,
        asset_id: asset_id.to_owned(),
        source_schema: kind.source_schema().to_owned(),
        source_digest,
        compiler_id: config.compiler_id.clone(),
        compiler_version: config.compiler_version.clone(),
        settings: config.settings,
        settings_hash,
        units: kind.units(),
        detail: config.settings.detail,
        recipe,
        summary,
    };
    let payload = serde_json::to_vec(&envelope).map_err(CookArtifactError::json)?;
    let payload_digest = Sha256Digest::of(&payload);

    let mut manifest = CookManifest {
        schema: COOK_MANIFEST_SCHEMA.to_owned(),
        format_version: COOK_ARTIFACT_FORMAT_VERSION,
        kind,
        asset_id: asset_id.to_owned(),
        source_schema: kind.source_schema().to_owned(),
        source_revision: source_revision.to_owned(),
        source_digest,
        compiler_id: config.compiler_id.clone(),
        compiler_version: config.compiler_version.clone(),
        settings_hash,
        payload_schema: COOK_PAYLOAD_SCHEMA.to_owned(),
        payload_digest,
        payload_bytes: payload.len() as u64,
        units: kind.units(),
        content_address: ContentAddress::from_digest(Sha256Digest::of(&[])),
    };
    manifest.content_address = manifest.computed_address()?;

    let artifact = CookedArtifact { manifest, payload };
    artifact.verify()?;
    Ok(artifact)
}

fn capability_keys(keys: BTreeSet<&'static str>) -> Vec<&'static str> {
    keys.into_iter().collect()
}

fn continuum_summary(recipe: &ContinuumRecipe) -> Value {
    let capabilities: BTreeSet<&'static str> =
        recipe.capabilities.iter().map(|c| c.key()).collect();
    serde_json::json!({
        "particle_count": recipe.particle_count,
        "dt_seconds": recipe.dt_seconds,
        "trail_capacity": recipe.trail_capacity,
        "emit_trail": recipe.emitter.emit_trail,
        "ribbon_sections": recipe.ribbon.sections,
        "ribbon_size_m": recipe.ribbon.size_m,
        "budget_tier": recipe.budget.tier,
        "max_state_bytes": recipe.budget.max_state_bytes,
        "target_frame_time_ms": recipe.budget.target_frame_time_ms,
        "capabilities": capability_keys(capabilities),
    })
}

fn tessera_summary(recipe: &TesseraGeometryRecipe) -> Value {
    let capabilities: BTreeSet<&'static str> =
        recipe.capabilities.iter().map(|c| c.key()).collect();
    serde_json::json!({
        "source_asset": recipe.source.source_asset,
        "triangle_count": recipe.source.triangle_count,
        "vertex_count": recipe.source.vertex_count,
        "max_tris_per_cluster": recipe.cluster_build.max_tris_per_cluster,
        "max_verts_per_cluster": recipe.cluster_build.max_verts_per_cluster,
        "max_lod_levels": recipe.cluster_build.max_lod_levels,
        "group_size": recipe.cluster_build.group_size,
        "vertex_profile": recipe.encode.vertex_profile,
        "global_grid_snap_m": recipe.encode.global_grid_snap_m,
        "lod_full_meshlet_min_px": recipe.lod.full_meshlet_min_px,
        "lod_coarse_meshlet_min_px": recipe.lod.coarse_meshlet_min_px,
        "lod_impostor_min_px": recipe.lod.impostor_min_px,
        "max_vram_bytes": recipe.vram.max_vram_bytes,
        "page_size_bytes": recipe.vram.page_size_bytes,
        "virtual_geometry_bytes": recipe.vram.virtual_geometry_bytes,
        "max_visible_triangles": recipe.budget.max_visible_triangles,
        "max_resident_clusters": recipe.budget.max_resident_clusters,
        "max_draws_per_frame": recipe.budget.max_draws_per_frame,
        "target_frame_time_ms": recipe.budget.target_frame_time_ms,
        "capabilities": capability_keys(capabilities),
    })
}

/// Validate a `ContinuumRecipe` and cook the seed artifact.
///
/// The source digest is SHA-256 of the recipe's canonical `to_json()` bytes, so
/// re-serializing an equivalent document (different whitespace/key order before
/// parsing) produces the same source digest and content address.
pub fn cook_continuum_recipe(
    recipe: &ContinuumRecipe,
    config: &CookConfig,
) -> Result<CookedArtifact, CookArtifactError> {
    expect_kind(config, CookKind::ContinuumRecipe)?;
    recipe
        .validate()
        .map_err(|error| invalid_recipe(CookKind::ContinuumRecipe, error))?;
    let source = recipe
        .to_json()
        .map_err(|error| invalid_recipe(CookKind::ContinuumRecipe, error))?;
    let source_digest = Sha256Digest::of(source.as_bytes());
    let settings_hash = config.settings.hash()?;
    let (recipe_value, summary) = match config.settings.detail {
        CookDetail::Full => (
            Some(serde_json::to_value(recipe).map_err(CookArtifactError::json)?),
            None,
        ),
        CookDetail::Summary => (None, Some(continuum_summary(recipe))),
    };
    assemble_artifact(
        CookKind::ContinuumRecipe,
        &recipe.asset_id,
        &recipe.source_revision,
        source_digest,
        config,
        settings_hash,
        recipe_value,
        summary,
    )
}

/// Validate a `TesseraGeometryRecipe` and cook the seed artifact.
///
/// The same canonical-source and content-address rules as
/// [`cook_continuum_recipe`] apply.
pub fn cook_tessera_recipe(
    recipe: &TesseraGeometryRecipe,
    config: &CookConfig,
) -> Result<CookedArtifact, CookArtifactError> {
    expect_kind(config, CookKind::TesseraGeometryRecipe)?;
    recipe
        .validate()
        .map_err(|error| invalid_recipe(CookKind::TesseraGeometryRecipe, error))?;
    let source = recipe
        .to_json()
        .map_err(|error| invalid_recipe(CookKind::TesseraGeometryRecipe, error))?;
    let source_digest = Sha256Digest::of(source.as_bytes());
    let settings_hash = config.settings.hash()?;
    let (recipe_value, summary) = match config.settings.detail {
        CookDetail::Full => (
            Some(serde_json::to_value(recipe).map_err(CookArtifactError::json)?),
            None,
        ),
        CookDetail::Summary => (None, Some(tessera_summary(recipe))),
    };
    assemble_artifact(
        CookKind::TesseraGeometryRecipe,
        &recipe.asset_id,
        &recipe.source_revision,
        source_digest,
        config,
        settings_hash,
        recipe_value,
        summary,
    )
}

// ---------------------------------------------------------------------------
// Content-addressed cache
// ---------------------------------------------------------------------------

/// Content-addressed store of cooked artifacts under a caller-supplied root.
///
/// The cache never deletes or rewrites entries. `store`/`publish` verify the
/// artifact first and fail closed without writing when it is invalid.
#[derive(Clone, Debug)]
pub struct CookArtifactCache {
    root: PathBuf,
}

impl CookArtifactCache {
    /// Select a cache root. No directory is created until a write happens.
    #[must_use]
    pub fn open(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Cache root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path of the payload blob for `payload_digest`.
    #[must_use]
    pub fn payload_path(&self, payload_digest: &Sha256Digest) -> PathBuf {
        self.root
            .join(CACHE_BLOBS_DIR)
            .join(payload_digest.to_hex())
    }

    /// Path of the manifest for `address`.
    #[must_use]
    pub fn manifest_path(&self, address: &ContentAddress) -> PathBuf {
        self.root
            .join(CACHE_MANIFESTS_DIR)
            .join(format!("{}.json", address.to_hex()))
    }

    /// Path of the last-good pointer for one `(kind, asset_id)` pair.
    ///
    /// The asset id is hashed instead of used as a path segment so no recipe
    /// string can influence filesystem layout (and to avoid `:` on Windows).
    #[must_use]
    pub fn last_good_path(&self, kind: CookKind, asset_id: &str) -> PathBuf {
        let key = format!("{COOK_LAST_GOOD_SCHEMA}\0{}\0{asset_id}", kind.key());
        self.root
            .join(CACHE_REFS_DIR)
            .join(kind.key())
            .join(format!(
                "{}.json",
                Sha256Digest::of(key.as_bytes()).to_hex()
            ))
    }

    /// Store a verified artifact. Identical content is a no-op.
    ///
    /// Inserts the payload blob first, then the manifest, both via an atomic
    /// same-directory rename. If a file already exists with different bytes the
    /// operation fails with [`CookArtifactError::CacheConflict`] without
    /// modifying it. This method never changes the last-good pointer.
    pub fn store(&self, artifact: &CookedArtifact) -> Result<StoreOutcome, CookArtifactError> {
        artifact.verify()?;
        let mut inserted = false;

        let payload_path = self.payload_path(&artifact.manifest.payload_digest);
        match fs::read(&payload_path) {
            Ok(existing) => {
                if existing != artifact.payload {
                    return Err(CookArtifactError::CacheConflict {
                        path: payload_path,
                        message: "existing payload bytes differ from the verified artifact"
                            .to_owned(),
                    });
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                write_atomic(&payload_path, &artifact.payload)?;
                inserted = true;
            }
            Err(error) => return Err(CookArtifactError::io(&payload_path, error)),
        }

        let manifest_path = self.manifest_path(&artifact.manifest.content_address);
        match fs::read(&manifest_path) {
            Ok(existing) => {
                let parsed: CookManifest = serde_json::from_slice(&existing).map_err(|error| {
                    CookArtifactError::CacheConflict {
                        path: manifest_path.clone(),
                        message: format!("existing manifest is not valid JSON: {error}"),
                    }
                })?;
                if parsed != artifact.manifest {
                    return Err(CookArtifactError::CacheConflict {
                        path: manifest_path,
                        message: "existing manifest differs from the verified artifact".to_owned(),
                    });
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let bytes = serde_json::to_vec_pretty(&artifact.manifest)
                    .map_err(CookArtifactError::json)?;
                write_atomic(&manifest_path, &bytes)?;
                inserted = true;
            }
            Err(error) => return Err(CookArtifactError::io(&manifest_path, error)),
        }

        Ok(if inserted {
            StoreOutcome::Inserted
        } else {
            StoreOutcome::Duplicate
        })
    }

    /// Load and fully re-verify the artifact stored at `address`.
    pub fn load(&self, address: &ContentAddress) -> Result<CookedArtifact, CookArtifactError> {
        let manifest_path = self.manifest_path(address);
        let manifest_bytes = match fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(CookArtifactError::NotFound(*address));
            }
            Err(error) => return Err(CookArtifactError::io(&manifest_path, error)),
        };
        let manifest: CookManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| CookArtifactError::InvalidManifest(error.to_string()))?;
        if manifest.content_address != *address {
            return Err(CookArtifactError::InvalidManifest(format!(
                "stored under {address} but manifest declares {}",
                manifest.content_address
            )));
        }
        // Recompute the content address before trusting any field (including the
        // payload digest path) from the on-disk manifest.
        manifest.verify()?;
        let payload_path = self.payload_path(&manifest.payload_digest);
        let payload = match fs::read(&payload_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(CookArtifactError::NotFound(*address));
            }
            Err(error) => return Err(CookArtifactError::io(&payload_path, error)),
        };
        let artifact = CookedArtifact { manifest, payload };
        artifact.verify()?;
        Ok(artifact)
    }

    /// Return the last-good address for `(kind, asset_id)`, if one was published.
    pub fn last_good(
        &self,
        kind: CookKind,
        asset_id: &str,
    ) -> Result<Option<ContentAddress>, CookArtifactError> {
        let path = self.last_good_path(kind, asset_id);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(CookArtifactError::io(&path, error)),
        };
        let pointer: LastGoodRef = serde_json::from_slice(&bytes)
            .map_err(|error| CookArtifactError::PointerInconsistent(error.to_string()))?;
        if pointer.schema != COOK_LAST_GOOD_SCHEMA {
            return Err(CookArtifactError::PointerInconsistent(format!(
                "schema {:?}, expected {:?}",
                pointer.schema, COOK_LAST_GOOD_SCHEMA
            )));
        }
        if pointer.kind != kind || pointer.asset_id != asset_id {
            return Err(CookArtifactError::PointerInconsistent(
                "pointer kind/asset_id does not match the requested asset".to_owned(),
            ));
        }
        Ok(Some(pointer.content_address))
    }

    /// Load, re-verify and provenance-check the last-good artifact, if any.
    pub fn load_last_good(
        &self,
        kind: CookKind,
        asset_id: &str,
    ) -> Result<Option<CookedArtifact>, CookArtifactError> {
        let path = self.last_good_path(kind, asset_id);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(CookArtifactError::io(&path, error)),
        };
        let pointer: LastGoodRef = serde_json::from_slice(&bytes)
            .map_err(|error| CookArtifactError::PointerInconsistent(error.to_string()))?;
        if pointer.schema != COOK_LAST_GOOD_SCHEMA
            || pointer.kind != kind
            || pointer.asset_id != asset_id
        {
            return Err(CookArtifactError::PointerInconsistent(
                "pointer schema/kind/asset_id does not match the requested asset".to_owned(),
            ));
        }
        let artifact = self.load(&pointer.content_address)?;
        if artifact.manifest.source_digest != pointer.source_digest
            || artifact.manifest.source_revision != pointer.source_revision
        {
            return Err(CookArtifactError::PointerInconsistent(
                "pointer source digest/revision does not match the referenced manifest".to_owned(),
            ));
        }
        Ok(Some(artifact))
    }

    /// Store the artifact and, only after that succeeds, atomically advance the
    /// per-asset last-good pointer.
    ///
    /// If the artifact fails verification or storage, nothing is written and the
    /// previous last-good pointer is untouched. Publishing an older artifact
    /// again is allowed and re-points last-good at it; the newer revision stays
    /// in the cache (entries are never deleted).
    pub fn publish(&self, artifact: &CookedArtifact) -> Result<PublishReport, CookArtifactError> {
        artifact.verify()?;
        let kind = artifact.manifest.kind;
        let asset_id = artifact.manifest.asset_id.clone();
        let previous = self.last_good(kind, &asset_id)?;
        let store = self.store(artifact)?;
        to_reference_if_changed(self, artifact, previous)?;
        Ok(PublishReport {
            store,
            previous_last_good: previous,
            last_good: artifact.manifest.content_address,
        })
    }
}

fn to_reference_if_changed(
    cache: &CookArtifactCache,
    artifact: &CookedArtifact,
    previous: Option<ContentAddress>,
) -> Result<(), CookArtifactError> {
    if previous == Some(artifact.manifest.content_address) {
        return Ok(());
    }
    let pointer = LastGoodRef {
        schema: COOK_LAST_GOOD_SCHEMA.to_owned(),
        kind: artifact.manifest.kind,
        asset_id: artifact.manifest.asset_id.clone(),
        source_revision: artifact.manifest.source_revision.clone(),
        source_digest: artifact.manifest.source_digest,
        content_address: artifact.manifest.content_address,
    };
    let bytes = serde_json::to_vec_pretty(&pointer).map_err(CookArtifactError::json)?;
    let path = cache.last_good_path(artifact.manifest.kind, &artifact.manifest.asset_id);
    write_atomic(&path, &bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), CookArtifactError> {
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| CookArtifactError::io(parent, error))?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("cook-artifact");
    let sequence = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_file_name(format!(
        ".{file_name}.{}.{sequence}.tmp",
        std::process::id()
    ));
    let result = (|| -> Result<(), CookArtifactError> {
        let mut file = fs::File::create(&temporary)
            .map_err(|error| CookArtifactError::io(&temporary, error))?;
        file.write_all(bytes)
            .map_err(|error| CookArtifactError::io(&temporary, error))?;
        file.sync_all()
            .map_err(|error| CookArtifactError::io(&temporary, error))?;
        drop(file);
        fs::rename(&temporary, path).map_err(|error| CookArtifactError::io(path, error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "foreplay-cook-artifact-test-{}-{nanos}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp cache dir");
            Self { path }
        }

        fn cache(&self) -> CookArtifactCache {
            CookArtifactCache::open(&self.path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn continuum_recipe() -> ContinuumRecipe {
        ContinuumRecipe::rain()
    }

    fn tessera_recipe() -> TesseraGeometryRecipe {
        TesseraGeometryRecipe::beech_budget()
    }

    #[test]
    fn golden_default_fixture_hashes_match_the_receipt() {
        // Values also recorded in docs/design/continuum-cook-artifact-v1/receipt.json.
        let continuum =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        assert_eq!(
            continuum.manifest.source_digest.to_hex(),
            "7d2a4535c7e256ba0632d668fc2689c3d6322dabe986f7e4a466a22f3ea95ec3"
        );
        assert_eq!(
            continuum.manifest.payload_digest.to_hex(),
            "a94e2c55fde78c12e90f91fddaf36167049730049520d31ccb2cf0a455ba33c9"
        );
        assert_eq!(continuum.manifest.payload_bytes, 1_769);
        assert_eq!(
            continuum.manifest.settings_hash.to_hex(),
            "c11dcb7161143d8683eb9a88172d82645ac04a58114d6e533e3a92134a01c316"
        );
        assert_eq!(
            continuum.manifest.content_address.to_hex(),
            "e678dd4ab4c71286af76c1aa6084fe72c0b807fecc83efa22d94436cf1f0e32e"
        );

        let tessera = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        assert_eq!(
            tessera.manifest.source_digest.to_hex(),
            "86734caa5860a4f0016fbc5347764a6deeb9000a9a4301c62db5ff9b094ecf9d"
        );
        assert_eq!(
            tessera.manifest.payload_digest.to_hex(),
            "8aa6eae6b2590ea1e4cd045251d3f3c68544a75f567b293f4ce41df661f3fad6"
        );
        assert_eq!(tessera.manifest.payload_bytes, 1_490);
        assert_eq!(
            tessera.manifest.content_address.to_hex(),
            "c476f59d1ad789f0b34e0019076996e0c5ac83667f7b041e666a001de992bd30"
        );

        let summary_settings = CookSettings::with_detail(CookDetail::Summary);
        assert_eq!(
            summary_settings.hash().unwrap().to_hex(),
            "34a3fadf9d50ba2603c8f60b9a7e7b44590f85b3a24db24a4d3a4d06db2caab2"
        );
    }

    #[test]
    fn continuum_manifest_has_all_gate_fields() {
        let config = CookConfig::continuum();
        let artifact = cook_continuum_recipe(&continuum_recipe(), &config).expect("cook");
        let manifest = &artifact.manifest;
        assert_eq!(manifest.schema, COOK_MANIFEST_SCHEMA);
        assert_eq!(manifest.format_version, COOK_ARTIFACT_FORMAT_VERSION);
        assert_eq!(manifest.kind, CookKind::ContinuumRecipe);
        assert_eq!(manifest.asset_id, "continuum.effect.rain.v1");
        assert_eq!(manifest.source_schema, continuum_recipe::SCHEMA);
        assert_eq!(
            manifest.source_revision,
            continuum_recipe::CONTINUUM_CANONICAL_SOURCE_REVISION
        );
        assert_eq!(
            manifest.source_digest,
            Sha256Digest::of(continuum_recipe().to_json().unwrap().as_bytes())
        );
        assert_eq!(manifest.compiler_id, CONTINUUM_COOK_COMPILER_ID);
        assert_eq!(manifest.compiler_version, CONTINUUM_COOK_COMPILER_VERSION);
        assert_eq!(manifest.settings_hash, config.settings_hash().unwrap());
        assert_eq!(manifest.payload_schema, COOK_PAYLOAD_SCHEMA);
        assert_eq!(manifest.payload_digest, Sha256Digest::of(&artifact.payload));
        assert_eq!(manifest.payload_bytes, artifact.payload.len() as u64);
        assert_eq!(manifest.units, CookUnits::ContinuumMetersSeconds);
        assert_eq!(
            manifest.content_address,
            manifest.computed_address().unwrap()
        );
        artifact.verify().expect("verified");
        let envelope = artifact.payload_envelope().expect("envelope");
        assert_eq!(envelope.detail, CookDetail::Full);
        assert!(envelope.recipe.is_some());
        assert!(envelope.summary.is_none());
    }

    #[test]
    fn tessera_manifest_has_all_gate_fields() {
        let config = CookConfig::tessera();
        let artifact = cook_tessera_recipe(&tessera_recipe(), &config).expect("cook");
        let manifest = &artifact.manifest;
        assert_eq!(manifest.kind, CookKind::TesseraGeometryRecipe);
        assert_eq!(manifest.asset_id, "tessera.geometry.beech_budget.v1");
        assert_eq!(manifest.source_schema, tessera_recipe::SCHEMA);
        assert_eq!(manifest.units, CookUnits::TesseraMetersPixels);
        assert_eq!(manifest.compiler_id, TESSERA_COOK_COMPILER_ID);
        assert_eq!(manifest.compiler_version, TESSERA_COOK_COMPILER_VERSION);
        assert_eq!(manifest.settings_hash, config.settings_hash().unwrap());
        assert_eq!(
            manifest.source_digest,
            Sha256Digest::of(tessera_recipe().to_json().unwrap().as_bytes())
        );
        artifact.verify().expect("verified");
    }

    #[test]
    fn canonical_source_digest_is_stable_across_source_json_formatting() {
        let pretty = continuum_recipe().to_json().unwrap();
        let value: Value = serde_json::from_str(&pretty).unwrap();
        let compact = serde_json::to_string(&value).unwrap();
        assert_ne!(pretty, compact);
        let parsed = ContinuumRecipe::from_json(&compact).expect("parse compact");
        assert_eq!(parsed, continuum_recipe());
        let from_compact = cook_continuum_recipe(&parsed, &CookConfig::continuum()).unwrap();
        let from_pretty =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        assert_eq!(
            from_compact.manifest.source_digest,
            from_pretty.manifest.source_digest
        );
        assert_eq!(
            from_compact.manifest.content_address,
            from_pretty.manifest.content_address
        );
        assert_eq!(from_compact.payload, from_pretty.payload);
    }

    #[test]
    fn source_change_invalidates_address_and_payload() {
        let config = CookConfig::continuum();
        let base = cook_continuum_recipe(&continuum_recipe(), &config).unwrap();
        let mut changed_recipe = continuum_recipe();
        changed_recipe.seed = changed_recipe.seed.wrapping_add(1);
        let changed = cook_continuum_recipe(&changed_recipe, &config).unwrap();
        assert_ne!(base.manifest.source_digest, changed.manifest.source_digest);
        assert_ne!(
            base.manifest.payload_digest,
            changed.manifest.payload_digest
        );
        assert_ne!(
            base.manifest.content_address,
            changed.manifest.content_address
        );
        assert_ne!(base.payload, changed.payload);

        let tessera_base = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        let mut changed_tessera = tessera_recipe();
        changed_tessera.seed = changed_tessera.seed.wrapping_add(1);
        let tessera_changed =
            cook_tessera_recipe(&changed_tessera, &CookConfig::tessera()).unwrap();
        assert_ne!(
            tessera_base.manifest.source_digest,
            tessera_changed.manifest.source_digest
        );
        assert_ne!(
            tessera_base.manifest.content_address,
            tessera_changed.manifest.content_address
        );
    }

    #[test]
    fn compiler_version_change_invalidates_address() {
        let base = cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        let bumped = cook_continuum_recipe(
            &continuum_recipe(),
            &CookConfig::continuum().with_compiler_version("1.0.1"),
        )
        .unwrap();
        assert_eq!(base.manifest.source_digest, bumped.manifest.source_digest);
        assert_eq!(base.manifest.settings_hash, bumped.manifest.settings_hash);
        assert_eq!(base.manifest.compiler_id, bumped.manifest.compiler_id);
        assert_ne!(
            base.manifest.compiler_version,
            bumped.manifest.compiler_version
        );
        assert_ne!(base.manifest.payload_digest, bumped.manifest.payload_digest);
        assert_ne!(
            base.manifest.content_address,
            bumped.manifest.content_address
        );

        let tessera_base = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        let tessera_bumped = cook_tessera_recipe(
            &tessera_recipe(),
            &CookConfig::tessera().with_compiler_version("1.0.1"),
        )
        .unwrap();
        assert_ne!(
            tessera_base.manifest.content_address,
            tessera_bumped.manifest.content_address
        );
    }

    #[test]
    fn settings_change_invalidates_address() {
        let base = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        let summary_config =
            CookConfig::tessera().with_settings(CookSettings::with_detail(CookDetail::Summary));
        let summary = cook_tessera_recipe(&tessera_recipe(), &summary_config).unwrap();
        assert_ne!(base.manifest.settings_hash, summary.manifest.settings_hash);
        assert_ne!(
            base.manifest.payload_digest,
            summary.manifest.payload_digest
        );
        assert_ne!(
            base.manifest.content_address,
            summary.manifest.content_address
        );
        let envelope = summary.payload_envelope().unwrap();
        assert_eq!(envelope.detail, CookDetail::Summary);
        assert!(envelope.recipe.is_none());
        assert_eq!(
            envelope.summary.as_ref().unwrap()["triangle_count"],
            serde_json::json!(5_708)
        );

        let continuum_summary_config =
            CookConfig::continuum().with_settings(CookSettings::with_detail(CookDetail::Summary));
        let continuum_summary =
            cook_continuum_recipe(&continuum_recipe(), &continuum_summary_config).unwrap();
        let continuum_full =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        assert_ne!(
            continuum_summary.manifest.settings_hash,
            continuum_full.manifest.settings_hash
        );
        assert_ne!(
            continuum_summary.manifest.content_address,
            continuum_full.manifest.content_address
        );
        assert_eq!(
            continuum_summary
                .payload_envelope()
                .unwrap()
                .summary
                .unwrap()["particle_count"],
            serde_json::json!(4_096)
        );
    }

    #[test]
    fn settings_document_validation_is_fail_closed() {
        let settings = CookSettings {
            format_version: 2,
            detail: CookDetail::Full,
        };
        assert!(matches!(
            settings.hash(),
            Err(CookArtifactError::UnsupportedSettingsVersion {
                found: 2,
                expected: 1
            })
        ));
        let config = CookConfig::continuum().with_settings(settings);
        assert!(matches!(
            cook_continuum_recipe(&continuum_recipe(), &config),
            Err(CookArtifactError::UnsupportedSettingsVersion { .. })
        ));
    }

    #[test]
    fn config_for_wrong_kind_or_compiler_id_is_rejected() {
        let continuum_with_tessera_config =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::tessera());
        assert!(matches!(
            continuum_with_tessera_config,
            Err(CookArtifactError::InvalidConfig(_))
        ));

        let mut config = CookConfig::continuum();
        config.compiler_id = "someone.elses.compiler".to_owned();
        assert!(matches!(
            cook_continuum_recipe(&continuum_recipe(), &config),
            Err(CookArtifactError::InvalidConfig(_))
        ));

        let mut config = CookConfig::continuum();
        config.compiler_version.clear();
        assert!(matches!(
            cook_continuum_recipe(&continuum_recipe(), &config),
            Err(CookArtifactError::InvalidConfig(_))
        ));
    }

    #[test]
    fn invalid_recipe_fails_before_any_address_is_produced() {
        let mut recipe = continuum_recipe();
        recipe.particle_count = 0;
        let error = cook_continuum_recipe(&recipe, &CookConfig::continuum()).unwrap_err();
        assert!(matches!(
            error,
            CookArtifactError::InvalidRecipe {
                kind: CookKind::ContinuumRecipe,
                ..
            }
        ));

        let mut recipe = tessera_recipe();
        recipe.source.triangle_count = 0;
        let error = cook_tessera_recipe(&recipe, &CookConfig::tessera()).unwrap_err();
        assert!(matches!(
            error,
            CookArtifactError::InvalidRecipe {
                kind: CookKind::TesseraGeometryRecipe,
                ..
            }
        ));
    }

    #[test]
    fn cache_roundtrip_is_content_addressed_and_duplicate_safe() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let continuum =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        let tessera = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();

        assert_eq!(cache.store(&continuum).unwrap(), StoreOutcome::Inserted);
        assert_eq!(cache.store(&continuum).unwrap(), StoreOutcome::Duplicate);
        assert_eq!(cache.store(&tessera).unwrap(), StoreOutcome::Inserted);
        assert_eq!(cache.store(&tessera).unwrap(), StoreOutcome::Duplicate);

        assert!(
            dir.path
                .join(CACHE_BLOBS_DIR)
                .join(continuum.manifest.payload_digest.to_hex())
                .is_file()
        );
        assert!(
            dir.path
                .join(CACHE_MANIFESTS_DIR)
                .join(format!("{}.json", continuum.address().to_hex()))
                .is_file()
        );

        let loaded = cache.load(&continuum.address()).unwrap();
        assert_eq!(loaded, continuum);
        loaded.verify().unwrap();
        let loaded_tessera = cache.load(&tessera.address()).unwrap();
        assert_eq!(loaded_tessera, tessera);

        // Re-opening the same root reads the same immutable artifact.
        let reopened = CookArtifactCache::open(&dir.path);
        assert_eq!(reopened.load(&continuum.address()).unwrap(), continuum);
        assert_eq!(
            reopened
                .last_good(CookKind::ContinuumRecipe, "continuum.effect.rain.v1")
                .unwrap(),
            None
        );
    }

    #[test]
    fn duplicate_reject_conflicting_bytes_at_same_key() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let continuum =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        assert_eq!(cache.store(&continuum).unwrap(), StoreOutcome::Inserted);

        let blob_path = cache.payload_path(&continuum.manifest.payload_digest);
        fs::write(&blob_path, b"different bytes").unwrap();
        let error = cache.store(&continuum).unwrap_err();
        assert!(matches!(error, CookArtifactError::CacheConflict { .. }));

        // The conflict is also visible to a reader as a digest mismatch.
        let error = cache.load(&continuum.address()).unwrap_err();
        assert!(matches!(
            error,
            CookArtifactError::PayloadDigestMismatch { .. }
        ));
    }

    #[test]
    fn publish_advances_last_good_and_old_revision_remains_readable() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let kind = CookKind::ContinuumRecipe;
        let asset_id = "continuum.effect.rain.v1";
        let old = cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();

        let first = cache.publish(&old).unwrap();
        assert_eq!(first.store, StoreOutcome::Inserted);
        assert_eq!(first.previous_last_good, None);
        assert_eq!(first.last_good, old.address());
        assert_eq!(
            cache.last_good(kind, asset_id).unwrap(),
            Some(old.address())
        );
        assert_eq!(cache.load_last_good(kind, asset_id).unwrap().unwrap(), old);

        let new = cook_continuum_recipe(
            &continuum_recipe(),
            &CookConfig::continuum().with_compiler_version("1.0.1"),
        )
        .unwrap();
        assert_ne!(new.address(), old.address());
        let second = cache.publish(&new).unwrap();
        assert_eq!(second.store, StoreOutcome::Inserted);
        assert_eq!(second.previous_last_good, Some(old.address()));
        assert_eq!(second.last_good, new.address());
        assert_eq!(
            cache.last_good(kind, asset_id).unwrap(),
            Some(new.address())
        );
        assert_eq!(cache.load_last_good(kind, asset_id).unwrap().unwrap(), new);

        // Old revision is retained and still fully readable and verified.
        assert_eq!(cache.load(&old.address()).unwrap(), old);
        assert_eq!(cache.store(&old).unwrap(), StoreOutcome::Duplicate);

        // Duplicate publish of the *same* current artifact is idempotent.
        let repeat = cache.publish(&new).unwrap();
        assert_eq!(repeat.store, StoreOutcome::Duplicate);
        assert_eq!(repeat.previous_last_good, Some(new.address()));
        assert_eq!(repeat.last_good, new.address());
    }

    #[test]
    fn failed_cook_or_tampered_artifact_keeps_previous_last_good() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let kind = CookKind::TesseraGeometryRecipe;
        let asset_id = "tessera.geometry.beech_budget.v1";
        let good = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        cache.publish(&good).unwrap();

        // A source change that fails IR validation produces no artifact and
        // leaves the last-good pointer and the previous artifact untouched.
        let mut invalid = tessera_recipe();
        invalid.source.triangle_count = 0;
        let error = cook_tessera_recipe(&invalid, &CookConfig::tessera()).unwrap_err();
        assert!(matches!(error, CookArtifactError::InvalidRecipe { .. }));
        assert_eq!(
            cache.last_good(kind, asset_id).unwrap(),
            Some(good.address())
        );
        assert_eq!(cache.load_last_good(kind, asset_id).unwrap().unwrap(), good);

        // A payload that no longer matches its manifest is refused before any
        // cache write, again keeping the old revision and pointer intact.
        let mut tampered = cook_tessera_recipe(
            &tessera_recipe(),
            &CookConfig::tessera().with_compiler_version("9.9.9"),
        )
        .unwrap();
        tampered.payload[0] ^= 0xff;
        let error = cache.publish(&tampered).unwrap_err();
        assert!(matches!(
            error,
            CookArtifactError::PayloadDigestMismatch { .. }
        ));
        assert_eq!(
            cache.last_good(kind, asset_id).unwrap(),
            Some(good.address())
        );
        assert_eq!(cache.load_last_good(kind, asset_id).unwrap().unwrap(), good);
        assert_eq!(cache.load(&good.address()).unwrap(), good);

        // The failed new revision was never stored.
        assert!(matches!(
            cache.load(&tampered.address()),
            Err(CookArtifactError::NotFound(_) | CookArtifactError::InvalidManifest(_))
        ));
    }

    #[test]
    fn load_rejects_tampered_manifest_and_wrong_address() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let artifact =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        cache.store(&artifact).unwrap();

        let manifest_path = cache.manifest_path(&artifact.address());
        let original = fs::read(&manifest_path).unwrap();
        let mut manifest_value: Value = serde_json::from_slice(&original).unwrap();
        manifest_value["payload_digest"] = Value::String(Sha256Digest::of(b"other").to_string());
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest_value).unwrap(),
        )
        .unwrap();
        let error = cache.load(&artifact.address()).unwrap_err();
        assert!(matches!(error, CookArtifactError::AddressMismatch { .. }));

        // Restore, then ask for a valid-looking address that is absent.
        fs::write(&manifest_path, &original).unwrap();
        let absent = ContentAddress::from_digest(Sha256Digest::of(b"absent"));
        assert!(matches!(
            cache.load(&absent),
            Err(CookArtifactError::NotFound(_))
        ));

        // Corrupt the payload digest inside an otherwise stored manifest after
        // recomputing a matching address is not possible without a conflict;
        // instead verify that a manifest stored under a mismatched key is refused.
        let other_address = ContentAddress::from_digest(Sha256Digest::of(b"wrong-key"));
        let other_path = cache.manifest_path(&other_address);
        fs::create_dir_all(other_path.parent().unwrap()).unwrap();
        fs::write(&other_path, &original).unwrap();
        let error = cache.load(&other_address).unwrap_err();
        assert!(matches!(error, CookArtifactError::InvalidManifest(_)));
    }

    #[test]
    fn manifest_and_payload_tampering_is_detected_after_reload() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let artifact = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        let mut artifact_copy = artifact.clone();
        artifact_copy.payload = b"[]".to_vec();
        assert!(matches!(
            artifact_copy.verify(),
            Err(CookArtifactError::PayloadDigestMismatch { .. })
        ));
        assert!(matches!(
            cache.store(&artifact_copy),
            Err(CookArtifactError::PayloadDigestMismatch { .. })
        ));
        assert!(cache.load(&artifact.address()).is_err());
        assert!(
            !cache
                .payload_path(&artifact.manifest.payload_digest)
                .exists()
        );
        cache.store(&artifact).unwrap();

        let blob_path = cache.payload_path(&artifact.manifest.payload_digest);
        let mut blob = fs::read(&blob_path).unwrap();
        blob[0] ^= 0xff;
        fs::write(&blob_path, blob).unwrap();
        assert!(matches!(
            cache.load(&artifact.address()),
            Err(CookArtifactError::PayloadDigestMismatch { .. })
        ));
    }

    #[test]
    fn payload_envelope_must_agree_with_manifest() {
        let artifact =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        let mut envelope = artifact.payload_envelope().unwrap();
        envelope.asset_id = "continuum.effect.not-rain.v1".to_owned();
        assert!(matches!(
            envelope.verify_against(&artifact.manifest),
            Err(CookArtifactError::PayloadMismatch(_))
        ));

        let mut envelope = artifact.payload_envelope().unwrap();
        envelope.settings = CookSettings::with_detail(CookDetail::Summary);
        assert!(matches!(
            envelope.verify_against(&artifact.manifest),
            Err(CookArtifactError::PayloadMismatch(_))
        ));
    }

    #[test]
    fn address_is_independent_of_cache_location_and_reopen() {
        let left_dir = TempDir::new();
        let right_dir = TempDir::new();
        let left = cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        let right = cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        assert_eq!(
            left.manifest.content_address,
            right.manifest.content_address
        );
        assert_eq!(left.manifest.payload_digest, right.manifest.payload_digest);
        left_dir.cache().store(&left).unwrap();
        right_dir.cache().store(&right).unwrap();
        assert_eq!(
            left_dir
                .cache()
                .load(&left.address())
                .unwrap()
                .manifest
                .content_address,
            right_dir
                .cache()
                .load(&right.address())
                .unwrap()
                .manifest
                .content_address
        );
    }

    #[test]
    fn last_good_is_per_kind_and_per_asset() {
        let dir = TempDir::new();
        let cache = dir.cache();
        let continuum =
            cook_continuum_recipe(&continuum_recipe(), &CookConfig::continuum()).unwrap();
        let tessera = cook_tessera_recipe(&tessera_recipe(), &CookConfig::tessera()).unwrap();
        cache.publish(&continuum).unwrap();
        cache.publish(&tessera).unwrap();
        assert_eq!(
            cache
                .last_good(CookKind::ContinuumRecipe, &continuum.manifest.asset_id)
                .unwrap(),
            Some(continuum.address())
        );
        assert_eq!(
            cache
                .last_good(CookKind::TesseraGeometryRecipe, &tessera.manifest.asset_id)
                .unwrap(),
            Some(tessera.address())
        );
        assert_eq!(
            cache
                .last_good(CookKind::ContinuumRecipe, "continuum.effect.splash.v1")
                .unwrap(),
            None
        );
        assert_eq!(
            cache
                .load_last_good(CookKind::ContinuumRecipe, "continuum.effect.splash.v1")
                .unwrap(),
            None
        );
    }
}
