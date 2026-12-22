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
    CharacterDocument, CharacterDocumentError, CharacterSource, CharacterSourceProvenance,
    document_path, validate_portable_path,
};

/// Round-43 persisted authored-groom render configuration.
///
/// `strand_lod_subdivisions` is the authored Catmull-Rom sub-segment count
/// per authored edge (1..=4; 2 = Studio default, 1 = compact tier).
///
/// `cards_enabled` and `physics_enabled` are **explicit authored defaults**
/// (false): a `pgdraw` packet carries no card or simulation data, so these
/// are not recovered source data. They persist with the receipt and survive
/// reopen. Setting them true records intent only (no card/physics renderer
/// effect exists yet).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GroomRenderConfig {
    /// Catmull-Rom sub-segments per authored edge (1..=4; 2 = Studio default).
    pub strand_lod_subdivisions: u32,
    /// Authored default: when true a persisted derived card receipt may be used.
    pub cards_enabled: bool,
    /// Authored default: groom simulation is not implemented (false).
    pub physics_enabled: bool,
    /// Round-62 authored physics defaults (no claim simulated). Linear drag.
    pub physics_damping: f32,
    /// Round-62 authored physics defaults: collision radius (metres).
    pub physics_collision_radius_m: f32,
    /// Round-62 authored physics defaults: gravity multiplier.
    pub physics_gravity_scale: f32,
}

impl Default for GroomRenderConfig {
    fn default() -> Self {
        Self {
            strand_lod_subdivisions: 2,
            cards_enabled: false,
            physics_enabled: false,
            physics_damping: 0.1,
            physics_collision_radius_m: 0.01,
            physics_gravity_scale: 1.0,
        }
    }
}

impl GroomRenderConfig {
    pub fn new(strand_lod_subdivisions: u32) -> Result<Self, CharacterDocumentError> {
        let config = Self { strand_lod_subdivisions, ..Self::default() };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), CharacterDocumentError> {
        if !(1..=4).contains(&self.strand_lod_subdivisions) {
            return Err(groom_error(
                "authored groom strand LOD subdivisions must be 1..=4",
            ));
        }
        if !self.physics_damping.is_finite()
            || self.physics_damping < 0.0
            || !self.physics_collision_radius_m.is_finite()
            || self.physics_collision_radius_m < 0.0
            || !self.physics_gravity_scale.is_finite()
        {
            return Err(groom_error("authored groom physics defaults must be finite/non-negative"));
        }
        Ok(())
    }
}

/// Round-70 G5-2: persisted real GPU FTL-XPBD particle state summary (16 Studio
/// guide strands, 2 steps) — solver identity + counts + state hashes only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroomCardsPhysicsState {
    pub solver: String,
    pub steps: u32,
    pub dt_seconds: f32,
    pub strand_count: u32,
    pub particle_count: u32,
    pub state_sha256: String,
    #[serde(default)]
    pub initial_state_sha256: String,
    #[serde(default)]
    pub finite: bool,
    #[serde(default)]
    pub state_changed: bool,
    /// Round-73: doc-relative file of the full particle state (12 f32 per particle).
    #[serde(default)]
    pub state_file: String,
    /// Round-73: sha after re-injecting the persisted state and taking one more step.
    #[serde(default)]
    pub reopened_step_sha256: String,
}

/// Round-62 G5-2: persisted derived card receipt (NOT source card data).
///
/// Cards are baked deterministically from the authoured curves with
/// `foreplay_persona::StrandToCardBaker`; provenance is
/// `"strand_to_card_baker_derived"`. The geometry hash is SHA-256 over the
/// canonical serialized `HairCardAtlas` (quad positions/uvs/tangent/lock ids
/// + atlas grid). `atlas_sha256` hashes an optional RGBA8 card texture atlas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroomCardsReceipt {
    pub quad_count: u32,
    pub atlas_cols: u32,
    pub atlas_rows: u32,
    /// Lowercase hex SHA-256 of the canonical HairCardAtlas geometry JSON.
    pub geometry_sha256: String,
    /// Optional lowercase hex SHA-256 of the RGBA8 texture atlas payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas_sha256: Option<String>,
    #[serde(default)]
    pub atlas_width: u32,
    #[serde(default)]
    pub atlas_height: u32,
    /// Must be `strand_to_card_baker_derived` (these cards are not source data).
    pub provenance: String,
    /// Round-66: real guide source ids recovered from the authored pgdraw
    /// source_id mapping (identity 0..68004 == C++ dump strand index; the
    /// source guide_flag set is the 715 ids in `guide_source_ids`).
    #[serde(default)]
    pub guide_source_ids: Vec<u32>,
    /// Provenance basis for `guide_source_ids`, e.g.
    /// `pgdraw_source_id_identity_cpp_guide_flag`.
    #[serde(default)]
    pub guide_source_id_basis: String,
    /// Round-67 persisted card shading/colour config: authored card melanin
    /// applied to the card shader (0.55 for the candidate look). None = use look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_melanin: Option<f32>,
    /// Round-67 atlas provenance: e.g. `strand_derived_follower_spread_v1`
    /// (per-cell alpha from real follower strands) vs the earlier procedural atlas.
    #[serde(default)]
    pub atlas_provenance: String,
    /// Round-68 chosen strand-atlas max-dilation radius in texels (0 = raw).
    #[serde(default)]
    pub atlas_dilation_radius: u32,
    /// Round-68 chosen baked card full width in millimetres (0 = unknown).
    #[serde(default)]
    pub card_width_mm: f32,
    /// Round-69 persisted authored card redness (pheomelanin) 0..=1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_redness: Option<f32>,
    /// Round-70 persisted real XPBD simulated particle state summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_state: Option<GroomCardsPhysicsState>,
}

impl GroomCardsReceipt {
    pub fn validate(&self) -> Result<(), CharacterDocumentError> {
        if self.provenance != "strand_to_card_baker_derived" {
            return Err(groom_error(
                "card provenance must be strand_to_card_baker_derived",
            ));
        }
        if let Some(m) = self.card_melanin {
            if !m.is_finite() || !(0.0..=1.0).contains(&m) {
                return Err(groom_error("card_melanin must be finite in 0..=1"));
            }
        }
        if let Some(r) = self.card_redness {
            if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                return Err(groom_error("card_redness must be finite in 0..=1"));
            }
        }
        if let Some(p) = &self.physics_state {
            if p.solver.is_empty() || p.steps == 0 || p.state_sha256.len() != 64 {
                return Err(groom_error("invalid card physics_state"));
            }
        }
        for digest in [Some(self.geometry_sha256.as_str()), self.atlas_sha256.as_deref()] {
            if let Some(d) = digest {
                if d.len() != 64
                    || !d.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                {
                    return Err(groom_error("invalid card geometry/atlas sha256"));
                }
            }
        }
        Ok(())
    }
}

/// A validated receipt for one authored-groom sidecar pair.
///
/// It pins the relative portable paths, byte counts and SHA-256 digests of the
/// `pgbind` binding and `pgdraw` curve files, plus (for receipts created from
/// round 26 onward) the source GLB digest/size the sidecars were validated
/// against. It is produced only by validating the actual bytes against a
/// document's source through [`CharacterDocument::validated_authored_groom`]
/// (or by creating a document with an authored groom), and it is the payload
/// of `SuperPersonaCommand::SetCharacterAuthoredGroom`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroomReceipt {
    binding: Payload,
    curves: Payload,
    /// SHA-256 of the source GLB these sidecars were validated against.
    /// `None` only in legacy documents written before round 26.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_sha256: Option<String>,
    /// Byte length of the source GLB these sidecars were validated against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_bytes: Option<u64>,
    /// Round-43 authored groom render configuration (strand LOD subdivision
    /// + explicit authored-default cards/physics placeholders). Legacy
    /// receipts without this field deserialize to the defaults.
    #[serde(default)]
    render_config: GroomRenderConfig,
    /// Round-62 G5-2 persisted derived cards summary (None = no cards).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cards: Option<GroomCardsReceipt>,
    /// Round-82 opt-in persisted G5-4 contact-correction receipt. The authored
    /// GLB and groom sidecars are unchanged; when present the preview applies
    /// these offsets to sampled hair points/roots and cloth vertices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    contact_correction: Option<foreplay_persona::contact_correction::ContactCorrectionReceipt>,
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

    /// The validated authored-groom receipt attached to this document, if any.
    #[must_use]
    pub fn authored_groom(&self) -> Option<&GroomReceipt> {
        self.authored_groom.as_ref()
    }

    /// Validate sidecar paths against this document's source and folder and
    /// return the receipt without changing the document.
    ///
    /// Reads both sidecars (bounded by their byte limits), requires them to
    /// resolve under the document's own folder, verifies the source GLB's
    /// byte count and SHA-256 against this document's source receipt, and
    /// decodes the full `AuthoredGroom` with `AuthoredGroom::from_bytes` so the
    /// binding and curve packet are structurally tied to those exact source
    /// bytes. Any mismatch fails with [`CharacterDocumentError::Groom`] or
    /// [`CharacterDocumentError::SourceChanged`]. Nothing is written.
    pub fn validated_authored_groom(
        &self,
        document_file: &Path,
        binding: &Path,
        curves: &Path,
    ) -> Result<GroomReceipt, CharacterDocumentError> {
        self.validate_in_memory()?;
        let document_file = document_path(document_file)?;
        let base = document_file
            .parent()
            .ok_or(CharacterDocumentError::DocumentPath)?;
        let source = self.source_path(&document_file)?;
        GroomReceipt::new(
            base,
            &source,
            &self.source.sha256,
            self.source.bytes,
            binding,
            curves,
        )
    }

    /// Returns an in-memory snapshot with a replacement authored-groom
    /// receipt (`None` clears it).
    ///
    /// The receipt must validate structurally and its recorded source digest /
    /// byte count must match this document's source (legacy receipts without a
    /// recorded source binding skip that check). An identical receipt
    /// (including `None`) returns an unchanged snapshot; a change advances the
    /// embedded revision by one. No files are written and the GLB is not
    /// re-read here; build the receipt with
    /// [`Self::validated_authored_groom`] to verify the actual bytes.
    pub fn with_revised_authored_groom(
        &self,
        groom: Option<GroomReceipt>,
    ) -> Result<Self, CharacterDocumentError> {
        self.validate_in_memory()?;
        if let Some(groom) = &groom {
            groom.validate()?;
            groom.verify_source(&self.source)?;
        }
        let mut revised = self.clone();
        if revised.authored_groom == groom {
            return Ok(revised);
        }
        revised.revision = revised
            .revision
            .checked_add(1)
            .ok_or(CharacterDocumentError::Revision)?;
        revised.authored_groom = groom;
        Ok(revised)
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
        let receipt = Self {
            binding,
            curves,
            source_sha256: Some(expected_digest.to_owned()),
            source_bytes: Some(expected_bytes),
            render_config: GroomRenderConfig::default(),
            cards: None,
            contact_correction: None,
        };
        receipt.validate()?;
        Ok(receipt)
    }

    pub(super) fn validate(&self) -> Result<(), CharacterDocumentError> {
        self.binding.validate("pgbind", MAX_GROOM_BINDING_BYTES)?;
        self.curves.validate("pgdraw", MAX_GROOM_CURVE_BYTES)?;
        self.render_config.validate()?;
        if let Some(cards) = &self.cards {
            cards.validate()?;
        }
        if let Some(contact_correction) = &self.contact_correction {
            contact_correction.validate().map_err(groom_error)?;
        }
        match (&self.source_sha256, self.source_bytes) {
            (Some(sha256), Some(bytes)) => {
                if bytes == 0
                    || sha256.len() != 64
                    || !sha256
                        .bytes()
                        .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
                {
                    return Err(groom_error("invalid authored groom source binding"));
                }
            }
            (None, None) => {}
            _ => return Err(groom_error("incomplete authored groom source binding")),
        }
        Ok(())
    }

    pub(super) fn verify_source(
        &self,
        source: &CharacterSource,
    ) -> Result<(), CharacterDocumentError> {
        if let (Some(sha256), Some(bytes)) = (&self.source_sha256, self.source_bytes)
            && (sha256 != &source.sha256 || bytes != source.bytes)
        {
            return Err(CharacterDocumentError::SourceChanged);
        }
        Ok(())
    }

    /// Relative portable path of the `pgbind` binding sidecar.
    #[must_use]
    pub fn binding_relative_path(&self) -> &str {
        &self.binding.relative_path
    }

    /// Relative portable path of the `pgdraw` curve packet sidecar.
    #[must_use]
    pub fn curves_relative_path(&self) -> &str {
        &self.curves.relative_path
    }

    /// SHA-256 of the binding sidecar bytes.
    #[must_use]
    pub fn binding_sha256(&self) -> &str {
        &self.binding.sha256
    }

    /// SHA-256 of the curve packet sidecar bytes.
    #[must_use]
    pub fn curves_sha256(&self) -> &str {
        &self.curves.sha256
    }

    /// Byte length of the binding sidecar.
    #[must_use]
    pub fn binding_bytes(&self) -> u64 {
        self.binding.bytes
    }

    /// Byte length of the curve packet sidecar.
    #[must_use]
    pub fn curves_bytes(&self) -> u64 {
        self.curves.bytes
    }

    /// SHA-256 of the source GLB the sidecars were validated against, or
    /// `None` for a legacy receipt written before round 26.
    #[must_use]
    pub fn source_sha256(&self) -> Option<&str> {
        self.source_sha256.as_deref()
    }

    /// Byte length of the source GLB the sidecars were validated against, or
    /// `None` for a legacy receipt written before round 26.
    #[must_use]
    pub fn source_bytes(&self) -> Option<u64> {
        self.source_bytes
    }

    /// Round-43 persisted authored-groom render configuration (strand LOD
    /// subdivisions + explicit authored-default card/physics placeholders).
    #[must_use]
    pub fn render_config(&self) -> &GroomRenderConfig {
        &self.render_config
    }

    /// Return this receipt with a persisted render configuration (validated
    /// 1..=4 strand LOD subdivisions).
    pub fn with_render_config(
        mut self,
        config: GroomRenderConfig,
    ) -> Result<Self, CharacterDocumentError> {
        config.validate()?;
        self.render_config = config;
        self.validate()?;
        Ok(self)
    }

    /// Round-62 persisted derived-card receipt (None = no cards).
    #[must_use]
    pub fn cards(&self) -> Option<&GroomCardsReceipt> {
        self.cards.as_ref()
    }

    /// Return this receipt with a persisted derived-card summary.
    pub fn with_cards(
        mut self,
        cards: Option<GroomCardsReceipt>,
    ) -> Result<Self, CharacterDocumentError> {
        if let Some(cards) = &cards {
            cards.validate()?;
        }
        self.cards = cards;
        self.validate()?;
        Ok(self)
    }

    /// Round-82 opt-in persisted G5-4 contact-correction receipt.
    #[must_use]
    pub fn contact_correction(&self) -> Option<&foreplay_persona::contact_correction::ContactCorrectionReceipt> {
        self.contact_correction.as_ref()
    }

    /// Return this receipt with a persisted contact-correction receipt.
    pub fn with_contact_correction(
        mut self,
        contact_correction: Option<foreplay_persona::contact_correction::ContactCorrectionReceipt>,
    ) -> Result<Self, CharacterDocumentError> {
        if let Some(contact_correction) = &contact_correction {
            contact_correction.validate().map_err(groom_error)?;
        }
        self.contact_correction = contact_correction;
        self.validate()?;
        Ok(self)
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
