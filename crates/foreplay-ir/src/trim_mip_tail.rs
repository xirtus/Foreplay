// SPDX-License-Identifier: MPL-2.0
//! Versioned per-region trim-sheet mip-tail contract (additive to [`crate::trim_sheet`]).
//!
//! # Why this exists
//!
//! An atlas-resident bilinear sampler reads neighbouring texels. To sample a region
//! through mip level `M` without reading a neighbour, the packed atlas needs
//! `padding_px >= 2^(M+1)` of gutter on every side of that region (128 px for mip 6).
//! The MatSynth 12-region packed baseline has 0 px and is therefore not safe for an
//! atlas-resident mip sampler.
//!
//! A per-region **mip tail** is a different, explicit sampler contract: every level
//! is a standalone texture for exactly one region, filtered only from that region's
//! own texels (following the region's wrap bits). No level contains any other
//! region's pixels, so no cross-region read is possible and the atlas-gutter proof
//! obligation does not apply. This module makes that switch explicit and validated;
//! it does not alter [`TrimSheetSpec`] or any existing trim-sheet validation.
//!
//! # What the contract binds
//!
//! * the manifest names the [`TrimSheetSpec::asset_id`] it belongs to;
//! * every spec region appears exactly once, with the same base pixel rectangle and
//!   the same `wrap_u` / `wrap_v` bits;
//! * levels are contiguous `0..=max_mip_level`, with level 0 the full region size and
//!   every later dimension the floor-halved predecessor, never below 1;
//! * a wrapped axis must still have an even dimension at any level that is filtered
//!   again (the v1 box filter pairs two texels per axis);
//! * height ranges are finite, ordered, and nest inside the previous level's range;
//! * every channel artifact has a safe relative path, positive byte count and a
//!   lowercase 64-hex SHA-256; artifact paths are unique across the manifest.
//!
//! # Sampling declaration
//!
//! [`TrimMipTailSampling`] records the only v1 scope, [`TrimMipTailSamplingScope::RegionIsolated`].
//! Validation requires `separate_texture_per_region == true` and
//! `cross_region_gutter_proof_required == false`. A consumer must bind these chains
//! to a per-region sampler with the spec's wrap flags; they must not be uploaded as
//! an atlas-resident mip chain.
//!
//! This module is data-only: no file I/O and no hashing of file contents. A producer
//! or validator binary computes the SHA-256 values and re-reads the files.
//!
//! # Determinism
//!
//! Ordering is caller data: region order is validated against the spec by id and
//! artifact paths are ordered within each level. No unordered-collection iteration
//! influences any result or returned ordering.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::trim_sheet::{MAX_TRIM_SHEET_REGIONS, TrimSheetPixelRect, TrimSheetSpec};

/// Schema tag carried by [`TrimMipTailManifest::schema`].
pub const TRIM_MIP_TAIL_SCHEMA: &str = "foreplay.matsynth_trim_mip_tail";
/// Schema version serialized in [`TrimMipTailManifest::format_version`].
pub const TRIM_MIP_TAIL_FORMAT_VERSION: u32 = 1;
/// Upper bound on `max_mip_level` accepted by validation. Real trim regions need at
/// most a handful of levels; the cap keeps arithmetic and manifests bounded.
pub const TRIM_MIP_TAIL_MAX_MIP_LEVEL: u32 = 16;

const MAX_IDENTIFIER_BYTES: usize = 128;
const MAX_PATH_BYTES: usize = 512;
/// Absolute tolerance, in metres, for the height range nesting check. A box average
/// of values inside `[min, max]` stays inside that interval mathematically; the
/// tolerance only absorbs `f32` rounding.
const HEIGHT_RANGE_TOLERANCE_M: f32 = 1e-6;

/// One trim-sheet region's complete mip tail: the spec identity it mirrors plus
/// every level from 0 through the manifest's `max_mip_level`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimMipTailRegion {
    /// Matches [`crate::trim_sheet::TrimSheetRegion::id`]; unique within the manifest.
    pub region_id: String,
    /// Must equal the trim-sheet region's `pixel_rect` (the level 0 footprint).
    pub base_pixel_rect: TrimSheetPixelRect,
    /// Must equal the trim-sheet region's `wrap_u`.
    pub wrap_u: bool,
    /// Must equal the trim-sheet region's `wrap_v`.
    pub wrap_v: bool,
    /// Contiguous levels `0..=max_mip_level`, in ascending order.
    pub levels: Vec<TrimMipTailLevel>,
}

/// One level of one region's standalone mip chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimMipTailLevel {
    /// Zero-based level index; consecutive levels differ by one.
    pub level: u32,
    /// Width in texels: `max(1, base_width >> level)`.
    pub width: u32,
    /// Height in texels: `max(1, base_height >> level)`.
    pub height: u32,
    /// Minimum sampled metric height at this level (metres). Box-filtered in metres.
    pub height_min_m: f32,
    /// Maximum sampled metric height at this level (metres).
    pub height_max_m: f32,
    /// sRGB albedo, filtered in linear light then re-encoded.
    pub albedo: TrimMipTailArtifact,
    /// Tangent-space normal regenerated from the filtered metric height.
    pub normal_from_height: TrimMipTailArtifact,
    /// Box-filtered perceptual roughness.
    pub roughness: TrimMipTailArtifact,
    /// Box-filtered ambient occlusion.
    pub ao: TrimMipTailArtifact,
}

/// A content-addressed artifact reference, relative to the manifest's directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimMipTailArtifact {
    /// Forward-slash relative path with no `.`/`..`/empty segment and no backslash.
    pub path: String,
    /// File size in bytes; must be positive.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the file bytes (64 characters).
    pub sha256: String,
}

/// The sampler contract in force for every chain in the manifest.
///
/// The only v1 scope is [`TrimMipTailSamplingScope::RegionIsolated`]: each level is
/// its own texture and the sampler never reads another region, so the atlas-gutter
/// proof obligation is explicitly waived (and must be declared waived — claiming it
/// is still required is a validation error, not a silent pass).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimMipTailSampling {
    /// Must be [`TrimMipTailSamplingScope::RegionIsolated`].
    pub scope: TrimMipTailSamplingScope,
    /// Must be `true`: every level is a standalone per-region texture.
    pub separate_texture_per_region: bool,
    /// Must be `false`: the `2^(M+1)` atlas-gutter rule is not a proof obligation
    /// because no level can read a neighbouring region.
    pub cross_region_gutter_proof_required: bool,
}

/// How a trim-sheet mip tail may be sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimMipTailSamplingScope {
    /// Each level is a standalone texture for exactly one region. The sampler must
    /// use that region's wrap bits and must not be an atlas-resident sampler.
    RegionIsolated,
}

/// Versioned per-region mip-tail manifest for one [`TrimSheetSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimMipTailManifest {
    /// Must equal [`TRIM_MIP_TAIL_SCHEMA`].
    pub schema: String,
    /// Must equal [`TRIM_MIP_TAIL_FORMAT_VERSION`].
    pub format_version: u32,
    /// Must equal the trim sheet's `asset_id`.
    pub source_asset_id: String,
    /// Highest level every region carries; each region has `max_mip_level + 1` levels.
    pub max_mip_level: u32,
    /// The sampler contract; see [`TrimMipTailSampling`].
    pub sampling: TrimMipTailSampling,
    /// One entry per trim-sheet region (order is not significant; ids bind them).
    pub regions: Vec<TrimMipTailRegion>,
}

/// Typed failures from mip-tail manifest validation.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum TrimMipTailError {
    #[error("unsupported trim mip-tail format version {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },
    #[error("invalid trim mip-tail field {field}: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("invalid trim mip-tail region {region:?}: {reason}")]
    InvalidRegion { region: String, reason: String },
    #[error("invalid trim mip-tail level {region:?} mip {level}: {reason}")]
    InvalidLevel {
        region: String,
        level: u32,
        reason: String,
    },
    #[error("trim mip-tail region {0:?} appears more than once")]
    DuplicateRegion(String),
    #[error("trim mip-tail manifest is missing trim-sheet region {0:?}")]
    MissingRegion(String),
    #[error("trim mip-tail manifest references region {0:?} which is not in the trim sheet")]
    UnknownRegion(String),
    #[error("trim mip-tail manifest has {found} regions but the trim sheet has {expected}")]
    RegionCountMismatch { found: usize, expected: usize },
    #[error("trim-sheet spec is invalid for mip-tail validation: {0}")]
    InvalidTrimSheet(String),
}

/// Summary returned by a successful [`TrimMipTailManifest::validate_against_spec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimMipTailValidationReport {
    pub source_asset_id: String,
    pub max_mip_level: u32,
    pub sampling_scope: TrimMipTailSamplingScope,
    pub region_count: usize,
    pub level_count: usize,
    pub artifact_count: usize,
    pub total_artifact_bytes: u64,
    /// Always `false` for the v1 region-isolated scope: no atlas-gutter proof is owed.
    pub cross_region_gutter_proof_required: bool,
    /// Always 0 for the v1 region-isolated scope: no atlas-resident padding is used.
    pub atlas_gutter_required_px: u32,
    pub regions: Vec<TrimMipTailRegionReport>,
}

/// Per-region summary inside [`TrimMipTailValidationReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimMipTailRegionReport {
    pub region_id: String,
    pub base_width: u32,
    pub base_height: u32,
    pub final_width: u32,
    pub final_height: u32,
    pub level_count: usize,
}

/// Dimension of `level` under repeated floor halving, never below 1.
///
/// `trim_mip_tail_dimension(768, 0) == 768`, `(768, 6) == 12`, `(3, 1) == 1`.
pub const fn trim_mip_tail_dimension(base: u32, level: u32) -> u32 {
    if level >= 32 {
        1
    } else {
        let shifted = base >> level;
        if shifted == 0 { 1 } else { shifted }
    }
}

/// Padding in pixels per side that an atlas-resident bilinear sampler needs to
/// sample a region through `mip_level` without reading a neighbour:
/// `2^(mip_level + 1)`. `None` when the value does not fit in `u32`.
///
/// This is the rule the packed 12-region baseline fails (0 px gutter, 128 px
/// needed through mip 6). A region-isolated mip tail owes no such padding.
pub const fn trim_atlas_required_padding_px(mip_level: u32) -> Option<u32> {
    if mip_level >= 31 {
        None
    } else {
        Some(1u32 << (mip_level + 1))
    }
}

impl TrimMipTailManifest {
    /// Structural validation: schema/version, sampling declaration, region id and
    /// path rules, contiguous levels, floor-halving dimensions, wrap-axis parity,
    /// height-range nesting and artifact digest shape.
    ///
    /// Requires at least one region and at most [`MAX_TRIM_SHEET_REGIONS`]. This
    /// method does not read a [`TrimSheetSpec`]; call
    /// [`Self::validate_against_spec`] to bind ids, rectangles and wrap bits.
    pub fn validate_structure(&self) -> Result<(), TrimMipTailError> {
        if self.schema != TRIM_MIP_TAIL_SCHEMA {
            return Err(TrimMipTailError::InvalidField {
                field: "schema",
                reason: format!("expected {TRIM_MIP_TAIL_SCHEMA:?}, found {:?}", self.schema),
            });
        }
        if self.format_version != TRIM_MIP_TAIL_FORMAT_VERSION {
            return Err(TrimMipTailError::UnsupportedVersion {
                found: self.format_version,
                expected: TRIM_MIP_TAIL_FORMAT_VERSION,
            });
        }
        if let Some(reason) = identifier_problem(&self.source_asset_id) {
            return Err(TrimMipTailError::InvalidField {
                field: "source_asset_id",
                reason,
            });
        }
        if self.max_mip_level > TRIM_MIP_TAIL_MAX_MIP_LEVEL {
            return Err(TrimMipTailError::InvalidField {
                field: "max_mip_level",
                reason: format!(
                    "must be at most {TRIM_MIP_TAIL_MAX_MIP_LEVEL}, found {}",
                    self.max_mip_level
                ),
            });
        }
        if self.sampling.scope != TrimMipTailSamplingScope::RegionIsolated {
            // Unreachable while the enum has one variant, kept as a contract guard.
            return Err(TrimMipTailError::InvalidField {
                field: "sampling.scope",
                reason: "v1 only supports region_isolated".into(),
            });
        }
        if !self.sampling.separate_texture_per_region {
            return Err(TrimMipTailError::InvalidField {
                field: "sampling.separate_texture_per_region",
                reason: "a mip tail requires a separate texture per region".into(),
            });
        }
        if self.sampling.cross_region_gutter_proof_required {
            return Err(TrimMipTailError::InvalidField {
                field: "sampling.cross_region_gutter_proof_required",
                reason: "region-isolated mip tails owe no cross-region gutter proof; refusing a manifest that claims otherwise".into(),
            });
        }
        if self.regions.is_empty() {
            return Err(TrimMipTailError::InvalidField {
                field: "regions",
                reason: "a mip-tail manifest requires at least one region".into(),
            });
        }
        if self.regions.len() > MAX_TRIM_SHEET_REGIONS {
            return Err(TrimMipTailError::InvalidField {
                field: "regions",
                reason: format!(
                    "at most {MAX_TRIM_SHEET_REGIONS} regions are supported, found {}",
                    self.regions.len()
                ),
            });
        }

        let expected_levels =
            self.max_mip_level
                .checked_add(1)
                .ok_or_else(|| TrimMipTailError::InvalidField {
                    field: "max_mip_level",
                    reason: "level count overflows u32".into(),
                })? as usize;

        let mut region_ids: BTreeSet<&str> = BTreeSet::new();
        let mut artifact_paths: BTreeSet<&str> = BTreeSet::new();

        for region in &self.regions {
            let region_fail = |reason: String| TrimMipTailError::InvalidRegion {
                region: region.region_id.clone(),
                reason,
            };
            if let Some(reason) = identifier_problem(&region.region_id) {
                return Err(region_fail(format!("region_id {reason}")));
            }
            if !region_ids.insert(region.region_id.as_str()) {
                return Err(TrimMipTailError::DuplicateRegion(region.region_id.clone()));
            }
            let rect = &region.base_pixel_rect;
            if rect.width == 0 || rect.height == 0 {
                return Err(region_fail(format!(
                    "base_pixel_rect {rect:?} has zero area"
                )));
            }
            if region.levels.len() != expected_levels {
                return Err(region_fail(format!(
                    "expected {expected_levels} levels for max_mip_level {}, found {}",
                    self.max_mip_level,
                    region.levels.len()
                )));
            }

            let mut previous_range: Option<(f32, f32)> = None;
            for (index, level) in region.levels.iter().enumerate() {
                let level_index = index as u32;
                let level_fail = |reason: String| TrimMipTailError::InvalidLevel {
                    region: region.region_id.clone(),
                    level: level_index,
                    reason,
                };
                if level.level != level_index {
                    return Err(level_fail(format!(
                        "level index {} is out of order (expected {level_index})",
                        level.level
                    )));
                }

                let expected_width = trim_mip_tail_dimension(rect.width, level_index);
                let expected_height = trim_mip_tail_dimension(rect.height, level_index);
                if level.width != expected_width || level.height != expected_height {
                    return Err(level_fail(format!(
                        "dimensions {}x{} do not follow floor halving from {}x{} \
                         (expected {expected_width}x{expected_height} at level {level_index})",
                        level.width, level.height, rect.width, rect.height
                    )));
                }
                if level.width == 0 || level.height == 0 {
                    return Err(level_fail(format!(
                        "dimensions {}x{} must be positive",
                        level.width, level.height
                    )));
                }

                let filtered_again = index + 1 < region.levels.len();
                if filtered_again && region.wrap_u && level.width % 2 != 0 {
                    return Err(level_fail(format!(
                        "wrap_u requires an even width at a level that is filtered again \
                         (level {level_index} width is {})",
                        level.width
                    )));
                }
                if filtered_again && region.wrap_v && level.height % 2 != 0 {
                    return Err(level_fail(format!(
                        "wrap_v requires an even height at a level that is filtered again \
                         (level {level_index} height is {})",
                        level.height
                    )));
                }

                if !level.height_min_m.is_finite() || !level.height_max_m.is_finite() {
                    return Err(level_fail(format!(
                        "height range [{}, {}] must be finite",
                        level.height_min_m, level.height_max_m
                    )));
                }
                if level.height_min_m > level.height_max_m {
                    return Err(level_fail(format!(
                        "height range min {} is above max {}",
                        level.height_min_m, level.height_max_m
                    )));
                }
                if let Some((previous_min, previous_max)) = previous_range {
                    if level.height_min_m < previous_min - HEIGHT_RANGE_TOLERANCE_M
                        || level.height_max_m > previous_max + HEIGHT_RANGE_TOLERANCE_M
                    {
                        return Err(level_fail(format!(
                            "height range [{}, {}] does not nest inside the previous level's \
                             [{previous_min}, {previous_max}]",
                            level.height_min_m, level.height_max_m
                        )));
                    }
                }
                previous_range = Some((level.height_min_m, level.height_max_m));

                for (channel, artifact) in [
                    ("albedo", &level.albedo),
                    ("normal_from_height", &level.normal_from_height),
                    ("roughness", &level.roughness),
                    ("ao", &level.ao),
                ] {
                    validate_artifact(artifact)
                        .map_err(|reason| level_fail(format!("{channel} artifact: {reason}")))?;
                    if !artifact_paths.insert(artifact.path.as_str()) {
                        return Err(level_fail(format!(
                            "artifact path {:?} is used more than once",
                            artifact.path
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate the manifest against the trim-sheet spec it claims to describe.
    ///
    /// On success returns a summary report that states the sampling scope and
    /// that no cross-region gutter proof is required. The spec itself must pass
    /// [`TrimSheetSpec::validate`].
    pub fn validate_against_spec(
        &self,
        spec: &TrimSheetSpec,
    ) -> Result<TrimMipTailValidationReport, TrimMipTailError> {
        spec.validate()
            .map_err(|error| TrimMipTailError::InvalidTrimSheet(error.to_string()))?;
        self.validate_structure()?;

        if self.source_asset_id != spec.asset_id {
            return Err(TrimMipTailError::InvalidField {
                field: "source_asset_id",
                reason: format!(
                    "manifest is for {:?} but the trim sheet is {:?}",
                    self.source_asset_id, spec.asset_id
                ),
            });
        }
        if self.regions.len() != spec.regions.len() {
            return Err(TrimMipTailError::RegionCountMismatch {
                found: self.regions.len(),
                expected: spec.regions.len(),
            });
        }

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for region in &self.regions {
            let Some(spec_region) = spec
                .regions
                .iter()
                .find(|candidate| candidate.id == region.region_id)
            else {
                return Err(TrimMipTailError::UnknownRegion(region.region_id.clone()));
            };
            if !seen.insert(region.region_id.as_str()) {
                return Err(TrimMipTailError::DuplicateRegion(region.region_id.clone()));
            }
            if region.base_pixel_rect != spec_region.pixel_rect {
                return Err(TrimMipTailError::InvalidRegion {
                    region: region.region_id.clone(),
                    reason: format!(
                        "base_pixel_rect {:?} does not equal the trim-sheet pixel_rect {:?}",
                        region.base_pixel_rect, spec_region.pixel_rect
                    ),
                });
            }
            if region.wrap_u != spec_region.wrap_u || region.wrap_v != spec_region.wrap_v {
                return Err(TrimMipTailError::InvalidRegion {
                    region: region.region_id.clone(),
                    reason: format!(
                        "wrap bits (u={}, v={}) do not equal the trim-sheet wrap bits \
                         (u={}, v={})",
                        region.wrap_u, region.wrap_v, spec_region.wrap_u, spec_region.wrap_v
                    ),
                });
            }
        }
        for spec_region in &spec.regions {
            if !seen.contains(spec_region.id.as_str()) {
                return Err(TrimMipTailError::MissingRegion(spec_region.id.clone()));
            }
        }

        Ok(self.report())
    }

    fn report(&self) -> TrimMipTailValidationReport {
        let mut level_count = 0usize;
        let mut artifact_count = 0usize;
        let mut total_artifact_bytes = 0u64;
        let mut regions = Vec::with_capacity(self.regions.len());
        for region in &self.regions {
            level_count += region.levels.len();
            for level in &region.levels {
                artifact_count += 4;
                total_artifact_bytes += level.albedo.bytes
                    + level.normal_from_height.bytes
                    + level.roughness.bytes
                    + level.ao.bytes;
            }
            let first = region.levels.first();
            let last = region.levels.last();
            regions.push(TrimMipTailRegionReport {
                region_id: region.region_id.clone(),
                base_width: first.map_or(0, |level| level.width),
                base_height: first.map_or(0, |level| level.height),
                final_width: last.map_or(0, |level| level.width),
                final_height: last.map_or(0, |level| level.height),
                level_count: region.levels.len(),
            });
        }
        TrimMipTailValidationReport {
            source_asset_id: self.source_asset_id.clone(),
            max_mip_level: self.max_mip_level,
            sampling_scope: self.sampling.scope,
            region_count: self.regions.len(),
            level_count,
            artifact_count,
            total_artifact_bytes,
            cross_region_gutter_proof_required: self.sampling.cross_region_gutter_proof_required,
            atlas_gutter_required_px: 0,
            regions,
        }
    }
}

fn identifier_problem(value: &str) -> Option<String> {
    if value.is_empty() {
        Some("must not be empty".to_owned())
    } else if value.len() > MAX_IDENTIFIER_BYTES {
        Some(format!("must be at most {MAX_IDENTIFIER_BYTES} bytes"))
    } else if value.chars().any(char::is_control) {
        Some("must not contain control characters".to_owned())
    } else {
        None
    }
}

/// Validate one artifact reference without touching the filesystem.
fn validate_artifact(artifact: &TrimMipTailArtifact) -> Result<(), String> {
    validate_relative_path(&artifact.path)?;
    if artifact.bytes == 0 {
        return Err("bytes must be positive".into());
    }
    if artifact.sha256.len() != 64 {
        return Err(format!(
            "sha256 must be 64 lowercase hex characters, found {} characters",
            artifact.sha256.len()
        ));
    }
    if !artifact
        .sha256
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!(
            "sha256 {:?} must be lowercase hex",
            artifact.sha256
        ));
    }
    Ok(())
}

/// A manifest-relative artifact path must be portable and cannot escape the
/// manifest's directory: forward slashes only, no absolute root, no empty, `.` or
/// `..` segments, no control characters.
fn validate_relative_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("path must not be empty".into());
    }
    if path.len() > MAX_PATH_BYTES {
        return Err(format!("path must be at most {MAX_PATH_BYTES} bytes"));
    }
    if path.chars().any(char::is_control) {
        return Err("path must not contain control characters".into());
    }
    if path.contains('\\') {
        return Err("path must use forward slashes".into());
    }
    if path.starts_with('/') {
        return Err(format!("path {path:?} must be relative"));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "path {path:?} must not contain empty, '.' or '..' segments"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trim_sheet::{
        TRIM_SHEET_FORMAT_VERSION, TrimSheetPhysicalRect, TrimSheetRect, TrimSheetRegion,
    };

    fn artifact(region: &str, level: u32, channel: &str) -> TrimMipTailArtifact {
        TrimMipTailArtifact {
            path: format!("mips/{region}/mip_{level}_{channel}.png"),
            bytes: 100 + u64::from(level),
            // Any lowercase 64-hex digest; structure validation does not hash files.
            sha256: "0123456789abcdef".repeat(4),
        }
    }

    fn spec_fixture() -> TrimSheetSpec {
        // 16x16 atlas at 16 px/m. `a` is 8x4 and `b` is 8x8; neither overlaps.
        TrimSheetSpec {
            format_version: TRIM_SHEET_FORMAT_VERSION,
            asset_id: "trim.fixture.miptail".into(),
            source_revision: None,
            pixel_width: 16,
            pixel_height: 16,
            physical_width_m: 1.0,
            physical_height_m: 1.0,
            target_px_per_m: Some(16.0),
            udim: None,
            regions: vec![
                TrimSheetRegion {
                    id: "a".into(),
                    pixel_rect: TrimSheetRect::new(0, 0, 8, 4),
                    physical_rect: TrimSheetPhysicalRect::new(0.0, 0.0, 0.5, 0.25),
                    wrap_u: true,
                    wrap_v: false,
                    material_recipe: "brick".into(),
                    seed: 1,
                    cap_policy: None,
                    orientation: Default::default(),
                },
                TrimSheetRegion {
                    id: "b".into(),
                    pixel_rect: TrimSheetRect::new(0, 4, 8, 8),
                    physical_rect: TrimSheetPhysicalRect::new(0.0, 0.25, 0.5, 0.5),
                    wrap_u: true,
                    wrap_v: false,
                    material_recipe: "stone".into(),
                    seed: 2,
                    cap_policy: None,
                    orientation: Default::default(),
                },
            ],
        }
    }

    fn region_fixture(id: &str, rect: TrimSheetPixelRect, max_mip: u32) -> TrimMipTailRegion {
        let mut levels = Vec::new();
        for level in 0..=max_mip {
            let width = trim_mip_tail_dimension(rect.width, level);
            let height = trim_mip_tail_dimension(rect.height, level);
            let height_min_m = -0.01 + 0.001 * level as f32;
            let height_max_m = 0.05 - 0.001 * level as f32;
            levels.push(TrimMipTailLevel {
                level,
                width,
                height,
                height_min_m,
                height_max_m,
                albedo: artifact(id, level, "albedo"),
                normal_from_height: artifact(id, level, "normal_from_height"),
                roughness: artifact(id, level, "roughness"),
                ao: artifact(id, level, "ao"),
            });
        }
        TrimMipTailRegion {
            region_id: id.into(),
            base_pixel_rect: rect,
            wrap_u: true,
            wrap_v: false,
            levels,
        }
    }

    fn manifest_fixture() -> TrimMipTailManifest {
        let spec = spec_fixture();
        let max_mip = 3;
        let regions = spec
            .regions
            .iter()
            .map(|region| region_fixture(&region.id, region.pixel_rect, max_mip))
            .collect();
        TrimMipTailManifest {
            schema: TRIM_MIP_TAIL_SCHEMA.into(),
            format_version: TRIM_MIP_TAIL_FORMAT_VERSION,
            source_asset_id: spec.asset_id.clone(),
            max_mip_level: max_mip,
            sampling: TrimMipTailSampling {
                scope: TrimMipTailSamplingScope::RegionIsolated,
                separate_texture_per_region: true,
                cross_region_gutter_proof_required: false,
            },
            regions,
        }
    }

    #[test]
    fn valid_manifest_validates_and_declares_no_gutter_obligation() {
        let spec = spec_fixture();
        let manifest = manifest_fixture();
        manifest.validate_structure().unwrap();
        let report = manifest.validate_against_spec(&spec).unwrap();
        assert_eq!(report.region_count, 2);
        assert_eq!(report.level_count, 8);
        assert_eq!(report.artifact_count, 32);
        assert_eq!(report.max_mip_level, 3);
        assert!(!report.cross_region_gutter_proof_required);
        assert_eq!(report.atlas_gutter_required_px, 0);
        assert_eq!(
            report.sampling_scope,
            TrimMipTailSamplingScope::RegionIsolated
        );
        assert_eq!(report.regions[0].base_width, 8);
        assert_eq!(report.regions[0].base_height, 4);
        assert_eq!(report.regions[0].final_width, 1);
        assert_eq!(report.regions[0].final_height, 1);
        assert_eq!(report.regions[1].base_height, 8);
        assert_eq!(report.regions[1].final_height, 1);
    }

    #[test]
    fn dimension_helper_is_floor_halving_never_below_one() {
        assert_eq!(trim_mip_tail_dimension(768, 0), 768);
        assert_eq!(trim_mip_tail_dimension(768, 1), 384);
        assert_eq!(trim_mip_tail_dimension(768, 6), 12);
        assert_eq!(trim_mip_tail_dimension(384, 6), 6);
        assert_eq!(trim_mip_tail_dimension(3, 1), 1);
        assert_eq!(trim_mip_tail_dimension(2, 1), 1);
        assert_eq!(trim_mip_tail_dimension(1, 9), 1);
        assert_eq!(trim_mip_tail_dimension(u32::MAX, 32), 1);
        // Repeated floor halving equals the single shift for every step.
        let mut repeated = 1536;
        for level in 0..=9 {
            assert_eq!(trim_mip_tail_dimension(1536, level), repeated.max(1));
            repeated = (repeated / 2).max(1);
        }
        assert_eq!(trim_atlas_required_padding_px(0), Some(2));
        assert_eq!(trim_atlas_required_padding_px(6), Some(128));
        assert_eq!(trim_atlas_required_padding_px(30), Some(1 << 31));
        assert_eq!(trim_atlas_required_padding_px(31), None);
    }

    #[test]
    fn rejects_wrong_dimension_halving() {
        let spec = spec_fixture();
        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[2].width += 1;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(
            matches!(error, TrimMipTailError::InvalidLevel { .. }),
            "unexpected error: {error}"
        );
        assert!(error.to_string().contains("floor halving"), "{error}");
    }

    #[test]
    fn rejects_region_level_and_wrap_mismatches() {
        let spec = spec_fixture();

        let mut manifest = manifest_fixture();
        manifest.regions.pop();
        assert_eq!(
            manifest.validate_against_spec(&spec).unwrap_err(),
            TrimMipTailError::RegionCountMismatch {
                found: 1,
                expected: 2
            }
        );

        let mut manifest = manifest_fixture();
        manifest.regions[1].region_id = "ghost".into();
        assert_eq!(
            manifest.validate_against_spec(&spec).unwrap_err(),
            TrimMipTailError::UnknownRegion("ghost".into())
        );

        let mut manifest = manifest_fixture();
        manifest.regions[1].wrap_v = true;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("wrap bits"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.regions[0].base_pixel_rect.x = 1;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("pixel_rect"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels.pop();
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("levels"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[1].level = 4;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("out of order"), "{error}");
    }

    #[test]
    fn rejects_duplicate_regions_and_duplicate_artifact_paths() {
        let mut manifest = manifest_fixture();
        manifest.regions[1].region_id = "a".into();
        assert_eq!(
            manifest.validate_structure().unwrap_err(),
            TrimMipTailError::DuplicateRegion("a".into())
        );

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[1].albedo.path =
            manifest.regions[0].levels[0].albedo.path.clone();
        let error = manifest.validate_structure().unwrap_err();
        assert!(error.to_string().contains("used more than once"), "{error}");
    }

    #[test]
    fn rejects_bad_height_ranges() {
        let spec = spec_fixture();

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[2].height_min_m =
            manifest.regions[0].levels[1].height_min_m - 0.001;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("does not nest"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[0].height_max_m =
            manifest.regions[0].levels[0].height_min_m - 1.0;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("above max"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[0].height_min_m = f32::NAN;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("finite"), "{error}");
    }

    #[test]
    fn rejects_unsafe_paths_and_bad_digests() {
        let spec = spec_fixture();
        for path in [
            "",
            "/abs/mip.png",
            "../escape.png",
            "mips/../../escape.png",
            "mips//mip.png",
            "mips/./mip.png",
            "mips\\mip.png",
            "mips/\u{0007}mip.png",
        ] {
            let mut manifest = manifest_fixture();
            manifest.regions[0].levels[0].albedo.path = path.into();
            let error = manifest.validate_against_spec(&spec).unwrap_err();
            assert!(
                error.to_string().contains("albedo artifact"),
                "path {path:?} produced {error}"
            );
        }

        for digest in [
            String::new(),
            "abc".into(),
            "A".repeat(64),
            "g".repeat(64),
            "0".repeat(63),
        ] {
            let mut manifest = manifest_fixture();
            manifest.regions[0].levels[0].albedo.sha256 = digest;
            let error = manifest.validate_against_spec(&spec).unwrap_err();
            assert!(error.to_string().contains("sha256"), "{error}");
        }

        let mut manifest = manifest_fixture();
        manifest.regions[0].levels[0].albedo.bytes = 0;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("bytes"), "{error}");
    }

    #[test]
    fn rejects_sampling_declaration_that_claims_a_gutter_obligation() {
        let spec = spec_fixture();

        let mut manifest = manifest_fixture();
        manifest.sampling.cross_region_gutter_proof_required = true;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cross_region_gutter_proof_required"),
            "{error}"
        );

        let mut manifest = manifest_fixture();
        manifest.sampling.separate_texture_per_region = false;
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(
            error.to_string().contains("separate_texture_per_region"),
            "{error}"
        );
    }

    #[test]
    fn rejects_wrapped_odd_dimensions_that_are_filtered_again() {
        let mut spec = spec_fixture();
        spec.regions[0].pixel_rect.width = 6;
        spec.regions[0].pixel_rect.height = 4;
        spec.regions[0].physical_rect.width = 0.375;
        spec.regions[0].physical_rect.height = 0.25;
        let mut manifest = manifest_fixture();
        manifest.source_asset_id = spec.asset_id.clone();
        manifest.max_mip_level = 2;
        let mut region = region_fixture("a", spec.regions[0].pixel_rect, 2);
        region.levels[0].albedo.path = "mips/a/mip_0_albedo.png".into();
        region.wrap_u = true;
        manifest.regions[0] = region;
        manifest.regions[1] = region_fixture("b", spec.regions[1].pixel_rect, 2);
        // 6 -> 3 (level 1, odd width, filtered again with wrap_u) must be rejected.
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("even width"), "{error}");

        // Without wrap on that axis the same floor-halved chain is acceptable.
        spec.regions[0].wrap_u = false;
        manifest.regions[0].wrap_u = false;
        manifest.validate_against_spec(&spec).unwrap();
    }

    #[test]
    fn rejects_wrong_schema_version_and_asset_binding() {
        let spec = spec_fixture();
        let mut manifest = manifest_fixture();
        manifest.schema = "other".into();
        assert!(manifest.validate_structure().is_err());

        let mut manifest = manifest_fixture();
        manifest.format_version = 99;
        assert_eq!(
            manifest.validate_structure().unwrap_err(),
            TrimMipTailError::UnsupportedVersion {
                found: 99,
                expected: TRIM_MIP_TAIL_FORMAT_VERSION
            }
        );

        let mut manifest = manifest_fixture();
        manifest.source_asset_id = "trim.other".into();
        let error = manifest.validate_against_spec(&spec).unwrap_err();
        assert!(error.to_string().contains("source_asset_id"), "{error}");

        let mut manifest = manifest_fixture();
        manifest.max_mip_level = TRIM_MIP_TAIL_MAX_MIP_LEVEL + 1;
        assert!(manifest.validate_structure().is_err());
    }

    #[test]
    fn manifest_roundtrips_through_json() {
        let manifest = manifest_fixture();
        let json = serde_json::to_string_pretty(&manifest).unwrap();
        let parsed: TrimMipTailManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, manifest);
        let report = parsed.validate_against_spec(&spec_fixture()).unwrap();
        let report_json = serde_json::to_value(&report).unwrap();
        assert_eq!(report_json["cross_region_gutter_proof_required"], false);
        assert_eq!(report_json["atlas_gutter_required_px"], 0);
    }
}
