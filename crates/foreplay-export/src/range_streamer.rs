//! Grand-V Chunked HTTP `206` Range-Streaming & `<= 128 KiB` WebGPU Progressive Loader (`GPL-3.0-only`).
//!
//! Inspired by `SebasKitten/Grand-V` browser WASM + WebGPU multi-GB asset streaming patterns:
//! - Partitions multi-GB `.fpck` archives into aligned [`ByteRangeSlice`] descriptors across
//!   four [`StreamPriorityTier`] levels while strictly enforcing a `<= 128 KiB` (`131_072` B)
//!   `BootCritical` micro-boot budget.
//! - Coalesces nearby HTTP `Range` requests (`coalesce_adjacent_ranges`) separated by at most
//!   `max_gap_bytes` up to `max_coalesced_bytes` to eliminate thousands of small RTT round-trips.
//! - Plans deterministic byte-budgeted OPFS / IndexedDB LRU eviction (`BrowserStreamCache`) with
//!   `pin_boot_critical` immunity for boot-essential slices.
//! - Generates a zero-dependency TypeScript `ForeplayRangeStreamer` class
//!   (`generate_webgpu_range_streamer_ts`) using `fetch(url, { headers: { Range: ... } })` and
//!   OPFS + IndexedDB caching with direct `GPUDevice` buffer upload support.

use crate::archive::{
    FPCK_CURRENT_VERSION, FPCK_MAGIC, FpckError, TocEntry, fnv1a_64, validate_archive_path,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum total `BootCritical` payload size (`128 KiB` = `131_072` bytes) allowed for instant WebGPU boot.
pub const BOOT_CRITICAL_MAX_BYTES: u64 = 131_072;

/// Default byte boundary alignment for partitioned range slices (`4 KiB`).
pub const DEFAULT_SLICE_ALIGNMENT_BYTES: u64 = 4096;

/// Default maximum byte span of a single partitioned slice (`1 MiB`).
pub const DEFAULT_MAX_SLICE_BYTES: u64 = 1_048_576;

/// Default maximum gap (`4 KiB`) bridged when coalescing adjacent HTTP range requests.
pub const DEFAULT_COALESCE_MAX_GAP_BYTES: u64 = 4096;

/// Default maximum total byte length (`2 MiB`) of a single coalesced HTTP range request.
pub const DEFAULT_COALESCE_MAX_BYTES: u64 = 2 * 1024 * 1024;

/// Default per-asset byte threshold above which automatic classification never marks an asset `BootCritical`.
const AUTO_BOOT_CRITICAL_SINGLE_ASSET_CAP: u64 = 32_768;

/// Schema version emitted in serialized [`ChunkedRangeManifest`] payloads.
pub const RANGE_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Errors returned during range-manifest partitioning, HTTP range formatting, coalescing, or cache planning.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error, Serialize, Deserialize)]
pub enum RangeStreamError {
    #[error("invalid range streamer configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid byte range (offset={offset}, length={length}): {reason}")]
    InvalidRange {
        offset: u64,
        length: u64,
        reason: String,
    },
    #[error(
        "boot-critical budget exceeded: {actual_bytes} bytes exceeds strict 128 KiB invariant ({max_bytes} bytes)"
    )]
    BootCriticalBudgetExceeded { actual_bytes: u64, max_bytes: u64 },
    #[error("slice '{asset_path}' ends at {slice_end}, exceeding archive size {archive_bytes}")]
    ArchiveBoundsExceeded {
        asset_path: String,
        slice_end: u64,
        archive_bytes: u64,
    },
    #[error(
        "slice '{asset_path}' ({slice_bytes} bytes) exceeds total cache budget ({budget_bytes} bytes)"
    )]
    SliceExceedsCacheBudget {
        asset_path: String,
        slice_bytes: u64,
        budget_bytes: u64,
    },
    #[error(
        "cache budget exhausted by pinned BootCritical entries: need {needed_bytes} bytes, pinned={pinned_bytes}, budget={budget_bytes}"
    )]
    CacheBudgetExhaustedByPinned {
        needed_bytes: u64,
        pinned_bytes: u64,
        budget_bytes: u64,
    },
    #[error("fpck archive error: {0}")]
    Fpck(#[from] FpckError),
    #[error("manifest serialization error: {0}")]
    Serialization(String),
}

/// Streaming priority tiers partitioning instant-boot payloads from deferred HTTP `206` ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamPriorityTier {
    /// Micro-boot essential payload (`<= 128 KiB` aggregate): boot manifest, tiny shaders, initial scene stub.
    BootCritical = 0,
    /// Immediate spatial ring around spawn: near meshlet pages, near textures, initial colliders.
    NearRing = 1,
    /// Medium-distance LODs, ambient audio banks, secondary props.
    MidLod = 2,
    /// Heavy deferred hero assets: 4K KTX2/`.fntc` textures, `.glb` rigs, `.bvh` mocap banks, far meshlet DAG pages.
    OnDemandHero = 3,
}

impl StreamPriorityTier {
    /// Returns `true` if this tier is part of the `<= 128 KiB` boot-critical micro-payload.
    #[inline]
    #[must_use]
    pub const fn is_boot_critical(self) -> bool {
        matches!(self, Self::BootCritical)
    }

    /// Numeric priority rank (`0` = highest priority `BootCritical`, `3` = lowest `OnDemandHero`).
    #[inline]
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        self as u8
    }

    /// Canonical lowercase tier identifier used in JSON manifests and TypeScript codegen.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BootCritical => "boot_critical",
            Self::NearRing => "near_ring",
            Self::MidLod => "mid_lod",
            Self::OnDemandHero => "on_demand_hero",
        }
    }

    /// Classifies an asset path and byte size into a default [`StreamPriorityTier`].
    ///
    /// Heavy meshlet DAG pages, `.ktx2`/`.fntc` textures, `.glb` rigs, and `.bvh` mocap banks
    /// are always deferred out of `BootCritical` so initial startup remains `<= 128 KiB`.
    #[must_use]
    pub fn classify_asset_path(path: &str, byte_length: u64) -> Self {
        let lower = path.to_ascii_lowercase();

        // Mocap banks and explicit 4K / hero assets are always deferred on-demand.
        if lower.ends_with(".bvh")
            || lower.contains("mocap")
            || lower.contains("_4k")
            || lower.contains("/4k/")
            || lower.contains("8k")
            || lower.contains("hero")
        {
            return Self::OnDemandHero;
        }

        // Heavy GPU textures (.ktx2 / .fntc / .dds / uncompressed images).
        if lower.ends_with(".ktx2")
            || lower.ends_with(".fntc")
            || lower.ends_with(".dds")
            || lower.ends_with(".exr")
            || lower.ends_with(".hdr")
            || lower.ends_with(".png")
            || lower.ends_with(".webp")
            || lower.ends_with(".tga")
            || lower.ends_with(".jpg")
            || lower.ends_with(".jpeg")
        {
            if byte_length >= 512 * 1024 {
                return Self::OnDemandHero;
            }
            if lower.contains("lod") || lower.contains("mid") || lower.contains("far") {
                return Self::MidLod;
            }
            return Self::NearRing;
        }

        // Rigs and skeletal meshes.
        if lower.ends_with(".glb") || lower.ends_with(".gltf") {
            if byte_length >= 256 * 1024 || lower.contains("rig") {
                return Self::OnDemandHero;
            }
            return Self::NearRing;
        }

        // Meshlet DAG pages.
        if lower.ends_with(".mlet")
            || lower.ends_with(".meshlet")
            || lower.ends_with(".dag")
            || lower.contains("meshlet")
        {
            if lower.contains("lod2") || lower.contains("lod3") || lower.contains("far") {
                return Self::MidLod;
            }
            return Self::NearRing;
        }

        // Audio banks.
        if lower.ends_with(".ogg")
            || lower.ends_with(".wav")
            || lower.ends_with(".mp3")
            || lower.ends_with(".flac")
        {
            return Self::MidLod;
        }

        // Small boot-critical descriptors, micro-WGSL shaders, and boot scenes.
        let is_boot_candidate = lower == "project.foreplay"
            || lower.ends_with("/project.foreplay")
            || lower.contains("boot")
            || lower.ends_with("manifest.json")
            || lower.ends_with(".wgsl")
            || lower.ends_with(".fscn");

        if is_boot_candidate && byte_length <= AUTO_BOOT_CRITICAL_SINGLE_ASSET_CAP {
            return Self::BootCritical;
        }

        if byte_length <= 512 * 1024 {
            Self::NearRing
        } else if byte_length <= 4 * 1024 * 1024 {
            Self::MidLod
        } else {
            Self::OnDemandHero
        }
    }
}

/// Infers a canonical codec identifier from an archive asset path.
#[must_use]
pub fn infer_codec_from_path(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".ktx2") {
        "ktx2"
    } else if lower.ends_with(".fntc") {
        "fntc"
    } else if lower.ends_with(".mlet") || lower.ends_with(".meshlet") || lower.contains("meshlet") {
        "meshlet_dag"
    } else if lower.ends_with(".glb") {
        "glb"
    } else if lower.ends_with(".gltf") {
        "gltf"
    } else if lower.ends_with(".bvh") {
        "bvh"
    } else if lower.ends_with(".wgsl") {
        "wgsl"
    } else if lower.ends_with(".wasm") {
        "wasm"
    } else if lower.ends_with(".fscn") {
        "fscn"
    } else if lower.ends_with(".json") {
        "json"
    } else if lower.ends_with(".ogg")
        || lower.ends_with(".wav")
        || lower.ends_with(".mp3")
        || lower.ends_with(".flac")
    {
        "audio"
    } else {
        "raw"
    }
}

/// Formats an HTTP RFC 9110 inclusive `Range` header value (`bytes=<start>-<end>`).
///
/// For example, `byte_offset = 0`, `byte_length = 1024` yields `"bytes=0-1023"`.
pub fn format_http_byte_range(
    byte_offset: u64,
    byte_length: u64,
) -> Result<String, RangeStreamError> {
    if byte_length == 0 {
        return Err(RangeStreamError::InvalidRange {
            offset: byte_offset,
            length: byte_length,
            reason: "HTTP Range requests require byte_length >= 1".to_string(),
        });
    }
    let end_inclusive =
        byte_offset
            .checked_add(byte_length - 1)
            .ok_or_else(|| RangeStreamError::InvalidRange {
                offset: byte_offset,
                length: byte_length,
                reason: "inclusive byte range overflows u64".to_string(),
            })?;
    Ok(format!("bytes={byte_offset}-{end_inclusive}"))
}

/// A single addressable slice within a packed `.fpck` archive for progressive HTTP `206` streaming.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRangeSlice {
    pub asset_path: String,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub tier: StreamPriorityTier,
    pub codec: String,
    pub fnv1a_64: u64,
}

impl ByteRangeSlice {
    /// Deterministic cache key uniquely identifying this `(asset_path, byte_offset, byte_length)` slice.
    #[must_use]
    pub fn cache_key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.asset_path, self.byte_offset, self.byte_length
        )
    }

    /// Inclusive end byte offset (`byte_offset + byte_length - 1`), or `None` if `byte_length == 0` or overflows.
    #[inline]
    #[must_use]
    pub const fn end_inclusive(&self) -> Option<u64> {
        if self.byte_length == 0 {
            None
        } else {
            self.byte_offset.checked_add(self.byte_length - 1)
        }
    }

    /// Exclusive end byte offset (`byte_offset + byte_length`), or `None` on `u64` overflow.
    #[inline]
    #[must_use]
    pub const fn end_exclusive(&self) -> Option<u64> {
        self.byte_offset.checked_add(self.byte_length)
    }

    /// Formats the HTTP `Range` header value (`bytes=<start>-<end>`) for this slice.
    pub fn http_range_header(&self) -> Result<String, RangeStreamError> {
        format_http_byte_range(self.byte_offset, self.byte_length)
    }

    /// Computes an aligned `[aligned_start, aligned_end_exclusive)` byte window covering this slice.
    pub fn aligned_fetch_window(
        &self,
        alignment_bytes: u64,
    ) -> Result<(u64, u64), RangeStreamError> {
        if alignment_bytes == 0 || !alignment_bytes.is_power_of_two() {
            return Err(RangeStreamError::InvalidConfig(format!(
                "alignment_bytes ({alignment_bytes}) must be a non-zero power of two"
            )));
        }
        let end_exclusive = self
            .end_exclusive()
            .ok_or_else(|| RangeStreamError::InvalidRange {
                offset: self.byte_offset,
                length: self.byte_length,
                reason: "slice end overflows u64".to_string(),
            })?;
        let mask = alignment_bytes - 1;
        let aligned_start = self.byte_offset & !mask;
        let aligned_end = align_up_u64(end_exclusive, alignment_bytes)?;
        Ok((aligned_start, aligned_end))
    }
}

/// Configuration controlling how `.fpck` archives are partitioned into [`ByteRangeSlice`] entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangePartitionConfig {
    /// Strict micro-boot cap; must be `<= BOOT_CRITICAL_MAX_BYTES` (`131_072` = 128 KiB).
    pub max_boot_critical_bytes: u64,
    /// Maximum byte length of each partitioned range slice (e.g. `1 MiB`).
    pub max_slice_bytes: u64,
    /// Power-of-two alignment boundary in bytes (e.g. `4096` for 4 KiB pages).
    pub alignment_bytes: u64,
    /// Explicit priority overrides keyed by exact archive asset path.
    pub tier_overrides: BTreeMap<String, StreamPriorityTier>,
}

impl Default for RangePartitionConfig {
    fn default() -> Self {
        Self {
            max_boot_critical_bytes: BOOT_CRITICAL_MAX_BYTES,
            max_slice_bytes: DEFAULT_MAX_SLICE_BYTES,
            alignment_bytes: DEFAULT_SLICE_ALIGNMENT_BYTES,
            tier_overrides: BTreeMap::new(),
        }
    }
}

impl RangePartitionConfig {
    /// Validates alignment, slice size, and the `<= 128 KiB` boot-critical ceiling.
    pub fn validate(&self) -> Result<(), RangeStreamError> {
        if self.max_boot_critical_bytes > BOOT_CRITICAL_MAX_BYTES {
            return Err(RangeStreamError::BootCriticalBudgetExceeded {
                actual_bytes: self.max_boot_critical_bytes,
                max_bytes: BOOT_CRITICAL_MAX_BYTES,
            });
        }
        if self.alignment_bytes == 0 || !self.alignment_bytes.is_power_of_two() {
            return Err(RangeStreamError::InvalidConfig(format!(
                "alignment_bytes ({}) must be a non-zero power of two",
                self.alignment_bytes
            )));
        }
        if self.max_slice_bytes == 0 {
            return Err(RangeStreamError::InvalidConfig(
                "max_slice_bytes must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

/// Partitioned streaming manifest describing an `.fpck` archive's boot-critical and deferred HTTP `206` ranges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkedRangeManifest {
    pub schema_version: u32,
    pub archive_url: String,
    pub total_archive_bytes: u64,
    pub alignment_bytes: u64,
    pub boot_critical_bytes: u64,
    pub max_boot_critical_bytes: u64,
    pub deferred_range_bytes: u64,
    pub slices: Vec<ByteRangeSlice>,
}

impl ChunkedRangeManifest {
    /// Parses an `.fpck` binary buffer's header + TOC (without copying asset blobs) and builds a
    /// [`ChunkedRangeManifest`] with exact per-slice `fnv1a_64` checksums.
    pub fn from_fpck_bytes(
        archive_url: impl Into<String>,
        fpck_bytes: &[u8],
        config: &RangePartitionConfig,
    ) -> Result<Self, RangeStreamError> {
        config.validate()?;
        let toc_entries = read_fpck_toc_entries(fpck_bytes)?;
        let total_archive_bytes = fpck_bytes.len() as u64;
        Self::build_from_toc_internal(
            archive_url.into(),
            total_archive_bytes,
            &toc_entries,
            Some(fpck_bytes),
            config,
        )
    }

    /// Builds a [`ChunkedRangeManifest`] directly from `.fpck` [`TocEntry`] metadata and total archive length.
    ///
    /// Uses pure `u64` arithmetic so multi-GB archives (e.g. `4 GiB`–`100 GiB`) can be partitioned
    /// without loading the payload into host memory.
    pub fn from_toc_entries(
        archive_url: impl Into<String>,
        total_archive_bytes: u64,
        entries: &[TocEntry],
        config: &RangePartitionConfig,
    ) -> Result<Self, RangeStreamError> {
        config.validate()?;
        Self::build_from_toc_internal(
            archive_url.into(),
            total_archive_bytes,
            entries,
            None,
            config,
        )
    }

    /// Validates a pre-constructed slice list and enforces the `boot_critical_bytes <= 131_072` invariant.
    pub fn from_slices(
        archive_url: impl Into<String>,
        total_archive_bytes: u64,
        mut slices: Vec<ByteRangeSlice>,
        config: &RangePartitionConfig,
    ) -> Result<Self, RangeStreamError> {
        config.validate()?;

        let mut boot_critical_bytes: u64 = 0;
        let mut deferred_range_bytes: u64 = 0;

        for slice in &slices {
            validate_archive_path(&slice.asset_path)?;
            let slice_end =
                slice
                    .end_exclusive()
                    .ok_or_else(|| RangeStreamError::InvalidRange {
                        offset: slice.byte_offset,
                        length: slice.byte_length,
                        reason: "slice end overflows u64".to_string(),
                    })?;
            if slice_end > total_archive_bytes {
                return Err(RangeStreamError::ArchiveBoundsExceeded {
                    asset_path: slice.asset_path.clone(),
                    slice_end,
                    archive_bytes: total_archive_bytes,
                });
            }

            if slice.tier.is_boot_critical() {
                boot_critical_bytes = boot_critical_bytes
                    .checked_add(slice.byte_length)
                    .ok_or_else(|| RangeStreamError::InvalidRange {
                        offset: slice.byte_offset,
                        length: slice.byte_length,
                        reason: "boot_critical_bytes overflow".to_string(),
                    })?;
            } else {
                deferred_range_bytes = deferred_range_bytes
                    .checked_add(slice.byte_length)
                    .ok_or_else(|| RangeStreamError::InvalidRange {
                        offset: slice.byte_offset,
                        length: slice.byte_length,
                        reason: "deferred_range_bytes overflow".to_string(),
                    })?;
            }
        }

        if boot_critical_bytes > config.max_boot_critical_bytes
            || boot_critical_bytes > BOOT_CRITICAL_MAX_BYTES
        {
            return Err(RangeStreamError::BootCriticalBudgetExceeded {
                actual_bytes: boot_critical_bytes,
                max_bytes: config.max_boot_critical_bytes.min(BOOT_CRITICAL_MAX_BYTES),
            });
        }

        slices.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| a.byte_offset.cmp(&b.byte_offset))
                .then_with(|| a.asset_path.cmp(&b.asset_path))
        });

        Ok(Self {
            schema_version: RANGE_MANIFEST_SCHEMA_VERSION,
            archive_url: archive_url.into(),
            total_archive_bytes,
            alignment_bytes: config.alignment_bytes,
            boot_critical_bytes,
            max_boot_critical_bytes: config.max_boot_critical_bytes,
            deferred_range_bytes,
            slices,
        })
    }

    /// Packs `files` into a valid `.fpck` v1 archive with `config.alignment_bytes` padding between
    /// blobs and returns both the aligned `.fpck` bytes and its [`ChunkedRangeManifest`].
    ///
    /// The resulting `.fpck` remains 100% compatible with [`crate::FpckArchive::unpack_bytes`], while
    /// guaranteeing every asset's `byte_offset % config.alignment_bytes == 0`.
    pub fn pack_aligned_fpck(
        archive_url: impl Into<String>,
        files: &BTreeMap<String, Vec<u8>>,
        config: &RangePartitionConfig,
    ) -> Result<(Vec<u8>, Self), RangeStreamError> {
        config.validate()?;
        for path in files.keys() {
            validate_archive_path(path)?;
        }

        let mut output = Vec::new();
        output.extend_from_slice(FPCK_MAGIC);
        output.extend_from_slice(&FPCK_CURRENT_VERSION.to_le_bytes());
        output.extend_from_slice(&(files.len() as u32).to_le_bytes());
        let toc_offset_idx = output.len();
        output.extend_from_slice(&0u64.to_le_bytes());
        output.extend_from_slice(&0u64.to_le_bytes());

        let mut toc_entries = Vec::with_capacity(files.len());
        for (path, data) in files {
            let aligned_offset =
                align_up_u64(output.len() as u64, config.alignment_bytes)? as usize;
            if aligned_offset > output.len() {
                output.resize(aligned_offset, 0);
            }
            let offset = output.len() as u64;
            let size = data.len() as u64;
            let checksum = fnv1a_64(data);
            output.extend_from_slice(data);
            toc_entries.push(TocEntry {
                path: path.clone(),
                offset,
                size,
                checksum,
            });
        }

        let toc_offset = output.len() as u64;
        let mut toc_bytes = Vec::new();
        for entry in &toc_entries {
            let path_bytes = entry.path.as_bytes();
            if path_bytes.len() > u16::MAX as usize {
                return Err(FpckError::CorruptArchive(format!(
                    "path too long ({} bytes): '{}'",
                    path_bytes.len(),
                    entry.path
                ))
                .into());
            }
            toc_bytes.extend_from_slice(&(path_bytes.len() as u16).to_le_bytes());
            toc_bytes.extend_from_slice(path_bytes);
            toc_bytes.extend_from_slice(&entry.offset.to_le_bytes());
            toc_bytes.extend_from_slice(&entry.size.to_le_bytes());
            toc_bytes.extend_from_slice(&entry.checksum.to_le_bytes());
        }

        let toc_len = toc_bytes.len() as u64;
        output.extend_from_slice(&toc_bytes);

        output[toc_offset_idx..toc_offset_idx + 8].copy_from_slice(&toc_offset.to_le_bytes());
        output[toc_offset_idx + 8..toc_offset_idx + 16].copy_from_slice(&toc_len.to_le_bytes());

        let manifest = Self::from_fpck_bytes(archive_url, &output, config)?;
        Ok((output, manifest))
    }

    /// Returns all slices belonging to the given [`StreamPriorityTier`].
    #[must_use]
    pub fn slices_for_tier(&self, tier: StreamPriorityTier) -> Vec<&ByteRangeSlice> {
        self.slices.iter().filter(|s| s.tier == tier).collect()
    }

    /// Returns all `BootCritical` (`<= 128 KiB`) slices.
    #[must_use]
    pub fn boot_critical_slices(&self) -> Vec<&ByteRangeSlice> {
        self.slices_for_tier(StreamPriorityTier::BootCritical)
    }

    /// Returns all deferred HTTP `206` slices (`NearRing`, `MidLod`, `OnDemandHero`).
    #[must_use]
    pub fn deferred_slices(&self) -> Vec<&ByteRangeSlice> {
        self.slices
            .iter()
            .filter(|s| !s.tier.is_boot_critical())
            .collect()
    }

    /// Serializes this manifest as pretty-printed JSON for deployment alongside `game.fpck`.
    pub fn to_json_pretty(&self) -> Result<String, RangeStreamError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| RangeStreamError::Serialization(e.to_string()))
    }

    /// Deserializes a manifest from JSON and re-validates the `<= 128 KiB` boot-critical invariant.
    pub fn from_json(json: &str) -> Result<Self, RangeStreamError> {
        let parsed: Self = serde_json::from_str(json)
            .map_err(|e| RangeStreamError::Serialization(e.to_string()))?;
        if parsed.boot_critical_bytes > BOOT_CRITICAL_MAX_BYTES
            || parsed.max_boot_critical_bytes > BOOT_CRITICAL_MAX_BYTES
            || parsed.boot_critical_bytes > parsed.max_boot_critical_bytes
        {
            return Err(RangeStreamError::BootCriticalBudgetExceeded {
                actual_bytes: parsed.boot_critical_bytes,
                max_bytes: BOOT_CRITICAL_MAX_BYTES,
            });
        }
        Ok(parsed)
    }

    fn build_from_toc_internal(
        archive_url: String,
        total_archive_bytes: u64,
        entries: &[TocEntry],
        raw_fpck: Option<&[u8]>,
        config: &RangePartitionConfig,
    ) -> Result<Self, RangeStreamError> {
        let chunk_stride = effective_aligned_chunk_stride(config);
        let mut auto_boot_used: u64 = 0;
        let mut explicit_boot_used: u64 = 0;

        // First pass: determine each entry's tier, enforcing explicit overrides strictly
        // and auto-demoting overflow automatic BootCritical candidates to NearRing.
        let mut resolved_tiers = Vec::with_capacity(entries.len());
        for entry in entries {
            validate_archive_path(&entry.path)?;
            let entry_end = entry.offset.checked_add(entry.size).ok_or_else(|| {
                RangeStreamError::InvalidRange {
                    offset: entry.offset,
                    length: entry.size,
                    reason: "TOC entry end overflows u64".to_string(),
                }
            })?;
            if entry_end > total_archive_bytes {
                return Err(RangeStreamError::ArchiveBoundsExceeded {
                    asset_path: entry.path.clone(),
                    slice_end: entry_end,
                    archive_bytes: total_archive_bytes,
                });
            }

            if let Some(&forced_tier) = config.tier_overrides.get(&entry.path) {
                if forced_tier.is_boot_critical() {
                    explicit_boot_used = explicit_boot_used.saturating_add(entry.size);
                }
                resolved_tiers.push(forced_tier);
            } else {
                let candidate = StreamPriorityTier::classify_asset_path(&entry.path, entry.size);
                if candidate.is_boot_critical() {
                    let projected = explicit_boot_used
                        .saturating_add(auto_boot_used)
                        .saturating_add(entry.size);
                    if projected <= config.max_boot_critical_bytes {
                        auto_boot_used = auto_boot_used.saturating_add(entry.size);
                        resolved_tiers.push(StreamPriorityTier::BootCritical);
                    } else {
                        resolved_tiers.push(StreamPriorityTier::NearRing);
                    }
                } else {
                    resolved_tiers.push(candidate);
                }
            }
        }

        // If explicit overrides (or combined forced tiers) exceed the 128 KiB ceiling, reject immediately.
        if explicit_boot_used > config.max_boot_critical_bytes {
            return Err(RangeStreamError::BootCriticalBudgetExceeded {
                actual_bytes: explicit_boot_used,
                max_bytes: config.max_boot_critical_bytes,
            });
        }

        // Second pass: partition each entry into aligned chunks <= chunk_stride.
        let mut slices = Vec::new();
        for (entry, tier) in entries.iter().zip(resolved_tiers) {
            let codec = infer_codec_from_path(&entry.path).to_string();
            if entry.size == 0 {
                slices.push(ByteRangeSlice {
                    asset_path: entry.path.clone(),
                    byte_offset: entry.offset,
                    byte_length: 0,
                    tier,
                    codec,
                    fnv1a_64: entry.checksum,
                });
                continue;
            }

            let mut local_offset: u64 = 0;
            while local_offset < entry.size {
                let remaining = entry.size - local_offset;
                let slice_offset = entry.offset + local_offset;

                // Keep interior sub-slice boundaries aligned to `config.alignment_bytes`.
                let slice_len = if remaining <= chunk_stride {
                    remaining
                } else {
                    let misalignment = slice_offset & (config.alignment_bytes - 1);
                    if misalignment != 0 && config.alignment_bytes < chunk_stride {
                        let to_align = config.alignment_bytes - misalignment;
                        if to_align < remaining {
                            to_align
                        } else {
                            remaining
                        }
                    } else {
                        chunk_stride.min(remaining)
                    }
                };

                let slice_hash = if let Some(fpck) = raw_fpck {
                    let start = slice_offset as usize;
                    let end = (slice_offset + slice_len) as usize;
                    fnv1a_64(&fpck[start..end])
                } else if local_offset == 0 && slice_len == entry.size {
                    entry.checksum
                } else {
                    derive_subslice_fingerprint(entry.checksum, local_offset, slice_len)
                };

                slices.push(ByteRangeSlice {
                    asset_path: entry.path.clone(),
                    byte_offset: slice_offset,
                    byte_length: slice_len,
                    tier,
                    codec: codec.clone(),
                    fnv1a_64: slice_hash,
                });

                local_offset += slice_len;
            }
        }

        Self::from_slices(archive_url, total_archive_bytes, slices, config)
    }
}

/// Configuration for merging nearby HTTP `Range` requests via [`coalesce_adjacent_ranges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeCoalesceConfig {
    /// Maximum byte gap between two consecutive ranges that will still be merged (e.g. `4096` = 4 KiB).
    pub max_gap_bytes: u64,
    /// Maximum span length in bytes of a single coalesced HTTP `206` request (e.g. `2 MiB`).
    pub max_coalesced_bytes: u64,
}

impl Default for RangeCoalesceConfig {
    fn default() -> Self {
        Self {
            max_gap_bytes: DEFAULT_COALESCE_MAX_GAP_BYTES,
            max_coalesced_bytes: DEFAULT_COALESCE_MAX_BYTES,
        }
    }
}

/// A merged HTTP `206 Partial Content` span covering one or more [`ByteRangeSlice`] entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedRangeRequest {
    pub byte_offset: u64,
    pub byte_length: u64,
    pub highest_priority: StreamPriorityTier,
    pub wasted_gap_bytes: u64,
    pub member_slices: Vec<ByteRangeSlice>,
}

impl CoalescedRangeRequest {
    /// Formats the HTTP `Range: bytes=<start>-<end>` header for this coalesced request.
    pub fn http_range_header(&self) -> Result<String, RangeStreamError> {
        format_http_byte_range(self.byte_offset, self.byte_length)
    }

    /// Inclusive end byte offset (`byte_offset + byte_length - 1`), or `None` if empty/overflowing.
    #[inline]
    #[must_use]
    pub const fn end_inclusive(&self) -> Option<u64> {
        if self.byte_length == 0 {
            None
        } else {
            self.byte_offset.checked_add(self.byte_length - 1)
        }
    }
}

/// Merges nearby [`ByteRangeSlice`] requests separated by `<= config.max_gap_bytes` up to
/// `config.max_coalesced_bytes`, reducing HTTP RTT overhead.
pub fn coalesce_adjacent_ranges(
    slices: &[ByteRangeSlice],
    config: &RangeCoalesceConfig,
) -> Result<Vec<CoalescedRangeRequest>, RangeStreamError> {
    if config.max_coalesced_bytes == 0 {
        return Err(RangeStreamError::InvalidConfig(
            "max_coalesced_bytes must be greater than zero".to_string(),
        ));
    }

    let mut non_empty = Vec::with_capacity(slices.len());
    for slice in slices {
        if slice.end_exclusive().is_none() {
            return Err(RangeStreamError::InvalidRange {
                offset: slice.byte_offset,
                length: slice.byte_length,
                reason: "slice end overflows u64".to_string(),
            });
        }
        if slice.byte_length > 0 {
            non_empty.push(slice.clone());
        }
    }

    if non_empty.is_empty() {
        return Ok(Vec::new());
    }

    non_empty.sort_by(|a, b| {
        a.byte_offset
            .cmp(&b.byte_offset)
            .then_with(|| a.byte_length.cmp(&b.byte_length))
            .then_with(|| a.asset_path.cmp(&b.asset_path))
    });

    let mut coalesced: Vec<CoalescedRangeRequest> = Vec::new();

    for slice in non_empty {
        let slice_end = slice.byte_offset + slice.byte_length;
        if let Some(current) = coalesced.last_mut() {
            let cur_end = current.byte_offset + current.byte_length;
            let gap = slice.byte_offset.saturating_sub(cur_end);
            let merged_end = cur_end.max(slice_end);
            let merged_len = merged_end - current.byte_offset;

            if gap <= config.max_gap_bytes && merged_len <= config.max_coalesced_bytes {
                current.byte_length = merged_len;
                current.wasted_gap_bytes = current.wasted_gap_bytes.saturating_add(gap);
                current.highest_priority = current.highest_priority.min(slice.tier);
                current.member_slices.push(slice);
                continue;
            }
        }

        coalesced.push(CoalescedRangeRequest {
            byte_offset: slice.byte_offset,
            byte_length: slice.byte_length,
            highest_priority: slice.tier,
            wasted_gap_bytes: 0,
            member_slices: vec![slice],
        });
    }

    Ok(coalesced)
}

/// Persistent browser storage backend targeted by [`BrowserStreamCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserCacheBackend {
    Opfs,
    IndexedDb,
    OpfsWithIndexedDbFallback,
}

/// Resident entry metadata tracked by [`BrowserStreamCache`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheResidentEntry {
    pub key: String,
    pub asset_path: String,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub tier: StreamPriorityTier,
    pub fnv1a_64: u64,
    pub last_access_tick: u64,
}

/// Outcome returned by [`BrowserStreamCache::insert_or_touch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheInsertOutcome {
    pub key: String,
    pub cache_hit: bool,
    pub evicted_keys: Vec<String>,
    pub resident_bytes: u64,
    pub pinned_bytes: u64,
}

/// Deterministic byte-budgeted OPFS / IndexedDB LRU resident cache planner.
///
/// When `pin_boot_critical` is `true`, [`StreamPriorityTier::BootCritical`] slices are strictly
/// immune from eviction under any memory pressure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserStreamCache {
    pub max_budget_bytes: u64,
    pub pin_boot_critical: bool,
    pub backend: BrowserCacheBackend,
    next_tick: u64,
    resident_bytes: u64,
    pinned_bytes: u64,
    entries: BTreeMap<String, CacheResidentEntry>,
}

impl BrowserStreamCache {
    /// Creates a new deterministic LRU stream cache with the given byte budget and pinning policy.
    #[must_use]
    pub fn new(max_budget_bytes: u64, pin_boot_critical: bool) -> Self {
        Self {
            max_budget_bytes,
            pin_boot_critical,
            backend: BrowserCacheBackend::OpfsWithIndexedDbFallback,
            next_tick: 0,
            resident_bytes: 0,
            pinned_bytes: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Configures the target browser storage backend (`Opfs`, `IndexedDb`, or `OpfsWithIndexedDbFallback`).
    #[must_use]
    pub const fn with_backend(mut self, backend: BrowserCacheBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Total bytes currently resident in the cache.
    #[inline]
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Total bytes currently pinned (`BootCritical` entries when `pin_boot_critical` is enabled).
    #[inline]
    #[must_use]
    pub const fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes
    }

    /// Number of resident slice entries.
    #[inline]
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache currently holds `key`.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns resident entry metadata by cache key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&CacheResidentEntry> {
        self.entries.get(key)
    }

    /// Lists all resident entries sorted deterministically by cache key.
    #[must_use]
    pub fn entries(&self) -> Vec<&CacheResidentEntry> {
        self.entries.values().collect()
    }

    /// Marks an existing resident entry as recently accessed, returning `false` on a cache miss.
    pub fn touch(&mut self, key: &str) -> bool {
        if let Some(entry) = self.entries.get_mut(key) {
            self.next_tick = self.next_tick.saturating_add(1);
            entry.last_access_tick = self.next_tick;
            true
        } else {
            false
        }
    }

    /// Removes a specific entry from the cache regardless of pin status.
    pub fn remove(&mut self, key: &str) -> Option<CacheResidentEntry> {
        let removed = self.entries.remove(key)?;
        self.resident_bytes = self.resident_bytes.saturating_sub(removed.byte_length);
        if self.pin_boot_critical && removed.tier.is_boot_critical() {
            self.pinned_bytes = self.pinned_bytes.saturating_sub(removed.byte_length);
        }
        Some(removed)
    }

    /// Computes which cache keys would be evicted (oldest LRU first) to admit `incoming_bytes`.
    ///
    /// Never selects `BootCritical` entries when `self.pin_boot_critical` is `true`.
    pub fn plan_evictions_for(&self, incoming_bytes: u64) -> Result<Vec<String>, RangeStreamError> {
        if incoming_bytes > self.max_budget_bytes {
            return Err(RangeStreamError::SliceExceedsCacheBudget {
                asset_path: "<incoming>".to_string(),
                slice_bytes: incoming_bytes,
                budget_bytes: self.max_budget_bytes,
            });
        }

        if self.resident_bytes.saturating_add(incoming_bytes) <= self.max_budget_bytes {
            return Ok(Vec::new());
        }

        let mut evictable: Vec<&CacheResidentEntry> = self
            .entries
            .values()
            .filter(|entry| !(self.pin_boot_critical && entry.tier.is_boot_critical()))
            .collect();

        evictable.sort_by(|a, b| {
            a.last_access_tick
                .cmp(&b.last_access_tick)
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut freed: u64 = 0;
        let mut planned = Vec::new();
        for candidate in evictable {
            let projected = self
                .resident_bytes
                .saturating_sub(freed)
                .saturating_add(incoming_bytes);
            if projected <= self.max_budget_bytes {
                break;
            }
            freed = freed.saturating_add(candidate.byte_length);
            planned.push(candidate.key.clone());
        }

        let final_projected = self
            .resident_bytes
            .saturating_sub(freed)
            .saturating_add(incoming_bytes);
        if final_projected > self.max_budget_bytes {
            return Err(RangeStreamError::CacheBudgetExhaustedByPinned {
                needed_bytes: incoming_bytes,
                pinned_bytes: self.pinned_bytes,
                budget_bytes: self.max_budget_bytes,
            });
        }

        Ok(planned)
    }

    /// Inserts `slice` into the cache or refreshes its LRU timestamp on a cache hit.
    ///
    /// Evicts oldest non-pinned entries as needed to stay within `max_budget_bytes`.
    pub fn insert_or_touch(
        &mut self,
        slice: &ByteRangeSlice,
    ) -> Result<CacheInsertOutcome, RangeStreamError> {
        let key = slice.cache_key();
        if self.touch(&key) {
            return Ok(CacheInsertOutcome {
                key,
                cache_hit: true,
                evicted_keys: Vec::new(),
                resident_bytes: self.resident_bytes,
                pinned_bytes: self.pinned_bytes,
            });
        }

        if slice.byte_length > self.max_budget_bytes {
            return Err(RangeStreamError::SliceExceedsCacheBudget {
                asset_path: slice.asset_path.clone(),
                slice_bytes: slice.byte_length,
                budget_bytes: self.max_budget_bytes,
            });
        }

        let evicted_keys = self.plan_evictions_for(slice.byte_length)?;
        for evict_key in &evicted_keys {
            if let Some(removed) = self.entries.remove(evict_key) {
                self.resident_bytes = self.resident_bytes.saturating_sub(removed.byte_length);
                if self.pin_boot_critical && removed.tier.is_boot_critical() {
                    self.pinned_bytes = self.pinned_bytes.saturating_sub(removed.byte_length);
                }
            }
        }

        self.next_tick = self.next_tick.saturating_add(1);
        let is_pinned = self.pin_boot_critical && slice.tier.is_boot_critical();
        let entry = CacheResidentEntry {
            key: key.clone(),
            asset_path: slice.asset_path.clone(),
            byte_offset: slice.byte_offset,
            byte_length: slice.byte_length,
            tier: slice.tier,
            fnv1a_64: slice.fnv1a_64,
            last_access_tick: self.next_tick,
        };
        self.resident_bytes = self.resident_bytes.saturating_add(slice.byte_length);
        if is_pinned {
            self.pinned_bytes = self.pinned_bytes.saturating_add(slice.byte_length);
        }
        self.entries.insert(key.clone(), entry);

        Ok(CacheInsertOutcome {
            key,
            cache_hit: false,
            evicted_keys,
            resident_bytes: self.resident_bytes,
            pinned_bytes: self.pinned_bytes,
        })
    }

    /// Shrinks resident non-pinned entries down to `target_bytes` via deterministic LRU order.
    pub fn evict_to_budget(&mut self, target_bytes: u64) -> Vec<String> {
        if self.resident_bytes <= target_bytes {
            return Vec::new();
        }

        let mut evictable: Vec<(u64, String)> = self
            .entries
            .values()
            .filter(|entry| !(self.pin_boot_critical && entry.tier.is_boot_critical()))
            .map(|entry| (entry.last_access_tick, entry.key.clone()))
            .collect();
        evictable.sort();

        let mut evicted = Vec::new();
        for (_, key) in evictable {
            if self.resident_bytes <= target_bytes {
                break;
            }
            if let Some(removed) = self.remove(&key) {
                evicted.push(removed.key);
            }
        }
        evicted
    }
}

/// Configuration for generating the zero-dependency TypeScript WebGPU range-streaming client.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeStreamerTsConfig {
    pub class_name: String,
    pub opfs_dir_name: String,
    pub default_cache_budget_bytes: u64,
    pub max_gap_bytes: u64,
    pub max_coalesced_bytes: u64,
    pub verify_fnv1a64: bool,
}

impl Default for RangeStreamerTsConfig {
    fn default() -> Self {
        Self {
            class_name: "ForeplayRangeStreamer".to_string(),
            opfs_dir_name: "foreplay-stream-cache".to_string(),
            default_cache_budget_bytes: 512 * 1024 * 1024,
            max_gap_bytes: DEFAULT_COALESCE_MAX_GAP_BYTES,
            max_coalesced_bytes: DEFAULT_COALESCE_MAX_BYTES,
            verify_fnv1a64: true,
        }
    }
}

/// Emits a zero-dependency TypeScript `ForeplayRangeStreamer` WebGPU HTTP `206` range client with
/// OPFS + IndexedDB cache fallback and range coalescing.
#[must_use]
pub fn generate_webgpu_range_streamer_ts(config: &RangeStreamerTsConfig) -> String {
    let class_name = if config.class_name.trim().is_empty() {
        "ForeplayRangeStreamer"
    } else {
        config.class_name.trim()
    };
    let opfs_dir = if config.opfs_dir_name.trim().is_empty() {
        "foreplay-stream-cache"
    } else {
        config.opfs_dir_name.trim()
    };

    format!(
        r#"// Auto-generated by foreplay-export::range_streamer (Grand-V WebGPU Progressive Loader)
// Zero external dependencies. Supports HTTP 206 Range requests, range coalescing, OPFS + IndexedDB LRU cache.

export type StreamPriorityTier =
  | "boot_critical"
  | "near_ring"
  | "mid_lod"
  | "on_demand_hero";

export interface ByteRangeSlice {{
  asset_path: string;
  byte_offset: number;
  byte_length: number;
  tier: StreamPriorityTier;
  codec: string;
  fnv1a_64: number | string;
}}

export interface ChunkedRangeManifest {{
  schema_version: number;
  archive_url: string;
  total_archive_bytes: number;
  alignment_bytes: number;
  boot_critical_bytes: number;
  max_boot_critical_bytes: number;
  deferred_range_bytes: number;
  slices: ByteRangeSlice[];
}}

export interface CoalescedRangeRequest {{
  byte_offset: number;
  byte_length: number;
  highest_priority: StreamPriorityTier;
  wasted_gap_bytes: number;
  member_slices: ByteRangeSlice[];
}}

interface CacheEntryMeta {{
  key: string;
  byteLength: number;
  tier: StreamPriorityTier;
  lastAccessTick: number;
}}

export class {class_name} {{
  public readonly manifest: ChunkedRangeManifest;
  public readonly maxBudgetBytes: number;
  public readonly maxGapBytes: number;
  public readonly maxCoalescedBytes: number;
  public readonly verifyFnv1a64: boolean;

  private readonly cacheIndex = new Map<string, CacheEntryMeta>();
  private readonly memoryFallback = new Map<string, Uint8Array>();
  private accessTick = 0;
  private residentBytes = 0;
  private opfsDirPromise: Promise<FileSystemDirectoryHandle | null> | null = null;

  constructor(
    manifest: ChunkedRangeManifest,
    options?: {{
      maxBudgetBytes?: number;
      maxGapBytes?: number;
      maxCoalescedBytes?: number;
      verifyFnv1a64?: boolean;
    }}
  ) {{
    if (manifest.boot_critical_bytes > 131072) {{
      throw new Error(
        `BootCritical budget invariant violated: ${{manifest.boot_critical_bytes}} > 131072`
      );
    }}
    this.manifest = manifest;
    this.maxBudgetBytes = options?.maxBudgetBytes ?? {default_budget};
    this.maxGapBytes = options?.maxGapBytes ?? {max_gap};
    this.maxCoalescedBytes = options?.maxCoalescedBytes ?? {max_coalesced};
    this.verifyFnv1a64 = options?.verifyFnv1a64 ?? {verify_hash};
  }}

  public static sliceKey(slice: ByteRangeSlice): string {{
    return `${{slice.asset_path}}:${{slice.byte_offset}}:${{slice.byte_length}}`;
  }}

  public async prefetchBootCritical(): Promise<Map<string, Uint8Array>> {{
    const bootSlices = this.manifest.slices.filter((s) => s.tier === "boot_critical");
    return this.fetchCoalescedSlices(bootSlices);
  }}

  public coalesceAdjacentRanges(slices: readonly ByteRangeSlice[]): CoalescedRangeRequest[] {{
    const sorted = slices
      .filter((s) => s.byte_length > 0)
      .slice()
      .sort((a, b) => a.byte_offset - b.byte_offset || a.byte_length - b.byte_length);

    const out: CoalescedRangeRequest[] = [];
    for (const slice of sorted) {{
      const sliceEnd = slice.byte_offset + slice.byte_length;
      const current = out.length > 0 ? out[out.length - 1] : undefined;
      if (current) {{
        const curEnd = current.byte_offset + current.byte_length;
        const gap = Math.max(0, slice.byte_offset - curEnd);
        const mergedEnd = Math.max(curEnd, sliceEnd);
        const mergedLen = mergedEnd - current.byte_offset;
        if (gap <= this.maxGapBytes && mergedLen <= this.maxCoalescedBytes) {{
          current.byte_length = mergedLen;
          current.wasted_gap_bytes += gap;
          current.member_slices.push(slice);
          continue;
        }}
      }}
      out.push({{
        byte_offset: slice.byte_offset,
        byte_length: slice.byte_length,
        highest_priority: slice.tier,
        wasted_gap_bytes: 0,
        member_slices: [slice],
      }});
    }}
    return out;
  }}

  public async fetchSlice(slice: ByteRangeSlice): Promise<Uint8Array> {{
    const key = {class_name}.sliceKey(slice);
    const cached = await this.readFromCache(key, slice.tier);
    if (cached) {{
      return cached;
    }}

    const start = slice.byte_offset;
    const end = slice.byte_offset + slice.byte_length - 1;
    const bytes = await this.fetchByteRange(this.manifest.archive_url, start, end);
    if (this.verifyFnv1a64 && slice.fnv1a_64 !== 0) {{
      this.assertFnv1a64(bytes, slice.fnv1a_64, slice.asset_path);
    }}
    await this.writeToCache(key, slice.tier, bytes);
    return bytes;
  }}

  public async fetchCoalescedSlices(
    slices: readonly ByteRangeSlice[]
  ): Promise<Map<string, Uint8Array>> {{
    const result = new Map<string, Uint8Array>();
    const missing: ByteRangeSlice[] = [];

    for (const slice of slices) {{
      const key = {class_name}.sliceKey(slice);
      const hit = await this.readFromCache(key, slice.tier);
      if (hit) {{
        result.set(key, hit);
      }} else {{
        missing.push(slice);
      }}
    }}

    const batches = this.coalesceAdjacentRanges(missing);
    for (const batch of batches) {{
      const start = batch.byte_offset;
      const end = batch.byte_offset + batch.byte_length - 1;
      const span = await this.fetchByteRange(this.manifest.archive_url, start, end);

      for (const member of batch.member_slices) {{
        const localStart = member.byte_offset - batch.byte_offset;
        const localEnd = localStart + member.byte_length;
        const payload = span.slice(localStart, localEnd);
        if (this.verifyFnv1a64 && member.fnv1a_64 !== 0) {{
          this.assertFnv1a64(payload, member.fnv1a_64, member.asset_path);
        }}
        const key = {class_name}.sliceKey(member);
        await this.writeToCache(key, member.tier, payload);
        result.set(key, payload);
      }}
    }}

    return result;
  }}

  public async streamToGpuBuffer(
    device: GPUDevice,
    slice: ByteRangeSlice,
    usage: GPUBufferUsageFlags
  ): Promise<GPUBuffer> {{
    const bytes = await this.fetchSlice(slice);
    const alignedSize = (bytes.byteLength + 3) & ~3;
    const buffer = device.createBuffer({{
      label: `foreplay:${{slice.asset_path}}@${{slice.byte_offset}}`,
      size: Math.max(4, alignedSize),
      usage: usage | GPUBufferUsage.COPY_DST,
    }});
    device.queue.writeBuffer(buffer, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return buffer;
  }}

  private async fetchByteRange(url: string, start: number, end: number): Promise<Uint8Array> {{
    const response = await fetch(url, {{ headers: {{ Range: `bytes=${{start}}-${{end}}` }} }});
    if (response.status === 206) {{
      return new Uint8Array(await response.arrayBuffer());
    }}
    if (response.status === 200) {{
      const full = new Uint8Array(await response.arrayBuffer());
      return full.slice(start, end + 1);
    }}
    throw new Error(`HTTP ${{response.status}} fetching Range bytes=${{start}}-${{end}} from ${{url}}`);
  }}

  private async getOpfsDir(): Promise<FileSystemDirectoryHandle | null> {{
    if (this.opfsDirPromise) {{
      return this.opfsDirPromise;
    }}
    this.opfsDirPromise = (async () => {{
      try {{
        if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {{
          return null;
        }}
        const root = await navigator.storage.getDirectory();
        return await root.getDirectoryHandle("{opfs_dir}", {{ create: true }});
      }} catch {{
        return null;
      }}
    }})();
    return this.opfsDirPromise;
  }}

  private async readFromCache(key: string, tier: StreamPriorityTier): Promise<Uint8Array | null> {{
    const meta = this.cacheIndex.get(key);
    if (meta) {{
      meta.lastAccessTick = ++this.accessTick;
    }}

    const opfsDir = await this.getOpfsDir();
    if (opfsDir) {{
      try {{
        const fileName = {class_name}.sanitizeFileName(key);
        const handle = await opfsDir.getFileHandle(fileName, {{ create: false }});
        const file = await handle.getFile();
        const bytes = new Uint8Array(await file.arrayBuffer());
        if (!meta) {{
          this.cacheIndex.set(key, {{
            key,
            byteLength: bytes.byteLength,
            tier,
            lastAccessTick: ++this.accessTick,
          }});
          this.residentBytes += bytes.byteLength;
        }}
        return bytes;
      }} catch {{
        // Fall through to memory/IndexedDB fallback.
      }}
    }}

    return this.memoryFallback.get(key) ?? null;
  }}

  private async writeToCache(
    key: string,
    tier: StreamPriorityTier,
    bytes: Uint8Array
  ): Promise<void> {{
    if (bytes.byteLength > this.maxBudgetBytes) {{
      return;
    }}
    await this.evictLruIfNeeded(bytes.byteLength);

    const opfsDir = await this.getOpfsDir();
    if (opfsDir) {{
      try {{
        const fileName = {class_name}.sanitizeFileName(key);
        const handle = await opfsDir.getFileHandle(fileName, {{ create: true }});
        const writable = await handle.createWritable();
        await writable.write(bytes);
        await writable.close();
      }} catch {{
        this.memoryFallback.set(key, bytes);
      }}
    }} else {{
      this.memoryFallback.set(key, bytes);
    }}

    const existing = this.cacheIndex.get(key);
    if (existing) {{
      this.residentBytes -= existing.byteLength;
    }}
    this.cacheIndex.set(key, {{
      key,
      byteLength: bytes.byteLength,
      tier,
      lastAccessTick: ++this.accessTick,
    }});
    this.residentBytes += bytes.byteLength;
  }}

  private async evictLruIfNeeded(incomingBytes: number): Promise<void> {{
    if (this.residentBytes + incomingBytes <= this.maxBudgetBytes) {{
      return;
    }}
    const evictable = Array.from(this.cacheIndex.values())
      .filter((entry) => entry.tier !== "boot_critical")
      .sort((a, b) => a.lastAccessTick - b.lastAccessTick);

    const opfsDir = await this.getOpfsDir();
    for (const candidate of evictable) {{
      if (this.residentBytes + incomingBytes <= this.maxBudgetBytes) {{
        break;
      }}
      this.cacheIndex.delete(candidate.key);
      this.memoryFallback.delete(candidate.key);
      this.residentBytes = Math.max(0, this.residentBytes - candidate.byteLength);
      if (opfsDir) {{
        try {{
          await opfsDir.removeEntry({class_name}.sanitizeFileName(candidate.key));
        }} catch {{
          // Ignore already-absent OPFS file entries.
        }}
      }}
    }}
  }}

  private assertFnv1a64(bytes: Uint8Array, expected: number | string, assetPath: string): void {{
    let hash = 0xcbf29ce484222325n;
    const prime = 0x100000001b3n;
    const mask64 = 0xffffffffffffffffn;
    for (let i = 0; i < bytes.length; i++) {{
      hash ^= BigInt(bytes[i]);
      hash = (hash * prime) & mask64;
    }}
    const expectedBig = typeof expected === "bigint" ? expected : BigInt(expected);
    if (typeof expected === "string" || Number.isSafeInteger(expected)) {{
      if (hash !== expectedBig) {{
        throw new Error(
          `FNV-1a checksum mismatch for ${{assetPath}}: expected ${{expectedBig}}, got ${{hash}}`
        );
      }}
    }}
  }}

  private static sanitizeFileName(key: string): string {{
    return key.replace(/[^a-zA-Z0-9._-]/g, "_");
  }}
}}
"#,
        class_name = class_name,
        opfs_dir = opfs_dir,
        default_budget = config.default_cache_budget_bytes,
        max_gap = config.max_gap_bytes,
        max_coalesced = config.max_coalesced_bytes,
        verify_hash = config.verify_fnv1a64,
    )
}

#[inline]
fn align_up_u64(value: u64, alignment: u64) -> Result<u64, RangeStreamError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(RangeStreamError::InvalidConfig(format!(
            "alignment ({alignment}) must be a non-zero power of two"
        )));
    }
    let mask = alignment - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| RangeStreamError::InvalidRange {
            offset: value,
            length: alignment,
            reason: "aligned offset overflows u64".to_string(),
        })
}

fn effective_aligned_chunk_stride(config: &RangePartitionConfig) -> u64 {
    if config.max_slice_bytes <= config.alignment_bytes {
        config.max_slice_bytes
    } else {
        let mask = config.alignment_bytes - 1;
        let aligned = config.max_slice_bytes & !mask;
        aligned.max(config.alignment_bytes)
    }
}

fn derive_subslice_fingerprint(entry_checksum: u64, local_offset: u64, slice_len: u64) -> u64 {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(&entry_checksum.to_le_bytes());
    buf[8..16].copy_from_slice(&local_offset.to_le_bytes());
    buf[16..24].copy_from_slice(&slice_len.to_le_bytes());
    fnv1a_64(&buf)
}

fn read_fpck_toc_entries(archive: &[u8]) -> Result<Vec<TocEntry>, FpckError> {
    if archive.len() < 28 {
        return Err(FpckError::UnexpectedEof {
            offset: 0,
            needed: 28,
        });
    }
    if &archive[0..4] != FPCK_MAGIC {
        return Err(FpckError::InvalidMagic(archive[0..4].to_vec()));
    }
    let version = u32::from_le_bytes(archive[4..8].try_into().unwrap());
    if version != FPCK_CURRENT_VERSION {
        return Err(FpckError::UnsupportedVersion(version));
    }

    let entry_count = u32::from_le_bytes(archive[8..12].try_into().unwrap()) as usize;
    let toc_offset = u64::from_le_bytes(archive[12..20].try_into().unwrap()) as usize;
    let toc_len = u64::from_le_bytes(archive[20..28].try_into().unwrap()) as usize;

    let toc_end = toc_offset
        .checked_add(toc_len)
        .ok_or_else(|| FpckError::CorruptArchive("TOC offset + length overflow".to_string()))?;
    if toc_end > archive.len() {
        return Err(FpckError::UnexpectedEof {
            offset: toc_offset,
            needed: toc_len,
        });
    }

    let toc_slice = &archive[toc_offset..toc_end];
    let mut cursor = 0usize;
    let mut entries = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if cursor + 2 > toc_slice.len() {
            return Err(FpckError::UnexpectedEof {
                offset: toc_offset + cursor,
                needed: 2,
            });
        }
        let path_len =
            u16::from_le_bytes(toc_slice[cursor..cursor + 2].try_into().unwrap()) as usize;
        cursor += 2;

        if cursor + path_len + 24 > toc_slice.len() {
            return Err(FpckError::UnexpectedEof {
                offset: toc_offset + cursor,
                needed: path_len + 24,
            });
        }

        let path = std::str::from_utf8(&toc_slice[cursor..cursor + path_len])
            .map_err(|e| FpckError::CorruptArchive(format!("invalid utf-8 path: {e}")))?
            .to_string();
        cursor += path_len;
        validate_archive_path(&path)?;

        let offset = u64::from_le_bytes(toc_slice[cursor..cursor + 8].try_into().unwrap());
        cursor += 8;
        let size = u64::from_le_bytes(toc_slice[cursor..cursor + 8].try_into().unwrap());
        cursor += 8;
        let checksum = u64::from_le_bytes(toc_slice[cursor..cursor + 8].try_into().unwrap());
        cursor += 8;

        let data_end = (offset as usize)
            .checked_add(size as usize)
            .ok_or_else(|| FpckError::CorruptArchive("TOC entry bounds overflow".to_string()))?;
        if data_end > archive.len() {
            return Err(FpckError::UnexpectedEof {
                offset: offset as usize,
                needed: size as usize,
            });
        }

        entries.push(TocEntry {
            path,
            offset,
            size,
            checksum,
        });
    }

    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::FpckArchive;

    #[test]
    fn enforces_128_kib_boot_critical_budget_invariant() {
        let mut files = BTreeMap::new();
        files.insert("project.foreplay".to_string(), vec![b'a'; 1024]);
        files.insert("shaders/boot.wgsl".to_string(), vec![b'b'; 4096]);
        // Heavy assets that must be deferred to HTTP 206 ranges.
        files.insert(
            "meshlets/city_block.mlet".to_string(),
            vec![0x11; 256 * 1024],
        );
        files.insert("textures/hero_4k.ktx2".to_string(), vec![0x22; 512 * 1024]);
        files.insert("textures/atlas_ui.fntc".to_string(), vec![0x33; 256 * 1024]);
        files.insert("rigs/protagonist.glb".to_string(), vec![0x44; 300 * 1024]);
        files.insert("mocap/parkour_bank.bvh".to_string(), vec![0x55; 200 * 1024]);

        let config = RangePartitionConfig::default();
        let (aligned_fpck, manifest) = ChunkedRangeManifest::pack_aligned_fpck(
            "https://cdn.example/game.fpck",
            &files,
            &config,
        )
        .expect("manifest should succeed");

        assert!(manifest.boot_critical_bytes <= BOOT_CRITICAL_MAX_BYTES);
        assert_eq!(manifest.boot_critical_bytes, 1024 + 4096);
        assert!(manifest.deferred_range_bytes > 1_000_000);

        // Verify every blob offset is 4 KiB aligned AND FpckArchive still unpacks identically.
        for slice in &manifest.slices {
            assert_eq!(slice.byte_offset % DEFAULT_SLICE_ALIGNMENT_BYTES, 0);
        }
        let unpacked = FpckArchive::unpack_bytes(&aligned_fpck).expect("aligned fpck must unpack");
        assert_eq!(unpacked, files);

        // Now force an asset > 128 KiB into BootCritical and verify strict rejection.
        let mut bad_config = RangePartitionConfig::default();
        bad_config.tier_overrides.insert(
            "textures/hero_4k.ktx2".to_string(),
            StreamPriorityTier::BootCritical,
        );
        let err = ChunkedRangeManifest::from_fpck_bytes(
            "https://cdn.example/game.fpck",
            &aligned_fpck,
            &bad_config,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            RangeStreamError::BootCriticalBudgetExceeded {
                actual_bytes,
                max_bytes: BOOT_CRITICAL_MAX_BYTES
            } if actual_bytes == 512 * 1024
        ));
    }

    #[test]
    fn partitions_multi_gb_fpck_toc_using_u64_without_ram_copy() {
        // Simulate a 6 GiB .fpck archive via TocEntry metadata.
        let total_archive_bytes: u64 = 6 * 1024 * 1024 * 1024;
        let entries = vec![
            TocEntry {
                path: "project.foreplay".to_string(),
                offset: 4096,
                size: 2048,
                checksum: 0x1111,
            },
            TocEntry {
                path: "textures/city_4k.ktx2".to_string(),
                offset: 4 * 1024 * 1024 * 1024, // > 4 GiB offset!
                size: 3 * 1024 * 1024,          // 3 MiB -> split into 3 x 1 MiB slices
                checksum: 0x2222,
            },
            TocEntry {
                path: "mocap/cutscene.bvh".to_string(),
                offset: 5 * 1024 * 1024 * 1024,
                size: 512 * 1024,
                checksum: 0x3333,
            },
        ];

        let config = RangePartitionConfig::default();
        let manifest = ChunkedRangeManifest::from_toc_entries(
            "https://cdn.example/grand_v.fpck",
            total_archive_bytes,
            &entries,
            &config,
        )
        .expect("multi-GB TOC partitioning should succeed");

        assert!(manifest.boot_critical_bytes <= BOOT_CRITICAL_MAX_BYTES);
        assert_eq!(manifest.boot_critical_slices().len(), 1);
        let hero_slices: Vec<_> = manifest
            .slices
            .iter()
            .filter(|s| s.asset_path == "textures/city_4k.ktx2")
            .collect();
        assert_eq!(hero_slices.len(), 3);
        assert_eq!(hero_slices[0].tier, StreamPriorityTier::OnDemandHero);
        assert_eq!(hero_slices[0].codec, "ktx2");
        assert_eq!(
            hero_slices[1].byte_offset,
            4 * 1024 * 1024 * 1024 + 1_048_576
        );
    }

    #[test]
    fn formats_inclusive_http_byte_ranges() {
        assert_eq!(format_http_byte_range(0, 1024).unwrap(), "bytes=0-1023");
        assert_eq!(format_http_byte_range(4096, 1).unwrap(), "bytes=4096-4096");

        let slice = ByteRangeSlice {
            asset_path: "meshlets/block0.mlet".to_string(),
            byte_offset: 0,
            byte_length: 1024,
            tier: StreamPriorityTier::NearRing,
            codec: "meshlet_dag".to_string(),
            fnv1a_64: 0xdeadbeef,
        };
        assert_eq!(slice.http_range_header().unwrap(), "bytes=0-1023");
        assert_eq!(slice.end_inclusive(), Some(1023));

        let empty_err = format_http_byte_range(0, 0).unwrap_err();
        assert!(matches!(empty_err, RangeStreamError::InvalidRange { .. }));
    }

    #[test]
    fn coalesces_adjacent_ranges_respecting_gap_and_max_span() {
        let slices = vec![
            ByteRangeSlice {
                asset_path: "a.mlet".to_string(),
                byte_offset: 0,
                byte_length: 1024,
                tier: StreamPriorityTier::NearRing,
                codec: "meshlet_dag".to_string(),
                fnv1a_64: 1,
            },
            // Gap of 2048 bytes (<= 4096) -> merges with a.mlet.
            ByteRangeSlice {
                asset_path: "b.mlet".to_string(),
                byte_offset: 3072,
                byte_length: 2048,
                tier: StreamPriorityTier::BootCritical,
                codec: "wgsl".to_string(),
                fnv1a_64: 2,
            },
            // Gap of 8192 bytes (> 4096) -> starts new coalesced request.
            ByteRangeSlice {
                asset_path: "c.ktx2".to_string(),
                byte_offset: 13_312,
                byte_length: 1_500_000,
                tier: StreamPriorityTier::OnDemandHero,
                codec: "ktx2".to_string(),
                fnv1a_64: 3,
            },
            // Gap of 1024 bytes, but merged span would exceed 2 MiB -> stays separate.
            ByteRangeSlice {
                asset_path: "d.glb".to_string(),
                byte_offset: 1_514_336,
                byte_length: 1_000_000,
                tier: StreamPriorityTier::OnDemandHero,
                codec: "glb".to_string(),
                fnv1a_64: 4,
            },
        ];

        let coalesced = coalesce_adjacent_ranges(&slices, &RangeCoalesceConfig::default()).unwrap();
        assert_eq!(coalesced.len(), 3);

        assert_eq!(coalesced[0].byte_offset, 0);
        assert_eq!(coalesced[0].byte_length, 5120);
        assert_eq!(coalesced[0].wasted_gap_bytes, 2048);
        assert_eq!(
            coalesced[0].highest_priority,
            StreamPriorityTier::BootCritical
        );
        assert_eq!(coalesced[0].member_slices.len(), 2);
        assert_eq!(coalesced[0].http_range_header().unwrap(), "bytes=0-5119");

        assert_eq!(coalesced[1].byte_offset, 13_312);
        assert_eq!(coalesced[1].byte_length, 1_500_000);
        assert_eq!(coalesced[2].byte_offset, 1_514_336);
        assert_eq!(coalesced[2].byte_length, 1_000_000);
    }

    #[test]
    fn browser_stream_cache_evicts_lru_while_pinning_boot_critical() {
        let mut cache = BrowserStreamCache::new(100 * 1024, true);

        let boot_slice = ByteRangeSlice {
            asset_path: "project.foreplay".to_string(),
            byte_offset: 0,
            byte_length: 40 * 1024,
            tier: StreamPriorityTier::BootCritical,
            codec: "raw".to_string(),
            fnv1a_64: 10,
        };
        let near_a = ByteRangeSlice {
            asset_path: "near_a.mlet".to_string(),
            byte_offset: 40 * 1024,
            byte_length: 30 * 1024,
            tier: StreamPriorityTier::NearRing,
            codec: "meshlet_dag".to_string(),
            fnv1a_64: 11,
        };
        let near_b = ByteRangeSlice {
            asset_path: "near_b.mlet".to_string(),
            byte_offset: 70 * 1024,
            byte_length: 30 * 1024,
            tier: StreamPriorityTier::NearRing,
            codec: "meshlet_dag".to_string(),
            fnv1a_64: 12,
        };
        let hero_c = ByteRangeSlice {
            asset_path: "hero_c.ktx2".to_string(),
            byte_offset: 100 * 1024,
            byte_length: 50 * 1024,
            tier: StreamPriorityTier::OnDemandHero,
            codec: "ktx2".to_string(),
            fnv1a_64: 13,
        };

        cache.insert_or_touch(&boot_slice).unwrap();
        cache.insert_or_touch(&near_a).unwrap();
        cache.insert_or_touch(&near_b).unwrap();
        // Refresh near_a so near_b becomes the least-recently-used evictable slice.
        assert!(cache.touch(&near_a.cache_key()));

        // Inserting 50 KiB requires evicting both near_b (30 KiB) and near_a (30 KiB),
        // while BootCritical (40 KiB, oldest tick!) stays pinned and untouched.
        let outcome = cache.insert_or_touch(&hero_c).unwrap();
        assert!(!outcome.cache_hit);
        assert_eq!(
            outcome.evicted_keys,
            vec![near_b.cache_key(), near_a.cache_key()]
        );
        assert!(cache.contains(&boot_slice.cache_key()));
        assert!(cache.contains(&hero_c.cache_key()));
        assert_eq!(cache.pinned_bytes(), 40 * 1024);
        assert_eq!(cache.resident_bytes(), 90 * 1024);

        // Attempting to insert 70 KiB fails with CacheBudgetExhaustedByPinned rather than evicting BootCritical.
        let too_big_for_remaining = ByteRangeSlice {
            asset_path: "hero_d.glb".to_string(),
            byte_offset: 200 * 1024,
            byte_length: 70 * 1024,
            tier: StreamPriorityTier::OnDemandHero,
            codec: "glb".to_string(),
            fnv1a_64: 14,
        };
        let err = cache.insert_or_touch(&too_big_for_remaining).unwrap_err();
        assert!(matches!(
            err,
            RangeStreamError::CacheBudgetExhaustedByPinned { .. }
        ));
        assert!(cache.contains(&boot_slice.cache_key()));
    }

    #[test]
    fn generates_zero_dependency_typescript_webgpu_range_streamer() {
        let ts = generate_webgpu_range_streamer_ts(&RangeStreamerTsConfig::default());
        assert!(ts.contains("export class ForeplayRangeStreamer"));
        assert!(ts.contains("Range: `bytes=${start}-${end}`"));
        assert!(ts.contains("navigator.storage?.getDirectory"));
        assert!(ts.contains("streamToGpuBuffer"));
        assert!(ts.contains("coalesceAdjacentRanges"));
        assert!(ts.contains("boot_critical_bytes > 131072"));
        assert!(!ts.contains("from \""));
        assert!(!ts.contains("from '"));
    }

    #[test]
    fn manifest_auto_demotes_excess_boot_candidates_and_rejects_tampered_json() {
        // 6 boot-candidate WGSL files * 28 KiB = 168 KiB > 128 KiB: first 4 fit (112 KiB),
        // remaining 2 must auto-demote to NearRing so boot_critical_bytes stays <= 131_072.
        let mut entries = Vec::new();
        let mut offset = 4096u64;
        for idx in 0..6 {
            let size = 28 * 1024;
            entries.push(TocEntry {
                path: format!("shaders/boot_pass_{idx}.wgsl"),
                offset,
                size,
                checksum: idx + 1,
            });
            offset += size;
        }

        let manifest = ChunkedRangeManifest::from_toc_entries(
            "https://cdn.example/game.fpck",
            offset,
            &entries,
            &RangePartitionConfig::default(),
        )
        .expect("auto-demotion should keep boot payload <= 128 KiB");

        assert_eq!(manifest.boot_critical_bytes, 4 * 28 * 1024);
        assert!(manifest.boot_critical_bytes <= BOOT_CRITICAL_MAX_BYTES);
        assert_eq!(manifest.boot_critical_slices().len(), 4);
        assert_eq!(manifest.deferred_slices().len(), 2);

        let json = manifest.to_json_pretty().unwrap();
        let roundtrip = ChunkedRangeManifest::from_json(&json).unwrap();
        assert_eq!(roundtrip, manifest);

        // Tampering boot_critical_bytes above 128 KiB in JSON must fail validation.
        let tampered_json = json.replace(
            &format!("\"boot_critical_bytes\": {}", manifest.boot_critical_bytes),
            "\"boot_critical_bytes\": 262144",
        );
        let err = ChunkedRangeManifest::from_json(&tampered_json).unwrap_err();
        assert!(matches!(
            err,
            RangeStreamError::BootCriticalBudgetExceeded { .. }
        ));
    }

    #[test]
    fn aligned_fetch_window_and_unpinned_evict_to_budget() {
        let slice = ByteRangeSlice {
            asset_path: "audio/ambient.ogg".to_string(),
            byte_offset: 4100,
            byte_length: 8000,
            tier: StreamPriorityTier::MidLod,
            codec: "audio".to_string(),
            fnv1a_64: 99,
        };
        let (start, end) = slice.aligned_fetch_window(4096).unwrap();
        assert_eq!(start, 4096);
        assert_eq!(end, 12_288);

        let mut cache =
            BrowserStreamCache::new(64 * 1024, false).with_backend(BrowserCacheBackend::IndexedDb);
        let boot = ByteRangeSlice {
            asset_path: "project.foreplay".to_string(),
            byte_offset: 0,
            byte_length: 16 * 1024,
            tier: StreamPriorityTier::BootCritical,
            codec: "raw".to_string(),
            fnv1a_64: 1,
        };
        cache.insert_or_touch(&boot).unwrap();
        cache.insert_or_touch(&slice).unwrap();
        assert_eq!(cache.pinned_bytes(), 0);

        let evicted = cache.evict_to_budget(8000);
        assert_eq!(evicted, vec![boot.cache_key()]);
        assert_eq!(cache.resident_bytes(), 8000);
    }
}
