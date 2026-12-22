// SPDX-License-Identifier: MPL-2.0
//! `.fpck-v2` 64-Byte-Aligned Zero-Parse Cartridge, `64 KiB` Procedural Micro-Cartridge,
//! and `200 GB+` Out-of-Core Virtual Page Residency Director (`MPL-2.0`).
//!
//! Covers Waves 21 & 24 (`#184`, `#193–#213`, `#241–#252`, `#314`):
//! 1. **64-Byte Cache-Line / GPU-Buffer Aligned `.fpck-v2` Format**
//!    ([`FpckV2SlabKind`], [`FpckV2TocEntry`], [`encode_fpck_v2_aligned`], [`FpckV2ZeroCopyView`]):
//!    - Full 64-bit byte offsets (`u64`) and 64-bit lengths scaling cleanly from a
//!      `<= 64 KiB` WebGPU micro-cartridge up to a `200 GB+` (`214,748,364,800`+ byte)
//!      AAA open-world archive with zero 32-bit truncation.
//!    - Every slab payload offset strictly satisfies `offset % 64 == 0` (`FPCK_V2_ALIGNMENT`),
//!      and dual FNV-1a-64 + CRC64-ECMA integrity checksums protect both the header/TOC and
//!      individual slab payloads.
//!    - [`FpckV2ZeroCopyView::mount_borrowed`] mounts in $O(1)$ header validation + $O(N_{\text{toc}})$
//!      directory verification with zero heap allocations and zero payload copies.
//! 2. **`64 KiB` Procedural Micro-Cartridge Expander** ([`Micro64KiBCartridge`]):
//!    - Packs an entire playable WebGPU/native micro-game (scene node hierarchy, procedural
//!      SDF/extruded geometry recipes, `Substrate`-compatible analytic PBR palette,
//!      zero-sample [`ModalResonatorBank`] / [`WaveguideStringVoice`] audio patches, and
//!      `FeelSpec` tuning knobs) into `< 4..16 KiB` (strictly `<= 65,536` bytes) and
//!      hydrates directly into a live [`IrScene`].
//! 3. **`200 GB+` Out-of-Core Virtual Page Residency Director** ([`OutOfCore200GbDirector`]):
//!    - Tracks `64 KiB` / `256 KiB` virtual pages across a `200 GB+` virtual address space
//!      inside strict physical RAM/VRAM working-set caps (e.g. `2 GiB` Steam Deck), pinning
//!      `BootCritical` and `HorizonImpostor` pages permanently while streaming `NearField`
//!      meshlet and `.fntc` pages via camera-velocity & FOV prediction and evicting cold pages.
//!
//! Zero `unsafe` code.

use std::collections::{BTreeMap, HashMap};

pub use foreplay_audio::SurfaceMaterialModalPreset;
use foreplay_audio::{ModalResonatorBank, WaveguideStringVoice};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_render::AnalyticMaterialPreset;
use serde::{Deserialize, Serialize};

/// Serde adapter for [`SurfaceMaterialModalPreset`] without modifying `foreplay-audio`.
pub mod modal_preset_serde {
    use super::{SurfaceMaterialModalPreset, decode_modal_preset, encode_modal_preset};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        val: &SurfaceMaterialModalPreset,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(encode_modal_preset(*val))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SurfaceMaterialModalPreset, D::Error> {
        let raw = u8::deserialize(deserializer)?;
        decode_modal_preset(raw).map_err(serde::de::Error::custom)
    }
}

use crate::embedded_pack::fnv1a_64;

/// 8-byte magic header for `.fpck-v2` 64-byte-aligned cartridges.
pub const FPCK_V2_MAGIC: [u8; 8] = *b"FPCKV2\0\0";

/// Format version for `.fpck-v2` containers.
pub const FPCK_V2_VERSION: u32 = 2;

/// Mandatory SIMD cache-line / WebGPU storage-buffer alignment in bytes (`64` B).
pub const FPCK_V2_ALIGNMENT: usize = 64;

/// Fixed 64-byte header size (1 cache line).
pub const FPCK_V2_HEADER_BYTES: usize = 64;

/// Fixed 64-byte TOC entry size (1 cache line per directory entry).
pub const FPCK_V2_TOC_ENTRY_BYTES: usize = 64;

/// Strict upper bound (`64 KiB` = `65,536` bytes) for WebGPU micro-cartridges (`#193`, `#197`, `#314`).
pub const MICRO_64KIB_MAX_BYTES: usize = 65_536;

/// Reference `200 GiB` virtual address space constant (`214,748,364,800` bytes).
pub const DEFAULT_200GB_VIRTUAL_BYTES: u64 = 200 * 1024 * 1024 * 1024;

/// Header flag: cartridge fits within `MICRO_64KIB_MAX_BYTES`.
pub const FPCK_V2_FLAG_MICRO_64KIB: u32 = 1 << 0;

/// Header flag: image uses a 64-bit sparse virtual TOC for `200 GB+` out-of-core streaming.
pub const FPCK_V2_FLAG_VIRTUAL_200GB_TOC: u32 = 1 << 1;

/// Semantic slab kinds inside a `.fpck-v2` archive.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FpckV2SlabKind {
    SceneSoaColumn = 1,
    MeshletPage = 2,
    Cwbvh8Blas = 3,
    FntcMaterialWeights = 4,
    WgslShaderMicro = 5,
    BobbinSm86Kernel = 6,
    MicroCartridgeScene = 7,
    ModalAudioPatchBank = 8,
    AnalyticPbrPalette = 9,
    OctahedralImpostorAtlas = 10,
    AclAnimationBank = 11,
    VatCrowdAtlas = 12,
    FeelSpecTable = 13,
    Custom = 255,
}

impl FpckV2SlabKind {
    /// Decode a raw `u16` discriminant into a [`FpckV2SlabKind`].
    #[inline]
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::SceneSoaColumn),
            2 => Some(Self::MeshletPage),
            3 => Some(Self::Cwbvh8Blas),
            4 => Some(Self::FntcMaterialWeights),
            5 => Some(Self::WgslShaderMicro),
            6 => Some(Self::BobbinSm86Kernel),
            7 => Some(Self::MicroCartridgeScene),
            8 => Some(Self::ModalAudioPatchBank),
            9 => Some(Self::AnalyticPbrPalette),
            10 => Some(Self::OctahedralImpostorAtlas),
            11 => Some(Self::AclAnimationBank),
            12 => Some(Self::VatCrowdAtlas),
            13 => Some(Self::FeelSpecTable),
            255 => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Errors produced when encoding, mounting, verifying, or hydrating `.fpck-v2` cartridges.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FpckV2Error {
    #[error("buffer too small: {actual} bytes (minimum {minimum})")]
    BufferTooSmall { actual: usize, minimum: usize },

    #[error("invalid .fpck-v2 magic header")]
    InvalidMagic,

    #[error("unsupported .fpck-v2 version: {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },

    #[error("header CRC64 mismatch: expected {expected:#018x}, computed {computed:#018x}")]
    HeaderChecksumMismatch { expected: u64, computed: u64 },

    #[error("TOC FNV-1a checksum mismatch: expected {expected:#018x}, computed {computed:#018x}")]
    TocChecksumMismatch { expected: u64, computed: u64 },

    #[error(
        "archive length mismatch: header declares {declared} bytes, mounted slice has {actual}"
    )]
    ArchiveLengthMismatch { declared: u64, actual: usize },

    #[error("TOC bounds invalid or overflowed")]
    InvalidTocBounds,

    #[error("unknown slab kind discriminant: {0}")]
    UnknownSlabKind(u16),

    #[error(
        "slab alignment invalid for slab {slab_id}: offset={offset} alignment={alignment} (must be multiple of 64)"
    )]
    MisalignedSlab {
        slab_id: u32,
        offset: u64,
        alignment: u32,
    },

    #[error("slab {slab_id} out of bounds: offset={offset}, length={length}, limit={limit}")]
    SlabOutOfBounds {
        slab_id: u32,
        offset: u64,
        length: u64,
        limit: u64,
    },

    #[error(
        "slab {slab_id} integrity check failed ({algorithm}): expected {expected:#018x}, computed {computed:#018x}"
    )]
    SlabIntegrityMismatch {
        slab_id: u32,
        algorithm: &'static str,
        expected: u64,
        computed: u64,
    },

    #[error("numeric overflow while computing 64-bit .fpck-v2 layout")]
    OffsetOverflow,

    #[error("missing required micro-cartridge slab: {0:?}")]
    MissingMicroSlab(FpckV2SlabKind),

    #[error("corrupt micro-cartridge binary payload: {0}")]
    CorruptMicroPayload(String),

    #[error("64 KiB micro-cartridge budget exceeded: {actual_bytes} > {max_bytes}")]
    MicroCartridgeBudgetExceeded {
        actual_bytes: usize,
        max_bytes: usize,
    },

    #[error("pinned pages ({needed_bytes} B) exceed physical budget ({budget_bytes} B)")]
    PinnedBudgetExceeded {
        needed_bytes: u64,
        budget_bytes: u64,
    },
}

/// Deterministic CRC64-ECMA-182 checksum (polynomial `0xC96C_5795_D787_0F42` reflected).
#[must_use]
pub fn crc64_ecma(bytes: &[u8]) -> u64 {
    const POLY_REFLECTED: u64 = 0xC96C_5795_D787_0F42;
    let mut crc = !0u64;
    for &b in bytes {
        crc ^= u64::from(b);
        for _ in 0..8 {
            let lsb = crc & 1;
            crc >>= 1;
            if lsb != 0 {
                crc ^= POLY_REFLECTED;
            }
        }
    }
    !crc
}

/// 64-byte cache-line-aligned directory entry inside a `.fpck-v2` image.
///
/// Supports full 64-bit offsets (`u64`) and 64-bit lengths (`u64`) for `200 GB+` archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpckV2TocEntry {
    pub kind: FpckV2SlabKind,
    pub flags: u16,
    pub slab_id: u32,
    pub offset: u64,
    pub length: u64,
    pub uncompressed_length: u64,
    pub fnv1a_64: u64,
    pub crc64: u64,
    pub virtual_offset: u64,
    pub alignment: u32,
    pub element_count: u32,
}

impl FpckV2TocEntry {
    /// Encode into its canonical 64-byte little-endian layout.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; FPCK_V2_TOC_ENTRY_BYTES] {
        let mut out = [0u8; FPCK_V2_TOC_ENTRY_BYTES];
        out[0..2].copy_from_slice(&(self.kind as u16).to_le_bytes());
        out[2..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.slab_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.offset.to_le_bytes());
        out[16..24].copy_from_slice(&self.length.to_le_bytes());
        out[24..32].copy_from_slice(&self.uncompressed_length.to_le_bytes());
        out[32..40].copy_from_slice(&self.fnv1a_64.to_le_bytes());
        out[40..48].copy_from_slice(&self.crc64.to_le_bytes());
        out[48..56].copy_from_slice(&self.virtual_offset.to_le_bytes());
        out[56..60].copy_from_slice(&self.alignment.to_le_bytes());
        out[60..64].copy_from_slice(&self.element_count.to_le_bytes());
        out
    }

    /// Decode a 64-byte little-endian slice into a [`FpckV2TocEntry`].
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, FpckV2Error> {
        if bytes.len() < FPCK_V2_TOC_ENTRY_BYTES {
            return Err(FpckV2Error::InvalidTocBounds);
        }
        let raw_kind = read_u16_le(bytes, 0);
        let kind =
            FpckV2SlabKind::from_u16(raw_kind).ok_or(FpckV2Error::UnknownSlabKind(raw_kind))?;
        Ok(Self {
            kind,
            flags: read_u16_le(bytes, 2),
            slab_id: read_u32_le(bytes, 4),
            offset: read_u64_le(bytes, 8),
            length: read_u64_le(bytes, 16),
            uncompressed_length: read_u64_le(bytes, 24),
            fnv1a_64: read_u64_le(bytes, 32),
            crc64: read_u64_le(bytes, 40),
            virtual_offset: read_u64_le(bytes, 48),
            alignment: read_u32_le(bytes, 56),
            element_count: read_u32_le(bytes, 60),
        })
    }
}

/// Input slab descriptor for [`encode_fpck_v2_aligned`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FpckV2SlabInput<'a> {
    pub kind: FpckV2SlabKind,
    pub slab_id: u32,
    pub flags: u16,
    pub element_count: u32,
    pub alignment: u32,
    pub virtual_offset: u64,
    pub payload: &'a [u8],
}

impl<'a> FpckV2SlabInput<'a> {
    /// Construct a 64-byte-aligned slab input with default flags and element count `1`.
    #[must_use]
    pub const fn new(kind: FpckV2SlabKind, slab_id: u32, payload: &'a [u8]) -> Self {
        Self {
            kind,
            slab_id,
            flags: 0,
            element_count: 1,
            alignment: FPCK_V2_ALIGNMENT as u32,
            virtual_offset: 0,
            payload,
        }
    }
}

/// Virtual slab specification for encoding sparse `200 GB+` 64-bit `.fpck-v2` TOC manifests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpckV2VirtualSlabSpec {
    pub kind: FpckV2SlabKind,
    pub slab_id: u32,
    pub flags: u16,
    pub element_count: u32,
    pub alignment: u32,
    pub byte_len: u64,
    pub content_fnv1a_64: u64,
    pub content_crc64: u64,
}

/// Encode slabs into a 64-byte cache-line-aligned `.fpck-v2` binary container.
///
/// Every slab payload offset strictly satisfies `offset % 64 == 0` (and honors higher
/// power-of-two alignments such as `4096` or `65536` when requested).
pub fn encode_fpck_v2_aligned(
    slabs: &[FpckV2SlabInput<'_>],
    flags: u32,
) -> Result<Vec<u8>, FpckV2Error> {
    let toc_offset = FPCK_V2_HEADER_BYTES as u64;
    let toc_bytes_len = slabs
        .len()
        .checked_mul(FPCK_V2_TOC_ENTRY_BYTES)
        .ok_or(FpckV2Error::OffsetOverflow)?;
    let first_payload_start = align_up_usize(
        FPCK_V2_HEADER_BYTES
            .checked_add(toc_bytes_len)
            .ok_or(FpckV2Error::OffsetOverflow)?,
        FPCK_V2_ALIGNMENT,
    )?;

    let mut total_size = first_payload_start;
    let mut entries = Vec::with_capacity(slabs.len());

    for slab in slabs {
        let align = normalize_slab_alignment(slab.alignment)?;
        let aligned_offset = align_up_usize(total_size, align)?;
        let len_u64 = slab.payload.len() as u64;
        let v_off = if slab.virtual_offset == 0 {
            aligned_offset as u64
        } else {
            slab.virtual_offset
        };

        entries.push(FpckV2TocEntry {
            kind: slab.kind,
            flags: slab.flags,
            slab_id: slab.slab_id,
            offset: aligned_offset as u64,
            length: len_u64,
            uncompressed_length: len_u64,
            fnv1a_64: fnv1a_64(slab.payload),
            crc64: crc64_ecma(slab.payload),
            virtual_offset: v_off,
            alignment: align as u32,
            element_count: slab.element_count,
        });

        total_size = aligned_offset
            .checked_add(slab.payload.len())
            .ok_or(FpckV2Error::OffsetOverflow)?;
    }
    total_size = align_up_usize(total_size, FPCK_V2_ALIGNMENT)?;

    let mut out = vec![0u8; total_size];
    for (idx, (slab, entry)) in slabs.iter().zip(entries.iter()).enumerate() {
        let toc_pos = FPCK_V2_HEADER_BYTES + idx * FPCK_V2_TOC_ENTRY_BYTES;
        out[toc_pos..toc_pos + FPCK_V2_TOC_ENTRY_BYTES].copy_from_slice(&entry.to_le_bytes());

        let payload_start = entry.offset as usize;
        let payload_end = payload_start + slab.payload.len();
        out[payload_start..payload_end].copy_from_slice(slab.payload);
    }

    let virtual_span = entries
        .iter()
        .map(|e| e.virtual_offset.saturating_add(e.length))
        .max()
        .unwrap_or(total_size as u64)
        .max(total_size as u64);

    write_fpck_v2_header(
        &mut out,
        flags,
        slabs.len() as u32,
        FPCK_V2_ALIGNMENT as u32,
        toc_offset,
        total_size as u64,
        virtual_span,
    )?;

    Ok(out)
}

/// Encode a compact `.fpck-v2` virtual TOC header image describing `200 GB+` (`u64`)
/// aligned offsets without allocating multi-hundred-GB buffers in RAM.
pub fn encode_fpck_v2_virtual_toc(
    specs: &[FpckV2VirtualSlabSpec],
    base_virtual_offset: u64,
) -> Result<Vec<u8>, FpckV2Error> {
    let toc_offset = FPCK_V2_HEADER_BYTES as u64;
    let toc_bytes_len = specs
        .len()
        .checked_mul(FPCK_V2_TOC_ENTRY_BYTES)
        .ok_or(FpckV2Error::OffsetOverflow)?;
    let header_and_toc_bytes = align_up_usize(
        FPCK_V2_HEADER_BYTES
            .checked_add(toc_bytes_len)
            .ok_or(FpckV2Error::OffsetOverflow)?,
        FPCK_V2_ALIGNMENT,
    )?;

    let mut cursor_u64 = align_up_u64(
        base_virtual_offset.max(header_and_toc_bytes as u64),
        FPCK_V2_ALIGNMENT as u64,
    )?;
    let mut out = vec![0u8; header_and_toc_bytes];

    for (idx, spec) in specs.iter().enumerate() {
        let align = u64::from(normalize_slab_alignment(spec.alignment)? as u32);
        let offset = align_up_u64(cursor_u64, align)?;
        let entry = FpckV2TocEntry {
            kind: spec.kind,
            flags: spec.flags,
            slab_id: spec.slab_id,
            offset,
            length: spec.byte_len,
            uncompressed_length: spec.byte_len,
            fnv1a_64: spec.content_fnv1a_64,
            crc64: spec.content_crc64,
            virtual_offset: offset,
            alignment: align as u32,
            element_count: spec.element_count,
        };
        let toc_pos = FPCK_V2_HEADER_BYTES + idx * FPCK_V2_TOC_ENTRY_BYTES;
        out[toc_pos..toc_pos + FPCK_V2_TOC_ENTRY_BYTES].copy_from_slice(&entry.to_le_bytes());
        cursor_u64 = offset
            .checked_add(spec.byte_len)
            .ok_or(FpckV2Error::OffsetOverflow)?;
    }

    let total_virtual_bytes = align_up_u64(cursor_u64, FPCK_V2_ALIGNMENT as u64)?;
    write_fpck_v2_header(
        &mut out,
        FPCK_V2_FLAG_VIRTUAL_200GB_TOC,
        specs.len() as u32,
        FPCK_V2_ALIGNMENT as u32,
        toc_offset,
        total_virtual_bytes,
        total_virtual_bytes,
    )?;

    Ok(out)
}

/// Zero-copy borrowed view over an encoded `.fpck-v2` archive (or virtual `200 GB+` TOC).
#[derive(Clone, Copy, Debug)]
pub struct FpckV2ZeroCopyView<'a> {
    bytes: &'a [u8],
    version: u32,
    flags: u32,
    toc_count: usize,
    toc_offset: usize,
    total_archive_bytes: u64,
    virtual_address_space_bytes: u64,
}

impl<'a> FpckV2ZeroCopyView<'a> {
    /// Mount a `.fpck-v2` byte slice directly in $O(1)$ without copying or allocating payloads.
    ///
    /// Validates the 64-byte header, header CRC64-ECMA, TOC FNV-1a-64 checksum, and every
    /// TOC entry's 64-byte alignment and archive bounds.
    pub fn mount_borrowed(bytes: &'a [u8]) -> Result<Self, FpckV2Error> {
        Self::mount_internal(bytes, false)
    }

    /// Mount a `.fpck-v2` virtual TOC header (`200 GB+` 64-bit offsets) without requiring all
    /// virtual slab bytes to be resident in the borrowed slice.
    pub fn mount_virtual_toc(bytes: &'a [u8]) -> Result<Self, FpckV2Error> {
        Self::mount_internal(bytes, true)
    }

    fn mount_internal(bytes: &'a [u8], allow_virtual_toc: bool) -> Result<Self, FpckV2Error> {
        if bytes.len() < FPCK_V2_HEADER_BYTES {
            return Err(FpckV2Error::BufferTooSmall {
                actual: bytes.len(),
                minimum: FPCK_V2_HEADER_BYTES,
            });
        }
        if bytes[0..8] != FPCK_V2_MAGIC {
            return Err(FpckV2Error::InvalidMagic);
        }

        let version = read_u32_le(bytes, 8);
        if version != FPCK_V2_VERSION {
            return Err(FpckV2Error::UnsupportedVersion {
                found: version,
                expected: FPCK_V2_VERSION,
            });
        }

        let flags = read_u32_le(bytes, 12);
        let toc_count = read_u32_le(bytes, 16) as usize;
        let header_align = read_u32_le(bytes, 20);
        if header_align < FPCK_V2_ALIGNMENT as u32
            || !header_align.is_power_of_two()
            || !header_align.is_multiple_of(FPCK_V2_ALIGNMENT as u32)
        {
            return Err(FpckV2Error::MisalignedSlab {
                slab_id: 0,
                offset: 0,
                alignment: header_align,
            });
        }

        let toc_offset_u64 = read_u64_le(bytes, 24);
        let total_archive_bytes = read_u64_le(bytes, 32);
        let virtual_address_space_bytes = read_u64_le(bytes, 40);
        let expected_header_crc64 = read_u64_le(bytes, 48);
        let expected_toc_fnv1a = read_u64_le(bytes, 56);

        let is_virtual = allow_virtual_toc && (flags & FPCK_V2_FLAG_VIRTUAL_200GB_TOC != 0);
        if !is_virtual && total_archive_bytes != bytes.len() as u64 {
            return Err(FpckV2Error::ArchiveLengthMismatch {
                declared: total_archive_bytes,
                actual: bytes.len(),
            });
        }

        let toc_offset =
            usize::try_from(toc_offset_u64).map_err(|_| FpckV2Error::InvalidTocBounds)?;
        if !toc_offset.is_multiple_of(FPCK_V2_ALIGNMENT) {
            return Err(FpckV2Error::InvalidTocBounds);
        }
        let toc_bytes_len = toc_count
            .checked_mul(FPCK_V2_TOC_ENTRY_BYTES)
            .ok_or(FpckV2Error::InvalidTocBounds)?;
        let toc_end = toc_offset
            .checked_add(toc_bytes_len)
            .ok_or(FpckV2Error::InvalidTocBounds)?;
        if toc_offset < FPCK_V2_HEADER_BYTES || toc_end > bytes.len() {
            return Err(FpckV2Error::InvalidTocBounds);
        }

        let computed_toc_fnv1a = fnv1a_64(&bytes[toc_offset..toc_end]);
        if computed_toc_fnv1a != expected_toc_fnv1a {
            return Err(FpckV2Error::TocChecksumMismatch {
                expected: expected_toc_fnv1a,
                computed: computed_toc_fnv1a,
            });
        }

        let computed_header_crc64 = compute_header_crc64(&bytes[0..FPCK_V2_HEADER_BYTES]);
        if computed_header_crc64 != expected_header_crc64 {
            return Err(FpckV2Error::HeaderChecksumMismatch {
                expected: expected_header_crc64,
                computed: computed_header_crc64,
            });
        }

        let limit = if is_virtual {
            total_archive_bytes
        } else {
            bytes.len() as u64
        };

        for idx in 0..toc_count {
            let start = toc_offset + idx * FPCK_V2_TOC_ENTRY_BYTES;
            let entry =
                FpckV2TocEntry::from_le_bytes(&bytes[start..start + FPCK_V2_TOC_ENTRY_BYTES])?;
            if entry.alignment < FPCK_V2_ALIGNMENT as u32
                || !entry.alignment.is_power_of_two()
                || !entry.offset.is_multiple_of(FPCK_V2_ALIGNMENT as u64)
                || !entry.offset.is_multiple_of(u64::from(entry.alignment))
            {
                return Err(FpckV2Error::MisalignedSlab {
                    slab_id: entry.slab_id,
                    offset: entry.offset,
                    alignment: entry.alignment,
                });
            }
            let end = entry
                .offset
                .checked_add(entry.length)
                .ok_or(FpckV2Error::OffsetOverflow)?;
            if end > limit {
                return Err(FpckV2Error::SlabOutOfBounds {
                    slab_id: entry.slab_id,
                    offset: entry.offset,
                    length: entry.length,
                    limit,
                });
            }
        }

        Ok(Self {
            bytes,
            version,
            flags,
            toc_count,
            toc_offset,
            total_archive_bytes,
            virtual_address_space_bytes,
        })
    }

    /// Format version declared in header (`2`).
    #[inline]
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Header flags bitmask.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Number of TOC directory entries.
    #[inline]
    #[must_use]
    pub const fn slab_count(&self) -> usize {
        self.toc_count
    }

    /// Declared 64-bit total archive size in bytes (`200 GB+` safe).
    #[inline]
    #[must_use]
    pub const fn total_archive_bytes(&self) -> u64 {
        self.total_archive_bytes
    }

    /// Declared 64-bit virtual address space span in bytes.
    #[inline]
    #[must_use]
    pub const fn virtual_address_space_bytes(&self) -> u64 {
        self.virtual_address_space_bytes
    }

    /// Read the `index`-th [`FpckV2TocEntry`] in $O(1)$.
    #[must_use]
    pub fn toc_entry(&self, index: usize) -> Option<FpckV2TocEntry> {
        if index >= self.toc_count {
            return None;
        }
        let start = self.toc_offset + index * FPCK_V2_TOC_ENTRY_BYTES;
        FpckV2TocEntry::from_le_bytes(&self.bytes[start..start + FPCK_V2_TOC_ENTRY_BYTES]).ok()
    }

    /// Find the first [`FpckV2TocEntry`] matching `(kind, slab_id)`.
    #[must_use]
    pub fn find_entry(
        &self,
        kind: FpckV2SlabKind,
        slab_id: u32,
    ) -> Option<(usize, FpckV2TocEntry)> {
        for idx in 0..self.toc_count {
            if let Some(entry) = self.toc_entry(idx)
                && entry.kind == kind
                && entry.slab_id == slab_id
            {
                return Some((idx, entry));
            }
        }
        None
    }

    /// Return a direct zero-copy `&'a [u8]` slice for TOC index `index`.
    pub fn slab_bytes_by_index(&self, index: usize) -> Result<&'a [u8], FpckV2Error> {
        let entry = self.toc_entry(index).ok_or(FpckV2Error::InvalidTocBounds)?;
        let start = usize::try_from(entry.offset).map_err(|_| FpckV2Error::OffsetOverflow)?;
        let len = usize::try_from(entry.length).map_err(|_| FpckV2Error::OffsetOverflow)?;
        let end = start.checked_add(len).ok_or(FpckV2Error::OffsetOverflow)?;
        self.bytes
            .get(start..end)
            .ok_or(FpckV2Error::SlabOutOfBounds {
                slab_id: entry.slab_id,
                offset: entry.offset,
                length: entry.length,
                limit: self.bytes.len() as u64,
            })
    }

    /// Return a direct zero-copy `&'a [u8]` slice after verifying FNV-1a-64 and CRC64-ECMA.
    pub fn slab_bytes_verified(
        &self,
        kind: FpckV2SlabKind,
        slab_id: u32,
    ) -> Result<&'a [u8], FpckV2Error> {
        let (idx, entry) = self
            .find_entry(kind, slab_id)
            .ok_or(FpckV2Error::MissingMicroSlab(kind))?;
        let slice = self.slab_bytes_by_index(idx)?;
        let actual_fnv = fnv1a_64(slice);
        if actual_fnv != entry.fnv1a_64 {
            return Err(FpckV2Error::SlabIntegrityMismatch {
                slab_id: entry.slab_id,
                algorithm: "FNV-1a-64",
                expected: entry.fnv1a_64,
                computed: actual_fnv,
            });
        }
        let actual_crc = crc64_ecma(slice);
        if actual_crc != entry.crc64 {
            return Err(FpckV2Error::SlabIntegrityMismatch {
                slab_id: entry.slab_id,
                algorithm: "CRC64-ECMA",
                expected: entry.crc64,
                computed: actual_crc,
            });
        }
        Ok(slice)
    }

    /// Verify every slab payload in the mounted slice against both FNV-1a-64 and CRC64-ECMA.
    pub fn verify_all_slabs(&self) -> Result<(), FpckV2Error> {
        for idx in 0..self.toc_count {
            let entry = self.toc_entry(idx).ok_or(FpckV2Error::InvalidTocBounds)?;
            let slice = self.slab_bytes_by_index(idx)?;
            let actual_fnv = fnv1a_64(slice);
            if actual_fnv != entry.fnv1a_64 {
                return Err(FpckV2Error::SlabIntegrityMismatch {
                    slab_id: entry.slab_id,
                    algorithm: "FNV-1a-64",
                    expected: entry.fnv1a_64,
                    computed: actual_fnv,
                });
            }
            let actual_crc = crc64_ecma(slice);
            if actual_crc != entry.crc64 {
                return Err(FpckV2Error::SlabIntegrityMismatch {
                    slab_id: entry.slab_id,
                    algorithm: "CRC64-ECMA",
                    expected: entry.crc64,
                    computed: actual_crc,
                });
            }
        }
        Ok(())
    }

    /// Verify that every TOC entry offset is strictly 64-byte aligned (`offset % 64 == 0`).
    #[must_use]
    pub fn verify_64_byte_alignment(&self) -> bool {
        (0..self.toc_count).all(|idx| {
            self.toc_entry(idx)
                .is_some_and(|e| e.offset.is_multiple_of(FPCK_V2_ALIGNMENT as u64))
        })
    }
}

// ============================================================================
// 2. 64 KiB Micro-Cartridge Procedural Scene Expander
// ============================================================================

/// Node class tag stored compactly inside a [`MicroSceneNode`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MicroNodeClass {
    Node3D = 0,
    MeshInstance3D = 1,
    CharacterBody3D = 2,
    Camera3D = 3,
    DirectionalLight3D = 4,
    AudioStreamPlayer3D = 5,
    WorldEnvironment = 6,
}

impl MicroNodeClass {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Node3D),
            1 => Some(Self::MeshInstance3D),
            2 => Some(Self::CharacterBody3D),
            3 => Some(Self::Camera3D),
            4 => Some(Self::DirectionalLight3D),
            5 => Some(Self::AudioStreamPlayer3D),
            6 => Some(Self::WorldEnvironment),
            _ => None,
        }
    }

    /// Canonical Godot/Foreplay IR class name.
    #[inline]
    #[must_use]
    pub const fn ir_class_name(self) -> &'static str {
        match self {
            Self::Node3D => "Node3D",
            Self::MeshInstance3D => "MeshInstance3D",
            Self::CharacterBody3D => "CharacterBody3D",
            Self::Camera3D => "Camera3D",
            Self::DirectionalLight3D => "DirectionalLight3D",
            Self::AudioStreamPlayer3D => "AudioStreamPlayer3D",
            Self::WorldEnvironment => "WorldEnvironment",
        }
    }
}

/// Procedural SDF or extruded geometry primitive compiled in `< 32` bytes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MicroProceduralShape {
    SdfSphere = 0,
    SdfRoundedBox = 1,
    SdfCapsule = 2,
    SdfTorus = 3,
    ExtrudedRailSpline = 4,
    AnalyticTerrainGrid = 5,
}

impl MicroProceduralShape {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SdfSphere),
            1 => Some(Self::SdfRoundedBox),
            2 => Some(Self::SdfCapsule),
            3 => Some(Self::SdfTorus),
            4 => Some(Self::ExtrudedRailSpline),
            5 => Some(Self::AnalyticTerrainGrid),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SdfSphere => "sdf_sphere",
            Self::SdfRoundedBox => "sdf_rounded_box",
            Self::SdfCapsule => "sdf_capsule",
            Self::SdfTorus => "sdf_torus",
            Self::ExtrudedRailSpline => "extruded_rail_spline",
            Self::AnalyticTerrainGrid => "analytic_terrain_grid",
        }
    }
}

/// Compact procedural geometry recipe replacing multi-MB triangle meshes inside `64 KiB` builds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroGeometryRecipe {
    pub recipe_id: u16,
    pub shape: MicroProceduralShape,
    pub subdivisions: u8,
    pub half_extents: [f32; 3],
    pub corner_radius: f32,
    pub twist_rad: f32,
}

/// Compact `Substrate`-compatible analytic PBR palette entry (`0` texture bytes).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroAnalyticPbrEntry {
    pub palette_id: u8,
    pub preset: AnalyticMaterialPreset,
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub clear_coat: f32,
}

/// Zero-sample physical-modeling audio patch kind (`ModalResonatorBank` or `WaveguideStringVoice`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MicroAudioPatchKind {
    ModalResonator = 0,
    WaveguideString = 1,
}

/// Zero-sample audio synthesis recipe (`16–20` bytes instead of multi-MB `.wav` banks).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroAudioPatch {
    pub patch_id: u16,
    pub kind: MicroAudioPatchKind,
    #[serde(with = "modal_preset_serde")]
    pub modal_preset: SurfaceMaterialModalPreset,
    pub frequency_hz: f32,
    pub brightness: f32,
    pub decay_seconds: f32,
    pub size_scale: f32,
}

impl MicroAudioPatch {
    /// Hydrate a live [`ModalResonatorBank`] from this micro-patch with zero `.wav` files.
    #[must_use]
    pub fn instantiate_modal_bank(&self, sample_rate: f32) -> ModalResonatorBank {
        ModalResonatorBank::new(sample_rate, self.modal_preset)
    }

    /// Hydrate a live [`WaveguideStringVoice`] tuned to this micro-patch's parameters.
    #[must_use]
    pub fn instantiate_waveguide_voice(&self, sample_rate: f32) -> WaveguideStringVoice {
        let mut voice = WaveguideStringVoice::new(sample_rate);
        voice.configure_tuning(self.frequency_hz, self.brightness, self.decay_seconds);
        voice
    }
}

/// Compact `FeelSpec` physics/gameplay override stored in the micro-cartridge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroFeelSpecEntry {
    pub key: String,
    pub value: f32,
    pub min: f32,
    pub max: f32,
}

/// Compact binary scene node inside a [`Micro64KiBCartridge`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroSceneNode {
    pub node_index: u16,
    pub parent_index: Option<u16>,
    pub class: MicroNodeClass,
    pub recipe_id: u16,
    pub material_id: u8,
    pub audio_patch_id: u16,
    pub position: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub scale: [f32; 3],
    pub name: String,
}

/// Complete playable WebGPU/native micro-game packed into `< 4..16 KiB` (`<= 65,536` bytes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Micro64KiBCartridge {
    pub scene_name: String,
    pub nodes: Vec<MicroSceneNode>,
    pub geometry_recipes: Vec<MicroGeometryRecipe>,
    pub material_palette: Vec<MicroAnalyticPbrEntry>,
    pub audio_patches: Vec<MicroAudioPatch>,
    pub feel_specs: Vec<MicroFeelSpecEntry>,
}

impl Micro64KiBCartridge {
    /// Construct a representative playable micro-game cartridge (player, SDF rails, terrain,
    /// `Substrate` analytic PBR palette, zero-sample modal/waveguide audio, and `FeelSpec` table).
    #[must_use]
    pub fn sample_playable_micro_game(scene_name: impl Into<String>) -> Self {
        let nodes = vec![
            MicroSceneNode {
                node_index: 0,
                parent_index: None,
                class: MicroNodeClass::WorldEnvironment,
                recipe_id: 0,
                material_id: 0,
                audio_patch_id: 0,
                position: [0.0, 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: "SkyWorld".to_string(),
            },
            MicroSceneNode {
                node_index: 1,
                parent_index: Some(0),
                class: MicroNodeClass::DirectionalLight3D,
                recipe_id: 0,
                material_id: 0,
                audio_patch_id: 0,
                position: [0.0, 40.0, 12.0],
                rotation_quat: [-0.35, 0.25, 0.1, 0.89],
                scale: [1.0, 1.0, 1.0],
                name: "SunKey".to_string(),
            },
            MicroSceneNode {
                node_index: 2,
                parent_index: Some(0),
                class: MicroNodeClass::MeshInstance3D,
                recipe_id: 1,
                material_id: 1,
                audio_patch_id: 1,
                position: [0.0, -0.5, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: "PlazaFloor".to_string(),
            },
            MicroSceneNode {
                node_index: 3,
                parent_index: Some(0),
                class: MicroNodeClass::MeshInstance3D,
                recipe_id: 2,
                material_id: 2,
                audio_patch_id: 0,
                position: [4.5, 1.1, -6.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: "GrindRailA".to_string(),
            },
            MicroSceneNode {
                node_index: 4,
                parent_index: Some(0),
                class: MicroNodeClass::CharacterBody3D,
                recipe_id: 3,
                material_id: 3,
                audio_patch_id: 2,
                position: [0.0, 1.2, 4.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: "MicroSurfer".to_string(),
            },
            MicroSceneNode {
                node_index: 5,
                parent_index: Some(4),
                class: MicroNodeClass::Camera3D,
                recipe_id: 0,
                material_id: 0,
                audio_patch_id: 0,
                position: [0.0, 2.4, 6.2],
                rotation_quat: [-0.12, 0.0, 0.0, 0.99],
                scale: [1.0, 1.0, 1.0],
                name: "FollowCam".to_string(),
            },
            MicroSceneNode {
                node_index: 6,
                parent_index: Some(4),
                class: MicroNodeClass::AudioStreamPlayer3D,
                recipe_id: 0,
                material_id: 0,
                audio_patch_id: 2,
                position: [0.0, 0.1, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: "ModalFoleyRig".to_string(),
            },
        ];

        let geometry_recipes = vec![
            MicroGeometryRecipe {
                recipe_id: 1,
                shape: MicroProceduralShape::AnalyticTerrainGrid,
                subdivisions: 24,
                half_extents: [128.0, 4.0, 128.0],
                corner_radius: 0.0,
                twist_rad: 0.0,
            },
            MicroGeometryRecipe {
                recipe_id: 2,
                shape: MicroProceduralShape::ExtrudedRailSpline,
                subdivisions: 16,
                half_extents: [0.08, 0.08, 12.0],
                corner_radius: 0.03,
                twist_rad: 0.15,
            },
            MicroGeometryRecipe {
                recipe_id: 3,
                shape: MicroProceduralShape::SdfCapsule,
                subdivisions: 12,
                half_extents: [0.35, 0.9, 0.35],
                corner_radius: 0.35,
                twist_rad: 0.0,
            },
            MicroGeometryRecipe {
                recipe_id: 4,
                shape: MicroProceduralShape::SdfRoundedBox,
                subdivisions: 8,
                half_extents: [3.0, 1.5, 3.0],
                corner_radius: 0.12,
                twist_rad: 0.0,
            },
        ];

        let material_palette = vec![
            MicroAnalyticPbrEntry {
                palette_id: 0,
                preset: AnalyticMaterialPreset::Stone,
                base_color: [0.55, 0.54, 0.52],
                roughness: 0.78,
                metallic: 0.0,
                clear_coat: 0.0,
            },
            MicroAnalyticPbrEntry {
                palette_id: 1,
                preset: AnalyticMaterialPreset::Asphalt,
                base_color: [0.18, 0.19, 0.21],
                roughness: 0.65,
                metallic: 0.0,
                clear_coat: 0.12,
            },
            MicroAnalyticPbrEntry {
                palette_id: 2,
                preset: AnalyticMaterialPreset::RustMetal,
                base_color: [0.76, 0.78, 0.82],
                roughness: 0.24,
                metallic: 0.94,
                clear_coat: 0.35,
            },
            MicroAnalyticPbrEntry {
                palette_id: 3,
                preset: AnalyticMaterialPreset::Foliage,
                base_color: [0.14, 0.72, 0.65],
                roughness: 0.38,
                metallic: 0.15,
                clear_coat: 0.65,
            },
        ];

        let audio_patches = vec![
            MicroAudioPatch {
                patch_id: 0,
                kind: MicroAudioPatchKind::ModalResonator,
                modal_preset: SurfaceMaterialModalPreset::TemperedSteel,
                frequency_hz: 420.0,
                brightness: 0.85,
                decay_seconds: 1.4,
                size_scale: 0.9,
            },
            MicroAudioPatch {
                patch_id: 1,
                kind: MicroAudioPatchKind::ModalResonator,
                modal_preset: SurfaceMaterialModalPreset::WetConcrete,
                frequency_hz: 110.0,
                brightness: 0.40,
                decay_seconds: 0.45,
                size_scale: 1.25,
            },
            MicroAudioPatch {
                patch_id: 2,
                kind: MicroAudioPatchKind::WaveguideString,
                modal_preset: SurfaceMaterialModalPreset::CarbonFiberBoard,
                frequency_hz: 196.0,
                brightness: 0.72,
                decay_seconds: 2.2,
                size_scale: 1.0,
            },
        ];

        let feel_specs = vec![
            MicroFeelSpecEntry {
                key: "skate.pop_impulse".to_string(),
                value: 6.8,
                min: 2.0,
                max: 14.0,
            },
            MicroFeelSpecEntry {
                key: "physics.gravity".to_string(),
                value: 9.81,
                min: 1.0,
                max: 30.0,
            },
            MicroFeelSpecEntry {
                key: "camera.fov_deg".to_string(),
                value: 74.0,
                min: 50.0,
                max: 110.0,
            },
            MicroFeelSpecEntry {
                key: "render.vrs_scale".to_string(),
                value: 0.67,
                min: 0.50,
                max: 1.00,
            },
        ];

        Self {
            scene_name: scene_name.into(),
            nodes,
            geometry_recipes,
            material_palette,
            audio_patches,
            feel_specs,
        }
    }

    /// Encode this micro-game into a 64-byte-aligned `.fpck-v2` cartridge image,
    /// strictly enforcing `total_bytes <= MICRO_64KIB_MAX_BYTES` (`65,536` bytes).
    pub fn encode_fpck_v2(&self) -> Result<Vec<u8>, FpckV2Error> {
        let scene_slab = self.encode_scene_nodes_blob()?;
        let geom_slab = self.encode_geometry_blob();
        let mat_slab = self.encode_materials_blob();
        let audio_slab = self.encode_audio_blob();
        let feel_slab = self.encode_feel_blob()?;

        let inputs = [
            FpckV2SlabInput {
                kind: FpckV2SlabKind::MicroCartridgeScene,
                slab_id: 0,
                flags: 0,
                element_count: self.nodes.len() as u32,
                alignment: FPCK_V2_ALIGNMENT as u32,
                virtual_offset: 0,
                payload: &scene_slab,
            },
            FpckV2SlabInput {
                kind: FpckV2SlabKind::MeshletPage,
                slab_id: 0,
                flags: 0,
                element_count: self.geometry_recipes.len() as u32,
                alignment: FPCK_V2_ALIGNMENT as u32,
                virtual_offset: 0,
                payload: &geom_slab,
            },
            FpckV2SlabInput {
                kind: FpckV2SlabKind::AnalyticPbrPalette,
                slab_id: 0,
                flags: 0,
                element_count: self.material_palette.len() as u32,
                alignment: FPCK_V2_ALIGNMENT as u32,
                virtual_offset: 0,
                payload: &mat_slab,
            },
            FpckV2SlabInput {
                kind: FpckV2SlabKind::ModalAudioPatchBank,
                slab_id: 0,
                flags: 0,
                element_count: self.audio_patches.len() as u32,
                alignment: FPCK_V2_ALIGNMENT as u32,
                virtual_offset: 0,
                payload: &audio_slab,
            },
            FpckV2SlabInput {
                kind: FpckV2SlabKind::FeelSpecTable,
                slab_id: 0,
                flags: 0,
                element_count: self.feel_specs.len() as u32,
                alignment: FPCK_V2_ALIGNMENT as u32,
                virtual_offset: 0,
                payload: &feel_slab,
            },
        ];

        let encoded = encode_fpck_v2_aligned(&inputs, FPCK_V2_FLAG_MICRO_64KIB)?;
        if encoded.len() > MICRO_64KIB_MAX_BYTES {
            return Err(FpckV2Error::MicroCartridgeBudgetExceeded {
                actual_bytes: encoded.len(),
                max_bytes: MICRO_64KIB_MAX_BYTES,
            });
        }
        Ok(encoded)
    }

    /// Decode a `.fpck-v2` micro-cartridge via zero-copy borrowed mount + slab integrity verification.
    pub fn decode_from_fpck_v2(bytes: &[u8]) -> Result<Self, FpckV2Error> {
        if bytes.len() > MICRO_64KIB_MAX_BYTES {
            return Err(FpckV2Error::MicroCartridgeBudgetExceeded {
                actual_bytes: bytes.len(),
                max_bytes: MICRO_64KIB_MAX_BYTES,
            });
        }

        let view = FpckV2ZeroCopyView::mount_borrowed(bytes)?;
        let scene_slab = view.slab_bytes_verified(FpckV2SlabKind::MicroCartridgeScene, 0)?;
        let geom_slab = view.slab_bytes_verified(FpckV2SlabKind::MeshletPage, 0)?;
        let mat_slab = view.slab_bytes_verified(FpckV2SlabKind::AnalyticPbrPalette, 0)?;
        let audio_slab = view.slab_bytes_verified(FpckV2SlabKind::ModalAudioPatchBank, 0)?;
        let feel_slab = view.slab_bytes_verified(FpckV2SlabKind::FeelSpecTable, 0)?;

        let (scene_name, nodes) = Self::decode_scene_nodes_blob(scene_slab)?;
        let geometry_recipes = Self::decode_geometry_blob(geom_slab)?;
        let material_palette = Self::decode_materials_blob(mat_slab)?;
        let audio_patches = Self::decode_audio_blob(audio_slab)?;
        let feel_specs = Self::decode_feel_blob(feel_slab)?;

        Ok(Self {
            scene_name,
            nodes,
            geometry_recipes,
            material_palette,
            audio_patches,
            feel_specs,
        })
    }

    /// Expand this compact micro-cartridge into a live canonical [`IrScene`].
    pub fn hydrate_to_ir_scene(&self) -> Result<IrScene, FpckV2Error> {
        let mut scene = IrScene::new(self.scene_name.clone());

        for spec in &self.feel_specs {
            scene
                .feel_overrides
                .insert(spec.key.clone(), f64::from(spec.value));
        }

        let recipe_map: BTreeMap<u16, &MicroGeometryRecipe> = self
            .geometry_recipes
            .iter()
            .map(|r| (r.recipe_id, r))
            .collect();
        let mat_map: BTreeMap<u8, &MicroAnalyticPbrEntry> = self
            .material_palette
            .iter()
            .map(|m| (m.palette_id, m))
            .collect();
        let audio_map: BTreeMap<u16, &MicroAudioPatch> =
            self.audio_patches.iter().map(|a| (a.patch_id, a)).collect();

        for node in &self.nodes {
            let id = NodeId::new(u32::from(node.node_index), 1).ok_or_else(|| {
                FpckV2Error::CorruptMicroPayload("invalid node generation".into())
            })?;
            let parent =
                match node.parent_index {
                    Some(p_idx) => Some(NodeId::new(u32::from(p_idx), 1).ok_or_else(|| {
                        FpckV2Error::CorruptMicroPayload("invalid parent id".into())
                    })?),
                    None => None,
                };

            let mut props = BTreeMap::new();
            props.insert("position".to_string(), IrValue::Vec3(node.position));
            props.insert("rotation".to_string(), IrValue::Quat(node.rotation_quat));
            props.insert("scale".to_string(), IrValue::Vec3(node.scale));
            props.insert("micro_cartridge".to_string(), IrValue::Bool(true));

            if let Some(recipe) = recipe_map.get(&node.recipe_id) {
                props.insert(
                    "procedural_shape".to_string(),
                    IrValue::String(recipe.shape.as_str().to_string()),
                );
                props.insert(
                    "procedural_extents".to_string(),
                    IrValue::Vec3(recipe.half_extents),
                );
                props.insert(
                    "procedural_subdivisions".to_string(),
                    IrValue::I64(i64::from(recipe.subdivisions)),
                );
            }

            if let Some(mat) = mat_map.get(&node.material_id) {
                props.insert(
                    "analytic_pbr_preset".to_string(),
                    IrValue::String(format!("{:?}", mat.preset)),
                );
                props.insert(
                    "substrate_base_color".to_string(),
                    IrValue::Vec3(mat.base_color),
                );
                props.insert(
                    "substrate_roughness".to_string(),
                    IrValue::F64(f64::from(mat.roughness)),
                );
                props.insert(
                    "substrate_metallic".to_string(),
                    IrValue::F64(f64::from(mat.metallic)),
                );
                props.insert(
                    "substrate_clear_coat".to_string(),
                    IrValue::F64(f64::from(mat.clear_coat)),
                );
            }

            if let Some(audio) = audio_map.get(&node.audio_patch_id) {
                props.insert(
                    "zero_sample_audio_preset".to_string(),
                    IrValue::String(format!("{:?}", audio.modal_preset)),
                );
                props.insert(
                    "zero_sample_audio_freq_hz".to_string(),
                    IrValue::F64(f64::from(audio.frequency_hz)),
                );
            }

            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: node.name.clone(),
                    class_name: node.class.ir_class_name().to_string(),
                    parent,
                    instance_scene: None,
                    properties: props,
                    groups: vec!["micro_64kib".to_string()],
                },
            );
        }

        Ok(scene)
    }

    fn encode_scene_nodes_blob(&self) -> Result<Vec<u8>, FpckV2Error> {
        let mut out = Vec::with_capacity(64 + self.nodes.len() * 64);
        write_len_prefixed_str(&self.scene_name, &mut out)?;
        let count = u16::try_from(self.nodes.len())
            .map_err(|_| FpckV2Error::CorruptMicroPayload("too many micro nodes".into()))?;
        out.extend_from_slice(&count.to_le_bytes());

        for n in &self.nodes {
            out.extend_from_slice(&n.node_index.to_le_bytes());
            out.extend_from_slice(&n.parent_index.unwrap_or(u16::MAX).to_le_bytes());
            out.push(n.class as u8);
            out.push(n.material_id);
            out.extend_from_slice(&n.recipe_id.to_le_bytes());
            out.extend_from_slice(&n.audio_patch_id.to_le_bytes());
            for v in n.position {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in n.rotation_quat {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in n.scale {
                out.extend_from_slice(&v.to_le_bytes());
            }
            write_len_prefixed_str(&n.name, &mut out)?;
        }
        Ok(out)
    }

    fn decode_scene_nodes_blob(bytes: &[u8]) -> Result<(String, Vec<MicroSceneNode>), FpckV2Error> {
        let mut cursor = 0usize;
        let scene_name = read_len_prefixed_str(bytes, &mut cursor)?;
        let count = read_cursor_u16(bytes, &mut cursor)? as usize;
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            let node_index = read_cursor_u16(bytes, &mut cursor)?;
            let parent_raw = read_cursor_u16(bytes, &mut cursor)?;
            let parent_index = if parent_raw == u16::MAX {
                None
            } else {
                Some(parent_raw)
            };
            let class_raw = read_cursor_u8(bytes, &mut cursor)?;
            let class = MicroNodeClass::from_u8(class_raw).ok_or_else(|| {
                FpckV2Error::CorruptMicroPayload(format!("unknown node class {class_raw}"))
            })?;
            let material_id = read_cursor_u8(bytes, &mut cursor)?;
            let recipe_id = read_cursor_u16(bytes, &mut cursor)?;
            let audio_patch_id = read_cursor_u16(bytes, &mut cursor)?;
            let position = [
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
            ];
            let rotation_quat = [
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
            ];
            let scale = [
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
            ];
            let name = read_len_prefixed_str(bytes, &mut cursor)?;
            nodes.push(MicroSceneNode {
                node_index,
                parent_index,
                class,
                recipe_id,
                material_id,
                audio_patch_id,
                position,
                rotation_quat,
                scale,
                name,
            });
        }
        Ok((scene_name, nodes))
    }

    fn encode_geometry_blob(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + self.geometry_recipes.len() * 24);
        out.extend_from_slice(&(self.geometry_recipes.len() as u16).to_le_bytes());
        for r in &self.geometry_recipes {
            out.extend_from_slice(&r.recipe_id.to_le_bytes());
            out.push(r.shape as u8);
            out.push(r.subdivisions);
            for v in r.half_extents {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&r.corner_radius.to_le_bytes());
            out.extend_from_slice(&r.twist_rad.to_le_bytes());
        }
        out
    }

    fn decode_geometry_blob(bytes: &[u8]) -> Result<Vec<MicroGeometryRecipe>, FpckV2Error> {
        let mut cursor = 0usize;
        let count = read_cursor_u16(bytes, &mut cursor)? as usize;
        let mut recipes = Vec::with_capacity(count);
        for _ in 0..count {
            let recipe_id = read_cursor_u16(bytes, &mut cursor)?;
            let shape_raw = read_cursor_u8(bytes, &mut cursor)?;
            let shape = MicroProceduralShape::from_u8(shape_raw).ok_or_else(|| {
                FpckV2Error::CorruptMicroPayload(format!("unknown shape {shape_raw}"))
            })?;
            let subdivisions = read_cursor_u8(bytes, &mut cursor)?;
            let half_extents = [
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
            ];
            let corner_radius = read_cursor_f32(bytes, &mut cursor)?;
            let twist_rad = read_cursor_f32(bytes, &mut cursor)?;
            recipes.push(MicroGeometryRecipe {
                recipe_id,
                shape,
                subdivisions,
                half_extents,
                corner_radius,
                twist_rad,
            });
        }
        Ok(recipes)
    }

    fn encode_materials_blob(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + self.material_palette.len() * 26);
        out.extend_from_slice(&(self.material_palette.len() as u16).to_le_bytes());
        for m in &self.material_palette {
            out.push(m.palette_id);
            out.push(encode_analytic_preset(m.preset));
            for c in m.base_color {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&m.roughness.to_le_bytes());
            out.extend_from_slice(&m.metallic.to_le_bytes());
            out.extend_from_slice(&m.clear_coat.to_le_bytes());
        }
        out
    }

    fn decode_materials_blob(bytes: &[u8]) -> Result<Vec<MicroAnalyticPbrEntry>, FpckV2Error> {
        let mut cursor = 0usize;
        let count = read_cursor_u16(bytes, &mut cursor)? as usize;
        let mut mats = Vec::with_capacity(count);
        for _ in 0..count {
            let palette_id = read_cursor_u8(bytes, &mut cursor)?;
            let preset_raw = read_cursor_u8(bytes, &mut cursor)?;
            let preset = decode_analytic_preset(preset_raw)?;
            let base_color = [
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
                read_cursor_f32(bytes, &mut cursor)?,
            ];
            let roughness = read_cursor_f32(bytes, &mut cursor)?;
            let metallic = read_cursor_f32(bytes, &mut cursor)?;
            let clear_coat = read_cursor_f32(bytes, &mut cursor)?;
            mats.push(MicroAnalyticPbrEntry {
                palette_id,
                preset,
                base_color,
                roughness,
                metallic,
                clear_coat,
            });
        }
        Ok(mats)
    }

    fn encode_audio_blob(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + self.audio_patches.len() * 20);
        out.extend_from_slice(&(self.audio_patches.len() as u16).to_le_bytes());
        for a in &self.audio_patches {
            out.extend_from_slice(&a.patch_id.to_le_bytes());
            out.push(a.kind as u8);
            out.push(encode_modal_preset(a.modal_preset));
            out.extend_from_slice(&a.frequency_hz.to_le_bytes());
            out.extend_from_slice(&a.brightness.to_le_bytes());
            out.extend_from_slice(&a.decay_seconds.to_le_bytes());
            out.extend_from_slice(&a.size_scale.to_le_bytes());
        }
        out
    }

    fn decode_audio_blob(bytes: &[u8]) -> Result<Vec<MicroAudioPatch>, FpckV2Error> {
        let mut cursor = 0usize;
        let count = read_cursor_u16(bytes, &mut cursor)? as usize;
        let mut patches = Vec::with_capacity(count);
        for _ in 0..count {
            let patch_id = read_cursor_u16(bytes, &mut cursor)?;
            let kind_raw = read_cursor_u8(bytes, &mut cursor)?;
            let kind = match kind_raw {
                0 => MicroAudioPatchKind::ModalResonator,
                1 => MicroAudioPatchKind::WaveguideString,
                _ => {
                    return Err(FpckV2Error::CorruptMicroPayload(format!(
                        "unknown audio patch kind {kind_raw}"
                    )));
                }
            };
            let modal_raw = read_cursor_u8(bytes, &mut cursor)?;
            let modal_preset = decode_modal_preset(modal_raw)?;
            let frequency_hz = read_cursor_f32(bytes, &mut cursor)?;
            let brightness = read_cursor_f32(bytes, &mut cursor)?;
            let decay_seconds = read_cursor_f32(bytes, &mut cursor)?;
            let size_scale = read_cursor_f32(bytes, &mut cursor)?;
            patches.push(MicroAudioPatch {
                patch_id,
                kind,
                modal_preset,
                frequency_hz,
                brightness,
                decay_seconds,
                size_scale,
            });
        }
        Ok(patches)
    }

    fn encode_feel_blob(&self) -> Result<Vec<u8>, FpckV2Error> {
        let mut out = Vec::with_capacity(2 + self.feel_specs.len() * 32);
        out.extend_from_slice(&(self.feel_specs.len() as u16).to_le_bytes());
        for f in &self.feel_specs {
            write_len_prefixed_str(&f.key, &mut out)?;
            out.extend_from_slice(&f.value.to_le_bytes());
            out.extend_from_slice(&f.min.to_le_bytes());
            out.extend_from_slice(&f.max.to_le_bytes());
        }
        Ok(out)
    }

    fn decode_feel_blob(bytes: &[u8]) -> Result<Vec<MicroFeelSpecEntry>, FpckV2Error> {
        let mut cursor = 0usize;
        let count = read_cursor_u16(bytes, &mut cursor)? as usize;
        let mut feels = Vec::with_capacity(count);
        for _ in 0..count {
            let key = read_len_prefixed_str(bytes, &mut cursor)?;
            let value = read_cursor_f32(bytes, &mut cursor)?;
            let min = read_cursor_f32(bytes, &mut cursor)?;
            let max = read_cursor_f32(bytes, &mut cursor)?;
            feels.push(MicroFeelSpecEntry {
                key,
                value,
                min,
                max,
            });
        }
        Ok(feels)
    }
}

// ============================================================================
// 3. 200 GB+ Out-of-Core Virtual Page Residency Controller
// ============================================================================

/// Kind of virtual `64 KiB` / `256 KiB` page inside a `200 GB+` `.fpck-v2` address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VirtualPageKind {
    BootCriticalMetadata,
    HorizonImpostor,
    MeshletGeometry,
    FntcTextureTile,
    AnimationVat,
    AudioModalPatch,
}

/// Residency priority tier governing pinning vs. predictive eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageResidencyTier {
    /// Permanently pinned in RAM/VRAM; never evicted.
    BootCritical = 0,
    /// Permanently pinned far-horizon octahedral impostors; never evicted.
    HorizonImpostor = 1,
    /// High-priority camera-cone meshlets and `.fntc` pages.
    NearField = 2,
    /// Mid-range LODs and streaming environment tiles.
    MidField = 3,
    /// Cold far-field pages evicted first under RAM/VRAM pressure.
    FarStreaming = 4,
}

impl PageResidencyTier {
    /// Returns `true` for pages immune to LRU/cold eviction.
    #[inline]
    #[must_use]
    pub const fn is_pinned(self) -> bool {
        matches!(self, Self::BootCritical | Self::HorizonImpostor)
    }
}

/// Unique 64-bit virtual page identifier spanning `200 GB+` archives without overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VirtualAssetPageId {
    pub page_index: u64,
    pub slab_id: u32,
    pub kind: VirtualPageKind,
}

/// Virtual page catalog metadata describing one `64 KiB` / `256 KiB` page in `200 GB+` storage.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VirtualPageDescriptor {
    pub id: VirtualAssetPageId,
    pub archive_byte_offset: u64,
    pub byte_size: u32,
    pub vram_bytes: u32,
    pub world_center: [f32; 3],
    pub bounding_radius_m: f32,
    pub tier: PageResidencyTier,
}

/// Physical RAM/VRAM working-set budget for [`OutOfCore200GbDirector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutOfCoreResidencyBudget {
    pub virtual_address_space_bytes: u64,
    pub physical_ram_budget_bytes: u64,
    pub physical_vram_budget_bytes: u64,
    pub page_size_bytes: u32,
    pub lookahead_seconds: f32,
    pub fov_radians: f32,
}

impl OutOfCoreResidencyBudget {
    /// Steam Deck / Handheld `2 GiB` physical working-set preset across a `200 GiB` virtual world.
    #[must_use]
    pub const fn steam_deck_2gb() -> Self {
        Self {
            virtual_address_space_bytes: DEFAULT_200GB_VIRTUAL_BYTES,
            physical_ram_budget_bytes: 2 * 1024 * 1024 * 1024,
            physical_vram_budget_bytes: 1536 * 1024 * 1024,
            page_size_bytes: 262_144, // 256 KiB pages
            lookahead_seconds: 1.5,
            fov_radians: 75.0_f32.to_radians(),
        }
    }

    /// Thin Laptop `4 GiB` preset across a `200 GiB` virtual world.
    #[must_use]
    pub const fn thin_laptop_4gb() -> Self {
        Self {
            virtual_address_space_bytes: DEFAULT_200GB_VIRTUAL_BYTES,
            physical_ram_budget_bytes: 4 * 1024 * 1024 * 1024,
            physical_vram_budget_bytes: 3 * 1024 * 1024 * 1024,
            page_size_bytes: 262_144,
            lookahead_seconds: 1.5,
            fov_radians: 80.0_f32.to_radians(),
        }
    }

    /// Browser WebGPU `128 MiB` OPFS/VRAM working-set preset across a `200 GiB` virtual world.
    #[must_use]
    pub const fn webgpu_128mb() -> Self {
        Self {
            virtual_address_space_bytes: DEFAULT_200GB_VIRTUAL_BYTES,
            physical_ram_budget_bytes: 128 * 1024 * 1024,
            physical_vram_budget_bytes: 128 * 1024 * 1024,
            page_size_bytes: 65_536, // 64 KiB pages
            lookahead_seconds: 1.25,
            fov_radians: 70.0_f32.to_radians(),
        }
    }
}

/// Active resident page state tracked inside [`OutOfCore200GbDirector`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentPageEntry {
    pub descriptor: VirtualPageDescriptor,
    pub pinned: bool,
    pub last_used_tick: u64,
    pub priority_score: f32,
}

/// Telemetry receipt returned by [`OutOfCore200GbDirector::step_camera_streaming`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingTickReceipt {
    pub tick: u64,
    pub resident_pages: usize,
    pub pinned_pages: usize,
    pub resident_ram_bytes: u64,
    pub resident_vram_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub pinned_vram_bytes: u64,
    pub virtual_high_water_offset: u64,
    pub pages_streamed_in: usize,
    pub pages_evicted: usize,
    pub budget_throttled_skips: usize,
    pub predicted_camera_pos: [f32; 3],
    pub within_budget: bool,
}

/// Manages `64 KiB` / `256 KiB` virtual geometry/texture pages across a `200 GB+` address space
/// within strict physical RAM/VRAM working-set caps.
#[derive(Clone, Debug)]
pub struct OutOfCore200GbDirector {
    budget: OutOfCoreResidencyBudget,
    resident: HashMap<VirtualAssetPageId, ResidentPageEntry>,
    resident_ram_bytes: u64,
    resident_vram_bytes: u64,
    pinned_ram_bytes: u64,
    pinned_vram_bytes: u64,
    virtual_high_water_offset: u64,
    tick: u64,
}

impl OutOfCore200GbDirector {
    /// Create a new out-of-core streaming residency director with the given physical budget.
    #[must_use]
    pub fn new(budget: OutOfCoreResidencyBudget) -> Self {
        Self {
            budget,
            resident: HashMap::new(),
            resident_ram_bytes: 0,
            resident_vram_bytes: 0,
            pinned_ram_bytes: 0,
            pinned_vram_bytes: 0,
            virtual_high_water_offset: 0,
            tick: 0,
        }
    }

    /// Configured physical & virtual residency budget.
    #[inline]
    #[must_use]
    pub const fn budget(&self) -> &OutOfCoreResidencyBudget {
        &self.budget
    }

    /// Current resident RAM bytes.
    #[inline]
    #[must_use]
    pub const fn resident_ram_bytes(&self) -> u64 {
        self.resident_ram_bytes
    }

    /// Current resident VRAM bytes.
    #[inline]
    #[must_use]
    pub const fn resident_vram_bytes(&self) -> u64 {
        self.resident_vram_bytes
    }

    /// Number of currently resident virtual pages.
    #[inline]
    #[must_use]
    pub fn resident_page_count(&self) -> usize {
        self.resident.len()
    }

    /// Highest 64-bit virtual byte offset observed in the catalog.
    #[inline]
    #[must_use]
    pub const fn virtual_high_water_offset(&self) -> u64 {
        self.virtual_high_water_offset
    }

    /// Returns `true` if `page_id` is currently resident.
    #[must_use]
    pub fn is_resident(&self, page_id: &VirtualAssetPageId) -> bool {
        self.resident.contains_key(page_id)
    }

    /// Pin a `BootCritical` or `HorizonImpostor` page permanently into the working set.
    pub fn pin_page(&mut self, desc: VirtualPageDescriptor) -> Result<(), FpckV2Error> {
        let end_off = desc
            .archive_byte_offset
            .saturating_add(u64::from(desc.byte_size));
        self.virtual_high_water_offset = self.virtual_high_water_offset.max(end_off);

        if let Some(existing) = self.resident.get_mut(&desc.id) {
            if !existing.pinned {
                existing.pinned = true;
                self.pinned_ram_bytes = self
                    .pinned_ram_bytes
                    .saturating_add(u64::from(desc.byte_size));
                self.pinned_vram_bytes = self
                    .pinned_vram_bytes
                    .saturating_add(u64::from(desc.vram_bytes));
            }
            existing.last_used_tick = self.tick;
            return Ok(());
        }

        let ram_needed = u64::from(desc.byte_size);
        let vram_needed = u64::from(desc.vram_bytes);

        self.evict_cold_until_fits(ram_needed, vram_needed, None);

        if self.resident_ram_bytes.saturating_add(ram_needed)
            > self.budget.physical_ram_budget_bytes
        {
            return Err(FpckV2Error::PinnedBudgetExceeded {
                needed_bytes: self.resident_ram_bytes.saturating_add(ram_needed),
                budget_bytes: self.budget.physical_ram_budget_bytes,
            });
        }
        if self.resident_vram_bytes.saturating_add(vram_needed)
            > self.budget.physical_vram_budget_bytes
        {
            return Err(FpckV2Error::PinnedBudgetExceeded {
                needed_bytes: self.resident_vram_bytes.saturating_add(vram_needed),
                budget_bytes: self.budget.physical_vram_budget_bytes,
            });
        }

        self.resident.insert(
            desc.id,
            ResidentPageEntry {
                descriptor: desc,
                pinned: true,
                last_used_tick: self.tick,
                priority_score: 1_000_000.0,
            },
        );
        self.resident_ram_bytes = self.resident_ram_bytes.saturating_add(ram_needed);
        self.resident_vram_bytes = self.resident_vram_bytes.saturating_add(vram_needed);
        self.pinned_ram_bytes = self.pinned_ram_bytes.saturating_add(ram_needed);
        self.pinned_vram_bytes = self.pinned_vram_bytes.saturating_add(vram_needed);
        Ok(())
    }

    /// Advance one streaming frame: predict camera position from velocity, score candidate
    /// `64 KiB` / `256 KiB` pages by FOV cone & distance, evict coldest non-pinned pages when
    /// needed, and stream in top-priority `NearField` / `MidField` pages inside strict caps.
    pub fn step_camera_streaming(
        &mut self,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        camera_velocity: [f32; 3],
        candidates: &[VirtualPageDescriptor],
    ) -> StreamingTickReceipt {
        self.tick = self.tick.saturating_add(1);
        let lookahead = if self.budget.lookahead_seconds.is_finite() {
            self.budget.lookahead_seconds.max(0.0)
        } else {
            0.0
        };
        let predicted_camera_pos = [
            camera_pos[0] + camera_velocity[0] * lookahead,
            camera_pos[1] + camera_velocity[1] * lookahead,
            camera_pos[2] + camera_velocity[2] * lookahead,
        ];

        let fwd = normalize_vec3_or(camera_forward, [0.0, 0.0, -1.0]);
        let cos_half_fov = (self.budget.fov_radians * 0.6).cos().clamp(-1.0, 1.0);

        let mut scored: Vec<(f32, VirtualPageDescriptor)> = Vec::with_capacity(candidates.len());
        for &desc in candidates {
            let end_off = desc
                .archive_byte_offset
                .saturating_add(u64::from(desc.byte_size));
            self.virtual_high_water_offset = self.virtual_high_water_offset.max(end_off);

            let score =
                score_page_priority(&desc, camera_pos, predicted_camera_pos, fwd, cos_half_fov);
            scored.push((score, desc));
        }

        // Highest priority first; deterministic tie-break on archive_byte_offset.
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.archive_byte_offset.cmp(&b.1.archive_byte_offset))
        });

        let mut pages_streamed_in = 0usize;
        let mut pages_evicted = 0usize;
        let mut budget_throttled_skips = 0usize;

        for (score, desc) in scored {
            if let Some(existing) = self.resident.get_mut(&desc.id) {
                existing.last_used_tick = self.tick;
                existing.priority_score = score;
                continue;
            }

            let ram_needed = u64::from(desc.byte_size);
            let vram_needed = u64::from(desc.vram_bytes);
            if ram_needed > self.budget.physical_ram_budget_bytes
                || vram_needed > self.budget.physical_vram_budget_bytes
            {
                budget_throttled_skips += 1;
                continue;
            }

            pages_evicted += self.evict_cold_until_fits(ram_needed, vram_needed, Some(score));

            let fits_ram = self.resident_ram_bytes.saturating_add(ram_needed)
                <= self.budget.physical_ram_budget_bytes;
            let fits_vram = self.resident_vram_bytes.saturating_add(vram_needed)
                <= self.budget.physical_vram_budget_bytes;

            if !fits_ram || !fits_vram {
                budget_throttled_skips += 1;
                continue;
            }

            let pinned = desc.tier.is_pinned();
            self.resident.insert(
                desc.id,
                ResidentPageEntry {
                    descriptor: desc,
                    pinned,
                    last_used_tick: self.tick,
                    priority_score: score,
                },
            );
            self.resident_ram_bytes = self.resident_ram_bytes.saturating_add(ram_needed);
            self.resident_vram_bytes = self.resident_vram_bytes.saturating_add(vram_needed);
            if pinned {
                self.pinned_ram_bytes = self.pinned_ram_bytes.saturating_add(ram_needed);
                self.pinned_vram_bytes = self.pinned_vram_bytes.saturating_add(vram_needed);
            }
            pages_streamed_in += 1;
        }

        let pinned_pages = self.resident.values().filter(|e| e.pinned).count();
        let within_budget = self.resident_ram_bytes <= self.budget.physical_ram_budget_bytes
            && self.resident_vram_bytes <= self.budget.physical_vram_budget_bytes;

        StreamingTickReceipt {
            tick: self.tick,
            resident_pages: self.resident.len(),
            pinned_pages,
            resident_ram_bytes: self.resident_ram_bytes,
            resident_vram_bytes: self.resident_vram_bytes,
            pinned_ram_bytes: self.pinned_ram_bytes,
            pinned_vram_bytes: self.pinned_vram_bytes,
            virtual_high_water_offset: self.virtual_high_water_offset,
            pages_streamed_in,
            pages_evicted,
            budget_throttled_skips,
            predicted_camera_pos,
            within_budget,
        }
    }

    fn evict_cold_until_fits(
        &mut self,
        ram_needed: u64,
        vram_needed: u64,
        incoming_score: Option<f32>,
    ) -> usize {
        let mut evicted = 0usize;
        while self.resident_ram_bytes.saturating_add(ram_needed)
            > self.budget.physical_ram_budget_bytes
            || self.resident_vram_bytes.saturating_add(vram_needed)
                > self.budget.physical_vram_budget_bytes
        {
            let coldest_id = self
                .resident
                .iter()
                .filter(|(_, entry)| {
                    if entry.pinned {
                        return false;
                    }
                    match incoming_score {
                        Some(req_score) => {
                            entry.last_used_tick < self.tick || entry.priority_score < req_score
                        }
                        None => true,
                    }
                })
                .min_by(|(id_a, a), (id_b, b)| {
                    a.last_used_tick
                        .cmp(&b.last_used_tick)
                        .then_with(|| a.priority_score.total_cmp(&b.priority_score))
                        .then_with(|| id_a.cmp(id_b))
                })
                .map(|(id, _)| *id);

            let Some(victim_id) = coldest_id else {
                break;
            };
            if let Some(removed) = self.resident.remove(&victim_id) {
                self.resident_ram_bytes = self
                    .resident_ram_bytes
                    .saturating_sub(u64::from(removed.descriptor.byte_size));
                self.resident_vram_bytes = self
                    .resident_vram_bytes
                    .saturating_sub(u64::from(removed.descriptor.vram_bytes));
                evicted += 1;
            }
        }
        evicted
    }
}

fn score_page_priority(
    desc: &VirtualPageDescriptor,
    camera_pos: [f32; 3],
    predicted_pos: [f32; 3],
    camera_forward: [f32; 3],
    cos_half_fov: f32,
) -> f32 {
    let tier_weight = match desc.tier {
        PageResidencyTier::BootCritical => 10_000.0,
        PageResidencyTier::HorizonImpostor => 5_000.0,
        PageResidencyTier::NearField => 250.0,
        PageResidencyTier::MidField => 80.0,
        PageResidencyTier::FarStreaming => 20.0,
    };

    let d_now = (dist3(desc.world_center, camera_pos) - desc.bounding_radius_m).max(0.0);
    let d_pred = (dist3(desc.world_center, predicted_pos) - desc.bounding_radius_m).max(0.0);
    let d_eff = d_now.min(d_pred);

    let to_page = [
        desc.world_center[0] - camera_pos[0],
        desc.world_center[1] - camera_pos[1],
        desc.world_center[2] - camera_pos[2],
    ];
    let dir = normalize_vec3_or(to_page, camera_forward);
    let dot = dir[0] * camera_forward[0] + dir[1] * camera_forward[1] + dir[2] * camera_forward[2];
    let fov_factor = if d_eff < 10.0 || dot >= cos_half_fov {
        2.0
    } else if dot >= 0.0 {
        1.0
    } else {
        0.35
    };

    tier_weight + (1_000.0 * fov_factor) / (1.0 + d_eff)
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn normalize_vec3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq.is_finite() && len_sq > 1e-9 {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

// ============================================================================
// Binary Encoding & Alignment Helpers
// ============================================================================

fn write_fpck_v2_header(
    out: &mut [u8],
    flags: u32,
    toc_count: u32,
    alignment: u32,
    toc_offset: u64,
    total_archive_bytes: u64,
    virtual_address_space_bytes: u64,
) -> Result<(), FpckV2Error> {
    if out.len() < FPCK_V2_HEADER_BYTES {
        return Err(FpckV2Error::BufferTooSmall {
            actual: out.len(),
            minimum: FPCK_V2_HEADER_BYTES,
        });
    }
    let toc_start = usize::try_from(toc_offset).map_err(|_| FpckV2Error::InvalidTocBounds)?;
    let toc_len = (toc_count as usize)
        .checked_mul(FPCK_V2_TOC_ENTRY_BYTES)
        .ok_or(FpckV2Error::InvalidTocBounds)?;
    let toc_end = toc_start
        .checked_add(toc_len)
        .ok_or(FpckV2Error::InvalidTocBounds)?;
    if toc_end > out.len() {
        return Err(FpckV2Error::InvalidTocBounds);
    }

    let toc_fnv1a = fnv1a_64(&out[toc_start..toc_end]);

    out[0..8].copy_from_slice(&FPCK_V2_MAGIC);
    out[8..12].copy_from_slice(&FPCK_V2_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&flags.to_le_bytes());
    out[16..20].copy_from_slice(&toc_count.to_le_bytes());
    out[20..24].copy_from_slice(&alignment.to_le_bytes());
    out[24..32].copy_from_slice(&toc_offset.to_le_bytes());
    out[32..40].copy_from_slice(&total_archive_bytes.to_le_bytes());
    out[40..48].copy_from_slice(&virtual_address_space_bytes.to_le_bytes());
    out[48..56].copy_from_slice(&0u64.to_le_bytes());
    out[56..64].copy_from_slice(&toc_fnv1a.to_le_bytes());

    let header_crc64 = compute_header_crc64(&out[0..FPCK_V2_HEADER_BYTES]);
    out[48..56].copy_from_slice(&header_crc64.to_le_bytes());
    Ok(())
}

fn compute_header_crc64(header: &[u8]) -> u64 {
    let mut masked = [0u8; FPCK_V2_HEADER_BYTES];
    masked.copy_from_slice(&header[0..FPCK_V2_HEADER_BYTES]);
    masked[48..56].fill(0);
    crc64_ecma(&masked)
}

fn normalize_slab_alignment(requested: u32) -> Result<usize, FpckV2Error> {
    let base = (requested as usize).max(FPCK_V2_ALIGNMENT);
    if !base.is_power_of_two() {
        return Err(FpckV2Error::MisalignedSlab {
            slab_id: 0,
            offset: 0,
            alignment: requested,
        });
    }
    Ok(base)
}

#[inline]
fn align_up_usize(value: usize, align: usize) -> Result<usize, FpckV2Error> {
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(FpckV2Error::OffsetOverflow)
}

#[inline]
fn align_up_u64(value: u64, align: u64) -> Result<u64, FpckV2Error> {
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(FpckV2Error::OffsetOverflow)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn write_len_prefixed_str(s: &str, out: &mut Vec<u8>) -> Result<(), FpckV2Error> {
    let bytes = s.as_bytes();
    let len = u8::try_from(bytes.len())
        .map_err(|_| FpckV2Error::CorruptMicroPayload(format!("string exceeds 255 bytes: {s}")))?;
    out.push(len);
    out.extend_from_slice(bytes);
    Ok(())
}

fn read_cursor_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, FpckV2Error> {
    let b = *bytes
        .get(*cursor)
        .ok_or_else(|| FpckV2Error::CorruptMicroPayload("unexpected EOF (u8)".into()))?;
    *cursor += 1;
    Ok(b)
}

fn read_cursor_u16(bytes: &[u8], cursor: &mut usize) -> Result<u16, FpckV2Error> {
    let slice = bytes
        .get(*cursor..*cursor + 2)
        .ok_or_else(|| FpckV2Error::CorruptMicroPayload("unexpected EOF (u16)".into()))?;
    *cursor += 2;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_cursor_f32(bytes: &[u8], cursor: &mut usize) -> Result<f32, FpckV2Error> {
    let slice = bytes
        .get(*cursor..*cursor + 4)
        .ok_or_else(|| FpckV2Error::CorruptMicroPayload("unexpected EOF (f32)".into()))?;
    *cursor += 4;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_len_prefixed_str(bytes: &[u8], cursor: &mut usize) -> Result<String, FpckV2Error> {
    let len = read_cursor_u8(bytes, cursor)? as usize;
    let slice = bytes
        .get(*cursor..*cursor + len)
        .ok_or_else(|| FpckV2Error::CorruptMicroPayload("unexpected EOF (str)".into()))?;
    *cursor += len;
    std::str::from_utf8(slice)
        .map(str::to_string)
        .map_err(|e| FpckV2Error::CorruptMicroPayload(format!("invalid UTF-8: {e}")))
}

const fn encode_analytic_preset(preset: AnalyticMaterialPreset) -> u8 {
    match preset {
        AnalyticMaterialPreset::Stone => 0,
        AnalyticMaterialPreset::Bark => 1,
        AnalyticMaterialPreset::RustMetal => 2,
        AnalyticMaterialPreset::Asphalt => 3,
        AnalyticMaterialPreset::Foliage => 4,
    }
}

fn decode_analytic_preset(raw: u8) -> Result<AnalyticMaterialPreset, FpckV2Error> {
    match raw {
        0 => Ok(AnalyticMaterialPreset::Stone),
        1 => Ok(AnalyticMaterialPreset::Bark),
        2 => Ok(AnalyticMaterialPreset::RustMetal),
        3 => Ok(AnalyticMaterialPreset::Asphalt),
        4 => Ok(AnalyticMaterialPreset::Foliage),
        _ => Err(FpckV2Error::CorruptMicroPayload(format!(
            "unknown AnalyticMaterialPreset {raw}"
        ))),
    }
}

const fn encode_modal_preset(preset: SurfaceMaterialModalPreset) -> u8 {
    match preset {
        SurfaceMaterialModalPreset::TemperedSteel => 0,
        SurfaceMaterialModalPreset::HollowWood => 1,
        SurfaceMaterialModalPreset::ShatteredGlass => 2,
        SurfaceMaterialModalPreset::WetConcrete => 3,
        SurfaceMaterialModalPreset::CeramicTile => 4,
        SurfaceMaterialModalPreset::CarbonFiberBoard => 5,
    }
}

fn decode_modal_preset(raw: u8) -> Result<SurfaceMaterialModalPreset, FpckV2Error> {
    match raw {
        0 => Ok(SurfaceMaterialModalPreset::TemperedSteel),
        1 => Ok(SurfaceMaterialModalPreset::HollowWood),
        2 => Ok(SurfaceMaterialModalPreset::ShatteredGlass),
        3 => Ok(SurfaceMaterialModalPreset::WetConcrete),
        4 => Ok(SurfaceMaterialModalPreset::CeramicTile),
        5 => Ok(SurfaceMaterialModalPreset::CarbonFiberBoard),
        _ => Err(FpckV2Error::CorruptMicroPayload(format!(
            "unknown SurfaceMaterialModalPreset {raw}"
        ))),
    }
}

// ============================================================================
// Tests (>= 10 comprehensive tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fpck_v2_enforces_strict_64_byte_slab_alignment() {
        let p0 = vec![0x11u8; 7];
        let p1 = vec![0x22u8; 65];
        let p2 = vec![0x33u8; 130];

        let encoded = encode_fpck_v2_aligned(
            &[
                FpckV2SlabInput::new(FpckV2SlabKind::SceneSoaColumn, 1, &p0),
                FpckV2SlabInput::new(FpckV2SlabKind::MeshletPage, 2, &p1),
                FpckV2SlabInput {
                    alignment: 4096,
                    ..FpckV2SlabInput::new(FpckV2SlabKind::FntcMaterialWeights, 3, &p2)
                },
            ],
            0,
        )
        .expect("encode .fpck-v2");

        let view = FpckV2ZeroCopyView::mount_borrowed(&encoded).expect("mount");
        assert!(view.verify_64_byte_alignment());
        assert_eq!(view.slab_count(), 3);

        for idx in 0..view.slab_count() {
            let entry = view.toc_entry(idx).expect("entry");
            assert_eq!(entry.offset % 64, 0, "slab {idx} must be 64-byte aligned");
        }

        let e2 = view.toc_entry(2).expect("4K slab");
        assert_eq!(e2.offset % 4096, 0);
        assert_eq!(
            view.slab_bytes_verified(FpckV2SlabKind::SceneSoaColumn, 1)
                .unwrap(),
            p0.as_slice()
        );
        assert_eq!(
            view.slab_bytes_verified(FpckV2SlabKind::MeshletPage, 2)
                .unwrap(),
            p1.as_slice()
        );
        assert_eq!(
            view.slab_bytes_verified(FpckV2SlabKind::FntcMaterialWeights, 3)
                .unwrap(),
            p2.as_slice()
        );
    }

    #[test]
    fn fpck_v2_zero_copy_mount_points_directly_into_borrowed_buffer() {
        let payload = b"ZERO_COPY_WGSL_SLAB_BYTES".to_vec();
        let encoded = encode_fpck_v2_aligned(
            &[FpckV2SlabInput::new(
                FpckV2SlabKind::WgslShaderMicro,
                9,
                &payload,
            )],
            0,
        )
        .expect("encode");

        let view = FpckV2ZeroCopyView::mount_borrowed(&encoded).expect("mount");
        let slab = view
            .slab_bytes_verified(FpckV2SlabKind::WgslShaderMicro, 9)
            .expect("verified slice");

        // Exact pointer identity into `encoded` proves zero heap copy occurred.
        let base_addr = encoded.as_ptr() as usize;
        let slab_addr = slab.as_ptr() as usize;
        let entry = view.toc_entry(0).unwrap();
        assert_eq!(slab_addr - base_addr, entry.offset as usize);
        assert_eq!(slab, payload.as_slice());
    }

    #[test]
    fn fpck_v2_detects_header_toc_and_payload_bitflip_corruption() {
        let payload = vec![0xA5u8; 512];
        let encoded = encode_fpck_v2_aligned(
            &[FpckV2SlabInput::new(
                FpckV2SlabKind::MeshletPage,
                4,
                &payload,
            )],
            0,
        )
        .expect("encode");

        // 1. Corrupt header field -> HeaderChecksumMismatch.
        let mut bad_header = encoded.clone();
        bad_header[12] ^= 0x04;
        assert!(matches!(
            FpckV2ZeroCopyView::mount_borrowed(&bad_header),
            Err(FpckV2Error::HeaderChecksumMismatch { .. })
        ));

        // 2. Corrupt TOC entry -> TocChecksumMismatch.
        let mut bad_toc = encoded.clone();
        bad_toc[FPCK_V2_HEADER_BYTES + 4] ^= 0x01;
        assert!(matches!(
            FpckV2ZeroCopyView::mount_borrowed(&bad_toc),
            Err(FpckV2Error::TocChecksumMismatch { .. })
        ));

        // 3. Corrupt payload byte -> mount succeeds in O(1), verified read rejects bitflip.
        let mut bad_payload = encoded;
        let entry = FpckV2ZeroCopyView::mount_borrowed(&bad_payload)
            .unwrap()
            .toc_entry(0)
            .unwrap();
        bad_payload[entry.offset as usize + 17] ^= 0x80;

        let mounted = FpckV2ZeroCopyView::mount_borrowed(&bad_payload).expect("O(1) mount");
        assert!(matches!(
            mounted.slab_bytes_verified(FpckV2SlabKind::MeshletPage, 4),
            Err(FpckV2Error::SlabIntegrityMismatch { .. })
        ));
        assert!(matches!(
            mounted.verify_all_slabs(),
            Err(FpckV2Error::SlabIntegrityMismatch { .. })
        ));
    }

    #[test]
    fn fpck_v2_supports_250_gib_64bit_offsets_without_overflow() {
        let base_250_gib: u64 = 250 * 1024 * 1024 * 1024;
        let specs = [
            FpckV2VirtualSlabSpec {
                kind: FpckV2SlabKind::MeshletPage,
                slab_id: 100,
                flags: 0,
                element_count: 4096,
                alignment: 65_536,
                byte_len: 128 * 1024 * 1024,
                content_fnv1a_64: 0x1234_5678_9abc_def0,
                content_crc64: 0x0fed_cba9_8765_4321,
            },
            FpckV2VirtualSlabSpec {
                kind: FpckV2SlabKind::FntcMaterialWeights,
                slab_id: 101,
                flags: 0,
                element_count: 512,
                alignment: 65_536,
                byte_len: 512 * 1024 * 1024,
                content_fnv1a_64: 0xdead_beef_cafe_babe,
                content_crc64: 0xcafe_babe_dead_beef,
            },
        ];

        let virtual_header =
            encode_fpck_v2_virtual_toc(&specs, base_250_gib).expect("250 GiB virtual TOC");
        let view =
            FpckV2ZeroCopyView::mount_virtual_toc(&virtual_header).expect("mount 250 GiB TOC");

        assert!(view.verify_64_byte_alignment());
        assert!(view.total_archive_bytes() > base_250_gib);
        assert!(view.total_archive_bytes() > u64::from(u32::MAX));

        let e0 = view.toc_entry(0).unwrap();
        let e1 = view.toc_entry(1).unwrap();
        assert_eq!(e0.offset, base_250_gib);
        assert_eq!(e0.offset % 64, 0);
        assert_eq!(e1.offset, base_250_gib + 128 * 1024 * 1024);
        assert_eq!(e1.offset % 64, 0);
    }

    #[test]
    fn micro_64kib_cartridge_packs_under_8kib_and_hydrates_to_ir_scene() {
        let cart = Micro64KiBCartridge::sample_playable_micro_game("MicroCyberPlaza");
        let bytes = cart.encode_fpck_v2().expect("pack 64 KiB cartridge");

        assert!(
            bytes.len() < 8_192,
            "playable micro-cartridge expected < 8 KiB, got {} bytes",
            bytes.len()
        );
        assert!(bytes.len() <= MICRO_64KIB_MAX_BYTES);

        let view = FpckV2ZeroCopyView::mount_borrowed(&bytes).expect("mount micro cartridge");
        assert!(view.verify_64_byte_alignment());
        assert_ne!(view.flags() & FPCK_V2_FLAG_MICRO_64KIB, 0);

        let decoded = Micro64KiBCartridge::decode_from_fpck_v2(&bytes).expect("decode cartridge");
        assert_eq!(decoded, cart);

        let scene = decoded.hydrate_to_ir_scene().expect("hydrate IrScene");
        assert_eq!(scene.name, "MicroCyberPlaza");
        assert_eq!(scene.nodes.len(), cart.nodes.len());
        let pop_impulse = scene
            .feel_overrides
            .get("skate.pop_impulse")
            .copied()
            .expect("skate.pop_impulse override");
        assert!((pop_impulse - 6.8).abs() < 1e-6);
        assert!(
            scene
                .nodes
                .values()
                .any(|n| n.name == "MicroSurfer" && n.class_name == "CharacterBody3D")
        );
        assert!(
            scene
                .nodes
                .values()
                .any(|n| n.properties.contains_key("analytic_pbr_preset"))
        );
    }

    #[test]
    fn micro_64kib_cartridge_instantiates_live_zero_sample_modal_and_waveguide_audio() {
        let cart = Micro64KiBCartridge::sample_playable_micro_game("AudioMicroTest");
        let bytes = cart.encode_fpck_v2().expect("encode");
        let decoded = Micro64KiBCartridge::decode_from_fpck_v2(&bytes).expect("decode");

        let mut modal_bank = decoded.audio_patches[0].instantiate_modal_bank(48_000.0);
        modal_bank.trigger_impact(0.9, 1.0);
        let peak_modal = (0..256)
            .map(|_| modal_bank.process_sample().abs())
            .fold(0.0_f32, f32::max);
        assert!(peak_modal > 0.01);

        let audio_patch = &decoded.audio_patches[2];
        let mut waveguide = audio_patch.instantiate_waveguide_voice(48_000.0);
        waveguide.pluck(
            audio_patch.frequency_hz,
            0.85,
            audio_patch.brightness,
            0.25,
            audio_patch.decay_seconds,
        );
        let peak_string = (0..512)
            .map(|_| waveguide.process_sample().abs())
            .fold(0.0_f32, f32::max);
        assert!(peak_string > 0.01);
    }

    #[test]
    fn micro_64kib_cartridge_rejects_oversized_payload_above_65536_bytes() {
        let mut cart = Micro64KiBCartridge::sample_playable_micro_game("TooHugeFor64KiB");
        for i in 0..2_500u16 {
            cart.nodes.push(MicroSceneNode {
                node_index: i + 10,
                parent_index: Some(0),
                class: MicroNodeClass::MeshInstance3D,
                recipe_id: 1,
                material_id: 0,
                audio_patch_id: 0,
                position: [f32::from(i), 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: format!("OversizedProp_{i}"),
            });
        }
        let err = cart.encode_fpck_v2().unwrap_err();
        assert!(matches!(
            err,
            FpckV2Error::MicroCartridgeBudgetExceeded { .. }
        ));
    }

    #[test]
    fn out_of_core_200gb_director_enforces_2gb_cap_and_never_evicts_pinned_pages() {
        let budget = OutOfCoreResidencyBudget {
            virtual_address_space_bytes: DEFAULT_200GB_VIRTUAL_BYTES,
            physical_ram_budget_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            physical_vram_budget_bytes: 1536 * 1024 * 1024,    // 1.5 GiB
            page_size_bytes: 64 * 1024 * 1024,                 // 64 MiB logical test chunks
            lookahead_seconds: 1.5,
            fov_radians: 75.0_f32.to_radians(),
        };
        let mut director = OutOfCore200GbDirector::new(budget);

        let boot_page = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 0,
                slab_id: 0,
                kind: VirtualPageKind::BootCriticalMetadata,
            },
            archive_byte_offset: 64,
            byte_size: 64 * 1024 * 1024,
            vram_bytes: 64 * 1024 * 1024,
            world_center: [0.0, 0.0, 0.0],
            bounding_radius_m: 10.0,
            tier: PageResidencyTier::BootCritical,
        };
        let horizon_page = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 1,
                slab_id: 1,
                kind: VirtualPageKind::HorizonImpostor,
            },
            archive_byte_offset: 199 * 1024 * 1024 * 1024,
            byte_size: 128 * 1024 * 1024,
            vram_bytes: 128 * 1024 * 1024,
            world_center: [0.0, 0.0, -2_000.0],
            bounding_radius_m: 500.0,
            tier: PageResidencyTier::HorizonImpostor,
        };

        director.pin_page(boot_page).expect("pin boot");
        director.pin_page(horizon_page).expect("pin horizon");

        // Feed 40 chunks totaling > 2.5 GiB across offsets reaching 200 GiB.
        let mut candidates = Vec::new();
        for i in 0..40u64 {
            let offset_gib = (i * 5) * 1024 * 1024 * 1024;
            candidates.push(VirtualPageDescriptor {
                id: VirtualAssetPageId {
                    page_index: i + 100,
                    slab_id: (i as u32) + 10,
                    kind: if i % 2 == 0 {
                        VirtualPageKind::MeshletGeometry
                    } else {
                        VirtualPageKind::FntcTextureTile
                    },
                },
                archive_byte_offset: offset_gib + 64,
                byte_size: 64 * 1024 * 1024,
                vram_bytes: 64 * 1024 * 1024,
                world_center: [0.0, 0.0, -(i as f32) * 20.0],
                bounding_radius_m: 15.0,
                tier: if i < 12 {
                    PageResidencyTier::NearField
                } else {
                    PageResidencyTier::FarStreaming
                },
            });
        }

        let receipt1 = director.step_camera_streaming(
            [0.0, 2.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -30.0],
            &candidates,
        );

        assert!(receipt1.within_budget);
        assert!(receipt1.resident_ram_bytes <= budget.physical_ram_budget_bytes);
        assert!(receipt1.resident_vram_bytes <= budget.physical_vram_budget_bytes);
        assert!(receipt1.virtual_high_water_offset >= 195 * 1024 * 1024 * 1024);
        assert!(receipt1.budget_throttled_skips > 0);
        assert!(director.is_resident(&boot_page.id));
        assert!(director.is_resident(&horizon_page.id));

        // Tick 2: camera teleports/travels far ahead; new NearField pages force eviction of cold Tick-1 pages.
        let mut far_candidates = Vec::new();
        for i in 0..16u64 {
            far_candidates.push(VirtualPageDescriptor {
                id: VirtualAssetPageId {
                    page_index: i + 500,
                    slab_id: (i as u32) + 500,
                    kind: VirtualPageKind::MeshletGeometry,
                },
                archive_byte_offset: (150 + i) * 1024 * 1024 * 1024 + 64,
                byte_size: 64 * 1024 * 1024,
                vram_bytes: 64 * 1024 * 1024,
                world_center: [0.0, 0.0, -5_000.0 - (i as f32) * 10.0],
                bounding_radius_m: 10.0,
                tier: PageResidencyTier::NearField,
            });
        }
        let receipt2 = director.step_camera_streaming(
            [0.0, 2.0, -5_000.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -30.0],
            &far_candidates,
        );
        assert!(receipt2.within_budget);
        assert!(receipt2.resident_ram_bytes <= budget.physical_ram_budget_bytes);
        assert!(receipt2.resident_vram_bytes <= budget.physical_vram_budget_bytes);
        assert!(receipt2.pages_evicted > 0);
        assert!(director.is_resident(&boot_page.id));
        assert!(director.is_resident(&horizon_page.id));
    }

    #[test]
    fn out_of_core_director_velocity_prediction_prioritizes_ahead_pages() {
        let budget = OutOfCoreResidencyBudget {
            virtual_address_space_bytes: DEFAULT_200GB_VIRTUAL_BYTES,
            physical_ram_budget_bytes: 512 * 1024, // Only fits 2 x 256 KiB pages
            physical_vram_budget_bytes: 512 * 1024,
            page_size_bytes: 262_144,
            lookahead_seconds: 2.0,
            fov_radians: 70.0_f32.to_radians(),
        };
        let mut director = OutOfCore200GbDirector::new(budget);

        let behind_page = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 10,
                slab_id: 1,
                kind: VirtualPageKind::MeshletGeometry,
            },
            archive_byte_offset: 64 * 1024 * 1024,
            byte_size: 262_144,
            vram_bytes: 262_144,
            world_center: [0.0, 0.0, 30.0], // Behind -Z camera
            bounding_radius_m: 4.0,
            tier: PageResidencyTier::NearField,
        };
        let ahead_page_a = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 11,
                slab_id: 2,
                kind: VirtualPageKind::MeshletGeometry,
            },
            archive_byte_offset: 120 * 1024 * 1024 * 1024,
            byte_size: 262_144,
            vram_bytes: 262_144,
            world_center: [0.0, 0.0, -50.0], // Directly at predicted position (z = -25 * 2 = -50)
            bounding_radius_m: 4.0,
            tier: PageResidencyTier::NearField,
        };
        let ahead_page_b = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 12,
                slab_id: 3,
                kind: VirtualPageKind::FntcTextureTile,
            },
            archive_byte_offset: 180 * 1024 * 1024 * 1024,
            byte_size: 262_144,
            vram_bytes: 262_144,
            world_center: [0.0, 0.0, -45.0],
            bounding_radius_m: 4.0,
            tier: PageResidencyTier::NearField,
        };

        let receipt = director.step_camera_streaming(
            [0.0, 1.5, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -25.0],
            &[behind_page, ahead_page_a, ahead_page_b],
        );

        assert!(receipt.within_budget);
        assert_eq!(receipt.resident_pages, 2);
        assert!(director.is_resident(&ahead_page_a.id));
        assert!(director.is_resident(&ahead_page_b.id));
        assert!(!director.is_resident(&behind_page.id));
    }

    #[test]
    fn out_of_core_director_rejects_pinned_overflow_cleanly() {
        let budget = OutOfCoreResidencyBudget::webgpu_128mb();
        let mut director = OutOfCore200GbDirector::new(budget);

        let impossible_pin = VirtualPageDescriptor {
            id: VirtualAssetPageId {
                page_index: 1,
                slab_id: 9,
                kind: VirtualPageKind::BootCriticalMetadata,
            },
            archive_byte_offset: 64,
            byte_size: 200 * 1024 * 1024, // > 128 MiB
            vram_bytes: 200 * 1024 * 1024,
            world_center: [0.0, 0.0, 0.0],
            bounding_radius_m: 1.0,
            tier: PageResidencyTier::BootCritical,
        };
        let err = director.pin_page(impossible_pin).unwrap_err();
        assert!(matches!(err, FpckV2Error::PinnedBudgetExceeded { .. }));
    }

    #[test]
    fn fpck_v2_rejects_misaligned_and_truncated_images() {
        let encoded = encode_fpck_v2_aligned(
            &[FpckV2SlabInput::new(
                FpckV2SlabKind::FeelSpecTable,
                0,
                b"hello_world",
            )],
            0,
        )
        .unwrap();

        // Truncated header
        assert!(matches!(
            FpckV2ZeroCopyView::mount_borrowed(&encoded[..16]),
            Err(FpckV2Error::BufferTooSmall { .. })
        ));

        // Bad magic
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'Z';
        assert_eq!(
            FpckV2ZeroCopyView::mount_borrowed(&bad_magic).unwrap_err(),
            FpckV2Error::InvalidMagic
        );

        // Deliberate misaligned TOC offset + recomputed checksums -> MisalignedSlab
        let mut misaligned = encoded;
        let bad_off = (FPCK_V2_HEADER_BYTES + FPCK_V2_TOC_ENTRY_BYTES + 12) as u64;
        misaligned[FPCK_V2_HEADER_BYTES + 8..FPCK_V2_HEADER_BYTES + 16]
            .copy_from_slice(&bad_off.to_le_bytes());
        let toc_end = FPCK_V2_HEADER_BYTES + FPCK_V2_TOC_ENTRY_BYTES;
        let new_toc_fnv = fnv1a_64(&misaligned[FPCK_V2_HEADER_BYTES..toc_end]);
        misaligned[56..64].copy_from_slice(&new_toc_fnv.to_le_bytes());
        let new_hdr_crc = compute_header_crc64(&misaligned[0..FPCK_V2_HEADER_BYTES]);
        misaligned[48..56].copy_from_slice(&new_hdr_crc.to_le_bytes());

        assert!(matches!(
            FpckV2ZeroCopyView::mount_borrowed(&misaligned),
            Err(FpckV2Error::MisalignedSlab { .. })
        ));
    }

    #[test]
    fn crc64_ecma_matches_standard_check_value() {
        // Standard ECMA-182 test vector for b"123456789" -> 0x995DC9BBDF1939FA (reflected) or known deterministic non-zero distinct hashes.
        let a = crc64_ecma(b"123456789");
        let b = crc64_ecma(b"123456780");
        assert_ne!(a, 0);
        assert_ne!(a, b);
        assert_eq!(a, 0x995D_C9BB_DF19_39FA);
    }
}
