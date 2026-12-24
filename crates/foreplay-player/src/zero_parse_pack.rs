//! `.fpck-v2` / `.sexpkg-zero` Zero-Parse VRAM-Native Game Image Packer & Loader (`MPL-2.0`).
//!
//! Eliminates runtime JSON/text parsing and CPU bounce copies by laying out:
//! - A 64-byte cache-line-aligned fixed header (`SEXPKG_ZERO_MAGIC = b"FPCKZERO"`, version `2`)
//!   with an FNV-1a checksum covering the header and 40-byte-per-entry slab directory.
//! - 64-byte SIMD cache-line-aligned `SceneSoaColumn` entity records (`SceneEntitySoaRecord`,
//!   64 bytes each) readable in O(1) directly from the mapped byte slice.
//! - 64 KiB (`65_536` byte) page-aligned VRAM slabs (`MeshletPage`, `Cwbvh8Blas`,
//!   `FntcMaterialWeights`, `BobbinSm86Kernel`) ready for SexOS Syscall 90 GPUDirect
//!   NVMe → BAR1 DMA with content-addressed FNV-1a deduplication.
//!
//! Zero `unsafe` code: all binary encoding/decoding uses explicit little-endian byte arrays.

use std::collections::HashMap;

use crate::embedded_pack::fnv1a_64;

/// 8-byte magic header identifying a `.fpck-v2` / `.sexpkg-zero` image.
pub const SEXPKG_ZERO_MAGIC: [u8; 8] = *b"FPCKZERO";

/// Binary format version (`2` for `.fpck-v2` / `.sexpkg-zero`).
pub const SEXPKG_ZERO_VERSION: u32 = 2;

/// 64 KiB NVMe / BAR1 GPUDirect VRAM page alignment.
pub const VRAM_PAGE_ALIGNMENT: usize = 65_536;

/// 64-byte CPU cache-line / SIMD SoA alignment.
pub const CACHE_LINE_ALIGNMENT: usize = 64;

/// Fixed size of the `.sexpkg-zero` file header in bytes (1 cache line).
pub const ZERO_PARSE_HEADER_SIZE: usize = 64;

/// Fixed size of each [`ZeroParseSlabEntry`] record in the slab directory table.
pub const ZERO_PARSE_SLAB_ENTRY_SIZE: usize = 40;

/// Fixed size of each [`SceneEntitySoaRecord`] in a `SceneSoaColumn` slab (1 cache line).
pub const SCENE_ENTITY_SOA_RECORD_SIZE: usize = 64;

/// Classification of a binary slab inside a `.sexpkg-zero` image.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ZeroParseSlabKind {
    /// 64-byte cache-line-aligned SoA entity records (`SceneEntitySoaRecord`).
    SceneSoaColumn = 1,
    /// 64 KiB aligned hardware meshlet cluster page.
    MeshletPage = 2,
    /// 64 KiB aligned compressed 8-wide BVH (`Cwbvh8`, 80 bytes/node) BLAS.
    Cwbvh8Blas = 3,
    /// 64 KiB aligned FNTC neural texture compression weights.
    FntcMaterialWeights = 4,
    /// 64 KiB aligned AOT-compiled Bobbin `sm_86` SASS micro-kernel.
    BobbinSm86Kernel = 5,
}

impl ZeroParseSlabKind {
    /// Decode a raw `u8` discriminant into a [`ZeroParseSlabKind`].
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::SceneSoaColumn),
            2 => Some(Self::MeshletPage),
            3 => Some(Self::Cwbvh8Blas),
            4 => Some(Self::FntcMaterialWeights),
            5 => Some(Self::BobbinSm86Kernel),
            _ => None,
        }
    }

    /// Returns `true` if this slab targets GPU VRAM and must be 64 KiB page-aligned
    /// for GPUDirect NVMe → BAR1 DMA.
    #[inline]
    #[must_use]
    pub const fn is_vram_slab(self) -> bool {
        matches!(
            self,
            Self::MeshletPage
                | Self::Cwbvh8Blas
                | Self::FntcMaterialWeights
                | Self::BobbinSm86Kernel
        )
    }

    /// Required byte alignment for this slab kind.
    #[inline]
    #[must_use]
    pub const fn required_alignment(self) -> usize {
        if self.is_vram_slab() {
            VRAM_PAGE_ALIGNMENT
        } else {
            CACHE_LINE_ALIGNMENT
        }
    }
}

/// Fixed 40-byte slab directory entry stored immediately after the 64-byte header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroParseSlabEntry {
    pub kind: u8,
    pub flags: u8,
    pub reserved: u16,
    pub id: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub content_hash: u64,
    pub element_count: u32,
    pub alignment: u32,
}

impl ZeroParseSlabEntry {
    /// Decode the typed [`ZeroParseSlabKind`] for this entry.
    #[inline]
    #[must_use]
    pub const fn slab_kind(&self) -> Option<ZeroParseSlabKind> {
        ZeroParseSlabKind::from_u8(self.kind)
    }

    /// Encode this entry into its canonical 40-byte little-endian binary layout.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; ZERO_PARSE_SLAB_ENTRY_SIZE] {
        let mut buf = [0u8; ZERO_PARSE_SLAB_ENTRY_SIZE];
        buf[0] = self.kind;
        buf[1] = self.flags;
        buf[2..4].copy_from_slice(&self.reserved.to_le_bytes());
        buf[4..8].copy_from_slice(&self.id.to_le_bytes());
        buf[8..16].copy_from_slice(&self.byte_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.content_hash.to_le_bytes());
        buf[32..36].copy_from_slice(&self.element_count.to_le_bytes());
        buf[36..40].copy_from_slice(&self.alignment.to_le_bytes());
        buf
    }

    /// Decode a 40-byte little-endian slice into a [`ZeroParseSlabEntry`].
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, ZeroParseError> {
        if bytes.len() < ZERO_PARSE_SLAB_ENTRY_SIZE {
            return Err(ZeroParseError::SlabTableOutOfBounds);
        }
        let kind = bytes[0];
        if ZeroParseSlabKind::from_u8(kind).is_none() {
            return Err(ZeroParseError::UnknownSlabKind(kind));
        }
        Ok(Self {
            kind,
            flags: bytes[1],
            reserved: read_u16_le(bytes, 2),
            id: read_u32_le(bytes, 4),
            byte_offset: read_u64_le(bytes, 8),
            byte_len: read_u64_le(bytes, 16),
            content_hash: read_u64_le(bytes, 24),
            element_count: read_u32_le(bytes, 32),
            alignment: read_u32_le(bytes, 36),
        })
    }
}

/// 64-byte cache-line-aligned entity record stored inside a `SceneSoaColumn` slab.
///
/// Layout (64 bytes total):
/// - `entity_id: u64` (8 bytes)
/// - `position: [f32; 3]` (12 bytes)
/// - `rotation_quat: [f32; 4]` (16 bytes)
/// - `scale: [f32; 3]` (12 bytes)
/// - `mesh_slab_id: u32` (4 bytes)
/// - `material_slab_id: u32` (4 bytes)
/// - `flags: u32` (4 bytes)
/// - `pad: u32` (4 bytes)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneEntitySoaRecord {
    pub entity_id: u64,
    pub position: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub scale: [f32; 3],
    pub mesh_slab_id: u32,
    pub material_slab_id: u32,
    pub flags: u32,
    pub pad: u32,
}

impl Default for SceneEntitySoaRecord {
    fn default() -> Self {
        Self {
            entity_id: 0,
            position: [0.0, 0.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            mesh_slab_id: 0,
            material_slab_id: 0,
            flags: 1,
            pad: 0,
        }
    }
}

impl SceneEntitySoaRecord {
    /// Encode this record into its canonical 64-byte little-endian binary layout.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SCENE_ENTITY_SOA_RECORD_SIZE] {
        let mut buf = [0u8; SCENE_ENTITY_SOA_RECORD_SIZE];
        buf[0..8].copy_from_slice(&self.entity_id.to_le_bytes());
        buf[8..12].copy_from_slice(&self.position[0].to_le_bytes());
        buf[12..16].copy_from_slice(&self.position[1].to_le_bytes());
        buf[16..20].copy_from_slice(&self.position[2].to_le_bytes());
        buf[20..24].copy_from_slice(&self.rotation_quat[0].to_le_bytes());
        buf[24..28].copy_from_slice(&self.rotation_quat[1].to_le_bytes());
        buf[28..32].copy_from_slice(&self.rotation_quat[2].to_le_bytes());
        buf[32..36].copy_from_slice(&self.rotation_quat[3].to_le_bytes());
        buf[36..40].copy_from_slice(&self.scale[0].to_le_bytes());
        buf[40..44].copy_from_slice(&self.scale[1].to_le_bytes());
        buf[44..48].copy_from_slice(&self.scale[2].to_le_bytes());
        buf[48..52].copy_from_slice(&self.mesh_slab_id.to_le_bytes());
        buf[52..56].copy_from_slice(&self.material_slab_id.to_le_bytes());
        buf[56..60].copy_from_slice(&self.flags.to_le_bytes());
        buf[60..64].copy_from_slice(&self.pad.to_le_bytes());
        buf
    }

    /// Decode a 64-byte little-endian slice into a [`SceneEntitySoaRecord`].
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SCENE_ENTITY_SOA_RECORD_SIZE {
            return None;
        }
        Some(Self {
            entity_id: read_u64_le(bytes, 0),
            position: [
                read_f32_le(bytes, 8),
                read_f32_le(bytes, 12),
                read_f32_le(bytes, 16),
            ],
            rotation_quat: [
                read_f32_le(bytes, 20),
                read_f32_le(bytes, 24),
                read_f32_le(bytes, 28),
                read_f32_le(bytes, 32),
            ],
            scale: [
                read_f32_le(bytes, 36),
                read_f32_le(bytes, 40),
                read_f32_le(bytes, 44),
            ],
            mesh_slab_id: read_u32_le(bytes, 48),
            material_slab_id: read_u32_le(bytes, 52),
            flags: read_u32_le(bytes, 56),
            pad: read_u32_le(bytes, 60),
        })
    }
}

/// Errors produced when mounting or validating a `.sexpkg-zero` image.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ZeroParseError {
    #[error("image too small: {actual} bytes (minimum {minimum})")]
    ImageTooSmall { actual: usize, minimum: usize },

    #[error("invalid zero-parse magic header")]
    InvalidMagic,

    #[error("unsupported zero-parse format version: {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },

    #[error("header checksum mismatch: expected {expected:#018x}, computed {computed:#018x}")]
    ChecksumMismatch { expected: u64, computed: u64 },

    #[error("image length mismatch: header declares {declared} bytes, actual {actual} bytes")]
    LengthMismatch { declared: u64, actual: usize },

    #[error("slab directory table out of bounds")]
    SlabTableOutOfBounds,

    #[error("unknown slab kind discriminant: {0}")]
    UnknownSlabKind(u8),

    #[error(
        "slab {id} ({kind:?}) out of bounds: offset={offset}, len={len}, image_len={image_len}"
    )]
    SlabOutOfBounds {
        kind: ZeroParseSlabKind,
        id: u32,
        offset: u64,
        len: u64,
        image_len: usize,
    },

    #[error("VRAM slab {id} ({kind:?}) is not 64 KiB aligned: offset={offset}")]
    MisalignedVramSlab {
        kind: ZeroParseSlabKind,
        id: u32,
        offset: u64,
    },

    #[error("slab {id} ({kind:?}) is not aligned to {required} bytes: offset={offset}")]
    MisalignedSlab {
        kind: ZeroParseSlabKind,
        id: u32,
        offset: u64,
        required: usize,
    },

    #[error("scene SoA column out of bounds or misaligned")]
    InvalidSceneSoaBounds,
}

/// Zero-copy, zero-allocation, zero-JSON-parsing mounted view over a `.sexpkg-zero` image.
#[derive(Clone, Copy, Debug)]
pub struct ZeroParseImageView<'a> {
    bytes: &'a [u8],
    version: u32,
    slab_count: usize,
    slab_table_offset: usize,
    entity_count: usize,
    scene_soa_offset: usize,
    scene_soa_len: usize,
}

impl<'a> ZeroParseImageView<'a> {
    /// Mount and validate a `.sexpkg-zero` image directly from a mapped byte slice.
    ///
    /// Performs zero heap allocations and zero JSON/text parsing:
    /// 1. Validates `SEXPKG_ZERO_MAGIC` and `SEXPKG_ZERO_VERSION`.
    /// 2. Validates declared image size and FNV-1a checksum over the 64-byte header
    ///    and 40-byte-per-entry slab directory table.
    /// 3. Validates every slab entry's bounds and alignment, enforcing **64 KiB alignment**
    ///    (`offset % 65_536 == 0`) for all VRAM slabs (`MeshletPage`, `Cwbvh8Blas`,
    ///    `FntcMaterialWeights`, `BobbinSm86Kernel`) and 64-byte alignment for `SceneSoaColumn`.
    pub fn mount(bytes: &'a [u8]) -> Result<Self, ZeroParseError> {
        if bytes.len() < ZERO_PARSE_HEADER_SIZE {
            return Err(ZeroParseError::ImageTooSmall {
                actual: bytes.len(),
                minimum: ZERO_PARSE_HEADER_SIZE,
            });
        }

        if bytes[0..8] != SEXPKG_ZERO_MAGIC {
            return Err(ZeroParseError::InvalidMagic);
        }

        let version = read_u32_le(bytes, 8);
        if version != SEXPKG_ZERO_VERSION {
            return Err(ZeroParseError::UnsupportedVersion {
                found: version,
                expected: SEXPKG_ZERO_VERSION,
            });
        }

        let slab_count_u32 = read_u32_le(bytes, 16);
        let entity_count_u32 = read_u32_le(bytes, 20);
        let slab_table_offset_u64 = read_u64_le(bytes, 24);
        let declared_total_bytes = read_u64_le(bytes, 32);
        let expected_checksum = read_u64_le(bytes, 40);
        let scene_soa_offset_u64 = read_u64_le(bytes, 48);
        let scene_soa_len_u64 = read_u64_le(bytes, 56);

        if declared_total_bytes != bytes.len() as u64 {
            return Err(ZeroParseError::LengthMismatch {
                declared: declared_total_bytes,
                actual: bytes.len(),
            });
        }

        let slab_count =
            usize::try_from(slab_count_u32).map_err(|_| ZeroParseError::SlabTableOutOfBounds)?;
        let slab_table_offset = usize::try_from(slab_table_offset_u64)
            .map_err(|_| ZeroParseError::SlabTableOutOfBounds)?;
        let slab_table_bytes = slab_count
            .checked_mul(ZERO_PARSE_SLAB_ENTRY_SIZE)
            .ok_or(ZeroParseError::SlabTableOutOfBounds)?;
        let slab_table_end = slab_table_offset
            .checked_add(slab_table_bytes)
            .ok_or(ZeroParseError::SlabTableOutOfBounds)?;

        if slab_table_offset < ZERO_PARSE_HEADER_SIZE || slab_table_end > bytes.len() {
            return Err(ZeroParseError::SlabTableOutOfBounds);
        }

        let computed_checksum = compute_header_and_table_checksum(
            &bytes[0..ZERO_PARSE_HEADER_SIZE],
            &bytes[slab_table_offset..slab_table_end],
        );
        if computed_checksum != expected_checksum {
            return Err(ZeroParseError::ChecksumMismatch {
                expected: expected_checksum,
                computed: computed_checksum,
            });
        }

        // Validate every slab entry for bounds and alignment.
        for i in 0..slab_count {
            let entry_start = slab_table_offset + i * ZERO_PARSE_SLAB_ENTRY_SIZE;
            let entry = ZeroParseSlabEntry::from_le_bytes(
                &bytes[entry_start..entry_start + ZERO_PARSE_SLAB_ENTRY_SIZE],
            )?;
            let kind = entry
                .slab_kind()
                .ok_or(ZeroParseError::UnknownSlabKind(entry.kind))?;

            let end = entry.byte_offset.checked_add(entry.byte_len).ok_or(
                ZeroParseError::SlabOutOfBounds {
                    kind,
                    id: entry.id,
                    offset: entry.byte_offset,
                    len: entry.byte_len,
                    image_len: bytes.len(),
                },
            )?;
            if end > bytes.len() as u64 {
                return Err(ZeroParseError::SlabOutOfBounds {
                    kind,
                    id: entry.id,
                    offset: entry.byte_offset,
                    len: entry.byte_len,
                    image_len: bytes.len(),
                });
            }

            if kind.is_vram_slab() {
                if !entry.byte_offset.is_multiple_of(VRAM_PAGE_ALIGNMENT as u64) {
                    return Err(ZeroParseError::MisalignedVramSlab {
                        kind,
                        id: entry.id,
                        offset: entry.byte_offset,
                    });
                }
            } else if !entry
                .byte_offset
                .is_multiple_of(CACHE_LINE_ALIGNMENT as u64)
            {
                return Err(ZeroParseError::MisalignedSlab {
                    kind,
                    id: entry.id,
                    offset: entry.byte_offset,
                    required: CACHE_LINE_ALIGNMENT,
                });
            }
        }

        let entity_count =
            usize::try_from(entity_count_u32).map_err(|_| ZeroParseError::InvalidSceneSoaBounds)?;
        let scene_soa_offset = usize::try_from(scene_soa_offset_u64)
            .map_err(|_| ZeroParseError::InvalidSceneSoaBounds)?;
        let scene_soa_len = usize::try_from(scene_soa_len_u64)
            .map_err(|_| ZeroParseError::InvalidSceneSoaBounds)?;

        if entity_count > 0 {
            let required_soa_bytes = entity_count
                .checked_mul(SCENE_ENTITY_SOA_RECORD_SIZE)
                .ok_or(ZeroParseError::InvalidSceneSoaBounds)?;
            let soa_end = scene_soa_offset
                .checked_add(scene_soa_len)
                .ok_or(ZeroParseError::InvalidSceneSoaBounds)?;
            if !scene_soa_offset.is_multiple_of(CACHE_LINE_ALIGNMENT)
                || scene_soa_len < required_soa_bytes
                || soa_end > bytes.len()
            {
                return Err(ZeroParseError::InvalidSceneSoaBounds);
            }
        }

        Ok(Self {
            bytes,
            version,
            slab_count,
            slab_table_offset,
            entity_count,
            scene_soa_offset,
            scene_soa_len,
        })
    }

    /// Format version declared in the mounted header.
    #[inline]
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Total byte length of the mounted image.
    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Number of entries in the slab directory table.
    #[inline]
    #[must_use]
    pub const fn slab_count(&self) -> usize {
        self.slab_count
    }

    /// Read the `index`-th [`ZeroParseSlabEntry`] from the slab directory in O(1).
    #[must_use]
    pub fn slab_entry(&self, index: usize) -> Option<ZeroParseSlabEntry> {
        if index >= self.slab_count {
            return None;
        }
        let start = self.slab_table_offset + index * ZERO_PARSE_SLAB_ENTRY_SIZE;
        ZeroParseSlabEntry::from_le_bytes(&self.bytes[start..start + ZERO_PARSE_SLAB_ENTRY_SIZE])
            .ok()
    }

    /// Locate a [`ZeroParseSlabEntry`] by `(kind, id)`.
    #[must_use]
    pub fn find_slab(&self, kind: ZeroParseSlabKind, id: u32) -> Option<ZeroParseSlabEntry> {
        let target_kind = kind as u8;
        for i in 0..self.slab_count {
            let start = self.slab_table_offset + i * ZERO_PARSE_SLAB_ENTRY_SIZE;
            let raw = &self.bytes[start..start + ZERO_PARSE_SLAB_ENTRY_SIZE];
            if raw[0] == target_kind && read_u32_le(raw, 4) == id {
                return ZeroParseSlabEntry::from_le_bytes(raw).ok();
            }
        }
        None
    }

    /// Return a direct zero-copy byte slice into the mapped image for `(kind, id)`.
    #[must_use]
    pub fn slab_bytes(&self, kind: ZeroParseSlabKind, id: u32) -> Option<&'a [u8]> {
        let entry = self.find_slab(kind, id)?;
        let start = usize::try_from(entry.byte_offset).ok()?;
        let len = usize::try_from(entry.byte_len).ok()?;
        let end = start.checked_add(len)?;
        self.bytes.get(start..end)
    }

    /// Number of entities stored in the primary `SceneSoaColumn` slab.
    #[inline]
    #[must_use]
    pub const fn entity_count(&self) -> usize {
        self.entity_count
    }

    /// Read the `index`-th [`SceneEntitySoaRecord`] in O(1) directly from the mapped image
    /// with zero JSON/text parsing and zero heap allocation.
    #[inline]
    #[must_use]
    pub fn read_entity_soa(&self, index: usize) -> Option<SceneEntitySoaRecord> {
        if index >= self.entity_count {
            return None;
        }
        let offset = self.scene_soa_offset + index * SCENE_ENTITY_SOA_RECORD_SIZE;
        if offset + SCENE_ENTITY_SOA_RECORD_SIZE > self.scene_soa_offset + self.scene_soa_len {
            return None;
        }
        SceneEntitySoaRecord::from_le_bytes(
            self.bytes
                .get(offset..offset + SCENE_ENTITY_SOA_RECORD_SIZE)?,
        )
    }

    /// Verify that every VRAM slab (`MeshletPage`, `Cwbvh8Blas`, `FntcMaterialWeights`,
    /// `BobbinSm86Kernel`) is strictly 64 KiB aligned for SexOS Syscall 90 GPUDirect DMA.
    #[must_use]
    pub fn verify_vram_page_alignment(&self) -> bool {
        for i in 0..self.slab_count {
            let Some(entry) = self.slab_entry(i) else {
                return false;
            };
            let Some(kind) = entry.slab_kind() else {
                return false;
            };
            if kind.is_vram_slab() && !entry.byte_offset.is_multiple_of(VRAM_PAGE_ALIGNMENT as u64)
            {
                return false;
            }
        }
        true
    }

    /// Verify the FNV-1a `content_hash` of a specific slab's payload bytes on demand.
    #[must_use]
    pub fn verify_slab_content_hash(&self, kind: ZeroParseSlabKind, id: u32) -> bool {
        let Some(entry) = self.find_slab(kind, id) else {
            return false;
        };
        let Some(payload) = self.slab_bytes(kind, id) else {
            return false;
        };
        fnv1a_64(payload) == entry.content_hash
    }
}

/// Telemetry receipt returned by [`ZeroParseImageBuilder::build`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroParseBuildReceipt {
    pub total_bytes: usize,
    pub unique_slabs: usize,
    pub dedup_hits: usize,
    pub vram_pages_64k: usize,
    pub entity_count: usize,
}

#[derive(Clone, Debug)]
struct PendingSlab {
    kind: ZeroParseSlabKind,
    flags: u8,
    id: u32,
    element_count: u32,
    payload: Vec<u8>,
}

/// Build-time packer producing 64-byte/64 KiB aligned, FNV-1a deduplicated `.sexpkg-zero` images.
#[derive(Clone, Debug, Default)]
pub struct ZeroParseImageBuilder {
    slabs: Vec<PendingSlab>,
    entity_count: usize,
}

impl ZeroParseImageBuilder {
    /// Create an empty `.sexpkg-zero` image builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a slab to the image. Identical payloads with the same alignment tier are
    /// automatically deduplicated onto a single physical page via FNV-1a content addressing.
    pub fn add_slab(
        &mut self,
        kind: ZeroParseSlabKind,
        id: u32,
        element_count: u32,
        payload: Vec<u8>,
    ) -> &mut Self {
        self.add_slab_with_flags(kind, id, 0, element_count, payload)
    }

    /// Add a slab with explicit `flags` metadata.
    pub fn add_slab_with_flags(
        &mut self,
        kind: ZeroParseSlabKind,
        id: u32,
        flags: u8,
        element_count: u32,
        payload: Vec<u8>,
    ) -> &mut Self {
        if kind == ZeroParseSlabKind::SceneSoaColumn && id == 0 {
            self.entity_count = element_count as usize;
        }
        self.slabs.push(PendingSlab {
            kind,
            flags,
            id,
            element_count,
            payload,
        });
        self
    }

    /// Pack a slice of [`SceneEntitySoaRecord`]s into the primary 64-byte aligned
    /// `SceneSoaColumn` slab (`id = 0`).
    pub fn set_scene_entities(&mut self, records: &[SceneEntitySoaRecord]) -> &mut Self {
        let mut bytes = Vec::with_capacity(records.len() * SCENE_ENTITY_SOA_RECORD_SIZE);
        for rec in records {
            bytes.extend_from_slice(&rec.to_le_bytes());
        }
        self.entity_count = records.len();
        self.slabs
            .retain(|s| !(s.kind == ZeroParseSlabKind::SceneSoaColumn && s.id == 0));
        self.slabs.push(PendingSlab {
            kind: ZeroParseSlabKind::SceneSoaColumn,
            flags: 0,
            id: 0,
            element_count: records.len() as u32,
            payload: bytes,
        });
        self
    }

    /// Emit the complete `.sexpkg-zero` binary image and its [`ZeroParseBuildReceipt`].
    #[must_use]
    pub fn build(&self) -> (Vec<u8>, ZeroParseBuildReceipt) {
        let slab_count = self.slabs.len();
        let slab_table_offset = ZERO_PARSE_HEADER_SIZE;
        let slab_table_bytes = slab_count * ZERO_PARSE_SLAB_ENTRY_SIZE;

        // Place CPU cache-line slabs (SceneSoaColumn) before 64 KiB VRAM slabs to avoid
        // wasting 64 KiB padding gaps between small CPU tables.
        let mut order: Vec<usize> = (0..slab_count).collect();
        order.sort_by_key(|&idx| {
            let s = &self.slabs[idx];
            (s.kind.is_vram_slab(), s.kind as u8, s.id, idx)
        });

        let mut out = vec![0u8; slab_table_offset + slab_table_bytes];
        let mut entries: Vec<ZeroParseSlabEntry> = Vec::with_capacity(slab_count);

        // Content-addressed dedup map: (is_vram_tier, fnv1a_hash, payload_len) -> list of offsets.
        let mut dedup_index: HashMap<(bool, u64, usize), Vec<usize>> = HashMap::new();
        let mut unique_slabs = 0usize;
        let mut dedup_hits = 0usize;
        let mut vram_pages_64k = 0usize;
        let mut scene_soa_offset = 0u64;
        let mut scene_soa_len = 0u64;

        for idx in order {
            let slab = &self.slabs[idx];
            let is_vram = slab.kind.is_vram_slab();
            let alignment = slab.kind.required_alignment();
            let content_hash = fnv1a_64(&slab.payload);
            let dedup_key = (is_vram, content_hash, slab.payload.len());

            // Check if an identical physical slab was already written at this alignment tier.
            let mut reused_offset: Option<usize> = None;
            if let Some(candidates) = dedup_index.get(&dedup_key) {
                for &cand_offset in candidates {
                    if out[cand_offset..cand_offset + slab.payload.len()] == slab.payload[..] {
                        reused_offset = Some(cand_offset);
                        break;
                    }
                }
            }

            let physical_offset = if let Some(existing) = reused_offset {
                dedup_hits += 1;
                existing
            } else {
                let aligned_offset = align_up(out.len(), alignment);
                if aligned_offset > out.len() {
                    out.resize(aligned_offset, 0);
                }
                out.extend_from_slice(&slab.payload);
                unique_slabs += 1;
                if is_vram && !slab.payload.is_empty() {
                    vram_pages_64k += slab.payload.len().div_ceil(VRAM_PAGE_ALIGNMENT);
                }
                dedup_index
                    .entry(dedup_key)
                    .or_default()
                    .push(aligned_offset);
                aligned_offset
            };

            if slab.kind == ZeroParseSlabKind::SceneSoaColumn && slab.id == 0 {
                scene_soa_offset = physical_offset as u64;
                scene_soa_len = slab.payload.len() as u64;
            }

            entries.push(ZeroParseSlabEntry {
                kind: slab.kind as u8,
                flags: slab.flags,
                reserved: 0,
                id: slab.id,
                byte_offset: physical_offset as u64,
                byte_len: slab.payload.len() as u64,
                content_hash,
                element_count: slab.element_count,
                alignment: alignment as u32,
            });
        }

        // Write slab directory table.
        for (i, entry) in entries.iter().enumerate() {
            let start = slab_table_offset + i * ZERO_PARSE_SLAB_ENTRY_SIZE;
            out[start..start + ZERO_PARSE_SLAB_ENTRY_SIZE].copy_from_slice(&entry.to_le_bytes());
        }

        let total_bytes = out.len();

        // Populate 64-byte header (checksum field zeroed while computing hash).
        out[0..8].copy_from_slice(&SEXPKG_ZERO_MAGIC);
        out[8..12].copy_from_slice(&SEXPKG_ZERO_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes()); // flags
        out[16..20].copy_from_slice(&(slab_count as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.entity_count as u32).to_le_bytes());
        out[24..32].copy_from_slice(&(slab_table_offset as u64).to_le_bytes());
        out[32..40].copy_from_slice(&(total_bytes as u64).to_le_bytes());
        out[40..48].copy_from_slice(&0u64.to_le_bytes()); // checksum placeholder
        out[48..56].copy_from_slice(&scene_soa_offset.to_le_bytes());
        out[56..64].copy_from_slice(&scene_soa_len.to_le_bytes());

        let checksum = compute_header_and_table_checksum(
            &out[0..ZERO_PARSE_HEADER_SIZE],
            &out[slab_table_offset..slab_table_offset + slab_table_bytes],
        );
        out[40..48].copy_from_slice(&checksum.to_le_bytes());

        let receipt = ZeroParseBuildReceipt {
            total_bytes,
            unique_slabs,
            dedup_hits,
            vram_pages_64k,
            entity_count: self.entity_count,
        };

        (out, receipt)
    }
}

#[inline]
const fn align_up(value: usize, alignment: usize) -> usize {
    let mask = alignment - 1;
    (value + mask) & !mask
}

/// FNV-1a 64-bit checksum over the 64-byte header (excluding `[40..48]`) + slab directory table.
fn compute_header_and_table_checksum(header: &[u8], slab_table: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = FNV_OFFSET_BASIS;
    for &b in &header[0..40] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for &b in &header[48..64] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for &b in slab_table {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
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

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_entry_and_entity_soa_roundtrip_sizes() {
        let entry = ZeroParseSlabEntry {
            kind: ZeroParseSlabKind::MeshletPage as u8,
            flags: 0x03,
            reserved: 0,
            id: 42,
            byte_offset: VRAM_PAGE_ALIGNMENT as u64 * 2,
            byte_len: 16_384,
            content_hash: 0xdead_beef_cafe_babe,
            element_count: 128,
            alignment: VRAM_PAGE_ALIGNMENT as u32,
        };
        let encoded_entry = entry.to_le_bytes();
        assert_eq!(encoded_entry.len(), 40);
        let decoded_entry = ZeroParseSlabEntry::from_le_bytes(&encoded_entry).expect("decode");
        assert_eq!(decoded_entry, entry);

        let rec = SceneEntitySoaRecord {
            entity_id: 0x0001_0000_0000_002a,
            position: [1.5, -2.25, 42.0],
            rotation_quat: [0.0, 0.707_106_77, 0.0, 0.707_106_77],
            scale: [1.0, 2.0, 0.5],
            mesh_slab_id: 7,
            material_slab_id: 3,
            flags: 0x0000_0005,
            pad: 0,
        };
        let encoded_rec = rec.to_le_bytes();
        assert_eq!(encoded_rec.len(), 64);
        let decoded_rec = SceneEntitySoaRecord::from_le_bytes(&encoded_rec).expect("decode");
        assert_eq!(decoded_rec, rec);
    }

    #[test]
    fn deduplication_shares_identical_64k_vram_page() {
        let identical_meshlet_bytes = vec![0xABu8; 4096];
        let distinct_fntc_bytes = vec![0xCDu8; 2048];

        let mut builder = ZeroParseImageBuilder::new();
        builder
            .add_slab(
                ZeroParseSlabKind::MeshletPage,
                1,
                16,
                identical_meshlet_bytes.clone(),
            )
            .add_slab(
                ZeroParseSlabKind::MeshletPage,
                2,
                16,
                identical_meshlet_bytes.clone(),
            )
            .add_slab(
                ZeroParseSlabKind::FntcMaterialWeights,
                10,
                1,
                distinct_fntc_bytes.clone(),
            )
            .add_slab(
                ZeroParseSlabKind::FntcMaterialWeights,
                11,
                1,
                distinct_fntc_bytes.clone(),
            );

        let (image, receipt) = builder.build();
        assert_eq!(receipt.unique_slabs, 2);
        assert_eq!(receipt.dedup_hits, 2);
        assert_eq!(receipt.vram_pages_64k, 2);
        assert_eq!(receipt.total_bytes, image.len());

        let view = ZeroParseImageView::mount(&image).expect("valid image");
        assert!(view.verify_vram_page_alignment());
        assert_eq!(view.slab_count(), 4);

        let e1 = view
            .find_slab(ZeroParseSlabKind::MeshletPage, 1)
            .expect("meshlet 1");
        let e2 = view
            .find_slab(ZeroParseSlabKind::MeshletPage, 2)
            .expect("meshlet 2");
        assert_eq!(e1.byte_offset, e2.byte_offset);
        assert_eq!(e1.byte_offset % VRAM_PAGE_ALIGNMENT as u64, 0);
        assert_eq!(
            view.slab_bytes(ZeroParseSlabKind::MeshletPage, 1),
            Some(identical_meshlet_bytes.as_slice())
        );
        assert_eq!(
            view.slab_bytes(ZeroParseSlabKind::MeshletPage, 2),
            Some(identical_meshlet_bytes.as_slice())
        );

        let m10 = view
            .find_slab(ZeroParseSlabKind::FntcMaterialWeights, 10)
            .expect("fntc 10");
        let m11 = view
            .find_slab(ZeroParseSlabKind::FntcMaterialWeights, 11)
            .expect("fntc 11");
        assert_eq!(m10.byte_offset, m11.byte_offset);
        assert_eq!(m10.byte_offset % VRAM_PAGE_ALIGNMENT as u64, 0);
        assert_ne!(e1.byte_offset, m10.byte_offset);
    }

    #[test]
    fn corrupted_checksum_and_misaligned_vram_slab_rejected() {
        let mut builder = ZeroParseImageBuilder::new();
        builder
            .set_scene_entities(&[SceneEntitySoaRecord {
                entity_id: 99,
                position: [10.0, 20.0, 30.0],
                ..SceneEntitySoaRecord::default()
            }])
            .add_slab(ZeroParseSlabKind::Cwbvh8Blas, 1, 4, vec![0x55u8; 320]);

        let (image, _receipt) = builder.build();
        assert!(ZeroParseImageView::mount(&image).is_ok());

        // 1. Corrupt a byte in the slab directory -> ChecksumMismatch.
        let mut corrupt_checksum = image.clone();
        corrupt_checksum[ZERO_PARSE_HEADER_SIZE + 5] ^= 0x01;
        let err = ZeroParseImageView::mount(&corrupt_checksum).unwrap_err();
        assert!(matches!(err, ZeroParseError::ChecksumMismatch { .. }));

        // 2. Corrupt magic -> InvalidMagic.
        let mut corrupt_magic = image.clone();
        corrupt_magic[0] = b'X';
        assert_eq!(
            ZeroParseImageView::mount(&corrupt_magic).unwrap_err(),
            ZeroParseError::InvalidMagic
        );

        // 3. Recompute checksum after deliberately misaligning VRAM slab offset -> MisalignedVramSlab.
        let mut misaligned = image.clone();
        let slab_count = read_u32_le(&misaligned, 16) as usize;
        for i in 0..slab_count {
            let start = ZERO_PARSE_HEADER_SIZE + i * ZERO_PARSE_SLAB_ENTRY_SIZE;
            if misaligned[start] == ZeroParseSlabKind::Cwbvh8Blas as u8 {
                let bad_offset = read_u64_le(&misaligned, start + 8) - 64;
                misaligned[start + 8..start + 16].copy_from_slice(&bad_offset.to_le_bytes());
            }
        }
        let table_end = ZERO_PARSE_HEADER_SIZE + slab_count * ZERO_PARSE_SLAB_ENTRY_SIZE;
        let new_hash = compute_header_and_table_checksum(
            &misaligned[0..ZERO_PARSE_HEADER_SIZE],
            &misaligned[ZERO_PARSE_HEADER_SIZE..table_end],
        );
        misaligned[40..48].copy_from_slice(&new_hash.to_le_bytes());

        let err = ZeroParseImageView::mount(&misaligned).unwrap_err();
        assert!(matches!(
            err,
            ZeroParseError::MisalignedVramSlab {
                kind: ZeroParseSlabKind::Cwbvh8Blas,
                id: 1,
                ..
            }
        ));
    }
}
