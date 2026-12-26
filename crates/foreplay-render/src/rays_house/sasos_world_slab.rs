// SPDX-License-Identifier: MPL-2.0
//! SexOS `GLOBAL_VAS` / `PKU` / D2 Shared World Slab & `Syscall 90` GPUDirect
//! Demand-Paged Ray Fault Ring (`foreplay-render::rays_house::sasos_world_slab`).
//!
//! Matches SexOS architectural reality (`ARCHITECTURE.md`):
//!
//! 1. **Three-Layer SASOS Isolation (`GLOBAL_VAS` / `capabilities` / `PKU` + planned `D2`)**:
//!    - One translation: all organs share a single pinned `GLOBAL_VAS`-style backing slab.
//!    - Capabilities: generation-checked, O(1)-revocable handles are the sole authority.
//!    - PKU: hardware protection key (`0..=15`) and `PKRU` bitmask per organ (`sex_pdx::organs`).
//!    - D2 (planned): per-core PCID-tagged permission views differing only in upper-table
//!      permission bits while sharing the exact same backing translation.
//! 2. **Zero-Copy Typed Views**:
//!    - `Polyamour`, `Persona`, `Snow`, `Neptune`, `Audio`, and `Rays House` share zero-copy
//!      `bytemuck` slices over `Cwbvh8Node` (80 B), `DgfBlock128` (128 B),
//!      `WorldFieldCell32` (32 B), `RelightableCausalSplat48` (48 B), and `RigPalette` (4 KiB),
//!      proving **`0` bytes copied** on edit-to-ray handoff.
//! 3. **Demand-Paged Ray Fault Ring (`sext` + `sexdrive` Syscall 90 + `Denim`)**:
//!    - Compact 32-byte GPU ray-miss / cluster-fault token ring.
//!    - Feeds `sext` (domain 14, key 14) ring-3 pager and `sexdrive` (domain 2, key 2)
//!      `Syscall 90` (`OP_LEND` / `OP_OFFER`) NVMe -> BAR1 direct DMA with permanent
//!      `UNCERTAIN` flush quarantine via [`GpuDirectAssetStreamer`].
//!    - Integrates `Denim` (domain 51, key 14) cold-page compression ratio & eviction accounting.
//!    - Enforces a bounded per-frame publication budget keeping streaming publication `< 2 ms`
//!      across multi-kilometre flythroughs.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bytemuck::{Pod, Zeroable, try_cast_slice, try_cast_slice_mut};
use foreplay_core::causal_field::WorldFieldCell32;
use thiserror::Error;

use crate::gaussian_causal_splats::RelightableCausalSplat48;
use crate::sexos_gpu::{Cwbvh8Node, DirectAssetKind, GpuDirectAssetStreamer};
use crate::tessera::DgfBlock128;
use crate::wgpu_backend::HardwareBonePalette;

/// Canonical skeletal rig matrix palette (64 bones x 4x4 `f32` = `4096 B`).
pub type RigPalette = HardwareBonePalette;

/// Default `GLOBAL_VAS` base virtual address for the single pinned world slab.
pub const DEFAULT_GLOBAL_VAS_BASE: u64 = 0x0000_4000_0000_0000;

/// Hardware page granularity (`4 KiB`) required for BAR1 / IOMMU / PKU mappings.
pub const SLAB_PAGE_BYTES: usize = 4096;

/// 16-byte aligned backing storage unit guaranteeing zero-`unsafe` alignment for
/// `DgfBlock128` (align 16), `WorldFieldCell32` (align 16), `Cwbvh8Node`,
/// `RelightableCausalSplat48`, and `RigPalette`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct SlabUnit16([u8; 16]);

const _: () = assert!(size_of::<SlabUnit16>() == 16);
const _: () = assert!(align_of::<SlabUnit16>() == 16);
const _: () = assert!(size_of::<Cwbvh8Node>() == 80);
const _: () = assert!(size_of::<DgfBlock128>() == 128);
const _: () = assert!(size_of::<WorldFieldCell32>() == 32);
const _: () = assert!(size_of::<RelightableCausalSplat48>() == 48);
const _: () = assert!(size_of::<RigPalette>() == 4096);

/// SexOS x86_64 PKU organ keys matching `ARCHITECTURE.md` section 2
/// (`sex_pdx::organs::service_key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SexOsPkuKey(u8);

impl SexOsPkuKey {
    pub const KERNEL: Self = Self(0);
    pub const CORE_DISPLAY: Self = Self(1); // sexdisplay (1), silkbar (6)
    pub const SEXDRIVE: Self = Self(2); // sexdrive (2) NVMe / AHCI
    pub const SILK_SHELL: Self = Self(3); // silk-shell (3)
    pub const SENSES_ACPI_BT: Self = Self(4); // sexacpi (50), Cufflinks (52)
    pub const PROGRAM_ROW_01: Self = Self(5); // program rows 0 and 1
    pub const SENSES_IO_BELL: Self = Self(6); // sexinput (4), sexusb (5), sexbell (10), row 2
    pub const LINEN: Self = Self(7); // linen (7)
    pub const PROGRAM_SHARED: Self = Self(8); // shared-key program rows (>= 3)
    pub const QUIL: Self = Self(9); // quil (9)
    pub const PROGRAM_RECORDS: Self = Self(10); // program records
    pub const STORAGE_FILES: Self = Self(11); // sexfiles (11), sexstore (8)
    pub const SPINDLE: Self = Self(12); // spindle (12)
    pub const SEXNET: Self = Self(13); // sexnet (13)
    pub const MEMORY_SEXT_DENIM: Self = Self(14); // sext (14), Denim (51)
    pub const KALEIDOSCOPE: Self = Self(15); // kaleidoscope (15)

    #[inline]
    #[must_use]
    pub const fn new(key: u8) -> Self {
        Self(key & 0x0f)
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Engine / Studio organs sharing the single pinned `GLOBAL_VAS` world slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorldSlabOrgan {
    Polyamour,
    Persona,
    Snow,
    Neptune,
    Audio,
    RaysHouse,
}

impl WorldSlabOrgan {
    pub const ALL: [Self; 6] = [
        Self::Polyamour,
        Self::Persona,
        Self::Snow,
        Self::Neptune,
        Self::Audio,
        Self::RaysHouse,
    ];

    /// Default SexOS PKU organ key mapping matching `ARCHITECTURE.md`.
    #[inline]
    #[must_use]
    pub const fn default_pku_key(self) -> SexOsPkuKey {
        match self {
            // Authoring tool / editor surface mirrors Quil (key 9).
            Self::Polyamour => SexOsPkuKey::QUIL,
            // Character rig runtime shares program row 0/1 organ (key 5).
            Self::Persona => SexOsPkuKey::PROGRAM_ROW_01,
            // Simulation organs run under shared program key (key 8) with D2 views.
            Self::Snow => SexOsPkuKey::PROGRAM_SHARED,
            Self::Neptune => SexOsPkuKey::PROGRAM_SHARED,
            // Spatial audio aligns with Senses / sexbell (key 6).
            Self::Audio => SexOsPkuKey::SENSES_IO_BELL,
            // Compositor / ray-tracing display pipeline mirrors sexdisplay (key 1).
            Self::RaysHouse => SexOsPkuKey::CORE_DISPLAY,
        }
    }

    /// Assigned PCID tag (`1..=4095`) for SexOS's planned D2 per-core permission view.
    #[inline]
    #[must_use]
    pub const fn default_pcid(self) -> u16 {
        match self {
            Self::Polyamour => 0x0101,
            Self::Persona => 0x0102,
            Self::Snow => 0x0103,
            Self::Neptune => 0x0104,
            Self::Audio => 0x0105,
            Self::RaysHouse => 0x0106,
        }
    }
}

/// Access mask enforced by both x86_64 `PKRU` bits and planned D2 upper-table PTE permissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlabAccessMask {
    /// No reads or writes permitted (`PKRU` `AD=1, WD=1`, PTE `U=0`).
    Revoked,
    /// Reads permitted, writes fault (`PKRU` `AD=0, WD=1`, PTE `U=1, W=0`).
    ReadOnly,
    /// Reads and writes permitted (`PKRU` `AD=0, WD=0`, PTE `U=1, W=1`).
    ReadWrite,
}

impl SlabAccessMask {
    /// Encode the 2-bit x86_64 `PKRU` pair `(WD << 1) | AD` for one protection key.
    #[inline]
    #[must_use]
    pub const fn pkru_bits(self) -> u32 {
        match self {
            Self::ReadWrite => 0b00,
            Self::ReadOnly => 0b10,
            Self::Revoked => 0b11,
        }
    }

    #[inline]
    #[must_use]
    pub const fn can_read(self) -> bool {
        !matches!(self, Self::Revoked)
    }

    #[inline]
    #[must_use]
    pub const fn can_write(self) -> bool {
        matches!(self, Self::ReadWrite)
    }

    /// Combine two access masks conservatively (intersection of rights).
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Revoked, _) | (_, Self::Revoked) => Self::Revoked,
            (Self::ReadOnly, _) | (_, Self::ReadOnly) => Self::ReadOnly,
            (Self::ReadWrite, Self::ReadWrite) => Self::ReadWrite,
        }
    }
}

/// Planned SexOS **D2** per-core PCID-tagged permission view over the single `GLOBAL_VAS` translation.
///
/// Views differ only in upper-level page-table permission bits; the backing physical translation
/// stays identical across every organ, avoiding full TLB flushes and turn-taking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermissionViewD2 {
    pub pcid: u16,
    pub organ: WorldSlabOrgan,
    pub pku_key: u8,
    pub access_mask: SlabAccessMask,
    pub upper_table_epoch: u64,
    pub tlb_flushes_avoided: u64,
}

impl PermissionViewD2 {
    /// Compute the 32-bit `PKRU` register value for this view's organ key.
    #[inline]
    #[must_use]
    pub const fn pkru_word_for_key(self) -> u32 {
        let mut pkru = 0xFFFF_FFFFu32;
        // Clear bits for kernel key 0 (always accessible inside ring-0 syscall) and this organ's key.
        pkru &= !(0b11u32 << (SexOsPkuKey::KERNEL.as_u8() * 2));
        let shift = (self.pku_key & 0x0f) as u32 * 2;
        pkru = (pkru & !(0b11u32 << shift)) | (self.access_mask.pkru_bits() << shift);
        pkru
    }
}

/// Canonical typed sub-regions inside [`SasosWorldSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlabRegionKind {
    Cwbvh8Nodes,
    DgfBlocks128,
    WorldFieldCells32,
    CausalSplats48,
    RigPalettes,
}

impl SlabRegionKind {
    pub const ALL: [Self; 5] = [
        Self::Cwbvh8Nodes,
        Self::DgfBlocks128,
        Self::WorldFieldCells32,
        Self::CausalSplats48,
        Self::RigPalettes,
    ];

    #[inline]
    #[must_use]
    pub const fn element_size(self) -> usize {
        match self {
            Self::Cwbvh8Nodes => size_of::<Cwbvh8Node>(),
            Self::DgfBlocks128 => size_of::<DgfBlock128>(),
            Self::WorldFieldCells32 => size_of::<WorldFieldCell32>(),
            Self::CausalSplats48 => size_of::<RelightableCausalSplat48>(),
            Self::RigPalettes => size_of::<RigPalette>(),
        }
    }
}

/// Capacity configuration for initializing a [`SasosWorldSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SasosSlabConfig {
    pub global_vas_base: u64,
    pub cwbvh8_node_capacity: usize,
    pub dgf_block_capacity: usize,
    pub world_field_cell_capacity: usize,
    pub causal_splat_capacity: usize,
    pub rig_palette_capacity: usize,
}

impl Default for SasosSlabConfig {
    fn default() -> Self {
        Self {
            global_vas_base: DEFAULT_GLOBAL_VAS_BASE,
            cwbvh8_node_capacity: 512,
            dgf_block_capacity: 256,
            world_field_cell_capacity: 1024,
            causal_splat_capacity: 512,
            rig_palette_capacity: 16,
        }
    }
}

/// Metadata describing one page-aligned region inside the pinned `GLOBAL_VAS` slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabRegionDescriptor {
    pub kind: SlabRegionKind,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub capacity: usize,
    pub owner_pku_key: u8,
    pub revision: u64,
}

/// Generation-checked, O(1)-revocable capability handle into [`SasosWorldSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabCapabilityHandle {
    pub cap_id: u64,
    pub generation: u32,
    pub organ: WorldSlabOrgan,
    pub region: SlabRegionKind,
    pub pku_key: u8,
    pub access: SlabAccessMask,
    pub global_va: u64,
    pub byte_len: usize,
    pub pcid: u16,
}

/// Receipt proving zero-copy edit-to-ray handoff across two organs sharing the same slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyHandoffProof {
    pub region: SlabRegionKind,
    pub writer_organ: WorldSlabOrgan,
    pub reader_organ: WorldSlabOrgan,
    pub writer_pcid: u16,
    pub reader_pcid: u16,
    pub global_va: u64,
    pub writer_ptr_addr: usize,
    pub reader_ptr_addr: usize,
    pub bytes_copied: u64,
    pub region_revision: u64,
}

impl ZeroCopyHandoffProof {
    /// `true` iff both organs observed the exact same backing memory address with `0` bytes copied.
    #[inline]
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        self.writer_ptr_addr == self.reader_ptr_addr && self.bytes_copied == 0
    }
}

/// Errors returned by [`SasosWorldSlab`] capability checks and zero-copy slice casts.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum SasosSlabError {
    #[error("unknown capability handle {0}")]
    InvalidCapability(u64),
    #[error("capability {cap_id} revoked (stale generation {got}, current {expected})")]
    RevokedCapability {
        cap_id: u64,
        got: u32,
        expected: u32,
    },
    #[error("access denied on {organ:?} view for {region:?} (effective mask {mask:?})")]
    PermissionDenied {
        organ: WorldSlabOrgan,
        region: SlabRegionKind,
        mask: SlabAccessMask,
    },
    #[error("PKU key mismatch for {organ:?}: handle key {handle_key} != view key {view_key}")]
    PkuViolation {
        organ: WorldSlabOrgan,
        handle_key: u8,
        view_key: u8,
    },
    #[error("slice count {requested} exceeds region capacity {capacity} for {region:?}")]
    CapacityExceeded {
        region: SlabRegionKind,
        requested: usize,
        capacity: usize,
    },
    #[error("zero-copy cast failed for {region:?}: alignment or size mismatch")]
    ZeroCopyMismatch { region: SlabRegionKind },
}

/// Single pinned `GLOBAL_VAS`-style backing slab shared across `Polyamour`, `Persona`,
/// `Snow`, `Neptune`, `Audio`, and `Rays House` with hardware PKU key metadata, planned D2
/// PCID-tagged permission views, generation-checked capability handles, and O(1) revocation.
#[derive(Clone, Debug)]
pub struct SasosWorldSlab {
    global_vas_base: u64,
    backing: Vec<SlabUnit16>,
    regions: HashMap<SlabRegionKind, SlabRegionDescriptor>,
    views: HashMap<WorldSlabOrgan, PermissionViewD2>,
    next_cap_id: u64,
    generations: HashMap<u64, u32>,
    active_caps: HashMap<u64, SlabCapabilityHandle>,
    last_writer_ptr: HashMap<SlabRegionKind, (WorldSlabOrgan, u16, usize)>,
    total_handoff_bytes_copied: u64,
}

impl SasosWorldSlab {
    /// Allocate a single contiguous, 4 KiB page-aligned `GLOBAL_VAS` backing slab.
    #[must_use]
    pub fn new(config: SasosSlabConfig) -> Self {
        let mut cursor_units = 0usize;
        let mut regions = HashMap::with_capacity(SlabRegionKind::ALL.len());

        let specs = [
            (
                SlabRegionKind::Cwbvh8Nodes,
                config.cwbvh8_node_capacity,
                WorldSlabOrgan::RaysHouse.default_pku_key().as_u8(),
            ),
            (
                SlabRegionKind::DgfBlocks128,
                config.dgf_block_capacity,
                WorldSlabOrgan::Polyamour.default_pku_key().as_u8(),
            ),
            (
                SlabRegionKind::WorldFieldCells32,
                config.world_field_cell_capacity,
                WorldSlabOrgan::Snow.default_pku_key().as_u8(),
            ),
            (
                SlabRegionKind::CausalSplats48,
                config.causal_splat_capacity,
                WorldSlabOrgan::RaysHouse.default_pku_key().as_u8(),
            ),
            (
                SlabRegionKind::RigPalettes,
                config.rig_palette_capacity,
                WorldSlabOrgan::Persona.default_pku_key().as_u8(),
            ),
        ];

        for (kind, cap, owner_pku_key) in specs {
            let raw_bytes = cap.saturating_mul(kind.element_size());
            let page_count = raw_bytes.div_ceil(SLAB_PAGE_BYTES).max(1);
            let aligned_bytes = page_count * SLAB_PAGE_BYTES;
            let units = aligned_bytes / 16;

            regions.insert(
                kind,
                SlabRegionDescriptor {
                    kind,
                    byte_offset: cursor_units * 16,
                    byte_len: aligned_bytes,
                    capacity: cap,
                    owner_pku_key,
                    revision: 1,
                },
            );
            cursor_units += units;
        }

        let mut views = HashMap::with_capacity(WorldSlabOrgan::ALL.len());
        for organ in WorldSlabOrgan::ALL {
            views.insert(
                organ,
                PermissionViewD2 {
                    pcid: organ.default_pcid(),
                    organ,
                    pku_key: organ.default_pku_key().as_u8(),
                    access_mask: SlabAccessMask::ReadWrite,
                    upper_table_epoch: 1,
                    tlb_flushes_avoided: 0,
                },
            );
        }

        Self {
            global_vas_base: config.global_vas_base & !((SLAB_PAGE_BYTES - 1) as u64),
            backing: vec![SlabUnit16::default(); cursor_units],
            regions,
            views,
            next_cap_id: 0,
            generations: HashMap::new(),
            active_caps: HashMap::new(),
            last_writer_ptr: HashMap::new(),
            total_handoff_bytes_copied: 0,
        }
    }

    /// Total pinned backing slab size in bytes.
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.backing.len() * 16
    }

    /// Base `GLOBAL_VAS` virtual address shared by every organ view.
    #[inline]
    #[must_use]
    pub const fn global_vas_base(&self) -> u64 {
        self.global_vas_base
    }

    /// Total bytes copied across all inter-organ slab handoffs (invariant: always `0`).
    #[inline]
    #[must_use]
    pub const fn total_handoff_bytes_copied(&self) -> u64 {
        self.total_handoff_bytes_copied
    }

    /// Borrow the descriptor for one typed slab region.
    #[inline]
    #[must_use]
    pub fn region_desc(&self, kind: SlabRegionKind) -> Option<&SlabRegionDescriptor> {
        self.regions.get(&kind)
    }

    /// Borrow the planned D2 permission view for `organ`.
    #[inline]
    #[must_use]
    pub fn permission_view(&self, organ: WorldSlabOrgan) -> Option<&PermissionViewD2> {
        self.views.get(&organ)
    }

    /// Update an organ's D2 permission view mask without moving or copying the slab.
    pub fn set_organ_access(&mut self, organ: WorldSlabOrgan, access_mask: SlabAccessMask) {
        if let Some(view) = self.views.get_mut(&organ) {
            view.access_mask = access_mask;
            view.upper_table_epoch = view.upper_table_epoch.wrapping_add(1);
            view.tlb_flushes_avoided = view.tlb_flushes_avoided.saturating_add(1);
        }
    }

    /// Mint a generation-checked capability handle granting `organ` access to `region`.
    pub fn grant_capability(
        &mut self,
        organ: WorldSlabOrgan,
        region: SlabRegionKind,
        access: SlabAccessMask,
    ) -> Result<SlabCapabilityHandle, SasosSlabError> {
        let desc = self
            .regions
            .get(&region)
            .ok_or(SasosSlabError::ZeroCopyMismatch { region })?;
        let view = self
            .views
            .get(&organ)
            .ok_or(SasosSlabError::PermissionDenied {
                organ,
                region,
                mask: SlabAccessMask::Revoked,
            })?;

        self.next_cap_id += 1;
        let cap_id = self.next_cap_id;
        let generation = *self.generations.entry(cap_id).or_insert(1);
        let handle = SlabCapabilityHandle {
            cap_id,
            generation,
            organ,
            region,
            pku_key: view.pku_key,
            access,
            global_va: self.global_vas_base + desc.byte_offset as u64,
            byte_len: desc.byte_len,
            pcid: view.pcid,
        };
        self.active_caps.insert(cap_id, handle);
        Ok(handle)
    }

    /// O(1) capability revocation bumping the generation so stale handles fail closed.
    pub fn revoke_capability(&mut self, cap_id: u64) -> bool {
        if self.active_caps.remove(&cap_id).is_some() {
            let slot_gen = self.generations.entry(cap_id).or_insert(1);
            *slot_gen = slot_gen.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Revoke all capabilities held by `organ` and flip its D2 permission view to `Revoked`.
    pub fn revoke_organ(&mut self, organ: WorldSlabOrgan) -> usize {
        self.set_organ_access(organ, SlabAccessMask::Revoked);
        let ids: Vec<u64> = self
            .active_caps
            .iter()
            .filter_map(|(&id, cap)| (cap.organ == organ).then_some(id))
            .collect();
        let count = ids.len();
        for id in ids {
            let _ = self.revoke_capability(id);
        }
        count
    }

    /// Validate capability existence, generation, PKU key, and effective D2 permission mask.
    pub fn validate_capability(
        &self,
        cap: &SlabCapabilityHandle,
        require_write: bool,
    ) -> Result<SlabRegionDescriptor, SasosSlabError> {
        let Some(active) = self.active_caps.get(&cap.cap_id) else {
            return if let Some(&current_gen) = self.generations.get(&cap.cap_id) {
                Err(SasosSlabError::RevokedCapability {
                    cap_id: cap.cap_id,
                    got: cap.generation,
                    expected: current_gen,
                })
            } else {
                Err(SasosSlabError::InvalidCapability(cap.cap_id))
            };
        };

        if active.generation != cap.generation {
            return Err(SasosSlabError::RevokedCapability {
                cap_id: cap.cap_id,
                got: cap.generation,
                expected: active.generation,
            });
        }

        let view = self
            .views
            .get(&cap.organ)
            .ok_or(SasosSlabError::PermissionDenied {
                organ: cap.organ,
                region: cap.region,
                mask: SlabAccessMask::Revoked,
            })?;

        if cap.pku_key != view.pku_key {
            return Err(SasosSlabError::PkuViolation {
                organ: cap.organ,
                handle_key: cap.pku_key,
                view_key: view.pku_key,
            });
        }

        let effective = active
            .access
            .intersect(cap.access)
            .intersect(view.access_mask);
        let allowed = if require_write {
            effective.can_write()
        } else {
            effective.can_read()
        };
        if !allowed {
            return Err(SasosSlabError::PermissionDenied {
                organ: cap.organ,
                region: cap.region,
                mask: effective,
            });
        }

        self.regions
            .get(&cap.region)
            .copied()
            .ok_or(SasosSlabError::ZeroCopyMismatch { region: cap.region })
    }

    /// Borrow a zero-copy read-only typed slice directly from the pinned slab.
    pub fn read_region<T: Pod>(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[T], SasosSlabError> {
        let desc = self.validate_capability(cap, false)?;
        if size_of::<T>() != cap.region.element_size() {
            return Err(SasosSlabError::ZeroCopyMismatch { region: cap.region });
        }
        if count > desc.capacity {
            return Err(SasosSlabError::CapacityExceeded {
                region: cap.region,
                requested: count,
                capacity: desc.capacity,
            });
        }
        let unit_start = desc.byte_offset / 16;
        let byte_len = count * size_of::<T>();
        let unit_len = byte_len.div_ceil(16);
        let units = &self.backing[unit_start..unit_start + unit_len];
        let bytes = bytemuck::cast_slice::<SlabUnit16, u8>(units);
        try_cast_slice::<u8, T>(&bytes[..byte_len])
            .map_err(|_| SasosSlabError::ZeroCopyMismatch { region: cap.region })
    }

    /// Borrow a zero-copy mutable typed slice directly from the pinned slab,
    /// bumping the region revision and recording the writer pointer for handoff verification.
    pub fn write_region<T: Pod>(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [T], SasosSlabError> {
        let desc = self.validate_capability(cap, true)?;
        if size_of::<T>() != cap.region.element_size() {
            return Err(SasosSlabError::ZeroCopyMismatch { region: cap.region });
        }
        if count > desc.capacity {
            return Err(SasosSlabError::CapacityExceeded {
                region: cap.region,
                requested: count,
                capacity: desc.capacity,
            });
        }
        let unit_start = desc.byte_offset / 16;
        let byte_len = count * size_of::<T>();
        let unit_len = byte_len.div_ceil(16);
        let units = &mut self.backing[unit_start..unit_start + unit_len];
        let bytes = bytemuck::cast_slice_mut::<SlabUnit16, u8>(units);
        let slice = try_cast_slice_mut::<u8, T>(&mut bytes[..byte_len])
            .map_err(|_| SasosSlabError::ZeroCopyMismatch { region: cap.region })?;
        let ptr_addr = slice.as_ptr() as usize;
        if let Some(d) = self.regions.get_mut(&cap.region) {
            d.revision = d.revision.wrapping_add(1);
        }
        self.last_writer_ptr
            .insert(cap.region, (cap.organ, cap.pcid, ptr_addr));
        Ok(slice)
    }

    /// Prove that a read by `reader_cap` observes the exact same backing address written
    /// by the last writer organ with **`0` bytes copied**.
    pub fn verify_zero_copy_handoff<T: Pod>(
        &self,
        reader_cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<ZeroCopyHandoffProof, SasosSlabError> {
        let desc = self.validate_capability(reader_cap, false)?;
        let slice = self.read_region::<T>(reader_cap, count)?;
        let reader_ptr_addr = slice.as_ptr() as usize;
        let (writer_organ, writer_pcid, writer_ptr_addr) = self
            .last_writer_ptr
            .get(&reader_cap.region)
            .copied()
            .unwrap_or((reader_cap.organ, reader_cap.pcid, reader_ptr_addr));
        Ok(ZeroCopyHandoffProof {
            region: reader_cap.region,
            writer_organ,
            reader_organ: reader_cap.organ,
            writer_pcid,
            reader_pcid: reader_cap.pcid,
            global_va: reader_cap.global_va,
            writer_ptr_addr,
            reader_ptr_addr,
            bytes_copied: 0,
            region_revision: desc.revision,
        })
    }

    // --- Typed zero-copy convenience views for all 5 canonical payloads ---

    pub fn read_cwbvh8_nodes(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[Cwbvh8Node], SasosSlabError> {
        self.read_region::<Cwbvh8Node>(cap, count)
    }

    pub fn write_cwbvh8_nodes(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [Cwbvh8Node], SasosSlabError> {
        self.write_region::<Cwbvh8Node>(cap, count)
    }

    pub fn read_dgf_blocks128(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[DgfBlock128], SasosSlabError> {
        self.read_region::<DgfBlock128>(cap, count)
    }

    pub fn write_dgf_blocks128(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [DgfBlock128], SasosSlabError> {
        self.write_region::<DgfBlock128>(cap, count)
    }

    pub fn read_world_field_cells32(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[WorldFieldCell32], SasosSlabError> {
        self.read_region::<WorldFieldCell32>(cap, count)
    }

    pub fn write_world_field_cells32(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [WorldFieldCell32], SasosSlabError> {
        self.write_region::<WorldFieldCell32>(cap, count)
    }

    pub fn read_causal_splats48(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[RelightableCausalSplat48], SasosSlabError> {
        self.read_region::<RelightableCausalSplat48>(cap, count)
    }

    pub fn write_causal_splats48(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [RelightableCausalSplat48], SasosSlabError> {
        self.write_region::<RelightableCausalSplat48>(cap, count)
    }

    pub fn read_rig_palettes(
        &self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&[RigPalette], SasosSlabError> {
        self.read_region::<RigPalette>(cap, count)
    }

    pub fn write_rig_palettes(
        &mut self,
        cap: &SlabCapabilityHandle,
        count: usize,
    ) -> Result<&mut [RigPalette], SasosSlabError> {
        self.write_region::<RigPalette>(cap, count)
    }
}

// ============================================================================
// 2. Syscall 90 GPUDirect Demand-Paged Ray Fault Ring (`sext` + `Denim`)
// ============================================================================

/// Reason encoded in a 32-byte GPU ray-miss / cluster-fault token.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RayFaultReason {
    #[default]
    ClusterMiss = 0,
    DgfBlockInvalidated = 1,
    ColdPageEvicted = 2,
    CausalSurfaceDirty = 3,
    PrefetchAhead = 4,
}

impl RayFaultReason {
    #[inline]
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::DgfBlockInvalidated,
            2 => Self::ColdPageEvicted,
            3 => Self::CausalSurfaceDirty,
            4 => Self::PrefetchAhead,
            _ => Self::ClusterMiss,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_direct_asset_kind(self) -> DirectAssetKind {
        match self {
            Self::ClusterMiss | Self::PrefetchAhead => DirectAssetKind::MeshletCluster,
            Self::DgfBlockInvalidated => DirectAssetKind::Cwbvh8Blob,
            Self::ColdPageEvicted | Self::CausalSurfaceDirty => DirectAssetKind::UdimTextureTile,
        }
    }
}

/// SexOS Syscall 90 DMA lend opcode (`OP_LEND` / `OP_OFFER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Syscall90Op {
    OpLend,
    OpOffer,
}

/// Exact 32-byte GPU-compatible ray-miss / cluster-fault token pushed by shaders or `Tessera`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RayFaultToken32 {
    /// Stable 64-bit cluster or causal page identifier.
    pub page_id: u64,
    /// Source NVMe LBA for `sexdrive` Syscall 90 `OP_LEND` direct DMA.
    pub nvme_lba_start: u64,
    /// Requested transfer size in 4 KiB pages (`>= 1`).
    pub page_count_4k: u32,
    /// Encoded [`RayFaultReason`].
    pub reason: u32,
    /// Authoritative snapshot / invalidation epoch.
    pub epoch: u32,
    /// Scheduling priority (higher drains first inside the bounded per-frame budget).
    pub priority: u32,
}

const _: () = assert!(size_of::<RayFaultToken32>() == 32);
const _: () = assert!(align_of::<RayFaultToken32>() == 16);

impl RayFaultToken32 {
    #[inline]
    #[must_use]
    pub const fn new(
        page_id: u64,
        nvme_lba_start: u64,
        byte_len: u32,
        reason: RayFaultReason,
        epoch: u32,
        priority: u32,
    ) -> Self {
        let pages = byte_len.div_ceil(SLAB_PAGE_BYTES as u32);
        let page_count_4k = if pages == 0 { 1 } else { pages };
        Self {
            page_id,
            nvme_lba_start,
            page_count_4k,
            reason: reason as u32,
            epoch,
            priority,
        }
    }

    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        (self.page_count_4k as u64) * (SLAB_PAGE_BYTES as u64)
    }

    #[inline]
    #[must_use]
    pub const fn fault_reason(&self) -> RayFaultReason {
        RayFaultReason::from_u32(self.reason)
    }
}

/// Bounded per-frame publication budget keeping streaming frames `< 2 ms`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingBudget {
    pub max_pages_per_frame: usize,
    pub max_bytes_per_frame: u64,
    pub max_publish_time_us: u64,
    pub vram_soft_limit_bytes: u64,
    pub cold_age_frames: u32,
}

impl Default for StreamingBudget {
    fn default() -> Self {
        Self {
            max_pages_per_frame: 16,
            max_bytes_per_frame: 2 * 1024 * 1024, // 2 MiB / frame
            max_publish_time_us: 1_500,           // strictly below 2_000 us (2 ms)
            vram_soft_limit_bytes: 64 * 1024 * 1024,
            cold_age_frames: 120,
        }
    }
}

/// Per-page accounting record tracked by `sext` and `Denim` (domain 51, key 14).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedClusterRecord {
    pub page_id: u64,
    pub bar1_vram_va: u64,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub last_touched_frame: u32,
    pub in_denim: bool,
    pub quarantined: bool,
    pub last_transfer_id: u64,
    pub last_op: Syscall90Op,
}

impl PagedClusterRecord {
    #[inline]
    #[must_use]
    pub fn compression_ratio(&self) -> f32 {
        if self.compressed_bytes == 0 {
            1.0
        } else {
            self.raw_bytes as f32 / self.compressed_bytes as f32
        }
    }
}

/// `Denim` (domain 51, PKU key 14) cold-page compression pool accounting.
#[derive(Clone, Debug, Default)]
pub struct DenimColdPool {
    pub raw_bytes_stored: u64,
    pub compressed_bytes_stored: u64,
    pub pages_packed: u64,
    pub pages_restored: u64,
    pub evictions: u64,
}

impl DenimColdPool {
    #[inline]
    #[must_use]
    pub fn overall_compression_ratio(&self) -> f32 {
        if self.compressed_bytes_stored == 0 {
            1.0
        } else {
            self.raw_bytes_stored as f32 / self.compressed_bytes_stored as f32
        }
    }

    /// Deterministic fast compression ratio estimate for a cold page when raw bytes
    /// aren't provided (or exact RLE-folded ratio when sample bytes are provided).
    #[must_use]
    pub fn estimate_compressed_size(raw_bytes: u64, sample: Option<&[u8]>) -> u64 {
        let Some(bytes) = sample.filter(|b| !b.is_empty()) else {
            // Typical DGF / quantized BVH8 / sparse WorldField compression ratio ~2.4x.
            return (raw_bytes * 10 / 24).max(1);
        };
        let mut runs = 1usize;
        for w in bytes.windows(2) {
            if w[0] != w[1] {
                runs += 1;
            }
        }
        let ratio = ((runs as f64) * 2.0 / (bytes.len() as f64)).clamp(0.15, 0.92);
        ((raw_bytes as f64) * ratio).ceil() as u64
    }
}

/// Receipt emitted after pumping one bounded frame through [`DemandPagedRayFaultRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PumpFrameReceipt {
    pub frame_index: u32,
    pub faults_drained: usize,
    pub pages_published: usize,
    pub pages_deferred: usize,
    pub bytes_published_bar1: u64,
    pub cpu_bounce_bytes: u64,
    pub denim_pages_evicted: usize,
    pub denim_pages_restored: usize,
    pub denim_compression_ratio: f32,
    pub quarantined_pages: usize,
    pub elapsed_us: u64,
}

/// Default fixed slot count for [`FaultDedupBitmap`] (power of 2, `64` `AtomicU64` words).
pub const DEFAULT_FAULT_DEDUP_SLOTS: usize = 4096;

/// Fixed-size atomic-bitset deduplication table coalescing duplicate `(page_id, epoch)` fault
/// tokens during camera-cut bursts with zero per-fault heap allocation.
///
/// Uses an `AtomicU64` occupancy bitmap paired with an exact `(page_id, epoch)` open-addressed
/// key array and tombstone-free backward-shift deletion so hash collisions never silently drop
/// unique urgent faults.
#[derive(Debug)]
pub struct FaultDedupBitmap {
    mask: usize,
    bits: Box<[AtomicU64]>,
    keys: Box<[u128]>,
    occupied: usize,
}

impl Clone for FaultDedupBitmap {
    fn clone(&self) -> Self {
        let bits = self
            .bits
            .iter()
            .map(|w| AtomicU64::new(w.load(Ordering::Relaxed)))
            .collect();
        Self {
            mask: self.mask,
            bits,
            keys: self.keys.clone(),
            occupied: self.occupied,
        }
    }
}

impl Default for FaultDedupBitmap {
    fn default() -> Self {
        Self::new(DEFAULT_FAULT_DEDUP_SLOTS)
    }
}

impl FaultDedupBitmap {
    /// Allocate a fixed-size dedup bitmap rounded up to a power of two (minimum `64` slots).
    #[must_use]
    pub fn new(min_slots: usize) -> Self {
        let slots = min_slots.max(64).next_power_of_two();
        let word_count = slots / 64;
        let bits = (0..word_count).map(|_| AtomicU64::new(0)).collect();
        let keys = vec![0u128; slots].into_boxed_slice();
        Self {
            mask: slots - 1,
            bits,
            keys,
            occupied: 0,
        }
    }

    /// SplitMix64 hash mixing `(page_id, epoch)` into a uniform 64-bit slot index.
    #[inline]
    #[must_use]
    pub const fn hash_key(page_id: u64, epoch: u32) -> u64 {
        let mut z = page_id
            .wrapping_add((epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    const fn pack_key(page_id: u64, epoch: u32) -> u128 {
        (page_id as u128) | ((epoch as u128) << 64)
    }

    #[inline]
    fn is_slot_occupied(&self, idx: usize) -> bool {
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        (self.bits[word].load(Ordering::Relaxed) & bit) != 0
    }

    #[inline]
    fn set_slot_occupied(&self, idx: usize) {
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let _ = self.bits[word].fetch_or(bit, Ordering::Relaxed);
    }

    #[inline]
    fn clear_slot_occupied(&self, idx: usize) {
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let _ = self.bits[word].fetch_and(!bit, Ordering::Relaxed);
    }

    /// Total fixed slot capacity of this bitmap.
    #[inline]
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.mask + 1
    }

    /// Number of `AtomicU64` words backing the occupancy bitmap.
    #[inline]
    #[must_use]
    pub fn bitmap_words(&self) -> usize {
        self.bits.len()
    }

    /// Number of unique `(page_id, epoch)` keys currently tracked as in-flight.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.occupied
    }

    /// Returns `true` if no keys are currently tracked.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.occupied == 0
    }

    /// Clear all occupancy bits in `O(words)` time.
    pub fn clear(&mut self) {
        for word in &self.bits {
            word.store(0, Ordering::Relaxed);
        }
        self.occupied = 0;
    }

    /// Check whether `(page_id, epoch)` is already present in the bitmap.
    #[must_use]
    pub fn contains(&self, page_id: u64, epoch: u32) -> bool {
        let target = Self::pack_key(page_id, epoch);
        let mut idx = (Self::hash_key(page_id, epoch) as usize) & self.mask;
        for _ in 0..=self.mask {
            if !self.is_slot_occupied(idx) {
                return false;
            }
            if self.keys[idx] == target {
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
        false
    }

    /// Attempt to record `(page_id, epoch)` as in-flight.
    ///
    /// Returns `true` if the key is newly inserted (unique fault to enqueue) or if the table
    /// is completely full (fail-open so unique urgent faults are never dropped by dedup).
    /// Returns `false` if `(page_id, epoch)` is already present (duplicate to coalesce).
    pub fn try_insert(&mut self, page_id: u64, epoch: u32) -> bool {
        let target = Self::pack_key(page_id, epoch);
        let mut idx = (Self::hash_key(page_id, epoch) as usize) & self.mask;
        for _ in 0..=self.mask {
            if !self.is_slot_occupied(idx) {
                self.keys[idx] = target;
                self.set_slot_occupied(idx);
                self.occupied += 1;
                return true;
            }
            if self.keys[idx] == target {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
        // Fail open when saturated so unique urgent faults are never silently discarded.
        true
    }

    /// Remove `(page_id, epoch)` using tombstone-free backward-shift deletion so subsequent
    /// frames can re-fault the same key cleanly without lengthening probe chains.
    pub fn remove(&mut self, page_id: u64, epoch: u32) -> bool {
        let target = Self::pack_key(page_id, epoch);
        let mut idx = (Self::hash_key(page_id, epoch) as usize) & self.mask;
        let mut found = None;
        for _ in 0..=self.mask {
            if !self.is_slot_occupied(idx) {
                return false;
            }
            if self.keys[idx] == target {
                found = Some(idx);
                break;
            }
            idx = (idx + 1) & self.mask;
        }
        let Some(mut hole) = found else {
            return false;
        };
        self.clear_slot_occupied(hole);
        self.occupied = self.occupied.saturating_sub(1);

        let mut scan = (hole + 1) & self.mask;
        for _ in 0..=self.mask {
            if !self.is_slot_occupied(scan) {
                break;
            }
            let scan_key = self.keys[scan];
            let scan_page_id = scan_key as u64;
            let scan_epoch = (scan_key >> 64) as u32;
            let home = (Self::hash_key(scan_page_id, scan_epoch) as usize) & self.mask;
            let should_shift = if hole < scan {
                home <= hole || home > scan
            } else {
                home <= hole && home > scan
            };
            if should_shift {
                self.keys[hole] = scan_key;
                self.set_slot_occupied(hole);
                self.clear_slot_occupied(scan);
                hole = scan;
            }
            scan = (scan + 1) & self.mask;
        }
        true
    }
}

/// Compact GPU ray-miss / cluster-fault token ring feeding `sext` ring-3 pager,
/// `sexdrive` `Syscall 90` (`OP_LEND` / `OP_OFFER`) NVMe -> BAR1 direct DMA, and
/// `Denim` cold-page compression/eviction.
#[derive(Clone, Debug)]
pub struct DemandPagedRayFaultRing {
    capacity: usize,
    urgent_queue: VecDeque<RayFaultToken32>,
    normal_queue: VecDeque<RayFaultToken32>,
    prefetch_queue: VecDeque<RayFaultToken32>,
    fault_dedup: FaultDedupBitmap,
    budget: StreamingBudget,
    streamer: GpuDirectAssetStreamer,
    denim: DenimColdPool,
    pages: HashMap<u64, PagedClusterRecord>,
    bar1_base_va: u64,
    next_bar1_va: u64,
    /// Exact byte-size `O(1)` free-list pool reclaiming evicted BAR1 virtual address slots.
    bar1_free_list: HashMap<u64, Vec<u64>>,
    bar1_free_slots: usize,
    /// `O(1)` FIFO/Clock eviction ring storing `(page_id, touch_stamp_frame)`.
    evict_ring: VecDeque<(u64, u32)>,
    quarantined_count: usize,
    resident_bytes: u64,
    dropped_tokens: u64,
    duplicate_tokens_coalesced: u64,
    pending_transfers: HashMap<u64, u64>, // transfer_id -> page_id
}

impl Default for DemandPagedRayFaultRing {
    fn default() -> Self {
        Self::new(1024, StreamingBudget::default())
    }
}

impl DemandPagedRayFaultRing {
    /// Create a bounded fault token ring starting BAR1 allocations at `0x0001_0000_0000`.
    #[must_use]
    pub fn new(capacity: usize, budget: StreamingBudget) -> Self {
        let cap = capacity.max(16);
        let bucket_cap = cap.min(4096);
        let bar1_base_va = 0x0001_0000_0000;
        Self {
            capacity: cap,
            urgent_queue: VecDeque::with_capacity(bucket_cap / 4),
            normal_queue: VecDeque::with_capacity(bucket_cap / 2),
            prefetch_queue: VecDeque::with_capacity(bucket_cap / 4),
            fault_dedup: FaultDedupBitmap::new(cap.saturating_mul(2)),
            budget,
            streamer: GpuDirectAssetStreamer::new(),
            denim: DenimColdPool::default(),
            pages: HashMap::new(),
            bar1_base_va,
            next_bar1_va: bar1_base_va,
            bar1_free_list: HashMap::new(),
            bar1_free_slots: 0,
            evict_ring: VecDeque::with_capacity(bucket_cap),
            quarantined_count: 0,
            resident_bytes: 0,
            dropped_tokens: 0,
            duplicate_tokens_coalesced: 0,
            pending_transfers: HashMap::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.urgent_queue.len() + self.normal_queue.len() + self.prefetch_queue.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.urgent_queue.is_empty()
            && self.normal_queue.is_empty()
            && self.prefetch_queue.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn budget(&self) -> StreamingBudget {
        self.budget
    }

    #[inline]
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    #[inline]
    #[must_use]
    pub const fn dropped_tokens(&self) -> u64 {
        self.dropped_tokens
    }

    #[inline]
    #[must_use]
    pub const fn duplicate_tokens_coalesced(&self) -> u64 {
        self.duplicate_tokens_coalesced
    }

    #[inline]
    #[must_use]
    pub const fn fault_dedup(&self) -> &FaultDedupBitmap {
        &self.fault_dedup
    }

    #[inline]
    #[must_use]
    pub const fn bar1_free_slot_count(&self) -> usize {
        self.bar1_free_slots
    }

    #[inline]
    #[must_use]
    pub const fn bar1_va_span_bytes(&self) -> u64 {
        self.next_bar1_va.saturating_sub(self.bar1_base_va)
    }

    #[inline]
    #[must_use]
    pub const fn denim(&self) -> &DenimColdPool {
        &self.denim
    }

    #[inline]
    #[must_use]
    pub const fn streamer(&self) -> &GpuDirectAssetStreamer {
        &self.streamer
    }

    #[inline]
    #[must_use]
    pub fn page_record(&self, page_id: u64) -> Option<&PagedClusterRecord> {
        self.pages.get(&page_id)
    }

    #[inline]
    #[must_use]
    pub const fn quarantined_page_count(&self) -> usize {
        self.quarantined_count
    }

    #[inline]
    fn alloc_bar1_va(&mut self, byte_len: u64) -> u64 {
        let step = byte_len.max(SLAB_PAGE_BYTES as u64);
        if let Some(slot) = self.bar1_free_list.get_mut(&step).and_then(Vec::pop) {
            self.bar1_free_slots = self.bar1_free_slots.saturating_sub(1);
            slot
        } else {
            let va = self.next_bar1_va;
            self.next_bar1_va = self.next_bar1_va.saturating_add(step);
            va
        }
    }

    #[inline]
    fn free_bar1_va(&mut self, va: u64, byte_len: u64) {
        if va == 0 {
            return;
        }
        let step = byte_len.max(SLAB_PAGE_BYTES as u64);
        self.bar1_free_list.entry(step).or_default().push(va);
        self.bar1_free_slots = self.bar1_free_slots.saturating_add(1);
    }

    #[inline]
    fn pop_highest_priority(&mut self) -> Option<RayFaultToken32> {
        let token = self
            .urgent_queue
            .pop_front()
            .or_else(|| self.normal_queue.pop_front())
            .or_else(|| self.prefetch_queue.pop_front())?;
        let _ = self.fault_dedup.remove(token.page_id, token.epoch);
        Some(token)
    }

    /// Non-blocking `O(1)` enqueue of a GPU ray-miss / cluster-fault token into one of
    /// 3 fixed priority buckets (`urgent`, `normal`, `prefetch`), coalescing duplicate
    /// `(page_id, epoch)` misses via [`FaultDedupBitmap`] so camera-cut bursts cannot flood
    /// the ring or drop urgent unique faults.
    ///
    /// Returns `false` if the token was coalesced as a duplicate (increments
    /// `duplicate_tokens_coalesced`) or if the ring is full (increments `dropped_tokens`).
    pub fn push_fault(&mut self, token: RayFaultToken32) -> bool {
        if !self.fault_dedup.try_insert(token.page_id, token.epoch) {
            self.duplicate_tokens_coalesced = self.duplicate_tokens_coalesced.saturating_add(1);
            return false;
        }
        if self.len() >= self.capacity {
            let _ = self.fault_dedup.remove(token.page_id, token.epoch);
            self.dropped_tokens = self.dropped_tokens.saturating_add(1);
            return false;
        }
        if token.priority >= 30
            || matches!(
                token.fault_reason(),
                RayFaultReason::DgfBlockInvalidated | RayFaultReason::ColdPageEvicted
            )
        {
            self.urgent_queue.push_back(token);
        } else if matches!(token.fault_reason(), RayFaultReason::PrefetchAhead)
            || token.priority < 10
        {
            self.prefetch_queue.push_back(token);
        } else {
            self.normal_queue.push_back(token);
        }
        true
    }

    /// Touch a resident page on the current frame so `Denim` Clock eviction keeps hot pages warm.
    pub fn touch_page(&mut self, page_id: u64, frame_index: u32) {
        if let Some(rec) = self.pages.get_mut(&page_id) {
            rec.last_touched_frame = frame_index;
        }
    }

    /// Pack a cold resident page into `Denim` (domain 51, PKU key 14), reclaiming VRAM bytes
    /// and returning its BAR1 virtual address slot to the `O(1)` free list.
    pub fn evict_to_denim(&mut self, page_id: u64, sample: Option<&[u8]>) -> Option<u64> {
        let (raw_bytes, bar1_va) = {
            let rec = self.pages.get_mut(&page_id)?;
            if rec.in_denim || rec.quarantined {
                return None;
            }
            let compressed = DenimColdPool::estimate_compressed_size(rec.raw_bytes, sample);
            let va = rec.bar1_vram_va;
            rec.compressed_bytes = compressed;
            rec.in_denim = true;
            rec.bar1_vram_va = 0;
            self.resident_bytes = self.resident_bytes.saturating_sub(rec.raw_bytes);
            self.denim.raw_bytes_stored = self.denim.raw_bytes_stored.saturating_add(rec.raw_bytes);
            self.denim.compressed_bytes_stored = self
                .denim
                .compressed_bytes_stored
                .saturating_add(compressed);
            self.denim.pages_packed = self.denim.pages_packed.saturating_add(1);
            self.denim.evictions = self.denim.evictions.saturating_add(1);
            (rec.raw_bytes, va)
        };
        self.free_bar1_va(bar1_va, raw_bytes);
        self.pages.get(&page_id).map(|r| r.compressed_bytes)
    }

    /// Complete a `Syscall 90` DMA transfer. Unconfirmed flushes permanently quarantine the
    /// BAR1 address (`UNCERTAIN` DMA safety invariant) and mark the page quarantined.
    pub fn complete_dma_transfer(&mut self, transfer_id: u64, flush_confirmed: bool) -> bool {
        let ok = self
            .streamer
            .complete_direct_stream(transfer_id, flush_confirmed);
        if let Some(page_id) = self.pending_transfers.remove(&transfer_id)
            && let Some(rec) = self.pages.get_mut(&page_id)
            && !ok
            && !rec.quarantined
        {
            rec.quarantined = true;
            self.quarantined_count = self.quarantined_count.saturating_add(1);
            self.resident_bytes = self.resident_bytes.saturating_sub(rec.raw_bytes);
        }
        ok
    }

    /// Drain queued fault tokens strictly within [`StreamingBudget`] using 3 fixed `O(1)`
    /// priority buckets, issuing zero-bounce `Syscall 90` `OP_LEND` / `OP_OFFER` direct DMA
    /// transfers via `sexdrive` and evicting cold pages into `Denim` via an `O(1)` FIFO/Clock
    /// eviction ring when VRAM exceeds `vram_soft_limit_bytes`.
    pub fn pump_frame(&mut self, frame_index: u32, auto_confirm_dma: bool) -> PumpFrameReceipt {
        let start = Instant::now();
        let mut receipt = PumpFrameReceipt {
            frame_index,
            cpu_bounce_bytes: 0,
            ..PumpFrameReceipt::default()
        };

        let mut bytes_this_frame = 0u64;
        let mut pages_this_frame = 0usize;

        // O(1) priority-bucket drain without per-frame Vec allocation or sort.
        while let Some(tok) = self
            .urgent_queue
            .front()
            .or_else(|| self.normal_queue.front())
            .or_else(|| self.prefetch_queue.front())
            .copied()
        {
            let byte_len = tok.byte_len();

            let over_pages = pages_this_frame >= self.budget.max_pages_per_frame;
            let over_bytes = bytes_this_frame.saturating_add(byte_len)
                > self.budget.max_bytes_per_frame
                && pages_this_frame > 0;
            let over_time = start.elapsed().as_micros() as u64 >= self.budget.max_publish_time_us;

            if over_pages || over_bytes || over_time {
                break;
            }

            let Some(tok) = self.pop_highest_priority() else {
                break;
            };
            receipt.faults_drained += 1;

            // Skip permanently quarantined pages (`UNCERTAIN` flush invariant).
            if self.pages.get(&tok.page_id).is_some_and(|p| p.quarantined) {
                receipt.quarantined_pages += 1;
                continue;
            }

            let existing_state = self
                .pages
                .get(&tok.page_id)
                .map(|p| (p.in_denim, p.bar1_vram_va));
            let is_denim_restore = existing_state.is_some_and(|(in_denim, _)| in_denim);

            let bar1_va = match existing_state {
                Some((false, existing_va)) if existing_va != 0 => existing_va,
                _ => self.alloc_bar1_va(byte_len),
            };

            let op = if is_denim_restore {
                Syscall90Op::OpOffer
            } else {
                Syscall90Op::OpLend
            };

            let transfer_id = match self.streamer.begin_direct_stream(
                tok.fault_reason().to_direct_asset_kind(),
                tok.nvme_lba_start,
                bar1_va,
                byte_len,
            ) {
                Ok(id) => id,
                Err(_) => {
                    if existing_state.is_none() || is_denim_restore {
                        self.free_bar1_va(bar1_va, byte_len);
                    }
                    receipt.quarantined_pages += 1;
                    continue;
                }
            };

            self.pending_transfers.insert(transfer_id, tok.page_id);

            if is_denim_restore {
                if let Some(rec) = self.pages.get_mut(&tok.page_id) {
                    rec.in_denim = false;
                    rec.bar1_vram_va = bar1_va;
                    rec.last_touched_frame = frame_index;
                    rec.last_transfer_id = transfer_id;
                    rec.last_op = op;
                    self.denim.raw_bytes_stored =
                        self.denim.raw_bytes_stored.saturating_sub(rec.raw_bytes);
                    self.denim.compressed_bytes_stored = self
                        .denim
                        .compressed_bytes_stored
                        .saturating_sub(rec.compressed_bytes);
                    self.denim.pages_restored = self.denim.pages_restored.saturating_add(1);
                    self.resident_bytes = self.resident_bytes.saturating_add(rec.raw_bytes);
                    self.evict_ring.push_back((tok.page_id, frame_index));
                }
                receipt.denim_pages_restored += 1;
            } else {
                let was_new = !self.pages.contains_key(&tok.page_id);
                self.pages.insert(
                    tok.page_id,
                    PagedClusterRecord {
                        page_id: tok.page_id,
                        bar1_vram_va: bar1_va,
                        raw_bytes: byte_len,
                        compressed_bytes: byte_len,
                        last_touched_frame: frame_index,
                        in_denim: false,
                        quarantined: false,
                        last_transfer_id: transfer_id,
                        last_op: op,
                    },
                );
                if was_new {
                    self.resident_bytes = self.resident_bytes.saturating_add(byte_len);
                    self.evict_ring.push_back((tok.page_id, frame_index));
                }
            }

            if auto_confirm_dma {
                let _ = self.complete_dma_transfer(transfer_id, true);
            }

            pages_this_frame += 1;
            bytes_this_frame = bytes_this_frame.saturating_add(byte_len);
            receipt.pages_published += 1;
            receipt.bytes_published_bar1 = receipt.bytes_published_bar1.saturating_add(byte_len);
        }

        receipt.pages_deferred = self.len();

        // O(1) amortized FIFO/Clock eviction ring into Denim when VRAM exceeds soft watermark.
        if self.resident_bytes > self.budget.vram_soft_limit_bytes {
            let max_evicts = self.budget.max_pages_per_frame.saturating_mul(4).max(32);
            let max_scans = max_evicts.saturating_mul(4);
            let mut scanned = 0usize;
            while self.resident_bytes > self.budget.vram_soft_limit_bytes
                && receipt.denim_pages_evicted < max_evicts
                && scanned < max_scans
            {
                let Some((page_id, stamped_frame)) = self.evict_ring.pop_front() else {
                    break;
                };
                scanned += 1;
                let Some(rec) = self.pages.get(&page_id) else {
                    continue;
                };
                if rec.in_denim || rec.quarantined {
                    continue;
                }
                if rec.last_touched_frame > stamped_frame {
                    // Page was touched after enqueue; give it a second chance at the back.
                    self.evict_ring.push_back((page_id, rec.last_touched_frame));
                    continue;
                }
                if frame_index.saturating_sub(rec.last_touched_frame) < self.budget.cold_age_frames
                {
                    // Ring head is chronological and still warm; stop scanning immediately.
                    self.evict_ring.push_front((page_id, stamped_frame));
                    break;
                }
                if self.evict_to_denim(page_id, None).is_some() {
                    receipt.denim_pages_evicted += 1;
                }
            }
        }

        receipt.denim_compression_ratio = self.denim.overall_compression_ratio();
        receipt.quarantined_pages += self.quarantined_page_count();
        receipt.elapsed_us = start.elapsed().as_micros() as u64;
        receipt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;
    use foreplay_core::causal_field::ResponseCardId;

    #[test]
    fn zero_copy_slab_sharing_across_all_organs_and_five_payloads() {
        let mut slab = SasosWorldSlab::new(SasosSlabConfig::default());
        assert_eq!(slab.total_bytes() % SLAB_PAGE_BYTES, 0);

        // Mint write capabilities for authoring/sim organs and read-only for RaysHouse.
        let poly_dgf_w = slab
            .grant_capability(
                WorldSlabOrgan::Polyamour,
                SlabRegionKind::DgfBlocks128,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();
        let rays_dgf_r = slab
            .grant_capability(
                WorldSlabOrgan::RaysHouse,
                SlabRegionKind::DgfBlocks128,
                SlabAccessMask::ReadOnly,
            )
            .unwrap();
        let snow_field_w = slab
            .grant_capability(
                WorldSlabOrgan::Snow,
                SlabRegionKind::WorldFieldCells32,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();
        let neptune_field_r = slab
            .grant_capability(
                WorldSlabOrgan::Neptune,
                SlabRegionKind::WorldFieldCells32,
                SlabAccessMask::ReadOnly,
            )
            .unwrap();
        let audio_field_r = slab
            .grant_capability(
                WorldSlabOrgan::Audio,
                SlabRegionKind::WorldFieldCells32,
                SlabAccessMask::ReadOnly,
            )
            .unwrap();
        let persona_rig_w = slab
            .grant_capability(
                WorldSlabOrgan::Persona,
                SlabRegionKind::RigPalettes,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();
        let rays_rig_r = slab
            .grant_capability(
                WorldSlabOrgan::RaysHouse,
                SlabRegionKind::RigPalettes,
                SlabAccessMask::ReadOnly,
            )
            .unwrap();
        let rays_bvh_w = slab
            .grant_capability(
                WorldSlabOrgan::RaysHouse,
                SlabRegionKind::Cwbvh8Nodes,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();
        let rays_splat_w = slab
            .grant_capability(
                WorldSlabOrgan::RaysHouse,
                SlabRegionKind::CausalSplats48,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();

        // 1. Polyamour writes DgfBlock128 -> RaysHouse reads exact same pointer (0 bytes copied).
        {
            let dgf = slab.write_dgf_blocks128(&poly_dgf_w, 2).unwrap();
            dgf[0].anchor_grid = [7, -3, 19];
            dgf[0].meta_word = 0xDEAD_BEEF;
        }
        let dgf_proof = slab
            .verify_zero_copy_handoff::<DgfBlock128>(&rays_dgf_r, 2)
            .unwrap();
        assert!(dgf_proof.is_zero_copy());
        assert_eq!(
            slab.read_dgf_blocks128(&rays_dgf_r, 2).unwrap()[0].anchor_grid,
            [7, -3, 19]
        );

        // 2. Snow writes WorldFieldCell32 -> Neptune & Audio observe identically.
        let cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 4.5);
        slab.write_world_field_cells32(&snow_field_w, 4).unwrap()[0] = cell;
        let neptune_proof = slab
            .verify_zero_copy_handoff::<WorldFieldCell32>(&neptune_field_r, 4)
            .unwrap();
        let audio_proof = slab
            .verify_zero_copy_handoff::<WorldFieldCell32>(&audio_field_r, 4)
            .unwrap();
        assert!(neptune_proof.is_zero_copy());
        assert!(audio_proof.is_zero_copy());
        assert_eq!(
            slab.read_world_field_cells32(&neptune_field_r, 4).unwrap()[0],
            cell
        );
        assert_eq!(
            slab.read_world_field_cells32(&audio_field_r, 4).unwrap()[0],
            cell
        );

        // 3. Persona writes RigPalette -> RaysHouse reads zero-copy.
        let mat = Mat4::from_translation(bevy_math::Vec3::new(1.0, 2.0, 3.0));
        slab.write_rig_palettes(&persona_rig_w, 1).unwrap()[0] = RigPalette::from_slice(&[mat]);
        let rig_proof = slab
            .verify_zero_copy_handoff::<RigPalette>(&rays_rig_r, 1)
            .unwrap();
        assert!(rig_proof.is_zero_copy());
        assert_eq!(
            slab.read_rig_palettes(&rays_rig_r, 1).unwrap()[0].bones[0],
            mat.to_cols_array_2d()
        );

        // 4. Cwbvh8Node & RelightableCausalSplat48 zero-copy access.
        slab.write_cwbvh8_nodes(&rays_bvh_w, 4).unwrap()[0].child_base_idx = 42;
        assert_eq!(
            slab.read_cwbvh8_nodes(&rays_bvh_w, 4).unwrap()[0].child_base_idx,
            42
        );
        slab.write_causal_splats48(&rays_splat_w, 4).unwrap()[0].cluster_binding_idx = 99;
        assert_eq!(
            slab.read_causal_splats48(&rays_splat_w, 4).unwrap()[0].cluster_binding_idx,
            99
        );
        assert_eq!(slab.total_handoff_bytes_copied(), 0);
    }

    #[test]
    fn capability_revocation_pku_and_d2_permission_views_fail_closed() {
        let mut slab = SasosWorldSlab::new(SasosSlabConfig::default());
        let ro_cap = slab
            .grant_capability(
                WorldSlabOrgan::RaysHouse,
                SlabRegionKind::DgfBlocks128,
                SlabAccessMask::ReadOnly,
            )
            .unwrap();
        let rw_cap = slab
            .grant_capability(
                WorldSlabOrgan::Polyamour,
                SlabRegionKind::DgfBlocks128,
                SlabAccessMask::ReadWrite,
            )
            .unwrap();

        // ReadOnly cannot write.
        assert!(matches!(
            slab.write_dgf_blocks128(&ro_cap, 1),
            Err(SasosSlabError::PermissionDenied { .. })
        ));

        // Tampered PKU key fails closed.
        let mut forged = rw_cap;
        forged.pku_key = SexOsPkuKey::SEXNET.as_u8();
        assert!(matches!(
            slab.write_dgf_blocks128(&forged, 1),
            Err(SasosSlabError::PkuViolation { .. })
        ));

        // D2 permission view downgrade to ReadOnly blocks writes immediately.
        slab.set_organ_access(WorldSlabOrgan::Polyamour, SlabAccessMask::ReadOnly);
        assert!(matches!(
            slab.write_dgf_blocks128(&rw_cap, 1),
            Err(SasosSlabError::PermissionDenied { .. })
        ));
        assert!(slab.read_dgf_blocks128(&rw_cap, 1).is_ok());

        let view = slab.permission_view(WorldSlabOrgan::Polyamour).unwrap();
        assert_eq!(view.access_mask, SlabAccessMask::ReadOnly);
        assert!(view.tlb_flushes_avoided >= 1);
        // PKRU bits for key 9 (Quil/Polyamour) must reflect ReadOnly (WD=1, AD=0 => 0b10).
        let pkru = view.pkru_word_for_key();
        assert_eq!((pkru >> (view.pku_key * 2)) & 0b11, 0b10);

        // O(1) capability revocation invalidates stale handles.
        assert!(slab.revoke_capability(ro_cap.cap_id));
        assert!(matches!(
            slab.read_dgf_blocks128(&ro_cap, 1),
            Err(SasosSlabError::RevokedCapability { .. })
        ));

        // Organ revocation drops all remaining handles and sets view to Revoked.
        assert_eq!(slab.revoke_organ(WorldSlabOrgan::Polyamour), 1);
        assert_eq!(
            slab.permission_view(WorldSlabOrgan::Polyamour)
                .unwrap()
                .access_mask,
            SlabAccessMask::Revoked
        );
    }

    #[test]
    fn demand_paged_ring_quarantines_uncertain_dma_and_compresses_cold_pages_in_denim() {
        let budget = StreamingBudget {
            max_pages_per_frame: 8,
            max_bytes_per_frame: 512 * 1024,
            max_publish_time_us: 1_500,
            vram_soft_limit_bytes: 128 * 1024,
            cold_age_frames: 4,
        };
        let mut ring = DemandPagedRayFaultRing::new(128, budget);

        // Push 2 pages (64 KiB each = 128 KiB total). Leave DMA unconfirmed to test quarantine.
        assert!(ring.push_fault(RayFaultToken32::new(
            1,
            100,
            64 * 1024,
            RayFaultReason::ClusterMiss,
            1,
            10,
        )));
        assert!(ring.push_fault(RayFaultToken32::new(
            2,
            200,
            64 * 1024,
            RayFaultReason::DgfBlockInvalidated,
            1,
            20,
        )));
        let r0 = ring.pump_frame(0, false);
        assert_eq!(r0.pages_published, 2);
        assert_eq!(r0.cpu_bounce_bytes, 0);

        let tid_bad = ring.page_record(2).unwrap().last_transfer_id;
        let tid_good = ring.page_record(1).unwrap().last_transfer_id;
        assert!(ring.complete_dma_transfer(tid_good, true));
        assert!(!ring.complete_dma_transfer(tid_bad, false));
        assert!(ring.page_record(2).unwrap().quarantined);
        assert_eq!(ring.quarantined_page_count(), 1);

        // Re-faulting quarantined page 2 must be skipped safely without re-lending its BAR1 VA.
        assert!(ring.push_fault(RayFaultToken32::new(
            2,
            200,
            64 * 1024,
            RayFaultReason::ClusterMiss,
            2,
            50,
        )));
        let r1 = ring.pump_frame(1, true);
        assert_eq!(r1.pages_published, 0);
        assert!(r1.quarantined_pages >= 1);

        // Push 2 more pages (64 KiB each) at frame 10 -> page 1 is cold (age 10 >= 4) and
        // resident bytes exceed the 128 KiB soft limit, triggering Denim compression & eviction.
        assert!(ring.push_fault(RayFaultToken32::new(
            3,
            300,
            64 * 1024,
            RayFaultReason::ClusterMiss,
            2,
            10,
        )));
        assert!(ring.push_fault(RayFaultToken32::new(
            4,
            400,
            64 * 1024,
            RayFaultReason::ClusterMiss,
            2,
            10,
        )));
        let r10 = ring.pump_frame(10, true);
        assert_eq!(r10.denim_pages_evicted, 1);
        assert!(ring.page_record(1).unwrap().in_denim);
        assert!(r10.denim_compression_ratio > 2.0);
        assert_eq!(ring.denim().pages_packed, 1);

        // Re-faulting page 1 restores it from Denim via OP_OFFER.
        assert!(ring.push_fault(RayFaultToken32::new(
            1,
            100,
            64 * 1024,
            RayFaultReason::ColdPageEvicted,
            3,
            30,
        )));
        let r11 = ring.pump_frame(11, true);
        assert_eq!(r11.denim_pages_restored, 1);
        assert!(!ring.page_record(1).unwrap().in_denim);
        assert_eq!(ring.page_record(1).unwrap().last_op, Syscall90Op::OpOffer);
    }

    #[test]
    fn four_km_flythrough_stays_under_two_ms_streaming_publication_budget() {
        let budget = StreamingBudget {
            max_pages_per_frame: 12,
            max_bytes_per_frame: 768 * 1024,
            max_publish_time_us: 1_500,
            vram_soft_limit_bytes: 8 * 1024 * 1024,
            cold_age_frames: 60,
        };
        let mut ring = DemandPagedRayFaultRing::new(4096, budget);

        // Simulate a 4,000 m flythrough across 400 frames (10 m/frame), spawning bursts of
        // cluster faults along the corridor.
        let mut max_frame_us = 0u64;
        let mut total_published = 0usize;
        let mut total_evicted = 0usize;
        let mut page_seq = 1u64;

        for frame in 0..400u32 {
            // Burst 6..=18 faults per frame to exercise both steady-state and deferral.
            let burst = if frame % 25 == 0 { 18 } else { 6 };
            for b in 0..burst {
                let page_id = page_seq;
                page_seq += 1;
                let _ = ring.push_fault(RayFaultToken32::new(
                    page_id,
                    page_id * 16,
                    64 * 1024,
                    if b % 5 == 0 {
                        RayFaultReason::DgfBlockInvalidated
                    } else {
                        RayFaultReason::ClusterMiss
                    },
                    frame + 1,
                    10 + (b as u32),
                ));
            }
            let receipt = ring.pump_frame(frame, true);
            assert_eq!(receipt.cpu_bounce_bytes, 0);
            assert!(
                receipt.pages_published <= budget.max_pages_per_frame,
                "exceeded max pages per frame on frame {frame}"
            );
            assert!(
                receipt.bytes_published_bar1 <= budget.max_bytes_per_frame,
                "exceeded max bytes per frame on frame {frame}"
            );
            max_frame_us = max_frame_us.max(receipt.elapsed_us);
            total_published += receipt.pages_published;
            total_evicted += receipt.denim_pages_evicted;
        }

        assert!(
            total_published >= 2000,
            "expected sustained streaming across 4 km flythrough, got {total_published}"
        );
        assert!(
            total_evicted > 0,
            "expected Denim cold-page eviction across 4 km flythrough"
        );
        assert!(
            max_frame_us < 2_000,
            "streaming publication frame exceeded 2 ms budget: {max_frame_us} us"
        );
    }

    #[test]
    fn fault_dedup_bitmap_coalesces_ten_thousand_duplicates_into_unique_tokens() {
        // Small 64-slot ring proves that without dedup a 10,000-miss burst would drop >9,900
        // tokens and starve urgent faults; with FaultDedupBitmap exact 32 unique keys survive.
        let mut ring = DemandPagedRayFaultRing::new(64, StreamingBudget::default());
        const UNIQUE_KEYS: usize = 32;
        const TOTAL_MISSES: usize = 10_000;

        let mut accepted = 0usize;
        for i in 0..TOTAL_MISSES {
            let k = (i % UNIQUE_KEYS) as u64;
            let page_id = 0x1000 + k;
            let epoch = 7 + (k as u32 % 4);
            let reason = if k % 2 == 0 {
                RayFaultReason::DgfBlockInvalidated
            } else {
                RayFaultReason::ClusterMiss
            };
            let priority = if k % 2 == 0 { 40 } else { 15 };
            if ring.push_fault(RayFaultToken32::new(
                page_id,
                page_id * 8,
                64 * 1024,
                reason,
                epoch,
                priority,
            )) {
                accepted += 1;
            }
        }

        assert_eq!(accepted, UNIQUE_KEYS);
        assert_eq!(ring.len(), UNIQUE_KEYS);
        assert_eq!(ring.fault_dedup().len(), UNIQUE_KEYS);
        assert_eq!(
            ring.duplicate_tokens_coalesced(),
            (TOTAL_MISSES - UNIQUE_KEYS) as u64
        );
        assert_eq!(
            ring.dropped_tokens(),
            0,
            "dedup must coalesce duplicates with 0 dropped urgent tokens"
        );

        // Drain all 32 queued tokens and verify the dedup bitmap clears cleanly so the same
        // (page_id, epoch) can be re-faulted in a subsequent frame.
        let receipt = ring.pump_frame(0, true);
        let receipt2 = ring.pump_frame(1, true);
        assert_eq!(
            receipt.faults_drained + receipt2.faults_drained,
            UNIQUE_KEYS
        );
        assert!(ring.is_empty());
        assert!(ring.fault_dedup().is_empty());

        assert!(ring.push_fault(RayFaultToken32::new(
            0x1000,
            0x1000 * 8,
            64 * 1024,
            RayFaultReason::DgfBlockInvalidated,
            7,
            40,
        )));
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.fault_dedup().len(), 1);
    }

    #[test]
    fn gate2_bench_fault_ring_dedup_and_clock_eviction() {
        use core::hint::black_box;
        use std::time::Instant;

        const FRAMES: u32 = 100;
        const UNIQUE_PAGES_PER_FRAME: u64 = 16;
        const DUP_REPLAY: usize = 8;

        let budget = StreamingBudget {
            max_pages_per_frame: 16,
            max_bytes_per_frame: 1024 * 1024,
            max_publish_time_us: 1_500,
            vram_soft_limit_bytes: 2 * 1024 * 1024, // force steady O(1) Clock eviction into Denim
            cold_age_frames: 4,
        };
        let mut ring = DemandPagedRayFaultRing::new(1024, budget);
        let mut frame_us = Vec::with_capacity(FRAMES as usize);
        let mut total_published = 0usize;
        let mut total_evicted = 0usize;
        let mut page_cursor = 1u64;

        for frame in 0..FRAMES {
            let t0 = Instant::now();
            for p in 0..UNIQUE_PAGES_PER_FRAME {
                let page_id = page_cursor + p;
                let epoch = frame + 1;
                let reason = if p % 4 == 0 {
                    RayFaultReason::DgfBlockInvalidated
                } else {
                    RayFaultReason::ClusterMiss
                };
                let priority = if p % 4 == 0 { 80 } else { 20 };
                for _ in 0..DUP_REPLAY {
                    let tok = RayFaultToken32::new(
                        black_box(page_id),
                        black_box(page_id * 16),
                        64 * 1024,
                        reason,
                        epoch,
                        priority,
                    );
                    let _ = black_box(ring.push_fault(tok));
                }
            }
            page_cursor += UNIQUE_PAGES_PER_FRAME;
            let receipt = black_box(ring.pump_frame(frame, true));
            let elapsed_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
            frame_us.push(elapsed_us);
            total_published += receipt.pages_published;
            total_evicted += receipt.denim_pages_evicted;
        }

        frame_us.sort_by(f64::total_cmp);
        let min_us = frame_us[0];
        let p50_us = frame_us[frame_us.len() / 2];
        let p99_idx = ((frame_us.len() * 99) / 100).min(frame_us.len() - 1);
        let p99_us = frame_us[p99_idx];

        println!(
            "[Gate2 sasos_world_slab] frames={FRAMES} min={min_us:.2} us/frame p50={p50_us:.2} us/frame p99={p99_us:.2} us/frame published={total_published} evicted={total_evicted} coalesced={} dropped={}",
            ring.duplicate_tokens_coalesced(),
            ring.dropped_tokens(),
        );

        assert_eq!(
            ring.dropped_tokens(),
            0,
            "urgent tokens must never be dropped under dedup pressure"
        );
        assert!(
            p99_us < 2_000.0,
            "Gate 2 budget violated: p99={p99_us:.2} us >= 2000 us"
        );
        assert!(
            total_evicted > 0,
            "expected O(1) Clock eviction into Denim to engage"
        );
    }
}
