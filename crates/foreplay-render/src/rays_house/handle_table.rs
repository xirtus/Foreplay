// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Persistent bindless handle table for `rays_house` slabs.
//!
//! Provides generation-stamped 8-byte [`GpuHandle`] values, 32-byte GPU-aligned
//! [`HandleTableEntry`] descriptors (carrying the slot's monotonic `generation`),
//! 32-byte [`FrameHandleIds`] uniform payloads, and [`PersistentBindTable`]
//! which caches its `wgpu::BindGroupLayout` and `wgpu::BindGroup` across frames
//! and only rebuilds when `epoch != built_epoch` (zero per-frame
//! `create_bind_group()` churn in steady state).

use bytemuck::{Pod, Zeroable};

/// Bitflag marking a [`HandleTableEntry`] slot as currently allocated.
pub const ENTRY_FLAG_ALIVE: u32 = 1 << 4;
/// Bitflag marking a [`HandleTableEntry`] slot as dirty since last sync.
pub const ENTRY_FLAG_DIRTY: u32 = 1 << 5;
/// Mask extracting the [`ResourceKind`] discriminant from `flags_and_kind`.
pub const ENTRY_KIND_MASK: u32 = 0x0000_000F;

/// Backing slab category encoded in [`HandleTableEntry::flags_and_kind`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// Geometry slab (`@binding(1)`, read-only storage).
    GeoSlab = 1,
    /// Auxiliary surface/guide slab (`@binding(2)`, read-only storage).
    AuxSlab = 2,
    /// Output radiance/result slab (`@binding(3)`, read-write storage).
    OutSlab = 3,
    /// Per-frame uniform descriptor (`@binding(4)`, uniform buffer).
    Uniform = 4,
}

impl ResourceKind {
    /// Returns the numeric discriminant stored in `flags_and_kind`.
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Decodes a raw low-nibble discriminant back into a [`ResourceKind`].
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw & ENTRY_KIND_MASK {
            1 => Some(Self::GeoSlab),
            2 => Some(Self::AuxSlab),
            3 => Some(Self::OutSlab),
            4 => Some(Self::Uniform),
            _ => None,
        }
    }
}

/// Generation-stamped 8-byte GPU resource handle.
///
/// Generation `0` is reserved as invalid/unallocated; live handles always carry
/// `generation >= 1`. When a slot is freed and later reused, its generation is
/// incremented (skipping `0` on wrap) so stale handles fail validation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct GpuHandle {
    /// Zero-based index into [`PersistentBindTable`].
    pub slot: u32,
    /// Monotonic slot generation (`0` = invalid).
    pub generation: u32,
}

const _: () = assert!(core::mem::size_of::<GpuHandle>() == 8);

impl GpuHandle {
    /// Sentinel handle representing an unallocated or invalid slot.
    pub const INVALID: Self = Self {
        slot: u32::MAX,
        generation: 0,
    };

    /// Returns `true` if this handle carries a non-zero generation.
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

/// 32-byte GPU-aligned handle table entry mirrored verbatim in WGSL.
///
/// On little-endian targets, `offset_bytes: u64` maps directly to
/// `(offset_lo: u32, offset_hi: u32)` in WGSL. Carrying `generation` directly
/// in the uploaded entry guarantees a single source of truth between CPU
/// validation and GPU shader handle resolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct HandleTableEntry {
    /// Byte offset inside the backing slab buffer.
    pub offset_bytes: u64,
    /// Byte extent of the referenced region.
    pub size_bytes: u32,
    /// Packed [`ResourceKind`] (bits `0..=3`) and entry flags (bits `4..`).
    pub flags_and_kind: u32,
    /// Monotonic slot generation mirrored to GPU shaders (`0` = invalid).
    pub generation: u32,
    /// Explicit padding preserving 32-byte (2× `vec4<u32>`) stride.
    pub _pad: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<HandleTableEntry>() == 32);

impl HandleTableEntry {
    /// Constructs an entry with the given byte range, kind, flags, and generation.
    #[inline]
    #[must_use]
    pub const fn new(
        offset_bytes: u64,
        size_bytes: u32,
        kind: ResourceKind,
        flags: u32,
        generation: u32,
    ) -> Self {
        Self {
            offset_bytes,
            size_bytes,
            flags_and_kind: (kind.as_u32() & ENTRY_KIND_MASK) | flags,
            generation,
            _pad: [0; 3],
        }
    }

    /// Decodes the [`ResourceKind`] stored in the low nibble.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> Option<ResourceKind> {
        ResourceKind::from_raw(self.flags_and_kind)
    }

    /// Returns `true` when [`ENTRY_FLAG_ALIVE`] is set.
    #[inline]
    #[must_use]
    pub const fn is_alive(self) -> bool {
        (self.flags_and_kind & ENTRY_FLAG_ALIVE) != 0
    }

    /// Returns `true` when [`ENTRY_FLAG_DIRTY`] is set.
    #[inline]
    #[must_use]
    pub const fn is_dirty(self) -> bool {
        (self.flags_and_kind & ENTRY_FLAG_DIRTY) != 0
    }

    /// Lower 32 bits of [`Self::offset_bytes`] for WGSL addressing.
    #[inline]
    #[must_use]
    pub const fn offset_lo(self) -> u32 {
        self.offset_bytes as u32
    }

    /// Upper 32 bits of [`Self::offset_bytes`] for WGSL addressing.
    #[inline]
    #[must_use]
    pub const fn offset_hi(self) -> u32 {
        (self.offset_bytes >> 32) as u32
    }
}

/// 32-byte GPU-aligned uniform payload supplying expected `(slot, generation)`
/// pairs per dispatch, mirrored verbatim in WGSL `var<uniform>`.
///
/// Fields are flattened `u32` scalars (never nested structs) so WGSL uniform
/// address space layout matches Rust byte-for-byte across Metal/Vulkan/DX12.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct FrameHandleIds {
    /// Expected table slot for the geometry slab.
    pub geo_slot: u32,
    /// Expected generation for `geo_slot`.
    pub geo_gen: u32,
    /// Expected table slot for the auxiliary slab.
    pub aux_slot: u32,
    /// Expected generation for `aux_slot`.
    pub aux_gen: u32,
    /// Expected table slot for the output slab.
    pub out_slot: u32,
    /// Expected generation for `out_slot`.
    pub out_gen: u32,
    /// Number of `u32` words to process.
    pub element_count: u32,
    /// Explicit padding preserving 16-byte uniform alignment.
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<FrameHandleIds>() == 32);

impl FrameHandleIds {
    /// Packs three generation-stamped handles and element count for upload.
    #[inline]
    #[must_use]
    pub const fn new(geo: GpuHandle, aux: GpuHandle, out: GpuHandle, element_count: u32) -> Self {
        Self {
            geo_slot: geo.slot,
            geo_gen: geo.generation,
            aux_slot: aux.slot,
            aux_gen: aux.generation,
            out_slot: out.slot,
            out_gen: out.generation,
            element_count,
            _pad: 0,
        }
    }
}

/// Zero-dependency statistics snapshot for persistent GPU binding tables.
///
/// Designed for direct extraction alongside [`BindingResourceKey`] and
/// [`FixedBindingTable`] into any renderer crate without pulling in `wgpu`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PersistentBindingStats {
    /// Steady-state cache hits with zero uploads and zero bind-group rebuilds.
    pub hits: u64,
    /// Total sync rebuilds triggered by epoch bumps or buffer-identity changes.
    pub rebuilds: u64,
    /// GPU `write_buffer` uploads performed for the packed handle table.
    pub table_uploads: u64,
    /// Actual `wgpu::BindGroup` object creations performed.
    pub bind_group_rebuilds: u64,
    /// Validation checks where resource identities/generations were unchanged.
    pub unchanged_checks: u64,
    /// Stale, freed, or invalid handle operations rejected by validation.
    pub stale_rejections: u64,
    /// Currently live handle slots.
    pub live_entries: u32,
    /// Currently dirty handle slots awaiting sync.
    pub dirty_entries: u32,
    /// Monotonic table mutation epoch.
    pub epoch: u64,
    /// Last epoch synchronized to the GPU table / cached bind group.
    pub built_epoch: u64,
}

impl PersistentBindingStats {
    /// Ratio of steady-state hits to total sync checks (`0.0` if no checks yet).
    #[inline]
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.rebuilds);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    /// Returns `true` when the synchronized epoch matches the current mutation epoch.
    #[inline]
    #[must_use]
    pub const fn is_steady(&self) -> bool {
        self.epoch == self.built_epoch
    }
}

/// Zero-dependency resource identity tuple for fixed binding-list dirty checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindingResourceKey {
    /// Stable engine-assigned resource identifier.
    pub resource_id: u64,
    /// Monotonic generation bumped when the backing GPU resource is recreated.
    pub generation: u64,
    /// Logical byte extent of the bound range.
    pub size_bytes: u64,
}

impl BindingResourceKey {
    /// Constructs a new resource key.
    #[inline]
    #[must_use]
    pub const fn new(resource_id: u64, generation: u64, size_bytes: u64) -> Self {
        Self {
            resource_id,
            generation,
            size_bytes,
        }
    }
}

/// Zero-dependency, stack-allocated tracker for a fixed list of `N` GPU bindings.
///
/// Designed for master extraction into engines that currently rebuild fixed
/// bind groups per frame: in steady state, [`Self::sync_if_dirty`] performs a
/// flat `N`-element equality check with zero heap allocations, zero hashing,
/// zero cloning, and zero string lookups.
#[derive(Clone, Copy, Debug)]
pub struct FixedBindingTable<const N: usize> {
    keys: [BindingResourceKey; N],
    epoch: u64,
    built_epoch: u64,
    initialized: bool,
    hits: u64,
    rebuilds: u64,
    unchanged_checks: u64,
}

impl<const N: usize> Default for FixedBindingTable<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FixedBindingTable<N> {
    /// Creates an uninitialized tracker whose first sync always triggers one build.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keys: [BindingResourceKey {
                resource_id: 0,
                generation: 0,
                size_bytes: 0,
            }; N],
            epoch: 1,
            built_epoch: 0,
            initialized: false,
            hits: 0,
            rebuilds: 0,
            unchanged_checks: 0,
        }
    }

    /// Validates `next_keys` against the cached fixed binding set.
    ///
    /// Returns `false` on a steady-state hit (`hits += 1`, `rebuilds` unchanged)
    /// and `true` when uninitialized, invalidated, or any slot's
    /// `(resource_id, generation, size_bytes)` changed (triggering exact 1 rebuild).
    #[inline]
    pub fn sync_if_dirty(&mut self, next_keys: &[BindingResourceKey; N]) -> bool {
        if self.initialized && self.epoch == self.built_epoch && self.keys == *next_keys {
            self.hits = self.hits.saturating_add(1);
            self.unchanged_checks = self.unchanged_checks.saturating_add(1);
            return false;
        }
        self.keys = *next_keys;
        self.initialized = true;
        self.bump_epoch();
        self.built_epoch = self.epoch;
        self.rebuilds = self.rebuilds.saturating_add(1);
        true
    }

    /// Explicitly marks the cached binding set dirty so the next sync rebuilds once.
    #[inline]
    pub fn force_invalidate(&mut self) {
        self.bump_epoch();
    }

    /// Returns `true` when the next [`Self::sync_if_dirty`] will trigger a rebuild.
    #[inline]
    #[must_use]
    pub const fn needs_rebuild(&self) -> bool {
        !self.initialized || self.epoch != self.built_epoch
    }

    /// Returns steady-state cache hit count.
    #[inline]
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns total rebuild count.
    #[inline]
    #[must_use]
    pub const fn rebuilds(&self) -> u64 {
        self.rebuilds
    }

    /// Returns monotonic mutation epoch.
    #[inline]
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns last synchronized epoch.
    #[inline]
    #[must_use]
    pub const fn built_epoch(&self) -> u64 {
        self.built_epoch
    }

    /// Returns a read-only slice of the last committed binding keys.
    #[inline]
    #[must_use]
    pub const fn keys(&self) -> &[BindingResourceKey; N] {
        &self.keys
    }

    /// Returns a zero-dependency statistics snapshot.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> PersistentBindingStats {
        PersistentBindingStats {
            hits: self.hits,
            rebuilds: self.rebuilds,
            table_uploads: self.rebuilds,
            bind_group_rebuilds: self.rebuilds,
            unchanged_checks: self.unchanged_checks,
            stale_rejections: 0,
            live_entries: if self.initialized { N as u32 } else { 0 },
            dirty_entries: if self.needs_rebuild() { N as u32 } else { 0 },
            epoch: self.epoch,
            built_epoch: self.built_epoch,
        }
    }

    #[inline]
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
    }
}

/// Persistent CPU/GPU bindless handle table with epoch-gated bind-group caching.
///
/// The layout binds exactly **4 storage buffers** (`table`, `geo`, `aux`, `out`)
/// plus **1 uniform buffer** (`frame_ids`), keeping per-stage storage bindings
/// compact and compatible with Apple Silicon Metal and default `wgpu 30` limits.
#[derive(Debug)]
pub struct PersistentBindTable {
    entries: Vec<HandleTableEntry>,
    free_list: Vec<u32>,
    live_count: u32,
    dirty_count: u32,
    epoch: u64,
    built_epoch: u64,
    rebuild_count: u64,
    table_uploads: u64,
    bind_group_rebuilds: u64,
    hit_count: u64,
    unchanged_checks: u64,
    stale_rejections: u64,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    bind_group: Option<wgpu::BindGroup>,
    bound_buffers: Option<[wgpu::Buffer; 5]>,
}

impl Default for PersistentBindTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentBindTable {
    /// Creates an empty table with `epoch = 1`, `built_epoch = 0` so the initial
    /// frame triggers one build before entering zero-churn steady state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            dirty_count: 0,
            epoch: 1,
            built_epoch: 0,
            rebuild_count: 0,
            table_uploads: 0,
            bind_group_rebuilds: 0,
            hit_count: 0,
            unchanged_checks: 0,
            stale_rejections: 0,
            bind_group_layout: None,
            bind_group: None,
            bound_buffers: None,
        }
    }

    /// Creates an empty table with pre-reserved slot capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            free_list: Vec::with_capacity(capacity),
            live_count: 0,
            dirty_count: 0,
            epoch: 1,
            built_epoch: 0,
            rebuild_count: 0,
            table_uploads: 0,
            bind_group_rebuilds: 0,
            hit_count: 0,
            unchanged_checks: 0,
            stale_rejections: 0,
            bind_group_layout: None,
            bind_group: None,
            bound_buffers: None,
        }
    }

    /// Allocates or reuses a slot and returns its generation-stamped [`GpuHandle`].
    pub fn register(
        &mut self,
        offset_bytes: u64,
        size_bytes: u32,
        kind: ResourceKind,
    ) -> GpuHandle {
        let (slot, generation) = if let Some(reused_slot) = self.free_list.pop() {
            let idx = reused_slot as usize;
            let next_gen = next_generation(self.entries[idx].generation);
            self.entries[idx] =
                HandleTableEntry::new(offset_bytes, size_bytes, kind, ENTRY_FLAG_ALIVE, next_gen);
            (reused_slot, next_gen)
        } else {
            let slot_u32 = u32::try_from(self.entries.len())
                .expect("PersistentBindTable slot count exceeded u32::MAX");
            let initial_gen = 1u32;
            self.entries.push(HandleTableEntry::new(
                offset_bytes,
                size_bytes,
                kind,
                ENTRY_FLAG_ALIVE,
                initial_gen,
            ));
            (slot_u32, initial_gen)
        };
        self.live_count = self.live_count.saturating_add(1);
        self.bump_epoch();
        GpuHandle { slot, generation }
    }

    /// Resolves a live handle to its [`HandleTableEntry`], returning `None` if
    /// the handle is out of range, freed, or carries a stale generation.
    #[inline]
    #[must_use]
    pub fn resolve(&self, handle: GpuHandle) -> Option<HandleTableEntry> {
        if !handle.is_valid() {
            return None;
        }
        let entry = *self.entries.get(handle.slot as usize)?;
        if entry.generation != handle.generation || !entry.is_alive() {
            return None;
        }
        Some(entry)
    }

    /// Updates a live handle's descriptor **only** when its `(offset_bytes, size_bytes, kind)`
    /// actually changes, keeping the existing slot and generation intact.
    ///
    /// Returns `false` with zero epoch bump when unchanged or when `handle` is
    /// invalid/stale (incrementing `stale_rejections` in the stale case).
    pub fn update_if_changed(
        &mut self,
        handle: GpuHandle,
        offset_bytes: u64,
        size_bytes: u32,
        kind: ResourceKind,
    ) -> bool {
        if !handle.is_valid() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        let Some(entry) = self.entries.get_mut(handle.slot as usize) else {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        };
        if entry.generation != handle.generation || !entry.is_alive() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        if entry.offset_bytes == offset_bytes
            && entry.size_bytes == size_bytes
            && entry.kind() == Some(kind)
        {
            self.unchanged_checks = self.unchanged_checks.saturating_add(1);
            return false;
        }
        let was_dirty = entry.is_dirty();
        let generation = entry.generation;
        *entry = HandleTableEntry::new(
            offset_bytes,
            size_bytes,
            kind,
            ENTRY_FLAG_ALIVE | ENTRY_FLAG_DIRTY,
            generation,
        );
        if !was_dirty {
            self.dirty_count = self.dirty_count.saturating_add(1);
        }
        self.bump_epoch();
        true
    }

    /// Frees a live handle, increments the slot generation to invalidate stale
    /// copies (including in the uploaded GPU entry), and returns the slot to
    /// the free list. Returns `false` if the handle was already invalid, freed,
    /// or stale.
    pub fn free(&mut self, handle: GpuHandle) -> bool {
        if !handle.is_valid() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        let Some(entry) = self.entries.get_mut(handle.slot as usize) else {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        };
        if entry.generation != handle.generation || !entry.is_alive() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        if entry.is_dirty() {
            self.dirty_count = self.dirty_count.saturating_sub(1);
        }
        let next_gen = next_generation(entry.generation);
        *entry = HandleTableEntry {
            generation: next_gen,
            ..HandleTableEntry::default()
        };
        self.free_list.push(handle.slot);
        self.live_count = self.live_count.saturating_sub(1);
        self.bump_epoch();
        true
    }

    /// Marks a live handle as dirty and bumps [`Self::epoch`] so the GPU table
    /// and bind group refresh on the next [`Self::ensure_bind_group`] call.
    pub fn mark_dirty(&mut self, handle: GpuHandle) -> bool {
        if !handle.is_valid() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        let Some(entry) = self.entries.get_mut(handle.slot as usize) else {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        };
        if entry.generation != handle.generation || !entry.is_alive() {
            self.stale_rejections = self.stale_rejections.saturating_add(1);
            return false;
        }
        if !entry.is_dirty() {
            entry.flags_and_kind |= ENTRY_FLAG_DIRTY;
            self.dirty_count = self.dirty_count.saturating_add(1);
        }
        self.bump_epoch();
        true
    }

    /// Clears [`ENTRY_FLAG_DIRTY`] across all entries without bumping `epoch`.
    ///
    /// Returns immediately in O(1) when no entries are dirty.
    pub fn clear_dirty_flags(&mut self) {
        if self.dirty_count == 0 {
            return;
        }
        for entry in &mut self.entries {
            entry.flags_and_kind &= !ENTRY_FLAG_DIRTY;
        }
        self.dirty_count = 0;
    }

    /// Pure-CPU steady-state synchronization check for headless tests and
    /// non-`wgpu` callers. Returns `false` (`hit_count += 1`, `rebuild_count`
    /// unchanged) when `epoch == built_epoch`, and `true` when dirty (clearing
    /// dirty flags and syncing `built_epoch = epoch`).
    #[inline]
    pub fn sync_cpu_if_dirty(&mut self) -> bool {
        if self.epoch == self.built_epoch {
            self.hit_count = self.hit_count.saturating_add(1);
            self.unchanged_checks = self.unchanged_checks.saturating_add(1);
            return false;
        }
        self.clear_dirty_flags();
        self.built_epoch = self.epoch;
        self.table_uploads = self.table_uploads.saturating_add(1);
        self.rebuild_count = self.rebuild_count.saturating_add(1);
        true
    }

    /// Returns a zero-dependency statistics snapshot of table cache efficiency.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> PersistentBindingStats {
        PersistentBindingStats {
            hits: self.hit_count,
            rebuilds: self.rebuild_count,
            table_uploads: self.table_uploads,
            bind_group_rebuilds: self.bind_group_rebuilds,
            unchanged_checks: self.unchanged_checks,
            stale_rejections: self.stale_rejections,
            live_entries: self.live_count,
            dirty_entries: self.dirty_count,
            epoch: self.epoch,
            built_epoch: self.built_epoch,
        }
    }

    /// Returns the number of live entries currently marked dirty.
    #[inline]
    #[must_use]
    pub const fn dirty_count(&self) -> u32 {
        self.dirty_count
    }

    /// Returns how many times the packed handle table bytes were uploaded.
    #[inline]
    #[must_use]
    pub const fn table_upload_count(&self) -> u64 {
        self.table_uploads
    }

    /// Returns how many actual `wgpu::BindGroup` creations occurred.
    #[inline]
    #[must_use]
    pub const fn bind_group_rebuild_count(&self) -> u64 {
        self.bind_group_rebuilds
    }

    /// Returns how many checks observed unchanged identity/epoch state.
    #[inline]
    #[must_use]
    pub const fn unchanged_check_count(&self) -> u64 {
        self.unchanged_checks
    }

    /// Returns how many stale/invalid handle mutations were rejected.
    #[inline]
    #[must_use]
    pub const fn stale_rejection_count(&self) -> u64 {
        self.stale_rejections
    }

    /// Returns the monotonically advancing table mutation epoch.
    #[inline]
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the epoch corresponding to the cached [`wgpu::BindGroup`].
    #[inline]
    #[must_use]
    pub const fn built_epoch(&self) -> u64 {
        self.built_epoch
    }

    /// Returns how many times the cached bind group has been rebuilt.
    #[inline]
    #[must_use]
    pub const fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    /// Returns how many steady-state calls reused the cached bind group with zero rebuilds.
    #[inline]
    #[must_use]
    pub const fn hit_count(&self) -> u64 {
        self.hit_count
    }

    /// Returns the count of currently live entries.
    #[inline]
    #[must_use]
    pub const fn live_count(&self) -> u32 {
        self.live_count
    }

    /// Returns the total slot capacity currently materialized in `entries`.
    #[inline]
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns the minimum byte capacity required for the backing GPU table buffer
    /// (at least 4 slots / 128 B, scaling linearly with `slot_count()`).
    #[inline]
    #[must_use]
    pub fn required_table_bytes(&self) -> u64 {
        let min_slots = self.entries.len().max(4);
        (min_slots * core::mem::size_of::<HandleTableEntry>()) as u64
    }

    /// Returns `true` when the cached bind group is missing or out of date.
    #[inline]
    #[must_use]
    pub const fn needs_rebuild(&self) -> bool {
        self.bind_group.is_none() || self.epoch != self.built_epoch
    }

    /// Returns a zero-copy byte slice of all [`HandleTableEntry`] slots for upload.
    #[inline]
    #[must_use]
    pub fn export_table_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.entries)
    }

    /// Returns the currently cached bind group, if one has been built.
    #[inline]
    #[must_use]
    pub fn cached_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }

    /// Drops the cached bind group so the next frame rebuilds it explicitly.
    pub fn invalidate_bind_group(&mut self) {
        self.bind_group = None;
        self.bound_buffers = None;
        self.bump_epoch();
    }

    /// Lazily creates and returns the persistent [`wgpu::BindGroupLayout`].
    ///
    /// Bindings:
    /// - `@binding(0)`: `table_buf` (`storage, read`)
    /// - `@binding(1)`: `geo_buf` (`storage, read`)
    /// - `@binding(2)`: `aux_buf` (`storage, read`)
    /// - `@binding(3)`: `out_buf` (`storage, read_write`)
    /// - `@binding(4)`: `frame_ids_buf` (`uniform`)
    pub fn bind_group_layout(&mut self, device: &wgpu::Device) -> &wgpu::BindGroupLayout {
        self.bind_group_layout
            .get_or_insert_with(|| create_bind_group_layout(device))
    }

    /// Uploads the packed handle table and rebuilds the cached [`wgpu::BindGroup`]
    /// **only** when [`Self::needs_rebuild`] is `true` or any bound buffer's
    /// identity changed.
    ///
    /// - In steady state (`epoch == built_epoch` and all 5 buffer identities
    ///   match), this performs zero allocations, zero cloning, zero hashing,
    ///   zero buffer writes, and zero `create_bind_group()` calls.
    /// - When only table entry contents changed inside the same `table_buf`,
    ///   it uploads table bytes while skipping `create_bind_group()`.
    /// - When any backing `wgpu::Buffer` is swapped (even without an explicit
    ///   [`Self::invalidate_bind_group`] call), it detects the identity change
    ///   and rebuilds the bind group automatically.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        table_buf: &wgpu::Buffer,
        geo_buf: &wgpu::Buffer,
        aux_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        frame_ids_buf: &wgpu::Buffer,
    ) -> &wgpu::BindGroup {
        let table_dirty = self.epoch != self.built_epoch;
        let (table_buf_changed, buffers_match) = match &self.bound_buffers {
            Some([b0, b1, b2, b3, b4]) => {
                let table_changed = b0 != table_buf;
                let all_match = !table_changed
                    && b1 == geo_buf
                    && b2 == aux_buf
                    && b3 == out_buf
                    && b4 == frame_ids_buf;
                (table_changed, all_match)
            }
            None => (true, false),
        };

        if !table_dirty && buffers_match && self.bind_group.is_some() {
            self.hit_count = self.hit_count.saturating_add(1);
            self.unchanged_checks = self.unchanged_checks.saturating_add(1);
            return self
                .bind_group
                .as_ref()
                .expect("checked bind_group.is_some() above");
        }

        if table_dirty || table_buf_changed {
            let bytes = self.export_table_bytes();
            if !bytes.is_empty() {
                assert!(
                    bytes.len() as u64 <= table_buf.size(),
                    "handle table upload ({} B) exceeds table_buf capacity ({} B)",
                    bytes.len(),
                    table_buf.size()
                );
                queue.write_buffer(table_buf, 0, bytes);
                self.table_uploads = self.table_uploads.saturating_add(1);
            }
            self.clear_dirty_flags();
        }

        if self.bind_group.is_none() || !buffers_match {
            let layout = self
                .bind_group_layout
                .get_or_insert_with(|| create_bind_group_layout(device));

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rays_house_persistent_handle_table_bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: table_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: geo_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: aux_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: frame_ids_buf.as_entire_binding(),
                    },
                ],
            });

            self.bind_group = Some(bg);
            self.bound_buffers = Some([
                table_buf.clone(),
                geo_buf.clone(),
                aux_buf.clone(),
                out_buf.clone(),
                frame_ids_buf.clone(),
            ]);
            self.bind_group_rebuilds = self.bind_group_rebuilds.saturating_add(1);
        }

        self.built_epoch = self.epoch;
        self.rebuild_count = self.rebuild_count.saturating_add(1);
        self.bind_group
            .as_ref()
            .expect("bind_group was just populated")
    }

    #[inline]
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
    }
}

#[inline]
const fn next_generation(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rays_house_persistent_handle_table_bgl"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
        ],
    })
}

const fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Companion WGSL compute shader resolving generation-validated
/// [`HandleTableEntry`] descriptors across exactly **4 storage buffers** and
/// **0 B** of `var<workgroup>`.
pub const WGSL_HANDLE_TABLE_RESOLVE_DEMO: &str = r#"
const ENTRY_KIND_MASK: u32 = 0x0000000Fu;
const ENTRY_FLAG_ALIVE: u32 = 16u;
const KIND_GEO_SLAB: u32 = 1u;
const KIND_AUX_SLAB: u32 = 2u;
const KIND_OUT_SLAB: u32 = 3u;
const INVALID_SLOT: u32 = 0xFFFFFFFFu;

struct HandleTableEntry {
    offset_lo: u32,
    offset_hi: u32,
    size_bytes: u32,
    flags_and_kind: u32,
    generation: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct FrameHandleIds {
    geo_slot: u32,
    geo_gen: u32,
    aux_slot: u32,
    aux_gen: u32,
    out_slot: u32,
    out_gen: u32,
    element_count: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> handle_table: array<HandleTableEntry>;
@group(0) @binding(1) var<storage, read> geo_slab: array<u32>;
@group(0) @binding(2) var<storage, read> aux_slab: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_slab: array<u32>;
@group(0) @binding(4) var<uniform> frame_ids: FrameHandleIds;

fn entry_is_valid(entry: HandleTableEntry, expected_kind: u32, expected_gen: u32) -> bool {
    let alive = (entry.flags_and_kind & ENTRY_FLAG_ALIVE) != 0u;
    let kind = entry.flags_and_kind & ENTRY_KIND_MASK;
    return expected_gen != 0u
        && alive
        && kind == expected_kind
        && entry.generation == expected_gen;
}

fn resolve_entry_index(
    slot: u32,
    expected_gen: u32,
    expected_kind: u32,
    table_len: u32,
) -> u32 {
    if expected_gen == 0u || slot >= table_len {
        return INVALID_SLOT;
    }
    let entry = handle_table[slot];
    if !entry_is_valid(entry, expected_kind, expected_gen) {
        return INVALID_SLOT;
    }
    return slot;
}

@compute @workgroup_size(64, 1, 1)
fn cs_resolve_handles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= frame_ids.element_count {
        return;
    }

    let table_len = arrayLength(&handle_table);
    let geo_slot = resolve_entry_index(frame_ids.geo_slot, frame_ids.geo_gen, KIND_GEO_SLAB, table_len);
    let aux_slot = resolve_entry_index(frame_ids.aux_slot, frame_ids.aux_gen, KIND_AUX_SLAB, table_len);
    let out_slot = resolve_entry_index(frame_ids.out_slot, frame_ids.out_gen, KIND_OUT_SLAB, table_len);
    if geo_slot == INVALID_SLOT || aux_slot == INVALID_SLOT || out_slot == INVALID_SLOT {
        return;
    }

    let geo_entry = handle_table[geo_slot];
    let aux_entry = handle_table[aux_slot];
    let out_entry = handle_table[out_slot];

    let geo_words = geo_entry.size_bytes >> 2u;
    let aux_words = aux_entry.size_bytes >> 2u;
    let out_words = out_entry.size_bytes >> 2u;
    if idx >= geo_words || idx >= aux_words || idx >= out_words {
        return;
    }

    let geo_idx = (geo_entry.offset_lo >> 2u) + idx;
    let aux_idx = (aux_entry.offset_lo >> 2u) + idx;
    let out_idx = (out_entry.offset_lo >> 2u) + idx;

    if geo_idx >= arrayLength(&geo_slab)
        || aux_idx >= arrayLength(&aux_slab)
        || out_idx >= arrayLength(&out_slab)
    {
        return;
    }

    let geo_val = geo_slab[geo_idx];
    let aux_val = aux_slab[aux_idx];
    out_slab[out_idx] = geo_val ^ aux_val;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn handle_table_generation_invalidation_and_slot_reuse() {
        let mut table = PersistentBindTable::with_capacity(4);
        assert!(table.needs_rebuild());
        assert_eq!(table.live_count(), 0);
        assert_eq!(table.slot_count(), 0);

        let h_geo = table.register(0, 256, ResourceKind::GeoSlab);
        let h_aux = table.register(256, 128, ResourceKind::AuxSlab);
        let h_out = table.register(512, 512, ResourceKind::OutSlab);
        let h_uni = table.register(0, 16, ResourceKind::Uniform);
        assert_eq!(table.live_count(), 4);
        assert_eq!(table.slot_count(), 4);

        let resolved_geo = table.resolve(h_geo).expect("live geo handle must resolve");
        assert_eq!(resolved_geo.offset_bytes, 0);
        assert_eq!(resolved_geo.offset_lo(), 0);
        assert_eq!(resolved_geo.offset_hi(), 0);
        assert_eq!(resolved_geo.size_bytes, 256);
        assert_eq!(resolved_geo.kind(), Some(ResourceKind::GeoSlab));
        assert!(resolved_geo.is_alive());
        assert!(!resolved_geo.is_dirty());

        assert_eq!(
            table.resolve(h_aux).and_then(HandleTableEntry::kind),
            Some(ResourceKind::AuxSlab)
        );
        assert_eq!(
            table.resolve(h_out).and_then(HandleTableEntry::kind),
            Some(ResourceKind::OutSlab)
        );
        assert_eq!(
            table.resolve(h_uni).and_then(HandleTableEntry::kind),
            Some(ResourceKind::Uniform)
        );

        let epoch_before_dirty = table.epoch();
        assert!(table.mark_dirty(h_aux));
        assert!(table.epoch() > epoch_before_dirty);
        assert!(
            table
                .resolve(h_aux)
                .expect("dirty handle remains live")
                .is_dirty()
        );
        table.clear_dirty_flags();
        assert!(
            !table
                .resolve(h_aux)
                .expect("cleared handle remains live")
                .is_dirty()
        );

        assert!(table.free(h_geo));
        assert!(!table.free(h_geo), "double free must return false");
        assert!(!table.mark_dirty(h_geo), "freed handle cannot be dirtied");
        assert_eq!(table.resolve(h_geo), None);
        assert_eq!(table.live_count(), 3);

        let h_reused = table.register(1024, 64, ResourceKind::GeoSlab);
        assert_eq!(h_reused.slot, h_geo.slot, "freed slot must be reused");
        assert!(
            h_reused.generation > h_geo.generation,
            "reused slot must advance generation"
        );
        assert_eq!(
            table.resolve(h_geo),
            None,
            "stale handle must stay invalidated after reuse"
        );
        let resolved_reused = table
            .resolve(h_reused)
            .expect("new generation handle must resolve");
        assert_eq!(resolved_reused.offset_bytes, 1024);
        assert_eq!(resolved_reused.size_bytes, 64);

        assert_eq!(table.resolve(GpuHandle::INVALID), None);
        assert_eq!(
            table.export_table_bytes().len(),
            table.slot_count() * core::mem::size_of::<HandleTableEntry>()
        );
    }

    #[test]
    fn gate2_bench_handle_table_steady_state_reuse() {
        const HANDLES: usize = 128;
        const FRAMES: usize = 1_000;

        let mut table = PersistentBindTable::with_capacity(HANDLES);
        let mut handles = Vec::with_capacity(HANDLES);
        for i in 0..HANDLES {
            let kind = match i % 4 {
                0 => ResourceKind::GeoSlab,
                1 => ResourceKind::AuxSlab,
                2 => ResourceKind::OutSlab,
                _ => ResourceKind::Uniform,
            };
            handles.push(table.register((i as u64) * 64, 64, kind));
        }

        // Frame 0 represents initial bind-group build syncing built_epoch = epoch.
        let mut rebuilds_after_frame0 = 0u64;
        table.built_epoch = table.epoch;

        let mut frame_ns = Vec::with_capacity(FRAMES);
        for _frame in 0..FRAMES {
            let start = Instant::now();
            let _needs_gpu_bg = black_box(table.needs_rebuild());
            if table.epoch() != table.built_epoch() {
                rebuilds_after_frame0 += 1;
                table.built_epoch = table.epoch();
            }
            let mut acc = 0u64;
            for &h in &handles {
                if let Some(entry) = table.resolve(black_box(h)) {
                    acc = acc.wrapping_add(entry.offset_bytes ^ u64::from(entry.flags_and_kind));
                }
            }
            black_box(acc);
            frame_ns.push(start.elapsed().as_nanos());
        }

        frame_ns.sort_unstable();
        let min_ns = frame_ns[0];
        let p50_ns = frame_ns[FRAMES / 2];
        let p99_ns = frame_ns[(FRAMES * 99) / 100];
        println!(
            "gate2 handle_table steady-state ({FRAMES} frames, {HANDLES} handles): min={min_ns} ns/frame p50={p50_ns} ns/frame p99={p99_ns} ns/frame rebuilds_after_frame0={rebuilds_after_frame0}"
        );
        assert_eq!(rebuilds_after_frame0, 0);
        assert_eq!(table.epoch(), table.built_epoch());
    }

    #[test]
    fn handle_table_update_in_place_dirty_count_and_stats() {
        let mut table = PersistentBindTable::with_capacity(4);
        let h0 = table.register(0, 64, ResourceKind::GeoSlab);
        assert_eq!(table.dirty_count(), 0);

        // Unchanged update must not bump epoch or dirty_count.
        let epoch_unchanged = table.epoch();
        assert!(!table.update_if_changed(h0, 0, 64, ResourceKind::GeoSlab));
        assert_eq!(table.epoch(), epoch_unchanged);
        assert_eq!(table.dirty_count(), 0);
        assert_eq!(table.unchanged_check_count(), 1);

        // Actual mutation updates in place, preserving slot & generation.
        assert!(table.update_if_changed(h0, 128, 256, ResourceKind::AuxSlab));
        assert!(table.epoch() > epoch_unchanged);
        assert_eq!(table.dirty_count(), 1);
        let resolved = table.resolve(h0).expect("updated handle stays live");
        assert_eq!(resolved.offset_bytes, 128);
        assert_eq!(resolved.size_bytes, 256);
        assert_eq!(resolved.kind(), Some(ResourceKind::AuxSlab));
        assert!(resolved.is_dirty());

        // Redundant mark_dirty keeps dirty_count accurate at 1.
        assert!(table.mark_dirty(h0));
        assert_eq!(table.dirty_count(), 1);

        // CPU sync clears dirty flags and records exactly 1 rebuild.
        assert!(table.sync_cpu_if_dirty());
        assert_eq!(table.dirty_count(), 0);
        assert_eq!(table.rebuild_count(), 1);
        assert_eq!(table.table_upload_count(), 1);

        // Second sync is a steady-state hit.
        assert!(!table.sync_cpu_if_dirty());
        assert_eq!(table.hit_count(), 1);
        assert_eq!(table.rebuild_count(), 1);

        // Clearing dirty flags when dirty_count == 0 is a no-op.
        table.clear_dirty_flags();
        assert_eq!(table.dirty_count(), 0);

        // Freeing a dirty handle decrements dirty_count cleanly.
        assert!(table.mark_dirty(h0));
        assert_eq!(table.dirty_count(), 1);
        assert!(table.free(h0));
        assert_eq!(table.dirty_count(), 0);

        // Stale/invalid rejections are tracked across mutating APIs.
        let before_rejects = table.stale_rejection_count();
        assert!(!table.update_if_changed(h0, 0, 64, ResourceKind::GeoSlab));
        assert!(!table.mark_dirty(h0));
        assert!(!table.free(h0));
        assert!(!table.free(GpuHandle::INVALID));
        assert_eq!(table.stale_rejection_count(), before_rejects + 4);

        let stats = table.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.rebuilds, 1);
        assert_eq!(stats.table_uploads, 1);
        assert_eq!(stats.bind_group_rebuilds, 0);
        assert_eq!(stats.stale_rejections, 4);
        assert!((stats.hit_rate() - 0.5).abs() < 1e-12);
        assert!(!stats.is_steady());
    }

    #[test]
    fn bench_persistent_binding_vs_per_frame_rebuild_10k_frames() {
        const FRAMES: usize = 10_000;
        const FIXED_SLOTS: usize = 8;
        const HANDLES: usize = 128;

        let base_keys: [BindingResourceKey; FIXED_SLOTS] =
            core::array::from_fn(|i| BindingResourceKey::new(i as u64 + 1, 1, 4096));

        // 1. FixedBindingTable<8>: initial build triggers exact 1 rebuild.
        let mut fixed = FixedBindingTable::<FIXED_SLOTS>::new();
        assert!(fixed.needs_rebuild());
        assert!(fixed.sync_if_dirty(&base_keys));
        assert_eq!(fixed.rebuilds(), 1);
        assert!(!fixed.needs_rebuild());

        let t_fixed_start = Instant::now();
        for _ in 0..FRAMES {
            let rebuilt = fixed.sync_if_dirty(black_box(&base_keys));
            black_box(rebuilt);
            debug_assert!(!rebuilt);
        }
        let fixed_elapsed_ns = t_fixed_start.elapsed().as_nanos();
        let fixed_stats = fixed.stats();
        assert_eq!(fixed_stats.hits, FRAMES as u64);
        assert_eq!(fixed_stats.rebuilds, 1, "steady-state fixed rebuilds must be 0");

        // Generation bump triggers exact 1 rebuild, then returns to 0 rebuilds.
        let mut bumped_keys = base_keys;
        bumped_keys[3].generation += 1;
        assert!(fixed.sync_if_dirty(&bumped_keys));
        assert_eq!(fixed.rebuilds(), 2);
        assert!(!fixed.sync_if_dirty(&bumped_keys));
        assert_eq!(fixed.rebuilds(), 2);

        // 2. PersistentBindTable: 128 handles, steady-state sync + validation.
        let mut table = PersistentBindTable::with_capacity(HANDLES);
        let mut handles = Vec::with_capacity(HANDLES);
        for i in 0..HANDLES {
            let kind = match i % 4 {
                0 => ResourceKind::GeoSlab,
                1 => ResourceKind::AuxSlab,
                2 => ResourceKind::OutSlab,
                _ => ResourceKind::Uniform,
            };
            handles.push(table.register((i as u64) * 64, 64, kind));
        }
        assert!(table.sync_cpu_if_dirty());
        let rebuilds_after_init = table.rebuild_count();
        assert_eq!(rebuilds_after_init, 1);

        let t_table_start = Instant::now();
        let mut acc_persistent = 0u64;
        for _ in 0..FRAMES {
            let rebuilt = table.sync_cpu_if_dirty();
            debug_assert!(!rebuilt);
            for &h in &handles {
                if let Some(entry) = table.resolve(black_box(h)) {
                    acc_persistent =
                        acc_persistent.wrapping_add(entry.offset_bytes ^ u64::from(entry.size_bytes));
                }
            }
        }
        black_box(acc_persistent);
        let table_elapsed_ns = t_table_start.elapsed().as_nanos();
        let steady_rebuilds = table.rebuild_count() - rebuilds_after_init;
        assert_eq!(steady_rebuilds, 0, "steady-state table rebuilds must be 0");
        assert_eq!(table.hit_count(), FRAMES as u64);

        // Verify generation bump triggers exact 1 rebuild + stale handle rejection.
        let victim = handles[7];
        assert!(table.free(victim));
        let replacement = table.register(99_968, 64, ResourceKind::Uniform);
        assert_eq!(replacement.slot, victim.slot);
        assert_ne!(replacement.generation, victim.generation);
        assert_eq!(table.resolve(victim), None);
        assert!(!table.update_if_changed(victim, 0, 64, ResourceKind::Uniform));
        assert!(table.resolve(replacement).is_some());
        assert!(table.sync_cpu_if_dirty());
        assert_eq!(table.rebuild_count(), rebuilds_after_init + 1);
        assert!(!table.sync_cpu_if_dirty());
        assert_eq!(table.rebuild_count(), rebuilds_after_init + 1);

        // 3. Per-frame descriptor rebuild baseline: allocates fresh descriptor list
        //    and key-indexed lookup entries every frame (modeling naive rebuild).
        #[derive(Clone)]
        struct RebuiltDescriptor {
            _label: String,
            offset_bytes: u64,
            size_bytes: u32,
            generation: u64,
        }
        let t_rebuild_start = Instant::now();
        let mut acc_rebuild = 0u64;
        for frame in 0..FRAMES {
            let mut descs = Vec::with_capacity(HANDLES);
            for (i, &k) in base_keys.iter().cycle().take(HANDLES).enumerate() {
                descs.push(RebuiltDescriptor {
                    _label: format!("bind_{i}"),
                    offset_bytes: (i as u64) * 64,
                    size_bytes: k.size_bytes as u32,
                    generation: k.generation,
                });
            }
            for d in black_box(&descs) {
                acc_rebuild =
                    acc_rebuild.wrapping_add(d.offset_bytes ^ u64::from(d.size_bytes) ^ d.generation);
            }
            black_box(frame);
        }
        black_box(acc_rebuild);
        let rebuild_elapsed_ns = t_rebuild_start.elapsed().as_nanos();

        let fixed_ns_per_frame = fixed_elapsed_ns as f64 / FRAMES as f64;
        let table_ns_per_frame = table_elapsed_ns as f64 / FRAMES as f64;
        let rebuild_ns_per_frame = rebuild_elapsed_ns as f64 / FRAMES as f64;
        let fixed_speedup = rebuild_ns_per_frame / fixed_ns_per_frame.max(1e-3);
        let table_speedup = rebuild_ns_per_frame / table_ns_per_frame.max(1e-3);
        println!(
            "bench_persistent_binding ({FRAMES} frames): fixed8={fixed_ns_per_frame:.2} ns/frame ({fixed_speedup:.1}x faster) persistent128={table_ns_per_frame:.2} ns/frame ({table_speedup:.1}x faster) rebuild128={rebuild_ns_per_frame:.2} ns/frame steady_rebuilds={steady_rebuilds}"
        );
        assert!(
            fixed_ns_per_frame < rebuild_ns_per_frame,
            "fixed binding fast path must beat per-frame rebuild"
        );
        assert!(
            table_ns_per_frame < rebuild_ns_per_frame,
            "persistent table steady state must beat per-frame rebuild"
        );
    }

    #[test]
    fn wgsl_handle_table_validates_in_naga() {
        use wgpu::naga::AddressSpace;
        use wgpu::naga::ShaderStage;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_HANDLE_TABLE_RESOLVE_DEMO)
            .expect("WGSL_HANDLE_TABLE_RESOLVE_DEMO must parse in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_HANDLE_TABLE_RESOLVE_DEMO must validate cleanly in naga");

        let storage_buf_count = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, AddressSpace::Storage { .. }))
            .count();
        assert!(
            storage_buf_count <= 4,
            "expected <= 4 storage buffers, got {storage_buf_count}"
        );
        assert_eq!(storage_buf_count, 4);

        let workgroup_var_count = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, AddressSpace::WorkGroup))
            .count();
        assert_eq!(
            workgroup_var_count, 0,
            "expected 0 B var<workgroup>, got {workgroup_var_count} vars"
        );

        let has_entry = module
            .entry_points
            .iter()
            .any(|ep| ep.name == "cs_resolve_handles" && ep.stage == ShaderStage::Compute);
        assert!(has_entry, "expected compute entry point cs_resolve_handles");
    }

    /// Mirrors WGSL `resolve_entry_index` + `entry_is_valid` directly over the
    /// raw little-endian bytes returned by `PersistentBindTable::export_table_bytes()`.
    fn wgsl_resolve_entry_mirror(
        table_bytes: &[u8],
        slot: u32,
        expected_gen: u32,
        expected_kind: ResourceKind,
    ) -> u32 {
        const ENTRY_STRIDE: usize = 32;
        const INVALID_SLOT: u32 = u32::MAX;

        let table_len = (table_bytes.len() / ENTRY_STRIDE) as u32;
        if expected_gen == 0 || slot >= table_len {
            return INVALID_SLOT;
        }
        let base = (slot as usize) * ENTRY_STRIDE;
        let flags_and_kind =
            u32::from_le_bytes(table_bytes[base + 12..base + 16].try_into().unwrap());
        let generation = u32::from_le_bytes(table_bytes[base + 16..base + 20].try_into().unwrap());
        let alive = (flags_and_kind & ENTRY_FLAG_ALIVE) != 0;
        let kind = flags_and_kind & ENTRY_KIND_MASK;
        if alive && kind == expected_kind.as_u32() && generation == expected_gen {
            slot
        } else {
            INVALID_SLOT
        }
    }

    #[test]
    fn stale_reused_slot_rejected_on_gpu_parity() {
        const INVALID_SLOT: u32 = u32::MAX;
        let mut table = PersistentBindTable::with_capacity(4);

        // Register slot with kind GeoSlab -> save old handle (slot, gen0).
        let old_handle = table.register(64, 256, ResourceKind::GeoSlab);
        let aux = table.register(320, 64, ResourceKind::AuxSlab);
        let out = table.register(384, 64, ResourceKind::OutSlab);

        let initial_bytes = table.export_table_bytes();
        assert_eq!(initial_bytes.len(), 3 * 32);
        assert_eq!(table.resolve(old_handle).map(|e| e.generation), Some(old_handle.generation));
        assert_eq!(
            wgsl_resolve_entry_mirror(
                initial_bytes,
                old_handle.slot,
                old_handle.generation,
                ResourceKind::GeoSlab,
            ),
            old_handle.slot
        );

        // Free slot: both CPU resolve() and WGSL mirror must reject old handle.
        assert!(table.free(old_handle));
        let freed_bytes = table.export_table_bytes();
        assert_eq!(table.resolve(old_handle), None);
        assert_eq!(
            wgsl_resolve_entry_mirror(
                freed_bytes,
                old_handle.slot,
                old_handle.generation,
                ResourceKind::GeoSlab,
            ),
            INVALID_SLOT
        );

        // Re-register SAME slot with SAME kind GeoSlab -> gen1 != gen0.
        let new_handle = table.register(1024, 128, ResourceKind::GeoSlab);
        assert_eq!(new_handle.slot, old_handle.slot);
        assert_ne!(new_handle.generation, old_handle.generation);

        let reused_bytes = table.export_table_bytes();
        assert_eq!(table.resolve(old_handle), None, "CPU must reject stale gen0");
        assert_eq!(
            wgsl_resolve_entry_mirror(
                reused_bytes,
                old_handle.slot,
                old_handle.generation,
                ResourceKind::GeoSlab,
            ),
            INVALID_SLOT,
            "WGSL mirror must reject stale gen0 on reused same-kind slot"
        );
        assert_eq!(
            table.resolve(new_handle).map(|e| e.generation),
            Some(new_handle.generation),
            "CPU must accept live gen1"
        );
        assert_eq!(
            wgsl_resolve_entry_mirror(
                reused_bytes,
                new_handle.slot,
                new_handle.generation,
                ResourceKind::GeoSlab,
            ),
            new_handle.slot,
            "WGSL mirror must accept live gen1"
        );
        // Zero generation and mismatched kind are also rejected.
        assert_eq!(
            wgsl_resolve_entry_mirror(reused_bytes, new_handle.slot, 0, ResourceKind::GeoSlab),
            INVALID_SLOT
        );
        assert_eq!(
            wgsl_resolve_entry_mirror(
                reused_bytes,
                new_handle.slot,
                new_handle.generation,
                ResourceKind::AuxSlab,
            ),
            INVALID_SLOT
        );

        // Verify FrameHandleIds packs exact (slot, expected_generation) pairs.
        let frame_ids = FrameHandleIds::new(new_handle, aux, out, 16);
        let ids_bytes = bytemuck::bytes_of(&frame_ids);
        assert_eq!(ids_bytes.len(), 32);
        let read_u32 = |off: usize| u32::from_le_bytes(ids_bytes[off..off + 4].try_into().unwrap());
        assert_eq!(read_u32(0), new_handle.slot);
        assert_eq!(read_u32(4), new_handle.generation);
        assert_eq!(read_u32(8), aux.slot);
        assert_eq!(read_u32(12), aux.generation);
        assert_eq!(read_u32(16), out.slot);
        assert_eq!(read_u32(20), out.generation);
        assert_eq!(read_u32(24), 16);
        assert_eq!(read_u32(28), 0);

        // Verify strict naga validation passes on updated WGSL shader.
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_HANDLE_TABLE_RESOLVE_DEMO)
            .expect("WGSL_HANDLE_TABLE_RESOLVE_DEMO must parse in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_HANDLE_TABLE_RESOLVE_DEMO must validate strictly in naga");
    }
}
