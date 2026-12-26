// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Persistent bindless handle table for `rays_house` slabs.
//!
//! Provides generation-stamped 8-byte [`GpuHandle`] values, 16-byte GPU-aligned
//! [`HandleTableEntry`] descriptors, and [`PersistentBindTable`] which caches
//! its `wgpu::BindGroupLayout` and `wgpu::BindGroup` across frames and only
//! rebuilds when `epoch != built_epoch` (zero per-frame `create_bind_group()`
//! churn in steady state).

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

/// 16-byte GPU-aligned handle table entry mirrored verbatim in WGSL.
///
/// On little-endian targets, `offset_bytes: u64` maps directly to
/// `(offset_lo: u32, offset_hi: u32)` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct HandleTableEntry {
    /// Byte offset inside the backing slab buffer.
    pub offset_bytes: u64,
    /// Byte extent of the referenced region.
    pub size_bytes: u32,
    /// Packed [`ResourceKind`] (bits `0..=3`) and entry flags (bits `4..`).
    pub flags_and_kind: u32,
}

const _: () = assert!(core::mem::size_of::<HandleTableEntry>() == 16);

impl HandleTableEntry {
    /// Constructs a live entry with the given byte range, kind, and flags.
    #[inline]
    #[must_use]
    pub const fn new(offset_bytes: u64, size_bytes: u32, kind: ResourceKind, flags: u32) -> Self {
        Self {
            offset_bytes,
            size_bytes,
            flags_and_kind: (kind.as_u32() & ENTRY_KIND_MASK) | flags,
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

/// Persistent CPU/GPU bindless handle table with epoch-gated bind-group caching.
///
/// The layout binds exactly **4 storage buffers** (`table`, `geo`, `aux`, `out`)
/// plus **1 uniform buffer** (`frame_ids`), keeping per-stage storage bindings
/// compact and compatible with Apple Silicon Metal and default `wgpu 30` limits.
#[derive(Debug)]
pub struct PersistentBindTable {
    entries: Vec<HandleTableEntry>,
    generations: Vec<u32>,
    free_list: Vec<u32>,
    live_count: u32,
    epoch: u64,
    built_epoch: u64,
    rebuild_count: u64,
    hit_count: u64,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    bind_group: Option<wgpu::BindGroup>,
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
            generations: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            epoch: 1,
            built_epoch: 0,
            rebuild_count: 0,
            hit_count: 0,
            bind_group_layout: None,
            bind_group: None,
        }
    }

    /// Creates an empty table with pre-reserved slot capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            generations: Vec::with_capacity(capacity),
            free_list: Vec::with_capacity(capacity),
            live_count: 0,
            epoch: 1,
            built_epoch: 0,
            rebuild_count: 0,
            hit_count: 0,
            bind_group_layout: None,
            bind_group: None,
        }
    }

    /// Allocates or reuses a slot and returns its generation-stamped [`GpuHandle`].
    pub fn register(
        &mut self,
        offset_bytes: u64,
        size_bytes: u32,
        kind: ResourceKind,
    ) -> GpuHandle {
        let entry = HandleTableEntry::new(offset_bytes, size_bytes, kind, ENTRY_FLAG_ALIVE);
        let (slot, generation) = if let Some(reused_slot) = self.free_list.pop() {
            let idx = reused_slot as usize;
            let next_gen = next_generation(self.generations[idx]);
            self.generations[idx] = next_gen;
            self.entries[idx] = entry;
            (reused_slot, next_gen)
        } else {
            let slot_u32 = u32::try_from(self.entries.len())
                .expect("PersistentBindTable slot count exceeded u32::MAX");
            let initial_gen = 1u32;
            self.entries.push(entry);
            self.generations.push(initial_gen);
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
        let idx = handle.slot as usize;
        let current_gen = *self.generations.get(idx)?;
        if current_gen != handle.generation {
            return None;
        }
        let entry = *self.entries.get(idx)?;
        if !entry.is_alive() {
            return None;
        }
        Some(entry)
    }

    /// Frees a live handle, increments the slot generation to invalidate stale
    /// copies, and returns the slot to the free list. Returns `false` if the
    /// handle was already invalid, freed, or stale.
    pub fn free(&mut self, handle: GpuHandle) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let idx = handle.slot as usize;
        let Some(current_gen) = self.generations.get_mut(idx) else {
            return false;
        };
        if *current_gen != handle.generation {
            return false;
        }
        let entry = &mut self.entries[idx];
        if !entry.is_alive() {
            return false;
        }
        *entry = HandleTableEntry::default();
        *current_gen = next_generation(*current_gen);
        self.free_list.push(handle.slot);
        self.live_count = self.live_count.saturating_sub(1);
        self.bump_epoch();
        true
    }

    /// Marks a live handle as dirty and bumps [`Self::epoch`] so the GPU table
    /// and bind group refresh on the next [`Self::ensure_bind_group`] call.
    pub fn mark_dirty(&mut self, handle: GpuHandle) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let idx = handle.slot as usize;
        let Some(&current_gen) = self.generations.get(idx) else {
            return false;
        };
        if current_gen != handle.generation {
            return false;
        }
        let entry = &mut self.entries[idx];
        if !entry.is_alive() {
            return false;
        }
        entry.flags_and_kind |= ENTRY_FLAG_DIRTY;
        self.bump_epoch();
        true
    }

    /// Clears [`ENTRY_FLAG_DIRTY`] across all entries without bumping `epoch`.
    pub fn clear_dirty_flags(&mut self) {
        for entry in &mut self.entries {
            entry.flags_and_kind &= !ENTRY_FLAG_DIRTY;
        }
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
    /// (at least 4 slots / 64 B, scaling linearly with `slot_count()`).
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
        self.bind_group_layout.get_or_insert_with(|| {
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
        })
    }

    /// Uploads the packed handle table and rebuilds the cached [`wgpu::BindGroup`]
    /// **only** when [`Self::needs_rebuild`] is `true`. In steady state
    /// (`epoch == built_epoch`), this performs zero buffer writes and zero
    /// `create_bind_group()` calls.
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
        if self.bind_group.is_some() && self.epoch == self.built_epoch {
            self.hit_count = self.hit_count.saturating_add(1);
            return self
                .bind_group
                .as_ref()
                .expect("checked bind_group.is_some() above");
        }

        let bytes = self.export_table_bytes();
        if !bytes.is_empty() {
            assert!(
                bytes.len() as u64 <= table_buf.size(),
                "handle table upload ({} B) exceeds table_buf capacity ({} B)",
                bytes.len(),
                table_buf.size()
            );
            queue.write_buffer(table_buf, 0, bytes);
        }

        let layout = self.bind_group_layout.get_or_insert_with(|| {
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
        });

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

/// Companion WGSL compute shader resolving [`HandleTableEntry`] descriptors
/// across exactly **4 storage buffers** and **0 B** of `var<workgroup>`.
pub const WGSL_HANDLE_TABLE_RESOLVE_DEMO: &str = r#"
const ENTRY_KIND_MASK: u32 = 0x0000000Fu;
const ENTRY_FLAG_ALIVE: u32 = 16u;
const KIND_GEO_SLAB: u32 = 1u;
const KIND_AUX_SLAB: u32 = 2u;
const KIND_OUT_SLAB: u32 = 3u;

struct HandleTableEntry {
    offset_lo: u32,
    offset_hi: u32,
    size_bytes: u32,
    flags_and_kind: u32,
};

struct FrameHandleIds {
    geo_slot: u32,
    aux_slot: u32,
    out_slot: u32,
    element_count: u32,
};

@group(0) @binding(0) var<storage, read> handle_table: array<HandleTableEntry>;
@group(0) @binding(1) var<storage, read> geo_slab: array<u32>;
@group(0) @binding(2) var<storage, read> aux_slab: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_slab: array<u32>;
@group(0) @binding(4) var<uniform> frame_ids: FrameHandleIds;

fn entry_is_valid(entry: HandleTableEntry, expected_kind: u32) -> bool {
    let alive = (entry.flags_and_kind & ENTRY_FLAG_ALIVE) != 0u;
    let kind = entry.flags_and_kind & ENTRY_KIND_MASK;
    return alive && kind == expected_kind;
}

@compute @workgroup_size(64, 1, 1)
fn cs_resolve_handles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= frame_ids.element_count {
        return;
    }

    let table_len = arrayLength(&handle_table);
    if frame_ids.geo_slot >= table_len
        || frame_ids.aux_slot >= table_len
        || frame_ids.out_slot >= table_len
    {
        return;
    }

    let geo_entry = handle_table[frame_ids.geo_slot];
    let aux_entry = handle_table[frame_ids.aux_slot];
    let out_entry = handle_table[frame_ids.out_slot];

    if !entry_is_valid(geo_entry, KIND_GEO_SLAB)
        || !entry_is_valid(aux_entry, KIND_AUX_SLAB)
        || !entry_is_valid(out_entry, KIND_OUT_SLAB)
    {
        return;
    }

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
}
