// SPDX-License-Identifier: MPL-2.0
//! Nanite-Superior Virtualized Geometry Streaming & 2-Pass Hi-Z GPU Culling (`MPL-2.0`).
//!
//! Closes the GPU-driven virtualized geometry pipeline:
//! - **Hierarchical Cluster DAG (`GpuVirtualCluster`, 64 B, 16-byte aligned):**
//!   Stores self/parent bounding spheres, self/parent geometric error (meters), virtual `page_id`,
//!   physical `resident_slot`, and meshlet draw metadata.
//! - **Watertight Screen-Space Error (`SSE < 1.0 px`) DAG Cut:**
//!   Every child stores its parent's exact bounding sphere and error, so `self_sse < threshold`
//!   and `parent_sse >= threshold` selects **exact one** cluster along every root-to-leaf path
//!   with zero holes and zero overlapping LODs.
//! - **2-Pass Hi-Z Occlusion Culling (`NANITE_VIRTUAL_STREAM_WGSL`):**
//!   Pass 1 tests against the previous frame's Hi-Z pyramid and records occluded clusters;
//!   Pass 2 re-tests only occluded candidates against the current frame's Hi-Z pyramid to recover
//!   newly disoccluded geometry with zero 1-frame popping.
//! - **GPU Page-Fault Streaming & O(1) LRU VRAM Pool (`ResidentClusterPool`):**
//!   When a selected cluster's page is non-resident (`resident_slot == 0xFFFF_FFFF`), the GPU
//!   atomically emits a deduplicated [`PageFaultRequest`] and seamlessly falls back to its nearest
//!   resident ancestor (guaranteed to terminate at the pinned root page). The host pool streams
//!   faulted pages in while enforcing a hard [`VramPoolBudget`] via O(1) intrusive LRU eviction.

use std::collections::HashMap;
use std::time::Instant;

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::pipeline::Frustum;
use crate::wgpu_backend::RenderHardwareError;

/// Sentinel value indicating a cluster's virtual page is not currently resident in VRAM.
pub const NON_RESIDENT_SLOT: u32 = 0xFFFF_FFFF;

/// Sentinel value indicating a root cluster with no parent in the DAG.
pub const NO_PARENT_CLUSTER: u32 = 0xFFFF_FFFF;

/// Compute shader workgroup size (`64` threads per workgroup).
pub const NANITE_WORKGROUP_SIZE: u32 = 64;

/// Default watertight Screen-Space Error threshold in pixels (`SSE < 1.0 px`).
pub const DEFAULT_SSE_THRESHOLD_PX: f32 = 1.0;

/// Maximum number of Hi-Z pyramid mip levels supported in uniform metadata.
pub const MAX_HIZ_MIPS: usize = 16;

/// Maximum ancestor walk depth when resolving a resident parent fallback.
pub const MAX_DAG_DEPTH: u32 = 16;

/// Default hard physical VRAM pool budget (256 MiB).
pub const DEFAULT_VRAM_POOL_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// Default virtual geometry page size (128 KiB per cluster page).
pub const DEFAULT_VIRTUAL_PAGE_BYTES: u64 = 128 * 1024;

/// Default virtual geometry address space served by the pool (20 GiB).
pub const DEFAULT_VIRTUAL_GEOMETRY_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// Default vertices per meshlet cluster (`124` triangles * 3 indices).
pub const DEFAULT_CLUSTER_VERTEX_COUNT: u32 = 124 * 3;

/// Default Hi-Z depth comparison bias to prevent self-occlusion acne.
pub const DEFAULT_HIZ_DEPTH_BIAS: f32 = 1e-4;

// ============================================================================
// 1. GPU-Shared ABI Structs (64 B / 16 B / 16 B / 32 B / 480 B)
// ============================================================================

/// Hierarchical cluster DAG node (64 bytes, 16-byte aligned).
///
/// `error_self_parent` packs `[self_error_m, parent_error_m, f32::from_bits(page_id),
/// f32::from_bits(resident_slot)]`. In WGSL, lanes 2 and 3 are read directly as `u32`
/// (`page_id: u32`, `resident_slot: u32`) so sentinel bits (`0xFFFF_FFFF`) never pass
/// through floating-point registers.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuVirtualCluster {
    /// `xyz` = world-space bounding sphere center, `w` = radius (meters).
    pub bounds_sphere: [f32; 4],
    /// `xyz` = parent cluster bounding sphere center, `w` = parent radius (meters).
    pub parent_bounds: [f32; 4],
    /// `[self_error_m, parent_error_m, bits(page_id), bits(resident_slot)]`.
    pub error_self_parent: [f32; 4],
    /// `[tri_count, vert_offset, material_id, lod_level]`.
    pub mesh_meta: [u32; 4],
}

impl PartialEq for GpuVirtualCluster {
    fn eq(&self, other: &Self) -> bool {
        self.bounds_sphere == other.bounds_sphere
            && self.parent_bounds == other.parent_bounds
            && self.error_self_parent[0] == other.error_self_parent[0]
            && self.error_self_parent[1] == other.error_self_parent[1]
            && self.error_self_parent[2].to_bits() == other.error_self_parent[2].to_bits()
            && self.error_self_parent[3].to_bits() == other.error_self_parent[3].to_bits()
            && self.mesh_meta == other.mesh_meta
    }
}

impl GpuVirtualCluster {
    /// Construct a new virtual cluster DAG node.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        bounds_sphere: [f32; 4],
        parent_bounds: [f32; 4],
        self_error_m: f32,
        parent_error_m: f32,
        page_id: u32,
        resident_slot: u32,
        tri_count: u32,
        vert_offset: u32,
        material_id: u32,
        lod_level: u32,
    ) -> Self {
        Self {
            bounds_sphere,
            parent_bounds,
            error_self_parent: [
                self_error_m,
                parent_error_m,
                f32::from_bits(page_id),
                f32::from_bits(resident_slot),
            ],
            mesh_meta: [tri_count, vert_offset, material_id, lod_level],
        }
    }

    /// Geometric simplification error of this cluster in meters.
    #[inline]
    #[must_use]
    pub const fn self_error_m(&self) -> f32 {
        self.error_self_parent[0]
    }

    /// Geometric simplification error of this cluster's parent in meters.
    #[inline]
    #[must_use]
    pub const fn parent_error_m(&self) -> f32 {
        self.error_self_parent[1]
    }

    /// Virtual streaming page identifier owning this cluster.
    #[inline]
    #[must_use]
    pub const fn page_id(&self) -> u32 {
        self.error_self_parent[2].to_bits()
    }

    /// Physical resident VRAM slot index, or [`NON_RESIDENT_SLOT`] if paged out.
    #[inline]
    #[must_use]
    pub const fn resident_slot(&self) -> u32 {
        self.error_self_parent[3].to_bits()
    }

    /// Update the physical VRAM slot index (`NON_RESIDENT_SLOT` when evicted).
    #[inline]
    pub const fn set_resident_slot(&mut self, slot: u32) {
        self.error_self_parent[3] = f32::from_bits(slot);
    }

    /// Whether this cluster's virtual page is currently resident in VRAM.
    #[inline]
    #[must_use]
    pub const fn is_resident(&self) -> bool {
        self.resident_slot() != NON_RESIDENT_SLOT
    }

    /// LOD level of this cluster (`0` = coarsest root, higher = finer detail).
    #[inline]
    #[must_use]
    pub const fn lod_level(&self) -> u32 {
        self.mesh_meta[3]
    }
}

/// Hardware `wgpu` `DrawIndirectArgs` layout (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndirectArgs {
    /// Vertices drawn per visible cluster instance.
    pub vertex_count: u32,
    /// Number of surviving visible resident clusters (atomically incremented on GPU).
    pub instance_count: u32,
    /// First vertex offset.
    pub first_vertex: u32,
    /// First instance offset into `visible_resident_clusters`.
    pub first_instance: u32,
}

impl DrawIndirectArgs {
    /// Create a zeroed-instance indirect draw template.
    #[must_use]
    pub const fn template(vertex_count: u32) -> Self {
        Self {
            vertex_count,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        }
    }
}

/// GPU-emitted virtual page-fault streaming request (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PageFaultRequest {
    /// Virtual page ID requested for streaming into VRAM.
    pub page_id: u32,
    /// Triggering non-resident cluster ID.
    pub cluster_id: u32,
    /// Resident ancestor cluster ID substituted this frame for watertight fallback.
    pub fallback_cluster_id: u32,
    /// Fixed-point priority (`clamp(parent_sse * 1024.0, 0, u32::MAX)`).
    pub priority_sse_fixed: u32,
}

/// Combined indirect draw arguments and atomic pass telemetry counters (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuNaniteCounters {
    /// Hardware `DrawIndirectArgs` driven directly by the compute shader.
    pub draw_indirect: DrawIndirectArgs,
    /// Number of unique virtual pages that faulted this frame.
    pub page_fault_count: u32,
    /// Number of clusters occluded in Pass 1 and queued for Pass 2 re-test.
    pub occluded_count: u32,
    /// Number of visible draws satisfied by resident parent fallback during page faults.
    pub fallback_draw_count: u32,
    /// Reserved padding for 32-byte alignment.
    pub reserved: u32,
}

impl GpuNaniteCounters {
    /// Create a fresh zeroed counter block with `vertex_count` per cluster.
    #[must_use]
    pub const fn new(vertex_count: u32) -> Self {
        Self {
            draw_indirect: DrawIndirectArgs::template(vertex_count),
            page_fault_count: 0,
            occluded_count: 0,
            fallback_draw_count: 0,
            reserved: 0,
        }
    }
}

/// Uniform block for `NANITE_VIRTUAL_STREAM_WGSL` (480 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct NaniteStreamUniforms {
    /// Six normalized camera frustum planes `(nx, ny, nz, d)` with inward-pointing normals.
    pub frustum_planes: [[f32; 4]; 6],
    /// Column-major view-projection matrix (`[0, 1]` right-handed depth).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = camera near plane distance (meters).
    pub camera_pos_near: [f32; 4],
    /// `x` = `proj_scale` (`0.5 * viewport_h * proj_m11`), `y` = `sse_threshold_px`,
    /// `z` = `proj_m00` (`f / aspect`), `w` = `proj_m11` (`f`).
    pub proj_params: [f32; 4],
    /// `x` = `viewport_w`, `y` = `viewport_h`, `z` = `hiz_depth_bias`, `w` = `0.0`.
    pub viewport_hiz: [f32; 4],
    /// `x` = `cluster_count`, `y` = `page_count`, `z` = `pass_index` (`0` or `1`),
    /// `w` = `hiz_mip_count` (`0` disables Hi-Z occlusion).
    pub counts_flags: [u32; 4],
    /// Hi-Z mip descriptors: `[width, height, flat_offset, 0]` for up to 16 mip levels.
    pub hiz_mips: [[u32; 4]; MAX_HIZ_MIPS],
}

impl NaniteStreamUniforms {
    /// Construct uniforms from camera matrices, frustum, viewport size, and optional Hi-Z pyramid.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        frustum: &Frustum,
        view_proj: Mat4,
        projection: Mat4,
        camera_pos: Vec3,
        near_plane: f32,
        viewport_width: u32,
        viewport_height: u32,
        sse_threshold_px: f32,
        cluster_count: u32,
        page_count: u32,
        pass_index: u32,
        hiz: Option<&NaniteHiZPyramid>,
    ) -> Self {
        let mut frustum_planes = [[0.0_f32; 4]; 6];
        for (dst, plane) in frustum_planes.iter_mut().zip(frustum.planes.iter()) {
            *dst = [
                plane.normal.x,
                plane.normal.y,
                plane.normal.z,
                plane.distance,
            ];
        }

        let proj_m00 = projection.x_axis.x.abs().max(1e-4);
        let proj_m11 = projection.y_axis.y.abs().max(1e-4);
        let vp_w = viewport_width.max(1) as f32;
        let vp_h = viewport_height.max(1) as f32;
        let proj_scale = 0.5 * vp_h * proj_m11;

        let (hiz_mip_count, hiz_mips) = match hiz {
            Some(pyramid) => (pyramid.mip_count() as u32, pyramid.mip_descriptors()),
            None => (0, [[0; 4]; MAX_HIZ_MIPS]),
        };

        Self {
            frustum_planes,
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_near: [
                camera_pos.x,
                camera_pos.y,
                camera_pos.z,
                near_plane.max(1e-4),
            ],
            proj_params: [proj_scale, sse_threshold_px.max(1e-4), proj_m00, proj_m11],
            viewport_hiz: [vp_w, vp_h, DEFAULT_HIZ_DEPTH_BIAS, 0.0],
            counts_flags: [cluster_count, page_count, pass_index, hiz_mip_count],
            hiz_mips,
        }
    }

    /// Return a copy configured for Pass 2 with an updated Hi-Z pyramid.
    #[must_use]
    pub fn for_pass2(&self, hiz: Option<&NaniteHiZPyramid>) -> Self {
        let mut next = *self;
        next.counts_flags[2] = 1;
        match hiz {
            Some(pyramid) => {
                next.counts_flags[3] = pyramid.mip_count() as u32;
                next.hiz_mips = pyramid.mip_descriptors();
            }
            None => {
                next.counts_flags[3] = 0;
                next.hiz_mips = [[0; 4]; MAX_HIZ_MIPS];
            }
        }
        next
    }
}

// ============================================================================
// 2. Flat Max-Depth Hi-Z Pyramid
// ============================================================================

/// Conservative max-depth Hi-Z mip pyramid stored as a contiguous `f32` buffer for GPU upload.
///
/// Uses standard `[0, 1]` depth (`0.0` = near, `1.0` = far), downsampling each 2x2 texel
/// footprint with `max` so a cluster is culled only if its nearest point is strictly behind
/// the farthest depth in its screen-space footprint.
#[derive(Clone, Debug)]
pub struct NaniteHiZPyramid {
    data: Vec<f32>,
    mips: Vec<(u32, u32, u32)>,
}

impl NaniteHiZPyramid {
    /// Build a complete conservative max-depth mip chain from a base depth buffer (`width * height`).
    #[must_use]
    pub fn from_depth_buffer(width: u32, height: u32, base_depth: &[f32]) -> Self {
        let w0 = width.max(1);
        let h0 = height.max(1);
        let base_len = (w0 as usize) * (h0 as usize);
        let mut level = vec![1.0_f32; base_len];
        let copy_len = base_len.min(base_depth.len());
        level[..copy_len].copy_from_slice(&base_depth[..copy_len]);

        let mut data = Vec::with_capacity(base_len * 2);
        let mut mips = Vec::with_capacity(MAX_HIZ_MIPS);

        let mut cur_w = w0;
        let mut cur_h = h0;
        while mips.len() < MAX_HIZ_MIPS {
            let offset = data.len() as u32;
            mips.push((cur_w, cur_h, offset));
            data.extend_from_slice(&level);

            if cur_w == 1 && cur_h == 1 {
                break;
            }
            let next_w = (cur_w / 2).max(1);
            let next_h = (cur_h / 2).max(1);
            let mut next_level = vec![0.0_f32; (next_w as usize) * (next_h as usize)];

            for y in 0..next_h {
                for x in 0..next_w {
                    let sx0 = (x * 2).min(cur_w - 1);
                    let sx1 = (x * 2 + 1).min(cur_w - 1);
                    let sy0 = (y * 2).min(cur_h - 1);
                    let sy1 = (y * 2 + 1).min(cur_h - 1);

                    let d00 = level[(sy0 * cur_w + sx0) as usize];
                    let d10 = level[(sy0 * cur_w + sx1) as usize];
                    let d01 = level[(sy1 * cur_w + sx0) as usize];
                    let d11 = level[(sy1 * cur_w + sx1) as usize];
                    next_level[(y * next_w + x) as usize] = d00.max(d10).max(d01).max(d11);
                }
            }

            level = next_level;
            cur_w = next_w;
            cur_h = next_h;
        }

        Self { data, mips }
    }

    /// Build a uniform-depth Hi-Z pyramid (e.g. `1.0` = empty far plane).
    #[must_use]
    pub fn uniform(width: u32, height: u32, depth: f32) -> Self {
        let len = (width.max(1) as usize) * (height.max(1) as usize);
        Self::from_depth_buffer(width, height, &vec![depth; len])
    }

    /// Number of mip levels in this pyramid.
    #[inline]
    #[must_use]
    pub fn mip_count(&self) -> usize {
        self.mips.len()
    }

    /// Contiguous float slice containing all mip levels.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Fixed-size mip descriptor table `[width, height, offset, 0]` for uniform upload.
    #[must_use]
    pub fn mip_descriptors(&self) -> [[u32; 4]; MAX_HIZ_MIPS] {
        let mut out = [[0_u32; 4]; MAX_HIZ_MIPS];
        for (dst, &(w, h, offset)) in out.iter_mut().zip(self.mips.iter()) {
            *dst = [w, h, offset, 0];
        }
        out
    }

    /// Sample a texel `(x, y)` at `mip`, clamping coordinates to mip bounds.
    #[inline]
    #[must_use]
    pub fn sample_texel(&self, mip: u32, x: u32, y: u32) -> f32 {
        let m = (mip as usize).min(self.mips.len().saturating_sub(1));
        let (w, h, offset) = self.mips[m];
        let cx = x.min(w - 1);
        let cy = y.min(h - 1);
        self.data[(offset + cy * w + cx) as usize]
    }
}

// ============================================================================
// 3. Hard-Budget VRAM Resident Pool with O(1) Intrusive LRU Eviction
// ============================================================================

/// Physical VRAM budget configuration backing a multi-gigabyte virtual geometry address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramPoolBudget {
    /// Hard physical VRAM cap in bytes (e.g. `256 MiB`).
    pub max_vram_bytes: u64,
    /// Fixed virtual cluster page size in bytes (e.g. `128 KiB`).
    pub page_size_bytes: u64,
    /// Total virtual geometry working set size served by this pool (e.g. `20 GiB+`).
    pub virtual_geometry_bytes: u64,
}

impl Default for VramPoolBudget {
    fn default() -> Self {
        Self {
            max_vram_bytes: DEFAULT_VRAM_POOL_BUDGET_BYTES,
            page_size_bytes: DEFAULT_VIRTUAL_PAGE_BYTES,
            virtual_geometry_bytes: DEFAULT_VIRTUAL_GEOMETRY_BYTES,
        }
    }
}

impl VramPoolBudget {
    /// Construct a custom VRAM pool budget.
    #[must_use]
    pub const fn new(
        max_vram_bytes: u64,
        page_size_bytes: u64,
        virtual_geometry_bytes: u64,
    ) -> Self {
        Self {
            max_vram_bytes,
            page_size_bytes,
            virtual_geometry_bytes,
        }
    }

    /// Maximum number of resident physical page slots allowed under the hard VRAM cap.
    #[inline]
    #[must_use]
    pub const fn max_resident_slots(&self) -> usize {
        match self.max_vram_bytes.checked_div(self.page_size_bytes) {
            Some(v) => v as usize,
            None => 0,
        }
    }

    /// Total virtual pages addressable in the virtual geometry space.
    #[inline]
    #[must_use]
    pub const fn total_virtual_pages(&self) -> u64 {
        match self
            .virtual_geometry_bytes
            .checked_div(self.page_size_bytes)
        {
            Some(v) => v,
            None => 0,
        }
    }

    /// Ratio of virtual geometry bytes to physical VRAM budget bytes.
    #[inline]
    #[must_use]
    pub fn oversubscription_ratio(&self) -> f64 {
        if self.max_vram_bytes == 0 {
            0.0
        } else {
            (self.virtual_geometry_bytes as f64) / (self.max_vram_bytes as f64)
        }
    }
}

/// Telemetry receipt returned after servicing GPU page-fault requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageStreamReceipt {
    /// Total GPU page-fault requests received.
    pub faults_received: usize,
    /// Number of pages newly streamed into physical VRAM slots.
    pub pages_streamed_in: usize,
    /// Number of LRU pages evicted to stay strictly within the hard VRAM budget.
    pub pages_evicted: usize,
    /// Current physical VRAM usage in bytes after streaming.
    pub used_vram_bytes: u64,
    /// Configured hard physical VRAM cap in bytes.
    pub budget_vram_bytes: u64,
}

const LRU_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct PoolSlot {
    page_id: u32,
    pinned: bool,
    last_frame: u64,
    prev: u32,
    next: u32,
}

impl Default for PoolSlot {
    fn default() -> Self {
        Self {
            page_id: NON_RESIDENT_SLOT,
            pinned: false,
            last_frame: 0,
            prev: LRU_NONE,
            next: LRU_NONE,
        }
    }
}

/// Fixed-budget physical VRAM cluster page pool with **O(1) intrusive LRU eviction**.
///
/// Pinned root pages are kept resident forever (guaranteeing watertight fallback during
/// streaming) and excluded from the evictable LRU chain, so `lru_tail` is always the exact
/// least-recently-used evictable page in O(1) time.
#[derive(Clone, Debug)]
pub struct ResidentClusterPool {
    budget: VramPoolBudget,
    slots: Vec<PoolSlot>,
    free_slots: Vec<u32>,
    page_to_slot: HashMap<u32, u32>,
    lru_head: u32,
    lru_tail: u32,
    occupied_count: usize,
    pinned_count: usize,
    frame_index: u64,
    total_evictions: u64,
    total_stream_ins: u64,
}

impl ResidentClusterPool {
    /// Create a new resident pool strictly capped at `budget.max_vram_bytes`.
    #[must_use]
    pub fn new(budget: VramPoolBudget) -> Self {
        let cap = budget.max_resident_slots();
        let mut free_slots = Vec::with_capacity(cap);
        for slot in (0..cap as u32).rev() {
            free_slots.push(slot);
        }
        Self {
            budget,
            slots: vec![PoolSlot::default(); cap],
            free_slots,
            page_to_slot: HashMap::with_capacity(cap),
            lru_head: LRU_NONE,
            lru_tail: LRU_NONE,
            occupied_count: 0,
            pinned_count: 0,
            frame_index: 0,
            total_evictions: 0,
            total_stream_ins: 0,
        }
    }

    /// Configured VRAM budget.
    #[inline]
    #[must_use]
    pub const fn budget(&self) -> VramPoolBudget {
        self.budget
    }

    /// Current physical VRAM bytes occupied (`<= budget.max_vram_bytes`).
    #[inline]
    #[must_use]
    pub const fn used_vram_bytes(&self) -> u64 {
        (self.occupied_count as u64) * self.budget.page_size_bytes
    }

    /// Number of resident pages currently in VRAM (pinned + evictable).
    #[inline]
    #[must_use]
    pub const fn resident_page_count(&self) -> usize {
        self.occupied_count
    }

    /// Number of pinned root pages permanently resident.
    #[inline]
    #[must_use]
    pub const fn pinned_page_count(&self) -> usize {
        self.pinned_count
    }

    /// Cumulative LRU eviction count.
    #[inline]
    #[must_use]
    pub const fn total_evictions(&self) -> u64 {
        self.total_evictions
    }

    /// Cumulative page stream-in count.
    #[inline]
    #[must_use]
    pub const fn total_stream_ins(&self) -> u64 {
        self.total_stream_ins
    }

    /// Advance the logical frame counter for LRU timestamps.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.saturating_add(1);
    }

    /// Look up the resident slot of `page_id` in O(1), or `None` if paged out.
    #[inline]
    #[must_use]
    pub fn resident_slot(&self, page_id: u32) -> Option<u32> {
        self.page_to_slot.get(&page_id).copied()
    }

    /// Touch a resident page in O(1), promoting it to the MRU head if evictable.
    pub fn touch_page(&mut self, page_id: u32) -> bool {
        let Some(&slot) = self.page_to_slot.get(&page_id) else {
            return false;
        };
        self.slots[slot as usize].last_frame = self.frame_index;
        if !self.slots[slot as usize].pinned {
            self.lru_detach(slot);
            self.lru_push_front(slot);
        }
        true
    }

    /// Pin a root page permanently into VRAM (evicting an unpinned LRU page if full).
    /// Returns `(slot, evicted_page_id)` on success, or `None` if all slots are pinned/zero.
    pub fn pin_root_page(&mut self, page_id: u32) -> Option<(u32, Option<u32>)> {
        if let Some(&slot) = self.page_to_slot.get(&page_id) {
            if !self.slots[slot as usize].pinned {
                self.lru_detach(slot);
                self.slots[slot as usize].pinned = true;
                self.pinned_count += 1;
            }
            self.slots[slot as usize].last_frame = self.frame_index;
            return Some((slot, None));
        }

        let (slot, evicted) = self.acquire_slot()?;
        self.slots[slot as usize] = PoolSlot {
            page_id,
            pinned: true,
            last_frame: self.frame_index,
            prev: LRU_NONE,
            next: LRU_NONE,
        };
        self.page_to_slot.insert(page_id, slot);
        self.occupied_count += 1;
        self.pinned_count += 1;
        self.total_stream_ins += 1;
        Some((slot, evicted))
    }

    /// Stream an evictable virtual page into VRAM in O(1), evicting the LRU tail if at budget.
    /// Returns `(slot, evicted_page_id)` on success, or `None` if no evictable/free slot exists.
    pub fn stream_in_page(&mut self, page_id: u32) -> Option<(u32, Option<u32>)> {
        if let Some(&slot) = self.page_to_slot.get(&page_id) {
            self.touch_page(page_id);
            return Some((slot, None));
        }

        let (slot, evicted) = self.acquire_slot()?;
        self.slots[slot as usize] = PoolSlot {
            page_id,
            pinned: false,
            last_frame: self.frame_index,
            prev: LRU_NONE,
            next: LRU_NONE,
        };
        self.page_to_slot.insert(page_id, slot);
        self.lru_push_front(slot);
        self.occupied_count += 1;
        self.total_stream_ins += 1;
        Some((slot, evicted))
    }

    /// Service a batch of GPU [`PageFaultRequest`]s (sorted highest-priority SSE first),
    /// updating `resident_slot` on affected clusters for both streamed-in and evicted pages.
    pub fn service_page_faults(
        &mut self,
        faults: &[PageFaultRequest],
        clusters: &mut [GpuVirtualCluster],
        page_clusters: &[Vec<u32>],
        max_pages_per_frame: usize,
    ) -> PageStreamReceipt {
        let mut sorted = faults.to_vec();
        sorted.sort_unstable_by(|a, b| {
            b.priority_sse_fixed
                .cmp(&a.priority_sse_fixed)
                .then_with(|| a.page_id.cmp(&b.page_id))
        });

        let mut pages_streamed_in = 0usize;
        let mut pages_evicted = 0usize;

        for req in sorted.into_iter().take(max_pages_per_frame) {
            let was_resident = self.page_to_slot.contains_key(&req.page_id);
            if let Some((slot, evicted_page)) = self.stream_in_page(req.page_id) {
                if let Some(evicted_pid) = evicted_page {
                    pages_evicted += 1;
                    if let Some(evicted_list) = page_clusters.get(evicted_pid as usize) {
                        for &cid in evicted_list {
                            if let Some(c) = clusters.get_mut(cid as usize) {
                                c.set_resident_slot(NON_RESIDENT_SLOT);
                            }
                        }
                    }
                }
                if !was_resident {
                    pages_streamed_in += 1;
                }
                if let Some(new_list) = page_clusters.get(req.page_id as usize) {
                    for &cid in new_list {
                        if let Some(c) = clusters.get_mut(cid as usize) {
                            c.set_resident_slot(slot);
                        }
                    }
                }
            }
        }

        debug_assert!(
            self.used_vram_bytes() <= self.budget.max_vram_bytes,
            "hard VRAM pool budget invariant violated"
        );

        PageStreamReceipt {
            faults_received: faults.len(),
            pages_streamed_in,
            pages_evicted,
            used_vram_bytes: self.used_vram_bytes(),
            budget_vram_bytes: self.budget.max_vram_bytes,
        }
    }

    /// Evict one page immediately, freeing its slot for reuse (no payload bytes live here — the
    /// host page manager in [`crate::nanite_cluster_pages`] drops the bytes before calling this).
    ///
    /// Returns `false` when the page is not resident or is a pinned root page.
    pub fn evict_page(&mut self, page_id: u32) -> bool {
        let Some(&slot) = self.page_to_slot.get(&page_id) else {
            return false;
        };
        if self.slots[slot as usize].pinned {
            return false;
        }
        self.lru_detach(slot);
        self.page_to_slot.remove(&page_id);
        self.slots[slot as usize] = PoolSlot::default();
        self.occupied_count = self.occupied_count.saturating_sub(1);
        self.total_evictions += 1;
        self.free_slots.push(slot);
        true
    }

    /// Return the current LRU-ordered list of evictable page IDs (MRU head -> LRU tail).
    #[must_use]
    pub fn evictable_lru_order(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = self.lru_head;
        while cur != LRU_NONE {
            let s = self.slots[cur as usize];
            out.push(s.page_id);
            cur = s.next;
        }
        out
    }

    fn acquire_slot(&mut self) -> Option<(u32, Option<u32>)> {
        if let Some(free) = self.free_slots.pop() {
            return Some((free, None));
        }
        // O(1) eviction from the LRU tail (pinned pages are never in the LRU chain).
        let victim = self.lru_tail;
        if victim == LRU_NONE {
            return None;
        }
        self.lru_detach(victim);
        let evicted_page = self.slots[victim as usize].page_id;
        self.page_to_slot.remove(&evicted_page);
        self.slots[victim as usize] = PoolSlot::default();
        self.occupied_count = self.occupied_count.saturating_sub(1);
        self.total_evictions += 1;
        Some((victim, Some(evicted_page)))
    }

    fn lru_push_front(&mut self, slot: u32) {
        let old_head = self.lru_head;
        self.slots[slot as usize].prev = LRU_NONE;
        self.slots[slot as usize].next = old_head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize].prev = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
    }

    fn lru_detach(&mut self, slot: u32) {
        let prev = self.slots[slot as usize].prev;
        let next = self.slots[slot as usize].next;
        if prev != LRU_NONE {
            self.slots[prev as usize].next = next;
        } else if self.lru_head == slot {
            self.lru_head = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].prev = prev;
        } else if self.lru_tail == slot {
            self.lru_tail = prev;
        }
        self.slots[slot as usize].prev = LRU_NONE;
        self.slots[slot as usize].next = LRU_NONE;
    }
}

// ============================================================================
// 4. WGSL Compute Shader (2-Pass Hi-Z + SSE < 1.0 px DAG Cut + Page Faults)
// ============================================================================

/// Hardware `wgpu 30` WGSL compute shader for 2-Pass Hi-Z Occlusion, Watertight `SSE < 1.0 px`
/// DAG Cut Selection, Atomic Resident Compaction, and Seamless Parent Fallback on Page Fault.
pub const NANITE_VIRTUAL_STREAM_WGSL: &str = r#"
const NON_RESIDENT_SLOT: u32 = 0xFFFFFFFFu;
const NO_PARENT_CLUSTER: u32 = 0xFFFFFFFFu;
const MAX_DAG_DEPTH: u32 = 16u;

struct GpuVirtualCluster {
    bounds_sphere: vec4<f32>,
    parent_bounds: vec4<f32>,
    self_error_m: f32,
    parent_error_m: f32,
    page_id: u32,
    resident_slot: u32,
    mesh_meta: vec4<u32>,
};

struct GpuDrawIndirectAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct GpuNaniteCounters {
    draw_indirect: GpuDrawIndirectAtomic,
    page_fault_count: atomic<u32>,
    occluded_count: atomic<u32>,
    fallback_draw_count: atomic<u32>,
    reserved: u32,
};

struct PageFaultRequest {
    page_id: u32,
    cluster_id: u32,
    fallback_cluster_id: u32,
    priority_sse_fixed: u32,
};

struct NaniteStreamUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    proj_params: vec4<f32>,
    viewport_hiz: vec4<f32>,
    counts_flags: vec4<u32>,
    hiz_mips: array<vec4<u32>, 16>,
};

@group(0) @binding(0) var<uniform> u: NaniteStreamUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuVirtualCluster>;
@group(0) @binding(2) var<storage, read> cluster_parents: array<u32>;
@group(0) @binding(3) var<storage, read> hiz_buffer: array<f32>;
@group(0) @binding(4) var<storage, read_write> counters: GpuNaniteCounters;
@group(0) @binding(5) var<storage, read_write> visible_resident_clusters: array<u32>;
@group(0) @binding(6) var<storage, read_write> page_faults: array<PageFaultRequest>;
@group(0) @binding(7) var<storage, read_write> occluded_candidates: array<u32>;
@group(0) @binding(8) var<storage, read_write> dedup_flags: array<atomic<u32>>;

fn ceil_log2_u32(v: u32) -> u32 {
    if (v <= 1u) {
        return 0u;
    }
    return 32u - countLeadingZeros(v - 1u);
}

fn sphere_in_frustum(sphere: vec4<f32>) -> bool {
    let center = sphere.xyz;
    let radius = max(sphere.w, 0.0);
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u.frustum_planes[i];
        let signed_dist = dot(p.xyz, center) + p.w;
        if (signed_dist < -radius) {
            return false;
        }
    }
    return true;
}

fn eval_sse(sphere: vec4<f32>, error_m: f32) -> f32 {
    if (error_m <= 0.0) {
        return 0.0;
    }
    let cam_pos = u.camera_pos_near.xyz;
    let near_p = u.camera_pos_near.w;
    let d_center = length(sphere.xyz - cam_pos);
    let dist = max(d_center - max(sphere.w, 0.0), near_p);
    return (error_m * u.proj_params.x) / dist;
}

fn sample_hiz_texel(mip: u32, x: u32, y: u32) -> f32 {
    let desc = u.hiz_mips[mip];
    let w = max(desc.x, 1u);
    let h = max(desc.y, 1u);
    let cx = min(x, w - 1u);
    let cy = min(y, h - 1u);
    return hiz_buffer[desc.z + cy * w + cx];
}

fn is_hiz_occluded(sphere: vec4<f32>) -> bool {
    let mip_count = u.counts_flags.w;
    if (mip_count == 0u) {
        return false;
    }
    let cam_pos = u.camera_pos_near.xyz;
    let near_p = u.camera_pos_near.w;
    let center = sphere.xyz;
    let radius = max(sphere.w, 0.0);

    let to_center = center - cam_pos;
    let d_center = length(to_center);
    if (d_center <= radius + near_p) {
        return false;
    }

    let clip_center = u.view_proj * vec4<f32>(center, 1.0);
    if (clip_center.w <= 1e-5) {
        return false;
    }

    let near_point = center - (to_center / d_center) * radius;
    let clip_near = u.view_proj * vec4<f32>(near_point, 1.0);
    if (clip_near.w <= 1e-5) {
        return false;
    }
    let sphere_min_z = clamp(clip_near.z / clip_near.w, 0.0, 1.0);

    let ndc_x = clip_center.x / clip_center.w;
    let ndc_y = clip_center.y / clip_center.w;
    let denom = max(d_center - radius, near_p);
    let r_ndc_x = (radius * u.proj_params.z) / denom;
    let r_ndc_y = (radius * u.proj_params.w) / denom;

    let u0 = clamp((ndc_x - r_ndc_x) * 0.5 + 0.5, 0.0, 1.0);
    let u1 = clamp((ndc_x + r_ndc_x) * 0.5 + 0.5, 0.0, 1.0);
    let v0 = clamp(0.5 - (ndc_y + r_ndc_y) * 0.5, 0.0, 1.0);
    let v1 = clamp(0.5 - (ndc_y - r_ndc_y) * 0.5, 0.0, 1.0);

    let base_w = f32(max(u.hiz_mips[0].x, 1u));
    let base_h = f32(max(u.hiz_mips[0].y, 1u));
    let rect_w_px = max((u1 - u0) * base_w, 1.0);
    let rect_h_px = max((v1 - v0) * base_h, 1.0);
    let extent = u32(ceil(max(rect_w_px, rect_h_px)));
    let mip = min(ceil_log2_u32(extent), mip_count - 1u);

    let desc = u.hiz_mips[mip];
    let mw = f32(max(desc.x, 1u));
    let mh = f32(max(desc.y, 1u));
    let tx0 = u32(clamp(floor(u0 * mw), 0.0, mw - 1.0));
    let tx1 = u32(clamp(floor(u1 * mw), 0.0, mw - 1.0));
    let ty0 = u32(clamp(floor(v0 * mh), 0.0, mh - 1.0));
    let ty1 = u32(clamp(floor(v1 * mh), 0.0, mh - 1.0));

    let d00 = sample_hiz_texel(mip, tx0, ty0);
    let d10 = sample_hiz_texel(mip, tx1, ty0);
    let d01 = sample_hiz_texel(mip, tx0, ty1);
    let d11 = sample_hiz_texel(mip, tx1, ty1);
    let hiz_max = max(max(d00, d10), max(d01, d11));

    return sphere_min_z > (hiz_max + u.viewport_hiz.z);
}

fn emit_visible_or_fault(cid: u32, parent_sse: f32) {
    let cluster_count = u.counts_flags.x;
    let page_count = u.counts_flags.y;
    let c = clusters[cid];

    if (c.resident_slot != NON_RESIDENT_SLOT) {
        if (atomicExchange(&dedup_flags[cid], 1u) == 0u) {
            let dst = atomicAdd(&counters.draw_indirect.instance_count, 1u);
            visible_resident_clusters[dst] = cid;
        }
        return;
    }

    // Non-resident cluster: walk up to nearest resident ancestor for watertight fallback.
    var fallback = cluster_parents[cid];
    var steps: u32 = 0u;
    loop {
        if (fallback == NO_PARENT_CLUSTER || fallback >= cluster_count || steps >= MAX_DAG_DEPTH) {
            fallback = NO_PARENT_CLUSTER;
            break;
        }
        if (clusters[fallback].resident_slot != NON_RESIDENT_SLOT) {
            break;
        }
        fallback = cluster_parents[fallback];
        steps = steps + 1u;
    }

    // Deduplicate page-fault requests per virtual page.
    let pid = c.page_id;
    if (pid < page_count) {
        if (atomicExchange(&dedup_flags[cluster_count + pid], 1u) == 0u) {
            let f_idx = atomicAdd(&counters.page_fault_count, 1u);
            let prio = u32(clamp(parent_sse * 1024.0, 0.0, 4294967040.0));
            page_faults[f_idx] = PageFaultRequest(pid, cid, fallback, prio);
        }
    }

    // Emit resident parent fallback exactly once (watertight zero-hole geometry).
    if (fallback != NO_PARENT_CLUSTER) {
        if (atomicExchange(&dedup_flags[fallback], 1u) == 0u) {
            let dst = atomicAdd(&counters.draw_indirect.instance_count, 1u);
            visible_resident_clusters[dst] = fallback;
            atomicAdd(&counters.fallback_draw_count, 1u);
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_nanite_virtual_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cluster_count = u.counts_flags.x;
    let pass_index = u.counts_flags.z;

    if (pass_index == 0u) {
        let cid = gid.x;
        if (cid >= cluster_count) {
            return;
        }
        let c = clusters[cid];

        if (!sphere_in_frustum(c.bounds_sphere)) {
            return;
        }

        let sse_thresh = u.proj_params.y;
        let self_sse = eval_sse(c.bounds_sphere, c.self_error_m);
        let parent_sse = eval_sse(c.parent_bounds, c.parent_error_m);
        if (!(self_sse < sse_thresh && parent_sse >= sse_thresh)) {
            return;
        }

        if (is_hiz_occluded(c.bounds_sphere)) {
            let occ_idx = atomicAdd(&counters.occluded_count, 1u);
            occluded_candidates[occ_idx] = cid;
            return;
        }

        emit_visible_or_fault(cid, parent_sse);
    } else {
        let cand_count = atomicLoad(&counters.occluded_count);
        if (gid.x >= cand_count) {
            return;
        }
        let cid = occluded_candidates[gid.x];
        if (cid >= cluster_count) {
            return;
        }
        let c = clusters[cid];

        if (is_hiz_occluded(c.bounds_sphere)) {
            return;
        }

        let parent_sse = eval_sse(c.parent_bounds, c.parent_error_m);
        emit_visible_or_fault(cid, parent_sse);
    }
}
"#;

// ============================================================================
// 5. CPU Reference Implementation (Bit-Exact Mirror of WGSL)
// ============================================================================

/// Result of a complete 2-pass Hi-Z Nanite virtual cluster cull.
#[derive(Clone, Debug)]
pub struct NaniteTwoPassResult {
    /// Final hardware indirect draw arguments and atomic telemetry counters.
    pub counters: GpuNaniteCounters,
    /// Compacted visible resident cluster IDs (including resident parent fallbacks).
    pub visible_resident_clusters: Vec<u32>,
    /// Unique GPU page-fault requests emitted for non-resident selected clusters.
    pub page_faults: Vec<PageFaultRequest>,
    /// Cluster IDs occluded in Pass 1 and re-tested in Pass 2.
    pub pass1_occluded_candidates: Vec<u32>,
    /// Measured GPU dispatch duration in milliseconds (`0.0` for CPU reference).
    pub gpu_elapsed_ms: f64,
}

#[inline]
fn ceil_log2_u32(v: u32) -> u32 {
    if v <= 1 {
        0
    } else {
        32 - (v - 1).leading_zeros()
    }
}

#[inline]
fn sphere_in_frustum_cpu(sphere: [f32; 4], uniforms: &NaniteStreamUniforms) -> bool {
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let radius = sphere[3].max(0.0);
    for p in &uniforms.frustum_planes {
        let signed_dist = Vec3::new(p[0], p[1], p[2]).dot(center) + p[3];
        if signed_dist < -radius {
            return false;
        }
    }
    true
}

/// Evaluate Screen-Space Error `SSE = (error * proj_scale) / dist` in pixels.
#[inline]
#[must_use]
pub fn eval_cluster_sse_cpu(
    sphere: [f32; 4],
    error_m: f32,
    uniforms: &NaniteStreamUniforms,
) -> f32 {
    if error_m <= 0.0 {
        return 0.0;
    }
    let cam = Vec3::new(
        uniforms.camera_pos_near[0],
        uniforms.camera_pos_near[1],
        uniforms.camera_pos_near[2],
    );
    let near_p = uniforms.camera_pos_near[3];
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let d_center = (center - cam).length();
    let dist = (d_center - sphere[3].max(0.0)).max(near_p);
    (error_m * uniforms.proj_params[0]) / dist
}

#[inline]
fn is_hiz_occluded_cpu(
    sphere: [f32; 4],
    uniforms: &NaniteStreamUniforms,
    hiz: Option<&NaniteHiZPyramid>,
) -> bool {
    let mip_count = uniforms.counts_flags[3];
    let Some(pyramid) = hiz else {
        return false;
    };
    if mip_count == 0 {
        return false;
    }

    let cam = Vec3::new(
        uniforms.camera_pos_near[0],
        uniforms.camera_pos_near[1],
        uniforms.camera_pos_near[2],
    );
    let near_p = uniforms.camera_pos_near[3];
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let radius = sphere[3].max(0.0);

    let to_center = center - cam;
    let d_center = to_center.length();
    if d_center <= radius + near_p {
        return false;
    }

    let vp = Mat4::from_cols_array_2d(&uniforms.view_proj);
    let clip_center = vp * Vec4::new(center.x, center.y, center.z, 1.0);
    if clip_center.w <= 1e-5 {
        return false;
    }

    let near_point = center - (to_center / d_center) * radius;
    let clip_near = vp * Vec4::new(near_point.x, near_point.y, near_point.z, 1.0);
    if clip_near.w <= 1e-5 {
        return false;
    }
    let sphere_min_z = (clip_near.z / clip_near.w).clamp(0.0, 1.0);

    let ndc_x = clip_center.x / clip_center.w;
    let ndc_y = clip_center.y / clip_center.w;
    let denom = (d_center - radius).max(near_p);
    let r_ndc_x = (radius * uniforms.proj_params[2]) / denom;
    let r_ndc_y = (radius * uniforms.proj_params[3]) / denom;

    let u0 = ((ndc_x - r_ndc_x) * 0.5 + 0.5).clamp(0.0, 1.0);
    let u1 = ((ndc_x + r_ndc_x) * 0.5 + 0.5).clamp(0.0, 1.0);
    let v0 = (0.5 - (ndc_y + r_ndc_y) * 0.5).clamp(0.0, 1.0);
    let v1 = (0.5 - (ndc_y - r_ndc_y) * 0.5).clamp(0.0, 1.0);

    let base_w = uniforms.hiz_mips[0][0].max(1) as f32;
    let base_h = uniforms.hiz_mips[0][1].max(1) as f32;
    let rect_w_px = ((u1 - u0) * base_w).max(1.0);
    let rect_h_px = ((v1 - v0) * base_h).max(1.0);
    let extent = rect_w_px.max(rect_h_px).ceil() as u32;
    let mip = ceil_log2_u32(extent).min(mip_count - 1);

    let desc = uniforms.hiz_mips[mip as usize];
    let mw = desc[0].max(1) as f32;
    let mh = desc[1].max(1) as f32;
    let tx0 = (u0 * mw).floor().clamp(0.0, mw - 1.0) as u32;
    let tx1 = (u1 * mw).floor().clamp(0.0, mw - 1.0) as u32;
    let ty0 = (v0 * mh).floor().clamp(0.0, mh - 1.0) as u32;
    let ty1 = (v1 * mh).floor().clamp(0.0, mh - 1.0) as u32;

    let d00 = pyramid.sample_texel(mip, tx0, ty0);
    let d10 = pyramid.sample_texel(mip, tx1, ty0);
    let d01 = pyramid.sample_texel(mip, tx0, ty1);
    let d11 = pyramid.sample_texel(mip, tx1, ty1);
    let hiz_max = d00.max(d10).max(d01).max(d11);

    sphere_min_z > (hiz_max + uniforms.viewport_hiz[2])
}

/// CPU reference implementation of the 2-pass Hi-Z + SSE DAG cut + page-fault pipeline.
#[must_use]
pub fn cull_nanite_two_pass_cpu(
    clusters: &[GpuVirtualCluster],
    cluster_parents: &[u32],
    pass1_uniforms: &NaniteStreamUniforms,
    pass1_hiz: Option<&NaniteHiZPyramid>,
    pass2_hiz: Option<&NaniteHiZPyramid>,
    vertex_count_per_cluster: u32,
) -> NaniteTwoPassResult {
    let cluster_count = (pass1_uniforms.counts_flags[0] as usize).min(clusters.len());
    let page_count = pass1_uniforms.counts_flags[1] as usize;

    let mut counters = GpuNaniteCounters::new(vertex_count_per_cluster);
    let mut visible_resident_clusters = Vec::new();
    let mut page_faults = Vec::new();
    let mut pass1_occluded_candidates = Vec::new();
    let mut emitted_cluster = vec![false; cluster_count];
    let mut emitted_page = vec![false; page_count];

    let mut emit_visible_or_fault = |cid: u32, parent_sse: f32| {
        let c = clusters[cid as usize];
        if c.is_resident() {
            if !emitted_cluster[cid as usize] {
                emitted_cluster[cid as usize] = true;
                visible_resident_clusters.push(cid);
                counters.draw_indirect.instance_count += 1;
            }
            return;
        }

        let mut fallback = cluster_parents
            .get(cid as usize)
            .copied()
            .unwrap_or(NO_PARENT_CLUSTER);
        let mut steps = 0u32;
        loop {
            if fallback == NO_PARENT_CLUSTER
                || (fallback as usize) >= cluster_count
                || steps >= MAX_DAG_DEPTH
            {
                fallback = NO_PARENT_CLUSTER;
                break;
            }
            if clusters[fallback as usize].is_resident() {
                break;
            }
            fallback = cluster_parents
                .get(fallback as usize)
                .copied()
                .unwrap_or(NO_PARENT_CLUSTER);
            steps += 1;
        }

        let pid = c.page_id();
        if (pid as usize) < page_count && !emitted_page[pid as usize] {
            emitted_page[pid as usize] = true;
            let prio = (parent_sse * 1024.0).clamp(0.0, 4_294_967_040.0) as u32;
            page_faults.push(PageFaultRequest {
                page_id: pid,
                cluster_id: cid,
                fallback_cluster_id: fallback,
                priority_sse_fixed: prio,
            });
            counters.page_fault_count += 1;
        }

        if fallback != NO_PARENT_CLUSTER && !emitted_cluster[fallback as usize] {
            emitted_cluster[fallback as usize] = true;
            visible_resident_clusters.push(fallback);
            counters.draw_indirect.instance_count += 1;
            counters.fallback_draw_count += 1;
        }
    };

    // Pass 1: Frustum + SSE DAG cut + previous-frame Hi-Z occlusion.
    let sse_thresh = pass1_uniforms.proj_params[1];
    for (cid, &c) in clusters.iter().enumerate().take(cluster_count) {
        if !sphere_in_frustum_cpu(c.bounds_sphere, pass1_uniforms) {
            continue;
        }
        let self_sse = eval_cluster_sse_cpu(c.bounds_sphere, c.self_error_m(), pass1_uniforms);
        let parent_sse = eval_cluster_sse_cpu(c.parent_bounds, c.parent_error_m(), pass1_uniforms);
        if !(self_sse < sse_thresh && parent_sse >= sse_thresh) {
            continue;
        }
        if is_hiz_occluded_cpu(c.bounds_sphere, pass1_uniforms, pass1_hiz) {
            pass1_occluded_candidates.push(cid as u32);
            counters.occluded_count += 1;
            continue;
        }
        emit_visible_or_fault(cid as u32, parent_sse);
    }

    // Pass 2: Re-test occluded candidates against current-frame Hi-Z pyramid.
    let pass2_uniforms = pass1_uniforms.for_pass2(pass2_hiz);
    for &cid in &pass1_occluded_candidates {
        let c = clusters[cid as usize];
        if is_hiz_occluded_cpu(c.bounds_sphere, &pass2_uniforms, pass2_hiz) {
            continue;
        }
        let parent_sse = eval_cluster_sse_cpu(c.parent_bounds, c.parent_error_m(), &pass2_uniforms);
        emit_visible_or_fault(cid, parent_sse);
    }

    NaniteTwoPassResult {
        counters,
        visible_resident_clusters,
        page_faults,
        pass1_occluded_candidates,
        gpu_elapsed_ms: 0.0,
    }
}

// ============================================================================
// 6. Live Hardware `wgpu 30` GPU Dispatcher
// ============================================================================

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv().map_err(|_| {
        RenderHardwareError::Execution("Nanite GPU readback channel closed".into())
    })??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("Nanite GPU map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Reusable hardware `wgpu 30` GPU Nanite 2-pass Hi-Z + SSE DAG cut + page-fault dispatcher.
#[derive(Debug)]
pub struct GpuNaniteVirtualStreamer {
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    cluster_buffer: wgpu::Buffer,
    hiz_buffer: wgpu::Buffer,
    counters_buffer: wgpu::Buffer,
    visible_buffer: wgpu::Buffer,
    page_fault_buffer: wgpu::Buffer,
    occluded_buffer: wgpu::Buffer,
    dedup_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    cluster_capacity: u32,
    page_capacity: u32,
    hiz_capacity_floats: usize,
}

impl GpuNaniteVirtualStreamer {
    /// Allocate GPU storage buffers and compile `cs_nanite_virtual_cull`.
    pub fn new(
        device: &wgpu::Device,
        clusters: &[GpuVirtualCluster],
        cluster_parents: &[u32],
        page_count: u32,
        hiz_capacity_floats: usize,
        initial_uniforms: &NaniteStreamUniforms,
    ) -> Result<Self, RenderHardwareError> {
        let cluster_capacity = (clusters.len() as u32).max(1);
        let page_capacity = page_count.max(1);
        let hiz_cap = hiz_capacity_floats.max(1);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_virtual_stream_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_VIRTUAL_STREAM_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_virtual_stream_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_virtual_stream_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_nanite_virtual_cull"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_nanite_virtual_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_stream_uniforms"),
            contents: bytemuck::bytes_of(initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_cluster = [GpuVirtualCluster::zeroed()];
        let cluster_slice = if clusters.is_empty() {
            &dummy_cluster[..]
        } else {
            clusters
        };
        let cluster_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_virtual_clusters"),
            contents: bytemuck::cast_slice(cluster_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let mut parents_padded = vec![NO_PARENT_CLUSTER; cluster_capacity as usize];
        let copy_p = cluster_parents.len().min(parents_padded.len());
        parents_padded[..copy_p].copy_from_slice(&cluster_parents[..copy_p]);
        let parents_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_cluster_parents"),
            contents: bytemuck::cast_slice(&parents_padded),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let hiz_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hiz_pyramid"),
            size: (hiz_cap * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let counters_init = GpuNaniteCounters::new(DEFAULT_CLUSTER_VERTEX_COUNT);
        let counters_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_counters_indirect"),
            contents: bytemuck::bytes_of(&counters_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let visible_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_visible_resident_clusters"),
            size: (cluster_capacity as u64) * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let page_fault_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_page_fault_requests"),
            size: (page_capacity as u64) * std::mem::size_of::<PageFaultRequest>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let occluded_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_pass1_occluded_candidates"),
            size: (cluster_capacity as u64) * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let dedup_len = (cluster_capacity as u64) + (page_capacity as u64);
        let dedup_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_dedup_flags"),
            size: dedup_len * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_virtual_stream_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cluster_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parents_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hiz_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counters_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: visible_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: page_fault_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: occluded_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: dedup_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            pipeline,
            uniform_buffer,
            cluster_buffer,
            hiz_buffer,
            counters_buffer,
            visible_buffer,
            page_fault_buffer,
            occluded_buffer,
            dedup_buffer,
            bind_group,
            cluster_capacity,
            page_capacity,
            hiz_capacity_floats: hiz_cap,
        })
    }

    /// Upload updated cluster residency slots after streaming pages in/out.
    pub fn update_clusters(&self, queue: &wgpu::Queue, clusters: &[GpuVirtualCluster]) {
        let count = clusters.len().min(self.cluster_capacity as usize);
        if count > 0 {
            queue.write_buffer(
                &self.cluster_buffer,
                0,
                bytemuck::cast_slice(&clusters[..count]),
            );
        }
    }

    /// Execute both Pass 1 (previous-frame Hi-Z) and Pass 2 (current-frame Hi-Z) on live GPU,
    /// returning compacted visible resident clusters, deduplicated page faults, and timing in `ms`.
    pub fn dispatch_two_pass_and_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass1_uniforms: &NaniteStreamUniforms,
        pass1_hiz: Option<&NaniteHiZPyramid>,
        pass2_hiz: Option<&NaniteHiZPyramid>,
        vertex_count_per_cluster: u32,
    ) -> Result<NaniteTwoPassResult, RenderHardwareError> {
        let mut p1_u = *pass1_uniforms;
        p1_u.counts_flags[0] = p1_u.counts_flags[0].min(self.cluster_capacity);
        p1_u.counts_flags[1] = p1_u.counts_flags[1].min(self.page_capacity);
        p1_u.counts_flags[2] = 0;

        let counters_reset = GpuNaniteCounters::new(vertex_count_per_cluster);
        let dedup_zeros = vec![0u32; (self.cluster_capacity + self.page_capacity) as usize];

        queue.write_buffer(
            &self.counters_buffer,
            0,
            bytemuck::bytes_of(&counters_reset),
        );
        queue.write_buffer(&self.dedup_buffer, 0, bytemuck::cast_slice(&dedup_zeros));
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&p1_u));
        if let Some(hiz) = pass1_hiz {
            let n = hiz.as_slice().len().min(self.hiz_capacity_floats);
            queue.write_buffer(
                &self.hiz_buffer,
                0,
                bytemuck::cast_slice(&hiz.as_slice()[..n]),
            );
        }

        let cluster_count = p1_u.counts_flags[0];
        let workgroups = cluster_count.div_ceil(NANITE_WORKGROUP_SIZE);

        let gpu_start = Instant::now();

        // Pass 1 submission.
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_pass1_encoder"),
        });
        if workgroups > 0 {
            let mut pass = enc1.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_pass1_cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        queue.submit(Some(enc1.finish()));

        // Pass 2 submission (update uniforms + current-frame Hi-Z pyramid).
        let mut p2_u = p1_u.for_pass2(pass2_hiz);
        p2_u.counts_flags[0] = cluster_count;
        p2_u.counts_flags[1] = p1_u.counts_flags[1];
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&p2_u));
        if let Some(hiz) = pass2_hiz {
            let n = hiz.as_slice().len().min(self.hiz_capacity_floats);
            queue.write_buffer(
                &self.hiz_buffer,
                0,
                bytemuck::cast_slice(&hiz.as_slice()[..n]),
            );
        }

        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_pass2_encoder"),
        });
        if workgroups > 0 {
            let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_pass2_cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        queue.submit(Some(enc2.finish()));
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let gpu_elapsed_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        // Read back counters first, then exact active ranges of visible/fault/occluded buffers.
        let counters_bytes = std::mem::size_of::<GpuNaniteCounters>();
        let counters_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_counters_staging"),
            size: counters_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_bytes = self.visible_buffer.size() as usize;
        let visible_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_visible_staging"),
            size: visible_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fault_bytes = self.page_fault_buffer.size() as usize;
        let fault_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_fault_staging"),
            size: fault_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occ_bytes = self.occluded_buffer.size() as usize;
        let occ_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_occluded_staging"),
            size: occ_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_readback_copy"),
        });
        copy_enc.copy_buffer_to_buffer(
            &self.counters_buffer,
            0,
            &counters_staging,
            0,
            counters_bytes as u64,
        );
        copy_enc.copy_buffer_to_buffer(
            &self.visible_buffer,
            0,
            &visible_staging,
            0,
            visible_bytes as u64,
        );
        copy_enc.copy_buffer_to_buffer(
            &self.page_fault_buffer,
            0,
            &fault_staging,
            0,
            fault_bytes as u64,
        );
        copy_enc.copy_buffer_to_buffer(&self.occluded_buffer, 0, &occ_staging, 0, occ_bytes as u64);
        queue.submit(Some(copy_enc.finish()));

        let counters_raw = read_mapped_bytes(device, &counters_staging, counters_bytes)?;
        let counters = *bytemuck::from_bytes::<GpuNaniteCounters>(&counters_raw);

        let vis_count =
            (counters.draw_indirect.instance_count as usize).min(self.cluster_capacity as usize);
        let vis_raw = read_mapped_bytes(device, &visible_staging, visible_bytes)?;
        let visible_resident_clusters =
            bytemuck::cast_slice::<u8, u32>(&vis_raw)[..vis_count].to_vec();

        let fault_count = (counters.page_fault_count as usize).min(self.page_capacity as usize);
        let fault_raw = read_mapped_bytes(device, &fault_staging, fault_bytes)?;
        let page_faults =
            bytemuck::cast_slice::<u8, PageFaultRequest>(&fault_raw)[..fault_count].to_vec();

        let occ_count = (counters.occluded_count as usize).min(self.cluster_capacity as usize);
        let occ_raw = read_mapped_bytes(device, &occ_staging, occ_bytes)?;
        let pass1_occluded_candidates =
            bytemuck::cast_slice::<u8, u32>(&occ_raw)[..occ_count].to_vec();

        Ok(NaniteTwoPassResult {
            counters,
            visible_resident_clusters,
            page_faults,
            pass1_occluded_candidates,
            gpu_elapsed_ms,
        })
    }
}

/// Convenience entry point: upload clusters & run 2-pass Hi-Z Nanite culling on live hardware GPU.
#[allow(clippy::too_many_arguments)]
pub fn cull_nanite_two_pass_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clusters: &[GpuVirtualCluster],
    cluster_parents: &[u32],
    page_count: u32,
    pass1_uniforms: &NaniteStreamUniforms,
    pass1_hiz: Option<&NaniteHiZPyramid>,
    pass2_hiz: Option<&NaniteHiZPyramid>,
    vertex_count_per_cluster: u32,
) -> Result<NaniteTwoPassResult, RenderHardwareError> {
    let hiz_cap = pass1_hiz
        .map_or(1, |h| h.as_slice().len())
        .max(pass2_hiz.map_or(1, |h| h.as_slice().len()));
    let streamer = GpuNaniteVirtualStreamer::new(
        device,
        clusters,
        cluster_parents,
        page_count,
        hiz_cap,
        pass1_uniforms,
    )?;
    streamer.dispatch_two_pass_and_readback(
        device,
        queue,
        pass1_uniforms,
        pass1_hiz,
        pass2_hiz,
        vertex_count_per_cluster,
    )
}

// ============================================================================
// 7. Deterministic Hierarchical Virtual Cluster DAG Scene Builder
// ============================================================================

/// Built virtual cluster DAG scene ready for GPU culling and streaming pool tests.
#[derive(Clone, Debug)]
pub struct VirtualClusterDagScene {
    /// All virtual clusters (`tree_count * 64`).
    pub clusters: Vec<GpuVirtualCluster>,
    /// Parent cluster index for each cluster (`NO_PARENT_CLUSTER` for roots).
    pub cluster_parents: Vec<u32>,
    /// Mapping from `page_id` to the list of cluster indices residing in that page.
    pub page_clusters: Vec<Vec<u32>>,
    /// Root page IDs that should be pinned permanently in [`ResidentClusterPool`].
    pub root_page_ids: Vec<u32>,
}

/// Build a deterministic 4-level watertight cluster DAG (`1 -> 3 -> 12 -> 48 = 64` clusters/tree).
///
/// For `tree_count = 512`, this produces **32,768 virtual clusters** spanning near, mid, far,
/// and out-of-frustum world positions. Sibling clusters sharing the same parent are grouped into
/// the same virtual `page_id` so page-fault fallback to the parent is 100% watertight.
#[must_use]
pub fn build_virtual_cluster_dag_scene(tree_count: usize) -> VirtualClusterDagScene {
    let total_clusters = tree_count * 64;
    let mut clusters = Vec::with_capacity(total_clusters);
    let mut cluster_parents = Vec::with_capacity(total_clusters);
    let mut page_clusters: Vec<Vec<u32>> = Vec::new();
    let mut root_page_ids = Vec::with_capacity(tree_count);

    for t in 0..tree_count {
        // Deterministic spatial distribution: spread across frustum depths (-12 m .. -460 m)
        // plus ~12% behind the camera for frustum culling coverage.
        let h = ((t as u32).wrapping_mul(2_654_435_761)) ^ ((t as u32) >> 7);
        let u_x = ((h & 0xFFFF) as f32) / 65_535.0;
        let u_y = (((h >> 16) & 0xFFFF) as f32) / 65_535.0;

        let depth = if t % 8 == 7 {
            // Behind camera (culled by frustum).
            25.0 + u_x * 40.0
        } else {
            // Forward depths spanning all 4 LOD tiers (near L3, mid L2, far L1, very far L0).
            let tier = t % 4;
            match tier {
                0 => -(14.0 + u_x * 16.0),
                1 => -(42.0 + u_x * 38.0),
                2 => -(120.0 + u_x * 110.0),
                _ => -(320.0 + u_x * 140.0),
            }
        };
        let lateral_scale = depth.abs() * 0.42;
        let x = (u_x * 2.0 - 1.0) * lateral_scale;
        let y = (u_y * 2.0 - 1.0) * (lateral_scale * 0.45);

        let root_sphere = [x, y, depth, 4.0];
        let root_cid = clusters.len() as u32;
        let root_pid = page_clusters.len() as u32;
        page_clusters.push(vec![root_cid]);
        root_page_ids.push(root_pid);

        // Level 0 (Root): 1 cluster
        clusters.push(GpuVirtualCluster::new(
            root_sphere,
            root_sphere,
            0.80,
            1.0e9,
            root_pid,
            NON_RESIDENT_SLOT,
            124,
            root_cid * DEFAULT_CLUSTER_VERTEX_COUNT,
            (t as u32) % 16,
            0,
        ));
        cluster_parents.push(NO_PARENT_CLUSTER);

        // Level 1 (Coarse): 3 children sharing 1 virtual page
        let l1_pid = page_clusters.len() as u32;
        let mut l1_page_list = Vec::with_capacity(3);
        let mut l1_cids = [0u32; 3];
        let mut l1_spheres = [[0.0_f32; 4]; 3];
        for i in 0..3 {
            let angle = (i as f32) * (std::f32::consts::TAU / 3.0);
            let s = [x + angle.cos() * 1.6, y + angle.sin() * 1.6, depth, 2.2];
            let cid = clusters.len() as u32;
            l1_cids[i] = cid;
            l1_spheres[i] = s;
            l1_page_list.push(cid);
            clusters.push(GpuVirtualCluster::new(
                s,
                root_sphere,
                0.20,
                0.80,
                l1_pid,
                NON_RESIDENT_SLOT,
                124,
                cid * DEFAULT_CLUSTER_VERTEX_COUNT,
                (t as u32) % 16,
                1,
            ));
            cluster_parents.push(root_cid);
        }
        page_clusters.push(l1_page_list);

        // Level 2 (Mid): 4 children per L1 cluster (12 total), 1 page per L1 sibling group
        let mut l2_cids = [0u32; 12];
        let mut l2_spheres = [[0.0_f32; 4]; 12];
        for i in 0..3 {
            let l2_pid = page_clusters.len() as u32;
            let mut l2_page_list = Vec::with_capacity(4);
            let ps = l1_spheres[i];
            for j in 0..4 {
                let idx = i * 4 + j;
                let angle = (j as f32) * (std::f32::consts::TAU / 4.0);
                let s = [
                    ps[0] + angle.cos() * 0.85,
                    ps[1] + angle.sin() * 0.85,
                    ps[2],
                    1.15,
                ];
                let cid = clusters.len() as u32;
                l2_cids[idx] = cid;
                l2_spheres[idx] = s;
                l2_page_list.push(cid);
                clusters.push(GpuVirtualCluster::new(
                    s,
                    ps,
                    0.04,
                    0.20,
                    l2_pid,
                    NON_RESIDENT_SLOT,
                    124,
                    cid * DEFAULT_CLUSTER_VERTEX_COUNT,
                    (t as u32) % 16,
                    2,
                ));
                cluster_parents.push(l1_cids[i]);
            }
            page_clusters.push(l2_page_list);
        }

        // Level 3 (Leaf): 4 children per L2 cluster (48 total), 1 page per L2 sibling group
        for idx in 0..12 {
            let l3_pid = page_clusters.len() as u32;
            let mut l3_page_list = Vec::with_capacity(4);
            let ps = l2_spheres[idx];
            for k in 0..4 {
                let angle = (k as f32) * (std::f32::consts::TAU / 4.0) + 0.35;
                let s = [
                    ps[0] + angle.cos() * 0.42,
                    ps[1] + angle.sin() * 0.42,
                    ps[2],
                    0.55,
                ];
                let cid = clusters.len() as u32;
                l3_page_list.push(cid);
                clusters.push(GpuVirtualCluster::new(
                    s,
                    ps,
                    0.0,
                    0.04,
                    l3_pid,
                    NON_RESIDENT_SLOT,
                    124,
                    cid * DEFAULT_CLUSTER_VERTEX_COUNT,
                    (t as u32) % 16,
                    3,
                ));
                cluster_parents.push(l2_cids[idx]);
            }
            page_clusters.push(l3_page_list);
        }
    }

    VirtualClusterDagScene {
        clusters,
        cluster_parents,
        page_clusters,
        root_page_ids,
    }
}

// ============================================================================
// 8. Unit Tests & Live Apple Silicon Metal 32,768-Cluster Parity Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::*;
    use crate::PerspectiveCamera3D;
    use crate::wgpu_backend::WgpuRenderDevice;

    #[test]
    fn gpu_virtual_cluster_abi_alignment_and_roundtrip() {
        assert_eq!(size_of::<GpuVirtualCluster>(), 64);
        assert_eq!(align_of::<GpuVirtualCluster>(), 16);
        assert_eq!(size_of::<DrawIndirectArgs>(), 16);
        assert_eq!(align_of::<DrawIndirectArgs>(), 4);
        assert_eq!(size_of::<PageFaultRequest>(), 16);
        assert_eq!(align_of::<PageFaultRequest>(), 4);
        assert_eq!(size_of::<GpuNaniteCounters>(), 32);
        assert_eq!(size_of::<NaniteStreamUniforms>(), 480);

        let cluster = GpuVirtualCluster::new(
            [1.5, -2.25, -40.0, 3.5],
            [1.0, -2.0, -40.0, 6.0],
            0.05,
            0.25,
            12_345,
            NON_RESIDENT_SLOT,
            124,
            9_600,
            7,
            2,
        );
        assert_eq!(cluster.page_id(), 12_345);
        assert_eq!(cluster.resident_slot(), NON_RESIDENT_SLOT);
        assert!(!cluster.is_resident());

        let bytes = bytemuck::bytes_of(&cluster);
        assert_eq!(bytes.len(), 64);
        let roundtrip: &GpuVirtualCluster = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, cluster);
        assert_eq!(roundtrip.page_id(), 12_345);
        assert_eq!(roundtrip.resident_slot(), NON_RESIDENT_SLOT);
    }

    #[test]
    fn resident_cluster_pool_enforces_hard_vram_budget_and_o1_lru_eviction() {
        // 256 MiB physical pool serving 20 GiB+ virtual geometry (80x oversubscription).
        let default_budget = VramPoolBudget::default();
        assert_eq!(default_budget.max_vram_bytes, 256 * 1024 * 1024);
        assert_eq!(default_budget.max_resident_slots(), 2048);
        assert!(default_budget.total_virtual_pages() >= 163_840);
        assert!(default_budget.oversubscription_ratio() >= 80.0);

        // Tight 4-slot pool (512 KiB) to verify exact O(1) LRU eviction order + pinned protection.
        let tight = VramPoolBudget::new(4 * 128 * 1024, 128 * 1024, 20 * 1024 * 1024 * 1024);
        let mut pool = ResidentClusterPool::new(tight);
        pool.begin_frame();

        // Pin root page 0 permanently (1 slot).
        let (root_slot, evicted) = pool.pin_root_page(0).expect("root pin must succeed");
        assert!(evicted.is_none());
        assert_eq!(pool.pinned_page_count(), 1);

        // Fill remaining 3 evictable slots with pages 10, 20, 30.
        assert!(pool.stream_in_page(10).expect("stream 10").1.is_none());
        assert!(pool.stream_in_page(20).expect("stream 20").1.is_none());
        assert!(pool.stream_in_page(30).expect("stream 30").1.is_none());
        assert_eq!(pool.used_vram_bytes(), tight.max_vram_bytes);
        assert_eq!(pool.evictable_lru_order(), vec![30, 20, 10]);

        // Touch page 10 -> promotes 10 to MRU head, making 20 the LRU tail.
        pool.begin_frame();
        assert!(pool.touch_page(10));
        assert_eq!(pool.evictable_lru_order(), vec![10, 30, 20]);

        // Stream page 40 -> must evict page 20 (LRU tail), never pinned root page 0.
        let (_slot40, evicted40) = pool.stream_in_page(40).expect("stream 40");
        assert_eq!(evicted40, Some(20));
        assert_eq!(pool.resident_slot(0), Some(root_slot));
        assert_eq!(pool.resident_slot(20), None);
        assert!(pool.resident_slot(40).is_some());
        assert_eq!(pool.evictable_lru_order(), vec![40, 10, 30]);
        assert!(pool.used_vram_bytes() <= tight.max_vram_bytes);
        assert_eq!(pool.total_evictions(), 1);
    }

    #[test]
    fn resident_pool_explicit_evict_frees_slot_and_never_evicts_pinned_roots() {
        let tight = VramPoolBudget::new(4 * 128 * 1024, 128 * 1024, 20 * 1024 * 1024 * 1024);
        let mut pool = ResidentClusterPool::new(tight);
        pool.begin_frame();
        let (root_slot, _) = pool.pin_root_page(0).expect("pin root");
        assert!(pool.stream_in_page(10).is_some());
        assert!(pool.stream_in_page(20).is_some());
        assert!(pool.stream_in_page(30).is_some());
        assert_eq!(pool.used_vram_bytes(), tight.max_vram_bytes);

        // Explicit eviction of an unpinned page frees its slot and drops the page mapping.
        assert!(pool.evict_page(10));
        assert_eq!(pool.resident_slot(10), None);
        assert_eq!(pool.used_vram_bytes(), 3 * 128 * 1024);
        assert_eq!(pool.total_evictions(), 1);
        assert!(!pool.evict_page(10), "already evicted");

        // Pinned roots are never evictable.
        assert!(!pool.evict_page(0));
        assert_eq!(pool.resident_slot(0), Some(root_slot));

        // The freed slot is reused by the next stream-in without evicting another page.
        let (slot, evicted) = pool.stream_in_page(40).expect("stream 40");
        assert_eq!(evicted, None);
        assert_eq!(slot, 1);
        assert_eq!(pool.resident_slot(40), Some(1));
        assert_eq!(pool.used_vram_bytes(), tight.max_vram_bytes);
        assert_eq!(pool.total_evictions(), 1);
    }

    #[test]
    fn watertight_dag_cut_and_parent_fallback_on_page_fault() {
        let mut scene = build_virtual_cluster_dag_scene(8);
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 1000.0;
        cam.look_at(Vec3::new(0.0, 0.0, -100.0), Vec3::Y);
        let vp = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);

        // Pin ONLY root pages initially -> all fine LODs will page-fault and fall back to roots.
        let mut pool = ResidentClusterPool::new(VramPoolBudget::default());
        for &root_pid in &scene.root_page_ids {
            let (slot, _) = pool.pin_root_page(root_pid).expect("pin root");
            for &cid in &scene.page_clusters[root_pid as usize] {
                scene.clusters[cid as usize].set_resident_slot(slot);
            }
        }

        let uniforms = NaniteStreamUniforms::new(
            &frustum,
            vp,
            proj,
            cam.position,
            cam.near,
            1920,
            1080,
            DEFAULT_SSE_THRESHOLD_PX,
            scene.clusters.len() as u32,
            scene.page_clusters.len() as u32,
            0,
            None,
        );

        let before = cull_nanite_two_pass_cpu(
            &scene.clusters,
            &scene.cluster_parents,
            &uniforms,
            None,
            None,
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );

        // 7 of 8 trees are in front of the camera (index 7 is behind camera).
        // Every visible tree must emit EXACTLY 1 resident root cluster (zero holes, zero duplicates).
        assert_eq!(before.visible_resident_clusters.len(), 7);
        assert!(
            !before.page_faults.is_empty(),
            "non-resident fine clusters must emit page faults"
        );
        assert!(
            before.counters.fallback_draw_count > 0,
            "page faults must trigger resident parent fallbacks"
        );

        // Stream in all faulted pages and re-cull -> zero page faults, finer clusters promoted!
        let receipt = pool.service_page_faults(
            &before.page_faults,
            &mut scene.clusters,
            &scene.page_clusters,
            before.page_faults.len(),
        );
        assert_eq!(receipt.pages_streamed_in, before.page_faults.len());
        assert!(receipt.used_vram_bytes <= receipt.budget_vram_bytes);

        let after = cull_nanite_two_pass_cpu(
            &scene.clusters,
            &scene.cluster_parents,
            &uniforms,
            None,
            None,
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );
        assert_eq!(
            after.page_faults.len(),
            0,
            "all faulted pages are now resident -> zero page faults"
        );
        assert_eq!(after.counters.fallback_draw_count, 0);
        assert!(
            after.visible_resident_clusters.len() > before.visible_resident_clusters.len(),
            "streaming in fine pages must increase visible cluster detail"
        );
    }

    #[test]
    fn two_pass_hiz_occlusion_and_disocclusion_recovery() {
        let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 1000.0;
        cam.look_at(Vec3::new(0.0, 0.0, -100.0), Vec3::Y);
        let vp = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);

        // Single resident root cluster at z = -50 m (depth ~ 0.996 in [0, 1]).
        let clusters = vec![GpuVirtualCluster::new(
            [0.0, 0.0, -50.0, 2.0],
            [0.0, 0.0, -50.0, 2.0],
            0.0,
            1.0e9,
            0,
            0,
            124,
            0,
            0,
            0,
        )];
        let parents = vec![NO_PARENT_CLUSTER];

        // Pass 1 Hi-Z has a close wall across the entire screen (depth 0.50 -> occludes z=-50m).
        let prev_hiz = NaniteHiZPyramid::uniform(64, 64, 0.50);
        // Pass 2 Hi-Z has the wall moved away (depth 1.0 -> cluster is newly disoccluded!).
        let curr_hiz = NaniteHiZPyramid::uniform(64, 64, 1.0);

        let uniforms = NaniteStreamUniforms::new(
            &frustum,
            vp,
            proj,
            cam.position,
            cam.near,
            1920,
            1080,
            DEFAULT_SSE_THRESHOLD_PX,
            1,
            1,
            0,
            Some(&prev_hiz),
        );

        let res = cull_nanite_two_pass_cpu(
            &clusters,
            &parents,
            &uniforms,
            Some(&prev_hiz),
            Some(&curr_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );

        assert_eq!(res.pass1_occluded_candidates, vec![0]);
        assert_eq!(res.visible_resident_clusters, vec![0]);
        assert_eq!(res.counters.occluded_count, 1);
        assert_eq!(res.counters.draw_indirect.instance_count, 1);

        // If Pass 2 Hi-Z STILL occludes it, it remains culled.
        let still_occluded = cull_nanite_two_pass_cpu(
            &clusters,
            &parents,
            &uniforms,
            Some(&prev_hiz),
            Some(&prev_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );
        assert_eq!(still_occluded.pass1_occluded_candidates, vec![0]);
        assert!(still_occluded.visible_resident_clusters.is_empty());
    }

    #[test]
    fn nanite_virtual_stream_wgsl_validates_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available for Nanite WGSL validation"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_nanite_virtual_stream_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_VIRTUAL_STREAM_WGSL.into()),
        });
        let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_nanite_virtual_cull"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_nanite_virtual_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "NANITE_VIRTUAL_STREAM_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_32768_cluster_two_pass_parity_and_streaming() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute 32,768-cluster Nanite test"
            );
            return;
        };

        // 512 4-level trees * 64 clusters/tree = 32,768 virtual clusters.
        let mut scene = build_virtual_cluster_dag_scene(512);
        assert_eq!(scene.clusters.len(), 32_768);

        // Hard VRAM budget: 640 slots (80 MiB) = 512 pinned root pages + 128 evictable slots
        // serving 20 GiB virtual geometry -> forces active page faults AND LRU eviction!
        let budget =
            VramPoolBudget::new(640 * 128 * 1024, 128 * 1024, DEFAULT_VIRTUAL_GEOMETRY_BYTES);
        let mut pool = ResidentClusterPool::new(budget);
        pool.begin_frame();

        // Pin all 512 root pages permanently in VRAM.
        for &root_pid in &scene.root_page_ids {
            let (slot, _) = pool.pin_root_page(root_pid).expect("pin root page");
            for &cid in &scene.page_clusters[root_pid as usize] {
                scene.clusters[cid as usize].set_resident_slot(slot);
            }
        }
        // Pre-warm 64 non-root pages so initial frame has both resident fine clusters and faults.
        for pid in 0..scene.page_clusters.len() as u32 {
            if pool.resident_slot(pid).is_none()
                && (pid % 17 == 1)
                && pool.resident_page_count() < 576
            {
                if let Some((slot, _)) = pool.stream_in_page(pid) {
                    for &cid in &scene.page_clusters[pid as usize] {
                        scene.clusters[cid as usize].set_resident_slot(slot);
                    }
                }
            }
        }

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 0.0), 60.0, 16.0 / 9.0);
        cam.near = 0.25;
        cam.far = 1000.0;
        cam.look_at(Vec3::new(0.0, 0.0, -100.0), Vec3::Y);
        let vp = cam.view_projection_matrix();
        let proj = cam.projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);

        // Pass 1 Hi-Z: left half of screen has an occluder wall at depth 0.90; right half is open (1.0).
        let mut prev_depth = vec![1.0_f32; 64 * 64];
        for y in 0..64 {
            for x in 0..32 {
                prev_depth[y * 64 + x] = 0.90;
            }
        }
        let prev_hiz = NaniteHiZPyramid::from_depth_buffer(64, 64, &prev_depth);
        // Pass 2 Hi-Z: occluder wall shifted left (only x < 16 occluded -> disoccludes x in 16..32!).
        let mut curr_depth = vec![1.0_f32; 64 * 64];
        for y in 0..64 {
            for x in 0..16 {
                curr_depth[y * 64 + x] = 0.90;
            }
        }
        let curr_hiz = NaniteHiZPyramid::from_depth_buffer(64, 64, &curr_depth);

        let uniforms = NaniteStreamUniforms::new(
            &frustum,
            vp,
            proj,
            cam.position,
            cam.near,
            1920,
            1080,
            DEFAULT_SSE_THRESHOLD_PX,
            scene.clusters.len() as u32,
            scene.page_clusters.len() as u32,
            0,
            Some(&prev_hiz),
        );

        let cpu = cull_nanite_two_pass_cpu(
            &scene.clusters,
            &scene.cluster_parents,
            &uniforms,
            Some(&prev_hiz),
            Some(&curr_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );
        let gpu = cull_nanite_two_pass_gpu(
            device,
            queue,
            &scene.clusters,
            &scene.cluster_parents,
            scene.page_clusters.len() as u32,
            &uniforms,
            Some(&prev_hiz),
            Some(&curr_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        )
        .expect("live Metal 32,768-cluster 2-pass dispatch must succeed");

        println!(
            "[Metal Nanite Virtual Stream] 32,768 clusters -> visible_resident={} (fallbacks={}), page_faults={}, pass1_occluded={} in {:.3} ms",
            gpu.visible_resident_clusters.len(),
            gpu.counters.fallback_draw_count,
            gpu.page_faults.len(),
            gpu.pass1_occluded_candidates.len(),
            gpu.gpu_elapsed_ms
        );

        // Exact GPU/CPU parity checks across all counters and compacted sets.
        assert_eq!(
            gpu.counters.draw_indirect, cpu.counters.draw_indirect,
            "DrawIndirectArgs mismatch between GPU and CPU"
        );
        assert_eq!(
            gpu.counters.page_fault_count, cpu.counters.page_fault_count,
            "page_fault_count mismatch between GPU and CPU"
        );
        assert_eq!(
            gpu.counters.occluded_count, cpu.counters.occluded_count,
            "pass1 occluded_count mismatch between GPU and CPU"
        );
        assert_eq!(
            gpu.counters.fallback_draw_count, cpu.counters.fallback_draw_count,
            "fallback_draw_count mismatch between GPU and CPU"
        );

        let mut gpu_vis = gpu.visible_resident_clusters.clone();
        let mut cpu_vis = cpu.visible_resident_clusters.clone();
        gpu_vis.sort_unstable();
        cpu_vis.sort_unstable();
        assert_eq!(gpu_vis, cpu_vis, "visible resident cluster set mismatch");

        let mut gpu_fault_pages: Vec<u32> = gpu.page_faults.iter().map(|f| f.page_id).collect();
        let mut cpu_fault_pages: Vec<u32> = cpu.page_faults.iter().map(|f| f.page_id).collect();
        gpu_fault_pages.sort_unstable();
        cpu_fault_pages.sort_unstable();
        assert_eq!(
            gpu_fault_pages, cpu_fault_pages,
            "page-fault page_id set mismatch"
        );

        assert!(
            gpu.counters.occluded_count > 0,
            "Pass 1 Hi-Z should occlude clusters behind wall"
        );
        assert!(
            gpu.counters.page_fault_count > 128,
            "scene should emit >128 page faults to stress LRU cap"
        );

        // Service GPU page faults into ResidentClusterPool -> enforces hard VRAM cap + LRU eviction.
        pool.begin_frame();
        let receipt = pool.service_page_faults(
            &gpu.page_faults,
            &mut scene.clusters,
            &scene.page_clusters,
            256,
        );
        assert_eq!(receipt.pages_streamed_in, 256);
        assert!(
            receipt.pages_evicted > 0,
            "streaming 256 pages into 128 evictable slots must trigger LRU eviction"
        );
        assert!(
            receipt.used_vram_bytes <= budget.max_vram_bytes,
            "VRAM usage {} must never exceed hard budget {}",
            receipt.used_vram_bytes,
            budget.max_vram_bytes
        );

        // Re-run GPU pass after streaming to verify zero crashes & exact parity post-eviction.
        let cpu2 = cull_nanite_two_pass_cpu(
            &scene.clusters,
            &scene.cluster_parents,
            &uniforms,
            Some(&prev_hiz),
            Some(&curr_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        );
        let gpu2 = cull_nanite_two_pass_gpu(
            device,
            queue,
            &scene.clusters,
            &scene.cluster_parents,
            scene.page_clusters.len() as u32,
            &uniforms,
            Some(&prev_hiz),
            Some(&curr_hiz),
            DEFAULT_CLUSTER_VERTEX_COUNT,
        )
        .expect("post-streaming live Metal dispatch must succeed");

        assert_eq!(gpu2.counters.draw_indirect, cpu2.counters.draw_indirect);
        assert_eq!(
            gpu2.counters.page_fault_count,
            cpu2.counters.page_fault_count
        );
    }
}
