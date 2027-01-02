// SPDX-License-Identifier: MPL-2.0
//! Nanite-Class GPU Meshlet Cluster-DAG Builder & Compute Indirect Culler (`MPL-2.0`).
//!
//! Replaces brute-force full-detail instancing and CPU proxy meshes with a hardware-accelerated
//! GPU-driven cluster DAG pipeline targeting `wgpu 30` on Apple Silicon Metal, Vulkan, and DX12:
//!
//! 1. **[`ClusterDagBuilder`] (3D Morton Spatial Partitioner + Multi-Level LOD DAG):**
//!    - Quantizes triangle centroids onto a 30-bit 3D Morton / Z-order curve (`10 bits/axis`)
//!      for tight cache-coherent spatial locality.
//!    - Packs clusters of up to `128` triangles (`MAX_MESHLET_TRIS = 128`) and `128` unique
//!      vertices (`MAX_MESHLET_VERTS = 128`), writing contiguous index ranges into a reordered
//!      global `u32` index buffer while preserving 100% of original LOD0 vertex fidelity.
//!    - Computes tight Ritter/centroid bounding spheres (`center`, `radius`) and conservative
//!      outward normal cones (`axis`, `cutoff = sin(half_angle)`) per cluster.
//!    - Groups adjacent clusters into spatial patches and builds a multi-level LOD hierarchy
//!      (`LOD0 -> LOD1 -> LOD2 -> ...`) via boundary-locked Quadric Error Metric (QEM) edge
//!      collapses with exact displacement tracking and monotonic parent-enclosing bounds so the
//!      screen-space error cut is **watertight** (zero cracks, zero overlapping LODs).
//!
//! 2. **[`NaniteClusterCullerGpu`] (`cs_cull_clusters` Compute + GPU Indirect Draw Compaction):**
//!    - Uploads 64-byte [`GpuClusterBounds`], 96-byte [`GpuClusterInstance`] transforms, and
//!      16-byte [`GpuClusterDrawDesc`] `(instance, cluster)` work descriptors.
//!    - Compute shader `cs_cull_clusters` extracts all 6 frustum planes directly from `view_proj`
//!      once per workgroup, then tests every `(instance, cluster)` pair in parallel for:
//!      - Conservative 6-plane frustum sphere intersection.
//!      - Exact local-space backface normal-cone culling (immune to non-uniform instance scale):
//!        `dot(normalize(center - eye), cone_axis) >= cone_cutoff + radius / dist`.
//!      - Watertight screen-space projected error LOD cut:
//!        `self_err_px < pixel_threshold && parent_err_px >= pixel_threshold`.
//!    - Atomically compacts surviving clusters into [`GpuDrawIndexedIndirectArgs`] (`20 B`, ready
//!      for `multi_draw_indexed_indirect` / `multi_draw_indexed_indirect_count`),
//!      [`GpuVisibleClusterDraw`] (`32 B`), atomic [`GpuClusterCullStats`] (`32 B`), and a
//!      single-draw [`GpuDrawIndirectArgs`] (`16 B`) buffer for 1-draw vertex-pulling paths.

use crate::cluster_carry::{Corner, Skins, halve};
use std::cmp::Ordering;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BinaryHeap, HashMap};
use std::mem::{align_of, size_of};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

/// Maximum triangles packed into a single Nanite meshlet cluster.
pub const MAX_MESHLET_TRIS: usize = 128;

/// Maximum unique vertices referenced by a single Nanite meshlet cluster.
pub const MAX_MESHLET_VERTS: usize = 128;

/// Compute shader workgroup size (`64` threads per workgroup).
pub const NANITE_CULL_WORKGROUP_SIZE: u32 = 64;

/// Default maximum cluster group fan-in per parent LOD node.
pub const DEFAULT_CLUSTER_GROUP_SIZE: usize = 4;

/// Default maximum number of LOD levels in the cluster DAG.
pub const DEFAULT_MAX_LOD_LEVELS: usize = 4;

/// Default watertight screen-space error threshold in pixels (`1.0 px`).
pub const DEFAULT_PIXEL_ERROR_THRESHOLD: f32 = 1.0;

/// Finite sentinel parent error for root clusters (`> 1e20` avoids fast-math `Inf`/`NaN` traps).
pub const ROOT_PARENT_ERROR: f32 = 1.0e24;

/// Cull uniform flag: enable 6-plane frustum sphere culling.
pub const CULL_FLAG_FRUSTUM: u32 = 1 << 0;

/// Cull uniform flag: enable backface normal-cone cluster culling.
pub const CULL_FLAG_BACKFACE: u32 = 1 << 1;

/// Cull uniform flag: enable watertight screen-space error LOD selection.
pub const CULL_FLAG_LOD: u32 = 1 << 2;

/// Cull uniform flag: emit `first_instance = 0` for devices lacking `INDIRECT_FIRST_INSTANCE`.
pub const CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 1 << 3;

/// Cull uniform flag: enable GPU Hi-Z depth-max pyramid occlusion culling.
pub const CULL_FLAG_HIZ_OCCLUSION: u32 = 1 << 4;

/// Cull uniform flag: emit `first_instance = slot` (the compacted [`GpuVisibleClusterDraw`]
/// index), so an indexed visibility-buffer raster can find its cluster from `instance_index`
/// and its triangle from `first_index / 3 + primitive_index`. Needs `INDIRECT_FIRST_INSTANCE`.
pub const CULL_FLAG_FIRST_INSTANCE_SLOT: u32 = 1 << 5;

/// Default conservative NDC depth bias for Hi-Z occlusion culling (prevents self-culling/popping).
pub const DEFAULT_HIZ_DEPTH_BIAS: f32 = 0.0005;

/// Default active cull flags (frustum + backface normal-cone + screen-error LOD).
pub const DEFAULT_CULL_FLAGS: u32 = CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE | CULL_FLAG_LOD;

/// Instance flag: disable backface normal-cone culling (e.g. double-sided foliage or thin cards).
pub const INSTANCE_FLAG_DISABLE_BACKFACE: u32 = 1 << 0;

/// Instance flag: force full-detail LOD0 regardless of distance.
pub const INSTANCE_FLAG_FORCE_LOD0: u32 = 1 << 1;

/// Errors returned by cluster DAG construction or GPU culling setup/readback.
#[derive(Debug, Error)]
pub enum NaniteClusterError {
    /// Input mesh or descriptor arrays failed validation.
    #[error("invalid nanite cluster input: {0}")]
    InvalidInput(String),
    /// GPU execution or staging buffer mapping failed.
    #[error("nanite gpu execution error: {0}")]
    Execution(String),
    /// `wgpu` device polling failed.
    #[error("nanite gpu poll error: {0}")]
    Poll(#[from] wgpu::PollError),
}

// ============================================================================
// 1. GPU-Shared ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// 64-byte GPU-resident cluster metadata node (`align(16)`).
///
/// `errors_and_draw` packs `[self_error.to_bits(), parent_error.to_bits(), first_index,
/// packed_meta]`, where `packed_meta = (index_count & 0xFFFF) | ((lod_level & 0xFF) << 16) |
/// ((flags & 0xFF) << 24)`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuClusterBounds {
    /// `xyz` = local-space bounding sphere center, `w` = local-space radius.
    pub bounds_sphere: [f32; 4],
    /// `xyz` = unit normal cone axis in local space, `w` = `sin(half_angle)` (`>= 1.0` disables cull).
    pub normal_cone: [f32; 4],
    /// `xyz` = parent group local bounding sphere center, `w` = parent group radius.
    pub parent_sphere: [f32; 4],
    /// `[self_error_bits, parent_error_bits, first_index, packed_meta]`.
    pub errors_and_draw: [u32; 4],
}

impl GpuClusterBounds {
    /// Construct a packed 64-byte GPU cluster metadata descriptor.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        bounds_center: [f32; 3],
        bounds_radius: f32,
        cone_axis: [f32; 3],
        cone_cutoff: f32,
        parent_center: [f32; 3],
        parent_radius: f32,
        self_error: f32,
        parent_error: f32,
        first_index: u32,
        index_count: u32,
        lod_level: u32,
        flags: u32,
    ) -> Self {
        let packed_meta =
            (index_count & 0xFFFF) | ((lod_level & 0xFF) << 16) | ((flags & 0xFF) << 24);
        Self {
            bounds_sphere: [
                bounds_center[0],
                bounds_center[1],
                bounds_center[2],
                bounds_radius,
            ],
            normal_cone: [cone_axis[0], cone_axis[1], cone_axis[2], cone_cutoff],
            parent_sphere: [
                parent_center[0],
                parent_center[1],
                parent_center[2],
                parent_radius,
            ],
            errors_and_draw: [
                self_error.to_bits(),
                parent_error.to_bits(),
                first_index,
                packed_meta,
            ],
        }
    }

    /// Number of indices in this cluster (`<= 384`).
    #[inline]
    #[must_use]
    pub const fn index_count(&self) -> u32 {
        self.errors_and_draw[3] & 0xFFFF
    }

    /// Starting offset in the shared `u32` index buffer.
    #[inline]
    #[must_use]
    pub const fn first_index(&self) -> u32 {
        self.errors_and_draw[2]
    }

    /// Cluster LOD level (`0` = full detail).
    #[inline]
    #[must_use]
    pub const fn lod_level(&self) -> u32 {
        (self.errors_and_draw[3] >> 16) & 0xFF
    }

    /// Local geometric error in meters (`0.0` for LOD0).
    #[inline]
    #[must_use]
    pub const fn self_error(&self) -> f32 {
        f32::from_bits(self.errors_and_draw[0])
    }

    /// Parent group geometric error in meters (`ROOT_PARENT_ERROR` for roots).
    #[inline]
    #[must_use]
    pub const fn parent_error(&self) -> f32 {
        f32::from_bits(self.errors_and_draw[1])
    }
}

/// 96-byte per-instance GPU transform & material descriptor (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClusterInstance {
    /// Column-major local-to-world transform matrix.
    pub model: [[f32; 4]; 4],
    /// Material tint RGB + flags W (compatible with `FluidFluxFullPbrProps` `tint_flags`).
    pub tint_flags: [f32; 4],
    /// `[cluster_offset, cluster_count, user_instance_id, flags]`.
    pub mesh_info: [u32; 4],
}

impl Default for GpuClusterInstance {
    fn default() -> Self {
        Self::new(Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 0, 0, 0, 0)
    }
}

impl GpuClusterInstance {
    /// Build an instance descriptor from a `Mat4` transform and mesh cluster range.
    #[must_use]
    pub const fn new(
        model: Mat4,
        tint_flags: [f32; 4],
        cluster_offset: u32,
        cluster_count: u32,
        user_instance_id: u32,
        flags: u32,
    ) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            tint_flags,
            mesh_info: [cluster_offset, cluster_count, user_instance_id, flags],
        }
    }
}

/// 16-byte `(instance, cluster)` work-item descriptor processed by `cs_cull_clusters`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuClusterDrawDesc {
    /// Index into `GpuClusterInstance` storage buffer.
    pub instance_index: u32,
    /// Index into `GpuClusterBounds` storage buffer.
    pub cluster_index: u32,
    /// Base vertex offset added to indexed vertices in the render pass.
    pub base_vertex: i32,
    /// Optional user flags / material bucket ID propagated into [`GpuVisibleClusterDraw`].
    pub draw_flags: u32,
}

/// 20-byte hardware `DrawIndexedIndirectArgs` ABI struct (`wgpu` / Metal / Vulkan / DX12).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuDrawIndexedIndirectArgs {
    /// Number of indices (`tris * 3`, `<= 384`).
    pub index_count: u32,
    /// Instance count (`1` for surviving clusters, `0` for cleared/unused trailing slots).
    pub instance_count: u32,
    /// First index in the global `u32` index buffer.
    pub first_index: u32,
    /// Signed base vertex offset.
    pub base_vertex: i32,
    /// First instance (`user_instance_id`, or `0` when `CULL_FLAG_ZERO_FIRST_INSTANCE` is set).
    pub first_instance: u32,
}

/// 16-byte hardware `DrawIndirectArgs` ABI struct for 1-draw vertex-pulling render passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuDrawIndirectArgs {
    /// Vertices per cluster slot (`MAX_MESHLET_TRIS * 3 = 384`).
    pub vertex_count: u32,
    /// Surviving visible cluster-instance count (atomically incremented by GPU).
    pub instance_count: u32,
    /// Always `0`.
    pub first_vertex: u32,
    /// Always `0`.
    pub first_instance: u32,
}

/// 32-byte compacted visible cluster draw record emitted alongside `GpuDrawIndexedIndirectArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuVisibleClusterDraw {
    /// Instance index in `GpuClusterInstance` buffer.
    pub instance_index: u32,
    /// Cluster index in `GpuClusterBounds` buffer.
    pub cluster_index: u32,
    /// Selected LOD level (`0` = finest).
    pub lod_level: u32,
    /// First index in shared `u32` index buffer.
    pub first_index: u32,
    /// Number of indices in this cluster (`<= 384`).
    pub index_count: u32,
    /// Base vertex offset.
    pub base_vertex: i32,
    /// User draw flags copied from [`GpuClusterDrawDesc`].
    pub draw_flags: u32,
    /// Reserved alignment padding.
    pub reserved: u32,
}

/// 16-byte per-node DAG topology entry for the GPU hierarchical traversal.
///
/// This is *topology only* (parent index + child adjacency + root flag). The selection itself
/// is evaluated on the GPU by `cs_hierarchy_cull_clusters` from these links, the per-cluster
/// errors and bounding spheres, and the camera uniforms. `parent == u32::MAX` marks a root.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuClusterDagNode {
    /// Parent cluster index, or `u32::MAX` for a hierarchy root.
    pub parent: u32,
    /// First entry in the child-index list (`GpuClusterDagTopology::child_indices`).
    pub first_child: u32,
    /// Number of direct child clusters (`0` for leaves).
    pub child_count: u32,
    /// Bit 0: root (redundant with `parent == u32::MAX`), remaining bits reserved.
    pub flags: u32,
}

impl Default for GpuClusterDagNode {
    fn default() -> Self {
        Self {
            parent: u32::MAX,
            first_child: 0,
            child_count: 0,
            flags: 1,
        }
    }
}

impl GpuClusterDagNode {
    /// Root flag bit (matches `parent == u32::MAX`).
    pub const FLAG_ROOT: u32 = 1 << 0;

    /// Whether this node is a hierarchy root.
    #[inline]
    #[must_use]
    pub const fn is_root(&self) -> bool {
        self.flags & Self::FLAG_ROOT != 0
    }
}

/// 8-byte `(instance, cluster)` frontier work item for the GPU top-down DAG traversal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuClusterDagWorkItem {
    /// Index into the `GpuClusterInstance` buffer.
    pub instance_index: u32,
    /// Index into the `GpuClusterBounds` (and DAG node) buffer.
    pub cluster_index: u32,
}

/// 112-byte per-frame uniform block for `cs_hierarchy_cull_clusters`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuHierarchyCullUniforms {
    /// Combined camera `projection * view` matrix (6 frustum planes extracted inside WGSL).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world eye position, `w` = camera near plane distance (`> 0`).
    pub camera_pos_near: [f32; 4],
    /// `x` = `proj_scale`, `y` = `pixel_error_threshold`, `z` = viewport width, `w` = height.
    pub proj_viewport_err: [f32; 4],
    /// `x` = `cull_flags`, `y` = `lod_count`, `z` = `max_selected_draws`, `w` = `0`.
    pub counts_flags: [u32; 4],
}

/// 32-byte per-LOD-pass uniform for `cs_hierarchy_cull_clusters`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuHierarchyPassUniforms {
    /// Actual cluster LOD level processed by this pass (top down: `lod_count - 1 ..= 0`).
    pub lod_level: u32,
    /// Capacity in work items of the bound input frontier.
    pub frontier_capacity: u32,
    /// Capacity in work items of the bound output frontier (`0` at LOD0).
    pub next_frontier_capacity: u32,
    /// Work-item offset of this level's input frontier in the shared frontier buffer.
    pub frontier_in_offset: u32,
    /// Work-item offset of the next (finer) level's frontier in the shared buffer.
    pub frontier_out_offset: u32,
    /// Reserved.
    pub reserved: [u32; 3],
}

/// 32-byte atomic per-LOD telemetry written by `cs_hierarchy_cull_clusters`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuHierarchyCullLevelStats {
    /// Frontier nodes tested at this LOD level.
    pub visited: u32,
    /// Nodes rejected by the 6-plane frustum sphere test (their subtrees are pruned).
    pub frustum_culled: u32,
    /// Active candidates rejected by the local-space backface normal-cone test.
    pub backface_culled: u32,
    /// Active cut nodes emitted as visible draws.
    pub selected: u32,
    /// Nodes whose children were enqueued onto the next (finer) frontier.
    pub descended: u32,
    /// Child links enqueued by descended nodes.
    pub children_enqueued: u32,
    /// Leaves that were not active and had no children (must be 0 for a complete DAG).
    pub dead_end: u32,
    /// Nodes rejected by the conservative Hi-Z occlusion test (their subtree is pruned).
    ///
    /// This reuses the former reserved stats word, so the per-level stats block stays 32 bytes.
    pub hiz_culled: u32,
}

/// 112-byte uniform block passed to `cs_cull_clusters`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuClusterCullUniforms {
    /// Combined camera `projection * view` matrix (6 frustum planes extracted inside WGSL).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world eye position, `w` = camera near plane distance (`> 0`).
    pub camera_pos_near: [f32; 4],
    /// `x` = `proj_scale` (`0.5 * viewport_h * proj_m11`), `y` = `pixel_error_threshold`,
    /// `z` = `viewport_width`, `w` = `viewport_height`.
    pub proj_viewport_err: [f32; 4],
    /// `x` = `total_draw_descs`, `y` = `max_indirect_draws`, `z` = `cull_flags`, `w` = `0`.
    pub counts_flags: [u32; 4],
}

/// 32-byte atomic GPU culling telemetry counters (`visible_draws` sits at offset `0` so this
/// buffer also serves directly as a `multi_draw_indexed_indirect_count` count buffer).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuClusterCullStats {
    /// Surviving cluster-instance draws compacted into `indirect_draws[0..visible_draws]`.
    pub visible_draws: u32,
    /// Pairs rejected by 6-plane frustum sphere intersection.
    pub culled_frustum: u32,
    /// Pairs rejected by conservative backface normal-cone culling.
    pub culled_backface: u32,
    /// Pairs rejected because another LOD level along the DAG path covers the pixel budget.
    pub culled_lod: u32,
    /// Surviving LOD0 draws.
    pub lod0_drawn: u32,
    /// Surviving LOD1 draws.
    pub lod1_drawn: u32,
    /// Surviving LOD2+ draws.
    pub lod2_plus_drawn: u32,
    /// Total `(instance, cluster)` pairs evaluated by `cs_cull_clusters`.
    pub total_tested: u32,
}

/// 96-byte uniform block supplying Hi-Z depth-pyramid projection & parameters to `cs_cull_clusters`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuHiZCullUniforms {
    /// Combined `projection * view` matrix that rendered the bound Hi-Z depth buffer.
    pub hiz_view_proj: [[f32; 4]; 4],
    /// `[hiz_mip0_width, hiz_mip0_height, max_mip_level, depth_bias]`.
    pub hiz_size_mips_bias: [f32; 4],
    /// `[enabled (0/1), temporal_edge_guard (0/1), 0, 0]`.
    pub hiz_flags: [u32; 4],
}

/// 16-byte atomic GPU Hi-Z occlusion telemetry counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuHiZCullStats {
    /// Clusters rejected because `z_min > hiz_max_z + depth_bias`.
    pub culled_hiz: u32,
    /// Clusters evaluated against the Hi-Z pyramid (after frustum + backface + LOD).
    pub tested_hiz: u32,
    /// Tested clusters conservatively kept (crossed near plane or viewport edge).
    pub skipped_conservative: u32,
    /// Reserved alignment padding.
    pub reserved: u32,
}

const _: () = assert!(size_of::<GpuClusterBounds>() == 64);
const _: () = assert!(align_of::<GpuClusterBounds>() == 16);
const _: () = assert!(size_of::<GpuClusterInstance>() == 96);
const _: () = assert!(align_of::<GpuClusterInstance>() == 16);
const _: () = assert!(size_of::<GpuClusterDrawDesc>() == 16);
const _: () = assert!(size_of::<GpuDrawIndexedIndirectArgs>() == 20);
const _: () = assert!(size_of::<GpuDrawIndirectArgs>() == 16);
const _: () = assert!(size_of::<GpuVisibleClusterDraw>() == 32);
const _: () = assert!(size_of::<GpuClusterDagNode>() == 16);
const _: () = assert!(size_of::<GpuClusterDagWorkItem>() == 8);
const _: () = assert!(size_of::<GpuHierarchyCullUniforms>() == 112);
const _: () = assert!(align_of::<GpuHierarchyCullUniforms>() == 16);
const _: () = assert!(size_of::<GpuHierarchyPassUniforms>() == 32);
const _: () = assert!(align_of::<GpuHierarchyPassUniforms>() == 16);
const _: () = assert!(size_of::<GpuHierarchyCullLevelStats>() == 32);
const _: () = assert!(size_of::<GpuClusterCullUniforms>() == 112);
const _: () = assert!(size_of::<GpuClusterCullStats>() == 32);
const _: () = assert!(size_of::<GpuHiZCullUniforms>() == 96);
const _: () = assert!(align_of::<GpuHiZCullUniforms>() == 16);
const _: () = assert!(size_of::<GpuHiZCullStats>() == 16);

// ============================================================================
// 2. CPU Clustered Mesh & Multi-Level DAG Builder
// ============================================================================

/// 32-byte interleaved vertex matching `FluidFluxFullPbrProps` (`pos, normal, uv`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClusterVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

const _: () = assert!(size_of::<ClusterVertex>() == 32);

impl ClusterVertex {
    /// Vertex attributes (`@location(0..=2)`) compatible with standard PBR vertex shaders.
    pub const ATTRIBS: [wgpu::VertexAttribute; 3] = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x2,
        },
    ];

    /// `wgpu::VertexBufferLayout` for [`ClusterVertex`] (`array_stride = 32`).
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

/// CPU-side metadata for one Nanite meshlet cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterMeta {
    pub bounds_center: [f32; 3],
    pub bounds_radius: f32,
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
    pub parent_center: [f32; 3],
    pub parent_radius: f32,
    pub self_error: f32,
    pub parent_error: f32,
    pub first_index: u32,
    pub index_count: u32,
    pub unique_vertex_count: u32,
    pub lod_level: u32,
    pub parent_cluster: Option<u32>,
}

impl ClusterMeta {
    /// Convert to packed 64-byte [`GpuClusterBounds`].
    #[must_use]
    pub const fn to_gpu(&self) -> GpuClusterBounds {
        GpuClusterBounds::new(
            self.bounds_center,
            self.bounds_radius,
            self.cone_axis,
            self.cone_cutoff,
            self.parent_center,
            self.parent_radius,
            self.self_error,
            self.parent_error,
            self.first_index,
            self.index_count,
            self.lod_level,
            0,
        )
    }
}

/// Configuration for [`ClusterDagBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterBuildConfig {
    /// Maximum triangles per cluster (default `128`).
    pub max_tris_per_cluster: usize,
    /// Maximum unique vertices per cluster (default `128`).
    pub max_verts_per_cluster: usize,
    /// Maximum LOD hierarchy levels to generate (default `4`).
    pub max_lod_levels: usize,
    /// Target child clusters merged per simplified parent cluster (default `4`).
    pub group_size: usize,
    /// Nanite-style parents (default `false`): simplify each group to about half its triangles
    /// (best effort, border locked) and split the result into as many `<= max_tris` parent
    /// clusters as needed, all sharing the group's bounding sphere and error. Groups of meshes
    /// with many locked borders (architecture, split-vertex props) then still reduce, where the
    /// single-parent mode needs a full `group_size : 1` reduction or drops the group.
    pub parent_split: bool,
}

impl Default for ClusterBuildConfig {
    fn default() -> Self {
        Self {
            max_tris_per_cluster: MAX_MESHLET_TRIS,
            max_verts_per_cluster: MAX_MESHLET_VERTS,
            max_lod_levels: DEFAULT_MAX_LOD_LEVELS,
            group_size: DEFAULT_CLUSTER_GROUP_SIZE,
            parent_split: false,
        }
    }
}

/// Build-time diagnostics for the parent/child DAG produced by [`ClusterDagBuilder`].
///
/// The builder makes the hierarchy **complete**: every cluster below the top LOD level has
/// exactly one parent. When a group cannot be simplified by QEM (or is a spatial singleton), a
/// per-child *pass-through parent* — the same triangles at the next LOD level with a slightly
/// larger, strictly monotonic error — is emitted instead, so no interior node is left as a
/// `ROOT_PARENT_ERROR` root that the LOD cut can never remove.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterDagBuildDiagnostics {
    /// Multi-cluster groups that were offered to QEM simplification (including pair retries).
    pub groups_attempted: u64,
    /// Groups whose QEM simplification produced a parent cluster.
    pub groups_simplified: u64,
    /// Groups that failed as a whole and were retried as pairs.
    pub pair_fallback_groups: u64,
    /// Pairs that were successfully simplified after a group fallback.
    pub pair_fallbacks_simplified: u64,
    /// Parents emitted as an unchanged copy of one child (singleton / failed simplification).
    pub pass_through_parents: u64,
    /// Child -> parent links written (every non-root cluster has exactly one).
    pub parent_links: u64,
}

/// Structural summary of a [`ClusteredMesh`] DAG.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterDagStats {
    /// Total cluster nodes across all levels.
    pub cluster_count: u32,
    /// Child -> parent links (one per non-root cluster).
    pub edge_count: u32,
    /// Clusters with `parent_cluster == None` (the valid hierarchy roots).
    pub root_count: u32,
    /// Clusters with no children (the valid hierarchy leaves; must all be LOD0).
    pub leaf_count: u32,
    /// Nodes per LOD level.
    pub nodes_by_lod: Vec<u32>,
    /// Root nodes per LOD level (`parent_cluster == None`).
    pub roots_by_lod: Vec<u32>,
    /// Leaf nodes per LOD level.
    pub leaves_by_lod: Vec<u32>,
    /// Child -> parent links that leave a given LOD level.
    pub parent_edges_by_lod: Vec<u32>,
    /// Maximum number of children of any one parent.
    pub max_children_per_parent: u32,
}

/// Clustered multi-LOD mesh ready for zero-copy upload to [`NaniteClusterCullerGpu`].
#[derive(Clone, Debug, Default)]
pub struct ClusteredMesh {
    /// Global vertices (100% of original LOD0 vertices preserved verbatim).
    pub vertices: Vec<ClusterVertex>,
    /// Contiguous reordered `u32` triangle indices across all LOD levels.
    pub indices: Vec<u32>,
    /// Cluster descriptors ordered `LOD0`, then `LOD1`, then `LOD2`, etc.
    pub clusters: Vec<ClusterMeta>,
    /// Packed 64-byte [`GpuClusterBounds`] matching `clusters` 1:1.
    pub gpu_clusters: Vec<GpuClusterBounds>,
    /// Number of LOD levels present (`>= 1` for non-empty meshes).
    pub lod_count: u32,
    /// Cluster count per LOD level.
    pub lod_cluster_counts: Vec<u32>,
    /// Triangle count per LOD level (`lod_triangle_counts[0] == original triangle count`).
    pub lod_triangle_counts: Vec<u32>,
    /// Local bounding sphere center of the full mesh.
    pub mesh_center: [f32; 3],
    /// Local bounding sphere radius of the full mesh.
    pub mesh_radius: f32,
}

/// Names the code that builds clusters, for the names of files that keep what it built.
#[must_use]
pub fn cook_id() -> u64 {
    let code: [&[u8]; 2] = [include_bytes!("nanite_cluster_gpu.rs"), include_bytes!("cluster_carry.rs")];
    code.iter().flat_map(|c| c.iter()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

impl ClusteredMesh {
    /// Total clusters across all LOD levels.
    #[inline]
    #[must_use]
    pub fn total_clusters(&self) -> usize {
        self.clusters.len()
    }

    /// Number of triangles in full-detail LOD0 (`0` if empty).
    #[inline]
    #[must_use]
    pub fn lod0_triangle_count(&self) -> u32 {
        self.lod_triangle_counts.first().copied().unwrap_or(0)
    }

    /// Slice of full-detail LOD0 clusters.
    #[inline]
    #[must_use]
    pub fn lod0_clusters(&self) -> &[ClusterMeta] {
        let count = self.lod_cluster_counts.first().copied().unwrap_or(0) as usize;
        &self.clusters[..count.min(self.clusters.len())]
    }

    /// Ready-to-upload slice of 64-byte [`GpuClusterBounds`].
    #[inline]
    #[must_use]
    pub fn to_gpu_clusters(&self) -> &[GpuClusterBounds] {
        &self.gpu_clusters
    }

    /// Collect per-level structural DAG statistics.
    ///
    /// `roots_by_lod` is the histogram of clusters with `parent_cluster == None`. A complete
    /// hierarchy (see [`Self::validate_cluster_dag`]) has roots only at the top LOD level.
    #[must_use]
    pub fn cluster_dag_stats(&self) -> ClusterDagStats {
        let levels = self.lod_count.max(1) as usize;
        let mut nodes_by_lod = vec![0u32; levels];
        let mut roots_by_lod = vec![0u32; levels];
        let mut parent_edges_by_lod = vec![0u32; levels];
        let mut child_counts = vec![0u32; self.clusters.len()];
        let mut edge_count = 0u32;

        for (i, c) in self.clusters.iter().enumerate() {
            let l = (c.lod_level as usize).min(levels - 1);
            nodes_by_lod[l] += 1;
            match c.parent_cluster {
                None => roots_by_lod[l] += 1,
                Some(p) => {
                    edge_count += 1;
                    parent_edges_by_lod[l] += 1;
                    if let Some(slot) = child_counts.get_mut(p as usize) {
                        *slot += 1;
                    }
                    let _ = i;
                }
            }
        }
        let mut leaves_by_lod = vec![0u32; levels];
        let mut leaf_count = 0u32;
        for (i, c) in self.clusters.iter().enumerate() {
            if child_counts[i] == 0 {
                leaf_count += 1;
                let l = (c.lod_level as usize).min(levels - 1);
                leaves_by_lod[l] += 1;
            }
        }
        let max_children_per_parent = child_counts.iter().copied().max().unwrap_or(0);
        ClusterDagStats {
            cluster_count: self.clusters.len() as u32,
            edge_count,
            root_count: roots_by_lod.iter().sum(),
            leaf_count,
            nodes_by_lod,
            roots_by_lod,
            leaves_by_lod,
            parent_edges_by_lod,
            max_children_per_parent,
        }
    }

    /// Validate the structural parent/child invariants of this cluster DAG.
    ///
    /// Checks, for every node: the parent index is in range; the parent is exactly one LOD level
    /// above its child; `child.parent_error == parent.self_error`; the parent's sphere encloses
    /// the child's sphere (so projected parent error cannot be smaller); projected error is
    /// monotone non-decreasing upward; only top-level nodes are roots and their `parent_error`
    /// is [`ROOT_PARENT_ERROR`]; every non-root has a parent (no `ROOT_PARENT_ERROR` interior
    /// nodes); leaves are exactly the LOD0 clusters; and the parent chain terminates.
    ///
    /// Returns the structural [`ClusterDagStats`] on success, or a description of the first
    /// violation.
    pub fn validate_cluster_dag(&self) -> Result<ClusterDagStats, String> {
        let stats = self.cluster_dag_stats();
        let n = self.clusters.len();
        if n == 0 {
            return Err("cluster DAG is empty".into());
        }
        if self.lod_count == 0 || self.lod_count as usize != self.lod_cluster_counts.len() {
            return Err(format!(
                "lod_count {} does not match lod_cluster_counts len {}",
                self.lod_count,
                self.lod_cluster_counts.len()
            ));
        }
        let top = (self.lod_count - 1) as u32;
        let mut child_counts = vec![0u32; n];
        for (i, c) in self.clusters.iter().enumerate() {
            if c.lod_level > top {
                return Err(format!(
                    "cluster {i} lod_level {} is above top level {top}",
                    c.lod_level
                ));
            }
            match c.parent_cluster {
                None => {
                    if c.lod_level != top {
                        return Err(format!(
                            "interior root: cluster {i} at LOD{} has no parent (top LOD is {top}); \
                             its parent_error is ROOT_PARENT_ERROR so LOD culling can never remove it",
                            c.lod_level
                        ));
                    }
                    if c.parent_error.to_bits() != ROOT_PARENT_ERROR.to_bits() {
                        return Err(format!(
                            "top-level root {i} has parent_error {} != ROOT_PARENT_ERROR",
                            c.parent_error
                        ));
                    }
                }
                Some(p) => {
                    let p = p as usize;
                    if p >= n {
                        return Err(format!("cluster {i} parent {p} out of range ({n})"));
                    }
                    let parent = &self.clusters[p];
                    child_counts[p] += 1;
                    if parent.lod_level != c.lod_level + 1 {
                        return Err(format!(
                            "cluster {i} LOD{} has parent {p} at LOD{} (must be exactly one above)",
                            c.lod_level, parent.lod_level
                        ));
                    }
                    if c.parent_error.to_bits() != parent.self_error.to_bits() {
                        return Err(format!(
                            "cluster {i} parent_error {} != parent {p} self_error {}",
                            c.parent_error, parent.self_error
                        ));
                    }
                    if c.parent_error.to_bits() == ROOT_PARENT_ERROR.to_bits() {
                        return Err(format!(
                            "non-root cluster {i} carries ROOT_PARENT_ERROR"
                        ));
                    }
                    if !(c.self_error <= parent.self_error) {
                        return Err(format!(
                            "cluster {i} self_error {} > parent {p} self_error {}",
                            c.self_error, parent.self_error
                        ));
                    }
                    let cc = Vec3::from_array(c.bounds_center);
                    let pc = Vec3::from_array(c.parent_center);
                    let dist = cc.distance(pc);
                    if dist + c.bounds_radius > c.parent_radius + 1e-3 {
                        return Err(format!(
                            "child {i} sphere (center dist {dist} + r {}) is not enclosed by \
                             parent {p} sphere radius {}",
                            c.bounds_radius, c.parent_radius
                        ));
                    }
                    if (pc - Vec3::from_array(parent.bounds_center)).length() > 1e-3
                        || (c.parent_radius - parent.bounds_radius).abs() > 1e-3
                    {
                        return Err(format!(
                            "child {i} parent sphere does not equal parent {p} bounds sphere"
                        ));
                    }
                }
            }
            // Parent chain must terminate at a root.
            let mut cur = Some(i);
            let mut hops = 0usize;
            while let Some(cid) = cur {
                cur = self.clusters[cid].parent_cluster.map(|p| p as usize);
                hops += 1;
                if hops > self.lod_count as usize + 1 {
                    return Err(format!("parent chain starting at cluster {i} does not terminate"));
                }
            }
        }
        for (i, c) in self.clusters.iter().enumerate() {
            if child_counts[i] == 0 && c.lod_level != 0 {
                return Err(format!(
                    "cluster {i} at LOD{} has no children (leaves must be LOD0)",
                    c.lod_level
                ));
            }
            if c.lod_level == 0 && child_counts[i] != 0 {
                return Err(format!("LOD0 cluster {i} has children"));
            }
        }
        Ok(stats)
    }

    /// Upload global vertex and reordered index buffers to `device`.
    ///
    /// Both buffers include `STORAGE` usage alongside `VERTEX` / `INDEX` so callers can use either
    /// standard `set_vertex_buffer`/`set_index_buffer` (`multi_draw_indexed_indirect`) or
    /// 1-draw vertex pulling (`draw_indirect`).
    #[must_use]
    pub fn upload_geometry_buffers(
        &self,
        device: &wgpu::Device,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let dummy_vert = [ClusterVertex::default()];
        let vert_slice = if self.vertices.is_empty() {
            &dummy_vert[..]
        } else {
            &self.vertices
        };
        let dummy_idx = [0u32, 0u32, 0u32];
        let idx_slice = if self.indices.is_empty() {
            &dummy_idx[..]
        } else {
            &self.indices
        };

        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_cluster_vb")),
            contents: bytemuck::cast_slice(vert_slice),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_cluster_ib")),
            contents: bytemuck::cast_slice(idx_slice),
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        });
        (vb, ib)
    }
}

/// CPU-side extraction of the validated cluster DAG into GPU-resident topology buffers.
///
/// Only the **structure** is prepared here: per-node parent index, a contiguous child-index
/// list, per-LOD node counts and the top-level root set. No visibility/LOD decision is made on
/// the host: `cs_hierarchy_cull_clusters` evaluates the frustum, error, backface and cut
/// predicates itself from this topology + the cluster metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterDagGpuTopology {
    /// One entry per cluster (same order as [`ClusteredMesh::clusters`]).
    pub nodes: Vec<GpuClusterDagNode>,
    /// Contiguous child-index list referenced by `GpuClusterDagNode::{first_child, child_count}`.
    /// Children of each parent appear in ascending cluster-index order.
    pub child_indices: Vec<u32>,
    /// Top-level roots in ascending cluster-index order.
    pub roots: Vec<u32>,
    /// Nodes per LOD level (same as [`ClusterDagStats::nodes_by_lod`]).
    pub nodes_by_lod: Vec<u32>,
    /// Highest cluster LOD level (`lod_count - 1`).
    pub max_lod_level: u32,
    /// Maximum number of children of one parent.
    pub max_children_per_parent: u32,
}

impl ClusterDagGpuTopology {
    /// Build the GPU topology from a *validated* [`ClusteredMesh`] DAG.
    ///
    /// Returns the structural validation error if the DAG is incomplete (interior roots,
    /// missing closure, non-monotone error, non-enclosing parent spheres, ...).
    pub fn from_mesh(mesh: &ClusteredMesh) -> Result<Self, NaniteClusterError> {
        let stats = mesh
            .validate_cluster_dag()
            .map_err(NaniteClusterError::InvalidInput)?;
        let n = mesh.clusters.len();
        let mut child_counts = vec![0u32; n];
        let mut roots = Vec::with_capacity(stats.root_count as usize);
        for (i, c) in mesh.clusters.iter().enumerate() {
            match c.parent_cluster {
                Some(parent) => child_counts[parent as usize] += 1,
                None => roots.push(i as u32),
            }
        }
        let mut first_child = vec![0u32; n];
        let mut edges = 0u32;
        for (i, count) in child_counts.iter().copied().enumerate() {
            first_child[i] = edges;
            edges += count;
        }
        if edges as usize != stats.edge_count as usize {
            return Err(NaniteClusterError::InvalidInput(format!(
                "DAG topology edge count {edges} != validated edge count {}",
                stats.edge_count
            )));
        }
        let mut write_cursor = first_child.clone();
        let mut child_indices = vec![0u32; edges as usize];
        for (i, c) in mesh.clusters.iter().enumerate() {
            if let Some(parent) = c.parent_cluster {
                let slot = &mut write_cursor[parent as usize];
                child_indices[*slot as usize] = i as u32;
                *slot += 1;
            }
        }
        let nodes: Vec<GpuClusterDagNode> = (0..n)
            .map(|i| {
                let is_root = mesh.clusters[i].parent_cluster.is_none();
                GpuClusterDagNode {
                    parent: mesh.clusters[i].parent_cluster.unwrap_or(u32::MAX),
                    first_child: first_child[i],
                    child_count: child_counts[i],
                    flags: if is_root {
                        GpuClusterDagNode::FLAG_ROOT
                    } else {
                        0
                    },
                }
            })
            .collect();
        Ok(Self {
            nodes,
            child_indices,
            roots,
            nodes_by_lod: stats.nodes_by_lod,
            max_lod_level: mesh.lod_count.saturating_sub(1),
            max_children_per_parent: stats.max_children_per_parent,
        })
    }

    /// Number of DAG nodes.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// Number of child adjacency edges.
    #[inline]
    #[must_use]
    pub fn child_index_count(&self) -> u32 {
        self.child_indices.len() as u32
    }
}

/// Real 128-triangle Morton spatial clusterer and multi-level LOD DAG builder.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClusterDagBuilder;

impl ClusterDagBuilder {
    /// Partition an indexed triangle mesh into spatially coherent 128-triangle Morton clusters
    /// and construct a watertight multi-level LOD cluster DAG using default settings.
    #[must_use]
    pub fn build(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> ClusteredMesh {
        Self::build_with_config(
            &ClusterBuildConfig::default(),
            positions,
            normals,
            uvs,
            indices,
        )
    }

    /// Partition and build a cluster DAG with explicit [`ClusterBuildConfig`].
    #[must_use]
    pub fn build_with_config(
        config: &ClusterBuildConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> ClusteredMesh {
        match Self::try_build_with_config(config, positions, normals, uvs, indices) {
            Ok(mesh) => mesh,
            Err(_) => ClusteredMesh::default(),
        }
    }

    /// Validating builder returning [`NaniteClusterError`] on empty or out-of-bounds input.
    pub fn try_build(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<ClusteredMesh, NaniteClusterError> {
        Self::try_build_with_config(
            &ClusterBuildConfig::default(),
            positions,
            normals,
            uvs,
            indices,
        )
    }

    /// Validating builder with explicit [`ClusterBuildConfig`].
    pub fn try_build_with_config(
        config: &ClusterBuildConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<ClusteredMesh, NaniteClusterError> {
        Self::try_build_with_diagnostics(config, positions, normals, uvs, indices)
            .map(|(mesh, _)| mesh)
    }

    /// Validating builder that also returns [`ClusterDagBuildDiagnostics`] (how many groups were
    /// QEM-simplified, how many pass-through parents were needed, ...).
    pub fn try_build_with_diagnostics(
        config: &ClusterBuildConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<(ClusteredMesh, ClusterDagBuildDiagnostics), NaniteClusterError> {
        Self::build_any(config, positions, normals, uvs, None, indices).map(|(m, d, _)| (m, d))
    }

    /// Like [`Self::try_build_with_config`] with `parent_split`, for meshes full of hard edges and
    /// seams (houses, props): places are simplified as a whole and every triangle corner carries
    /// its normal, uv and look along. `looks` says which vertices look alike (material, colour).
    ///
    /// Coarser levels may need vertices that did not exist. They are listed as `[place, skin]`:
    /// vertex `positions.len() + k` stands where vertex `place` stands and looks like `skin`; both
    /// may be earlier ones of the list. Add them to the vertex buffer in that order.
    pub fn try_build_carrying(
        config: &ClusterBuildConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        looks: &[u32],
        indices: &[u32],
    ) -> Result<(ClusteredMesh, Vec<[u32; 2]>), NaniteClusterError> {
        if looks.len() != positions.len() {
            return Err(NaniteClusterError::InvalidInput("one look per vertex".into()));
        }
        Self::build_any(config, positions, normals, uvs, Some(looks), indices).map(|(m, _, made)| (m, made))
    }

    #[allow(clippy::type_complexity)]
    fn build_any(
        config: &ClusterBuildConfig,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        looks: Option<&[u32]>,
        indices: &[u32],
    ) -> Result<(ClusteredMesh, ClusterDagBuildDiagnostics, Vec<[u32; 2]>), NaniteClusterError> {
        let mut looks = looks.map(<[u32]>::to_vec);
        let mut made: Vec<[u32; 2]> = Vec::new();
        if positions.is_empty() || indices.len() < 3 {
            return Err(NaniteClusterError::InvalidInput(
                "mesh must contain at least 1 vertex and 1 triangle".into(),
            ));
        }
        let max_tris = config.max_tris_per_cluster.clamp(1, MAX_MESHLET_TRIS);
        let max_verts = config.max_verts_per_cluster.clamp(3, MAX_MESHLET_VERTS);
        let max_levels = config.max_lod_levels.max(1);
        let group_size = config.group_size.clamp(2, 8);

        let vert_count = positions.len();
        let mut vertices = Vec::with_capacity(vert_count);
        let mut pos_vec = Vec::with_capacity(vert_count);
        for i in 0..vert_count {
            let p = positions[i];
            let p_v = Vec3::from_array(p);
            if !p_v.is_finite() {
                return Err(NaniteClusterError::InvalidInput(format!(
                    "non-finite position at vertex {i}"
                )));
            }
            let raw_n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let n_v = Vec3::from_array(raw_n);
            let n = if n_v.is_finite() && n_v.length_squared() > 1e-10 {
                n_v.normalize().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
            let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            vertices.push(ClusterVertex {
                pos: p,
                normal: n,
                uv,
            });
            pos_vec.push(p_v);
        }

        let tri_count = indices.len() / 3;
        let mut raw_tris = Vec::with_capacity(tri_count);
        for chunk in indices.chunks_exact(3) {
            let [a, b, c] = [chunk[0], chunk[1], chunk[2]];
            if a as usize >= vert_count || b as usize >= vert_count || c as usize >= vert_count {
                return Err(NaniteClusterError::InvalidInput(format!(
                    "triangle index out of bounds ({a}, {b}, {c}) >= {vert_count}"
                )));
            }
            raw_tris.push([a, b, c]);
        }

        let (mesh_center_v, mesh_radius) = compute_bounding_sphere(&pos_vec);

        let mut topo = if looks.is_some() { exact_topology(&pos_vec) } else { compute_positional_topology(&pos_vec, &raw_tris, mesh_radius) };

        // 1. Sort LOD0 triangles along 30-bit 3D Morton Z-order curve over centroids.
        let sorted_tris = if looks.is_some() { fine_sort_triangles(&raw_tris, &pos_vec, &topo.pos_ids) } else { morton_sort_triangles(&raw_tris, &pos_vec) };

        // 2. Pack spatially coherent LOD0 clusters (<= max_tris, <= max_verts).
        let mut all_indices: Vec<u32> = Vec::with_capacity(raw_tris.len() * 6);
        let mut clusters: Vec<ClusterMeta> = Vec::new();
        let mut cluster_tris_store: Vec<Vec<[u32; 3]>> = Vec::new();

        let mut vert_stamp = vec![0u32; vert_count];
        let mut stamp = 1u32;
        let mut cur_tris: Vec<[u32; 3]> = Vec::with_capacity(max_tris);
        let mut cur_unique_verts: usize = 0;

        for tri in sorted_tris {
            let new_verts = count_new_stamped_verts(tri, &vert_stamp, stamp);
            if !cur_tris.is_empty()
                && (cur_tris.len() >= max_tris || cur_unique_verts + new_verts > max_verts)
            {
                push_cluster(
                    &cur_tris,
                    &pos_vec,
                    0,
                    0.0,
                    cur_unique_verts as u32,
                    &mut all_indices,
                    &mut clusters,
                    &mut cluster_tris_store,
                );
                cur_tris.clear();
                cur_unique_verts = 0;
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    vert_stamp.fill(0);
                    stamp = 1;
                }
            }

            let added = stamp_tri_verts(tri, &mut vert_stamp, stamp);
            cur_unique_verts += added;
            cur_tris.push(tri);
        }

        if !cur_tris.is_empty() {
            push_cluster(
                &cur_tris,
                &pos_vec,
                0,
                0.0,
                cur_unique_verts as u32,
                &mut all_indices,
                &mut clusters,
                &mut cluster_tris_store,
            );
        }

        let lod0_clusters = clusters.len() as u32;
        let lod0_tris = raw_tris.len() as u32;
        let mut lod_cluster_counts = vec![lod0_clusters];
        let mut lod_triangle_counts = vec![lod0_tris];

        // 3. Build positional canonical IDs + open boundary & UV-seam locks.

        // 4. Iteratively build LOD1, LOD2, ... via spatial cluster grouping + boundary-locked QEM.
        let mut current_level_indices: Vec<usize> = (0..clusters.len()).collect();
        let mut pos_ref_stamp = vec![0u32; topo.num_pos_ids];
        let mut pos_ref_counts = vec![0u32; topo.num_pos_ids];
        let mut ref_stamp = 1u32;
        let mut diagnostics = ClusterDagBuildDiagnostics::default();

        for lod_level in 1..max_levels {
            if current_level_indices.len() < 2 {
                break;
            }

            // Count how many distinct clusters at `lod_level - 1` reference each canonical `pos_id`.
            pos_ref_counts.fill(0);
            for &cid in &current_level_indices {
                ref_stamp = ref_stamp.wrapping_add(1);
                if ref_stamp == 0 {
                    pos_ref_stamp.fill(0);
                    ref_stamp = 1;
                }
                for &[a, b, c] in &cluster_tris_store[cid] {
                    for v in [a, b, c] {
                        let pid = topo.pos_ids[v as usize] as usize;
                        if pos_ref_stamp[pid] != ref_stamp {
                            pos_ref_stamp[pid] = ref_stamp;
                            pos_ref_counts[pid] += 1;
                        }
                    }
                }
            }

            // Order current-level clusters along Morton curve and pack tight spatial groups.
            let groups =
                build_spatial_cluster_groups(&current_level_indices, &clusters, group_size);
            let mut next_level_indices: Vec<usize> = Vec::new();
            let mut next_level_tris: u32 = 0;

            if let Some(looks) = &mut looks {
                let done: Vec<_> = {
                    let skins = Skins { vertices: &vertices, looks, places: &topo.pos_ids, touching: &pos_ref_counts };
                    halve_cluster_groups(&groups, &cluster_tris_store, skins)
                };
                for (group, simpler) in done {
                    let Some((tris, step)) = simpler else { continue };
                    let mut have: HashMap<(u32, u32), u32> = HashMap::new();
                    let tris: Vec<[u32; 3]> = tris
                        .into_iter()
                        .map(|t| {
                            t.map(|c| match c {
                                Corner::Old(v) => v,
                                Corner::New { at, skin } => *have.entry((at, skin)).or_insert_with(|| {
                                    let v = ClusterVertex { pos: vertices[at as usize].pos, ..vertices[skin as usize] };
                                    vertices.push(v);
                                    pos_vec.push(Vec3::from_array(v.pos));
                                    topo.pos_ids.push(topo.pos_ids[at as usize]);
                                    looks.push(looks[skin as usize]);
                                    made.push([at, skin]);
                                    vertices.len() as u32 - 1
                                }),
                            })
                        })
                        .collect();
                    let child = group.iter().map(|&c| clusters[c].self_error).fold(0.0f32, f32::max);
                    commit_split_parents(
                        group,
                        &tris,
                        child + step.max(1e-5),
                        &pos_vec,
                        max_tris,
                        max_verts,
                        lod_level as u32,
                        &mut all_indices,
                        &mut clusters,
                        &mut cluster_tris_store,
                        &mut next_level_tris,
                        &mut next_level_indices,
                    );
                }
                if next_level_indices.is_empty() {
                    break;
                }
                lod_cluster_counts.push(next_level_indices.len() as u32);
                lod_triangle_counts.push(next_level_tris);
                current_level_indices = next_level_indices;
                continue;
            }

            for group in groups {
                if group.len() >= 2 && config.parent_split {
                    let _ = try_build_split_parents(
                        &group,
                        &pos_vec,
                        &topo,
                        &pos_ref_counts,
                        max_tris,
                        max_verts,
                        mesh_radius,
                        lod_level as u32,
                        &mut all_indices,
                        &mut clusters,
                        &mut cluster_tris_store,
                        &mut next_level_tris,
                        &mut next_level_indices,
                    );
                    continue;
                }
                if group.len() >= 2 {
                    diagnostics.groups_attempted += 1;
                    if try_build_parent_cluster(
                        &group,
                        &pos_vec,
                        &topo,
                        &pos_ref_counts,
                        max_tris,
                        max_verts,
                        mesh_radius,
                        lod_level as u32,
                        &mut all_indices,
                        &mut clusters,
                        &mut cluster_tris_store,
                        &mut next_level_tris,
                        &mut next_level_indices,
                    )
                    .is_some()
                    {
                        diagnostics.groups_simplified += 1;
                        continue;
                    }
                }

                // If a 3..=4-cluster group hit boundary lock saturation, fall back to pairs of 2.
                if group.len() > 2 {
                    diagnostics.pair_fallback_groups += 1;
                    for pair in group.chunks(2) {
                        if pair.len() == 2 {
                            diagnostics.groups_attempted += 1;
                            if try_build_parent_cluster(
                                pair,
                                &pos_vec,
                                &topo,
                                &pos_ref_counts,
                                max_tris,
                                max_verts,
                                mesh_radius,
                                lod_level as u32,
                                &mut all_indices,
                                &mut clusters,
                                &mut cluster_tris_store,
                                &mut next_level_tris,
                                &mut next_level_indices,
                            )
                            .is_some()
                            {
                                diagnostics.pair_fallbacks_simplified += 1;
                                continue;
                            }
                        }
                        // A failed pair (or a leftover singleton) keeps the hierarchy complete
                        // with one unchanged pass-through parent per child.
                        for &cid in pair {
                            pass_through_parent(
                                cid,
                                &pos_vec,
                                lod_level as u32,
                                mesh_radius,
                                &mut all_indices,
                                &mut clusters,
                                &mut cluster_tris_store,
                                &mut next_level_tris,
                                &mut next_level_indices,
                            );
                            diagnostics.pass_through_parents += 1;
                        }
                    }
                } else {
                    // A spatial singleton (or a failed pairing) becomes an unchanged copy at the
                    // next LOD level so that its error stays monotonic and it is cullable.
                    for &cid in &group {
                        pass_through_parent(
                            cid,
                            &pos_vec,
                            lod_level as u32,
                            mesh_radius,
                            &mut all_indices,
                            &mut clusters,
                            &mut cluster_tris_store,
                            &mut next_level_tris,
                            &mut next_level_indices,
                        );
                        diagnostics.pass_through_parents += 1;
                    }
                }
            }

            if next_level_indices.is_empty() {
                break;
            }
            // Every cluster that entered this level must have exactly one parent now.
            debug_assert!(current_level_indices
                .iter()
                .all(|&cid| clusters[cid].parent_cluster.is_some()));
            lod_cluster_counts.push(next_level_indices.len() as u32);
            lod_triangle_counts.push(next_level_tris);
            current_level_indices = next_level_indices;
        }

        diagnostics.parent_links = clusters
            .iter()
            .filter(|c| c.parent_cluster.is_some())
            .count() as u64;

        let gpu_clusters: Vec<GpuClusterBounds> =
            clusters.iter().map(ClusterMeta::to_gpu).collect();
        let lod_count = lod_cluster_counts.len() as u32;

        Ok((
            ClusteredMesh {
                vertices,
                indices: all_indices,
                clusters,
                gpu_clusters,
                lod_count,
                lod_cluster_counts,
                lod_triangle_counts,
                mesh_center: mesh_center_v.to_array(),
                mesh_radius,
            },
            diagnostics,
            made,
        ))
    }
}

// ----------------------------------------------------------------------------
// 2A. Morton Z-Order Sort, Bounding Sphere & Normal Cone Geometry
// ----------------------------------------------------------------------------

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x03FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Compute 30-bit 3D Morton / Z-order code for quantized `x, y, z in 0..1024`.
#[inline]
#[must_use]
pub fn morton3d_10bit(x: u32, y: u32, z: u32) -> u32 {
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

#[inline]
fn quantize_to_10bit(val: f32, min: f32, inv_extent: f32) -> u32 {
    let t = ((val - min) * inv_extent).clamp(0.0, 1.0);
    (t * 1023.0).round() as u32
}

fn morton_sort_triangles(tris: &[[u32; 3]], positions: &[Vec3]) -> Vec<[u32; 3]> {
    if tris.len() <= 1 {
        return tris.to_vec();
    }

    let mut min_c = Vec3::splat(f32::MAX);
    let mut max_c = Vec3::splat(f32::MIN);
    let mut centroids = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let centroid =
            (positions[a as usize] + positions[b as usize] + positions[c as usize]) * (1.0 / 3.0);
        min_c = min_c.min(centroid);
        max_c = max_c.max(centroid);
        centroids.push(centroid);
    }

    let extent = (max_c - min_c).max(Vec3::splat(1e-6));
    let inv_extent = Vec3::new(1.0 / extent.x, 1.0 / extent.y, 1.0 / extent.z);

    let mut keyed: Vec<(u32, usize)> = centroids
        .iter()
        .enumerate()
        .map(|(idx, &c)| {
            let qx = quantize_to_10bit(c.x, min_c.x, inv_extent.x);
            let qy = quantize_to_10bit(c.y, min_c.y, inv_extent.y);
            let qz = quantize_to_10bit(c.z, min_c.z, inv_extent.z);
            (morton3d_10bit(qx, qy, qz), idx)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));

    keyed.into_iter().map(|(_, idx)| tris[idx]).collect()
}

#[inline]
fn count_new_stamped_verts(tri: [u32; 3], stamps: &[u32], stamp: u32) -> usize {
    let [a, b, c] = tri;
    let mut n = usize::from(stamps[a as usize] != stamp);
    if b != a && stamps[b as usize] != stamp {
        n += 1;
    }
    if c != a && c != b && stamps[c as usize] != stamp {
        n += 1;
    }
    n
}

#[inline]
fn stamp_tri_verts(tri: [u32; 3], stamps: &mut [u32], stamp: u32) -> usize {
    let mut added = 0;
    for v in tri {
        let slot = &mut stamps[v as usize];
        if *slot != stamp {
            *slot = stamp;
            added += 1;
        }
    }
    added
}

/// Ritter + centroid tightened bounding sphere (guaranteed zero-false-negative enclosure).
fn compute_bounding_sphere(points: &[Vec3]) -> (Vec3, f32) {
    if points.is_empty() {
        return (Vec3::ZERO, 0.0);
    }

    // 1. Ritter's extreme-axis initial sphere + expansion
    let mut min_idx = [0usize; 3];
    let mut max_idx = [0usize; 3];
    for (i, &p) in points.iter().enumerate().skip(1) {
        for axis in 0..3 {
            if p[axis] < points[min_idx[axis]][axis] {
                min_idx[axis] = i;
            }
            if p[axis] > points[max_idx[axis]][axis] {
                max_idx[axis] = i;
            }
        }
    }

    let mut best_span = -1.0_f32;
    let mut best_pair = (0usize, 0usize);
    for axis in 0..3 {
        let span = points[max_idx[axis]].distance_squared(points[min_idx[axis]]);
        if span > best_span {
            best_span = span;
            best_pair = (min_idx[axis], max_idx[axis]);
        }
    }

    let mut r_center = (points[best_pair.0] + points[best_pair.1]) * 0.5;
    let mut r_radius = (best_span.max(0.0).sqrt()) * 0.5;
    for &p in points {
        let d = p.distance(r_center);
        if d > r_radius {
            let new_r = 0.5 * (r_radius + d);
            let k = (new_r - r_radius) / d.max(1e-12);
            r_center += (p - r_center) * k;
            r_radius = new_r;
        }
    }

    // 2. Compare against centroid-centered sphere and choose tighter fit
    let mut c_center = Vec3::ZERO;
    for &p in points {
        c_center += p;
    }
    c_center /= points.len() as f32;
    let mut c_radius = 0.0_f32;
    for &p in points {
        c_radius = c_radius.max(p.distance_squared(c_center));
    }
    c_radius = c_radius.sqrt();

    let (center, mut radius) = if c_radius < r_radius {
        (c_center, c_radius)
    } else {
        (r_center, r_radius)
    };

    // 3. Exact enclosing pass with epsilon safety padding
    for &p in points {
        radius = radius.max(p.distance(center));
    }
    radius += radius * 1e-5 + 1e-6;
    (center, radius)
}

/// Compute tight outward normal cone `(axis, cutoff = sin(half_angle))`.
///
/// Any triangle cluster with face normals spanning `>= 90 deg` half-angle returns `cutoff = 1.0`,
/// cleanly disabling backface cluster culling for spherical/folded clusters.
fn compute_normal_cone(tris: &[[u32; 3]], positions: &[Vec3]) -> (Vec3, f32) {
    let mut normals = Vec::with_capacity(tris.len());
    let mut sum = Vec3::ZERO;
    for &[a, b, c] in tris {
        let p0 = positions[a as usize];
        let p1 = positions[b as usize];
        let p2 = positions[c as usize];
        let cross = (p1 - p0).cross(p2 - p0);
        let len_sq = cross.length_squared();
        if len_sq > 1e-20 {
            let n = cross / len_sq.sqrt();
            sum += n;
            normals.push(n);
        }
    }

    if normals.is_empty() || sum.length_squared() <= 1e-12 {
        return (Vec3::Y, 1.0);
    }

    let mut axis = sum.normalize();
    let min_dot_for = |ax: Vec3| -> (f32, Vec3) {
        let mut min_d = 1.0_f32;
        let mut worst = ax;
        for &n in &normals {
            let d = n.dot(ax);
            if d < min_d {
                min_d = d;
                worst = n;
            }
        }
        (min_d, worst)
    };

    // Refine spherical-cap center iteratively toward worst-angle normal if it widens `min_dot`.
    let (mut best_min_dot, mut worst_n) = min_dot_for(axis);
    for _ in 0..4 {
        let cand = axis + worst_n * 0.35;
        if cand.length_squared() <= 1e-12 {
            break;
        }
        let cand_ax = cand.normalize();
        let (d, w) = min_dot_for(cand_ax);
        if d > best_min_dot {
            axis = cand_ax;
            best_min_dot = d;
            worst_n = w;
        } else {
            break;
        }
    }

    if best_min_dot <= 1e-4 {
        return (axis, 1.0);
    }

    let cos_half = best_min_dot.clamp(0.0, 1.0);
    let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
    let cutoff = (sin_half + 2e-4).min(1.0);
    if cutoff >= 0.9995 {
        (axis, 1.0)
    } else {
        (axis, cutoff)
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cluster(
    tris: &[[u32; 3]],
    positions: &[Vec3],
    lod_level: u32,
    self_error: f32,
    unique_verts: u32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
) -> usize {
    let first_index = all_indices.len() as u32;
    let index_count = (tris.len() * 3) as u32;

    let mut pts = Vec::with_capacity(tris.len() * 3);
    for &[a, b, c] in tris {
        all_indices.push(a);
        all_indices.push(b);
        all_indices.push(c);
        pts.push(positions[a as usize]);
        pts.push(positions[b as usize]);
        pts.push(positions[c as usize]);
    }

    let (center, radius) = compute_bounding_sphere(&pts);
    let (axis, cutoff) = compute_normal_cone(tris, positions);
    let cid = clusters.len();

    clusters.push(ClusterMeta {
        bounds_center: center.to_array(),
        bounds_radius: radius,
        cone_axis: axis.to_array(),
        cone_cutoff: cutoff,
        parent_center: center.to_array(),
        parent_radius: radius,
        self_error,
        parent_error: ROOT_PARENT_ERROR,
        first_index,
        index_count,
        unique_vertex_count: unique_verts,
        lod_level,
        parent_cluster: None,
    });
    cluster_tris_store.push(tris.to_vec());
    cid
}

// ----------------------------------------------------------------------------
// 2B. Positional Topology, Spatial Grouping & Boundary-Locked QEM Simplifier
// ----------------------------------------------------------------------------

struct PositionalTopology {
    pos_ids: Vec<u32>,
    num_pos_ids: usize,
    open_boundary_pos: Vec<bool>,
    seam_pos: Vec<bool>,
}

fn compute_positional_topology(
    positions: &[Vec3],
    tris: &[[u32; 3]],
    mesh_radius: f32,
) -> PositionalTopology {
    let quant = 10_000.0 / mesh_radius.max(1.0);
    let mut pos_map: HashMap<[i64; 3], u32> = HashMap::with_capacity(positions.len());
    let mut pos_ids = Vec::with_capacity(positions.len());
    let mut pos_vert_counts: Vec<u32> = Vec::with_capacity(positions.len());

    for &p in positions {
        let key = [
            (p.x as f64 * quant as f64).round() as i64,
            (p.y as f64 * quant as f64).round() as i64,
            (p.z as f64 * quant as f64).round() as i64,
        ];
        let pid = *pos_map.entry(key).or_insert_with(|| {
            let id = pos_vert_counts.len() as u32;
            pos_vert_counts.push(0);
            id
        });
        pos_vert_counts[pid as usize] += 1;
        pos_ids.push(pid);
    }

    let num_pos_ids = pos_vert_counts.len();
    let seam_pos: Vec<bool> = pos_vert_counts.into_iter().map(|c| c > 1).collect();

    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
    for &[a, b, c] in tris {
        let pa = pos_ids[a as usize];
        let pb = pos_ids[b as usize];
        let pc = pos_ids[c as usize];
        for (u, v) in [(pa, pb), (pb, pc), (pc, pa)] {
            if u == v {
                continue;
            }
            let edge = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }

    let mut open_boundary_pos = vec![false; num_pos_ids];
    for ((u, v), count) in edge_counts {
        if count == 1 {
            open_boundary_pos[u as usize] = true;
            open_boundary_pos[v as usize] = true;
        }
    }

    PositionalTopology {
        pos_ids,
        num_pos_ids,
        open_boundary_pos,
        seam_pos,
    }
}

/// Places of vertices by their exact position.
fn exact_topology(positions: &[Vec3]) -> PositionalTopology {
    let mut at: HashMap<[u32; 3], u32> = HashMap::with_capacity(positions.len());
    let pos_ids: Vec<u32> = positions
        .iter()
        .map(|p| {
            let next = at.len() as u32;
            // + 0.0: minus zero is zero
            *at.entry(p.to_array().map(|x| (x + 0.0).to_bits())).or_insert(next)
        })
        .collect();
    PositionalTopology { num_pos_ids: at.len(), pos_ids, open_boundary_pos: Vec::new(), seam_pos: Vec::new() }
}

const FINE_SORT_SMALL_PIECE: u32 = 768;

/// Along a Z curve with 21 bits an axis: millimetres on an island. Small loose pieces stay
/// together, so that few of them are cut in two by the rim of a cluster and can shrink whole.
fn fine_sort_triangles(tris: &[[u32; 3]], positions: &[Vec3], places: &[u32]) -> Vec<[u32; 3]> {
    // which places hang together
    let mut up: Vec<u32> = (0..places.iter().copied().max().map_or(0, |m| m + 1)).collect();
    fn top(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    for t in tris {
        let [a, b, c] = t.map(|v| top(&mut up, places[v as usize]));
        let low = a.min(b).min(c);
        for k in [a, b, c] {
            up[k as usize] = low;
        }
    }
    let piece: Vec<u32> = tris.iter().map(|t| top(&mut up, places[t[0] as usize])).collect();
    drop(up);
    let centre = |t: &[u32; 3]| t.iter().map(|&i| positions[i as usize]).sum::<Vec3>() / 3.0;
    let mut whole: HashMap<u32, (Vec3, u32)> = HashMap::new();
    for (t, p) in tris.iter().zip(&piece) {
        let w = whole.entry(*p).or_insert((Vec3::ZERO, 0));
        w.0 += centre(t);
        w.1 += 1;
    }
    let (lo, hi) = tris.iter().map(centre).fold((Vec3::MAX, Vec3::MIN), |b, c| (b.0.min(c), b.1.max(c)));
    let scale = 2_097_151.0 / (hi - lo).max_element().max(1e-6);
    let mut keyed = build_morton_triangle_keys(tris, &piece, &whole, lo, scale, positions);
    sort_morton_triangle_keys(&mut keyed);
    keyed.into_iter().map(|k| tris[k.3 as usize]).collect()
}

#[inline]
fn morton_code_for_point(p: Vec3, lo: Vec3, scale: f32) -> u64 {
    let spread = |x: f32| {
        let mut v = x as u64 & 0x1f_ffff;
        for (shift, mask) in [
            (32, 0x1f_0000_0000_ffff),
            (16, 0x1f_0000_ff00_00ff),
            (8, 0x100f_00f0_0f00_f00f),
            (4, 0x10c3_0c30_c30c_30c3),
            (2, 0x1249_2492_4924_9249u64),
        ] {
            v = (v | v << shift) & mask;
        }
        v
    };
    let p = (p - lo) * scale;
    spread(p.x) | spread(p.y) << 1 | spread(p.z) << 2
}

#[inline]
fn morton_key_for_triangle(
    k: usize,
    t: &[u32; 3],
    p: u32,
    whole: &HashMap<u32, (Vec3, u32)>,
    lo: Vec3,
    scale: f32,
    positions: &[Vec3],
) -> (u64, u32, u64, u32) {
    let centre = (positions[t[0] as usize] + positions[t[1] as usize] + positions[t[2] as usize]) / 3.0;
    let mine = morton_code_for_point(centre, lo, scale);
    let (sum, n) = whole[&p];
    if n <= FINE_SORT_SMALL_PIECE {
        (morton_code_for_point(sum / n as f32, lo, scale), p, mine, k as u32)
    } else {
        (mine, 0, 0, k as u32)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn build_morton_triangle_keys_seq(
    tris: &[[u32; 3]],
    piece: &[u32],
    whole: &HashMap<u32, (Vec3, u32)>,
    lo: Vec3,
    scale: f32,
    positions: &[Vec3],
) -> Vec<(u64, u32, u64, u32)> {
    tris.iter()
        .zip(piece)
        .enumerate()
        .map(|(k, (t, &p))| morton_key_for_triangle(k, t, p, whole, lo, scale, positions))
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn build_morton_triangle_keys_par(
    tris: &[[u32; 3]],
    piece: &[u32],
    whole: &HashMap<u32, (Vec3, u32)>,
    lo: Vec3,
    scale: f32,
    positions: &[Vec3],
) -> Vec<(u64, u32, u64, u32)> {
    tris.par_iter()
        .zip(piece)
        .enumerate()
        .map(|(k, (t, &p))| morton_key_for_triangle(k, t, p, whole, lo, scale, positions))
        .collect()
}

fn build_morton_triangle_keys(
    tris: &[[u32; 3]],
    piece: &[u32],
    whole: &HashMap<u32, (Vec3, u32)>,
    lo: Vec3,
    scale: f32,
    positions: &[Vec3],
) -> Vec<(u64, u32, u64, u32)> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        build_morton_triangle_keys_par(tris, piece, whole, lo, scale, positions)
    }
    #[cfg(target_arch = "wasm32")]
    {
        build_morton_triangle_keys_seq(tris, piece, whole, lo, scale, positions)
    }
}

fn sort_morton_triangle_keys(keyed: &mut [(u64, u32, u64, u32)]) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        keyed.par_sort_unstable();
    }
    #[cfg(target_arch = "wasm32")]
    {
        keyed.sort_unstable();
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn halve_cluster_groups_seq<'a>(
    groups: &'a [Vec<usize>],
    store: &[Vec<[u32; 3]>],
    skins: Skins<'_>,
) -> Vec<(&'a Vec<usize>, Option<(Vec<[Corner; 3]>, f32)>)> {
    groups
        .iter()
        .filter(|g| g.len() >= 2)
        .map(|g| (g, halve_group(g, store, skins)))
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn halve_cluster_groups_par<'a>(
    groups: &'a [Vec<usize>],
    store: &[Vec<[u32; 3]>],
    skins: Skins<'_>,
) -> Vec<(&'a Vec<usize>, Option<(Vec<[Corner; 3]>, f32)>)> {
    groups
        .par_iter()
        .filter(|g| g.len() >= 2)
        .map(|g| (g, halve_group(g, store, skins)))
        .collect()
}

fn halve_cluster_groups<'a>(
    groups: &'a [Vec<usize>],
    store: &[Vec<[u32; 3]>],
    skins: Skins<'_>,
) -> Vec<(&'a Vec<usize>, Option<(Vec<[Corner; 3]>, f32)>)> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        halve_cluster_groups_par(groups, store, skins)
    }
    #[cfg(target_arch = "wasm32")]
    {
        halve_cluster_groups_seq(groups, store, skins)
    }
}

fn halve_group(group: &[usize], store: &[Vec<[u32; 3]>], skins: Skins<'_>) -> Option<(Vec<[Corner; 3]>, f32)> {
    let mut touching: HashMap<u32, u32> = HashMap::new();
    let mut tris = Vec::new();
    for &c in group {
        let mut mine: Vec<u32> = store[c].iter().flatten().map(|&v| skins.places[v as usize]).collect();
        mine.sort_unstable();
        mine.dedup();
        for p in mine {
            *touching.entry(p).or_insert(0) += 1;
        }
        tris.extend_from_slice(&store[c]);
    }
    halve(&tris, &touching, skins)
}

fn build_spatial_cluster_groups(
    level_indices: &[usize],
    clusters: &[ClusterMeta],
    group_size: usize,
) -> Vec<Vec<usize>> {
    if level_indices.is_empty() {
        return Vec::new();
    }

    let mut min_c = Vec3::splat(f32::MAX);
    let mut max_c = Vec3::splat(f32::MIN);
    for &cid in level_indices {
        let c = Vec3::from_array(clusters[cid].bounds_center);
        min_c = min_c.min(c);
        max_c = max_c.max(c);
    }
    let extent = (max_c - min_c).max(Vec3::splat(1e-6));
    let inv_extent = Vec3::new(1.0 / extent.x, 1.0 / extent.y, 1.0 / extent.z);

    let mut ordered: Vec<(u32, usize)> = level_indices
        .iter()
        .map(|&cid| {
            let c = Vec3::from_array(clusters[cid].bounds_center);
            let qx = quantize_to_10bit(c.x, min_c.x, inv_extent.x);
            let qy = quantize_to_10bit(c.y, min_c.y, inv_extent.y);
            let qz = quantize_to_10bit(c.z, min_c.z, inv_extent.z);
            (morton3d_10bit(qx, qy, qz), cid)
        })
        .collect();
    ordered.sort_unstable_by_key(|&(code, cid)| (code, cid));

    let n = ordered.len();
    let mut used = vec![false; n];
    let mut groups = Vec::with_capacity(n.div_ceil(group_size));
    const SEARCH_WINDOW: usize = 48;

    for i in 0..n {
        if used[i] {
            continue;
        }
        used[i] = true;
        let seed_cid = ordered[i].1;
        let seed_center = Vec3::from_array(clusters[seed_cid].bounds_center);
        let mut group = Vec::with_capacity(group_size);
        group.push(seed_cid);

        let mut candidates: Vec<(f32, usize)> = Vec::with_capacity(SEARCH_WINDOW);
        let end = (i + 1 + SEARCH_WINDOW).min(n);
        for j in (i + 1)..end {
            if used[j] {
                continue;
            }
            let c = Vec3::from_array(clusters[ordered[j].1].bounds_center);
            candidates.push((seed_center.distance_squared(c), j));
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        for &(_, j) in candidates.iter().take(group_size - 1) {
            used[j] = true;
            group.push(ordered[j].1);
        }
        groups.push(group);
    }

    groups
}

/// Symmetric 4x4 Garland-Heckbert Quadric Error Matrix stored as 10 `f64`s.
#[derive(Clone, Copy, Default)]
struct Quadric {
    a2: f64,
    ab: f64,
    ac: f64,
    ad: f64,
    b2: f64,
    bc: f64,
    bd: f64,
    c2: f64,
    cd: f64,
    d2: f64,
}

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self {
            a2: a * a * weight,
            ab: a * b * weight,
            ac: a * c * weight,
            ad: a * d * weight,
            b2: b * b * weight,
            bc: b * c * weight,
            bd: b * d * weight,
            c2: c * c * weight,
            cd: c * d * weight,
            d2: d * d * weight,
        }
    }

    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.a2 += o.a2;
        self.ab += o.ab;
        self.ac += o.ac;
        self.ad += o.ad;
        self.b2 += o.b2;
        self.bc += o.bc;
        self.bd += o.bd;
        self.c2 += o.c2;
        self.cd += o.cd;
        self.d2 += o.d2;
    }

    #[inline]
    fn eval(&self, p: Vec3) -> f64 {
        let x = p.x as f64;
        let y = p.y as f64;
        let z = p.z as f64;
        let q = self.a2 * x * x
            + 2.0 * self.ab * x * y
            + 2.0 * self.ac * x * z
            + 2.0 * self.ad * x
            + self.b2 * y * y
            + 2.0 * self.bc * y * z
            + 2.0 * self.bd * y
            + self.c2 * z * z
            + 2.0 * self.cd * z
            + self.d2;
        q.max(0.0)
    }
}

#[derive(Clone, Copy)]
struct EdgeCollapseCand {
    cost: f64,
    src: u32,
    dst: u32,
    generation: u32,
}

impl PartialEq for EdgeCollapseCand {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.src == other.src && self.dst == other.dst
    }
}

impl Eq for EdgeCollapseCand {}

impl PartialOrd for EdgeCollapseCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EdgeCollapseCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap via BinaryHeap.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.src.cmp(&self.src))
            .then_with(|| other.dst.cmp(&self.dst))
    }
}

fn simplify_cluster_group_qem(
    group: &[usize],
    clusters: &[ClusterMeta],
    cluster_tris_store: &[Vec<[u32; 3]>],
    positions: &[Vec3],
    topo: &PositionalTopology,
    global_pos_ref_counts: &[u32],
    max_tris: usize,
    max_verts: usize,
    mesh_radius: f32,
    lod_level: u32,
    split: bool,
) -> Option<(Vec<[u32; 3]>, u32, f32)> {
    // 1. Gather all triangles and count how many clusters *inside this group* use each `pos_id`.
    let mut combined_tris: Vec<[u32; 3]> = Vec::with_capacity(group.len() * max_tris);
    let mut group_pos_refs: HashMap<u32, u32> = HashMap::with_capacity(group.len() * max_verts);
    let mut max_child_err = 0.0_f32;

    let mut seen_in_cluster: Vec<u32> = Vec::with_capacity(max_tris * 3);
    for &cid in group {
        max_child_err = max_child_err.max(clusters[cid].self_error);
        seen_in_cluster.clear();
        for &tri in &cluster_tris_store[cid] {
            combined_tris.push(tri);
            for v in tri {
                seen_in_cluster.push(topo.pos_ids[v as usize]);
            }
        }
        seen_in_cluster.sort_unstable();
        seen_in_cluster.dedup();
        for &pid in &seen_in_cluster {
            *group_pos_refs.entry(pid).or_insert(0) += 1;
        }
    }

    if combined_tris.is_empty() {
        return None;
    }

    // 2. Remap global vertex indices to dense local indices 0..nv.
    let mut global_map: HashMap<u32, u32> = HashMap::with_capacity(combined_tris.len());
    let mut local_to_global: Vec<u32> = Vec::with_capacity(combined_tris.len());
    let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(combined_tris.len());

    let mut intern_v = |gv: u32| -> u32 {
        if let Some(&lv) = global_map.get(&gv) {
            return lv;
        }
        let lv = local_to_global.len() as u32;
        global_map.insert(gv, lv);
        local_to_global.push(gv);
        lv
    };

    for [a, b, c] in &combined_tris {
        local_tris.push([intern_v(*a), intern_v(*b), intern_v(*c)]);
    }

    // Weld unlocked interior vertices sharing `pos_id` when the mesh is flat-shaded/split-vertex
    // or at coarse LOD2+ levels where internal UV seams merge seamlessly without geometric cracks.
    // (never in split mode: welding moves a triangle onto another face's vertex, i.e. another
    // normal, uv or material; split mode keeps every attribute seam locked instead)
    let weld_interior = !split && (local_to_global.len() > combined_tris.len() * 2 || lod_level >= 2);
    if weld_interior {
        let mut pid_rep: HashMap<u32, u32> = HashMap::with_capacity(group_pos_refs.len());
        let mut welded_tris = Vec::with_capacity(combined_tris.len());
        global_map.clear();
        local_to_global.clear();

        let mut intern_welded = |gv: u32| -> u32 {
            let pid = topo.pos_ids[gv as usize];
            let g_refs = group_pos_refs.get(&pid).copied().unwrap_or(0);
            let is_external = topo.open_boundary_pos[pid as usize]
                || g_refs < global_pos_ref_counts[pid as usize];
            let rep_gv = if is_external {
                gv
            } else {
                *pid_rep.entry(pid).or_insert(gv)
            };
            if let Some(&lv) = global_map.get(&rep_gv) {
                return lv;
            }
            let lv = local_to_global.len() as u32;
            global_map.insert(rep_gv, lv);
            local_to_global.push(rep_gv);
            lv
        };

        for [a, b, c] in &combined_tris {
            let la = intern_welded(*a);
            let lb = intern_welded(*b);
            let lc = intern_welded(*c);
            if la != lb && lb != lc && lc != la {
                welded_tris.push([la, lb, lc]);
            }
        }
        local_tris = welded_tris;
    }

    let nv = local_to_global.len();
    let nt = local_tris.len();
    if nt == 0 || nv < 3 {
        return None;
    }

    let local_pos: Vec<Vec3> = local_to_global
        .iter()
        .map(|&gv| positions[gv as usize])
        .collect();

    let mut locked = vec![false; nv];
    for (lv, &gv) in local_to_global.iter().enumerate() {
        let pid = topo.pos_ids[gv as usize];
        let g_refs = group_pos_refs.get(&pid).copied().unwrap_or(0);
        let shared_externally =
            topo.open_boundary_pos[pid as usize] || g_refs < global_pos_ref_counts[pid as usize];
        let on_uv_seam = !weld_interior && topo.seam_pos[pid as usize];
        locked[lv] = shared_externally || on_uv_seam;
    }

    // 3. Build per-vertex QEMs and incident triangle adjacency.
    let mut quadrics = vec![Quadric::default(); nv];
    let mut tri_alive = vec![true; nt];
    let mut tri_normals = Vec::with_capacity(nt);
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];

    for (ti, &[a, b, c]) in local_tris.iter().enumerate() {
        let p0 = local_pos[a as usize];
        let p1 = local_pos[b as usize];
        let p2 = local_pos[c as usize];
        let cross = (p1 - p0).cross(p2 - p0);
        let len = cross.length();
        let n = if len > 1e-10 {
            let unit = cross / len;
            let area = (len * 0.5) as f64;
            let d = -(unit.x as f64 * p0.x as f64
                + unit.y as f64 * p0.y as f64
                + unit.z as f64 * p0.z as f64);
            let q = Quadric::from_plane(unit.x as f64, unit.y as f64, unit.z as f64, d, area);
            quadrics[a as usize].add_assign(q);
            quadrics[b as usize].add_assign(q);
            quadrics[c as usize].add_assign(q);
            unit
        } else {
            Vec3::ZERO
        };
        tri_normals.push(n);
        vert_tris[a as usize].push(ti);
        vert_tris[b as usize].push(ti);
        vert_tris[c as usize].push(ti);
    }

    let mut vert_alive = vec![true; nv];
    let mut vert_gen = vec![0u32; nv];
    let mut vert_disp = vec![0.0_f32; nv];
    let mut live_tris = nt;
    let mut live_verts = nv;
    let mut group_max_disp = 0.0_f32;
    // split mode: area-normalised quadric error (RMS distance of the collapsed vertex to the
    // planes it now stands for), a far tighter bound than the summed collapse lengths
    let mut group_max_qerr = 0.0_f32;

    let mut heap = BinaryHeap::with_capacity(nt * 3);
    let push_edge = |u: u32,
                     v: u32,
                     quadrics: &[Quadric],
                     local_pos: &[Vec3],
                     vert_gen: &[u32],
                     heap: &mut BinaryHeap<EdgeCollapseCand>| {
        if u == v || locked[u as usize] {
            return;
        }
        let mut combined = quadrics[u as usize];
        combined.add_assign(quadrics[v as usize]);
        let edge_len2 = local_pos[u as usize].distance_squared(local_pos[v as usize]) as f64;
        let cost = combined.eval(local_pos[v as usize]) + edge_len2 * 1e-6;
        heap.push(EdgeCollapseCand {
            cost,
            src: u,
            dst: v,
            generation: vert_gen[u as usize].wrapping_add(vert_gen[v as usize]),
        });
    };

    for &[a, b, c] in &local_tris {
        for (u, v) in [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)] {
            push_edge(u, v, &quadrics, &local_pos, &vert_gen, &mut heap);
        }
    }

    // Reusable scratch hoisted outside collapse loop to eliminate per-collapse heap churn
    // and O(deg^2) linear neighbor deduplication.
    let mut neighbors: Vec<u32> = Vec::with_capacity(32);
    let mut neighbor_seen: Vec<u32> = vec![0u32; nv];
    let mut neighbor_stamp: u32 = 0;
    let mut v_pairs: Vec<(u32, u32)> = Vec::with_capacity(32);

    // split mode: halve the group (best effort); single-parent mode: fit one cluster
    let (target_tris, target_verts) = if split { (nt / 2, usize::MAX) } else { (max_tris, max_verts) };
    while (live_tris > target_tris || live_verts > target_verts) && !heap.is_empty() {
        let Some(cand) = heap.pop() else {
            break;
        };
        let u = cand.src as usize;
        let v = cand.dst as usize;
        if !vert_alive[u]
            || !vert_alive[v]
            || locked[u]
            || cand.generation != vert_gen[u].wrapping_add(vert_gen[v])
        {
            continue;
        }

        // Verify edge (u, v) is still present and check flip + duplicate-triangle safety.
        let mut shares_edge = false;
        let mut flip_unsafe = false;
        let mut collapsed_count = 0usize;
        let mut moved_live_count = 0usize;
        let u32_id = u as u32;
        let v32_id = v as u32;

        for &ti in &vert_tris[u] {
            if !tri_alive[ti] {
                continue;
            }
            let tri = local_tris[ti];
            let has_v = tri[0] == v32_id || tri[1] == v32_id || tri[2] == v32_id;
            if has_v {
                shares_edge = true;
                collapsed_count += 1;
                continue;
            }
            moved_live_count += 1;
            let new_tri = tri.map(|id| if id == u32_id { v32_id } else { id });
            let old_n = tri_normals[ti];
            let p0 = local_pos[new_tri[0] as usize];
            let p1 = local_pos[new_tri[1] as usize];
            let p2 = local_pos[new_tri[2] as usize];
            let new_cross = (p1 - p0).cross(p2 - p0);
            let new_len2 = new_cross.length_squared();
            if new_len2 <= 1e-20 {
                flip_unsafe = true;
                break;
            }
            if old_n.length_squared() > 0.5 && (new_cross / new_len2.sqrt()).dot(old_n) < 0.35 {
                flip_unsafe = true;
                break;
            }
        }

        if !shares_edge || flip_unsafe || collapsed_count == 0 {
            continue;
        }

        // Reject pinched fin folds where replacing u->v produces a triangle matching an existing
        // sorted triple incident to v. Since both triangles contain v, matching triples is
        // equivalent to matching their unordered pair of non-v vertices.
        let mut creates_duplicate = false;
        if moved_live_count > 0 {
            v_pairs.clear();
            for &ti_v in &vert_tris[v] {
                if !tri_alive[ti_v] {
                    continue;
                }
                let tri = local_tris[ti_v];
                if tri[0] == u32_id || tri[1] == u32_id || tri[2] == u32_id {
                    continue;
                }
                let (a, b) = if tri[0] == v32_id {
                    (tri[1], tri[2])
                } else if tri[1] == v32_id {
                    (tri[0], tri[2])
                } else {
                    (tri[0], tri[1])
                };
                v_pairs.push(if a <= b { (a, b) } else { (b, a) });
            }
            if !v_pairs.is_empty() {
                for &ti_u in &vert_tris[u] {
                    if !tri_alive[ti_u] {
                        continue;
                    }
                    let tri = local_tris[ti_u];
                    if tri[0] == v32_id || tri[1] == v32_id || tri[2] == v32_id {
                        continue;
                    }
                    let (a, b) = if tri[0] == u32_id {
                        (tri[1], tri[2])
                    } else if tri[1] == u32_id {
                        (tri[0], tri[2])
                    } else {
                        (tri[0], tri[1])
                    };
                    let pair = if a <= b { (a, b) } else { (b, a) };
                    if v_pairs.contains(&pair) {
                        creates_duplicate = true;
                        break;
                    }
                }
            }
        }
        if creates_duplicate {
            continue;
        }

        // Commit collapse u -> v.
        let edge_disp = local_pos[v].distance(local_pos[u]);
        vert_disp[v] = vert_disp[v].max(vert_disp[u] + edge_disp);
        group_max_disp = group_max_disp.max(vert_disp[v]);

        let q_u = quadrics[u];
        quadrics[v].add_assign(q_u);
        if split {
            let q = &quadrics[v];
            let w = q.a2 + q.b2 + q.c2;
            if w > 1e-20 {
                group_max_qerr = group_max_qerr.max((q.eval(local_pos[v]) / w).sqrt() as f32);
            }
        }
        vert_alive[u] = false;
        live_verts = live_verts.saturating_sub(1);
        vert_gen[u] = vert_gen[u].wrapping_add(1);
        vert_gen[v] = vert_gen[v].wrapping_add(1);

        let moved_tris = std::mem::take(&mut vert_tris[u]);
        for ti in moved_tris {
            if !tri_alive[ti] {
                continue;
            }
            let tri = &mut local_tris[ti];
            if tri[0] == v32_id || tri[1] == v32_id || tri[2] == v32_id {
                tri_alive[ti] = false;
                live_tris = live_tris.saturating_sub(1);
                continue;
            }
            for slot in tri.iter_mut() {
                if *slot == u32_id {
                    *slot = v32_id;
                }
            }
            let p0 = local_pos[tri[0] as usize];
            let p1 = local_pos[tri[1] as usize];
            let p2 = local_pos[tri[2] as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            tri_normals[ti] = cross.normalize_or_zero();
            vert_tris[v].push(ti);
        }

        // Compact dead triangles from vert_tris[v] so adjacency degree stays O(live_deg(v)).
        vert_tris[v].retain(|&ti| tri_alive[ti]);

        // Re-enqueue updated neighbor collapses around v using O(1) generation-stamped dedup.
        neighbors.clear();
        neighbor_stamp = neighbor_stamp.wrapping_add(1);
        if neighbor_stamp == 0 {
            neighbor_seen.fill(0);
            neighbor_stamp = 1;
        }
        neighbor_seen[v] = neighbor_stamp;
        for &ti in &vert_tris[v] {
            for &nb in &local_tris[ti] {
                let nb_idx = nb as usize;
                if neighbor_seen[nb_idx] != neighbor_stamp {
                    neighbor_seen[nb_idx] = neighbor_stamp;
                    neighbors.push(nb);
                }
            }
        }
        for &nb in &neighbors {
            push_edge(v32_id, nb, &quadrics, &local_pos, &vert_gen, &mut heap);
            push_edge(nb, v32_id, &quadrics, &local_pos, &vert_gen, &mut heap);
        }
    }

    if live_tris == 0 || (!split && live_tris > max_tris) || (split && live_tris * 8 > nt * 7) {
        return None;
    }

    // Collect final simplified triangles and verify unique vertex count <= max_verts.
    let mut out_tris = Vec::with_capacity(live_tris);
    let mut used_local = vec![false; nv];
    let mut unique_count = 0u32;
    for (ti, &alive) in tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let tri = local_tris[ti];
        let g_tri = [
            local_to_global[tri[0] as usize],
            local_to_global[tri[1] as usize],
            local_to_global[tri[2] as usize],
        ];
        if g_tri[0] == g_tri[1] || g_tri[1] == g_tri[2] || g_tri[0] == g_tri[2] {
            continue;
        }
        for lv in tri {
            if !used_local[lv as usize] {
                used_local[lv as usize] = true;
                unique_count += 1;
            }
        }
        out_tris.push(g_tri);
    }

    if out_tris.is_empty() || (!split && (out_tris.len() > max_tris || unique_count as usize > max_verts)) {
        return None;
    }

    // Ensure strict monotonic error increase across levels for watertight DAG cut.
    let min_step_err = if split { 1e-6 } else { 1e-4 } * mesh_radius.max(1.0);
    let step_err = if split { group_max_qerr } else { group_max_disp };
    let parent_self_err = max_child_err + step_err.max(min_step_err);
    Some((out_tris, unique_count, parent_self_err))
}

#[allow(clippy::too_many_arguments)]
fn try_build_parent_cluster(
    group: &[usize],
    positions: &[Vec3],
    topo: &PositionalTopology,
    global_pos_ref_counts: &[u32],
    max_tris: usize,
    max_verts: usize,
    mesh_radius: f32,
    lod_level: u32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
    next_level_tris: &mut u32,
    next_level_indices: &mut Vec<usize>,
) -> Option<usize> {
    let (out_tris, unique_verts, parent_err) = simplify_cluster_group_qem(
        group,
        clusters,
        cluster_tris_store,
        positions,
        topo,
        global_pos_ref_counts,
        max_tris,
        max_verts,
        mesh_radius,
        lod_level,
        false,
    )?;

    let tri_count = out_tris.len() as u32;
    let p_idx = push_cluster(
        &out_tris,
        positions,
        lod_level,
        parent_err,
        unique_verts,
        all_indices,
        clusters,
        cluster_tris_store,
    );

    link_parent_cluster(p_idx, group, clusters);

    *next_level_tris += tri_count;
    next_level_indices.push(p_idx);
    Some(p_idx)
}

/// Link `group` as children of `p_idx`: enforce child-sphere enclosure inside the parent sphere so
/// `dist_parent <= dist_child` everywhere (making projected parent error monotone) and set each
/// child's `parent_error` to the parent's `self_error`.
fn link_parent_cluster(p_idx: usize, group: &[usize], clusters: &mut [ClusterMeta]) {
    // Enforce child-sphere enclosure inside parent sphere so `dist_parent <= dist_child` everywhere,
    // making `parent_err_px >= child_self_err_px` strictly monotonic in all 3D viewpoints.
    let p_center = Vec3::from_array(clusters[p_idx].bounds_center);
    let mut p_radius = clusters[p_idx].bounds_radius;
    for &cid in group {
        let c_center = Vec3::from_array(clusters[cid].bounds_center);
        let c_radius = clusters[cid].bounds_radius;
        p_radius = p_radius.max(p_center.distance(c_center) + c_radius + 1e-5);
    }
    clusters[p_idx].bounds_radius = p_radius;
    clusters[p_idx].parent_center = p_center.to_array();
    clusters[p_idx].parent_radius = p_radius;

    let parent_err = clusters[p_idx].self_error;
    for &cid in group {
        clusters[cid].parent_center = p_center.to_array();
        clusters[cid].parent_radius = p_radius;
        clusters[cid].parent_error = parent_err;
        clusters[cid].parent_cluster = Some(p_idx as u32);
    }
}

/// Emit a *pass-through* parent: the same triangles as `child`, at the next LOD level, with a
/// strictly larger self error. Used for spatial singletons and for groups whose QEM
/// simplification failed. Keeping the geometry identical makes the extra error purely nominal
/// (the declared error is conservative: the drawn triangles are unchanged), while the monotonic
/// error/root link guarantees the top-down LOD cut stays watertight and every interior cluster
/// becomes cullable.
fn pass_through_parent(
    child: usize,
    positions: &[Vec3],
    lod_level: u32,
    mesh_radius: f32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
    next_level_tris: &mut u32,
    next_level_indices: &mut Vec<usize>,
) -> usize {
    let tris = cluster_tris_store[child].clone();
    let unique_verts = clusters[child].unique_vertex_count;
    let child_err = clusters[child].self_error;
    let step = (1e-4 * mesh_radius.max(1.0)).max(child_err * 1e-4);
    let parent_err = child_err + step;
    let tri_count = tris.len() as u32;

    let p_idx = push_cluster(
        &tris,
        positions,
        lod_level,
        parent_err,
        unique_verts,
        all_indices,
        clusters,
        cluster_tris_store,
    );
    link_parent_cluster(p_idx, &[child], clusters);
    *next_level_tris += tri_count;
    next_level_indices.push(p_idx);
    p_idx
}

/// Nanite-style group simplification (`ClusterBuildConfig::parent_split`): simplify `group` to
/// about half its triangles and pack the result into Morton-ordered `<= max_tris / max_verts`
/// parent clusters. Every parent and child of the group carries the group's enclosing sphere
/// (parents as their own bounds, children as their parent bounds) and the same error, so the
/// per-cluster test `self_err_px < t <= parent_err_px` picks all parents or all children of a
/// group from every viewpoint (watertight cut).
#[allow(clippy::too_many_arguments)]
fn try_build_split_parents(
    group: &[usize],
    positions: &[Vec3],
    topo: &PositionalTopology,
    global_pos_ref_counts: &[u32],
    max_tris: usize,
    max_verts: usize,
    mesh_radius: f32,
    lod_level: u32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
    next_level_tris: &mut u32,
    next_level_indices: &mut Vec<usize>,
) -> Option<()> {
    let (out_tris, _, parent_err) = simplify_cluster_group_qem(
        group,
        clusters,
        cluster_tris_store,
        positions,
        topo,
        global_pos_ref_counts,
        max_tris,
        max_verts,
        mesh_radius,
        lod_level,
        true,
    )?;
    commit_split_parents(group, &out_tris, parent_err, positions, max_tris, max_verts, lod_level, all_indices, clusters, cluster_tris_store, next_level_tris, next_level_indices);
    Some(())
}

/// Packs the simplified triangles of a group into parents and links them.
#[allow(clippy::too_many_arguments)]
fn commit_split_parents(
    group: &[usize],
    out_tris: &[[u32; 3]],
    parent_err: f32,
    positions: &[Vec3],
    max_tris: usize,
    max_verts: usize,
    lod_level: u32,
    all_indices: &mut Vec<u32>,
    clusters: &mut Vec<ClusterMeta>,
    cluster_tris_store: &mut Vec<Vec<[u32; 3]>>,
    next_level_tris: &mut u32,
    next_level_indices: &mut Vec<usize>,
) {
    let sorted = morton_sort_triangles(out_tris, positions);
    let mut parents = Vec::new();
    let mut cur: Vec<[u32; 3]> = Vec::with_capacity(max_tris);
    let mut verts: Vec<u32> = Vec::with_capacity(max_verts);
    let flush = |cur: &mut Vec<[u32; 3]>, verts: &mut Vec<u32>, all_indices: &mut Vec<u32>, clusters: &mut Vec<ClusterMeta>, store: &mut Vec<Vec<[u32; 3]>>, parents: &mut Vec<usize>| {
        if !cur.is_empty() {
            parents.push(push_cluster(cur, positions, lod_level, parent_err, verts.len() as u32, all_indices, clusters, store));
            cur.clear();
            verts.clear();
        }
    };
    for tri in sorted {
        let new = tri.iter().enumerate().filter(|&(k, v)| !verts.contains(v) && !tri[..k].contains(v)).count();
        if cur.len() >= max_tris || verts.len() + new > max_verts {
            flush(&mut cur, &mut verts, all_indices, clusters, cluster_tris_store, &mut parents);
        }
        for v in tri {
            if !verts.contains(&v) {
                verts.push(v);
            }
        }
        cur.push(tri);
    }
    flush(&mut cur, &mut verts, all_indices, clusters, cluster_tris_store, &mut parents);

    // one sphere for the whole group: encloses every parent and child
    let mut pts: Vec<Vec3> = Vec::with_capacity(parents.len() * 2 + group.len() * 2);
    for &id in parents.iter().chain(group) {
        let c = Vec3::from_array(clusters[id].bounds_center);
        let r = clusters[id].bounds_radius;
        pts.push(c - Vec3::splat(r));
        pts.push(c + Vec3::splat(r));
    }
    let (g_center, mut g_radius) = compute_bounding_sphere(&pts);
    for &id in parents.iter().chain(group) {
        let c = Vec3::from_array(clusters[id].bounds_center);
        g_radius = g_radius.max(g_center.distance(c) + clusters[id].bounds_radius + 1e-5);
    }
    for &p in &parents {
        let cm = &mut clusters[p];
        cm.bounds_center = g_center.to_array();
        cm.bounds_radius = g_radius;
        cm.parent_center = g_center.to_array();
        cm.parent_radius = g_radius;
        *next_level_tris += cm.index_count / 3;
        next_level_indices.push(p);
    }
    for &cid in group {
        clusters[cid].parent_center = g_center.to_array();
        clusters[cid].parent_radius = g_radius;
        clusters[cid].parent_error = parent_err;
        clusters[cid].parent_cluster = parents.first().map(|&p| p as u32);
    }
}

// ============================================================================
// 3. WGSL Compute Shaders (`cs_hiz_from_depth`, `cs_hiz_downsample`, `cs_cull_clusters`)
// ============================================================================

/// WGSL compute shader copying/conservatively downsampling a `Depth32Float` buffer into
/// mip 0 of a power-of-two `R32Float` Hi-Z max-depth pyramid (`1.0` = far sky).
pub const NANITE_HIZ_FROM_DEPTH_WGSL: &str = r#"
@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_from_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_hiz);
    if (gid.x >= dst_dim.x || gid.y >= dst_dim.y) {
        return;
    }
    let src_dim = textureDimensions(src_depth, 0);
    let x0 = (gid.x * src_dim.x) / dst_dim.x;
    let x1 = min(((gid.x + 1u) * src_dim.x + dst_dim.x - 1u) / dst_dim.x, src_dim.x);
    let y0 = (gid.y * src_dim.y) / dst_dim.y;
    let y1 = min(((gid.y + 1u) * src_dim.y + dst_dim.y - 1u) / dst_dim.y, src_dim.y);
    let end_x = max(x1, min(x0 + 1u, src_dim.x));
    let end_y = max(y1, min(y0 + 1u, src_dim.y));

    var max_d: f32 = 0.0;
    for (var sy: u32 = y0; sy < end_y; sy = sy + 1u) {
        for (var sx: u32 = x0; sx < end_x; sx = sx + 1u) {
            let d = textureLoad(src_depth, vec2<i32>(i32(sx), i32(sy)), 0);
            max_d = max(max_d, d);
        }
    }
    textureStore(dst_hiz, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(max_d, 0.0, 0.0, 1.0));
}
"#;

/// Reverse-Z variant of [`NANITE_HIZ_FROM_DEPTH_WGSL`]: the source depth buffer is cleared to
/// `0.0` (far) and tested with `GreaterEqual`, so mip 0 stores `1 - min(d)` and the pyramid keeps
/// the standard `1.0 = far sky` max-depth convention expected by `cs_cull_clusters`. Pair it with a
/// Hi-Z view-projection pre-multiplied by [`reverse_z_to_standard`].
pub const NANITE_HIZ_FROM_REVERSE_DEPTH_WGSL: &str = r#"
@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_from_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_hiz);
    if (gid.x >= dst_dim.x || gid.y >= dst_dim.y) {
        return;
    }
    let src_dim = textureDimensions(src_depth, 0);
    let x0 = (gid.x * src_dim.x) / dst_dim.x;
    let x1 = min(((gid.x + 1u) * src_dim.x + dst_dim.x - 1u) / dst_dim.x, src_dim.x);
    let y0 = (gid.y * src_dim.y) / dst_dim.y;
    let y1 = min(((gid.y + 1u) * src_dim.y + dst_dim.y - 1u) / dst_dim.y, src_dim.y);
    let end_x = max(x1, min(x0 + 1u, src_dim.x));
    let end_y = max(y1, min(y0 + 1u, src_dim.y));

    var min_d: f32 = 1.0;
    for (var sy: u32 = y0; sy < end_y; sy = sy + 1u) {
        for (var sx: u32 = x0; sx < end_x; sx = sx + 1u) {
            let d = textureLoad(src_depth, vec2<i32>(i32(sx), i32(sy)), 0);
            min_d = min(min_d, d);
        }
    }
    textureStore(dst_hiz, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(1.0 - min_d, 0.0, 0.0, 1.0));
}
"#;

/// Clip-space remap `z' = w - z` turning a reverse-Z (`near = 1`, `far = 0`) projection into the
/// standard `[0, 1]` near-to-far convention of the Hi-Z pyramid (`ndc' = 1 - ndc`). Pre-multiply
/// the camera `view_proj` with it when culling against a [`NaniteHiZPyramid::new_reverse_z`].
#[must_use]
pub fn reverse_z_to_standard() -> Mat4 {
    Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 1.0, 1.0,
    ])
}

/// WGSL compute shader `cs_hiz_downsample` reducing mip `k-1` into mip `k` via
/// `max(d00, d10, d01, d11)` for standard `[0, 1]` near-to-far depth (`1.0` = far sky).
pub const NANITE_HIZ_DOWNSAMPLE_WGSL: &str = r#"
@group(0) @binding(0) var src_hiz: texture_2d<f32>;
@group(0) @binding(1) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_hiz);
    if (gid.x >= dst_dim.x || gid.y >= dst_dim.y) {
        return;
    }
    let src_dim = vec2<i32>(textureDimensions(src_hiz, 0));
    let sx0 = min(i32(gid.x * 2u), src_dim.x - 1);
    let sy0 = min(i32(gid.y * 2u), src_dim.y - 1);
    let sx1 = min(sx0 + 1, src_dim.x - 1);
    let sy1 = min(sy0 + 1, src_dim.y - 1);

    let d00 = textureLoad(src_hiz, vec2<i32>(sx0, sy0), 0).x;
    let d10 = textureLoad(src_hiz, vec2<i32>(sx1, sy0), 0).x;
    let d01 = textureLoad(src_hiz, vec2<i32>(sx0, sy1), 0).x;
    let d11 = textureLoad(src_hiz, vec2<i32>(sx1, sy1), 0).x;
    let max_d = max(max(d00, d10), max(d01, d11));
    textureStore(dst_hiz, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(max_d, 0.0, 0.0, 1.0));
}
"#;

/// WGSL `@compute @workgroup_size(64, 1, 1)` GPU frustum + backface normal-cone +
/// watertight screen-error LOD + optional Hi-Z occlusion culler and indirect draw compactor.
pub const NANITE_CLUSTER_CULL_WGSL: &str = r#"
const CULL_FLAG_FRUSTUM: u32 = 1u;
const CULL_FLAG_BACKFACE: u32 = 2u;
const CULL_FLAG_LOD: u32 = 4u;
const CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 8u;
const CULL_FLAG_HIZ_OCCLUSION: u32 = 16u;
const CULL_FLAG_FIRST_INSTANCE_SLOT: u32 = 32u;

const INST_FLAG_DISABLE_BACKFACE: u32 = 1u;
const INST_FLAG_FORCE_LOD0: u32 = 2u;

const SINGLE_DRAW_VERTEX_COUNT: u32 = 384u;

struct GpuClusterBounds {
    bounds_sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    parent_sphere: vec4<f32>,
    errors_and_draw: vec4<u32>,
};

struct GpuClusterInstance {
    model: mat4x4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};

struct GpuClusterDrawDesc {
    instance_index: u32,
    cluster_index: u32,
    base_vertex: i32,
    draw_flags: u32,
};

struct GpuDrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuVisibleClusterDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
};

struct GpuClusterCullUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    proj_viewport_err: vec4<f32>,
    counts_flags: vec4<u32>,
};

struct GpuClusterCullStatsAtomic {
    visible_draws: atomic<u32>,
    culled_frustum: atomic<u32>,
    culled_backface: atomic<u32>,
    culled_lod: atomic<u32>,
    lod0_drawn: atomic<u32>,
    lod1_drawn: atomic<u32>,
    lod2_plus_drawn: atomic<u32>,
    total_tested: atomic<u32>,
};

struct GpuDrawIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct GpuHiZCullUniforms {
    hiz_view_proj: mat4x4<f32>,
    hiz_size_mips_bias: vec4<f32>,
    hiz_flags: vec4<u32>,
};

struct GpuHiZCullStatsAtomic {
    culled_hiz: atomic<u32>,
    tested_hiz: atomic<u32>,
    skipped_conservative: atomic<u32>,
    reserved: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u_cull: GpuClusterCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuClusterBounds>;
@group(0) @binding(2) var<storage, read> instances: array<GpuClusterInstance>;
@group(0) @binding(3) var<storage, read> draw_descs: array<GpuClusterDrawDesc>;
@group(0) @binding(4) var<storage, read_write> indirect_draws: array<GpuDrawIndexedIndirectArgs>;
@group(0) @binding(5) var<storage, read_write> visible_draws: array<GpuVisibleClusterDraw>;
@group(0) @binding(6) var<storage, read_write> stats: GpuClusterCullStatsAtomic;
@group(0) @binding(7) var<storage, read_write> single_draw_indirect: GpuDrawIndirectArgsAtomic;

@group(1) @binding(0) var<uniform> u_hiz: GpuHiZCullUniforms;
@group(1) @binding(1) var hiz_tex: texture_2d<f32>;
@group(1) @binding(2) var<storage, read_write> hiz_stats: GpuHiZCullStatsAtomic;

var<workgroup> wg_planes: array<vec4<f32>, 6>;

// A plane without a direction (the far one of an infinite projection) shuts nothing out.
fn normalize_plane(p: vec4<f32>) -> vec4<f32> {
    let len = length(p.xyz);
    return select(vec4<f32>(0.0, 0.0, 0.0, 1.0), p / len, len > 1e-8);
}

fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    return array<vec4<f32>, 6>(
        normalize_plane(r3 + r0),
        normalize_plane(r3 - r0),
        normalize_plane(r3 + r1),
        normalize_plane(r3 - r1),
        normalize_plane(r2),
        normalize_plane(r3 - r2),
    );
}

fn project_error_px(sphere_world: vec4<f32>, err_m: f32) -> f32 {
    if (err_m <= 0.0) {
        return 0.0;
    }
    if (err_m > 1.0e20) {
        return 1.0e20;
    }
    let dist = max(
        distance(u_cull.camera_pos_near.xyz, sphere_world.xyz) - sphere_world.w,
        u_cull.camera_pos_near.w,
    );
    return (err_m * u_cull.proj_viewport_err.x) / dist;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_clusters(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u) {
        wg_planes = extract_frustum_planes(u_cull.view_proj);
    }
    workgroupBarrier();

    let idx = gid.x;
    let total_descs = u_cull.counts_flags.x;
    if (idx == 0u && total_descs > 0u) {
        single_draw_indirect.vertex_count = SINGLE_DRAW_VERTEX_COUNT;
        atomicStore(&stats.total_tested, total_descs);
    }
    if (idx >= total_descs) {
        return;
    }

    let desc = draw_descs[idx];
    let inst = instances[desc.instance_index];
    let cluster = clusters[desc.cluster_index];
    let cull_flags = u_cull.counts_flags.z;
    let inst_flags = inst.mesh_info.w;

    let c0 = inst.model[0].xyz;
    let c1 = inst.model[1].xyz;
    let c2 = inst.model[2].xyz;
    let max_scale = max(max(length(c0), length(c1)), length(c2));
    let world_center = (inst.model * vec4<f32>(cluster.bounds_sphere.xyz, 1.0)).xyz;
    let world_radius = cluster.bounds_sphere.w * max_scale;

    // 1. 6-plane frustum sphere intersection
    if ((cull_flags & CULL_FLAG_FRUSTUM) != 0u) {
        for (var p: u32 = 0u; p < 6u; p = p + 1u) {
            let pl = wg_planes[p];
            if (dot(pl.xyz, world_center) + pl.w < -world_radius) {
                atomicAdd(&stats.culled_frustum, 1u);
                return;
            }
        }
    }

    // 2. Conservative local-space backface normal-cone culling (exact even under non-uniform scale)
    let cutoff = cluster.normal_cone.w;
    if ((cull_flags & CULL_FLAG_BACKFACE) != 0u
        && (inst_flags & INST_FLAG_DISABLE_BACKFACE) == 0u
        && cutoff < 0.9995
    ) {
        let row0 = cross(c1, c2);
        let row1 = cross(c2, c0);
        let row2 = cross(c0, c1);
        let det = dot(c0, row0);
        if (det > 1e-8) {
            let rel_eye = u_cull.camera_pos_near.xyz - inst.model[3].xyz;
            let eye_local = vec3<f32>(
                dot(row0, rel_eye),
                dot(row1, rel_eye),
                dot(row2, rel_eye),
            ) / det;
            let to_cluster = cluster.bounds_sphere.xyz - eye_local;
            let dist_local = length(to_cluster);
            let local_radius = cluster.bounds_sphere.w;
            if (dist_local > local_radius) {
                let dir_local = to_cluster / dist_local;
                if (dot(dir_local, cluster.normal_cone.xyz) >= cutoff + (local_radius / dist_local)) {
                    atomicAdd(&stats.culled_backface, 1u);
                    return;
                }
            }
        }
    }

    // 3. Watertight screen-space projected error LOD selection
    let self_err_local = bitcast<f32>(cluster.errors_and_draw.x);
    let parent_err_local = bitcast<f32>(cluster.errors_and_draw.y);
    let packed_meta = cluster.errors_and_draw.w;
    let index_count = packed_meta & 0xFFFFu;
    let lod_level = (packed_meta >> 16u) & 0xFFu;

    if ((cull_flags & CULL_FLAG_LOD) != 0u && (inst_flags & INST_FLAG_FORCE_LOD0) == 0u) {
        let world_parent_center = (inst.model * vec4<f32>(cluster.parent_sphere.xyz, 1.0)).xyz;
        let world_parent_sphere = vec4<f32>(world_parent_center, cluster.parent_sphere.w * max_scale);
        let world_self_sphere = vec4<f32>(world_center, world_radius);

        let self_err_px = project_error_px(world_self_sphere, self_err_local * max_scale);
        let parent_err_px = project_error_px(world_parent_sphere, parent_err_local * max_scale);
        let threshold_px = u_cull.proj_viewport_err.y;

        if (!(self_err_px < threshold_px && parent_err_px >= threshold_px)) {
            atomicAdd(&stats.culled_lod, 1u);
            return;
        }
    } else if (lod_level != 0u) {
        atomicAdd(&stats.culled_lod, 1u);
        return;
    }

    // 3b. Conservative Hi-Z depth-max pyramid occlusion test (8-corner world AABB projection)
    if ((cull_flags & CULL_FLAG_HIZ_OCCLUSION) != 0u && u_hiz.hiz_flags.x != 0u) {
        atomicAdd(&hiz_stats.tested_hiz, 1u);
        let bmin = world_center - vec3<f32>(world_radius);
        let bmax = world_center + vec3<f32>(world_radius);
        let near_w = max(u_cull.camera_pos_near.w, 1e-4);

        var min_u: f32 = 1.0e9;
        var max_u: f32 = -1.0e9;
        var min_v: f32 = 1.0e9;
        var max_v: f32 = -1.0e9;
        var z_min: f32 = 1.0;
        var crosses_near: bool = false;

        for (var corner: u32 = 0u; corner < 8u; corner = corner + 1u) {
            let cx = select(bmin.x, bmax.x, (corner & 1u) != 0u);
            let cy = select(bmin.y, bmax.y, (corner & 2u) != 0u);
            let cz = select(bmin.z, bmax.z, (corner & 4u) != 0u);
            let clip = u_hiz.hiz_view_proj * vec4<f32>(cx, cy, cz, 1.0);
            if (clip.w <= near_w) {
                crosses_near = true;
                break;
            }
            let inv_w = 1.0 / clip.w;
            let u = (clip.x * inv_w) * 0.5 + 0.5;
            let v = 0.5 - (clip.y * inv_w) * 0.5;
            let ndc_z = clip.z * inv_w;
            min_u = min(min_u, u);
            max_u = max(max_u, u);
            min_v = min(min_v, v);
            max_v = max(max_v, v);
            z_min = min(z_min, ndc_z);
        }

        if (crosses_near || max_u < 0.0 || min_u > 1.0 || max_v < 0.0 || min_v > 1.0 || z_min <= 0.0) {
            atomicAdd(&hiz_stats.skipped_conservative, 1u);
        } else {
            let touches_edge = (min_u < 0.0 || max_u > 1.0 || min_v < 0.0 || max_v > 1.0);
            if (u_hiz.hiz_flags.y != 0u && touches_edge) {
                atomicAdd(&hiz_stats.skipped_conservative, 1u);
            } else {
                let u0 = clamp(min_u, 0.0, 1.0);
                let u1 = clamp(max_u, 0.0, 1.0);
                let v0 = clamp(min_v, 0.0, 1.0);
                let v1 = clamp(max_v, 0.0, 1.0);

                let hiz_w = u_hiz.hiz_size_mips_bias.x;
                let hiz_h = u_hiz.hiz_size_mips_bias.y;
                let max_mip_u = u32(max(u_hiz.hiz_size_mips_bias.z, 0.0));
                let depth_bias = u_hiz.hiz_size_mips_bias.w;

                let span_px = max((u1 - u0) * hiz_w, (v1 - v0) * hiz_h);
                var mip = min(u32(ceil(log2(max(span_px, 1.0)))), max_mip_u);

                var mip_w = max(u32(hiz_w) >> mip, 1u);
                var mip_h = max(u32(hiz_h) >> mip, 1u);
                var ix0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
                var ix1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
                var iy0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
                var iy1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);

                if ((ix1 - ix0 > 1 || iy1 - iy0 > 1) && mip < max_mip_u) {
                    mip = mip + 1u;
                    mip_w = max(u32(hiz_w) >> mip, 1u);
                    mip_h = max(u32(hiz_h) >> mip, 1u);
                    ix0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
                    ix1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
                    iy0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
                    iy1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);
                }

                let d00 = textureLoad(hiz_tex, vec2<i32>(ix0, iy0), i32(mip)).x;
                let d10 = textureLoad(hiz_tex, vec2<i32>(ix1, iy0), i32(mip)).x;
                let d01 = textureLoad(hiz_tex, vec2<i32>(ix0, iy1), i32(mip)).x;
                let d11 = textureLoad(hiz_tex, vec2<i32>(ix1, iy1), i32(mip)).x;
                let hiz_max_z = max(max(d00, d10), max(d01, d11));

                if (z_min > hiz_max_z + depth_bias) {
                    atomicAdd(&hiz_stats.culled_hiz, 1u);
                    return;
                }
            }
        }
    }

    // 4. Compact surviving cluster atomically into indirect draw buffers
    let slot = atomicAdd(&stats.visible_draws, 1u);
    if (lod_level == 0u) {
        atomicAdd(&stats.lod0_drawn, 1u);
    } else if (lod_level == 1u) {
        atomicAdd(&stats.lod1_drawn, 1u);
    } else {
        atomicAdd(&stats.lod2_plus_drawn, 1u);
    }
    atomicAdd(&single_draw_indirect.instance_count, 1u);

    if (slot < u_cull.counts_flags.y) {
        let first_index = cluster.errors_and_draw.z;
        var out_first_instance = select(
            inst.mesh_info.z,
            0u,
            (cull_flags & CULL_FLAG_ZERO_FIRST_INSTANCE) != 0u,
        );
        if ((cull_flags & CULL_FLAG_FIRST_INSTANCE_SLOT) != 0u) {
            out_first_instance = slot;
        }
        indirect_draws[slot] = GpuDrawIndexedIndirectArgs(
            index_count,
            1u,
            first_index,
            desc.base_vertex,
            out_first_instance,
        );
        visible_draws[slot] = GpuVisibleClusterDraw(
            desc.instance_index,
            desc.cluster_index,
            lod_level,
            first_index,
            index_count,
            desc.base_vertex,
            desc.draw_flags,
            0u,
        );
    }
}
"#;

/// WGSL `@compute @workgroup_size(64, 1, 1)` **top-down hierarchical** cluster-DAG culler.
///
/// One dispatch processes one LOD level of the frontier (`u_pass.lod_level`, highest first).
/// Every work item is a `(instance, cluster)` pair from the previous pass's child expansion:
///
/// * frustum-sphere reject  -> increment `frustum_culled`, prune the whole subtree;
/// * optional conservative Hi-Z test on the projected world-AABB screen box (max-depth pyramid
///   from `group(1)`) -> increment `hiz_culled` and prune the whole subtree when the box is
///   strictly behind every depth sample it covers;
/// * active cut node (`self_error_px < pixel_error_threshold`) -> backface-cone reject or emit
///   `GpuVisibleClusterDraw` + `GpuDrawIndexedIndirectArgs` atomically;
/// * otherwise              -> append the node's children into `frontier_out` with
///   `atomicAdd(&state.frontier_len[lod - 1], child_count)`.
///
/// Bindings: 0 frame uniform, 1 clusters, 2 instances, 3 DAG nodes, 4 child indices,
/// 5 shared frontier work-item store (all LOD levels), 6 visible draws, 7 indirect draws,
/// 8 state counters (selected, overflow, per-level frontier lengths + per-level atomics stats),
/// 9 per-level pass uniform. Group 1 is the Hi-Z input: 0 uniform (96 B), 1 `R32Float`
/// max-depth pyramid. Exactly 8 storage buffers so the default WebGPU limit suffices.
pub const NANITE_CLUSTER_HIERARCHY_CULL_WGSL: &str = r#"
const CULL_FLAG_FRUSTUM: u32 = 1u;
const CULL_FLAG_BACKFACE: u32 = 2u;
const CULL_FLAG_LOD: u32 = 4u;
const CULL_FLAG_ZERO_FIRST_INSTANCE: u32 = 8u;
const CULL_FLAG_HIZ_OCCLUSION: u32 = 16u;

const INST_FLAG_DISABLE_BACKFACE: u32 = 1u;
const INST_FLAG_FORCE_LOD0: u32 = 2u;

struct GpuClusterBounds {
    bounds_sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    parent_sphere: vec4<f32>,
    errors_and_draw: vec4<u32>,
};

struct GpuClusterInstance {
    model: mat4x4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};

struct GpuDrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct GpuVisibleClusterDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
};

struct GpuClusterDagNode {
    parent: u32,
    first_child: u32,
    child_count: u32,
    flags: u32,
};

struct GpuClusterDagWorkItem {
    instance_index: u32,
    cluster_index: u32,
};

struct GpuHierarchyCullUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    proj_viewport_err: vec4<f32>,
    counts_flags: vec4<u32>,
};

struct GpuHierarchyPassUniforms {
    lod_level: u32,
    frontier_capacity: u32,
    next_frontier_capacity: u32,
    frontier_in_offset: u32,
    frontier_out_offset: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

struct GpuHiZCullUniforms {
    hiz_view_proj: mat4x4<f32>,
    hiz_size_mips_bias: vec4<f32>,
    hiz_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_frame: GpuHierarchyCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuClusterBounds>;
@group(0) @binding(2) var<storage, read> instances: array<GpuClusterInstance>;
@group(0) @binding(3) var<storage, read> dag_nodes: array<GpuClusterDagNode>;
@group(0) @binding(4) var<storage, read> child_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> frontier_items: array<GpuClusterDagWorkItem>;
@group(0) @binding(6) var<storage, read_write> visible_draws: array<GpuVisibleClusterDraw>;
@group(0) @binding(7) var<storage, read_write> indirect_draws: array<GpuDrawIndexedIndirectArgs>;
@group(0) @binding(8) var<storage, read_write> state_counters: array<atomic<u32>>;
@group(0) @binding(9) var<uniform> u_pass: GpuHierarchyPassUniforms;
@group(1) @binding(0) var<uniform> u_hiz: GpuHiZCullUniforms;
@group(1) @binding(1) var hiz_tex: texture_2d<f32>;

var<workgroup> wg_planes: array<vec4<f32>, 6>;

// `state_counters` layout (all words are atomic<u32>):
//   [0]                    selected count
//   [1]                    overflow count
//   [2 + level]            frontier length of that LOD level
//   [2 + lod_count + level * 8 + k]  per-level stat word k (see STAT_* below)
//   [2 + lod_count + lod_count * 8]  global Hi-Z counters: tested, culled, skipped
const STAT_VISITED: u32 = 0u;
const STAT_FRUSTUM_CULLED: u32 = 1u;
const STAT_BACKFACE_CULLED: u32 = 2u;
const STAT_SELECTED: u32 = 3u;
const STAT_DESCENDED: u32 = 4u;
const STAT_CHILDREN_ENQUEUED: u32 = 5u;
const STAT_DEAD_END: u32 = 6u;
const STAT_HIZ_CULLED: u32 = 7u;
const STAT_WORDS: u32 = 8u;

// A plane without a direction (the far one of an infinite projection) shuts nothing out.
fn normalize_plane(p: vec4<f32>) -> vec4<f32> {
    let len = length(p.xyz);
    return select(vec4<f32>(0.0, 0.0, 0.0, 1.0), p / len, len > 1e-8);
}

fn extract_frustum_planes(vp: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    return array<vec4<f32>, 6>(
        normalize_plane(r3 + r0),
        normalize_plane(r3 - r0),
        normalize_plane(r3 + r1),
        normalize_plane(r3 - r1),
        normalize_plane(r2),
        normalize_plane(r3 - r2),
    );
}

fn project_error_px(sphere_world: vec4<f32>, err_m: f32) -> f32 {
    if (err_m <= 0.0) {
        return 0.0;
    }
    if (err_m > 1.0e20) {
        return 1.0e20;
    }
    let dist = max(
        distance(u_frame.camera_pos_near.xyz, sphere_world.xyz) - sphere_world.w,
        u_frame.camera_pos_near.w,
    );
    return (err_m * u_frame.proj_viewport_err.x) / dist;
}

// Conservative projected-bounds Hi-Z classification.
// Returns: 1 = provably occluded (prune the subtree), 2 = could not test conservatively,
// 0 = not occluded. The world AABB of the sphere encloses the sphere (and, because a parent's
// bounds sphere encloses all descendants' spheres, the whole subtree).
fn hiz_classify(world_center: vec3<f32>, world_radius: f32) -> i32 {
    let bmin = world_center - vec3<f32>(world_radius);
    let bmax = world_center + vec3<f32>(world_radius);
    let near_w = max(u_frame.camera_pos_near.w, 1e-4);

    var min_u: f32 = 1.0e9;
    var max_u: f32 = -1.0e9;
    var min_v: f32 = 1.0e9;
    var max_v: f32 = -1.0e9;
    var z_min: f32 = 1.0e9;
    var crosses_near: bool = false;

    for (var corner: u32 = 0u; corner < 8u; corner = corner + 1u) {
        let cx = select(bmin.x, bmax.x, (corner & 1u) != 0u);
        let cy = select(bmin.y, bmax.y, (corner & 2u) != 0u);
        let cz = select(bmin.z, bmax.z, (corner & 4u) != 0u);
        let clip = u_hiz.hiz_view_proj * vec4<f32>(cx, cy, cz, 1.0);
        if (clip.w <= near_w) {
            crosses_near = true;
            break;
        }
        let inv_w = 1.0 / clip.w;
        let ndc = clip.xyz * inv_w;
        min_u = min(min_u, ndc.x * 0.5 + 0.5);
        max_u = max(max_u, ndc.x * 0.5 + 0.5);
        min_v = min(min_v, 0.5 - ndc.y * 0.5);
        max_v = max(max_v, 0.5 - ndc.y * 0.5);
        z_min = min(z_min, ndc.z);
    }

    // Any near/ndc-depth range uncertainty, fully off-screen projection, or depth inside
    // [0,1] that we could not prove is covered is skipped (never culled).
    if (crosses_near || z_min <= 0.0 || z_min >= 1.0) {
        return 2;
    }
    if (max_u <= 0.0 || min_u >= 1.0 || max_v <= 0.0 || min_v >= 1.0) {
        return 2;
    }

    let u0 = clamp(min_u, 0.0, 1.0);
    let u1 = clamp(max_u, 0.0, 1.0);
    let v0 = clamp(min_v, 0.0, 1.0);
    let v1 = clamp(max_v, 0.0, 1.0);

    let hiz_w = u_hiz.hiz_size_mips_bias.x;
    let hiz_h = u_hiz.hiz_size_mips_bias.y;
    let max_mip = u32(max(u_hiz.hiz_size_mips_bias.z, 0.0));
    let depth_bias = max(u_hiz.hiz_size_mips_bias.w, 0.0);

    // Pick a mip where the (clamped) screen box spans at most ~2 texels on its longer axis,
    // then retain all texels intersecting the box. A mip texel is the max of its covered base
    // texels, so taking the max over all intersecting blocks is a conservative coverage test.
    let span_px = max((u1 - u0) * hiz_w, (v1 - v0) * hiz_h);
    var mip = min(u32(max(ceil(log2(max(span_px, 1.0))), 0.0)), max_mip);
    var mip_w = max(u32(hiz_w) >> mip, 1u);
    var mip_h = max(u32(hiz_h) >> mip, 1u);
    var ix0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
    var ix1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
    var iy0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
    var iy1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);

    for (var guard: u32 = 0u; guard < 32u; guard = guard + 1u) {
        if (((ix1 - ix0) <= 2 && (iy1 - iy0) <= 2) || mip >= max_mip) {
            break;
        }
        mip = mip + 1u;
        mip_w = max(u32(hiz_w) >> mip, 1u);
        mip_h = max(u32(hiz_h) >> mip, 1u);
        ix0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
        ix1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
        iy0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
        iy1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);
    }

    var hiz_max: f32 = 0.0;
    for (var yy: i32 = iy0; yy <= iy1; yy = yy + 1) {
        for (var xx: i32 = ix0; xx <= ix1; xx = xx + 1) {
            hiz_max = max(hiz_max, textureLoad(hiz_tex, vec2<i32>(xx, yy), i32(mip)).x);
        }
    }
    if (z_min > hiz_max + depth_bias) {
        return 1;
    }
    return 0;
}

@compute @workgroup_size(64, 1, 1)
fn cs_hierarchy_cull_clusters(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Must run before any early return so every lane reaches the barrier.
    if (lid.x == 0u) {
        wg_planes = extract_frustum_planes(u_frame.view_proj);
    }
    workgroupBarrier();

    let level = u_pass.lod_level;
    let stat_base = 2u + u_frame.counts_flags.y + level * STAT_WORDS;
    let frontier_len = atomicLoad(&state_counters[2u + level]);
    let idx = gid.x;
    if (idx >= frontier_len || idx >= u_pass.frontier_capacity) {
        return;
    }
    atomicAdd(&state_counters[stat_base + STAT_VISITED], 1u);

    let item = frontier_items[u_pass.frontier_in_offset + idx];
    let inst = instances[item.instance_index];
    let cluster = clusters[item.cluster_index];
    let cull_flags = u_frame.counts_flags.x;
    let inst_flags = inst.mesh_info.w;

    let c0 = inst.model[0].xyz;
    let c1 = inst.model[1].xyz;
    let c2 = inst.model[2].xyz;
    let max_scale = max(max(length(c0), length(c1)), length(c2));
    let world_center = (inst.model * vec4<f32>(cluster.bounds_sphere.xyz, 1.0)).xyz;
    let world_radius = cluster.bounds_sphere.w * max_scale;

    // 1. 6-plane frustum sphere intersection: a rejected node prunes its entire subtree.
    if ((cull_flags & CULL_FLAG_FRUSTUM) != 0u) {
        for (var p: u32 = 0u; p < 6u; p = p + 1u) {
            let pl = wg_planes[p];
            if (dot(pl.xyz, world_center) + pl.w < -world_radius) {
                atomicAdd(&state_counters[stat_base + STAT_FRUSTUM_CULLED], 1u);
                return;
            }
        }
    }

    // 1b. Conservative Hi-Z occlusion. Passing node is pruned together with its subtree.
    if ((cull_flags & CULL_FLAG_HIZ_OCCLUSION) != 0u && u_hiz.hiz_flags.x != 0u) {
        let hiz_base = 2u + u_frame.counts_flags.y + u_frame.counts_flags.y * STAT_WORDS;
        atomicAdd(&state_counters[hiz_base], 1u);
        let verdict = hiz_classify(world_center, world_radius);
        if (verdict == 2) {
            atomicAdd(&state_counters[hiz_base + 2u], 1u);
        } else if (verdict == 1) {
            atomicAdd(&state_counters[stat_base + STAT_HIZ_CULLED], 1u);
            atomicAdd(&state_counters[hiz_base + 1u], 1u);
            return;
        }
    }

    // 2. Active cut node test (screen-space error) using the validated self error / sphere.
    let self_err_local = bitcast<f32>(cluster.errors_and_draw.x);
    let packed_meta = cluster.errors_and_draw.w;
    let index_count = packed_meta & 0xFFFFu;
    let cluster_lod = (packed_meta >> 16u) & 0xFFu;
    let use_lod = (cull_flags & CULL_FLAG_LOD) != 0u && (inst_flags & INST_FLAG_FORCE_LOD0) == 0u;
    var is_active: bool = false;
    if (use_lod) {
        let self_err_px = project_error_px(
            vec4<f32>(world_center, world_radius),
            self_err_local * max_scale,
        );
        is_active = self_err_px < u_frame.proj_viewport_err.y;
    } else {
        is_active = cluster_lod == 0u;
    }

    if (is_active) {
        // 3. Conservative local-space backface normal-cone test (active nodes only).
        let cutoff = cluster.normal_cone.w;
        if ((cull_flags & CULL_FLAG_BACKFACE) != 0u
            && (inst_flags & INST_FLAG_DISABLE_BACKFACE) == 0u
            && cutoff < 0.9995
        ) {
            let row0 = cross(c1, c2);
            let row1 = cross(c2, c0);
            let row2 = cross(c0, c1);
            let det = dot(c0, row0);
            if (det > 1e-8) {
                let rel_eye = u_frame.camera_pos_near.xyz - inst.model[3].xyz;
                let eye_local = vec3<f32>(
                    dot(row0, rel_eye),
                    dot(row1, rel_eye),
                    dot(row2, rel_eye),
                ) / det;
                let to_cluster = cluster.bounds_sphere.xyz - eye_local;
                let dist_local = length(to_cluster);
                let local_radius = cluster.bounds_sphere.w;
                if (dist_local > local_radius) {
                    let dir_local = to_cluster / dist_local;
                    if (dot(dir_local, cluster.normal_cone.xyz) >= cutoff + (local_radius / dist_local)) {
                        atomicAdd(&state_counters[stat_base + STAT_BACKFACE_CULLED], 1u);
                        return;
                    }
                }
            }
        }

        // 4. Emit the active cut node into the compacted outputs.
        atomicAdd(&state_counters[stat_base + STAT_SELECTED], 1u);
        let slot = atomicAdd(&state_counters[0], 1u);
        if (slot < u_frame.counts_flags.z) {
            let first_index = cluster.errors_and_draw.z;
            let out_first_instance = select(
                inst.mesh_info.z,
                0u,
                (cull_flags & CULL_FLAG_ZERO_FIRST_INSTANCE) != 0u,
            );
            visible_draws[slot] = GpuVisibleClusterDraw(
                item.instance_index,
                item.cluster_index,
                cluster_lod,
                first_index,
                index_count,
                0,
                item.instance_index,
                0u,
            );
            indirect_draws[slot] = GpuDrawIndexedIndirectArgs(
                index_count,
                1u,
                first_index,
                0,
                out_first_instance,
            );
        } else {
            atomicAdd(&state_counters[1], 1u);
        }
        return;
    }

    // 5. Descend: atomically append this node's children to the next (finer) frontier.
    atomicAdd(&state_counters[stat_base + STAT_DESCENDED], 1u);
    let dag_node = dag_nodes[item.cluster_index];
    let child_count = dag_node.child_count;
    if (level == 0u || child_count == 0u) {
        atomicAdd(&state_counters[stat_base + STAT_DEAD_END], 1u);
        return;
    }
    let base = atomicAdd(&state_counters[2u + level - 1u], child_count);
    atomicAdd(&state_counters[stat_base + STAT_CHILDREN_ENQUEUED], child_count);
    if (base + child_count <= u_pass.next_frontier_capacity) {
        for (var k: u32 = 0u; k < child_count; k = k + 1u) {
            frontier_items[u_pass.frontier_out_offset + base + k] = GpuClusterDagWorkItem(
                item.instance_index,
                child_indices[dag_node.first_child + k],
            );
        }
    } else {
        atomicAdd(&state_counters[1], 1u);
    }
}
"#;

/// Tiny single-invocation compute shader that turns one GPU frontier length into the
/// `dispatch_workgroups_indirect` argument block for the next (finer) LOD level.
///
/// The level-synchronous hierarchy cull cannot write its own successor's dispatch size: the
/// frontier length is only final once every workgroup of the current level has finished. This
/// pass runs right after a level's cull pass (one 1x1x1 workgroup) and writes
/// `ceil(frontier_len / 64)` (clamped to `[1, ceil(frontier_capacity / 64)]` for a non-empty
/// level) into `dispatch_args[level]`, which the next `encode_cull` pass consumes via
/// `dispatch_workgroups_indirect`.
pub const NANITE_HIERARCHY_DISPATCH_ARGS_WGSL: &str = r#"
struct GpuHierarchyPassUniforms {
    lod_level: u32,
    frontier_capacity: u32,
    next_frontier_capacity: u32,
    frontier_in_offset: u32,
    frontier_out_offset: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

struct HierarchyIndirectDispatchArgs {
    x: u32,
    y: u32,
    z: u32,
};

@group(0) @binding(0) var<storage, read_write> state_counters: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> dispatch_args: array<HierarchyIndirectDispatchArgs>;
@group(0) @binding(2) var<uniform> u_pass: GpuHierarchyPassUniforms;

@compute @workgroup_size(1, 1, 1)
fn cs_hierarchy_prepare_dispatch() {
    let level = u_pass.lod_level;
    let frontier_len = atomicLoad(&state_counters[2u + level]);
    let max_groups = (u_pass.frontier_capacity + 63u) / 64u;
    let needed = (frontier_len + 63u) / 64u;
    // One workgroup floor for non-empty levels keeps every indirect dispatch dimension >= 1
    // (empty frontiers then early-out in the cull kernel); an overflowed frontier is clamped to
    // the static per-level ceiling.
    var groups = max(needed, 1u);
    groups = min(groups, max_groups);
    dispatch_args[level] = HierarchyIndirectDispatchArgs(groups, 1u, 1u);
}
"#;

// ============================================================================
// 4. Hardware wgpu 30 Nanite Cluster Culler & Indirect Draw Driver
// ============================================================================

/// Per-frame camera & LOD parameters passed to [`NaniteClusterCullerGpu::encode_cull`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NaniteCullParams {
    /// Combined camera `projection * view` matrix (6 frustum planes extracted on GPU).
    pub view_proj: Mat4,
    /// Camera `projection` matrix (used for exact `proj_m11` vertical screen error projection).
    pub projection: Mat4,
    /// Camera eye world position.
    pub camera_pos: Vec3,
    /// Camera near plane distance (`> 0`).
    pub near_plane: f32,
    /// Render target width in pixels.
    pub viewport_width: u32,
    /// Render target height in pixels.
    pub viewport_height: u32,
    /// Screen-space geometric error budget in pixels (default `1.0`).
    pub pixel_error_threshold: f32,
    /// Active cull bitflags (`DEFAULT_CULL_FLAGS`).
    pub cull_flags: u32,
}

impl NaniteCullParams {
    /// Construct culling parameters with `pixel_error_threshold = 1.0` and all culls enabled.
    #[must_use]
    pub const fn new(
        view_proj: Mat4,
        projection: Mat4,
        camera_pos: Vec3,
        near_plane: f32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Self {
        Self {
            view_proj,
            projection,
            camera_pos,
            near_plane,
            viewport_width,
            viewport_height,
            pixel_error_threshold: DEFAULT_PIXEL_ERROR_THRESHOLD,
            cull_flags: DEFAULT_CULL_FLAGS,
        }
    }

    /// Pack into 112-byte [`GpuClusterCullUniforms`].
    #[must_use]
    pub fn to_uniforms(
        &self,
        total_draw_descs: u32,
        max_indirect_draws: u32,
    ) -> GpuClusterCullUniforms {
        let vp_w = self.viewport_width.max(1) as f32;
        let vp_h = self.viewport_height.max(1) as f32;
        let proj_m11 = self.projection.y_axis.y.abs().max(1e-4);
        let proj_scale = 0.5 * vp_h * proj_m11;
        GpuClusterCullUniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            camera_pos_near: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                self.near_plane.max(1e-4),
            ],
            proj_viewport_err: [proj_scale, self.pixel_error_threshold.max(1e-4), vp_w, vp_h],
            counts_flags: [total_draw_descs, max_indirect_draws, self.cull_flags, 0],
        }
    }

    /// Pack the per-frame uniform block for `cs_hierarchy_cull_clusters`.
    ///
    /// `proj_scale` is derived with the same formula as [`Self::to_uniforms`] so the GPU
    /// hierarchy kernel and the CPU oracle compare the identical screen-space error metric.
    #[must_use]
    pub fn to_hierarchy_uniforms(
        &self,
        lod_count: u32,
        max_selected_draws: u32,
    ) -> GpuHierarchyCullUniforms {
        let vp_w = self.viewport_width.max(1) as f32;
        let vp_h = self.viewport_height.max(1) as f32;
        let proj_m11 = self.projection.y_axis.y.abs().max(1e-4);
        let proj_scale = 0.5 * vp_h * proj_m11;
        GpuHierarchyCullUniforms {
            view_proj: self.view_proj.to_cols_array_2d(),
            camera_pos_near: [
                self.camera_pos.x,
                self.camera_pos.y,
                self.camera_pos.z,
                self.near_plane.max(1e-4),
            ],
            proj_viewport_err: [proj_scale, self.pixel_error_threshold.max(1e-4), vp_w, vp_h],
            counts_flags: [self.cull_flags, lod_count, max_selected_draws, 0],
        }
    }
}

// ============================================================================
// 4b. Top-down hierarchical cluster-DAG traversal (first hierarchical cull)
// ============================================================================

/// Per-LOD telemetry of a top-down hierarchical cluster traversal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HierarchicalCullLevelStats {
    /// LOD level these counters belong to.
    pub lod_level: u32,
    /// Nodes of this level that were placed on the traversal frontier.
    pub frontier_nodes: u32,
    /// Frontier nodes actually tested (frustum + error).
    pub visited: u32,
    /// Nodes rejected by the frustum sphere test (their whole subtree is pruned).
    pub frustum_culled: u32,
    /// Nodes selected as the active representation at this level.
    pub selected: u32,
    /// Nodes that were the active cut node but rejected by backface normal-cone culling.
    pub backface_culled: u32,
    /// Nodes whose children were pushed onto the next (finer) frontier.
    pub descended: u32,
    /// Child links enqueued by the descended nodes.
    pub children_enqueued: u32,
    /// Nodes rejected by the conservative Hi-Z test in the Hi-Z traversal variant (0 otherwise).
    pub hiz_culled: u32,
}

/// Result of the top-down hierarchical DAG traversal over one [`ClusteredMesh`].
///
/// This is a real top-down traversal: it starts at the roots (top LOD) and only descends into
/// children when a node is not the active cut. The selection is the same LOD cut the flat
/// over-all-clusters GPU cull computes, but the work is proportional to the number of *visited*
/// nodes rather than to every cluster in the hierarchy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HierarchicalClusterCut {
    /// Selected clusters (one `GpuVisibleClusterDraw` per active node / instance).
    pub selected: Vec<GpuVisibleClusterDraw>,
    /// Matching indirect draw arguments.
    pub draw_args: Vec<GpuDrawIndexedIndirectArgs>,
    /// Per-LOD traversal telemetry (index = LOD level).
    pub level_stats: Vec<HierarchicalCullLevelStats>,
    /// Nodes tested by the traversal (sum of `level_stats[*].visited`).
    pub nodes_visited: u64,
    /// Flat baseline: every `(instance, cluster)` pair the flat culler tests.
    pub flat_total_tested: u64,
    /// Number of selected clusters (= `selected.len()`).
    pub selected_clusters: u32,
    /// Total triangles of the selected cut.
    pub selected_triangles: u64,
    /// Total indices of the selected cut.
    pub selected_index_count: u64,
    /// Total nodes in the hierarchy.
    pub total_nodes: u32,
    /// Instances traversed.
    pub instances: u32,
}

impl HierarchicalClusterCut {
    /// Deterministic ascending selected cluster indices (for set comparison with flat culls).
    #[must_use]
    pub fn sorted_cluster_indices(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.selected.iter().map(|d| d.cluster_index).collect();
        v.sort_unstable();
        v
    }

    /// Selected clusters per LOD level (derived from the selected draw records).
    #[must_use]
    pub fn selected_by_lod(&self) -> Vec<u32> {
        let mut v = vec![0u32; self.level_stats.len()];
        for d in &self.selected {
            if let Some(slot) = v.get_mut(d.lod_level as usize) {
                *slot += 1;
            }
        }
        v
    }
}

/// CPU mirror of a max-depth Hi-Z pyramid used by the hierarchy Hi-Z oracle.
///
/// Mip 0 holds the per-texel maximum depth (the same `R32Float` values as
/// [`NaniteHiZPyramid`]); every further mip is the max of its 2x2 parent block. The traversal
/// oracle reproduces the GPU kernel's conservative screen-box test against these values.
/// Read the data back from a live GPU pyramid with [`NaniteHiZPyramid::readback_cpu_pyramid`].
#[derive(Clone, Debug, PartialEq)]
pub struct CpuHiZPyramid {
    width: u32,
    height: u32,
    mips: Vec<Vec<f32>>,
}

impl CpuHiZPyramid {
    /// Wrap GPU-matching mips, mip 0 first. Dimensions are the mip-0 power-of-two dimensions.
    #[must_use]
    pub fn from_mips(width: u32, height: u32, mips: Vec<Vec<f32>>) -> Self {
        debug_assert!(!mips.is_empty());
        debug_assert_eq!(mips[0].len(), (width * height) as usize);
        Self {
            width,
            height,
            mips,
        }
    }

    /// Build a CPU max-depth pyramid from a power-of-two base mip (mirrors
    /// `cs_hiz_downsample`: max of the 2x2 block, clamped at odd edges).
    #[must_use]
    pub fn from_mip0(mip0: &[f32], width: u32, height: u32) -> Self {
        assert_eq!(mip0.len(), (width * height) as usize);
        let mut mips = vec![mip0.to_vec()];
        let (mut w, mut h) = (width, height);
        while w > 1 || h > 1 {
            let nw = (w / 2).max(1);
            let nh = (h / 2).max(1);
            let src = mips.last().expect("non-empty mips");
            let mut next = vec![0.0f32; (nw * nh) as usize];
            for y in 0..nh {
                for x in 0..nw {
                    let sx0 = (x * 2).min(w - 1) as usize;
                    let sy0 = (y * 2).min(h - 1) as usize;
                    let sx1 = (sx0 + 1).min(w as usize - 1);
                    let sy1 = (sy0 + 1).min(h as usize - 1);
                    let d = src[sy0 * w as usize + sx0]
                        .max(src[sy0 * w as usize + sx1])
                        .max(src[sy1 * w as usize + sx0])
                        .max(src[sy1 * w as usize + sx1]);
                    next[(y * nw + x) as usize] = d;
                }
            }
            mips.push(next);
            w = nw;
            h = nh;
        }
        Self {
            width,
            height,
            mips,
        }
    }

    /// Mip-0 width in texels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Mip-0 height in texels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Number of stored mips.
    #[must_use]
    pub fn mip_count(&self) -> u32 {
        self.mips.len() as u32
    }

    /// Stored mips, mip 0 first.
    #[must_use]
    pub fn mips(&self) -> &[Vec<f32>] {
        &self.mips
    }

    /// Conservative Hi-Z classification mirroring the WGSL `hiz_classify` function.
    ///
    /// Returns `1` = provably occluded, `2` = could not test conservatively, `0` = not occluded.
    fn classify(
        &self,
        view_proj: &Mat4,
        world_center: Vec3,
        world_radius: f32,
        near: f32,
        depth_bias: f32,
    ) -> i32 {
        let bmin = world_center - Vec3::splat(world_radius);
        let bmax = world_center + Vec3::splat(world_radius);
        let near_w = near.max(1e-4);
        let mut min_u = 1.0e9f32;
        let mut max_u = -1.0e9f32;
        let mut min_v = 1.0e9f32;
        let mut max_v = -1.0e9f32;
        let mut z_min = 1.0e9f32;
        let mut crosses_near = false;
        for corner in 0..8u32 {
            let cx = if corner & 1 != 0 { bmax.x } else { bmin.x };
            let cy = if corner & 2 != 0 { bmax.y } else { bmin.y };
            let cz = if corner & 4 != 0 { bmax.z } else { bmin.z };
            let clip = *view_proj * bevy_math::Vec4::new(cx, cy, cz, 1.0);
            if clip.w <= near_w {
                crosses_near = true;
                break;
            }
            let inv_w = 1.0 / clip.w;
            let ndc = clip.truncate() * inv_w;
            min_u = min_u.min(ndc.x * 0.5 + 0.5);
            max_u = max_u.max(ndc.x * 0.5 + 0.5);
            min_v = min_v.min(0.5 - ndc.y * 0.5);
            max_v = max_v.max(0.5 - ndc.y * 0.5);
            z_min = z_min.min(ndc.z);
        }
        if crosses_near || z_min <= 0.0 || z_min >= 1.0 {
            return 2;
        }
        if max_u <= 0.0 || min_u >= 1.0 || max_v <= 0.0 || min_v >= 1.0 {
            return 2;
        }
        let u0 = min_u.clamp(0.0, 1.0);
        let u1 = max_u.clamp(0.0, 1.0);
        let v0 = min_v.clamp(0.0, 1.0);
        let v1 = max_v.clamp(0.0, 1.0);
        let hiz_w = self.width as f32;
        let hiz_h = self.height as f32;
        let max_mip = self.mips.len().saturating_sub(1) as u32;
        let depth_bias = depth_bias.max(0.0);
        let span_px = ((u1 - u0) * hiz_w).max((v1 - v0) * hiz_h);
        let mut mip = (span_px.max(1.0).log2().ceil().max(0.0) as u32).min(max_mip);
        let mut mip_w = (self.width >> mip).max(1);
        let mut mip_h = (self.height >> mip).max(1);
        let mut ix0 = ((u0 * mip_w as f32).floor() as i32).clamp(0, mip_w as i32 - 1);
        let mut ix1 = ((u1 * mip_w as f32).floor() as i32).clamp(0, mip_w as i32 - 1);
        let mut iy0 = ((v0 * mip_h as f32).floor() as i32).clamp(0, mip_h as i32 - 1);
        let mut iy1 = ((v1 * mip_h as f32).floor() as i32).clamp(0, mip_h as i32 - 1);
        for _ in 0..32 {
            if (ix1 - ix0 <= 2 && iy1 - iy0 <= 2) || mip >= max_mip {
                break;
            }
            mip += 1;
            mip_w = (self.width >> mip).max(1);
            mip_h = (self.height >> mip).max(1);
            ix0 = ((u0 * mip_w as f32).floor() as i32).clamp(0, mip_w as i32 - 1);
            ix1 = ((u1 * mip_w as f32).floor() as i32).clamp(0, mip_w as i32 - 1);
            iy0 = ((v0 * mip_h as f32).floor() as i32).clamp(0, mip_h as i32 - 1);
            iy1 = ((v1 * mip_h as f32).floor() as i32).clamp(0, mip_h as i32 - 1);
        }
        let data = &self.mips[mip as usize];
        let mut hiz_max = 0.0f32;
        for yy in iy0..=iy1 {
            for xx in ix0..=ix1 {
                hiz_max = hiz_max.max(data[(yy as u32 * mip_w + xx as u32) as usize]);
            }
        }
        if z_min > hiz_max + depth_bias {
            1
        } else {
            0
        }
    }
}

/// Extract the six normalized frustum planes from `view_proj` exactly like `cs_cull_clusters`.
fn frustum_planes_from_view_proj(view_proj: &Mat4) -> [[f32; 4]; 6] {
    let m = view_proj.to_cols_array_2d();
    let r0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
    let r1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
    let r2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
    let r3 = [m[0][3], m[1][3], m[2][3], m[3][3]];
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let mut planes = [
        add(r3, r0),
        sub(r3, r0),
        add(r3, r1),
        sub(r3, r1),
        r2,
        sub(r3, r2),
    ];
    for p in &mut planes {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-8 {
            p[0] /= len;
            p[1] /= len;
            p[2] /= len;
            p[3] /= len;
        } else {
            *p = [0.0, 0.0, 0.0, 1.0];
        }
    }
    planes
}

#[inline]
fn sphere_outside_frustum(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
    for p in planes {
        if p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3] < -radius {
            return true;
        }
    }
    false
}

#[inline]
fn project_error_px_cpu(
    center: Vec3,
    radius: f32,
    err_m: f32,
    proj_scale: f32,
    near: f32,
    eye: Vec3,
) -> f32 {
    if err_m <= 0.0 {
        return 0.0;
    }
    if err_m > 1.0e20 {
        return 1.0e20;
    }
    let dist = ((eye - center).length() - radius).max(near);
    (err_m * proj_scale) / dist
}

/// CPU mirror of the shader's local-space backface normal-cone test for one cluster.
fn cluster_backface_culled(
    cluster: &ClusterMeta,
    inst: &GpuClusterInstance,
    eye: Vec3,
) -> bool {
    let cutoff = cluster.cone_cutoff;
    if cutoff >= 0.9995 {
        return false;
    }
    let c0 = Vec3::new(inst.model[0][0], inst.model[0][1], inst.model[0][2]);
    let c1 = Vec3::new(inst.model[1][0], inst.model[1][1], inst.model[1][2]);
    let c2 = Vec3::new(inst.model[2][0], inst.model[2][1], inst.model[2][2]);
    let row0 = c1.cross(c2);
    let row1 = c2.cross(c0);
    let row2 = c0.cross(c1);
    let det = c0.dot(row0);
    if det <= 1e-8 {
        return false;
    }
    let rel_eye = eye
        - Vec3::new(
            inst.model[3][0],
            inst.model[3][1],
            inst.model[3][2],
        );
    let eye_local = Vec3::new(row0.dot(rel_eye), row1.dot(rel_eye), row2.dot(rel_eye)) / det;
    let center_local = Vec3::from_array(cluster.bounds_center);
    let to_cluster = center_local - eye_local;
    let dist_local = to_cluster.length();
    let local_radius = cluster.bounds_radius;
    if dist_local > local_radius {
        let dir_local = to_cluster / dist_local;
        let axis = Vec3::from_array(cluster.cone_axis);
        if dir_local.dot(axis) >= cutoff + (local_radius / dist_local) {
            return true;
        }
    }
    false
}

/// Traverse one [`ClusteredMesh`] hierarchy **top-down** and select the active LOD cut.
///
/// Mirrors the flat `cs_cull_clusters` predicates (frustum sphere, local-space backface normal
/// cone, screen-space error cut) but visits the DAG from its roots:
///
/// * a node outside the frustum is rejected and its whole subtree is pruned;
/// * a node with `self_error_px < pixel_error_threshold` is the active cut node; it is kept unless
///   its own normal cone culls it (a rejected active node ends its subtree, matching the flat cut);
/// * otherwise the traversal descends to its children.
///
/// Every non-root cluster must have a parent and roots must be only at the top LOD level
/// ([`ClusteredMesh::validate_cluster_dag`]); the function errors otherwise. Each instance is
/// expected to address this single mesh (`mesh_info[0] == 0`, `mesh_info[1] >= mesh.clusters.len()`);
/// `base_vertex` is emitted as `0` and `draw_flags` as the instance index (identical to
/// [`pack_combined_cluster_scene`] for a single pure mesh placement).
pub fn hierarchical_cull_clusters_top_down(
    mesh: &ClusteredMesh,
    instances: &[GpuClusterInstance],
    params: &NaniteCullParams,
) -> Result<HierarchicalClusterCut, NaniteClusterError> {
    hierarchical_cull_clusters_top_down_inner(mesh, instances, params, None)
}

/// CPU oracle for [`NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz`].
///
/// Identical top-down traversal, additionally applying the conservative Hi-Z predicate
/// (`hiz_classify`) after the frustum test (the GPU forces the Hi-Z flag on for
/// `encode_cull_with_hiz`, so this oracle always applies it too). Rejected nodes prune their
/// whole subtree and increment `level_stats[*].hiz_culled`. `hiz_view_proj` is the view-projection
/// that produced the pyramid and `depth_bias` is added to the sampled max depth.
pub fn hierarchical_cull_clusters_top_down_hiz(
    mesh: &ClusteredMesh,
    instances: &[GpuClusterInstance],
    params: &NaniteCullParams,
    hiz: &CpuHiZPyramid,
    hiz_view_proj: &Mat4,
    depth_bias: f32,
) -> Result<HierarchicalClusterCut, NaniteClusterError> {
    hierarchical_cull_clusters_top_down_inner(
        mesh,
        instances,
        params,
        Some((hiz, *hiz_view_proj, depth_bias.max(0.0))),
    )
}

fn hierarchical_cull_clusters_top_down_inner(
    mesh: &ClusteredMesh,
    instances: &[GpuClusterInstance],
    params: &NaniteCullParams,
    hiz: Option<(&CpuHiZPyramid, Mat4, f32)>,
) -> Result<HierarchicalClusterCut, NaniteClusterError> {
    mesh.validate_cluster_dag()
        .map_err(NaniteClusterError::InvalidInput)?;
    let n = mesh.clusters.len();
    if n == 0 || mesh.lod_count == 0 {
        return Err(NaniteClusterError::InvalidInput(
            "hierarchical traversal needs a non-empty DAG".into(),
        ));
    }
    let top = (mesh.lod_count - 1) as usize;

    let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut roots: Vec<u32> = Vec::new();
    for (i, c) in mesh.clusters.iter().enumerate() {
        match c.parent_cluster {
            Some(p) => children[p as usize].push(i as u32),
            None => roots.push(i as u32),
        }
    }
    for (i, inst) in instances.iter().enumerate() {
        if inst.mesh_info[0] != 0 || (inst.mesh_info[1] as usize) < n {
            return Err(NaniteClusterError::InvalidInput(format!(
                "instance {i} mesh_info {:?} does not address the single traversal mesh ({n} clusters)",
                inst.mesh_info
            )));
        }
    }

    let planes = frustum_planes_from_view_proj(&params.view_proj);
    let proj_m11 = params.projection.y_axis.y.abs().max(1e-4);
    let proj_scale = 0.5 * params.viewport_height.max(1) as f32 * proj_m11;
    let threshold = params.pixel_error_threshold.max(1e-4);
    let near = params.near_plane.max(1e-4);
    let eye = params.camera_pos;
    let frustum_enabled = (params.cull_flags & CULL_FLAG_FRUSTUM) != 0;
    let backface_enabled = (params.cull_flags & CULL_FLAG_BACKFACE) != 0;
    let lod_enabled = (params.cull_flags & CULL_FLAG_LOD) != 0;
    let zero_first_instance = (params.cull_flags & CULL_FLAG_ZERO_FIRST_INSTANCE) != 0;

    let mut out = HierarchicalClusterCut {
        level_stats: (0..mesh.lod_count)
            .map(|l| HierarchicalCullLevelStats {
                lod_level: l,
                ..Default::default()
            })
            .collect(),
        flat_total_tested: n as u64 * instances.len() as u64,
        total_nodes: n as u32,
        instances: instances.len() as u32,
        ..Default::default()
    };

    for (inst_index, inst) in instances.iter().enumerate() {
        let inst_flags = inst.mesh_info[3];
        let force_lod0 = (inst_flags & INSTANCE_FLAG_FORCE_LOD0) != 0;
        let disable_backface = (inst_flags & INSTANCE_FLAG_DISABLE_BACKFACE) != 0;
        let use_lod = lod_enabled && !force_lod0;
        let model = Mat4::from_cols_array_2d(&inst.model);
        let col0 = Vec3::new(inst.model[0][0], inst.model[0][1], inst.model[0][2]);
        let col1 = Vec3::new(inst.model[1][0], inst.model[1][1], inst.model[1][2]);
        let col2 = Vec3::new(inst.model[2][0], inst.model[2][1], inst.model[2][2]);
        let max_scale = col0
            .length()
            .max(col1.length())
            .max(col2.length());

        let mut frontier: Vec<u32> = roots.clone();
        for lod in (0..=top).rev() {
            if frontier.is_empty() {
                break;
            }
            debug_assert!(
                frontier
                    .iter()
                    .all(|&c| mesh.clusters[c as usize].lod_level as usize == lod),
                "frontier must live on one LOD level"
            );
            let mut next_frontier: Vec<u32> = Vec::new();
            for &cid in &frontier {
                let c = &mesh.clusters[cid as usize];
                let stats = &mut out.level_stats[lod];
                stats.frontier_nodes += 1;
                stats.visited += 1;
                out.nodes_visited += 1;

                let world_center = model.transform_point3(Vec3::from_array(c.bounds_center));
                let world_radius = c.bounds_radius * max_scale;
                if frustum_enabled && sphere_outside_frustum(&planes, world_center, world_radius) {
                    stats.frustum_culled += 1;
                    continue;
                }

                if let Some((hiz, hiz_view_proj, depth_bias)) = hiz {
                    let verdict = hiz.classify(
                        &hiz_view_proj,
                        world_center,
                        world_radius,
                        near,
                        depth_bias,
                    );
                    if verdict == 1 {
                        stats.hiz_culled += 1;
                        continue;
                    }
                }

                let active = if use_lod {
                    let self_err_px = project_error_px_cpu(
                        world_center,
                        world_radius,
                        c.self_error * max_scale,
                        proj_scale,
                        near,
                        eye,
                    );
                    self_err_px < threshold
                } else {
                    c.lod_level == 0
                };

                if active {
                    if backface_enabled
                        && !disable_backface
                        && cluster_backface_culled(c, inst, eye)
                    {
                        stats.backface_culled += 1;
                        continue;
                    }
                    stats.selected += 1;
                    out.selected.push(GpuVisibleClusterDraw {
                        instance_index: inst_index as u32,
                        cluster_index: cid,
                        lod_level: c.lod_level,
                        first_index: c.first_index,
                        index_count: c.index_count,
                        base_vertex: 0,
                        draw_flags: inst_index as u32,
                        reserved: 0,
                    });
                    out.draw_args.push(GpuDrawIndexedIndirectArgs {
                        index_count: c.index_count,
                        instance_count: 1,
                        first_index: c.first_index,
                        base_vertex: 0,
                        first_instance: if zero_first_instance {
                            0
                        } else {
                            inst.mesh_info[2]
                        },
                    });
                    out.selected_clusters += 1;
                    out.selected_index_count += c.index_count as u64;
                    out.selected_triangles += (c.index_count / 3) as u64;
                } else {
                    let kids = &children[cid as usize];
                    stats.descended += 1;
                    stats.children_enqueued += kids.len() as u32;
                    next_frontier.extend_from_slice(kids);
                }
            }
            frontier = next_frontier;
        }
    }

    Ok(out)
}

/// Combined scene geometry & cluster buffers produced from multiple [`ClusteredMesh`] assets.
#[derive(Clone, Debug, Default)]
pub struct CombinedClusterScene {
    pub vertices: Vec<ClusterVertex>,
    pub indices: Vec<u32>,
    pub clusters: Vec<GpuClusterBounds>,
    pub instances: Vec<GpuClusterInstance>,
    pub draw_descs: Vec<GpuClusterDrawDesc>,
}

/// Pack multiple [`ClusteredMesh`] assets and world-space placements into flat GPU buffers.
///
/// Each placement is `(mesh_idx, model_matrix, tint_flags, instance_flags)`.
#[must_use]
pub fn pack_combined_cluster_scene(
    meshes: &[&ClusteredMesh],
    placements: &[(usize, Mat4, [f32; 4], u32)],
) -> CombinedClusterScene {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut clusters = Vec::new();
    let mut mesh_ranges: Vec<(u32, u32, i32)> = Vec::with_capacity(meshes.len());

    for mesh in meshes {
        let base_vertex = vertices.len() as i32;
        let index_offset = indices.len() as u32;
        let cluster_offset = clusters.len() as u32;

        vertices.extend_from_slice(&mesh.vertices);
        indices.extend_from_slice(&mesh.indices);
        for mut c in mesh.gpu_clusters.iter().copied() {
            c.errors_and_draw[2] = c.errors_and_draw[2].saturating_add(index_offset);
            clusters.push(c);
        }
        mesh_ranges.push((cluster_offset, mesh.clusters.len() as u32, base_vertex));
    }

    let mut instances = Vec::with_capacity(placements.len());
    let mut draw_descs = Vec::new();

    for (inst_idx, &(mesh_idx, model, tint_flags, inst_flags)) in placements.iter().enumerate() {
        let Some(&(cluster_offset, cluster_count, base_vertex)) = mesh_ranges.get(mesh_idx) else {
            continue;
        };
        let gpu_inst_idx = instances.len() as u32;
        instances.push(GpuClusterInstance::new(
            model,
            tint_flags,
            cluster_offset,
            cluster_count,
            gpu_inst_idx,
            inst_flags,
        ));
        for local_c in 0..cluster_count {
            draw_descs.push(GpuClusterDrawDesc {
                instance_index: gpu_inst_idx,
                cluster_index: cluster_offset + local_c,
                base_vertex,
                draw_flags: inst_idx as u32,
            });
        }
    }

    CombinedClusterScene {
        vertices,
        indices,
        clusters,
        instances,
        draw_descs,
    }
}

/// Monotonic unique ID assigned to each allocated [`NaniteHiZPyramid`] backing texture.
static NEXT_HIZ_PYRAMID_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
const fn prev_pow2(v: u32) -> u32 {
    if v <= 1 {
        1
    } else {
        1u32 << (31 - v.leading_zeros())
    }
}

/// Lightweight GPU Hi-Z max-depth mip pyramid (`R32Float`, standard `[0, 1]` near-to-far depth
/// where `1.0` is far sky) built from a `Depth32Float` buffer via `cs_hiz_from_depth` and
/// `cs_hiz_downsample` (`max(d00, d10, d01, d11)`).
#[derive(Debug)]
pub struct NaniteHiZPyramid {
    id: u64,
    width: u32,
    height: u32,
    mip_count: u32,
    texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    from_depth_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
    from_depth_bgl: wgpu::BindGroupLayout,
    downsample_bgl: wgpu::BindGroupLayout,
    downsample_bgs: Vec<wgpu::BindGroup>,
    cached_from_depth_bg: Mutex<Option<(wgpu::TextureView, wgpu::BindGroup)>>,
}

impl NaniteHiZPyramid {
    /// Allocate a power-of-two `R32Float` max-depth mip pyramid covering a `Depth32Float` buffer
    /// of size `(depth_width, depth_height)` and compile the Hi-Z downsample compute pipelines.
    #[must_use]
    pub fn new(device: &wgpu::Device, depth_width: u32, depth_height: u32) -> Self {
        Self::with_source(device, depth_width, depth_height, NANITE_HIZ_FROM_DEPTH_WGSL)
    }

    /// Like [`Self::new`] for a reverse-Z depth buffer (cleared to `0.0`, `GreaterEqual` test):
    /// the pyramid still stores standard `1.0 = far` max depth (see
    /// [`NANITE_HIZ_FROM_REVERSE_DEPTH_WGSL`] and [`reverse_z_to_standard`]).
    #[must_use]
    pub fn new_reverse_z(device: &wgpu::Device, depth_width: u32, depth_height: u32) -> Self {
        Self::with_source(device, depth_width, depth_height, NANITE_HIZ_FROM_REVERSE_DEPTH_WGSL)
    }

    fn with_source(device: &wgpu::Device, depth_width: u32, depth_height: u32, from_depth_wgsl: &str) -> Self {
        let from_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_hiz_from_depth_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_hiz_downsample_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let from_depth_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_hiz_from_depth_wgsl"),
            source: wgpu::ShaderSource::Wgsl(from_depth_wgsl.into()),
        });
        let from_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_hiz_from_depth_pl"),
            bind_group_layouts: &[Some(&from_depth_bgl)],
            immediate_size: 0,
        });
        let from_depth_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_hiz_from_depth"),
                layout: Some(&from_depth_pl),
                module: &from_depth_sm,
                entry_point: Some("cs_hiz_from_depth"),
                compilation_options: Default::default(),
                cache: None,
            });

        let downsample_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_hiz_downsample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_HIZ_DOWNSAMPLE_WGSL.into()),
        });
        let downsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_hiz_downsample_pl"),
            bind_group_layouts: &[Some(&downsample_bgl)],
            immediate_size: 0,
        });
        let downsample_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_hiz_downsample"),
                layout: Some(&downsample_pl),
                module: &downsample_sm,
                entry_point: Some("cs_hiz_downsample"),
                compilation_options: Default::default(),
                cache: None,
            });

        let (id, width, height, mip_count, texture, full_view, mip_views, downsample_bgs) =
            Self::allocate_pyramid_resources(device, &downsample_bgl, depth_width, depth_height);

        Self {
            id,
            width,
            height,
            mip_count,
            texture,
            full_view,
            mip_views,
            from_depth_pipeline,
            downsample_pipeline,
            from_depth_bgl,
            downsample_bgl,
            downsample_bgs,
            cached_from_depth_bg: Mutex::new(None),
        }
    }

    #[allow(clippy::type_complexity)]
    fn allocate_pyramid_resources(
        device: &wgpu::Device,
        downsample_bgl: &wgpu::BindGroupLayout,
        depth_width: u32,
        depth_height: u32,
    ) -> (
        u64,
        u32,
        u32,
        u32,
        wgpu::Texture,
        wgpu::TextureView,
        Vec<wgpu::TextureView>,
        Vec<wgpu::BindGroup>,
    ) {
        let width = prev_pow2(depth_width.max(1));
        let height = prev_pow2(depth_height.max(1));
        let mip_count = 32 - width.max(height).leading_zeros();
        let id = NEXT_HIZ_PYRAMID_ID.fetch_add(1, AtomicOrdering::Relaxed);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_hiz_depth_pyramid"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("nanite_hiz_full_view"),
            format: Some(wgpu::TextureFormat::R32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            base_array_layer: 0,
            array_layer_count: Some(1),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        });

        let mut mip_views = Vec::with_capacity(mip_count as usize);
        for mip in 0..mip_count {
            mip_views.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("nanite_hiz_mip_{mip}")),
                format: Some(wgpu::TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                usage: None,
            }));
        }

        let mut downsample_bgs = Vec::with_capacity(mip_count.saturating_sub(1) as usize);
        for mip in 1..mip_count as usize {
            downsample_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("nanite_hiz_ds_bg_{mip}")),
                layout: downsample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&mip_views[mip - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&mip_views[mip]),
                    },
                ],
            }));
        }

        (
            id,
            width,
            height,
            mip_count,
            texture,
            full_view,
            mip_views,
            downsample_bgs,
        )
    }

    /// Reallocate the mip chain if `prev_pow2(depth_width/height)` differs from current dimensions.
    /// Returns `true` when the underlying texture was recreated (callers caching bind groups must rebind).
    pub fn resize_if_needed(
        &mut self,
        device: &wgpu::Device,
        depth_width: u32,
        depth_height: u32,
    ) -> bool {
        let target_w = prev_pow2(depth_width.max(1));
        let target_h = prev_pow2(depth_height.max(1));
        if target_w == self.width && target_h == self.height {
            return false;
        }
        let (id, width, height, mip_count, texture, full_view, mip_views, downsample_bgs) =
            Self::allocate_pyramid_resources(
                device,
                &self.downsample_bgl,
                depth_width,
                depth_height,
            );
        self.id = id;
        self.width = width;
        self.height = height;
        self.mip_count = mip_count;
        self.texture = texture;
        self.full_view = full_view;
        self.mip_views = mip_views;
        self.downsample_bgs = downsample_bgs;
        *self
            .cached_from_depth_bg
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        true
    }

    /// Encode `cs_hiz_from_depth` + full `cs_hiz_downsample` max-depth mip chain generation from a
    /// `Depth32Float` depth texture view onto `encoder`.
    ///
    /// Caches the `from_depth` bind group keyed by `depth_view` so repeated builds against the
    /// same depth buffer allocate zero bind groups in steady state.
    pub fn encode_build(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
    ) {
        let from_depth_bg = {
            let mut cache = self
                .cached_from_depth_bg
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((cached_view, cached_bg)) = cache.as_ref()
                && cached_view == depth_view
            {
                cached_bg.clone()
            } else {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("nanite_hiz_from_depth_bg"),
                    layout: &self.from_depth_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.mip_views[0]),
                        },
                    ],
                });
                *cache = Some((depth_view.clone(), bg.clone()));
                bg
            }
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_hiz_mip0_from_depth"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.from_depth_pipeline);
            pass.set_bind_group(0, &from_depth_bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        let mut mw = self.width;
        let mut mh = self.height;
        for (idx, bg) in self.downsample_bgs.iter().enumerate() {
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("nanite_hiz_downsample_mip_{}", idx + 1)),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
        }
    }

    /// Unique generation ID incremented whenever the Hi-Z texture is allocated or resized.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Mip-0 power-of-two width in texels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Mip-0 power-of-two height in texels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Number of mip levels in the Hi-Z pyramid (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn mip_count(&self) -> u32 {
        self.mip_count
    }

    /// Full mip-chain `TextureView` (`R32Float`) bound to `cs_cull_clusters`.
    #[inline]
    #[must_use]
    pub fn full_view(&self) -> &wgpu::TextureView {
        &self.full_view
    }

    /// Underlying `R32Float` mipmapped texture.
    #[inline]
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Read back a single mip level as `Vec<f32>` (`width * height` values) for verification/debugging.
    pub fn readback_mip(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mip: u32,
    ) -> Result<(u32, u32, Vec<f32>), NaniteClusterError> {
        if mip >= self.mip_count {
            return Err(NaniteClusterError::InvalidInput(format!(
                "requested Hi-Z mip {mip} >= mip_count {}",
                self.mip_count
            )));
        }
        let mw = (self.width >> mip).max(1);
        let mh = (self.height >> mip).max(1);
        let row_bytes = (mw * 4).div_ceil(256) * 256;
        let total_bytes = (row_bytes * mh) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hiz_mip_readback"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_hiz_mip_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(mh),
                },
            },
            wgpu::Extent3d {
                width: mw,
                height: mh,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let raw = read_mapped_bytes(device, &staging, total_bytes as usize)?;
        let mut out = Vec::with_capacity((mw * mh) as usize);
        for y in 0..mh as usize {
            let row = &raw[y * row_bytes as usize..y * row_bytes as usize + (mw as usize) * 4];
            let floats: &[f32] = bytemuck::cast_slice(row);
            out.extend_from_slice(floats);
        }
        Ok((mw, mh, out))
    }

    /// Read every mip of this pyramid into a CPU [`CpuHiZPyramid`] for the Hi-Z traversal oracle.
    pub fn readback_cpu_pyramid(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<CpuHiZPyramid, NaniteClusterError> {
        let mut mips = Vec::with_capacity(self.mip_count as usize);
        for mip in 0..self.mip_count {
            let (mw, mh, data) = self.readback_mip(device, queue, mip)?;
            debug_assert_eq!(mw, (self.width >> mip).max(1));
            debug_assert_eq!(mh, (self.height >> mip).max(1));
            mips.push(data);
        }
        Ok(CpuHiZPyramid::from_mips(self.width, self.height, mips))
    }
}

/// Reusable hardware `wgpu 30` GPU compute culler for Nanite meshlet cluster DAGs.
#[derive(Debug)]
pub struct NaniteClusterCullerGpu {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    hiz_bgl: wgpu::BindGroupLayout,
    default_hiz_bg: wgpu::BindGroup,
    bound_hiz: Option<(u64, wgpu::BindGroup)>,
    _dummy_hiz_tex: wgpu::Texture,
    uniform_buffer: wgpu::Buffer,
    hiz_uniform_buffer: wgpu::Buffer,
    clusters_buffer: wgpu::Buffer,
    instances_buffer: wgpu::Buffer,
    draw_descs_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    visible_draws_buffer: wgpu::Buffer,
    stats_buffer: wgpu::Buffer,
    hiz_stats_buffer: wgpu::Buffer,
    single_draw_indirect_buffer: wgpu::Buffer,
    total_draw_descs: u32,
    instance_capacity: u32,
    max_indirect_draws: u32,
    supports_indirect_first_instance: bool,
    supports_multi_draw_indirect_count: bool,
}

impl NaniteClusterCullerGpu {
    /// Allocate resident GPU buffers and compile `cs_cull_clusters` on `device`.
    pub fn new(
        device: &wgpu::Device,
        clusters: &[GpuClusterBounds],
        instances: &[GpuClusterInstance],
        draw_descs: &[GpuClusterDrawDesc],
    ) -> Result<Self, NaniteClusterError> {
        let total_draw_descs = draw_descs.len() as u32;
        let max_indirect_draws = total_draw_descs.max(1);
        let instance_capacity = (instances.len() as u32).max(1);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_cluster_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_CLUSTER_CULL_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_cluster_cull_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
        });

        let hiz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_cluster_cull_hiz_bgl"),
            entries: &[
                bgl_uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                bgl_storage(2, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_cluster_cull_pl"),
            bind_group_layouts: &[Some(&bgl), Some(&hiz_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_clusters"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull_clusters"),
            compilation_options: Default::default(),
            cache: None,
        });

        let init_uniform = GpuClusterCullUniforms::default();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_cull_uniforms"),
            contents: bytemuck::bytes_of(&init_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let init_hiz_uniform = GpuHiZCullUniforms::default();
        let hiz_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_cull_hiz_uniforms"),
            contents: bytemuck::bytes_of(&init_hiz_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_dummy_hiz_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dummy_hiz_view = dummy_hiz_tex.create_view(&Default::default());

        let dummy_cluster = [GpuClusterBounds::default()];
        let clusters_slice = if clusters.is_empty() {
            &dummy_cluster[..]
        } else {
            clusters
        };
        let clusters_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_clusters"),
            contents: bytemuck::cast_slice(clusters_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_instance = [GpuClusterInstance::default()];
        let instances_slice = if instances.is_empty() {
            &dummy_instance[..]
        } else {
            instances
        };
        let instances_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_cluster_instances"),
            contents: bytemuck::cast_slice(instances_slice),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_desc = [GpuClusterDrawDesc::default()];
        let descs_slice = if draw_descs.is_empty() {
            &dummy_desc[..]
        } else {
            draw_descs
        };
        let draw_descs_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_cluster_draw_descs"),
            contents: bytemuck::cast_slice(descs_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_bytes =
            (max_indirect_draws as u64) * (size_of::<GpuDrawIndexedIndirectArgs>() as u64);
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_cluster_indirect_draws"),
            size: indirect_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let visible_bytes =
            (max_indirect_draws as u64) * (size_of::<GpuVisibleClusterDraw>() as u64);
        let visible_draws_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_cluster_visible_draws"),
            size: visible_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let stats_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_cluster_cull_stats"),
            size: size_of::<GpuClusterCullStats>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let hiz_stats_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_cluster_hiz_stats"),
            size: size_of::<GpuHiZCullStats>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let single_draw_indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_cluster_single_draw_indirect"),
            size: size_of::<GpuDrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_cluster_cull_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: clusters_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instances_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: draw_descs_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: visible_draws_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: stats_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: single_draw_indirect_buffer.as_entire_binding(),
                },
            ],
        });

        let default_hiz_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_cluster_default_hiz_bg"),
            layout: &hiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hiz_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hiz_stats_buffer.as_entire_binding(),
                },
            ],
        });

        let features = device.features();
        Ok(Self {
            pipeline,
            bind_group,
            hiz_bgl,
            default_hiz_bg,
            bound_hiz: None,
            _dummy_hiz_tex: dummy_hiz_tex,
            uniform_buffer,
            hiz_uniform_buffer,
            clusters_buffer,
            instances_buffer,
            draw_descs_buffer,
            indirect_buffer,
            visible_draws_buffer,
            stats_buffer,
            hiz_stats_buffer,
            single_draw_indirect_buffer,
            total_draw_descs,
            instance_capacity,
            max_indirect_draws,
            supports_indirect_first_instance: features
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            supports_multi_draw_indirect_count: features
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        })
    }

    /// Construct a GPU culler directly from [`ClusteredMesh`] assets and world placements.
    pub fn from_clustered_meshes(
        device: &wgpu::Device,
        meshes: &[&ClusteredMesh],
        placements: &[(usize, Mat4, [f32; 4], u32)],
    ) -> Result<(Self, CombinedClusterScene), NaniteClusterError> {
        let scene = pack_combined_cluster_scene(meshes, placements);
        let culler = Self::new(device, &scene.clusters, &scene.instances, &scene.draw_descs)?;
        Ok((culler, scene))
    }

    /// Update instance transforms / flags in place without reallocating buffers or pipelines.
    pub fn update_instances(
        &self,
        queue: &wgpu::Queue,
        instances: &[GpuClusterInstance],
    ) -> Result<(), NaniteClusterError> {
        if instances.len() as u32 > self.instance_capacity {
            return Err(NaniteClusterError::InvalidInput(format!(
                "instance count {} exceeds culler capacity {}",
                instances.len(),
                self.instance_capacity
            )));
        }
        if !instances.is_empty() {
            queue.write_buffer(&self.instances_buffer, 0, bytemuck::cast_slice(instances));
        }
        Ok(())
    }

    /// Pre-bind a [`NaniteHiZPyramid`] to this culler so subsequent [`Self::encode_cull_bound_hiz`]
    /// passes perform zero per-frame bind group allocations.
    pub fn bind_hiz(&mut self, device: &wgpu::Device, hiz: &NaniteHiZPyramid) {
        if let Some((bound_id, _)) = &self.bound_hiz
            && *bound_id == hiz.id()
        {
            return;
        }
        let bg = self.create_hiz_bind_group(device, hiz);
        self.bound_hiz = Some((hiz.id(), bg));
    }

    /// Detach any previously bound [`NaniteHiZPyramid`].
    pub fn clear_hiz(&mut self) {
        self.bound_hiz = None;
    }

    /// Return the currently bound [`NaniteHiZPyramid::id`], if any.
    #[inline]
    #[must_use]
    pub fn bound_hiz_id(&self) -> Option<u64> {
        self.bound_hiz.as_ref().map(|(id, _)| *id)
    }

    fn create_hiz_bind_group(
        &self,
        device: &wgpu::Device,
        hiz: &NaniteHiZPyramid,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_cluster_hiz_bg"),
            layout: &self.hiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.hiz_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hiz.full_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.hiz_stats_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn encode_cull_internal(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
        hiz_bg: &wgpu::BindGroup,
        hiz_uniforms: &GpuHiZCullUniforms,
    ) {
        let mut uniforms = params.to_uniforms(self.total_draw_descs, self.max_indirect_draws);
        if hiz_uniforms.hiz_flags[0] != 0 {
            uniforms.counts_flags[2] |= CULL_FLAG_HIZ_OCCLUSION;
        } else {
            uniforms.counts_flags[2] &= !CULL_FLAG_HIZ_OCCLUSION;
        }
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(
            &self.hiz_uniform_buffer,
            0,
            bytemuck::bytes_of(hiz_uniforms),
        );

        encoder.clear_buffer(&self.indirect_buffer, 0, None);
        encoder.clear_buffer(&self.stats_buffer, 0, None);
        encoder.clear_buffer(&self.hiz_stats_buffer, 0, None);
        encoder.clear_buffer(&self.single_draw_indirect_buffer, 0, None);

        if self.total_draw_descs == 0 {
            return;
        }

        let workgroups = self.total_draw_descs.div_ceil(NANITE_CULL_WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nanite_cluster_cull_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, hiz_bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Encode hardware buffer clears and the `cs_cull_clusters` compute pass onto `encoder`.
    ///
    /// Zeroes `indirect_buffer`, `stats_buffer`, and `single_draw_indirect_buffer` in hardware
    /// via `clear_buffer` so trailing indirect slots safely carry `instance_count = 0`.
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
    ) {
        let disabled_hiz = GpuHiZCullUniforms::default();
        self.encode_cull_internal(queue, encoder, params, &self.default_hiz_bg, &disabled_hiz);
    }

    /// Encode `cs_cull_clusters` with GPU Hi-Z depth-pyramid occlusion culling using a pre-bound
    /// [`NaniteHiZPyramid`] (attached via [`Self::bind_hiz`]) with zero per-frame allocations.
    ///
    /// Falls back cleanly to standard culling (no Hi-Z rejection) if `hiz` is not currently bound.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull_bound_hiz(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
        hiz: &NaniteHiZPyramid,
        hiz_view_proj: Option<Mat4>,
        depth_bias: f32,
        temporal: bool,
    ) {
        let Some((bound_id, hiz_bg)) = &self.bound_hiz else {
            self.encode_cull(queue, encoder, params);
            return;
        };
        if *bound_id != hiz.id() {
            self.encode_cull(queue, encoder, params);
            return;
        }
        let vp = hiz_view_proj.unwrap_or(params.view_proj);
        let hiz_uniforms = GpuHiZCullUniforms {
            hiz_view_proj: vp.to_cols_array_2d(),
            hiz_size_mips_bias: [
                hiz.width() as f32,
                hiz.height() as f32,
                hiz.mip_count().saturating_sub(1) as f32,
                depth_bias.max(0.0),
            ],
            hiz_flags: [1, u32::from(temporal), 0, 0],
        };
        self.encode_cull_internal(queue, encoder, params, hiz_bg, &hiz_uniforms);
    }

    /// Encode `cs_cull_clusters` with GPU Hi-Z depth-pyramid occlusion culling against `hiz`.
    ///
    /// When `hiz_view_proj` is `None`, projects cluster AABBs with `params.view_proj` (same-frame
    /// depth prepass). Pass `Some(prev_view_proj)` for temporal previous-frame Hi-Z reprojection.
    pub fn encode_cull_with_hiz(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
        hiz: &NaniteHiZPyramid,
        hiz_view_proj: Option<Mat4>,
    ) {
        let hiz_bg = self.create_hiz_bind_group(device, hiz);
        let is_temporal = hiz_view_proj.is_some();
        let vp = hiz_view_proj.unwrap_or(params.view_proj);
        let bias = if is_temporal {
            0.0015
        } else {
            DEFAULT_HIZ_DEPTH_BIAS
        };
        let hiz_uniforms = GpuHiZCullUniforms {
            hiz_view_proj: vp.to_cols_array_2d(),
            hiz_size_mips_bias: [
                hiz.width() as f32,
                hiz.height() as f32,
                hiz.mip_count().saturating_sub(1) as f32,
                bias,
            ],
            hiz_flags: [1, u32::from(is_temporal), 0, 0],
        };
        self.encode_cull_internal(queue, encoder, params, &hiz_bg, &hiz_uniforms);
    }

    /// Issue indirect draws onto an active render pass whose vertex/index buffers and pipeline
    /// are already bound.
    ///
    /// Uses hardware `multi_draw_indexed_indirect_count` when enabled on the device, otherwise
    /// dispatches `multi_draw_indexed_indirect` across `max_draw_slots()` (or `draw_count_override`),
    /// where culled/unused slots have `instance_count == 0`.
    pub fn encode_render_indirect_draws<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        draw_count_override: Option<u32>,
    ) {
        if self.total_draw_descs == 0 {
            return;
        }
        if self.supports_multi_draw_indirect_count {
            render_pass.multi_draw_indexed_indirect_count(
                &self.indirect_buffer,
                0,
                &self.stats_buffer,
                0,
                self.max_indirect_draws,
            );
        } else {
            let count = draw_count_override
                .unwrap_or(self.max_indirect_draws)
                .min(self.max_indirect_draws);
            if count > 0 {
                render_pass.multi_draw_indexed_indirect(&self.indirect_buffer, 0, count);
            }
        }
    }

    /// Indirect draw arguments buffer (`GpuDrawIndexedIndirectArgs`, 20 bytes per slot).
    #[inline]
    #[must_use]
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// 32-byte atomic stats buffer (`visible_draws: u32` sits at byte offset `0`).
    #[inline]
    #[must_use]
    pub fn draw_count_buffer(&self) -> &wgpu::Buffer {
        &self.stats_buffer
    }

    /// Compacted [`GpuVisibleClusterDraw`] storage buffer (`32 B` per surviving cluster).
    #[inline]
    #[must_use]
    pub fn visible_draws_buffer(&self) -> &wgpu::Buffer {
        &self.visible_draws_buffer
    }

    /// 16-byte [`GpuDrawIndirectArgs`] buffer for 1-draw vertex-pulling pipelines.
    #[inline]
    #[must_use]
    pub fn single_draw_indirect_buffer(&self) -> &wgpu::Buffer {
        &self.single_draw_indirect_buffer
    }

    /// Resident [`GpuClusterBounds`] storage buffer.
    #[inline]
    #[must_use]
    pub fn clusters_buffer(&self) -> &wgpu::Buffer {
        &self.clusters_buffer
    }

    /// Resident [`GpuClusterInstance`] storage/vertex buffer.
    #[inline]
    #[must_use]
    pub fn instances_buffer(&self) -> &wgpu::Buffer {
        &self.instances_buffer
    }

    /// Resident `(instance, cluster)` [`GpuClusterDrawDesc`] storage buffer.
    #[inline]
    #[must_use]
    pub fn draw_descs_buffer(&self) -> &wgpu::Buffer {
        &self.draw_descs_buffer
    }

    /// Maximum indirect draw slots (`>= total_draw_descs`).
    #[inline]
    #[must_use]
    pub const fn max_draw_slots(&self) -> u32 {
        self.max_indirect_draws
    }

    /// Total `(instance, cluster)` descriptors tested per cull pass.
    #[inline]
    #[must_use]
    pub const fn total_draw_descs(&self) -> u32 {
        self.total_draw_descs
    }

    /// Whether the `wgpu::Device` enabled `Features::INDIRECT_FIRST_INSTANCE`.
    #[inline]
    #[must_use]
    pub const fn supports_indirect_first_instance(&self) -> bool {
        self.supports_indirect_first_instance
    }

    /// Read back GPU culling telemetry counters (`GpuClusterCullStats`).
    pub fn stats_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuClusterCullStats, NaniteClusterError> {
        let stats_size = size_of::<GpuClusterCullStats>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_stats_readback_staging"),
            size: stats_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_stats_readback_copy"),
        });
        enc.copy_buffer_to_buffer(&self.stats_buffer, 0, &staging, 0, stats_size);
        queue.submit(Some(enc.finish()));

        let raw = read_mapped_bytes(device, &staging, stats_size as usize)?;
        let stats: &GpuClusterCullStats = bytemuck::from_bytes(&raw[..stats_size as usize]);
        Ok(*stats)
    }

    /// Read back GPU Hi-Z occlusion culling telemetry counters (`GpuHiZCullStats`).
    pub fn hiz_stats_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuHiZCullStats, NaniteClusterError> {
        let stats_size = size_of::<GpuHiZCullStats>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hiz_stats_readback_staging"),
            size: stats_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_hiz_stats_readback_copy"),
        });
        enc.copy_buffer_to_buffer(&self.hiz_stats_buffer, 0, &staging, 0, stats_size);
        queue.submit(Some(enc.finish()));

        let raw = read_mapped_bytes(device, &staging, stats_size as usize)?;
        let stats: &GpuHiZCullStats = bytemuck::from_bytes(&raw[..stats_size as usize]);
        Ok(*stats)
    }

    /// Read back culling stats alongside the exact compacted indirect draw arguments and
    /// visible draw metadata written by `cs_cull_clusters`.
    pub fn readback_indirect_draws(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<
        (
            GpuClusterCullStats,
            Vec<GpuDrawIndexedIndirectArgs>,
            Vec<GpuVisibleClusterDraw>,
        ),
        NaniteClusterError,
    > {
        let stats = self.stats_readback(device, queue)?;
        let count = (stats.visible_draws as usize).min(self.max_indirect_draws as usize);
        if count == 0 {
            return Ok((stats, Vec::new(), Vec::new()));
        }

        let ind_bytes = (count * size_of::<GpuDrawIndexedIndirectArgs>()) as u64;
        let vis_bytes = (count * size_of::<GpuVisibleClusterDraw>()) as u64;

        let ind_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_ind_readback_staging"),
            size: ind_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_vis_readback_staging"),
            size: vis_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_indirect_readback_copy"),
        });
        enc.copy_buffer_to_buffer(&self.indirect_buffer, 0, &ind_staging, 0, ind_bytes);
        enc.copy_buffer_to_buffer(&self.visible_draws_buffer, 0, &vis_staging, 0, vis_bytes);
        queue.submit(Some(enc.finish()));

        crate::gpu_scratch::map_and_wait_read_buffers(device, &[&ind_staging, &vis_staging])
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        let mut ind_raw = Vec::with_capacity(ind_bytes as usize);
        let mut vis_raw = Vec::with_capacity(vis_bytes as usize);
        crate::gpu_scratch::copy_mapped_bytes_into(&ind_staging, ind_bytes as usize, &mut ind_raw)
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        crate::gpu_scratch::copy_mapped_bytes_into(&vis_staging, vis_bytes as usize, &mut vis_raw)
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        let draws: Vec<GpuDrawIndexedIndirectArgs> = bytemuck::cast_slice(&ind_raw).to_vec();
        let visibles: Vec<GpuVisibleClusterDraw> = bytemuck::cast_slice(&vis_raw).to_vec();
        Ok((stats, draws, visibles))
    }
}

// ============================================================================
// 4c. GPU top-down hierarchical cluster-DAG culler (first GPU traversal kernel)
// ============================================================================

/// Cull flags supported by `cs_hierarchy_cull_clusters`.
///
/// `CULL_FLAG_HIZ_OCCLUSION` requires a depth pyramid and is only accepted by
/// [`NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz`]; the plain `encode_cull` still
/// rejects it instead of silently ignoring it (there is no bound pyramid).
pub const HIERARCHY_CULL_SUPPORTED_FLAGS: u32 = CULL_FLAG_FRUSTUM
    | CULL_FLAG_BACKFACE
    | CULL_FLAG_LOD
    | CULL_FLAG_ZERO_FIRST_INSTANCE
    | CULL_FLAG_HIZ_OCCLUSION;

/// `state_counters[0]`: number of selected `(instance, cluster)` pairs written.
pub const HIERARCHY_STATE_SELECTED_WORD: usize = 0;
/// `state_counters[1]`: number of output/frontier writes dropped because a capacity was exceeded.
pub const HIERARCHY_STATE_OVERFLOW_WORD: usize = 1;
/// First per-LOD frontier-length word (`state_counters[2 + lod]`).
pub const HIERARCHY_STATE_FRONTIER_BASE: usize = 2;
/// Number of `u32` words per LOD level statistics block.
pub const HIERARCHY_LEVEL_STAT_WORDS: usize = 8;
/// Offsets inside one per-level statistics block.
pub const HIERARCHY_STAT_VISITED: usize = 0;
/// Per-level `frustum_culled` offset.
pub const HIERARCHY_STAT_FRUSTUM_CULLED: usize = 1;
/// Per-level `backface_culled` offset.
pub const HIERARCHY_STAT_BACKFACE_CULLED: usize = 2;
/// Per-level `selected` offset.
pub const HIERARCHY_STAT_SELECTED: usize = 3;
/// Per-level `descended` offset.
pub const HIERARCHY_STAT_DESCENDED: usize = 4;
/// Per-level `children_enqueued` offset.
pub const HIERARCHY_STAT_CHILDREN_ENQUEUED: usize = 5;
/// Per-level `dead_end` offset (inactive leaves; must be 0 for a complete DAG).
pub const HIERARCHY_STAT_DEAD_END: usize = 6;
/// Per-level `hiz_culled` offset (previously the alignment-reserved stats word).
pub const HIERARCHY_STAT_HIZ_CULLED: usize = 7;

/// Global Hi-Z counter offset (relative to `hierarchy_cull_hiz_stats_base`): nodes tested.
pub const HIERARCHY_HIZ_TESTED: usize = 0;
/// Global Hi-Z counter offset: nodes rejected by the conservative Hi-Z test.
pub const HIERARCHY_HIZ_CULLED: usize = 1;
/// Global Hi-Z counter offset: nodes the test could not evaluate conservatively.
pub const HIERARCHY_HIZ_SKIPPED: usize = 2;
/// Number of global Hi-Z counter words appended after the per-level stats blocks.
pub const HIERARCHY_HIZ_STATE_WORDS: usize = 3;

/// First global Hi-Z counter word (after the per-level stats blocks).
#[must_use]
pub const fn hierarchy_cull_hiz_stats_base(lod_count: u32) -> usize {
    HIERARCHY_STATE_FRONTIER_BASE
        + lod_count as usize
        + lod_count as usize * HIERARCHY_LEVEL_STAT_WORDS
}

/// Number of `u32` words in the hierarchy cull state buffer for `lod_count` LOD levels.
#[must_use]
pub const fn hierarchy_cull_state_words(lod_count: u32) -> usize {
    hierarchy_cull_hiz_stats_base(lod_count) + HIERARCHY_HIZ_STATE_WORDS
}

/// Word offset of the per-level statistics block (8 words) for `level`.
#[must_use]
pub const fn hierarchy_cull_level_stats_word(lod_count: u32, level: u32) -> usize {
    HIERARCHY_STATE_FRONTIER_BASE
        + lod_count as usize
        + level as usize * HIERARCHY_LEVEL_STAT_WORDS
}

/// One **static upper-bound** dispatch slot of the level-synchronous hierarchy traversal.
///
/// Before G3r the culler dispatched exactly this grid. It is retained as the budget ceiling that
/// the GPU-driven indirect grid cannot exceed; the workgroups actually dispatched per view are
/// in [`GpuHierarchyCullReadback::dispatched_workgroups`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HierarchyCullDispatch {
    /// Cluster LOD level processed by this pass (descending order).
    pub lod_level: u32,
    /// Static upper-bound compute workgroups (`ceil(frontier_capacity / 64)`).
    pub workgroups: u32,
    /// Static per-level frontier capacity in `(instance, cluster)` work items.
    pub frontier_capacity: u32,
}

/// 12-byte `dispatch_workgroups_indirect` argument block (x/y/z workgroup counts).
///
/// One entry per LOD level lives in the culler's dispatch-args storage buffer; the GPU writes
/// each non-top entry from the preceding level's final frontier length.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HierarchyIndirectDispatchArgs {
    /// Workgroups along x (`ceil(frontier_len / 64)`, at least 1 for a non-empty level).
    pub x: u32,
    /// Always 1.
    pub y: u32,
    /// Always 1.
    pub z: u32,
}

const _: () = assert!(size_of::<HierarchyIndirectDispatchArgs>() == 12);
const _: () = assert!(align_of::<HierarchyIndirectDispatchArgs>() == 4);

/// Number of workgroups the indirect cull dispatches for one LOD level with `frontier_len`
/// frontier items and a static `frontier_capacity`.
///
/// Mirrors `cs_hierarchy_prepare_dispatch` (and the static top-level seed): `ceil(len / 64)`,
/// clamped to `[1, ceil(capacity / 64)]` for a non-empty level, and 0 for an empty level capacity
/// (that level is skipped by the encoder).
#[must_use]
pub const fn hierarchy_indirect_workgroups(frontier_len: u32, frontier_capacity: u32) -> u32 {
    if frontier_capacity == 0 {
        return 0;
    }
    let needed = frontier_len.div_ceil(NANITE_CULL_WORKGROUP_SIZE);
    let groups = if needed == 0 { 1 } else { needed };
    let max = frontier_capacity.div_ceil(NANITE_CULL_WORKGROUP_SIZE);
    if groups < max { groups } else { max }
}

/// Bytes allocated by [`NaniteClusterHierarchyCullerGpu`] (excluding the flat culler).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HierarchyCullBufferUsage {
    /// 64-byte [`GpuClusterBounds`] nodes.
    pub clusters_bytes: u64,
    /// 96-byte [`GpuClusterInstance`] placements.
    pub instances_bytes: u64,
    /// 16-byte [`GpuClusterDagNode`] topology entries.
    pub dag_nodes_bytes: u64,
    /// `u32` child-index adjacency list.
    pub child_indices_bytes: u64,
    /// Per-LOD 12-byte `dispatch_workgroups_indirect` argument blocks (GPU-written).
    pub dispatch_args_bytes: u64,
    /// Shared `(instance, cluster)` frontier work-item store for all LOD levels.
    pub frontier_bytes: u64,
    /// 32-byte [`GpuVisibleClusterDraw`] output records.
    pub visible_draws_bytes: u64,
    /// 20-byte [`GpuDrawIndexedIndirectArgs`] output records.
    pub indirect_draws_bytes: u64,
    /// Atomics state: selected/overflow, frontier lengths and per-level statistics.
    pub state_bytes: u64,
    /// Per-frame 112-byte uniform block.
    pub frame_uniform_bytes: u64,
    /// 96-byte Hi-Z uniform block (always resident, even when no pyramid is bound).
    pub hiz_uniform_bytes: u64,
    /// All per-level 32-byte pass uniform blocks.
    pub pass_uniforms_bytes: u64,
}

impl HierarchyCullBufferUsage {
    /// Total bytes across every buffer owned by the hierarchy culler.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.clusters_bytes
            + self.instances_bytes
            + self.dag_nodes_bytes
            + self.child_indices_bytes
            + self.dispatch_args_bytes
            + self.frontier_bytes
            + self.visible_draws_bytes
            + self.indirect_draws_bytes
            + self.state_bytes
            + self.frame_uniform_bytes
            + self.hiz_uniform_bytes
            + self.pass_uniforms_bytes
    }
}

/// Complete GPU readback of one hierarchical traversal dispatch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuHierarchyCullReadback {
    /// Per-level atomic telemetry (index = LOD level).
    pub level_stats: Vec<GpuHierarchyCullLevelStats>,
    /// Workgroups actually dispatched by the per-level indirect cull in this run
    /// (index = LOD level; read from the GPU-written dispatch-args buffer).
    pub dispatched_workgroups: Vec<u32>,
    /// Selected active cut nodes (compacted order; atomic race order is not portable).
    pub selected: Vec<GpuVisibleClusterDraw>,
    /// Matching indirect draw arguments in the same slot order as `selected`.
    pub draws: Vec<GpuDrawIndexedIndirectArgs>,
    /// GPU-selected count (`state_counters[0]`).
    pub selected_count: u32,
    /// GPU overflow count (`state_counters[1]`; must be 0 for a valid cut).
    pub overflow: u32,
    /// Frontier length per LOD level after the traversal (index = LOD level).
    pub frontier_len: Vec<u32>,
    /// Nodes evaluated by the conservative Hi-Z test (global atomic counter).
    pub hiz_tested: u32,
    /// Nodes whose subtree was pruned by the Hi-Z test (global atomic counter).
    pub hiz_culled: u32,
    /// Nodes the Hi-Z test skipped because it could not prove occlusion conservatively.
    pub hiz_skipped: u32,
}

impl GpuHierarchyCullReadback {
    /// Deterministic ascending `(instance, cluster)` selection keys (order-independent hash input).
    #[must_use]
    pub fn sorted_selection_keys(&self) -> Vec<(u32, u32)> {
        let mut v: Vec<(u32, u32)> = self
            .selected
            .iter()
            .map(|d| (d.instance_index, d.cluster_index))
            .collect();
        v.sort_unstable();
        v
    }

    /// Selected cluster indices per LOD level derived from the emitted draw records.
    #[must_use]
    pub fn selected_by_lod(&self) -> Vec<u32> {
        let mut v = vec![0u32; self.level_stats.len()];
        for d in &self.selected {
            if let Some(slot) = v.get_mut(d.lod_level as usize) {
                *slot += 1;
            }
        }
        v
    }

    /// Total nodes visited across all LOD levels.
    #[must_use]
    pub fn nodes_visited(&self) -> u64 {
        self.level_stats.iter().map(|s| s.visited as u64).sum()
    }

    /// Total workgroups the indirect cull dispatched in this run (sum over LOD levels).
    #[must_use]
    pub fn total_dispatched_workgroups(&self) -> u32 {
        self.dispatched_workgroups.iter().copied().sum()
    }

    /// Total triangles of the selected cut.
    #[must_use]
    pub fn selected_triangles(&self) -> u64 {
        self.selected.iter().map(|d| d.index_count as u64 / 3).sum()
    }

    /// Nodes rejected by the conservative Hi-Z test, summed over LOD levels.
    #[must_use]
    pub fn hiz_culled_by_lod_total(&self) -> u64 {
        self.level_stats.iter().map(|s| s.hiz_culled as u64).sum()
    }
}

/// Standalone hardware GPU culler that performs the top-down cluster-DAG traversal in compute.
///
/// Unlike [`NaniteClusterCullerGpu`] (which tests every `(instance, cluster)` pair), this culler
/// starts from the hierarchy roots and descends level by level:
///
/// 1. Host uploads **topology only**: [`ClusterDagGpuTopology`] (`parent`, child adjacency,
///    roots), the existing [`GpuClusterBounds`] errors/spheres and [`GpuClusterInstance`]
///    transforms. No selected ids are ever computed on the CPU for the GPU cut.
/// 2. `lod_count` indirect compute dispatches (`dispatch_workgroups_indirect`), one per LOD
///    level from the top down (level-synchronous frontier), driven by the GPU frontier length.
///    Each dispatch reads the frontier produced by the previous one, evaluates the
///    frustum/error/backface predicates, appends visible draws or descends children via atomics.
///    A one-invocation prepare pass after every non-bottom level converts the final frontier
///    length into the next level's workgroup count.
/// 3. The output buffers have the same ABI as [`NaniteClusterCullerGpu`]
///    ([`GpuVisibleClusterDraw`] + [`GpuDrawIndexedIndirectArgs`]); read back with
///    [`Self::readback`] (one state copy + one output copy).
///
/// Optional conservative Hi-Z occlusion (`encode_cull_with_hiz`): the same traversal tests a
/// node's projected world-AABB box against a bound [`NaniteHiZPyramid`] and prunes the subtree
/// when the box is entirely behind every depth sample it covers.
///
/// Current limits: single `ClusteredMesh` per culler (instances address it via
/// `mesh_info[0] == 0`). Each `encode_cull` must be submitted before the next call on the same
/// culler (the uniform/state/dispatch-args buffers are reused), the same serialization rule as
/// the flat culler.
#[derive(Debug)]
#[allow(dead_code)] // input/topology buffers stay resident; bind groups reference them
pub struct NaniteClusterHierarchyCullerGpu {
    pipeline: wgpu::ComputePipeline,
    frame_uniform_buffer: wgpu::Buffer,
    hiz_bgl: wgpu::BindGroupLayout,
    hiz_uniform_buffer: wgpu::Buffer,
    default_hiz_uniform_buffer: wgpu::Buffer,
    default_hiz_bind_group: wgpu::BindGroup,
    dummy_hiz_texture: wgpu::Texture,
    clusters_buffer: wgpu::Buffer,
    instances_buffer: wgpu::Buffer,
    dag_nodes_buffer: wgpu::Buffer,
    child_indices_buffer: wgpu::Buffer,
    frontier_buffer: wgpu::Buffer,
    visible_draws_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    state_template_buffer: wgpu::Buffer,
    dispatch_args_buffer: wgpu::Buffer,
    dispatch_args_template_buffer: wgpu::Buffer,
    dispatch_args_template: Vec<HierarchyIndirectDispatchArgs>,
    prepare_pipeline: wgpu::ComputePipeline,
    pass_uniform_buffers: Vec<wgpu::Buffer>,
    lod_bind_groups: Vec<wgpu::BindGroup>,
    prepare_bind_groups: Vec<wgpu::BindGroup>,
    cached_hiz_bg: Mutex<Option<(u64, wgpu::BindGroup)>>,
    state_template: Vec<u32>,
    lod_count: u32,
    instance_count: u32,
    node_count: u32,
    max_selected_draws: u32,
    frontier_capacities: Vec<u32>,
    frontier_offsets: Vec<u32>,
    total_frontier_capacity: u32,
    root_count: u32,
    child_index_count: u32,
}

impl NaniteClusterHierarchyCullerGpu {
    /// Build the GPU hierarchical culler for one validated [`ClusteredMesh`] and its placements.
    ///
    /// The DAG is validated (`validate_cluster_dag`) before any GPU buffer is created. Every
    /// instance must address this mesh (`mesh_info[0] == 0`, `mesh_info[1] >= clusters.len()`),
    /// exactly like [`hierarchical_cull_clusters_top_down`].
    pub fn new(
        device: &wgpu::Device,
        mesh: &ClusteredMesh,
        instances: &[GpuClusterInstance],
    ) -> Result<Self, NaniteClusterError> {
        let topology = ClusterDagGpuTopology::from_mesh(mesh)?;
        let n = mesh.clusters.len();
        if n == 0 {
            return Err(NaniteClusterError::InvalidInput(
                "GPU hierarchical culler needs a non-empty DAG".into(),
            ));
        }
        if mesh.gpu_clusters.len() != n {
            return Err(NaniteClusterError::InvalidInput(format!(
                "mesh.gpu_clusters len {} != mesh.clusters len {n}",
                mesh.gpu_clusters.len()
            )));
        }
        for (i, inst) in instances.iter().enumerate() {
            if inst.mesh_info[0] != 0 || (inst.mesh_info[1] as usize) < n {
                return Err(NaniteClusterError::InvalidInput(format!(
                    "instance {i} mesh_info {:?} does not address the single traversal mesh ({n} clusters)",
                    inst.mesh_info
                )));
            }
        }

        let lod_count = mesh.lod_count.max(1);
        let instance_count = instances.len() as u32;
        let node_count = n as u32;
        let max_selected_draws = (n as u64 * u64::from(instance_count))
            .clamp(1, u64::from(u32::MAX)) as u32;

        // Per-level static frontier capacity: at most every node of that level once per instance.
        let mut frontier_capacities = vec![0u32; lod_count as usize];
        let mut frontier_offsets = vec![0u32; lod_count as usize];
        let mut total_frontier_capacity = 0u32;
        for lod in 0..lod_count {
            let nodes = topology
                .nodes_by_lod
                .get(lod as usize)
                .copied()
                .unwrap_or(0);
            let cap = nodes.saturating_mul(instance_count);
            frontier_offsets[lod as usize] = total_frontier_capacity;
            frontier_capacities[lod as usize] = cap;
            total_frontier_capacity = total_frontier_capacity.saturating_add(cap);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_hierarchy_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_CLUSTER_HIERARCHY_CULL_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_hierarchy_cull_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
                bgl_uniform(9),
            ],
        });
        let hiz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_hierarchy_hiz_bgl"),
            entries: &[
                bgl_uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_hierarchy_cull_pl"),
            bind_group_layouts: &[Some(&bgl), Some(&hiz_bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_hierarchy_cull_clusters"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_hierarchy_cull_clusters"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Single-invocation prepare pass: GPU frontier length -> next level's indirect args.
        let dispatch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_hierarchy_dispatch_args_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_HIERARCHY_DISPATCH_ARGS_WGSL.into()),
        });
        let dispatch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_hierarchy_dispatch_args_bgl"),
            entries: &[
                bgl_storage(0, false),
                bgl_storage(1, false),
                bgl_uniform(2),
            ],
        });
        let dispatch_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nanite_hierarchy_dispatch_args_pl"),
                bind_group_layouts: &[Some(&dispatch_bgl)],
                immediate_size: 0,
            });
        let prepare_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_hierarchy_prepare_dispatch"),
            layout: Some(&dispatch_pipeline_layout),
            module: &dispatch_shader,
            entry_point: Some("cs_hierarchy_prepare_dispatch"),
            compilation_options: Default::default(),
            cache: None,
        });

        let frame_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_hierarchy_frame_uniforms"),
                contents: bytemuck::bytes_of(&GpuHierarchyCullUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let hiz_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_hiz_uniforms"),
            contents: bytemuck::bytes_of(&GpuHiZCullUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let default_hiz_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_hierarchy_default_hiz_uniforms"),
                contents: bytemuck::bytes_of(&GpuHiZCullUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let dummy_hiz_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_hierarchy_dummy_hiz_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let default_hiz_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_hierarchy_default_hiz_bg"),
            layout: &hiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: default_hiz_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &dummy_hiz_texture.create_view(&Default::default()),
                    ),
                },
            ],
        });
        let clusters_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_clusters"),
            contents: bytemuck::cast_slice(&mesh.gpu_clusters),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_instance = [GpuClusterInstance::default()];
        let instance_slice: &[GpuClusterInstance] = if instances.is_empty() {
            &dummy_instance
        } else {
            instances
        };
        let instances_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_instances"),
            contents: bytemuck::cast_slice(instance_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dag_nodes_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_dag_nodes"),
            contents: bytemuck::cast_slice(&topology.nodes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_child = [0u32];
        let child_slice: &[u32] = if topology.child_indices.is_empty() {
            &dummy_child
        } else {
            &topology.child_indices
        };
        let child_indices_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_child_indices"),
            contents: bytemuck::cast_slice(child_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Shared frontier work-item store across all LOD levels. Contents are deterministic
        // topology: the top-level frontier is seeded with every (instance, root) pair.
        let frontier_items = total_frontier_capacity.max(1) as usize;
        let mut frontier_seed = vec![GpuClusterDagWorkItem::default(); frontier_items];
        let top = lod_count - 1;
        let mut seed_count = 0u32;
        if instance_count > 0 {
            let top_offset = frontier_offsets[top as usize] as usize;
            let top_capacity = frontier_capacities[top as usize] as usize;
            for inst_index in 0..instance_count {
                for &root in &topology.roots {
                    if (seed_count as usize) < top_capacity {
                        frontier_seed[top_offset + seed_count as usize] = GpuClusterDagWorkItem {
                            instance_index: inst_index,
                            cluster_index: root,
                        };
                        seed_count += 1;
                    }
                }
            }
        }
        let frontier_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_frontier_items"),
            contents: bytemuck::cast_slice(&frontier_seed),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let visible_draws_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hierarchy_visible_draws"),
            size: u64::from(max_selected_draws)
                * size_of::<GpuVisibleClusterDraw>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hierarchy_indirect_draws"),
            size: u64::from(max_selected_draws)
                * size_of::<GpuDrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let mut state_template = vec![0u32; hierarchy_cull_state_words(lod_count)];
        state_template[HIERARCHY_STATE_FRONTIER_BASE + top as usize] = seed_count;
        let state_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_state"),
            contents: bytemuck::cast_slice(&state_template),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let state_template_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_state_template"),
            contents: bytemuck::cast_slice(&state_template),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let mut dispatch_args_template =
            vec![HierarchyIndirectDispatchArgs::default(); lod_count as usize];
        dispatch_args_template[top as usize].x = state_template
            [HIERARCHY_STATE_FRONTIER_BASE + top as usize]
            .div_ceil(NANITE_CULL_WORKGROUP_SIZE);
        dispatch_args_template[top as usize].y = 1;
        dispatch_args_template[top as usize].z = 1;
        let dispatch_args_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_hierarchy_dispatch_args"),
            contents: bytemuck::cast_slice(&dispatch_args_template),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDIRECT,
        });
        let dispatch_args_template_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_hierarchy_dispatch_args_template"),
                contents: bytemuck::cast_slice(&dispatch_args_template),
                usage: wgpu::BufferUsages::COPY_SRC,
            });

        let mut pass_uniform_buffers = Vec::with_capacity(lod_count as usize);
        let mut lod_bind_groups = Vec::with_capacity(lod_count as usize);
        for lod in 0..lod_count {
            let pass = GpuHierarchyPassUniforms {
                lod_level: lod,
                frontier_capacity: frontier_capacities[lod as usize],
                next_frontier_capacity: if lod > 0 {
                    frontier_capacities[lod as usize - 1]
                } else {
                    0
                },
                frontier_in_offset: frontier_offsets[lod as usize],
                frontier_out_offset: if lod > 0 {
                    frontier_offsets[lod as usize - 1]
                } else {
                    0
                },
                reserved: [0; 3],
            };
            let pass_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nanite_hierarchy_pass_uniforms"),
                contents: bytemuck::bytes_of(&pass),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nanite_hierarchy_cull_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: clusters_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: instances_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dag_nodes_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: child_indices_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: frontier_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: visible_draws_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: indirect_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: state_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: pass_uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            pass_uniform_buffers.push(pass_uniform_buffer);
            lod_bind_groups.push(bind_group);
        }

        // One prepare bind group per target level (binds that level's pass uniform so the
        // single-invocation shader knows which frontier length to convert).
        let mut prepare_bind_groups = Vec::with_capacity(lod_count as usize);
        for lod in 0..lod_count {
            prepare_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nanite_hierarchy_dispatch_args_bg"),
                layout: &dispatch_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: state_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dispatch_args_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pass_uniform_buffers[lod as usize].as_entire_binding(),
                    },
                ],
            }));
        }

        Ok(Self {
            pipeline,
            frame_uniform_buffer,
            hiz_bgl,
            hiz_uniform_buffer,
            default_hiz_uniform_buffer,
            default_hiz_bind_group,
            dummy_hiz_texture,
            clusters_buffer,
            instances_buffer,
            dag_nodes_buffer,
            child_indices_buffer,
            frontier_buffer,
            visible_draws_buffer,
            indirect_buffer,
            state_buffer,
            state_template_buffer,
            dispatch_args_buffer,
            dispatch_args_template_buffer,
            dispatch_args_template,
            prepare_pipeline,
            pass_uniform_buffers,
            lod_bind_groups,
            prepare_bind_groups,
            cached_hiz_bg: Mutex::new(None),
            state_template,
            lod_count,
            instance_count,
            node_count,
            max_selected_draws,
            frontier_capacities,
            frontier_offsets,
            total_frontier_capacity,
            root_count: topology.roots.len() as u32,
            child_index_count: topology.child_indices.len() as u32,
        })
    }

    /// Encode the per-level hierarchy cull: one **indirect** compute dispatch per LOD level (top
    /// down), sized from the GPU frontier length written by the previous level.
    ///
    /// Each cull pass issues `dispatch_workgroups_indirect` from the per-level 12-byte argument
    /// block. After a non-bottom level's cull pass, a single-invocation prepare pass reads the
    /// level's final `frontier_len` from `state_counters` and writes the next level's
    /// `[ceil(len / 64), 1, 1]` args (clamped to the static ceiling). The top level's args are
    /// reset from the seeded root count every call.
    ///
    /// The per-frame uniform block, the state template and the dispatch-arg template are written
    /// through `queue`; the encoder's compute passes are ordered so each level's frontier atomics
    /// are visible to the next level's dispatch. Returns an error for unsupported cull flags and
    /// for `CULL_FLAG_HIZ_OCCLUSION` (there is no bound pyramid; use
    /// [`Self::encode_cull_with_hiz`]).
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
    ) -> Result<(), NaniteClusterError> {
        let unsupported = params.cull_flags & !HIERARCHY_CULL_SUPPORTED_FLAGS;
        if unsupported != 0 {
            return Err(NaniteClusterError::InvalidInput(format!(
                "GPU hierarchical cull does not support cull flag bits {unsupported:#x}"
            )));
        }
        if params.cull_flags & CULL_FLAG_HIZ_OCCLUSION != 0 {
            return Err(NaniteClusterError::InvalidInput(
                "GPU hierarchical cull needs a bound depth pyramid for CULL_FLAG_HIZ_OCCLUSION; \
                 call encode_cull_with_hiz"
                    .into(),
            ));
        }
        let disabled = GpuHiZCullUniforms::default();
        self.encode_cull_internal(
            queue,
            encoder,
            params,
            &self.default_hiz_bind_group,
            &disabled,
        )
    }

    /// Encode the hierarchy cull with conservative Hi-Z occlusion against `hiz`.
    ///
    /// `hiz_view_proj` is the view-projection that produced the depth pyramid (`params.view_proj`
    /// for a same-camera depth prepass, or the previous frame's view-projection for temporal
    /// Hi-Z). `depth_bias` is added to the max depth before the strict comparison; use
    /// [`DEFAULT_HIZ_DEPTH_BIAS`] for same-frame depth.
    ///
    /// The Hi-Z flag is forced on in the frame uniforms (the caller may also set it in
    /// `params.cull_flags`); every other flag is validated exactly like [`Self::encode_cull`].
    /// The bind group for `hiz` is cached by `hiz.id()` so repeated calls against the same pyramid
    /// allocate zero bind groups.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull_with_hiz(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
        hiz: &NaniteHiZPyramid,
        hiz_view_proj: Mat4,
        depth_bias: f32,
    ) -> Result<(), NaniteClusterError> {
        let unsupported = params.cull_flags & !HIERARCHY_CULL_SUPPORTED_FLAGS;
        if unsupported != 0 {
            return Err(NaniteClusterError::InvalidInput(format!(
                "GPU hierarchical cull does not support cull flag bits {unsupported:#x}"
            )));
        }
        let hiz_bg = {
            let mut cache = self
                .cached_hiz_bg
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((cached_id, cached_bg)) = cache.as_ref()
                && *cached_id == hiz.id()
            {
                cached_bg.clone()
            } else {
                let bg = self.create_hiz_bind_group(device, hiz);
                *cache = Some((hiz.id(), bg.clone()));
                bg
            }
        };
        let hiz_uniforms = GpuHiZCullUniforms {
            hiz_view_proj: hiz_view_proj.to_cols_array_2d(),
            hiz_size_mips_bias: [
                hiz.width() as f32,
                hiz.height() as f32,
                hiz.mip_count().saturating_sub(1) as f32,
                depth_bias.max(0.0),
            ],
            hiz_flags: [1, 0, 0, 0],
        };
        self.encode_cull_internal(queue, encoder, params, &hiz_bg, &hiz_uniforms)
    }

    /// Drop any cached Hi-Z bind group so a resized/replaced pyramid texture is released immediately.
    pub fn clear_cached_hiz_bg(&self) {
        *self
            .cached_hiz_bg
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn create_hiz_bind_group(
        &self,
        device: &wgpu::Device,
        hiz: &NaniteHiZPyramid,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_hierarchy_hiz_bg"),
            layout: &self.hiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.hiz_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hiz.full_view()),
                },
            ],
        })
    }

    fn encode_cull_internal(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &NaniteCullParams,
        hiz_bg: &wgpu::BindGroup,
        hiz_uniforms: &GpuHiZCullUniforms,
    ) -> Result<(), NaniteClusterError> {
        let mut frame = params.to_hierarchy_uniforms(self.lod_count, self.max_selected_draws);
        if hiz_uniforms.hiz_flags[0] != 0 {
            frame.counts_flags[0] |= CULL_FLAG_HIZ_OCCLUSION;
        }
        queue.write_buffer(&self.frame_uniform_buffer, 0, bytemuck::bytes_of(&frame));
        // Disabled Hi-Z binds `default_hiz_bind_group` (immutable all-zero uniform buffer), so
        // `hiz_uniform_buffer` is only written when Hi-Z is active — eliminating any clear/write
        // ordering conflict when `encode_cull` and `encode_cull_with_hiz` share an encoder.
        if hiz_uniforms.hiz_flags[0] != 0 {
            queue.write_buffer(
                &self.hiz_uniform_buffer,
                0,
                bytemuck::bytes_of(hiz_uniforms),
            );
        }
        let top = self.lod_count - 1;
        let seed = self.state_template[HIERARCHY_STATE_FRONTIER_BASE + top as usize];
        let args_bytes =
            (self.dispatch_args_template.len() * size_of::<HierarchyIndirectDispatchArgs>()) as u64;
        if seed == 0 || self.instance_count == 0 {
            // No roots / no instances: clear state to zero and reset dispatch args from the
            // immutable GPU template buffer (zero per-frame staging allocations).
            encoder.clear_buffer(&self.state_buffer, 0, None);
            encoder.copy_buffer_to_buffer(
                &self.dispatch_args_template_buffer,
                0,
                &self.dispatch_args_buffer,
                0,
                args_bytes,
            );
            return Ok(());
        }
        let state_bytes = (self.state_template.len() * size_of::<u32>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.state_template_buffer,
            0,
            &self.state_buffer,
            0,
            state_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.dispatch_args_template_buffer,
            0,
            &self.dispatch_args_buffer,
            0,
            args_bytes,
        );

        for lod in (0..self.lod_count).rev() {
            if self.frontier_capacities[lod as usize] == 0 {
                continue;
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_hierarchy_cull_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.lod_bind_groups[lod as usize], &[]);
            pass.set_bind_group(1, hiz_bg, &[]);
            pass.dispatch_workgroups_indirect(
                &self.dispatch_args_buffer,
                u64::from(lod) * size_of::<HierarchyIndirectDispatchArgs>() as u64,
            );
            drop(pass);
            if lod > 0 {
                let mut prep = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nanite_hierarchy_prepare_dispatch_pass"),
                    timestamp_writes: None,
                });
                prep.set_pipeline(&self.prepare_pipeline);
                prep.set_bind_group(0, &self.prepare_bind_groups[(lod - 1) as usize], &[]);
                prep.dispatch_workgroups(1, 1, 1);
            }
        }
        Ok(())
    }

    /// Read back the traversal state, per-level telemetry, selected draws and indirect args.
    ///
    /// Performs one copy+map for the state block and (when non-empty) one copy+map for both
    /// output buffers. Output record order is GPU atomic race order, so compare/canonicalise by
    /// [`GpuHierarchyCullReadback::sorted_selection_keys`], never by raw slot order.
    pub fn readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuHierarchyCullReadback, NaniteClusterError> {
        let state_bytes = self.state_template.len() * size_of::<u32>();
        let state_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hierarchy_state_readback"),
            size: state_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_bytes = self.dispatch_args_template.len()
            * size_of::<HierarchyIndirectDispatchArgs>();
        let args_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_hierarchy_dispatch_args_readback"),
            size: args_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_hierarchy_state_readback_copy"),
        });
        enc.copy_buffer_to_buffer(
            &self.state_buffer,
            0,
            &state_staging,
            0,
            state_bytes as u64,
        );
        enc.copy_buffer_to_buffer(
            &self.dispatch_args_buffer,
            0,
            &args_staging,
            0,
            args_bytes as u64,
        );
        queue.submit(Some(enc.finish()));
        crate::gpu_scratch::map_and_wait_read_buffers(device, &[&state_staging, &args_staging])
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        let mut raw = Vec::with_capacity(state_bytes);
        let mut args_raw = Vec::with_capacity(args_bytes);
        crate::gpu_scratch::copy_mapped_bytes_into(&state_staging, state_bytes, &mut raw)
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        crate::gpu_scratch::copy_mapped_bytes_into(&args_staging, args_bytes, &mut args_raw)
            .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
        let dispatch_args: Vec<HierarchyIndirectDispatchArgs> =
            bytemuck::cast_slice(&args_raw).to_vec();
        let dispatched_workgroups: Vec<u32> = dispatch_args.iter().map(|a| a.x).collect();
        let words: Vec<u32> = bytemuck::cast_slice(&raw).to_vec();
        let selected_count = words[HIERARCHY_STATE_SELECTED_WORD];
        let overflow = words[HIERARCHY_STATE_OVERFLOW_WORD];
        let lod_count = self.lod_count as usize;
        let frontier_len = words
            [HIERARCHY_STATE_FRONTIER_BASE..HIERARCHY_STATE_FRONTIER_BASE + lod_count]
            .to_vec();
        let mut level_stats = Vec::with_capacity(lod_count);
        for level in 0..lod_count {
            let base = hierarchy_cull_level_stats_word(self.lod_count, level as u32);
            level_stats.push(GpuHierarchyCullLevelStats {
                visited: words[base + HIERARCHY_STAT_VISITED],
                frustum_culled: words[base + HIERARCHY_STAT_FRUSTUM_CULLED],
                backface_culled: words[base + HIERARCHY_STAT_BACKFACE_CULLED],
                selected: words[base + HIERARCHY_STAT_SELECTED],
                descended: words[base + HIERARCHY_STAT_DESCENDED],
                children_enqueued: words[base + HIERARCHY_STAT_CHILDREN_ENQUEUED],
                dead_end: words[base + HIERARCHY_STAT_DEAD_END],
                hiz_culled: words[base + HIERARCHY_STAT_HIZ_CULLED],
            });
        }
        let hiz_base = hierarchy_cull_hiz_stats_base(self.lod_count);
        let hiz_tested = words[hiz_base + HIERARCHY_HIZ_TESTED];
        let hiz_culled = words[hiz_base + HIERARCHY_HIZ_CULLED];
        let hiz_skipped = words[hiz_base + HIERARCHY_HIZ_SKIPPED];

        let count = (selected_count as usize).min(self.max_selected_draws as usize);
        let mut selected = Vec::new();
        let mut draws = Vec::new();
        if count > 0 {
            let vis_bytes = count * size_of::<GpuVisibleClusterDraw>();
            let ind_bytes = count * size_of::<GpuDrawIndexedIndirectArgs>();
            let vis_staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nanite_hierarchy_visible_readback"),
                size: vis_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ind_staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nanite_hierarchy_indirect_readback"),
                size: ind_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nanite_hierarchy_output_readback_copy"),
            });
            enc.copy_buffer_to_buffer(
                &self.visible_draws_buffer,
                0,
                &vis_staging,
                0,
                vis_bytes as u64,
            );
            enc.copy_buffer_to_buffer(
                &self.indirect_buffer,
                0,
                &ind_staging,
                0,
                ind_bytes as u64,
            );
            queue.submit(Some(enc.finish()));
            crate::gpu_scratch::map_and_wait_read_buffers(device, &[&vis_staging, &ind_staging])
                .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
            let mut vis_raw = Vec::with_capacity(vis_bytes);
            let mut ind_raw = Vec::with_capacity(ind_bytes);
            crate::gpu_scratch::copy_mapped_bytes_into(&vis_staging, vis_bytes, &mut vis_raw)
                .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
            crate::gpu_scratch::copy_mapped_bytes_into(&ind_staging, ind_bytes, &mut ind_raw)
                .map_err(|e| NaniteClusterError::Execution(e.to_string()))?;
            selected = bytemuck::cast_slice(&vis_raw).to_vec();
            draws = bytemuck::cast_slice(&ind_raw).to_vec();
        }
        Ok(GpuHierarchyCullReadback {
            level_stats,
            dispatched_workgroups,
            selected,
            draws,
            selected_count,
            overflow,
            frontier_len,
            hiz_tested,
            hiz_culled,
            hiz_skipped,
        })
    }

    /// LOD levels (== compute dispatches per cull, top-down).
    #[inline]
    #[must_use]
    pub const fn lod_count(&self) -> u32 {
        self.lod_count
    }

    /// DAG nodes (clusters across all LOD levels).
    #[inline]
    #[must_use]
    pub const fn node_count(&self) -> u32 {
        self.node_count
    }

    /// Instances the culler was built for.
    #[inline]
    #[must_use]
    pub const fn instance_count(&self) -> u32 {
        self.instance_count
    }

    /// Maximum selectable `(instance, cluster)` pairs (`output slot capacity`).
    #[inline]
    #[must_use]
    pub const fn max_selected_draws(&self) -> u32 {
        self.max_selected_draws
    }

    /// Top-level root count seeded into the top frontier.
    #[inline]
    #[must_use]
    pub const fn root_count(&self) -> u32 {
        self.root_count
    }

    /// Number of `(instance, root)` work items seeded into the top-level frontier.
    #[inline]
    #[must_use]
    pub const fn seeded_frontier_items(&self) -> u32 {
        self.root_count.saturating_mul(self.instance_count)
    }

    /// Total number of child-index edges in the GPU topology.
    #[inline]
    #[must_use]
    pub const fn child_index_count(&self) -> u32 {
        self.child_index_count
    }

    /// Static per-LOD frontier capacities (index = LOD level).
    #[inline]
    #[must_use]
    pub fn frontier_capacities(&self) -> &[u32] {
        &self.frontier_capacities
    }

    /// Static per-LOD starting word offsets into the shared frontier buffer.
    #[inline]
    #[must_use]
    pub fn frontier_offsets(&self) -> &[u32] {
        &self.frontier_offsets
    }

    /// Total frontier capacity (`sum of per-level capacities`).
    #[inline]
    #[must_use]
    pub const fn total_frontier_capacity(&self) -> u32 {
        self.total_frontier_capacity
    }

    /// Static **ceiling** schedule in submission order (top LOD first): the fixed grid the
    /// pre-G3r culler dispatched. The indirect grid is always `<=` these workgroup counts; read
    /// the actual per-view counts from [`GpuHierarchyCullReadback::dispatched_workgroups`].
    #[must_use]
    pub fn dispatch_schedule(&self) -> Vec<HierarchyCullDispatch> {
        (0..self.lod_count)
            .rev()
            .map(|lod| HierarchyCullDispatch {
                lod_level: lod,
                workgroups: self.frontier_capacities[lod as usize]
                    .div_ceil(NANITE_CULL_WORKGROUP_SIZE),
                frontier_capacity: self.frontier_capacities[lod as usize],
            })
            .collect()
    }

    /// Number of per-level indirect hierarchy cull dispatches encoded per cull (levels whose
    /// capacity is non-zero). Each is one `dispatch_workgroups_indirect`.
    #[must_use]
    pub fn dispatch_count(&self) -> u32 {
        self.frontier_capacities
            .iter()
            .filter(|c| **c > 0)
            .count() as u32
    }

    /// Static upper bound of workgroups per cull across all levels (the old fixed grid).
    #[must_use]
    pub fn total_workgroups_per_cull(&self) -> u32 {
        self.frontier_capacities
            .iter()
            .map(|c| c.div_ceil(NANITE_CULL_WORKGROUP_SIZE))
            .sum()
    }

    /// Exact byte usage of every resident buffer owned by this culler.
    #[must_use]
    pub fn buffer_usage(&self) -> HierarchyCullBufferUsage {
        let n = self.node_count as u64;
        let inst = self.instance_count.max(1) as u64;
        let edges = self.child_index_count.max(1) as u64;
        let frontier = self.total_frontier_capacity.max(1) as u64;
        HierarchyCullBufferUsage {
            clusters_bytes: n * size_of::<GpuClusterBounds>() as u64,
            instances_bytes: inst * size_of::<GpuClusterInstance>() as u64,
            dag_nodes_bytes: n * size_of::<GpuClusterDagNode>() as u64,
            child_indices_bytes: edges * size_of::<u32>() as u64,
            dispatch_args_bytes: u64::from(self.lod_count)
                * size_of::<HierarchyIndirectDispatchArgs>() as u64,
            frontier_bytes: frontier * size_of::<GpuClusterDagWorkItem>() as u64,
            visible_draws_bytes: u64::from(self.max_selected_draws)
                * size_of::<GpuVisibleClusterDraw>() as u64,
            indirect_draws_bytes: u64::from(self.max_selected_draws)
                * size_of::<GpuDrawIndexedIndirectArgs>() as u64,
            state_bytes: self.state_template.len() as u64 * size_of::<u32>() as u64,
            frame_uniform_bytes: size_of::<GpuHierarchyCullUniforms>() as u64,
            hiz_uniform_bytes: size_of::<GpuHiZCullUniforms>() as u64,
            pass_uniforms_bytes: u64::from(self.lod_count)
                * size_of::<GpuHierarchyPassUniforms>() as u64,
        }
    }

    /// Output buffer of [`GpuVisibleClusterDraw`] records (32 B each, `max_selected_draws` slots).
    #[inline]
    #[must_use]
    pub fn visible_draws_buffer(&self) -> &wgpu::Buffer {
        &self.visible_draws_buffer
    }

    /// Read-only GPU selection view for a GPU-driven compressed VisBuf renderer
    /// ([`crate::nanite_compressed_visbuf::HardwareCompressedVisBufRenderer::new_gpu_driven`]).
    ///
    /// The visbuf produce pass reads these buffers directly (`visible_draws` + atomic
    /// `state[0]` selected count); no CPU selection readback is part of the render path.
    #[must_use]
    pub fn visbuf_selection_source(
        &self,
    ) -> crate::nanite_compressed_visbuf::GpuHierarchyVisBufSource<'_> {
        crate::nanite_compressed_visbuf::GpuHierarchyVisBufSource {
            visible_draws: &self.visible_draws_buffer,
            cull_state: &self.state_buffer,
            max_selected_draws: self.max_selected_draws,
        }
    }

    /// Output buffer of [`GpuDrawIndexedIndirectArgs`] records (20 B each, parallel to visible).
    #[inline]
    #[must_use]
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// State/telemetry buffer (`selected, overflow, frontier lengths, per-level statistics`).
    #[inline]
    #[must_use]
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.state_buffer
    }

    /// Per-level 12-byte `dispatch_workgroups_indirect` argument blocks (GPU-written after the
    /// first level).
    #[inline]
    #[must_use]
    pub fn dispatch_args_buffer(&self) -> &wgpu::Buffer {
        &self.dispatch_args_buffer
    }

    /// Number of single-invocation prepare dispatches encoded per cull (one after every
    /// non-bottom non-empty level).
    #[must_use]
    pub fn prepare_dispatch_count(&self) -> u32 {
        self.frontier_capacities
            .iter()
            .skip(1)
            .filter(|c| **c > 0)
            .count() as u32
    }

    /// Total compute dispatches encoded per cull: indirect cull passes plus prepare passes.
    #[must_use]
    pub fn total_compute_dispatches_per_cull(&self) -> u32 {
        self.dispatch_count() + self.prepare_dispatch_count()
    }

    /// Number of resident buffers (clusters, instances, DAG nodes, children, frontier, visible,
    /// indirect draws, state, dispatch args, frame uniform, hierarchy Hi-Z uniform, plus one
    /// pass-uniform buffer per LOD level).
    #[must_use]
    pub fn buffer_count(&self) -> u32 {
        11 + self.lod_count
    }
}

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
) -> Result<Vec<u8>, NaniteClusterError> {
    crate::gpu_scratch::read_mapped_bytes(device, buffer, byte_len)
        .map_err(|e| NaniteClusterError::Execution(e.to_string()))
}

// ============================================================================
// 5. Unit & Live Apple Silicon Metal GPU Verification Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// A street of boxes, every side with its own vertices.
    #[test]
    fn hard_edged_boxes_get_simpler_from_level_to_level() {
        let (mut pos, mut nor, mut uv, mut looks, mut idx) = (vec![], vec![], vec![], vec![], vec![]);
        for k in 0..4000u32 {
            let c = Vec3::new((k % 80) as f32 * 0.5, (k / 80) as f32 * 0.5, 100.0);
            for side in 0..6 {
                let ax = side / 2;
                let n = Vec3::AXES[ax] * if side % 2 == 0 { 1.0 } else { -1.0 };
                let (u, v) = (n.any_orthonormal_vector(), n.cross(n.any_orthonormal_vector()));
                let b = pos.len() as u32;
                for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    pos.push((c + (n + u * x + v * y) * Vec3::new(0.24, 0.24, 0.02)).to_array());
                    nor.push(n.to_array());
                    uv.push([x, y]);
                    looks.push(k % 2);
                }
                idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
            }
        }
        let cfg = ClusterBuildConfig { max_lod_levels: 8, group_size: 8, parent_split: true, ..Default::default() };
        let (m, made) = ClusterDagBuilder::try_build_carrying(&cfg, &pos, &nor, &uv, &looks, &idx).unwrap();
        assert_eq!(m.vertices.len(), pos.len() + made.len());
        let n = &m.lod_triangle_counts;
        assert!(n.len() >= 3 && n[1] < n[0] * 7 / 10 && n[2] < n[1] * 8 / 10, "{n:?}");
        for c in &m.clusters {
            assert!(c.parent_error > c.self_error);
            // a look never meets another in one triangle
            for t in m.indices[c.first_index as usize..(c.first_index + c.index_count) as usize].chunks_exact(3) {
                let of = |v: u32| {
                    let mut v = v as usize;
                    while v >= pos.len() {
                        v = made[v - pos.len()][1] as usize;
                    }
                    looks[v]
                };
                assert!(of(t[0]) == of(t[1]) && of(t[1]) == of(t[2]));
            }
        }
    }

    /// A sheet with two sides has no thickness, but it must not shrink for free.
    #[test]
    fn thin_sheets_stay_until_the_error_says_so() {
        let (mut pos, mut idx) = (vec![], vec![]);
        for k in 0..2000u32 {
            let (x, y) = ((k % 50) as f32 * 0.6, (k / 50) as f32 * 0.06);
            let b = pos.len() as u32;
            pos.extend([[x, y, 0.0], [x + 0.5, y, 0.0], [x + 0.5, y + 0.05, 0.03], [x, y + 0.05, 0.03]]);
            idx.extend([b, b + 1, b + 2, b, b + 2, b + 3, b + 2, b + 1, b, b + 3, b + 2, b]);
        }
        let cfg = ClusterBuildConfig { max_lod_levels: 6, group_size: 8, parent_split: true, ..Default::default() };
        let (nor, uv, looks) = (vec![[0.0, 0.0, 1.0]; pos.len()], vec![[0.0; 2]; pos.len()], vec![0; pos.len()]);
        let (m, _) = ClusterDagBuilder::try_build_carrying(&cfg, &pos, &nor, &uv, &looks, &idx).unwrap();
        for c in m.clusters.iter().filter(|c| c.lod_level > 0) {
            assert!(c.self_error > 0.008, "{}", c.self_error);
        }
    }

    #[test]
    #[allow(deprecated)] // the renderer builds its projection with this constructor
    fn reverse_z_remap_matches_standard_depth() {
        // reverse-Z infinite projection: ndc 1 at the near plane, -> 0 far away;
        // the remap must give 0 at near and -> 1 far, i.e. 1 - ndc
        let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.5, 0.25);
        let remap = reverse_z_to_standard() * proj;
        for z in [0.25f32, 1.0, 10.0, 500.0, 40_000.0] {
            let p = bevy_math::Vec4::new(0.3, -0.2, -z, 1.0);
            let a = proj * p;
            let b = remap * p;
            assert!((a.w - b.w).abs() < 1e-6 && (a.x - b.x).abs() < 1e-6);
            let (rev, std) = (a.z / a.w, b.z / b.w);
            assert!((std - (1.0 - rev)).abs() < 1e-5, "z {z}: rev {rev} std {std}");
        }
    }

    /// Build a deterministic closed UV-sphere rock mesh with multi-octave boulder displacement.
    /// `stacks = 100, slices = 103` -> `2 * 103 + 98 * 103 * 2 = 20,394` triangles (`> 20,000`!).
    fn make_rock_mesh_20k(radius: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let stacks: usize = 100;
        let slices: usize = 103;
        let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
        let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
        let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
        let mut indices = Vec::with_capacity(stacks * slices * 6);

        // Keep pole and seam positions exact so the closed sphere has 0 open boundaries.
        let rock_radius = |dir: Vec3| -> f32 {
            let n1 = (dir.x * 3.1 + dir.y * 2.3).sin() * (dir.z * 2.7).cos();
            let n2 = (dir.y * 6.7 - dir.z * 5.3).sin() * 0.35;
            radius * (1.0 + 0.14 * n1 + 0.05 * n2)
        };

        for iy in 0..=stacks {
            let v = iy as f32 / stacks as f32;
            let theta = v * std::f32::consts::PI;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for ix in 0..=slices {
                let u = ix as f32 / slices as f32;
                let phi = if ix == slices {
                    0.0
                } else {
                    u * std::f32::consts::TAU
                };
                let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
                let r = rock_radius(dir);
                let p = dir * r;
                positions.push(p.to_array());
                normals.push(dir.to_array());
                uvs.push([u, v]);
            }
        }

        let stride = slices + 1;
        for iy in 0..stacks {
            for ix in 0..slices {
                let a = (iy * stride + ix) as u32;
                let b = (iy * stride + ix + 1) as u32;
                let c = ((iy + 1) * stride + ix) as u32;
                let d = ((iy + 1) * stride + ix + 1) as u32;
                // Outward-facing CCW winding when viewed from outside (+normal).
                if iy != 0 {
                    indices.extend_from_slice(&[a, b, c]);
                }
                if iy != stacks - 1 {
                    indices.extend_from_slice(&[b, d, c]);
                }
            }
        }

        // Smooth vertex normals computed from triangles
        let mut accum_n = vec![Vec3::ZERO; positions.len()];
        for tri in indices.chunks_exact(3) {
            let p0 = Vec3::from_array(positions[tri[0] as usize]);
            let p1 = Vec3::from_array(positions[tri[1] as usize]);
            let p2 = Vec3::from_array(positions[tri[2] as usize]);
            let fn_v = (p1 - p0).cross(p2 - p0);
            accum_n[tri[0] as usize] += fn_v;
            accum_n[tri[1] as usize] += fn_v;
            accum_n[tri[2] as usize] += fn_v;
        }
        for (dst, n) in normals.iter_mut().zip(accum_n) {
            *dst = n.normalize_or(Vec3::Y).to_array();
        }

        (positions, normals, uvs, indices)
    }

    fn look_at_rh_view(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            bevy_math::Vec4::new(s.x, u.x, -f.x, 0.0),
            bevy_math::Vec4::new(s.y, u.y, -f.y, 0.0),
            bevy_math::Vec4::new(s.z, u.z, -f.z, 0.0),
            bevy_math::Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    fn perspective_rh_01(fov_y_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        let inv = 1.0 / (near - far);
        Mat4::from_cols_array(&[
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            far * inv,
            -1.0,
            0.0,
            0.0,
            (near * far) * inv,
            0.0,
        ])
    }

    fn request_hardware_device(
        require_first_instance: bool,
    ) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;

        let mut features = wgpu::Features::empty();
        if require_first_instance
            && adapter
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
        {
            features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }

        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nanite_cluster_gpu_test_device"),
            required_features: features,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
            experimental_features: Default::default(),
        }))
        .ok()
    }

    #[test]
    fn gpu_struct_abi_sizes_and_alignment() {
        assert_eq!(size_of::<GpuClusterBounds>(), 64);
        assert_eq!(align_of::<GpuClusterBounds>(), 16);
        assert_eq!(size_of::<GpuClusterInstance>(), 96);
        assert_eq!(align_of::<GpuClusterInstance>(), 16);
        assert_eq!(size_of::<GpuClusterDrawDesc>(), 16);
        assert_eq!(size_of::<GpuDrawIndexedIndirectArgs>(), 20);
        assert_eq!(size_of::<GpuDrawIndirectArgs>(), 16);
        assert_eq!(size_of::<GpuVisibleClusterDraw>(), 32);
        assert_eq!(size_of::<GpuClusterCullUniforms>(), 112);
        assert_eq!(size_of::<GpuClusterCullStats>(), 32);
        assert_eq!(size_of::<ClusterVertex>(), 32);

        let b = GpuClusterBounds::new(
            [1.0, 2.0, 3.0],
            4.5,
            [0.0, 1.0, 0.0],
            0.25,
            [1.1, 2.1, 3.1],
            6.5,
            0.03,
            0.12,
            1024,
            384,
            1,
            0,
        );
        assert_eq!(b.first_index(), 1024);
        assert_eq!(b.index_count(), 384);
        assert_eq!(b.lod_level(), 1);
        assert!((b.self_error() - 0.03).abs() < 1e-6);
        assert!((b.parent_error() - 0.12).abs() < 1e-6);
    }

    #[test]
    fn an_infinite_far_plane_hides_nothing_below_zero() {
        let Some((device, queue)) = request_hardware_device(false) else {
            return;
        };
        let below = Vec3::new(0.0, -8.0, -10.0);
        let cluster = GpuClusterBounds::new(below.to_array(), 0.5, [0.0, 1.0, 0.0], 1.0, below.to_array(), 0.5, 0.0, 1e30, 0, 3, 0, 0);
        let instance = GpuClusterInstance::new(Mat4::IDENTITY, [1.0; 4], 0, 1, 0, 0);
        let desc = GpuClusterDrawDesc { instance_index: 0, cluster_index: 0, base_vertex: 0, draw_flags: 0 };
        let culler = NaniteClusterCullerGpu::new(&device, &[cluster], &[instance], &[desc]).unwrap();
        let eye = Vec3::new(0.0, -7.0, 0.0);
        let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
        let params = NaniteCullParams::new(proj * look_at_rh_view(eye, below, Vec3::Y), proj, eye, 0.1, 256, 256);
        let mut enc = device.create_command_encoder(&Default::default());
        culler.encode_cull(&queue, &mut enc, &params);
        queue.submit([enc.finish()]);
        let stats = culler.stats_readback(&device, &queue).unwrap();
        assert_eq!((stats.visible_draws, stats.culled_frustum), (1, 0));
    }

    #[test]
    fn morton_clustering_preserves_100_percent_of_20k_rock_triangles() {
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let input_tris = idx.len() / 3;
        assert!(input_tris > 20_000, "expected >20k tris, got {input_tris}");

        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        assert_eq!(mesh.lod0_triangle_count() as usize, input_tris);
        assert!(mesh.lod_count >= 2, "must build multi-level LOD DAG");
        assert!(
            mesh.lod_triangle_counts[1] < mesh.lod_triangle_counts[0],
            "LOD1 must reduce LOD0 triangles ({} -> {})",
            mesh.lod_triangle_counts[0],
            mesh.lod_triangle_counts[1]
        );
        // NOTE: the complete hierarchy keeps pass-through parents for groups whose boundary-locked
        // QEM could not simplify, so LOD1 need no longer be < half of LOD0. (The old builder
        // satisfied that < half bound by silently dropping the unparented clusters.)
        let dag_stats = mesh
            .validate_cluster_dag()
            .expect("complete hierarchy after the parent fix");
        assert_eq!(
            dag_stats.roots_by_lod[..mesh.lod_count as usize - 1]
                .iter()
                .sum::<u32>(),
            0
        );

        // Verify exact 1:1 triangle preservation in LOD0 (no dropped, no duplicated triangles).
        let mut input_sorted: Vec<[u32; 3]> = idx
            .chunks_exact(3)
            .map(|c| {
                let mut t = [c[0], c[1], c[2]];
                t.sort_unstable();
                t
            })
            .collect();
        input_sorted.sort_unstable();

        let mut lod0_tris = Vec::with_capacity(input_tris);
        for c in mesh.lod0_clusters() {
            assert_eq!(c.lod_level, 0);
            assert!(c.index_count > 0 && c.index_count <= (MAX_MESHLET_TRIS * 3) as u32);
            assert!(c.unique_vertex_count <= MAX_MESHLET_VERTS as u32);
            let slice =
                &mesh.indices[c.first_index as usize..(c.first_index + c.index_count) as usize];
            for tri in slice.chunks_exact(3) {
                let mut t = [tri[0], tri[1], tri[2]];
                t.sort_unstable();
                lod0_tris.push(t);
            }
        }
        assert_eq!(lod0_tris.len(), input_tris);
        lod0_tris.sort_unstable();
        assert_eq!(
            lod0_tris, input_sorted,
            "LOD0 Morton clusters must preserve 100% of input triangles"
        );

        // Verify all clusters across all LODs enclose their triangles tightly and have valid normal cones.
        for c in &mesh.clusters {
            assert!(c.bounds_radius.is_finite() && c.bounds_radius > 0.0);
            let axis = Vec3::from_array(c.cone_axis);
            assert!((axis.length() - 1.0).abs() < 1e-4);
            assert!(c.cone_cutoff >= 0.0 && c.cone_cutoff <= 1.0);
            let center = Vec3::from_array(c.bounds_center);
            let slice =
                &mesh.indices[c.first_index as usize..(c.first_index + c.index_count) as usize];
            for &vi in slice {
                let p = Vec3::from_array(mesh.vertices[vi as usize].pos);
                assert!(
                    p.distance(center) <= c.bounds_radius + 1e-4,
                    "vertex outside cluster sphere: dist={} radius={}",
                    p.distance(center),
                    c.bounds_radius
                );
            }
        }
    }

    #[test]
    fn cluster_dag_has_roots_only_at_the_top_level_and_every_other_node_has_a_parent() {
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let (mesh, diag) = ClusterDagBuilder::try_build_with_diagnostics(
            &ClusterBuildConfig::default(),
            &pos,
            &nrm,
            &uv,
            &idx,
        )
        .expect("build rock DAG");
        let stats = mesh
            .validate_cluster_dag()
            .expect("complete, monotone hierarchy");
        println!("dag stats: {stats:?} tris: {:?} diag: {diag:?}", mesh.lod_triangle_counts);

        let top = mesh.lod_count as usize - 1;
        assert_eq!(
            stats.roots_by_lod[..top].iter().sum::<u32>(),
            0,
            "no interior root may carry ROOT_PARENT_ERROR"
        );
        assert_eq!(stats.roots_by_lod[top], mesh.lod_cluster_counts[top]);
        assert_eq!(stats.leaves_by_lod[1..].iter().sum::<u32>(), 0);
        assert_eq!(stats.edge_count + stats.root_count, stats.cluster_count);
        assert_eq!(stats.nodes_by_lod, mesh.lod_cluster_counts);
        assert_eq!(stats.parent_edges_by_lod[..top], mesh.lod_cluster_counts[..top]);
        assert!(stats.max_children_per_parent >= 2);
        assert!(stats.max_children_per_parent <= 8);
        // Every interior root would have parent_error == ROOT_PARENT_ERROR; that is impossible now.
        for c in &mesh.clusters {
            if c.parent_cluster.is_none() {
                assert_eq!(c.lod_level as usize, top);
            } else {
                assert_ne!(c.parent_error, ROOT_PARENT_ERROR);
            }
        }
    }

    #[test]
    fn hierarchical_top_down_cut_matches_flat_gpu_cull() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let dag_stats = mesh.validate_cluster_dag().expect("complete, monotone DAG");

        let placements = [(
            0usize,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -22.0)),
            [1.0; 4],
            0u32,
        )];
        let (culler, scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create NaniteClusterCullerGpu");

        let eye = Vec3::ZERO;
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -22.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 16.0 / 9.0, 0.2, 500.0);
        let mut params = NaniteCullParams::new(proj * view, proj, eye, 0.2, 1280, 720);

        for (label, flags) in [
            ("watertight LOD cut", DEFAULT_CULL_FLAGS),
            (
                "flat LOD0 baseline",
                CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE,
            ),
        ] {
            params.cull_flags = flags;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hier_matches_flat_enc"),
            });
            culler.encode_cull(&queue, &mut enc, &params);
            queue.submit(Some(enc.finish()));
            let (stats, _draws, visibles) = culler
                .readback_indirect_draws(&device, &queue)
                .expect("flat GPU cull readback");
            let hier = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)
                .expect("hierarchical traversal");

            let mut flat_indices: Vec<u32> = visibles.iter().map(|v| v.cluster_index).collect();
            flat_indices.sort_unstable();
            assert_eq!(
                flat_indices,
                hier.sorted_cluster_indices(),
                "{label}: hierarchical traversal cut must equal the flat GPU cull set"
            );
            assert_eq!(hier.selected_clusters, stats.visible_draws, "{label}");
            assert_eq!(hier.flat_total_tested, stats.total_tested as u64, "{label}");
            assert_eq!(
                hier.nodes_visited,
                hier.level_stats
                    .iter()
                    .map(|s| s.visited as u64)
                    .sum::<u64>(),
                "{label}: visited telemetry sums to nodes_visited"
            );
            assert_eq!(
                hier.flat_total_tested,
                dag_stats.cluster_count as u64 * scene.instances.len() as u64,
                "{label}"
            );
            assert!(hier.selected_clusters > 0, "{label}: cut is non-empty");
            println!(
                "{label}: selected={} tris={} visited={}/{} per_lod={:?} selected_by_lod={:?}",
                hier.selected_clusters,
                hier.selected_triangles,
                hier.nodes_visited,
                hier.flat_total_tested,
                hier.level_stats
                    .iter()
                    .map(|s| (s.lod_level, s.visited, s.selected))
                    .collect::<Vec<_>>(),
                hier.selected_by_lod(),
            );
            if flags == DEFAULT_CULL_FLAGS {
                assert!(
                    hier.nodes_visited < hier.flat_total_tested,
                    "top-down traversal must skip subtrees the flat cull tests"
                );
            }
        }
    }

    #[test]
    fn watertight_dag_cut_invariant_across_all_distances() {
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);

        let proj = perspective_rh_01(60.0, 16.0 / 9.0, 0.2, 2000.0);
        let proj_scale = 0.5 * 1080.0 * proj.y_axis.y.abs();
        let threshold_px = 1.0_f32;
        let near = 0.2_f32;

        let project_err = |center: [f32; 3], radius: f32, err_m: f32, eye: Vec3| -> f32 {
            if err_m <= 0.0 {
                return 0.0;
            }
            if err_m > 1.0e20 {
                return 1.0e20;
            }
            let dist = (eye.distance(Vec3::from_array(center)) - radius).max(near);
            (err_m * proj_scale) / dist
        };

        let lod0_count = mesh.lod_cluster_counts[0] as usize;
        for &dist in &[2.0_f32, 6.0, 15.0, 35.0, 80.0, 160.0, 320.0, 750.0, 1500.0] {
            let eye = Vec3::new(0.0, 0.0, dist);
            let mut active_flags = vec![false; mesh.clusters.len()];
            for (i, c) in mesh.clusters.iter().enumerate() {
                let self_px = project_err(c.bounds_center, c.bounds_radius, c.self_error, eye);
                let parent_px = project_err(c.parent_center, c.parent_radius, c.parent_error, eye);
                active_flags[i] = self_px < threshold_px && parent_px >= threshold_px;
            }

            // Every LOD0 leaf-to-root path must have EXACTLY ONE active cluster!
            for leaf in 0..lod0_count {
                let mut active_along_path = 0usize;
                let mut cur = Some(leaf);
                while let Some(cid) = cur {
                    if active_flags[cid] {
                        active_along_path += 1;
                    }
                    cur = mesh.clusters[cid].parent_cluster.map(|p| p as usize);
                }
                assert_eq!(
                    active_along_path, 1,
                    "watertight cut violated at dist={dist}m for leaf {leaf}: active_along_path={active_along_path}"
                );
            }
        }
    }

    fn fnv1a64_words(words: &[u32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for word in words {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    fn selection_hash(keys: &[(u32, u32)]) -> u64 {
        let mut words = Vec::with_capacity(keys.len() * 2);
        for &(instance, cluster) in keys {
            words.push(instance);
            words.push(cluster);
        }
        fnv1a64_words(&words)
    }

    fn sorted_cpu_keys(cut: &HierarchicalClusterCut) -> Vec<(u32, u32)> {
        let mut keys: Vec<(u32, u32)> = cut
            .selected
            .iter()
            .map(|v| (v.instance_index, v.cluster_index))
            .collect();
        keys.sort_unstable();
        keys
    }

    /// Build a 16:9 camera looking from `eye` at `target` for the sweep test.
    fn sweep_params(eye: Vec3, target: Vec3, near: f32, far: f32, fov: f32, err: f32, flags: u32) -> NaniteCullParams {
        let view = look_at_rh_view(eye, target, Vec3::Y);
        let proj = perspective_rh_01(fov, 16.0 / 9.0, near, far);
        let mut params = NaniteCullParams::new(proj * view, proj, eye, near, 1280, 720);
        params.pixel_error_threshold = err;
        params.cull_flags = flags;
        params
    }

    #[test]
    fn hierarchy_gpu_topology_matches_cpu_parent_child_links() {
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let topology = ClusterDagGpuTopology::from_mesh(&mesh).expect("DAG topology");
        let n = mesh.clusters.len();
        assert_eq!(topology.nodes.len(), n);
        assert_eq!(topology.nodes_by_lod, mesh.lod_cluster_counts);
        assert_eq!(
            topology.roots.len() as u32,
            mesh.cluster_dag_stats().root_count
        );
        assert_eq!(topology.child_index_count() as usize, topology.child_indices.len());
        let mut seen_as_child = vec![0u32; n];
        for (i, node) in topology.nodes.iter().enumerate() {
            match mesh.clusters[i].parent_cluster {
                Some(parent) => {
                    assert_eq!(node.parent, parent);
                    assert!(!node.is_root());
                    assert_eq!(node.flags & GpuClusterDagNode::FLAG_ROOT, 0, "not root flag");
                }
                None => {
                    assert_eq!(node.parent, u32::MAX);
                    assert!(node.is_root());
                    assert!(topology.roots.contains(&(i as u32)));
                }
            }
            let start = node.first_child as usize;
            let end = start + node.child_count as usize;
            let kids = &topology.child_indices[start..end];
            assert!(kids.windows(2).all(|w| w[0] < w[1]), "children sorted");
            for &kid in kids {
                assert_eq!(mesh.clusters[kid as usize].parent_cluster, Some(i as u32));
                assert_eq!(mesh.clusters[kid as usize].lod_level + 1, mesh.clusters[i].lod_level);
                seen_as_child[kid as usize] += 1;
            }
        }
        for (i, c) in mesh.clusters.iter().enumerate() {
            assert_eq!(
                seen_as_child[i],
                u32::from(c.parent_cluster.is_some()),
                "cluster {i} must be a child of exactly one parent"
            );
        }
        assert_eq!(topology.max_lod_level, mesh.lod_count - 1);
        assert_eq!(
            topology.max_children_per_parent,
            mesh.cluster_dag_stats().max_children_per_parent
        );
    }

    #[test]
    fn hierarchy_gpu_traversal_matches_cpu_oracle_across_a_camera_sweep() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let dag_stats = mesh.validate_cluster_dag().expect("complete DAG");
        let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
        let (flat_culler, scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create flat culler");
        let hier =
            NaniteClusterHierarchyCullerGpu::new(&device, &mesh, &scene.instances).expect("hier");

        assert_eq!(hier.lod_count(), mesh.lod_count);
        assert_eq!(hier.node_count() as usize, mesh.clusters.len());
        assert_eq!(hier.instance_count(), 1);
        assert_eq!(hier.dispatch_count(), mesh.lod_count);
        let schedule = hier.dispatch_schedule();
        assert_eq!(schedule.len() as u32, mesh.lod_count);
        assert_eq!(schedule[0].lod_level, mesh.lod_count - 1);
        assert_eq!(schedule.last().unwrap().lod_level, 0);
        assert_eq!(
            schedule.iter().map(|d| d.workgroups).sum::<u32>(),
            hier.total_workgroups_per_cull()
        );
        assert_eq!(
            hier.frontier_capacities(),
            &mesh
                .lod_cluster_counts
                .iter()
                .copied()
                .collect::<Vec<u32>>()[..]
        );
        assert_eq!(hier.root_count() as usize, dag_stats.root_count as usize);

        let mut sweep: Vec<(f32, f32, f32, f32, u32, &str)> = Vec::new();
        for dist in [3.0_f32, 5.0, 8.0, 12.0, 16.0, 22.0, 32.0, 50.0, 80.0, 140.0] {
            sweep.push((dist, 60.0, 1.0, 0.0, DEFAULT_CULL_FLAGS, "baseline sweep"));
        }
        for err in [0.5_f32, 2.0, 4.0] {
            sweep.push((22.0, 60.0, err, 0.0, DEFAULT_CULL_FLAGS, "error sweep"));
        }
        for fov in [25.0_f32, 90.0] {
            sweep.push((22.0, fov, 1.0, 0.0, DEFAULT_CULL_FLAGS, "fov sweep"));
        }
        for offset in [-2.5_f32, 2.5] {
            sweep.push((22.0, 60.0, 1.0, offset, DEFAULT_CULL_FLAGS, "off-axis sweep"));
        }
        for dist in [8.0_f32, 22.0] {
            sweep.push((
                dist,
                60.0,
                1.0,
                0.0,
                CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE,
                "LOD-disabled full-detail sweep",
            ));
        }
        sweep.push((
            22.0,
            60.0,
            1.0,
            0.0,
            CULL_FLAG_FRUSTUM | CULL_FLAG_LOD,
            "no-backface sweep",
        ));

        let mut mismatches = 0usize;
        let mut flat_mismatches = 0usize;
        let mut pruned_views = 0usize;
        let mut repeat_hash_mismatches = 0usize;
        let mut saw_lod_above_zero = false;
        let mut indirect_savings_views = 0usize;
        let static_workgroups = hier.total_workgroups_per_cull();
        assert_eq!(
            static_workgroups,
            hier.frontier_capacities()
                .iter()
                .map(|c| c.div_ceil(NANITE_CULL_WORKGROUP_SIZE))
                .sum::<u32>()
        );
        assert_eq!(
            hier.total_compute_dispatches_per_cull(),
            hier.dispatch_count() + hier.prepare_dispatch_count()
        );
        for (vi, &(dist, fov, err, offset_x, flags, label)) in sweep.iter().enumerate() {
            let eye = Vec3::new(0.0, 0.0, dist);
            let target = Vec3::new(offset_x, 0.0, 0.0);
            let radius = mesh.mesh_radius.max(1.0);
            let near = (dist - radius * 1.3).max(0.1);
            let far = dist + radius * 2.5;
            let params = sweep_params(eye, target, near, far, fov, err, flags);

            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hier_gpu_sweep_enc"),
            });
            hier.encode_cull(&queue, &mut enc, &params)
                .expect("encode hierarchy cull");
            queue.submit(Some(enc.finish()));
            let gpu = hier.readback(&device, &queue).expect("hierarchy readback");
            if let Some(validation_error) = pollster::block_on(scope.pop()) {
                panic!("wgpu validation error on view {vi}: {validation_error}");
            }
            // The indirect per-level grid must equal ceil(frontier_len / 64) (1-workgroup floor
            // for a non-empty level) and never exceed the static ceiling.
            assert_eq!(gpu.dispatched_workgroups.len(), mesh.lod_count as usize);
            let mut actual_workgroups = 0u32;
            for (level, &capacity) in hier.frontier_capacities().iter().enumerate() {
                let expected = hierarchy_indirect_workgroups(gpu.frontier_len[level], capacity);
                assert_eq!(
                    gpu.dispatched_workgroups[level], expected,
                    "view {vi} ({label}) lod {level} indirect workgroups"
                );
                assert!(
                    gpu.dispatched_workgroups[level] <= capacity.div_ceil(NANITE_CULL_WORKGROUP_SIZE),
                    "view {vi} ({label}) lod {level} indirect grid exceeds static ceiling"
                );
                actual_workgroups += gpu.dispatched_workgroups[level];
            }
            assert_eq!(gpu.total_dispatched_workgroups(), actual_workgroups);
            if actual_workgroups < static_workgroups {
                indirect_savings_views += 1;
            }

            let cpu = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)
                .expect("CPU oracle");
            let gpu_keys = gpu.sorted_selection_keys();
            let cpu_keys = sorted_cpu_keys(&cpu);
            if gpu_keys != cpu_keys {
                mismatches += 1;
                eprintln!(
                    "view {vi} ({label}) hierarchy GPU != CPU oracle: gpu {} vs cpu {}",
                    gpu_keys.len(),
                    cpu_keys.len()
                );
            }
            assert_eq!(gpu.overflow, 0, "view {vi} ({label}) overflow");
            assert_eq!(gpu.selected_count as usize, gpu.selected.len());
            assert_eq!(gpu.selected_by_lod(), cpu.selected_by_lod(), "view {vi} ({label})");
            assert_eq!(gpu.nodes_visited(), cpu.nodes_visited, "view {vi} ({label})");
            assert_eq!(gpu.selected_triangles(), cpu.selected_triangles, "view {vi} ({label})");
            for (level, gs) in gpu.level_stats.iter().enumerate() {
                let cs = &cpu.level_stats[level];
                assert_eq!(gs.visited, cs.visited, "view {vi} ({label}) lod {level} visited");
                assert_eq!(gs.visited, cs.frontier_nodes, "view {vi} ({label}) lod {level} frontier");
                assert_eq!(gs.visited, gpu.frontier_len[level], "view {vi} lod {level} frontier");
                assert_eq!(gs.frustum_culled, cs.frustum_culled, "view {vi} lod {level} frustum");
                assert_eq!(gs.backface_culled, cs.backface_culled, "view {vi} lod {level} backface");
                assert_eq!(gs.selected, cs.selected, "view {vi} lod {level} selected");
                assert_eq!(gs.descended, cs.descended, "view {vi} lod {level} descended");
                assert_eq!(
                    gs.children_enqueued, cs.children_enqueued,
                    "view {vi} lod {level} children_enqueued"
                );
                assert_eq!(gs.dead_end, 0, "view {vi} lod {level} dead ends");
                if level > 0 && gs.selected > 0 {
                    saw_lod_above_zero = true;
                }
            }
            // Full selected draw records (not just keys) must match after canonical ordering.
            let mut gpu_records = gpu.selected.clone();
            gpu_records.sort_by_key(|d| (d.instance_index, d.cluster_index));
            let mut cpu_records = cpu.selected.clone();
            cpu_records.sort_by_key(|d| (d.instance_index, d.cluster_index));
            assert_eq!(gpu_records, cpu_records, "view {vi} ({label}) draw records");
            let mut gpu_draws: Vec<(u32, u32, u32, i32, u32)> = gpu
                .draws
                .iter()
                .map(|d| (d.index_count, d.instance_count, d.first_index, d.base_vertex, d.first_instance))
                .collect();
            let mut cpu_draws: Vec<(u32, u32, u32, i32, u32)> = cpu
                .draw_args
                .iter()
                .map(|d| (d.index_count, d.instance_count, d.first_index, d.base_vertex, d.first_instance))
                .collect();
            gpu_draws.sort_unstable();
            cpu_draws.sort_unstable();
            assert_eq!(gpu_draws, cpu_draws, "view {vi} ({label}) draw args");

            if cpu.nodes_visited < cpu.flat_total_tested {
                pruned_views += 1;
            }

            // Deterministic repeat: a second GPU cull + readback on the same culler must reproduce
            // the canonical sorted-set hash.
            let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hier_gpu_sweep_repeat_enc"),
            });
            hier.encode_cull(&queue, &mut enc2, &params)
                .expect("encode hierarchy cull repeat");
            queue.submit(Some(enc2.finish()));
            let gpu2 = hier.readback(&device, &queue).expect("hierarchy readback repeat");
            let gpu2_keys = gpu2.sorted_selection_keys();
            if selection_hash(&gpu_keys) != selection_hash(&gpu2_keys)
                || selection_hash(&gpu_keys) != selection_hash(&cpu_keys)
            {
                repeat_hash_mismatches += 1;
            }

            // Flat GPU cull (existing cs_cull_clusters) is the third selection oracle.
            let mut enc3 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hier_gpu_sweep_flat_enc"),
            });
            flat_culler.encode_cull(&queue, &mut enc3, &params);
            queue.submit(Some(enc3.finish()));
            let (flat_stats, _flat_draws, flat_vis) = flat_culler
                .readback_indirect_draws(&device, &queue)
                .expect("flat cull readback");
            let mut flat_clusters: Vec<u32> = flat_vis.iter().map(|v| v.cluster_index).collect();
            flat_clusters.sort_unstable();
            let mut hier_clusters: Vec<u32> = gpu_keys.iter().map(|&(_, c)| c).collect();
            hier_clusters.sort_unstable();
            if flat_clusters != hier_clusters || flat_stats.visible_draws != gpu.selected_count {
                flat_mismatches += 1;
            }
            println!(
                "sweep[{vi}] {label} dist={dist} fov={fov} err={err} flags={flags:#x}: selected={} tris={} visited={}/{} gpu==cpu={} gpu==flat={} hash={:016x}",
                gpu.selected_count,
                gpu.selected_triangles(),
                gpu.nodes_visited(),
                cpu.flat_total_tested,
                gpu_keys == cpu_keys,
                flat_clusters == hier_clusters,
                selection_hash(&gpu_keys)
            );
        }
        assert_eq!(mismatches, 0, "GPU hierarchy selection != CPU oracle on some views");
        assert_eq!(flat_mismatches, 0, "GPU hierarchy selection != flat GPU cull");
        assert_eq!(repeat_hash_mismatches, 0, "canonical selection hash not deterministic");
        assert!(pruned_views > 0, "traversal must visit fewer nodes than flat on some views");
        assert!(saw_lod_above_zero, "sweep must select some non-LOD0 nodes");
        assert!(
            indirect_savings_views > 0,
            "indirect dispatch must shrink the grid on some views"
        );
    }

    #[test]
    fn hierarchy_gpu_traversal_handles_multiple_instances_and_instance_flags() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let placements = [
            (
                0usize,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -22.0)),
                [1.0; 4],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(11.0, 0.0, -27.0))
                    * Mat4::from_scale(Vec3::splat(1.5)),
                [1.0; 4],
                INSTANCE_FLAG_DISABLE_BACKFACE,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(-9.0, 2.0, -18.0)),
                [1.0; 4],
                INSTANCE_FLAG_FORCE_LOD0,
            ),
        ];
        let scene = pack_combined_cluster_scene(&[&mesh], &placements);
        assert_eq!(scene.instances.len(), 3);
        let hier = NaniteClusterHierarchyCullerGpu::new(&device, &mesh, &scene.instances)
            .expect("multi-instance hierarchy culler");
        assert_eq!(hier.instance_count(), 3);
        assert_eq!(
            hier.frontier_capacities(),
            &mesh
                .lod_cluster_counts
                .iter()
                .map(|n| n * 3)
                .collect::<Vec<u32>>()[..]
        );
        assert_eq!(
            hier.total_frontier_capacity(),
            mesh.total_clusters() as u32 * 3
        );

        let target = Vec3::new(0.0, 0.0, -25.0);
        let mut checked = 0usize;
        for (dist, fov, err, flags) in [
            (22.0_f32, 60.0_f32, 1.0_f32, DEFAULT_CULL_FLAGS),
            (16.0, 60.0, 1.0, DEFAULT_CULL_FLAGS),
            (34.0, 60.0, 2.0, DEFAULT_CULL_FLAGS),
            (22.0, 90.0, 4.0, DEFAULT_CULL_FLAGS),
            (22.0, 60.0, 1.0, CULL_FLAG_FRUSTUM | CULL_FLAG_BACKFACE),
        ] {
            let view_eye = Vec3::new(0.0, 0.0, dist);
            let near = 0.2f32;
            let far = 500.0f32;
            let params = sweep_params(view_eye, target, near, far, fov, err, flags);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hier_multi_instance_enc"),
            });
            hier.encode_cull(&queue, &mut enc, &params)
                .expect("encode multi-instance hierarchy cull");
            queue.submit(Some(enc.finish()));
            let gpu = hier.readback(&device, &queue).expect("multi-instance readback");
            assert_eq!(gpu.dispatched_workgroups.len(), hier.lod_count() as usize);
            for (level, &capacity) in hier.frontier_capacities().iter().enumerate() {
                assert_eq!(
                    gpu.dispatched_workgroups[level],
                    hierarchy_indirect_workgroups(gpu.frontier_len[level], capacity),
                    "multi-instance indirect workgroups at LOD {level}"
                );
            }
            let cpu = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)
                .expect("multi-instance CPU oracle");
            assert_eq!(gpu.overflow, 0);
            assert_eq!(gpu.sorted_selection_keys(), sorted_cpu_keys(&cpu));
            assert_eq!(gpu.selected_count, cpu.selected_clusters);
            assert_eq!(gpu.selected_triangles(), cpu.selected_triangles);
            for (level, gs) in gpu.level_stats.iter().enumerate() {
                let cs = &cpu.level_stats[level];
                assert_eq!(gs.visited, cs.visited);
                assert_eq!(gs.selected, cs.selected);
                assert_eq!(gs.frustum_culled, cs.frustum_culled);
                assert_eq!(gs.backface_culled, cs.backface_culled);
                assert_eq!(gs.dead_end, 0);
            }
            // Force-LOD0 instance must never select a cluster above LOD0.
            assert!(gpu
                .selected
                .iter()
                .filter(|d| d.instance_index == 2)
                .all(|d| d.lod_level == 0));
            checked += 1;
            println!(
                "multi-instance view {checked}: selected={} spread={:?}",
                gpu.selected_count,
                gpu.selected_by_lod()
            );
        }
        assert_eq!(checked, 5);

        // Hi-Z is a flat-cull-only feature and must be rejected rather than silently ignored.
        let params = {
            let mut p = sweep_params(
                Vec3::new(0.0, 0.0, 22.0),
                target,
                0.2,
                500.0,
                60.0,
                1.0,
                DEFAULT_CULL_FLAGS | CULL_FLAG_HIZ_OCCLUSION,
            );
            p.near_plane = 0.2;
            p
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hier_hiz_rejected_enc"),
        });
        let err = hier
            .encode_cull(&queue, &mut enc, &params)
            .expect_err("Hi-Z flag must be rejected by the hierarchy kernel");
        assert!(matches!(err, NaniteClusterError::InvalidInput(_)), "{err}");
    }

    /// Rasterize a Depth32Float occluder: clear to `1.0` (sky), then draw the normalised screen
    /// rectangles `[u0,u1] x [v0,v1]` at constant NDC depth `z_occ` via a depth-only pipeline.
    /// (`Queue::write_texture` cannot write Depth32Float, so tests go through a real render pass.)
    fn upload_hiz_occluder_depth(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rects: &[(f32, f32, f32, f32)],
        z_occ: f32,
    ) -> wgpu::Texture {
        const VS: &str = r#"
@vertex
fn vs_depth(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(p, 1.0);
}
"#;
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(rects.len() * 6);
        for &(u0, v0, u1, v1) in rects {
            let x0 = u0 * 2.0 - 1.0;
            let x1 = u1 * 2.0 - 1.0;
            let y0 = 1.0 - v0 * 2.0;
            let y1 = 1.0 - v1 * 2.0;
            verts.extend_from_slice(&[
                [x0, y1, z_occ],
                [x1, y1, z_occ],
                [x1, y0, z_occ],
                [x0, y1, z_occ],
                [x1, y0, z_occ],
                [x0, y0, z_occ],
            ]);
        }
        let vertex_buffer = if verts.is_empty() {
            None
        } else {
            Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hierarchy_hiz_occluder_vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hierarchy_hiz_occluder_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VS.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hierarchy_hiz_occluder_pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hierarchy_hiz_occluder_pipe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_depth"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hierarchy_hiz_depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hierarchy_hiz_occluder_enc"),
        });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hierarchy_hiz_occluder_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(vb) = &vertex_buffer {
                rp.set_pipeline(&pipeline);
                rp.set_vertex_buffer(0, vb.slice(..));
                rp.draw(0..verts.len() as u32, 0..1);
            }
        }
        queue.submit(Some(enc.finish()));
        texture
    }

    #[test]
    fn hierarchy_gpu_hiz_occluder_is_a_conservative_subset_and_reduces_work() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let placements = [(0usize, Mat4::IDENTITY, [1.0; 4], 0u32)];
        let scene = pack_combined_cluster_scene(&[&mesh], &placements);
        let hier = NaniteClusterHierarchyCullerGpu::new(&device, &mesh, &scene.instances)
            .expect("hierarchy culler");

        let params = sweep_params(
            Vec3::new(0.0, 0.0, 22.0),
            Vec3::ZERO,
            0.2,
            500.0,
            60.0,
            1.0,
            DEFAULT_CULL_FLAGS,
        );

        // Baseline: no Hi-Z (the existing path must stay untouched).
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_base_enc"),
        });
        hier.encode_cull(&queue, &mut enc, &params)
            .expect("baseline encode");
        queue.submit(Some(enc.finish()));
        let base = hier.readback(&device, &queue).expect("baseline readback");
        assert_eq!(base.hiz_tested, 0);
        assert_eq!(base.hiz_culled, 0);
        let cpu = hierarchical_cull_clusters_top_down(&mesh, &scene.instances, &params)
            .expect("CPU baseline oracle");
        let base_keys = base.sorted_selection_keys();
        assert_eq!(base_keys, sorted_cpu_keys(&cpu));

        let aspect = params.viewport_width as f32 / params.viewport_height as f32;
        let _ = aspect;
        let (dw, dh) = (1024u32, 576u32);
        let z_occ = 0.98f32; // in front of the whole rock at near=0.2, far=500

        // 1. Left-60% occluder: must cull some roots/subtrees, keep the right side, never invent
        // a selected node that the baseline cut did not contain.
        let depth_tex =
            upload_hiz_occluder_depth(&device, &queue, dw, dh, &[(0.0, 0.0, 0.6, 1.0)], z_occ);
        let depth_view = depth_tex.create_view(&Default::default());
        let hiz = NaniteHiZPyramid::new(&device, dw, dh);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_build_enc"),
        });
        hiz.encode_build(&device, &mut enc, &depth_view);
        queue.submit(Some(enc.finish()));
        let cpu_hiz_pyramid = hiz
            .readback_cpu_pyramid(&device, &queue)
            .expect("CPU pyramid readback");
        assert_eq!(cpu_hiz_pyramid.mip_count(), hiz.mip_count());

        let mut hiz_params = params;
        hiz_params.cull_flags |= CULL_FLAG_HIZ_OCCLUSION;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_cull_enc"),
        });
        hier.encode_cull_with_hiz(
            &device,
            &queue,
            &mut enc,
            &hiz_params,
            &hiz,
            params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )
        .expect("encode Hi-Z cull");
        queue.submit(Some(enc.finish()));
        let hi = hier.readback(&device, &queue).expect("Hi-Z readback");
        if let Some(validation_error) = pollster::block_on(scope.pop()) {
            panic!("wgpu validation error during Hi-Z cull: {validation_error}");
        }

        let hi_keys = hi.sorted_selection_keys();
        let baseline_set: std::collections::HashSet<(u32, u32)> =
            base_keys.iter().copied().collect();
        assert!(
            hi_keys.iter().all(|k| baseline_set.contains(k)),
            "Hi-Z selection invented a node absent from the no-Hi-Z cut"
        );
        assert!(hi.hiz_tested > 0, "Hi-Z must test nodes when enabled");
        assert!(hi.hiz_culled > 0, "left-60% occluder must reject some nodes");
        assert_eq!(hi.hiz_culled, hi.hiz_culled_by_lod_total() as u32);
        assert!(hi.overflow == 0, "Hi-Z cull overflow");
        assert!(
            hi.nodes_visited() < base.nodes_visited(),
            "Hi-Z must prune traversal work: hi {} vs base {}",
            hi.nodes_visited(),
            base.nodes_visited()
        );
        assert!(hi.selected_count < base.selected_count);
        assert!(hi.selected_triangles() < base.selected_triangles());
        // The 408-cluster test mesh is below one workgroup per level at these frontiers, so its
        // dispatched-workgroup count does not change even though visited nodes and the cut do
        // (the 1M-DAG proof example shows the workgroup reduction).
        println!(
            "hierarchy Hi-Z workgroups: base {:?} -> hi {:?}",
            base.dispatched_workgroups, hi.dispatched_workgroups
        );

        // The surviving cut still has no ancestor/descendant overlap.
        let hi_cluster_set: std::collections::HashSet<u32> =
            hi_keys.iter().map(|&(_, c)| c).collect();
        let mut overlaps = 0usize;
        for &(_, cid) in &hi_keys {
            let mut cur = mesh.clusters[cid as usize].parent_cluster;
            while let Some(parent) = cur {
                if hi_cluster_set.contains(&parent) {
                    overlaps += 1;
                    break;
                }
                cur = mesh.clusters[parent as usize].parent_cluster;
            }
        }
        assert_eq!(overlaps, 0);

        // Exact CPU mirror of the same conservative Hi-Z predicate must reproduce the GPU cut,
        // the visited work and the per-level Hi-Z counts.
        let cpu_hi = hierarchical_cull_clusters_top_down_hiz(
            &mesh,
            &scene.instances,
            &hiz_params,
            &cpu_hiz_pyramid,
            &params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )
        .expect("CPU Hi-Z oracle");
        assert_eq!(hi_keys, sorted_cpu_keys(&cpu_hi));
        assert_eq!(hi.selected_count, cpu_hi.selected_clusters);
        assert_eq!(hi.nodes_visited(), cpu_hi.nodes_visited);
        for (level, gs) in hi.level_stats.iter().enumerate() {
            let cs = &cpu_hi.level_stats[level];
            assert_eq!(gs.hiz_culled, cs.hiz_culled, "Hi-Z culled mismatch at LOD {level}");
            assert_eq!(gs.visited, cs.visited, "Hi-Z visited mismatch at LOD {level}");
            assert_eq!(gs.selected, cs.selected, "Hi-Z selected mismatch at LOD {level}");
            assert_eq!(gs.dead_end, 0, "Hi-Z dead end at LOD {level}");
        }

        // Deterministic repeat of the same Hi-Z GPU cull.
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_cull_repeat_enc"),
        });
        hier.encode_cull_with_hiz(
            &device,
            &queue,
            &mut enc,
            &hiz_params,
            &hiz,
            params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )
        .expect("encode Hi-Z cull repeat");
        queue.submit(Some(enc.finish()));
        let hi2 = hier.readback(&device, &queue).expect("Hi-Z repeat readback");
        assert_eq!(hi2.sorted_selection_keys(), hi_keys);
        assert_eq!(hi2.hiz_culled, hi.hiz_culled);
        assert_eq!(hi2.hiz_tested, hi.hiz_tested);

        // 2. Full-screen occluder at the same depth removes the whole cut at the top LOD
        // (all roots are rejected -> no lower-level work at all).
        let depth_tex_full = upload_hiz_occluder_depth(
            &device,
            &queue,
            dw,
            dh,
            &[(0.0, 0.0, 1.0, 1.0)],
            z_occ,
        );
        let full_view = depth_tex_full.create_view(&Default::default());
        let hiz_full = NaniteHiZPyramid::new(&device, dw, dh);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_full_build_enc"),
        });
        hiz_full.encode_build(&device, &mut enc, &full_view);
        queue.submit(Some(enc.finish()));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_full_cull_enc"),
        });
        hier.encode_cull_with_hiz(
            &device,
            &queue,
            &mut enc,
            &hiz_params,
            &hiz_full,
            params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )
        .expect("encode full-screen Hi-Z cull");
        queue.submit(Some(enc.finish()));
        let full = hier.readback(&device, &queue).expect("full occluder readback");
        assert_eq!(full.selected_count, 0);
        assert_eq!(full.hiz_culled, hier.root_count());
        assert_eq!(full.nodes_visited(), u64::from(hier.root_count()));
        assert!(full.level_stats[..(hier.lod_count() as usize - 1)]
            .iter()
            .all(|s| s.visited == 0));

        // 3. All-far (1.0) depth pyramid: no Hi-Z rejection and the selection equals baseline.
        let depth_tex_sky = upload_hiz_occluder_depth(&device, &queue, dw, dh, &[], 1.0);
        let sky_view = depth_tex_sky.create_view(&Default::default());
        let hiz_sky = NaniteHiZPyramid::new(&device, dw, dh);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_sky_build_enc"),
        });
        hiz_sky.encode_build(&device, &mut enc, &sky_view);
        queue.submit(Some(enc.finish()));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_sky_cull_enc"),
        });
        hier.encode_cull_with_hiz(
            &device,
            &queue,
            &mut enc,
            &hiz_params,
            &hiz_sky,
            params.view_proj,
            DEFAULT_HIZ_DEPTH_BIAS,
        )
        .expect("encode sky Hi-Z cull");
        queue.submit(Some(enc.finish()));
        let sky = hier.readback(&device, &queue).expect("sky readback");
        assert_eq!(sky.sorted_selection_keys(), base_keys);
        assert_eq!(sky.hiz_culled, 0);
        assert_eq!(sky.selected_count, base.selected_count);
        assert_eq!(sky.nodes_visited(), base.nodes_visited());
        assert_eq!(
            sky.level_stats.iter().map(|s| s.visited).collect::<Vec<_>>(),
            base.level_stats.iter().map(|s| s.visited).collect::<Vec<_>>()
        );

        println!(
            "hierarchy Hi-Z: base selected={} tris={} visited={} wg={} -> hi selected={} tris={} visited={} wg={} (tested={} culled={} skipped={})",
            base.selected_count,
            base.selected_triangles(),
            base.nodes_visited(),
            base.total_dispatched_workgroups(),
            hi.selected_count,
            hi.selected_triangles(),
            hi.nodes_visited(),
            hi.total_dispatched_workgroups(),
            hi.hiz_tested,
            hi.hiz_culled,
            hi.hiz_skipped,
        );
    }

    #[test]
    fn live_metal_wgsl_compiles_and_culls_behind_backface_and_lod() {
        let Some((device, queue)) = request_hardware_device(true) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let total_mesh_clusters = mesh.total_clusters();

        // Instance 0: directly in front of camera at z = -22m
        // Instance 1: strictly behind camera at z = +25m
        let placements = [
            (
                0usize,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -22.0)),
                [1.0; 4],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(0.0, 0.0, 25.0)),
                [1.0; 4],
                0u32,
            ),
        ];
        let (culler, scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create NaniteClusterCullerGpu");

        let eye = Vec3::new(0.0, 0.0, 0.0);
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -22.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 16.0 / 9.0, 0.2, 500.0);
        let params = NaniteCullParams::new(proj * view, proj, eye, 0.2, 1280, 720);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_cull_enc"),
        });
        culler.encode_cull(&queue, &mut enc, &params);
        queue.submit(Some(enc.finish()));
        let (stats, draws, visibles) = culler
            .readback_indirect_draws(&device, &queue)
            .expect("readback indirect draws");
        let val_err = pollster::block_on(scope.pop());
        assert!(val_err.is_none(), "Metal validation error: {val_err:?}");

        let expected_tested = (total_mesh_clusters * 2) as u32;
        assert_eq!(stats.total_tested, expected_tested);
        assert_eq!(
            stats.visible_draws + stats.culled_frustum + stats.culled_backface + stats.culled_lod,
            stats.total_tested
        );
        assert!(
            stats.culled_frustum >= total_mesh_clusters as u32,
            "behind-camera instance must be 100% frustum-culled ({} < {})",
            stats.culled_frustum,
            total_mesh_clusters
        );
        assert!(
            stats.culled_backface > 0,
            "closed rock must cull backfacing clusters via normal cone"
        );
        assert!(
            stats.visible_draws > 0 && stats.visible_draws * 2 < stats.total_tested,
            "expected >50% culled across scene, got visible={}/{}",
            stats.visible_draws,
            stats.total_tested
        );

        // Verify every indirect draw arg has valid index ranges and zero draws from behind-camera instance 1.
        assert_eq!(draws.len(), stats.visible_draws as usize);
        assert_eq!(visibles.len(), stats.visible_draws as usize);
        for (draw, vis) in draws.iter().zip(&visibles) {
            assert_eq!(draw.instance_count, 1);
            assert!(draw.index_count > 0 && draw.index_count <= (MAX_MESHLET_TRIS * 3) as u32);
            assert_eq!(draw.index_count % 3, 0);
            assert!((draw.first_index as usize + draw.index_count as usize) <= scene.indices.len());
            assert_eq!(
                vis.instance_index, 0,
                "behind-camera instance 1 leaked through!"
            );
            if culler.supports_indirect_first_instance() {
                assert_eq!(draw.first_instance, 0);
            }
        }

        // Now move Instance 0 far away (z = -360m) and verify LOD selection shifts to coarser LOD!
        let far_instances = [
            GpuClusterInstance::new(
                Mat4::from_translation(Vec3::new(0.0, 0.0, -360.0)),
                [1.0; 4],
                0,
                total_mesh_clusters as u32,
                0,
                0,
            ),
            GpuClusterInstance::new(
                Mat4::from_translation(Vec3::new(0.0, 0.0, 25.0)),
                [1.0; 4],
                0,
                total_mesh_clusters as u32,
                1,
                0,
            ),
        ];
        culler
            .update_instances(&queue, &far_instances)
            .expect("update instances");

        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_cull_far_enc"),
        });
        culler.encode_cull(&queue, &mut enc2, &params);
        queue.submit(Some(enc2.finish()));
        let (far_stats, _, _) = culler
            .readback_indirect_draws(&device, &queue)
            .expect("readback far indirect draws");

        assert!(far_stats.visible_draws > 0);
        assert!(
            far_stats.lod1_drawn + far_stats.lod2_plus_drawn > 0,
            "distant rock at 360m must select coarser LOD1/LOD2 clusters (stats={far_stats:?})"
        );
        assert!(
            far_stats.lod0_drawn < stats.lod0_drawn,
            "distant rock must draw far fewer LOD0 clusters ({} vs {})",
            far_stats.lod0_drawn,
            stats.lod0_drawn
        );
    }

    #[test]
    fn live_metal_normal_cone_and_nonuniform_scale_culling_accuracy() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);

        // Single closed rock centered cleanly in frustum with non-uniform scale (2.2, 0.6, 1.4),
        // LOD forced to LOD0 to measure pure normal-cone backface rejection ratio.
        let model = Mat4::from_scale_rotation_translation(
            Vec3::new(2.2, 0.6, 1.4),
            bevy_math::Quat::from_rotation_y(0.55),
            Vec3::new(0.0, 0.0, -30.0),
        );
        let placements = [(0usize, model, [1.0; 4], INSTANCE_FLAG_FORCE_LOD0)];
        let (culler, _scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create culler");

        let eye = Vec3::ZERO;
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -30.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 16.0 / 9.0, 0.2, 500.0);
        let params = NaniteCullParams::new(proj * view, proj, eye, 0.2, 1280, 720);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_nonuniform_cull"),
        });
        culler.encode_cull(&queue, &mut enc, &params);
        queue.submit(Some(enc.finish()));
        let stats = culler
            .stats_readback(&device, &queue)
            .expect("readback stats");

        let lod0_total = mesh.lod_cluster_counts[0];
        let backface_ratio = stats.culled_backface as f32 / lod0_total as f32;
        assert!(
            backface_ratio > 0.25,
            "closed rock normal-cone culling should reject >25% backfacing LOD0 clusters, got {:.1}% ({}/{})",
            backface_ratio * 100.0,
            stats.culled_backface,
            lod0_total
        );
        assert!(
            stats.visible_draws > 0 && stats.visible_draws < lod0_total,
            "front-facing clusters must survive while back-facing clusters are culled"
        );
    }

    #[test]
    fn live_metal_render_pass_indirect_draw_renders_rock_pixels() {
        let Some((device, queue)) = request_hardware_device(true) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        let (pos, nrm, uv, idx) = make_rock_mesh_20k(5.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let (vb, ib) = mesh.upload_geometry_buffers(&device, "test_rock");

        let placements = [
            (
                0usize,
                Mat4::from_translation(Vec3::new(-4.0, 0.0, -24.0)),
                [0.8, 0.7, 0.6, 1.0],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(5.0, 0.0, -28.0)),
                [0.6, 0.7, 0.8, 1.0],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(0.0, 0.0, 30.0)),
                [1.0, 1.0, 1.0, 1.0],
                0u32,
            ),
        ];
        let (culler, _scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create culler");

        let eye = Vec3::new(0.0, 1.5, 0.0);
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -25.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 1.0, 0.2, 500.0);
        let view_proj = proj * view;

        let render_wgsl = r#"
struct FrameU {
    view_proj: mat4x4<f32>,
};
struct GpuClusterInstance {
    model: mat4x4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};
@group(0) @binding(0) var<uniform> u_frame: FrameU;
@group(0) @binding(1) var<storage, read> instances: array<GpuClusterInstance>;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) inst_idx: u32,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) nrm: vec3<f32>,
    @location(1) tint: vec3<f32>,
};
@vertex
fn vs_main(v: VIn) -> VOut {
    let inst = instances[v.inst_idx];
    let wp = (inst.model * vec4<f32>(v.pos, 1.0)).xyz;
    let wn = normalize((inst.model * vec4<f32>(v.normal, 0.0)).xyz);
    return VOut(u_frame.view_proj * vec4<f32>(wp, 1.0), wn, inst.tint_flags.rgb);
}
@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let ndotl = max(dot(normalize(in.nrm), normalize(vec3<f32>(0.3, 0.8, 0.5))), 0.15);
    return vec4<f32>(in.tint * ndotl, 1.0);
}
"#;

        let (w, h) = (128u32, 128u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_test_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_test_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_test_frame_u"),
            contents: bytemuck::bytes_of(&view_proj.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_test_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_test_render_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: culler.instances_buffer().as_entire_binding(),
                },
            ],
        });
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_test_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(render_wgsl.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_test_render_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nanite_test_render_pipe"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_main"),
                buffers: &[Some(ClusterVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let mut params = NaniteCullParams::new(view_proj, proj, eye, 0.2, w, h);
        if !culler.supports_indirect_first_instance() {
            params.cull_flags |= CULL_FLAG_ZERO_FIRST_INSTANCE;
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_test_render_enc"),
        });
        culler.encode_cull(&queue, &mut enc, &params);
        {
            let color_view = color_tex.create_view(&Default::default());
            let depth_view = depth_tex.create_view(&Default::default());
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nanite_test_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&pipe);
            rp.set_bind_group(0, &bg, &[]);
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            culler.encode_render_indirect_draws(&mut rp, None);
        }

        let row_bytes = (w * 4).div_ceil(256) * 256;
        let img_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_test_img_staging"),
            size: (row_bytes * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            color_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &img_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let val_err = pollster::block_on(scope.pop());
        assert!(
            val_err.is_none(),
            "Metal indirect render validation error: {val_err:?}"
        );

        let img_bytes = read_mapped_bytes(&device, &img_staging, (row_bytes * h) as usize)
            .expect("read rendered image");
        let mut lit_pixels = 0usize;
        for y in 0..h as usize {
            let row = &img_bytes[y * row_bytes as usize..y * row_bytes as usize + (w as usize) * 4];
            for px in row.chunks_exact(4) {
                if px[0] > 8 || px[1] > 8 || px[2] > 8 {
                    lit_pixels += 1;
                }
            }
        }
        assert!(
            lit_pixels > 500,
            "expected >500 shaded rock pixels from GPU indirect draw pass, got {lit_pixels}"
        );
    }

    /// Parse a real FluidFlux `.fpm` (`FPUE5MSH`) static mesh if present on disk.
    fn try_load_real_fpm(
        rel_path: &str,
    ) -> Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel_path);
        let bytes = std::fs::read(&path).ok()?;
        if bytes.len() < 20 || &bytes[0..8] != b"FPUE5MSH" {
            return None;
        }
        let u32_at =
            |off: usize| -> u32 { u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) };
        let f32_at =
            |off: usize| -> f32 { f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) };
        let nv = u32_at(8) as usize;
        let ni = u32_at(12) as usize;
        let np = u32_at(16) as usize;
        let v_off = 20 + np * 12;
        let i_off = v_off + nv * 32;
        if bytes.len() < i_off + ni * 4 {
            return None;
        }
        let mut positions = Vec::with_capacity(nv);
        let mut normals = Vec::with_capacity(nv);
        let mut uvs = Vec::with_capacity(nv);
        for k in 0..nv {
            let base = v_off + k * 32;
            positions.push([
                f32_at(base + 4) * 0.01,
                f32_at(base + 8) * 0.01,
                -f32_at(base) * 0.01,
            ]);
            normals.push([f32_at(base + 16), f32_at(base + 20), -f32_at(base + 12)]);
            uvs.push([f32_at(base + 24), f32_at(base + 28)]);
        }
        let mut indices = Vec::with_capacity(ni);
        for k in 0..ni {
            indices.push(u32_at(i_off + k * 4));
        }
        Some((positions, normals, uvs, indices))
    }

    #[test]
    fn flat_shaded_unshared_mesh_builds_multi_level_lod_dag() {
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(4.0);
        // Explode every triangle into unshared vertices (flat-shaded soup).
        let mut flat_pos = Vec::with_capacity(idx.len());
        let mut flat_nrm = Vec::with_capacity(idx.len());
        let mut flat_uv = Vec::with_capacity(idx.len());
        let mut flat_idx = Vec::with_capacity(idx.len());
        for (i, &vi) in idx.iter().enumerate() {
            flat_pos.push(pos[vi as usize]);
            flat_nrm.push(nrm[vi as usize]);
            flat_uv.push(uv[vi as usize]);
            flat_idx.push(i as u32);
        }
        let mesh = ClusterDagBuilder::build(&flat_pos, &flat_nrm, &flat_uv, &flat_idx);
        assert_eq!(mesh.lod0_triangle_count() as usize, idx.len() / 3);
        assert!(
            mesh.lod_count >= 2,
            "flat-shaded unshared mesh must still produce LOD1+ via interior weld"
        );
        // NOTE: matches line 7177 — complete hierarchy retains pass-through parents for groups
        // whose boundary-locked QEM could not simplify, so LOD1 need not be < half of LOD0.
        assert!(
            mesh.lod_triangle_counts[1] < mesh.lod0_triangle_count(),
            "LOD1 must reduce LOD0 triangles ({} -> {})",
            mesh.lod0_triangle_count(),
            mesh.lod_triangle_counts[1]
        );
    }

    #[test]
    fn live_metal_1_23m_triangle_fluidflux_cliff_scale_cull_and_indirect_render() {
        let Some((device, queue)) = request_hardware_device(true) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        // Use real FluidFlux 132.fpm + 454.fpm if present on disk, otherwise 20.4k rock mesh.
        let t_build = std::time::Instant::now();
        let (pos, nrm, uv, idx, source_name) = if let Some((p, n, u, i)) =
            try_load_real_fpm("port_mounts/port-archives/fluid-flux/scene/meshes/454.fpm")
        {
            (p, n, u, i, "real 454.fpm cliff")
        } else if let Some((p, n, u, i)) =
            try_load_real_fpm("port_mounts/port-archives/fluid-flux/scene/meshes/132.fpm")
        {
            (p, n, u, i, "real 132.fpm GroundRevealRock001")
        } else {
            let (p, n, u, i) = make_rock_mesh_20k(5.0);
            (p, n, u, i, "synthetic 20.4k rock")
        };
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
        let build_ms = t_build.elapsed().as_secs_f64() * 1_000.0;

        let tris_per_inst = mesh.lod0_triangle_count() as usize;
        // Scale instance count to hit ~1.23M LOD0 triangles (matching FluidFlux v2 Waterfall scene).
        let inst_count = (1_235_058usize / tris_per_inst.max(1)).max(1);
        let total_scene_tris = tris_per_inst * inst_count;

        let mut placements = Vec::with_capacity(inst_count);
        for i in 0..inst_count {
            let angle = (i as f32) * 0.618_034 * std::f32::consts::TAU;
            let ring = 18.0 + ((i % 7) as f32) * 28.0;
            let x = angle.cos() * ring;
            let z = angle.sin() * ring - 50.0;
            let y = ((i % 5) as f32 - 2.0) * 3.0;
            placements.push((
                0usize,
                Mat4::from_translation(Vec3::new(x, y, z)),
                [0.85, 0.85, 0.84, 1.0],
                0u32,
            ));
        }

        let (culler, scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("build 1.23M-tri GPU culler");
        let (vb, ib) = mesh.upload_geometry_buffers(&device, "bench_rock");

        let eye = Vec3::new(0.0, 12.0, 20.0);
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -60.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 16.0 / 9.0, 0.25, 1000.0);
        let view_proj = proj * view;
        let mut params = NaniteCullParams::new(view_proj, proj, eye, 0.25, 1280, 720);
        if !culler.supports_indirect_first_instance() {
            params.cull_flags |= CULL_FLAG_ZERO_FIRST_INSTANCE;
        }

        // Single-draw vertex-pulling pipeline using `single_draw_indirect_buffer` (1 draw call!).
        let pull_wgsl = r#"
struct FrameU {
    view_proj: mat4x4<f32>,
};
struct ClusterVertex {
    pos: vec3<f32>,
    nx: f32,
    ny: f32,
    nz: f32,
    u: f32,
    v: f32,
};
struct GpuClusterInstance {
    model: mat4x4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};
struct GpuVisibleClusterDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
};
@group(0) @binding(0) var<uniform> u_frame: FrameU;
@group(0) @binding(1) var<storage, read> vertices: array<ClusterVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<GpuClusterInstance>;
@group(0) @binding(4) var<storage, read> visible_draws: array<GpuVisibleClusterDraw>;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wn: vec3<f32>,
};
@vertex
fn vs_pull(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
    let draw = visible_draws[iid];
    if (vid >= draw.index_count) {
        return VOut(vec4<f32>(0.0, 0.0, -2.0, 1.0), vec3<f32>(0.0, 1.0, 0.0));
    }
    let idx = indices[draw.first_index + vid];
    let v = vertices[u32(i32(idx) + draw.base_vertex)];
    let inst = instances[draw.instance_index];
    let wp = (inst.model * vec4<f32>(v.pos, 1.0)).xyz;
    let wn = normalize((inst.model * vec4<f32>(v.nx, v.ny, v.nz, 0.0)).xyz);
    return VOut(u_frame.view_proj * vec4<f32>(wp, 1.0), wn);
}
@fragment
fn fs_pull(in: VOut) -> @location(0) vec4<f32> {
    let d = max(dot(normalize(in.wn), normalize(vec3<f32>(0.4, 0.8, 0.4))), 0.12);
    return vec4<f32>(vec3<f32>(d), 1.0);
}
"#;

        let (w, h) = (1280u32, 720u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_bench_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nanite_bench_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_bench_frame"),
            contents: bytemuck::bytes_of(&view_proj.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_bench_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_bench_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ib.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: culler.instances_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: culler.visible_draws_buffer().as_entire_binding(),
                },
            ],
        });
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_bench_pull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(pull_wgsl.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_bench_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nanite_bench_pipe"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_pull"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_pull"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let color_view = color_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());

        // Warm up shader & measure steady-state GPU cull + 1-draw 1280x720 indirect render
        let mut stats = GpuClusterCullStats::default();
        let mut frame_ms_samples = Vec::new();
        for iter in 0..4 {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nanite_bench_enc"),
            });
            culler.encode_cull(&queue, &mut enc, &params);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("nanite_bench_rp"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&pipe);
                rp.set_bind_group(0, &bg, &[]);
                rp.draw_indirect(culler.single_draw_indirect_buffer(), 0);
            }
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let dt = t0.elapsed().as_secs_f64() * 1_000.0;
            if iter > 0 {
                frame_ms_samples.push(dt);
            }
            if iter == 3 {
                stats = culler
                    .stats_readback(&device, &queue)
                    .expect("bench stats readback");
            }
        }
        let avg_ms = frame_ms_samples.iter().sum::<f64>() / frame_ms_samples.len() as f64;
        println!(
            "[Metal Nanite DAG Benchmark] source={source_name} tris/inst={tris_per_inst} insts={inst_count} total_tris={total_scene_tris} lods={:?} lod_tris={:?} dag_build={build_ms:.1}ms | visible_clusters={}/{} (frustum_culled={} backface_culled={} lod_culled={} lod0={} lod1={} lod2+={}) | cull+1draw_1280x720={avg_ms:.2}ms (scene_descs={})",
            mesh.lod_cluster_counts,
            mesh.lod_triangle_counts,
            stats.visible_draws,
            stats.total_tested,
            stats.culled_frustum,
            stats.culled_backface,
            stats.culled_lod,
            stats.lod0_drawn,
            stats.lod1_drawn,
            stats.lod2_plus_drawn,
            scene.draw_descs.len()
        );
        assert!(mesh.lod_count >= 2);
        assert!(stats.visible_draws > 0);
        assert!(stats.visible_draws * 2 < stats.total_tested);
    }

    #[test]
    fn live_metal_hiz_pyramid_and_occlusion_culling() {
        let Some((device, queue)) = request_hardware_device(false) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        // 1. Build rock cluster DAG (20.4k tris) and place 3 instances:
        //    - Instance 0: foreground visible rock in front of wall (z = -7m)
        //    - Instance 1: fully occluded rock strictly behind foreground wall (z = -28m)
        //    - Instance 2: unoccluded rock to the right of wall against open sky (x = +11m, z = -28m)
        let (pos, nrm, uv, idx) = make_rock_mesh_20k(2.0);
        let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);

        let placements = [
            (
                0usize,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.75),
                    bevy_math::Quat::IDENTITY,
                    Vec3::new(-1.0, 0.0, -7.0),
                ),
                [1.0; 4],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(-2.0, 0.0, -28.0)),
                [1.0; 4],
                0u32,
            ),
            (
                0usize,
                Mat4::from_translation(Vec3::new(11.0, 0.0, -28.0)),
                [1.0; 4],
                0u32,
            ),
        ];
        let (mut culler, _scene) =
            NaniteClusterCullerGpu::from_clustered_meshes(&device, &[&mesh], &placements)
                .expect("create culler for Hi-Z test");

        let (w, h) = (256u32, 256u32);
        let eye = Vec3::ZERO;
        let view = look_at_rh_view(eye, Vec3::new(0.0, 0.0, -28.0), Vec3::Y);
        let proj = perspective_rh_01(60.0, 1.0, 0.2, 500.0);
        let view_proj = proj * view;

        // 2. Render an opaque foreground occluder wall at z = -12m spanning x in [-6.5, +4.0], y in [-6.0, +6.0]
        //    so coarse Hi-Z mip texels covering instance 1 (x=-2, z=-28, r=2) stay strictly inside the wall
        //    while instance 2 (x=+11, z=-28) remains completely unobstructed against sky!
        let wall_verts: [[f32; 3]; 6] = [
            [-6.5, -6.0, -12.0],
            [4.0, -6.0, -12.0],
            [4.0, 6.0, -12.0],
            [-6.5, -6.0, -12.0],
            [4.0, 6.0, -12.0],
            [-6.5, 6.0, -12.0],
        ];
        let wall_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hiz_test_wall_vb"),
            contents: bytemuck::cast_slice(&wall_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hiz_test_vp"),
            contents: bytemuck::bytes_of(&view_proj.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let wall_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hiz_wall_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let wall_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hiz_wall_bg"),
            layout: &wall_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: vp_buf.as_entire_binding(),
            }],
        });
        let wall_wgsl = r#"
@group(0) @binding(0) var<uniform> vp: mat4x4<f32>;
@vertex
fn vs_wall(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vp * vec4<f32>(p, 1.0);
}
"#;
        let wall_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hiz_wall_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wall_wgsl.into()),
        });
        let wall_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hiz_wall_pl"),
            bind_group_layouts: &[Some(&wall_bgl)],
            immediate_size: 0,
        });
        let wall_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hiz_wall_pipe"),
            layout: Some(&wall_pl),
            vertex: wgpu::VertexState {
                module: &wall_sm,
                entry_point: Some("vs_wall"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz_test_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let mut hiz = NaniteHiZPyramid::new(&device, w, h);
        assert_eq!(hiz.width(), 256);
        assert_eq!(hiz.height(), 256);
        assert_eq!(hiz.mip_count(), 9);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hiz_render_wall_and_build"),
            });
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("hiz_wall_rp"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&wall_pipe);
                rp.set_bind_group(0, &wall_bg, &[]);
                rp.set_vertex_buffer(0, wall_vb.slice(..));
                rp.draw(0..6, 0..1);
            }
            hiz.encode_build(&device, &mut enc, &depth_view);
            queue.submit(Some(enc.finish()));
        }

        // 3. Verify Hi-Z mip chain contents
        let (m0_w, m0_h, m0) = hiz
            .readback_mip(&device, &queue, 0)
            .expect("readback mip 0");
        assert_eq!((m0_w, m0_h), (256, 256));
        let center_z = m0[(128 * 256 + 112) as usize];
        let corner_sky_z = m0[0];
        assert!(
            center_z > 0.97 && center_z < 0.99,
            "wall at z=-12m should produce NDC depth ~0.9837 in mip 0, got {center_z}"
        );
        assert!(
            (corner_sky_z - 1.0).abs() < 1e-5,
            "uncovered sky corner in mip 0 must be 1.0, got {corner_sky_z}"
        );
        let (top_w, top_h, top_mip) = hiz
            .readback_mip(&device, &queue, hiz.mip_count() - 1)
            .expect("readback top mip");
        assert_eq!((top_w, top_h), (1, 1));
        assert!(
            (top_mip[0] - 1.0).abs() < 1e-5,
            "1x1 root max-depth mip must be 1.0 when any sky is visible, got {}",
            top_mip[0]
        );

        // 4. Baseline cull WITHOUT Hi-Z: all 3 instances must be visible
        let params = NaniteCullParams::new(view_proj, proj, eye, 0.2, w, h);
        let mut enc_no_hiz = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_test_baseline_cull"),
        });
        culler.encode_cull(&queue, &mut enc_no_hiz, &params);
        queue.submit(Some(enc_no_hiz.finish()));
        let (base_stats, _, base_vis) = culler
            .readback_indirect_draws(&device, &queue)
            .expect("readback baseline");

        let count_inst = |vis: &[GpuVisibleClusterDraw], id: u32| -> usize {
            vis.iter().filter(|v| v.instance_index == id).count()
        };
        let base_inst0 = count_inst(&base_vis, 0);
        let base_inst1 = count_inst(&base_vis, 1);
        let base_inst2 = count_inst(&base_vis, 2);
        assert!(
            base_inst0 > 0,
            "baseline foreground instance 0 must be visible"
        );
        assert!(
            base_inst1 > 0,
            "baseline behind-wall instance 1 must be visible before Hi-Z"
        );
        assert!(base_inst2 > 0, "baseline side instance 2 must be visible");

        // 5. Cull WITH Hi-Z (`encode_cull_with_hiz`): instance 1 must be 100% culled while 0 & 2 pass!
        let mut enc_hiz = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_test_occluded_cull"),
        });
        culler.encode_cull_with_hiz(&device, &queue, &mut enc_hiz, &params, &hiz, None);
        queue.submit(Some(enc_hiz.finish()));
        let (hiz_cull_stats, _, hiz_vis) = culler
            .readback_indirect_draws(&device, &queue)
            .expect("readback hiz draws");
        let hiz_only_stats = culler
            .hiz_stats_readback(&device, &queue)
            .expect("readback hiz stats");

        let hiz_inst0 = count_inst(&hiz_vis, 0);
        let hiz_inst1 = count_inst(&hiz_vis, 1);
        let hiz_inst2 = count_inst(&hiz_vis, 2);

        assert_eq!(
            hiz_inst0, base_inst0,
            "foreground instance 0 in front of wall must have ZERO false Hi-Z culling ({hiz_inst0} vs {base_inst0})"
        );
        assert_eq!(
            hiz_inst1, 0,
            "instance 1 strictly behind foreground wall must be 100% culled by Hi-Z (got {hiz_inst1} survivors)"
        );
        assert_eq!(
            hiz_inst2, base_inst2,
            "unoccluded side instance 2 must survive Hi-Z untouched ({hiz_inst2} vs {base_inst2})"
        );
        assert_eq!(hiz_only_stats.culled_hiz as usize, base_inst1);
        assert_eq!(
            hiz_cull_stats.visible_draws
                + hiz_cull_stats.culled_frustum
                + hiz_cull_stats.culled_backface
                + hiz_cull_stats.culled_lod
                + hiz_only_stats.culled_hiz,
            hiz_cull_stats.total_tested
        );

        // 6. Verify zero-allocation bound Hi-Z path (`bind_hiz` + `encode_cull_bound_hiz`) matches identically
        culler.bind_hiz(&device, &hiz);
        let mut enc_bound = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_test_bound_cull"),
        });
        culler.encode_cull_bound_hiz(
            &queue,
            &mut enc_bound,
            &params,
            &hiz,
            None,
            DEFAULT_HIZ_DEPTH_BIAS,
            false,
        );
        queue.submit(Some(enc_bound.finish()));
        let bound_stats = culler
            .stats_readback(&device, &queue)
            .expect("bound stats readback");
        let bound_hiz_stats = culler
            .hiz_stats_readback(&device, &queue)
            .expect("bound hiz stats readback");
        assert_eq!(bound_stats.visible_draws, hiz_cull_stats.visible_draws);
        assert_eq!(bound_hiz_stats.culled_hiz, hiz_only_stats.culled_hiz);

        // 7. Verify non-power-of-two 16:9 depth buffer resize & build (320x180 -> 256x128 pyramid)
        let npot_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz_test_npot_depth"),
            size: wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let npot_view = npot_depth.create_view(&Default::default());
        assert!(hiz.resize_if_needed(&device, 320, 180));
        assert_eq!((hiz.width(), hiz.height(), hiz.mip_count()), (256, 128, 9));
        let mut enc_npot = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hiz_test_npot_build"),
        });
        {
            let _rp = enc_npot.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hiz_npot_clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &npot_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        hiz.encode_build(&device, &mut enc_npot, &npot_view);
        queue.submit(Some(enc_npot.finish()));
        let (_, _, npot_top) = hiz
            .readback_mip(&device, &queue, hiz.mip_count() - 1)
            .expect("readback npot root mip");
        assert!((npot_top[0] - 1.0).abs() < 1e-5);

        let val_err = pollster::block_on(scope.pop());
        assert!(
            val_err.is_none(),
            "Metal Hi-Z validation error: {val_err:?}"
        );

        let hiz_cull_pct =
            100.0 * (hiz_only_stats.culled_hiz as f64) / (hiz_only_stats.tested_hiz.max(1) as f64);
        println!(
            "[Metal Nanite Hi-Z Test] wall_z={center_z:.4} sky_root={:.4} | baseline_vis={} (inst0={base_inst0}, inst1={base_inst1}, inst2={base_inst2}) -> hiz_vis={} (inst0={hiz_inst0}, inst1={hiz_inst1}, inst2={hiz_inst2}) | hiz_culled={}/{} ({hiz_cull_pct:.1}% of post-LOD survivors, 100.0% of occluded wall-behind rock)",
            top_mip[0],
            base_stats.visible_draws,
            hiz_cull_stats.visible_draws,
            hiz_only_stats.culled_hiz,
            hiz_only_stats.tested_hiz,
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wasm32_sequential_and_native_parallel_paths_are_bit_exact() {
        // 1. Morton triangle keying & sorting: par vs seq must be bit-exact.
        let mut positions = Vec::new();
        let mut tris = Vec::new();
        let grid = 12u32;
        for z in 0..=grid {
            for x in 0..=grid {
                let fx = x as f32 * 0.25;
                let fz = z as f32 * 0.25;
                let fy = ((fx * 1.3).sin() * (fz * 0.9).cos()) * 0.2;
                positions.push(Vec3::new(fx, fy, fz));
            }
        }
        let stride = grid + 1;
        for z in 0..grid {
            for x in 0..grid {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                tris.push([i0, i2, i1]);
                tris.push([i1, i2, i3]);
            }
        }
        let piece: Vec<u32> = (0..tris.len()).map(|i| (i / 10) as u32).collect();
        let mut whole: HashMap<u32, (Vec3, u32)> = HashMap::new();
        for (t, &p) in tris.iter().zip(&piece) {
            let c = (positions[t[0] as usize] + positions[t[1] as usize] + positions[t[2] as usize]) / 3.0;
            let e = whole.entry(p).or_insert((Vec3::ZERO, 0));
            e.0 += c;
            e.1 += 1;
        }
        let lo = positions.iter().copied().fold(Vec3::MAX, Vec3::min);
        let hi = positions.iter().copied().fold(Vec3::MIN, Vec3::max);
        let scale = 2_097_151.0 / (hi - lo).max_element().max(1e-6);

        let mut par_keys = build_morton_triangle_keys_par(&tris, &piece, &whole, lo, scale, &positions);
        let mut seq_keys = build_morton_triangle_keys_seq(&tris, &piece, &whole, lo, scale, &positions);
        assert_eq!(par_keys, seq_keys, "Morton key generation par vs seq must be bit-exact");
        par_keys.par_sort_unstable();
        seq_keys.sort_unstable();
        assert_eq!(par_keys, seq_keys, "Morton key sort par vs seq must be bit-exact");

        // 2. Cluster group halving: par vs seq must be bit-exact.
        let vertices: Vec<ClusterVertex> = positions
            .iter()
            .map(|p| ClusterVertex {
                pos: p.to_array(),
                normal: [0.0, 1.0, 0.0],
                uv: [p.x * 0.1, p.z * 0.1],
            })
            .collect();
        let looks: Vec<u32> = vec![0u32; vertices.len()];
        let places: Vec<u32> = (0..vertices.len() as u32).collect();
        let touching: Vec<u32> = vec![1u32; vertices.len()];
        let store: Vec<Vec<[u32; 3]>> = tris.chunks(24).map(|c| c.to_vec()).collect();
        let groups: Vec<Vec<usize>> = (0..store.len())
            .collect::<Vec<_>>()
            .chunks(2)
            .map(|c| c.to_vec())
            .collect();
        let skins = Skins {
            vertices: &vertices,
            looks: &looks,
            places: &places,
            touching: &touching,
        };
        let par_halved = halve_cluster_groups_par(&groups, &store, skins);
        let seq_halved = halve_cluster_groups_seq(&groups, &store, skins);
        assert_eq!(par_halved.len(), seq_halved.len());
        for ((pg, pr), (sg, sr)) in par_halved.iter().zip(seq_halved.iter()) {
            assert_eq!(pg, sg);
            match (pr, sr) {
                (Some((pt, pe)), Some((st, se))) => {
                    assert_eq!(pt, st, "halved triangles par vs seq must match exactly");
                    assert_eq!(pe.to_bits(), se.to_bits(), "halved error par vs seq must be bit-exact");
                }
                (None, None) => {}
                _ => panic!("par vs seq halve_group Some/None mismatch"),
            }
        }
    }

    /// Pre-optimization `simplify_cluster_group_qem` reference (uncompacted `vert_tris[v]`,
    /// O(deg^2) `neighbors.contains`, per-collapse `Vec::with_capacity(16)`) for parity & bench.
    #[allow(clippy::too_many_arguments)]
    fn simplify_cluster_group_qem_legacy(
        group: &[usize],
        clusters: &[ClusterMeta],
        cluster_tris_store: &[Vec<[u32; 3]>],
        positions: &[Vec3],
        topo: &PositionalTopology,
        global_pos_ref_counts: &[u32],
        max_tris: usize,
        max_verts: usize,
        mesh_radius: f32,
        lod_level: u32,
        split: bool,
    ) -> Option<(Vec<[u32; 3]>, u32, f32)> {
        let mut combined_tris: Vec<[u32; 3]> = Vec::with_capacity(group.len() * max_tris);
        let mut group_pos_refs: HashMap<u32, u32> = HashMap::with_capacity(group.len() * max_verts);
        let mut max_child_err = 0.0_f32;
        for &cid in group {
            max_child_err = max_child_err.max(clusters[cid].self_error);
            let mut seen_in_cluster: Vec<u32> = Vec::with_capacity(max_verts);
            for &tri in &cluster_tris_store[cid] {
                combined_tris.push(tri);
                for v in tri {
                    let pid = topo.pos_ids[v as usize];
                    if !seen_in_cluster.contains(&pid) {
                        seen_in_cluster.push(pid);
                    }
                }
            }
            for pid in seen_in_cluster {
                *group_pos_refs.entry(pid).or_insert(0) += 1;
            }
        }
        if combined_tris.is_empty() {
            return None;
        }
        let mut global_map: HashMap<u32, u32> = HashMap::with_capacity(combined_tris.len());
        let mut local_to_global: Vec<u32> = Vec::with_capacity(combined_tris.len());
        let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(combined_tris.len());
        let mut intern_v = |gv: u32| -> u32 {
            if let Some(&lv) = global_map.get(&gv) {
                return lv;
            }
            let lv = local_to_global.len() as u32;
            global_map.insert(gv, lv);
            local_to_global.push(gv);
            lv
        };
        for [a, b, c] in &combined_tris {
            local_tris.push([intern_v(*a), intern_v(*b), intern_v(*c)]);
        }
        let weld_interior =
            !split && (local_to_global.len() > combined_tris.len() * 2 || lod_level >= 2);
        if weld_interior {
            let mut pid_rep: HashMap<u32, u32> = HashMap::with_capacity(group_pos_refs.len());
            let mut welded_tris = Vec::with_capacity(combined_tris.len());
            global_map.clear();
            local_to_global.clear();
            let mut intern_welded = |gv: u32| -> u32 {
                let pid = topo.pos_ids[gv as usize];
                let g_refs = group_pos_refs.get(&pid).copied().unwrap_or(0);
                let is_external = topo.open_boundary_pos[pid as usize]
                    || g_refs < global_pos_ref_counts[pid as usize];
                let rep_gv = if is_external {
                    gv
                } else {
                    *pid_rep.entry(pid).or_insert(gv)
                };
                if let Some(&lv) = global_map.get(&rep_gv) {
                    return lv;
                }
                let lv = local_to_global.len() as u32;
                global_map.insert(rep_gv, lv);
                local_to_global.push(rep_gv);
                lv
            };
            for [a, b, c] in &combined_tris {
                let la = intern_welded(*a);
                let lb = intern_welded(*b);
                let lc = intern_welded(*c);
                if la != lb && lb != lc && lc != la {
                    welded_tris.push([la, lb, lc]);
                }
            }
            local_tris = welded_tris;
        }
        let nv = local_to_global.len();
        let nt = local_tris.len();
        if nt == 0 || nv < 3 {
            return None;
        }
        let local_pos: Vec<Vec3> = local_to_global.iter().map(|&gv| positions[gv as usize]).collect();
        let mut locked = vec![false; nv];
        for (lv, &gv) in local_to_global.iter().enumerate() {
            let pid = topo.pos_ids[gv as usize];
            let g_refs = group_pos_refs.get(&pid).copied().unwrap_or(0);
            let shared_externally =
                topo.open_boundary_pos[pid as usize] || g_refs < global_pos_ref_counts[pid as usize];
            let on_uv_seam = !weld_interior && topo.seam_pos[pid as usize];
            locked[lv] = shared_externally || on_uv_seam;
        }
        let mut quadrics = vec![Quadric::default(); nv];
        let mut tri_alive = vec![true; nt];
        let mut tri_normals = Vec::with_capacity(nt);
        let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, &[a, b, c]) in local_tris.iter().enumerate() {
            let p0 = local_pos[a as usize];
            let p1 = local_pos[b as usize];
            let p2 = local_pos[c as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            let len = cross.length();
            let n = if len > 1e-10 {
                let unit = cross / len;
                let area = (len * 0.5) as f64;
                let d = -(unit.x as f64 * p0.x as f64
                    + unit.y as f64 * p0.y as f64
                    + unit.z as f64 * p0.z as f64);
                let q = Quadric::from_plane(unit.x as f64, unit.y as f64, unit.z as f64, d, area);
                quadrics[a as usize].add_assign(q);
                quadrics[b as usize].add_assign(q);
                quadrics[c as usize].add_assign(q);
                unit
            } else {
                Vec3::ZERO
            };
            tri_normals.push(n);
            vert_tris[a as usize].push(ti);
            vert_tris[b as usize].push(ti);
            vert_tris[c as usize].push(ti);
        }
        let mut vert_alive = vec![true; nv];
        let mut vert_gen = vec![0u32; nv];
        let mut vert_disp = vec![0.0_f32; nv];
        let mut live_tris = nt;
        let mut live_verts = nv;
        let mut group_max_disp = 0.0_f32;
        let mut group_max_qerr = 0.0_f32;
        let mut heap = BinaryHeap::with_capacity(nt * 3);
        let push_edge = |u: u32,
                         v: u32,
                         quadrics: &[Quadric],
                         local_pos: &[Vec3],
                         vert_gen: &[u32],
                         heap: &mut BinaryHeap<EdgeCollapseCand>| {
            if u == v || locked[u as usize] {
                return;
            }
            let mut combined = quadrics[u as usize];
            combined.add_assign(quadrics[v as usize]);
            let edge_len2 = local_pos[u as usize].distance_squared(local_pos[v as usize]) as f64;
            let cost = combined.eval(local_pos[v as usize]) + edge_len2 * 1e-6;
            heap.push(EdgeCollapseCand {
                cost,
                src: u,
                dst: v,
                generation: vert_gen[u as usize].wrapping_add(vert_gen[v as usize]),
            });
        };
        for &[a, b, c] in &local_tris {
            for (u, v) in [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)] {
                push_edge(u, v, &quadrics, &local_pos, &vert_gen, &mut heap);
            }
        }
        let (target_tris, target_verts) =
            if split { (nt / 2, usize::MAX) } else { (max_tris, max_verts) };
        while (live_tris > target_tris || live_verts > target_verts) && !heap.is_empty() {
            let Some(cand) = heap.pop() else { break };
            let u = cand.src as usize;
            let v = cand.dst as usize;
            if !vert_alive[u]
                || !vert_alive[v]
                || locked[u]
                || cand.generation != vert_gen[u].wrapping_add(vert_gen[v])
            {
                continue;
            }
            let mut shares_edge = false;
            let mut flip_unsafe = false;
            let mut collapsed_count = 0usize;
            for &ti in &vert_tris[u] {
                if !tri_alive[ti] {
                    continue;
                }
                let tri = local_tris[ti];
                if tri.contains(&(v as u32)) {
                    shares_edge = true;
                    collapsed_count += 1;
                    continue;
                }
                let new_tri = tri.map(|id| if id == u as u32 { v as u32 } else { id });
                let old_n = tri_normals[ti];
                let p0 = local_pos[new_tri[0] as usize];
                let p1 = local_pos[new_tri[1] as usize];
                let p2 = local_pos[new_tri[2] as usize];
                let new_cross = (p1 - p0).cross(p2 - p0);
                let new_len2 = new_cross.length_squared();
                if new_len2 <= 1e-20 {
                    flip_unsafe = true;
                    break;
                }
                if old_n.length_squared() > 0.5 && (new_cross / new_len2.sqrt()).dot(old_n) < 0.35 {
                    flip_unsafe = true;
                    break;
                }
            }
            if !shares_edge || flip_unsafe || collapsed_count == 0 {
                continue;
            }
            let mut creates_duplicate = false;
            'outer: for &ti_u in &vert_tris[u] {
                if !tri_alive[ti_u] || local_tris[ti_u].contains(&(v as u32)) {
                    continue;
                }
                let mut nu = local_tris[ti_u].map(|id| if id == u as u32 { v as u32 } else { id });
                nu.sort_unstable();
                for &ti_v in &vert_tris[v] {
                    if !tri_alive[ti_v] || local_tris[ti_v].contains(&(u as u32)) {
                        continue;
                    }
                    let mut nv_tri = local_tris[ti_v];
                    nv_tri.sort_unstable();
                    if nu == nv_tri {
                        creates_duplicate = true;
                        break 'outer;
                    }
                }
            }
            if creates_duplicate {
                continue;
            }
            let edge_disp = local_pos[v].distance(local_pos[u]);
            vert_disp[v] = vert_disp[v].max(vert_disp[u] + edge_disp);
            group_max_disp = group_max_disp.max(vert_disp[v]);
            let q_u = quadrics[u];
            quadrics[v].add_assign(q_u);
            if split {
                let q = &quadrics[v];
                let w = q.a2 + q.b2 + q.c2;
                if w > 1e-20 {
                    group_max_qerr = group_max_qerr.max((q.eval(local_pos[v]) / w).sqrt() as f32);
                }
            }
            vert_alive[u] = false;
            live_verts = live_verts.saturating_sub(1);
            vert_gen[u] = vert_gen[u].wrapping_add(1);
            vert_gen[v] = vert_gen[v].wrapping_add(1);
            let moved_tris = std::mem::take(&mut vert_tris[u]);
            for ti in moved_tris {
                if !tri_alive[ti] {
                    continue;
                }
                let tri = &mut local_tris[ti];
                if tri.contains(&(v as u32)) {
                    tri_alive[ti] = false;
                    live_tris = live_tris.saturating_sub(1);
                    continue;
                }
                for slot in tri.iter_mut() {
                    if *slot == u as u32 {
                        *slot = v as u32;
                    }
                }
                let p0 = local_pos[tri[0] as usize];
                let p1 = local_pos[tri[1] as usize];
                let p2 = local_pos[tri[2] as usize];
                let cross = (p1 - p0).cross(p2 - p0);
                tri_normals[ti] = cross.normalize_or_zero();
                vert_tris[v].push(ti);
            }
            let mut neighbors: Vec<u32> = Vec::with_capacity(16);
            for &ti in &vert_tris[v] {
                if !tri_alive[ti] {
                    continue;
                }
                for &nb in &local_tris[ti] {
                    if nb != v as u32 && !neighbors.contains(&nb) {
                        neighbors.push(nb);
                    }
                }
            }
            for nb in neighbors {
                push_edge(v as u32, nb, &quadrics, &local_pos, &vert_gen, &mut heap);
                push_edge(nb, v as u32, &quadrics, &local_pos, &vert_gen, &mut heap);
            }
        }
        if live_tris == 0 || (!split && live_tris > max_tris) || (split && live_tris * 8 > nt * 7) {
            return None;
        }
        let mut out_tris = Vec::with_capacity(live_tris);
        let mut used_local = vec![false; nv];
        let mut unique_count = 0u32;
        for (ti, &alive) in tri_alive.iter().enumerate() {
            if !alive {
                continue;
            }
            let tri = local_tris[ti];
            let g_tri = [
                local_to_global[tri[0] as usize],
                local_to_global[tri[1] as usize],
                local_to_global[tri[2] as usize],
            ];
            if g_tri[0] == g_tri[1] || g_tri[1] == g_tri[2] || g_tri[0] == g_tri[2] {
                continue;
            }
            for lv in tri {
                if !used_local[lv as usize] {
                    used_local[lv as usize] = true;
                    unique_count += 1;
                }
            }
            out_tris.push(g_tri);
        }
        if out_tris.is_empty()
            || (!split && (out_tris.len() > max_tris || unique_count as usize > max_verts))
        {
            return None;
        }
        let min_step_err = if split { 1e-6 } else { 1e-4 } * mesh_radius.max(1.0);
        let step_err = if split { group_max_qerr } else { group_max_disp };
        let parent_self_err = max_child_err + step_err.max(min_step_err);
        Some((out_tris, unique_count, parent_self_err))
    }

    struct QemGroupFixture {
        positions: Vec<Vec3>,
        clusters: Vec<ClusterMeta>,
        store: Vec<Vec<[u32; 3]>>,
        topo: PositionalTopology,
        g_refs: Vec<u32>,
        group: Vec<usize>,
    }

    fn build_qem_group_fixture(grid_n: usize) -> QemGroupFixture {
        let mut positions = Vec::with_capacity((grid_n + 1) * (grid_n + 1));
        for z in 0..=grid_n {
            for x in 0..=grid_n {
                let fx = x as f32 / grid_n as f32;
                let fz = z as f32 / grid_n as f32;
                let y = 0.08 * (fx * std::f32::consts::PI).sin() * (fz * std::f32::consts::PI).sin();
                positions.push(Vec3::new(fx * 4.0, y, fz * 4.0));
            }
        }
        let mut all_tris = Vec::with_capacity(grid_n * grid_n * 2);
        let mut cluster_tris_store: Vec<Vec<[u32; 3]>> = vec![Vec::new(); 4];
        let half = grid_n / 2;
        for z in 0..grid_n {
            for x in 0..grid_n {
                let v00 = (z * (grid_n + 1) + x) as u32;
                let v10 = v00 + 1;
                let v01 = v00 + (grid_n + 1) as u32;
                let v11 = v01 + 1;
                let cid = usize::from(z >= half) * 2 + usize::from(x >= half);
                let t0 = [v00, v01, v10];
                let t1 = [v10, v01, v11];
                all_tris.push(t0);
                all_tris.push(t1);
                cluster_tris_store[cid].push(t0);
                cluster_tris_store[cid].push(t1);
            }
        }
        let topo = compute_positional_topology(&positions, &all_tris, 4.0);
        let mut global_pos_ref_counts = vec![0u32; topo.num_pos_ids];
        for ctris in &cluster_tris_store {
            let mut seen = Vec::new();
            for &tri in ctris {
                for v in tri {
                    seen.push(topo.pos_ids[v as usize]);
                }
            }
            seen.sort_unstable();
            seen.dedup();
            for pid in seen {
                global_pos_ref_counts[pid as usize] += 1;
            }
        }
        let clusters = vec![
            ClusterMeta {
                bounds_center: [2.0, 0.0, 2.0],
                bounds_radius: 3.0,
                cone_axis: [0.0, 1.0, 0.0],
                cone_cutoff: 1.0,
                parent_center: [2.0, 0.0, 2.0],
                parent_radius: 3.0,
                self_error: 0.01,
                parent_error: 0.02,
                first_index: 0,
                index_count: 0,
                unique_vertex_count: 0,
                lod_level: 0,
                parent_cluster: None,
            };
            4
        ];
        let group = vec![0, 1, 2, 3];
        QemGroupFixture {
            positions,
            clusters,
            store: cluster_tris_store,
            topo,
            g_refs: global_pos_ref_counts,
            group,
        }
    }

    #[test]
    fn simplify_cluster_group_qem_matches_legacy_bit_exact() {
        let QemGroupFixture {
            positions,
            clusters,
            store,
            topo,
            g_refs,
            group,
        } = build_qem_group_fixture(16);
        let fast = simplify_cluster_group_qem(
            &group, &clusters, &store, &positions, &topo, &g_refs, 128, 256, 4.0, 1, false,
        )
        .expect("fast QEM simplify");
        let legacy = simplify_cluster_group_qem_legacy(
            &group, &clusters, &store, &positions, &topo, &g_refs, 128, 256, 4.0, 1, false,
        )
        .expect("legacy QEM simplify");
        assert_eq!(fast.0, legacy.0, "simplified triangles must be bit-exact");
        assert_eq!(fast.1, legacy.1, "unique vertex count must match");
        assert_eq!(fast.2.to_bits(), legacy.2.to_bits(), "parent error must be bit-exact");

        let fast_split = simplify_cluster_group_qem(
            &group, &clusters, &store, &positions, &topo, &g_refs, 128, 256, 4.0, 1, true,
        )
        .expect("fast split QEM simplify");
        let legacy_split = simplify_cluster_group_qem_legacy(
            &group, &clusters, &store, &positions, &topo, &g_refs, 128, 256, 4.0, 1, true,
        )
        .expect("legacy split QEM simplify");
        assert_eq!(fast_split.0, legacy_split.0);
        assert_eq!(fast_split.1, legacy_split.1);
        assert_eq!(fast_split.2.to_bits(), legacy_split.2.to_bits());
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn bench_w14b_render_nanite_simplify_cluster_group() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        // 48x48 grid => 4,608 tris in 4 clusters (192 locked boundary verts) simplified down to
        // 256 tris (~4,352 collapses), exercising sustained zombie-triangle & neighbor churn.
        let QemGroupFixture {
            positions,
            clusters,
            store,
            topo,
            g_refs,
            group,
        } = build_qem_group_fixture(48);
        let fast_check = simplify_cluster_group_qem(
            &group, &clusters, &store, &positions, &topo, &g_refs, 256, 512, 4.0, 1, false,
        )
        .expect("fast QEM");
        let legacy_check = simplify_cluster_group_qem_legacy(
            &group, &clusters, &store, &positions, &topo, &g_refs, 256, 512, 4.0, 1, false,
        )
        .expect("legacy QEM");
        assert_eq!(fast_check.0, legacy_check.0);
        assert_eq!(fast_check.2.to_bits(), legacy_check.2.to_bits());

        // Interleave BEFORE and AFTER rounds so both share identical CPU frequency / host load.
        let rounds = 12usize;
        let mut before_dur = Duration::ZERO;
        let mut after_dur = Duration::ZERO;
        let mut acc_before = 0usize;
        let mut acc_after = 0usize;
        for _ in 0..rounds {
            let t0 = Instant::now();
            let res_b = simplify_cluster_group_qem_legacy(
                black_box(&group),
                black_box(&clusters),
                black_box(&store),
                black_box(&positions),
                black_box(&topo),
                black_box(&g_refs),
                256,
                512,
                4.0,
                1,
                false,
            );
            before_dur += t0.elapsed();
            acc_before += res_b.map_or(0, |r| r.0.len());

            let t1 = Instant::now();
            let res_a = simplify_cluster_group_qem(
                black_box(&group),
                black_box(&clusters),
                black_box(&store),
                black_box(&positions),
                black_box(&topo),
                black_box(&g_refs),
                256,
                512,
                4.0,
                1,
                false,
            );
            after_dur += t1.elapsed();
            acc_after += res_a.map_or(0, |r| r.0.len());
        }
        black_box((acc_before, acc_after));

        let before_us = before_dur.as_secs_f64() * 1e6 / rounds as f64;
        let after_us = after_dur.as_secs_f64() * 1e6 / rounds as f64;
        let speedup = before_us / after_us.max(1e-3);
        println!(
            "[bench_w14b_render_nanite_simplify_cluster_group] 4608->{} tris: BEFORE={before_us:.1} us, AFTER={after_us:.1} us, speedup={speedup:.2}x",
            fast_check.0.len()
        );
        assert!(
            speedup > 1.0,
            "expected measurable speedup on QEM cluster simplification, got {speedup:.2}x"
        );
    }
}
