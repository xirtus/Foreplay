// SPDX-License-Identifier: MPL-2.0
//! Unified Zero-Readback Nanite Frame Graph & Houdini-Inspired Packed GPU Assemblies (`MPL-2.0`).
//!
//! Clean-room Rust + `wgpu 30` end-to-end GPU compute frame graph uniting three architectural
//! pillars with zero mid-frame CPU readback stalls:
//!
//! 1. **Houdini Packed Primitives / Nested `PointInstancer` GPU Delayed-Unpack Assemblies
//!    ([`GpuPackedInstance`], [`GpuPackedPrototype`], [`GpuPackedChildPart`],
//!    [`NANITE_PACKED_ASSEMBLY_WGSL`]):**
//!    - Stores compact 64-byte affine `mat3x4` root instances (42.9% smaller than 112-byte
//!      [`GpuVisBufInstance`]) referencing immutable multi-part prototypes.
//!    - `cs_cull_and_expand_packed_assemblies` culls each root bounding sphere against all 6
//!      camera frustum planes on GPU (1 test skips an entire multi-part assembly) and only for
//!      visible roots composes `world_mat = parent_mat3x4 * child_mat3x4` on GPU, atomically
//!      emitting [`GpuSwClusterWorkItem`], [`GpuVisBufInstance`], per-part `instance_material_ids`,
//!      [`GpuPackedExpandStats`], and [`GpuDispatchIndirectArgs`] for downstream SW rasterization.
//!    - Includes a bit-consistent deterministic CPU mirror ([`expand_packed_assemblies_cpu`]).
//!
//! 2. **Houdini Vulkan/Hydra Dirty-Bit Delta Ring Uploader ([`DirtyInstanceDeltaUploader`],
//!    [`DeltaUploadReceipt`]):**
//!    - Tracks per-instance dirty bits across frames, coalesces contiguous mutated runs into
//!      minimal `queue.write_buffer(buf, offset, bytes)` ranges instead of re-uploading the
//!      entire scene instance buffer, and reports exact bandwidth savings.
//!
//! 3. **Single-Encoder Zero-Readback [`NaniteFrameOrchestrator`]:**
//!    - Executes the complete GPU pipeline inside **one `wgpu::CommandEncoder`** with zero CPU
//!      readbacks between GPU stages:
//!      - **Stage 0:** [`DirtyInstanceDeltaUploader::flush_to_gpu`] (minimal delta upload).
//!      - **Stage 1:** `cs_cull_and_expand_packed_assemblies` + `cs_finalize_packed_expand`.
//!      - **Stage 2:** `cs_clear_visbuf` + `cs_nanite_sw_raster` (via
//!        `dispatch_workgroups_indirect`) + `cs_finalize_hw_args` + `cs_pack_sw_visbuf_texels`.
//!      - **Stage 3:** `cs_classify_visbuf_tiles` (8×8 VisBuffer tile material classification →
//!        compact per-material [`GpuDispatchIndirectArgs`]).
//!      - **Stage 4:** [`AdaptiveOcclusionController`] feedback for next-frame Hi-Z auto-enable /
//!        auto-disable policy.

use std::mem::{align_of, size_of};
use std::ops::Range;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_visbuf_3dgs_sr::{
    GpuDispatchIndirectArgs, GpuVisBufInstance, GpuVisBufVertex, GpuVisBufferTexel,
};
use crate::nanite_bvh_tile::{
    GpuTileClassifyStats, GpuTileClassifyUniforms, MAX_CLASSIFY_MATERIALS,
    NANITE_TILE_CLASSIFY_WGSL, TILE_CLASSIFY_SIZE, classify_visbuf_tiles_cpu,
};
use crate::nanite_dag_heuristics::{
    AdaptiveOcclusionConfig, AdaptiveOcclusionController, AdaptiveOcclusionDecision,
    OcclusionFrameSample,
};
use crate::nanite_sw_raster::{
    GpuHwIndirectArgs, GpuSwClusterWorkItem, GpuSwHwRoutingCounters, GpuSwRasterUniforms,
    GpuSwRoutingHeader, NANITE_SW_RASTER_WGSL, SW_RASTER_WORKGROUP_SIZE, SwRasterConfig,
    SwRasterCpuReference,
};
use crate::pipeline::Frustum;
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// Constants & Shared ABI Limits
// ============================================================================

/// Compute workgroup size for [`NANITE_PACKED_ASSEMBLY_WGSL`] (`64` packed roots per workgroup).
pub const PACKED_ASSEMBLY_WORKGROUP_SIZE: u32 = 64;

/// Compute workgroup size for [`NANITE_VISBUF_PACK_BRIDGE_WGSL`] (`64` pixels per workgroup).
pub const VISBUF_BRIDGE_WORKGROUP_SIZE: u32 = 64;

/// Sentinel `material_override` value meaning "inherit child part or prototype default material".
pub const MATERIAL_OVERRIDE_NONE: u32 = u32::MAX;

/// Sentinel 16-bit child part material override meaning "inherit prototype `default_material_id`".
pub const CHILD_PART_MATERIAL_INHERIT: u32 = 0xFFFF;

/// Packed instance flag: unconditionally cull/skip this assembly root.
pub const PACKED_INSTANCE_FLAG_DISABLED: u32 = 1 << 0;

/// WebGPU maximum workgroups per dispatch dimension.
const MAX_DISPATCH_DIM_X: u32 = 65_535;

// ============================================================================
// 1. Houdini Packed Primitive & Delayed-Unpack GPU ABI Structs
// ============================================================================

/// 64-byte compact packed assembly root instance (`align(16)`), nearly half the size of
/// 112-byte [`GpuVisBufInstance`].
///
/// Stores a row-major 3×4 affine transform (`row0`, `row1`, `row2`) plus packed prototype,
/// material override, visibility flags, and dirty epoch metadata.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuPackedInstance {
    /// Affine row 0: `[m00, m01, m02, tx]`.
    pub row0: [f32; 4],
    /// Affine row 1: `[m10, m11, m12, ty]`.
    pub row1: [f32; 4],
    /// Affine row 2: `[m20, m21, m22, tz]`.
    pub row2: [f32; 4],
    /// `[prototype_id, material_override, flags, dirty_epoch]`.
    pub meta: [u32; 4],
}

impl Default for GpuPackedInstance {
    fn default() -> Self {
        Self {
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            meta: [0, MATERIAL_OVERRIDE_NONE, 0, 0],
        }
    }
}

impl GpuPackedInstance {
    /// Construct a compact 64-byte [`GpuPackedInstance`] from a column-major [`Mat4`].
    #[inline]
    #[must_use]
    pub fn from_mat4(
        model: Mat4,
        prototype_id: u32,
        material_override: Option<u32>,
        flags: u32,
        dirty_epoch: u32,
    ) -> Self {
        let (row0, row1, row2) = mat4_to_affine_rows(model);
        Self {
            row0,
            row1,
            row2,
            meta: [
                prototype_id,
                material_override.unwrap_or(MATERIAL_OVERRIDE_NONE),
                flags,
                dirty_epoch,
            ],
        }
    }

    /// Reconstruct the column-major [`Mat4`] represented by this packed instance.
    #[inline]
    #[must_use]
    pub fn to_mat4(&self) -> Mat4 {
        affine_rows_to_mat4(self.row0, self.row1, self.row2)
    }

    /// Update only the affine transform rows while preserving prototype/material/flags metadata.
    #[inline]
    pub fn set_mat4(&mut self, model: Mat4) {
        let (row0, row1, row2) = mat4_to_affine_rows(model);
        self.row0 = row0;
        self.row1 = row1;
        self.row2 = row2;
    }

    /// Prototype index into [`GpuPackedPrototype`] table.
    #[inline]
    #[must_use]
    pub const fn prototype_id(&self) -> u32 {
        self.meta[0]
    }

    /// Optional per-instance material override (`MATERIAL_OVERRIDE_NONE` = inherit).
    #[inline]
    #[must_use]
    pub const fn material_override(&self) -> u32 {
        self.meta[1]
    }

    /// Packed instance flags bitmask.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.meta[2]
    }

    /// Monotonic dirty-upload epoch stamped when mutated.
    #[inline]
    #[must_use]
    pub const fn dirty_epoch(&self) -> u32 {
        self.meta[3]
    }
}

/// 32-byte immutable packed assembly prototype descriptor (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuPackedPrototype {
    /// Prototype-local enclosing bounding sphere `[cx, cy, cz, radius]` for O(1) root culling.
    pub local_bounds_sphere: [f32; 4],
    /// First child part index in the global [`GpuPackedChildPart`] buffer.
    pub first_part: u32,
    /// Number of child parts belonging to this prototype.
    pub part_count: u32,
    /// Optional 4-wide BVH root node index for hierarchical sub-culling.
    pub bvh_root_index: u32,
    /// Default material ID used when neither instance nor child part overrides it.
    pub default_material_id: u32,
}

impl GpuPackedPrototype {
    /// Construct a [`GpuPackedPrototype`].
    #[inline]
    #[must_use]
    pub const fn new(
        local_bounds_sphere: [f32; 4],
        first_part: u32,
        part_count: u32,
        bvh_root_index: u32,
        default_material_id: u32,
    ) -> Self {
        Self {
            local_bounds_sphere,
            first_part,
            part_count,
            bvh_root_index,
            default_material_id,
        }
    }
}

/// 64-byte child part transform and cluster geometry metadata inside a packed prototype (`align(16)`).
///
/// Composed on GPU (`world_mat = parent_mat3x4 * child_mat3x4`) only when the parent root
/// survives frustum culling.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuPackedChildPart {
    /// Local affine row 0 relative to prototype: `[m00, m01, m02, tx]`.
    pub row0: [f32; 4],
    /// Local affine row 1 relative to prototype: `[m10, m11, m12, ty]`.
    pub row1: [f32; 4],
    /// Local affine row 2 relative to prototype: `[m20, m21, m22, tz]`.
    pub row2: [f32; 4],
    /// `[meshlet_id, first_index, (part_material_16 << 16) | tri_count_16, base_vertex_bits]`.
    pub cluster_meta: [u32; 4],
}

impl Default for GpuPackedChildPart {
    fn default() -> Self {
        Self {
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            cluster_meta: [0, 0, CHILD_PART_MATERIAL_INHERIT << 16, 0],
        }
    }
}

impl GpuPackedChildPart {
    /// Construct a [`GpuPackedChildPart`] from a local [`Mat4`] and meshlet cluster metadata.
    #[inline]
    #[must_use]
    pub fn from_mat4(
        local_model: Mat4,
        meshlet_id: u32,
        first_index: u32,
        tri_count: u32,
        base_vertex: i32,
        part_material_override: Option<u32>,
    ) -> Self {
        let (row0, row1, row2) = mat4_to_affine_rows(local_model);
        let mat_packed = part_material_override
            .map(|m| m.min(CHILD_PART_MATERIAL_INHERIT - 1))
            .unwrap_or(CHILD_PART_MATERIAL_INHERIT);
        let tri_packed = tri_count & 0xFFFF;
        Self {
            row0,
            row1,
            row2,
            cluster_meta: [
                meshlet_id,
                first_index,
                (mat_packed << 16) | tri_packed,
                base_vertex as u32,
            ],
        }
    }

    /// Meshlet / cluster ID.
    #[inline]
    #[must_use]
    pub const fn meshlet_id(&self) -> u32 {
        self.cluster_meta[0]
    }

    /// First index in the global `u32` index buffer.
    #[inline]
    #[must_use]
    pub const fn first_index(&self) -> u32 {
        self.cluster_meta[1]
    }

    /// Number of triangles in this child part's cluster (`1..=128`).
    #[inline]
    #[must_use]
    pub const fn tri_count(&self) -> u32 {
        self.cluster_meta[2] & 0xFFFF
    }

    /// Optional child-level material override (`None` = inherit prototype `default_material_id`).
    #[inline]
    #[must_use]
    pub const fn part_material_override(&self) -> Option<u32> {
        let m = (self.cluster_meta[2] >> 16) & 0xFFFF;
        if m == CHILD_PART_MATERIAL_INHERIT {
            None
        } else {
            Some(m)
        }
    }

    /// Signed base vertex offset added to each triangle index.
    #[inline]
    #[must_use]
    pub const fn base_vertex(&self) -> i32 {
        self.cluster_meta[3] as i32
    }
}

/// 144-byte uniform block bound to `cs_cull_and_expand_packed_assemblies` and
/// `cs_finalize_packed_expand` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuPackedExpandUniforms {
    /// Normalized inward-facing 6 camera frustum planes `(nx, ny, nz, d)`.
    pub frustum_planes: [[f32; 4]; 6],
    /// `[instance_count, prototype_count, child_part_count, max_output_parts]`.
    pub counts: [u32; 4],
    /// `[hw_queue_capacity, max_cluster_tris, max_dispatch_x, flags]`.
    pub raster_params: [u32; 4],
    /// Reserved alignment padding.
    pub reserved: [u32; 4],
}

impl GpuPackedExpandUniforms {
    /// Build expansion uniforms from a camera `view_proj` matrix and buffer capacities.
    #[must_use]
    pub fn new(
        view_proj: Mat4,
        instance_count: u32,
        prototype_count: u32,
        child_part_count: u32,
        max_output_parts: u32,
    ) -> Self {
        let frustum = Frustum::from_view_projection(&view_proj);
        let mut frustum_planes = [[0.0_f32; 4]; 6];
        for (dst, plane) in frustum_planes.iter_mut().zip(frustum.planes.iter()) {
            *dst = [
                plane.normal.x,
                plane.normal.y,
                plane.normal.z,
                plane.distance,
            ];
        }
        Self {
            frustum_planes,
            counts: [
                instance_count,
                prototype_count,
                child_part_count,
                max_output_parts,
            ],
            raster_params: [max_output_parts.max(1), 128, MAX_DISPATCH_DIM_X, 0],
            reserved: [0; 4],
        }
    }
}

/// 32-byte atomic telemetry counters emitted by `cs_cull_and_expand_packed_assemblies` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuPackedExpandStats {
    /// Total packed root instances tested against the frustum.
    pub roots_tested: u32,
    /// Packed root instances rejected by 1-test sphere frustum cull (or disabled flag).
    pub roots_culled: u32,
    /// Total child parts expanded into SW/HW work items on GPU.
    pub parts_expanded: u32,
    /// Total child parts skipped without matrix composition because their root was culled.
    pub parts_skipped_by_root_cull: u32,
    /// Child parts dropped because `max_output_parts` capacity was exceeded.
    pub parts_overflow_dropped: u32,
    /// Packed root instances that survived culling.
    pub roots_visible: u32,
    /// Internal atomic write cursor (cleared on readback).
    pub _pad0: u32,
    /// Reserved alignment padding.
    pub _pad1: u32,
}

/// 16-byte uniform block for `cs_pack_sw_visbuf_texels` (`align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct GpuVisBufBridgeUniforms {
    width: u32,
    height: u32,
    total_pixels: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<GpuPackedInstance>() == 64);
const _: () = assert!(align_of::<GpuPackedInstance>() == 16);
const _: () = assert!(size_of::<GpuPackedPrototype>() == 32);
const _: () = assert!(align_of::<GpuPackedPrototype>() == 16);
const _: () = assert!(size_of::<GpuPackedChildPart>() == 64);
const _: () = assert!(align_of::<GpuPackedChildPart>() == 16);
const _: () = assert!(size_of::<GpuPackedExpandUniforms>() == 144);
const _: () = assert!(align_of::<GpuPackedExpandUniforms>() == 16);
const _: () = assert!(size_of::<GpuPackedExpandStats>() == 32);
const _: () = assert!(align_of::<GpuPackedExpandStats>() == 16);
const _: () = assert!(size_of::<GpuVisBufBridgeUniforms>() == 16);
const _: () = assert!(align_of::<GpuVisBufBridgeUniforms>() == 16);

// ============================================================================
// Affine 3×4 Math Helpers (Bit-Consistent Across CPU & WGSL)
// ============================================================================

#[inline]
fn mat4_to_affine_rows(m: Mat4) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let c = m.to_cols_array_2d();
    (
        [c[0][0], c[1][0], c[2][0], c[3][0]],
        [c[0][1], c[1][1], c[2][1], c[3][1]],
        [c[0][2], c[1][2], c[2][2], c[3][2]],
    )
}

#[inline]
fn affine_rows_to_mat4(row0: [f32; 4], row1: [f32; 4], row2: [f32; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(&[
        [row0[0], row1[0], row2[0], 0.0],
        [row0[1], row1[1], row2[1], 0.0],
        [row0[2], row1[2], row2[2], 0.0],
        [row0[3], row1[3], row2[3], 1.0],
    ])
}

#[inline]
fn compose_affine_rows(
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let mul_row = |pr: [f32; 4]| -> [f32; 4] {
        [
            pr[0] * c0[0] + pr[1] * c1[0] + pr[2] * c2[0],
            pr[0] * c0[1] + pr[1] * c1[1] + pr[2] * c2[1],
            pr[0] * c0[2] + pr[1] * c1[2] + pr[2] * c2[2],
            pr[0] * c0[3] + pr[1] * c1[3] + pr[2] * c2[3] + pr[3],
        ]
    };
    (mul_row(p0), mul_row(p1), mul_row(p2))
}

#[inline]
fn affine_transform_point(row0: [f32; 4], row1: [f32; 4], row2: [f32; 4], p: [f32; 3]) -> [f32; 3] {
    [
        row0[0] * p[0] + row0[1] * p[1] + row0[2] * p[2] + row0[3],
        row1[0] * p[0] + row1[1] * p[1] + row1[2] * p[2] + row1[3],
        row2[0] * p[0] + row2[1] * p[1] + row2[2] * p[2] + row2[3],
    ]
}

#[inline]
fn affine_max_axis_scale(row0: [f32; 4], row1: [f32; 4], row2: [f32; 4]) -> f32 {
    let sx = (row0[0] * row0[0] + row1[0] * row1[0] + row2[0] * row2[0]).sqrt();
    let sy = (row0[1] * row0[1] + row1[1] * row1[1] + row2[1] * row2[1]).sqrt();
    let sz = (row0[2] * row0[2] + row1[2] * row1[2] + row2[2] * row2[2]).sqrt();
    sx.max(sy).max(sz)
}

#[inline]
fn sphere_in_frustum_planes(sphere: [f32; 4], planes: &[[f32; 4]; 6]) -> bool {
    let cx = sphere[0];
    let cy = sphere[1];
    let cz = sphere[2];
    let r = sphere[3];
    for p in planes {
        let dist = p[0] * cx + p[1] * cy + p[2] * cz + p[3];
        if dist < -r {
            return false;
        }
    }
    true
}

// ============================================================================
// 2. Deterministic CPU Mirror (`expand_packed_assemblies_cpu`)
// ============================================================================

/// Expanded part record pairing a [`GpuSwClusterWorkItem`] with its composed [`GpuVisBufInstance`]
/// and resolved `material_id` for deterministic order-independent GPU vs CPU comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpandedAssemblyPart {
    /// Index of the source [`GpuPackedInstance`].
    pub source_instance_index: u32,
    /// Local index (`0..part_count`) of the child part within the prototype.
    pub child_part_offset: u32,
    /// Emitted SW/HW cluster work item.
    pub work_item: GpuSwClusterWorkItem,
    /// Composed world-space VisBuffer instance.
    pub visbuf_instance: GpuVisBufInstance,
    /// Resolved effective material ID.
    pub material_id: u32,
}

/// Output of GPU or CPU packed-assembly root culling and delayed child expansion.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackedExpandOutput {
    /// Emitted SW/HW cluster work items (`0..stats.parts_expanded`).
    pub work_items: Vec<GpuSwClusterWorkItem>,
    /// Composed world-space VisBuffer instances (`0..stats.parts_expanded`).
    pub visbuf_instances: Vec<GpuVisBufInstance>,
    /// Per-expanded-part resolved material IDs (`0..stats.parts_expanded`).
    pub instance_material_ids: Vec<u32>,
    /// Culling & expansion telemetry counters.
    pub stats: GpuPackedExpandStats,
    /// Indirect compute dispatch arguments for downstream `cs_nanite_sw_raster`.
    pub sw_dispatch_args: GpuDispatchIndirectArgs,
    /// `true` when executed on live `wgpu::Device` hardware, `false` for CPU mirror.
    pub used_hardware_gpu: bool,
}

impl PackedExpandOutput {
    /// Return all expanded parts sorted deterministically by `(source_instance_index, child_part_offset)`
    /// so parallel GPU atomic emission order can be compared directly against CPU.
    #[must_use]
    pub fn sorted_expanded_parts(&self) -> Vec<ExpandedAssemblyPart> {
        let count = self
            .work_items
            .len()
            .min(self.visbuf_instances.len())
            .min(self.instance_material_ids.len());
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let inst = self.visbuf_instances[i];
            out.push(ExpandedAssemblyPart {
                source_instance_index: inst.material_params[2],
                child_part_offset: inst.material_params[3],
                work_item: self.work_items[i],
                visbuf_instance: inst,
                material_id: self.instance_material_ids[i],
            });
        }
        out.sort_unstable_by_key(|p| (p.source_instance_index, p.child_part_offset));
        out
    }
}

/// Deterministic CPU mirror of `cs_cull_and_expand_packed_assemblies` + `cs_finalize_packed_expand`.
#[must_use]
pub fn expand_packed_assemblies_cpu(
    uniforms: &GpuPackedExpandUniforms,
    packed_instances: &[GpuPackedInstance],
    prototypes: &[GpuPackedPrototype],
    child_parts: &[GpuPackedChildPart],
) -> PackedExpandOutput {
    let instance_count = (uniforms.counts[0] as usize).min(packed_instances.len());
    let prototype_count = (uniforms.counts[1] as usize).min(prototypes.len());
    let child_part_count = (uniforms.counts[2] as usize).min(child_parts.len());
    let max_output_parts = uniforms.counts[3] as usize;
    let max_dispatch_x = uniforms.raster_params[2].max(1);

    let mut work_items = Vec::new();
    let mut visbuf_instances = Vec::new();
    let mut instance_material_ids = Vec::new();
    let mut stats = GpuPackedExpandStats::default();

    for (inst_idx, inst) in packed_instances.iter().enumerate().take(instance_count) {
        stats.roots_tested += 1;

        let proto_idx = inst.prototype_id() as usize;
        if proto_idx >= prototype_count {
            stats.roots_culled += 1;
            continue;
        }
        let proto = prototypes[proto_idx];

        if (inst.flags() & PACKED_INSTANCE_FLAG_DISABLED) != 0 {
            stats.roots_culled += 1;
            stats.parts_skipped_by_root_cull += proto.part_count;
            continue;
        }

        // Transform prototype-local bounding sphere by packed affine 3x4.
        let local_c = [
            proto.local_bounds_sphere[0],
            proto.local_bounds_sphere[1],
            proto.local_bounds_sphere[2],
        ];
        let world_c = affine_transform_point(inst.row0, inst.row1, inst.row2, local_c);
        let max_scale = affine_max_axis_scale(inst.row0, inst.row1, inst.row2);
        let world_sphere = [
            world_c[0],
            world_c[1],
            world_c[2],
            proto.local_bounds_sphere[3].max(0.0) * max_scale,
        ];

        // 1-test root sphere frustum cull skips all child parts of an off-screen assembly.
        if !sphere_in_frustum_planes(world_sphere, &uniforms.frustum_planes) {
            stats.roots_culled += 1;
            stats.parts_skipped_by_root_cull += proto.part_count;
            continue;
        }

        stats.roots_visible += 1;

        for p in 0..proto.part_count {
            let part_idx = (proto.first_part + p) as usize;
            if part_idx >= child_part_count {
                continue;
            }
            let part = child_parts[part_idx];
            let slot = work_items.len();
            if slot >= max_output_parts {
                stats.parts_overflow_dropped += 1;
                continue;
            }

            let (w0, w1, w2) = compose_affine_rows(
                inst.row0, inst.row1, inst.row2, part.row0, part.row1, part.row2,
            );
            let world_mat = affine_rows_to_mat4(w0, w1, w2);

            let mat_id = if inst.material_override() != MATERIAL_OVERRIDE_NONE {
                inst.material_override()
            } else if let Some(part_mat) = part.part_material_override() {
                part_mat
            } else {
                proto.default_material_id
            };

            let slot_u32 = slot as u32;
            work_items.push(GpuSwClusterWorkItem {
                instance_id: slot_u32,
                meshlet_id: part.meshlet_id(),
                first_index: part.first_index(),
                tri_count: part.tri_count(),
                base_vertex: part.base_vertex(),
                material_id: mat_id,
                flags: inst.flags(),
                _pad: 0,
            });
            visbuf_instances.push(GpuVisBufInstance {
                model: world_mat.to_cols_array_2d(),
                albedo_roughness: [0.8, 0.8, 0.8, 0.4],
                emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                material_params: [0, mat_id, inst_idx as u32, p],
            });
            instance_material_ids.push(mat_id);
            stats.parts_expanded += 1;
        }
    }

    let sw_dispatch_args = if stats.parts_expanded == 0 {
        GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 }
    } else {
        let dx = stats.parts_expanded.min(max_dispatch_x);
        let dy = stats.parts_expanded.div_ceil(dx);
        GpuDispatchIndirectArgs { x: dx, y: dy, z: 1 }
    };

    PackedExpandOutput {
        work_items,
        visbuf_instances,
        instance_material_ids,
        stats,
        sw_dispatch_args,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 3. Houdini Vulkan/Hydra Dirty-Bit Delta Ring Uploader
// ============================================================================

/// Receipt returned by [`DirtyInstanceDeltaUploader::flush_to_gpu`] and
/// [`DirtyInstanceDeltaUploader::flush_dry_run`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeltaUploadReceipt {
    /// Number of mutated packed instances uploaded in this flush.
    pub dirty_instances: usize,
    /// Number of coalesced contiguous `queue.write_buffer` ranges issued.
    pub coalesced_ranges: usize,
    /// Exact bytes uploaded to the GPU storage buffer.
    pub bytes_uploaded: usize,
    /// Byte size a naive full-buffer re-upload would have consumed.
    pub full_upload_bytes: usize,
    /// Fraction of PCIe/unified-memory upload bandwidth saved (`0.0..=1.0`).
    pub bandwidth_saved_ratio: f32,
}

/// Houdini Vulkan / Pixar Hydra-inspired dirty-bit delta ring uploader for [`GpuPackedInstance`].
///
/// Tracks per-instance dirty flags and coalesces contiguous mutated runs into minimal
/// `queue.write_buffer(buf, offset, bytes)` ranges instead of re-uploading the entire scene
/// instance buffer every frame.
#[derive(Clone, Debug)]
pub struct DirtyInstanceDeltaUploader {
    instances: Vec<GpuPackedInstance>,
    dirty_mask: Vec<bool>,
    dirty_epoch: u32,
}

impl DirtyInstanceDeltaUploader {
    /// Create an uploader initialized with `instances`, marking all entries dirty so the first
    /// flush populates the GPU buffer.
    #[must_use]
    pub fn new(instances: Vec<GpuPackedInstance>) -> Self {
        let len = instances.len();
        Self {
            instances,
            dirty_mask: vec![true; len],
            dirty_epoch: 1,
        }
    }

    /// Create an uploader whose initial `instances` are already resident on the GPU (zero dirty
    /// bits set until [`Self::mark_dirty`] is called).
    #[must_use]
    pub fn new_clean(instances: Vec<GpuPackedInstance>) -> Self {
        let len = instances.len();
        Self {
            instances,
            dirty_mask: vec![false; len],
            dirty_epoch: 1,
        }
    }

    /// Total packed instances tracked by this uploader.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Returns `true` when zero packed instances are tracked.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Borrow the CPU shadow slice of all [`GpuPackedInstance`]s.
    #[inline]
    #[must_use]
    pub fn instances(&self) -> &[GpuPackedInstance] {
        &self.instances
    }

    /// Current monotonic dirty epoch counter.
    #[inline]
    #[must_use]
    pub const fn dirty_epoch(&self) -> u32 {
        self.dirty_epoch
    }

    /// Count of currently dirty instances pending upload.
    #[must_use]
    pub fn dirty_count(&self) -> usize {
        self.dirty_mask.iter().filter(|&&d| d).count()
    }

    /// Mutate packed instance `index` and mark its slot dirty for the next delta flush.
    ///
    /// Returns `true` if `index` was in bounds, `false` otherwise.
    pub fn mark_dirty(&mut self, index: usize, mut instance: GpuPackedInstance) -> bool {
        if index >= self.instances.len() {
            return false;
        }
        instance.meta[3] = self.dirty_epoch;
        self.instances[index] = instance;
        self.dirty_mask[index] = true;
        true
    }

    /// Convenience helper to mutate only the transform of packed instance `index` and mark it dirty.
    pub fn mark_transform_dirty(&mut self, index: usize, model: Mat4) -> bool {
        if index >= self.instances.len() {
            return false;
        }
        self.instances[index].set_mat4(model);
        self.instances[index].meta[3] = self.dirty_epoch;
        self.dirty_mask[index] = true;
        true
    }

    /// Mark every tracked instance dirty (e.g. after recreating the GPU storage buffer).
    pub fn mark_all_dirty(&mut self) {
        self.dirty_mask.fill(true);
    }

    /// Coalesce all currently dirty indices into sorted, non-overlapping contiguous ranges.
    #[must_use]
    pub fn coalesced_dirty_ranges(&self) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        let mut run_start: Option<usize> = None;
        for (i, &dirty) in self.dirty_mask.iter().enumerate() {
            match (run_start, dirty) {
                (None, true) => run_start = Some(i),
                (Some(start), false) => {
                    ranges.push(start..i);
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(start) = run_start {
            ranges.push(start..self.dirty_mask.len());
        }
        ranges
    }

    /// Upload only coalesced dirty instance ranges to `gpu_buffer` via `queue.write_buffer`,
    /// clearing the dirty mask and advancing the epoch.
    pub fn flush_to_gpu(
        &mut self,
        queue: &wgpu::Queue,
        gpu_buffer: &wgpu::Buffer,
    ) -> DeltaUploadReceipt {
        let ranges = self.coalesced_dirty_ranges();
        let stride = size_of::<GpuPackedInstance>();
        let mut dirty_instances = 0usize;

        for range in &ranges {
            let offset_bytes = (range.start * stride) as u64;
            let slice_bytes: &[u8] = bytemuck::cast_slice(&self.instances[range.clone()]);
            queue.write_buffer(gpu_buffer, offset_bytes, slice_bytes);
            dirty_instances += range.len();
        }

        let receipt = self.build_receipt(dirty_instances, ranges.len());
        self.dirty_mask.fill(false);
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        receipt
    }

    /// Compute the exact [`DeltaUploadReceipt`] and clear dirty bits without touching a GPU queue
    /// (for deterministic CPU fallback and unit tests).
    pub fn flush_dry_run(&mut self) -> DeltaUploadReceipt {
        let ranges = self.coalesced_dirty_ranges();
        let dirty_instances: usize = ranges.iter().map(Range::len).sum();
        let receipt = self.build_receipt(dirty_instances, ranges.len());
        self.dirty_mask.fill(false);
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        receipt
    }

    fn build_receipt(&self, dirty_instances: usize, coalesced_ranges: usize) -> DeltaUploadReceipt {
        let stride = size_of::<GpuPackedInstance>();
        let bytes_uploaded = dirty_instances * stride;
        let full_upload_bytes = self.instances.len() * stride;
        let bandwidth_saved_ratio = if full_upload_bytes == 0 {
            1.0
        } else {
            1.0 - (bytes_uploaded as f32 / full_upload_bytes as f32)
        };
        DeltaUploadReceipt {
            dirty_instances,
            coalesced_ranges,
            bytes_uploaded,
            full_upload_bytes,
            bandwidth_saved_ratio,
        }
    }
}

// ============================================================================
// 4. WGSL Compute Shaders (Packed Assembly Delayed-Unpack & VisBuffer Bridge)
// ============================================================================

/// WGSL compute shader implementing Houdini-inspired GPU packed assembly root culling,
/// delayed child-part `mat3x4` composition, and indirect SW raster dispatch argument generation.
pub const NANITE_PACKED_ASSEMBLY_WGSL: &str = r#"
const MATERIAL_OVERRIDE_NONE: u32 = 0xFFFFFFFFu;
const CHILD_PART_MATERIAL_INHERIT: u32 = 0xFFFFu;
const PACKED_INSTANCE_FLAG_DISABLED: u32 = 1u;

struct GpuPackedExpandUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    counts: vec4<u32>,        // instance_count, prototype_count, child_part_count, max_output_parts
    raster_params: vec4<u32>, // hw_queue_capacity, max_cluster_tris, max_dispatch_x, flags
    reserved: vec4<u32>,
};

struct GpuPackedInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    meta_ids: vec4<u32>, // prototype_id, material_override, flags, dirty_epoch
};

struct GpuPackedPrototype {
    local_bounds_sphere: vec4<f32>,
    first_part: u32,
    part_count: u32,
    bvh_root_index: u32,
    default_material_id: u32,
};

struct GpuPackedChildPart {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    cluster_meta: vec4<u32>, // meshlet_id, first_index, (part_mat<<16)|tri_count, base_vertex_bits
};

struct GpuSwClusterWorkItem {
    instance_id: u32,
    meshlet_id: u32,
    first_index: u32,
    tri_count: u32,
    base_vertex: i32,
    material_id: u32,
    flags: u32,
    _pad: u32,
};

struct GpuVisBufInstance {
    model: mat4x4<f32>,
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    material_params: vec4<u32>,
};

struct GpuPackedExpandStatsAtomic {
    roots_tested: atomic<u32>,
    roots_culled: atomic<u32>,
    parts_expanded: atomic<u32>,
    parts_skipped_by_root_cull: atomic<u32>,
    parts_overflow_dropped: atomic<u32>,
    roots_visible: atomic<u32>,
    write_cursor: atomic<u32>,
    _pad1: atomic<u32>,
};

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

@group(0) @binding(0) var<uniform> uniforms: GpuPackedExpandUniforms;
@group(0) @binding(1) var<storage, read> packed_instances: array<GpuPackedInstance>;
@group(0) @binding(2) var<storage, read> prototypes: array<GpuPackedPrototype>;
@group(0) @binding(3) var<storage, read> child_parts: array<GpuPackedChildPart>;
@group(0) @binding(4) var<storage, read_write> out_work_items: array<GpuSwClusterWorkItem>;
@group(0) @binding(5) var<storage, read_write> out_visbuf_instances: array<GpuVisBufInstance>;
@group(0) @binding(6) var<storage, read_write> out_instance_material_ids: array<u32>;
@group(0) @binding(7) var<storage, read_write> expand_stats: GpuPackedExpandStatsAtomic;
@group(0) @binding(8) var<storage, read_write> sw_dispatch_args: DispatchIndirectArgs;

fn sphere_in_frustum(sphere: vec4<f32>) -> bool {
    let center = sphere.xyz;
    let radius = sphere.w;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = uniforms.frustum_planes[i];
        let dist = dot(p.xyz, center) + p.w;
        if (dist < -radius) {
            return false;
        }
    }
    return true;
}

fn compose_row(pr: vec4<f32>, c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        pr.x * c0.x + pr.y * c1.x + pr.z * c2.x,
        pr.x * c0.y + pr.y * c1.y + pr.z * c2.y,
        pr.x * c0.z + pr.y * c1.z + pr.z * c2.z,
        pr.x * c0.w + pr.y * c1.w + pr.z * c2.w + pr.w,
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_and_expand_packed_assemblies(@builtin(global_invocation_id) gid: vec3<u32>) {
    let inst_idx = gid.x;
    let instance_count = uniforms.counts.x;
    if (inst_idx >= instance_count) {
        return;
    }

    atomicAdd(&expand_stats.roots_tested, 1u);

    let inst = packed_instances[inst_idx];
    let proto_idx = inst.meta_ids.x;
    let prototype_count = uniforms.counts.y;
    if (proto_idx >= prototype_count) {
        atomicAdd(&expand_stats.roots_culled, 1u);
        return;
    }

    let proto = prototypes[proto_idx];
    let flags = inst.meta_ids.z;
    if ((flags & PACKED_INSTANCE_FLAG_DISABLED) != 0u) {
        atomicAdd(&expand_stats.roots_culled, 1u);
        if (proto.part_count > 0u) {
            atomicAdd(&expand_stats.parts_skipped_by_root_cull, proto.part_count);
        }
        return;
    }

    // Transform prototype-local bounding sphere by packed mat3x4.
    let lc = proto.local_bounds_sphere.xyz;
    let world_center = vec3<f32>(
        dot(inst.row0.xyz, lc) + inst.row0.w,
        dot(inst.row1.xyz, lc) + inst.row1.w,
        dot(inst.row2.xyz, lc) + inst.row2.w,
    );
    let sx = length(vec3<f32>(inst.row0.x, inst.row1.x, inst.row2.x));
    let sy = length(vec3<f32>(inst.row0.y, inst.row1.y, inst.row2.y));
    let sz = length(vec3<f32>(inst.row0.z, inst.row1.z, inst.row2.z));
    let max_scale = max(sx, max(sy, sz));
    let world_radius = max(proto.local_bounds_sphere.w, 0.0) * max_scale;

    if (!sphere_in_frustum(vec4<f32>(world_center, world_radius))) {
        atomicAdd(&expand_stats.roots_culled, 1u);
        if (proto.part_count > 0u) {
            atomicAdd(&expand_stats.parts_skipped_by_root_cull, proto.part_count);
        }
        return;
    }

    atomicAdd(&expand_stats.roots_visible, 1u);

    let part_count = proto.part_count;
    if (part_count == 0u) {
        return;
    }

    let child_part_count = uniforms.counts.z;
    let max_output_parts = uniforms.counts.w;
    let base_slot = atomicAdd(&expand_stats.write_cursor, part_count);

    var local_expanded: u32 = 0u;
    var local_overflow: u32 = 0u;

    for (var p: u32 = 0u; p < part_count; p = p + 1u) {
        let part_idx = proto.first_part + p;
        if (part_idx >= child_part_count) {
            continue;
        }
        let slot = base_slot + p;
        if (slot >= max_output_parts) {
            local_overflow = local_overflow + 1u;
            continue;
        }

        let part = child_parts[part_idx];
        let w0 = compose_row(inst.row0, part.row0, part.row1, part.row2);
        let w1 = compose_row(inst.row1, part.row0, part.row1, part.row2);
        let w2 = compose_row(inst.row2, part.row0, part.row1, part.row2);

        let world_mat = mat4x4<f32>(
            vec4<f32>(w0.x, w1.x, w2.x, 0.0),
            vec4<f32>(w0.y, w1.y, w2.y, 0.0),
            vec4<f32>(w0.z, w1.z, w2.z, 0.0),
            vec4<f32>(w0.w, w1.w, w2.w, 1.0),
        );

        let tri_count = part.cluster_meta.z & 0xFFFFu;
        let part_mat = (part.cluster_meta.z >> 16u) & 0xFFFFu;
        let base_vertex = bitcast<i32>(part.cluster_meta.w);

        var mat_id: u32 = proto.default_material_id;
        if (inst.meta_ids.y != MATERIAL_OVERRIDE_NONE) {
            mat_id = inst.meta_ids.y;
        } else if (part_mat != CHILD_PART_MATERIAL_INHERIT) {
            mat_id = part_mat;
        }

        out_work_items[slot] = GpuSwClusterWorkItem(
            slot,
            part.cluster_meta.x,
            part.cluster_meta.y,
            tri_count,
            base_vertex,
            mat_id,
            flags,
            0u,
        );
        out_visbuf_instances[slot] = GpuVisBufInstance(
            world_mat,
            vec4<f32>(0.8, 0.8, 0.8, 0.4),
            vec4<f32>(0.0, 0.0, 0.0, 0.0),
            vec4<u32>(0u, mat_id, inst_idx, p),
        );
        out_instance_material_ids[slot] = mat_id;
        local_expanded = local_expanded + 1u;
    }

    if (local_expanded > 0u) {
        atomicAdd(&expand_stats.parts_expanded, local_expanded);
    }
    if (local_overflow > 0u) {
        atomicAdd(&expand_stats.parts_overflow_dropped, local_overflow);
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_finalize_packed_expand() {
    let emitted = atomicLoad(&expand_stats.parts_expanded);
    if (emitted == 0u) {
        sw_dispatch_args.x = 0u;
        sw_dispatch_args.y = 1u;
        sw_dispatch_args.z = 1u;
    } else {
        let max_x = max(uniforms.raster_params.z, 1u);
        let dx = min(emitted, max_x);
        let dy = (emitted + dx - 1u) / dx;
        sw_dispatch_args.x = dx;
        sw_dispatch_args.y = dy;
        sw_dispatch_args.z = 1u;
    }
}
"#;

/// Zero-readback GPU bridge compute shader converting portable 32-bit reverse-Z atomic depth +
/// payload buffers (written by `cs_nanite_sw_raster`) into `GpuVisBufferTexel` (read by
/// `cs_classify_visbuf_tiles`) inside the same command encoder.
pub const NANITE_VISBUF_PACK_BRIDGE_WGSL: &str = r#"
const VISBUF_CLEAR_DEPTH_BITS: u32 = 0x3F800000u;
const VISBUF_CLEAR_PAYLOAD: u32 = 0xFFFFFFFFu;

struct VisBufBridgeUniforms {
    width: u32,
    height: u32,
    total_pixels: u32,
    _pad: u32,
};

struct VisBufTexel {
    depth_bits: u32,
    payload: u32,
};

@group(0) @binding(0) var<uniform> params: VisBufBridgeUniforms;
@group(0) @binding(1) var<storage, read> screen_depth_rev: array<u32>;
@group(0) @binding(2) var<storage, read> screen_payload: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_visbuffer: array<VisBufTexel>;

@compute @workgroup_size(64, 1, 1)
fn cs_pack_sw_visbuf_texels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total_pixels) {
        return;
    }
    let rev_bits = screen_depth_rev[idx];
    if (rev_bits == 0u) {
        out_visbuffer[idx] = VisBufTexel(VISBUF_CLEAR_DEPTH_BITS, VISBUF_CLEAR_PAYLOAD);
    } else {
        let std_depth = clamp(1.0 - bitcast<f32>(rev_bits), 0.0, 0.99999994);
        out_visbuffer[idx] = VisBufTexel(bitcast<u32>(std_depth), screen_payload[idx]);
    }
}
"#;

// ============================================================================
// 5. Standalone Hardware Packed Assembly Expander (`wgpu 30`)
// ============================================================================

/// Standalone `wgpu 30` compute pipeline wrapper for [`NANITE_PACKED_ASSEMBLY_WGSL`].
#[derive(Debug)]
pub struct HardwarePackedAssemblyExpander {
    bind_group_layout: wgpu::BindGroupLayout,
    expand_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
}

impl HardwarePackedAssemblyExpander {
    /// Compile [`NANITE_PACKED_ASSEMBLY_WGSL`] and create both compute pipelines on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = create_packed_expand_bgl(device);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_packed_assembly_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_PACKED_ASSEMBLY_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_packed_assembly_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let expand_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cull_and_expand_packed_assemblies"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull_and_expand_packed_assemblies"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_finalize_packed_expand"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_finalize_packed_expand"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            expand_pipeline,
            finalize_pipeline,
        }
    }

    /// Execute packed-assembly culling and delayed expansion on a live `wgpu::Device` and read back
    /// the expanded work items, composed instances, stats, and indirect dispatch args.
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &GpuPackedExpandUniforms,
        packed_instances: &[GpuPackedInstance],
        prototypes: &[GpuPackedPrototype],
        child_parts: &[GpuPackedChildPart],
    ) -> Result<PackedExpandOutput, RenderHardwareError> {
        let max_out = uniforms.counts[3].max(1) as usize;

        let dummy_inst = [GpuPackedInstance::default()];
        let dummy_proto = [GpuPackedPrototype::default()];
        let dummy_part = [GpuPackedChildPart::default()];

        let inst_slice = if packed_instances.is_empty() {
            &dummy_inst[..]
        } else {
            packed_instances
        };
        let proto_slice = if prototypes.is_empty() {
            &dummy_proto[..]
        } else {
            prototypes
        };
        let part_slice = if child_parts.is_empty() {
            &dummy_part[..]
        } else {
            child_parts
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_uniforms"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_instances"),
            contents: bytemuck::cast_slice(inst_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let proto_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_prototypes"),
            contents: bytemuck::cast_slice(proto_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let part_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_child_parts"),
            contents: bytemuck::cast_slice(part_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let work_bytes = (max_out * size_of::<GpuSwClusterWorkItem>()) as u64;
        let vis_inst_bytes = (max_out * size_of::<GpuVisBufInstance>()) as u64;
        let mat_id_bytes = (max_out * size_of::<u32>()) as u64;
        let stats_bytes = size_of::<GpuPackedExpandStats>() as u64;
        let args_bytes = size_of::<GpuDispatchIndirectArgs>() as u64;

        let out_work_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("packed_expand_out_work"),
            size: work_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_vis_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("packed_expand_out_vis_inst"),
            size: vis_inst_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_mat_ids_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("packed_expand_out_mat_ids"),
            size: mat_id_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let init_stats = GpuPackedExpandStats::default();
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_stats"),
            contents: bytemuck::bytes_of(&init_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let init_args = GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 };
        let args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packed_expand_sw_args"),
            contents: bytemuck::bytes_of(&init_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("packed_expand_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: proto_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: part_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_work_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_vis_inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_mat_ids_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: stats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: args_buf.as_entire_binding(),
                },
            ],
        });

        let staging_work = create_readback_buffer(device, "packed_staging_work", work_bytes);
        let staging_vis = create_readback_buffer(device, "packed_staging_vis", vis_inst_bytes);
        let staging_mats = create_readback_buffer(device, "packed_staging_mats", mat_id_bytes);
        let staging_stats = create_readback_buffer(device, "packed_staging_stats", stats_bytes);
        let staging_args = create_readback_buffer(device, "packed_staging_args", args_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("packed_expand_encoder"),
        });

        if !packed_instances.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_cull_and_expand_packed_assemblies_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.expand_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (packed_instances.len() as u32).div_ceil(PACKED_ASSEMBLY_WORKGROUP_SIZE);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_finalize_packed_expand_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.finalize_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&out_work_buf, 0, &staging_work, 0, work_bytes);
        encoder.copy_buffer_to_buffer(&out_vis_inst_buf, 0, &staging_vis, 0, vis_inst_bytes);
        encoder.copy_buffer_to_buffer(&out_mat_ids_buf, 0, &staging_mats, 0, mat_id_bytes);
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &staging_stats, 0, stats_bytes);
        encoder.copy_buffer_to_buffer(&args_buf, 0, &staging_args, 0, args_bytes);

        queue.submit(Some(encoder.finish()));

        let work_raw = read_staging_bytes(device, &staging_work)?;
        let vis_raw = read_staging_bytes(device, &staging_vis)?;
        let mats_raw = read_staging_bytes(device, &staging_mats)?;
        let stats_raw = read_staging_bytes(device, &staging_stats)?;
        let args_raw = read_staging_bytes(device, &staging_args)?;

        let mut stats: GpuPackedExpandStats = *bytemuck::from_bytes(&stats_raw);
        stats._pad0 = 0;
        stats._pad1 = 0;
        let sw_dispatch_args: GpuDispatchIndirectArgs = *bytemuck::from_bytes(&args_raw);

        let all_work: &[GpuSwClusterWorkItem] = bytemuck::cast_slice(&work_raw);
        let all_vis: &[GpuVisBufInstance] = bytemuck::cast_slice(&vis_raw);
        let all_mats: &[u32] = bytemuck::cast_slice(&mats_raw);
        let emitted = (stats.parts_expanded as usize)
            .min(all_work.len())
            .min(all_vis.len())
            .min(all_mats.len());

        Ok(PackedExpandOutput {
            work_items: all_work[..emitted].to_vec(),
            visbuf_instances: all_vis[..emitted].to_vec(),
            instance_material_ids: all_mats[..emitted].to_vec(),
            stats,
            sw_dispatch_args,
            used_hardware_gpu: true,
        })
    }

    /// Execute on hardware [`WgpuRenderDevice`] when available, or fall back to
    /// [`expand_packed_assemblies_cpu`].
    pub fn execute_or_fallback(
        device_wrap: &WgpuRenderDevice,
        uniforms: &GpuPackedExpandUniforms,
        packed_instances: &[GpuPackedInstance],
        prototypes: &[GpuPackedPrototype],
        child_parts: &[GpuPackedChildPart],
    ) -> Result<PackedExpandOutput, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let expander = Self::new(device);
            expander.execute(
                device,
                queue,
                uniforms,
                packed_instances,
                prototypes,
                child_parts,
            )
        } else {
            Ok(expand_packed_assemblies_cpu(
                uniforms,
                packed_instances,
                prototypes,
                child_parts,
            ))
        }
    }
}

// ============================================================================
// 6. Single-Encoder Zero-Readback `NaniteFrameOrchestrator`
// ============================================================================

/// Persistent GPU scene buffers allocated once and incrementally updated across frames via
/// [`DirtyInstanceDeltaUploader`].
#[derive(Debug)]
pub struct NaniteSceneGpuBuffers {
    /// Persistent packed root instances buffer updated in-place via delta `queue.write_buffer`.
    pub packed_instances_buf: wgpu::Buffer,
    /// Immutable packed prototype table.
    pub prototypes_buf: wgpu::Buffer,
    /// Immutable child-part local transforms & cluster metadata table.
    pub child_parts_buf: wgpu::Buffer,
    /// Shared meshlet vertex buffer ([`GpuVisBufVertex`]).
    pub vertices_buf: wgpu::Buffer,
    /// Shared meshlet triangle index buffer (`u32`).
    pub indices_buf: wgpu::Buffer,
    /// Number of packed root instances in `packed_instances_buf`.
    pub instance_count: u32,
    /// Number of prototypes in `prototypes_buf`.
    pub prototype_count: u32,
    /// Number of child parts in `child_parts_buf`.
    pub child_part_count: u32,
    /// Maximum expanded parts capacity per frame.
    pub max_output_parts: u32,
}

/// Per-frame parameters supplied to [`NaniteFrameOrchestrator::execute_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NaniteFrameRequest {
    /// Viewport width in pixels.
    pub width: u32,
    /// Viewport height in pixels.
    pub height: u32,
    /// Combined camera `projection * view` matrix.
    pub view_proj: Mat4,
    /// World-space camera eye position (for [`AdaptiveOcclusionController`]).
    pub camera_pos: Vec3,
    /// Normalized world-space camera forward vector (for [`AdaptiveOcclusionController`]).
    pub camera_forward: Vec3,
    /// Hybrid SW/HW compute rasterizer configuration.
    pub sw_config: SwRasterConfig,
    /// Number of distinct material buckets (`1..=MAX_CLASSIFY_MATERIALS`).
    pub material_count: u32,
    /// Whether to read back the full `GpuVisBufferTexel` array at frame end (default `false` for
    /// production, `true` for verification tests).
    pub readback_visbuffer: bool,
}

/// Complete frame execution receipt returned by [`NaniteFrameOrchestrator`].
#[derive(Clone, Debug, PartialEq)]
pub struct NaniteFrameReceipt {
    /// Monotonic frame number.
    pub frame_index: u64,
    /// Stage 0: Houdini/Hydra dirty-bit delta upload telemetry.
    pub delta_upload: DeltaUploadReceipt,
    /// Stage 1: Houdini packed assembly GPU root cull & delayed-unpack stats.
    pub expand_stats: GpuPackedExpandStats,
    /// Stage 1 -> Stage 2: GPU-generated indirect dispatch args consumed by `cs_nanite_sw_raster`.
    pub sw_dispatch_args: GpuDispatchIndirectArgs,
    /// Stage 2: Hybrid SW/HW compute rasterization & routing counters.
    pub routing_counters: GpuSwHwRoutingCounters,
    /// Stage 2: GPU-generated hardware `DrawIndirectArgs` for large / near-plane clusters.
    pub hw_indirect_args: GpuHwIndirectArgs,
    /// Stage 3: 8×8 VisBuffer tile material classification counters.
    pub tile_stats: GpuTileClassifyStats,
    /// Stage 3: Per-material compact indirect compute dispatch arguments (`[active_tiles, 1, 1]`).
    pub material_dispatch_args: Vec<GpuDispatchIndirectArgs>,
    /// Stage 4: Adaptive Hi-Z occlusion policy decision for the next frame.
    pub occlusion_decision: AdaptiveOcclusionDecision,
    /// Total non-empty VisBuffer pixels covered this frame (populated when `readback_visbuffer` is
    /// enabled or estimated from `routing_counters.sw_pixels_written`).
    pub covered_visbuf_pixels: usize,
    /// Optional full VisBuffer texel readback when `request.readback_visbuffer == true`.
    pub visbuffer_texels: Option<Vec<GpuVisBufferTexel>>,
    /// `true` when executed on live `wgpu::Device` hardware, `false` for CPU fallback.
    pub used_hardware_gpu: bool,
}

/// Unified single-encoder, zero-mid-frame-readback Nanite GPU Frame Graph orchestrator.
///
/// Compiles and owns all compute pipelines across Stage 1 (Packed Assembly Expand), Stage 2
/// (Hybrid SW/HW Compute VisBuffer Raster + GPU VisBuf Bridge), Stage 3 (8×8 Tile Material
/// Classifier), and Stage 4 ([`AdaptiveOcclusionController`]).
#[derive(Debug)]
pub struct NaniteFrameOrchestrator {
    packed_expand_bgl: wgpu::BindGroupLayout,
    packed_expand_pipeline: wgpu::ComputePipeline,
    packed_finalize_pipeline: wgpu::ComputePipeline,

    sw_raster_bgl: wgpu::BindGroupLayout,
    sw_clear_pipeline: wgpu::ComputePipeline,
    sw_raster_pipeline: wgpu::ComputePipeline,
    sw_finalize_hw_args_pipeline: wgpu::ComputePipeline,

    visbuf_bridge_bgl: wgpu::BindGroupLayout,
    visbuf_bridge_pipeline: wgpu::ComputePipeline,

    tile_classify_bgl: wgpu::BindGroupLayout,
    tile_classify_pipeline: wgpu::ComputePipeline,

    occlusion_controller: AdaptiveOcclusionController,
    frame_index: u64,
}

impl NaniteFrameOrchestrator {
    /// Compile all frame-graph compute pipelines once on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device, occlusion_config: AdaptiveOcclusionConfig) -> Self {
        // Stage 1: Houdini Packed Assembly GPU Delayed-Unpack
        let packed_expand_bgl = create_packed_expand_bgl(device);
        let packed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nfg_packed_assembly_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_PACKED_ASSEMBLY_WGSL.into()),
        });
        let packed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nfg_packed_assembly_pl"),
            bind_group_layouts: &[Some(&packed_expand_bgl)],
            immediate_size: 0,
        });
        let packed_expand_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nfg_cs_cull_and_expand_packed_assemblies"),
                layout: Some(&packed_pl),
                module: &packed_shader,
                entry_point: Some("cs_cull_and_expand_packed_assemblies"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let packed_finalize_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nfg_cs_finalize_packed_expand"),
                layout: Some(&packed_pl),
                module: &packed_shader,
                entry_point: Some("cs_finalize_packed_expand"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        // Stage 2: Hybrid SW/HW Compute VisBuffer Rasterizer (`nanite_sw_raster.rs`)
        let sw_raster_bgl = create_sw_raster_bgl(device);
        let sw_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nfg_nanite_sw_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_SW_RASTER_WGSL.into()),
        });
        let sw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nfg_nanite_sw_raster_pl"),
            bind_group_layouts: &[Some(&sw_raster_bgl)],
            immediate_size: 0,
        });
        let make_sw_cp = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&sw_pl),
                module: &sw_shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let sw_clear_pipeline = make_sw_cp("nfg_cs_clear_visbuf", "cs_clear_visbuf");
        let sw_raster_pipeline = make_sw_cp("nfg_cs_nanite_sw_raster", "cs_nanite_sw_raster");
        let sw_finalize_hw_args_pipeline =
            make_sw_cp("nfg_cs_finalize_hw_args", "cs_finalize_hw_args");

        // Stage 2 -> Stage 3 Zero-Readback GPU VisBuffer Bridge
        let visbuf_bridge_bgl = create_visbuf_bridge_bgl(device);
        let bridge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nfg_visbuf_bridge_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_VISBUF_PACK_BRIDGE_WGSL.into()),
        });
        let bridge_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nfg_visbuf_bridge_pl"),
            bind_group_layouts: &[Some(&visbuf_bridge_bgl)],
            immediate_size: 0,
        });
        let visbuf_bridge_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nfg_cs_pack_sw_visbuf_texels"),
                layout: Some(&bridge_pl),
                module: &bridge_shader,
                entry_point: Some("cs_pack_sw_visbuf_texels"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        // Stage 3: 8×8 VisBuffer Tile Material Classifier (`nanite_bvh_tile.rs`)
        let tile_classify_bgl = create_tile_classify_bgl(device);
        let tile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nfg_nanite_tile_classify_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_TILE_CLASSIFY_WGSL.into()),
        });
        let tile_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nfg_nanite_tile_classify_pl"),
            bind_group_layouts: &[Some(&tile_classify_bgl)],
            immediate_size: 0,
        });
        let tile_classify_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nfg_cs_classify_visbuf_tiles"),
                layout: Some(&tile_pl),
                module: &tile_shader,
                entry_point: Some("cs_classify_visbuf_tiles"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        Self {
            packed_expand_bgl,
            packed_expand_pipeline,
            packed_finalize_pipeline,
            sw_raster_bgl,
            sw_clear_pipeline,
            sw_raster_pipeline,
            sw_finalize_hw_args_pipeline,
            visbuf_bridge_bgl,
            visbuf_bridge_pipeline,
            tile_classify_bgl,
            tile_classify_pipeline,
            occlusion_controller: AdaptiveOcclusionController::new(occlusion_config),
            frame_index: 0,
        }
    }

    /// Access the internal [`AdaptiveOcclusionController`] for diagnostics.
    #[inline]
    #[must_use]
    pub const fn occlusion_controller(&self) -> &AdaptiveOcclusionController {
        &self.occlusion_controller
    }

    /// Upload immutable scene prototypes, child parts, meshlet geometry, and initial packed
    /// instance buffer to GPU storage buffers (with `COPY_DST` on `packed_instances_buf` for
    /// incremental [`DirtyInstanceDeltaUploader`] flushes).
    #[must_use]
    pub fn upload_scene(
        device: &wgpu::Device,
        packed_instances: &[GpuPackedInstance],
        prototypes: &[GpuPackedPrototype],
        child_parts: &[GpuPackedChildPart],
        vertices: &[GpuVisBufVertex],
        indices: &[u32],
        max_output_parts: u32,
    ) -> NaniteSceneGpuBuffers {
        let dummy_inst = [GpuPackedInstance::default()];
        let dummy_proto = [GpuPackedPrototype::default()];
        let dummy_part = [GpuPackedChildPart::default()];
        let dummy_vert = [GpuVisBufVertex::default()];
        let dummy_idx = [0u32; 3];

        let inst_slice = if packed_instances.is_empty() {
            &dummy_inst[..]
        } else {
            packed_instances
        };
        let proto_slice = if prototypes.is_empty() {
            &dummy_proto[..]
        } else {
            prototypes
        };
        let part_slice = if child_parts.is_empty() {
            &dummy_part[..]
        } else {
            child_parts
        };
        let vert_slice = if vertices.is_empty() {
            &dummy_vert[..]
        } else {
            vertices
        };
        let idx_slice = if indices.is_empty() {
            &dummy_idx[..]
        } else {
            indices
        };

        let packed_instances_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_packed_instances"),
            contents: bytemuck::cast_slice(inst_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let prototypes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_packed_prototypes"),
            contents: bytemuck::cast_slice(proto_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let child_parts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_packed_child_parts"),
            contents: bytemuck::cast_slice(part_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vertices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_vertices"),
            contents: bytemuck::cast_slice(vert_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_indices"),
            contents: bytemuck::cast_slice(idx_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        NaniteSceneGpuBuffers {
            packed_instances_buf,
            prototypes_buf,
            child_parts_buf,
            vertices_buf,
            indices_buf,
            instance_count: packed_instances.len() as u32,
            prototype_count: prototypes.len() as u32,
            child_part_count: child_parts.len() as u32,
            max_output_parts: max_output_parts.max(1),
        }
    }

    /// Execute the entire Nanite frame graph in **one `wgpu::CommandEncoder`** with zero CPU
    /// readbacks between GPU stages:
    /// `Delta Upload → Packed Assembly GPU Expand → SW/HW Compute VisBuffer Raster → GPU VisBuf
    /// Bridge → 8×8 Tile Material Classification → Adaptive Occlusion Feedback`.
    #[allow(clippy::too_many_lines)]
    pub fn execute_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &NaniteSceneGpuBuffers,
        delta_uploader: &mut DirtyInstanceDeltaUploader,
        request: &NaniteFrameRequest,
    ) -> Result<NaniteFrameReceipt, RenderHardwareError> {
        if request.width == 0 || request.height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(
                request.width,
                request.height,
            ));
        }

        // Stage 4a: Query adaptive Hi-Z occlusion policy at frame start.
        let _start_decision = self.occlusion_controller.begin_frame(
            request.camera_pos.to_array(),
            request.camera_forward.to_array(),
        );

        // Stage 0: Minimal dirty-bit delta upload of mutated packed instances.
        let delta_upload = delta_uploader.flush_to_gpu(queue, &scene.packed_instances_buf);

        let width = request.width;
        let height = request.height;
        let total_pixels = (width as usize) * (height as usize);
        let max_out = scene.max_output_parts.max(1);
        let max_out_usize = max_out as usize;
        let mat_count = (request.material_count as usize).clamp(1, MAX_CLASSIFY_MATERIALS);
        let tiles_x = width.div_ceil(TILE_CLASSIFY_SIZE);
        let tiles_y = height.div_ceil(TILE_CLASSIFY_SIZE);
        let max_tiles = (tiles_x * tiles_y).max(1);

        // Uniforms for all 4 GPU stages.
        let expand_uniforms = GpuPackedExpandUniforms::new(
            request.view_proj,
            scene.instance_count,
            scene.prototype_count,
            scene.child_part_count,
            max_out,
        );
        let sw_uniforms = GpuSwRasterUniforms {
            view_proj: request.view_proj.to_cols_array_2d(),
            viewport_params: [
                width as f32,
                height as f32,
                request.sw_config.clamped_max_extent_px(),
                request.sw_config.near_eps,
            ],
            counts_flags: [
                max_out,
                max_out,
                request.sw_config.clamped_max_cluster_tris(),
                max_out.min(MAX_DISPATCH_DIM_X),
            ],
            deform: request.sw_config.deform,
        };
        let bridge_uniforms = GpuVisBufBridgeUniforms {
            width,
            height,
            total_pixels: total_pixels as u32,
            _pad: 0,
        };
        let tile_uniforms = GpuTileClassifyUniforms {
            width,
            height,
            tiles_x,
            tiles_y,
            max_tiles_per_material: max_tiles,
            material_count: mat_count as u32,
            instance_count: max_out,
            _pad: 0,
        };

        let expand_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_expand_uniforms"),
            contents: bytemuck::bytes_of(&expand_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sw_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_sw_uniforms"),
            contents: bytemuck::bytes_of(&sw_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bridge_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_bridge_uniforms"),
            contents: bytemuck::bytes_of(&bridge_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let tile_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_tile_uniforms"),
            contents: bytemuck::bytes_of(&tile_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Transient GPU-resident inter-stage buffers (never read back between stages!).
        let work_items_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_expanded_work_items"),
            size: (max_out_usize * size_of::<GpuSwClusterWorkItem>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let visbuf_instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_expanded_visbuf_instances"),
            size: (max_out_usize * size_of::<GpuVisBufInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let instance_mat_ids_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_expanded_instance_mat_ids"),
            size: (max_out_usize * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let init_expand_stats = GpuPackedExpandStats::default();
        let expand_stats_bytes = size_of::<GpuPackedExpandStats>() as u64;
        let expand_stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_expand_stats"),
            contents: bytemuck::bytes_of(&init_expand_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let init_sw_args = GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 };
        let sw_args_bytes = size_of::<GpuDispatchIndirectArgs>() as u64;
        let sw_dispatch_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_sw_dispatch_args"),
            contents: bytemuck::bytes_of(&init_sw_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let pixel_u32_bytes = (total_pixels * size_of::<u32>()) as u64;
        let screen_depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_sw_depth_atomic"),
            size: pixel_u32_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let screen_payload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_sw_payload_atomic"),
            size: pixel_u32_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hw_cluster_queue_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_hw_cluster_queue"),
            size: (max_out_usize * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let init_routing = GpuSwRoutingHeader::default();
        let routing_bytes = size_of::<GpuSwRoutingHeader>() as u64;
        let routing_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_sw_routing_header"),
            contents: bytemuck::bytes_of(&init_routing),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let visbuf_texels_bytes = (total_pixels * size_of::<GpuVisBufferTexel>()) as u64;
        let visbuf_texels_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_visbuf_texels"),
            size: visbuf_texels_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let tile_lists_len = (mat_count * (max_tiles as usize)).max(1);
        let tile_lists_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nfg_tile_lists"),
            size: (tile_lists_len * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let init_mat_args = vec![GpuDispatchIndirectArgs { x: 0, y: 1, z: 1 }; mat_count];
        let mat_args_bytes = (mat_count * size_of::<GpuDispatchIndirectArgs>()) as u64;
        let mat_dispatch_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_mat_dispatch_args"),
            contents: bytemuck::cast_slice(&init_mat_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });

        let init_tile_stats = GpuTileClassifyStats::default();
        let tile_stats_bytes = size_of::<GpuTileClassifyStats>() as u64;
        let tile_stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nfg_tile_classify_stats"),
            contents: bytemuck::bytes_of(&init_tile_stats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        // Bind groups for all stages.
        let expand_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nfg_expand_bg"),
            layout: &self.packed_expand_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: expand_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.packed_instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.prototypes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.child_parts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: work_items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: visbuf_instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: instance_mat_ids_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: expand_stats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: sw_dispatch_args_buf.as_entire_binding(),
                },
            ],
        });

        let sw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nfg_sw_bg"),
            layout: &self.sw_raster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sw_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: work_items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.vertices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: visbuf_instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: screen_depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: screen_payload_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: hw_cluster_queue_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: routing_buf.as_entire_binding(),
                },
            ],
        });

        let bridge_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nfg_bridge_bg"),
            layout: &self.visbuf_bridge_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bridge_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: screen_depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: screen_payload_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visbuf_texels_buf.as_entire_binding(),
                },
            ],
        });

        let tile_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nfg_tile_bg"),
            layout: &self.tile_classify_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tile_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: visbuf_texels_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instance_mat_ids_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tile_lists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: mat_dispatch_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tile_stats_buf.as_entire_binding(),
                },
            ],
        });

        // End-of-frame telemetry readback buffers (zero readbacks between stages!).
        let staging_expand_stats =
            create_readback_buffer(device, "nfg_staging_expand_stats", expand_stats_bytes);
        let staging_sw_args = create_readback_buffer(device, "nfg_staging_sw_args", sw_args_bytes);
        let staging_routing = create_readback_buffer(device, "nfg_staging_routing", routing_bytes);
        let staging_tile_stats =
            create_readback_buffer(device, "nfg_staging_tile_stats", tile_stats_bytes);
        let staging_mat_args =
            create_readback_buffer(device, "nfg_staging_mat_args", mat_args_bytes);
        let staging_visbuf = request
            .readback_visbuffer
            .then(|| create_readback_buffer(device, "nfg_staging_visbuf", visbuf_texels_bytes));

        // ====================================================================
        // SINGLE COMMAND ENCODER: Stage 1 -> Stage 2 -> Bridge -> Stage 3
        // ====================================================================
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_zero_readback_frame_encoder"),
        });

        // Stage 1a: Houdini packed assembly root frustum cull & child-part expansion.
        if scene.instance_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage1_packed_expand"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.packed_expand_pipeline);
            pass.set_bind_group(0, &expand_bg, &[]);
            let groups = scene
                .instance_count
                .div_ceil(PACKED_ASSEMBLY_WORKGROUP_SIZE);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        // Stage 1b: Finalize indirect compute dispatch args for SW rasterizer.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage1_finalize_expand"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.packed_finalize_pipeline);
            pass.set_bind_group(0, &expand_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Stage 2a: Clear portable 32-bit atomic VisBuffer.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage2_clear_visbuf"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sw_clear_pipeline);
            pass.set_bind_group(0, &sw_bg, &[]);
            let clear_groups = (total_pixels as u32).div_ceil(SW_RASTER_WORKGROUP_SIZE);
            pass.dispatch_workgroups(clear_groups, 1, 1);
        }

        // Stage 2b: Hybrid SW/HW compute rasterization driven by GPU indirect dispatch!
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage2_sw_raster_indirect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sw_raster_pipeline);
            pass.set_bind_group(0, &sw_bg, &[]);
            pass.dispatch_workgroups_indirect(&sw_dispatch_args_buf, 0);
        }

        // Stage 2c: Finalize hardware DrawIndirectArgs for large / near-plane clusters.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage2_finalize_hw_args"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sw_finalize_hw_args_pipeline);
            pass.set_bind_group(0, &sw_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Stage 2d: Zero-readback GPU bridge packing reverse-Z depth + payload -> VisBufTexel.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage2_visbuf_bridge"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.visbuf_bridge_pipeline);
            pass.set_bind_group(0, &bridge_bg, &[]);
            let bridge_groups = (total_pixels as u32).div_ceil(VISBUF_BRIDGE_WORKGROUP_SIZE);
            pass.dispatch_workgroups(bridge_groups, 1, 1);
        }

        // Stage 3: 8×8 VisBuffer tile material classification -> compact per-material indirect args.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nfg_stage3_tile_classify"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.tile_classify_pipeline);
            pass.set_bind_group(0, &tile_bg, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        // End-of-frame telemetry copy (all stages already completed in this single encoder).
        encoder.copy_buffer_to_buffer(
            &expand_stats_buf,
            0,
            &staging_expand_stats,
            0,
            expand_stats_bytes,
        );
        encoder.copy_buffer_to_buffer(&sw_dispatch_args_buf, 0, &staging_sw_args, 0, sw_args_bytes);
        encoder.copy_buffer_to_buffer(&routing_buf, 0, &staging_routing, 0, routing_bytes);
        encoder.copy_buffer_to_buffer(&tile_stats_buf, 0, &staging_tile_stats, 0, tile_stats_bytes);
        encoder.copy_buffer_to_buffer(
            &mat_dispatch_args_buf,
            0,
            &staging_mat_args,
            0,
            mat_args_bytes,
        );
        if let Some(ref sb) = staging_visbuf {
            encoder.copy_buffer_to_buffer(&visbuf_texels_buf, 0, sb, 0, visbuf_texels_bytes);
        }

        queue.submit(Some(encoder.finish()));

        // Read end-of-frame telemetry receipt.
        let mut expand_stats: GpuPackedExpandStats =
            *bytemuck::from_bytes(&read_staging_bytes(device, &staging_expand_stats)?);
        expand_stats._pad0 = 0;
        expand_stats._pad1 = 0;

        let sw_dispatch_args: GpuDispatchIndirectArgs =
            *bytemuck::from_bytes(&read_staging_bytes(device, &staging_sw_args)?);
        let routing: GpuSwRoutingHeader =
            *bytemuck::from_bytes(&read_staging_bytes(device, &staging_routing)?);
        let tile_stats: GpuTileClassifyStats =
            *bytemuck::from_bytes(&read_staging_bytes(device, &staging_tile_stats)?);
        let mat_args_raw = read_staging_bytes(device, &staging_mat_args)?;
        let material_dispatch_args: Vec<GpuDispatchIndirectArgs> =
            bytemuck::cast_slice(&mat_args_raw).to_vec();

        let (visbuffer_texels, covered_visbuf_pixels) = if let Some(ref sb) = staging_visbuf {
            let raw = read_staging_bytes(device, sb)?;
            let texels: Vec<GpuVisBufferTexel> = bytemuck::cast_slice(&raw).to_vec();
            let covered = texels
                .iter()
                .filter(|t| {
                    t.depth_bits < crate::gpu_visbuf_3dgs_sr::VISBUF_CLEAR_DEPTH_BITS
                        && t.payload != crate::gpu_visbuf_3dgs_sr::VISBUF_CLEAR_PAYLOAD
                })
                .count();
            (Some(texels), covered)
        } else {
            (None, routing.counters.sw_pixels_written as usize)
        };

        // Stage 4b: Feed frame telemetry into AdaptiveOcclusionController for next-frame Hi-Z policy.
        self.occlusion_controller
            .record_frame_stats(OcclusionFrameSample {
                frustum_visible_clusters: expand_stats.parts_expanded,
                occluded_clusters: 0,
                camera_pos: request.camera_pos.to_array(),
                camera_forward: request.camera_forward.to_array(),
            });
        let occlusion_decision = AdaptiveOcclusionDecision {
            mode: self.occlusion_controller.mode(),
            should_run_hiz: matches!(
                self.occlusion_controller.mode(),
                crate::nanite_dag_heuristics::OcclusionMode::Enabled
                    | crate::nanite_dag_heuristics::OcclusionMode::Probing
            ),
            rolling_cull_ratio: self.occlusion_controller.rolling_cull_ratio(),
            estimated_net_savings_ms: self.occlusion_controller.estimated_net_savings_ms(),
            frames_since_last_probe: 0,
        };

        let frame_index = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);

        Ok(NaniteFrameReceipt {
            frame_index,
            delta_upload,
            expand_stats,
            sw_dispatch_args,
            routing_counters: routing.counters,
            hw_indirect_args: routing.hw_indirect_args,
            tile_stats,
            material_dispatch_args,
            occlusion_decision,
            covered_visbuf_pixels,
            visbuffer_texels,
            used_hardware_gpu: true,
        })
    }
}

/// Deterministic CPU mirror of the full 4-stage [`NaniteFrameOrchestrator`] pipeline for headless
/// verification and fallback environments.
#[allow(clippy::too_many_arguments)]
pub fn execute_nanite_frame_cpu(
    delta_uploader: &mut DirtyInstanceDeltaUploader,
    prototypes: &[GpuPackedPrototype],
    child_parts: &[GpuPackedChildPart],
    vertices: &[GpuVisBufVertex],
    indices: &[u32],
    max_output_parts: u32,
    occlusion_controller: &mut AdaptiveOcclusionController,
    frame_index: u64,
    request: &NaniteFrameRequest,
) -> Result<NaniteFrameReceipt, RenderHardwareError> {
    if request.width == 0 || request.height == 0 {
        return Err(RenderHardwareError::InvalidDimensions(
            request.width,
            request.height,
        ));
    }

    let _start = occlusion_controller.begin_frame(
        request.camera_pos.to_array(),
        request.camera_forward.to_array(),
    );
    let delta_upload = delta_uploader.flush_dry_run();

    let expand_uniforms = GpuPackedExpandUniforms::new(
        request.view_proj,
        delta_uploader.len() as u32,
        prototypes.len() as u32,
        child_parts.len() as u32,
        max_output_parts.max(1),
    );
    let expanded = expand_packed_assemblies_cpu(
        &expand_uniforms,
        delta_uploader.instances(),
        prototypes,
        child_parts,
    );

    let sw_out = SwRasterCpuReference::rasterize(
        request.width,
        request.height,
        request.view_proj,
        &request.sw_config,
        &expanded.work_items,
        vertices,
        indices,
        &expanded.visbuf_instances,
    );
    let visbuf_texels = sw_out.to_visbuf_texels();
    let covered_visbuf_pixels = sw_out.covered_pixel_count();

    let mat_count = request
        .material_count
        .clamp(1, MAX_CLASSIFY_MATERIALS as u32);
    let tile_out = classify_visbuf_tiles_cpu(
        request.width,
        request.height,
        mat_count,
        &visbuf_texels,
        &expanded.instance_material_ids,
    );

    occlusion_controller.record_frame_stats(OcclusionFrameSample {
        frustum_visible_clusters: expanded.stats.parts_expanded,
        occluded_clusters: 0,
        camera_pos: request.camera_pos.to_array(),
        camera_forward: request.camera_forward.to_array(),
    });
    let occlusion_decision = AdaptiveOcclusionDecision {
        mode: occlusion_controller.mode(),
        should_run_hiz: matches!(
            occlusion_controller.mode(),
            crate::nanite_dag_heuristics::OcclusionMode::Enabled
                | crate::nanite_dag_heuristics::OcclusionMode::Probing
        ),
        rolling_cull_ratio: occlusion_controller.rolling_cull_ratio(),
        estimated_net_savings_ms: occlusion_controller.estimated_net_savings_ms(),
        frames_since_last_probe: 0,
    };

    Ok(NaniteFrameReceipt {
        frame_index,
        delta_upload,
        expand_stats: expanded.stats,
        sw_dispatch_args: expanded.sw_dispatch_args,
        routing_counters: sw_out.counters,
        hw_indirect_args: sw_out.hw_indirect_args,
        tile_stats: tile_out.stats,
        material_dispatch_args: tile_out.material_dispatch_args,
        occlusion_decision,
        covered_visbuf_pixels,
        visbuffer_texels: request.readback_visbuffer.then_some(visbuf_texels),
        used_hardware_gpu: false,
    })
}

// ============================================================================
// Bind Group Layout & Buffer Helpers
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

fn create_packed_expand_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nfg_packed_expand_bgl"),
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
    })
}

fn create_sw_raster_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nfg_sw_raster_bgl"),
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
        ],
    })
}

fn create_visbuf_bridge_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nfg_visbuf_bridge_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ],
    })
}

fn create_tile_classify_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nfg_tile_classify_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ],
    })
}

fn create_readback_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn read_staging_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|e| RenderHardwareError::Execution(format!("buffer map channel closed: {e}")))??;
    let data = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("get_mapped_range failed: {e}")))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

// ============================================================================
// 7. Unit & Live Apple Metal `wgpu 30` Hardware Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;

    fn make_perspective_cam(eye: Vec3, target: Vec3, aspect: f32) -> (Mat4, Vec3) {
        let mut cam = PerspectiveCamera3D::new(eye, 60.0, aspect);
        cam.look_at(target, Vec3::Y);
        let fwd = (target - eye).normalize_or_zero();
        (cam.view_projection_matrix(), fwd)
    }

    /// Build a small front-facing CCW quad (2 triangles) centered at local origin on Z=0.
    fn make_unit_quad_mesh(half_extent: f32) -> (Vec<GpuVisBufVertex>, Vec<u32>) {
        let h = half_extent;
        let verts = vec![
            GpuVisBufVertex::new([-h, -h, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
            GpuVisBufVertex::new([h, -h, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            GpuVisBufVertex::new([h, h, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            GpuVisBufVertex::new([-h, h, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        (verts, indices)
    }

    #[test]
    fn packed_assembly_wgsl_validates_on_metal_wgpu() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(_queue)) = (device_wrap.device(), device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal GPU must be available for WGSL validation");
            }
            return;
        };

        // Compile both standalone expander and full frame-graph orchestrator pipelines on Metal.
        let _expander = HardwarePackedAssemblyExpander::new(device);
        let _orchestrator =
            NaniteFrameOrchestrator::new(device, AdaptiveOcclusionConfig::default());
    }

    #[test]
    fn packed_assembly_gpu_delayed_unpack_matches_cpu_and_culls_offscreen_roots() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let (view_proj, _fwd) = make_perspective_cam(
            Vec3::new(0.0, 0.0, 12.0),
            Vec3::new(0.0, 0.0, 0.0),
            16.0 / 9.0,
        );

        // Two multi-part prototypes:
        // Proto 0: 3 child parts (default material 1)
        // Proto 1: 4 child parts (default material 2, one child overrides to material 3)
        let prototypes = vec![
            GpuPackedPrototype::new([0.0, 0.0, 0.0, 1.2], 0, 3, 0, 1),
            GpuPackedPrototype::new([0.0, 0.0, 0.0, 1.5], 3, 4, 1, 2),
        ];

        let child_parts = vec![
            // Proto 0 parts (indices 0..3)
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(-0.4, 0.0, 0.0)),
                10,
                0,
                2,
                0,
                None,
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.4, 0.0, 0.0)),
                11,
                0,
                2,
                0,
                None,
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
                12,
                0,
                2,
                0,
                None,
            ),
            // Proto 1 parts (indices 3..7)
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(-0.5, -0.3, 0.0)),
                20,
                0,
                2,
                0,
                None,
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.5, -0.3, 0.0)),
                21,
                0,
                2,
                0,
                Some(3),
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(-0.5, 0.3, 0.0)),
                22,
                0,
                2,
                0,
                None,
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.5, 0.3, 0.0)),
                23,
                0,
                2,
                0,
                None,
            ),
        ];

        // 12 packed assemblies: 6 visible in front of camera, 6 far off-screen / behind camera.
        let mut packed_instances = Vec::with_capacity(12);
        let visible_positions = [
            Vec3::new(-3.0, -1.0, 0.0),
            Vec3::new(-1.0, 0.5, -1.0),
            Vec3::new(1.0, -0.5, -2.0),
            Vec3::new(3.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -3.0),
            Vec3::new(-2.0, 1.2, -1.5),
        ];
        let offscreen_positions = [
            Vec3::new(0.0, 0.0, 30.0),    // behind camera
            Vec3::new(-80.0, 0.0, 0.0),   // far left
            Vec3::new(80.0, 0.0, 0.0),    // far right
            Vec3::new(0.0, 80.0, 0.0),    // far above
            Vec3::new(0.0, -80.0, 0.0),   // far below
            Vec3::new(120.0, 40.0, 40.0), // behind & far right
        ];

        for (i, &pos) in visible_positions.iter().enumerate() {
            let proto_id = (i % 2) as u32;
            let mat_override = if i == 5 { Some(4) } else { None };
            let model = Mat4::from_translation(pos) * Mat4::from_scale(Vec3::splat(0.9));
            packed_instances.push(GpuPackedInstance::from_mat4(
                model,
                proto_id,
                mat_override,
                0,
                1,
            ));
        }
        for (i, &pos) in offscreen_positions.iter().enumerate() {
            let proto_id = (i % 2) as u32;
            let model = Mat4::from_translation(pos);
            packed_instances.push(GpuPackedInstance::from_mat4(model, proto_id, None, 0, 1));
        }

        let max_output_parts = 64u32;
        let uniforms = GpuPackedExpandUniforms::new(
            view_proj,
            packed_instances.len() as u32,
            prototypes.len() as u32,
            child_parts.len() as u32,
            max_output_parts,
        );

        let cpu_out =
            expand_packed_assemblies_cpu(&uniforms, &packed_instances, &prototypes, &child_parts);
        let gpu_out = HardwarePackedAssemblyExpander::execute_or_fallback(
            &device_wrap,
            &uniforms,
            &packed_instances,
            &prototypes,
            &child_parts,
        )
        .expect("GPU packed assembly expansion executes cleanly");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal GPU must execute cs_cull_and_expand_packed_assemblies"
            );
        }

        // 3 visible proto-0 (3*3=9) + 3 visible proto-1 (3*4=12) = 21 parts expanded.
        // 3 culled proto-0 (9) + 3 culled proto-1 (12) = 21 parts skipped by root cull!
        assert_eq!(cpu_out.stats.roots_tested, 12);
        assert_eq!(cpu_out.stats.roots_culled, 6);
        assert_eq!(cpu_out.stats.roots_visible, 6);
        assert_eq!(cpu_out.stats.parts_expanded, 21);
        assert_eq!(cpu_out.stats.parts_skipped_by_root_cull, 21);
        assert_eq!(cpu_out.stats.parts_overflow_dropped, 0);

        // Exact Metal GPU vs CPU parity on stats & indirect dispatch args.
        assert_eq!(gpu_out.stats, cpu_out.stats);
        assert_eq!(gpu_out.sw_dispatch_args, cpu_out.sw_dispatch_args);
        assert_eq!(gpu_out.sw_dispatch_args.x, 21);

        // Exact Metal GPU vs CPU parity on every composed matrix, work item, and material ID.
        let cpu_sorted = cpu_out.sorted_expanded_parts();
        let gpu_sorted = gpu_out.sorted_expanded_parts();
        assert_eq!(gpu_sorted.len(), cpu_sorted.len());
        for (g, c) in gpu_sorted.iter().zip(cpu_sorted.iter()) {
            assert_eq!(g.source_instance_index, c.source_instance_index);
            assert_eq!(g.child_part_offset, c.child_part_offset);
            assert_eq!(g.material_id, c.material_id);
            assert_eq!(g.work_item.meshlet_id, c.work_item.meshlet_id);
            assert_eq!(g.work_item.first_index, c.work_item.first_index);
            assert_eq!(g.work_item.tri_count, c.work_item.tri_count);
            assert_eq!(g.work_item.base_vertex, c.work_item.base_vertex);
            assert_eq!(g.work_item.material_id, c.work_item.material_id);
            for col in 0..4 {
                for row in 0..4 {
                    let diff = (g.visbuf_instance.model[col][row]
                        - c.visbuf_instance.model[col][row])
                        .abs();
                    assert!(
                        diff < 1e-5,
                        "matrix mismatch at ({col},{row}): gpu={} cpu={}",
                        g.visbuf_instance.model[col][row],
                        c.visbuf_instance.model[col][row]
                    );
                }
            }
        }
    }

    #[test]
    fn dirty_instance_delta_uploader_coalesces_runs_and_saves_bandwidth() {
        let initial: Vec<GpuPackedInstance> = (0..1_000)
            .map(|i| {
                GpuPackedInstance::from_mat4(
                    Mat4::from_translation(Vec3::new(i as f32, 0.0, 0.0)),
                    0,
                    None,
                    0,
                    0,
                )
            })
            .collect();

        let mut uploader = DirtyInstanceDeltaUploader::new_clean(initial);
        assert_eq!(uploader.dirty_count(), 0);

        // Mutate 4 instances out of 1,000 forming 2 contiguous runs: [10..=11] and [500..=501].
        assert!(
            uploader.mark_transform_dirty(10, Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)))
        );
        assert!(
            uploader.mark_transform_dirty(11, Mat4::from_translation(Vec3::new(4.0, 5.0, 6.0)))
        );
        assert!(
            uploader.mark_transform_dirty(500, Mat4::from_translation(Vec3::new(7.0, 8.0, 9.0)))
        );
        assert!(
            uploader.mark_transform_dirty(501, Mat4::from_translation(Vec3::new(10.0, 11.0, 12.0)))
        );

        assert_eq!(uploader.dirty_count(), 4);
        assert_eq!(uploader.coalesced_dirty_ranges(), vec![10..12, 500..502]);

        let receipt = uploader.flush_dry_run();
        assert_eq!(receipt.dirty_instances, 4);
        assert_eq!(receipt.coalesced_ranges, 2);
        assert_eq!(receipt.bytes_uploaded, 4 * size_of::<GpuPackedInstance>());
        assert_eq!(
            receipt.full_upload_bytes,
            1_000 * size_of::<GpuPackedInstance>()
        );
        let upload_fraction = receipt.bytes_uploaded as f32 / receipt.full_upload_bytes as f32;
        assert!(
            upload_fraction <= 0.02,
            "expected <= 2% uploaded bytes, got {:.4}%",
            upload_fraction * 100.0
        );
        assert!(receipt.bandwidth_saved_ratio >= 0.99);
        assert_eq!(uploader.dirty_count(), 0);
    }

    #[test]
    fn live_metal_end_to_end_zero_readback_nanite_frame_graph() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal GPU must be available for end-to-end frame graph test");
            }
            return;
        };

        let width = 64u32;
        let height = 64u32;
        let material_count = 6u32;
        let (view_proj, cam_fwd) =
            make_perspective_cam(Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 0.0), 1.0);

        let (vertices, indices) = make_unit_quad_mesh(0.45);

        // 2 multi-part prototypes with distinct materials:
        // Proto 0: 2 parts (mat 0 & mat 1)
        // Proto 1: 2 parts (mat 2 & mat 3)
        let prototypes = vec![
            GpuPackedPrototype::new([0.0, 0.0, 0.0, 1.5], 0, 2, 0, 0),
            GpuPackedPrototype::new([0.0, 0.0, 0.0, 1.5], 2, 2, 1, 2),
        ];
        let child_parts = vec![
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(-0.7, 0.0, 0.0)),
                0,
                0,
                2,
                0,
                Some(0),
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.7, 0.0, 0.0)),
                1,
                0,
                2,
                0,
                Some(1),
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(-0.7, 0.0, 0.0)),
                2,
                0,
                2,
                0,
                Some(2),
            ),
            GpuPackedChildPart::from_mat4(
                Mat4::from_translation(Vec3::new(0.7, 0.0, 0.0)),
                3,
                0,
                2,
                0,
                Some(3),
            ),
        ];

        // 6 packed assemblies:
        // - Inst 0 (visible, proto 0 -> mat 0 & mat 1)
        // - Inst 1 (visible, proto 1 -> mat 2 & mat 3)
        // - Inst 2..5 (4 off-screen assemblies -> culled at root, skipping 8 parts!)
        let initial_instances = vec![
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(-1.5, 1.2, 0.0)),
                0,
                None,
                0,
                0,
            ),
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(1.5, -1.2, 0.0)),
                1,
                None,
                0,
                0,
            ),
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(0.0, 0.0, 40.0)),
                0,
                None,
                0,
                0,
            ),
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(-90.0, 0.0, 0.0)),
                1,
                None,
                0,
                0,
            ),
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(90.0, 0.0, 0.0)),
                0,
                None,
                0,
                0,
            ),
            GpuPackedInstance::from_mat4(
                Mat4::from_translation(Vec3::new(0.0, 90.0, 0.0)),
                1,
                None,
                0,
                0,
            ),
        ];

        let mut orchestrator =
            NaniteFrameOrchestrator::new(device, AdaptiveOcclusionConfig::default());
        let scene = NaniteFrameOrchestrator::upload_scene(
            device,
            &initial_instances,
            &prototypes,
            &child_parts,
            &vertices,
            &indices,
            32,
        );
        // Initial buffer already uploaded via upload_scene, so mark clean for Frame 1.
        let mut gpu_uploader = DirtyInstanceDeltaUploader::new_clean(initial_instances.clone());
        let mut cpu_uploader = DirtyInstanceDeltaUploader::new_clean(initial_instances);
        let mut cpu_occlusion =
            AdaptiveOcclusionController::new(AdaptiveOcclusionConfig::default());

        let request = NaniteFrameRequest {
            width,
            height,
            view_proj,
            camera_pos: Vec3::new(0.0, 0.0, 10.0),
            camera_forward: cam_fwd,
            sw_config: SwRasterConfig::default(),
            material_count,
            readback_visbuffer: true,
        };

        // ---- Frame 1: Zero dirty uploads, 2 visible roots (4 parts), 4 off-screen roots ----
        let f1_gpu = orchestrator
            .execute_frame(device, queue, &scene, &mut gpu_uploader, &request)
            .expect("Frame 1 Metal zero-readback pipeline executes cleanly");
        let f1_cpu = execute_nanite_frame_cpu(
            &mut cpu_uploader,
            &prototypes,
            &child_parts,
            &vertices,
            &indices,
            32,
            &mut cpu_occlusion,
            0,
            &request,
        )
        .expect("Frame 1 CPU mirror executes cleanly");

        assert!(f1_gpu.used_hardware_gpu);
        assert_eq!(f1_gpu.delta_upload.bytes_uploaded, 0);
        assert_eq!(f1_gpu.expand_stats.roots_tested, 6);
        assert_eq!(f1_gpu.expand_stats.roots_culled, 4);
        assert_eq!(f1_gpu.expand_stats.parts_expanded, 4);
        assert_eq!(f1_gpu.expand_stats.parts_skipped_by_root_cull, 8);
        assert_eq!(f1_gpu.sw_dispatch_args.x, 4);
        assert_eq!(f1_gpu.routing_counters.sw_clusters_count, 4);
        assert!(
            f1_gpu.covered_visbuf_pixels > 40,
            "expected substantial VisBuffer coverage, got {}",
            f1_gpu.covered_visbuf_pixels
        );

        // Exact GPU vs CPU parity on VisBuffer pixel count, tile stats, and per-material indirect args!
        assert_eq!(f1_gpu.covered_visbuf_pixels, f1_cpu.covered_visbuf_pixels);
        assert_eq!(f1_gpu.tile_stats, f1_cpu.tile_stats);
        assert_eq!(f1_gpu.material_dispatch_args, f1_cpu.material_dispatch_args);
        for mat_id in 0..4 {
            assert!(
                f1_gpu.material_dispatch_args[mat_id].x > 0,
                "expected active 8x8 tiles for material {mat_id}"
            );
        }
        assert_eq!(f1_gpu.material_dispatch_args[4].x, 0);
        assert_eq!(f1_gpu.material_dispatch_args[5].x, 0);

        // ---- Frame 2: Live transform mutation bringing off-screen Inst 2 on-screen with mat override 4! ----
        let moved_inst2 = GpuPackedInstance::from_mat4(
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            0,
            Some(4),
            0,
            0,
        );
        assert!(gpu_uploader.mark_dirty(2, moved_inst2));
        assert!(cpu_uploader.mark_dirty(2, moved_inst2));

        let f2_gpu = orchestrator
            .execute_frame(device, queue, &scene, &mut gpu_uploader, &request)
            .expect("Frame 2 Metal zero-readback pipeline executes cleanly");
        let f2_cpu = execute_nanite_frame_cpu(
            &mut cpu_uploader,
            &prototypes,
            &child_parts,
            &vertices,
            &indices,
            32,
            &mut cpu_occlusion,
            1,
            &request,
        )
        .expect("Frame 2 CPU mirror executes cleanly");

        // Only 1 of 6 packed instances uploaded via delta ring!
        assert_eq!(f2_gpu.delta_upload.dirty_instances, 1);
        assert_eq!(f2_gpu.delta_upload.coalesced_ranges, 1);
        assert_eq!(
            f2_gpu.delta_upload.bytes_uploaded,
            size_of::<GpuPackedInstance>()
        );
        assert_eq!(f2_gpu.expand_stats.roots_culled, 3);
        assert_eq!(f2_gpu.expand_stats.parts_expanded, 6);
        assert_eq!(f2_gpu.sw_dispatch_args.x, 6);
        assert!(f2_gpu.covered_visbuf_pixels > f1_gpu.covered_visbuf_pixels);

        // Material 4 is now active on GPU from the live delta-uploaded instance!
        assert!(
            f2_gpu.material_dispatch_args[4].x > 0,
            "expected material 4 to have active tiles after Frame 2 live transform mutation"
        );
        assert_eq!(f2_gpu.material_dispatch_args[5].x, 0);

        // Exact Metal GPU vs CPU parity on Frame 2!
        assert_eq!(f2_gpu.covered_visbuf_pixels, f2_cpu.covered_visbuf_pixels);
        assert_eq!(f2_gpu.tile_stats, f2_cpu.tile_stats);
        assert_eq!(f2_gpu.material_dispatch_args, f2_cpu.material_dispatch_args);
        assert_eq!(
            f2_gpu.occlusion_decision.mode,
            f2_cpu.occlusion_decision.mode
        );
    }
}
