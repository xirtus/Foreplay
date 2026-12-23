// SPDX-License-Identifier: MPL-2.0
//! GPU-Compacted `MultiMesh3D` Indirect Instancing (`MPL-2.0`).
//!
//! `Mirrors MultiMesh (scene/resources/multimesh.h/.cpp)` while upgrading from CPU-submitted
//! unculled instanced draws to a GPU-first indirect compaction pipeline:
//! - **Packed `3x4` Affine Transforms ([`AffineTransform3x4`], 48 B):** Row-major 3×`vec4<f32>`
//!   storage layout (`25%` smaller than `Mat4`), supporting non-uniform scale, rotation, shear,
//!   and conservative local-to-world bounding sphere transformation in 3 dot products.
//! - **Per-Instance `COLOR` & `INSTANCE_CUSTOM` ([`MultiMeshInstanceGpu`], 80 B):** Packs the
//!   `3x4` affine transform alongside linear RGBA `color: [f32; 4]` and arbitrary user shader
//!   payload `custom_data: [f32; 4]` matching Godot's `COLOR` and `INSTANCE_CUSTOM` semantics.
//! - **GPU Compute Frustum / Distance / Multi-LOD Culling (`MULTIMESH_CULL_WGSL`):** Single
//!   `@workgroup_size(64, 1, 1)` compute pass testing each active instance against the 6 camera
//!   frustum planes, min/max distance, optional zero-alpha/zero-scale discard, and up to
//!   [`MAX_MULTIMESH_LODS`] (4) LOD distance thresholds (with `lod_bias`).
//! - **Atomic Stream Compaction ([`DrawIndexedIndirectArgs`] + Remap Buffer):** Surviving
//!   instances atomically increment `indirect_draws[lod].instance_count` and write their original
//!   instance index into `visible_remap[first_instance + slot]`, driving zero-CPU
//!   `draw_indexed_indirect` / `multi_draw_indexed_indirect` passes (`MULTIMESH_DRAW_WGSL`).
//! - **Incremental Dirty-Range Upload ([`MultiMesh3D`]):** Tracks modified instance ranges so
//!   streaming updates upload only touched instances instead of re-uploading the full buffer.

use std::ops::Range;
use std::time::Instant;

use bevy_math::{Mat4, Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_scratch::{
    ComputeBinding, copy_mapped_pod_into, create_buffer_bind_group, create_compute_bgl,
    create_compute_pipelines, create_readback_buffer, create_storage_buffer,
    create_storage_init_buffer, encode_compute_pass, map_and_wait_read_buffers,
};
use crate::pipeline::Frustum;
use crate::wgpu_backend::RenderHardwareError;

/// Maximum LOD tiers supported per `MultiMesh3D` indirect batch.
pub const MAX_MULTIMESH_LODS: usize = 4;

/// Compute workgroup size (`64` threads per workgroup) for `cs_cull_multimesh_indirect`.
pub const MULTIMESH_CULL_WORKGROUP_SIZE: u32 = 64;

/// Cull flag: test conservative world-space bounding sphere against the 6 frustum planes.
pub const MULTIMESH_CULL_FLAG_FRUSTUM: u32 = 1 << 0;

/// Cull flag: test camera-to-instance distance against `[min_cull_distance, max_cull_distance]`.
pub const MULTIMESH_CULL_FLAG_DISTANCE: u32 = 1 << 1;

/// Cull flag: discard instances whose `color[3]` (alpha) is `<= 0.0`.
pub const MULTIMESH_CULL_FLAG_SKIP_ZERO_ALPHA: u32 = 1 << 2;

/// Cull flag: discard degenerate zero-scale instances (`max_axis_scale <= 1e-6`).
pub const MULTIMESH_CULL_FLAG_SKIP_ZERO_SCALE: u32 = 1 << 3;

/// Default cull flags (frustum + distance + degenerate zero-scale rejection).
pub const MULTIMESH_CULL_FLAGS_DEFAULT: u32 = MULTIMESH_CULL_FLAG_FRUSTUM
    | MULTIMESH_CULL_FLAG_DISTANCE
    | MULTIMESH_CULL_FLAG_SKIP_ZERO_SCALE;

// ============================================================================
// 1. GPU-Shared ABI Structs (48 B / 80 B / 20 B / 176 B)
// ============================================================================

/// Packed `3x4` row-major affine 3D transform (`48` bytes, 16-byte WGSL aligned).
///
/// Row layout matches Godot's GPU `Transform3D` packing:
/// - `row0 = [m00, m01, m02, tx]`
/// - `row1 = [m10, m11, m12, ty]`
/// - `row2 = [m20, m21, m22, tz]`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct AffineTransform3x4 {
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
}

impl Default for AffineTransform3x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl AffineTransform3x4 {
    /// Identity `3x4` affine transform.
    pub const IDENTITY: Self = Self {
        row0: [1.0, 0.0, 0.0, 0.0],
        row1: [0.0, 1.0, 0.0, 0.0],
        row2: [0.0, 0.0, 1.0, 0.0],
    };

    /// Pack a column-major `bevy_math::Mat4` into a `3x4` row-major affine transform.
    #[inline]
    #[must_use]
    pub fn from_mat4(m: Mat4) -> Self {
        Self {
            row0: [m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x],
            row1: [m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y],
            row2: [m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z],
        }
    }

    /// Construct directly from translation, rotation quaternion, and non-uniform scale.
    #[inline]
    #[must_use]
    pub fn from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self::from_mat4(Mat4::from_scale_rotation_translation(
            scale,
            rotation,
            translation,
        ))
    }

    /// Construct a pure translation transform with unit scale and identity rotation.
    #[inline]
    #[must_use]
    pub const fn from_translation(t: Vec3) -> Self {
        Self {
            row0: [1.0, 0.0, 0.0, t.x],
            row1: [0.0, 1.0, 0.0, t.y],
            row2: [0.0, 0.0, 1.0, t.z],
        }
    }

    /// Unpack back to a full `4x4` column-major `Mat4` (bottom row `[0, 0, 0, 1]`).
    #[inline]
    #[must_use]
    pub const fn to_mat4(self) -> Mat4 {
        Mat4::from_cols(
            Vec4::new(self.row0[0], self.row1[0], self.row2[0], 0.0),
            Vec4::new(self.row0[1], self.row1[1], self.row2[1], 0.0),
            Vec4::new(self.row0[2], self.row1[2], self.row2[2], 0.0),
            Vec4::new(self.row0[3], self.row1[3], self.row2[3], 1.0),
        )
    }

    /// Extract world-space translation `[tx, ty, tz]`.
    #[inline]
    #[must_use]
    pub const fn translation(self) -> Vec3 {
        Vec3::new(self.row0[3], self.row1[3], self.row2[3])
    }

    /// Transform a local-space 3D point into world space using 3 dot products.
    #[inline]
    #[must_use]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * p.x + self.row0[1] * p.y + self.row0[2] * p.z + self.row0[3],
            self.row1[0] * p.x + self.row1[1] * p.y + self.row1[2] * p.z + self.row1[3],
            self.row2[0] * p.x + self.row2[1] * p.y + self.row2[2] * p.z + self.row2[3],
        )
    }

    /// Transform a local-space direction vector (ignores translation).
    #[inline]
    #[must_use]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * v.x + self.row0[1] * v.y + self.row0[2] * v.z,
            self.row1[0] * v.x + self.row1[1] * v.y + self.row1[2] * v.z,
            self.row2[0] * v.x + self.row2[1] * v.y + self.row2[2] * v.z,
        )
    }

    /// Maximum column Euclidean norm (`max(||col0||, ||col1||, ||col2||)`), used to scale a local
    /// bounding sphere radius conservatively into world space (mirrors WGSL exactly).
    #[inline]
    #[must_use]
    pub fn max_axis_scale(self) -> f32 {
        let c0_sq =
            self.row0[0] * self.row0[0] + self.row1[0] * self.row1[0] + self.row2[0] * self.row2[0];
        let c1_sq =
            self.row0[1] * self.row0[1] + self.row1[1] * self.row1[1] + self.row2[1] * self.row2[1];
        let c2_sq =
            self.row0[2] * self.row0[2] + self.row1[2] * self.row1[2] + self.row2[2] * self.row2[2];
        c0_sq.max(c1_sq).max(c2_sq).sqrt()
    }

    /// Transform a local bounding sphere `(center, radius)` into a world-space bounding sphere.
    #[inline]
    #[must_use]
    pub fn transform_sphere(self, local_center: Vec3, local_radius: f32) -> (Vec3, f32) {
        let world_center = self.transform_point(local_center);
        let world_radius = local_radius.max(0.0) * self.max_axis_scale();
        (world_center, world_radius)
    }
}

/// Packed GPU storage record for one `MultiMesh3D` instance (`80` bytes = 5 × `vec4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MultiMeshInstanceGpu {
    /// Packed `3x4` affine world transform (`48` bytes).
    pub transform: AffineTransform3x4,
    /// Per-instance linear RGBA `COLOR` (`16` bytes).
    pub color: [f32; 4],
    /// Per-instance `INSTANCE_CUSTOM` payload (`16` bytes).
    pub custom_data: [f32; 4],
}

impl Default for MultiMeshInstanceGpu {
    fn default() -> Self {
        Self {
            transform: AffineTransform3x4::IDENTITY,
            color: [1.0, 1.0, 1.0, 1.0],
            custom_data: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

impl MultiMeshInstanceGpu {
    /// Construct an instance from a `3x4` affine transform, `color`, and `INSTANCE_CUSTOM` data.
    #[inline]
    #[must_use]
    pub const fn new(
        transform: AffineTransform3x4,
        color: [f32; 4],
        custom_data: [f32; 4],
    ) -> Self {
        Self {
            transform,
            color,
            custom_data,
        }
    }
}

/// Hardware `DrawIndexedIndirectArgs` layout (`20` bytes) written by GPU compute compaction and
/// consumed directly by `wgpu::RenderPass::draw_indexed_indirect` / `multi_draw_indexed_indirect`.
///
/// Field layout is bit-for-bit identical to `wgpu::util::DrawIndexedIndirectArgs`
/// (`vertex_count` occupies byte offset 0, corresponding to hardware indexed element count).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    /// Number of indexed vertices (indices) drawn by this LOD mesh.
    pub vertex_count: u32,
    /// Number of surviving visible instances (atomically incremented by `cs_cull_multimesh_indirect`).
    pub instance_count: u32,
    /// First index within the bound index buffer.
    pub first_index: u32,
    /// Signed base vertex offset added to each fetched index.
    pub base_vertex: i32,
    /// Base instance offset into the LOD-partitioned visible-instance remap buffer.
    pub first_instance: u32,
}

impl DrawIndexedIndirectArgs {
    /// Construct a zeroed-`instance_count` indirect draw template for one LOD tier.
    #[inline]
    #[must_use]
    pub const fn template(
        vertex_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Self {
        Self {
            vertex_count,
            instance_count: 0,
            first_index,
            base_vertex,
            first_instance,
        }
    }

    /// Convert to `wgpu::util::DrawIndexedIndirectArgs` (zero-cost identical 20-byte layout).
    #[inline]
    #[must_use]
    pub const fn to_wgpu(self) -> wgpu::util::DrawIndexedIndirectArgs {
        wgpu::util::DrawIndexedIndirectArgs {
            index_count: self.vertex_count,
            instance_count: self.instance_count,
            first_index: self.first_index,
            base_vertex: self.base_vertex,
            first_instance: self.first_instance,
        }
    }

    /// Convert from `wgpu::util::DrawIndexedIndirectArgs`.
    #[inline]
    #[must_use]
    pub const fn from_wgpu(args: wgpu::util::DrawIndexedIndirectArgs) -> Self {
        Self {
            vertex_count: args.index_count,
            instance_count: args.instance_count,
            first_index: args.first_index,
            base_vertex: args.base_vertex,
            first_instance: args.first_instance,
        }
    }
}

/// Geometry & distance threshold descriptor for one `MultiMesh3D` LOD tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiMeshLodDesc {
    /// Indexed vertex count (`index_count`) in the shared mesh index buffer.
    pub vertex_count: u32,
    /// First index offset in the shared mesh index buffer.
    pub first_index: u32,
    /// Base vertex offset added to each index.
    pub base_vertex: i32,
    /// Maximum camera distance (meters, scaled by `lod_bias`) for this LOD tier.
    pub max_distance: f32,
}

impl MultiMeshLodDesc {
    #[inline]
    #[must_use]
    pub const fn new(
        vertex_count: u32,
        first_index: u32,
        base_vertex: i32,
        max_distance: f32,
    ) -> Self {
        Self {
            vertex_count,
            first_index,
            base_vertex,
            max_distance,
        }
    }
}

/// Uniform block for `cs_cull_multimesh_indirect` (`176` bytes = 11 × `vec4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MultiMeshCullUniforms {
    /// Six normalized frustum planes `[nx, ny, nz, d]` (`dot(n, c) + d >= -r` is visible).
    pub frustum_planes: [[f32; 4]; 6],
    /// `xyz` = camera world position, `w` = minimum cull distance (meters, default `0.0`).
    pub camera_pos_min_dist: [f32; 4],
    /// `xyz` = local mesh bounding sphere center, `w` = local bounding sphere radius.
    pub local_bounds_center_radius: [f32; 4],
    /// Monotonic max distance per LOD `[lod0, lod1, lod2, lod3]`.
    pub lod_max_distances: [f32; 4],
    /// `[active_instance_count, lod_count, lod_stride, flags]`.
    pub counts_flags: [u32; 4],
    /// `[max_cull_distance, lod_bias, pad0, pad1]`.
    pub extra_params: [f32; 4],
}

impl MultiMeshCullUniforms {
    /// Build GPU cull uniforms from a camera [`Frustum`], camera world position, and [`MultiMesh3D`].
    #[must_use]
    pub fn from_frustum_and_multimesh(
        frustum: &Frustum,
        camera_pos: Vec3,
        multimesh: &MultiMesh3D,
    ) -> Self {
        let mut planes = [[0.0_f32; 4]; 6];
        for (dst, p) in planes.iter_mut().zip(frustum.planes.iter()) {
            *dst = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let lod_count = (multimesh.lods.len().clamp(1, MAX_MULTIMESH_LODS)) as u32;
        let mut lod_max_distances = [f32::MAX; MAX_MULTIMESH_LODS];
        let mut last_dist = 0.0_f32;
        for (i, lod) in multimesh.lods.iter().take(MAX_MULTIMESH_LODS).enumerate() {
            last_dist = lod.max_distance.max(last_dist);
            lod_max_distances[i] = last_dist;
        }
        for slot in lod_max_distances.iter_mut().skip(lod_count as usize) {
            *slot = last_dist;
        }

        let max_cull_distance = multimesh
            .max_cull_distance
            .map_or(last_dist, |cap| cap.min(last_dist));
        let active_count = multimesh.active_instance_count() as u32;
        let lod_stride = (multimesh.instances.len() as u32).max(1);

        Self {
            frustum_planes: planes,
            camera_pos_min_dist: [
                camera_pos.x,
                camera_pos.y,
                camera_pos.z,
                multimesh.min_cull_distance.max(0.0),
            ],
            local_bounds_center_radius: [
                multimesh.local_bounds_center.x,
                multimesh.local_bounds_center.y,
                multimesh.local_bounds_center.z,
                multimesh.local_bounds_radius.max(0.0),
            ],
            lod_max_distances,
            counts_flags: [active_count, lod_count, lod_stride, multimesh.cull_flags],
            extra_params: [
                max_cull_distance.max(0.0),
                multimesh.lod_bias.max(1e-4),
                0.0,
                0.0,
            ],
        }
    }

    /// Build the `[DrawIndexedIndirectArgs; 4]` reset templates partitioned by `lod_stride`.
    #[must_use]
    pub fn indirect_templates(
        &self,
        multimesh: &MultiMesh3D,
    ) -> [DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS] {
        let stride = self.counts_flags[2].max(1);
        let mut out = [DrawIndexedIndirectArgs::default(); MAX_MULTIMESH_LODS];
        for (i, lod) in multimesh.lods.iter().take(MAX_MULTIMESH_LODS).enumerate() {
            out[i] = DrawIndexedIndirectArgs::template(
                lod.vertex_count,
                lod.first_index,
                lod.base_vertex,
                (i as u32).saturating_mul(stride),
            );
        }
        out
    }
}

// ============================================================================
// 2. High-Level MultiMesh3D Container with Dirty-Range Tracking
// ============================================================================

/// Godot-inspired `MultiMesh3D` container backed by packed `3x4` affine transforms, per-instance
/// `COLOR`, per-instance `INSTANCE_CUSTOM`, multi-LOD geometry slices, and incremental dirty-range
/// tracking for zero-overhead GPU streaming.
#[derive(Clone, Debug)]
pub struct MultiMesh3D {
    instances: Vec<MultiMeshInstanceGpu>,
    visible_instance_count: Option<usize>,
    local_bounds_center: Vec3,
    local_bounds_radius: f32,
    lods: Vec<MultiMeshLodDesc>,
    min_cull_distance: f32,
    max_cull_distance: Option<f32>,
    lod_bias: f32,
    cull_flags: u32,
    dirty_range: Option<Range<usize>>,
}

impl MultiMesh3D {
    /// Allocate a `MultiMesh3D` holding `instance_count` identity instances and a single default LOD.
    #[must_use]
    pub fn new(instance_count: usize, lods: Vec<MultiMeshLodDesc>) -> Self {
        let lods = if lods.is_empty() {
            vec![MultiMeshLodDesc::new(36, 0, 0, 500.0)]
        } else {
            lods.into_iter().take(MAX_MULTIMESH_LODS).collect()
        };
        let dirty_range = if instance_count > 0 {
            Some(0..instance_count)
        } else {
            None
        };
        Self {
            instances: vec![MultiMeshInstanceGpu::default(); instance_count],
            visible_instance_count: None,
            local_bounds_center: Vec3::ZERO,
            local_bounds_radius: 1.0,
            lods,
            min_cull_distance: 0.0,
            max_cull_distance: None,
            lod_bias: 1.0,
            cull_flags: MULTIMESH_CULL_FLAGS_DEFAULT,
            dirty_range,
        }
    }

    /// Total allocated instance capacity.
    #[inline]
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// Effective instance count submitted to GPU culling (`visible_instance_count` clamped to capacity).
    #[inline]
    #[must_use]
    pub fn active_instance_count(&self) -> usize {
        self.visible_instance_count
            .map_or(self.instances.len(), |v| v.min(self.instances.len()))
    }

    /// Override active visible instance count (mirrors Godot `MultiMesh::set_visible_instance_count`,
    /// where `None` corresponds to `-1` = all instances).
    pub fn set_visible_instance_count(&mut self, count: Option<usize>) {
        self.visible_instance_count = count;
    }

    /// Configure local mesh bounding sphere used during GPU frustum culling.
    pub fn set_local_bounds_sphere(&mut self, center: Vec3, radius: f32) {
        self.local_bounds_center = center;
        self.local_bounds_radius = radius.max(0.0);
    }

    /// Derive a conservative local bounding sphere directly from a local-space mesh AABB.
    pub fn set_local_bounds_aabb(&mut self, min: Vec3, max: Vec3) {
        let center = (min + max) * 0.5;
        let radius = ((max - min) * 0.5).length();
        self.set_local_bounds_sphere(center, radius);
    }

    /// Set minimum and optional maximum cull distances (meters).
    pub fn set_cull_distances(&mut self, min_distance: f32, max_distance: Option<f32>) {
        self.min_cull_distance = min_distance.max(0.0);
        self.max_cull_distance = max_distance.map(|d| d.max(0.0));
    }

    /// Set LOD distance bias (`> 1.0` shifts to coarser LODs earlier; `< 1.0` keeps higher detail longer).
    pub fn set_lod_bias(&mut self, bias: f32) {
        self.lod_bias = bias.max(1e-4);
    }

    /// Configure GPU culling feature bitmask (`MULTIMESH_CULL_FLAG_*`).
    pub fn set_cull_flags(&mut self, flags: u32) {
        self.cull_flags = flags;
    }

    /// Replace LOD tier descriptors (clamped to `1..=MAX_MULTIMESH_LODS`).
    pub fn set_lods(&mut self, lods: Vec<MultiMeshLodDesc>) {
        if !lods.is_empty() {
            self.lods = lods.into_iter().take(MAX_MULTIMESH_LODS).collect();
        }
    }

    /// Read configured LOD tiers.
    #[inline]
    #[must_use]
    pub fn lods(&self) -> &[MultiMeshLodDesc] {
        &self.lods
    }

    /// Set instance `index` world transform from a `4x4` `Mat4` (packed to `3x4` affine).
    pub fn set_instance_transform(&mut self, index: usize, transform: Mat4) {
        self.set_instance_affine(index, AffineTransform3x4::from_mat4(transform));
    }

    /// Set instance `index` packed `3x4` affine transform directly.
    pub fn set_instance_affine(&mut self, index: usize, transform: AffineTransform3x4) {
        if let Some(inst) = self.instances.get_mut(index) {
            inst.transform = transform;
            self.mark_dirty(index);
        }
    }

    /// Set per-instance linear RGBA `COLOR`.
    pub fn set_instance_color(&mut self, index: usize, color: [f32; 4]) {
        if let Some(inst) = self.instances.get_mut(index) {
            inst.color = color;
            self.mark_dirty(index);
        }
    }

    /// Set per-instance `INSTANCE_CUSTOM` (`[f32; 4]`).
    pub fn set_instance_custom_data(&mut self, index: usize, custom_data: [f32; 4]) {
        if let Some(inst) = self.instances.get_mut(index) {
            inst.custom_data = custom_data;
            self.mark_dirty(index);
        }
    }

    /// Set transform, color, and `INSTANCE_CUSTOM` in a single write.
    pub fn set_instance(
        &mut self,
        index: usize,
        transform: AffineTransform3x4,
        color: [f32; 4],
        custom_data: [f32; 4],
    ) {
        if let Some(inst) = self.instances.get_mut(index) {
            inst.transform = transform;
            inst.color = color;
            inst.custom_data = custom_data;
            self.mark_dirty(index);
        }
    }

    /// Access packed GPU-ready instance slice.
    #[inline]
    #[must_use]
    pub fn instances(&self) -> &[MultiMeshInstanceGpu] {
        &self.instances
    }

    /// Modified instance range awaiting incremental GPU upload.
    #[inline]
    #[must_use]
    pub fn dirty_range(&self) -> Option<Range<usize>> {
        self.dirty_range.clone()
    }

    /// Clear dirty range after uploading to GPU.
    pub fn clear_dirty(&mut self) {
        self.dirty_range = None;
    }

    fn mark_dirty(&mut self, index: usize) {
        let next = index..(index + 1);
        self.dirty_range = Some(match &self.dirty_range {
            Some(existing) => existing.start.min(next.start)..existing.end.max(next.end),
            None => next,
        });
    }
}

// ============================================================================
// 3. CPU Reference Culler (Exact Parity Mirror of WGSL Compute Shader)
// ============================================================================

/// Output of a CPU or GPU `MultiMesh3D` culling & stream compaction pass.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiMeshCullResult {
    /// Active LOD tier count (`1..=4`).
    pub lod_count: usize,
    /// Indirect draw commands for LOD `0..4` (`instance_count` compacted by GPU/CPU).
    pub indirect_draws: [DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS],
    /// Compacted visible original-instance indices per LOD (`visible_remap` slices).
    pub lod_visible_indices: [Vec<u32>; MAX_MULTIMESH_LODS],
    /// Measured GPU dispatch + sync wall-clock time in milliseconds (`0.0` for CPU reference).
    pub gpu_elapsed_ms: f64,
}

impl MultiMeshCullResult {
    /// Surviving visible instance count for LOD tier `lod`.
    #[inline]
    #[must_use]
    pub fn lod_instance_count(&self, lod: usize) -> u32 {
        self.indirect_draws.get(lod).map_or(0, |d| d.instance_count)
    }

    /// Total surviving instances across all active LOD tiers.
    #[inline]
    #[must_use]
    pub fn total_visible(&self) -> u32 {
        self.indirect_draws
            .iter()
            .take(self.lod_count)
            .fold(0u32, |acc, d| acc.saturating_add(d.instance_count))
    }
}

/// Deterministic CPU reference mirror of `cs_cull_multimesh_indirect`.
#[must_use]
pub fn cull_multimesh_cpu(
    instances: &[MultiMeshInstanceGpu],
    uniforms: &MultiMeshCullUniforms,
    lod_templates: &[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS],
) -> MultiMeshCullResult {
    let active_count = (uniforms.counts_flags[0] as usize).min(instances.len());
    let lod_count = (uniforms.counts_flags[1] as usize).clamp(1, MAX_MULTIMESH_LODS);
    let lod_stride = uniforms.counts_flags[2].max(1) as usize;
    let flags = uniforms.counts_flags[3];

    let cam_pos = Vec3::new(
        uniforms.camera_pos_min_dist[0],
        uniforms.camera_pos_min_dist[1],
        uniforms.camera_pos_min_dist[2],
    );
    let min_dist = uniforms.camera_pos_min_dist[3].max(0.0);
    let max_dist = uniforms.extra_params[0].max(0.0);
    let lod_bias = uniforms.extra_params[1].max(1e-4);

    let local_center = Vec3::new(
        uniforms.local_bounds_center_radius[0],
        uniforms.local_bounds_center_radius[1],
        uniforms.local_bounds_center_radius[2],
    );
    let local_radius = uniforms.local_bounds_center_radius[3].max(0.0);

    let mut indirect_draws = *lod_templates;
    for draw in &mut indirect_draws {
        draw.instance_count = 0;
    }
    let mut lod_visible_indices: [Vec<u32>; MAX_MULTIMESH_LODS] = Default::default();

    for (idx, inst) in instances.iter().take(active_count).enumerate() {
        // Optional zero-alpha discard.
        if (flags & MULTIMESH_CULL_FLAG_SKIP_ZERO_ALPHA) != 0 && inst.color[3] <= 0.0 {
            continue;
        }

        let max_scale = inst.transform.max_axis_scale();
        if (flags & MULTIMESH_CULL_FLAG_SKIP_ZERO_SCALE) != 0 && max_scale <= 1e-6 {
            continue;
        }

        let world_center = inst.transform.transform_point(local_center);
        let world_radius = local_radius * max_scale;

        // Distance culling + LOD selection.
        let delta = world_center - cam_pos;
        let dist_sq = delta.length_squared();
        let dist = dist_sq.sqrt();
        if (flags & MULTIMESH_CULL_FLAG_DISTANCE) != 0 && (dist < min_dist || dist > max_dist) {
            continue;
        }

        // 6-plane frustum culling.
        if (flags & MULTIMESH_CULL_FLAG_FRUSTUM) != 0 {
            let mut inside = true;
            for plane in &uniforms.frustum_planes {
                let signed_dist = plane[0] * world_center.x
                    + plane[1] * world_center.y
                    + plane[2] * world_center.z
                    + plane[3];
                if signed_dist < -world_radius {
                    inside = false;
                    break;
                }
            }
            if !inside {
                continue;
            }
        }

        // Select first LOD tier whose max_distance covers `biased_dist`.
        let biased_dist = dist * lod_bias;
        let mut selected_lod = lod_count;
        for lod in 0..lod_count {
            if biased_dist <= uniforms.lod_max_distances[lod] {
                selected_lod = lod;
                break;
            }
        }
        if selected_lod >= lod_count {
            continue;
        }

        let slot = indirect_draws[selected_lod].instance_count as usize;
        indirect_draws[selected_lod].instance_count += 1;
        if slot < lod_stride {
            lod_visible_indices[selected_lod].push(idx as u32);
        }
    }

    MultiMeshCullResult {
        lod_count,
        indirect_draws,
        lod_visible_indices,
        gpu_elapsed_ms: 0.0,
    }
}

// ============================================================================
// 4. WGSL Compute Culling & Indirect Instanced Draw Shaders
// ============================================================================

/// WGSL GPU compute shader performing frustum + distance + multi-LOD culling over packed `3x4`
/// affine `MultiMesh3D` instances and compacting surviving indices into `visible_remap` +
/// `DrawIndexedIndirectArgs` (`@workgroup_size(64, 1, 1)`).
pub const MULTIMESH_CULL_WGSL: &str = r#"
const FLAG_FRUSTUM: u32 = 1u;
const FLAG_DISTANCE: u32 = 2u;
const FLAG_SKIP_ZERO_ALPHA: u32 = 4u;
const FLAG_SKIP_ZERO_SCALE: u32 = 8u;

struct MultiMeshInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    color: vec4<f32>,
    custom_data: vec4<f32>,
};

struct DrawIndexedIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct MultiMeshCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_min_dist: vec4<f32>,
    local_bounds_center_radius: vec4<f32>,
    lod_max_distances: vec4<f32>,
    counts_flags: vec4<u32>,
    extra_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cull: MultiMeshCullUniforms;
@group(0) @binding(1) var<storage, read> instances: array<MultiMeshInstance>;
@group(0) @binding(2) var<storage, read_write> indirect_draws: array<DrawIndexedIndirectArgsAtomic>;
@group(0) @binding(3) var<storage, read_write> visible_remap: array<u32>;

fn affine_transform_point(inst: MultiMeshInstance, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(inst.row0.xyz, p) + inst.row0.w,
        dot(inst.row1.xyz, p) + inst.row1.w,
        dot(inst.row2.xyz, p) + inst.row2.w,
    );
}

fn affine_max_axis_scale(inst: MultiMeshInstance) -> f32 {
    let c0 = vec3<f32>(inst.row0.x, inst.row1.x, inst.row2.x);
    let c1 = vec3<f32>(inst.row0.y, inst.row1.y, inst.row2.y);
    let c2 = vec3<f32>(inst.row0.z, inst.row1.z, inst.row2.z);
    let max_sq = max(dot(c0, c0), max(dot(c1, c1), dot(c2, c2)));
    return sqrt(max_sq);
}

fn lod_max_dist(dists: vec4<f32>, lod: u32) -> f32 {
    switch (lod) {
        case 0u: { return dists.x; }
        case 1u: { return dists.y; }
        case 2u: { return dists.z; }
        default: { return dists.w; }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_multimesh_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let active_count = u_cull.counts_flags.x;
    if (idx >= active_count || idx >= arrayLength(&instances)) {
        return;
    }

    let inst = instances[idx];
    let flags = u_cull.counts_flags.w;

    if ((flags & FLAG_SKIP_ZERO_ALPHA) != 0u && inst.color.a <= 0.0) {
        return;
    }

    let max_scale = affine_max_axis_scale(inst);
    if ((flags & FLAG_SKIP_ZERO_SCALE) != 0u && max_scale <= 1e-6) {
        return;
    }

    let local_center = u_cull.local_bounds_center_radius.xyz;
    let local_radius = max(u_cull.local_bounds_center_radius.w, 0.0);
    let world_center = affine_transform_point(inst, local_center);
    let world_radius = local_radius * max_scale;

    let cam_pos = u_cull.camera_pos_min_dist.xyz;
    let min_dist = max(u_cull.camera_pos_min_dist.w, 0.0);
    let max_dist = max(u_cull.extra_params.x, 0.0);
    let delta = world_center - cam_pos;
    let dist = length(delta);

    if ((flags & FLAG_DISTANCE) != 0u && (dist < min_dist || dist > max_dist)) {
        return;
    }

    if ((flags & FLAG_FRUSTUM) != 0u) {
        for (var p: u32 = 0u; p < 6u; p = p + 1u) {
            let plane = u_cull.frustum_planes[p];
            let signed_dist = dot(plane.xyz, world_center) + plane.w;
            if (signed_dist < -world_radius) {
                return;
            }
        }
    }

    let lod_count = clamp(u_cull.counts_flags.y, 1u, 4u);
    let lod_bias = max(u_cull.extra_params.y, 1e-4);
    let biased_dist = dist * lod_bias;

    var selected_lod: u32 = lod_count;
    for (var l: u32 = 0u; l < lod_count; l = l + 1u) {
        if (biased_dist <= lod_max_dist(u_cull.lod_max_distances, l)) {
            selected_lod = l;
            break;
        }
    }
    if (selected_lod >= lod_count) {
        return;
    }

    let slot = atomicAdd(&indirect_draws[selected_lod].instance_count, 1u);
    let lod_stride = u_cull.counts_flags.z;
    let base_out = indirect_draws[selected_lod].first_instance;
    let write_idx = base_out + slot;
    if (slot < lod_stride && write_idx < arrayLength(&visible_remap)) {
        visible_remap[write_idx] = idx;
    }
}
"#;

/// Companion WGSL instanced render shader consuming the GPU-compacted `visible_remap` buffer and
/// packed `3x4` `MultiMeshInstance` storage buffer (exposing `COLOR` and `INSTANCE_CUSTOM`).
pub const MULTIMESH_DRAW_WGSL: &str = r#"
struct MultiMeshCameraUniforms {
    view_proj: mat4x4<f32>,
    remap_base_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct MultiMeshInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    color: vec4<f32>,
    custom_data: vec4<f32>,
};

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) custom_data: vec4<f32>,
    @location(2) world_normal: vec3<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: MultiMeshCameraUniforms;
@group(0) @binding(1) var<storage, read> instances: array<MultiMeshInstance>;
@group(0) @binding(2) var<storage, read> visible_remap: array<u32>;

@vertex
fn vs_multimesh_indirect(
    in: VertexIn,
    @builtin(instance_index) instance_index: u32,
) -> VertexOut {
    let orig_idx = visible_remap[u_cam.remap_base_offset + instance_index];
    let inst = instances[orig_idx];

    let world_pos = vec3<f32>(
        dot(inst.row0.xyz, in.position) + inst.row0.w,
        dot(inst.row1.xyz, in.position) + inst.row1.w,
        dot(inst.row2.xyz, in.position) + inst.row2.w,
    );
    let world_normal = normalize(vec3<f32>(
        dot(inst.row0.xyz, in.normal),
        dot(inst.row1.xyz, in.normal),
        dot(inst.row2.xyz, in.normal),
    ));

    var out: VertexOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = inst.color;
    out.custom_data = inst.custom_data;
    out.world_normal = world_normal;
    return out;
}

@fragment
fn fs_multimesh_indirect(in: VertexOut) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.4, 0.85, 0.35));
    let ndl = max(dot(normalize(in.world_normal), light_dir), 0.25);
    // Modulate linear instance COLOR with INSTANCE_CUSTOM.r emissive/tint boost.
    let boost = 1.0 + max(in.custom_data.x, 0.0);
    let rgb = clamp(in.color.rgb * ndl * boost, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, in.color.a);
}
"#;

// ============================================================================
// 5. Hardware wgpu 30 MultiMesh Compute Culling & Indirect Buffer Runner
// ============================================================================

/// Reusable hardware `wgpu 30` GPU compute culler and indirect buffer owner for a [`MultiMesh3D`].
///
/// Keeps the packed `3x4` + `COLOR` + `INSTANCE_CUSTOM` buffer and readback staging buffers
/// resident in VRAM so per-frame culling performs **0 GPU buffer allocations**.
#[derive(Debug)]
pub struct MultiMeshIndirectGpu {
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    indirect_buffer: wgpu::Buffer,
    visible_remap_buffer: wgpu::Buffer,
    indirect_staging: wgpu::Buffer,
    remap_staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_capacity: u32,
    lod_stride: u32,
}

impl MultiMeshIndirectGpu {
    /// Allocate GPU storage/indirect/staging buffers and compile `cs_cull_multimesh_indirect`.
    pub fn new(
        device: &wgpu::Device,
        instances: &[MultiMeshInstanceGpu],
        initial_uniforms: &MultiMeshCullUniforms,
        lod_templates: &[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS],
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, RenderHardwareError> {
        let instance_capacity = (instances.len() as u32).max(1);
        let lod_stride = initial_uniforms.counts_flags[2].max(instance_capacity);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bind_group_layout = create_compute_bgl(
            device,
            "multimesh_cull_bgl",
            &[
                ComputeBinding::Uniform,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRw,
                ComputeBinding::StorageRw,
            ],
        );
        let pipeline = create_compute_pipelines(
            device,
            "multimesh_indirect_cull_wgsl",
            MULTIMESH_CULL_WGSL,
            &bind_group_layout,
            &["cs_cull_multimesh_indirect"],
            pipeline_cache,
        )
        .pop()
        .expect("single compute pipeline");

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(RenderHardwareError::ShaderCompilation(format!(
                "cs_cull_multimesh_indirect validation failed: {err}"
            )));
        }

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multimesh_cull_uniforms"),
            contents: bytemuck::bytes_of(initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_instance = [MultiMeshInstanceGpu::default()];
        let instance_slice = if instances.is_empty() {
            &dummy_instance[..]
        } else {
            instances
        };
        let instance_buffer = create_storage_init_buffer(
            device,
            "multimesh_instances_3x4",
            instance_slice,
            wgpu::BufferUsages::COPY_DST,
        );
        let indirect_buffer = create_storage_init_buffer(
            device,
            "multimesh_indirect_draw_args",
            lod_templates,
            wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );

        let remap_bytes = (lod_stride as u64)
            .saturating_mul(MAX_MULTIMESH_LODS as u64)
            .saturating_mul(std::mem::size_of::<u32>() as u64)
            .max(16);
        let visible_remap_buffer =
            create_storage_buffer(device, "multimesh_visible_remap", remap_bytes, true);
        let indirect_staging = create_readback_buffer(
            device,
            "multimesh_indirect_staging",
            std::mem::size_of::<[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS]>() as u64,
        );
        let remap_staging = create_readback_buffer(device, "multimesh_remap_staging", remap_bytes);

        let bind_group = create_buffer_bind_group(
            device,
            "multimesh_cull_bg",
            &bind_group_layout,
            &[
                &uniform_buffer,
                &instance_buffer,
                &indirect_buffer,
                &visible_remap_buffer,
            ],
        );

        Ok(Self {
            pipeline,
            uniform_buffer,
            instance_buffer,
            indirect_buffer,
            visible_remap_buffer,
            indirect_staging,
            remap_staging,
            bind_group,
            instance_capacity,
            lod_stride,
        })
    }

    /// Allocated instance capacity of this GPU culler.
    #[inline]
    #[must_use]
    pub const fn instance_capacity(&self) -> u32 {
        self.instance_capacity
    }

    /// Configured LOD remap stride.
    #[inline]
    #[must_use]
    pub const fn lod_stride(&self) -> u32 {
        self.lod_stride
    }

    /// Overwrite all resident instances in VRAM without reallocating buffers.
    pub fn upload_all_instances(&self, queue: &wgpu::Queue, instances: &[MultiMeshInstanceGpu]) {
        let n = instances.len().min(self.instance_capacity as usize);
        if n > 0 {
            queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&instances[..n]),
            );
        }
    }

    /// Indirect draw argument buffer (`4 × 20 B = 80 B`) ready for `draw_indexed_indirect` /
    /// `multi_draw_indexed_indirect`.
    #[inline]
    #[must_use]
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buffer
    }

    /// Byte offset of LOD tier `lod` (`0..4`) inside [`Self::indirect_buffer`].
    #[inline]
    #[must_use]
    pub const fn indirect_offset_bytes(lod: usize) -> wgpu::BufferAddress {
        (lod * std::mem::size_of::<DrawIndexedIndirectArgs>()) as wgpu::BufferAddress
    }

    /// Compacted LOD-partitioned visible-instance remap buffer (`4 × lod_stride × 4 B`).
    #[inline]
    #[must_use]
    pub fn visible_remap_buffer(&self) -> &wgpu::Buffer {
        &self.visible_remap_buffer
    }

    /// Resident GPU storage buffer containing packed `3x4` affine transforms, `COLOR`, and `INSTANCE_CUSTOM`.
    #[inline]
    #[must_use]
    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instance_buffer
    }

    /// Incrementally upload only the dirty instance slice from `multimesh` into VRAM.
    ///
    /// Returns the number of instances transferred.
    pub fn upload_dirty_instances(
        &self,
        queue: &wgpu::Queue,
        multimesh: &mut MultiMesh3D,
    ) -> usize {
        let Some(range) = multimesh.dirty_range() else {
            return 0;
        };
        let cap = self.instance_capacity as usize;
        let start = range.start.min(cap);
        let end = range.end.min(multimesh.instances.len()).min(cap);
        if start >= end {
            multimesh.clear_dirty();
            return 0;
        }
        let byte_offset =
            (start * std::mem::size_of::<MultiMeshInstanceGpu>()) as wgpu::BufferAddress;
        queue.write_buffer(
            &self.instance_buffer,
            byte_offset,
            bytemuck::cast_slice(&multimesh.instances[start..end]),
        );
        multimesh.clear_dirty();
        end - start
    }

    /// Upload cull uniforms, reset indirect `instance_count` fields to `0`, and encode
    /// `cs_cull_multimesh_indirect` into `encoder`.
    pub fn encode_cull_pass(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &MultiMeshCullUniforms,
        lod_templates: &[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS],
    ) {
        let mut reset_draws = *lod_templates;
        for (i, draw) in reset_draws.iter_mut().enumerate() {
            draw.instance_count = 0;
            draw.first_instance = (i as u32).saturating_mul(self.lod_stride);
        }

        let mut clamped_uniforms = *uniforms;
        clamped_uniforms.counts_flags[0] = uniforms.counts_flags[0].min(self.instance_capacity);
        clamped_uniforms.counts_flags[1] =
            uniforms.counts_flags[1].clamp(1, MAX_MULTIMESH_LODS as u32);
        clamped_uniforms.counts_flags[2] = self.lod_stride;

        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&clamped_uniforms),
        );
        queue.write_buffer(&self.indirect_buffer, 0, bytemuck::cast_slice(&reset_draws));

        let active_count = clamped_uniforms.counts_flags[0];
        if active_count == 0 {
            return;
        }

        let workgroups = active_count.div_ceil(MULTIMESH_CULL_WORKGROUP_SIZE);
        encode_compute_pass(
            encoder,
            "multimesh_indirect_cull_pass",
            &self.pipeline,
            &[&self.bind_group],
            [workgroups, 1, 1],
        );
    }

    /// Dispatch GPU culling, synchronize, and read back both [`DrawIndexedIndirectArgs`] and
    /// compacted per-LOD `visible_remap` index buffers using cached resident staging buffers (0 allocs).
    pub fn dispatch_and_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &MultiMeshCullUniforms,
        lod_templates: &[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS],
    ) -> Result<MultiMeshCullResult, RenderHardwareError> {
        let indirect_byte_len =
            std::mem::size_of::<[DrawIndexedIndirectArgs; MAX_MULTIMESH_LODS]>();
        let remap_byte_len = self.visible_remap_buffer.size() as usize;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multimesh_cull_encoder"),
        });
        self.encode_cull_pass(queue, &mut encoder, uniforms, lod_templates);
        encoder.copy_buffer_to_buffer(
            &self.indirect_buffer,
            0,
            &self.indirect_staging,
            0,
            indirect_byte_len as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.visible_remap_buffer,
            0,
            &self.remap_staging,
            0,
            remap_byte_len as u64,
        );

        let gpu_start = Instant::now();
        queue.submit(Some(encoder.finish()));
        map_and_wait_read_buffers(device, &[&self.indirect_staging, &self.remap_staging])?;
        let gpu_elapsed_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        let mut indirect_vec: Vec<DrawIndexedIndirectArgs> = Vec::with_capacity(MAX_MULTIMESH_LODS);
        copy_mapped_pod_into(
            &self.indirect_staging,
            MAX_MULTIMESH_LODS,
            &mut indirect_vec,
        )?;
        let indirect_draws = [
            indirect_vec[0],
            indirect_vec[1],
            indirect_vec[2],
            indirect_vec[3],
        ];

        let mut remap_all: Vec<u32> = Vec::with_capacity(remap_byte_len / 4);
        copy_mapped_pod_into(&self.remap_staging, remap_byte_len / 4, &mut remap_all)?;

        let lod_count = (uniforms.counts_flags[1] as usize).clamp(1, MAX_MULTIMESH_LODS);
        let stride = self.lod_stride as usize;
        let mut lod_visible_indices: [Vec<u32>; MAX_MULTIMESH_LODS] = Default::default();
        for lod in 0..lod_count {
            let count = (indirect_draws[lod].instance_count as usize).min(stride);
            let base = (indirect_draws[lod].first_instance as usize).min(remap_all.len());
            let end = (base + count).min(remap_all.len());
            lod_visible_indices[lod] = remap_all[base..end].to_vec();
        }

        Ok(MultiMeshCullResult {
            lod_count,
            indirect_draws,
            lod_visible_indices,
            gpu_elapsed_ms,
        })
    }
}

/// Convenience helper: upload `multimesh`, run GPU compute culling against `frustum`, and return
/// compacted `DrawIndexedIndirectArgs` + visible remap indices.
pub fn cull_multimesh_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    multimesh: &MultiMesh3D,
    frustum: &Frustum,
    camera_pos: Vec3,
) -> Result<MultiMeshCullResult, RenderHardwareError> {
    let uniforms =
        MultiMeshCullUniforms::from_frustum_and_multimesh(frustum, camera_pos, multimesh);
    let templates = uniforms.indirect_templates(multimesh);
    let gpu =
        MultiMeshIndirectGpu::new(device, multimesh.instances(), &uniforms, &templates, None)?;
    gpu.dispatch_and_readback(device, queue, &uniforms, &templates)
}

// ============================================================================
// 6. Unit & Live Hardware wgpu 30 Compute + Indirect Draw Validation Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::*;
    use crate::gpu_scratch::read_mapped_bytes;
    use crate::{PerspectiveCamera3D, WgpuRenderDevice};

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct SmokeCameraUniforms {
        view_proj: [[f32; 4]; 4],
        remap_base_offset: u32,
        _pad: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct SmokeVertex {
        position: [f32; 3],
        normal: [f32; 3],
    }

    #[test]
    fn gpu_abi_layouts_and_affine_3x4_math_are_exact() {
        assert_eq!(size_of::<AffineTransform3x4>(), 48);
        assert_eq!(size_of::<MultiMeshInstanceGpu>(), 80);
        assert_eq!(size_of::<DrawIndexedIndirectArgs>(), 20);
        assert_eq!(
            size_of::<DrawIndexedIndirectArgs>(),
            size_of::<wgpu::util::DrawIndexedIndirectArgs>()
        );
        assert_eq!(align_of::<DrawIndexedIndirectArgs>(), 4);
        assert_eq!(size_of::<MultiMeshCullUniforms>(), 176);

        // Verify 3x4 affine packing matches full Mat4 point/vector transform & non-uniform scale.
        let trs = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 5.0, 0.5),
            Quat::from_euler(bevy_math::EulerRot::YXZ, 0.7, -0.3, 0.2),
            Vec3::new(12.5, -4.25, 33.0),
        );
        let affine = AffineTransform3x4::from_mat4(trs);
        assert!((affine.translation() - Vec3::new(12.5, -4.25, 33.0)).length() < 1e-5);
        assert!((affine.max_axis_scale() - 5.0).abs() < 1e-4);

        let local_pt = Vec3::new(1.2, -3.4, 2.5);
        let p_mat4 = trs.transform_point3(local_pt);
        let p_3x4 = affine.transform_point(local_pt);
        assert!((p_mat4 - p_3x4).length() < 1e-4);

        let unpacked = affine.to_mat4();
        let p_unpacked = unpacked.transform_point3(local_pt);
        assert!((p_mat4 - p_unpacked).length() < 1e-4);

        let args = DrawIndexedIndirectArgs::template(360, 12, -4, 64);
        let wgpu_args = args.to_wgpu();
        assert_eq!(DrawIndexedIndirectArgs::from_wgpu(wgpu_args), args);
        assert_eq!(bytemuck::bytes_of(&args), bytemuck::bytes_of(&wgpu_args));
    }

    fn build_deterministic_multimesh(count: usize) -> MultiMesh3D {
        let lods = vec![
            MultiMeshLodDesc::new(1200, 0, 0, 35.0),
            MultiMeshLodDesc::new(480, 1200, 200, 110.0),
            MultiMeshLodDesc::new(120, 1680, 320, 260.0),
            MultiMeshLodDesc::new(12, 1800, 360, 520.0),
        ];
        let mut mm = MultiMesh3D::new(count, lods);
        mm.set_local_bounds_aabb(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 2.0, 0.5));
        mm.set_cull_flags(MULTIMESH_CULL_FLAGS_DEFAULT | MULTIMESH_CULL_FLAG_SKIP_ZERO_ALPHA);

        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let bits = (z ^ (z >> 31)) >> 40;
            (bits as f32) / ((1u32 << 24) as f32)
        };

        for i in 0..count {
            let angle = next_f32() * std::f32::consts::TAU;
            let u = next_f32();
            // Spread instances across 6m..620m so all 4 LOD tiers and beyond-max-dist culls trigger.
            let dist = 6.0 + (u * u) * 614.0;
            let pos = Vec3::new(
                angle.cos() * dist,
                (next_f32() - 0.5) * 18.0,
                angle.sin() * dist,
            );
            let yaw = next_f32() * std::f32::consts::TAU;
            let rot = Quat::from_rotation_y(yaw);
            // Make every 97th instance degenerate zero-scale and every 83rd zero-alpha to test discard.
            let scale = if i % 97 == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(
                    0.8 + next_f32() * 1.4,
                    0.9 + next_f32() * 1.6,
                    0.8 + next_f32() * 1.4,
                )
            };
            let alpha = if i % 83 == 0 { 0.0 } else { 1.0 };
            let color = [next_f32(), next_f32(), next_f32(), alpha];
            let custom = [i as f32, next_f32(), yaw, 1.0];

            mm.set_instance(
                i,
                AffineTransform3x4::from_trs(pos, rot, scale),
                color,
                custom,
            );
        }

        mm
    }

    #[test]
    fn live_wgpu_multimesh_compute_cull_matches_cpu_across_all_4_lods() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (hw.device(), hw.queue()) else {
            return;
        };

        let mut mm = build_deterministic_multimesh(4096);
        // Exercise Godot `visible_instance_count` cap (cull only the first 3500 of 4096 instances).
        mm.set_visible_instance_count(Some(3500));

        let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 0.0), 65.0, 16.0 / 9.0);
        camera.look_at(Vec3::new(0.0, 2.5, -100.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&camera.view_projection_matrix());

        let uniforms =
            MultiMeshCullUniforms::from_frustum_and_multimesh(&frustum, camera.position, &mm);
        let templates = uniforms.indirect_templates(&mm);

        let cpu_res = cull_multimesh_cpu(mm.instances(), &uniforms, &templates);
        let gpu_res = cull_multimesh_gpu(device, queue, &mm, &frustum, camera.position)
            .expect("GPU MultiMesh compute culling must succeed");

        assert_eq!(gpu_res.lod_count, 4);
        assert_eq!(gpu_res.indirect_draws, cpu_res.indirect_draws);

        // Every LOD tier should receive visible instances, and culling should discard > 50% of 3500.
        for lod in 0..4 {
            assert!(
                gpu_res.indirect_draws[lod].instance_count > 0,
                "LOD {lod} should have surviving instances"
            );
            assert_eq!(
                gpu_res.indirect_draws[lod].vertex_count,
                mm.lods()[lod].vertex_count
            );
            assert_eq!(
                gpu_res.indirect_draws[lod].first_index,
                mm.lods()[lod].first_index
            );
            assert_eq!(
                gpu_res.indirect_draws[lod].base_vertex,
                mm.lods()[lod].base_vertex
            );
            assert_eq!(
                gpu_res.indirect_draws[lod].first_instance,
                (lod as u32) * (mm.instance_count() as u32)
            );

            // GPU atomic compaction writes visible indices in non-deterministic thread order;
            // sorting both slices must yield exact set equality!
            let mut gpu_sorted = gpu_res.lod_visible_indices[lod].clone();
            let mut cpu_sorted = cpu_res.lod_visible_indices[lod].clone();
            gpu_sorted.sort_unstable();
            cpu_sorted.sort_unstable();
            assert_eq!(
                gpu_sorted, cpu_sorted,
                "GPU visible remap buffer must exactly match CPU reference for LOD {lod}"
            );

            // No index >= visible_instance_count (3500), no zero-scale, no zero-alpha!
            for &idx in &gpu_sorted {
                assert!(idx < 3500);
                assert_ne!(idx % 97, 0);
                assert_ne!(idx % 83, 0);
            }
        }
        assert!(gpu_res.total_visible() < 1750);
    }

    #[test]
    fn live_wgpu_dirty_upload_and_end_to_end_indirect_render_pass() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (hw.device(), hw.queue()) else {
            return;
        };

        // Two triangles forming a unit quad centered in front of the camera (-Z).
        let quad_verts = [
            SmokeVertex {
                position: [-0.8, -0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            SmokeVertex {
                position: [0.8, -0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            SmokeVertex {
                position: [0.8, 0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            SmokeVertex {
                position: [-0.8, 0.8, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];

        // 4 instances: 2 directly in front of camera, 2 behind camera (must be frustum-culled).
        let mut mm = MultiMesh3D::new(4, vec![MultiMeshLodDesc::new(6, 0, 0, 100.0)]);
        mm.set_local_bounds_sphere(Vec3::ZERO, 1.2);
        mm.set_instance(
            0,
            AffineTransform3x4::from_translation(Vec3::new(-1.0, 0.0, -5.0)),
            [0.9, 0.2, 0.1, 1.0],
            [0.5, 0.0, 0.0, 0.0],
        );
        mm.set_instance(
            1,
            AffineTransform3x4::from_translation(Vec3::new(1.0, 0.0, -5.0)),
            [0.1, 0.9, 0.3, 1.0],
            [0.25, 0.0, 0.0, 0.0],
        );
        // Behind camera (+Z)
        mm.set_instance(
            2,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, 20.0)),
            [0.0, 0.0, 1.0, 1.0],
            [0.0; 4],
        );
        mm.set_instance(
            3,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, 25.0)),
            [0.0, 0.0, 1.0, 1.0],
            [0.0; 4],
        );

        let mut camera = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 1.0);
        camera.look_at(Vec3::new(0.0, 0.0, -5.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&camera.view_projection_matrix());

        let uniforms =
            MultiMeshCullUniforms::from_frustum_and_multimesh(&frustum, camera.position, &mm);
        let templates = uniforms.indirect_templates(&mm);
        let culler = MultiMeshIndirectGpu::new(device, mm.instances(), &uniforms, &templates, None)
            .expect("culler init");
        mm.clear_dirty();

        // Mutate instance 2 to bring it in front of the camera and verify incremental dirty upload!
        mm.set_instance(
            2,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
            [0.2, 0.4, 1.0, 1.0],
            [0.3, 0.0, 0.0, 0.0],
        );
        assert_eq!(mm.dirty_range(), Some(2..3));
        assert_eq!(culler.upload_dirty_instances(queue, &mut mm), 1);
        assert!(mm.dirty_range().is_none());

        let cull_res = culler
            .dispatch_and_readback(device, queue, &uniforms, &templates)
            .expect("cull dispatch");
        assert_eq!(cull_res.indirect_draws[0].instance_count, 3);
        assert_eq!(cull_res.indirect_draws[0].vertex_count, 6);
        assert_eq!(cull_res.indirect_draws[0].first_instance, 0);

        // Compile MULTIMESH_DRAW_WGSL and execute a live `draw_indexed_indirect` into a 64x64 texture!
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let draw_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("multimesh_draw_wgsl"),
            source: wgpu::ShaderSource::Wgsl(MULTIMESH_DRAW_WGSL.into()),
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("multimesh_draw_bgl"),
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
            ],
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("multimesh_draw_pl"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let draw_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("multimesh_draw_pipeline"),
            layout: Some(&draw_pl),
            vertex: wgpu::VertexState {
                module: &draw_shader,
                entry_point: Some("vs_multimesh_indirect"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<SmokeVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &draw_shader,
                entry_point: Some("fs_multimesh_indirect"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let cam_uniform = SmokeCameraUniforms {
            view_proj: camera.view_projection_matrix().to_cols_array_2d(),
            remap_base_offset: 0,
            _pad: [0; 3],
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multimesh_smoke_cam"),
            contents: bytemuck::bytes_of(&cam_uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multimesh_smoke_vb"),
            contents: bytemuck::cast_slice(&quad_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multimesh_smoke_ib"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("multimesh_draw_bg"),
            layout: &draw_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: culler.instance_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: culler.visible_remap_buffer().as_entire_binding(),
                },
            ],
        });

        let width = 64u32;
        let height = 64u32;
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("multimesh_smoke_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes_per_row = 256u32; // 64 * 4 = 256 (already 256-byte aligned)
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("multimesh_smoke_readback"),
            size: (bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multimesh_indirect_draw_enc"),
        });
        // Run compute cull + indirect render pass in a single GPU command buffer!
        culler.encode_cull_pass(queue, &mut enc, &uniforms, &templates);
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("multimesh_indirect_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&draw_pipeline);
            rpass.set_bind_group(0, &draw_bg, &[]);
            rpass.set_vertex_buffer(0, vb.slice(..));
            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed_indirect(
                culler.indirect_buffer(),
                MultiMeshIndirectGpu::indirect_offset_bytes(0),
            );
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        assert!(
            pollster::block_on(scope.pop()).is_none(),
            "compute cull + indirect draw_indexed_indirect pass must have zero wgpu validation errors"
        );

        let rgba = read_mapped_bytes(device, &readback_buf, (bytes_per_row * height) as usize)
            .expect("framebuffer readback");
        let lit_pixels = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            lit_pixels > 100,
            "draw_indexed_indirect must rasterize visible MultiMesh3D quads (got {lit_pixels} lit pixels)"
        );
    }

    #[test]
    fn live_wgpu_lod_bias_distance_band_and_empty_multimesh_edge_cases() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (hw.device(), hw.queue()) else {
            return;
        };

        let mut camera = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 1.0);
        camera.look_at(Vec3::new(0.0, 0.0, -50.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&camera.view_projection_matrix());

        // 1. Empty MultiMesh edge case must succeed cleanly with zero surviving draws.
        let empty = MultiMesh3D::new(0, vec![MultiMeshLodDesc::new(36, 0, 0, 100.0)]);
        let empty_res = cull_multimesh_gpu(device, queue, &empty, &frustum, camera.position)
            .expect("empty multimesh cull must succeed");
        assert_eq!(empty_res.total_visible(), 0);

        // 2. Min/max distance band + lod_bias shift: 3 instances at z = -10, -30, -80.
        let lods = vec![
            MultiMeshLodDesc::new(600, 0, 0, 40.0),
            MultiMeshLodDesc::new(180, 600, 100, 120.0),
        ];
        let mut mm = MultiMesh3D::new(3, lods);
        mm.set_local_bounds_sphere(Vec3::ZERO, 1.0);
        mm.set_cull_distances(15.0, Some(90.0)); // z=-10 culled (<15m), z=-30 & z=-80 survive
        mm.set_instance_affine(
            0,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, -10.0)),
        );
        mm.set_instance_affine(
            1,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, -30.0)),
        );
        mm.set_instance_affine(
            2,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.0, -80.0)),
        );

        let r_normal = cull_multimesh_gpu(device, queue, &mm, &frustum, camera.position)
            .expect("normal lod_bias cull");
        assert_eq!(r_normal.lod_instance_count(0), 1); // z=-30 in LOD0 (<=40m)
        assert_eq!(r_normal.lod_instance_count(1), 1); // z=-80 in LOD1 (<=120m)

        // Increase lod_bias to 2.0 -> effective distances become 60m (LOD1) and 160m (culled).
        mm.set_lod_bias(2.0);
        let r_biased = cull_multimesh_gpu(device, queue, &mm, &frustum, camera.position)
            .expect("biased lod_bias cull");
        assert_eq!(r_biased.lod_instance_count(0), 0);
        assert_eq!(r_biased.lod_instance_count(1), 1);
        assert_eq!(r_biased.lod_visible_indices[1], vec![1]);
    }
}
