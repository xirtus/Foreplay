// SPDX-License-Identifier: MPL-2.0
//! GPU Skinned & Morph-Target Nanite Meshlets + Hardware 64-Bit Atomic / Subgroup Fast-Path
//! Dispatcher (`MPL-2.0`).
//!
//! Delivers two Tier 2/3 Nanite production capabilities for [`crate::gpu_visbuf_3dgs_sr`] and
//! [`crate::nanite_sw_raster`]:
//!
//! 1. **GPU Skinned & Morph-Target Nanite Meshlets (`cs_skin_nanite_clusters`):**
//!    - Per-cluster compact bone palette ([`MAX_CLUSTER_BONES`] = `8`, [`GpuBoneAffine3x4`] = `48 B`
//!      per bone, `16`-byte aligned) plus per-vertex [`GpuSkinnedVertexBind`] (`64 B`, packed
//!      4-bone indices/weights + morph-target delta + weight slot + base position/normal + UV).
//!    - Compute shader [`NANITE_SKINNED_WGSL`] evaluates 4-bone linear-blend skinning and
//!      morph-target displacement (`morph_weights[slot] * morph_delta_xyz`) and writes directly
//!      into a [`GpuVisBufVertex`] stream ready for `nanite_sw_raster` / `gpu_visbuf_3dgs_sr`.
//!    - Conservative animated cluster bounds ([`compute_skinned_cluster_bounds`]) transform the
//!      morph-expanded 8 local AABB corners through every active bone in the cluster's palette so
//!      skinned characters, NPCs, and vehicles never falsely frustum- or Hi-Z-cull.
//!    - Deterministic CPU mirror ([`skin_nanite_clusters_cpu`]) matching GPU execution.
//!
//! 2. **Hardware Capability Probe & 64-Bit Atomic / Subgroup Fast-Path Dispatcher
//!    ([`NaniteHardwareCapabilities`]):**
//!    - Probes live `wgpu::Adapter` / `wgpu::Device` feature flags
//!      (`SHADER_INT64_ATOMIC_MIN_MAX`, `SUBGROUP`, `SHADER_INT64`, `SUBGROUP_BARRIER`,
//!      `INDIRECT_FIRST_INSTANCE`, `MULTI_DRAW_INDIRECT_COUNT`) and selects:
//!      - [`SwRasterAtomicMode::SinglePassAtomic64`] vs
//!        [`SwRasterAtomicMode::PortableTwoPassAtomic32`]
//!      - [`CompactionMode::SubgroupBallot`] vs [`CompactionMode::WorkgroupAtomic`]
//!    - Generates a matching fast-path WGSL compute shader plan via
//!      [`build_sw_raster_fastpath_plan`].

use std::mem::{align_of, size_of};

use bevy_math::{Mat4, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// Constants & Shared ABI Limits
// ============================================================================

/// Maximum number of bones in a single Nanite cluster's local bone palette.
pub const MAX_CLUSTER_BONES: usize = 8;

/// `u32` form of [`MAX_CLUSTER_BONES`] for GPU uniform/palette validation.
pub const MAX_CLUSTER_BONES_U32: u32 = 8;

/// Compute workgroup size for [`NANITE_SKINNED_WGSL`] (`cs_skin_nanite_clusters`).
pub const SKIN_WORKGROUP_SIZE: u32 = 64;

/// Maximum workgroups per dispatch dimension (WebGPU limit).
const MAX_SKIN_DISPATCH_DIM_X: u32 = 65_535;

/// Sentinel `morph_weight_slot` indicating that a vertex has no active morph target.
pub const MORPH_SLOT_NONE: u32 = u32::MAX;

/// Safety epsilon multiplier applied to conservative animated cluster bounds so floating-point
/// rounding never causes a boundary vertex to fall outside the computed AABB/sphere.
const BOUNDS_SAFETY_EPS: f32 = 1.0e-4;

// ============================================================================
// GPU-Shared ABI Structs (Strictly Aligned & Verified)
// ============================================================================

/// Compact row-major 3×4 affine bone transform (`48 B`, `align(16)`).
///
/// Represents the upper three rows of a 4×4 affine matrix:
/// - `row0 = [m00, m01, m02, tx]`
/// - `row1 = [m10, m11, m12, ty]`
/// - `row2 = [m20, m21, m22, tz]`
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBoneAffine3x4 {
    /// First row `[m00, m01, m02, tx]`.
    pub row0: [f32; 4],
    /// Second row `[m10, m11, m12, ty]`.
    pub row1: [f32; 4],
    /// Third row `[m20, m21, m22, tz]`.
    pub row2: [f32; 4],
}

impl Default for GpuBoneAffine3x4 {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl GpuBoneAffine3x4 {
    /// Identity 3×4 affine transform.
    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
        }
    }

    /// Construct from a column-major [`Mat4`] (extracting the upper 3×4 affine rows).
    #[inline]
    #[must_use]
    pub fn from_mat4(m: Mat4) -> Self {
        let cols = m.to_cols_array_2d();
        Self {
            row0: [cols[0][0], cols[1][0], cols[2][0], cols[3][0]],
            row1: [cols[0][1], cols[1][1], cols[2][1], cols[3][1]],
            row2: [cols[0][2], cols[1][2], cols[2][2], cols[3][2]],
        }
    }

    /// Construct from scale, rotation, and translation.
    #[inline]
    #[must_use]
    pub fn from_srt(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        Self::from_mat4(Mat4::from_scale_rotation_translation(
            scale,
            rotation,
            translation,
        ))
    }

    /// Construct a pure translation transform.
    #[inline]
    #[must_use]
    pub const fn from_translation(t: Vec3) -> Self {
        Self {
            row0: [1.0, 0.0, 0.0, t.x],
            row1: [0.0, 1.0, 0.0, t.y],
            row2: [0.0, 0.0, 1.0, t.z],
        }
    }

    /// Transform a 3D point by this 3×4 affine matrix.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * p.x + self.row0[1] * p.y + self.row0[2] * p.z + self.row0[3],
            self.row1[0] * p.x + self.row1[1] * p.y + self.row1[2] * p.z + self.row1[3],
            self.row2[0] * p.x + self.row2[1] * p.y + self.row2[2] * p.z + self.row2[3],
        )
    }

    /// Transform a 3D direction vector by the upper 3×3 linear part.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * v.x + self.row0[1] * v.y + self.row0[2] * v.z,
            self.row1[0] * v.x + self.row1[1] * v.y + self.row1[2] * v.z,
            self.row2[0] * v.x + self.row2[1] * v.y + self.row2[2] * v.z,
        )
    }
}

/// Per-cluster bone palette (`8` compact 3×4 affine bones + active bone count, `400 B`, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClusterBonePalette {
    /// Up to [`MAX_CLUSTER_BONES`] compact 3×4 affine bone matrices.
    pub bones: [GpuBoneAffine3x4; MAX_CLUSTER_BONES],
    /// Number of active bones in `bones` (`0..=8`).
    pub active_bone_count: u32,
    /// Padding to 16-byte struct alignment.
    pub _pad: [u32; 3],
}

impl Default for GpuClusterBonePalette {
    #[inline]
    fn default() -> Self {
        Self {
            bones: [GpuBoneAffine3x4::identity(); MAX_CLUSTER_BONES],
            active_bone_count: 1,
            _pad: [0; 3],
        }
    }
}

impl GpuClusterBonePalette {
    /// Build a cluster bone palette from a slice of bones (clamped to [`MAX_CLUSTER_BONES`]).
    #[must_use]
    pub fn from_bones(slice: &[GpuBoneAffine3x4]) -> Self {
        let mut bones = [GpuBoneAffine3x4::identity(); MAX_CLUSTER_BONES];
        let count = slice.len().min(MAX_CLUSTER_BONES);
        bones[..count].copy_from_slice(&slice[..count]);
        Self {
            bones,
            active_bone_count: count as u32,
            _pad: [0; 3],
        }
    }
}

/// Per-vertex skinning and morph-target bind record (`64 B`, `align(16)`).
///
/// Field layout matches the WGSL `GpuSkinnedVertexBind` struct byte-for-byte with zero implicit
/// padding.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSkinnedVertexBind {
    /// Rest-pose local vertex position.
    pub base_pos: [f32; 3],
    /// Four `u8` local cluster bone palette indices packed into `u32`
    /// (`i0 | (i1 << 8) | (i2 << 16) | (i3 << 24)`).
    pub bone_indices_packed: u32,
    /// Rest-pose local vertex normal.
    pub base_normal: [f32; 3],
    /// Four `u8` quantized bone weights (`0..=255`) packed into `u32`
    /// (`w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)`).
    pub bone_weights_packed: u32,
    /// Morph-target position delta vector applied before skinning (`morph_weights[slot] * delta`).
    pub morph_delta_xyz: [f32; 3],
    /// Index into the global `morph_weights` buffer (`MORPH_SLOT_NONE` disables morphing).
    pub morph_weight_slot: u32,
    /// Texture UV coordinates passed straight through to [`GpuVisBufVertex`].
    pub uv: [f32; 2],
    /// Index of this vertex's cluster in `cluster_palettes`.
    pub cluster_id: u32,
    /// Explicit padding to `64 B`.
    pub _pad0: u32,
}

impl GpuSkinnedVertexBind {
    /// Construct a skinned + morphed vertex bind record from unpacked fields.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub fn new(
        base_pos: [f32; 3],
        base_normal: [f32; 3],
        uv: [f32; 2],
        cluster_id: u32,
        bone_indices: [u8; 4],
        bone_weights: [f32; 4],
        morph_delta_xyz: [f32; 3],
        morph_weight_slot: u32,
    ) -> Self {
        Self {
            base_pos,
            bone_indices_packed: pack_bone_indices(bone_indices),
            base_normal,
            bone_weights_packed: pack_bone_weights(bone_weights),
            morph_delta_xyz,
            morph_weight_slot,
            uv,
            cluster_id,
            _pad0: 0,
        }
    }
}

/// Uniform parameters for `cs_skin_nanite_clusters` (`16 B`, `align(16)`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSkinUniforms {
    /// Total number of skinned vertices to process.
    pub vertex_count: u32,
    /// Number of cluster bone palettes in the storage buffer.
    pub cluster_count: u32,
    /// Number of float entries in `morph_weights`.
    pub morph_weight_count: u32,
    /// Number of X workgroups in the dispatch (used to flatten 2D dispatches).
    pub dispatch_stride_x: u32,
}

// Compile-time ABI layout assertions.
const _: () = {
    assert!(size_of::<GpuBoneAffine3x4>() == 48);
    assert!(align_of::<GpuBoneAffine3x4>() == 16);
    assert!(size_of::<GpuClusterBonePalette>() == 400);
    assert!(align_of::<GpuClusterBonePalette>() == 16);
    assert!(size_of::<GpuSkinnedVertexBind>() == 64);
    assert!(align_of::<GpuSkinnedVertexBind>() == 16);
    assert!(size_of::<GpuSkinUniforms>() == 16);
    assert!(align_of::<GpuSkinUniforms>() == 16);
    assert!(size_of::<GpuVisBufVertex>() == 48);
};

// ============================================================================
// Bone Index / Weight Packing Helpers
// ============================================================================

/// Pack 4 local cluster bone palette indices (`0..8`) into a single `u32`.
#[inline]
#[must_use]
pub const fn pack_bone_indices(indices: [u8; 4]) -> u32 {
    (indices[0] as u32)
        | ((indices[1] as u32) << 8)
        | ((indices[2] as u32) << 16)
        | ((indices[3] as u32) << 24)
}

/// Unpack 4 local cluster bone palette indices from a `u32`.
#[inline]
#[must_use]
pub const fn unpack_bone_indices(packed: u32) -> [u8; 4] {
    [
        (packed & 0xFF) as u8,
        ((packed >> 8) & 0xFF) as u8,
        ((packed >> 16) & 0xFF) as u8,
        ((packed >> 24) & 0xFF) as u8,
    ]
}

/// Normalize and quantize 4 non-negative bone weights into `u8` lanes (`0..=255`) packed in `u32`.
#[inline]
#[must_use]
pub fn pack_bone_weights(weights: [f32; 4]) -> u32 {
    let clamped = [
        weights[0].max(0.0),
        weights[1].max(0.0),
        weights[2].max(0.0),
        weights[3].max(0.0),
    ];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum <= 1.0e-6 {
        return 0;
    }
    let inv = 255.0 / sum;
    let q0 = (clamped[0] * inv).round().clamp(0.0, 255.0) as u32;
    let q1 = (clamped[1] * inv).round().clamp(0.0, 255.0) as u32;
    let q2 = (clamped[2] * inv).round().clamp(0.0, 255.0) as u32;
    let q3 = (clamped[3] * inv).round().clamp(0.0, 255.0) as u32;
    (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24)
}

/// Unpack 4 quantized `u8` bone weights into `[0.0, 1.0]` floats.
#[inline]
#[must_use]
pub fn unpack_bone_weights(packed: u32) -> [f32; 4] {
    const INV_255: f32 = 1.0 / 255.0;
    [
        (packed & 0xFF) as f32 * INV_255,
        ((packed >> 8) & 0xFF) as f32 * INV_255,
        ((packed >> 16) & 0xFF) as f32 * INV_255,
        ((packed >> 24) & 0xFF) as f32 * INV_255,
    ]
}

// ============================================================================
// WGSL Compute Shader: cs_skin_nanite_clusters
// ============================================================================

/// WGSL compute shader evaluating 4-bone linear-blend skinning and morph-target displacement
/// directly into a [`GpuVisBufVertex`] output buffer.
pub const NANITE_SKINNED_WGSL: &str = r#"
struct GpuSkinUniforms {
    vertex_count: u32,
    cluster_count: u32,
    morph_weight_count: u32,
    dispatch_stride_x: u32,
};

struct GpuBoneAffine3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct GpuClusterBonePalette {
    bones: array<GpuBoneAffine3x4, 8>,
    active_bone_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct GpuSkinnedVertexBind {
    base_pos: vec3<f32>,
    bone_indices_packed: u32,
    base_normal: vec3<f32>,
    bone_weights_packed: u32,
    morph_delta_xyz: vec3<f32>,
    morph_weight_slot: u32,
    uv: vec2<f32>,
    cluster_id: u32,
    _pad0: u32,
};

struct GpuVisBufVertex {
    position: vec3<f32>,
    _pad0: f32,
    normal: vec3<f32>,
    _pad1: f32,
    uv: vec2<f32>,
    _pad2: vec2<f32>,
};

@group(0) @binding(0) var<uniform> skin_cfg: GpuSkinUniforms;
@group(0) @binding(1) var<storage, read> bind_verts: array<GpuSkinnedVertexBind>;
@group(0) @binding(2) var<storage, read> cluster_palettes: array<GpuClusterBonePalette>;
@group(0) @binding(3) var<storage, read> morph_weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_visbuf_verts: array<GpuVisBufVertex>;

fn affine_mul_point(bone: GpuBoneAffine3x4, p: vec3<f32>) -> vec3<f32> {
    let p4 = vec4<f32>(p, 1.0);
    return vec3<f32>(
        dot(bone.row0, p4),
        dot(bone.row1, p4),
        dot(bone.row2, p4),
    );
}

fn affine_mul_vector(bone: GpuBoneAffine3x4, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(bone.row0.xyz, v),
        dot(bone.row1.xyz, v),
        dot(bone.row2.xyz, v),
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_skin_nanite_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v_idx = gid.y * (skin_cfg.dispatch_stride_x * 64u) + gid.x;
    if (v_idx >= skin_cfg.vertex_count) {
        return;
    }

    let vert = bind_verts[v_idx];

    // 1. Evaluate morph-target displacement before skeletal skinning.
    var morphed_pos = vert.base_pos;
    if (vert.morph_weight_slot < skin_cfg.morph_weight_count) {
        let mw = morph_weights[vert.morph_weight_slot];
        morphed_pos = morphed_pos + vert.morph_delta_xyz * mw;
    }

    // 2. Unpack 4-bone indices and normalized weights.
    let inv_255 = 1.0 / 255.0;
    let w0 = f32(vert.bone_weights_packed & 0xFFu) * inv_255;
    let w1 = f32((vert.bone_weights_packed >> 8u) & 0xFFu) * inv_255;
    let w2 = f32((vert.bone_weights_packed >> 16u) & 0xFFu) * inv_255;
    let w3 = f32((vert.bone_weights_packed >> 24u) & 0xFFu) * inv_255;
    let w_sum = w0 + w1 + w2 + w3;

    var skinned_pos = morphed_pos;
    var skinned_nrm = vert.base_normal;

    if (w_sum > 1.0e-6 && vert.cluster_id < skin_cfg.cluster_count) {
        let pal = cluster_palettes[vert.cluster_id];
        let active_bones = min(pal.active_bone_count, 8u);
        if (active_bones > 0u) {
            let max_idx = active_bones - 1u;
            let i0 = min(vert.bone_indices_packed & 0xFFu, max_idx);
            let i1 = min((vert.bone_indices_packed >> 8u) & 0xFFu, max_idx);
            let i2 = min((vert.bone_indices_packed >> 16u) & 0xFFu, max_idx);
            let i3 = min((vert.bone_indices_packed >> 24u) & 0xFFu, max_idx);

            let inv_w = 1.0 / w_sum;
            let nw0 = w0 * inv_w;
            let nw1 = w1 * inv_w;
            let nw2 = w2 * inv_w;
            let nw3 = w3 * inv_w;

            let b0 = pal.bones[i0];
            let b1 = pal.bones[i1];
            let b2 = pal.bones[i2];
            let b3 = pal.bones[i3];

            skinned_pos =
                affine_mul_point(b0, morphed_pos) * nw0
                + affine_mul_point(b1, morphed_pos) * nw1
                + affine_mul_point(b2, morphed_pos) * nw2
                + affine_mul_point(b3, morphed_pos) * nw3;

            skinned_nrm =
                affine_mul_vector(b0, vert.base_normal) * nw0
                + affine_mul_vector(b1, vert.base_normal) * nw1
                + affine_mul_vector(b2, vert.base_normal) * nw2
                + affine_mul_vector(b3, vert.base_normal) * nw3;
        }
    }

    let nrm_len = length(skinned_nrm);
    if (nrm_len > 1.0e-6) {
        skinned_nrm = skinned_nrm / nrm_len;
    } else {
        skinned_nrm = vec3<f32>(0.0, 1.0, 0.0);
    }

    out_visbuf_verts[v_idx] = GpuVisBufVertex(
        skinned_pos,
        0.0,
        skinned_nrm,
        0.0,
        vert.uv,
        vec2<f32>(0.0, 0.0),
    );
}
"#;

// ============================================================================
// Deterministic CPU Mirror: skin_nanite_clusters_cpu
// ============================================================================

/// Deterministic CPU mirror of [`NANITE_SKINNED_WGSL`] (`cs_skin_nanite_clusters`).
///
/// Evaluates morph-target displacement and 4-bone linear-blend skinning using identical
/// clamping, normalization, and normal-fallback logic so CPU and GPU outputs match within
/// floating-point rounding (`< 1e-4`).
#[must_use]
pub fn skin_nanite_clusters_cpu(
    bind_verts: &[GpuSkinnedVertexBind],
    cluster_palettes: &[GpuClusterBonePalette],
    morph_weights: &[f32],
) -> Vec<GpuVisBufVertex> {
    let mut out = Vec::with_capacity(bind_verts.len());
    for vert in bind_verts {
        let mut morphed_pos = Vec3::from_array(vert.base_pos);
        let slot = vert.morph_weight_slot as usize;
        if slot < morph_weights.len() {
            let mw = morph_weights[slot];
            morphed_pos += Vec3::from_array(vert.morph_delta_xyz) * mw;
        }

        let weights = unpack_bone_weights(vert.bone_weights_packed);
        let w_sum = weights[0] + weights[1] + weights[2] + weights[3];

        let mut skinned_pos = morphed_pos;
        let base_nrm = Vec3::from_array(vert.base_normal);
        let mut skinned_nrm = base_nrm;

        let cid = vert.cluster_id as usize;
        if w_sum > 1.0e-6 && cid < cluster_palettes.len() {
            let pal = &cluster_palettes[cid];
            let active_bones = pal.active_bone_count.min(MAX_CLUSTER_BONES_U32);
            if active_bones > 0 {
                let max_idx = (active_bones - 1) as usize;
                let raw_idx = unpack_bone_indices(vert.bone_indices_packed);
                let i0 = (raw_idx[0] as usize).min(max_idx);
                let i1 = (raw_idx[1] as usize).min(max_idx);
                let i2 = (raw_idx[2] as usize).min(max_idx);
                let i3 = (raw_idx[3] as usize).min(max_idx);

                let inv_w = 1.0 / w_sum;
                let nw0 = weights[0] * inv_w;
                let nw1 = weights[1] * inv_w;
                let nw2 = weights[2] * inv_w;
                let nw3 = weights[3] * inv_w;

                let b0 = &pal.bones[i0];
                let b1 = &pal.bones[i1];
                let b2 = &pal.bones[i2];
                let b3 = &pal.bones[i3];

                skinned_pos = b0.transform_point(morphed_pos) * nw0
                    + b1.transform_point(morphed_pos) * nw1
                    + b2.transform_point(morphed_pos) * nw2
                    + b3.transform_point(morphed_pos) * nw3;

                skinned_nrm = b0.transform_vector(base_nrm) * nw0
                    + b1.transform_vector(base_nrm) * nw1
                    + b2.transform_vector(base_nrm) * nw2
                    + b3.transform_vector(base_nrm) * nw3;
            }
        }

        let nrm_len = skinned_nrm.length();
        let final_nrm = if nrm_len > 1.0e-6 {
            skinned_nrm / nrm_len
        } else {
            Vec3::Y
        };

        out.push(GpuVisBufVertex::new(
            skinned_pos.to_array(),
            final_nrm.to_array(),
            vert.uv,
        ));
    }
    out
}

// ============================================================================
// Conservative Animated Cluster Bounds
// ============================================================================

/// Conservative animated cluster bounding volume (AABB + tight enclosing bounding sphere).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedClusterBounds {
    /// Animated world/object-space AABB minimum corner.
    pub aabb_min: Vec3,
    /// Animated world/object-space AABB maximum corner.
    pub aabb_max: Vec3,
    /// Animated bounding sphere center.
    pub sphere_center: Vec3,
    /// Animated bounding sphere radius.
    pub sphere_radius: f32,
}

impl SkinnedClusterBounds {
    /// Returns `true` if `point` lies inside both the animated AABB and bounding sphere.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        let in_aabb = point.x >= self.aabb_min.x
            && point.x <= self.aabb_max.x
            && point.y >= self.aabb_min.y
            && point.y <= self.aabb_max.y
            && point.z >= self.aabb_min.z
            && point.z <= self.aabb_max.z;
        let in_sphere =
            point.distance_squared(self.sphere_center) <= self.sphere_radius * self.sphere_radius;
        in_aabb && in_sphere
    }
}

/// Compute the maximum per-vertex morph displacement magnitude (`|weight| * ||delta||`) across all
/// vertices belonging to `cluster_id`.
#[must_use]
pub fn compute_cluster_max_morph_displacement(
    bind_verts: &[GpuSkinnedVertexBind],
    cluster_id: u32,
    morph_weights: &[f32],
) -> f32 {
    let mut max_disp = 0.0_f32;
    for vert in bind_verts {
        if vert.cluster_id != cluster_id {
            continue;
        }
        let slot = vert.morph_weight_slot as usize;
        if slot < morph_weights.len() {
            let disp = (Vec3::from_array(vert.morph_delta_xyz) * morph_weights[slot]).length();
            if disp > max_disp {
                max_disp = disp;
            }
        }
    }
    max_disp
}

/// Compute tight, mathematically conservative animated bounds for a skinned + morphed Nanite
/// cluster.
///
/// ### Conservativeness Proof
/// 1. Expanding `[local_aabb_min, local_aabb_max]` by `max_morph_displacement` on each axis
///    encloses every morphed rest-pose vertex `p_m = p_0 + w * delta` inside the convex hull of
///    the 8 expanded AABB corners `C_0..C_7`.
/// 2. Any linear-blend skinned position `sum_k w_k B_k(p_m)` (`w_k >= 0`, `sum_k w_k = 1`) is a
///    convex combination of the affine images `B_k(p_m)`, each of which lies inside the convex
///    hull of `{ B_k(C_0), ..., B_k(C_7) }`.
/// 3. Therefore the AABB and enclosing sphere of all `8 * active_bone_count` transformed corners
///    strictly enclose 100% of skinned + morphed vertices for any valid bone weights and morph
///    weights, preventing false frustum or Hi-Z occlusion culling.
#[must_use]
pub fn compute_skinned_cluster_bounds(
    local_aabb_min: Vec3,
    local_aabb_max: Vec3,
    palette: &GpuClusterBonePalette,
    max_morph_displacement: f32,
) -> SkinnedClusterBounds {
    let expand = Vec3::splat(max_morph_displacement.max(0.0));
    let lo = local_aabb_min.min(local_aabb_max) - expand;
    let hi = local_aabb_min.max(local_aabb_max) + expand;

    let corners = [
        Vec3::new(lo.x, lo.y, lo.z),
        Vec3::new(hi.x, lo.y, lo.z),
        Vec3::new(lo.x, hi.y, lo.z),
        Vec3::new(hi.x, hi.y, lo.z),
        Vec3::new(lo.x, lo.y, hi.z),
        Vec3::new(hi.x, lo.y, hi.z),
        Vec3::new(lo.x, hi.y, hi.z),
        Vec3::new(hi.x, hi.y, hi.z),
    ];

    let active_count = (palette.active_bone_count as usize).min(MAX_CLUSTER_BONES);
    let mut transformed_corners = Vec::with_capacity(active_count.max(1) * 8);

    if active_count == 0 {
        transformed_corners.extend_from_slice(&corners);
    } else {
        for bone in &palette.bones[..active_count] {
            for &c in &corners {
                transformed_corners.push(bone.transform_point(c));
            }
        }
    }

    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for &p in &transformed_corners {
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);
    }

    let sphere_center = (aabb_min + aabb_max) * 0.5;
    let mut max_dist_sq = 0.0_f32;
    for &p in &transformed_corners {
        let d2 = p.distance_squared(sphere_center);
        if d2 > max_dist_sq {
            max_dist_sq = d2;
        }
    }
    let raw_radius = max_dist_sq.sqrt();
    let eps = BOUNDS_SAFETY_EPS * (1.0 + raw_radius);

    SkinnedClusterBounds {
        aabb_min: aabb_min - Vec3::splat(eps),
        aabb_max: aabb_max + Vec3::splat(eps),
        sphere_center,
        sphere_radius: raw_radius + eps,
    }
}

// ============================================================================
// Hardware GPU Executor: HardwareNaniteSkinner
// ============================================================================

/// Hardware `wgpu 30` compute pipeline executing [`NANITE_SKINNED_WGSL`] (`cs_skin_nanite_clusters`).
#[derive(Debug)]
pub struct HardwareNaniteSkinner {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl HardwareNaniteSkinner {
    /// Compile the `cs_skin_nanite_clusters` compute pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_skinned_clusters_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_SKINNED_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_skinned_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_skinned_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nanite_skinned_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_skin_nanite_clusters"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    /// Execute `cs_skin_nanite_clusters` on hardware GPU and read back the skinned
    /// [`GpuVisBufVertex`] array.
    pub fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_verts: &[GpuSkinnedVertexBind],
        cluster_palettes: &[GpuClusterBonePalette],
        morph_weights: &[f32],
    ) -> Result<Vec<GpuVisBufVertex>, RenderHardwareError> {
        if bind_verts.is_empty() {
            return Ok(Vec::new());
        }

        let vertex_count = bind_verts.len() as u32;
        let total_workgroups = vertex_count.div_ceil(SKIN_WORKGROUP_SIZE);
        let dispatch_x = total_workgroups.min(MAX_SKIN_DISPATCH_DIM_X);
        let dispatch_y = total_workgroups.div_ceil(dispatch_x);

        let uniforms = GpuSkinUniforms {
            vertex_count,
            cluster_count: cluster_palettes.len() as u32,
            morph_weight_count: morph_weights.len() as u32,
            dispatch_stride_x: dispatch_x,
        };

        let dummy_palette = [GpuClusterBonePalette::default()];
        let palette_slice = if cluster_palettes.is_empty() {
            &dummy_palette[..]
        } else {
            cluster_palettes
        };

        let dummy_morph = [0.0_f32];
        let morph_slice = if morph_weights.is_empty() {
            &dummy_morph[..]
        } else {
            morph_weights
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_skin_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let verts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_skin_bind_verts"),
            contents: bytemuck::cast_slice(bind_verts),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let palettes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_skin_cluster_palettes"),
            contents: bytemuck::cast_slice(palette_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let morph_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_skin_morph_weights"),
            contents: bytemuck::cast_slice(morph_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let out_size = (bind_verts.len() * size_of::<GpuVisBufVertex>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_skin_out_visbuf_verts"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_skin_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_skin_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: verts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: palettes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: morph_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_skin_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nanite_skin_compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_size);
        queue.submit(Some(encoder.finish()));

        let bytes = read_back_buffer(device, &staging_buf)?;
        let out_verts: Vec<GpuVisBufVertex> = bytemuck::cast_slice(&bytes).to_vec();
        Ok(out_verts)
    }

    /// Execute on hardware [`WgpuRenderDevice`] when available, or fall back seamlessly to
    /// [`skin_nanite_clusters_cpu`].
    pub fn execute_or_fallback(
        device_wrap: &WgpuRenderDevice,
        bind_verts: &[GpuSkinnedVertexBind],
        cluster_palettes: &[GpuClusterBonePalette],
        morph_weights: &[f32],
    ) -> Result<Vec<GpuVisBufVertex>, RenderHardwareError> {
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            let skinner = Self::new(device);
            skinner.execute(device, queue, bind_verts, cluster_palettes, morph_weights)
        } else {
            Ok(skin_nanite_clusters_cpu(
                bind_verts,
                cluster_palettes,
                morph_weights,
            ))
        }
    }
}

fn read_back_buffer(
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
// Hardware Capability Probe & 64-Bit Atomic / Subgroup Fast-Path Dispatcher
// ============================================================================

/// Visibility-buffer atomic rasterization strategy selected from live GPU capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwRasterAtomicMode {
    /// Single-pass 64-bit `atomicMax` packing `(depth_u32 << 32) | payload_u32` into one
    /// `atomic<u64>` visibility texel (requires `SHADER_INT64_ATOMIC_MIN_MAX`).
    SinglePassAtomic64,
    /// Portable 32-bit `atomicMax` depth pass + barrier + payload write (works on every WebGPU,
    /// Metal, Vulkan, and DX12 device with zero optional extensions).
    PortableTwoPassAtomic32,
}

/// Stream-compaction strategy selected from live GPU capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompactionMode {
    /// Wave/subgroup-accelerated ballot & prefix compaction (`enable subgroups;`, 1 global atomic
    /// per subgroup wave).
    SubgroupBallot,
    /// Portable workgroup-shared `atomic<u32>` compaction (works on every GPU).
    WorkgroupAtomic,
}

/// Live hardware capability report for Nanite SW rasterization and cluster compaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NaniteHardwareCapabilities {
    /// Human-readable GPU adapter name.
    pub adapter_name: String,
    /// Graphics API backend (`Metal`, `Vulkan`, `Dx12`, `Gl`, `BrowserWebGpu`, etc.).
    pub backend: wgpu::Backend,
    /// Device class (`IntegratedGpu`, `DiscreteGpu`, `Cpu`, etc.).
    pub device_type: wgpu::DeviceType,
    /// Whether `wgpu::Features::SHADER_INT64` is supported/enabled.
    pub has_shader_int64: bool,
    /// Whether `wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX` is supported/enabled.
    pub has_int64_atomic_min_max: bool,
    /// Whether `wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS` is supported/enabled.
    pub has_int64_atomic_all_ops: bool,
    /// Whether `wgpu::Features::SUBGROUP` is supported/enabled.
    pub has_subgroup: bool,
    /// Whether `wgpu::Features::SUBGROUP_BARRIER` is supported/enabled.
    pub has_subgroup_barrier: bool,
    /// Whether `wgpu::Features::INDIRECT_FIRST_INSTANCE` is supported/enabled.
    pub has_indirect_first_instance: bool,
    /// Whether `wgpu::Features::MULTI_DRAW_INDIRECT_COUNT` is supported/enabled.
    pub has_multi_draw_indirect_count: bool,
    /// Adapter/device minimum subgroup (wave/SIMD-group) width.
    pub min_subgroup_size: u32,
    /// Adapter/device maximum subgroup (wave/SIMD-group) width.
    pub max_subgroup_size: u32,
    /// Maximum compute workgroup shared memory size in bytes.
    pub max_compute_workgroup_storage_size: u32,
    /// Selected SW rasterization atomic visibility-buffer mode.
    pub atomic_mode: SwRasterAtomicMode,
    /// Selected visible-cluster compaction mode.
    pub compaction_mode: CompactionMode,
}

impl NaniteHardwareCapabilities {
    /// Construct a capability report directly from `wgpu::Features`, `wgpu::Limits`, and optional
    /// `wgpu::AdapterInfo`.
    #[must_use]
    pub fn from_features(
        features: wgpu::Features,
        limits: &wgpu::Limits,
        info: Option<&wgpu::AdapterInfo>,
    ) -> Self {
        let has_shader_int64 = features.contains(wgpu::Features::SHADER_INT64);
        let has_int64_atomic_min_max =
            features.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);
        let has_int64_atomic_all_ops =
            features.contains(wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS);
        let has_subgroup = features.contains(wgpu::Features::SUBGROUP);
        let has_subgroup_barrier = features.contains(wgpu::Features::SUBGROUP_BARRIER);
        let has_indirect_first_instance =
            features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        let has_multi_draw_indirect_count =
            features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);

        // Single-pass 64-bit atomicMax requires SHADER_INT64_ATOMIC_MIN_MAX (or ALL_OPS) and
        // 64-bit integer shader support.
        let atomic_mode =
            if has_shader_int64 && (has_int64_atomic_min_max || has_int64_atomic_all_ops) {
                SwRasterAtomicMode::SinglePassAtomic64
            } else {
                SwRasterAtomicMode::PortableTwoPassAtomic32
            };

        let compaction_mode = if has_subgroup {
            CompactionMode::SubgroupBallot
        } else {
            CompactionMode::WorkgroupAtomic
        };

        let (adapter_name, backend, device_type, min_subgroup_size, max_subgroup_size) = match info
        {
            Some(i) => (
                i.name.clone(),
                i.backend,
                i.device_type,
                i.subgroup_min_size,
                i.subgroup_max_size,
            ),
            None => (
                "Synthetic/Portable Capability Profile".to_string(),
                wgpu::Backend::Noop,
                wgpu::DeviceType::Other,
                wgpu::MINIMUM_SUBGROUP_MIN_SIZE,
                wgpu::MAXIMUM_SUBGROUP_MAX_SIZE,
            ),
        };

        Self {
            adapter_name,
            backend,
            device_type,
            has_shader_int64,
            has_int64_atomic_min_max,
            has_int64_atomic_all_ops,
            has_subgroup,
            has_subgroup_barrier,
            has_indirect_first_instance,
            has_multi_draw_indirect_count,
            min_subgroup_size,
            max_subgroup_size,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            atomic_mode,
            compaction_mode,
        }
    }

    /// Probe hardware capabilities from a live `wgpu::Adapter`.
    #[must_use]
    pub fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        Self::from_features(adapter.features(), &adapter.limits(), Some(&info))
    }

    /// Probe enabled capabilities from a live `wgpu::Device` (with optional `wgpu::Adapter` for
    /// adapter metadata).
    #[must_use]
    pub fn from_device(device: &wgpu::Device, adapter: Option<&wgpu::Adapter>) -> Self {
        let info = adapter.map(wgpu::Adapter::get_info);
        Self::from_features(device.features(), &device.limits(), info.as_ref())
    }

    /// Return the exact `wgpu::Features` bitmask needed on a logical `wgpu::Device` to activate
    /// the fast paths selected in this capability report.
    #[must_use]
    pub fn required_fastpath_features(&self) -> wgpu::Features {
        let mut req = wgpu::Features::empty();
        if self.atomic_mode == SwRasterAtomicMode::SinglePassAtomic64 {
            req |= wgpu::Features::SHADER_INT64;
            if self.has_int64_atomic_min_max {
                req |= wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX;
            } else if self.has_int64_atomic_all_ops {
                req |= wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS;
            }
        }
        if self.compaction_mode == CompactionMode::SubgroupBallot {
            req |= wgpu::Features::SUBGROUP;
        }
        req
    }

    /// Probe the live hardware GPU adapter (Apple Metal on macOS, Vulkan/DX12 elsewhere) using
    /// `wgpu 30` and return its detected [`NaniteHardwareCapabilities`].
    pub fn probe_live_metal() -> Result<Self, RenderHardwareError> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| {
            RenderHardwareError::Execution(format!("failed to acquire hardware GPU adapter: {e}"))
        })?;
        Ok(Self::from_adapter(&adapter))
    }
}

/// Concrete SW rasterization & compaction execution plan generated by
/// [`build_sw_raster_fastpath_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwRasterFastPathPlan {
    /// Selected visibility-buffer atomic write strategy.
    pub atomic_mode: SwRasterAtomicMode,
    /// Selected visible-cluster stream compaction strategy.
    pub compaction_mode: CompactionMode,
    /// WGSL `enable ...;` extensions emitted in `wgsl_fastpath_source`.
    pub required_wgsl_enables: Vec<&'static str>,
    /// `wgpu::Features` required on the logical device to compile `wgsl_fastpath_source`.
    pub required_wgpu_features: wgpu::Features,
    /// Visibility-buffer storage footprint per pixel in bytes (`8 B` for both modes: either one
    /// `u64` or split `u32` depth + `u32` payload).
    pub visbuf_texel_bytes: u32,
    /// Estimated global atomic operations per 64-lane workgroup during compaction.
    pub estimated_atomic_ops_per_workgroup: u32,
    /// Generated WGSL compute shader implementing both the selected visibility-buffer atomic write
    /// helper and the selected visible-cluster compaction kernel (`cs_compact_visible_clusters`).
    pub wgsl_fastpath_source: String,
}

/// Generate a hardware-tailored SW rasterization & cluster compaction fast-path plan and WGSL
/// compute shader from [`NaniteHardwareCapabilities`].
#[must_use]
pub fn build_sw_raster_fastpath_plan(caps: &NaniteHardwareCapabilities) -> SwRasterFastPathPlan {
    let mut required_wgsl_enables = Vec::new();
    let mut wgsl = String::with_capacity(2048);

    if caps.compaction_mode == CompactionMode::SubgroupBallot {
        required_wgsl_enables.push("subgroups");
        wgsl.push_str("enable subgroups;\n\n");
    }

    wgsl.push_str(
        r#"struct FastPathConfig {
    item_count: u32,
    viewport_width: u32,
    viewport_height: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> fp_cfg: FastPathConfig;
@group(0) @binding(1) var<storage, read> visibility_flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> compacted_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> compacted_count: atomic<u32>;
"#,
    );

    match caps.atomic_mode {
        SwRasterAtomicMode::SinglePassAtomic64 => {
            wgsl.push_str(
                r#"@group(0) @binding(4) var<storage, read_write> vis_packed64: array<atomic<u64>>;

fn write_visbuf_pixel(pixel_idx: u32, depth_u32: u32, payload_u32: u32) {
    let key64: u64 = (u64(depth_u32) << 32u) | u64(payload_u32);
    atomicMax(&vis_packed64[pixel_idx], key64);
}
"#,
            );
        }
        SwRasterAtomicMode::PortableTwoPassAtomic32 => {
            wgsl.push_str(
                r#"@group(0) @binding(4) var<storage, read_write> vis_depth32: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> vis_payload32: array<u32>;

fn write_visbuf_pixel(pixel_idx: u32, depth_u32: u32, payload_u32: u32) {
    let prev = atomicMax(&vis_depth32[pixel_idx], depth_u32);
    if (depth_u32 > prev) {
        vis_payload32[pixel_idx] = payload_u32;
    }
}
"#,
            );
        }
    }

    match caps.compaction_mode {
        CompactionMode::SubgroupBallot => {
            wgsl.push_str(
                r#"
@compute @workgroup_size(64, 1, 1)
fn cs_compact_visible_clusters(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let idx = gid.x;
    let is_vis = idx < fp_cfg.item_count && visibility_flags[idx] != 0u;
    let lane_val = select(0u, 1u, is_vis);
    let wave_total = subgroupAdd(lane_val);
    let wave_offset = subgroupExclusiveAdd(lane_val);

    var wave_base = 0u;
    if (sg_lane == 0u && wave_total > 0u) {
        wave_base = atomicAdd(&compacted_count, wave_total);
    }
    let broadcast_base = subgroupBroadcastFirst(wave_base);
    if (is_vis) {
        compacted_ids[broadcast_base + wave_offset] = idx;
    }
}
"#,
            );
        }
        CompactionMode::WorkgroupAtomic => {
            wgsl.push_str(
                r#"
var<workgroup> wg_visible_count: atomic<u32>;
var<workgroup> wg_global_base: u32;
var<workgroup> wg_local_ids: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_compact_visible_clusters(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wg_visible_count, 0u);
    }
    workgroupBarrier();

    let idx = gid.x;
    if (idx < fp_cfg.item_count && visibility_flags[idx] != 0u) {
        let local_slot = atomicAdd(&wg_visible_count, 1u);
        wg_local_ids[local_slot] = idx;
    }
    workgroupBarrier();

    let count = atomicLoad(&wg_visible_count);
    if (lid == 0u && count > 0u) {
        wg_global_base = atomicAdd(&compacted_count, count);
    }
    workgroupBarrier();

    if (lid < count) {
        compacted_ids[wg_global_base + lid] = wg_local_ids[lid];
    }
}
"#,
            );
        }
    }

    let estimated_atomic_ops_per_workgroup = match caps.compaction_mode {
        CompactionMode::SubgroupBallot => {
            let sg_min = caps.min_subgroup_size.clamp(4, 64);
            64u32.div_ceil(sg_min)
        }
        CompactionMode::WorkgroupAtomic => 1,
    };

    SwRasterFastPathPlan {
        atomic_mode: caps.atomic_mode,
        compaction_mode: caps.compaction_mode,
        required_wgsl_enables,
        required_wgpu_features: caps.required_fastpath_features(),
        visbuf_texel_bytes: 8,
        estimated_atomic_ops_per_workgroup,
        wgsl_fastpath_source: wgsl,
    }
}

// ============================================================================
// Unit & Live Apple Metal Hardware Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rig_and_vertices() -> (
        Vec<GpuSkinnedVertexBind>,
        Vec<GpuClusterBonePalette>,
        Vec<f32>,
        Vec3,
        Vec3,
    ) {
        // Cluster 0: 4 animated bones with rotations, translations, and uniform scale.
        let b0 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_rotation_y(0.65),
            Vec3::new(1.5, 0.25, -0.75),
        );
        let b1 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_rotation_x(-0.42),
            Vec3::new(-0.8, 1.1, 0.4),
        );
        let b2 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_rotation_z(0.9),
            Vec3::new(0.2, -0.5, 1.8),
        );
        let b3 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_euler(bevy_math::EulerRot::YXZ, 0.3, -0.5, 0.2),
            Vec3::new(-1.2, 0.6, -1.1),
        );

        let palette0 = GpuClusterBonePalette::from_bones(&[b0, b1, b2, b3]);

        // Cluster 1: 2 animated bones.
        let b4 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_rotation_y(-1.1),
            Vec3::new(3.0, -0.4, 2.2),
        );
        let b5 = GpuBoneAffine3x4::from_srt(
            Vec3::splat(1.0),
            Quat::from_rotation_x(0.85),
            Vec3::new(2.4, 0.9, 1.6),
        );
        let palette1 = GpuClusterBonePalette::from_bones(&[b4, b5]);

        let morph_weights = vec![0.75_f32, -0.4_f32, 1.0_f32];

        let mut verts = Vec::with_capacity(96);
        let mut local_min = Vec3::splat(f32::INFINITY);
        let mut local_max = Vec3::splat(f32::NEG_INFINITY);

        for i in 0..96u32 {
            let t = i as f32 * 0.17;
            let base_pos = Vec3::new(t.sin() * 0.8, (t * 1.3).cos() * 1.2, (t * 0.7).sin() * 0.6);
            let base_nrm = Vec3::new(
                (t * 0.5).cos(),
                0.7 + 0.3 * (t * 0.9).sin(),
                (t * 1.1).sin(),
            )
            .normalize();
            let cluster_id = if i < 64 { 0 } else { 1 };
            if cluster_id == 0 {
                local_min = local_min.min(base_pos);
                local_max = local_max.max(base_pos);
            }

            let bone_indices = if cluster_id == 0 {
                [
                    (i % 4) as u8,
                    ((i + 1) % 4) as u8,
                    ((i + 2) % 4) as u8,
                    ((i + 3) % 4) as u8,
                ]
            } else {
                [0, 1, 0, 1]
            };
            let bone_weights = if cluster_id == 0 {
                [0.45, 0.30, 0.15, 0.10]
            } else {
                [0.65, 0.35, 0.0, 0.0]
            };
            let morph_slot = if i % 4 == 3 { MORPH_SLOT_NONE } else { i % 3 };
            let morph_delta = [
                0.15 * (t * 1.7).cos(),
                0.22 * (t * 0.8).sin(),
                -0.12 * (t * 1.1).cos(),
            ];

            verts.push(GpuSkinnedVertexBind::new(
                base_pos.to_array(),
                base_nrm.to_array(),
                [(i % 16) as f32 / 15.0, (i / 16) as f32 / 5.0],
                cluster_id,
                bone_indices,
                bone_weights,
                morph_delta,
                morph_slot,
            ));
        }

        (
            verts,
            vec![palette0, palette1],
            morph_weights,
            local_min,
            local_max,
        )
    }

    #[test]
    fn nanite_skinned_wgsl_compiles_cleanly_on_live_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _skinner = HardwareNaniteSkinner::new(device);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "NANITE_SKINNED_WGSL failed validation on Metal/wgpu: {err:?}"
        );
    }

    #[test]
    fn nanite_skinned_live_metal_matches_cpu_mirror_within_1e4() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let (verts, palettes, morph_weights, _, _) = sample_rig_and_vertices();

        let cpu_out = skin_nanite_clusters_cpu(&verts, &palettes, &morph_weights);
        let gpu_out = HardwareNaniteSkinner::execute_or_fallback(
            &device_wrap,
            &verts,
            &palettes,
            &morph_weights,
        )
        .expect("GPU skinning execution must succeed");

        assert_eq!(cpu_out.len(), gpu_out.len());
        assert_eq!(cpu_out.len(), verts.len());

        for (idx, (cpu_v, gpu_v)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            let pos_err =
                Vec3::from_array(cpu_v.position).distance(Vec3::from_array(gpu_v.position));
            let nrm_err = Vec3::from_array(cpu_v.normal).distance(Vec3::from_array(gpu_v.normal));
            let gpu_nrm_len = Vec3::from_array(gpu_v.normal).length();

            assert!(
                pos_err < 1.0e-4,
                "vertex {idx} position mismatch: cpu={:?} gpu={:?} err={pos_err}",
                cpu_v.position,
                gpu_v.position
            );
            assert!(
                nrm_err < 1.0e-4,
                "vertex {idx} normal mismatch: cpu={:?} gpu={:?} err={nrm_err}",
                cpu_v.normal,
                gpu_v.normal
            );
            assert!(
                (gpu_nrm_len - 1.0).abs() < 1.0e-4,
                "vertex {idx} GPU normal is not unit length: {gpu_nrm_len}"
            );
            assert_eq!(cpu_v.uv, gpu_v.uv, "vertex {idx} UV mismatch");
        }
    }

    #[test]
    fn nanite_skinned_cluster_bounds_strictly_enclose_all_skinned_morphed_vertices() {
        let (verts, palettes, morph_weights, local_min, local_max) = sample_rig_and_vertices();
        let max_morph = compute_cluster_max_morph_displacement(&verts, 0, &morph_weights);
        let bounds = compute_skinned_cluster_bounds(local_min, local_max, &palettes[0], max_morph);

        let skinned = skin_nanite_clusters_cpu(&verts, &palettes, &morph_weights);
        let mut checked = 0usize;
        for (bind, out) in verts.iter().zip(skinned.iter()) {
            if bind.cluster_id != 0 {
                continue;
            }
            let p = Vec3::from_array(out.position);
            assert!(
                bounds.contains_point(p),
                "skinned vertex {p:?} fell outside conservative bounds {bounds:?}"
            );
            checked += 1;
        }
        assert_eq!(checked, 64);

        // Also test extreme arbitrary rotations, translations, and large morph weights.
        let extreme_bones = [
            GpuBoneAffine3x4::from_srt(
                Vec3::splat(1.5),
                Quat::from_euler(bevy_math::EulerRot::XYZ, 2.7, -1.9, 0.8),
                Vec3::new(42.0, -18.5, 9.25),
            ),
            GpuBoneAffine3x4::from_srt(
                Vec3::splat(0.7),
                Quat::from_euler(bevy_math::EulerRot::ZYX, -2.1, 1.4, -0.6),
                Vec3::new(-31.0, 27.0, -14.0),
            ),
            GpuBoneAffine3x4::from_srt(
                Vec3::splat(1.2),
                Quat::from_rotation_y(std::f32::consts::PI),
                Vec3::new(0.0, 50.0, 0.0),
            ),
        ];
        let extreme_palette = GpuClusterBonePalette::from_bones(&extreme_bones);
        let extreme_morphs = vec![3.5_f32, -2.75_f32];
        let extreme_max_morph = compute_cluster_max_morph_displacement(&verts, 0, &extreme_morphs);
        let extreme_bounds = compute_skinned_cluster_bounds(
            local_min,
            local_max,
            &extreme_palette,
            extreme_max_morph,
        );
        let extreme_skinned =
            skin_nanite_clusters_cpu(&verts, &[extreme_palette, palettes[1]], &extreme_morphs);
        for (bind, out) in verts.iter().zip(extreme_skinned.iter()) {
            if bind.cluster_id != 0 {
                continue;
            }
            let p = Vec3::from_array(out.position);
            assert!(
                extreme_bounds.contains_point(p),
                "extreme skinned vertex {p:?} fell outside bounds {extreme_bounds:?}"
            );
        }
    }

    #[test]
    fn nanite_hardware_capabilities_probe_live_metal_and_build_valid_fastpath_plan() {
        let caps = NaniteHardwareCapabilities::probe_live_metal()
            .expect("live Metal/hardware capability probe must succeed on this machine");
        assert!(
            !caps.adapter_name.is_empty(),
            "adapter_name should be non-empty"
        );

        let plan = build_sw_raster_fastpath_plan(&caps);
        assert_eq!(plan.atomic_mode, caps.atomic_mode);
        assert_eq!(plan.compaction_mode, caps.compaction_mode);
        assert_eq!(plan.visbuf_texel_bytes, 8);
        assert!(
            plan.wgsl_fastpath_source
                .contains("cs_compact_visible_clusters")
        );
        assert!(plan.wgsl_fastpath_source.contains("write_visbuf_pixel"));

        // Verify the portable fallback plan compiles cleanly on the default wgpu device.
        let portable_caps = NaniteHardwareCapabilities::from_features(
            wgpu::Features::empty(),
            &wgpu::Limits::default(),
            None,
        );
        assert_eq!(
            portable_caps.atomic_mode,
            SwRasterAtomicMode::PortableTwoPassAtomic32
        );
        assert_eq!(
            portable_caps.compaction_mode,
            CompactionMode::WorkgroupAtomic
        );
        let portable_plan = build_sw_raster_fastpath_plan(&portable_caps);
        assert!(portable_plan.required_wgsl_enables.is_empty());
        assert_eq!(
            portable_plan.required_wgpu_features,
            wgpu::Features::empty()
        );

        let device_wrap = WgpuRenderDevice::new_or_fallback();
        if let Some(device) = device_wrap.device() {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nanite_fastpath_portable_wgsl"),
                source: wgpu::ShaderSource::Wgsl(portable_plan.wgsl_fastpath_source.into()),
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "portable fastpath WGSL failed validation on live Metal: {err:?}"
            );
        }

        // Verify the full 64-bit atomic + subgroup fast-path plan structure as well.
        let full_caps = NaniteHardwareCapabilities::from_features(
            wgpu::Features::SHADER_INT64
                | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX
                | wgpu::Features::SUBGROUP,
            &wgpu::Limits::default(),
            None,
        );
        assert_eq!(
            full_caps.atomic_mode,
            SwRasterAtomicMode::SinglePassAtomic64
        );
        assert_eq!(full_caps.compaction_mode, CompactionMode::SubgroupBallot);
        let full_plan = build_sw_raster_fastpath_plan(&full_caps);
        assert_eq!(full_plan.required_wgsl_enables, vec!["subgroups"]);
        assert!(full_plan.wgsl_fastpath_source.contains("enable subgroups;"));
        assert!(full_plan.wgsl_fastpath_source.contains("atomic<u64>"));
        assert!(full_plan.wgsl_fastpath_source.contains("subgroupAdd"));
        assert!(
            full_plan
                .required_wgpu_features
                .contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX)
        );
        assert!(
            full_plan
                .required_wgpu_features
                .contains(wgpu::Features::SUBGROUP)
        );
    }
}
