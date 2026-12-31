// SPDX-License-Identifier: MPL-2.0
//! Decoupled Resident GPU Scene Contract (`foreplay-render::rays_house::scene_contract`).
//!
//! Completely independent of `bevy_ecs`: manages stable IDs (`MeshId`, `MaterialId`,
//! `LightId`, `InstanceId`), fine-grained `StructureVersion` vs `TransformVersion` dirty
//! tracking, `LightRemap` (`translate_light_index`) so temporal ReSTIR reservoirs survive
//! light edits/streaming, `prev_transform` (`3x4` row-major) history, `INSTANCE_FLAG_LEANS`
//! vs `INSTANCE_FLAG_MOVING_CASTER`, `DgfClusterLeaf` quantized triangle clusters, and
//! `HeterogeneousLeafKind` (`DgfTriangleOmm`, `GaussianSplat48`, `HoloPrismOrBrick`,
//! `TetRestPoseFInv` with 3x3 inverse deformation Jacobian).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use bevy_math::{Mat3, Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::arbor_nanite_gpu::{
    CanopyGaussianSplat48, SoftwareOmm64, TetCageDeformed, TetCageRestBind,
};
use crate::gen2_moonshots::{HoloPrismFace64, UnifiedHoloBrick64};
use crate::gpu_pathtracer::GpuPathTriangle;
use crate::sexos_gpu::{Aabb3, Cwbvh8, Cwbvh8Node, TlasBlasCache, TlasInstanceDesc};

use super::{
    INSTANCE_FLAG_CUTOUT_OMM, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS,
    INSTANCE_FLAG_MOVING_CASTER, INSTANCE_FLAG_NONE, INSTANCE_FLAG_SUN_DYNAMIC, RaysHouseLight,
    TLAS_MASK_SUN_DYNAMIC, TLAS_MASK_SUN_STATIC,
};

/// Re-exported alias matching `rayengine` naming for wind-swaying foliage instances
/// whose shadow-ray hits must NOT invalidate temporal shadow history.
pub const GPU_INSTANCE_LEANS: u32 = INSTANCE_FLAG_LEANS;
/// Moving-caster instance flag that invalidates temporal shadow history on motion.
pub const GPU_INSTANCE_MOVING_CASTER: u32 = INSTANCE_FLAG_MOVING_CASTER;
/// Alpha-cutout `SoftwareOmm64` instance flag.
pub const GPU_INSTANCE_CUTOUT_OMM: u32 = INSTANCE_FLAG_CUTOUT_OMM;
/// Refractive glass / water Beer-Lambert instance flag.
pub const GPU_INSTANCE_GLASS_OR_WATER: u32 = INSTANCE_FLAG_GLASS_OR_WATER;

/// Sentinel invalid light slot written into [`LightRemap::translate_light_index`]
/// when a previous-frame light no longer exists in the current frame.
pub const INVALID_LIGHT_SLOT: u32 = u32::MAX;

/// Maximum triangles packed into a single [`DgfClusterLeaf`].
pub const DGF_CLUSTER_MAX_TRIS: usize = 64;
/// Maximum vertices packed into a single [`DgfClusterLeaf`].
pub const DGF_CLUSTER_MAX_VERTS: usize = 64;

// ============================================================================
// Stable Scene Identifiers & Dirty Versions
// ============================================================================

/// Stable mesh asset identifier across streaming and scene edits.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct MeshId(pub u64);

/// Stable material identifier across streaming and scene edits.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct MaterialId(pub u64);

/// Stable light identifier across streaming, insertion, and deletion.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct LightId(pub u64);

/// Stable instance identifier across streaming and transforms.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct InstanceId(pub u64);

/// Monotonic version bumped on BLAS geometry, instance membership, or topology edits.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct StructureVersion(pub u64);

/// Monotonic version bumped when only instance transforms or tet cages move.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TransformVersion(pub u64);

/// Monotonic version bumped on material parameter edits.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct MaterialVersion(pub u64);

/// Monotonic version bumped on light additions, deletions, or radiance edits.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct LightVersion(pub u64);

static NEXT_CONTRACT_ID: AtomicU64 = AtomicU64::new(1);

/// Composite dirty-tracking state separating structural rebuilds from transform-only updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SceneDirtyState {
    /// Unique contract instance identity so two separate `GpuSceneContract`s never alias versions.
    pub contract_id: u64,
    pub structure_version: StructureVersion,
    pub transform_version: TransformVersion,
    pub material_version: MaterialVersion,
    pub light_version: LightVersion,
}

impl SceneDirtyState {
    /// True if BLAS buffers or TLAS topology must be rebuilt relative to `synced`.
    #[inline]
    #[must_use]
    pub const fn needs_structure_rebuild(self, synced: Self) -> bool {
        self.contract_id != synced.contract_id
            || self.structure_version.0 != synced.structure_version.0
    }

    /// True if TLAS transforms or tet rest-pose Jacobians changed since `synced`.
    #[inline]
    #[must_use]
    pub const fn needs_transform_update(self, synced: Self) -> bool {
        self.contract_id != synced.contract_id
            || self.transform_version.0 != synced.transform_version.0
            || self.structure_version.0 != synced.structure_version.0
    }

    /// True if materials changed since `synced`.
    #[inline]
    #[must_use]
    pub const fn needs_material_update(self, synced: Self) -> bool {
        self.contract_id != synced.contract_id
            || self.material_version.0 != synced.material_version.0
    }

    /// True if lights or `LightTree` changed since `synced`.
    #[inline]
    #[must_use]
    pub const fn needs_light_rebuild(self, synced: Self) -> bool {
        self.contract_id != synced.contract_id || self.light_version.0 != synced.light_version.0
    }
}

/// Evaluates whether an instance's motion invalidates temporal shadow reservoirs.
#[derive(Clone, Copy, Debug, Default)]
pub struct InstanceMotionPolicy;

impl InstanceMotionPolicy {
    /// True if `INSTANCE_FLAG_LEANS` is set (wind-swaying vegetation).
    #[inline]
    #[must_use]
    pub const fn is_leaning(flags: u32) -> bool {
        (flags & GPU_INSTANCE_LEANS) != 0
    }

    /// True if motion on this instance invalidates temporal shadow history.
    /// `GPU_INSTANCE_LEANS` suppresses moving-caster shadow invalidation so trees
    /// swaying in wind keep stable ReSTIR shadow reservoirs (`rayengine v0.1.7`).
    #[inline]
    #[must_use]
    pub const fn invalidates_shadow_history(flags: u32) -> bool {
        (flags & GPU_INSTANCE_MOVING_CASTER) != 0 && (flags & GPU_INSTANCE_LEANS) == 0
    }
}

// ============================================================================
// Heterogeneous Leaf Kind & DGF Quantized Triangle Cluster
// ============================================================================

/// 2-bit leaf payload discriminator carried per instance / leaf cluster (`0..=3`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeterogeneousLeafKind {
    /// `00`: Quantized DGF triangle cluster + `SoftwareOmm64` micro-triangle mask.
    #[default]
    DgfTriangleOmm = 0,
    /// `01`: Anisotropic 48-byte `CanopyGaussianSplat48` L1-SH volume splat.
    GaussianSplat48 = 1,
    /// `10`: `HoloPrismFace64` Chebyshev surface or `UnifiedHoloBrick64` 6-bit SDF brick.
    HoloPrismOrBrick = 2,
    /// `11`: Animated rig / foliage cage using `3x3` inverse deformation Jacobian $F^{-1}$.
    TetRestPoseFInv = 3,
}

impl HeterogeneousLeafKind {
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 0x3 {
            0 => Self::DgfTriangleOmm,
            1 => Self::GaussianSplat48,
            2 => Self::HoloPrismOrBrick,
            _ => Self::TetRestPoseFInv,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[inline]
fn encode_oct_u16(n: Vec3) -> u16 {
    let d = n.normalize_or_zero();
    let l1 = (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-8);
    let mut ox = d.x / l1;
    let mut oz = d.z / l1;
    if d.y < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - oz.abs()) * sx;
        let fz = (1.0 - ox.abs()) * sz;
        ox = fx;
        oz = fz;
    }
    let u = ((ox * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    let v = ((oz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    (u & 0xFF) | ((v & 0xFF) << 8)
}

#[inline]
fn decode_oct_u16(packed: u16) -> Vec3 {
    let ox = ((packed & 0xFF) as f32 / 255.0) * 2.0 - 1.0;
    let oz = (((packed >> 8) & 0xFF) as f32 / 255.0) * 2.0 - 1.0;
    let oy = 1.0 - ox.abs() - oz.abs();
    let (fx, fz) = if oy < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - oz.abs()) * sx, (1.0 - ox.abs()) * sz)
    } else {
        (ox, oz)
    };
    Vec3::new(fx, oy, fz).normalize_or_zero()
}

/// Dense quantized triangle cluster leaf (`800` bytes, `Pod + Zeroable`):
/// up to `64` `16-bit`-quantized vertices + octahedral normals and `64` indexed
/// micro-triangles referencing `SoftwareOmm64` masks.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DgfClusterLeaf {
    /// `xyz` = cluster local AABB min anchor, `w` = uniform `u16` quantization step.
    pub origin_step: [f32; 4],
    pub vertex_count: u16,
    pub tri_count: u16,
    pub material_slot: u32,
    pub omm_base_idx: u32,
    pub flags: u32,
    /// `[qx, qy, qz, packed_oct_normal_u16]`.
    pub vertices: [[u16; 4]; DGF_CLUSTER_MAX_VERTS],
    /// `[v0, v1, v2, local_omm_offset]`.
    pub tris: [[u8; 4]; DGF_CLUSTER_MAX_TRIS],
}

const _: () = assert!(std::mem::size_of::<DgfClusterLeaf>() == 800);

impl Default for DgfClusterLeaf {
    fn default() -> Self {
        Self {
            origin_step: [0.0, 0.0, 0.0, 1.0 / 65535.0],
            vertex_count: 0,
            tri_count: 0,
            material_slot: 0,
            omm_base_idx: 0,
            flags: 0,
            vertices: [[0; 4]; DGF_CLUSTER_MAX_VERTS],
            tris: [[0; 4]; DGF_CLUSTER_MAX_TRIS],
        }
    }
}

impl DgfClusterLeaf {
    /// Pack a slice of `GpuPathTriangle`s into quantized `DgfClusterLeaf` chunks
    /// (up to 64 vertices / 64 triangles per leaf, deduplicating exact vertices within each cluster).
    #[must_use]
    pub fn encode_triangles(
        triangles: &[GpuPathTriangle],
        material_slot: u32,
        omm_base_idx: u32,
        flags: u32,
    ) -> Vec<Self> {
        if triangles.is_empty() {
            return Vec::new();
        }
        let mut leaves = Vec::new();
        let mut cursor = 0usize;
        while cursor < triangles.len() {
            // Maximum 21 unshared triangles = 63 vertices <= 64, or up to 64 shared triangles.
            let mut batch_tris = Vec::new();
            let mut vert_keys: Vec<([u32; 3], [u32; 3])> = Vec::new();
            let mut batch_bounds = Aabb3::EMPTY;

            while cursor < triangles.len() && batch_tris.len() < DGF_CLUSTER_MAX_TRIS {
                let t = &triangles[cursor];
                let pts = [
                    (
                        [t.p0[0].to_bits(), t.p0[1].to_bits(), t.p0[2].to_bits()],
                        [t.n0[0].to_bits(), t.n0[1].to_bits(), t.n0[2].to_bits()],
                    ),
                    (
                        [t.p1[0].to_bits(), t.p1[1].to_bits(), t.p1[2].to_bits()],
                        [t.n1[0].to_bits(), t.n1[1].to_bits(), t.n1[2].to_bits()],
                    ),
                    (
                        [t.p2[0].to_bits(), t.p2[1].to_bits(), t.p2[2].to_bits()],
                        [t.n2[0].to_bits(), t.n2[1].to_bits(), t.n2[2].to_bits()],
                    ),
                ];

                let mut new_verts_needed = 0usize;
                for k in &pts {
                    if !vert_keys.contains(k) {
                        new_verts_needed += 1;
                    }
                }
                if vert_keys.len() + new_verts_needed > DGF_CLUSTER_MAX_VERTS {
                    break;
                }

                let mut idx_tri = [0u8; 3];
                for (slot, k) in pts.iter().enumerate() {
                    if let Some(existing) = vert_keys.iter().position(|v| v == k) {
                        idx_tri[slot] = existing as u8;
                    } else {
                        let new_idx = vert_keys.len();
                        vert_keys.push(*k);
                        batch_bounds = batch_bounds.grow_point(Vec3::new(
                            f32::from_bits(k.0[0]),
                            f32::from_bits(k.0[1]),
                            f32::from_bits(k.0[2]),
                        ));
                        idx_tri[slot] = new_idx as u8;
                    }
                }
                batch_tris.push((idx_tri, cursor));
                cursor += 1;
            }

            let extent = (batch_bounds.max - batch_bounds.min)
                .max_element()
                .max(1e-6);
            let step = extent / 65535.0;
            let inv_step = 1.0 / step;

            let mut leaf = Self {
                origin_step: [
                    batch_bounds.min.x,
                    batch_bounds.min.y,
                    batch_bounds.min.z,
                    step,
                ],
                vertex_count: vert_keys.len() as u16,
                tri_count: batch_tris.len() as u16,
                material_slot,
                omm_base_idx,
                flags,
                ..Default::default()
            };

            for (vi, (pb, nb)) in vert_keys.iter().enumerate() {
                let p = Vec3::new(
                    f32::from_bits(pb[0]),
                    f32::from_bits(pb[1]),
                    f32::from_bits(pb[2]),
                );
                let n = Vec3::new(
                    f32::from_bits(nb[0]),
                    f32::from_bits(nb[1]),
                    f32::from_bits(nb[2]),
                );
                let rel = (p - batch_bounds.min) * inv_step;
                leaf.vertices[vi] = [
                    rel.x.round().clamp(0.0, 65535.0) as u16,
                    rel.y.round().clamp(0.0, 65535.0) as u16,
                    rel.z.round().clamp(0.0, 65535.0) as u16,
                    encode_oct_u16(n),
                ];
            }

            for (ti, (tri_idx, orig_tri_offset)) in batch_tris.iter().enumerate() {
                let local_omm = (orig_tri_offset
                    .saturating_sub(batch_tris.first().map_or(0, |f| f.1)))
                .min(255) as u8;
                leaf.tris[ti] = [tri_idx[0], tri_idx[1], tri_idx[2], local_omm];
            }

            leaves.push(leaf);
        }
        leaves
    }

    /// Quantized local vertex position & decoded normal for `vert_idx`.
    #[must_use]
    pub fn decode_vertex(&self, vert_idx: usize) -> Option<(Vec3, Vec3)> {
        if vert_idx >= self.vertex_count as usize {
            return None;
        }
        let v = self.vertices[vert_idx];
        let origin = Vec3::new(
            self.origin_step[0],
            self.origin_step[1],
            self.origin_step[2],
        );
        let step = self.origin_step[3];
        let pos = origin + Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32) * step;
        let norm = decode_oct_u16(v[3]);
        Some((pos, norm))
    }

    /// Reconstruct triangle `tri_idx` as a `GpuPathTriangle` using `template_material`.
    #[must_use]
    pub fn decode_triangle(
        &self,
        tri_idx: usize,
        albedo: [f32; 4],
        emissive: [f32; 4],
        material_params: [f32; 4],
    ) -> Option<GpuPathTriangle> {
        if tri_idx >= self.tri_count as usize {
            return None;
        }
        let idx = self.tris[tri_idx];
        let (p0, n0) = self.decode_vertex(idx[0] as usize)?;
        let (p1, n1) = self.decode_vertex(idx[1] as usize)?;
        let (p2, n2) = self.decode_vertex(idx[2] as usize)?;
        Some(GpuPathTriangle {
            p0: [p0.x, p0.y, p0.z, 1.0],
            p1: [p1.x, p1.y, p1.z, 1.0],
            p2: [p2.x, p2.y, p2.z, 1.0],
            n0: [n0.x, n0.y, n0.z, 0.0],
            n1: [n1.x, n1.y, n1.z, 0.0],
            n2: [n2.x, n2.y, n2.z, 0.0],
            albedo,
            emissive,
            material_params,
        })
    }
}

// ============================================================================
// GPU-Aligned 3x4 Transform, Tet F^-1 Transform, Material & Instance Records
// ============================================================================

/// Row-major `3x4` affine matrix (`48` bytes) matching `wgpu::TlasInstance::transform`
/// and storing compact previous/current transforms in WGSL storage buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuTransform3x4 {
    pub rows: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<GpuTransform3x4>() == 48);

impl Default for GpuTransform3x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GpuTransform3x4 {
    pub const IDENTITY: Self = Self {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
    };

    #[must_use]
    pub fn from_mat4(m: Mat4) -> Self {
        let c0 = m.x_axis;
        let c1 = m.y_axis;
        let c2 = m.z_axis;
        let c3 = m.w_axis;
        Self {
            rows: [
                [c0.x, c1.x, c2.x, c3.x],
                [c0.y, c1.y, c2.y, c3.y],
                [c0.z, c1.z, c2.z, c3.z],
            ],
        }
    }

    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_cols(
            Vec4::new(self.rows[0][0], self.rows[1][0], self.rows[2][0], 0.0),
            Vec4::new(self.rows[0][1], self.rows[1][1], self.rows[2][1], 0.0),
            Vec4::new(self.rows[0][2], self.rows[1][2], self.rows[2][2], 0.0),
            Vec4::new(self.rows[0][3], self.rows[1][3], self.rows[2][3], 1.0),
        )
    }

    #[must_use]
    pub const fn to_wgpu_row_major_12(self) -> [f32; 12] {
        [
            self.rows[0][0],
            self.rows[0][1],
            self.rows[0][2],
            self.rows[0][3],
            self.rows[1][0],
            self.rows[1][1],
            self.rows[1][2],
            self.rows[1][3],
            self.rows[2][0],
            self.rows[2][1],
            self.rows[2][2],
            self.rows[2][3],
        ]
    }

    #[inline]
    #[must_use]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.rows[0][0] * p.x + self.rows[0][1] * p.y + self.rows[0][2] * p.z + self.rows[0][3],
            self.rows[1][0] * p.x + self.rows[1][1] * p.y + self.rows[1][2] * p.z + self.rows[1][3],
            self.rows[2][0] * p.x + self.rows[2][1] * p.y + self.rows[2][2] * p.z + self.rows[2][3],
        )
    }

    #[inline]
    #[must_use]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.rows[0][0] * v.x + self.rows[0][1] * v.y + self.rows[0][2] * v.z,
            self.rows[1][0] * v.x + self.rows[1][1] * v.y + self.rows[1][2] * v.z,
            self.rows[2][0] * v.x + self.rows[2][1] * v.y + self.rows[2][2] * v.z,
        )
    }
}

/// Precomputed `3x3` inverse deformation Jacobian $F^{-1} = D_m D_s^{-1}$ (`64` bytes)
/// for [`HeterogeneousLeafKind::TetRestPoseFInv`] so animated rigs and swaying trees
/// transform rays into static rest pose without ever rebuilding their BLAS.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TetRestPoseTransform {
    /// Row 0 of `F^-1` in `xyz`, `rest_v0.x` in `w`.
    pub row0_rest_x: [f32; 4],
    /// Row 1 of `F^-1` in `xyz`, `rest_v0.y` in `w`.
    pub row1_rest_y: [f32; 4],
    /// Row 2 of `F^-1` in `xyz`, `rest_v0.z` in `w`.
    pub row2_rest_z: [f32; 4],
    /// `deformed_v0.xyz` in `xyz`, `valid` (`1.0` if invertible, `0.0` otherwise) in `w`.
    pub deformed_v0_valid: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TetRestPoseTransform>() == 64);

impl Default for TetRestPoseTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl TetRestPoseTransform {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            row0_rest_x: [1.0, 0.0, 0.0, 0.0],
            row1_rest_y: [0.0, 1.0, 0.0, 0.0],
            row2_rest_z: [0.0, 0.0, 1.0, 0.0],
            deformed_v0_valid: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Compute $F^{-1} = D_m D_s^{-1}$ directly from rest & deformed tetrahedron cages.
    #[must_use]
    pub fn from_tet_cages(rest: &TetCageRestBind, deformed: &TetCageDeformed) -> Self {
        let r0 = Vec3::new(rest.v[0][0], rest.v[0][1], rest.v[0][2]);
        let r1 = Vec3::new(rest.v[1][0], rest.v[1][1], rest.v[1][2]);
        let r2 = Vec3::new(rest.v[2][0], rest.v[2][1], rest.v[2][2]);
        let r3 = Vec3::new(rest.v[3][0], rest.v[3][1], rest.v[3][2]);

        let d0 = Vec3::new(deformed.v[0][0], deformed.v[0][1], deformed.v[0][2]);
        let d1 = Vec3::new(deformed.v[1][0], deformed.v[1][1], deformed.v[1][2]);
        let d2 = Vec3::new(deformed.v[2][0], deformed.v[2][1], deformed.v[2][2]);
        let d3 = Vec3::new(deformed.v[3][0], deformed.v[3][1], deformed.v[3][2]);

        let dm = Mat3::from_cols(r1 - r0, r2 - r0, r3 - r0);
        let ds = Mat3::from_cols(d1 - d0, d2 - d0, d3 - d0);
        let det = ds.determinant();
        if det.abs() < 1e-8 || !det.is_finite() {
            return Self {
                row0_rest_x: [1.0, 0.0, 0.0, r0.x],
                row1_rest_y: [0.0, 1.0, 0.0, r0.y],
                row2_rest_z: [0.0, 0.0, 1.0, r0.z],
                deformed_v0_valid: [d0.x, d0.y, d0.z, 0.0],
            };
        }
        let f_inv = dm * ds.inverse();
        let c0 = f_inv.x_axis;
        let c1 = f_inv.y_axis;
        let c2 = f_inv.z_axis;
        Self {
            row0_rest_x: [c0.x, c1.x, c2.x, r0.x],
            row1_rest_y: [c0.y, c1.y, c2.y, r0.y],
            row2_rest_z: [c0.z, c1.z, c2.z, r0.z],
            deformed_v0_valid: [d0.x, d0.y, d0.z, 1.0],
        }
    }

    /// Transform a ray from deformed space into the static rest-pose BLAS space.
    #[inline]
    #[must_use]
    pub fn transform_ray(&self, origin: Vec3, dir: Vec3) -> Option<(Vec3, Vec3)> {
        if self.deformed_v0_valid[3] < 0.5 {
            return None;
        }
        let f_inv = Mat3::from_cols(
            Vec3::new(
                self.row0_rest_x[0],
                self.row1_rest_y[0],
                self.row2_rest_z[0],
            ),
            Vec3::new(
                self.row0_rest_x[1],
                self.row1_rest_y[1],
                self.row2_rest_z[1],
            ),
            Vec3::new(
                self.row0_rest_x[2],
                self.row1_rest_y[2],
                self.row2_rest_z[2],
            ),
        );
        let r0 = Vec3::new(
            self.row0_rest_x[3],
            self.row1_rest_y[3],
            self.row2_rest_z[3],
        );
        let d0 = Vec3::new(
            self.deformed_v0_valid[0],
            self.deformed_v0_valid[1],
            self.deformed_v0_valid[2],
        );
        Some((r0 + f_inv * (origin - d0), f_inv * dir))
    }

    /// Forward deformation Jacobian $F = (F^{-1})^{-1}$ mapping rest-space hit back to deformed space.
    #[must_use]
    pub fn forward_jacobian(&self) -> Option<Mat3> {
        if self.deformed_v0_valid[3] < 0.5 {
            return None;
        }
        let f_inv = Mat3::from_cols(
            Vec3::new(
                self.row0_rest_x[0],
                self.row1_rest_y[0],
                self.row2_rest_z[0],
            ),
            Vec3::new(
                self.row0_rest_x[1],
                self.row1_rest_y[1],
                self.row2_rest_z[1],
            ),
            Vec3::new(
                self.row0_rest_x[2],
                self.row1_rest_y[2],
                self.row2_rest_z[2],
            ),
        );
        let det = f_inv.determinant();
        if det.abs() < 1e-8 {
            None
        } else {
            Some(f_inv.inverse())
        }
    }
}

/// GPU-aligned PBR + Beer-Lambert glass material descriptor (`64` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMaterialDesc {
    /// `rgb` = linear albedo, `a` = opacity / alpha cutoff threshold.
    pub albedo_opacity: [f32; 4],
    /// `rgb` = linear HDR emissive radiance, `a` = emissive scalar boost.
    pub emissive_power: [f32; 4],
    /// `x` = roughness `[0.02, 1.0]`, `y` = metallic `[0.0, 1.0]`, `z` = IOR, `w` = Beer-Lambert absorption `sigma_a`.
    pub pbr_params: [f32; 4],
    /// `x` = Beer-Lambert RGB tint absorption / `flags`, `y` = `leaf_kind`, `z` = `palette_id`, `w` = flags bitmask.
    pub beer_tint_flags: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMaterialDesc>() == 64);

impl Default for GpuMaterialDesc {
    fn default() -> Self {
        Self {
            albedo_opacity: [0.8, 0.8, 0.8, 1.0],
            emissive_power: [0.0, 0.0, 0.0, 0.0],
            pbr_params: [0.5, 0.0, 1.5, 0.0],
            beer_tint_flags: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

impl GpuMaterialDesc {
    /// Diffuse / GGX opaque PBR material.
    #[must_use]
    pub fn pbr(albedo: [f32; 3], roughness: f32, metallic: f32) -> Self {
        Self {
            albedo_opacity: [albedo[0], albedo[1], albedo[2], 1.0],
            emissive_power: [0.0, 0.0, 0.0, 0.0],
            pbr_params: [
                roughness.clamp(0.02, 1.0),
                metallic.clamp(0.0, 1.0),
                1.5,
                0.0,
            ],
            beer_tint_flags: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Emissive panel / area emitter material.
    #[must_use]
    pub fn emissive(albedo: [f32; 3], emissive_rgb: [f32; 3], power_scale: f32) -> Self {
        Self {
            albedo_opacity: [albedo[0], albedo[1], albedo[2], 1.0],
            emissive_power: [
                emissive_rgb[0] * power_scale,
                emissive_rgb[1] * power_scale,
                emissive_rgb[2] * power_scale,
                power_scale,
            ],
            pbr_params: [0.5, 0.0, 1.5, 0.0],
            beer_tint_flags: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Transmissive dielectric glass material with Beer-Lambert volume absorption `sigma_rgb`.
    #[must_use]
    pub fn glass(ior: f32, roughness: f32, sigma_rgb: [f32; 3]) -> Self {
        let sigma_mean = (sigma_rgb[0] + sigma_rgb[1] + sigma_rgb[2]) / 3.0;
        Self {
            albedo_opacity: [1.0, 1.0, 1.0, 0.0],
            emissive_power: [0.0, 0.0, 0.0, 0.0],
            pbr_params: [
                roughness.clamp(0.02, 1.0),
                0.0,
                ior.max(1.0),
                sigma_mean.max(0.0),
            ],
            beer_tint_flags: [
                sigma_rgb[0].max(0.0),
                sigma_rgb[1].max(0.0),
                sigma_rgb[2].max(0.0),
                f32::from_bits(GPU_INSTANCE_GLASS_OR_WATER),
            ],
        }
    }
}

/// GPU-aligned per-instance record (`192` bytes, `Pod + Zeroable`).
///
/// Carries both current `local_to_world` and `prev_local_to_world` `3x4` matrices,
/// `world_to_local`, BLAS node/triangle slice offsets, OMM/tet-cage offsets, and
/// [`HeterogeneousLeafKind`] + `INSTANCE_FLAG_*`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuInstanceRecord {
    pub local_to_world: GpuTransform3x4,
    pub prev_local_to_world: GpuTransform3x4,
    pub world_to_local: GpuTransform3x4,
    pub mesh_slot: u32,
    pub material_slot: u32,
    pub flags: u32,
    pub leaf_kind: u32,
    pub blas_node_offset: u32,
    pub blas_node_count: u32,
    pub tri_offset: u32,
    pub tri_count: u32,
    pub omm_offset: u32,
    pub tet_offset: u32,
    pub splat_or_prism_offset: u32,
    pub splat_or_prism_count: u32,
}

const _: () = assert!(std::mem::size_of::<GpuInstanceRecord>() == 192);

// ============================================================================
// LightRemap (Stable LightId <-> Dense Slot across Edits & Streaming)
// ============================================================================

/// Deterministic light-index remapping table surviving additions, removals,
/// and Morton reordering so ReSTIR temporal reservoirs translate `prev_slot -> curr_slot`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LightRemap {
    /// Indexed by previous frame's dense light slot -> current frame's dense slot
    /// (or [`INVALID_LIGHT_SLOT`] if the light was removed).
    pub translate_light_index: Vec<u32>,
    /// Inverse map: indexed by current frame's dense slot -> previous frame's dense slot
    /// (or [`INVALID_LIGHT_SLOT`] if newly spawned this frame).
    pub prev_slot_for_curr: Vec<u32>,
    /// Stable [`LightId`] per current dense slot.
    pub curr_ids: Vec<LightId>,
    /// Stable [`LightId`] per previous dense slot.
    pub prev_ids: Vec<LightId>,
}

impl LightRemap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Update remap tables from `prev_ids` -> `new_curr_ids`.
    pub fn commit(&mut self, new_curr_ids: &[LightId]) {
        self.prev_ids = self.curr_ids.clone();
        self.curr_ids = new_curr_ids.to_vec();

        let mut curr_lookup: HashMap<LightId, u32> = HashMap::with_capacity(new_curr_ids.len());
        for (slot, &id) in new_curr_ids.iter().enumerate() {
            curr_lookup.insert(id, slot as u32);
        }

        let mut prev_lookup: HashMap<LightId, u32> = HashMap::with_capacity(self.prev_ids.len());
        for (slot, &id) in self.prev_ids.iter().enumerate() {
            prev_lookup.insert(id, slot as u32);
        }

        self.translate_light_index.clear();
        self.translate_light_index.reserve(self.prev_ids.len());
        for &prev_id in &self.prev_ids {
            self.translate_light_index
                .push(*curr_lookup.get(&prev_id).unwrap_or(&INVALID_LIGHT_SLOT));
        }

        self.prev_slot_for_curr.clear();
        self.prev_slot_for_curr.reserve(self.curr_ids.len());
        for &curr_id in &self.curr_ids {
            self.prev_slot_for_curr
                .push(*prev_lookup.get(&curr_id).unwrap_or(&INVALID_LIGHT_SLOT));
        }
    }

    /// Translate a previous frame's `light_idx` stored inside a temporal `RestirReservoir`
    /// into the current frame's dense light slot. Returns `None` if removed.
    #[inline]
    #[must_use]
    pub fn translate(&self, prev_slot: u32) -> Option<u32> {
        let mapped = *self.translate_light_index.get(prev_slot as usize)?;
        if mapped == INVALID_LIGHT_SLOT {
            None
        } else {
            Some(mapped)
        }
    }

    /// Translate a batch of previous-frame reservoir light indices in-place or to a vector.
    #[must_use]
    pub fn translate_batch(&self, prev_slots: &[u32]) -> Vec<u32> {
        prev_slots
            .iter()
            .map(|&s| {
                self.translate_light_index
                    .get(s as usize)
                    .copied()
                    .unwrap_or(INVALID_LIGHT_SLOT)
            })
            .collect()
    }

    /// Find current dense slot for a stable [`LightId`].
    #[must_use]
    pub fn current_slot(&self, id: LightId) -> Option<u32> {
        self.curr_ids
            .iter()
            .position(|&x| x == id)
            .map(|i| i as u32)
    }

    /// Find previous dense slot for a current dense slot (useful for backward temporal lookup).
    #[inline]
    #[must_use]
    pub fn previous_slot_for_current(&self, curr_slot: u32) -> Option<u32> {
        let mapped = *self.prev_slot_for_curr.get(curr_slot as usize)?;
        if mapped == INVALID_LIGHT_SLOT {
            None
        } else {
            Some(mapped)
        }
    }
}

// ============================================================================
// Scene Assets & Contract Storage
// ============================================================================

/// Registered mesh asset inside [`GpuSceneContract`].
#[derive(Clone, Debug)]
pub struct ContractMeshAsset {
    pub id: MeshId,
    pub leaf_kind: HeterogeneousLeafKind,
    /// Original un-reordered triangles (indexed directly by hardware `primitive_index` in WgpuRayQuery).
    pub triangles: Vec<GpuPathTriangle>,
    /// Per-triangle `SoftwareOmm64` bitmasks aligned with `triangles`.
    pub omm_masks: Vec<SoftwareOmm64>,
    /// Quantized DGF cluster leaves.
    pub dgf_clusters: Vec<DgfClusterLeaf>,
    /// Far-canopy 48B 3D Gaussian splats (`HeterogeneousLeafKind::GaussianSplat48`).
    pub gaussian_splats: Vec<CanopyGaussianSplat48>,
    /// Chebyshev `HoloPrismFace64` surfaces (`HeterogeneousLeafKind::HoloPrismOrBrick`).
    pub holo_prisms: Vec<HoloPrismFace64>,
    /// Unified 6-bit SDF bricks (`HeterogeneousLeafKind::HoloPrismOrBrick`).
    pub holo_bricks: Vec<UnifiedHoloBrick64>,
    /// Rest-pose tetrahedron cage (`HeterogeneousLeafKind::TetRestPoseFInv`).
    pub tet_rest: Option<TetCageRestBind>,
    /// Local bounding box covering all primitives of this mesh.
    pub local_bounds: Aabb3,
    /// Resident `Cwbvh8` BLAS built once on structure change.
    pub cwbvh: Cwbvh8,
    /// Cached OMM masks reordered to match `cwbvh.tris`.
    pub cwbvh_omm_masks: Vec<SoftwareOmm64>,
    /// Geometry content hash so identical re-uploads do not rebuild BLAS.
    pub geometry_hash: u64,
}

impl ContractMeshAsset {
    /// Construct a triangle mesh asset with optional per-triangle `SoftwareOmm64` masks.
    #[must_use]
    pub fn from_triangles(
        id: MeshId,
        triangles: Vec<GpuPathTriangle>,
        omm_masks: Option<Vec<SoftwareOmm64>>,
    ) -> Self {
        let mut omm =
            omm_masks.unwrap_or_else(|| vec![SoftwareOmm64::all_opaque(); triangles.len()]);
        if omm.len() < triangles.len() {
            omm.resize(triangles.len(), SoftwareOmm64::all_opaque());
        }
        let dgf_clusters = DgfClusterLeaf::encode_triangles(&triangles, 0, 0, 0);
        let cwbvh = build_cwbvh_with_omm(&triangles, &omm);
        let bounds = if triangles.is_empty() {
            Aabb3::EMPTY
        } else {
            cwbvh.0.bounds
        };
        let hash = TlasBlasCache::hash_triangles(&triangles);
        Self {
            id,
            leaf_kind: HeterogeneousLeafKind::DgfTriangleOmm,
            triangles,
            omm_masks: omm,
            dgf_clusters,
            gaussian_splats: Vec::new(),
            holo_prisms: Vec::new(),
            holo_bricks: Vec::new(),
            tet_rest: None,
            local_bounds: bounds,
            cwbvh: cwbvh.0,
            cwbvh_omm_masks: cwbvh.1,
            geometry_hash: hash,
        }
    }

    /// Construct a `TetRestPoseFInv` rest-pose mesh asset (`3x3` Jacobian transforms rays to rest pose).
    #[must_use]
    pub fn from_tet_rest_pose(
        id: MeshId,
        triangles: Vec<GpuPathTriangle>,
        rest_cage: TetCageRestBind,
        omm_masks: Option<Vec<SoftwareOmm64>>,
    ) -> Self {
        let mut asset = Self::from_triangles(id, triangles, omm_masks);
        asset.leaf_kind = HeterogeneousLeafKind::TetRestPoseFInv;
        asset.tet_rest = Some(rest_cage);
        asset
    }

    /// Construct a `GaussianSplat48` leaf asset.
    #[must_use]
    pub fn from_gaussian_splats(id: MeshId, splats: Vec<CanopyGaussianSplat48>) -> Self {
        let mut bounds = Aabb3::EMPTY;
        for s in &splats {
            let c = s.center();
            let (sc, _) = s.scale_and_density();
            let r = sc.max_element() * 3.0;
            bounds = bounds
                .grow_point(c - Vec3::splat(r))
                .grow_point(c + Vec3::splat(r));
        }
        Self {
            id,
            leaf_kind: HeterogeneousLeafKind::GaussianSplat48,
            triangles: Vec::new(),
            omm_masks: Vec::new(),
            dgf_clusters: Vec::new(),
            gaussian_splats: splats,
            holo_prisms: Vec::new(),
            holo_bricks: Vec::new(),
            tet_rest: None,
            local_bounds: bounds,
            cwbvh: Cwbvh8::default(),
            cwbvh_omm_masks: Vec::new(),
            geometry_hash: 0,
        }
    }

    /// Construct a `HoloPrismOrBrick` leaf asset.
    #[must_use]
    pub fn from_holo_prisms_and_bricks(
        id: MeshId,
        prisms: Vec<HoloPrismFace64>,
        bricks: Vec<UnifiedHoloBrick64>,
    ) -> Self {
        let mut bounds = Aabb3::EMPTY;
        for p in &prisms {
            let o = Vec3::from_array(p.origin);
            let tu = Vec3::from_array(p.tangent_u);
            let tv = Vec3::from_array(p.tangent_v);
            let n = p.base_normal() * p.amplitude_m.abs();
            for corner in [o, o + tu, o + tv, o + tu + tv] {
                bounds = bounds.grow_point(corner - n).grow_point(corner + n);
            }
        }
        for b in &bricks {
            let side = b.brick_size_m();
            bounds = bounds.grow_point(Vec3::ZERO).grow_point(Vec3::splat(side));
        }
        Self {
            id,
            leaf_kind: HeterogeneousLeafKind::HoloPrismOrBrick,
            triangles: Vec::new(),
            omm_masks: Vec::new(),
            dgf_clusters: Vec::new(),
            gaussian_splats: Vec::new(),
            holo_prisms: prisms,
            holo_bricks: bricks,
            tet_rest: None,
            local_bounds: bounds,
            cwbvh: Cwbvh8::default(),
            cwbvh_omm_masks: Vec::new(),
            geometry_hash: 0,
        }
    }
}

/// Build `Cwbvh8` and map each reordered `cwbvh.tris` back to its corresponding `SoftwareOmm64` mask.
fn build_cwbvh_with_omm(
    triangles: &[GpuPathTriangle],
    omm: &[SoftwareOmm64],
) -> (Cwbvh8, Vec<SoftwareOmm64>) {
    let bvh = Cwbvh8::build(triangles);
    if triangles.is_empty() {
        return (bvh, Vec::new());
    }
    let mut lookup: HashMap<[u32; 9], VecDeque<usize>> = HashMap::with_capacity(triangles.len());
    for (idx, t) in triangles.iter().enumerate() {
        let key = [
            t.p0[0].to_bits(),
            t.p0[1].to_bits(),
            t.p0[2].to_bits(),
            t.p1[0].to_bits(),
            t.p1[1].to_bits(),
            t.p1[2].to_bits(),
            t.p2[0].to_bits(),
            t.p2[1].to_bits(),
            t.p2[2].to_bits(),
        ];
        lookup.entry(key).or_default().push_back(idx);
    }
    let mut reordered_omm = Vec::with_capacity(bvh.tris.len());
    for t in &bvh.tris {
        let key = [
            t.p0[0].to_bits(),
            t.p0[1].to_bits(),
            t.p0[2].to_bits(),
            t.p1[0].to_bits(),
            t.p1[1].to_bits(),
            t.p1[2].to_bits(),
            t.p2[0].to_bits(),
            t.p2[1].to_bits(),
            t.p2[2].to_bits(),
        ];
        let orig_idx = lookup
            .get_mut(&key)
            .and_then(VecDeque::pop_front)
            .unwrap_or(0);
        reordered_omm.push(omm.get(orig_idx).copied().unwrap_or_default());
    }
    (bvh, reordered_omm)
}

/// Registered instance inside [`GpuSceneContract`].
#[derive(Clone, Debug)]
pub struct ContractInstanceEntry {
    pub id: InstanceId,
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub local_to_world: Mat4,
    pub prev_local_to_world: Mat4,
    pub flags: u32,
    pub tet_deformed: Option<TetCageDeformed>,
    pub cull_mask: u8,
}

/// Registered light inside [`GpuSceneContract`].
#[derive(Clone, Debug)]
pub struct ContractLightEntry {
    pub id: LightId,
    pub light: RaysHouseLight,
    /// Optional world-space triangle vertices if this is an emissive triangle light (`kind == 3`).
    pub tri_vertices: Option<[Vec3; 3]>,
    /// Optional owning instance if generated from an emissive mesh surface.
    pub source_instance: Option<InstanceId>,
}

/// Compiled flat GPU-ready scene snapshot emitted by [`GpuSceneContract::compile_snapshot`].
#[derive(Clone, Debug, Default)]
pub struct GpuSceneSnapshot {
    pub versions: SceneDirtyState,
    pub instances: Vec<GpuInstanceRecord>,
    pub instance_ids: Vec<InstanceId>,
    pub instance_cull_masks: Vec<u8>,
    pub materials: Vec<GpuMaterialDesc>,
    pub lights: Vec<RaysHouseLight>,
    pub light_entries: Vec<ContractLightEntry>,
    pub light_remap: LightRemap,
    pub cwbvh_nodes: Vec<Cwbvh8Node>,
    /// CWBVH-reordered triangles (used by `Cwbvh8ComputeBackend` & CPU `Cwbvh8` traversal).
    pub cwbvh_tris: Vec<GpuPathTriangle>,
    /// CWBVH-reordered OMM masks aligned with `cwbvh_tris`.
    pub cwbvh_omm_masks: Vec<SoftwareOmm64>,
    /// Original mesh-order triangles (used by `WgpuRayQueryBackend` `primitive_index` & `ReferencePt` emission lookup).
    pub raw_tris: Vec<GpuPathTriangle>,
    /// Original mesh-order OMM masks aligned with `raw_tris`.
    pub raw_omm_masks: Vec<SoftwareOmm64>,
    pub tet_rest_transforms: Vec<TetRestPoseTransform>,
    pub gaussian_splats: Vec<CanopyGaussianSplat48>,
    pub holo_prisms: Vec<HoloPrismFace64>,
    pub holo_bricks: Vec<UnifiedHoloBrick64>,
    pub mesh_slices: Vec<MeshBufferSlice>,
    pub tlas_instances: Vec<TlasInstanceDesc>,
}

/// Per-mesh slice offsets inside [`GpuSceneSnapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshBufferSlice {
    pub mesh_id: MeshId,
    pub leaf_kind: HeterogeneousLeafKind,
    pub cwbvh_node_offset: u32,
    pub cwbvh_node_count: u32,
    pub cwbvh_tri_offset: u32,
    pub cwbvh_tri_count: u32,
    pub raw_tri_offset: u32,
    pub raw_tri_count: u32,
    pub splat_or_prism_offset: u32,
    pub splat_or_prism_count: u32,
    pub has_cutout_omm: bool,
}

/// Decoupled GPU Scene Contract managing stable IDs, dirty versions, `LightRemap`,
/// `prev_transform` tracking, and `TlasBlasCache` BLAS reuse across edits.
#[derive(Clone, Debug, Default)]
pub struct GpuSceneContract {
    meshes: BTreeMap<MeshId, ContractMeshAsset>,
    materials: BTreeMap<MaterialId, GpuMaterialDesc>,
    instances: BTreeMap<InstanceId, ContractInstanceEntry>,
    lights: BTreeMap<LightId, ContractLightEntry>,
    light_remap: LightRemap,
    tlas_blas_cache: TlasBlasCache,
    versions: SceneDirtyState,
    next_id: u64,
}

impl GpuSceneContract {
    #[must_use]
    pub fn new() -> Self {
        let mut versions = SceneDirtyState::default();
        versions.contract_id = NEXT_CONTRACT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            versions,
            next_id: 1,
            ..Default::default()
        }
    }

    #[inline]
    #[must_use]
    pub const fn versions(&self) -> SceneDirtyState {
        self.versions
    }

    #[inline]
    #[must_use]
    pub const fn light_remap(&self) -> &LightRemap {
        &self.light_remap
    }

    #[inline]
    #[must_use]
    pub fn tlas_blas_cache(&self) -> &TlasBlasCache {
        &self.tlas_blas_cache
    }

    pub fn alloc_mesh_id(&mut self) -> MeshId {
        let id = MeshId(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn alloc_material_id(&mut self) -> MaterialId {
        let id = MaterialId(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn alloc_instance_id(&mut self) -> InstanceId {
        let id = InstanceId(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn alloc_light_id(&mut self) -> LightId {
        let id = LightId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Insert or replace a mesh asset. Only bumps `StructureVersion` if geometry actually changed.
    pub fn upsert_mesh(&mut self, asset: ContractMeshAsset) -> bool {
        let changed = match self.meshes.get(&asset.id) {
            Some(prev) => {
                prev.geometry_hash != asset.geometry_hash
                    || prev.leaf_kind != asset.leaf_kind
                    || prev.triangles.len() != asset.triangles.len()
                    || prev.gaussian_splats.len() != asset.gaussian_splats.len()
                    || prev.holo_prisms.len() != asset.holo_prisms.len()
                    || prev.holo_bricks.len() != asset.holo_bricks.len()
                    || prev.omm_masks != asset.omm_masks
            }
            None => true,
        };
        if !changed {
            return false;
        }
        if !asset.triangles.is_empty() {
            self.tlas_blas_cache
                .upsert_mesh(asset.id.0, &asset.triangles);
        }
        self.meshes.insert(asset.id, asset);
        self.versions.structure_version.0 += 1;
        true
    }

    /// Remove a streamed-out mesh asset.
    pub fn remove_mesh(&mut self, id: MeshId) -> bool {
        if self.meshes.remove(&id).is_some() {
            self.versions.structure_version.0 += 1;
            true
        } else {
            false
        }
    }

    /// Insert or update a material without triggering BLAS/structure rebuilds.
    pub fn upsert_material(&mut self, id: MaterialId, mat: GpuMaterialDesc) {
        if self.materials.get(&id) != Some(&mat) {
            self.materials.insert(id, mat);
            self.versions.material_version.0 += 1;
        }
    }

    /// Insert or replace an instance (bumps `StructureVersion`).
    pub fn upsert_instance(
        &mut self,
        id: InstanceId,
        mesh_id: MeshId,
        material_id: MaterialId,
        local_to_world: Mat4,
        flags: u32,
    ) {
        let prev_l2w = self
            .instances
            .get(&id)
            .map_or(local_to_world, |e| e.local_to_world);
        let tet_deformed = self.instances.get(&id).and_then(|e| e.tet_deformed);
        self.instances.insert(
            id,
            ContractInstanceEntry {
                id,
                mesh_id,
                material_id,
                local_to_world,
                prev_local_to_world: prev_l2w,
                flags,
                tet_deformed,
                cull_mask: 0xFF,
            },
        );
        self.versions.structure_version.0 += 1;
    }

    /// Remove an instance (bumps `StructureVersion`).
    pub fn remove_instance(&mut self, id: InstanceId) -> bool {
        if self.instances.remove(&id).is_some() {
            self.versions.structure_version.0 += 1;
            true
        } else {
            false
        }
    }

    /// Update ONLY an instance's transform without rebuilding any BLAS!
    /// Automatically records previous transform into `prev_local_to_world` and
    /// bumps `TransformVersion` only (leaving `StructureVersion` unchanged).
    pub fn set_instance_transform(&mut self, id: InstanceId, new_local_to_world: Mat4) -> bool {
        let Some(inst) = self.instances.get_mut(&id) else {
            return false;
        };
        if inst.local_to_world == new_local_to_world {
            return false;
        }
        inst.prev_local_to_world = inst.local_to_world;
        inst.local_to_world = new_local_to_world;
        self.versions.transform_version.0 += 1;
        true
    }

    /// Update ONLY a deformed tetrahedron cage for a [`HeterogeneousLeafKind::TetRestPoseFInv`]
    /// instance without bumping `StructureVersion` or rebuilding its BLAS.
    pub fn set_instance_tet_deformed(&mut self, id: InstanceId, deformed: TetCageDeformed) -> bool {
        let Some(inst) = self.instances.get_mut(&id) else {
            return false;
        };
        inst.tet_deformed = Some(deformed);
        self.versions.transform_version.0 += 1;
        true
    }

    /// Snapshot current `local_to_world` into `prev_local_to_world` at frame boundary.
    pub fn advance_frame_transforms(&mut self) {
        for inst in self.instances.values_mut() {
            inst.prev_local_to_world = inst.local_to_world;
        }
    }

    /// Upsert an analytic or emissive-triangle light (automatically maintains [`LightRemap`]).
    pub fn upsert_light(&mut self, entry: ContractLightEntry) {
        self.lights.insert(entry.id, entry);
        self.commit_light_remap();
        self.versions.light_version.0 += 1;
    }

    /// Remove a light by stable [`LightId`] (updates [`LightRemap`] so surviving slots translate cleanly).
    pub fn remove_light(&mut self, id: LightId) -> bool {
        if self.lights.remove(&id).is_some() {
            self.commit_light_remap();
            self.versions.light_version.0 += 1;
            true
        } else {
            false
        }
    }

    /// Register two `RaysHouseLight` area-triangle lights from an emissive quad or mesh asset.
    pub fn register_emissive_mesh_lights(
        &mut self,
        instance_id: InstanceId,
        emissive_rgb: [f32; 3],
    ) -> Vec<LightId> {
        let Some(inst) = self.instances.get(&instance_id).cloned() else {
            return Vec::new();
        };
        let Some(mesh) = self.meshes.get(&inst.mesh_id).cloned() else {
            return Vec::new();
        };
        let mut created = Vec::new();
        let luma = (0.2126 * emissive_rgb[0] + 0.7152 * emissive_rgb[1] + 0.0722 * emissive_rgb[2])
            .max(0.0);
        if luma <= 1e-6 {
            return created;
        }

        for t in &mesh.triangles {
            let p0 = inst
                .local_to_world
                .transform_point3(Vec3::new(t.p0[0], t.p0[1], t.p0[2]));
            let p1 = inst
                .local_to_world
                .transform_point3(Vec3::new(t.p1[0], t.p1[1], t.p1[2]));
            let p2 = inst
                .local_to_world
                .transform_point3(Vec3::new(t.p2[0], t.p2[1], t.p2[2]));
            let cross = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * cross.length();
            if area <= 1e-8 {
                continue;
            }
            let normal = cross.normalize_or_zero();
            let centroid = (p0 + p1 + p2) / 3.0;
            let radius = p0
                .distance(centroid)
                .max(p1.distance(centroid))
                .max(p2.distance(centroid));
            let power = luma * area * std::f32::consts::PI;
            let id = self.alloc_light_id();
            let light = RaysHouseLight {
                pos_radius: [centroid.x, centroid.y, centroid.z, radius.max(1e-3)],
                color_power: [emissive_rgb[0], emissive_rgb[1], emissive_rgb[2], power],
                dir_kind: [normal.x, normal.y, normal.z, 3.0],
            };
            self.lights.insert(
                id,
                ContractLightEntry {
                    id,
                    light,
                    tri_vertices: Some([p0, p1, p2]),
                    source_instance: Some(instance_id),
                },
            );
            created.push(id);
        }
        if !created.is_empty() {
            self.commit_light_remap();
            self.versions.light_version.0 += 1;
        }
        created
    }

    fn commit_light_remap(&mut self) {
        let ids: Vec<LightId> = self.lights.keys().copied().collect();
        self.light_remap.commit(&ids);
    }

    #[must_use]
    pub fn mesh(&self, id: MeshId) -> Option<&ContractMeshAsset> {
        self.meshes.get(&id)
    }

    #[must_use]
    pub fn material(&self, id: MaterialId) -> Option<&GpuMaterialDesc> {
        self.materials.get(&id)
    }

    #[must_use]
    pub fn instance(&self, id: InstanceId) -> Option<&ContractInstanceEntry> {
        self.instances.get(&id)
    }

    #[must_use]
    pub fn instances(&self) -> &BTreeMap<InstanceId, ContractInstanceEntry> {
        &self.instances
    }

    #[must_use]
    pub fn meshes(&self) -> &BTreeMap<MeshId, ContractMeshAsset> {
        &self.meshes
    }

    #[must_use]
    pub fn lights(&self) -> &BTreeMap<LightId, ContractLightEntry> {
        &self.lights
    }

    /// Compile a flat GPU-ready snapshot from the current contract state and sync `TlasBlasCache`.
    #[must_use]
    pub fn compile_snapshot(&mut self) -> GpuSceneSnapshot {
        let mut snap = GpuSceneSnapshot {
            versions: self.versions,
            light_remap: self.light_remap.clone(),
            ..Default::default()
        };

        // 1. Pack materials into dense array
        let mut mat_slots: HashMap<MaterialId, u32> =
            HashMap::with_capacity(self.materials.len() + 1);
        for (&mid, &mat) in &self.materials {
            let slot = snap.materials.len() as u32;
            mat_slots.insert(mid, slot);
            snap.materials.push(mat);
        }
        if snap.materials.is_empty() {
            snap.materials.push(GpuMaterialDesc::default());
        }

        // 2. Pack meshes into shared BLAS node/triangle/OMM/splat/prism/brick arrays
        let mut mesh_slot_map: HashMap<MeshId, usize> = HashMap::with_capacity(self.meshes.len());
        for (&mesh_id, mesh) in &self.meshes {
            let cwbvh_node_offset = snap.cwbvh_nodes.len() as u32;
            let cwbvh_node_count = mesh.cwbvh.nodes.len() as u32;
            snap.cwbvh_nodes.extend_from_slice(&mesh.cwbvh.nodes);

            let cwbvh_tri_offset = snap.cwbvh_tris.len() as u32;
            let cwbvh_tri_count = mesh.cwbvh.tris.len() as u32;
            snap.cwbvh_tris.extend_from_slice(&mesh.cwbvh.tris);
            snap.cwbvh_omm_masks
                .extend_from_slice(&mesh.cwbvh_omm_masks);

            let raw_tri_offset = snap.raw_tris.len() as u32;
            let raw_tri_count = mesh.triangles.len() as u32;
            snap.raw_tris.extend_from_slice(&mesh.triangles);
            snap.raw_omm_masks.extend_from_slice(&mesh.omm_masks);

            let (splat_or_prism_offset, splat_or_prism_count) = match mesh.leaf_kind {
                HeterogeneousLeafKind::GaussianSplat48 => {
                    let off = snap.gaussian_splats.len() as u32;
                    let cnt = mesh.gaussian_splats.len() as u32;
                    snap.gaussian_splats
                        .extend_from_slice(&mesh.gaussian_splats);
                    (off, cnt)
                }
                HeterogeneousLeafKind::HoloPrismOrBrick => {
                    let off = snap.holo_prisms.len() as u32;
                    let cnt = mesh.holo_prisms.len() as u32;
                    snap.holo_prisms.extend_from_slice(&mesh.holo_prisms);
                    snap.holo_bricks.extend_from_slice(&mesh.holo_bricks);
                    (off, cnt)
                }
                HeterogeneousLeafKind::DgfTriangleOmm | HeterogeneousLeafKind::TetRestPoseFInv => {
                    (0, 0)
                }
            };

            let has_cutout_omm = mesh
                .omm_masks
                .iter()
                .any(|m| *m != SoftwareOmm64::all_opaque());
            let slice_idx = snap.mesh_slices.len();
            mesh_slot_map.insert(mesh_id, slice_idx);
            snap.mesh_slices.push(MeshBufferSlice {
                mesh_id,
                leaf_kind: mesh.leaf_kind,
                cwbvh_node_offset,
                cwbvh_node_count,
                cwbvh_tri_offset,
                cwbvh_tri_count,
                raw_tri_offset,
                raw_tri_count,
                splat_or_prism_offset,
                splat_or_prism_count,
                has_cutout_omm,
            });
        }

        // 3. Pack instances + sync TlasBlasCache
        let mut tlas_inputs: Vec<(u32, u64, Mat4)> = Vec::with_capacity(self.instances.len());
        for (&inst_id, inst) in &self.instances {
            let Some(&mesh_slot) = mesh_slot_map.get(&inst.mesh_id) else {
                continue;
            };
            let slice = snap.mesh_slices[mesh_slot];
            let mesh = &self.meshes[&inst.mesh_id];
            let material_slot = *mat_slots.get(&inst.material_id).unwrap_or(&0);

            let mut eff_flags = inst.flags;
            if slice.has_cutout_omm {
                eff_flags |= INSTANCE_FLAG_CUTOUT_OMM;
            }
            if (eff_flags & !INSTANCE_FLAG_SUN_DYNAMIC) == INSTANCE_FLAG_NONE
                && (snap.materials[material_slot as usize].pbr_params[3] > 0.0)
            {
                eff_flags |= GPU_INSTANCE_GLASS_OR_WATER;
            }

            let tet_offset = if mesh.leaf_kind == HeterogeneousLeafKind::TetRestPoseFInv {
                let off = snap.tet_rest_transforms.len() as u32;
                let xf = match (&mesh.tet_rest, &inst.tet_deformed) {
                    (Some(rest), Some(def)) => TetRestPoseTransform::from_tet_cages(rest, def),
                    _ => TetRestPoseTransform::identity(),
                };
                snap.tet_rest_transforms.push(xf);
                off
            } else {
                u32::MAX
            };

            let inv_l2w = inst.local_to_world.inverse();
            let inst_slot = snap.instances.len() as u32;
            snap.instances.push(GpuInstanceRecord {
                local_to_world: GpuTransform3x4::from_mat4(inst.local_to_world),
                prev_local_to_world: GpuTransform3x4::from_mat4(inst.prev_local_to_world),
                world_to_local: GpuTransform3x4::from_mat4(inv_l2w),
                mesh_slot: mesh_slot as u32,
                material_slot,
                flags: eff_flags,
                leaf_kind: mesh.leaf_kind.as_u32(),
                blas_node_offset: slice.cwbvh_node_offset,
                blas_node_count: slice.cwbvh_node_count,
                tri_offset: slice.cwbvh_tri_offset,
                tri_count: slice.cwbvh_tri_count,
                omm_offset: slice.cwbvh_tri_offset,
                tet_offset,
                splat_or_prism_offset: slice.splat_or_prism_offset,
                splat_or_prism_count: slice.splat_or_prism_count,
            });
            snap.instance_ids.push(inst_id);
            let sun_dynamic =
                eff_flags & (INSTANCE_FLAG_MOVING_CASTER | INSTANCE_FLAG_SUN_DYNAMIC) != 0;
            snap.instance_cull_masks.push(if sun_dynamic {
                inst.cull_mask & !TLAS_MASK_SUN_STATIC
            } else {
                inst.cull_mask & !TLAS_MASK_SUN_DYNAMIC
            });

            if !mesh.triangles.is_empty() {
                tlas_inputs.push((inst_slot, inst.mesh_id.0, inst.local_to_world));
            }
        }
        self.tlas_blas_cache.sync_instances(&tlas_inputs);
        snap.tlas_instances = self.tlas_blas_cache.instances.clone();

        // 4. Pack lights in deterministic LightId order (aligned with LightRemap)
        for entry in self.lights.values() {
            snap.lights.push(entry.light);
            snap.light_entries.push(entry.clone());
        }

        snap
    }
}

// ============================================================================
// Residency Gate (Decoupled TLAS Instance Activation Guard)
// ============================================================================

/// Outcome of evaluating whether a scene instance may be activated in a TLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidencyGateResult {
    /// Resident key matches the instance's `MeshId`, expected `epoch`, and
    /// expected `residency_version`.
    Active,
    /// No resident geometry is currently loaded for the instance's region.
    NotResident,
    /// A region is resident, but belongs to a different `MeshId` than the instance expects.
    MeshMismatch { expected: MeshId, actual: MeshId },
    /// The expected `MeshId` is resident, but at an epoch different from `expected_epoch`.
    EpochMismatch {
        expected_epoch: u32,
        actual_epoch: u32,
    },
    /// The expected `MeshId` and `epoch` are resident, but at a `residency_version`
    /// different from `expected_residency_version` (same-epoch reload or LOD swap).
    ResidencyVersionMismatch {
        expected_version: u32,
        actual_version: u32,
    },
}

impl ResidencyGateResult {
    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Decoupled residency gate tying external streaming residency lookups (e.g.
/// `SceneFaultRingBridge::resident_key`) to TLAS instance activation without adding
/// module or crate coupling.
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneContractResidencyGate;

impl SceneContractResidencyGate {
    /// Evaluate whether `expected_mesh` at `(expected_epoch, expected_residency_version)`
    /// backed by `region_id` is currently renderable.
    ///
    /// `resident_key_fn` returns `Some((resident_mesh_id, resident_epoch, residency_version))`
    /// when `region_id` has resident geometry, or `None` otherwise.
    #[inline]
    #[must_use]
    pub fn evaluate_region<F>(
        region_id: u64,
        expected_mesh: MeshId,
        expected_epoch: u32,
        expected_residency_version: u32,
        mut resident_key_fn: F,
    ) -> ResidencyGateResult
    where
        F: FnMut(u64) -> Option<(MeshId, u32, u32)>,
    {
        let Some((actual_mesh, actual_epoch, actual_version)) = resident_key_fn(region_id) else {
            return ResidencyGateResult::NotResident;
        };
        if actual_mesh != expected_mesh {
            return ResidencyGateResult::MeshMismatch {
                expected: expected_mesh,
                actual: actual_mesh,
            };
        }
        if actual_epoch != expected_epoch {
            return ResidencyGateResult::EpochMismatch {
                expected_epoch,
                actual_epoch,
            };
        }
        if actual_version != expected_residency_version {
            return ResidencyGateResult::ResidencyVersionMismatch {
                expected_version: expected_residency_version,
                actual_version,
            };
        }
        ResidencyGateResult::Active
    }

    /// Convenience predicate returning `true` iff `evaluate_region` is
    /// [`ResidencyGateResult::Active`].
    #[inline]
    #[must_use]
    pub fn instance_is_renderable<F>(
        region_id: u64,
        expected_mesh: MeshId,
        expected_epoch: u32,
        expected_residency_version: u32,
        resident_key_fn: F,
    ) -> bool
    where
        F: FnMut(u64) -> Option<(MeshId, u32, u32)>,
    {
        Self::evaluate_region(
            region_id,
            expected_mesh,
            expected_epoch,
            expected_residency_version,
            resident_key_fn,
        )
        .is_active()
    }

    /// Append all [`InstanceId`]s from `candidates` whose
    /// `(region_id, mesh_id, expected_epoch, expected_residency_version)`
    /// match the currently resident slot key.
    pub fn filter_active_instance_ids<F>(
        candidates: &[(InstanceId, u64, MeshId, u32, u32)],
        mut resident_key_fn: F,
        out_active: &mut Vec<InstanceId>,
    ) where
        F: FnMut(u64) -> Option<(MeshId, u32, u32)>,
    {
        for &(
            instance_id,
            region_id,
            expected_mesh,
            expected_epoch,
            expected_residency_version,
        ) in candidates
        {
            if Self::evaluate_region(
                region_id,
                expected_mesh,
                expected_epoch,
                expected_residency_version,
                &mut resident_key_fn,
            )
            .is_active()
            {
                out_active.push(instance_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad_tris(y: f32) -> Vec<GpuPathTriangle> {
        vec![
            GpuPathTriangle {
                p0: [-1.0, y, -1.0, 1.0],
                p1: [1.0, y, -1.0, 1.0],
                p2: [1.0, y, 1.0, 1.0],
                n0: [0.0, 1.0, 0.0, 0.0],
                n1: [0.0, 1.0, 0.0, 0.0],
                n2: [0.0, 1.0, 0.0, 0.0],
                ..Default::default()
            },
            GpuPathTriangle {
                p0: [-1.0, y, -1.0, 1.0],
                p1: [1.0, y, 1.0, 1.0],
                p2: [-1.0, y, 1.0, 1.0],
                n0: [0.0, 1.0, 0.0, 0.0],
                n1: [0.0, 1.0, 0.0, 0.0],
                n2: [0.0, 1.0, 0.0, 0.0],
                ..Default::default()
            },
        ]
    }

    #[test]
    fn dirty_versions_separate_structure_from_transform_and_track_prev_transform() {
        let mut contract = GpuSceneContract::new();
        let mesh_id = contract.alloc_mesh_id();
        let mat_id = contract.alloc_material_id();
        let inst_id = contract.alloc_instance_id();

        contract.upsert_material(mat_id, GpuMaterialDesc::pbr([0.8, 0.2, 0.1], 0.4, 0.0));
        contract.upsert_mesh(ContractMeshAsset::from_triangles(
            mesh_id,
            unit_quad_tris(0.0),
            None,
        ));
        let t0 = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        contract.upsert_instance(inst_id, mesh_id, mat_id, t0, GPU_INSTANCE_MOVING_CASTER);

        let v_after_insert = contract.versions();
        let t1 = Mat4::from_translation(Vec3::new(3.5, 1.0, -2.0));
        assert!(contract.set_instance_transform(inst_id, t1));
        let v_after_move = contract.versions();

        assert_eq!(
            v_after_insert.structure_version,
            v_after_move.structure_version
        );
        assert_eq!(
            v_after_insert.transform_version.0 + 1,
            v_after_move.transform_version.0
        );

        let snap = contract.compile_snapshot();
        assert_eq!(snap.instances.len(), 1);
        assert_eq!(
            snap.instances[0].local_to_world,
            GpuTransform3x4::from_mat4(t1)
        );
        assert_eq!(
            snap.instances[0].prev_local_to_world,
            GpuTransform3x4::from_mat4(t0)
        );
        assert!(InstanceMotionPolicy::invalidates_shadow_history(
            snap.instances[0].flags
        ));
        assert!(!InstanceMotionPolicy::invalidates_shadow_history(
            GPU_INSTANCE_MOVING_CASTER | GPU_INSTANCE_LEANS
        ));
    }

    #[test]
    fn light_remap_preserves_surviving_reservoir_indices_across_deletes_and_inserts() {
        let mut contract = GpuSceneContract::new();
        let l0 = contract.alloc_light_id();
        let l1 = contract.alloc_light_id();
        let l2 = contract.alloc_light_id();

        for (i, id) in [l0, l1, l2].into_iter().enumerate() {
            contract.upsert_light(ContractLightEntry {
                id,
                light: RaysHouseLight {
                    pos_radius: [i as f32, 2.0, 0.0, 0.1],
                    color_power: [1.0, 1.0, 1.0, 1.0],
                    dir_kind: [0.0, -1.0, 0.0, 0.0],
                },
                tri_vertices: None,
                source_instance: None,
            });
        }
        // Previous slots: l0->0, l1->1, l2->2. Delete l1, insert l3.
        assert!(contract.remove_light(l1));
        let l3 = contract.alloc_light_id();
        contract.upsert_light(ContractLightEntry {
            id: l3,
            light: RaysHouseLight::default(),
            tri_vertices: None,
            source_instance: None,
        });

        let remap = contract.light_remap();
        // Before final insert, l1 removal mapped [l0,l1,l2] -> [l0, l2].
        // After inserting l3, previous was [l0, l2] -> [l0, l2, l3]:
        assert_eq!(remap.current_slot(l0), Some(0));
        assert_eq!(remap.current_slot(l2), Some(1));
        assert_eq!(remap.current_slot(l3), Some(2));
        assert_eq!(remap.translate(0), Some(0));
        assert_eq!(remap.translate(1), Some(1));

        // Direct LightRemap test across simultaneous delete + insert:
        let mut direct = LightRemap::new();
        direct.commit(&[l0, l1, l2]);
        direct.commit(&[l0, l2, l3]);
        assert_eq!(direct.translate(0), Some(0));
        assert_eq!(direct.translate(1), None);
        assert_eq!(direct.translate(2), Some(1));
        assert_eq!(direct.previous_slot_for_current(2), None);
    }

    #[test]
    fn dgf_cluster_leaf_quantized_roundtrip_and_tet_f_inv_rest_transform() {
        let tris = unit_quad_tris(1.5);
        let clusters = DgfClusterLeaf::encode_triangles(&tris, 2, 10, GPU_INSTANCE_CUTOUT_OMM);
        assert_eq!(clusters.len(), 1);
        let leaf = &clusters[0];
        assert_eq!(leaf.vertex_count, 4);
        assert_eq!(leaf.tri_count, 2);

        for (ti, orig) in tris.iter().enumerate() {
            let dec = leaf
                .decode_triangle(ti, orig.albedo, orig.emissive, orig.material_params)
                .expect("decoded tri");
            assert!((dec.p0[0] - orig.p0[0]).abs() < 1e-3);
            assert!((dec.p1[1] - orig.p1[1]).abs() < 1e-3);
            assert!((dec.p2[2] - orig.p2[2]).abs() < 1e-3);
        }

        let rest = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        };
        let deformed = TetCageDeformed {
            v: [
                [1.0, 0.0, 0.0, 1.0],
                [3.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
            ],
        };
        let xf = TetRestPoseTransform::from_tet_cages(&rest, &deformed);
        let (ro, rd) = xf
            .transform_ray(Vec3::new(2.0, 0.5, 0.25), Vec3::new(2.0, 0.0, 0.0))
            .expect("invertible");
        assert!((ro - Vec3::new(0.5, 0.5, 0.25)).length() < 1e-5);
        assert!((rd - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn residency_gate_filters_non_resident_and_mismatched_instances() {
        let mut resident: HashMap<u64, (MeshId, u32, u32)> = HashMap::new();
        resident.insert(1, (MeshId(100), 2, 1));
        resident.insert(2, (MeshId(200), 1, 0));
        resident.insert(3, (MeshId(300), 4, 2));

        let lookup = |region_id: u64| resident.get(&region_id).copied();

        assert_eq!(
            SceneContractResidencyGate::evaluate_region(1, MeshId(100), 2, 1, lookup),
            ResidencyGateResult::Active
        );
        assert!(SceneContractResidencyGate::instance_is_renderable(
            1,
            MeshId(100),
            2,
            1,
            lookup
        ));
        assert_eq!(
            SceneContractResidencyGate::evaluate_region(99, MeshId(100), 2, 1, lookup),
            ResidencyGateResult::NotResident
        );
        assert_eq!(
            SceneContractResidencyGate::evaluate_region(2, MeshId(201), 1, 0, lookup),
            ResidencyGateResult::MeshMismatch {
                expected: MeshId(201),
                actual: MeshId(200),
            }
        );
        assert_eq!(
            SceneContractResidencyGate::evaluate_region(3, MeshId(300), 5, 2, lookup),
            ResidencyGateResult::EpochMismatch {
                expected_epoch: 5,
                actual_epoch: 4,
            }
        );
        assert_eq!(
            SceneContractResidencyGate::evaluate_region(3, MeshId(300), 4, 3, lookup),
            ResidencyGateResult::ResidencyVersionMismatch {
                expected_version: 3,
                actual_version: 2,
            }
        );

        let candidates = [
            (InstanceId(10), 1, MeshId(100), 2, 1), // active
            (InstanceId(11), 99, MeshId(100), 2, 1), // not resident
            (InstanceId(12), 2, MeshId(201), 1, 0), // mesh mismatch
            (InstanceId(13), 3, MeshId(300), 4, 2), // active
            (InstanceId(14), 3, MeshId(300), 5, 2), // epoch mismatch
            (InstanceId(15), 3, MeshId(300), 4, 3), // residency version mismatch
        ];
        let mut active = Vec::new();
        SceneContractResidencyGate::filter_active_instance_ids(&candidates, lookup, &mut active);
        assert_eq!(active, vec![InstanceId(10), InstanceId(13)]);
    }

    #[test]
    fn build_cwbvh_with_omm_preserves_duplicate_triangle_fifo_order() {
        let tri = GpuPathTriangle::default();
        let omm_a = SoftwareOmm64 { words: [0x11, 0x22] };
        let omm_b = SoftwareOmm64 { words: [0x33, 0x44] };
        let (bvh, reordered_omm) = build_cwbvh_with_omm(&[tri, tri], &[omm_a, omm_b]);
        assert_eq!(bvh.tris.len(), 2);
        assert_eq!(reordered_omm.len(), 2);
        assert_eq!(reordered_omm[0].words, [0x11, 0x22]);
        assert_eq!(reordered_omm[1].words, [0x33, 0x44]);
    }
}
