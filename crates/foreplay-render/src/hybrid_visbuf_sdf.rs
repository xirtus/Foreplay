// SPDX-License-Identifier: MPL-2.0
//! Convergence Phase B — Unified 64-Bit Hybrid Meshlet + Analytical/SDF Visibility Buffer.
//!
//! Combines rigid macro meshlet clusters with analytical/SDF micro-detail evaluation inside
//! a single 64-bit Visibility Buffer ([`VisPixel64`]), eliminating dense micro-tessellation
//! geometry bloat while shading meshlet and SDF pixels through one unified resolve pass.
//!
//! ## Unified 64-Bit Visibility Layout ([`VisPixel64`])
//! ```text
//! MSB                                                                          LSB
//! [ depth_u24 (24b) | kind (1b) | instance_id (16b) | cluster_or_sdf_id (15b) | prim_id (8b) ]
//!   bits 63..40        bit 39      bits 38..23         bits 22..8                bits 7..0
//! ```
//! Because `depth_u24` occupies the 24 most significant bits, unsigned integer `min`
//! (`atomicMin` on `u64` or lexicographical `(hi, lo)` `u32` comparison in portable WGSL)
//! resolves the frontmost surface deterministically across both meshlet and SDF geometry.

use bevy_math::{Quat, Vec2, Vec3};
use wgpu::util::DeviceExt;

use crate::{RenderHardwareError, WgpuRenderDevice};

// ============================================================================
// 1. Unified 64-Bit Visibility Payload (`VisPixel64`)
// ============================================================================

/// Bit width of the quantized linear depth field (`0..=16_777_215`).
pub const VIS64_DEPTH_BITS: u32 = 24;
/// Bit width of the surface kind discriminator (`0 = Meshlet`, `1 = AnalyticalSdf`).
pub const VIS64_KIND_BITS: u32 = 1;
/// Bit width of `instance_id` (`0..=65_535`).
pub const VIS64_INSTANCE_BITS: u32 = 16;
/// Bit width of `cluster_or_sdf_id` (`0..=32_767`).
pub const VIS64_CLUSTER_OR_SDF_BITS: u32 = 15;
/// Bit width of `prim_id` (`0..=255`).
pub const VIS64_PRIM_BITS: u32 = 8;

/// Maximum representable 24-bit quantized depth value (`0x00FF_FFFF`).
pub const VIS64_DEPTH_MAX: u32 = (1 << VIS64_DEPTH_BITS) - 1;
/// Maximum representable 15-bit cluster or SDF identifier (`32_767`).
pub const VIS64_CLUSTER_OR_SDF_MAX: u16 = ((1u32 << VIS64_CLUSTER_OR_SDF_BITS) - 1) as u16;

const VIS64_DEPTH_SHIFT: u32 = 40;
const VIS64_KIND_SHIFT: u32 = 39;
const VIS64_INSTANCE_SHIFT: u32 = 23;
const VIS64_CLUSTER_OR_SDF_SHIFT: u32 = 8;

const VIS64_DEPTH_MASK: u64 = (1u64 << VIS64_DEPTH_BITS) - 1;
const VIS64_INSTANCE_MASK: u64 = (1u64 << VIS64_INSTANCE_BITS) - 1;
const VIS64_CLUSTER_OR_SDF_MASK: u64 = (1u64 << VIS64_CLUSTER_OR_SDF_BITS) - 1;
const VIS64_PRIM_MASK: u64 = (1u64 << VIS64_PRIM_BITS) - 1;

/// Sentinel indicating a macro meshlet cluster has no analytical SDF micro-detail overlay.
pub const NO_MICRO_SDF_OVERLAY: u32 = u32::MAX;

/// Surface representation encoded in bit 39 of [`VisPixel64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum VisSurfaceKind {
    /// Rigid macro triangle meshlet cluster (`kind_bit = 0`).
    Meshlet = 0,
    /// Analytical / signed-distance-field micro-detail surface (`kind_bit = 1`).
    AnalyticalSdf = 1,
}

/// Decoded fields of a [`VisPixel64`] visibility texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisPixelUnpacked {
    /// 24-bit quantized depth (`0` = near plane, `0x00FF_FFFF` = far plane / cleared).
    pub depth_u24: u32,
    /// Surface kind (`Meshlet` or `AnalyticalSdf`).
    pub kind: VisSurfaceKind,
    /// Scene instance identifier (`0..=65_535`).
    pub instance_id: u16,
    /// Macro meshlet cluster ID (`kind == Meshlet`) or analytical SDF ID (`kind == AnalyticalSdf`), 15-bit (`0..=32_767`).
    pub cluster_or_sdf_id: u16,
    /// Triangle primitive ID (meshlet) or SDF sub-primitive/kind tag (SDF), 8-bit (`0..=255`).
    pub prim_id: u8,
}

/// Unified 64-bit Visibility Buffer pixel:
/// `[depth_u24 | kind_bit | instance_id_u16 | cluster_or_sdf_id_u15 | prim_id_u8]`.
///
/// `depth_u24` resides in the 24 most significant bits so `atomicMin` on `u64` (or
/// unsigned `(hi, lo)` comparison in portable WGSL) deterministically selects the
/// frontmost surface.
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct VisPixel64(pub u64);

impl Default for VisPixel64 {
    fn default() -> Self {
        Self::CLEAR
    }
}

impl VisPixel64 {
    /// Cleared/sky visibility pixel (`u64::MAX`, maximal depth so any geometry wins `min`).
    pub const CLEAR: Self = Self(u64::MAX);

    /// Quantize a normalized `[0.0, 1.0]` depth into a 24-bit unsigned integer.
    #[inline]
    #[must_use]
    pub fn depth_to_u24(depth: f32) -> u32 {
        let clamped = depth.clamp(0.0, 1.0);
        // Reserve `VIS64_DEPTH_MAX` (0x00FF_FFFF) for cleared sky sentinel; valid hits clamp to `MAX - 1`.
        let scaled = (clamped * (VIS64_DEPTH_MAX - 1) as f32 + 0.5) as u32;
        scaled.min(VIS64_DEPTH_MAX - 1)
    }

    /// Reconstruct normalized `[0.0, 1.0]` depth from a 24-bit unsigned integer.
    #[inline]
    #[must_use]
    pub fn u24_to_depth(depth_u24: u32) -> f32 {
        let clamped = depth_u24.min(VIS64_DEPTH_MAX - 1);
        clamped as f32 / (VIS64_DEPTH_MAX - 1) as f32
    }

    /// Pack a rigid macro meshlet hit (`kind_bit = 0`).
    #[inline]
    #[must_use]
    pub const fn pack_meshlet(
        depth_u24: u32,
        instance_id: u16,
        cluster_id: u16,
        prim_id: u8,
    ) -> Self {
        Self::pack_raw(
            depth_u24,
            VisSurfaceKind::Meshlet,
            instance_id,
            cluster_id,
            prim_id,
        )
    }

    /// Pack an analytical SDF micro-detail hit (`kind_bit = 1`).
    #[inline]
    #[must_use]
    pub const fn pack_sdf(depth_u24: u32, instance_id: u16, sdf_id: u16, prim_id: u8) -> Self {
        Self::pack_raw(
            depth_u24,
            VisSurfaceKind::AnalyticalSdf,
            instance_id,
            sdf_id,
            prim_id,
        )
    }

    /// Pack all visibility fields into a single 64-bit word.
    #[inline]
    #[must_use]
    pub const fn pack_raw(
        depth_u24: u32,
        kind: VisSurfaceKind,
        instance_id: u16,
        cluster_or_sdf_id: u16,
        prim_id: u8,
    ) -> Self {
        let d = (depth_u24 as u64) & VIS64_DEPTH_MASK;
        let k = (kind as u64) & 1u64;
        let inst = (instance_id as u64) & VIS64_INSTANCE_MASK;
        let id = (cluster_or_sdf_id as u64) & VIS64_CLUSTER_OR_SDF_MASK;
        let prim = (prim_id as u64) & VIS64_PRIM_MASK;
        Self(
            (d << VIS64_DEPTH_SHIFT)
                | (k << VIS64_KIND_SHIFT)
                | (inst << VIS64_INSTANCE_SHIFT)
                | (id << VIS64_CLUSTER_OR_SDF_SHIFT)
                | prim,
        )
    }

    /// Unpack this 64-bit visibility pixel into its constituent fields.
    #[inline]
    #[must_use]
    pub const fn unpack(self) -> VisPixelUnpacked {
        let raw = self.0;
        let depth_u24 = ((raw >> VIS64_DEPTH_SHIFT) & VIS64_DEPTH_MASK) as u32;
        let kind = if ((raw >> VIS64_KIND_SHIFT) & 1) == 0 {
            VisSurfaceKind::Meshlet
        } else {
            VisSurfaceKind::AnalyticalSdf
        };
        let instance_id = ((raw >> VIS64_INSTANCE_SHIFT) & VIS64_INSTANCE_MASK) as u16;
        let cluster_or_sdf_id =
            ((raw >> VIS64_CLUSTER_OR_SDF_SHIFT) & VIS64_CLUSTER_OR_SDF_MASK) as u16;
        let prim_id = (raw & VIS64_PRIM_MASK) as u8;
        VisPixelUnpacked {
            depth_u24,
            kind,
            instance_id,
            cluster_or_sdf_id,
            prim_id,
        }
    }

    /// Returns `true` when this pixel is untouched / sky.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == Self::CLEAR.0
    }

    /// Deterministic atomic-min frontmost surface selection.
    #[inline]
    #[must_use]
    pub const fn min_frontmost(self, other: Self) -> Self {
        if self.0 < other.0 { self } else { other }
    }

    /// Split into portable `(hi, lo)` 32-bit words for core WGSL (no `SHADER_INT64` required).
    #[inline]
    #[must_use]
    pub const fn to_gpu(self) -> GpuVisPixel64 {
        GpuVisPixel64 {
            hi: (self.0 >> 32) as u32,
            lo: (self.0 & 0xFFFF_FFFF) as u32,
        }
    }

    /// Reconstruct from portable `(hi, lo)` 32-bit GPU words.
    #[inline]
    #[must_use]
    pub const fn from_gpu(gpu: GpuVisPixel64) -> Self {
        Self(((gpu.hi as u64) << 32) | (gpu.lo as u64))
    }
}

/// Portable WGSL representation of [`VisPixel64`] as two `u32` words `(hi, lo)`.
///
/// Lexicographical unsigned comparison `(a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo)`
/// is bit-identical to `u64` `atomicMin`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVisPixel64 {
    pub hi: u32,
    pub lo: u32,
}

impl Default for GpuVisPixel64 {
    fn default() -> Self {
        VisPixel64::CLEAR.to_gpu()
    }
}

// ============================================================================
// 2. Macro Meshlet + Micro-Detail SDF Scene Descriptor
// ============================================================================

/// Rigid macro meshlet cluster descriptor with optional analytical SDF micro-detail overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MacroMeshletCluster {
    /// Bounding sphere center in world space.
    pub center: Vec3,
    /// Bounding sphere radius in world space.
    pub radius: f32,
    /// Unit normal-cone axis for backface cluster culling and fallback shading.
    pub cone_axis: Vec3,
    /// Normal-cone cutoff (`cos(half_angle)`, `<= 0.0` disables backface cull).
    pub cone_cutoff: f32,
    /// Number of triangles in this macro meshlet cluster.
    pub triangle_count: u32,
    /// Scene instance identifier (`0..=65_535`).
    pub instance_id: u16,
    /// Cluster identifier (`0..=32_767`).
    pub cluster_id: u16,
    /// Material palette index.
    pub material_id: u32,
    /// Optional index into [`HybridVisBufScene::sdf_details`] for micro-detail overlay.
    pub micro_sdf_overlay_index: Option<u16>,
}

impl MacroMeshletCluster {
    /// Convert to 48-byte 16-byte-aligned GPU storage buffer representation.
    #[must_use]
    pub fn to_gpu(&self) -> GpuMacroMeshletCluster {
        let axis = self.cone_axis.normalize_or_zero();
        GpuMacroMeshletCluster {
            sphere: [self.center.x, self.center.y, self.center.z, self.radius],
            cone: [axis.x, axis.y, axis.z, self.cone_cutoff],
            info: [
                self.triangle_count,
                u32::from(self.instance_id),
                self.material_id,
                self.micro_sdf_overlay_index
                    .map_or(NO_MICRO_SDF_OVERLAY, u32::from),
            ],
        }
    }
}

/// GPU-packed [`MacroMeshletCluster`] (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMacroMeshletCluster {
    /// `xyz` = bounding sphere center, `w` = radius.
    pub sphere: [f32; 4],
    /// `xyz` = unit normal-cone axis, `w` = cone cutoff.
    pub cone: [f32; 4],
    /// `[triangle_count, instance_id, material_id, micro_sdf_overlay_index]`.
    pub info: [u32; 4],
}

/// Analytical SDF micro-detail primitive kinds supported by both CPU and WGSL evaluators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SdfMicroPrimitiveKind {
    /// Exact sphere: `params = [radius, 0, 0, 0]`.
    Sphere = 0,
    /// Exact rounded box: `params = [half_x, half_y, half_z, round_radius]`.
    RoundBox = 1,
    /// Exact vertical Y-axis capsule: `params = [half_height, radius, 0, 0]`.
    Capsule = 2,
    /// Sphere modulated by 3D gyroid surface micro-displacement:
    /// `params = [base_radius, frequency, amplitude, 0]`.
    GyroidDisplacement = 3,
    /// Exact torus in XZ plane: `params = [major_radius, minor_radius, 0, 0]`.
    Torus = 4,
}

impl SdfMicroPrimitiveKind {
    /// Convert raw WGSL `u32` tag back to [`SdfMicroPrimitiveKind`].
    #[inline]
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Sphere,
            1 => Self::RoundBox,
            2 => Self::Capsule,
            3 => Self::GyroidDisplacement,
            _ => Self::Torus,
        }
    }
}

/// Analytical SDF micro-detail overlay primitive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticalSdfMicroDetail {
    /// Analytical primitive kind.
    pub kind: SdfMicroPrimitiveKind,
    /// World-space center / translation.
    pub position: Vec3,
    /// World-space orientation.
    pub rotation: Quat,
    /// Local-space scale (positive components).
    pub scale: Vec3,
    /// Primitive-specific shape parameters (see [`SdfMicroPrimitiveKind`]).
    pub params: [f32; 4],
    /// Conservative world-space bounding sphere center for ray-sphere culling.
    pub bounds_center: Vec3,
    /// Conservative world-space bounding sphere radius.
    pub bounds_radius: f32,
    /// Polynomial smooth-min blending factor `k` (`0.0` = hard union).
    pub smoothness_k: f32,
    /// Lipschitz constant bound (`>= 1.0`) dividing sphere-trace steps to guarantee no overshoot.
    pub lipschitz_scale: f32,
    /// Scene instance identifier (`0..=65_535`).
    pub instance_id: u16,
    /// SDF identifier (`0..=32_767`).
    pub sdf_id: u16,
    /// Material palette index.
    pub material_id: u32,
}

impl AnalyticalSdfMicroDetail {
    /// Construct an analytical sphere micro-detail primitive with exact tight bounds.
    #[must_use]
    pub fn sphere(
        position: Vec3,
        radius: f32,
        instance_id: u16,
        sdf_id: u16,
        material_id: u32,
    ) -> Self {
        Self {
            kind: SdfMicroPrimitiveKind::Sphere,
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            params: [radius, 0.0, 0.0, 0.0],
            bounds_center: position,
            bounds_radius: radius + 0.02,
            smoothness_k: 0.0,
            lipschitz_scale: 1.0,
            instance_id,
            sdf_id,
            material_id,
        }
    }

    /// Construct an analytical rounded-box micro-detail primitive.
    #[must_use]
    pub fn round_box(
        position: Vec3,
        rotation: Quat,
        half_extents: Vec3,
        round_radius: f32,
        instance_id: u16,
        sdf_id: u16,
        material_id: u32,
    ) -> Self {
        let bound_r = half_extents.length() + round_radius + 0.02;
        Self {
            kind: SdfMicroPrimitiveKind::RoundBox,
            position,
            rotation: rotation.normalize(),
            scale: Vec3::ONE,
            params: [half_extents.x, half_extents.y, half_extents.z, round_radius],
            bounds_center: position,
            bounds_radius: bound_r,
            smoothness_k: 0.0,
            lipschitz_scale: 1.0,
            instance_id,
            sdf_id,
            material_id,
        }
    }

    /// Construct an analytical vertical capsule micro-detail primitive.
    #[must_use]
    pub fn capsule(
        position: Vec3,
        rotation: Quat,
        half_height: f32,
        radius: f32,
        instance_id: u16,
        sdf_id: u16,
        material_id: u32,
    ) -> Self {
        Self {
            kind: SdfMicroPrimitiveKind::Capsule,
            position,
            rotation: rotation.normalize(),
            scale: Vec3::ONE,
            params: [half_height, radius, 0.0, 0.0],
            bounds_center: position,
            bounds_radius: half_height + radius + 0.02,
            smoothness_k: 0.0,
            lipschitz_scale: 1.0,
            instance_id,
            sdf_id,
            material_id,
        }
    }

    /// Construct a gyroid-displaced micro-detail surface with a conservative Lipschitz bound.
    #[must_use]
    pub fn gyroid_displacement(
        position: Vec3,
        base_radius: f32,
        frequency: f32,
        amplitude: f32,
        instance_id: u16,
        sdf_id: u16,
        material_id: u32,
    ) -> Self {
        // |grad(sin(fx)*cos(fy) + sin(fy)*cos(fz) + sin(fz)*cos(fx))| <= sqrt(6) * f.
        // Conservative Lipschitz bound = 1.0 + 2.5 * f * |a|.
        let lipschitz = 1.0 + 2.5 * frequency.abs() * amplitude.abs();
        Self {
            kind: SdfMicroPrimitiveKind::GyroidDisplacement,
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            params: [base_radius, frequency, amplitude, 0.0],
            bounds_center: position,
            bounds_radius: base_radius + 1.5 * amplitude.abs() + 0.05,
            smoothness_k: 0.0,
            lipschitz_scale: lipschitz.max(1.0),
            instance_id,
            sdf_id,
            material_id,
        }
    }

    /// Construct an analytical torus micro-detail primitive.
    #[must_use]
    pub fn torus(
        position: Vec3,
        rotation: Quat,
        major_radius: f32,
        minor_radius: f32,
        instance_id: u16,
        sdf_id: u16,
        material_id: u32,
    ) -> Self {
        Self {
            kind: SdfMicroPrimitiveKind::Torus,
            position,
            rotation: rotation.normalize(),
            scale: Vec3::ONE,
            params: [major_radius, minor_radius, 0.0, 0.0],
            bounds_center: position,
            bounds_radius: major_radius + minor_radius + 0.02,
            smoothness_k: 0.0,
            lipschitz_scale: 1.0,
            instance_id,
            sdf_id,
            material_id,
        }
    }

    /// Convert to 96-byte 16-byte-aligned GPU storage buffer representation.
    #[must_use]
    pub fn to_gpu(&self) -> GpuAnalyticalSdf {
        let inv_q = self.rotation.normalize().conjugate();
        let safe_scale = Vec3::new(
            self.scale.x.max(1e-4),
            self.scale.y.max(1e-4),
            self.scale.z.max(1e-4),
        );
        GpuAnalyticalSdf {
            pos_smooth: [
                self.position.x,
                self.position.y,
                self.position.z,
                self.smoothness_k.max(0.0),
            ],
            inv_rotation: [inv_q.x, inv_q.y, inv_q.z, inv_q.w],
            scale_lipschitz: [
                safe_scale.x,
                safe_scale.y,
                safe_scale.z,
                self.lipschitz_scale.max(1.0),
            ],
            params: self.params,
            bounds_sphere: [
                self.bounds_center.x,
                self.bounds_center.y,
                self.bounds_center.z,
                self.bounds_radius.max(1e-4),
            ],
            info: [
                self.kind as u32,
                u32::from(self.instance_id),
                u32::from(self.sdf_id),
                self.material_id,
            ],
        }
    }
}

/// GPU-packed [`AnalyticalSdfMicroDetail`] (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuAnalyticalSdf {
    /// `xyz` = world position, `w` = smoothness `k`.
    pub pos_smooth: [f32; 4],
    /// Inverse orientation quaternion `[x, y, z, w]`.
    pub inv_rotation: [f32; 4],
    /// `xyz` = scale, `w` = Lipschitz scale bound (`>= 1.0`).
    pub scale_lipschitz: [f32; 4],
    /// Primitive-specific parameters.
    pub params: [f32; 4],
    /// `xyz` = bounding sphere center, `w` = bounding sphere radius.
    pub bounds_sphere: [f32; 4],
    /// `[primitive_kind, instance_id, sdf_id, material_id]`.
    pub info: [u32; 4],
}

/// Shared PBR-lite surface material shaded identically for Meshlet and AnalyticalSdf pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridMaterial {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub metallic: f32,
}

impl Default for HybridMaterial {
    fn default() -> Self {
        Self {
            albedo: [0.75, 0.75, 0.75],
            roughness: 0.45,
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.0,
        }
    }
}

impl HybridMaterial {
    /// Convert to 32-byte GPU material layout.
    #[must_use]
    pub const fn to_gpu(&self) -> GpuHybridMaterial {
        GpuHybridMaterial {
            albedo_roughness: [
                self.albedo[0],
                self.albedo[1],
                self.albedo[2],
                self.roughness,
            ],
            emissive_metallic: [
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                self.metallic,
            ],
        }
    }
}

/// GPU-packed [`HybridMaterial`] (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuHybridMaterial {
    pub albedo_roughness: [f32; 4],
    pub emissive_metallic: [f32; 4],
}

/// Camera and raymarch configuration for [`evaluate_hybrid_visbuf_cpu`] and GPU dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridVisBufCamera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
    pub light_dir: Vec3,
    pub max_steps: u32,
    pub hit_epsilon: f32,
}

impl Default for HybridVisBufCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 0.25, 4.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            near: 0.1,
            far: 40.0,
            light_dir: Vec3::new(0.45, 0.75, 0.48).normalize(),
            max_steps: 64,
            hit_epsilon: 1e-4,
        }
    }
}

impl HybridVisBufCamera {
    /// Compute orthonormal `(right, up, forward)` camera basis vectors.
    #[must_use]
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.position).normalize_or_zero();
        let right = forward.cross(self.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (right, up, forward)
    }

    /// Pack into GPU uniform buffer structure.
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        width: u32,
        height: u32,
        sdf_count: u32,
        cluster_count: u32,
        material_count: u32,
    ) -> GpuHybridUniforms {
        let (right, up, forward) = self.basis();
        let light = self.light_dir.normalize_or_zero();
        let aspect = (width as f32) / (height.max(1) as f32);
        let tan_half_fov = (self.fov_y_radians * 0.5).tan();
        GpuHybridUniforms {
            camera_pos_near: [self.position.x, self.position.y, self.position.z, self.near],
            camera_right_far: [right.x, right.y, right.z, self.far],
            camera_up_tan_half_fov: [up.x, up.y, up.z, tan_half_fov],
            camera_forward_aspect: [forward.x, forward.y, forward.z, aspect],
            light_dir_epsilon: [light.x, light.y, light.z, self.hit_epsilon],
            dims_counts: [width, height, sdf_count, cluster_count],
            raymarch_cfg: [self.max_steps, material_count, 0, 0],
        }
    }
}

/// GPU uniform buffer for `HYBRID_VISBUF_SDF_WGSL` (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuHybridUniforms {
    pub camera_pos_near: [f32; 4],
    pub camera_right_far: [f32; 4],
    pub camera_up_tan_half_fov: [f32; 4],
    pub camera_forward_aspect: [f32; 4],
    pub light_dir_epsilon: [f32; 4],
    pub dims_counts: [u32; 4],
    pub raymarch_cfg: [u32; 4],
}

/// VRAM footprint comparison between the Hybrid Meshlet+SDF representation and a
/// dense micro-tessellated Nanite-style triangle mesh baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridVisBufStats {
    pub macro_cluster_count: usize,
    pub macro_triangle_count: usize,
    pub sdf_detail_count: usize,
    /// Bytes for macro cluster descriptors + quantized macro triangles (16B vertex / 2 tris + 3B local index).
    pub macro_meshlet_bytes: usize,
    /// Bytes for analytical SDF micro-detail descriptors (`96 B` each).
    pub analytical_sdf_bytes: usize,
    /// Total VRAM bytes for the unified hybrid scene.
    pub total_hybrid_bytes: usize,
    /// Estimated VRAM bytes for an equivalent dense micro-tessellated triangle mesh
    /// (assuming `dense_tris_per_sdf` micro-triangles per SDF detail at quantized 11B/tri).
    pub dense_tessellated_baseline_bytes: usize,
    /// Ratio `dense_tessellated_baseline_bytes / total_hybrid_bytes`.
    pub memory_compression_ratio: f32,
    /// Net VRAM bytes saved vs dense micro-tessellation.
    pub vram_bytes_saved: usize,
}

/// Scene combining rigid macro meshlet clusters, analytical SDF micro-detail overlays,
/// and a unified material palette.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HybridVisBufScene {
    pub clusters: Vec<MacroMeshletCluster>,
    pub sdf_details: Vec<AnalyticalSdfMicroDetail>,
    pub materials: Vec<HybridMaterial>,
}

impl HybridVisBufScene {
    /// Estimate VRAM footprint compared against dense micro-tessellated triangle meshes.
    ///
    /// Even against quantized meshlets (`~11 bytes/triangle`: ~0.5 unique 16B vertex + 3B local index),
    /// each 96-byte analytical SDF replaces thousands of micro-triangles (e.g. `16_384` triangles for
    /// a smooth gyroid/fillet surface = ~180 KiB per detail).
    #[must_use]
    pub fn compute_stats(&self, dense_tris_per_sdf: usize) -> HybridVisBufStats {
        const QUANTIZED_BYTES_PER_TRI: usize = 11;
        let macro_triangle_count: usize = self
            .clusters
            .iter()
            .map(|c| c.triangle_count as usize)
            .sum();
        let macro_meshlet_bytes = self.clusters.len()
            * std::mem::size_of::<GpuMacroMeshletCluster>()
            + macro_triangle_count * QUANTIZED_BYTES_PER_TRI;
        let analytical_sdf_bytes = self.sdf_details.len() * std::mem::size_of::<GpuAnalyticalSdf>();
        let total_hybrid_bytes = macro_meshlet_bytes + analytical_sdf_bytes;

        let dense_sdf_tris = self.sdf_details.len().saturating_mul(dense_tris_per_sdf);
        let dense_clusters = dense_sdf_tris.div_ceil(124);
        let dense_tessellated_baseline_bytes = macro_meshlet_bytes
            + dense_clusters * std::mem::size_of::<GpuMacroMeshletCluster>()
            + dense_sdf_tris * QUANTIZED_BYTES_PER_TRI;

        let memory_compression_ratio = if total_hybrid_bytes > 0 {
            dense_tessellated_baseline_bytes as f32 / total_hybrid_bytes as f32
        } else {
            1.0
        };
        let vram_bytes_saved = dense_tessellated_baseline_bytes.saturating_sub(total_hybrid_bytes);

        HybridVisBufStats {
            macro_cluster_count: self.clusters.len(),
            macro_triangle_count,
            sdf_detail_count: self.sdf_details.len(),
            macro_meshlet_bytes,
            analytical_sdf_bytes,
            total_hybrid_bytes,
            dense_tessellated_baseline_bytes,
            memory_compression_ratio,
            vram_bytes_saved,
        }
    }
}

/// Output produced by [`evaluate_hybrid_visbuf_cpu`] and [`evaluate_hybrid_visbuf_gpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridVisBufOutput {
    pub width: u32,
    pub height: u32,
    /// Unified 64-bit Visibility Buffer after compositing analytical SDFs over meshlets.
    pub vis_buffer: Vec<VisPixel64>,
    /// Linear RGBA shaded frame from the unified resolve pass.
    pub resolved_rgba: Vec<[f32; 4]>,
    /// Number of pixels whose frontmost surface is a rigid macro `Meshlet`.
    pub meshlet_pixel_count: usize,
    /// Number of pixels whose frontmost surface is an `AnalyticalSdf`.
    pub sdf_pixel_count: usize,
    /// True if executed on a real hardware `wgpu::Device`.
    pub used_hardware_gpu: bool,
}

// ============================================================================
// 3. Unified WGSL Compute Shader (`HYBRID_VISBUF_SDF_WGSL`)
// ============================================================================

/// Portable `wgpu 30` WGSL compute shader implementing:
/// - `cs_eval_hybrid_visbuf_sdf`: Lipschitz-bounded sphere-tracing of analytical SDF micro-details
///   composited against a pre-populated meshlet VisBuffer using the unified 64-bit visibility encoding.
/// - `cs_resolve_hybrid_visbuf`: Unified single-pass shading resolving both `Meshlet` (`kind=0`)
///   and `AnalyticalSdf` (`kind=1`) pixels with central-difference SDF normals and identical PBR shading.
pub const HYBRID_VISBUF_SDF_WGSL: &str = r#"
struct HybridUniforms {
    camera_pos_near: vec4<f32>,
    camera_right_far: vec4<f32>,
    camera_up_tan_half_fov: vec4<f32>,
    camera_forward_aspect: vec4<f32>,
    light_dir_epsilon: vec4<f32>,
    dims_counts: vec4<u32>,
    raymarch_cfg: vec4<u32>,
};

struct GpuVisPixel64 {
    hi: u32,
    lo: u32,
};

struct GpuMacroMeshletCluster {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    info: vec4<u32>,
};

struct GpuAnalyticalSdf {
    pos_smooth: vec4<f32>,
    inv_rotation: vec4<f32>,
    scale_lipschitz: vec4<f32>,
    params: vec4<f32>,
    bounds_sphere: vec4<f32>,
    info: vec4<u32>,
};

struct GpuHybridMaterial {
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: HybridUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuMacroMeshletCluster>;
@group(0) @binding(2) var<storage, read> sdf_details: array<GpuAnalyticalSdf>;
@group(0) @binding(3) var<storage, read> materials: array<GpuHybridMaterial>;
@group(0) @binding(4) var<storage, read_write> vis_buffer: array<GpuVisPixel64>;
@group(0) @binding(5) var<storage, read_write> out_rgba: array<vec4<f32>>;

const VIS64_DEPTH_MAX_VALID: u32 = 16777214u; // 0x00FF_FFFE

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let uvec = q.xyz;
    let t = 2.0 * cross(uvec, v);
    return v + q.w * t + cross(uvec, t);
}

fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn eval_single_sdf(p_world: vec3<f32>, s: GpuAnalyticalSdf) -> f32 {
    let rel = p_world - s.pos_smooth.xyz;
    let rot = quat_rotate(s.inv_rotation, rel);
    let sc = s.scale_lipschitz.xyz;
    let p = rot / sc;
    let min_scale = min(sc.x, min(sc.y, sc.z));
    let kind = s.info.x;

    var d = 1e9;
    if (kind == 0u) {
        // Sphere
        d = length(p) - s.params.x;
    } else if (kind == 1u) {
        // RoundBox
        let q = abs(p) - s.params.xyz;
        d = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - s.params.w;
    } else if (kind == 2u) {
        // Capsule (Y-axis)
        let py = p.y - clamp(p.y, -s.params.x, s.params.x);
        d = length(vec3<f32>(p.x, py, p.z)) - s.params.y;
    } else if (kind == 3u) {
        // GyroidDisplacement on base sphere
        let base = length(p) - s.params.x;
        let f = s.params.y;
        let a = s.params.z;
        let g = dot(sin(p * f), cos(p.yzx * f));
        d = base + g * a;
    } else {
        // Torus (XZ plane)
        let q = vec2<f32>(length(p.xz) - s.params.x, p.y);
        d = length(q) - s.params.y;
    }
    return d * min_scale;
}

fn eval_sdf_normal(p_world: vec3<f32>, s: GpuAnalyticalSdf) -> vec3<f32> {
    let eps = 0.001;
    let dx = eval_single_sdf(p_world + vec3<f32>(eps, 0.0, 0.0), s)
           - eval_single_sdf(p_world - vec3<f32>(eps, 0.0, 0.0), s);
    let dy = eval_single_sdf(p_world + vec3<f32>(0.0, eps, 0.0), s)
           - eval_single_sdf(p_world - vec3<f32>(0.0, eps, 0.0), s);
    let dz = eval_single_sdf(p_world + vec3<f32>(0.0, 0.0, eps), s)
           - eval_single_sdf(p_world - vec3<f32>(0.0, 0.0, eps), s);
    let n = vec3<f32>(dx, dy, dz);
    let len = length(n);
    if (len > 1e-6) {
        return n / len;
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn ray_sphere_interval(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, radius: f32) -> vec2<f32> {
    let oc = ro - center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(1.0, -1.0);
    }
    let sqrt_d = sqrt(disc);
    return vec2<f32>(-b - sqrt_d, -b + sqrt_d);
}

fn depth_to_u24(depth: f32) -> u32 {
    let c = clamp(depth, 0.0, 1.0);
    let q = u32(c * f32(VIS64_DEPTH_MAX_VALID) + 0.5);
    return min(q, VIS64_DEPTH_MAX_VALID);
}

fn u24_to_depth(depth_u24: u32) -> f32 {
    return f32(min(depth_u24, VIS64_DEPTH_MAX_VALID)) / f32(VIS64_DEPTH_MAX_VALID);
}

fn pack_vis64(depth_u24: u32, kind: u32, instance_id: u32, id15: u32, prim_id: u32) -> GpuVisPixel64 {
    let d = depth_u24 & 0x00FFFFFFu;
    let k = kind & 1u;
    let inst = instance_id & 0xFFFFu;
    let id = id15 & 0x7FFFu;
    let prim = prim_id & 0xFFu;
    let hi = (d << 8u) | (k << 7u) | ((inst >> 9u) & 0x7Fu);
    let lo = ((inst & 0x1FFu) << 23u) | (id << 8u) | prim;
    return GpuVisPixel64(hi, lo);
}

fn vis64_less(a: GpuVisPixel64, b: GpuVisPixel64) -> bool {
    return (a.hi < b.hi) || ((a.hi == b.hi) && (a.lo < b.lo));
}

fn primary_ray(px: u32, py: u32) -> vec3<f32> {
    let w = f32(u.dims_counts.x);
    let h = f32(u.dims_counts.y);
    let ndc_x = ((f32(px) + 0.5) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(py) + 0.5) / h) * 2.0;
    let tan_half = u.camera_up_tan_half_fov.w;
    let aspect = u.camera_forward_aspect.w;
    let dir = u.camera_forward_aspect.xyz
        + u.camera_right_far.xyz * (ndc_x * aspect * tan_half)
        + u.camera_up_tan_half_fov.xyz * (ndc_y * tan_half);
    return normalize(dir);
}

@compute @workgroup_size(8, 8, 1)
fn cs_eval_hybrid_visbuf_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_counts.x;
    let height = u.dims_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    var best_vis = vis_buffer[idx];

    let ro = u.camera_pos_near.xyz;
    let near_p = u.camera_pos_near.w;
    let far_p = u.camera_right_far.w;
    let inv_range = 1.0 / max(far_p - near_p, 1e-4);
    let rd = primary_ray(gid.x, gid.y);

    let sdf_count = u.dims_counts.z;
    let max_steps = u.raymarch_cfg.x;
    let hit_eps = u.light_dir_epsilon.w;

    for (var i = 0u; i < sdf_count; i = i + 1u) {
        let s = sdf_details[i];
        let interval = ray_sphere_interval(ro, rd, s.bounds_sphere.xyz, s.bounds_sphere.w);
        if (interval.y < near_p || interval.x > interval.y) {
            continue;
        }
        var t = max(interval.x, near_p);
        let t_max = min(interval.y, far_p);
        let inv_lip = 1.0 / max(s.scale_lipschitz.w, 1.0);

        for (var step = 0u; step < max_steps; step = step + 1u) {
            if (t > t_max) {
                break;
            }
            let p = ro + rd * t;
            var d = eval_single_sdf(p, s);
            if (s.pos_smooth.w > 0.0 && i + 1u < sdf_count) {
                let d_next = eval_single_sdf(p, sdf_details[i + 1u]);
                d = smin_poly(d, d_next, s.pos_smooth.w);
            }
            if (d <= hit_eps) {
                let depth_norm = clamp((t - near_p) * inv_range, 0.0, 1.0);
                let depth_u24 = depth_to_u24(depth_norm);
                let cand = pack_vis64(depth_u24, 1u, s.info.y, s.info.z, s.info.x & 0xFFu);
                if (vis64_less(cand, best_vis)) {
                    best_vis = cand;
                }
                break;
            }
            t = t + max(d * inv_lip, hit_eps * 0.5);
        }
    }

    vis_buffer[idx] = best_vis;
}

fn shade_unified_surface(
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    mat: GpuHybridMaterial,
) -> vec4<f32> {
    let n = normalize(normal);
    let l = normalize(light_dir);
    let v = normalize(view_dir);
    let h = normalize(l + v);

    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);

    let albedo = mat.albedo_roughness.xyz;
    let rough = clamp(mat.albedo_roughness.w, 0.05, 1.0);
    let metallic = clamp(mat.emissive_metallic.w, 0.0, 1.0);
    let spec_power = mix(64.0, 4.0, rough);
    let spec = pow(ndoth, spec_power) * mix(0.08, 0.65, metallic + (1.0 - rough) * 0.5);
    let spec_tint = mix(vec3<f32>(1.0, 1.0, 1.0), albedo, metallic);

    let ambient = albedo * 0.14;
    let diffuse = albedo * (1.0 - metallic * 0.5) * ndotl;
    let color = ambient + diffuse + spec_tint * spec + mat.emissive_metallic.xyz;
    return vec4<f32>(color, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_hybrid_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_counts.x;
    let height = u.dims_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    let vis = vis_buffer[idx];

    if (vis.hi == 0xFFFFFFFFu && vis.lo == 0xFFFFFFFFu) {
        let v_t = f32(gid.y) / max(f32(height), 1.0);
        let sky = mix(vec3<f32>(0.08, 0.12, 0.22), vec3<f32>(0.02, 0.03, 0.06), v_t);
        out_rgba[idx] = vec4<f32>(sky, 1.0);
        return;
    }

    let depth_u24 = (vis.hi >> 8u) & 0x00FFFFFFu;
    let kind = (vis.hi >> 7u) & 1u;
    let id15 = (vis.lo >> 8u) & 0x7FFFu;

    let ro = u.camera_pos_near.xyz;
    let near_p = u.camera_pos_near.w;
    let far_p = u.camera_right_far.w;
    let rd = primary_ray(gid.x, gid.y);
    let t = near_p + u24_to_depth(depth_u24) * (far_p - near_p);
    let world_pos = ro + rd * t;

    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var mat_idx = 0u;
    let mat_count = max(u.raymarch_cfg.y, 1u);

    if (kind == 0u) {
        // Rigid Macro Meshlet surface
        let c_count = u.dims_counts.w;
        if (id15 < c_count) {
            let c = clusters[id15];
            normal = c.cone.xyz;
            mat_idx = min(c.info.z, mat_count - 1u);
        }
    } else {
        // Analytical SDF micro-detail surface
        let s_count = u.dims_counts.z;
        if (id15 < s_count) {
            let s = sdf_details[id15];
            normal = eval_sdf_normal(world_pos, s);
            mat_idx = min(s.info.w, mat_count - 1u);
        }
    }

    let mat = materials[mat_idx];
    out_rgba[idx] = shade_unified_surface(normal, -rd, u.light_dir_epsilon.xyz, mat);
}
"#;

// ============================================================================
// 4. CPU Reference Evaluator (Bit-Matched to WGSL)
// ============================================================================

#[inline]
fn quat_rotate_cpu(q: [f32; 4], v: Vec3) -> Vec3 {
    let uvec = Vec3::new(q[0], q[1], q[2]);
    let t = 2.0 * uvec.cross(v);
    v + q[3] * t + uvec.cross(t)
}

#[inline]
fn smin_poly_cpu(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Evaluate a single [`GpuAnalyticalSdf`] signed distance at `p_world` (matches WGSL `eval_single_sdf`).
#[inline]
#[must_use]
pub fn eval_single_sdf_cpu(p_world: Vec3, s: &GpuAnalyticalSdf) -> f32 {
    let pos = Vec3::new(s.pos_smooth[0], s.pos_smooth[1], s.pos_smooth[2]);
    let rel = p_world - pos;
    let rot = quat_rotate_cpu(s.inv_rotation, rel);
    let sc = Vec3::new(
        s.scale_lipschitz[0],
        s.scale_lipschitz[1],
        s.scale_lipschitz[2],
    );
    let p = rot / sc;
    let min_scale = sc.x.min(sc.y.min(sc.z));

    let d = match SdfMicroPrimitiveKind::from_u32(s.info[0]) {
        SdfMicroPrimitiveKind::Sphere => p.length() - s.params[0],
        SdfMicroPrimitiveKind::RoundBox => {
            let q = p.abs() - Vec3::new(s.params[0], s.params[1], s.params[2]);
            q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - s.params[3]
        }
        SdfMicroPrimitiveKind::Capsule => {
            let py = p.y - p.y.clamp(-s.params[0], s.params[0]);
            Vec3::new(p.x, py, p.z).length() - s.params[1]
        }
        SdfMicroPrimitiveKind::GyroidDisplacement => {
            let base = p.length() - s.params[0];
            let f = s.params[1];
            let a = s.params[2];
            let sin_p = Vec3::new((p.x * f).sin(), (p.y * f).sin(), (p.z * f).sin());
            let cos_yzx = Vec3::new((p.y * f).cos(), (p.z * f).cos(), (p.x * f).cos());
            base + sin_p.dot(cos_yzx) * a
        }
        SdfMicroPrimitiveKind::Torus => {
            let q = Vec2::new(Vec2::new(p.x, p.z).length() - s.params[0], p.y);
            q.length() - s.params[1]
        }
    };
    d * min_scale
}

/// Evaluate central-difference analytical SDF surface normal (matches WGSL `eval_sdf_normal`).
#[inline]
#[must_use]
pub fn eval_sdf_normal_cpu(p_world: Vec3, s: &GpuAnalyticalSdf) -> Vec3 {
    let eps = 0.001_f32;
    let dx = eval_single_sdf_cpu(p_world + Vec3::new(eps, 0.0, 0.0), s)
        - eval_single_sdf_cpu(p_world - Vec3::new(eps, 0.0, 0.0), s);
    let dy = eval_single_sdf_cpu(p_world + Vec3::new(0.0, eps, 0.0), s)
        - eval_single_sdf_cpu(p_world - Vec3::new(0.0, eps, 0.0), s);
    let dz = eval_single_sdf_cpu(p_world + Vec3::new(0.0, 0.0, eps), s)
        - eval_single_sdf_cpu(p_world - Vec3::new(0.0, 0.0, eps), s);
    let n = Vec3::new(dx, dy, dz);
    let len = n.length();
    if len > 1e-6 { n / len } else { Vec3::Y }
}

#[inline]
fn ray_sphere_interval_cpu(ro: Vec3, rd: Vec3, center: Vec3, radius: f32) -> (f32, f32) {
    let oc = ro - center;
    let b = oc.dot(rd);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return (1.0, -1.0);
    }
    let sqrt_d = disc.sqrt();
    (-b - sqrt_d, -b + sqrt_d)
}

#[inline]
fn primary_ray_cpu(u: &GpuHybridUniforms, px: u32, py: u32) -> Vec3 {
    let w = u.dims_counts[0] as f32;
    let h = u.dims_counts[1] as f32;
    let ndc_x = ((px as f32 + 0.5) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((py as f32 + 0.5) / h) * 2.0;
    let tan_half = u.camera_up_tan_half_fov[3];
    let aspect = u.camera_forward_aspect[3];
    let forward = Vec3::new(
        u.camera_forward_aspect[0],
        u.camera_forward_aspect[1],
        u.camera_forward_aspect[2],
    );
    let right = Vec3::new(
        u.camera_right_far[0],
        u.camera_right_far[1],
        u.camera_right_far[2],
    );
    let up = Vec3::new(
        u.camera_up_tan_half_fov[0],
        u.camera_up_tan_half_fov[1],
        u.camera_up_tan_half_fov[2],
    );
    (forward + right * (ndc_x * aspect * tan_half) + up * (ndc_y * tan_half)).normalize()
}

#[inline]
fn shade_unified_surface_cpu(
    normal: Vec3,
    view_dir: Vec3,
    light_dir: Vec3,
    mat: &GpuHybridMaterial,
) -> [f32; 4] {
    let n = normal.normalize();
    let l = light_dir.normalize();
    let v = view_dir.normalize();
    let h = (l + v).normalize();

    let ndotl = n.dot(l).max(0.0);
    let ndoth = n.dot(h).max(0.0);

    let albedo = Vec3::new(
        mat.albedo_roughness[0],
        mat.albedo_roughness[1],
        mat.albedo_roughness[2],
    );
    let rough = mat.albedo_roughness[3].clamp(0.05, 1.0);
    let metallic = mat.emissive_metallic[3].clamp(0.0, 1.0);
    let spec_power = 64.0 + (4.0 - 64.0) * rough;
    let spec_scale = 0.08 + (0.65 - 0.08) * (metallic + (1.0 - rough) * 0.5);
    let spec = ndoth.powf(spec_power) * spec_scale;
    let spec_tint = Vec3::ONE.lerp(albedo, metallic);

    let emissive = Vec3::new(
        mat.emissive_metallic[0],
        mat.emissive_metallic[1],
        mat.emissive_metallic[2],
    );
    let ambient = albedo * 0.14;
    let diffuse = albedo * (1.0 - metallic * 0.5) * ndotl;
    let color = ambient + diffuse + spec_tint * spec + emissive;
    [color.x, color.y, color.z, 1.0]
}

/// Pre-populate a macro meshlet Visibility Buffer by intersecting primary rays against
/// each [`MacroMeshletCluster`]'s plane/disc proxy (oriented along `cone_axis`, radius `radius`).
#[must_use]
pub fn populate_macro_meshlet_visbuf_cpu(
    scene: &HybridVisBufScene,
    camera: &HybridVisBufCamera,
    width: u32,
    height: u32,
) -> Vec<VisPixel64> {
    let u = camera.to_gpu_uniforms(
        width,
        height,
        scene.sdf_details.len() as u32,
        scene.clusters.len() as u32,
        scene.materials.len().max(1) as u32,
    );
    let ro = camera.position;
    let near_p = camera.near;
    let far_p = camera.far;
    let inv_range = 1.0 / (far_p - near_p).max(1e-4);

    let mut vis = vec![VisPixel64::CLEAR; (width * height) as usize];
    for py in 0..height {
        for px in 0..width {
            let rd = primary_ray_cpu(&u, px, py);
            let mut best = VisPixel64::CLEAR;
            for (cluster_idx, c) in scene.clusters.iter().enumerate() {
                let n = c.cone_axis.normalize_or_zero();
                let denom = rd.dot(n);
                if denom.abs() < 1e-5 {
                    continue;
                }
                let t = (c.center - ro).dot(n) / denom;
                if t < near_p || t > far_p {
                    continue;
                }
                let hit = ro + rd * t;
                if hit.distance_squared(c.center) <= c.radius * c.radius {
                    let depth_norm = ((t - near_p) * inv_range).clamp(0.0, 1.0);
                    let depth_u24 = VisPixel64::depth_to_u24(depth_norm);
                    let cand = VisPixel64::pack_meshlet(
                        depth_u24,
                        c.instance_id,
                        cluster_idx as u16,
                        (c.triangle_count.min(255)) as u8,
                    );
                    best = best.min_frontmost(cand);
                }
            }
            vis[(py * width + px) as usize] = best;
        }
    }
    vis
}

/// CPU reference evaluator for the unified Hybrid Meshlet + Analytical SDF Visibility Buffer
/// and unified resolve pass (bit-matched to [`HYBRID_VISBUF_SDF_WGSL`]).
#[must_use]
pub fn evaluate_hybrid_visbuf_cpu(
    scene: &HybridVisBufScene,
    camera: &HybridVisBufCamera,
    initial_meshlet_visbuf: &[VisPixel64],
    width: u32,
    height: u32,
) -> HybridVisBufOutput {
    let pixel_count = (width * height) as usize;
    let gpu_clusters: Vec<GpuMacroMeshletCluster> = scene
        .clusters
        .iter()
        .map(MacroMeshletCluster::to_gpu)
        .collect();
    let gpu_sdfs: Vec<GpuAnalyticalSdf> = scene
        .sdf_details
        .iter()
        .map(AnalyticalSdfMicroDetail::to_gpu)
        .collect();
    let gpu_materials: Vec<GpuHybridMaterial> = if scene.materials.is_empty() {
        vec![HybridMaterial::default().to_gpu()]
    } else {
        scene.materials.iter().map(HybridMaterial::to_gpu).collect()
    };

    let u = camera.to_gpu_uniforms(
        width,
        height,
        gpu_sdfs.len() as u32,
        gpu_clusters.len() as u32,
        gpu_materials.len() as u32,
    );

    let mut vis_buffer = vec![VisPixel64::CLEAR; pixel_count];
    let copy_len = pixel_count.min(initial_meshlet_visbuf.len());
    vis_buffer[..copy_len].copy_from_slice(&initial_meshlet_visbuf[..copy_len]);

    let ro = camera.position;
    let near_p = camera.near;
    let far_p = camera.far;
    let inv_range = 1.0 / (far_p - near_p).max(1e-4);
    let max_steps = camera.max_steps;
    let hit_eps = camera.hit_epsilon;

    // Pass 1: Analytical SDF raymarching composited via 64-bit atomic-min depth ordering.
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let mut best_vis = vis_buffer[idx];
            let rd = primary_ray_cpu(&u, px, py);

            for (i, s) in gpu_sdfs.iter().enumerate() {
                let bounds_center =
                    Vec3::new(s.bounds_sphere[0], s.bounds_sphere[1], s.bounds_sphere[2]);
                let bounds_radius = s.bounds_sphere[3];
                let (t_enter, t_exit) =
                    ray_sphere_interval_cpu(ro, rd, bounds_center, bounds_radius);
                if t_exit < near_p || t_enter > t_exit {
                    continue;
                }
                let mut t = t_enter.max(near_p);
                let t_max = t_exit.min(far_p);
                let inv_lip = 1.0 / s.scale_lipschitz[3].max(1.0);

                for _step in 0..max_steps {
                    if t > t_max {
                        break;
                    }
                    let p = ro + rd * t;
                    let mut d = eval_single_sdf_cpu(p, s);
                    if s.pos_smooth[3] > 0.0 && i + 1 < gpu_sdfs.len() {
                        let d_next = eval_single_sdf_cpu(p, &gpu_sdfs[i + 1]);
                        d = smin_poly_cpu(d, d_next, s.pos_smooth[3]);
                    }
                    if d <= hit_eps {
                        let depth_norm = ((t - near_p) * inv_range).clamp(0.0, 1.0);
                        let depth_u24 = VisPixel64::depth_to_u24(depth_norm);
                        let cand = VisPixel64::pack_sdf(
                            depth_u24,
                            s.info[1] as u16,
                            s.info[2] as u16,
                            (s.info[0] & 0xFF) as u8,
                        );
                        best_vis = best_vis.min_frontmost(cand);
                        break;
                    }
                    t += (d * inv_lip).max(hit_eps * 0.5);
                }
            }
            vis_buffer[idx] = best_vis;
        }
    }

    // Pass 2: Unified resolve pass shading both Meshlet and AnalyticalSdf pixels identically.
    let mut resolved_rgba = vec![[0.0_f32; 4]; pixel_count];
    let mut meshlet_pixel_count = 0usize;
    let mut sdf_pixel_count = 0usize;
    let light_dir = Vec3::new(
        u.light_dir_epsilon[0],
        u.light_dir_epsilon[1],
        u.light_dir_epsilon[2],
    );

    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let vis = vis_buffer[idx];
            if vis.is_empty() {
                let v_t = py as f32 / (height.max(1) as f32);
                let top = Vec3::new(0.08, 0.12, 0.22);
                let bot = Vec3::new(0.02, 0.03, 0.06);
                let sky = top.lerp(bot, v_t);
                resolved_rgba[idx] = [sky.x, sky.y, sky.z, 1.0];
                continue;
            }

            let unpacked = vis.unpack();
            let rd = primary_ray_cpu(&u, px, py);
            let t = near_p + VisPixel64::u24_to_depth(unpacked.depth_u24) * (far_p - near_p);
            let world_pos = ro + rd * t;
            let id = unpacked.cluster_or_sdf_id as usize;

            let (normal, mat_idx) = match unpacked.kind {
                VisSurfaceKind::Meshlet => {
                    meshlet_pixel_count += 1;
                    if let Some(c) = gpu_clusters.get(id) {
                        (
                            Vec3::new(c.cone[0], c.cone[1], c.cone[2]),
                            (c.info[2] as usize).min(gpu_materials.len() - 1),
                        )
                    } else {
                        (Vec3::Z, 0)
                    }
                }
                VisSurfaceKind::AnalyticalSdf => {
                    sdf_pixel_count += 1;
                    if let Some(s) = gpu_sdfs.get(id) {
                        (
                            eval_sdf_normal_cpu(world_pos, s),
                            (s.info[3] as usize).min(gpu_materials.len() - 1),
                        )
                    } else {
                        (Vec3::Y, 0)
                    }
                }
            };

            resolved_rgba[idx] =
                shade_unified_surface_cpu(normal, -rd, light_dir, &gpu_materials[mat_idx]);
        }
    }

    HybridVisBufOutput {
        width,
        height,
        vis_buffer,
        resolved_rgba,
        meshlet_pixel_count,
        sdf_pixel_count,
        used_hardware_gpu: false,
    }
}

// ============================================================================
// 5. Real `wgpu 30` Hardware GPU Compute Dispatcher (with Graceful Fallback)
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
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Execute [`HYBRID_VISBUF_SDF_WGSL`] (`cs_eval_hybrid_visbuf_sdf` + `cs_resolve_hybrid_visbuf`)
/// on a real `wgpu::Device` (Metal/Vulkan/DX12), falling back gracefully to
/// [`evaluate_hybrid_visbuf_cpu`] when no hardware adapter is present.
pub fn evaluate_hybrid_visbuf_gpu(
    device_wrap: Option<&WgpuRenderDevice>,
    scene: &HybridVisBufScene,
    camera: &HybridVisBufCamera,
    initial_meshlet_visbuf: &[VisPixel64],
    width: u32,
    height: u32,
) -> Result<HybridVisBufOutput, RenderHardwareError> {
    let Some((device, queue)) = device_wrap.and_then(|d| d.device().zip(d.queue())) else {
        return Ok(evaluate_hybrid_visbuf_cpu(
            scene,
            camera,
            initial_meshlet_visbuf,
            width,
            height,
        ));
    };

    let pixel_count = (width * height) as usize;
    let mut gpu_clusters: Vec<GpuMacroMeshletCluster> = scene
        .clusters
        .iter()
        .map(MacroMeshletCluster::to_gpu)
        .collect();
    if gpu_clusters.is_empty() {
        gpu_clusters.push(GpuMacroMeshletCluster::default());
    }
    let mut gpu_sdfs: Vec<GpuAnalyticalSdf> = scene
        .sdf_details
        .iter()
        .map(AnalyticalSdfMicroDetail::to_gpu)
        .collect();
    if gpu_sdfs.is_empty() {
        gpu_sdfs.push(GpuAnalyticalSdf::default());
    }
    let gpu_materials: Vec<GpuHybridMaterial> = if scene.materials.is_empty() {
        vec![HybridMaterial::default().to_gpu()]
    } else {
        scene.materials.iter().map(HybridMaterial::to_gpu).collect()
    };

    let uniforms = camera.to_gpu_uniforms(
        width,
        height,
        scene.sdf_details.len() as u32,
        scene.clusters.len() as u32,
        gpu_materials.len() as u32,
    );

    let mut init_vis = vec![VisPixel64::CLEAR.to_gpu(); pixel_count];
    let copy_len = pixel_count.min(initial_meshlet_visbuf.len());
    for i in 0..copy_len {
        init_vis[i] = initial_meshlet_visbuf[i].to_gpu();
    }

    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hybrid_visbuf_sdf_wgsl"),
        source: wgpu::ShaderSource::Wgsl(HYBRID_VISBUF_SDF_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hybrid_visbuf_sdf_bgl"),
        entries: &[
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ],
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("hybrid_visbuf_sdf_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let eval_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_eval_hybrid_visbuf_sdf"),
        layout: Some(&pipe_layout),
        module: &shader_module,
        entry_point: Some("cs_eval_hybrid_visbuf_sdf"),
        compilation_options: Default::default(),
        cache: None,
    });
    let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_resolve_hybrid_visbuf"),
        layout: Some(&pipe_layout),
        module: &shader_module,
        entry_point: Some("cs_resolve_hybrid_visbuf"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_visbuf_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let cluster_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_visbuf_clusters"),
        contents: bytemuck::cast_slice(&gpu_clusters),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_visbuf_sdfs"),
        contents: bytemuck::cast_slice(&gpu_sdfs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_visbuf_materials"),
        contents: bytemuck::cast_slice(&gpu_materials),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let vis_bytes = (pixel_count * std::mem::size_of::<GpuVisPixel64>()) as u64;
    let vis_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid_visbuf_pixels"),
        contents: bytemuck::cast_slice(&init_vis),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let rgba_bytes = (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64;
    let rgba_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_visbuf_rgba"),
        size: rgba_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hybrid_visbuf_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cluster_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sdf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: mat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: vis_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: rgba_buf.as_entire_binding(),
            },
        ],
    });

    let readback_vis = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_visbuf_readback_vis"),
        size: vis_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback_rgba = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hybrid_visbuf_readback_rgba"),
        size: rgba_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let wg_x = width.div_ceil(8);
    let wg_y = height.div_ceil(8);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hybrid_visbuf_sdf_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_eval_hybrid_visbuf_sdf_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&eval_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_resolve_hybrid_visbuf_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&resolve_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    encoder.copy_buffer_to_buffer(&vis_buf, 0, &readback_vis, 0, vis_bytes);
    encoder.copy_buffer_to_buffer(&rgba_buf, 0, &readback_rgba, 0, rgba_bytes);
    queue.submit(Some(encoder.finish()));

    let vis_raw = read_mapped_bytes(device, &readback_vis, vis_bytes as usize)?;
    let rgba_raw = read_mapped_bytes(device, &readback_rgba, rgba_bytes as usize)?;

    let gpu_vis_out: &[GpuVisPixel64] = bytemuck::cast_slice(&vis_raw);
    let mut vis_buffer = Vec::with_capacity(pixel_count);
    let mut meshlet_pixel_count = 0usize;
    let mut sdf_pixel_count = 0usize;
    for &gv in gpu_vis_out {
        let p = VisPixel64::from_gpu(gv);
        if !p.is_empty() {
            match p.unpack().kind {
                VisSurfaceKind::Meshlet => meshlet_pixel_count += 1,
                VisSurfaceKind::AnalyticalSdf => sdf_pixel_count += 1,
            }
        }
        vis_buffer.push(p);
    }
    let resolved_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&rgba_raw).to_vec();

    Ok(HybridVisBufOutput {
        width,
        height,
        vis_buffer,
        resolved_rgba,
        meshlet_pixel_count,
        sdf_pixel_count,
        used_hardware_gpu: true,
    })
}

// ============================================================================
// 6. Unit & Live Hardware GPU Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_benchmark_hybrid_scene() -> (HybridVisBufScene, HybridVisBufCamera) {
        let materials = vec![
            // 0: Macro stone wall (meshlet)
            HybridMaterial {
                albedo: [0.42, 0.44, 0.48],
                roughness: 0.72,
                emissive: [0.0, 0.0, 0.0],
                metallic: 0.05,
            },
            // 1: Brushed copper sphere (SDF)
            HybridMaterial {
                albedo: [0.85, 0.45, 0.25],
                roughness: 0.28,
                emissive: [0.0, 0.0, 0.0],
                metallic: 0.85,
            },
            // 2: Emerald carved gyroid (SDF)
            HybridMaterial {
                albedo: [0.18, 0.72, 0.48],
                roughness: 0.35,
                emissive: [0.02, 0.06, 0.04],
                metallic: 0.2,
            },
            // 3: Gold torus / capsule trim (SDF)
            HybridMaterial {
                albedo: [0.92, 0.76, 0.24],
                roughness: 0.22,
                emissive: [0.0, 0.0, 0.0],
                metallic: 0.9,
            },
        ];

        // Macro rigid wall at z = 0.0 facing +Z (towards camera at z = 4.5).
        let clusters = vec![MacroMeshletCluster {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 2.2,
            cone_axis: Vec3::Z,
            cone_cutoff: 0.95,
            triangle_count: 124,
            instance_id: 10,
            cluster_id: 0,
            material_id: 0,
            micro_sdf_overlay_index: Some(0),
        }];

        // 5 Analytical SDF micro-details covering all 5 primitive kinds:
        // - SDF 0 (Sphere): in FRONT of meshlet wall -> must WIN depth test
        // - SDF 1 (RoundBox): BEHIND meshlet wall -> must be OCCLUDED by meshlet
        // - SDF 2 (Capsule): in FRONT of meshlet wall on right
        // - SDF 3 (GyroidDisplacement): in FRONT of meshlet wall at center-top
        // - SDF 4 (Torus): in FRONT of meshlet wall at center-bottom
        let sdf_details = vec![
            AnalyticalSdfMicroDetail::sphere(Vec3::new(-1.1, 0.1, 1.1), 0.55, 101, 0, 1),
            AnalyticalSdfMicroDetail::round_box(
                Vec3::new(0.0, 0.0, -1.2),
                Quat::from_rotation_y(0.35),
                Vec3::new(0.45, 0.45, 0.45),
                0.08,
                102,
                1,
                3,
            ),
            AnalyticalSdfMicroDetail::capsule(
                Vec3::new(1.15, 0.1, 1.0),
                Quat::from_rotation_z(0.2),
                0.35,
                0.24,
                103,
                2,
                3,
            ),
            AnalyticalSdfMicroDetail::gyroid_displacement(
                Vec3::new(0.0, 0.95, 1.15),
                0.48,
                6.0,
                0.04,
                104,
                3,
                2,
            ),
            AnalyticalSdfMicroDetail::torus(
                Vec3::new(0.0, -0.95, 1.15),
                Quat::from_rotation_x(0.85),
                0.42,
                0.15,
                105,
                4,
                3,
            ),
        ];

        let scene = HybridVisBufScene {
            clusters,
            sdf_details,
            materials,
        };
        let camera = HybridVisBufCamera {
            position: Vec3::new(0.0, 0.0, 4.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_radians: 58.0_f32.to_radians(),
            near: 0.1,
            far: 25.0,
            light_dir: Vec3::new(0.4, 0.7, 0.6).normalize(),
            max_steps: 72,
            hit_epsilon: 1e-4,
        };
        (scene, camera)
    }

    #[test]
    fn vis_pixel_64_bit_packing_roundtrip_and_atomic_min_ordering() {
        let meshlet_px = VisPixel64::pack_meshlet(0x0012_3456, 0xABCD, 0x5678, 0x9A);
        let u_m = meshlet_px.unpack();
        assert_eq!(u_m.depth_u24, 0x0012_3456);
        assert_eq!(u_m.kind, VisSurfaceKind::Meshlet);
        assert_eq!(u_m.instance_id, 0xABCD);
        assert_eq!(u_m.cluster_or_sdf_id, 0x5678);
        assert_eq!(u_m.prim_id, 0x9A);

        let sdf_px = VisPixel64::pack_sdf(0x000F_0001, 0xFFFF, VIS64_CLUSTER_OR_SDF_MAX, 0xFF);
        let u_s = sdf_px.unpack();
        assert_eq!(u_s.depth_u24, 0x000F_0001);
        assert_eq!(u_s.kind, VisSurfaceKind::AnalyticalSdf);
        assert_eq!(u_s.instance_id, 0xFFFF);
        assert_eq!(u_s.cluster_or_sdf_id, VIS64_CLUSTER_OR_SDF_MAX);
        assert_eq!(u_s.prim_id, 0xFF);

        // Portable (hi, lo) roundtrip
        assert_eq!(VisPixel64::from_gpu(meshlet_px.to_gpu()), meshlet_px);
        assert_eq!(VisPixel64::from_gpu(sdf_px.to_gpu()), sdf_px);

        // Atomic-min frontmost depth ordering: smaller depth_u24 ALWAYS wins regardless of kind/IDs
        assert!(sdf_px < meshlet_px);
        assert_eq!(meshlet_px.min_frontmost(sdf_px), sdf_px);
        assert_eq!(VisPixel64::CLEAR.min_frontmost(meshlet_px), meshlet_px);

        // Verify portable WGSL (hi, lo) comparison matches u64 ordering
        let a = sdf_px.to_gpu();
        let b = meshlet_px.to_gpu();
        let gpu_less = (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
        assert!(gpu_less);
    }

    #[test]
    fn hybrid_visbuf_wgsl_validates_on_wgpu_device() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_hybrid_visbuf_sdf_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_VISBUF_SDF_WGSL.into()),
        });
        let _eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_eval_hybrid_visbuf_sdf"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_eval_hybrid_visbuf_sdf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _resolve_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("validate_cs_resolve_hybrid_visbuf"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_resolve_hybrid_visbuf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "HYBRID_VISBUF_SDF_WGSL validation error: {err:?}"
        );
    }

    #[test]
    fn live_wgpu_hybrid_visbuf_sdf_gpu_cpu_parity_and_vram_win() {
        let (scene, camera) = build_benchmark_hybrid_scene();
        let width = 64u32;
        let height = 64u32;

        // Pre-populate rigid macro meshlet Visibility Buffer
        let init_meshlet_vis = populate_macro_meshlet_visbuf_cpu(&scene, &camera, width, height);
        let init_meshlet_hits = init_meshlet_vis.iter().filter(|p| !p.is_empty()).count();
        assert!(
            init_meshlet_hits > 500,
            "expected substantial macro meshlet coverage, got {init_meshlet_hits}"
        );

        let cpu_out = evaluate_hybrid_visbuf_cpu(&scene, &camera, &init_meshlet_vis, width, height);
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let gpu_out = evaluate_hybrid_visbuf_gpu(
            Some(&device_wrap),
            &scene,
            &camera,
            &init_meshlet_vis,
            width,
            height,
        )
        .expect("GPU hybrid visbuf dispatch succeeds");

        if cfg!(target_os = "macos") {
            assert!(
                gpu_out.used_hardware_gpu,
                "macOS Metal adapter must execute HYBRID_VISBUF_SDF_WGSL on hardware GPU"
            );
        }

        // Verify both surface kinds are present and occluded SDF 1 (behind wall) never overwrote the wall.
        assert!(
            gpu_out.meshlet_pixel_count > 100 && gpu_out.sdf_pixel_count > 100,
            "expected mixed Meshlet ({}) + SDF ({}) pixels",
            gpu_out.meshlet_pixel_count,
            gpu_out.sdf_pixel_count
        );
        let occluded_sdf_hits = gpu_out
            .vis_buffer
            .iter()
            .filter(|p| !p.is_empty())
            .map(|p| p.unpack())
            .filter(|u| u.kind == VisSurfaceKind::AnalyticalSdf && u.cluster_or_sdf_id == 1)
            .count();
        assert_eq!(
            occluded_sdf_hits, 0,
            "SDF 1 (behind macro meshlet wall) must be occluded by VisPixel64 depth test"
        );

        // Zero-diff pixel parity on kind, instance_id, cluster_or_sdf_id, prim_id, and material_id,
        // plus tight depth and shaded RGBA parity.
        let mut kind_mismatches = 0usize;
        let mut id_mismatches = 0usize;
        let mut mat_mismatches = 0usize;
        let mut max_depth_diff_u24 = 0u32;
        let mut max_rgba_diff = 0.0_f32;

        for idx in 0..(width * height) as usize {
            let gp = gpu_out.vis_buffer[idx];
            let cp = cpu_out.vis_buffer[idx];
            assert_eq!(
                gp.is_empty(),
                cp.is_empty(),
                "pixel {idx} empty/hit mismatch: gpu={gp:?} cpu={cp:?}"
            );
            if !gp.is_empty() {
                let gu = gp.unpack();
                let cu = cp.unpack();
                if gu.kind != cu.kind {
                    kind_mismatches += 1;
                }
                if gu.instance_id != cu.instance_id
                    || gu.cluster_or_sdf_id != cu.cluster_or_sdf_id
                    || gu.prim_id != cu.prim_id
                {
                    id_mismatches += 1;
                }
                let g_mat = match gu.kind {
                    VisSurfaceKind::Meshlet => {
                        scene.clusters[gu.cluster_or_sdf_id as usize].material_id
                    }
                    VisSurfaceKind::AnalyticalSdf => {
                        scene.sdf_details[gu.cluster_or_sdf_id as usize].material_id
                    }
                };
                let c_mat = match cu.kind {
                    VisSurfaceKind::Meshlet => {
                        scene.clusters[cu.cluster_or_sdf_id as usize].material_id
                    }
                    VisSurfaceKind::AnalyticalSdf => {
                        scene.sdf_details[cu.cluster_or_sdf_id as usize].material_id
                    }
                };
                if g_mat != c_mat {
                    mat_mismatches += 1;
                }
                max_depth_diff_u24 = max_depth_diff_u24.max(gu.depth_u24.abs_diff(cu.depth_u24));
            }
            for ch in 0..4 {
                let g_c = gpu_out.resolved_rgba[idx][ch];
                let c_c = cpu_out.resolved_rgba[idx][ch];
                assert!(g_c.is_finite() && g_c >= 0.0);
                max_rgba_diff = max_rgba_diff.max((g_c - c_c).abs());
            }
        }

        assert_eq!(kind_mismatches, 0, "GPU vs CPU surface kind mismatch");
        assert_eq!(id_mismatches, 0, "GPU vs CPU visibility ID mismatch");
        assert_eq!(mat_mismatches, 0, "GPU vs CPU material ID mismatch");
        // One sphere-trace `hit_epsilon` step in 24-bit normalized depth units:
        let epsilon_u24_bound = ((camera.hit_epsilon / (camera.far - camera.near))
            * (VIS64_DEPTH_MAX - 1) as f32)
            .ceil() as u32
            + 2;
        assert!(
            max_depth_diff_u24 <= epsilon_u24_bound,
            "GPU vs CPU depth_u24 diff ({max_depth_diff_u24}) exceeded 1-epsilon bound ({epsilon_u24_bound})"
        );
        assert!(
            max_rgba_diff < 1e-3,
            "GPU vs CPU resolved RGBA diff too large: {max_rgba_diff}"
        );

        // Assert substantial VRAM footprint win vs equivalent dense micro-tessellation
        // (16,384 micro-triangles per analytical SDF detail = ~180 KiB/detail vs 96 B analytical).
        let stats = scene.compute_stats(16_384);
        println!(
            "HybridVisBuf parity: meshlet_px={}, sdf_px={}, kind_diff=0, id_diff=0, mat_diff=0, max_depth_u24_diff={} (bound={}), max_rgba_diff={:.6} | VRAM: hybrid={} B vs dense={} B ({:.2}x compression, saved {} B)",
            gpu_out.meshlet_pixel_count,
            gpu_out.sdf_pixel_count,
            max_depth_diff_u24,
            epsilon_u24_bound,
            max_rgba_diff,
            stats.total_hybrid_bytes,
            stats.dense_tessellated_baseline_bytes,
            stats.memory_compression_ratio,
            stats.vram_bytes_saved,
        );
        assert!(
            stats.total_hybrid_bytes < stats.dense_tessellated_baseline_bytes,
            "hybrid bytes ({}) must beat dense tessellation ({})",
            stats.total_hybrid_bytes,
            stats.dense_tessellated_baseline_bytes
        );
        assert!(
            stats.memory_compression_ratio > 100.0,
            "expected >100x VRAM compression vs dense micro-tessellation, got {:.2}x (hybrid={} B, dense={} B)",
            stats.memory_compression_ratio,
            stats.total_hybrid_bytes,
            stats.dense_tessellated_baseline_bytes
        );
    }

    #[test]
    fn analytical_sdf_smooth_min_and_lipschitz_gyroid_convergence() {
        let gyroid =
            AnalyticalSdfMicroDetail::gyroid_displacement(Vec3::ZERO, 0.5, 8.0, 0.05, 1, 0, 0);
        assert!(gyroid.lipschitz_scale > 1.5);
        let gpu_g = gyroid.to_gpu();
        let d_center = eval_single_sdf_cpu(Vec3::ZERO, &gpu_g);
        assert!(d_center < 0.0, "center of gyroid sphere must be interior");
        let n = eval_sdf_normal_cpu(Vec3::new(0.5, 0.0, 0.0), &gpu_g);
        assert!(
            (n.length() - 1.0).abs() < 1e-4,
            "normal must be unit length"
        );

        // Verify polynomial smooth-min produces a strictly smoother union than hard min
        let hard = 0.1_f32.min(0.12_f32);
        let smooth = smin_poly_cpu(0.1, 0.12, 0.2);
        assert!(smooth < hard);
    }
}
