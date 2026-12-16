// SPDX-License-Identifier: MPL-2.0
//! 4D Gaussian Causal Field Splats on Live Hardware `wgpu 30` (Metal / Vulkan / WebGPU).
//!
//! Implements a compact, GPU-driven 4D Gaussian Splatting pipeline coupled to real-time physical
//! causal fields (wind gusts & vortices, fluid/waterfall currents, radial shockwaves/wakes, and
//! elastic anchor recovery) with screen-space EWA projection, GPU bitonic depth sorting, and
//! tiled front-to-back alpha compositing into an `Rgba16Float` HDR render target.
//!
//! ## Pipeline Stages (`WGSL`)
//! 1. **`cs_advect_causal_splats`** (`@workgroup_size(64)`):
//!    Advects 64-byte [`CausalGaussianSplat`] elements under live [`CausalFieldUniforms`],
//!    applying material-specific compliance (`Foliage`, `Snow`, `WaterMist`, `Smoke`, `Debris`),
//!    Hookean elastic recovery for anchored splats, and volume-preserving anisotropic
//!    stretch-along-velocity covariance deformation.
//! 2. **`cs_project_splats`** (`@workgroup_size(64)`):
//!    Projects 3D/4D covariances into 2D screen-space EWA ellipses (`J * Sigma * J^T + 0.3 I`),
//!    computes inverse conics, 3-sigma tile bounds, and sortable front-to-back depth keys.
//! 3. **`cs_bitonic_sort_splats`** (`@workgroup_size(64)`):
//!    100% GPU-resident bitonic merge sort ordering depth keys front-to-back without CPU stalls.
//! 4. **`cs_raster_splats`** (`@workgroup_size(8, 8, 1)`):
//!    Cooperative workgroup-tiled EWA splat rasterizer compositing front-to-back transmittance
//!    `T_i = prod(1 - alpha_j)` into a hardware `TextureFormat::Rgba16Float` HDR storage texture.

use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;
use crate::PerspectiveCamera3D;

/// 1D compute workgroup size for advection, projection, and bitonic sorting.
pub const CAUSAL_SPLAT_WORKGROUP_1D: u32 = 64;

/// 2D compute tile dimension (`8x8` = 64 pixels per tile) for [`cs_raster_splats`].
pub const CAUSAL_SPLAT_TILE_DIM: u32 = 8;

/// Maximum simultaneous radial shockwave / wake / explosion impulse emitters.
pub const MAX_CAUSAL_SHOCKWAVES: usize = 4;

/// Compact GPU-aligned size of [`CausalGaussianSplat`] in bytes.
pub const CAUSAL_GAUSSIAN_SPLAT_BYTES: usize = 64;

/// Sentinel depth key assigned to frustum-culled or padding splats so they sort to the end.
pub const SPLAT_CULLED_DEPTH_KEY: u32 = 0xFFFF_FFFF;

/// Minimum dynamic uniform buffer alignment required by `wgpu` for bitonic sort step uniforms.
const SORT_STEP_STRIDE_BYTES: usize = 256;

// ============================================================================
// 1. Half-Float & SNorm Packing Utilities (Bit-Exact with WGSL Builtins)
// ============================================================================

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits (round-to-nearest-even).
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        let nan_bits = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_bits;
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        // Overflow to +/- Inf
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - unbiased);
        let rounded = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }

    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let new_exp = unbiased + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((unbiased as u16) << 10) | ((rounded >> 13) as u16)
}

/// Convert IEEE-754 binary16 (`f16`) bits back to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        // Inf or NaN
        let f32_mant = if mant != 0 { (mant << 13) | 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }

    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Pack two `f32` values into `u32` matching WGSL `pack2x16snorm`.
#[must_use]
pub fn pack_snorm2x16(x: f32, y: f32) -> u32 {
    let ix = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let iy = (y.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    (ix as u32) | ((iy as u32) << 16)
}

/// Unpack two `f32` values from `u32` matching WGSL `unpack2x16snorm`.
#[must_use]
pub fn unpack_snorm2x16(packed: u32) -> [f32; 2] {
    let ix = (packed & 0xFFFF) as u16 as i16;
    let iy = ((packed >> 16) & 0xFFFF) as u16 as i16;
    [
        (ix as f32 / 32767.0).max(-1.0),
        (iy as f32 / 32767.0).max(-1.0),
    ]
}

/// Pack two `f32` values into `u32` matching WGSL `pack2x16float`.
#[must_use]
pub fn pack_f16x2(x: f32, y: f32) -> u32 {
    (f32_to_f16(x) as u32) | ((f32_to_f16(y) as u32) << 16)
}

/// Unpack two `f32` values from `u32` matching WGSL `unpack2x16float`.
#[must_use]
pub fn unpack_f16x2(packed: u32) -> [f32; 2] {
    [
        f16_to_f32((packed & 0xFFFF) as u16),
        f16_to_f32(((packed >> 16) & 0xFFFF) as u16),
    ]
}

// ============================================================================
// 2. Core 4D Causal Splat & Field Data Structures (GPU-Aligned)
// ============================================================================

/// Material compliance class governing how a 4D causal splat responds to physical fields.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CausalMaterialKind {
    /// Anchored botanical foliage: strong wind sway, elastic stem recovery, zero free-fall gravity.
    Foliage = 0,
    /// Airborne snow crystals: high wind susceptibility, light gravity settling.
    Snow = 1,
    /// Waterfall / surf mist: strong fluid-current coupling, buoyant dispersion.
    WaterMist = 2,
    /// Thermal smoke / steam plume: upward buoyancy, strong vortex entrainment.
    Smoke = 3,
    /// Ballistic debris / embers: full gravity, high radial shockwave impulse transfer.
    Debris = 4,
}

impl CausalMaterialKind {
    /// Decode material kind from its packed `u8` tag.
    #[must_use]
    pub const fn from_u8(tag: u8) -> Self {
        match tag {
            0 => Self::Foliage,
            1 => Self::Snow,
            2 => Self::WaterMist,
            3 => Self::Smoke,
            _ => Self::Debris,
        }
    }

    /// Returns `(wind_scale, fluid_scale, gravity_scale, shockwave_scale)` matching WGSL.
    #[must_use]
    pub const fn field_response(self) -> [f32; 4] {
        match self {
            Self::Foliage => [1.0, 0.25, 0.0, 0.95],
            Self::Snow => [1.15, 0.45, 0.18, 1.05],
            Self::WaterMist => [0.85, 1.35, -0.05, 1.1],
            Self::Smoke => [0.95, 0.5, -0.25, 1.0],
            Self::Debris => [0.25, 0.35, 1.0, 1.25],
        }
    }
}

/// Compact 64-byte GPU-aligned 4D Gaussian Causal Splat.
///
/// Layout (`64` bytes, 4 × `vec4` aligned):
/// - `pos_age`: `[x, y, z, causal_age]`
/// - `vel_damping`: `[vx, vy, vz, linear_damping]`
/// - `scale_opacity`: `[sx, sy, sz, opacity]`
/// - `rot_color_mat`:
///   - `[0]`: `pack2x16snorm(qx, qy)`
///   - `[1]`: `pack2x16snorm(qz, qw)`
///   - `[2]`: `pack2x16float(sh_dc_r, sh_dc_g)`
///   - `[3]`: `f16(sh_dc_b) | (material_kind << 16) | (compliance_u8 << 24)`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CausalGaussianSplat {
    pub pos_age: [f32; 4],
    pub vel_damping: [f32; 4],
    pub scale_opacity: [f32; 4],
    pub rot_color_mat: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<CausalGaussianSplat>() == CAUSAL_GAUSSIAN_SPLAT_BYTES);

impl CausalGaussianSplat {
    /// Construct a new 64-byte [`CausalGaussianSplat`] with normalized orientation and packed SH DC color.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: Vec3,
        velocity: Vec3,
        scale: Vec3,
        rotation: Quat,
        sh_dc_rgb: [f32; 3],
        opacity: f32,
        material: CausalMaterialKind,
        compliance: f32,
        damping: f32,
        age: f32,
    ) -> Self {
        let q = rotation.normalize();
        let comp_u8 = (compliance.clamp(0.0, 1.0) * 255.0).round() as u32;
        let mat_u8 = (material as u8) as u32;
        let b_f16 = f32_to_f16(sh_dc_rgb[2]) as u32;

        Self {
            pos_age: [position.x, position.y, position.z, age],
            vel_damping: [velocity.x, velocity.y, velocity.z, damping.max(0.0)],
            scale_opacity: [
                scale.x.max(1e-4),
                scale.y.max(1e-4),
                scale.z.max(1e-4),
                opacity.clamp(0.0, 1.0),
            ],
            rot_color_mat: [
                pack_snorm2x16(q.x, q.y),
                pack_snorm2x16(q.z, q.w),
                pack_f16x2(sh_dc_rgb[0], sh_dc_rgb[1]),
                b_f16 | (mat_u8 << 16) | (comp_u8 << 24),
            ],
        }
    }

    /// Current 3D world position.
    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_age[0], self.pos_age[1], self.pos_age[2])
    }

    /// Current causal age / lifetime phase in seconds.
    #[must_use]
    pub fn age(&self) -> f32 {
        self.pos_age[3]
    }

    /// Current 3D velocity in meters/second.
    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        Vec3::new(
            self.vel_damping[0],
            self.vel_damping[1],
            self.vel_damping[2],
        )
    }

    /// Linear drag / damping coefficient.
    #[must_use]
    pub fn damping(&self) -> f32 {
        self.vel_damping[3]
    }

    /// Anisotropic scale `(sx, sy, sz)` in meters.
    #[must_use]
    pub fn scale(&self) -> Vec3 {
        Vec3::new(
            self.scale_opacity[0],
            self.scale_opacity[1],
            self.scale_opacity[2],
        )
    }

    /// Opacity in `[0, 1]`.
    #[must_use]
    pub fn opacity(&self) -> f32 {
        self.scale_opacity[3]
    }

    /// Unpacked unit orientation quaternion.
    #[must_use]
    pub fn rotation(&self) -> Quat {
        let [qx, qy] = unpack_snorm2x16(self.rot_color_mat[0]);
        let [qz, qw] = unpack_snorm2x16(self.rot_color_mat[1]);
        let q = Quat::from_xyzw(qx, qy, qz, qw);
        if q.length_squared() > 1e-8 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    }

    /// Unpacked linear HDR SH DC color `(r, g, b)`.
    #[must_use]
    pub fn color_rgb(&self) -> [f32; 3] {
        let [r, g] = unpack_f16x2(self.rot_color_mat[2]);
        let b = f16_to_f32((self.rot_color_mat[3] & 0xFFFF) as u16);
        [r, g, b]
    }

    /// Material compliance class.
    #[must_use]
    pub fn material_kind(&self) -> CausalMaterialKind {
        CausalMaterialKind::from_u8(((self.rot_color_mat[3] >> 16) & 0xFF) as u8)
    }

    /// Material compliance scalar in `[0, 1]`.
    #[must_use]
    pub fn compliance(&self) -> f32 {
        (((self.rot_color_mat[3] >> 24) & 0xFF) as f32) / 255.0
    }
}

/// Static rest anchor for elastic recovery of anchored splats (e.g., foliage, cloth, kelp).
///
/// Set `stiffness == 0.0` for free-floating splats (snow, mist, smoke, ballistic debris).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CausalSplatAnchor {
    /// `[rest_x, rest_y, rest_z, elastic_stiffness]`
    pub rest_pos_stiffness: [f32; 4],
}

impl CausalSplatAnchor {
    /// Free-floating unanchored splat.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            rest_pos_stiffness: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Anchored splat with Hookean spring stiffness `stiffness` (s^-2) pulling back toward `rest_pos`.
    #[must_use]
    pub const fn anchored(rest_pos: Vec3, stiffness: f32) -> Self {
        Self {
            rest_pos_stiffness: [rest_pos.x, rest_pos.y, rest_pos.z, stiffness],
        }
    }
}

/// Radial shockwave / vehicle-wake / explosion impulse emitter (32 bytes, GPU-aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CausalShockwave {
    /// `[center_x, center_y, center_z, base_radius]`
    pub center_radius: [f32; 4],
    /// `[impulse_strength, shell_width, wave_speed, elapsed_time]`
    pub impulse_falloff_speed_time: [f32; 4],
}

impl CausalShockwave {
    /// Construct an expanding radial shockwave / impulse emitter.
    #[must_use]
    pub const fn new(
        center: Vec3,
        base_radius: f32,
        impulse_strength: f32,
        shell_width: f32,
        wave_speed: f32,
        elapsed_time: f32,
    ) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, base_radius],
            impulse_falloff_speed_time: [impulse_strength, shell_width, wave_speed, elapsed_time],
        }
    }
}

/// GPU uniform block driving `cs_advect_causal_splats` (224 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CausalFieldUniforms {
    /// Simulation timestep in seconds.
    pub dt: f32,
    /// Elapsed simulation time in seconds.
    pub time: f32,
    /// Active splat count.
    pub splat_count: u32,
    /// Number of active shockwaves in `shockwaves[..shockwave_count]` (`0..=4`).
    pub shockwave_count: u32,
    /// `[wind_x, wind_y, wind_z, gust_amplitude]`
    pub wind_dir_gust: [f32; 4],
    /// `[vortex_cx, vortex_cy, vortex_cz, vortex_angular_speed]`
    pub wind_vortex_center_omega: [f32; 4],
    /// `[fluid_vx, fluid_vy, fluid_vz, fluid_max_y_level]`
    pub fluid_current_vel_level: [f32; 4],
    /// `[gravity_x, gravity_y, gravity_z, velocity_stretch_factor]`
    pub gravity_stretch: [f32; 4],
    /// `[min_scale, max_scale, max_stretch_ratio, anchor_max_displacement]`
    pub scale_clamp: [f32; 4],
    /// Up to 4 simultaneous radial shockwave / wake / explosion impulse emitters.
    pub shockwaves: [CausalShockwave; MAX_CAUSAL_SHOCKWAVES],
}

const _: () = assert!(std::mem::size_of::<CausalFieldUniforms>() == 224);

impl Default for CausalFieldUniforms {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            time: 0.0,
            splat_count: 0,
            shockwave_count: 0,
            wind_dir_gust: [3.0, 0.2, 1.0, 0.45],
            wind_vortex_center_omega: [0.0, 1.0, 0.0, 2.5],
            fluid_current_vel_level: [0.0, -2.0, 4.0, 1.5],
            gravity_stretch: [0.0, -9.81, 0.0, 0.22],
            scale_clamp: [0.015, 1.5, 3.2, 2.5],
            shockwaves: [CausalShockwave::default(); MAX_CAUSAL_SHOCKWAVES],
        }
    }
}

/// Camera and viewport uniforms for `cs_project_splats` and `cs_raster_splats` (160 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatCameraUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub width: u32,
    pub height: u32,
    pub splat_count: u32,
    pub padded_count: u32,
    pub near: f32,
    pub far: f32,
    pub focal_x: f32,
    pub focal_y: f32,
}

const _: () = assert!(std::mem::size_of::<SplatCameraUniforms>() == 160);

impl SplatCameraUniforms {
    /// Build GPU camera uniforms from a [`PerspectiveCamera3D`] and viewport dimensions.
    #[must_use]
    pub fn from_camera(
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        splat_count: u32,
    ) -> Self {
        let view = camera.view_matrix();
        let proj = camera.projection_matrix();
        let w = width.max(1);
        let h = height.max(1);
        let focal_x = 0.5 * (w as f32) * proj.x_axis.x;
        let focal_y = 0.5 * (h as f32) * proj.y_axis.y;
        let padded_count = splat_count.max(1).next_power_of_two();

        Self {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            width: w,
            height: h,
            splat_count,
            padded_count,
            near: camera.near,
            far: camera.far,
            focal_x,
            focal_y,
        }
    }
}

/// Screen-space projected 2D EWA ellipse produced by `cs_project_splats` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ProjectedCausalSplat {
    /// `[screen_x, screen_y, view_depth, radius_px]`
    pub screen_pos_depth_radius: [f32; 4],
    /// `[conic_a, conic_b, conic_c, opacity]`
    pub conic_opacity: [f32; 4],
    /// `[r, g, b, valid_flag]` (`valid_flag > 0.5` when visible)
    pub color_valid: [f32; 4],
    /// Inclusive 8x8 tile bounding box `[min_tx, min_ty, max_tx, max_ty]`.
    pub tile_bounds: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<ProjectedCausalSplat>() == 64);

/// Sortable front-to-back depth key for GPU bitonic sort (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SplatDepthKey {
    pub depth_bits: u32,
    pub splat_index: u32,
}

/// Uniform step parameters for `cs_bitonic_sort_splats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct BitonicSortParams {
    k: u32,
    j: u32,
    padded_count: u32,
    _pad: u32,
}

/// Complete output & telemetry receipt from a GPU 4D causal splat simulation + rasterization pass.
#[derive(Clone, Debug)]
pub struct CausalSplatFrameOutput {
    /// Advected 4D splats read back from GPU.
    pub advected_splats: Vec<CausalGaussianSplat>,
    /// Decoded `Rgba16Float` HDR output (`[r, g, b, transmittance_T]`), row-major `width * height`.
    pub hdr_rgba: Vec<[f32; 4]>,
    /// Render target width in pixels.
    pub width: u32,
    /// Render target height in pixels.
    pub height: u32,
    /// Number of splats that passed frustum culling and entered rasterization.
    pub visible_splats: u32,
    /// Wall-clock GPU time for advection + projection + bitonic sort + HDR rasterization (ms).
    pub total_gpu_ms: f64,
    /// Sum of rendered HDR RGB radiance across all pixels.
    pub total_hdr_energy: f64,
    /// Minimum residual transmittance `T` observed across all pixels.
    pub min_transmittance: f32,
    /// Maximum residual transmittance `T` observed across all pixels.
    pub max_transmittance: f32,
}

// ============================================================================
// 3. WGSL Compute Shaders (Advection, EWA Projection, Bitonic Sort, Raster)
// ============================================================================

/// Combined `wgpu 30` WGSL compute shader for 4D Gaussian Causal Field Splats.
pub const CAUSAL_GAUSSIAN_SPLATS_WGSL: &str = r#"
struct CausalGaussianSplat {
    pos_age: vec4<f32>,
    vel_damping: vec4<f32>,
    scale_opacity: vec4<f32>,
    rot_color_mat: vec4<u32>,
};

struct CausalSplatAnchor {
    rest_pos_stiffness: vec4<f32>,
};

struct CausalShockwave {
    center_radius: vec4<f32>,
    impulse_falloff_speed_time: vec4<f32>,
};

struct CausalFieldUniforms {
    dt: f32,
    time: f32,
    splat_count: u32,
    shockwave_count: u32,
    wind_dir_gust: vec4<f32>,
    wind_vortex_center_omega: vec4<f32>,
    fluid_current_vel_level: vec4<f32>,
    gravity_stretch: vec4<f32>,
    scale_clamp: vec4<f32>,
    shockwaves: array<CausalShockwave, 4>,
};

struct SplatCameraUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    width: u32,
    height: u32,
    splat_count: u32,
    padded_count: u32,
    near: f32,
    far: f32,
    focal_x: f32,
    focal_y: f32,
};

struct ProjectedCausalSplat {
    screen_pos_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_valid: vec4<f32>,
    tile_bounds: vec4<u32>,
};

struct SplatDepthKey {
    depth_bits: u32,
    splat_index: u32,
};

struct BitonicSortParams {
    k: u32,
    j: u32,
    padded_count: u32,
    _pad: u32,
};

// ---------------- Bindings for Advection ----------------
@group(0) @binding(0) var<uniform> field_u: CausalFieldUniforms;
@group(0) @binding(1) var<storage, read_write> splats_rw: array<CausalGaussianSplat>;
@group(0) @binding(2) var<storage, read> anchors_ro: array<CausalSplatAnchor>;

// ---------------- Bindings for Projection ----------------
@group(0) @binding(0) var<uniform> cam_u: SplatCameraUniforms;
@group(0) @binding(1) var<storage, read> splats_ro: array<CausalGaussianSplat>;
@group(0) @binding(2) var<storage, read_write> projected_rw: array<ProjectedCausalSplat>;
@group(0) @binding(3) var<storage, read_write> depth_keys_rw: array<SplatDepthKey>;
@group(0) @binding(4) var<storage, read_write> visible_counter: array<atomic<u32>>;

// ---------------- Bindings for Bitonic Sort ----------------
@group(0) @binding(0) var<uniform> sort_u: BitonicSortParams;
@group(0) @binding(1) var<storage, read_write> sort_keys_rw: array<SplatDepthKey>;

// ---------------- Bindings for Tiled HDR Rasterizer ----------------
@group(0) @binding(0) var<uniform> raster_cam_u: SplatCameraUniforms;
@group(0) @binding(1) var<storage, read> projected_ro: array<ProjectedCausalSplat>;
@group(0) @binding(2) var<storage, read> sorted_keys_ro: array<SplatDepthKey>;
@group(0) @binding(3) var hdr_out_tex: texture_storage_2d<rgba16float, write>;

fn material_field_response(mat_kind: u32) -> vec4<f32> {
    if (mat_kind == 0u) {
        return vec4<f32>(1.0, 0.25, 0.0, 0.95);
    } else if (mat_kind == 1u) {
        return vec4<f32>(1.15, 0.45, 0.18, 1.05);
    } else if (mat_kind == 2u) {
        return vec4<f32>(0.85, 1.35, -0.05, 1.1);
    } else if (mat_kind == 3u) {
        return vec4<f32>(0.95, 0.5, -0.25, 1.0);
    }
    return vec4<f32>(0.25, 0.35, 1.0, 1.25);
}

fn unpack_quat(packed_xy: u32, packed_zw: u32) -> vec4<f32> {
    let xy = unpack2x16snorm(packed_xy);
    let zw = unpack2x16snorm(packed_zw);
    let q = vec4<f32>(xy.x, xy.y, zw.x, zw.y);
    let len2 = dot(q, q);
    if (len2 > 1e-8) {
        return q * inverseSqrt(len2);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn shortest_arc_quat_from_x(dir: vec3<f32>) -> vec4<f32> {
    if (dir.x < -0.9999) {
        return vec4<f32>(0.0, 1.0, 0.0, 0.0);
    }
    let q = vec4<f32>(0.0, -dir.z, dir.y, 1.0 + dir.x);
    return normalize(q);
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_advect_causal_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= field_u.splat_count) {
        return;
    }

    var s = splats_rw[idx];
    let anchor = anchors_ro[idx].rest_pos_stiffness;

    let pos = s.pos_age.xyz;
    let age = s.pos_age.w;
    let vel = s.vel_damping.xyz;
    let damping = s.vel_damping.w;
    let scale = s.scale_opacity.xyz;

    let packed_meta = s.rot_color_mat.w;
    let mat_kind = (packed_meta >> 16u) & 0xFFu;
    let compliance = f32((packed_meta >> 24u) & 0xFFu) / 255.0;
    let resp = material_field_response(mat_kind);

    // 1. Wind gust + vortex vector field
    let gust_phase = sin(field_u.time * 2.3 + dot(pos, vec3<f32>(0.7, 0.3, 0.5)));
    let gust_vel = field_u.wind_dir_gust.xyz * (1.0 + field_u.wind_dir_gust.w * gust_phase);

    let v_rel = pos - field_u.wind_vortex_center_omega.xyz;
    let v_r = sqrt(v_rel.x * v_rel.x + v_rel.z * v_rel.z);
    let v_tangent = vec3<f32>(-v_rel.z, 0.0, v_rel.x) / (v_r + 0.5);
    let vortex_vel = v_tangent * (field_u.wind_vortex_center_omega.w / (1.0 + 0.08 * v_r * v_r));
    let a_wind = (gust_vel + vortex_vel - vel) * (resp.x * compliance);

    // 2. Fluid / waterfall current field
    let fluid_weight = clamp((field_u.fluid_current_vel_level.w - pos.y) * 0.5 + 0.5, 0.0, 1.0);
    let a_fluid = (field_u.fluid_current_vel_level.xyz - vel) * (fluid_weight * resp.y * compliance);

    // 3. Gravity / buoyancy
    let a_grav = field_u.gravity_stretch.xyz * resp.z;

    // 4. Radial shockwave / vehicle-wake / explosion impulse emitters
    var a_shock = vec3<f32>(0.0, 0.0, 0.0);
    let n_sw = min(field_u.shockwave_count, 4u);
    for (var k: u32 = 0u; k < n_sw; k = k + 1u) {
        let sw = field_u.shockwaves[k];
        let diff = pos - sw.center_radius.xyz;
        let dist = length(diff);
        let front_r = sw.center_radius.w + sw.impulse_falloff_speed_time.z * sw.impulse_falloff_speed_time.w;
        let width = max(sw.impulse_falloff_speed_time.y, 0.05);
        let dr = (dist - front_r) / width;
        let shell = exp(-(dr * dr));
        let radial_dir = select(vec3<f32>(0.0, 1.0, 0.0), diff / dist, dist > 1e-4);
        let lifted_dir = normalize(radial_dir + vec3<f32>(0.0, 0.15, 0.0));
        let mag = sw.impulse_falloff_speed_time.x * shell / (1.0 + 0.1 * dist * dist);
        a_shock = a_shock + lifted_dir * (mag * resp.w * compliance);
    }

    // 5. Elastic Hookean recovery for anchored splats
    var a_anchor = vec3<f32>(0.0, 0.0, 0.0);
    if (anchor.w > 0.0) {
        a_anchor = (anchor.xyz - pos) * anchor.w;
    }

    // 6. Semi-implicit Euler integration with exponential drag
    let total_accel = a_wind + a_fluid + a_grav + a_shock + a_anchor;
    let drag = exp(-max(damping, 0.0) * field_u.dt);
    let vel_new = (vel + total_accel * field_u.dt) * drag;
    var pos_new = pos + vel_new * field_u.dt;

    // Enforce maximum tether stretch for anchored splats
    if (anchor.w > 0.0 && field_u.scale_clamp.w > 0.0) {
        let disp = pos_new - anchor.xyz;
        let disp_len = length(disp);
        if (disp_len > field_u.scale_clamp.w) {
            pos_new = anchor.xyz + disp * (field_u.scale_clamp.w / disp_len);
        }
    }

    // 7. Volume-preserving anisotropic stretch-along-velocity covariance deformation
    let speed = length(vel_new);
    let stretch_factor = field_u.gravity_stretch.w;
    let vol_r = pow(max(scale.x * scale.y * scale.z, 1e-9), 1.0 / 3.0);
    let stretch_k = clamp(1.0 + speed * stretch_factor, 1.0, field_u.scale_clamp.z);
    let target_sx = clamp(vol_r * stretch_k, field_u.scale_clamp.x, field_u.scale_clamp.y);
    let target_syz = clamp(vol_r * inverseSqrt(stretch_k), field_u.scale_clamp.x, field_u.scale_clamp.y);
    let scale_blend = clamp(field_u.dt * 12.0, 0.0, 1.0);
    let scale_new = mix(scale, vec3<f32>(target_sx, target_syz, target_syz), scale_blend);

    var q_new = unpack_quat(s.rot_color_mat.x, s.rot_color_mat.y);
    if (speed > 1e-4 && stretch_factor > 0.0) {
        var q_target = shortest_arc_quat_from_x(vel_new / speed);
        if (dot(q_new, q_target) < 0.0) {
            q_target = -q_target;
        }
        let rot_blend = clamp(speed * stretch_factor * 0.5, 0.0, 0.85);
        q_new = normalize(mix(q_new, q_target, rot_blend));
    }

    s.pos_age = vec4<f32>(pos_new, age + field_u.dt);
    s.vel_damping = vec4<f32>(vel_new, damping);
    s.scale_opacity = vec4<f32>(scale_new, s.scale_opacity.w);
    s.rot_color_mat.x = pack2x16snorm(q_new.xy);
    s.rot_color_mat.y = pack2x16snorm(q_new.zw);
    splats_rw[idx] = s;
}

@compute @workgroup_size(64, 1, 1)
fn cs_project_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= cam_u.padded_count) {
        return;
    }

    if (idx >= cam_u.splat_count) {
        depth_keys_rw[idx] = SplatDepthKey(0xFFFFFFFFu, idx);
        return;
    }

    let s = splats_ro[idx];
    let p_view = cam_u.view * vec4<f32>(s.pos_age.xyz, 1.0);
    let tz = -p_view.z;

    var proj_out: ProjectedCausalSplat;
    proj_out.screen_pos_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    proj_out.conic_opacity = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    proj_out.color_valid = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    proj_out.tile_bounds = vec4<u32>(0u, 0u, 0u, 0u);

    if (tz <= cam_u.near || tz >= cam_u.far || s.scale_opacity.w <= 1e-4) {
        projected_rw[idx] = proj_out;
        depth_keys_rw[idx] = SplatDepthKey(0xFFFFFFFFu, idx);
        return;
    }

    let clip = cam_u.proj * p_view;
    if (clip.w <= 1e-6) {
        projected_rw[idx] = proj_out;
        depth_keys_rw[idx] = SplatDepthKey(0xFFFFFFFFu, idx);
        return;
    }

    let ndc = clip.xyz / clip.w;
    let wf = f32(cam_u.width);
    let hf = f32(cam_u.height);
    let screen_x = (ndc.x * 0.5 + 0.5) * wf;
    let screen_y = (1.0 - (ndc.y * 0.5 + 0.5)) * hf;

    // 3D covariance -> view space -> 2D EWA projection (J * Sigma * J^T + 0.3 I)
    let q = unpack_quat(s.rot_color_mat.x, s.rot_color_mat.y);
    let rot_m = quat_to_mat3(q);
    let sc = s.scale_opacity.xyz;
    let m_world = mat3x3<f32>(rot_m[0] * sc.x, rot_m[1] * sc.y, rot_m[2] * sc.z);
    let w_view = mat3x3<f32>(cam_u.view[0].xyz, cam_u.view[1].xyz, cam_u.view[2].xyz);
    let t_mat = w_view * m_world;

    let inv_z = 1.0 / tz;
    let inv_z2 = inv_z * inv_z;
    let lim_x = 1.3 * (0.5 * wf / max(cam_u.focal_x, 1.0));
    let lim_y = 1.3 * (0.5 * hf / max(cam_u.focal_y, 1.0));
    let tx = clamp(p_view.x * inv_z, -lim_x, lim_x) * tz;
    let ty = clamp(p_view.y * inv_z, -lim_y, lim_y) * tz;

    let j0 = vec3<f32>(cam_u.focal_x * inv_z, 0.0, cam_u.focal_x * tx * inv_z2);
    let j1 = vec3<f32>(0.0, -cam_u.focal_y * inv_z, -cam_u.focal_y * ty * inv_z2);

    // Transpose(t_mat) * j0 and Transpose(t_mat) * j1
    let u0 = vec3<f32>(dot(t_mat[0], j0), dot(t_mat[1], j0), dot(t_mat[2], j0));
    let u1 = vec3<f32>(dot(t_mat[0], j1), dot(t_mat[1], j1), dot(t_mat[2], j1));

    let cov_a = dot(u0, u0) + 0.3;
    let cov_b = dot(u0, u1);
    let cov_c = dot(u1, u1) + 0.3;
    let det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-6) {
        projected_rw[idx] = proj_out;
        depth_keys_rw[idx] = SplatDepthKey(0xFFFFFFFFu, idx);
        return;
    }

    let inv_det = 1.0 / det;
    let conic = vec3<f32>(cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det);

    let mid = 0.5 * (cov_a + cov_c);
    let disc = sqrt(max(0.1, mid * mid - det));
    let lambda_max = max(mid + disc, 0.0);
    let radius = clamp(ceil(3.0 * sqrt(lambda_max)), 1.0, 64.0);

    if (screen_x + radius < 0.0 || screen_x - radius >= wf ||
        screen_y + radius < 0.0 || screen_y - radius >= hf) {
        projected_rw[idx] = proj_out;
        depth_keys_rw[idx] = SplatDepthKey(0xFFFFFFFFu, idx);
        return;
    }

    let tiles_x = (cam_u.width + 7u) / 8u;
    let tiles_y = (cam_u.height + 7u) / 8u;
    let min_tx = u32(clamp(floor((screen_x - radius) / 8.0), 0.0, f32(tiles_x - 1u)));
    let min_ty = u32(clamp(floor((screen_y - radius) / 8.0), 0.0, f32(tiles_y - 1u)));
    let max_tx = u32(clamp(floor((screen_x + radius) / 8.0), 0.0, f32(tiles_x - 1u)));
    let max_ty = u32(clamp(floor((screen_y + radius) / 8.0), 0.0, f32(tiles_y - 1u)));

    let rg = unpack2x16float(s.rot_color_mat.z);
    let b_pair = unpack2x16float(s.rot_color_mat.w & 0xFFFFu);

    proj_out.screen_pos_depth_radius = vec4<f32>(screen_x, screen_y, tz, radius);
    proj_out.conic_opacity = vec4<f32>(conic.x, conic.y, conic.z, s.scale_opacity.w);
    proj_out.color_valid = vec4<f32>(rg.x, rg.y, b_pair.x, 1.0);
    proj_out.tile_bounds = vec4<u32>(min_tx, min_ty, max_tx, max_ty);

    projected_rw[idx] = proj_out;
    depth_keys_rw[idx] = SplatDepthKey(bitcast<u32>(tz), idx);
    atomicAdd(&visible_counter[0], 1u);
}

@compute @workgroup_size(64, 1, 1)
fn cs_bitonic_sort_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sort_u.padded_count) {
        return;
    }
    let ixj = i ^ sort_u.j;
    if (ixj > i && ixj < sort_u.padded_count) {
        let a = sort_keys_rw[i];
        let b = sort_keys_rw[ixj];
        let ascending = (i & sort_u.k) == 0u;
        let a_greater = (a.depth_bits > b.depth_bits) ||
                        (a.depth_bits == b.depth_bits && a.splat_index > b.splat_index);
        let b_greater = (b.depth_bits > a.depth_bits) ||
                        (b.depth_bits == a.depth_bits && b.splat_index > a.splat_index);
        if ((ascending && a_greater) || (!ascending && b_greater)) {
            sort_keys_rw[i] = b;
            sort_keys_rw[ixj] = a;
        }
    }
}

var<workgroup> shared_splats: array<ProjectedCausalSplat, 64>;
var<workgroup> shared_valid: array<u32, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_raster_splats(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let px = gid.x;
    let py = gid.y;
    let in_bounds = (px < raster_cam_u.width) && (py < raster_cam_u.height);
    let pix_pos = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    var accum_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var transmittance = 1.0;

    let tile_x = wid.x;
    let tile_y = wid.y;
    let total = raster_cam_u.splat_count;

    var batch_start: u32 = 0u;
    loop {
        if (batch_start >= total) {
            break;
        }
        let s_order = batch_start + lidx;
        var is_active = 0u;
        if (s_order < total) {
            let key = sorted_keys_ro[s_order];
            if (key.depth_bits != 0xFFFFFFFFu && key.splat_index < total) {
                let sp = projected_ro[key.splat_index];
                if (sp.color_valid.w > 0.5 &&
                    tile_x >= sp.tile_bounds.x && tile_x <= sp.tile_bounds.z &&
                    tile_y >= sp.tile_bounds.y && tile_y <= sp.tile_bounds.w) {
                    shared_splats[lidx] = sp;
                    is_active = 1u;
                }
            }
        }
        shared_valid[lidx] = is_active;
        workgroupBarrier();

        if (in_bounds && transmittance > 1e-4) {
            let batch_len = min(64u, total - batch_start);
            for (var k: u32 = 0u; k < batch_len; k = k + 1u) {
                if (shared_valid[k] == 0u) {
                    continue;
                }
                let sp = shared_splats[k];
                let d = pix_pos - sp.screen_pos_depth_radius.xy;
                let conic = sp.conic_opacity.xyz;
                let power = -0.5 * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
                if (power > 0.0 || power < -12.0) {
                    continue;
                }
                let alpha = min(0.99, sp.conic_opacity.w * exp(power));
                if (alpha >= 1.0 / 255.0) {
                    accum_rgb = accum_rgb + transmittance * alpha * sp.color_valid.xyz;
                    transmittance = transmittance * (1.0 - alpha);
                    if (transmittance < 1e-4) {
                        break;
                    }
                }
            }
        }

        workgroupBarrier();
        batch_start = batch_start + 64u;
    }

    if (in_bounds) {
        let clamped_t = clamp(transmittance, 0.0, 1.0);
        textureStore(hdr_out_tex, vec2<i32>(i32(px), i32(py)), vec4<f32>(accum_rgb, clamped_t));
    }
}
"#;

// ============================================================================
// 4. CPU Reference Implementations (Exact Parity with Metal WGSL)
// ============================================================================

#[inline]
fn shortest_arc_quat_from_x_cpu(dir: Vec3) -> Quat {
    if dir.x < -0.9999 {
        return Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    }
    Quat::from_xyzw(0.0, -dir.z, dir.y, 1.0 + dir.x).normalize()
}

/// CPU reference implementation of `cs_advect_causal_splats` for GPU↔CPU parity verification.
pub fn advect_causal_splats_cpu(
    splats: &mut [CausalGaussianSplat],
    anchors: &[CausalSplatAnchor],
    u: &CausalFieldUniforms,
) {
    let count = (u.splat_count as usize).min(splats.len()).min(anchors.len());
    let wind_dir = Vec3::new(u.wind_dir_gust[0], u.wind_dir_gust[1], u.wind_dir_gust[2]);
    let gust_amp = u.wind_dir_gust[3];
    let vortex_center = Vec3::new(
        u.wind_vortex_center_omega[0],
        u.wind_vortex_center_omega[1],
        u.wind_vortex_center_omega[2],
    );
    let vortex_omega = u.wind_vortex_center_omega[3];
    let fluid_vel = Vec3::new(
        u.fluid_current_vel_level[0],
        u.fluid_current_vel_level[1],
        u.fluid_current_vel_level[2],
    );
    let fluid_max_y = u.fluid_current_vel_level[3];
    let gravity = Vec3::new(
        u.gravity_stretch[0],
        u.gravity_stretch[1],
        u.gravity_stretch[2],
    );
    let stretch_factor = u.gravity_stretch[3];
    let n_sw = (u.shockwave_count as usize).min(MAX_CAUSAL_SHOCKWAVES);

    for i in 0..count {
        let s = &mut splats[i];
        let anchor = anchors[i].rest_pos_stiffness;
        let pos = s.position();
        let age = s.age();
        let vel = s.velocity();
        let damping = s.damping();
        let scale = s.scale();

        let mat_kind = s.material_kind();
        let compliance = s.compliance();
        let resp = mat_kind.field_response();

        // 1. Wind gust + vortex
        let gust_phase = (u.time * 2.3 + pos.dot(Vec3::new(0.7, 0.3, 0.5))).sin();
        let gust_vel = wind_dir * (1.0 + gust_amp * gust_phase);

        let v_rel = pos - vortex_center;
        let v_r = (v_rel.x * v_rel.x + v_rel.z * v_rel.z).sqrt();
        let v_tangent = Vec3::new(-v_rel.z, 0.0, v_rel.x) / (v_r + 0.5);
        let vortex_vel = v_tangent * (vortex_omega / (1.0 + 0.08 * v_r * v_r));
        let a_wind = (gust_vel + vortex_vel - vel) * (resp[0] * compliance);

        // 2. Fluid / waterfall current
        let fluid_weight = ((fluid_max_y - pos.y) * 0.5 + 0.5).clamp(0.0, 1.0);
        let a_fluid = (fluid_vel - vel) * (fluid_weight * resp[1] * compliance);

        // 3. Gravity / buoyancy
        let a_grav = gravity * resp[2];

        // 4. Radial shockwaves
        let mut a_shock = Vec3::ZERO;
        for sw in &u.shockwaves[..n_sw] {
            let center = Vec3::new(sw.center_radius[0], sw.center_radius[1], sw.center_radius[2]);
            let diff = pos - center;
            let dist = diff.length();
            let front_r = sw.center_radius[3]
                + sw.impulse_falloff_speed_time[2] * sw.impulse_falloff_speed_time[3];
            let width = sw.impulse_falloff_speed_time[1].max(0.05);
            let dr = (dist - front_r) / width;
            let shell = (-(dr * dr)).exp();
            let radial_dir = if dist > 1e-4 { diff / dist } else { Vec3::Y };
            let lifted_dir = (radial_dir + Vec3::new(0.0, 0.15, 0.0)).normalize();
            let mag = sw.impulse_falloff_speed_time[0] * shell / (1.0 + 0.1 * dist * dist);
            a_shock += lifted_dir * (mag * resp[3] * compliance);
        }

        // 5. Hookean elastic anchor recovery
        let a_anchor = if anchor[3] > 0.0 {
            (Vec3::new(anchor[0], anchor[1], anchor[2]) - pos) * anchor[3]
        } else {
            Vec3::ZERO
        };

        // 6. Semi-implicit Euler integration
        let total_accel = a_wind + a_fluid + a_grav + a_shock + a_anchor;
        let drag = (-damping.max(0.0) * u.dt).exp();
        let vel_new = (vel + total_accel * u.dt) * drag;
        let mut pos_new = pos + vel_new * u.dt;

        if anchor[3] > 0.0 && u.scale_clamp[3] > 0.0 {
            let anchor_pos = Vec3::new(anchor[0], anchor[1], anchor[2]);
            let disp = pos_new - anchor_pos;
            let disp_len = disp.length();
            if disp_len > u.scale_clamp[3] {
                pos_new = anchor_pos + disp * (u.scale_clamp[3] / disp_len);
            }
        }

        // 7. Anisotropic stretch-along-velocity covariance deformation
        let speed = vel_new.length();
        let vol_r = (scale.x * scale.y * scale.z).max(1e-9).powf(1.0 / 3.0);
        let stretch_k = (1.0 + speed * stretch_factor).clamp(1.0, u.scale_clamp[2]);
        let target_sx = (vol_r * stretch_k).clamp(u.scale_clamp[0], u.scale_clamp[1]);
        let target_syz = (vol_r / stretch_k.sqrt()).clamp(u.scale_clamp[0], u.scale_clamp[1]);
        let scale_blend = (u.dt * 12.0).clamp(0.0, 1.0);
        let scale_new = scale.lerp(Vec3::new(target_sx, target_syz, target_syz), scale_blend);

        let mut q_new = s.rotation();
        if speed > 1e-4 && stretch_factor > 0.0 {
            let mut q_target = shortest_arc_quat_from_x_cpu(vel_new / speed);
            if q_new.dot(q_target) < 0.0 {
                q_target = -q_target;
            }
            let rot_blend = (speed * stretch_factor * 0.5).clamp(0.0, 0.85);
            q_new = Quat::from_xyzw(
                q_new.x + (q_target.x - q_new.x) * rot_blend,
                q_new.y + (q_target.y - q_new.y) * rot_blend,
                q_new.z + (q_target.z - q_new.z) * rot_blend,
                q_new.w + (q_target.w - q_new.w) * rot_blend,
            )
            .normalize();
        }

        s.pos_age = [pos_new.x, pos_new.y, pos_new.z, age + u.dt];
        s.vel_damping = [vel_new.x, vel_new.y, vel_new.z, damping];
        s.scale_opacity = [scale_new.x, scale_new.y, scale_new.z, s.scale_opacity[3]];
        s.rot_color_mat[0] = pack_snorm2x16(q_new.x, q_new.y);
        s.rot_color_mat[1] = pack_snorm2x16(q_new.z, q_new.w);
    }
}

/// CPU reference EWA projection mirroring `cs_project_splats`.
#[must_use]
pub fn project_causal_splats_cpu(
    splats: &[CausalGaussianSplat],
    cam: &SplatCameraUniforms,
) -> Vec<ProjectedCausalSplat> {
    let view = Mat4::from_cols_array_2d(&cam.view);
    let proj = Mat4::from_cols_array_2d(&cam.proj);
    let w_view = Mat3::from_cols(
        view.x_axis.truncate(),
        view.y_axis.truncate(),
        view.z_axis.truncate(),
    );
    let wf = cam.width as f32;
    let hf = cam.height as f32;
    let tiles_x = cam.width.div_ceil(CAUSAL_SPLAT_TILE_DIM);
    let tiles_y = cam.height.div_ceil(CAUSAL_SPLAT_TILE_DIM);

    let mut out = Vec::with_capacity(splats.len());
    for s in splats {
        let pos = s.position();
        let p_view = view * Vec4::new(pos.x, pos.y, pos.z, 1.0);
        let tz = -p_view.z;
        if tz <= cam.near || tz >= cam.far || s.opacity() <= 1e-4 {
            out.push(ProjectedCausalSplat::default());
            continue;
        }
        let clip = proj * p_view;
        if clip.w <= 1e-6 {
            out.push(ProjectedCausalSplat::default());
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        let screen_x = (ndc.x * 0.5 + 0.5) * wf;
        let screen_y = (1.0 - (ndc.y * 0.5 + 0.5)) * hf;

        let rot_m = Mat3::from_quat(s.rotation());
        let sc = s.scale();
        let m_world = Mat3::from_cols(rot_m.x_axis * sc.x, rot_m.y_axis * sc.y, rot_m.z_axis * sc.z);
        let t_mat = w_view * m_world;

        let inv_z = 1.0 / tz;
        let inv_z2 = inv_z * inv_z;
        let lim_x = 1.3 * (0.5 * wf / cam.focal_x.max(1.0));
        let lim_y = 1.3 * (0.5 * hf / cam.focal_y.max(1.0));
        let tx = (p_view.x * inv_z).clamp(-lim_x, lim_x) * tz;
        let ty = (p_view.y * inv_z).clamp(-lim_y, lim_y) * tz;

        let j0 = Vec3::new(cam.focal_x * inv_z, 0.0, cam.focal_x * tx * inv_z2);
        let j1 = Vec3::new(0.0, -cam.focal_y * inv_z, -cam.focal_y * ty * inv_z2);

        let u0 = Vec3::new(t_mat.x_axis.dot(j0), t_mat.y_axis.dot(j0), t_mat.z_axis.dot(j0));
        let u1 = Vec3::new(t_mat.x_axis.dot(j1), t_mat.y_axis.dot(j1), t_mat.z_axis.dot(j1));

        let cov_a = u0.dot(u0) + 0.3;
        let cov_b = u0.dot(u1);
        let cov_c = u1.dot(u1) + 0.3;
        let det = cov_a * cov_c - cov_b * cov_b;
        if det <= 1e-6 {
            out.push(ProjectedCausalSplat::default());
            continue;
        }

        let inv_det = 1.0 / det;
        let conic = [cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det];
        let mid = 0.5 * (cov_a + cov_c);
        let disc = (mid * mid - det).max(0.1).sqrt();
        let radius = (3.0 * (mid + disc).max(0.0).sqrt()).ceil().clamp(1.0, 64.0);

        if screen_x + radius < 0.0
            || screen_x - radius >= wf
            || screen_y + radius < 0.0
            || screen_y - radius >= hf
        {
            out.push(ProjectedCausalSplat::default());
            continue;
        }

        let min_tx = ((screen_x - radius) / 8.0)
            .floor()
            .clamp(0.0, (tiles_x - 1) as f32) as u32;
        let min_ty = ((screen_y - radius) / 8.0)
            .floor()
            .clamp(0.0, (tiles_y - 1) as f32) as u32;
        let max_tx = ((screen_x + radius) / 8.0)
            .floor()
            .clamp(0.0, (tiles_x - 1) as f32) as u32;
        let max_ty = ((screen_y + radius) / 8.0)
            .floor()
            .clamp(0.0, (tiles_y - 1) as f32) as u32;
        let rgb = s.color_rgb();

        out.push(ProjectedCausalSplat {
            screen_pos_depth_radius: [screen_x, screen_y, tz, radius],
            conic_opacity: [conic[0], conic[1], conic[2], s.opacity()],
            color_valid: [rgb[0], rgb[1], rgb[2], 1.0],
            tile_bounds: [min_tx, min_ty, max_tx, max_ty],
        });
    }
    out
}

/// CPU reference front-to-back EWA rasterizer mirroring `cs_raster_splats`.
#[must_use]
pub fn raster_causal_splats_cpu(
    projected: &[ProjectedCausalSplat],
    width: u32,
    height: u32,
) -> Vec<[f32; 4]> {
    let mut order: Vec<(u32, usize)> = projected
        .iter()
        .enumerate()
        .filter(|(_, p)| p.color_valid[3] > 0.5)
        .map(|(i, p)| (p.screen_pos_depth_radius[2].to_bits(), i))
        .collect();
    order.sort_unstable();

    let w = width as usize;
    let h = height as usize;
    let mut hdr = vec![[0.0_f32, 0.0, 0.0, 1.0]; w * h];

    for &(_, idx) in &order {
        let sp = &projected[idx];
        let cx = sp.screen_pos_depth_radius[0];
        let cy = sp.screen_pos_depth_radius[1];
        let r = sp.screen_pos_depth_radius[3];
        let min_x = (cx - r).floor().max(0.0) as usize;
        let max_x = (cx + r).ceil().min((width - 1) as f32) as usize;
        let min_y = (cy - r).floor().max(0.0) as usize;
        let max_y = (cy + r).ceil().min((height - 1) as f32) as usize;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let pixel = &mut hdr[py * w + px];
                if pixel[3] < 1e-4 {
                    continue;
                }
                let dx = (px as f32 + 0.5) - cx;
                let dy = (py as f32 + 0.5) - cy;
                let power = -0.5 * (sp.conic_opacity[0] * dx * dx + sp.conic_opacity[2] * dy * dy)
                    - sp.conic_opacity[1] * dx * dy;
                if power > 0.0 || power < -12.0 {
                    continue;
                }
                let alpha = (sp.conic_opacity[3] * power.exp()).min(0.99);
                if alpha >= 1.0 / 255.0 {
                    let t = pixel[3];
                    pixel[0] += t * alpha * sp.color_valid[0];
                    pixel[1] += t * alpha * sp.color_valid[1];
                    pixel[2] += t * alpha * sp.color_valid[2];
                    pixel[3] = (t * (1.0 - alpha)).clamp(0.0, 1.0);
                }
            }
        }
    }
    hdr
}

// ============================================================================
// 5. Live Hardware `wgpu 30` Compute & HDR Rasterization Pipeline
// ============================================================================

/// Compiled `wgpu 30` compute pipelines for 4D Gaussian Causal Field Splats.
#[derive(Debug)]
pub struct CausalGaussianSplatPipeline {
    advect_bgl: wgpu::BindGroupLayout,
    project_bgl: wgpu::BindGroupLayout,
    sort_bgl: wgpu::BindGroupLayout,
    raster_bgl: wgpu::BindGroupLayout,
    pipe_advect: wgpu::ComputePipeline,
    pipe_project: wgpu::ComputePipeline,
    pipe_sort: wgpu::ComputePipeline,
    pipe_raster: wgpu::ComputePipeline,
}

impl CausalGaussianSplatPipeline {
    /// Compile the WGSL shader module and all four compute pipelines on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("causal_gaussian_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CAUSAL_GAUSSIAN_SPLATS_WGSL.into()),
        });

        let advect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("causal_splats_advect_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
            ],
        });

        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("causal_splats_project_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });

        let sort_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("causal_splats_sort_bgl"),
            entries: &[bgl_uniform(0, true), bgl_storage(1, false)],
        });

        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("causal_splats_raster_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let make_pipe = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_advect = make_pipe("cs_advect_causal_splats", "cs_advect_causal_splats", &advect_bgl);
        let pipe_project = make_pipe("cs_project_splats", "cs_project_splats", &project_bgl);
        let pipe_sort = make_pipe("cs_bitonic_sort_splats", "cs_bitonic_sort_splats", &sort_bgl);
        let pipe_raster = make_pipe("cs_raster_splats", "cs_raster_splats", &raster_bgl);

        Self {
            advect_bgl,
            project_bgl,
            sort_bgl,
            raster_bgl,
            pipe_advect,
            pipe_project,
            pipe_sort,
            pipe_raster,
        }
    }

    /// Execute one full GPU frame: causal field advection (`steps` substeps), screen-space EWA
    /// projection, GPU bitonic depth sort, and tiled `Rgba16Float` HDR rasterization.
    pub fn execute_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[CausalGaussianSplat],
        anchors: &[CausalSplatAnchor],
        field_uniforms: &CausalFieldUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> Result<CausalSplatFrameOutput, RenderHardwareError> {
        let splat_count = splats.len() as u32;
        if splat_count == 0 {
            return Err(RenderHardwareError::Execution(
                "causal splat slice must not be empty".to_string(),
            ));
        }
        if anchors.len() < splats.len() {
            return Err(RenderHardwareError::Execution(format!(
                "anchor count ({}) must be >= splat count ({})",
                anchors.len(),
                splats.len()
            )));
        }

        let width = width.max(1);
        let height = height.max(1);
        let mut field_u = *field_uniforms;
        field_u.splat_count = splat_count;

        let cam_u = SplatCameraUniforms::from_camera(camera, width, height, splat_count);
        let padded_count = cam_u.padded_count;

        // Upload buffers
        let field_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_field_u"),
            contents: bytemuck::bytes_of(&field_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_cam_u"),
            contents: bytemuck::bytes_of(&cam_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let splats_byte_len = std::mem::size_of_val(splats);
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_ssbo"),
            contents: bytemuck::cast_slice(splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_anchors"),
            contents: bytemuck::cast_slice(&anchors[..splats.len()]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_projected"),
            size: (splat_count as u64) * (std::mem::size_of::<ProjectedCausalSplat>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let depth_keys_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_depth_keys"),
            size: (padded_count as u64) * (std::mem::size_of::<SplatDepthKey>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_counter_init = [0u32; 4];
        let vis_counter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_vis_counter"),
            contents: bytemuck::cast_slice(&vis_counter_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        // Precompute bitonic sort step dynamic uniform buffer
        let mut sort_steps = Vec::new();
        let mut k = 2u32;
        while k <= padded_count {
            let mut j = k >> 1;
            while j > 0 {
                sort_steps.push(BitonicSortParams {
                    k,
                    j,
                    padded_count,
                    _pad: 0,
                });
                j >>= 1;
            }
            k <<= 1;
        }
        let sort_buf_len = (sort_steps.len().max(1)) * SORT_STEP_STRIDE_BYTES;
        let mut sort_bytes = vec![0u8; sort_buf_len];
        for (i, step) in sort_steps.iter().enumerate() {
            let offset = i * SORT_STEP_STRIDE_BYTES;
            let raw = bytemuck::bytes_of(step);
            sort_bytes[offset..offset + raw.len()].copy_from_slice(raw);
        }
        let sort_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_sort_params"),
            contents: &sort_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Rgba16Float HDR output texture
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("causal_splats_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Bind groups
        let advect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("causal_splats_advect_bg"),
            layout: &self.advect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: field_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: anchor_buf.as_entire_binding(),
                },
            ],
        });

        let project_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("causal_splats_project_bg"),
            layout: &self.project_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: depth_keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: vis_counter_buf.as_entire_binding(),
                },
            ],
        });

        let sort_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("causal_splats_sort_bg"),
            layout: &self.sort_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &sort_params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<BitonicSortParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: depth_keys_buf.as_entire_binding(),
                },
            ],
        });

        let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("causal_splats_raster_bg"),
            layout: &self.raster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: depth_keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
            ],
        });

        // Readback staging buffers
        let splat_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_readback"),
            size: splats_byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_vis_readback"),
            size: std::mem::size_of_val(&vis_counter_init) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bytes_per_pixel = 8u32; // Rgba16Float = 4 * 2 bytes
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let hdr_staging_bytes = (padded_row as usize) * (height as usize);
        let hdr_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_hdr_readback"),
            size: hdr_staging_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Encode compute passes
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("causal_splats_encoder"),
        });

        let wg_advect = splat_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_advect_causal_splats"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_advect);
            pass.set_bind_group(0, &advect_bg, &[]);
            pass.dispatch_workgroups(wg_advect, 1, 1);
        }

        let wg_padded = padded_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_project_splats"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, &project_bg, &[]);
            pass.dispatch_workgroups(wg_padded, 1, 1);
        }

        for step_idx in 0..sort_steps.len() {
            let dyn_offset = (step_idx * SORT_STEP_STRIDE_BYTES) as u32;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_bitonic_sort_splats"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_sort);
            pass.set_bind_group(0, &sort_bg, &[dyn_offset]);
            pass.dispatch_workgroups(wg_padded, 1, 1);
        }

        let wg_tiles_x = width.div_ceil(CAUSAL_SPLAT_TILE_DIM);
        let wg_tiles_y = height.div_ceil(CAUSAL_SPLAT_TILE_DIM);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_raster_splats"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_raster);
            pass.set_bind_group(0, &raster_bg, &[]);
            pass.dispatch_workgroups(wg_tiles_x, wg_tiles_y, 1);
        }

        // Copy outputs to staging buffers
        encoder.copy_buffer_to_buffer(&splat_buf, 0, &splat_staging, 0, splats_byte_len as u64);
        encoder.copy_buffer_to_buffer(
            &vis_counter_buf,
            0,
            &vis_staging,
            0,
            std::mem::size_of_val(&vis_counter_init) as u64,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &hdr_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let gpu_start = Instant::now();
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let total_gpu_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        // Read back advected splats, visibility count, and Rgba16Float HDR pixels
        let splat_bytes = readback_buffer(device, &splat_staging, splats_byte_len)?;
        let advected_splats: Vec<CausalGaussianSplat> = bytemuck::cast_slice(&splat_bytes).to_vec();

        let vis_bytes = readback_buffer(device, &vis_staging, std::mem::size_of_val(&vis_counter_init))?;
        let vis_words: &[u32] = bytemuck::cast_slice(&vis_bytes);
        let visible_splats = vis_words[0];

        let hdr_raw = readback_buffer(device, &hdr_staging, hdr_staging_bytes)?;
        let mut hdr_rgba = Vec::with_capacity((width as usize) * (height as usize));
        let mut total_hdr_energy = 0.0_f64;
        let mut min_transmittance = f32::INFINITY;
        let mut max_transmittance = f32::NEG_INFINITY;

        for y in 0..(height as usize) {
            let row_base = y * (padded_row as usize);
            for x in 0..(width as usize) {
                let off = row_base + x * 8;
                let r = f16_to_f32(u16::from_le_bytes([hdr_raw[off], hdr_raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([hdr_raw[off + 2], hdr_raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([hdr_raw[off + 4], hdr_raw[off + 5]]));
                let t = f16_to_f32(u16::from_le_bytes([hdr_raw[off + 6], hdr_raw[off + 7]]));
                total_hdr_energy += (r as f64) + (g as f64) + (b as f64);
                min_transmittance = min_transmittance.min(t);
                max_transmittance = max_transmittance.max(t);
                hdr_rgba.push([r, g, b, t]);
            }
        }

        Ok(CausalSplatFrameOutput {
            advected_splats,
            hdr_rgba,
            width,
            height,
            visible_splats,
            total_gpu_ms,
            total_hdr_energy,
            min_transmittance,
            max_transmittance,
        })
    }
}

fn bgl_uniform(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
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

fn readback_buffer(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|e| RenderHardwareError::Execution(format!("readback channel error: {e}")))?
        .map_err(RenderHardwareError::BufferMap)?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("buffer map range error: {e}")))?;
    let out = mapped[..byte_len].to_vec();
    drop(mapped);
    staging.unmap();
    Ok(out)
}

// ============================================================================
// 6. Unit Tests & Live Metal `wgpu 30` Parity + Benchmark Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    fn make_causal_splat_scene(count: usize) -> (Vec<CausalGaussianSplat>, Vec<CausalSplatAnchor>) {
        let mut splats = Vec::with_capacity(count);
        let mut anchors = Vec::with_capacity(count);

        for i in 0..count {
            // Deterministic golden-ratio spiral distribution in front of camera (z in [-10, -2])
            let t = i as f32;
            let frac = t / (count.max(1) as f32);
            let angle = t * 2.399_963_2;
            let radius = 0.4 + 4.5 * frac.sqrt();
            let x = angle.cos() * radius;
            let y = 0.2 + 3.2 * ((i * 37) % 100) as f32 / 100.0;
            let z = -2.2 - 7.5 * ((i * 53) % 100) as f32 / 100.0;
            let pos = Vec3::new(x, y, z);

            let mat = match i % 5 {
                0 => CausalMaterialKind::Foliage,
                1 => CausalMaterialKind::Snow,
                2 => CausalMaterialKind::WaterMist,
                3 => CausalMaterialKind::Smoke,
                _ => CausalMaterialKind::Debris,
            };

            let (color, opacity, scale, compliance, anchor) = match mat {
                CausalMaterialKind::Foliage => (
                    [0.25, 0.95, 0.30],
                    0.85,
                    Vec3::new(0.14, 0.08, 0.08),
                    0.9,
                    CausalSplatAnchor::anchored(pos, 18.0),
                ),
                CausalMaterialKind::Snow => (
                    [1.25, 1.30, 1.40],
                    0.75,
                    Vec3::new(0.07, 0.07, 0.07),
                    0.95,
                    CausalSplatAnchor::free(),
                ),
                CausalMaterialKind::WaterMist => (
                    [0.55, 0.95, 1.35],
                    0.55,
                    Vec3::new(0.18, 0.14, 0.14),
                    1.0,
                    CausalSplatAnchor::free(),
                ),
                CausalMaterialKind::Smoke => (
                    [0.85, 0.78, 0.72],
                    0.45,
                    Vec3::new(0.22, 0.22, 0.22),
                    0.85,
                    CausalSplatAnchor::free(),
                ),
                CausalMaterialKind::Debris => (
                    [1.60, 0.65, 0.20],
                    0.92,
                    Vec3::new(0.09, 0.06, 0.05),
                    0.8,
                    CausalSplatAnchor::free(),
                ),
            };

            let vel = Vec3::new(0.2 * (angle.sin()), 0.1, -0.15 * (angle.cos()));
            let rot = Quat::from_axis_angle(Vec3::Y, angle * 0.25);

            splats.push(CausalGaussianSplat::new(
                pos,
                vel,
                scale,
                rot,
                color,
                opacity,
                mat,
                compliance,
                1.2,
                0.0,
            ));
            anchors.push(anchor);
        }

        (splats, anchors)
    }

    #[test]
    fn splat_packing_size_and_roundtrip() {
        assert_eq!(std::mem::size_of::<CausalGaussianSplat>(), 64);
        assert_eq!(std::mem::size_of::<CausalFieldUniforms>(), 224);
        assert_eq!(std::mem::size_of::<SplatCameraUniforms>(), 160);
        assert_eq!(std::mem::size_of::<ProjectedCausalSplat>(), 64);

        let rot = Quat::from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 1.1);
        let splat = CausalGaussianSplat::new(
            Vec3::new(1.25, -2.5, 3.75),
            Vec3::new(4.0, 0.5, -1.5),
            Vec3::new(0.2, 0.1, 0.05),
            rot,
            [1.5, 0.75, 0.25],
            0.82,
            CausalMaterialKind::WaterMist,
            0.75,
            1.4,
            0.5,
        );

        assert!((splat.position() - Vec3::new(1.25, -2.5, 3.75)).length() < 1e-6);
        assert!((splat.velocity() - Vec3::new(4.0, 0.5, -1.5)).length() < 1e-6);
        assert!((splat.scale() - Vec3::new(0.2, 0.1, 0.05)).length() < 1e-6);
        assert!((splat.rotation().dot(rot).abs() - 1.0).abs() < 1e-4);
        let rgb = splat.color_rgb();
        assert!((rgb[0] - 1.5).abs() < 2e-3);
        assert!((rgb[1] - 0.75).abs() < 2e-3);
        assert!((rgb[2] - 0.25).abs() < 2e-3);
        assert_eq!(splat.material_kind(), CausalMaterialKind::WaterMist);
        assert!((splat.compliance() - 0.75).abs() < 0.01);
    }

    #[test]
    fn anchored_foliage_recovers_elastically_after_shockwave() {
        let rest = Vec3::new(1.0, 1.5, -4.0);
        let mut splats = vec![CausalGaussianSplat::new(
            rest,
            Vec3::ZERO,
            Vec3::new(0.15, 0.1, 0.1),
            Quat::IDENTITY,
            [0.2, 0.9, 0.3],
            0.85,
            CausalMaterialKind::Foliage,
            1.0,
            2.5,
            0.0,
        )];
        let anchors = vec![CausalSplatAnchor::anchored(rest, 35.0)];

        let mut field = CausalFieldUniforms {
            dt: 1.0 / 60.0,
            time: 0.0,
            splat_count: 1,
            shockwave_count: 1,
            wind_dir_gust: [0.0, 0.0, 0.0, 0.0],
            wind_vortex_center_omega: [0.0, 0.0, 0.0, 0.0],
            fluid_current_vel_level: [0.0, 0.0, 0.0, -10.0],
            gravity_stretch: [0.0, -9.81, 0.0, 0.25],
            ..CausalFieldUniforms::default()
        };
        field.shockwaves[0] = CausalShockwave::new(Vec3::new(0.0, 1.5, -4.0), 1.0, 140.0, 0.6, 0.0, 0.0);

        // Blast for 4 frames
        for _ in 0..4 {
            advect_causal_splats_cpu(&mut splats, &anchors, &field);
            field.time += field.dt;
        }
        let peak_disp = (splats[0].position() - rest).length();
        assert!(peak_disp > 0.1, "shockwave must displace foliage splat (got {peak_disp})");

        // Remove shockwave and let elastic anchor recover
        field.shockwave_count = 0;
        for _ in 0..120 {
            advect_causal_splats_cpu(&mut splats, &anchors, &field);
            field.time += field.dt;
        }
        let final_disp = (splats[0].position() - rest).length();
        assert!(
            final_disp < peak_disp * 0.15,
            "anchored foliage must recover elastically toward rest pose (peak={peak_disp:.4}, final={final_disp:.4})"
        );
    }

    #[test]
    fn live_metal_4096_causal_splats_advect_and_raster_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live 4D Gaussian Causal Splat test"
            );
            return;
        };

        const SPLAT_COUNT: usize = 4096;
        const WIDTH: u32 = 256;
        const HEIGHT: u32 = 144;

        let (initial_splats, anchors) = make_causal_splat_scene(SPLAT_COUNT);

        let mut field = CausalFieldUniforms {
            dt: 1.0 / 60.0,
            time: 0.42,
            splat_count: SPLAT_COUNT as u32,
            shockwave_count: 1,
            wind_dir_gust: [4.5, 0.35, -1.2, 0.55],
            wind_vortex_center_omega: [0.5, 1.5, -5.0, 6.0],
            fluid_current_vel_level: [1.5, -1.8, 3.2, 1.2],
            gravity_stretch: [0.0, -9.81, 0.0, 0.25],
            ..CausalFieldUniforms::default()
        };
        // Radial shockwave blasting outward from the center of the splat cloud
        field.shockwaves[0] = CausalShockwave::new(
            Vec3::new(0.0, 1.5, -5.5),
            0.8,
            85.0,
            1.4,
            12.0,
            0.05,
        );

        let mut camera = PerspectiveCamera3D::new(
            Vec3::new(0.0, 1.8, 1.5),
            60.0,
            (WIDTH as f32) / (HEIGHT as f32),
        );
        camera.look_at(Vec3::new(0.0, 1.5, -5.5), Vec3::Y);

        // 1. CPU reference advection
        let mut cpu_splats = initial_splats.clone();
        advect_causal_splats_cpu(&mut cpu_splats, &anchors, &field);

        // 2. Live Metal GPU pipeline (advect + EWA project + bitonic sort + tiled Rgba16Float raster)
        let pipeline = CausalGaussianSplatPipeline::new(device);

        // Warmup once so shader JIT / pipeline cache doesn't skew frame timing
        let _warmup = pipeline
            .execute_frame(
                device,
                queue,
                &initial_splats,
                &anchors,
                &field,
                &camera,
                WIDTH,
                HEIGHT,
            )
            .expect("live Metal warmup frame must succeed");

        let gpu = pipeline
            .execute_frame(
                device,
                queue,
                &initial_splats,
                &anchors,
                &field,
                &camera,
                WIDTH,
                HEIGHT,
            )
            .expect("live Metal 4D causal splat frame must succeed");

        // 3. Verify GPU <-> CPU advection parity (max_err < 1e-4)
        assert_eq!(gpu.advected_splats.len(), cpu_splats.len());
        let mut max_pos_err = 0.0_f32;
        let mut max_vel_err = 0.0_f32;
        let mut max_scale_err = 0.0_f32;
        let mut max_quat_err = 0.0_f32;

        for (g, c) in gpu.advected_splats.iter().zip(cpu_splats.iter()) {
            let pos_err = (g.position() - c.position()).abs().max_element();
            let vel_err = (g.velocity() - c.velocity()).abs().max_element();
            let scale_err = (g.scale() - c.scale()).abs().max_element();
            let quat_err = (1.0 - g.rotation().dot(c.rotation()).abs()).max(0.0);

            max_pos_err = max_pos_err.max(pos_err);
            max_vel_err = max_vel_err.max(vel_err);
            max_scale_err = max_scale_err.max(scale_err);
            max_quat_err = max_quat_err.max(quat_err);
        }
        let max_advect_err = max_pos_err.max(max_vel_err).max(max_scale_err);

        // 4. Verify rendered Rgba16Float HDR buffer invariants
        assert_eq!(gpu.hdr_rgba.len(), (WIDTH as usize) * (HEIGHT as usize));
        for (idx, px) in gpu.hdr_rgba.iter().enumerate() {
            for ch in 0..4 {
                assert!(
                    px[ch].is_finite(),
                    "HDR pixel {idx} channel {ch} must be finite, got {}",
                    px[ch]
                );
            }
            assert!(
                px[3] >= 0.0 && px[3] <= 1.0,
                "pixel {idx} transmittance T={} out of [0, 1]",
                px[3]
            );
        }

        // Spot-check CPU vs GPU HDR raster energy agreement
        let cam_u = SplatCameraUniforms::from_camera(&camera, WIDTH, HEIGHT, SPLAT_COUNT as u32);
        let cpu_proj = project_causal_splats_cpu(&cpu_splats, &cam_u);
        let cpu_hdr = raster_causal_splats_cpu(&cpu_proj, WIDTH, HEIGHT);
        let cpu_hdr_energy: f64 = cpu_hdr
            .iter()
            .map(|p| (p[0] as f64) + (p[1] as f64) + (p[2] as f64))
            .sum();
        let energy_rel_diff = ((gpu.total_hdr_energy - cpu_hdr_energy).abs())
            / cpu_hdr_energy.max(1e-6);

        println!(
            "[Metal GPU 4D Causal Splats] splats={} visible={} res={}x{} frame={:.3} ms | advect_max_err={:.2e} (pos={:.2e}, vel={:.2e}, scale={:.2e}, quat={:.2e}) | hdr_energy={:.2} (cpu={:.2}, rel_diff={:.4}%) | T=[{:.4}, {:.4}]",
            SPLAT_COUNT,
            gpu.visible_splats,
            WIDTH,
            HEIGHT,
            gpu.total_gpu_ms,
            max_advect_err,
            max_pos_err,
            max_vel_err,
            max_scale_err,
            max_quat_err,
            gpu.total_hdr_energy,
            cpu_hdr_energy,
            energy_rel_diff * 100.0,
            gpu.min_transmittance,
            gpu.max_transmittance,
        );

        assert!(
            max_advect_err < 1e-4,
            "GPU<->CPU advection max_err {max_advect_err:.3e} exceeded 1e-4"
        );
        assert!(
            gpu.visible_splats > SPLAT_COUNT as u32 / 2,
            "expected majority of 4096 splats visible, got {}",
            gpu.visible_splats
        );
        assert!(
            gpu.total_hdr_energy > 100.0,
            "rendered HDR energy must be significantly non-zero, got {}",
            gpu.total_hdr_energy
        );
        assert!(
            gpu.min_transmittance < 0.9,
            "front-to-back compositing should attenuate transmittance below 0.9, got min T={}",
            gpu.min_transmittance
        );
        assert!(
            energy_rel_diff < 0.02,
            "GPU vs CPU HDR energy relative diff {:.4}% exceeded 2%",
            energy_rel_diff * 100.0
        );
    }
}
