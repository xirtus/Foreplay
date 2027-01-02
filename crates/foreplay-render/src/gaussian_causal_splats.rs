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

use std::num::NonZeroU64;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{
    CausalClusterBinding16, ClusterProjectionDelta, ResponseCardGpu128,
};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::PerspectiveCamera3D;
use crate::arbor_nanite_gpu::CanopyGaussianSplat48;
use crate::rays_house::denoiser::DenoiserPixelInput;
use crate::rays_house::{
    DenoiserGuideAux, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS,
    INSTANCE_FLAG_MOVING_CASTER, RaysHouseSurface,
};
use crate::wgpu_backend::RenderHardwareError;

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
        let f32_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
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

/// Pack a unit quaternion using `KHR_spz` **10-10-10-2 smallest-3** encoding (`~0.08 deg` precision).
#[must_use]
pub fn pack_quat_spz_10_10_10_2(q: Quat) -> u32 {
    let qn = if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    let mut comps = [qn.x, qn.y, qn.z, qn.w];
    let mut largest_idx = 0usize;
    let mut max_abs = comps[0].abs();
    for (i, &c) in comps.iter().enumerate().skip(1) {
        if c.abs() > max_abs {
            max_abs = c.abs();
            largest_idx = i;
        }
    }
    if comps[largest_idx] < 0.0 {
        for c in &mut comps {
            *c = -*c;
        }
    }
    let mut small = [0.0_f32; 3];
    let mut cursor = 0usize;
    for (i, &c) in comps.iter().enumerate() {
        if i != largest_idx {
            small[cursor] = c;
            cursor += 1;
        }
    }
    let quant10 = |v: f32| -> u32 {
        let norm = (v * std::f32::consts::SQRT_2).clamp(-1.0, 1.0);
        ((norm * 511.0 + 511.0).round() as i32).clamp(0, 1022) as u32
    };
    quant10(small[0])
        | (quant10(small[1]) << 10)
        | (quant10(small[2]) << 20)
        | ((largest_idx as u32) << 30)
}

/// Unpack a unit quaternion from `KHR_spz` **10-10-10-2 smallest-3** encoding.
#[must_use]
pub fn unpack_quat_spz_10_10_10_2(packed: u32) -> Quat {
    const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let largest_idx = ((packed >> 30) & 3) as usize;
    let dequant10 = |bits: u32| -> f32 {
        let q = (bits & 0x3FF) as f32;
        ((q - 511.0) / 511.0) * SQRT1_2
    };
    let c0 = dequant10(packed);
    let c1 = dequant10(packed >> 10);
    let c2 = dequant10(packed >> 20);
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = (1.0 - rem_sq).max(0.0).sqrt();
    let small = [c0, c1, c2];
    let mut out = [0.0_f32; 4];
    let mut cursor = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        if i == largest_idx {
            *slot = largest;
        } else {
            *slot = small[cursor];
            cursor += 1;
        }
    }
    let q = Quat::from_xyzw(out[0], out[1], out[2], out[3]);
    if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Pack non-negative linear HDR RGB `[r, g, b]` into `R11G11B10` float bits (`32` bits).
#[must_use]
pub fn pack_rg11b10f(rgb: [f32; 3]) -> u32 {
    let r_h = u32::from(f32_to_f16(rgb[0].clamp(0.0, 65024.0)) & 0x7FFF);
    let g_h = u32::from(f32_to_f16(rgb[1].clamp(0.0, 65024.0)) & 0x7FFF);
    let b_h = u32::from(f32_to_f16(rgb[2].clamp(0.0, 65024.0)) & 0x7FFF);
    let r11 = (r_h >> 4) & 0x7FF;
    let g11 = (g_h >> 4) & 0x7FF;
    let b10 = (b_h >> 5) & 0x3FF;
    r11 | (g11 << 11) | (b10 << 22)
}

/// Unpack linear HDR RGB `[r, g, b]` from `R11G11B10` float bits.
#[must_use]
pub fn unpack_rg11b10f(packed: u32) -> [f32; 3] {
    let r11 = (packed & 0x7FF) as u16;
    let g11 = ((packed >> 11) & 0x7FF) as u16;
    let b10 = ((packed >> 22) & 0x3FF) as u16;
    [
        f16_to_f32(r11 << 4),
        f16_to_f32(g11 << 4),
        f16_to_f32(b10 << 5),
    ]
}

/// Pack a unit 3D normal into octahedral `snorm16x2` (`32` bits).
#[must_use]
pub fn pack_oct_normal_snorm16x2(normal: Vec3) -> u32 {
    let n = normal.normalize_or(Vec3::Y);
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut ox = n.x / l1.max(1e-6);
    let mut oy = n.y / l1.max(1e-6);
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    pack_snorm2x16(ox, oy)
}

/// Unpack a unit 3D normal from octahedral `snorm16x2`.
#[must_use]
pub fn unpack_oct_normal_snorm16x2(packed: u32) -> Vec3 {
    let [ox, oy] = unpack_snorm2x16(packed);
    let nz = 1.0 - ox.abs() - oy.abs();
    let (mut x, mut y) = (ox, oy);
    if nz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        x = (1.0 - oy.abs()) * sx;
        y = (1.0 - ox.abs()) * sy;
    }
    Vec3::new(x, y, nz).normalize_or(Vec3::Y)
}

/// Pack `[roughness, metallic, wetness, clearcoat]` in `[0, 1]` into `u8x4`.
#[must_use]
pub fn pack_pbr_u8x4(roughness: f32, metallic: f32, wetness: f32, clearcoat: f32) -> u32 {
    let q = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0).round() as u32 };
    q(roughness) | (q(metallic) << 8) | (q(wetness) << 16) | (q(clearcoat) << 24)
}

/// Unpack `[roughness, metallic, wetness, clearcoat]` from `u8x4`.
#[must_use]
pub fn unpack_pbr_u8x4(packed: u32) -> [f32; 4] {
    [
        (packed & 0xFF) as f32 / 255.0,
        ((packed >> 8) & 0xFF) as f32 / 255.0,
        ((packed >> 16) & 0xFF) as f32 / 255.0,
        ((packed >> 24) & 0xFF) as f32 / 255.0,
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

/// Compact `48 B` Relightable Causal 3DGS Splat (Moonshot CF-2).
///
/// Packs orientation with `KHR_spz` **10-10-10-2 smallest-3** quaternions (`~0.08 deg`
/// angular precision), `fp16` scale + opacity, `RG11B10` linear HDR albedo & emission,
/// octahedral `snorm16x2` normal, quantized PBR/wetness channels, and `O(clusters)`
/// [`CausalClusterBinding16`] index.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RelightableCausalSplat48 {
    /// World-space splat center `(x, y, z)` in meters (`12 B`).
    pub pos_xyz: [f32; 3],
    /// `KHR_spz` 10-10-10-2 smallest-3 unit quaternion (`4 B`).
    pub rot_spz_u32: u32,
    /// `fp16x2(sx, sy)` and `fp16x2(sz, opacity)` (`8 B`).
    pub scale_opacity_fp16: [u32; 2],
    /// `R11G11B10` linear HDR base albedo (`4 B`; optical wetness packed in `pbr_u8x4`).
    pub albedo_rg11b10_wet: u32,
    /// Octahedral surface normal packed as `snorm16x2` (`4 B`).
    pub normal_oct_snorm16x2: u32,
    /// Packed `u8x4(roughness, metallic, wetness, clearcoat)` (`4 B`).
    pub pbr_u8x4: u32,
    /// Index into `foreplay_core::causal_field::CausalClusterBinding16` table (`4 B`).
    pub cluster_binding_idx: u32,
    /// `R11G11B10` linear HDR combustion / emissive radiance (`4 B`).
    pub emissive_rg11b10: u32,
    /// Packed `flags_u16 | (lod_u8 << 16) | (material_kind_u8 << 24)` (`4 B`).
    pub flags_lod: u32,
}

/// 8-byte magic header for optional framed [`RelightableCausalSplat48`] binary streams.
pub const CAUSAL_SPLAT48_BIN_MAGIC: &[u8; 8] = b"FPCSPL48";

/// Current wire version for framed `FPCSPL48` binary streams.
pub const CAUSAL_SPLAT48_BIN_VERSION: u32 = 1;

/// Byte length of the framed `FPCSPL48` header (`magic: 8 B` + `version: u32 LE` + `count: u32 LE`).
pub const CAUSAL_SPLAT48_BIN_HEADER_LEN: usize = 16;

/// Errors returned when validating or decoding raw/framed [`RelightableCausalSplat48`] streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CausalSplatBinError {
    /// Input buffer or framed payload contains zero splat records.
    Empty,
    /// Raw payload length is not an exact multiple of 48 bytes.
    MisalignedLength(usize),
    /// Input slice address is not 4-byte aligned for zero-copy borrowing.
    UnalignedPointer,
    /// Framed header is truncated, malformed, or uses an unsupported version.
    BadHeader,
    /// Framed header record count disagrees with the payload byte length.
    CountMismatch { expected: usize, actual: usize },
    /// Splat at `index` contains a non-finite position, `f16` scale/opacity, or `RG11B10F` color value.
    NonFiniteSplat { index: usize },
}

impl std::fmt::Display for CausalSplatBinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("causal splat binary stream is empty"),
            Self::MisalignedLength(len) => {
                write!(f, "causal splat payload length {len} is not a multiple of 48 bytes")
            }
            Self::UnalignedPointer => {
                f.write_str("causal splat byte slice pointer is not 4-byte aligned")
            }
            Self::BadHeader => f.write_str("invalid or truncated FPCSPL48 header"),
            Self::CountMismatch { expected, actual } => {
                write!(f, "FPCSPL48 count mismatch: header={expected}, payload={actual}")
            }
            Self::NonFiniteSplat { index } => {
                write!(f, "non-finite position, scale, opacity, albedo, or emissive in causal splat {index}")
            }
        }
    }
}

impl std::error::Error for CausalSplatBinError {}

#[inline]
const fn f16_bits_are_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

#[inline]
const fn rg11b10_is_finite(w: u32) -> bool {
    (w & 0x7C0) != 0x7C0 && ((w >> 11) & 0x7C0) != 0x7C0 && ((w >> 22) & 0x3E0) != 0x3E0
}

#[inline]
fn validate_causal_splat_finite(
    splat: &RelightableCausalSplat48,
    index: usize,
) -> Result<(), CausalSplatBinError> {
    if !splat.pos_xyz[0].is_finite()
        || !splat.pos_xyz[1].is_finite()
        || !splat.pos_xyz[2].is_finite()
    {
        return Err(CausalSplatBinError::NonFiniteSplat { index });
    }
    for word in splat.scale_opacity_fp16 {
        let lo = (word & 0xFFFF) as u16;
        let hi = ((word >> 16) & 0xFFFF) as u16;
        if !f16_bits_are_finite(lo) || !f16_bits_are_finite(hi) {
            return Err(CausalSplatBinError::NonFiniteSplat { index });
        }
    }
    if !rg11b10_is_finite(splat.albedo_rg11b10_wet) || !rg11b10_is_finite(splat.emissive_rg11b10) {
        return Err(CausalSplatBinError::NonFiniteSplat { index });
    }
    Ok(())
}

const _: () = assert!(std::mem::size_of::<RelightableCausalSplat48>() == 48);
const _: () = assert!(std::mem::align_of::<RelightableCausalSplat48>() == 4);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, pos_xyz) == 0);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, rot_spz_u32) == 12);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, scale_opacity_fp16) == 16);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, albedo_rg11b10_wet) == 24);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, normal_oct_snorm16x2) == 28);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, pbr_u8x4) == 32);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, cluster_binding_idx) == 36);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, emissive_rg11b10) == 40);
const _: () = assert!(std::mem::offset_of!(RelightableCausalSplat48, flags_lod) == 44);

impl RelightableCausalSplat48 {
    /// Zero-copy borrow of a raw `N * 48 B` little-endian slice as `&[RelightableCausalSplat48]`.
    ///
    /// Returns [`CausalSplatBinError::UnalignedPointer`] if `bytes` is not 4-byte aligned, and
    /// rejects empty, misaligned-length, or non-finite (`pos_xyz`, `scale_opacity_fp16`,
    /// `albedo_rg11b10_wet`, `emissive_rg11b10`) streams.
    #[must_use = "handle potential alignment or non-finite validation errors"]
    pub fn slice_from_raw_bytes(bytes: &[u8]) -> Result<&[Self], CausalSplatBinError> {
        if bytes.is_empty() {
            return Err(CausalSplatBinError::Empty);
        }
        if !bytes.len().is_multiple_of(std::mem::size_of::<Self>()) {
            return Err(CausalSplatBinError::MisalignedLength(bytes.len()));
        }
        let splats = bytemuck::try_cast_slice::<u8, Self>(bytes)
            .map_err(|_| CausalSplatBinError::UnalignedPointer)?;
        for (index, splat) in splats.iter().enumerate() {
            validate_causal_splat_finite(splat, index)?;
        }
        Ok(splats)
    }

    fn decode_raw_payload(payload: &[u8]) -> Result<Vec<Self>, CausalSplatBinError> {
        match Self::slice_from_raw_bytes(payload) {
            Ok(slice) => Ok(slice.to_vec()),
            Err(CausalSplatBinError::UnalignedPointer) => {
                let stride = std::mem::size_of::<Self>();
                let mut out = Vec::with_capacity(payload.len() / stride);
                for (index, chunk) in payload.chunks_exact(stride).enumerate() {
                    let splat: Self = bytemuck::pod_read_unaligned(chunk);
                    validate_causal_splat_finite(&splat, index)?;
                    out.push(splat);
                }
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }

    /// Validate an optional `FPCSPL48` framed header and return the raw `N * 48 B` payload slice
    /// without allocating or copying.
    #[must_use = "handle potential header or length validation errors"]
    pub fn split_bin_payload(bytes: &[u8]) -> Result<&[u8], CausalSplatBinError> {
        if bytes.is_empty() {
            return Err(CausalSplatBinError::Empty);
        }
        if bytes.len() >= CAUSAL_SPLAT48_BIN_MAGIC.len()
            && &bytes[..CAUSAL_SPLAT48_BIN_MAGIC.len()] == CAUSAL_SPLAT48_BIN_MAGIC.as_slice()
        {
            if bytes.len() < CAUSAL_SPLAT48_BIN_HEADER_LEN {
                return Err(CausalSplatBinError::BadHeader);
            }
            let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            if version != CAUSAL_SPLAT48_BIN_VERSION {
                return Err(CausalSplatBinError::BadHeader);
            }
            let expected =
                u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
            let payload = &bytes[CAUSAL_SPLAT48_BIN_HEADER_LEN..];
            let stride = std::mem::size_of::<Self>();
            if !payload.len().is_multiple_of(stride) {
                return Err(CausalSplatBinError::MisalignedLength(payload.len()));
            }
            let actual = payload.len() / stride;
            if actual != expected {
                return Err(CausalSplatBinError::CountMismatch { expected, actual });
            }
            return Ok(payload);
        }
        if !bytes.len().is_multiple_of(std::mem::size_of::<Self>()) {
            return Err(CausalSplatBinError::MisalignedLength(bytes.len()));
        }
        Ok(bytes)
    }

    /// Decode either a raw `N * 48 B` LE stream (matching `causal_splats48.bin` from
    /// `raysgauss export-fp`) or a framed `FPCSPL48` stream (`magic + version=1 + count + payload`).
    ///
    /// Unaligned input slices are copied safely into an aligned `Vec` using `pod_read_unaligned`.
    #[must_use = "handle potential header, alignment, or non-finite validation errors"]
    pub fn from_bin_bytes(bytes: &[u8]) -> Result<Vec<Self>, CausalSplatBinError> {
        Self::decode_raw_payload(Self::split_bin_payload(bytes)?)
    }

    /// Zero-copy view of `splats` as raw little-endian bytes (`N * 48 B`).
    #[must_use]
    pub fn to_raw_bytes(splats: &[Self]) -> &[u8] {
        bytemuck::cast_slice(splats)
    }

    /// Encode `splats` with the 16-byte `FPCSPL48` framed header (`magic + version=1 + count`).
    ///
    /// # Panics
    /// Panics if `splats.len() > u32::MAX as usize`.
    #[must_use]
    pub fn to_framed_bin_bytes(splats: &[Self]) -> Vec<u8> {
        let raw = Self::to_raw_bytes(splats);
        let count = u32::try_from(splats.len())
            .expect("RelightableCausalSplat48 count exceeds u32 header capacity");
        let mut out = Vec::with_capacity(CAUSAL_SPLAT48_BIN_HEADER_LEN + raw.len());
        out.extend_from_slice(CAUSAL_SPLAT48_BIN_MAGIC);
        out.extend_from_slice(&CAUSAL_SPLAT48_BIN_VERSION.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(raw);
        out
    }

    /// Construct a `48 B` [`RelightableCausalSplat48`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: Vec3,
        rotation: Quat,
        scale: Vec3,
        opacity: f32,
        albedo_rgb: [f32; 3],
        normal: Vec3,
        roughness: f32,
        metallic: f32,
        wetness: f32,
        clearcoat: f32,
        cluster_binding_idx: u32,
        emissive_rgb: [f32; 3],
        flags: u16,
        lod: u8,
        material: CausalMaterialKind,
    ) -> Self {
        Self {
            pos_xyz: position.to_array(),
            rot_spz_u32: pack_quat_spz_10_10_10_2(rotation),
            scale_opacity_fp16: [
                pack_f16x2(scale.x.max(1e-4), scale.y.max(1e-4)),
                pack_f16x2(scale.z.max(1e-4), opacity.clamp(0.0, 1.0)),
            ],
            albedo_rg11b10_wet: pack_rg11b10f(albedo_rgb),
            normal_oct_snorm16x2: pack_oct_normal_snorm16x2(normal),
            pbr_u8x4: pack_pbr_u8x4(roughness, metallic, wetness, clearcoat),
            cluster_binding_idx,
            emissive_rg11b10: pack_rg11b10f(emissive_rgb),
            flags_lod: u32::from(flags)
                | (u32::from(lod) << 16)
                | (u32::from(material as u8) << 24),
        }
    }

    /// Upgrade an existing `64 B` [`CausalGaussianSplat`] into a `48 B` relightable splat.
    #[must_use]
    pub fn from_causal_splat(
        s: &CausalGaussianSplat,
        normal: Vec3,
        roughness: f32,
        metallic: f32,
        cluster_binding_idx: u32,
    ) -> Self {
        Self::new(
            s.position(),
            s.rotation(),
            s.scale(),
            s.opacity(),
            s.color_rgb(),
            normal,
            roughness,
            metallic,
            0.0,
            0.0,
            cluster_binding_idx,
            [0.0, 0.0, 0.0],
            0,
            0,
            s.material_kind(),
        )
    }

    #[inline]
    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::from_array(self.pos_xyz)
    }

    #[inline]
    #[must_use]
    pub fn rotation(&self) -> Quat {
        unpack_quat_spz_10_10_10_2(self.rot_spz_u32)
    }

    #[inline]
    #[must_use]
    pub fn scale(&self) -> Vec3 {
        let [sx, sy] = unpack_f16x2(self.scale_opacity_fp16[0]);
        let [sz, _] = unpack_f16x2(self.scale_opacity_fp16[1]);
        Vec3::new(sx, sy, sz)
    }

    #[inline]
    #[must_use]
    pub fn opacity(&self) -> f32 {
        unpack_f16x2(self.scale_opacity_fp16[1])[1]
    }

    #[inline]
    #[must_use]
    pub fn albedo_rgb(&self) -> [f32; 3] {
        unpack_rg11b10f(self.albedo_rg11b10_wet)
    }

    #[inline]
    #[must_use]
    pub fn normal(&self) -> Vec3 {
        unpack_oct_normal_snorm16x2(self.normal_oct_snorm16x2)
    }

    /// Returns `[roughness, metallic, wetness, clearcoat]`.
    #[inline]
    #[must_use]
    pub fn pbr_params(&self) -> [f32; 4] {
        unpack_pbr_u8x4(self.pbr_u8x4)
    }

    #[inline]
    #[must_use]
    pub fn emissive_rgb(&self) -> [f32; 3] {
        unpack_rg11b10f(self.emissive_rg11b10)
    }

    #[inline]
    #[must_use]
    pub const fn material_kind(&self) -> CausalMaterialKind {
        CausalMaterialKind::from_u8(((self.flags_lod >> 24) & 0xFF) as u8)
    }

    /// Project into a canonical `64 B` [`RaysHouseSurface`] compatible with `Haar-NRC`,
    /// `WavefrontReSTIR`, and `ForeplayDenoiser`.
    #[must_use]
    pub fn to_rays_house_surface(
        &self,
        view_depth: f32,
        motion_px: [f32; 2],
        instance_id: u32,
    ) -> RaysHouseSurface {
        let n = self.normal();
        let [rough, metal, wet, _clearcoat] = self.pbr_params();
        let alb = self.albedo_rgb();
        let darken = (1.0 - 0.42 * wet).clamp(0.25, 1.0);
        let eff_rough = (rough * (1.0 - 0.65 * wet)).clamp(0.02, 1.0);
        RaysHouseSurface {
            pos_depth: [
                self.pos_xyz[0],
                self.pos_xyz[1],
                self.pos_xyz[2],
                view_depth,
            ],
            normal_roughness: [n.x, n.y, n.z, eff_rough],
            albedo_metallic: [alb[0] * darken, alb[1] * darken, alb[2] * darken, metal],
            motion_flags_id: [
                motion_px[0],
                motion_px[1],
                (self.flags_lod & 0xFFFF) as f32,
                instance_id as f32,
            ],
        }
    }
}

/// Packed `(tile_id << 14) | log_depth_u14` sort key for 4-pass 8-bit GPU LSD radix sort (`8 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TileSplatSortKey {
    /// Upper 18 bits: `tile_id`, lower 14 bits: monotonic log-depth in `[0, 16383]`.
    pub sort_key: u32,
    /// Source splat index in `projected_splats`.
    pub splat_index: u32,
}

const _: () = assert!(std::mem::size_of::<TileSplatSortKey>() == 8);

/// GPU metadata populated by `cs_build_pair_indirect` to drive zero-readback indirect LSD radix sort.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RadixDispatchMeta {
    pub total_pairs: u32,
    pub num_wgs: u32,
    pub hist_scan_count: u32,
    pub max_pairs: u32,
}

const _: () = assert!(std::mem::size_of::<RadixDispatchMeta>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct RadixScanUniforms {
    count: u32,
    use_meta_hist: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct RadixBuildUniforms {
    splat_count: u32,
    max_pairs: u32,
    tiles_x: u32,
    tiles_y: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct RadixPassUniforms {
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// PBR + `Haar-NRC` indirect lighting parameters for [`RelightableCausalSplat48`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatRelightUniforms {
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, sun_intensity]`
    pub sun_dir_intensity: [f32; 4],
    /// `[sun_r, sun_g, sun_b, ambient_sky_intensity]`
    pub sun_color_ambient: [f32; 4],
    /// `[haar_nrc_r, haar_nrc_g, haar_nrc_b, haar_nrc_weight]`
    pub haar_nrc_indirect: [f32; 4],
    /// `[camera_x, camera_y, camera_z, splat_count_f32]`
    pub camera_pos_count: [f32; 4],
}

impl Default for SplatRelightUniforms {
    fn default() -> Self {
        Self {
            sun_dir_intensity: [0.48, 0.78, 0.40, 3.2],
            sun_color_ambient: [1.0, 0.95, 0.88, 0.35],
            haar_nrc_indirect: [0.22, 0.28, 0.36, 1.0],
            camera_pos_count: [0.0, 1.8, 1.5, 0.0],
        }
    }
}

const _: () = assert!(std::mem::size_of::<SplatRelightUniforms>() == 64);

/// Complete output & telemetry receipt from [`RelightableCausalSplatPipeline`].
#[derive(Clone, Debug)]
pub struct RelightableSplatFrameOutput {
    pub advected_splats: Vec<RelightableCausalSplat48>,
    pub hdr_rgba: Vec<[f32; 4]>,
    pub width: u32,
    pub height: u32,
    pub visible_splats: u32,
    pub total_tile_pairs: u32,
    pub total_gpu_ms: f64,
    pub total_hdr_energy: f64,
    pub min_transmittance: f32,
    pub max_transmittance: f32,
}

/// Estimate tile-scan bandwidth bytes comparing brute-force `O(tiles * N)` vs binned LSD radix sort.
#[must_use]
pub fn estimate_tile_scan_bandwidth_bytes(
    splat_count: usize,
    width: u32,
    height: u32,
    avg_tiles_per_splat: f32,
) -> (usize, usize) {
    let tiles = width.div_ceil(CAUSAL_SPLAT_TILE_DIM) as usize
        * height.div_ceil(CAUSAL_SPLAT_TILE_DIM) as usize;
    // Brute-force scans every ProjectedCausalSplat (64 B) + SplatDepthKey (8 B) across every tile workgroup.
    let brute_force_bytes = tiles * splat_count * 72;
    // Binned LSD radix sort touches ~avg_tiles_per_splat pairs * (emit 8 B + 4 passes*(read 8 B + write 8 B) + tile scan 64 B).
    let total_pairs = ((splat_count as f32) * avg_tiles_per_splat.max(1.0)).ceil() as usize;
    let binned_bytes = total_pairs * (8 + 4 * 16 + 64) + splat_count * 64;
    (brute_force_bytes, binned_bytes)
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

/// GPU 4-Pass 8-Bit Blelloch LSD Radix Sort + Tile-Prefix Binning + `VisPixel64`-Tested
/// Binned EWA Rasterizer (`arthurbrussee/brush` pattern, zero CPU readback in steady frames).
pub const SPLATS_LSD_RADIX_WGSL: &str = r#"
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

struct TileSplatSortKey {
    sort_key: u32,
    splat_index: u32,
};

struct RadixDispatchMeta {
    total_pairs: u32,
    num_wgs: u32,
    hist_scan_count: u32,
    max_pairs: u32,
};

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

struct RadixScanUniforms {
    count: u32,
    use_meta_hist: u32,
    _pad0: u32,
    _pad1: u32,
};

struct RadixBuildUniforms {
    splat_count: u32,
    max_pairs: u32,
    tiles_x: u32,
    tiles_y: u32,
};

struct RadixPassUniforms {
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// ---------------- 1. Tile Count ----------------
@group(0) @binding(0) var<uniform> count_cam_u: SplatCameraUniforms;
@group(0) @binding(1) var<storage, read> count_projected_ro: array<ProjectedCausalSplat>;
@group(0) @binding(2) var<storage, read_write> tile_counts_rw: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cs_count_splat_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx > count_cam_u.splat_count) {
        return;
    }
    if (idx == count_cam_u.splat_count) {
        tile_counts_rw[idx] = 0u;
        return;
    }
    let sp = count_projected_ro[idx];
    if (sp.color_valid.w <= 0.5) {
        tile_counts_rw[idx] = 0u;
        return;
    }
    let nx = (sp.tile_bounds.z - sp.tile_bounds.x) + 1u;
    let ny = (sp.tile_bounds.w - sp.tile_bounds.y) + 1u;
    tile_counts_rw[idx] = nx * ny;
}

// ---------------- 2. Blelloch Exclusive Prefix Sum ----------------
@group(0) @binding(10) var<uniform> scan_u: RadixScanUniforms;
@group(0) @binding(11) var<storage, read_write> scan_data: array<u32>;
@group(0) @binding(12) var<storage, read_write> scan_sums: array<u32>;
@group(0) @binding(13) var<storage, read> scan_meta_ro: RadixDispatchMeta;

var<workgroup> scan_smem: array<u32, 512>;

fn blelloch_target_count() -> u32 {
    if (scan_u.use_meta_hist == 1u) {
        return scan_meta_ro.hist_scan_count;
    } else if (scan_u.use_meta_hist == 2u) {
        return (scan_meta_ro.hist_scan_count + 511u) / 512u;
    } else if (scan_u.use_meta_hist == 3u) {
        let lvl1 = (scan_meta_ro.hist_scan_count + 511u) / 512u;
        return (lvl1 + 511u) / 512u;
    }
    return scan_u.count;
}

@compute @workgroup_size(256, 1, 1)
fn cs_blelloch_scan_blocks(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let block_offset = wid.x * 512u;
    let ai = tid;
    let bi = tid + 256u;
    let n = blelloch_target_count();

    scan_smem[ai] = select(0u, scan_data[block_offset + ai], block_offset + ai < n);
    scan_smem[bi] = select(0u, scan_data[block_offset + bi], block_offset + bi < n);

    var offset = 1u;
    for (var d = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let idx_a = offset * (2u * tid + 1u) - 1u;
            let idx_b = offset * (2u * tid + 2u) - 1u;
            scan_smem[idx_b] = scan_smem[idx_b] + scan_smem[idx_a];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        scan_sums[wid.x] = scan_smem[511u];
        scan_smem[511u] = 0u;
    }

    for (var d = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let idx_a = offset * (2u * tid + 1u) - 1u;
            let idx_b = offset * (2u * tid + 2u) - 1u;
            let tmp = scan_smem[idx_a];
            scan_smem[idx_a] = scan_smem[idx_b];
            scan_smem[idx_b] = scan_smem[idx_b] + tmp;
        }
    }
    workgroupBarrier();

    if (block_offset + ai < n) {
        scan_data[block_offset + ai] = scan_smem[ai];
    }
    if (block_offset + bi < n) {
        scan_data[block_offset + bi] = scan_smem[bi];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_blelloch_add_offsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = blelloch_target_count();
    let block_offset = wid.x * 512u;
    let add_val = scan_sums[wid.x];
    let idx0 = block_offset + lid.x;
    let idx1 = block_offset + lid.x + 256u;
    if (idx0 < n) {
        scan_data[idx0] = scan_data[idx0] + add_val;
    }
    if (idx1 < n) {
        scan_data[idx1] = scan_data[idx1] + add_val;
    }
}

// ---------------- 3. Build Indirect Dispatch Arguments ----------------
@group(0) @binding(20) var<uniform> build_u: RadixBuildUniforms;
@group(0) @binding(21) var<storage, read> build_offsets_ro: array<u32>;
@group(0) @binding(22) var<storage, read_write> build_meta_rw: RadixDispatchMeta;
@group(0) @binding(23) var<storage, read_write> pair_indirect_rw: DispatchIndirectArgs;
@group(0) @binding(24) var<storage, read_write> emit_indirect_rw: DispatchIndirectArgs;
@group(0) @binding(25) var<storage, read_write> hist_scan_indirect_rw: DispatchIndirectArgs;
@group(0) @binding(26) var<storage, read_write> hist_sum_scan_indirect_rw: DispatchIndirectArgs;

@compute @workgroup_size(1, 1, 1)
fn cs_build_pair_indirect() {
    let raw_total = build_offsets_ro[build_u.splat_count];
    let total_pairs = min(raw_total, build_u.max_pairs);
    let num_wgs = select((total_pairs + 255u) / 256u, 0u, total_pairs == 0u);
    let hist_scan_count = 256u * num_wgs;
    let hist_blocks = select((hist_scan_count + 511u) / 512u, 0u, hist_scan_count == 0u);
    let hist_sum_blocks = select((hist_blocks + 511u) / 512u, 0u, hist_blocks == 0u);

    build_meta_rw = RadixDispatchMeta(total_pairs, num_wgs, hist_scan_count, build_u.max_pairs);
    pair_indirect_rw = DispatchIndirectArgs(num_wgs, 1u, 1u);
    let emit_wgs = select((build_u.splat_count + 63u) / 64u, 0u, total_pairs == 0u);
    emit_indirect_rw = DispatchIndirectArgs(emit_wgs, 1u, 1u);
    hist_scan_indirect_rw = DispatchIndirectArgs(hist_blocks, 1u, 1u);
    hist_sum_scan_indirect_rw = DispatchIndirectArgs(hist_sum_blocks, 1u, 1u);
}

// ---------------- 4. Emit Tile-Splat Pairs ----------------
@group(0) @binding(30) var<uniform> emit_cam_u: SplatCameraUniforms;
@group(0) @binding(31) var<storage, read> emit_projected_ro: array<ProjectedCausalSplat>;
@group(0) @binding(32) var<storage, read> emit_offsets_ro: array<u32>;
@group(0) @binding(33) var<storage, read> emit_meta_ro: RadixDispatchMeta;
@group(0) @binding(34) var<storage, read_write> emit_pairs_rw: array<TileSplatSortKey>;

@compute @workgroup_size(64, 1, 1)
fn cs_emit_tile_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= emit_cam_u.splat_count) {
        return;
    }
    let sp = emit_projected_ro[idx];
    if (sp.color_valid.w <= 0.5) {
        return;
    }
    let tz = sp.screen_pos_depth_radius.z;
    let near_z = max(emit_cam_u.near, 1e-4);
    let far_z = max(emit_cam_u.far, near_z + 1e-3);
    let log_norm = clamp(log2(max(tz / near_z, 1.0)) / log2(far_z / near_z), 0.0, 1.0);
    let depth_u14 = min(u32(log_norm * 16383.0 + 0.5), 16383u);
    let tiles_x = (emit_cam_u.width + 7u) / 8u;
    var cursor = emit_offsets_ro[idx];
    for (var ty = sp.tile_bounds.y; ty <= sp.tile_bounds.w; ty = ty + 1u) {
        for (var tx = sp.tile_bounds.x; tx <= sp.tile_bounds.z; tx = tx + 1u) {
            if (cursor < emit_meta_ro.max_pairs) {
                let tile_id = ty * tiles_x + tx;
                let sort_key = (tile_id << 14u) | depth_u14;
                emit_pairs_rw[cursor] = TileSplatSortKey(sort_key, idx);
                cursor = cursor + 1u;
            }
        }
    }
}

// ---------------- 5. 4-Pass 8-Bit LSD Radix Histogram & Scatter ----------------
@group(0) @binding(40) var<uniform> hist_pass_u: RadixPassUniforms;
@group(0) @binding(41) var<storage, read> hist_meta_ro: RadixDispatchMeta;
@group(0) @binding(42) var<storage, read> hist_keys_ro: array<TileSplatSortKey>;
@group(0) @binding(43) var<storage, read_write> hist_out_rw: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_radix_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    atomicStore(&local_hist[lid.x], 0u);
    workgroupBarrier();

    let idx = gid.x;
    if (idx < hist_meta_ro.total_pairs) {
        let digit = (hist_keys_ro[idx].sort_key >> hist_pass_u.shift) & 0xFFu;
        atomicAdd(&local_hist[digit], 1u);
    }
    workgroupBarrier();

    let num_wgs = hist_meta_ro.num_wgs;
    if (wid.x < num_wgs) {
        hist_out_rw[lid.x * num_wgs + wid.x] = atomicLoad(&local_hist[lid.x]);
    }
}

@group(0) @binding(50) var<uniform> scat_pass_u: RadixPassUniforms;
@group(0) @binding(51) var<storage, read> scat_meta_ro: RadixDispatchMeta;
@group(0) @binding(52) var<storage, read> scat_keys_ro: array<TileSplatSortKey>;
@group(0) @binding(53) var<storage, read> scat_hist_ro: array<u32>;
@group(0) @binding(54) var<storage, read_write> scat_keys_rw: array<TileSplatSortKey>;

var<workgroup> wg_digits: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_radix_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    let valid = idx < scat_meta_ro.total_pairs;
    var item = TileSplatSortKey(0u, 0u);
    var digit = 0xFFFFu;
    if (valid) {
        item = scat_keys_ro[idx];
        digit = (item.sort_key >> scat_pass_u.shift) & 0xFFu;
    }
    wg_digits[lid.x] = digit;
    workgroupBarrier();

    if (valid) {
        var local_rank = 0u;
        for (var j = 0u; j < lid.x; j = j + 1u) {
            if (wg_digits[j] == digit) {
                local_rank = local_rank + 1u;
            }
        }
        let global_base = scat_hist_ro[digit * scat_meta_ro.num_wgs + wid.x];
        if (global_base + local_rank < scat_meta_ro.max_pairs) {
            scat_keys_rw[global_base + local_rank] = item;
        }
    }
}

// ---------------- 6. Tile Range Detection ----------------
@group(0) @binding(60) var<uniform> range_build_u: RadixBuildUniforms;
@group(0) @binding(61) var<storage, read> range_meta_ro: RadixDispatchMeta;
@group(0) @binding(62) var<storage, read> range_pairs_ro: array<TileSplatSortKey>;
@group(0) @binding(63) var<storage, read_write> tile_ranges_rw: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cs_clear_tile_ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_words = range_build_u.tiles_x * range_build_u.tiles_y * 2u;
    if (gid.x < total_words) {
        tile_ranges_rw[gid.x] = 0u;
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_find_tile_ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = range_meta_ro.total_pairs;
    if (idx >= total) {
        return;
    }
    let tile = range_pairs_ro[idx].sort_key >> 14u;
    let num_tiles = range_build_u.tiles_x * range_build_u.tiles_y;
    if (tile >= num_tiles) {
        return;
    }
    if (idx == 0u) {
        tile_ranges_rw[tile * 2u] = 0u;
    } else {
        let prev_tile = range_pairs_ro[idx - 1u].sort_key >> 14u;
        if (tile != prev_tile) {
            if (prev_tile < num_tiles) {
                tile_ranges_rw[prev_tile * 2u + 1u] = idx;
            }
            tile_ranges_rw[tile * 2u] = idx;
        }
    }
    if (idx + 1u == total) {
        tile_ranges_rw[tile * 2u + 1u] = total;
    }
}

// ---------------- 7. Binned Tile-Prefix VisPixel64-Tested HDR Rasterizer ----------------
@group(0) @binding(70) var<uniform> bin_cam_u: SplatCameraUniforms;
@group(0) @binding(71) var<storage, read> bin_projected_ro: array<ProjectedCausalSplat>;
@group(0) @binding(72) var<storage, read> bin_pairs_ro: array<TileSplatSortKey>;
@group(0) @binding(73) var<storage, read> bin_tile_ranges_ro: array<u32>;
@group(0) @binding(74) var<storage, read> bin_visbuf_ro: array<vec2<u32>>;
@group(0) @binding(75) var bin_hdr_out_tex: texture_storage_2d<rgba16float, write>;

var<workgroup> binned_shared_splats: array<ProjectedCausalSplat, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_raster_binned_splats_visbuf(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let px = gid.x;
    let py = gid.y;
    let in_bounds = (px < bin_cam_u.width) && (py < bin_cam_u.height);
    let pix_pos = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    let tiles_x = (bin_cam_u.width + 7u) / 8u;
    let tile_id = wid.y * tiles_x + wid.x;
    let range_start = bin_tile_ranges_ro[tile_id * 2u];
    let range_end = bin_tile_ranges_ro[tile_id * 2u + 1u];

    var vis_ndc_depth = 1.0;
    if (in_bounds) {
        let pixel_count = bin_cam_u.width * bin_cam_u.height;
        if (arrayLength(&bin_visbuf_ro) >= pixel_count) {
            let vp = bin_visbuf_ro[py * bin_cam_u.width + px];
            let depth_u24 = (vp.y >> 8u) & 0x00FFFFFFu;
            if (depth_u24 < 0x00FFFFFFu) {
                vis_ndc_depth = f32(depth_u24) / 16777214.0;
            }
        }
    }

    var accum_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var transmittance = 1.0;

    var cursor = range_start;
    loop {
        if (cursor >= range_end) {
            break;
        }
        let batch_len = min(64u, range_end - cursor);
        if (lidx < batch_len) {
            let pair = bin_pairs_ro[cursor + lidx];
            binned_shared_splats[lidx] = bin_projected_ro[pair.splat_index];
        }
        workgroupBarrier();

        if (in_bounds && transmittance > 1e-4) {
            for (var k: u32 = 0u; k < batch_len; k = k + 1u) {
                let sp = binned_shared_splats[k];
                let tz = sp.screen_pos_depth_radius.z;
                let splat_ndc_z = (-bin_cam_u.proj[2].z * tz + bin_cam_u.proj[3].z) / max(tz, 1e-5);
                if (splat_ndc_z > vis_ndc_depth) {
                    continue;
                }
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
        cursor = cursor + 64u;
    }

    if (in_bounds) {
        let clamped_t = clamp(transmittance, 0.0, 1.0);
        textureStore(bin_hdr_out_tex, vec2<i32>(i32(px), i32(py)), vec4<f32>(accum_rgb, clamped_t));
    }
}
"#;

/// WGSL Relightable 48 B Causal Splat Advection, `ClusterProjectionDelta` `F`-Matrix
/// Push-Forward (`Sigma' = (F R S)(F R S)^T`), PBR + `Haar-NRC` Relighting (`relight_causal_splat_pbr`),
/// and `RaysHouseSurface` Export.
pub const SPLATS_RELIGHT_WGSL: &str = r#"
struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

struct CausalClusterBinding16 {
    cell_index: u32,
    ids_u16x2: u32,
    weight_stiffness_fp16: u32,
    local_offset_flags: u32,
};

struct ClusterProjectionDelta {
    f_col0_det_fp16: vec2<u32>,
    f_col1_frac_fp16: vec2<u32>,
    f_col2_strain_fp16: vec2<u32>,
    thermo_wet_char_rut_fp16: vec2<u32>,
};

struct ResponseCardGpu128 {
    expert_bias: vec4<f32>,
    mech_params: vec4<f32>,
    thermo_hydro: vec4<f32>,
    combustion: vec4<f32>,
    optical_wet: vec4<f32>,
    acoustic_modal: vec4<f32>,
    eco_flora: vec4<f32>,
    expert_temp_moist_mtx: vec4<f32>,
};

struct SplatRelightUniforms {
    sun_dir_intensity: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    haar_nrc_indirect: vec4<f32>,
    camera_pos_count: vec4<f32>,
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

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

fn unpack_rg11b10f(packed: u32) -> vec3<f32> {
    let r11 = (packed & 0x7FFu) << 4u;
    let g11 = ((packed >> 11u) & 0x7FFu) << 4u;
    let b10 = ((packed >> 22u) & 0x3FFu) << 5u;
    let rg = unpack2x16float(r11 | (g11 << 16u));
    let b = unpack2x16float(b10).x;
    return vec3<f32>(rg.x, rg.y, b);
}

fn pack_rg11b10f(rgb: vec3<f32>) -> u32 {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(65024.0));
    let r_f16 = pack2x16float(vec2<f32>(c.r, 0.0)) & 0x7FFFu;
    let g_f16 = pack2x16float(vec2<f32>(c.g, 0.0)) & 0x7FFFu;
    let b_f16 = pack2x16float(vec2<f32>(c.b, 0.0)) & 0x7FFFu;
    let r11 = (r_f16 >> 4u) & 0x7FFu;
    let g11 = (g_f16 >> 4u) & 0x7FFu;
    let b10 = (b_f16 >> 5u) & 0x3FFu;
    return r11 | (g11 << 11u) | (b10 << 22u);
}

fn unpack_quat_spz_10_10_10_2(packed: u32) -> vec4<f32> {
    let sqrt1_2 = 0.70710678;
    let largest_idx = (packed >> 30u) & 3u;
    let c0 = ((f32(packed & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c1 = ((f32((packed >> 10u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let c2 = ((f32((packed >> 20u) & 0x3FFu) - 511.0) / 511.0) * sqrt1_2;
    let rem_sq = c0 * c0 + c1 * c1 + c2 * c2;
    let largest = sqrt(max(0.0, 1.0 - rem_sq));
    var out = vec4<f32>(0.0);
    if (largest_idx == 0u) {
        out = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        out = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        out = vec4<f32>(c0, c1, largest, c2);
    } else {
        out = vec4<f32>(c0, c1, c2, largest);
    }
    return normalize(out);
}

fn unpack_oct_normal_snorm16x2(packed: u32) -> vec3<f32> {
    let o = unpack2x16snorm(packed);
    let nz = 1.0 - abs(o.x) - abs(o.y);
    var x = o.x;
    var y = o.y;
    if (nz < 0.0) {
        let sx = select(-1.0, 1.0, o.x >= 0.0);
        let sy = select(-1.0, 1.0, o.y >= 0.0);
        x = (1.0 - abs(o.y)) * sx;
        y = (1.0 - abs(o.x)) * sy;
    }
    return normalize(vec3<f32>(x, y, nz));
}

fn unpack_pbr_u8x4(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

fn pack_pbr_u8x4(v: vec4<f32>) -> u32 {
    let c = clamp(v, vec4<f32>(0.0), vec4<f32>(1.0));
    let r = u32(round(c.x * 255.0)) & 0xFFu;
    let m = u32(round(c.y * 255.0)) & 0xFFu;
    let w = u32(round(c.z * 255.0)) & 0xFFu;
    let cc = u32(round(c.w * 255.0)) & 0xFFu;
    return r | (m << 8u) | (w << 16u) | (cc << 24u);
}

fn decode_f_matrix(d: ClusterProjectionDelta) -> mat3x3<f32> {
    let c0_lo = unpack2x16float(d.f_col0_det_fp16.x);
    let c0_hi = unpack2x16float(d.f_col0_det_fp16.y);
    let c1_lo = unpack2x16float(d.f_col1_frac_fp16.x);
    let c1_hi = unpack2x16float(d.f_col1_frac_fp16.y);
    let c2_lo = unpack2x16float(d.f_col2_strain_fp16.x);
    let c2_hi = unpack2x16float(d.f_col2_strain_fp16.y);
    return mat3x3<f32>(
        vec3<f32>(c0_lo.x, c0_lo.y, c0_hi.x),
        vec3<f32>(c1_lo.x, c1_lo.y, c1_hi.x),
        vec3<f32>(c2_lo.x, c2_lo.y, c2_hi.x),
    );
}

fn decode_cluster_offset(local_offset_flags: u32) -> vec3<f32> {
    let sx = i32((local_offset_flags & 0xFFu) << 24u) >> 24;
    let sy = i32(((local_offset_flags >> 8u) & 0xFFu) << 24u) >> 24;
    let sz = i32(((local_offset_flags >> 16u) & 0xFFu) << 24u) >> 24;
    return vec3<f32>(f32(sx), f32(sy), f32(sz)) / 127.0;
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.w * q.x;
    let wy = q.w * q.y;
    let wz = q.w * q.z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

fn relight_causal_splat_pbr(
    albedo: vec3<f32>,
    normal: vec3<f32>,
    pbr: vec4<f32>,
    emissive: vec3<f32>,
    world_pos: vec3<f32>,
    card: ResponseCardGpu128,
    relight_u: SplatRelightUniforms,
) -> vec3<f32> {
    let rough = clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.04, 1.0);
    let metal = clamp(pbr.y, 0.0, 1.0);
    let wet = clamp(pbr.z, 0.0, 1.0);
    let clearcoat = clamp(pbr.w, 0.0, 1.0);

    // Optical wetness porosity darkening & carbonization floor
    let darken = max(1.0 - card.optical_wet.x * wet, 0.22);
    let base_col = albedo * darken;

    let n = normalize(normal);
    let v = normalize(relight_u.camera_pos_count.xyz - world_pos);
    let l = normalize(relight_u.sun_dir_intensity.xyz);
    let h = normalize(v + l);

    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    // GGX Microfacet specular + Lambert diffuse
    let f0 = mix(vec3<f32>(0.04), base_col, metal);
    let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let spec = (d_ggx * g_v * g_l) * f_schlick / max(4.0 * ndotv * ndotl, 1e-4);

    // Wet clearcoat lobe
    let cc_rough = clamp(card.optical_wet.y * (1.0 - 0.5 * wet), 0.025, 0.6);
    let cc_a2 = (cc_rough * cc_rough) * (cc_rough * cc_rough);
    let cc_denom = ndoth * ndoth * (cc_a2 - 1.0) + 1.0;
    let cc_d = cc_a2 / max(3.14159265 * cc_denom * cc_denom, 1e-5);
    let cc_f = 0.04 + 0.96 * pow(1.0 - vdoth, 5.0);
    let cc_spec = clearcoat * 0.25 * cc_d * cc_f;

    let kd = (vec3<f32>(1.0) - f_schlick) * (1.0 - metal);
    let diffuse = kd * base_col / 3.14159265;
    let direct = (diffuse + spec + vec3<f32>(cc_spec)) * relight_u.sun_color_ambient.xyz * relight_u.sun_dir_intensity.w * ndotl;

    // Haar-NRC + sky hemisphere indirect radiance
    let sky_hemi = (0.5 + 0.5 * n.y) * relight_u.sun_color_ambient.w;
    let indirect = base_col * (relight_u.haar_nrc_indirect.xyz * relight_u.haar_nrc_indirect.w + vec3<f32>(sky_hemi));

    return direct + indirect + emissive;
}

// ---------------- 1. Advect Relightable Splats via ClusterProjectionDelta ----------------
@group(0) @binding(0) var<uniform> rel_u: SplatRelightUniforms;
@group(0) @binding(1) var<storage, read> rest_splats_ro: array<RelightableCausalSplat48>;
@group(0) @binding(2) var<storage, read_write> rel_splats_rw: array<RelightableCausalSplat48>;
@group(0) @binding(3) var<storage, read> cluster_bindings_ro: array<CausalClusterBinding16>;
@group(0) @binding(4) var<storage, read> cluster_deltas_ro: array<ClusterProjectionDelta>;
@group(0) @binding(5) var<storage, read> response_cards_ro: array<ResponseCardGpu128>;

@compute @workgroup_size(64, 1, 1)
fn cs_advect_relightable_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u32(rel_u.camera_pos_count.w + 0.5);
    if (idx >= count) {
        return;
    }
    let rest = rest_splats_ro[idx];
    var out_s = rel_splats_rw[idx];
    let b_idx = rest.cluster_binding_idx;
    if (b_idx >= arrayLength(&cluster_bindings_ro)) {
        return;
    }
    let binding = cluster_bindings_ro[b_idx];
    let cell_idx = binding.cell_index;
    if (cell_idx >= arrayLength(&cluster_deltas_ro)) {
        return;
    }
    let delta = cluster_deltas_ro[cell_idx];
    let card_id = min(binding.ids_u16x2 & 0xFFFFu, max(arrayLength(&response_cards_ro), 1u) - 1u);
    let card = response_cards_ro[card_id];

    let f_mat = decode_f_matrix(delta);
    let local_off = decode_cluster_offset(binding.local_offset_flags);
    let ws = unpack2x16float(binding.weight_stiffness_fp16);
    let tw = unpack2x16float(delta.thermo_wet_char_rut_fp16.x);
    let cr = unpack2x16float(delta.thermo_wet_char_rut_fp16.y);

    let rest_pos = vec3<f32>(rest.pos_x, rest.pos_y, rest.pos_z);
    let disp = (f_mat * local_off - local_off) * ws.x + vec3<f32>(0.0, cr.y, 0.0);
    let new_pos = rest_pos + disp;
    out_s.pos_x = new_pos.x;
    out_s.pos_y = new_pos.y;
    out_s.pos_z = new_pos.z;

    let temp_c = tw.x;
    let wet = clamp(tw.y, 0.0, 1.0);
    let char_val = clamp(cr.x, 0.0, 1.0);
    var pbr = unpack_pbr_u8x4(rest.pbr_u8x4);
    pbr.z = max(pbr.z, wet);
    pbr.w = clamp(wet * (1.0 - 0.6 * char_val), pbr.w, 1.0);
    out_s.pbr_u8x4 = pack_pbr_u8x4(pbr);

    // Combustion blackbody emission when temperature exceeds ignition threshold
    var em = unpack_rg11b10f(rest.emissive_rg11b10);
    if (temp_c > card.combustion.x || temp_c > 350.0) {
        let t_norm = clamp((temp_c - 300.0) / 900.0, 0.0, 1.5);
        let glow = (0.45 + 2.2 * t_norm);
        em = em + vec3<f32>(1.0, clamp(0.22 + 0.52 * t_norm, 0.15, 0.92), clamp(0.03 + 0.25 * t_norm * t_norm, 0.02, 0.7)) * glow;
    }
    out_s.emissive_rg11b10 = pack_rg11b10f(em);
    rel_splats_rw[idx] = out_s;
}

// ---------------- 2. Project Relightable Splats with F-Matrix Covariance Push-Forward ----------------
@group(0) @binding(10) var<uniform> proj_cam_u: SplatCameraUniforms;
@group(0) @binding(11) var<uniform> proj_rel_u: SplatRelightUniforms;
@group(0) @binding(12) var<storage, read> proj_splats_ro: array<RelightableCausalSplat48>;
@group(0) @binding(13) var<storage, read> proj_bindings_ro: array<CausalClusterBinding16>;
@group(0) @binding(14) var<storage, read> proj_deltas_ro: array<ClusterProjectionDelta>;
@group(0) @binding(15) var<storage, read> proj_cards_ro: array<ResponseCardGpu128>;
@group(0) @binding(16) var<storage, read_write> proj_out_rw: array<ProjectedCausalSplat>;

@compute @workgroup_size(64, 1, 1)
fn cs_project_relightable_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= proj_cam_u.splat_count) {
        return;
    }
    let s = proj_splats_ro[idx];
    let pos = vec3<f32>(s.pos_x, s.pos_y, s.pos_z);
    let sxy = unpack2x16float(s.scale_xy_fp16);
    let sz_op = unpack2x16float(s.scale_z_op_fp16);
    let sc = vec3<f32>(sxy.x, sxy.y, sz_op.x);
    let opacity = sz_op.y;

    var proj_out: ProjectedCausalSplat;
    proj_out.screen_pos_depth_radius = vec4<f32>(0.0);
    proj_out.conic_opacity = vec4<f32>(0.0);
    proj_out.color_valid = vec4<f32>(0.0);
    proj_out.tile_bounds = vec4<u32>(0u);

    let p_view = proj_cam_u.view * vec4<f32>(pos, 1.0);
    let tz = -p_view.z;
    if (tz <= proj_cam_u.near || tz >= proj_cam_u.far || opacity <= 1e-4) {
        proj_out_rw[idx] = proj_out;
        return;
    }
    let clip = proj_cam_u.proj * p_view;
    if (clip.w <= 1e-6) {
        proj_out_rw[idx] = proj_out;
        return;
    }
    let ndc = clip.xyz / clip.w;
    let wf = f32(proj_cam_u.width);
    let hf = f32(proj_cam_u.height);
    let screen_x = (ndc.x * 0.5 + 0.5) * wf;
    let screen_y = (1.0 - (ndc.y * 0.5 + 0.5)) * hf;

    // Covariance push-forward: Sigma' = (F * R * S)(F * R * S)^T
    var f_mat = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    var card = proj_cards_ro[0];
    if (s.cluster_binding_idx < arrayLength(&proj_bindings_ro)) {
        let b = proj_bindings_ro[s.cluster_binding_idx];
        if (b.cell_index < arrayLength(&proj_deltas_ro)) {
            f_mat = decode_f_matrix(proj_deltas_ro[b.cell_index]);
        }
        let cid = min(b.ids_u16x2 & 0xFFFFu, max(arrayLength(&proj_cards_ro), 1u) - 1u);
        card = proj_cards_ro[cid];
    }

    let q = unpack_quat_spz_10_10_10_2(s.rot_spz_u32);
    let rot_m = quat_to_mat3(q);
    let m_rest = mat3x3<f32>(rot_m[0] * sc.x, rot_m[1] * sc.y, rot_m[2] * sc.z);
    let m_world = f_mat * m_rest;
    let w_view = mat3x3<f32>(proj_cam_u.view[0].xyz, proj_cam_u.view[1].xyz, proj_cam_u.view[2].xyz);
    let t_mat = w_view * m_world;

    let inv_z = 1.0 / tz;
    let inv_z2 = inv_z * inv_z;
    let lim_x = 1.3 * (0.5 * wf / max(proj_cam_u.focal_x, 1.0));
    let lim_y = 1.3 * (0.5 * hf / max(proj_cam_u.focal_y, 1.0));
    let tx = clamp(p_view.x * inv_z, -lim_x, lim_x) * tz;
    let ty = clamp(p_view.y * inv_z, -lim_y, lim_y) * tz;

    let j0 = vec3<f32>(proj_cam_u.focal_x * inv_z, 0.0, proj_cam_u.focal_x * tx * inv_z2);
    let j1 = vec3<f32>(0.0, -proj_cam_u.focal_y * inv_z, -proj_cam_u.focal_y * ty * inv_z2);

    let u0 = vec3<f32>(dot(t_mat[0], j0), dot(t_mat[1], j0), dot(t_mat[2], j0));
    let u1 = vec3<f32>(dot(t_mat[0], j1), dot(t_mat[1], j1), dot(t_mat[2], j1));

    let cov_a = dot(u0, u0) + 0.3;
    let cov_b = dot(u0, u1);
    let cov_c = dot(u1, u1) + 0.3;
    let det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-6) {
        proj_out_rw[idx] = proj_out;
        return;
    }

    let inv_det = 1.0 / det;
    let conic = vec3<f32>(cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det);
    let mid = 0.5 * (cov_a + cov_c);
    let disc = sqrt(max(0.1, mid * mid - det));
    let radius = clamp(ceil(3.0 * sqrt(max(mid + disc, 0.0))), 1.0, 64.0);

    if (screen_x + radius < 0.0 || screen_x - radius >= wf ||
        screen_y + radius < 0.0 || screen_y - radius >= hf) {
        proj_out_rw[idx] = proj_out;
        return;
    }

    let tiles_x = (proj_cam_u.width + 7u) / 8u;
    let tiles_y = (proj_cam_u.height + 7u) / 8u;
    let min_tx = u32(clamp(floor((screen_x - radius) / 8.0), 0.0, f32(tiles_x - 1u)));
    let min_ty = u32(clamp(floor((screen_y - radius) / 8.0), 0.0, f32(tiles_y - 1u)));
    let max_tx = u32(clamp(floor((screen_x + radius) / 8.0), 0.0, f32(tiles_x - 1u)));
    let max_ty = u32(clamp(floor((screen_y + radius) / 8.0), 0.0, f32(tiles_y - 1u)));

    let lit_rgb = relight_causal_splat_pbr(
        unpack_rg11b10f(s.albedo_rg11b10_wet),
        unpack_oct_normal_snorm16x2(s.normal_oct_snorm16x2),
        unpack_pbr_u8x4(s.pbr_u8x4),
        unpack_rg11b10f(s.emissive_rg11b10),
        pos,
        card,
        proj_rel_u,
    );

    proj_out.screen_pos_depth_radius = vec4<f32>(screen_x, screen_y, tz, radius);
    proj_out.conic_opacity = vec4<f32>(conic.x, conic.y, conic.z, opacity);
    proj_out.color_valid = vec4<f32>(lit_rgb, 1.0);
    proj_out.tile_bounds = vec4<u32>(min_tx, min_ty, max_tx, max_ty);
    proj_out_rw[idx] = proj_out;
}

// ---------------- 3. Export Relightable Splats to RaysHouseSurface ----------------
@group(0) @binding(20) var<uniform> exp_cam_u: SplatCameraUniforms;
@group(0) @binding(21) var<storage, read> exp_splats_ro: array<RelightableCausalSplat48>;
@group(0) @binding(22) var<storage, read_write> exp_surfaces_rw: array<RaysHouseSurface>;

@compute @workgroup_size(64, 1, 1)
fn cs_export_splats_to_rays_house_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= exp_cam_u.splat_count) {
        return;
    }
    let s = exp_splats_ro[idx];
    let pos = vec3<f32>(s.pos_x, s.pos_y, s.pos_z);
    let p_view = exp_cam_u.view * vec4<f32>(pos, 1.0);
    let tz = -p_view.z;
    let n = unpack_oct_normal_snorm16x2(s.normal_oct_snorm16x2);
    let pbr = unpack_pbr_u8x4(s.pbr_u8x4);
    let alb = unpack_rg11b10f(s.albedo_rg11b10_wet);
    let darken = clamp(1.0 - 0.42 * pbr.z, 0.25, 1.0);
    let eff_rough = clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.02, 1.0);
    exp_surfaces_rw[idx] = RaysHouseSurface(
        vec4<f32>(pos, tz),
        vec4<f32>(n, eff_rough),
        vec4<f32>(alb * darken, pbr.y),
        vec4<f32>(0.0, 0.0, f32(s.flags_lod & 0xFFFFu), f32(idx)),
    );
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
    let count = (u.splat_count as usize)
        .min(splats.len())
        .min(anchors.len());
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
            let center = Vec3::new(
                sw.center_radius[0],
                sw.center_radius[1],
                sw.center_radius[2],
            );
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
        let m_world = Mat3::from_cols(
            rot_m.x_axis * sc.x,
            rot_m.y_axis * sc.y,
            rot_m.z_axis * sc.z,
        );
        let t_mat = w_view * m_world;

        let inv_z = 1.0 / tz;
        let inv_z2 = inv_z * inv_z;
        let lim_x = 1.3 * (0.5 * wf / cam.focal_x.max(1.0));
        let lim_y = 1.3 * (0.5 * hf / cam.focal_y.max(1.0));
        let tx = (p_view.x * inv_z).clamp(-lim_x, lim_x) * tz;
        let ty = (p_view.y * inv_z).clamp(-lim_y, lim_y) * tz;

        let j0 = Vec3::new(cam.focal_x * inv_z, 0.0, cam.focal_x * tx * inv_z2);
        let j1 = Vec3::new(0.0, -cam.focal_y * inv_z, -cam.focal_y * ty * inv_z2);

        let u0 = Vec3::new(
            t_mat.x_axis.dot(j0),
            t_mat.y_axis.dot(j0),
            t_mat.z_axis.dot(j0),
        );
        let u1 = Vec3::new(
            t_mat.x_axis.dot(j1),
            t_mat.y_axis.dot(j1),
            t_mat.z_axis.dot(j1),
        );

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
                if !(-12.0..=0.0).contains(&power) {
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

/// CPU reference PBR + `Haar-NRC` indirect relighting mirroring WGSL `relight_causal_splat_pbr`.
#[must_use]
pub fn relight_causal_splat_pbr_cpu(
    albedo: [f32; 3],
    normal: Vec3,
    pbr: [f32; 4],
    emissive: [f32; 3],
    world_pos: Vec3,
    card: &ResponseCardGpu128,
    relight_u: &SplatRelightUniforms,
) -> [f32; 3] {
    let rough = (pbr[0] * (1.0 - 0.65 * pbr[2])).clamp(0.04, 1.0);
    let metal = pbr[1].clamp(0.0, 1.0);
    let wet = pbr[2].clamp(0.0, 1.0);
    let clearcoat = pbr[3].clamp(0.0, 1.0);

    let darken = (1.0 - card.optical_wet[0] * wet).max(0.22);
    let base_col = Vec3::new(albedo[0] * darken, albedo[1] * darken, albedo[2] * darken);

    let n = normal.normalize_or(Vec3::Y);
    let cam_pos = Vec3::new(
        relight_u.camera_pos_count[0],
        relight_u.camera_pos_count[1],
        relight_u.camera_pos_count[2],
    );
    let v = (cam_pos - world_pos).normalize_or(Vec3::Z);
    let l = Vec3::new(
        relight_u.sun_dir_intensity[0],
        relight_u.sun_dir_intensity[1],
        relight_u.sun_dir_intensity[2],
    )
    .normalize_or(Vec3::Y);
    let h = (v + l).normalize_or(Vec3::Y);

    let ndotl = n.dot(l).max(0.0);
    let ndotv = n.dot(v).max(1e-4);
    let ndoth = n.dot(h).max(0.0);
    let vdoth = v.dot(h).max(0.0);

    let f0 = Vec3::splat(0.04).lerp(base_col, metal);
    let f_schlick = f0 + (Vec3::ONE - f0) * (1.0 - vdoth).powf(5.0);
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (std::f32::consts::PI * denom * denom).max(1e-5);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let spec = f_schlick * (d_ggx * g_v * g_l / (4.0 * ndotv * ndotl).max(1e-4));

    let cc_rough = (card.optical_wet[1] * (1.0 - 0.5 * wet)).clamp(0.025, 0.6);
    let cc_a2 = (cc_rough * cc_rough) * (cc_rough * cc_rough);
    let cc_denom = ndoth * ndoth * (cc_a2 - 1.0) + 1.0;
    let cc_d = cc_a2 / (std::f32::consts::PI * cc_denom * cc_denom).max(1e-5);
    let cc_f = 0.04 + 0.96 * (1.0 - vdoth).powf(5.0);
    let cc_spec = clearcoat * 0.25 * cc_d * cc_f;

    let kd = (Vec3::ONE - f_schlick) * (1.0 - metal);
    let diffuse = kd * base_col / std::f32::consts::PI;
    let sun_col = Vec3::new(
        relight_u.sun_color_ambient[0],
        relight_u.sun_color_ambient[1],
        relight_u.sun_color_ambient[2],
    );
    let direct =
        (diffuse + spec + Vec3::splat(cc_spec)) * sun_col * relight_u.sun_dir_intensity[3] * ndotl;

    let sky_hemi = (0.5 + 0.5 * n.y) * relight_u.sun_color_ambient[3];
    let haar = Vec3::new(
        relight_u.haar_nrc_indirect[0],
        relight_u.haar_nrc_indirect[1],
        relight_u.haar_nrc_indirect[2],
    ) * relight_u.haar_nrc_indirect[3];
    let indirect = base_col * (haar + Vec3::splat(sky_hemi));

    let em = Vec3::from_array(emissive);
    (direct + indirect + em).to_array()
}

/// CPU reference `O(clusters)` deformation-gradient (`F`) advection + wetness/combustion update
/// mirroring `cs_advect_relightable_splats`.
pub fn advect_relightable_splats_with_clusters_cpu(
    rest_splats: &[RelightableCausalSplat48],
    out_splats: &mut [RelightableCausalSplat48],
    bindings: &[CausalClusterBinding16],
    deltas: &[ClusterProjectionDelta],
    cards: &[ResponseCardGpu128],
) {
    let n = rest_splats.len().min(out_splats.len());
    for i in 0..n {
        let rest = rest_splats[i];
        let mut s = out_splats[i];
        let b_idx = rest.cluster_binding_idx as usize;
        if b_idx >= bindings.len() {
            continue;
        }
        let b = bindings[b_idx];
        let c_idx = b.cell_index as usize;
        if c_idx >= deltas.len() {
            continue;
        }
        let d = deltas[c_idx];
        let card = &cards[(b.ids_u16x2_id() as usize).min(cards.len().saturating_sub(1))];
        let f_mat = d.deformation_gradient();
        let off = decode_cluster_offset_cpu(b.local_offset_flags);
        let (ws, _) = b.weight_and_stiffness();
        let [temp_c, wet] = unpack_f16x2(d.thermo_wet_char_rut_fp16[0]);
        let [char_val, rut_y] = unpack_f16x2(d.thermo_wet_char_rut_fp16[1]);

        let disp = (f_mat * off - off) * ws + Vec3::new(0.0, rut_y, 0.0);
        let new_pos = rest.position() + disp;
        s.pos_xyz = new_pos.to_array();

        let wet = wet.clamp(0.0, 1.0);
        let char_val = char_val.clamp(0.0, 1.0);
        let mut pbr = rest.pbr_params();
        pbr[2] = pbr[2].max(wet);
        pbr[3] = (wet * (1.0 - 0.6 * char_val)).clamp(pbr[3], 1.0);
        s.pbr_u8x4 = pack_pbr_u8x4(pbr[0], pbr[1], pbr[2], pbr[3]);

        let mut em = Vec3::from_array(rest.emissive_rgb());
        if temp_c > card.combustion[0] || temp_c > 350.0 {
            let t_norm = ((temp_c - 300.0) / 900.0).clamp(0.0, 1.5);
            let glow = 0.45 + 2.2 * t_norm;
            em += Vec3::new(
                1.0,
                (0.22 + 0.52 * t_norm).clamp(0.15, 0.92),
                (0.03 + 0.25 * t_norm * t_norm).clamp(0.02, 0.70),
            ) * glow;
        }
        s.emissive_rg11b10 = pack_rg11b10f(em.to_array());
        out_splats[i] = s;
    }
}

trait BindingCardExt {
    fn ids_u16x2_id(&self) -> u16;
}
impl BindingCardExt for CausalClusterBinding16 {
    fn ids_u16x2_id(&self) -> u16 {
        self.response_card_id
    }
}

#[inline]
fn decode_cluster_offset_cpu(local_offset_flags: u32) -> Vec3 {
    let sx = (local_offset_flags & 0xFF) as u8 as i8 as f32;
    let sy = ((local_offset_flags >> 8) & 0xFF) as u8 as i8 as f32;
    let sz = ((local_offset_flags >> 16) & 0xFF) as u8 as i8 as f32;
    Vec3::new(sx, sy, sz) / 127.0
}

/// CPU reference projection with `F`-matrix covariance push-forward (`Sigma' = (F R S)(F R S)^T`)
/// and PBR + `Haar-NRC` relighting, mirroring `cs_project_relightable_splats`.
#[must_use]
pub fn project_relightable_splats_cpu(
    splats: &[RelightableCausalSplat48],
    bindings: &[CausalClusterBinding16],
    deltas: &[ClusterProjectionDelta],
    cards: &[ResponseCardGpu128],
    cam: &SplatCameraUniforms,
    relight_u: &SplatRelightUniforms,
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
        let opacity = s.opacity();
        let p_view = view * Vec4::new(pos.x, pos.y, pos.z, 1.0);
        let tz = -p_view.z;
        if tz <= cam.near || tz >= cam.far || opacity <= 1e-4 {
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

        let mut f_mat = Mat3::IDENTITY;
        let mut card = cards[0];
        if let Some(b) = bindings.get(s.cluster_binding_idx as usize) {
            if let Some(d) = deltas.get(b.cell_index as usize) {
                f_mat = d.deformation_gradient();
            }
            card = cards[(b.response_card_id as usize).min(cards.len().saturating_sub(1))];
        }

        let rot_m = Mat3::from_quat(s.rotation());
        let sc = s.scale();
        let m_rest = Mat3::from_cols(
            rot_m.x_axis * sc.x,
            rot_m.y_axis * sc.y,
            rot_m.z_axis * sc.z,
        );
        let m_world = f_mat * m_rest;
        let t_mat = w_view * m_world;

        let inv_z = 1.0 / tz;
        let inv_z2 = inv_z * inv_z;
        let lim_x = 1.3 * (0.5 * wf / cam.focal_x.max(1.0));
        let lim_y = 1.3 * (0.5 * hf / cam.focal_y.max(1.0));
        let tx = (p_view.x * inv_z).clamp(-lim_x, lim_x) * tz;
        let ty = (p_view.y * inv_z).clamp(-lim_y, lim_y) * tz;

        let j0 = Vec3::new(cam.focal_x * inv_z, 0.0, cam.focal_x * tx * inv_z2);
        let j1 = Vec3::new(0.0, -cam.focal_y * inv_z, -cam.focal_y * ty * inv_z2);

        let u0 = Vec3::new(
            t_mat.x_axis.dot(j0),
            t_mat.y_axis.dot(j0),
            t_mat.z_axis.dot(j0),
        );
        let u1 = Vec3::new(
            t_mat.x_axis.dot(j1),
            t_mat.y_axis.dot(j1),
            t_mat.z_axis.dot(j1),
        );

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

        let lit_rgb = relight_causal_splat_pbr_cpu(
            s.albedo_rgb(),
            s.normal(),
            s.pbr_params(),
            s.emissive_rgb(),
            pos,
            &card,
            relight_u,
        );

        out.push(ProjectedCausalSplat {
            screen_pos_depth_radius: [screen_x, screen_y, tz, radius],
            conic_opacity: [conic[0], conic[1], conic[2], opacity],
            color_valid: [lit_rgb[0], lit_rgb[1], lit_rgb[2], 1.0],
            tile_bounds: [min_tx, min_ty, max_tx, max_ty],
        });
    }
    out
}

/// CPU parity 4-pass 8-bit LSD radix-sorted tile-prefix binning + `VisPixel64`-tested rasterizer.
#[must_use]
pub fn bin_and_raster_causal_splats_cpu(
    projected: &[ProjectedCausalSplat],
    cam: &SplatCameraUniforms,
    visbuf: Option<&[u64]>,
) -> Vec<[f32; 4]> {
    let tiles_x = cam.width.div_ceil(CAUSAL_SPLAT_TILE_DIM);
    let tiles_y = cam.height.div_ceil(CAUSAL_SPLAT_TILE_DIM);
    let near_z = cam.near.max(1e-4);
    let far_z = cam.far.max(near_z + 1e-3);
    let log_denom = (far_z / near_z).log2();

    let mut pairs = Vec::new();
    for (idx, sp) in projected.iter().enumerate() {
        if sp.color_valid[3] <= 0.5 {
            continue;
        }
        let tz = sp.screen_pos_depth_radius[2];
        let log_norm = ((tz / near_z).max(1.0).log2() / log_denom).clamp(0.0, 1.0);
        let depth_u14 = ((log_norm * 16383.0 + 0.5) as u32).min(16383);
        for ty in sp.tile_bounds[1]..=sp.tile_bounds[3] {
            for tx in sp.tile_bounds[0]..=sp.tile_bounds[2] {
                let tile_id = ty * tiles_x + tx;
                pairs.push(TileSplatSortKey {
                    sort_key: (tile_id << 14) | depth_u14,
                    splat_index: idx as u32,
                });
            }
        }
    }

    // 4-pass 8-bit LSD radix sort matching GPU
    let mut scratch = vec![TileSplatSortKey::default(); pairs.len()];
    for pass in 0..4 {
        let shift = pass * 8;
        let mut counts = [0usize; 256];
        for p in &pairs {
            counts[((p.sort_key >> shift) & 0xFF) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for d in 0..256 {
            offsets[d] = sum;
            sum += counts[d];
        }
        for p in &pairs {
            let d = ((p.sort_key >> shift) & 0xFF) as usize;
            scratch[offsets[d]] = *p;
            offsets[d] += 1;
        }
        pairs.copy_from_slice(&scratch);
    }

    let num_tiles = (tiles_x * tiles_y) as usize;
    let mut tile_ranges = vec![(0usize, 0usize); num_tiles];
    for (i, p) in pairs.iter().enumerate() {
        let tile = (p.sort_key >> 14) as usize;
        if tile >= num_tiles {
            continue;
        }
        if i == 0 {
            tile_ranges[tile].0 = 0;
        } else {
            let prev = (pairs[i - 1].sort_key >> 14) as usize;
            if tile != prev {
                if prev < num_tiles {
                    tile_ranges[prev].1 = i;
                }
                tile_ranges[tile].0 = i;
            }
        }
        if i + 1 == pairs.len() {
            tile_ranges[tile].1 = pairs.len();
        }
    }

    let w = cam.width as usize;
    let h = cam.height as usize;
    let mut hdr = vec![[0.0_f32, 0.0, 0.0, 1.0]; w * h];
    let proj_22 = cam.proj[2][2];
    let proj_32 = cam.proj[3][2];

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let tile_id = (ty * tiles_x + tx) as usize;
            let (start, end) = tile_ranges[tile_id];
            if start >= end {
                continue;
            }
            let px0 = tx * CAUSAL_SPLAT_TILE_DIM;
            let py0 = ty * CAUSAL_SPLAT_TILE_DIM;
            for ly in 0..CAUSAL_SPLAT_TILE_DIM {
                let py = py0 + ly;
                if py >= cam.height {
                    continue;
                }
                for lx in 0..CAUSAL_SPLAT_TILE_DIM {
                    let px = px0 + lx;
                    if px >= cam.width {
                        continue;
                    }
                    let pidx = (py as usize) * w + (px as usize);
                    let mut vis_ndc = 1.0_f32;
                    if let Some(vb) = visbuf
                        && vb.len() >= w * h
                    {
                        let depth_u24 = ((vb[pidx] >> 40) & 0x00FF_FFFF) as u32;
                        if depth_u24 < 0x00FF_FFFF {
                            vis_ndc = depth_u24 as f32 / 16_777_214.0;
                        }
                    }

                    let pix_x = px as f32 + 0.5;
                    let pix_y = py as f32 + 0.5;
                    let mut rgb = [0.0_f32; 3];
                    let mut trans = 1.0_f32;
                    for pair in &pairs[start..end] {
                        if trans < 1e-4 {
                            break;
                        }
                        let sp = &projected[pair.splat_index as usize];
                        let tz = sp.screen_pos_depth_radius[2];
                        let splat_ndc_z = (-proj_22 * tz + proj_32) / tz.max(1e-5);
                        if splat_ndc_z > vis_ndc {
                            continue;
                        }
                        let dx = pix_x - sp.screen_pos_depth_radius[0];
                        let dy = pix_y - sp.screen_pos_depth_radius[1];
                        let power = -0.5
                            * (sp.conic_opacity[0] * dx * dx + sp.conic_opacity[2] * dy * dy)
                            - sp.conic_opacity[1] * dx * dy;
                        if !(-12.0..=0.0).contains(&power) {
                            continue;
                        }
                        let alpha = (sp.conic_opacity[3] * power.exp()).min(0.99);
                        if alpha >= 1.0 / 255.0 {
                            rgb[0] += trans * alpha * sp.color_valid[0];
                            rgb[1] += trans * alpha * sp.color_valid[1];
                            rgb[2] += trans * alpha * sp.color_valid[2];
                            trans *= 1.0 - alpha;
                        }
                    }
                    hdr[pidx] = [rgb[0], rgb[1], rgb[2], trans.clamp(0.0, 1.0)];
                }
            }
        }
    }
    hdr
}

// ============================================================================
// 5. Live Hardware `wgpu 30` Compute & HDR Rasterization Pipelines
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RadixExternalBindKey {
    cam_gen: u64,
    proj_gen: u64,
    vis_key: (u64, u64),
    hdr_gen: u64,
    scratch_gen: u64,
}

#[derive(Debug)]
struct BinnedRadixCache {
    splat_cap: u32,
    max_pairs_cap: u32,
    num_tiles_cap: u32,
    scratch_gen: u64,
    alloc_count: u64,
    last_count_len: u32,
    last_count_blocks: u32,
    last_build: (u32, u32, u32, u32),
    // Fixed-size buffers (allocated once).
    dummy_sums_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    pair_indirect_buf: wgpu::Buffer,
    emit_indirect_buf: wgpu::Buffer,
    hist_scan_indirect_buf: wgpu::Buffer,
    hist_sum_scan_indirect_buf: wgpu::Buffer,
    scan_count_u: wgpu::Buffer,
    scan_count_sums_u: wgpu::Buffer,
    scan_hist_u: wgpu::Buffer,
    scan_hist_sums_u: wgpu::Buffer,
    scan_hist_super_u: wgpu::Buffer,
    build_u_buf: wgpu::Buffer,
    // Grow-only capacity buffers.
    tile_counts_buf: wgpu::Buffer,
    count_sums_buf: wgpu::Buffer,
    pairs_a_buf: wgpu::Buffer,
    pairs_b_buf: wgpu::Buffer,
    histograms_buf: wgpu::Buffer,
    hist_sums_buf: wgpu::Buffer,
    hist_super_sums_buf: wgpu::Buffer,
    tile_ranges_buf: wgpu::Buffer,
    // Cached internal bind groups.
    scan_count_bg: wgpu::BindGroup,
    scan_count_sums_bg: wgpu::BindGroup,
    scan_hist_bg: wgpu::BindGroup,
    scan_hist_sums_bg: wgpu::BindGroup,
    scan_hist_super_bg: wgpu::BindGroup,
    build_bg: wgpu::BindGroup,
    hist_a_bg: wgpu::BindGroup,
    hist_b_bg: wgpu::BindGroup,
    scat_ab_bg: wgpu::BindGroup,
    scat_ba_bg: wgpu::BindGroup,
    range_bg: wgpu::BindGroup,
    // Cached external-facing bind groups (valid when keyed by monotonic buffer/view generations).
    ext_key: Option<RadixExternalBindKey>,
    count_bg: Option<wgpu::BindGroup>,
    emit_bg: Option<wgpu::BindGroup>,
    raster_bg: Option<wgpu::BindGroup>,
}

/// Shared GPU 4-Pass 8-Bit Blelloch LSD Radix Sort + Tile-Prefix Binning + `VisPixel64` Rasterizer.
#[derive(Debug)]
struct BinnedRadixRasterizer {
    count_bgl: wgpu::BindGroupLayout,
    scan_bgl: wgpu::BindGroupLayout,
    build_bgl: wgpu::BindGroupLayout,
    emit_bgl: wgpu::BindGroupLayout,
    hist_bgl: wgpu::BindGroupLayout,
    scatter_bgl: wgpu::BindGroupLayout,
    range_bgl: wgpu::BindGroupLayout,
    raster_bgl: wgpu::BindGroupLayout,
    pipe_count_tiles: wgpu::ComputePipeline,
    pipe_blelloch_scan: wgpu::ComputePipeline,
    pipe_blelloch_add: wgpu::ComputePipeline,
    pipe_build_indirect: wgpu::ComputePipeline,
    pipe_emit_pairs: wgpu::ComputePipeline,
    pipe_radix_hist: wgpu::ComputePipeline,
    pipe_radix_scatter: wgpu::ComputePipeline,
    pipe_clear_ranges: wgpu::ComputePipeline,
    pipe_find_ranges: wgpu::ComputePipeline,
    pipe_raster_binned: wgpu::ComputePipeline,
    radix_pass_buf: wgpu::Buffer,
    dummy_visbuf: wgpu::Buffer,
    cache: Mutex<Option<BinnedRadixCache>>,
}

struct BinnedRadixScratch {
    meta_buf: wgpu::Buffer,
}

/// Maximum storage buffers per shader stage across all compiled causal-splat pass modules
/// (strictly `<= 8` WebGPU `Limits::default()` core limit).
pub const CAUSAL_SPLATS_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 6;
/// Maximum storage textures per shader stage across all compiled causal-splat pass modules
/// (strictly `<= 4` WebGPU `Limits::default()` core limit).
pub const CAUSAL_SPLATS_MAX_STORAGE_TEXTURES_PER_STAGE: u32 = 1;
const _: () = assert!(CAUSAL_SPLATS_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);
const _: () = assert!(CAUSAL_SPLATS_MAX_STORAGE_TEXTURES_PER_STAGE <= 4);

fn slice_wgsl_between<'a>(src: &'a str, start_marker: &str, end_marker: Option<&str>) -> &'a str {
    let start = src
        .find(start_marker)
        .unwrap_or_else(|| panic!("missing WGSL start marker: {start_marker}"));
    match end_marker {
        Some(end_m) => {
            let end = src[start..]
                .find(end_m)
                .map(|off| start + off)
                .unwrap_or_else(|| panic!("missing WGSL end marker: {end_m}"));
            &src[start..end]
        }
        None => &src[start..],
    }
}

/// Partition `CAUSAL_GAUSSIAN_SPLATS_WGSL` into 4 compact per-pass WGSL modules, each declaring
/// `<= 4` storage buffers (`<= 8` WebGPU `Limits::default()`).
#[must_use]
pub fn causal_gaussian_splats_pass_wgsl_modules() -> [(&'static str, String); 4] {
    let src = CAUSAL_GAUSSIAN_SPLATS_WGSL;
    let structs = &src[..src
        .find("// ---------------- Bindings for Advection ----------------")
        .expect("advection bindings marker")];
    let helpers = slice_wgsl_between(
        src,
        "fn material_field_response",
        Some("@compute @workgroup_size(64, 1, 1)\nfn cs_advect_causal_splats"),
    );
    let b_adv = slice_wgsl_between(
        src,
        "// ---------------- Bindings for Advection ----------------",
        Some("// ---------------- Bindings for Projection ----------------"),
    );
    let b_proj = slice_wgsl_between(
        src,
        "// ---------------- Bindings for Projection ----------------",
        Some("// ---------------- Bindings for Bitonic Sort ----------------"),
    );
    let b_sort = slice_wgsl_between(
        src,
        "// ---------------- Bindings for Bitonic Sort ----------------",
        Some("// ---------------- Bindings for Tiled HDR Rasterizer ----------------"),
    );
    let b_rast = slice_wgsl_between(
        src,
        "// ---------------- Bindings for Tiled HDR Rasterizer ----------------",
        Some("fn material_field_response"),
    );
    let fn_adv = slice_wgsl_between(
        src,
        "@compute @workgroup_size(64, 1, 1)\nfn cs_advect_causal_splats",
        Some("@compute @workgroup_size(64, 1, 1)\nfn cs_project_splats"),
    );
    let fn_proj = slice_wgsl_between(
        src,
        "@compute @workgroup_size(64, 1, 1)\nfn cs_project_splats",
        Some("@compute @workgroup_size(64, 1, 1)\nfn cs_bitonic_sort_splats"),
    );
    let fn_sort = slice_wgsl_between(
        src,
        "@compute @workgroup_size(64, 1, 1)\nfn cs_bitonic_sort_splats",
        Some("var<workgroup> shared_splats: array<ProjectedCausalSplat, 64>;"),
    );
    let fn_rast = slice_wgsl_between(
        src,
        "var<workgroup> shared_splats: array<ProjectedCausalSplat, 64>;",
        None,
    );
    [
        ("causal_splats_advect", format!("{structs}{b_adv}{helpers}{fn_adv}")),
        ("causal_splats_project", format!("{structs}{b_proj}{helpers}{fn_proj}")),
        ("causal_splats_bitonic_sort", format!("{structs}{b_sort}{fn_sort}")),
        ("causal_splats_raster", format!("{structs}{b_rast}{fn_rast}")),
    ]
}

/// Partition `SPLATS_LSD_RADIX_WGSL` into 8 compact per-pass WGSL modules, each declaring
/// `<= 6` storage buffers (`<= 8` WebGPU `Limits::default()`).
#[must_use]
pub fn splats_lsd_radix_pass_wgsl_modules() -> [(&'static str, String); 8] {
    let src = SPLATS_LSD_RADIX_WGSL;
    let common = &src[..src
        .find("// ---------------- 1. Tile Count ----------------")
        .expect("tile count marker")];
    let s1 = slice_wgsl_between(
        src,
        "// ---------------- 1. Tile Count ----------------",
        Some("// ---------------- 2. Blelloch Exclusive Prefix Sum ----------------"),
    );
    let s2 = slice_wgsl_between(
        src,
        "// ---------------- 2. Blelloch Exclusive Prefix Sum ----------------",
        Some("// ---------------- 3. Build Indirect Dispatch Arguments ----------------"),
    );
    let s3 = slice_wgsl_between(
        src,
        "// ---------------- 3. Build Indirect Dispatch Arguments ----------------",
        Some("// ---------------- 4. Emit Tile-Splat Pairs ----------------"),
    );
    let s4 = slice_wgsl_between(
        src,
        "// ---------------- 4. Emit Tile-Splat Pairs ----------------",
        Some("// ---------------- 5. 4-Pass 8-Bit LSD Radix Histogram & Scatter ----------------"),
    );
    let s5_hist = slice_wgsl_between(
        src,
        "// ---------------- 5. 4-Pass 8-Bit LSD Radix Histogram & Scatter ----------------",
        Some("@group(0) @binding(50) var<uniform> scat_pass_u"),
    );
    let s5_scat = slice_wgsl_between(
        src,
        "@group(0) @binding(50) var<uniform> scat_pass_u",
        Some("// ---------------- 6. Tile Range Detection ----------------"),
    );
    let s6 = slice_wgsl_between(
        src,
        "// ---------------- 6. Tile Range Detection ----------------",
        Some("// ---------------- 7. Binned Tile-Prefix VisPixel64-Tested HDR Rasterizer ----------------"),
    );
    let s7 = slice_wgsl_between(
        src,
        "// ---------------- 7. Binned Tile-Prefix VisPixel64-Tested HDR Rasterizer ----------------",
        None,
    );
    [
        ("splats_radix_count", format!("{common}{s1}")),
        ("splats_radix_scan", format!("{common}{s2}")),
        ("splats_radix_build", format!("{common}{s3}")),
        ("splats_radix_emit", format!("{common}{s4}")),
        ("splats_radix_hist", format!("{common}{s5_hist}")),
        ("splats_radix_scatter", format!("{common}{s5_scat}")),
        ("splats_radix_range", format!("{common}{s6}")),
        ("splats_radix_raster", format!("{common}{s7}")),
    ]
}

/// Partition `SPLATS_RELIGHT_WGSL` into 3 compact per-pass WGSL modules, each declaring
/// `<= 5` storage buffers (`<= 8` WebGPU `Limits::default()`).
#[must_use]
pub fn splats_relight_pass_wgsl_modules() -> [(&'static str, String); 3] {
    let src = SPLATS_RELIGHT_WGSL;
    let common = &src[..src
        .find("// ---------------- 1. Advect Relightable Splats via ClusterProjectionDelta ----------------")
        .expect("relight advect marker")];
    let s1 = slice_wgsl_between(
        src,
        "// ---------------- 1. Advect Relightable Splats via ClusterProjectionDelta ----------------",
        Some("// ---------------- 2. Project Relightable Splats with F-Matrix Covariance Push-Forward ----------------"),
    );
    let s2 = slice_wgsl_between(
        src,
        "// ---------------- 2. Project Relightable Splats with F-Matrix Covariance Push-Forward ----------------",
        Some("// ---------------- 3. Export Relightable Splats to RaysHouseSurface ----------------"),
    );
    let s3 = slice_wgsl_between(
        src,
        "// ---------------- 3. Export Relightable Splats to RaysHouseSurface ----------------",
        None,
    );
    [
        ("splats_relight_advect", format!("{common}{s1}")),
        ("splats_relight_project", format!("{common}{s2}")),
        ("splats_relight_export", format!("{common}{s3}")),
    ]
}

/// Return all 17 compiled per-pass WGSL modules in `gaussian_causal_splats.rs`, each strictly
/// obeying WebGPU `Limits::default()` (`<= 6` storage buffers and `<= 1` storage texture).
#[must_use]
pub fn causal_splats_all_pass_wgsl_modules() -> Vec<(&'static str, String)> {
    let mut out = Vec::with_capacity(17);
    out.extend(causal_gaussian_splats_pass_wgsl_modules());
    out.extend(splats_lsd_radix_pass_wgsl_modules());
    out.extend(splats_relight_pass_wgsl_modules());
    out.push((
        "splats_pack_releasable",
        WGSL_PACK_RELEASABLE_CAUSAL_SPLATS.to_string(),
    ));
    out.push((
        "splats_world_radiance_cache",
        WGSL_WORLD_SPLAT_RADIANCE_CACHE.to_string(),
    ));
    out
}

/// WGSL compute shader updating world-space indirect radiance directly on `RelightableCausalSplat48`
/// surfels from incoming NRC indirect radiance samples (`4` storage buffers `<= 6/8`, `0` storage
/// textures, `Capabilities::empty()` WebGPU core WGSL).
pub const WGSL_WORLD_SPLAT_RADIANCE_CACHE: &str = r#"
struct WorldSplatRadianceCacheUniforms {
    count_flags: vec4<u32>,   // [splat_count, 0, 0, 0]
    params: vec4<f32>,        // [ema_alpha, max_radiance, 0, 0]
};

struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

@group(0) @binding(0) var<uniform> u_cache: WorldSplatRadianceCacheUniforms;
@group(0) @binding(1) var<storage, read> nrc_indirect_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> base_emissive_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> cached_radiance: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> splats_rw: array<RelightableCausalSplat48>;

fn sanitize_nonneg_f32(v: f32, max_val: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let is_finite = (bits & 0x7F800000u) != 0x7F800000u;
    if (!is_finite || v <= 0.0) {
        return 0.0;
    }
    return min(v, max_val);
}

fn sanitize_rgb(rgb: vec3<f32>, max_val: f32) -> vec3<f32> {
    return vec3<f32>(
        sanitize_nonneg_f32(rgb.x, max_val),
        sanitize_nonneg_f32(rgb.y, max_val),
        sanitize_nonneg_f32(rgb.z, max_val),
    );
}

fn pack_rg11b10f_wgsl(rgb: vec3<f32>) -> u32 {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(65024.0));
    let rg_h = pack2x16float(c.xy);
    let b_h = pack2x16float(vec2<f32>(c.z, 0.0));
    let r_h = rg_h & 0x7FFFu;
    let g_h = (rg_h >> 16u) & 0x7FFFu;
    let b_h16 = b_h & 0x7FFFu;
    let r11 = (r_h >> 4u) & 0x7FFu;
    let g11 = (g_h >> 4u) & 0x7FFu;
    let b10 = (b_h16 >> 5u) & 0x3FFu;
    return r11 | (g11 << 11u) | (b10 << 22u);
}

@compute @workgroup_size(64, 1, 1)
fn cs_update_splat_radiance_from_nrc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_cache.count_flags.x) {
        return;
    }
    let max_rad = sanitize_nonneg_f32(u_cache.params.y, 65024.0);
    let ema_alpha = clamp(sanitize_nonneg_f32(u_cache.params.x, 1.0), 0.0, 1.0);

    let prev = cached_radiance[idx];
    let prev_rgb = sanitize_rgb(prev.xyz, max_rad);
    let prev_count = sanitize_nonneg_f32(prev.w, 65535.0);

    let incoming = nrc_indirect_in[idx];
    let sample_w = sanitize_nonneg_f32(incoming.w, 1.0);
    let nrc_rgb = sanitize_rgb(incoming.xyz, max_rad);

    var next_rgb = prev_rgb;
    var next_count = prev_count;
    if (sample_w > 0.0) {
        if (prev_count <= 0.0) {
            next_rgb = nrc_rgb;
        } else {
            let alpha = clamp(ema_alpha * sample_w, 0.0, 1.0);
            next_rgb = mix(prev_rgb, nrc_rgb, alpha);
        }
        next_count = min(prev_count + sample_w, 65535.0);
    }

    cached_radiance[idx] = vec4<f32>(next_rgb, next_count);
    let base_em = sanitize_rgb(base_emissive_in[idx].xyz, 65024.0);
    splats_rw[idx].emissive_rg11b10 = pack_rg11b10f_wgsl(base_em + next_rgb);
}
"#;

/// Configuration for [`WorldSplatRadianceCache`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldSplatRadianceCacheConfig {
    /// Exponential moving-average blend factor for new NRC indirect radiance samples (`(0, 1]`).
    pub ema_alpha: f32,
    /// Upper clamp on cached linear HDR indirect radiance per channel (prevents firefly blow-up).
    pub max_radiance: f32,
}

impl Default for WorldSplatRadianceCacheConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.15,
            max_radiance: 64.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct WorldSplatRadianceCacheUniforms {
    count_flags: [u32; 4],
    params: [f32; 4],
}

/// Persistent world-space indirect radiance cache attached directly to `RelightableCausalSplat48`
/// Gaussian surfels.
///
/// Storing converged NRC indirect radiance in world space (16 B/splat `[r, g, b, confidence]`) and
/// writing `base_emissive + cached_indirect` directly into `RelightableCausalSplat48::emissive_rg11b10`
/// eliminates screen-space disocclusion ghosting on fast camera yaw/pitch sweeps while staying
/// strictly within WebGPU `Limits::default()` (`4/8` storage buffers, `0` storage textures).
#[derive(Debug)]
pub struct WorldSplatRadianceCache {
    capacity: u32,
    config: WorldSplatRadianceCacheConfig,
    nrc_in_buf: wgpu::Buffer,
    base_emissive_buf: wgpu::Buffer,
    cached_radiance_buf: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    cpu_radiance: Vec<[f32; 4]>,
    cpu_base_emissive: Vec<[f32; 3]>,
}

impl WorldSplatRadianceCache {
    /// Allocate a persistent world-space splat radiance cache for up to `capacity` surfels.
    #[must_use]
    pub fn new(device: &wgpu::Device, capacity: u32, config: WorldSplatRadianceCacheConfig) -> Self {
        let cap = capacity.max(1);
        let vec4_bytes = (cap as u64) * (std::mem::size_of::<[f32; 4]>() as u64);

        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world_splat_radiance_cache_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_WORLD_SPLAT_RADIANCE_CACHE.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world_splat_radiance_cache_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world_splat_radiance_cache_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_update_splat_radiance_from_nrc"),
            layout: Some(&pl),
            module: &sm,
            entry_point: Some("cs_update_splat_radiance_from_nrc"),
            compilation_options: Default::default(),
            cache: None,
        });

        let nrc_in_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_splat_radiance_cache_nrc_in"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let base_emissive_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_splat_radiance_cache_base_emissive"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cached_radiance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_splat_radiance_cache_ema"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            capacity: cap,
            config,
            nrc_in_buf,
            base_emissive_buf,
            cached_radiance_buf,
            bgl,
            pipeline,
            cpu_radiance: vec![[0.0; 4]; cap as usize],
            cpu_base_emissive: vec![[0.0; 3]; cap as usize],
        }
    }

    /// Maximum number of surfels tracked by this cache.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Current cache configuration.
    #[must_use]
    pub fn config(&self) -> WorldSplatRadianceCacheConfig {
        self.config
    }

    /// Persistent GPU storage buffer holding per-splat `[r, g, b, confidence]` world-space radiance.
    #[must_use]
    pub fn cached_radiance_buffer(&self) -> &wgpu::Buffer {
        &self.cached_radiance_buf
    }

    /// Total GPU-resident buffer bytes owned by this cache (`nrc_in + base + ema`).
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        3 * (self.capacity as u64) * (std::mem::size_of::<[f32; 4]>() as u64)
    }

    /// Snapshot each surfel's intrinsic `emissive_rgb` before indirect radiance caching begins
    /// so repeated NRC updates preserve intrinsic emission without drift, and zero-reset EMA state.
    pub fn seed_base_emissive(&mut self, queue: &wgpu::Queue, splats: &[RelightableCausalSplat48]) {
        let count = splats.len().min(self.capacity as usize);
        let mut base_vec4 = Vec::with_capacity(count);
        for (i, s) in splats.iter().take(count).enumerate() {
            let em = s.emissive_rgb();
            self.cpu_base_emissive[i] = em;
            self.cpu_radiance[i] = [0.0; 4];
            base_vec4.push([em[0], em[1], em[2], 0.0]);
        }
        if !base_vec4.is_empty() {
            queue.write_buffer(&self.base_emissive_buf, 0, bytemuck::cast_slice(&base_vec4));
            let zeros = vec![[0.0f32; 4]; count];
            queue.write_buffer(&self.cached_radiance_buf, 0, bytemuck::cast_slice(&zeros));
        }
    }

    /// Encode a 100% GPU-resident update reading incoming NRC indirect radiance directly from
    /// `nrc_indirect_buf` (`array<vec4<f32>>`) and updating `splats_buf` in-place (zero CPU copy).
    ///
    /// Allocates an immutable per-dispatch uniform buffer so multiple `encode_update_from_nrc_buffer`
    /// calls recorded into the same `CommandEncoder` before `queue.submit` each preserve their own
    /// exact `count` and `config` parameters.
    pub fn encode_update_from_nrc_buffer(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        splats_buf: &wgpu::Buffer,
        nrc_indirect_buf: &wgpu::Buffer,
        count: u32,
    ) {
        let active = count.min(self.capacity);
        if active == 0 {
            return;
        }
        let u = WorldSplatRadianceCacheUniforms {
            count_flags: [active, 0, 0, 0],
            params: [self.config.ema_alpha, self.config.max_radiance, 0.0, 0.0],
        };
        let dispatch_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world_splat_radiance_cache_dispatch_uniform"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world_splat_radiance_cache_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dispatch_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nrc_indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.base_emissive_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.cached_radiance_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: splats_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_update_splat_radiance_from_nrc_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(active.div_ceil(64), 1, 1);
    }

    /// Upload incoming per-splat NRC indirect radiance samples (`[r, g, b, weight]`) and dispatch
    /// `cs_update_splat_radiance_from_nrc` to update `splats_buf` in-place with zero readbacks.
    pub fn update_splat_radiance_from_nrc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats_buf: &wgpu::Buffer,
        nrc_indirect_rgba: &[[f32; 4]],
    ) {
        let active = nrc_indirect_rgba.len().min(self.capacity as usize);
        if active == 0 {
            return;
        }
        queue.write_buffer(
            &self.nrc_in_buf,
            0,
            bytemuck::cast_slice(&nrc_indirect_rgba[..active]),
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("world_splat_radiance_cache_enc"),
        });
        self.encode_update_from_nrc_buffer(
            device,
            queue,
            &mut enc,
            splats_buf,
            &self.nrc_in_buf,
            active as u32,
        );
        queue.submit(std::iter::once(enc.finish()));
    }

    /// Deterministic CPU reference mirror of `cs_update_splat_radiance_from_nrc`, updating
    /// `splats[i].emissive_rg11b10` in-place.
    pub fn update_splats_cpu(
        &mut self,
        splats: &mut [RelightableCausalSplat48],
        nrc_indirect_rgba: &[[f32; 4]],
    ) {
        let sanitize = |v: f32, max_val: f32| -> f32 {
            if !v.is_finite() || v <= 0.0 {
                0.0
            } else {
                v.min(max_val)
            }
        };
        let max_rad = sanitize(self.config.max_radiance, 65024.0);
        let ema_alpha = sanitize(self.config.ema_alpha, 1.0).clamp(0.0, 1.0);
        let active = splats
            .len()
            .min(nrc_indirect_rgba.len())
            .min(self.capacity as usize);

        for i in 0..active {
            let prev = self.cpu_radiance[i];
            let prev_rgb = [
                sanitize(prev[0], max_rad),
                sanitize(prev[1], max_rad),
                sanitize(prev[2], max_rad),
            ];
            let prev_count = sanitize(prev[3], 65535.0);

            let inc = nrc_indirect_rgba[i];
            let sample_w = sanitize(inc[3], 1.0);
            let nrc_rgb = [
                sanitize(inc[0], max_rad),
                sanitize(inc[1], max_rad),
                sanitize(inc[2], max_rad),
            ];

            let (next_rgb, next_count) = if sample_w > 0.0 {
                let rgb = if prev_count <= 0.0 {
                    nrc_rgb
                } else {
                    let a = (ema_alpha * sample_w).clamp(0.0, 1.0);
                    [
                        prev_rgb[0] + (nrc_rgb[0] - prev_rgb[0]) * a,
                        prev_rgb[1] + (nrc_rgb[1] - prev_rgb[1]) * a,
                        prev_rgb[2] + (nrc_rgb[2] - prev_rgb[2]) * a,
                    ]
                };
                (rgb, (prev_count + sample_w).min(65535.0))
            } else {
                (prev_rgb, prev_count)
            };

            self.cpu_radiance[i] = [next_rgb[0], next_rgb[1], next_rgb[2], next_count];
            let base = self.cpu_base_emissive[i];
            let total_em = [
                sanitize(base[0], 65024.0) + next_rgb[0],
                sanitize(base[1], 65024.0) + next_rgb[1],
                sanitize(base[2], 65024.0) + next_rgb[2],
            ];
            splats[i].emissive_rg11b10 = pack_rg11b10f(total_em);
        }
    }
}

/// Update `splats` in-place with cached world-space NRC indirect radiance via `cache` (CPU mirror).
pub fn update_splat_radiance_from_nrc(
    cache: &mut WorldSplatRadianceCache,
    splats: &mut [RelightableCausalSplat48],
    nrc_indirect_rgba: &[[f32; 4]],
) {
    cache.update_splats_cpu(splats, nrc_indirect_rgba);
}

impl BinnedRadixRasterizer {
    fn new(device: &wgpu::Device) -> Self {
        let [
            (_, src_count),
            (_, src_scan),
            (_, src_build),
            (_, src_emit),
            (_, src_hist),
            (_, src_scatter),
            (_, src_range),
            (_, src_raster),
        ] = splats_lsd_radix_pass_wgsl_modules();
        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let mod_count = mk_mod("splats_radix_count_wgsl", &src_count);
        let mod_scan = mk_mod("splats_radix_scan_wgsl", &src_scan);
        let mod_build = mk_mod("splats_radix_build_wgsl", &src_build);
        let mod_emit = mk_mod("splats_radix_emit_wgsl", &src_emit);
        let mod_hist = mk_mod("splats_radix_hist_wgsl", &src_hist);
        let mod_scatter = mk_mod("splats_radix_scatter_wgsl", &src_scatter);
        let mod_range = mk_mod("splats_radix_range_wgsl", &src_range);
        let mod_raster = mk_mod("splats_radix_raster_wgsl", &src_raster);

        let count_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_count_tiles_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
            ],
        });
        let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_blelloch_scan_bgl"),
            entries: &[
                bgl_uniform(10, false),
                bgl_storage(11, false),
                bgl_storage(12, false),
                bgl_storage(13, true),
            ],
        });
        let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_build_indirect_bgl"),
            entries: &[
                bgl_uniform(20, false),
                bgl_storage(21, true),
                bgl_storage(22, false),
                bgl_storage(23, false),
                bgl_storage(24, false),
                bgl_storage(25, false),
                bgl_storage(26, false),
            ],
        });
        let emit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_emit_pairs_bgl"),
            entries: &[
                bgl_uniform(30, false),
                bgl_storage(31, true),
                bgl_storage(32, true),
                bgl_storage(33, true),
                bgl_storage(34, false),
            ],
        });
        let hist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_radix_hist_bgl"),
            entries: &[
                bgl_uniform(40, true),
                bgl_storage(41, true),
                bgl_storage(42, true),
                bgl_storage(43, false),
            ],
        });
        let scatter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_radix_scatter_bgl"),
            entries: &[
                bgl_uniform(50, true),
                bgl_storage(51, true),
                bgl_storage(52, true),
                bgl_storage(53, true),
                bgl_storage(54, false),
            ],
        });
        let range_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_tile_ranges_bgl"),
            entries: &[
                bgl_uniform(60, false),
                bgl_storage(61, true),
                bgl_storage(62, true),
                bgl_storage(63, false),
            ],
        });
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats_binned_raster_bgl"),
            entries: &[
                bgl_uniform(70, false),
                bgl_storage(71, true),
                bgl_storage(72, true),
                bgl_storage(73, true),
                bgl_storage(74, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 75,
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

        let make_pipe = |label: &str,
                         module: &wgpu::ShaderModule,
                         entry: &str,
                         bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let mut pass_bytes = vec![0u8; 4 * SORT_STEP_STRIDE_BYTES];
        for pass in 0..4usize {
            let off = pass * SORT_STEP_STRIDE_BYTES;
            let u = RadixPassUniforms {
                shift: (pass as u32) * 8,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let raw = bytemuck::bytes_of(&u);
            pass_bytes[off..off + raw.len()].copy_from_slice(raw);
        }
        let radix_pass_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splats_radix_pass_uniforms"),
            contents: &pass_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dummy_visbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splats_dummy_visbuf"),
            contents: bytemuck::cast_slice(&[0xFFFF_FFFFu32, 0xFFFF_FFFFu32]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            pipe_count_tiles: make_pipe(
                "cs_count_splat_tiles",
                &mod_count,
                "cs_count_splat_tiles",
                &count_bgl,
            ),
            pipe_blelloch_scan: make_pipe(
                "cs_blelloch_scan_blocks",
                &mod_scan,
                "cs_blelloch_scan_blocks",
                &scan_bgl,
            ),
            pipe_blelloch_add: make_pipe(
                "cs_blelloch_add_offsets",
                &mod_scan,
                "cs_blelloch_add_offsets",
                &scan_bgl,
            ),
            pipe_build_indirect: make_pipe(
                "cs_build_pair_indirect",
                &mod_build,
                "cs_build_pair_indirect",
                &build_bgl,
            ),
            pipe_emit_pairs: make_pipe(
                "cs_emit_tile_pairs",
                &mod_emit,
                "cs_emit_tile_pairs",
                &emit_bgl,
            ),
            pipe_radix_hist: make_pipe(
                "cs_radix_histogram",
                &mod_hist,
                "cs_radix_histogram",
                &hist_bgl,
            ),
            pipe_radix_scatter: make_pipe(
                "cs_radix_scatter",
                &mod_scatter,
                "cs_radix_scatter",
                &scatter_bgl,
            ),
            pipe_clear_ranges: make_pipe(
                "cs_clear_tile_ranges",
                &mod_range,
                "cs_clear_tile_ranges",
                &range_bgl,
            ),
            pipe_find_ranges: make_pipe(
                "cs_find_tile_ranges",
                &mod_range,
                "cs_find_tile_ranges",
                &range_bgl,
            ),
            pipe_raster_binned: make_pipe(
                "cs_raster_binned_splats_visbuf",
                &mod_raster,
                "cs_raster_binned_splats_visbuf",
                &raster_bgl,
            ),
            count_bgl,
            scan_bgl,
            build_bgl,
            emit_bgl,
            hist_bgl,
            scatter_bgl,
            range_bgl,
            raster_bgl,
            radix_pass_buf,
            dummy_visbuf,
            cache: Mutex::new(None),
        }
    }

    fn alloc_count(&self) -> u64 {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |c| c.alloc_count)
    }

    fn mk_scan_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        u_buf: &wgpu::Buffer,
        data: &wgpu::Buffer,
        sums: &wgpu::Buffer,
        meta_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.scan_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: meta_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn mk_hist_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        meta_buf: &wgpu::Buffer,
        keys: &wgpu::Buffer,
        histograms_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let pass_size = wgpu::BufferSize::new(std::mem::size_of::<RadixPassUniforms>() as u64);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.hist_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 40,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.radix_pass_buf,
                        offset: 0,
                        size: pass_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 41,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 42,
                    resource: keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 43,
                    resource: histograms_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn mk_scat_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        meta_buf: &wgpu::Buffer,
        keys_in: &wgpu::Buffer,
        histograms_buf: &wgpu::Buffer,
        keys_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let pass_size = wgpu::BufferSize::new(std::mem::size_of::<RadixPassUniforms>() as u64);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.scatter_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 50,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.radix_pass_buf,
                        offset: 0,
                        size: pass_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 51,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 52,
                    resource: keys_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 53,
                    resource: histograms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 54,
                    resource: keys_out.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_build_bg(
        &self,
        device: &wgpu::Device,
        build_u_buf: &wgpu::Buffer,
        tile_counts_buf: &wgpu::Buffer,
        meta_buf: &wgpu::Buffer,
        pair_indirect_buf: &wgpu::Buffer,
        emit_indirect_buf: &wgpu::Buffer,
        hist_scan_indirect_buf: &wgpu::Buffer,
        hist_sum_scan_indirect_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_build_bg"),
            layout: &self.build_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: build_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: tile_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: pair_indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: emit_indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: hist_scan_indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: hist_sum_scan_indirect_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn mk_range_bg(
        &self,
        device: &wgpu::Device,
        build_u_buf: &wgpu::Buffer,
        meta_buf: &wgpu::Buffer,
        pairs_a_buf: &wgpu::Buffer,
        tile_ranges_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_range_bg"),
            layout: &self.range_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 60,
                    resource: build_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 61,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 62,
                    resource: pairs_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 63,
                    resource: tile_ranges_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_cache<'a>(
        &self,
        slot: &'a mut Option<BinnedRadixCache>,
        device: &wgpu::Device,
        queue_opt: Option<&wgpu::Queue>,
        splat_count: u32,
        max_pairs: u32,
        tiles_x: u32,
        tiles_y: u32,
    ) -> &'a mut BinnedRadixCache {
        let num_tiles = (tiles_x * tiles_y).max(1);
        let count_len = splat_count + 1;
        let count_blocks = count_len.div_ceil(512).max(1);
        let build_vals = (splat_count, max_pairs, tiles_x, tiles_y);

        let mk_rw = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let mk_scan_u = |label: &str, count: u32, mode: u32| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&RadixScanUniforms {
                    count,
                    use_meta_hist: mode,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };

        let cache = slot.get_or_insert_with(|| {
            let splat_cap = splat_count.max(1);
            let max_pairs_cap = max_pairs.max(4096);
            let num_tiles_cap = num_tiles.max(1);
            let cap_count_len = splat_cap + 1;
            let cap_count_blocks = cap_count_len.div_ceil(512).max(1);
            let max_wgs = max_pairs_cap.div_ceil(256).max(1);
            let max_hist_len = 256 * max_wgs;
            let max_hist_blocks = max_hist_len.div_ceil(512).max(1);
            let max_super_blocks = max_hist_blocks.div_ceil(512).max(1);

            let tile_counts_buf = mk_rw(
                "radix_tile_counts",
                u64::from(cap_count_len) * 4,
                wgpu::BufferUsages::empty(),
            );
            let count_sums_buf = mk_rw(
                "radix_count_sums",
                u64::from(cap_count_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            let dummy_sums_buf = mk_rw("radix_dummy_sums", 16, wgpu::BufferUsages::empty());
            let meta_buf = mk_rw(
                "radix_dispatch_meta",
                std::mem::size_of::<RadixDispatchMeta>() as u64,
                wgpu::BufferUsages::COPY_SRC,
            );
            let pair_indirect_buf = mk_rw("radix_pair_indirect", 16, wgpu::BufferUsages::INDIRECT);
            let emit_indirect_buf = mk_rw("radix_emit_indirect", 16, wgpu::BufferUsages::INDIRECT);
            let hist_scan_indirect_buf =
                mk_rw("radix_hist_scan_indirect", 16, wgpu::BufferUsages::INDIRECT);
            let hist_sum_scan_indirect_buf = mk_rw(
                "radix_hist_sum_scan_indirect",
                16,
                wgpu::BufferUsages::INDIRECT,
            );
            let pairs_a_buf = mk_rw(
                "radix_pairs_a",
                u64::from(max_pairs_cap) * 8,
                wgpu::BufferUsages::empty(),
            );
            let pairs_b_buf = mk_rw(
                "radix_pairs_b",
                u64::from(max_pairs_cap) * 8,
                wgpu::BufferUsages::empty(),
            );
            let histograms_buf = mk_rw(
                "radix_histograms",
                u64::from(max_hist_len) * 4,
                wgpu::BufferUsages::empty(),
            );
            let hist_sums_buf = mk_rw(
                "radix_hist_sums",
                u64::from(max_hist_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            let hist_super_sums_buf = mk_rw(
                "radix_hist_super_sums",
                u64::from(max_super_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            let tile_ranges_buf = mk_rw(
                "radix_tile_ranges",
                u64::from(num_tiles_cap) * 8,
                wgpu::BufferUsages::empty(),
            );

            let scan_count_u = mk_scan_u("radix_scan_count_u", count_len, 0);
            let scan_count_sums_u = mk_scan_u("radix_scan_count_sums_u", count_blocks, 0);
            let scan_hist_u = mk_scan_u("radix_scan_hist_u", 0, 1);
            let scan_hist_sums_u = mk_scan_u("radix_scan_hist_sums_u", 0, 2);
            let scan_hist_super_u = mk_scan_u("radix_scan_hist_super_u", 0, 3);
            let build_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("radix_build_u"),
                contents: bytemuck::bytes_of(&RadixBuildUniforms {
                    splat_count,
                    max_pairs,
                    tiles_x,
                    tiles_y,
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

            let scan_count_bg = self.mk_scan_bg(
                device,
                "scan_count_bg",
                &scan_count_u,
                &tile_counts_buf,
                &count_sums_buf,
                &meta_buf,
            );
            let scan_count_sums_bg = self.mk_scan_bg(
                device,
                "scan_count_sums_bg",
                &scan_count_sums_u,
                &count_sums_buf,
                &dummy_sums_buf,
                &meta_buf,
            );
            let scan_hist_bg = self.mk_scan_bg(
                device,
                "scan_hist_bg",
                &scan_hist_u,
                &histograms_buf,
                &hist_sums_buf,
                &meta_buf,
            );
            let scan_hist_sums_bg = self.mk_scan_bg(
                device,
                "scan_hist_sums_bg",
                &scan_hist_sums_u,
                &hist_sums_buf,
                &hist_super_sums_buf,
                &meta_buf,
            );
            let scan_hist_super_bg = self.mk_scan_bg(
                device,
                "scan_hist_super_bg",
                &scan_hist_super_u,
                &hist_super_sums_buf,
                &dummy_sums_buf,
                &meta_buf,
            );
            let build_bg = self.mk_build_bg(
                device,
                &build_u_buf,
                &tile_counts_buf,
                &meta_buf,
                &pair_indirect_buf,
                &emit_indirect_buf,
                &hist_scan_indirect_buf,
                &hist_sum_scan_indirect_buf,
            );
            let hist_a_bg =
                self.mk_hist_bg(device, "radix_hist_a", &meta_buf, &pairs_a_buf, &histograms_buf);
            let hist_b_bg =
                self.mk_hist_bg(device, "radix_hist_b", &meta_buf, &pairs_b_buf, &histograms_buf);
            let scat_ab_bg = self.mk_scat_bg(
                device,
                "radix_scat_ab",
                &meta_buf,
                &pairs_a_buf,
                &histograms_buf,
                &pairs_b_buf,
            );
            let scat_ba_bg = self.mk_scat_bg(
                device,
                "radix_scat_ba",
                &meta_buf,
                &pairs_b_buf,
                &histograms_buf,
                &pairs_a_buf,
            );
            let range_bg = self.mk_range_bg(
                device,
                &build_u_buf,
                &meta_buf,
                &pairs_a_buf,
                &tile_ranges_buf,
            );

            BinnedRadixCache {
                splat_cap,
                max_pairs_cap,
                num_tiles_cap,
                scratch_gen: 1,
                alloc_count: 1,
                last_count_len: count_len,
                last_count_blocks: count_blocks,
                last_build: build_vals,
                dummy_sums_buf,
                meta_buf,
                pair_indirect_buf,
                emit_indirect_buf,
                hist_scan_indirect_buf,
                hist_sum_scan_indirect_buf,
                scan_count_u,
                scan_count_sums_u,
                scan_hist_u,
                scan_hist_sums_u,
                scan_hist_super_u,
                build_u_buf,
                tile_counts_buf,
                count_sums_buf,
                pairs_a_buf,
                pairs_b_buf,
                histograms_buf,
                hist_sums_buf,
                hist_super_sums_buf,
                tile_ranges_buf,
                scan_count_bg,
                scan_count_sums_bg,
                scan_hist_bg,
                scan_hist_sums_bg,
                scan_hist_super_bg,
                build_bg,
                hist_a_bg,
                hist_b_bg,
                scat_ab_bg,
                scat_ba_bg,
                range_bg,
                ext_key: None,
                count_bg: None,
                emit_bg: None,
                raster_bg: None,
            }
        });

        let mut grew_splat = false;
        let mut grew_pairs = false;
        let mut grew_tiles = false;

        if splat_count > cache.splat_cap {
            let new_cap = splat_count.next_power_of_two();
            let cap_count_len = new_cap + 1;
            let cap_count_blocks = cap_count_len.div_ceil(512).max(1);
            cache.tile_counts_buf = mk_rw(
                "radix_tile_counts",
                u64::from(cap_count_len) * 4,
                wgpu::BufferUsages::empty(),
            );
            cache.count_sums_buf = mk_rw(
                "radix_count_sums",
                u64::from(cap_count_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            cache.splat_cap = new_cap;
            grew_splat = true;
        }
        if max_pairs > cache.max_pairs_cap {
            let new_cap = max_pairs.next_power_of_two().max(4096);
            let max_wgs = new_cap.div_ceil(256).max(1);
            let max_hist_len = 256 * max_wgs;
            let max_hist_blocks = max_hist_len.div_ceil(512).max(1);
            let max_super_blocks = max_hist_blocks.div_ceil(512).max(1);
            cache.pairs_a_buf = mk_rw(
                "radix_pairs_a",
                u64::from(new_cap) * 8,
                wgpu::BufferUsages::empty(),
            );
            cache.pairs_b_buf = mk_rw(
                "radix_pairs_b",
                u64::from(new_cap) * 8,
                wgpu::BufferUsages::empty(),
            );
            cache.histograms_buf = mk_rw(
                "radix_histograms",
                u64::from(max_hist_len) * 4,
                wgpu::BufferUsages::empty(),
            );
            cache.hist_sums_buf = mk_rw(
                "radix_hist_sums",
                u64::from(max_hist_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            cache.hist_super_sums_buf = mk_rw(
                "radix_hist_super_sums",
                u64::from(max_super_blocks) * 4,
                wgpu::BufferUsages::empty(),
            );
            cache.max_pairs_cap = new_cap;
            grew_pairs = true;
        }
        if num_tiles > cache.num_tiles_cap {
            let new_cap = num_tiles.next_power_of_two().max(1);
            cache.tile_ranges_buf = mk_rw(
                "radix_tile_ranges",
                u64::from(new_cap) * 8,
                wgpu::BufferUsages::empty(),
            );
            cache.num_tiles_cap = new_cap;
            grew_tiles = true;
        }

        let mut scan_count_u_dirty = false;
        let mut scan_sums_u_dirty = false;
        let mut build_u_dirty = false;

        if cache.last_count_len != count_len {
            let u = RadixScanUniforms {
                count: count_len,
                use_meta_hist: 0,
                _pad0: 0,
                _pad1: 0,
            };
            if let Some(q) = queue_opt {
                q.write_buffer(&cache.scan_count_u, 0, bytemuck::bytes_of(&u));
            } else {
                cache.scan_count_u = mk_scan_u("radix_scan_count_u", count_len, 0);
                scan_count_u_dirty = true;
            }
            cache.last_count_len = count_len;
        }
        if cache.last_count_blocks != count_blocks {
            let u = RadixScanUniforms {
                count: count_blocks,
                use_meta_hist: 0,
                _pad0: 0,
                _pad1: 0,
            };
            if let Some(q) = queue_opt {
                q.write_buffer(&cache.scan_count_sums_u, 0, bytemuck::bytes_of(&u));
            } else {
                cache.scan_count_sums_u = mk_scan_u("radix_scan_count_sums_u", count_blocks, 0);
                scan_sums_u_dirty = true;
            }
            cache.last_count_blocks = count_blocks;
        }
        if cache.last_build != build_vals {
            let u = RadixBuildUniforms {
                splat_count,
                max_pairs,
                tiles_x,
                tiles_y,
            };
            if let Some(q) = queue_opt {
                q.write_buffer(&cache.build_u_buf, 0, bytemuck::bytes_of(&u));
            } else {
                cache.build_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("radix_build_u"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
                build_u_dirty = true;
            }
            cache.last_build = build_vals;
        }

        if grew_splat || scan_count_u_dirty {
            cache.scan_count_bg = self.mk_scan_bg(
                device,
                "scan_count_bg",
                &cache.scan_count_u,
                &cache.tile_counts_buf,
                &cache.count_sums_buf,
                &cache.meta_buf,
            );
        }
        if grew_splat || scan_sums_u_dirty {
            cache.scan_count_sums_bg = self.mk_scan_bg(
                device,
                "scan_count_sums_bg",
                &cache.scan_count_sums_u,
                &cache.count_sums_buf,
                &cache.dummy_sums_buf,
                &cache.meta_buf,
            );
        }
        if grew_splat || build_u_dirty {
            cache.build_bg = self.mk_build_bg(
                device,
                &cache.build_u_buf,
                &cache.tile_counts_buf,
                &cache.meta_buf,
                &cache.pair_indirect_buf,
                &cache.emit_indirect_buf,
                &cache.hist_scan_indirect_buf,
                &cache.hist_sum_scan_indirect_buf,
            );
        }
        if grew_pairs {
            cache.scan_hist_bg = self.mk_scan_bg(
                device,
                "scan_hist_bg",
                &cache.scan_hist_u,
                &cache.histograms_buf,
                &cache.hist_sums_buf,
                &cache.meta_buf,
            );
            cache.scan_hist_sums_bg = self.mk_scan_bg(
                device,
                "scan_hist_sums_bg",
                &cache.scan_hist_sums_u,
                &cache.hist_sums_buf,
                &cache.hist_super_sums_buf,
                &cache.meta_buf,
            );
            cache.scan_hist_super_bg = self.mk_scan_bg(
                device,
                "scan_hist_super_bg",
                &cache.scan_hist_super_u,
                &cache.hist_super_sums_buf,
                &cache.dummy_sums_buf,
                &cache.meta_buf,
            );
            cache.hist_a_bg = self.mk_hist_bg(
                device,
                "radix_hist_a",
                &cache.meta_buf,
                &cache.pairs_a_buf,
                &cache.histograms_buf,
            );
            cache.hist_b_bg = self.mk_hist_bg(
                device,
                "radix_hist_b",
                &cache.meta_buf,
                &cache.pairs_b_buf,
                &cache.histograms_buf,
            );
            cache.scat_ab_bg = self.mk_scat_bg(
                device,
                "radix_scat_ab",
                &cache.meta_buf,
                &cache.pairs_a_buf,
                &cache.histograms_buf,
                &cache.pairs_b_buf,
            );
            cache.scat_ba_bg = self.mk_scat_bg(
                device,
                "radix_scat_ba",
                &cache.meta_buf,
                &cache.pairs_b_buf,
                &cache.histograms_buf,
                &cache.pairs_a_buf,
            );
        }
        if grew_pairs || grew_tiles || build_u_dirty {
            cache.range_bg = self.mk_range_bg(
                device,
                &cache.build_u_buf,
                &cache.meta_buf,
                &cache.pairs_a_buf,
                &cache.tile_ranges_buf,
            );
        }
        if grew_splat || grew_pairs || grew_tiles {
            cache.scratch_gen += 1;
            cache.alloc_count += 1;
            cache.ext_key = None;
        }
        cache
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bin_sort_raster(
        &self,
        device: &wgpu::Device,
        queue_opt: Option<&wgpu::Queue>,
        encoder: &mut wgpu::CommandEncoder,
        cam_buf: &wgpu::Buffer,
        cam_u: &SplatCameraUniforms,
        projected_buf: &wgpu::Buffer,
        visbuf_opt: Option<(&wgpu::Buffer, Option<NonZeroU64>)>,
        hdr_view: &wgpu::TextureView,
        max_pairs: u32,
        ext_key_opt: Option<(u64, u64, (u64, u64), u64)>,
    ) -> BinnedRadixScratch {
        let splat_count = cam_u.splat_count;
        let max_pairs = max_pairs.max(4096);
        let tiles_x = cam_u.width.div_ceil(CAUSAL_SPLAT_TILE_DIM);
        let tiles_y = cam_u.height.div_ceil(CAUSAL_SPLAT_TILE_DIM);
        let num_tiles = (tiles_x * tiles_y).max(1);
        let count_len = splat_count + 1;
        let count_blocks = count_len.div_ceil(512).max(1);

        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let cache = self.ensure_cache(
            &mut guard,
            device,
            queue_opt,
            splat_count,
            max_pairs,
            tiles_x,
            tiles_y,
        );

        let vis_binding = match visbuf_opt {
            Some((buf, exact_size)) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: 0,
                size: exact_size,
            }),
            None => self.dummy_visbuf.as_entire_binding(),
        };

        let mk_ext_bgs = || {
            let count_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_count_bg"),
                layout: &self.count_bgl,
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
                        resource: cache.tile_counts_buf.as_entire_binding(),
                    },
                ],
            });
            let emit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_emit_bg"),
                layout: &self.emit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 30,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 31,
                        resource: projected_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 32,
                        resource: cache.tile_counts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 33,
                        resource: cache.meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 34,
                        resource: cache.pairs_a_buf.as_entire_binding(),
                    },
                ],
            });
            let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix_binned_raster_bg"),
                layout: &self.raster_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 70,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 71,
                        resource: projected_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 72,
                        resource: cache.pairs_a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 73,
                        resource: cache.tile_ranges_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 74,
                        resource: vis_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 75,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                ],
            });
            (count_bg, emit_bg, raster_bg)
        };

        let transient_bgs;
        let (count_bg, emit_bg, raster_bg) = if let Some((cam_gen, proj_gen, vis_key, hdr_gen)) =
            ext_key_opt
        {
            let full_key = RadixExternalBindKey {
                cam_gen,
                proj_gen,
                vis_key,
                hdr_gen,
                scratch_gen: cache.scratch_gen,
            };
            if cache.ext_key != Some(full_key) {
                let (c, e, r) = mk_ext_bgs();
                cache.count_bg = Some(c);
                cache.emit_bg = Some(e);
                cache.raster_bg = Some(r);
                cache.ext_key = Some(full_key);
            }
            (
                cache.count_bg.as_ref().expect("cached count_bg"),
                cache.emit_bg.as_ref().expect("cached emit_bg"),
                cache.raster_bg.as_ref().expect("cached raster_bg"),
            )
        } else {
            transient_bgs = mk_ext_bgs();
            (&transient_bgs.0, &transient_bgs.1, &transient_bgs.2)
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splats_lsd_radix_binned_pass"),
                timestamp_writes: None,
            });

            // 1. Count splat tile overlaps + Blelloch scan
            pass.set_pipeline(&self.pipe_count_tiles);
            pass.set_bind_group(0, count_bg, &[]);
            pass.dispatch_workgroups(count_len.div_ceil(64), 1, 1);

            pass.set_pipeline(&self.pipe_blelloch_scan);
            pass.set_bind_group(0, &cache.scan_count_bg, &[]);
            pass.dispatch_workgroups(count_blocks, 1, 1);

            if count_blocks > 1 {
                pass.set_pipeline(&self.pipe_blelloch_scan);
                pass.set_bind_group(0, &cache.scan_count_sums_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipe_blelloch_add);
                pass.set_bind_group(0, &cache.scan_count_bg, &[]);
                pass.dispatch_workgroups(count_blocks, 1, 1);
            }

            // 2. Build indirect args & emit (tile_id, log_depth_u14) pairs
            pass.set_pipeline(&self.pipe_build_indirect);
            pass.set_bind_group(0, &cache.build_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipe_emit_pairs);
            pass.set_bind_group(0, emit_bg, &[]);
            pass.dispatch_workgroups_indirect(&cache.emit_indirect_buf, 0);

            // 3. 4-pass 8-bit GPU LSD Radix Sort (bits 0..8, 8..16, 16..24, 24..32)
            for pass_idx in 0..4usize {
                let dyn_off = (pass_idx * SORT_STEP_STRIDE_BYTES) as u32;
                let (h_bg, s_bg) = if pass_idx % 2 == 0 {
                    (&cache.hist_a_bg, &cache.scat_ab_bg)
                } else {
                    (&cache.hist_b_bg, &cache.scat_ba_bg)
                };

                pass.set_pipeline(&self.pipe_radix_hist);
                pass.set_bind_group(0, h_bg, &[dyn_off]);
                pass.dispatch_workgroups_indirect(&cache.pair_indirect_buf, 0);

                // 3-level indirect Blelloch prefix sum on 256 * num_wgs histogram
                pass.set_pipeline(&self.pipe_blelloch_scan);
                pass.set_bind_group(0, &cache.scan_hist_bg, &[]);
                pass.dispatch_workgroups_indirect(&cache.hist_scan_indirect_buf, 0);

                pass.set_pipeline(&self.pipe_blelloch_scan);
                pass.set_bind_group(0, &cache.scan_hist_sums_bg, &[]);
                pass.dispatch_workgroups_indirect(&cache.hist_sum_scan_indirect_buf, 0);

                pass.set_pipeline(&self.pipe_blelloch_scan);
                pass.set_bind_group(0, &cache.scan_hist_super_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipe_blelloch_add);
                pass.set_bind_group(0, &cache.scan_hist_sums_bg, &[]);
                pass.dispatch_workgroups_indirect(&cache.hist_sum_scan_indirect_buf, 0);

                pass.set_pipeline(&self.pipe_blelloch_add);
                pass.set_bind_group(0, &cache.scan_hist_bg, &[]);
                pass.dispatch_workgroups_indirect(&cache.hist_scan_indirect_buf, 0);

                pass.set_pipeline(&self.pipe_radix_scatter);
                pass.set_bind_group(0, s_bg, &[dyn_off]);
                pass.dispatch_workgroups_indirect(&cache.pair_indirect_buf, 0);
            }

            // 4. Find per-tile ranges & rasterize binned tiles with VisPixel64 depth test
            pass.set_pipeline(&self.pipe_clear_ranges);
            pass.set_bind_group(0, &cache.range_bg, &[]);
            pass.dispatch_workgroups((num_tiles * 2).div_ceil(64), 1, 1);

            pass.set_pipeline(&self.pipe_find_ranges);
            pass.set_bind_group(0, &cache.range_bg, &[]);
            pass.dispatch_workgroups_indirect(&cache.pair_indirect_buf, 0);

            pass.set_pipeline(&self.pipe_raster_binned);
            pass.set_bind_group(0, raster_bg, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        BinnedRadixScratch {
            meta_buf: cache.meta_buf.clone(),
        }
    }
}

/// Compiled `wgpu 30` compute pipelines for 4D Gaussian Causal Field Splats using
/// 4-pass 8-bit GPU LSD Radix Sort + Tile-Prefix Binning + `VisPixel64` depth testing.
#[derive(Debug)]
pub struct CausalGaussianSplatPipeline {
    advect_bgl: wgpu::BindGroupLayout,
    project_bgl: wgpu::BindGroupLayout,
    pipe_advect: wgpu::ComputePipeline,
    pipe_project: wgpu::ComputePipeline,
    binned: BinnedRadixRasterizer,
}

impl CausalGaussianSplatPipeline {
    /// Compile the per-pass WGSL shader modules (`<= 6` storage buffers/stage) and binned LSD
    /// radix sort pipelines on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let [(_, src_advect), (_, src_project), _, _] =
            causal_gaussian_splats_pass_wgsl_modules();
        let mod_advect = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("causal_splats_advect_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_advect.into()),
        });
        let mod_project = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("causal_splats_project_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_project.into()),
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

        let make_pipe = |label: &str,
                         module: &wgpu::ShaderModule,
                         entry: &str,
                         bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_advect = make_pipe(
            "cs_advect_causal_splats",
            &mod_advect,
            "cs_advect_causal_splats",
            &advect_bgl,
        );
        let pipe_project = make_pipe(
            "cs_project_splats",
            &mod_project,
            "cs_project_splats",
            &project_bgl,
        );
        let binned = BinnedRadixRasterizer::new(device);

        Self {
            advect_bgl,
            project_bgl,
            pipe_advect,
            pipe_project,
            binned,
        }
    }

    /// Encode one full GPU frame with **zero synchronous CPU readback stalls** (steady-frame path).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_zero_readback(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        splat_buf: &wgpu::Buffer,
        anchor_buf: &wgpu::Buffer,
        field_uniforms: &CausalFieldUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        visbuf_opt: Option<&wgpu::Buffer>,
        hdr_view: &wgpu::TextureView,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer, RadixDispatchMetaBuffers), RenderHardwareError> {
        let width = width.max(1);
        let height = height.max(1);
        let splat_count = field_uniforms.splat_count.max(1);
        let cam_u = SplatCameraUniforms::from_camera(camera, width, height, splat_count);

        let field_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_field_u"),
            contents: bytemuck::bytes_of(field_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_cam_u"),
            contents: bytemuck::bytes_of(&cam_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_projected"),
            size: (splat_count as u64) * (std::mem::size_of::<ProjectedCausalSplat>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let depth_keys_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_depth_keys"),
            size: (cam_u.padded_count as u64) * (std::mem::size_of::<SplatDepthKey>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_counter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("causal_splats_vis_counter"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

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

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_advect_and_project_splats"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_advect);
            pass.set_bind_group(0, &advect_bg, &[]);
            pass.dispatch_workgroups(splat_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D), 1, 1);

            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, &project_bg, &[]);
            pass.dispatch_workgroups(cam_u.padded_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D), 1, 1);
        }

        let max_pairs = splat_count.saturating_mul(64).max(8192);
        let scratch = self.binned.encode_bin_sort_raster(
            device,
            None,
            encoder,
            &cam_buf,
            &cam_u,
            &projected_buf,
            visbuf_opt.map(|b| (b, None)),
            hdr_view,
            max_pairs,
            None,
        );

        Ok((
            vis_counter_buf,
            projected_buf,
            RadixDispatchMetaBuffers {
                meta_buf: scratch.meta_buf,
            },
        ))
    }

    /// Execute one full GPU frame with optional `VisPixel64` depth test and read back telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_frame_with_visbuf(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[CausalGaussianSplat],
        anchors: &[CausalSplatAnchor],
        field_uniforms: &CausalFieldUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        visbuf: Option<&[u64]>,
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
        let visbuf_gpu = visbuf.map(|vb| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("causal_splats_visbuf"),
                contents: bytemuck::cast_slice(vb),
                usage: wgpu::BufferUsages::STORAGE,
            })
        });

        let hdr_tex = create_hdr_storage_tex(device, width, height, "causal_splats_hdr_rgba16f");
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("causal_splats_encoder"),
        });
        let (vis_counter_buf, _, _) = self.encode_frame_zero_readback(
            device,
            &mut encoder,
            &splat_buf,
            &anchor_buf,
            &field_u,
            camera,
            width,
            height,
            visbuf_gpu.as_ref(),
            &hdr_view,
        )?;

        let splat_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_readback"),
            size: splats_byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_splats_vis_readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (hdr_staging, padded_row, hdr_staging_bytes) =
            create_hdr_readback_buffer(device, width, height);

        encoder.copy_buffer_to_buffer(&splat_buf, 0, &splat_staging, 0, splats_byte_len as u64);
        encoder.copy_buffer_to_buffer(&vis_counter_buf, 0, &vis_staging, 0, 16);
        copy_hdr_tex_to_staging(
            &mut encoder,
            &hdr_tex,
            &hdr_staging,
            padded_row,
            width,
            height,
        );

        let gpu_start = Instant::now();
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let total_gpu_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        let splat_bytes = readback_buffer(device, &splat_staging, splats_byte_len)?;
        let advected_splats: Vec<CausalGaussianSplat> = bytemuck::cast_slice(&splat_bytes).to_vec();
        let vis_bytes = readback_buffer(device, &vis_staging, 16)?;
        let visible_splats = bytemuck::cast_slice::<u8, u32>(&vis_bytes)[0];
        let DecodedHdrReadback {
            hdr_rgba,
            total_hdr_energy,
            min_transmittance,
            max_transmittance,
        } = decode_hdr_readback(
            device,
            &hdr_staging,
            hdr_staging_bytes,
            padded_row,
            width,
            height,
        )?;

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

    /// Execute one full GPU frame: causal field advection, EWA projection, 4-pass 8-bit GPU LSD
    /// radix sort + tile-prefix binning, and binned `Rgba16Float` HDR rasterization.
    #[allow(clippy::too_many_arguments)]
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
        self.execute_frame_with_visbuf(
            device,
            queue,
            splats,
            anchors,
            field_uniforms,
            camera,
            width,
            height,
            None,
        )
    }
}

/// Handle to GPU-resident radix dispatch metadata returned by zero-readback encoding.
#[derive(Debug)]
pub struct RadixDispatchMetaBuffers {
    pub meta_buf: wgpu::Buffer,
}

/// Resident GPU handles produced by [`RelightableCausalSplatPipeline::encode_resident`].
#[derive(Clone, Debug)]
pub struct ResidentSplatFrame {
    /// Cached indirect/pair telemetry metadata buffer (`RadixDispatchMeta`).
    pub meta_buf: wgpu::Buffer,
    /// Cached `Rgba16Float` HDR output texture owned by the pipeline.
    pub hdr_tex: wgpu::Texture,
    /// Cached `TextureView` for `hdr_tex` (`STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC`).
    pub hdr_view: wgpu::TextureView,
    /// Cached GPU-resident advected `RelightableCausalSplat48` buffer.
    pub live_splats_buf: wgpu::Buffer,
    /// Active splat count encoded in this frame.
    pub splat_count: u32,
}

#[derive(Debug)]
struct CachedBuffer {
    buf: wgpu::Buffer,
    cap_bytes: u64,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdvectBgKey {
    rel_gen: u64,
    rest_gen: u64,
    live_gen: u64,
    bindings: (u64, u64),
    deltas: (u64, u64),
    cards: (u64, u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProjectBgKey {
    cam_gen: u64,
    rel_gen: u64,
    live_gen: u64,
    bindings: (u64, u64),
    deltas: (u64, u64),
    cards: (u64, u64),
    proj_gen: u64,
}

#[derive(Debug, Default)]
struct RelightableResidentCache {
    next_gen: u64,
    alloc_count: u64,
    uploaded_splat_count: u32,
    rest_buf: Option<CachedBuffer>,
    live_buf: Option<CachedBuffer>,
    bindings_buf: Option<CachedBuffer>,
    deltas_buf: Option<CachedBuffer>,
    cards_buf: Option<CachedBuffer>,
    visbuf_buf: Option<CachedBuffer>,
    projected_buf: Option<CachedBuffer>,
    rel_buf: Option<CachedBuffer>,
    cam_buf: Option<CachedBuffer>,
    splat_staging: Option<CachedBuffer>,
    meta_staging: Option<CachedBuffer>,
    hdr_staging: Option<CachedBuffer>,
    hdr_tex: Option<wgpu::Texture>,
    hdr_view: Option<wgpu::TextureView>,
    hdr_size: (u32, u32),
    hdr_gen: u64,
    advect_bg: Option<(AdvectBgKey, wgpu::BindGroup)>,
    project_bg: Option<(ProjectBgKey, wgpu::BindGroup)>,
}

impl RelightableResidentCache {
    fn bump_gen(&mut self) -> u64 {
        self.next_gen += 1;
        self.next_gen
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_buf<'a>(
        slot: &'a mut Option<CachedBuffer>,
        next_gen: &mut u64,
        alloc_count: &mut u64,
        device: &wgpu::Device,
        label: &str,
        needed_bytes: u64,
        usage: wgpu::BufferUsages,
        grow_pow2: bool,
    ) -> &'a wgpu::Buffer {
        let needed = needed_bytes.max(16);
        let needs_alloc = match slot.as_ref() {
            Some(c) => needed > c.cap_bytes,
            None => true,
        };
        if needs_alloc {
            let cap_bytes = if grow_pow2 {
                needed.next_power_of_two()
            } else {
                needed
            };
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap_bytes,
                usage,
                mapped_at_creation: false,
            });
            *next_gen += 1;
            *alloc_count += 1;
            *slot = Some(CachedBuffer {
                buf,
                cap_bytes,
                generation: *next_gen,
            });
        }
        &slot.as_ref().expect("buffer allocated").buf
    }

    fn ensure_splat_buffers(
        &mut self,
        device: &wgpu::Device,
        splat_count: usize,
    ) -> Result<(u64, u64), CausalSplatBinError> {
        let needed = (splat_count as u64)
            .checked_mul(std::mem::size_of::<RelightableCausalSplat48>() as u64)
            .ok_or(CausalSplatBinError::MisalignedLength(usize::MAX))?;
        let _ = Self::ensure_buf(
            &mut self.rest_buf,
            &mut self.next_gen,
            &mut self.alloc_count,
            device,
            "relight_rest_splats",
            needed,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            true,
        );
        let _ = Self::ensure_buf(
            &mut self.live_buf,
            &mut self.next_gen,
            &mut self.alloc_count,
            device,
            "relight_live_splats",
            needed,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            true,
        );
        Ok((
            self.rest_buf.as_ref().expect("rest_buf").generation,
            self.live_buf.as_ref().expect("live_buf").generation,
        ))
    }

    fn ensure_hdr_target(&mut self, device: &wgpu::Device, width: u32, height: u32) -> u64 {
        if self.hdr_tex.is_none() || self.hdr_size != (width, height) {
            let tex = create_hdr_storage_tex(device, width, height, "relight_hdr_rgba16f");
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.hdr_tex = Some(tex);
            self.hdr_view = Some(view);
            self.hdr_size = (width, height);
            self.hdr_gen = self.bump_gen();
            self.alloc_count += 1;
        }
        self.hdr_gen
    }
}

fn default_response_cards() -> &'static [ResponseCardGpu128] {
    static DEFAULT_CARDS: OnceLock<Vec<ResponseCardGpu128>> = OnceLock::new();
    DEFAULT_CARDS
        .get_or_init(|| foreplay_core::causal_field::ResponsePalette::curated_default().gpu_cards())
        .as_slice()
}

/// Live `wgpu 30` pipeline for `48 B` [`RelightableCausalSplat48`] with `O(clusters)`
/// [`ClusterProjectionDelta`] `F`-matrix covariance push-forward (`Sigma' = (F R S)(F R S)^T`),
/// PBR + `Haar-NRC` relighting, `RaysHouseSurface` export, and 4-pass LSD radix binned rasterization.
#[derive(Debug)]
pub struct RelightableCausalSplatPipeline {
    advect_bgl: wgpu::BindGroupLayout,
    project_bgl: wgpu::BindGroupLayout,
    export_bgl: wgpu::BindGroupLayout,
    pipe_advect: wgpu::ComputePipeline,
    pipe_project: wgpu::ComputePipeline,
    pipe_export: wgpu::ComputePipeline,
    binned: BinnedRadixRasterizer,
    resident: Mutex<RelightableResidentCache>,
}

impl RelightableCausalSplatPipeline {
    /// Compile per-pass `SPLATS_RELIGHT_WGSL` (`<= 5` storage buffers/stage) and
    /// `SPLATS_LSD_RADIX_WGSL` (`<= 6` storage buffers/stage) modules on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let [(_, src_advect), (_, src_project), (_, src_export)] =
            splats_relight_pass_wgsl_modules();
        let mod_advect = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splats_relight_advect_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_advect.into()),
        });
        let mod_project = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splats_relight_project_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_project.into()),
        });
        let mod_export = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splats_relight_export_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src_export.into()),
        });

        let advect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relight_splats_advect_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
            ],
        });
        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relight_splats_project_bgl"),
            entries: &[
                bgl_uniform(10, false),
                bgl_uniform(11, false),
                bgl_storage(12, true),
                bgl_storage(13, true),
                bgl_storage(14, true),
                bgl_storage(15, true),
                bgl_storage(16, false),
            ],
        });
        let export_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relight_splats_export_bgl"),
            entries: &[
                bgl_uniform(20, false),
                bgl_storage(21, true),
                bgl_storage(22, false),
            ],
        });

        let make_pipe = |label: &str,
                         module: &wgpu::ShaderModule,
                         entry: &str,
                         bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            pipe_advect: make_pipe(
                "cs_advect_relightable_splats",
                &mod_advect,
                "cs_advect_relightable_splats",
                &advect_bgl,
            ),
            pipe_project: make_pipe(
                "cs_project_relightable_splats",
                &mod_project,
                "cs_project_relightable_splats",
                &project_bgl,
            ),
            pipe_export: make_pipe(
                "cs_export_splats_to_rays_house_surface",
                &mod_export,
                "cs_export_splats_to_rays_house_surface",
                &export_bgl,
            ),
            advect_bgl,
            project_bgl,
            export_bgl,
            binned: BinnedRadixRasterizer::new(device),
            resident: Mutex::new(RelightableResidentCache::default()),
        }
    }

    /// Total number of GPU buffer/texture allocation rounds performed by this pipeline's caches.
    ///
    /// Stays constant across steady-state frames when capacity and resolution do not grow.
    #[must_use]
    pub fn cache_alloc_count(&self) -> u64 {
        let res = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc_count;
        res + self.binned.alloc_count()
    }

    /// Validate and upload a raw `N * 48 B` or framed `FPCSPL48` [`RelightableCausalSplat48`]
    /// stream straight into the pipeline's persistent GPU buffers with zero intermediate `Vec`
    /// copies.
    ///
    /// Returns the number of uploaded splats. On header, alignment, length, or non-finite errors,
    /// existing resident GPU buffers are left untouched.
    pub fn upload_splats_from_bin_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Result<usize, CausalSplatBinError> {
        let payload = RelightableCausalSplat48::split_bin_payload(bytes)?;
        let stride = std::mem::size_of::<RelightableCausalSplat48>();
        let count = payload.len() / stride;

        // Validate completely before touching resident GPU buffers.
        let aligned = match RelightableCausalSplat48::slice_from_raw_bytes(payload) {
            Ok(_) => true,
            Err(CausalSplatBinError::UnalignedPointer) => {
                for (index, chunk) in payload.chunks_exact(stride).enumerate() {
                    let splat: RelightableCausalSplat48 = bytemuck::pod_read_unaligned(chunk);
                    validate_causal_splat_finite(&splat, index)?;
                }
                false
            }
            Err(err) => return Err(err),
        };

        let cache = self.resident.get_mut().unwrap_or_else(|e| e.into_inner());
        cache.ensure_splat_buffers(device, count)?;
        let rest_buf = &cache.rest_buf.as_ref().expect("rest_buf").buf;
        let live_buf = &cache.live_buf.as_ref().expect("live_buf").buf;

        if aligned {
            queue.write_buffer(rest_buf, 0, payload);
            queue.write_buffer(live_buf, 0, payload);
        } else if let Some(nz) = NonZeroU64::new(payload.len() as u64) {
            // Write straight into wgpu's staging ring buffer without a heap Vec copy.
            if let Some(mut view) = queue.write_buffer_with(rest_buf, 0, nz) {
                view.copy_from_slice(payload);
            } else {
                queue.write_buffer(rest_buf, 0, payload);
            }
            if let Some(mut view) = queue.write_buffer_with(live_buf, 0, nz) {
                view.copy_from_slice(payload);
            } else {
                queue.write_buffer(live_buf, 0, payload);
            }
        }
        cache.uploaded_splat_count = count as u32;
        Ok(count)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_resident_locked(
        &self,
        cache: &mut RelightableResidentCache,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &[CausalClusterBinding16],
        deltas: &[ClusterProjectionDelta],
        cards: &[ResponseCardGpu128],
        relight_u: &SplatRelightUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        splat_count: u32,
        visbuf: Option<&[u64]>,
        export_surfaces_buf: Option<&wgpu::Buffer>,
    ) -> ResidentSplatFrame {
        let width = width.max(1);
        let height = height.max(1);
        let splat_count = splat_count.max(1);

        let default_binding = [CausalClusterBinding16::default()];
        let safe_bindings: &[CausalClusterBinding16] = if bindings.is_empty() {
            &default_binding
        } else {
            bindings
        };
        let default_delta = [ClusterProjectionDelta::identity()];
        let safe_deltas: &[ClusterProjectionDelta] = if deltas.is_empty() {
            &default_delta
        } else {
            deltas
        };
        let safe_cards: &[ResponseCardGpu128] = if cards.is_empty() {
            default_response_cards()
        } else {
            cards
        };

        let bindings_raw = bytemuck::cast_slice(safe_bindings);
        let deltas_raw = bytemuck::cast_slice(safe_deltas);
        let cards_raw = bytemuck::cast_slice(safe_cards);

        let bindings_buf_ref = RelightableResidentCache::ensure_buf(
            &mut cache.bindings_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_bindings",
            bindings_raw.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            true,
        );
        queue.write_buffer(bindings_buf_ref, 0, bindings_raw);
        let bindings_gen = cache.bindings_buf.as_ref().expect("bindings_buf").generation;

        let deltas_buf_ref = RelightableResidentCache::ensure_buf(
            &mut cache.deltas_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_deltas",
            deltas_raw.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            true,
        );
        queue.write_buffer(deltas_buf_ref, 0, deltas_raw);
        let deltas_gen = cache.deltas_buf.as_ref().expect("deltas_buf").generation;

        let cards_buf_ref = RelightableResidentCache::ensure_buf(
            &mut cache.cards_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_cards",
            cards_raw.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            true,
        );
        queue.write_buffer(cards_buf_ref, 0, cards_raw);
        let cards_gen = cache.cards_buf.as_ref().expect("cards_buf").generation;

        let vis_key = match visbuf.filter(|vb| !vb.is_empty()) {
            Some(vb) => {
                let raw = bytemuck::cast_slice(vb);
                let vb_buf = RelightableResidentCache::ensure_buf(
                    &mut cache.visbuf_buf,
                    &mut cache.next_gen,
                    &mut cache.alloc_count,
                    device,
                    "relight_visbuf",
                    raw.len() as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    true,
                );
                queue.write_buffer(vb_buf, 0, raw);
                (
                    cache.visbuf_buf.as_ref().expect("visbuf_buf").generation,
                    raw.len() as u64,
                )
            }
            None => (0, 0),
        };

        let mut ru = *relight_u;
        ru.camera_pos_count[3] = splat_count as f32;
        let cam_u = SplatCameraUniforms::from_camera(camera, width, height, splat_count);

        let rel_buf_ref = RelightableResidentCache::ensure_buf(
            &mut cache.rel_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_splats_u",
            std::mem::size_of::<SplatRelightUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            false,
        );
        queue.write_buffer(rel_buf_ref, 0, bytemuck::bytes_of(&ru));
        let rel_gen = cache.rel_buf.as_ref().expect("rel_buf").generation;

        let cam_buf_ref = RelightableResidentCache::ensure_buf(
            &mut cache.cam_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_splats_cam_u",
            std::mem::size_of::<SplatCameraUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            false,
        );
        queue.write_buffer(cam_buf_ref, 0, bytemuck::bytes_of(&cam_u));
        let cam_gen = cache.cam_buf.as_ref().expect("cam_buf").generation;

        let proj_bytes =
            u64::from(splat_count) * (std::mem::size_of::<ProjectedCausalSplat>() as u64);
        let _ = RelightableResidentCache::ensure_buf(
            &mut cache.projected_buf,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_splats_projected",
            proj_bytes,
            wgpu::BufferUsages::STORAGE,
            true,
        );
        let proj_gen = cache.projected_buf.as_ref().expect("projected_buf").generation;

        let hdr_gen = cache.ensure_hdr_target(device, width, height);

        let rest_cached = cache.rest_buf.as_ref().expect("rest_buf");
        let live_cached = cache.live_buf.as_ref().expect("live_buf");
        let bindings_cached = cache.bindings_buf.as_ref().expect("bindings_buf");
        let deltas_cached = cache.deltas_buf.as_ref().expect("deltas_buf");
        let cards_cached = cache.cards_buf.as_ref().expect("cards_buf");
        let proj_cached = cache.projected_buf.as_ref().expect("projected_buf");
        let rel_cached = cache.rel_buf.as_ref().expect("rel_buf");
        let cam_cached = cache.cam_buf.as_ref().expect("cam_buf");

        let bindings_size = NonZeroU64::new(bindings_raw.len() as u64);
        let deltas_size = NonZeroU64::new(deltas_raw.len() as u64);
        let cards_size = NonZeroU64::new(cards_raw.len() as u64);

        let adv_key = AdvectBgKey {
            rel_gen,
            rest_gen: rest_cached.generation,
            live_gen: live_cached.generation,
            bindings: (bindings_gen, bindings_raw.len() as u64),
            deltas: (deltas_gen, deltas_raw.len() as u64),
            cards: (cards_gen, cards_raw.len() as u64),
        };
        if cache.advect_bg.as_ref().map(|(k, _)| *k) != Some(adv_key) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relight_advect_bg"),
                layout: &self.advect_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: rel_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: rest_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: live_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &bindings_cached.buf,
                            offset: 0,
                            size: bindings_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &deltas_cached.buf,
                            offset: 0,
                            size: deltas_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &cards_cached.buf,
                            offset: 0,
                            size: cards_size,
                        }),
                    },
                ],
            });
            cache.advect_bg = Some((adv_key, bg));
        }

        let proj_key = ProjectBgKey {
            cam_gen,
            rel_gen,
            live_gen: live_cached.generation,
            bindings: (bindings_gen, bindings_raw.len() as u64),
            deltas: (deltas_gen, deltas_raw.len() as u64),
            cards: (cards_gen, cards_raw.len() as u64),
            proj_gen,
        };
        if cache.project_bg.as_ref().map(|(k, _)| *k) != Some(proj_key) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relight_project_bg"),
                layout: &self.project_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: cam_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: rel_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: live_cached.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &bindings_cached.buf,
                            offset: 0,
                            size: bindings_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &deltas_cached.buf,
                            offset: 0,
                            size: deltas_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &cards_cached.buf,
                            offset: 0,
                            size: cards_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: proj_cached.buf.as_entire_binding(),
                    },
                ],
            });
            cache.project_bg = Some((proj_key, bg));
        }

        let advect_bg = &cache.advect_bg.as_ref().expect("advect_bg").1;
        let project_bg = &cache.project_bg.as_ref().expect("project_bg").1;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relight_advect_project_pass"),
                timestamp_writes: None,
            });
            let wg = splat_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D);
            pass.set_pipeline(&self.pipe_advect);
            pass.set_bind_group(0, advect_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);

            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, project_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);

            if let Some(surf_buf) = export_surfaces_buf {
                let exp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relight_export_bg"),
                    layout: &self.export_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 20,
                            resource: cam_cached.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 21,
                            resource: live_cached.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 22,
                            resource: surf_buf.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&self.pipe_export);
                pass.set_bind_group(0, &exp_bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }

        let vis_arg = if vis_key.0 != 0 {
            cache
                .visbuf_buf
                .as_ref()
                .map(|c| (&c.buf, NonZeroU64::new(vis_key.1)))
        } else {
            None
        };
        let hdr_view = cache.hdr_view.as_ref().expect("hdr_view");
        let max_pairs = splat_count.saturating_mul(64).max(8192);
        let scratch = self.binned.encode_bin_sort_raster(
            device,
            Some(queue),
            encoder,
            &cam_cached.buf,
            &cam_u,
            &proj_cached.buf,
            vis_arg,
            hdr_view,
            max_pairs,
            Some((cam_gen, proj_gen, vis_key, hdr_gen)),
        );

        ResidentSplatFrame {
            meta_buf: scratch.meta_buf,
            hdr_tex: cache.hdr_tex.as_ref().expect("hdr_tex").clone(),
            hdr_view: hdr_view.clone(),
            live_splats_buf: live_cached.buf.clone(),
            splat_count,
        }
    }

    /// Encode one GPU-resident relightable splat frame using cached buffers, textures, uniforms,
    /// and bind groups with **zero** allocations on steady-state frames and **zero** CPU readback
    /// stalls.
    ///
    /// Renders the splats previously uploaded via [`Self::upload_splats_from_bin_bytes`] (or a
    /// prior [`Self::execute_frame`] call). Submit the returned `encoder` before calling
    /// `encode_resident` again so uniform updates via `queue.write_buffer` stay strictly ordered.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_resident(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &[CausalClusterBinding16],
        deltas: &[ClusterProjectionDelta],
        cards: &[ResponseCardGpu128],
        relight_u: &SplatRelightUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        visbuf: Option<&[u64]>,
        export_surfaces_buf: Option<&wgpu::Buffer>,
    ) -> Result<ResidentSplatFrame, RenderHardwareError> {
        let mut cache_guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
        let cache = &mut *cache_guard;
        let splat_count = cache.uploaded_splat_count;
        if splat_count == 0 || cache.rest_buf.is_none() || cache.live_buf.is_none() {
            return Err(RenderHardwareError::Execution(
                "no resident splats uploaded; call upload_splats_from_bin_bytes first".to_string(),
            ));
        }
        Ok(self.encode_resident_locked(
            cache,
            device,
            queue,
            encoder,
            bindings,
            deltas,
            cards,
            relight_u,
            camera,
            width,
            height,
            splat_count,
            visbuf,
            export_surfaces_buf,
        ))
    }

    /// Encode one relightable splat frame with **zero synchronous CPU readback stalls**.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_zero_readback(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        rest_splats_buf: &wgpu::Buffer,
        live_splats_buf: &wgpu::Buffer,
        bindings_buf: &wgpu::Buffer,
        deltas_buf: &wgpu::Buffer,
        cards_buf: &wgpu::Buffer,
        relight_u: &SplatRelightUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        splat_count: u32,
        visbuf_opt: Option<&wgpu::Buffer>,
        hdr_view: &wgpu::TextureView,
        export_surfaces_buf: Option<&wgpu::Buffer>,
    ) -> RadixDispatchMetaBuffers {
        let width = width.max(1);
        let height = height.max(1);
        let splat_count = splat_count.max(1);
        let mut ru = *relight_u;
        ru.camera_pos_count[3] = splat_count as f32;
        let cam_u = SplatCameraUniforms::from_camera(camera, width, height, splat_count);

        let rel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relight_splats_u"),
            contents: bytemuck::bytes_of(&ru),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relight_splats_cam_u"),
            contents: bytemuck::bytes_of(&cam_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relight_splats_projected"),
            size: u64::from(splat_count) * (std::mem::size_of::<ProjectedCausalSplat>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let advect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relight_advect_bg"),
            layout: &self.advect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rest_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: live_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bindings_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cards_buf.as_entire_binding(),
                },
            ],
        });
        let project_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relight_project_bg"),
            layout: &self.project_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: rel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: live_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: bindings_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: cards_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: projected_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relight_advect_project_pass"),
                timestamp_writes: None,
            });
            let wg = splat_count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D);
            pass.set_pipeline(&self.pipe_advect);
            pass.set_bind_group(0, &advect_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);

            pass.set_pipeline(&self.pipe_project);
            pass.set_bind_group(0, &project_bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);

            if let Some(surf_buf) = export_surfaces_buf {
                let exp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relight_export_bg"),
                    layout: &self.export_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 20,
                            resource: cam_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 21,
                            resource: live_splats_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 22,
                            resource: surf_buf.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&self.pipe_export);
                pass.set_bind_group(0, &exp_bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }

        let max_pairs = splat_count.saturating_mul(64).max(8192);
        let scratch = self.binned.encode_bin_sort_raster(
            device,
            None,
            encoder,
            &cam_buf,
            &cam_u,
            &projected_buf,
            visbuf_opt.map(|b| (b, None)),
            hdr_view,
            max_pairs,
            None,
        );
        RadixDispatchMetaBuffers {
            meta_buf: scratch.meta_buf,
        }
    }

    /// Execute one relightable frame with optional `VisPixel64` occlusion and readback telemetry,
    /// reusing persistent GPU buffers, textures, bind groups, and staging buffers across frames.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rest_splats: &[RelightableCausalSplat48],
        bindings: &[CausalClusterBinding16],
        deltas: &[ClusterProjectionDelta],
        cards: &[ResponseCardGpu128],
        relight_u: &SplatRelightUniforms,
        camera: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        visbuf: Option<&[u64]>,
    ) -> Result<RelightableSplatFrameOutput, RenderHardwareError> {
        let splat_count = rest_splats.len() as u32;
        if splat_count == 0 {
            return Err(RenderHardwareError::Execution(
                "relightable splat slice must not be empty".to_string(),
            ));
        }
        let width = width.max(1);
        let height = height.max(1);
        let raw_splats = bytemuck::cast_slice(rest_splats);
        let splats_byte_len = raw_splats.len();
        let meta_byte_len = std::mem::size_of::<RadixDispatchMeta>();

        let mut cache_guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
        let cache = &mut *cache_guard;
        cache
            .ensure_splat_buffers(device, rest_splats.len())
            .map_err(|e| RenderHardwareError::Execution(e.to_string()))?;
        let rest_buf = &cache.rest_buf.as_ref().expect("rest_buf").buf;
        let live_buf = &cache.live_buf.as_ref().expect("live_buf").buf;
        queue.write_buffer(rest_buf, 0, raw_splats);
        queue.write_buffer(live_buf, 0, raw_splats);
        cache.uploaded_splat_count = splat_count;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relight_splats_encoder"),
        });
        let frame = self.encode_resident_locked(
            cache,
            device,
            queue,
            &mut encoder,
            bindings,
            deltas,
            cards,
            relight_u,
            camera,
            width,
            height,
            splat_count,
            visbuf,
            None,
        );

        let padded_row = hdr_padded_row_bytes(width);
        let hdr_staging_bytes = (padded_row as usize) * (height as usize);

        let _ = RelightableResidentCache::ensure_buf(
            &mut cache.splat_staging,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_splats_rb",
            splats_byte_len as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            true,
        );
        let _ = RelightableResidentCache::ensure_buf(
            &mut cache.meta_staging,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "relight_meta_rb",
            meta_byte_len as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            false,
        );
        let _ = RelightableResidentCache::ensure_buf(
            &mut cache.hdr_staging,
            &mut cache.next_gen,
            &mut cache.alloc_count,
            device,
            "causal_splats_hdr_readback",
            hdr_staging_bytes as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            true,
        );

        let splat_staging = cache.splat_staging.as_ref().expect("splat_staging").buf.clone();
        let meta_staging = cache.meta_staging.as_ref().expect("meta_staging").buf.clone();
        let hdr_staging = cache.hdr_staging.as_ref().expect("hdr_staging").buf.clone();
        // Hold `cache_guard` through submission, map_async, poll, decode, and unmap so
        // concurrent `execute_frame` calls cannot overwrite uniforms, live/HDR targets, or
        // still-mapped staging buffers. On early `?` returns, LIFO drop order unmaps all
        // armed `MappedUnmapGuard`s before releasing `cache_guard`.

        encoder.copy_buffer_to_buffer(
            &frame.live_splats_buf,
            0,
            &splat_staging,
            0,
            splats_byte_len as u64,
        );
        encoder.copy_buffer_to_buffer(
            &frame.meta_buf,
            0,
            &meta_staging,
            0,
            meta_byte_len as u64,
        );
        copy_hdr_tex_to_staging(
            &mut encoder,
            &frame.hdr_tex,
            &hdr_staging,
            padded_row,
            width,
            height,
        );

        // Single submit + single poll for all three staging readbacks (zero intermediate Vec<u8>).
        let gpu_start = Instant::now();
        queue.submit(Some(encoder.finish()));

        let (tx_s, rx_s) = std::sync::mpsc::channel();
        let (tx_m, rx_m) = std::sync::mpsc::channel();
        let (tx_h, rx_h) = std::sync::mpsc::channel();
        splat_staging
            .slice(..(splats_byte_len as u64))
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_s.send(r);
            });
        let mut _unmap_s = MappedUnmapGuard::new(&splat_staging, true);

        meta_staging
            .slice(..(meta_byte_len as u64))
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_m.send(r);
            });
        let mut _unmap_m = MappedUnmapGuard::new(&meta_staging, true);

        hdr_staging
            .slice(..(hdr_staging_bytes as u64))
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_h.send(r);
            });
        let mut _unmap_h = MappedUnmapGuard::new(&hdr_staging, true);

        // Armed guards above cancel Waiting maps / unmap Active maps if poll returns Err early.
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let total_gpu_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

        // Collect all 3 callbacks before returning on any error so already-Idle buffers disarm
        // (no spurious NotMapped error) while Active/Waiting buffers unmap cleanly on drop.
        let res_s = rx_s.recv();
        if matches!(res_s, Ok(Err(_))) {
            _unmap_s.disarm();
        }
        let res_m = rx_m.recv();
        if matches!(res_m, Ok(Err(_))) {
            _unmap_m.disarm();
        }
        let res_h = rx_h.recv();
        if matches!(res_h, Ok(Err(_))) {
            _unmap_h.disarm();
        }

        res_s
            .map_err(|e| RenderHardwareError::Execution(format!("splat readback channel: {e}")))?
            .map_err(RenderHardwareError::BufferMap)?;
        res_m
            .map_err(|e| RenderHardwareError::Execution(format!("meta readback channel: {e}")))?
            .map_err(RenderHardwareError::BufferMap)?;
        res_h
            .map_err(|e| RenderHardwareError::Execution(format!("hdr readback channel: {e}")))?
            .map_err(RenderHardwareError::BufferMap)?;

        let splat_view = splat_staging
            .slice(..(splats_byte_len as u64))
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("splat map range: {e}")))?;
        let advected_splats: Vec<RelightableCausalSplat48> =
            bytemuck::cast_slice(&splat_view[..splats_byte_len]).to_vec();
        drop(splat_view);

        let meta_view = meta_staging
            .slice(..(meta_byte_len as u64))
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("meta map range: {e}")))?;
        let meta: RadixDispatchMeta = *bytemuck::from_bytes(&meta_view[..meta_byte_len]);
        drop(meta_view);

        let hdr_view = hdr_staging
            .slice(..(hdr_staging_bytes as u64))
            .get_mapped_range()
            .map_err(|e| RenderHardwareError::Execution(format!("hdr map range: {e}")))?;
        let DecodedHdrReadback {
            hdr_rgba,
            total_hdr_energy,
            min_transmittance,
            max_transmittance,
        } = decode_hdr_readback_bytes(&hdr_view[..hdr_staging_bytes], padded_row, width, height);
        drop(hdr_view);
        // Explicitly unmap all three staging buffers before releasing `self.resident`.
        drop(_unmap_h);
        drop(_unmap_m);
        drop(_unmap_s);
        drop(cache_guard);

        Ok(RelightableSplatFrameOutput {
            advected_splats,
            hdr_rgba,
            width,
            height,
            visible_splats: splat_count,
            total_tile_pairs: meta.total_pairs,
            total_gpu_ms,
            total_hdr_energy,
            min_transmittance,
            max_transmittance,
        })
    }
}

struct MappedUnmapGuard<'a> {
    buf: &'a wgpu::Buffer,
    mapped: bool,
}

impl<'a> MappedUnmapGuard<'a> {
    fn new(buf: &'a wgpu::Buffer, mapped: bool) -> Self {
        Self { buf, mapped }
    }

    fn disarm(&mut self) {
        self.mapped = false;
    }
}

impl Drop for MappedUnmapGuard<'_> {
    fn drop(&mut self) {
        if self.mapped {
            self.buf.unmap();
        }
    }
}

fn hdr_padded_row_bytes(width: u32) -> u32 {
    let bytes_per_pixel = 8u32;
    let unpadded_row = width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded_row.div_ceil(align) * align
}

fn create_hdr_storage_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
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
    })
}

fn create_hdr_readback_buffer(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, u32, usize) {
    let bytes_per_pixel = 8u32;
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
    (hdr_staging, padded_row, hdr_staging_bytes)
}

fn copy_hdr_tex_to_staging(
    encoder: &mut wgpu::CommandEncoder,
    hdr_tex: &wgpu::Texture,
    hdr_staging: &wgpu::Buffer,
    padded_row: u32,
    width: u32,
    height: u32,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: hdr_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: hdr_staging,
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
}

struct DecodedHdrReadback {
    hdr_rgba: Vec<[f32; 4]>,
    total_hdr_energy: f64,
    min_transmittance: f32,
    max_transmittance: f32,
}

fn decode_hdr_readback_bytes(
    hdr_raw: &[u8],
    padded_row: u32,
    width: u32,
    height: u32,
) -> DecodedHdrReadback {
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
    DecodedHdrReadback {
        hdr_rgba,
        total_hdr_energy,
        min_transmittance,
        max_transmittance,
    }
}

fn decode_hdr_readback(
    device: &wgpu::Device,
    hdr_staging: &wgpu::Buffer,
    hdr_staging_bytes: usize,
    padded_row: u32,
    width: u32,
    height: u32,
) -> Result<DecodedHdrReadback, RenderHardwareError> {
    let hdr_raw = readback_buffer(device, hdr_staging, hdr_staging_bytes)?;
    Ok(decode_hdr_readback_bytes(
        &hdr_raw, padded_row, width, height,
    ))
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
// 5b. Zero-Alloc GPU Bridge: CausalGaussianSplat -> RelightableCausalSplat48
//     & CanopyGaussianSplat48 BVH8 Leaves + Layer-1 Motion/Transmittance
// ============================================================================

/// Uniforms driving [`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`] (`176` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CausalSplatBvhPackUniforms {
    pub curr_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub splat_count: u32,
    pub width: u32,
    pub height: u32,
    pub dt: f32,
    pub cluster_binding_offset: u32,
    pub base_instance_id: u32,
    pub default_roughness_bits: u32,
    pub lod: u32,
    pub cam_pos_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CausalSplatBvhPackUniforms>() == 176);

impl CausalSplatBvhPackUniforms {
    /// Construct pack uniforms from current/previous cameras and viewport dimensions.
    #[must_use]
    pub fn from_cameras(
        curr_cam: &PerspectiveCamera3D,
        prev_cam: &PerspectiveCamera3D,
        width: u32,
        height: u32,
        splat_count: u32,
        dt: f32,
    ) -> Self {
        let curr_vp = curr_cam.projection_matrix() * curr_cam.view_matrix();
        let prev_vp = prev_cam.projection_matrix() * prev_cam.view_matrix();
        Self {
            curr_view_proj: curr_vp.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            splat_count,
            width: width.max(1),
            height: height.max(1),
            dt: dt.max(0.0),
            cluster_binding_offset: 0,
            base_instance_id: 1,
            default_roughness_bits: 0.45_f32.to_bits(),
            lod: 0,
            cam_pos_pad: [
                curr_cam.position.x,
                curr_cam.position.y,
                curr_cam.position.z,
                0.0,
            ],
        }
    }
}

impl Default for CausalSplatBvhPackUniforms {
    fn default() -> Self {
        let cam = PerspectiveCamera3D::default();
        Self::from_cameras(&cam, &cam, 64, 64, 0, 1.0 / 60.0)
    }
}

/// Tight 3-sigma rotated ellipsoid AABB emitted per splat (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CausalSplatBvhAabb {
    /// `xyz` = world-space AABB min, `w` = `bitcast<f32>(splat_index)`.
    pub min_splat_idx: [f32; 4],
    /// `xyz` = world-space AABB max, `w` = peak opacity `[0, 1]`.
    pub max_opacity: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CausalSplatBvhAabb>() == 32);

/// Output bundle produced by [`pack_causal_splats_to_bvh_leaves`] and [`CausalSplatBvhBridge`].
#[derive(Clone, Debug, Default)]
pub struct PackedCausalSplatBvhLeaves {
    pub relightable_splats: Vec<RelightableCausalSplat48>,
    pub canopy_leaves: Vec<CanopyGaussianSplat48>,
    pub aabbs: Vec<CausalSplatBvhAabb>,
    pub layer1_surfaces: Vec<RaysHouseSurface>,
    pub layer1_guides: Vec<DenoiserGuideAux>,
}

/// Screen-space Layer-1 motion vectors, transmittance, and radiance guides exported from
/// advected [`CausalGaussianSplat`]s directly into `ForeplayDenoiser` Multi-Layer Reservoir Splatting.
#[derive(Clone, Debug, Default)]
pub struct CausalSplatLayer1ScreenGuides {
    pub width: u32,
    pub height: u32,
    pub surfaces: Vec<RaysHouseSurface>,
    pub guides: Vec<DenoiserGuideAux>,
    pub noisy_inputs: Vec<DenoiserPixelInput>,
}

/// WGSL compute bridge converting live advected 64 B [`CausalGaussianSplat`]s into 48 B
/// [`RelightableCausalSplat48`] + [`CanopyGaussianSplat48`] BVH8 leaf primitives, 3-sigma
/// rotated ellipsoid AABBs, and Layer-1 `ForeplayDenoiser` motion vectors + transmittance.
pub const WGSL_PACK_RELEASABLE_CAUSAL_SPLATS: &str = r#"
struct CausalGaussianSplat {
    pos_age: vec4<f32>,
    vel_damping: vec4<f32>,
    scale_opacity: vec4<f32>,
    rot_color_mat: vec4<u32>,
};

struct RelightableCausalSplat48 {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    rot_spz_u32: u32,
    scale_xy_fp16: u32,
    scale_z_op_fp16: u32,
    albedo_rg11b10_wet: u32,
    normal_oct_snorm16x2: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_rg11b10: u32,
    flags_lod: u32,
};

struct CanopyGaussianSplat48 {
    center_quat: vec4<u32>,
    scale_density_fp16: vec2<u32>,
    sh_l1_fp16: array<u32, 6>,
};

struct CausalSplatBvhAabb {
    min_splat_idx: vec4<f32>,
    max_opacity: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct DenoiserGuideAux {
    diffuse_factor_fog: vec4<f32>,
    specular_factor_glass: vec4<f32>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct PackUniforms {
    curr_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    splat_count: u32,
    width: u32,
    height: u32,
    dt: f32,
    cluster_binding_offset: u32,
    base_instance_id: u32,
    default_roughness_bits: u32,
    lod: u32,
    cam_pos_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pack_u: PackUniforms;
@group(0) @binding(1) var<storage, read> src_splats: array<CausalGaussianSplat>;
@group(0) @binding(2) var<storage, read_write> out_relight: array<RelightableCausalSplat48>;
@group(0) @binding(3) var<storage, read_write> out_canopy: array<CanopyGaussianSplat48>;
@group(0) @binding(4) var<storage, read_write> out_aabbs: array<CausalSplatBvhAabb>;
@group(0) @binding(5) var<storage, read_write> out_layer1_surf: array<RaysHouseSurface>;
@group(0) @binding(6) var<storage, read_write> out_layer1_guide: array<DenoiserGuideAux>;

const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_MOVING_CASTER: u32 = 2u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

fn unpack_quat_causal(packed_xy: u32, packed_zw: u32) -> vec4<f32> {
    let xy = unpack2x16snorm(packed_xy);
    let zw = unpack2x16snorm(packed_zw);
    let q = vec4<f32>(xy.x, xy.y, zw.x, zw.y);
    let len2 = dot(q, q);
    if (len2 > 1e-8) {
        return q * inverseSqrt(len2);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn quat_to_mat3_pack(q: vec4<f32>) -> mat3x3<f32> {
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.w * q.x;
    let wy = q.w * q.y;
    let wz = q.w * q.z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

fn pack_quat_spz_10_10_10_2(q_in: vec4<f32>) -> u32 {
    let qn = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), normalize(q_in), dot(q_in, q_in) > 1e-12);
    var c = array<f32, 4>(qn.x, qn.y, qn.z, qn.w);
    var largest_idx = 0u;
    var max_abs = abs(c[0]);
    for (var i = 1u; i < 4u; i = i + 1u) {
        if (abs(c[i]) > max_abs) {
            max_abs = abs(c[i]);
            largest_idx = i;
        }
    }
    if (c[largest_idx] < 0.0) {
        c[0] = -c[0];
        c[1] = -c[1];
        c[2] = -c[2];
        c[3] = -c[3];
    }
    var sm = array<f32, 3>(0.0, 0.0, 0.0);
    var cur = 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (i != largest_idx) {
            sm[cur] = c[i];
            cur = cur + 1u;
        }
    }
    let sqrt2 = 1.41421356;
    let q0 = clamp(u32(round(clamp(sm[0] * sqrt2, -1.0, 1.0) * 511.0 + 511.0)), 0u, 1022u);
    let q1 = clamp(u32(round(clamp(sm[1] * sqrt2, -1.0, 1.0) * 511.0 + 511.0)), 0u, 1022u);
    let q2 = clamp(u32(round(clamp(sm[2] * sqrt2, -1.0, 1.0) * 511.0 + 511.0)), 0u, 1022u);
    return q0 | (q1 << 10u) | (q2 << 20u) | (largest_idx << 30u);
}

fn pack_rg11b10f_pack(rgb: vec3<f32>) -> u32 {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(65024.0));
    let r_h = pack2x16float(vec2<f32>(c.x, 0.0)) & 0x7FFFu;
    let g_h = pack2x16float(vec2<f32>(c.y, 0.0)) & 0x7FFFu;
    let b_h = pack2x16float(vec2<f32>(c.z, 0.0)) & 0x7FFFu;
    return ((r_h >> 4u) & 0x7FFu) | (((g_h >> 4u) & 0x7FFu) << 11u) | (((b_h >> 5u) & 0x3FFu) << 22u);
}

fn pack_oct_normal_snorm16x2_pack(n_in: vec3<f32>) -> u32 {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-8);
    let l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let nx = (1.0 - abs(oy)) * sx;
        let ny = (1.0 - abs(ox)) * sy;
        ox = nx;
        oy = ny;
    }
    return pack2x16snorm(vec2<f32>(ox, oy));
}

fn pack_pbr_u8x4_pack(v: vec4<f32>) -> u32 {
    let c = clamp(v, vec4<f32>(0.0), vec4<f32>(1.0));
    let r = u32(round(c.x * 255.0)) & 0xFFu;
    let m = u32(round(c.y * 255.0)) & 0xFFu;
    let w = u32(round(c.z * 255.0)) & 0xFFu;
    let cc = u32(round(c.w * 255.0)) & 0xFFu;
    return r | (m << 8u) | (w << 16u) | (cc << 24u);
}

fn pack_quat_snorm8x4(q_in: vec4<f32>) -> u32 {
    let qn = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), normalize(q_in), dot(q_in, q_in) > 1e-12);
    let s = clamp(qn, vec4<f32>(-1.0), vec4<f32>(1.0)) * 127.0;
    let b0 = u32(i32(round(s.x))) & 0xFFu;
    let b1 = u32(i32(round(s.y))) & 0xFFu;
    let b2 = u32(i32(round(s.z))) & 0xFFu;
    let b3 = u32(i32(round(s.w))) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

fn project_screen_px(vp: mat4x4<f32>, pos: vec3<f32>, wf: f32, hf: f32) -> vec3<f32> {
    let clip = vp * vec4<f32>(pos, 1.0);
    if (clip.w <= 1e-5) {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(
        (ndc.x * 0.5 + 0.5) * wf,
        (1.0 - (ndc.y * 0.5 + 0.5)) * hf,
        clip.w,
    );
}

@compute @workgroup_size(64, 1, 1)
fn cs_pack_causal_splats_to_bvh_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= pack_u.splat_count) {
        return;
    }
    let s = src_splats[idx];
    let pos = s.pos_age.xyz;
    let age = s.pos_age.w;
    let vel = s.vel_damping.xyz;
    let scale = max(s.scale_opacity.xyz, vec3<f32>(1e-4));
    let opacity = clamp(s.scale_opacity.w, 0.0, 1.0);
    let q = unpack_quat_causal(s.rot_color_mat.x, s.rot_color_mat.y);

    let rg = unpack2x16float(s.rot_color_mat.z);
    let b_pair = unpack2x16float(s.rot_color_mat.w & 0xFFFFu);
    let albedo = max(vec3<f32>(rg.x, rg.y, b_pair.x), vec3<f32>(0.0));

    let mat_kind = (s.rot_color_mat.w >> 16u) & 0xFFu;
    let rot_m = quat_to_mat3_pack(q);
    let speed = length(vel);

    // Derive physically plausible surface normal, PBR channels, emission, and instance flags per material
    var normal = normalize(rot_m[1] + vec3<f32>(0.0, 0.35, 0.0));
    var pbr = vec4<f32>(bitcast<f32>(pack_u.default_roughness_bits), 0.0, 0.0, 0.0);
    var emissive = vec3<f32>(0.0);
    var inst_flags = 0u;
    var glass_factor = 0.0;

    if (mat_kind == 0u) {
        // Foliage: wind-leaning botanical leaf, excluded from moving-caster shadow wipe
        normal = normalize(vec3<f32>(vel.x * 0.25, 1.0, vel.z * 0.25) + rot_m[1] * 0.5);
        pbr = vec4<f32>(0.55, 0.0, 0.15, 0.10);
        inst_flags = INSTANCE_FLAG_LEANS;
    } else if (mat_kind == 1u) {
        // Snow crystal: sparkling clearcoat + medium roughness
        normal = normalize(vec3<f32>(-vel.x * 0.15, 1.0, -vel.z * 0.15));
        pbr = vec4<f32>(0.30, 0.0, 0.25, 0.45);
        inst_flags = INSTANCE_FLAG_MOVING_CASTER;
    } else if (mat_kind == 2u) {
        // WaterMist: refractive/wet Layer-1 droplet
        normal = normalize(vec3<f32>(vel.x * 0.4, 0.8, vel.z * 0.4));
        pbr = vec4<f32>(0.08, 0.0, 0.95, 0.85);
        inst_flags = INSTANCE_FLAG_GLASS_OR_WATER | INSTANCE_FLAG_MOVING_CASTER;
        glass_factor = 0.18 + 0.35 * opacity;
    } else if (mat_kind == 3u) {
        // Smoke: volumetric Layer-1 aerosol plume
        normal = normalize(-vel + vec3<f32>(0.0, 1.0, 0.0));
        pbr = vec4<f32>(0.92, 0.0, 0.0, 0.0);
        inst_flags = INSTANCE_FLAG_GLASS_OR_WATER | INSTANCE_FLAG_MOVING_CASTER;
        glass_factor = 0.05 * opacity;
    } else {
        // Debris / Embers
        normal = normalize(rot_m[2] + vec3<f32>(0.0, 0.4, 0.0));
        pbr = vec4<f32>(0.65, 0.25, 0.05, 0.0);
        inst_flags = INSTANCE_FLAG_MOVING_CASTER;
        if (speed > 4.0 || age < 0.25) {
            let glow = clamp(speed * 0.18 + max(0.25 - age, 0.0) * 3.0, 0.0, 4.0);
            emissive = albedo * glow;
        }
    }

    let flags_lod = (inst_flags & 0xFFFFu) | ((pack_u.lod & 0xFFu) << 16u) | ((mat_kind & 0xFFu) << 24u);
    out_relight[idx] = RelightableCausalSplat48(
        pos.x,
        pos.y,
        pos.z,
        pack_quat_spz_10_10_10_2(q),
        pack2x16float(scale.xy),
        pack2x16float(vec2<f32>(scale.z, opacity)),
        pack_rg11b10f_pack(albedo),
        pack_oct_normal_snorm16x2_pack(normal),
        pack_pbr_u8x4_pack(pbr),
        pack_u.cluster_binding_offset + idx,
        pack_rg11b10f_pack(emissive),
        flags_lod,
    );

    // Pack CanopyGaussianSplat48 BVH8 leaf primitive (SH L1 DC = albedo / 0.282095)
    let sh_dc = albedo / 0.282095;
    let sh_dir = normal * 0.15;
    out_canopy[idx] = CanopyGaussianSplat48(
        vec4<u32>(bitcast<u32>(pos.x), bitcast<u32>(pos.y), bitcast<u32>(pos.z), pack_quat_snorm8x4(q)),
        vec2<u32>(pack2x16float(scale.xy), pack2x16float(vec2<f32>(scale.z, opacity))),
        array<u32, 6>(
            pack2x16float(vec2<f32>(sh_dc.x, sh_dc.y)),
            pack2x16float(vec2<f32>(sh_dc.z, sh_dir.x)),
            pack2x16float(vec2<f32>(sh_dir.y, sh_dir.z)),
            pack2x16float(vec2<f32>(0.0, 0.0)),
            pack2x16float(vec2<f32>(0.0, 0.0)),
            pack2x16float(vec2<f32>(0.0, 0.0)),
        ),
    );

    // Tight 3-sigma rotated ellipsoid AABB: half_k = 3 * sqrt(sum_j (M_kj)^2)
    let m0 = rot_m[0] * scale.x;
    let m1 = rot_m[1] * scale.y;
    let m2 = rot_m[2] * scale.z;
    let half_ext = 3.0 * vec3<f32>(
        sqrt(m0.x * m0.x + m1.x * m1.x + m2.x * m2.x),
        sqrt(m0.y * m0.y + m1.y * m1.y + m2.y * m2.y),
        sqrt(m0.z * m0.z + m1.z * m1.z + m2.z * m2.z),
    );
    out_aabbs[idx] = CausalSplatBvhAabb(
        vec4<f32>(pos - half_ext, bitcast<f32>(idx)),
        vec4<f32>(pos + half_ext, opacity),
    );

    // Layer-1 screen-space motion vectors + Beer-Lambert transmittance for ForeplayDenoiser
    let wf = f32(max(pack_u.width, 1u));
    let hf = f32(max(pack_u.height, 1u));
    let prev_pos = pos - vel * pack_u.dt;
    let curr_px = project_screen_px(pack_u.curr_view_proj, pos, wf, hf);
    let prev_px = project_screen_px(pack_u.prev_view_proj, prev_pos, wf, hf);
    var motion = vec2<f32>(0.0, 0.0);
    if (curr_px.z > 0.0 && prev_px.z > 0.0) {
        motion = prev_px.xy - curr_px.xy;
    }
    let layer1_flags = inst_flags | INSTANCE_FLAG_GLASS_OR_WATER;
    let transmittance = exp(-opacity);
    out_layer1_surf[idx] = RaysHouseSurface(
        vec4<f32>(pos, curr_px.z),
        vec4<f32>(normal, clamp(pbr.x * (1.0 - 0.65 * pbr.z), 0.02, 1.0)),
        vec4<f32>(albedo, pbr.y),
        vec4<f32>(motion.x, motion.y, bitcast<f32>(layer1_flags), f32(pack_u.base_instance_id + idx)),
    );
    out_layer1_guide[idx] = DenoiserGuideAux(
        vec4<f32>(albedo * (1.0 - pbr.y), transmittance),
        vec4<f32>(vec3<f32>(0.04 + 0.25 * pbr.w), glass_factor),
    );
}
"#;

/// Zero-alloc steady-state GPU bridge converting live advected [`CausalGaussianSplat`]s into
/// [`RelightableCausalSplat48`] + [`CanopyGaussianSplat48`] BVH8 leaf primitives, 3-sigma
/// rotated ellipsoid AABBs, and Layer-1 `ForeplayDenoiser` motion/transmittance guides.
#[derive(Debug)]
pub struct CausalSplatBvhBridge {
    bgl: wgpu::BindGroupLayout,
    pipe_pack: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    relight_buf: wgpu::Buffer,
    canopy_buf: wgpu::Buffer,
    aabb_buf: wgpu::Buffer,
    surf_buf: wgpu::Buffer,
    guide_buf: wgpu::Buffer,
    src_upload_buf: wgpu::Buffer,
    capacity: u32,
}

impl CausalSplatBvhBridge {
    /// Compile `WGSL_PACK_RELEASABLE_CAUSAL_SPLATS` and allocate initial resident GPU buffers.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pack_causal_splats_to_bvh_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_PACK_RELEASABLE_CAUSAL_SPLATS.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pack_causal_splats_bvh_bgl"),
            entries: &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pack_causal_splats_bvh_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe_pack = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_pack_causal_splats_to_bvh_leaves"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_pack_causal_splats_to_bvh_leaves"),
            compilation_options: Default::default(),
            cache: None,
        });

        let init_cap = 256u32;
        let mk_buf = |label: &str, elem_bytes: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (init_cap as u64) * (elem_bytes as u64),
                usage: usage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pack_causal_splats_u"),
            contents: bytemuck::bytes_of(&CausalSplatBvhPackUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipe_pack,
            uniform_buf,
            relight_buf: mk_buf("pack_relight_48", 48, wgpu::BufferUsages::STORAGE),
            canopy_buf: mk_buf("pack_canopy_48", 48, wgpu::BufferUsages::STORAGE),
            aabb_buf: mk_buf("pack_splat_aabbs", 32, wgpu::BufferUsages::STORAGE),
            surf_buf: mk_buf("pack_layer1_surf", 64, wgpu::BufferUsages::STORAGE),
            guide_buf: mk_buf("pack_layer1_guide", 32, wgpu::BufferUsages::STORAGE),
            src_upload_buf: mk_buf("pack_src_causal_64", 64, wgpu::BufferUsages::STORAGE),
            capacity: init_cap,
        }
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, count: u32) {
        if count <= self.capacity {
            return;
        }
        let new_cap = count.next_power_of_two().max(256);
        let mk_buf = |label: &str, elem_bytes: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (new_cap as u64) * (elem_bytes as u64),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        self.relight_buf = mk_buf("pack_relight_48", 48);
        self.canopy_buf = mk_buf("pack_canopy_48", 48);
        self.aabb_buf = mk_buf("pack_splat_aabbs", 32);
        self.surf_buf = mk_buf("pack_layer1_surf", 64);
        self.guide_buf = mk_buf("pack_layer1_guide", 32);
        self.src_upload_buf = mk_buf("pack_src_causal_64", 64);
        self.capacity = new_cap;
    }

    /// Resident GPU buffer of packed [`RelightableCausalSplat48`] primitives.
    #[must_use]
    pub fn relightable_buffer(&self) -> &wgpu::Buffer {
        &self.relight_buf
    }

    /// Resident GPU buffer of packed [`CanopyGaussianSplat48`] BVH8 leaves.
    #[must_use]
    pub fn canopy_buffer(&self) -> &wgpu::Buffer {
        &self.canopy_buf
    }

    /// Resident GPU buffer of 3-sigma rotated ellipsoid [`CausalSplatBvhAabb`]s.
    #[must_use]
    pub fn aabb_buffer(&self) -> &wgpu::Buffer {
        &self.aabb_buf
    }

    /// Resident GPU buffer of Layer-1 [`RaysHouseSurface`] motion vectors.
    #[must_use]
    pub fn layer1_surface_buffer(&self) -> &wgpu::Buffer {
        &self.surf_buf
    }

    /// Resident GPU buffer of Layer-1 [`DenoiserGuideAux`] transmittance guides.
    #[must_use]
    pub fn layer1_guide_buffer(&self) -> &wgpu::Buffer {
        &self.guide_buf
    }

    /// Zero-alloc steady-state GPU dispatch converting a live `splat_buf` directly on GPU
    /// with **zero CPU readbacks** (grows resident buffers only if `uniforms.splat_count` increases).
    pub fn encode_pack_zero_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        splat_buf: &wgpu::Buffer,
        uniforms: &CausalSplatBvhPackUniforms,
    ) {
        let count = uniforms.splat_count.max(1);
        self.ensure_capacity(device, count);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_causal_splats_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.relight_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.canopy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.aabb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.guide_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_pack_causal_splats_to_bvh_leaves_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe_pack);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(count.div_ceil(CAUSAL_SPLAT_WORKGROUP_1D), 1, 1);
    }

    /// Pack a live GPU `CausalGaussianSplat` buffer on hardware Metal/Vulkan and read back
    /// the resulting [`PackedCausalSplatBvhLeaves`].
    pub fn pack_from_gpu_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splat_buf: &wgpu::Buffer,
        uniforms: &CausalSplatBvhPackUniforms,
    ) -> Result<PackedCausalSplatBvhLeaves, RenderHardwareError> {
        let count = uniforms.splat_count as usize;
        if count == 0 {
            return Ok(PackedCausalSplatBvhLeaves::default());
        }
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pack_causal_splats_enc"),
        });
        self.encode_pack_zero_readback(device, queue, &mut enc, splat_buf, uniforms);

        let mk_stg = |label: &str, byte_len: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: byte_len as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rel_bytes = count * 48;
        let can_bytes = count * 48;
        let aabb_bytes = count * 32;
        let surf_bytes = count * 64;
        let guide_bytes = count * 32;

        let stg_rel = mk_stg("stg_pack_rel", rel_bytes);
        let stg_can = mk_stg("stg_pack_can", can_bytes);
        let stg_aabb = mk_stg("stg_pack_aabb", aabb_bytes);
        let stg_surf = mk_stg("stg_pack_surf", surf_bytes);
        let stg_guide = mk_stg("stg_pack_guide", guide_bytes);

        enc.copy_buffer_to_buffer(&self.relight_buf, 0, &stg_rel, 0, rel_bytes as u64);
        enc.copy_buffer_to_buffer(&self.canopy_buf, 0, &stg_can, 0, can_bytes as u64);
        enc.copy_buffer_to_buffer(&self.aabb_buf, 0, &stg_aabb, 0, aabb_bytes as u64);
        enc.copy_buffer_to_buffer(&self.surf_buf, 0, &stg_surf, 0, surf_bytes as u64);
        enc.copy_buffer_to_buffer(&self.guide_buf, 0, &stg_guide, 0, guide_bytes as u64);
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::PollType::wait_indefinitely())?;

        let rel_raw = readback_buffer(device, &stg_rel, rel_bytes)?;
        let can_raw = readback_buffer(device, &stg_can, can_bytes)?;
        let aabb_raw = readback_buffer(device, &stg_aabb, aabb_bytes)?;
        let surf_raw = readback_buffer(device, &stg_surf, surf_bytes)?;
        let guide_raw = readback_buffer(device, &stg_guide, guide_bytes)?;

        Ok(PackedCausalSplatBvhLeaves {
            relightable_splats: bytemuck::cast_slice(&rel_raw).to_vec(),
            canopy_leaves: bytemuck::cast_slice(&can_raw).to_vec(),
            aabbs: bytemuck::cast_slice(&aabb_raw).to_vec(),
            layer1_surfaces: bytemuck::cast_slice(&surf_raw).to_vec(),
            layer1_guides: bytemuck::cast_slice(&guide_raw).to_vec(),
        })
    }

    /// Upload advected [`CausalGaussianSplat`]s into resident storage and pack them on GPU.
    pub fn pack_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[CausalGaussianSplat],
        uniforms: &CausalSplatBvhPackUniforms,
    ) -> Result<PackedCausalSplatBvhLeaves, RenderHardwareError> {
        if splats.is_empty() {
            return Ok(PackedCausalSplatBvhLeaves::default());
        }
        let mut u = *uniforms;
        u.splat_count = splats.len() as u32;
        self.ensure_capacity(device, u.splat_count);
        queue.write_buffer(&self.src_upload_buf, 0, bytemuck::cast_slice(splats));
        let src_buf = std::mem::replace(
            &mut self.src_upload_buf,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pack_src_swap"),
                size: (self.capacity as u64) * 64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );
        let res = self.pack_from_gpu_buffer(device, queue, &src_buf, &u);
        self.src_upload_buf = src_buf;
        res
    }
}

/// GPU/CPU bridge converting live advected [`CausalGaussianSplat`]s into [`RelightableCausalSplat48`]
/// and [`CanopyGaussianSplat48`] BVH8 leaf primitives (runs on hardware GPU when available).
pub fn pack_causal_splats_to_bvh_leaves(
    device_opt: Option<(&wgpu::Device, &wgpu::Queue)>,
    splats: &[CausalGaussianSplat],
    uniforms: &CausalSplatBvhPackUniforms,
) -> Result<PackedCausalSplatBvhLeaves, RenderHardwareError> {
    if let Some((device, queue)) = device_opt {
        let mut bridge = CausalSplatBvhBridge::new(device);
        bridge.pack_slice(device, queue, splats, uniforms)
    } else {
        Ok(pack_causal_splats_to_bvh_leaves_cpu(splats, uniforms))
    }
}

/// CPU parity implementation of [`WGSL_PACK_RELEASABLE_CAUSAL_SPLATS`].
#[must_use]
pub fn pack_causal_splats_to_bvh_leaves_cpu(
    splats: &[CausalGaussianSplat],
    u: &CausalSplatBvhPackUniforms,
) -> PackedCausalSplatBvhLeaves {
    let mut out = PackedCausalSplatBvhLeaves {
        relightable_splats: Vec::with_capacity(splats.len()),
        canopy_leaves: Vec::with_capacity(splats.len()),
        aabbs: Vec::with_capacity(splats.len()),
        layer1_surfaces: Vec::with_capacity(splats.len()),
        layer1_guides: Vec::with_capacity(splats.len()),
    };
    let curr_vp = Mat4::from_cols_array_2d(&u.curr_view_proj);
    let prev_vp = Mat4::from_cols_array_2d(&u.prev_view_proj);
    let wf = u.width.max(1) as f32;
    let hf = u.height.max(1) as f32;
    let proj_px = |vp: Mat4, p: Vec3| -> [f32; 3] {
        let c = vp * Vec4::new(p.x, p.y, p.z, 1.0);
        if c.w <= 1e-5 {
            [0.0, 0.0, -1.0]
        } else {
            let ndc = c.truncate() / c.w;
            [
                (ndc.x * 0.5 + 0.5) * wf,
                (1.0 - (ndc.y * 0.5 + 0.5)) * hf,
                c.w,
            ]
        }
    };

    for (idx, s) in splats.iter().enumerate() {
        let pos = s.position();
        let age = s.age();
        let vel = s.velocity();
        let scale = s.scale().max(Vec3::splat(1e-4));
        let opacity = s.opacity().clamp(0.0, 1.0);
        let q = s.rotation();
        let rgb = s.color_rgb();
        let albedo = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
        let mat_kind = s.material_kind();
        let rot_m = Mat3::from_quat(q);
        let speed = vel.length();

        let (normal, roughness, metallic, wetness, clearcoat, inst_flags, emissive, glass_factor) =
            match mat_kind {
                CausalMaterialKind::Foliage => (
                    (Vec3::new(vel.x * 0.25, 1.0, vel.z * 0.25) + rot_m.y_axis * 0.5)
                        .normalize_or(Vec3::Y),
                    0.55,
                    0.0,
                    0.15,
                    0.10,
                    INSTANCE_FLAG_LEANS,
                    [0.0, 0.0, 0.0],
                    0.0,
                ),
                CausalMaterialKind::Snow => (
                    Vec3::new(-vel.x * 0.15, 1.0, -vel.z * 0.15).normalize_or(Vec3::Y),
                    0.30,
                    0.0,
                    0.25,
                    0.45,
                    INSTANCE_FLAG_MOVING_CASTER,
                    [0.0, 0.0, 0.0],
                    0.0,
                ),
                CausalMaterialKind::WaterMist => (
                    Vec3::new(vel.x * 0.4, 0.8, vel.z * 0.4).normalize_or(Vec3::Y),
                    0.08,
                    0.0,
                    0.95,
                    0.85,
                    INSTANCE_FLAG_GLASS_OR_WATER | INSTANCE_FLAG_MOVING_CASTER,
                    [0.0, 0.0, 0.0],
                    0.18 + 0.35 * opacity,
                ),
                CausalMaterialKind::Smoke => (
                    (-vel + Vec3::Y).normalize_or(Vec3::Y),
                    0.92,
                    0.0,
                    0.0,
                    0.0,
                    INSTANCE_FLAG_GLASS_OR_WATER | INSTANCE_FLAG_MOVING_CASTER,
                    [0.0, 0.0, 0.0],
                    0.05 * opacity,
                ),
                CausalMaterialKind::Debris => {
                    let glow = if speed > 4.0 || age < 0.25 {
                        (speed * 0.18 + (0.25 - age).max(0.0) * 3.0).clamp(0.0, 4.0)
                    } else {
                        0.0
                    };
                    (
                        (rot_m.z_axis + Vec3::new(0.0, 0.4, 0.0)).normalize_or(Vec3::Y),
                        0.65,
                        0.25,
                        0.05,
                        0.0,
                        INSTANCE_FLAG_MOVING_CASTER,
                        [albedo[0] * glow, albedo[1] * glow, albedo[2] * glow],
                        0.0,
                    )
                }
            };

        let relight = RelightableCausalSplat48::new(
            pos,
            q,
            scale,
            opacity,
            albedo,
            normal,
            roughness,
            metallic,
            wetness,
            clearcoat,
            u.cluster_binding_offset + idx as u32,
            emissive,
            inst_flags as u16,
            u.lod as u8,
            mat_kind,
        );
        out.relightable_splats.push(relight);

        let sh_dc = [
            albedo[0] / 0.282095,
            albedo[1] / 0.282095,
            albedo[2] / 0.282095,
        ];
        let sh_dir = [normal.x * 0.15, normal.y * 0.15, normal.z * 0.15];
        out.canopy_leaves.push(CanopyGaussianSplat48::new(
            pos,
            q,
            scale,
            opacity,
            [sh_dc, sh_dir, [0.0; 3], [0.0; 3]],
        ));

        let m0 = rot_m.x_axis * scale.x;
        let m1 = rot_m.y_axis * scale.y;
        let m2 = rot_m.z_axis * scale.z;
        let half_ext = 3.0
            * Vec3::new(
                (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x).sqrt(),
                (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y).sqrt(),
                (m0.z * m0.z + m1.z * m1.z + m2.z * m2.z).sqrt(),
            );
        let min_p = pos - half_ext;
        let max_p = pos + half_ext;
        out.aabbs.push(CausalSplatBvhAabb {
            min_splat_idx: [min_p.x, min_p.y, min_p.z, f32::from_bits(idx as u32)],
            max_opacity: [max_p.x, max_p.y, max_p.z, opacity],
        });

        let prev_pos = pos - vel * u.dt;
        let c_px = proj_px(curr_vp, pos);
        let p_px = proj_px(prev_vp, prev_pos);
        let motion = if c_px[2] > 0.0 && p_px[2] > 0.0 {
            [p_px[0] - c_px[0], p_px[1] - c_px[1]]
        } else {
            [0.0, 0.0]
        };
        let layer1_flags = inst_flags | INSTANCE_FLAG_GLASS_OR_WATER;
        let transmittance = (-opacity).exp();
        out.layer1_surfaces.push(RaysHouseSurface {
            pos_depth: [pos.x, pos.y, pos.z, c_px[2]],
            normal_roughness: [
                normal.x,
                normal.y,
                normal.z,
                (roughness * (1.0 - 0.65 * wetness)).clamp(0.02, 1.0),
            ],
            albedo_metallic: [albedo[0], albedo[1], albedo[2], metallic],
            motion_flags_id: [
                motion[0],
                motion[1],
                f32::from_bits(layer1_flags),
                (u.base_instance_id + idx as u32) as f32,
            ],
        });
        out.layer1_guides.push(DenoiserGuideAux {
            diffuse_factor_fog: [
                albedo[0] * (1.0 - metallic),
                albedo[1] * (1.0 - metallic),
                albedo[2] * (1.0 - metallic),
                transmittance,
            ],
            specular_factor_glass: [0.04 + 0.25 * clearcoat; 3]
                .into_iter()
                .chain([glass_factor])
                .collect::<Vec<_>>()
                .try_into()
                .unwrap_or([0.04, 0.04, 0.04, glass_factor]),
        });
    }
    out
}

/// Project packed Layer-1 causal splats into screen-space (`width * height`) [`RaysHouseSurface`],
/// [`DenoiserGuideAux`] (with exact residual EWA transmittance `T_pixel`), and [`DenoiserPixelInput`]
/// for direct ingestion by `ForeplayDenoiser::denoise_multilayer_with_splats`.
#[must_use]
pub fn export_causal_splats_layer1_to_denoiser(
    splats: &[CausalGaussianSplat],
    curr_cam: &PerspectiveCamera3D,
    prev_cam: &PerspectiveCamera3D,
    width: u32,
    height: u32,
    dt: f32,
) -> CausalSplatLayer1ScreenGuides {
    let w = width.max(1);
    let h = height.max(1);
    let n = (w * h) as usize;
    let pack_u =
        CausalSplatBvhPackUniforms::from_cameras(curr_cam, prev_cam, w, h, splats.len() as u32, dt);
    let packed = pack_causal_splats_to_bvh_leaves_cpu(splats, &pack_u);
    let cam_u = SplatCameraUniforms::from_camera(curr_cam, w, h, splats.len() as u32);
    let projected = project_causal_splats_cpu(splats, &cam_u);

    let mut order: Vec<usize> = (0..splats.len())
        .filter(|&i| projected[i].color_valid[3] > 0.5)
        .collect();
    order.sort_by(|&a, &b| {
        projected[a].screen_pos_depth_radius[2]
            .partial_cmp(&projected[b].screen_pos_depth_radius[2])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut surfaces = vec![
        RaysHouseSurface {
            pos_depth: [0.0, 0.0, 0.0, -1.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
            albedo_metallic: [0.0, 0.0, 0.0, 0.0],
            motion_flags_id: [0.0, 0.0, f32::from_bits(INSTANCE_FLAG_GLASS_OR_WATER), 0.0],
        };
        n
    ];
    let mut guides = vec![
        DenoiserGuideAux {
            diffuse_factor_fog: [0.0, 0.0, 0.0, 1.0],
            specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
        };
        n
    ];
    let mut noisy_inputs = vec![DenoiserPixelInput::default(); n];
    let mut transmittance = vec![1.0_f32; n];
    let mut dominant_set = vec![false; n];

    for &si in &order {
        let sp = &projected[si];
        let min_tx = sp.tile_bounds[0];
        let min_ty = sp.tile_bounds[1];
        let max_tx = sp.tile_bounds[2];
        let max_ty = sp.tile_bounds[3];
        let x0 = (min_tx * CAUSAL_SPLAT_TILE_DIM).min(w - 1);
        let y0 = (min_ty * CAUSAL_SPLAT_TILE_DIM).min(h - 1);
        let x1 = ((max_tx + 1) * CAUSAL_SPLAT_TILE_DIM).min(w);
        let y1 = ((max_ty + 1) * CAUSAL_SPLAT_TILE_DIM).min(h);
        let l1_s = &packed.layer1_surfaces[si];
        let l1_g = &packed.layer1_guides[si];
        let em = packed.relightable_splats[si].emissive_rgb();

        for py in y0..y1 {
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - sp.screen_pos_depth_radius[0];
                let dy = (py as f32 + 0.5) - sp.screen_pos_depth_radius[1];
                let ca = sp.conic_opacity[0];
                let cb = sp.conic_opacity[1];
                let cc = sp.conic_opacity[2];
                let power = -0.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy;
                if power > 0.0 || power < -12.0 {
                    continue;
                }
                let alpha = (sp.conic_opacity[3] * power.exp()).min(0.99);
                if alpha < 1.0 / 255.0 {
                    continue;
                }
                let pidx = (py * w + px) as usize;
                let t_cur = transmittance[pidx];
                if t_cur < 1e-4 {
                    continue;
                }
                let contrib = t_cur * alpha;
                noisy_inputs[pidx].diffuse_rgb_refl_dist[0] += contrib * sp.color_valid[0];
                noisy_inputs[pidx].diffuse_rgb_refl_dist[1] += contrib * sp.color_valid[1];
                noisy_inputs[pidx].diffuse_rgb_refl_dist[2] += contrib * sp.color_valid[2];
                noisy_inputs[pidx].emissive_pad[0] += contrib * em[0];
                noisy_inputs[pidx].emissive_pad[1] += contrib * em[1];
                noisy_inputs[pidx].emissive_pad[2] += contrib * em[2];
                noisy_inputs[pidx].specular_rgb_reactive[3] =
                    noisy_inputs[pidx].specular_rgb_reactive[3].max(1.0 - t_cur * (1.0 - alpha));
                transmittance[pidx] = t_cur * (1.0 - alpha);

                if !dominant_set[pidx] && alpha > 0.08 {
                    surfaces[pidx] = *l1_s;
                    guides[pidx].specular_factor_glass = l1_g.specular_factor_glass;
                    guides[pidx].diffuse_factor_fog[0] = l1_g.diffuse_factor_fog[0];
                    guides[pidx].diffuse_factor_fog[1] = l1_g.diffuse_factor_fog[1];
                    guides[pidx].diffuse_factor_fog[2] = l1_g.diffuse_factor_fog[2];
                    dominant_set[pidx] = true;
                }
            }
        }
    }

    for i in 0..n {
        guides[i].diffuse_factor_fog[3] = transmittance[i].clamp(0.0, 1.0);
        if dominant_set[i] {
            noisy_inputs[i].diffuse_rgb_refl_dist[3] = surfaces[i].pos_depth[3].max(0.1);
        }
    }

    CausalSplatLayer1ScreenGuides {
        width: w,
        height: h,
        surfaces,
        guides,
        noisy_inputs,
    }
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
                pos, vel, scale, rot, color, opacity, mat, compliance, 1.2, 0.0,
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
        field.shockwaves[0] =
            CausalShockwave::new(Vec3::new(0.0, 1.5, -4.0), 1.0, 140.0, 0.6, 0.0, 0.0);

        // Blast for 4 frames
        for _ in 0..4 {
            advect_causal_splats_cpu(&mut splats, &anchors, &field);
            field.time += field.dt;
        }
        let peak_disp = (splats[0].position() - rest).length();
        assert!(
            peak_disp > 0.1,
            "shockwave must displace foliage splat (got {peak_disp})"
        );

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
        field.shockwaves[0] =
            CausalShockwave::new(Vec3::new(0.0, 1.5, -5.5), 0.8, 85.0, 1.4, 12.0, 0.05);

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
        let energy_rel_diff =
            ((gpu.total_hdr_energy - cpu_hdr_energy).abs()) / cpu_hdr_energy.max(1e-6);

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

    #[test]
    fn relightable_48b_splat_khr_spz_and_rg11b10_roundtrip() {
        assert_eq!(std::mem::size_of::<RelightableCausalSplat48>(), 48);
        assert_eq!(std::mem::size_of::<TileSplatSortKey>(), 8);
        assert_eq!(std::mem::size_of::<RadixDispatchMeta>(), 16);
        assert_eq!(std::mem::size_of::<SplatRelightUniforms>(), 64);

        // Verify KHR_spz 10-10-10-2 smallest-3 quaternion accuracy (~0.08 deg average, <0.20 deg worst-case)
        let mut max_angle_deg = 0.0_f32;
        let mut sum_angle_deg = 0.0_f32;
        for i in 0..200 {
            let t = i as f32 * 0.13;
            let axis = Vec3::new((t * 1.1).sin(), (t * 0.7).cos(), (t * 1.7).sin()).normalize();
            let q = Quat::from_axis_angle(axis, t * 1.9);
            let packed = pack_quat_spz_10_10_10_2(q);
            let unpacked = unpack_quat_spz_10_10_10_2(packed);
            let dot = q.dot(unpacked).abs().clamp(0.0, 1.0);
            let angle_deg = (2.0 * dot.acos()).to_degrees();
            max_angle_deg = max_angle_deg.max(angle_deg);
            sum_angle_deg += angle_deg;
        }
        let mean_angle_deg = sum_angle_deg / 200.0;
        assert!(
            mean_angle_deg <= 0.09,
            "KHR_spz 10-10-10-2 mean angular error {mean_angle_deg:.4} deg exceeded ~0.08 deg"
        );
        assert!(
            max_angle_deg <= 0.20,
            "KHR_spz 10-10-10-2 max angular error {max_angle_deg:.4} deg exceeded 0.20 deg"
        );

        let rot = Quat::from_axis_angle(Vec3::new(0.2, 0.9, -0.4).normalize(), 1.35);
        let normal = Vec3::new(-0.3, 0.85, 0.42).normalize();
        let splat = RelightableCausalSplat48::new(
            Vec3::new(2.5, -1.25, -4.0),
            rot,
            Vec3::new(0.18, 0.09, 0.12),
            0.88,
            [1.45, 0.62, 0.19],
            normal,
            0.35,
            0.15,
            0.60,
            0.40,
            42,
            [2.5, 0.8, 0.15],
            7,
            2,
            CausalMaterialKind::Foliage,
        );

        assert!((splat.position() - Vec3::new(2.5, -1.25, -4.0)).length() < 1e-6);
        assert!((splat.normal().dot(normal) - 1.0).abs() < 1e-4);
        assert_eq!(splat.cluster_binding_idx, 42);
        let surf = splat.to_rays_house_surface(4.0, [0.5, -0.25], 11);
        assert_eq!(surf.pos_depth[3], 4.0);
        assert_eq!(surf.motion_flags_id[3], 11.0);
    }

    #[test]
    fn splats_lsd_radix_and_relight_wgsl_validate_with_naga() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        for (label, src) in [
            ("CAUSAL_GAUSSIAN_SPLATS_WGSL", CAUSAL_GAUSSIAN_SPLATS_WGSL),
            ("SPLATS_LSD_RADIX_WGSL", SPLATS_LSD_RADIX_WGSL),
            ("SPLATS_RELIGHT_WGSL", SPLATS_RELIGHT_WGSL),
            (
                "WGSL_PACK_RELEASABLE_CAUSAL_SPLATS",
                WGSL_PACK_RELEASABLE_CAUSAL_SPLATS,
            ),
        ] {
            let module =
                wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} WGSL parse failed: {e:?}"));
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn tile_prefix_binning_bandwidth_savings_within_80mb() {
        // 100,000 splats @ 1920x1080 (32,400 tiles of 8x8), avg 4 tiles/splat
        let (brute_bytes, binned_bytes) =
            estimate_tile_scan_bandwidth_bytes(100_000, 1920, 1080, 4.0);
        let brute_mb = brute_bytes as f64 / (1024.0 * 1024.0);
        let binned_mb = binned_bytes as f64 / (1024.0 * 1024.0);
        assert!(
            binned_mb <= 80.0,
            "binned LSD radix tile-scan bandwidth {binned_mb:.2} MB exceeded 80 MB budget (brute={brute_mb:.2} MB)"
        );
        assert!(
            binned_bytes * 100 < brute_bytes,
            "binned LSD radix ({binned_mb:.2} MB) must save >100x over O(tiles*N) brute force ({brute_mb:.2} MB)"
        );
    }

    #[test]
    fn live_metal_relightable_splats_f_matrix_visbuf_and_lsd_radix_parity() {
        use crate::hybrid_visbuf_sdf::VisPixel64;
        use foreplay_core::causal_field::{
            ResponsePalette, WorldFieldCell32, WorldFieldCellUnpacked,
        };

        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live relightable causal splats test"
            );
            return;
        };

        const COUNT: usize = 512;
        const W: u32 = 128;
        const H: u32 = 96;

        let palette = ResponsePalette::curated_default();
        let cards = palette.gpu_cards();

        // Cluster 0: sheared/stretched & wet + hot burning cell
        let hot_wet_cell = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 620.0,
            moisture: 0.78,
            liquid_fraction: 0.25,
            fuel: 0.65,
            carbonization: 0.20,
            rut_depth_m: 0.08,
            ..Default::default()
        });
        let f_shear = Mat3::from_cols(
            Vec3::new(1.35, 0.25, 0.0),
            Vec3::new(0.10, 0.90, 0.0),
            Vec3::new(0.0, 0.15, 1.20),
        );
        let deltas = vec![ClusterProjectionDelta::from_deformation_gradient(
            f_shear,
            1.35,
            &hot_wet_cell,
        )];

        let mut rest_splats = Vec::with_capacity(COUNT);
        let mut bindings = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let t = i as f32;
            let angle = t * 2.399_963_2;
            let r = 0.2 + 1.8 * (t / COUNT as f32).sqrt();
            let pos = Vec3::new(
                angle.cos() * r,
                0.6 + 1.4 * ((i * 19) % 50) as f32 / 50.0,
                -3.5 - 2.0 * (t / COUNT as f32),
            );
            let rot = Quat::from_axis_angle(Vec3::Y, angle * 0.2);
            let normal = Vec3::new(angle.cos() * 0.4, 0.85, 0.35).normalize();
            rest_splats.push(RelightableCausalSplat48::new(
                pos,
                rot,
                Vec3::new(0.14, 0.10, 0.10),
                0.85,
                [0.45, 0.75, 0.35],
                normal,
                0.45,
                0.05,
                0.1,
                0.0,
                i as u32,
                [0.0, 0.0, 0.0],
                1,
                0,
                CausalMaterialKind::Foliage,
            ));
            let local_off = Vec3::new((angle.cos() * 0.5).clamp(-1.0, 1.0), 0.25, 0.0);
            bindings.push(CausalClusterBinding16::new(
                0,
                foreplay_core::causal_field::ResponseCardId::DryTimber.as_u16(),
                0,
                0.85,
                1.0,
                local_off,
                0,
            ));
        }

        let mut camera =
            PerspectiveCamera3D::new(Vec3::new(0.0, 1.4, 1.2), 60.0, W as f32 / H as f32);
        camera.look_at(Vec3::new(0.0, 1.2, -4.5), Vec3::Y);
        let relight_u = SplatRelightUniforms {
            camera_pos_count: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                COUNT as f32,
            ],
            ..Default::default()
        };

        // CPU reference
        let mut cpu_live = rest_splats.clone();
        advect_relightable_splats_with_clusters_cpu(
            &rest_splats,
            &mut cpu_live,
            &bindings,
            &deltas,
            &cards,
        );
        let cam_u = SplatCameraUniforms::from_camera(&camera, W, H, COUNT as u32);
        let cpu_proj = project_relightable_splats_cpu(
            &cpu_live, &bindings, &deltas, &cards, &cam_u, &relight_u,
        );
        let cpu_hdr = bin_and_raster_causal_splats_cpu(&cpu_proj, &cam_u, None);
        let cpu_energy: f64 = cpu_hdr
            .iter()
            .map(|p| (p[0] as f64) + (p[1] as f64) + (p[2] as f64))
            .sum();

        // GPU execution
        let pipeline = RelightableCausalSplatPipeline::new(device);
        let gpu_out = pipeline
            .execute_frame(
                device,
                queue,
                &rest_splats,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
            )
            .expect("live Metal relightable splat frame must succeed");

        assert!(gpu_out.total_tile_pairs > 0);
        assert!(gpu_out.total_hdr_energy > 50.0);
        let energy_rel_diff = (gpu_out.total_hdr_energy - cpu_energy).abs() / cpu_energy.max(1e-6);
        assert!(
            energy_rel_diff < 0.03,
            "Relightable GPU vs CPU energy diff {:.3}% exceeded 3% (gpu={:.2}, cpu={:.2})",
            energy_rel_diff * 100.0,
            gpu_out.total_hdr_energy,
            cpu_energy
        );

        // Verify combustion emission & wetness were pushed forward onto splats
        let mut max_pos_err = 0.0_f32;
        for (g, c) in gpu_out.advected_splats.iter().zip(cpu_live.iter()) {
            max_pos_err = max_pos_err.max((g.position() - c.position()).length());
        }
        assert!(
            max_pos_err < 1e-3,
            "Cluster F-matrix push-forward max_pos_err={max_pos_err}"
        );
        assert!(
            gpu_out.advected_splats[0].emissive_rgb()[0] > 0.5,
            "hot burning cell must ignite combustion emission"
        );
        assert!(
            gpu_out.advected_splats[0].pbr_params()[2] >= 0.65,
            "wet cell must drive optical wetness darkening/clearcoat"
        );

        // Verify VisPixel64 depth occlusion: placing opaque VisPixel64 wall right in front of camera must cull splats!
        let near_wall = VisPixel64::pack_meshlet(VisPixel64::depth_to_u24(0.01), 1, 1, 0).0;
        let visbuf = vec![near_wall; (W * H) as usize];
        let gpu_occluded = pipeline
            .execute_frame(
                device,
                queue,
                &rest_splats,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                Some(&visbuf),
            )
            .expect("VisPixel64 occluded frame must succeed");
        assert!(
            gpu_occluded.total_hdr_energy < 1e-3,
            "opaque VisPixel64 wall at depth 0.01 must occlude splats, got energy={}",
            gpu_occluded.total_hdr_energy
        );

        // Verify steady-frame zero-readback GPU-resident encode path submits cleanly with zero Metal errors
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let rest_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zrb_rest"),
            contents: bytemuck::cast_slice(&rest_splats),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let live_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zrb_live"),
            contents: bytemuck::cast_slice(&rest_splats),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bindings_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zrb_bind"),
            contents: bytemuck::cast_slice(&bindings),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let deltas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zrb_deltas"),
            contents: bytemuck::cast_slice(&deltas),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cards_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zrb_cards"),
            contents: bytemuck::cast_slice(&cards),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let surf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zrb_rays_house_surf"),
            size: (COUNT * std::mem::size_of::<RaysHouseSurface>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hdr_tex = create_hdr_storage_tex(device, W, H, "zrb_hdr");
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zrb_enc"),
        });
        let _meta = pipeline.encode_frame_zero_readback(
            device,
            &mut enc,
            &rest_buf,
            &live_buf,
            &bindings_buf,
            &deltas_buf,
            &cards_buf,
            &relight_u,
            &camera,
            W,
            H,
            COUNT as u32,
            None,
            &hdr_view,
            Some(&surf_buf),
        );
        queue.submit(Some(enc.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal zero-readback poll");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "zero-readback steady frame produced validation error: {err:?}"
        );
    }

    #[test]
    fn pack_causal_splats_to_bvh_leaves_gpu_cpu_parity_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let splats = vec![
            CausalGaussianSplat::new(
                Vec3::new(-0.8, 1.2, -2.5),
                Vec3::new(2.0, 0.3, -0.5),
                Vec3::new(0.25, 0.15, 0.20),
                Quat::from_axis_angle(Vec3::Y, 0.4),
                [0.2, 0.85, 0.25],
                0.88,
                CausalMaterialKind::Foliage,
                0.8,
                1.0,
                0.2,
            ),
            CausalGaussianSplat::new(
                Vec3::new(0.0, 1.5, -2.2),
                Vec3::new(-1.0, -0.4, 0.8),
                Vec3::new(0.30, 0.30, 0.30),
                Quat::IDENTITY,
                [0.9, 0.95, 1.0],
                0.75,
                CausalMaterialKind::Snow,
                0.9,
                0.5,
                0.4,
            ),
            CausalGaussianSplat::new(
                Vec3::new(0.7, 1.1, -2.8),
                Vec3::new(1.5, 0.8, 1.2),
                Vec3::new(0.22, 0.18, 0.25),
                Quat::from_axis_angle(Vec3::X, 0.3),
                [0.35, 0.65, 0.95],
                0.60,
                CausalMaterialKind::WaterMist,
                0.95,
                0.3,
                0.5,
            ),
            CausalGaussianSplat::new(
                Vec3::new(0.2, 2.0, -3.0),
                Vec3::new(0.4, 1.4, -0.2),
                Vec3::new(0.45, 0.45, 0.45),
                Quat::IDENTITY,
                [0.55, 0.55, 0.58],
                0.50,
                CausalMaterialKind::Smoke,
                0.9,
                0.2,
                1.0,
            ),
            CausalGaussianSplat::new(
                Vec3::new(-0.3, 0.8, -1.8),
                Vec3::new(6.0, 2.5, -1.0),
                Vec3::new(0.18, 0.12, 0.14),
                Quat::from_axis_angle(Vec3::Z, 0.7),
                [0.95, 0.45, 0.12],
                0.95,
                CausalMaterialKind::Debris,
                0.7,
                0.4,
                0.1,
            ),
        ];

        let mut curr_cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.3, 1.5), 55.0, 1.0);
        curr_cam.look_at(Vec3::new(0.0, 1.2, -2.5), Vec3::Y);
        let prev_cam = curr_cam.clone();
        let pack_u = CausalSplatBvhPackUniforms::from_cameras(
            &curr_cam,
            &prev_cam,
            64,
            64,
            splats.len() as u32,
            1.0 / 30.0,
        );

        let gpu = pack_causal_splats_to_bvh_leaves(Some((device, queue)), &splats, &pack_u)
            .expect("GPU pack_causal_splats_to_bvh_leaves must succeed");
        let cpu = pack_causal_splats_to_bvh_leaves_cpu(&splats, &pack_u);

        assert_eq!(gpu.relightable_splats.len(), splats.len());
        assert_eq!(gpu.canopy_leaves.len(), splats.len());
        assert_eq!(gpu.aabbs.len(), splats.len());
        assert_eq!(gpu.layer1_surfaces.len(), splats.len());
        assert_eq!(gpu.layer1_guides.len(), splats.len());

        for i in 0..splats.len() {
            assert!(
                (gpu.relightable_splats[i].position() - cpu.relightable_splats[i].position())
                    .length()
                    < 1e-5
            );
            assert!(
                (gpu.relightable_splats[i].opacity() - cpu.relightable_splats[i].opacity()).abs()
                    < 2e-3
            );
            assert!(
                (gpu.canopy_leaves[i].center() - cpu.canopy_leaves[i].center()).length() < 1e-5
            );
            let min_err = (Vec3::from_slice(&gpu.aabbs[i].min_splat_idx[..3])
                - Vec3::from_slice(&cpu.aabbs[i].min_splat_idx[..3]))
            .length();
            let max_err = (Vec3::from_slice(&gpu.aabbs[i].max_opacity[..3])
                - Vec3::from_slice(&cpu.aabbs[i].max_opacity[..3]))
            .length();
            assert!(
                min_err < 1e-4 && max_err < 1e-4,
                "AABB parity err: {min_err}, {max_err}"
            );

            // Verify motion vectors & transmittance are finite and non-trivial for moving splats
            let mv_g = [
                gpu.layer1_surfaces[i].motion_flags_id[0],
                gpu.layer1_surfaces[i].motion_flags_id[1],
            ];
            let mv_c = [
                cpu.layer1_surfaces[i].motion_flags_id[0],
                cpu.layer1_surfaces[i].motion_flags_id[1],
            ];
            assert!((mv_g[0] - mv_c[0]).abs() < 1e-3 && (mv_g[1] - mv_c[1]).abs() < 1e-3);
            assert!((mv_g[0].abs() + mv_g[1].abs()) > 0.05);
            assert!(
                (gpu.layer1_guides[i].diffuse_factor_fog[3]
                    - cpu.layer1_guides[i].diffuse_factor_fog[3])
                    .abs()
                    < 1e-4
            );
        }

        // Verify Layer-1 screen guide export preserves transmittance attenuation and motion vectors
        let screen_l1 = export_causal_splats_layer1_to_denoiser(
            &splats,
            &curr_cam,
            &prev_cam,
            64,
            64,
            1.0 / 30.0,
        );
        let min_t = screen_l1
            .guides
            .iter()
            .map(|g| g.diffuse_factor_fog[3])
            .fold(1.0_f32, f32::min);
        assert!(
            min_t < 0.5,
            "Layer-1 screen guides must attenuate transmittance at splat pixels, got min_t={min_t}"
        );
    }

    #[test]
    fn relightable_resident_cache_bin_upload_parity_and_zero_steady_allocs() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        const W: u32 = 160;
        const H: u32 = 120;
        const COUNT: usize = 512;

        let palette = foreplay_core::causal_field::ResponsePalette::curated_default();
        let cards = palette.gpu_cards();
        let deltas = vec![
            ClusterProjectionDelta::identity(),
            ClusterProjectionDelta {
                thermo_wet_char_rut_fp16: [
                    pack_f16x2(620.0, 0.72),
                    pack_f16x2(0.18, -0.05),
                ],
                ..ClusterProjectionDelta::identity()
            },
        ];

        let mut rest_splats = Vec::with_capacity(COUNT);
        let mut bindings = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let fx = (i % 32) as f32 / 31.0 - 0.5;
            let fy = (i / 32) as f32 / 15.0 - 0.5;
            let pos = Vec3::new(fx * 5.0, 1.1 + fy * 2.5, -3.5 - ((i % 7) as f32) * 0.25);
            let cell_idx = (i % 2) as u32;
            rest_splats.push(RelightableCausalSplat48::new(
                pos,
                Quat::from_axis_angle(Vec3::Y, (i as f32) * 0.13),
                Vec3::new(0.16, 0.12, 0.14),
                0.85,
                [0.25 + 0.5 * (i % 3) as f32 * 0.3, 0.45, 0.72],
                Vec3::new(0.15, 0.88, 0.45).normalize(),
                0.42,
                0.05,
                0.1,
                0.05,
                i as u32,
                [0.02, 0.01, 0.0],
                0,
                0,
                CausalMaterialKind::Foliage,
            ));
            bindings.push(CausalClusterBinding16::new(
                cell_idx,
                0,
                0,
                1.0,
                1.0,
                Vec3::ZERO,
                0,
            ));
        }

        let mut camera =
            PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 1.0), 60.0, W as f32 / H as f32);
        camera.look_at(Vec3::new(0.0, 1.1, -3.8), Vec3::Y);
        let relight_u = SplatRelightUniforms {
            camera_pos_count: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                COUNT as f32,
            ],
            ..Default::default()
        };

        let mut pipeline = RelightableCausalSplatPipeline::new(device);

        // Reject encode_resident before any splats are uploaded.
        let mut empty_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("empty_resident_enc"),
        });
        assert!(
            pipeline
                .encode_resident(
                    device,
                    queue,
                    &mut empty_enc,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &camera,
                    W,
                    H,
                    None,
                    None,
                )
                .is_err()
        );
        drop(empty_enc);

        // Reject corrupt / truncated / misaligned / non-finite binary streams cleanly.
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, &[]),
            Err(CausalSplatBinError::Empty)
        );
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, CAUSAL_SPLAT48_BIN_MAGIC),
            Err(CausalSplatBinError::BadHeader)
        );
        let mut bad_ver = vec![0u8; CAUSAL_SPLAT48_BIN_HEADER_LEN];
        bad_ver[..8].copy_from_slice(CAUSAL_SPLAT48_BIN_MAGIC);
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, &bad_ver),
            Err(CausalSplatBinError::BadHeader)
        );
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, &[0u8; 47]),
            Err(CausalSplatBinError::MisalignedLength(47))
        );
        let framed = RelightableCausalSplat48::to_framed_bin_bytes(&rest_splats);
        let mut bad_count = framed.clone();
        bad_count[12..16].copy_from_slice(&((COUNT + 1) as u32).to_le_bytes());
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, &bad_count),
            Err(CausalSplatBinError::CountMismatch {
                expected: COUNT + 1,
                actual: COUNT,
            })
        );
        let mut nan_splats = rest_splats.clone();
        nan_splats[COUNT - 1].pos_xyz[0] = f32::NAN;
        let nan_bytes = RelightableCausalSplat48::to_framed_bin_bytes(&nan_splats);
        assert_eq!(
            pipeline.upload_splats_from_bin_bytes(device, queue, &nan_bytes),
            Err(CausalSplatBinError::NonFiniteSplat { index: COUNT - 1 })
        );

        // Framed aligned upload + encode_resident parity against execute_frame.
        let uploaded = pipeline
            .upload_splats_from_bin_bytes(device, queue, &framed)
            .expect("framed upload must succeed");
        assert_eq!(uploaded, COUNT);

        // Warm-up encode_resident (allocates resident & radix caches once).
        let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident_warm"),
        });
        let warm_frame = pipeline
            .encode_resident(
                device,
                queue,
                &mut warm_enc,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
                None,
            )
            .expect("warm encode_resident");
        let (hdr_staging, padded_row, hdr_staging_bytes) =
            create_hdr_readback_buffer(device, W, H);
        copy_hdr_tex_to_staging(&mut warm_enc, &warm_frame.hdr_tex, &hdr_staging, padded_row, W, H);
        queue.submit(Some(warm_enc.finish()));
        let resident_hdr =
            decode_hdr_readback(device, &hdr_staging, hdr_staging_bytes, padded_row, W, H)
                .expect("readback resident hdr");
        let resident_non_finite = resident_hdr
            .hdr_rgba
            .iter()
            .filter(|px| px.iter().any(|v| !v.is_finite()))
            .count();
        assert_eq!(resident_non_finite, 0, "resident HDR must have zero non-finite pixels");

        // Steady frames 2..5: ZERO cache alloc rounds and ZERO live HAL buffer delta!
        let allocs_before = pipeline.cache_alloc_count();
        let hal_bufs_before = device.get_internal_counters().hal.buffers.read();
        for _ in 0..4 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident_steady"),
            });
            let _f = pipeline
                .encode_resident(
                    device,
                    queue,
                    &mut enc,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &camera,
                    W,
                    H,
                    None,
                    None,
                )
                .expect("steady encode_resident");
            queue.submit(Some(enc.finish()));
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("steady resident poll");
        assert_eq!(
            pipeline.cache_alloc_count(),
            allocs_before,
            "steady encode_resident frames must not reallocate cached GPU resources"
        );
        let hal_bufs_after = device.get_internal_counters().hal.buffers.read();
        assert_eq!(
            hal_bufs_after, hal_bufs_before,
            "steady encode_resident frames must produce zero net HAL buffer allocations"
        );

        // Compare execute_frame output pixel-for-pixel with encode_resident output.
        let exec_out = pipeline
            .execute_frame(
                device,
                queue,
                &rest_splats,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
            )
            .expect("execute_frame parity check");
        let exec_non_finite = exec_out
            .hdr_rgba
            .iter()
            .filter(|px| px.iter().any(|v| !v.is_finite()))
            .count();
        assert_eq!(exec_non_finite, 0, "execute_frame HDR must have zero non-finite pixels");
        let mut max_px_diff = 0.0_f32;
        for (a, b) in resident_hdr.hdr_rgba.iter().zip(exec_out.hdr_rgba.iter()) {
            for c in 0..4 {
                max_px_diff = max_px_diff.max((a[c] - b[c]).abs());
            }
        }
        assert!(
            max_px_diff == 0.0,
            "encode_resident HDR must match execute_frame HDR exactly, got max_diff={max_px_diff}"
        );

        // Steady execute_frame calls (2..5) must reuse staging + GPU allocations (zero allocs!).
        let exec_allocs_before = pipeline.cache_alloc_count();
        let exec_hal_before = device.get_internal_counters().hal.buffers.read();
        for _ in 0..4 {
            let out = pipeline
                .execute_frame(
                    device,
                    queue,
                    &rest_splats,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &camera,
                    W,
                    H,
                    None,
                )
                .expect("steady execute_frame");
            assert_eq!(out.total_tile_pairs, exec_out.total_tile_pairs);
        }
        assert_eq!(
            pipeline.cache_alloc_count(),
            exec_allocs_before,
            "steady execute_frame calls must not reallocate cached GPU or staging resources"
        );
        assert_eq!(
            device.get_internal_counters().hal.buffers.read(),
            exec_hal_before,
            "steady execute_frame calls must produce zero net HAL buffer allocations"
        );

        // Unaligned raw upload must reject non-finite before mutating resident count, then succeed.
        let mut unaligned_buf = vec![0u32; (framed.len() / 4) + 2];
        let unaligned_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut unaligned_buf);
        unaligned_bytes[1..1 + framed.len()].copy_from_slice(&framed);
        let unaligned_uploaded = pipeline
            .upload_splats_from_bin_bytes(device, queue, &unaligned_bytes[1..1 + framed.len()])
            .expect("unaligned framed upload must succeed via write_buffer_with");
        assert_eq!(unaligned_uploaded, COUNT);
        let mut enc_u = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident_unaligned"),
        });
        let f_u = pipeline
            .encode_resident(
                device,
                queue,
                &mut enc_u,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
                None,
            )
            .expect("encode after unaligned upload");
        copy_hdr_tex_to_staging(&mut enc_u, &f_u.hdr_tex, &hdr_staging, padded_row, W, H);
        queue.submit(Some(enc_u.finish()));
        let unaligned_hdr =
            decode_hdr_readback(device, &hdr_staging, hdr_staging_bytes, padded_row, W, H)
                .expect("readback unaligned resident hdr");
        assert_eq!(unaligned_hdr.hdr_rgba, exec_out.hdr_rgba);

        // Bad upload after valid upload must not clobber resident_splat_count.
        assert!(pipeline.upload_splats_from_bin_bytes(device, queue, &nan_bytes).is_err());
        let mut enc_after_err = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident_after_err"),
        });
        let f_after_err = pipeline
            .encode_resident(
                device,
                queue,
                &mut enc_after_err,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
                None,
            )
            .expect("resident state must survive rejected upload");
        assert_eq!(f_after_err.splat_count, COUNT as u32);
        queue.submit(Some(enc_after_err.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("final poll");
    }

    #[test]
    fn bench_relightable_resident_vs_uncached_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        const W: u32 = 320;
        const H: u32 = 180;
        const COUNT: usize = 2048;
        const ITERS: usize = 12;

        let cards = foreplay_core::causal_field::ResponsePalette::curated_default().gpu_cards();
        let deltas = vec![ClusterProjectionDelta::identity()];
        let mut rest_splats = Vec::with_capacity(COUNT);
        let mut bindings = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let fx = (i % 64) as f32 / 63.0 - 0.5;
            let fy = (i / 64) as f32 / 31.0 - 0.5;
            rest_splats.push(RelightableCausalSplat48::new(
                Vec3::new(fx * 6.0, 1.0 + fy * 3.0, -3.5 - ((i % 9) as f32) * 0.2),
                Quat::IDENTITY,
                Vec3::new(0.14, 0.10, 0.12),
                0.8,
                [0.4, 0.6, 0.8],
                Vec3::Y,
                0.45,
                0.0,
                0.0,
                0.0,
                i as u32,
                [0.0; 3],
                0,
                0,
                CausalMaterialKind::Foliage,
            ));
            bindings.push(CausalClusterBinding16::new(
                0,
                0,
                0,
                1.0,
                1.0,
                Vec3::ZERO,
                0,
            ));
        }

        let mut camera =
            PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 1.2), 60.0, W as f32 / H as f32);
        camera.look_at(Vec3::new(0.0, 1.0, -3.8), Vec3::Y);
        let relight_u = SplatRelightUniforms {
            camera_pos_count: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                COUNT as f32,
            ],
            ..Default::default()
        };

        let mut pipe = RelightableCausalSplatPipeline::new(device);
        let framed = RelightableCausalSplat48::to_framed_bin_bytes(&rest_splats);
        let _ = pipe
            .upload_splats_from_bin_bytes(device, queue, &framed)
            .expect("upload bench splats");

        // Warm-up.
        let _ = pipe
            .execute_frame(
                device,
                queue,
                &rest_splats,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &camera,
                W,
                H,
                None,
            )
            .expect("warmup execute_frame");

        // BEFORE simulation: fresh per-frame buffer/texture/staging alloc + 4 blocking polls
        // (mirrors pre-kintsugi execute_frame).
        let uncached_pipe = RelightableCausalSplatPipeline::new(device);
        let t_uncached = Instant::now();
        for _ in 0..ITERS {
            let splats_byte_len = std::mem::size_of_val(rest_splats.as_slice());
            let rest_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench_u_rest"),
                contents: bytemuck::cast_slice(&rest_splats),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let live_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench_u_live"),
                contents: bytemuck::cast_slice(&rest_splats),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench_u_bind"),
                contents: bytemuck::cast_slice(&bindings),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let d_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench_u_deltas"),
                contents: bytemuck::cast_slice(&deltas),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let c_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bench_u_cards"),
                contents: bytemuck::cast_slice(&cards),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let hdr_tex = create_hdr_storage_tex(device, W, H, "bench_u_hdr");
            let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_u_enc"),
            });
            let meta = uncached_pipe.encode_frame_zero_readback(
                device,
                &mut enc,
                &rest_buf,
                &live_buf,
                &b_buf,
                &d_buf,
                &c_buf,
                &relight_u,
                &camera,
                W,
                H,
                COUNT as u32,
                None,
                &hdr_view,
                None,
            );
            let s_rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_u_s_rb"),
                size: splats_byte_len as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let m_rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_u_m_rb"),
                size: std::mem::size_of::<RadixDispatchMeta>() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let (h_rb, padded_row, h_bytes) = create_hdr_readback_buffer(device, W, H);
            enc.copy_buffer_to_buffer(&live_buf, 0, &s_rb, 0, splats_byte_len as u64);
            enc.copy_buffer_to_buffer(
                &meta.meta_buf,
                0,
                &m_rb,
                0,
                std::mem::size_of::<RadixDispatchMeta>() as u64,
            );
            copy_hdr_tex_to_staging(&mut enc, &hdr_tex, &h_rb, padded_row, W, H);
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let _ = readback_buffer(device, &s_rb, splats_byte_len);
            let _ = readback_buffer(device, &m_rb, std::mem::size_of::<RadixDispatchMeta>());
            let _ = decode_hdr_readback(device, &h_rb, h_bytes, padded_row, W, H);
        }
        let before_ms_per_frame = t_uncached.elapsed().as_secs_f64() * 1_000.0 / (ITERS as f64);

        // AFTER (cached execute_frame: 0 allocs, single poll, zero intermediate Vec<u8>).
        let exec_allocs_start = pipe.cache_alloc_count();
        let t_cached_exec = Instant::now();
        for _ in 0..ITERS {
            let out = pipe
                .execute_frame(
                    device,
                    queue,
                    &rest_splats,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &camera,
                    W,
                    H,
                    None,
                )
                .expect("cached execute_frame");
            assert!(out.total_tile_pairs > 0);
        }
        let cached_exec_ms = t_cached_exec.elapsed().as_secs_f64() * 1_000.0 / (ITERS as f64);
        let exec_alloc_delta = pipe.cache_alloc_count() - exec_allocs_start;

        // AFTER (resident encode_resident: 0 allocs, 0 readbacks, single wait at end of batch).
        let res_allocs_start = pipe.cache_alloc_count();
        let t_resident = Instant::now();
        for _ in 0..ITERS {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_res_enc"),
            });
            let _ = pipe
                .encode_resident(
                    device,
                    queue,
                    &mut enc,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &camera,
                    W,
                    H,
                    None,
                    None,
                )
                .expect("bench encode_resident");
            queue.submit(Some(enc.finish()));
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("bench resident poll");
        let resident_ms = t_resident.elapsed().as_secs_f64() * 1_000.0 / (ITERS as f64);
        let res_alloc_delta = pipe.cache_alloc_count() - res_allocs_start;

        eprintln!(
            "W3-B M5 Metal bench ({COUNT} splats @ {W}x{H}, {ITERS} frames): \
             before_uncached_exec={before_ms_per_frame:.3}ms/f | \
             after_cached_exec={cached_exec_ms:.3}ms/f ({:.2}x, alloc_delta={exec_alloc_delta}) | \
             after_encode_resident={resident_ms:.3}ms/f ({:.2}x, alloc_delta={res_alloc_delta})",
            before_ms_per_frame / cached_exec_ms.max(1e-6),
            before_ms_per_frame / resident_ms.max(1e-6),
        );

        assert_eq!(exec_alloc_delta, 0);
        assert_eq!(res_alloc_delta, 0);
        if std::env::var_os("FOREPLAY_ENFORCE_SPLAT_PERF").is_some() {
            assert!(
                resident_ms < before_ms_per_frame,
                "resident encode ({resident_ms:.3}ms) must beat uncached execute_frame ({before_ms_per_frame:.3}ms)"
            );
        }
    }

    #[test]
    fn staging_unmap_guard_cancels_pending_maps_for_safe_retry() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w3b_unmap_guard_retry_rb"),
            size: 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Simulate early exit (e.g. device.poll returning Err) right after map_async:
        // dropping the armed guard must abort the pending map and return the buffer to Idle.
        let (tx_abort, rx_abort) = std::sync::mpsc::channel();
        {
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_abort.send(r);
                });
            let _guard = MappedUnmapGuard::new(&staging, true);
        }
        assert!(
            rx_abort
                .try_recv()
                .expect("abort callback must fire synchronously on unmap")
                .is_err(),
            "aborted pending map must report Err"
        );

        // Disarming on an already-Idle buffer must not emit a NotMapped validation error.
        {
            let mut g = MappedUnmapGuard::new(&staging, true);
            g.disarm();
        }

        // Subsequent retry on the exact same cached staging buffer must succeed cleanly.
        queue.submit([]);
        let (tx_ok, rx_ok) = std::sync::mpsc::channel();
        {
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_ok.send(r);
            });
            let _guard = MappedUnmapGuard::new(&staging, true);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("retry poll must succeed");
            assert!(
                rx_ok
                    .recv()
                    .expect("retry callback channel")
                    .is_ok(),
                "cached staging buffer must map cleanly after aborted poll"
            );
            let view = staging
                .slice(..)
                .get_mapped_range()
                .expect("mapped retry view");
            assert_eq!(view.len(), 64);
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "unmap guard abort/disarm/retry must emit zero validation errors: {err:?}"
        );
    }

    #[test]
    fn execute_frame_concurrent_two_threads_serialized_cleanly() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        let palette = foreplay_core::causal_field::ResponsePalette::curated_default();
        let cards = palette.gpu_cards();
        let deltas = vec![
            ClusterProjectionDelta::identity(),
            ClusterProjectionDelta {
                thermo_wet_char_rut_fp16: [
                    pack_f16x2(540.0, 0.55),
                    pack_f16x2(0.12, -0.04),
                ],
                ..ClusterProjectionDelta::identity()
            },
        ];

        let make_scene = |count: usize, width: u32, height: u32, rgb: [f32; 3], z_off: f32| {
            let mut splats = Vec::with_capacity(count);
            let mut bindings = Vec::with_capacity(count);
            for i in 0..count {
                let fx = (i % 16) as f32 / 15.0 - 0.5;
                let fy = (i / 16) as f32 / (count.div_ceil(16).max(2) - 1) as f32 - 0.5;
                let pos = Vec3::new(fx * 3.6, 1.0 + fy * 2.0, z_off - ((i % 5) as f32) * 0.2);
                splats.push(RelightableCausalSplat48::new(
                    pos,
                    Quat::from_axis_angle(Vec3::Y, (i as f32) * 0.17),
                    Vec3::new(0.18, 0.14, 0.16),
                    0.88,
                    rgb,
                    Vec3::new(0.1, 0.9, 0.4).normalize(),
                    0.35,
                    0.05,
                    0.08,
                    0.04,
                    i as u32,
                    [0.01, 0.02, 0.0],
                    0,
                    0,
                    CausalMaterialKind::Foliage,
                ));
                bindings.push(CausalClusterBinding16::new(
                    (i % 2) as u32,
                    0,
                    0,
                    1.0,
                    1.0,
                    Vec3::ZERO,
                    0,
                ));
            }
            let mut camera =
                PerspectiveCamera3D::new(Vec3::new(0.0, 1.1, 1.2), 60.0, width as f32 / height as f32);
            camera.look_at(Vec3::new(0.0, 1.0, z_off), Vec3::Y);
            let relight_u = SplatRelightUniforms {
                camera_pos_count: [
                    camera.position.x,
                    camera.position.y,
                    camera.position.z,
                    count as f32,
                ],
                ..Default::default()
            };
            (splats, bindings, camera, relight_u)
        };

        const W_A: u32 = 128;
        const H_A: u32 = 96;
        const W_B: u32 = 96;
        const H_B: u32 = 64;
        let (splats_a, bindings_a, cam_a, relight_a) =
            make_scene(64, W_A, H_A, [0.9, 0.25, 0.15], -3.2);
        let (splats_b, bindings_b, cam_b, relight_b) =
            make_scene(48, W_B, H_B, [0.15, 0.35, 0.92], -3.8);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = RelightableCausalSplatPipeline::new(device);

        // Sequential reference outputs for both distinct workloads.
        let ref_a = pipeline
            .execute_frame(
                device,
                queue,
                &splats_a,
                &bindings_a,
                &deltas,
                &cards,
                &relight_a,
                &cam_a,
                W_A,
                H_A,
                None,
            )
            .expect("reference frame A");
        let ref_b = pipeline
            .execute_frame(
                device,
                queue,
                &splats_b,
                &bindings_b,
                &deltas,
                &cards,
                &relight_b,
                &cam_b,
                W_B,
                H_B,
                None,
            )
            .expect("reference frame B");

        let assert_exact_finite = |label: &str, out: &RelightableSplatFrameOutput, expected: &RelightableSplatFrameOutput| {
            assert_eq!(out.width, expected.width, "{label} width");
            assert_eq!(out.height, expected.height, "{label} height");
            assert_eq!(out.visible_splats, expected.visible_splats, "{label} visible_splats");
            assert_eq!(out.total_tile_pairs, expected.total_tile_pairs, "{label} total_tile_pairs");
            assert_eq!(out.hdr_rgba.len(), expected.hdr_rgba.len(), "{label} hdr len");
            assert!(out.total_hdr_energy.is_finite(), "{label} total_hdr_energy finite");
            assert!(out.min_transmittance.is_finite(), "{label} min_transmittance finite");
            assert!(out.max_transmittance.is_finite(), "{label} max_transmittance finite");
            for (i, (px, ref_px)) in out.hdr_rgba.iter().zip(expected.hdr_rgba.iter()).enumerate() {
                for c in 0..4 {
                    assert!(px[c].is_finite(), "{label} hdr[{i}][{c}] not finite: {}", px[c]);
                    assert_eq!(
                        px[c].to_bits(),
                        ref_px[c].to_bits(),
                        "{label} hdr[{i}][{c}] mismatch: got {}, expected {}",
                        px[c],
                        ref_px[c]
                    );
                }
            }
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&out.advected_splats),
                bytemuck::cast_slice::<_, u8>(&expected.advected_splats),
                "{label} advected_splats bytes must match reference exactly"
            );
        };

        assert_exact_finite("ref_a_sanity", &ref_a, &ref_a);
        assert_exact_finite("ref_b_sanity", &ref_b, &ref_b);

        const ITERS: usize = 8;
        let barrier = std::sync::Barrier::new(2);
        let (outs_a, outs_b) = std::thread::scope(|s| {
            let ta = s.spawn(|| {
                let mut outs = Vec::with_capacity(ITERS);
                for _ in 0..ITERS {
                    barrier.wait();
                    outs.push(pipeline.execute_frame(
                        device,
                        queue,
                        &splats_a,
                        &bindings_a,
                        &deltas,
                        &cards,
                        &relight_a,
                        &cam_a,
                        W_A,
                        H_A,
                        None,
                    ));
                }
                outs
            });
            let tb = s.spawn(|| {
                let mut outs = Vec::with_capacity(ITERS);
                for _ in 0..ITERS {
                    barrier.wait();
                    outs.push(pipeline.execute_frame(
                        device,
                        queue,
                        &splats_b,
                        &bindings_b,
                        &deltas,
                        &cards,
                        &relight_b,
                        &cam_b,
                        W_B,
                        H_B,
                        None,
                    ));
                }
                outs
            });
            (
                ta.join().expect("thread A panicked"),
                tb.join().expect("thread B panicked"),
            )
        });

        for (iter, res) in outs_a.into_iter().enumerate() {
            let out = res.unwrap_or_else(|e| panic!("thread A iter {iter} failed: {e}"));
            assert_exact_finite(&format!("thread_a_iter_{iter}"), &out, &ref_a);
        }
        for (iter, res) in outs_b.into_iter().enumerate() {
            let out = res.unwrap_or_else(|e| panic!("thread B iter {iter} failed: {e}"));
            assert_exact_finite(&format!("thread_b_iter_{iter}"), &out, &ref_b);
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "concurrent execute_frame calls must emit zero validation errors: {err:?}"
        );
    }

    #[test]
    fn causal_splats_all_pass_modules_validate_and_run_under_strict_webgpu_default_limits() {
        use wgpu::naga::{
            front::wgsl::parse_str,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        // 1. Static + Naga validation of ALL 17 compiled per-pass WGSL modules:
        //    every module must declare <= 6 storage buffers (<= 8 WebGPU Limits::default) and
        //    <= 1 storage texture (<= 4 WebGPU Limits::default).
        let modules = causal_splats_all_pass_wgsl_modules();
        assert_eq!(modules.len(), 17);
        let mut max_storage_bufs = 0u32;
        let mut max_storage_tex = 0u32;
        for (name, src) in &modules {
            let storage_bufs = src.matches("var<storage").count() as u32;
            let storage_tex = src.matches("texture_storage_2d").count() as u32;
            assert!(
                storage_bufs <= CAUSAL_SPLATS_MAX_STORAGE_BUFFERS_PER_STAGE && storage_bufs <= 8,
                "module {name} declares {storage_bufs} storage buffers (> 6 / > 8 WebGPU core limit)"
            );
            assert!(
                storage_tex <= CAUSAL_SPLATS_MAX_STORAGE_TEXTURES_PER_STAGE && storage_tex <= 4,
                "module {name} declares {storage_tex} storage textures (> 1 / > 4 WebGPU core limit)"
            );
            max_storage_bufs = max_storage_bufs.max(storage_bufs);
            max_storage_tex = max_storage_tex.max(storage_tex);

            let parsed = parse_str(src).unwrap_or_else(|e| panic!("{name} WGSL parse failed: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
                .validate(&parsed)
                .unwrap_or_else(|e| panic!("{name} Naga validation failed: {e:?}"));
        }
        assert_eq!(max_storage_bufs, CAUSAL_SPLATS_MAX_STORAGE_BUFFERS_PER_STAGE);
        assert_eq!(max_storage_tex, CAUSAL_SPLATS_MAX_STORAGE_TEXTURES_PER_STAGE);

        // 2. Live pipeline creation & execution on a strict wgpu::Limits::default() + Features::empty() device.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP strict WebGPU default limits live execution: no GPU adapter");
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("w10_causal_splats_strict_limits_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP strict WebGPU default limits live execution: request_device failed");
            return;
        };
        assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
        assert_eq!(device.limits().max_storage_textures_per_shader_stage, 4);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _causal_pipe = CausalGaussianSplatPipeline::new(&device);
        let relight_pipe = RelightableCausalSplatPipeline::new(&device);

        let splats = vec![
            RelightableCausalSplat48::new(
                Vec3::new(0.0, 0.0, -3.5),
                Quat::IDENTITY,
                Vec3::splat(0.25),
                0.9,
                [0.85, 0.45, 0.25],
                Vec3::new(0.0, 1.0, 0.0),
                0.35,
                0.0,
                0.0,
                0.0,
                0,
                [0.0; 3],
                0,
                0,
                CausalMaterialKind::Foliage,
            ),
            RelightableCausalSplat48::new(
                Vec3::new(0.3, 0.15, -4.0),
                Quat::IDENTITY,
                Vec3::splat(0.22),
                0.85,
                [0.25, 0.65, 0.90],
                Vec3::new(0.0, 1.0, 0.0),
                0.45,
                0.1,
                0.0,
                0.0,
                1,
                [0.0; 3],
                0,
                0,
                CausalMaterialKind::Foliage,
            ),
        ];
        let bindings = vec![CausalClusterBinding16::default(); splats.len()];
        let deltas = vec![ClusterProjectionDelta::identity()];
        let cards = vec![ResponseCardGpu128::default()];
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 0.0), 60.0, 1.0);
        cam.look_at(Vec3::new(0.0, 0.0, -3.5), Vec3::Y);
        let relight_u = SplatRelightUniforms {
            camera_pos_count: [
                cam.position.x,
                cam.position.y,
                cam.position.z,
                splats.len() as f32,
            ],
            ..Default::default()
        };
        let out = relight_pipe
            .execute_frame(
                &device,
                &queue,
                &splats,
                &bindings,
                &deltas,
                &cards,
                &relight_u,
                &cam,
                32,
                32,
                None,
            )
            .expect("RelightableCausalSplatPipeline::execute_frame must succeed on strict Limits::default()");
        assert_eq!(out.hdr_rgba.len(), 32 * 32);
        assert!(
            out.hdr_rgba.iter().all(|px| px.iter().all(|v| v.is_finite())),
            "strict Limits::default() splat frame produced non-finite HDR output"
        );
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "strict Limits::default() causal splats pipelines emitted validation error: {err:?}"
        );
        eprintln!(
            "causal_splats strict WebGPU Limits::default(): 17/17 pass modules <= {max_storage_bufs}/8 storage bufs, <= {max_storage_tex}/4 storage tex, 0 validation errors, all_finite=true"
        );
    }

    #[test]
    fn world_splat_radiance_cache_fast_camera_pan_zero_disocclusion_ghosting() {
        // 1. Static WebGPU core WGSL validation (Capabilities::empty(), <= 4/8 storage bufs).
        let storage_decls = WGSL_WORLD_SPLAT_RADIANCE_CACHE.matches("var<storage").count();
        assert_eq!(storage_decls, 4);
        assert!(storage_decls <= CAUSAL_SPLATS_MAX_STORAGE_BUFFERS_PER_STAGE as usize);
        let parsed = wgpu::naga::front::wgsl::parse_str(WGSL_WORLD_SPLAT_RADIANCE_CACHE)
            .expect("WGSL_WORLD_SPLAT_RADIANCE_CACHE must parse cleanly");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&parsed)
        .expect("WGSL_WORLD_SPLAT_RADIANCE_CACHE must validate under WebGPU core Naga capabilities");

        // 2. Request a strict `wgpu::Limits::default()` device (`Features::empty()`, 8 storage bufs).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("world_splat_radiance_cache_strict_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict Limits::default() device creation must succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        // 3. Place 4 world-space Gaussian surfels at cardinal directions (front, right, back, left)
        //    plus a 5th surfel overhead (+30 deg pitch) so rapid yaw/pitch sweeps disocclude surfels
        //    that were completely off-screen on earlier frames.
        let positions = [
            Vec3::new(0.0, 0.0, -3.0),   // 0 deg yaw (front)
            Vec3::new(3.0, 0.0, 0.0),    // 90 deg yaw (right)
            Vec3::new(0.0, 0.0, 3.0),    // 180 deg yaw (back)
            Vec3::new(-3.0, 0.0, 0.0),   // 270 deg yaw (left)
            Vec3::new(0.0, 1.75, -3.0),  // +30 deg pitch (overhead)
        ];
        let nrc_samples = [
            [1.6, 0.5, 0.2, 1.0],                // warm amber indirect bounce
            [0.2, 1.5, 0.4, 1.0],                // emerald indirect bounce
            [0.3, 0.6, 1.8, 1.0],                // cobalt sky bounce
            [1.4, 1.1, 0.3, 1.0],                // sunlit ochre bounce
            [f32::NAN, 1.2, f32::INFINITY, 1.0], // poisoned NaN/+Inf channels -> sanitized to [0, 1.2, 0]
        ];
        let base_splats: Vec<RelightableCausalSplat48> = positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| {
                RelightableCausalSplat48::new(
                    pos,
                    Quat::IDENTITY,
                    Vec3::splat(0.55),
                    0.95,
                    [0.0, 0.0, 0.0], // zero albedo so 100% of rendered light comes from cached indirect radiance
                    -pos.normalize(),
                    0.6,
                    0.0,
                    0.0,
                    0.0,
                    i as u32,
                    [0.0, 0.0, 0.0],
                    0,
                    0,
                    CausalMaterialKind::Foliage,
                )
            })
            .collect();

        let mut cache = WorldSplatRadianceCache::new(
            &device,
            base_splats.len() as u32,
            WorldSplatRadianceCacheConfig::default(),
        );
        cache.seed_base_emissive(&queue, &base_splats);

        let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world_splat_cache_test_splats"),
            contents: bytemuck::cast_slice(&base_splats),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        // Update GPU buffer via compute pass AND CPU reference via free function.
        cache.update_splat_radiance_from_nrc(&device, &queue, &splats_buf, &nrc_samples);
        let mut splats_cpu = base_splats.clone();
        update_splat_radiance_from_nrc(&mut cache, &mut splats_cpu, &nrc_samples);

        // Verify GPU-updated `RelightableCausalSplat48::emissive_rg11b10` matches CPU bit-for-bit!
        let splat_bytes = (base_splats.len() * std::mem::size_of::<RelightableCausalSplat48>()) as u64;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_splat_cache_rb"),
            size: splat_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("world_splat_cache_rb_enc"),
        });
        enc.copy_buffer_to_buffer(&splats_buf, 0, &rb, 0, splat_bytes);
        queue.submit(std::iter::once(enc.finish()));
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("splat cache readback poll failed");
        rx.recv()
            .expect("splat cache callback channel closed")
            .expect("splat cache map_async failed");
        let gpu_splats: Vec<RelightableCausalSplat48> = {
            let view = slice.get_mapped_range().expect("mapped range");
            let mut out = vec![RelightableCausalSplat48::default(); base_splats.len()];
            bytemuck::cast_slice_mut::<RelightableCausalSplat48, u8>(&mut out)
                .copy_from_slice(&view);
            out
        };
        rb.unmap();

        for (i, (g, c)) in gpu_splats.iter().zip(&splats_cpu).enumerate() {
            assert_eq!(
                g.emissive_rg11b10, c.emissive_rg11b10,
                "GPU vs CPU world-space cached emissive_rg11b10 mismatch at splat {i}"
            );
            let em = g.emissive_rgb();
            assert!(
                em.iter().all(|v| v.is_finite() && *v >= 0.0),
                "non-finite cached radiance at splat {i}: {em:?}"
            );
        }
        // Splat 4 had [NaN, 1.2, +Inf] -> NaN/+Inf channels sanitized to 0, green channel preserved!
        let s4_em = gpu_splats[4].emissive_rgb();
        assert_eq!(s4_em[0], 0.0);
        assert!((s4_em[1] - 1.2).abs() < 0.02, "expected sanitized green ~1.2, got {}", s4_em[1]);
        assert_eq!(s4_em[2], 0.0);

        // 4. Rapid 6-frame yaw/pitch camera sweep through RelightableCausalSplatPipeline with zero
        //    ambient/sun/global-NRC light: every newly disoccluded cardinal/pitch surfel must
        //    immediately render converged world-space indirect radiance on frame 0 (zero screen-space
        //    ghosting), and returning to 0 deg yaw must match frame 0 bit-for-bit!
        let relight_pipe = RelightableCausalSplatPipeline::new(&device);
        let bindings = vec![CausalClusterBinding16::default(); gpu_splats.len()];
        let deltas = vec![ClusterProjectionDelta::identity()];
        let cards = vec![ResponseCardGpu128::default()];
        let sweep_targets = [
            positions[0], // Frame 0: 0 deg yaw
            positions[1], // Frame 1: +90 deg instant yaw pan
            positions[2], // Frame 2: +180 deg instant yaw pan
            positions[3], // Frame 3: +270 deg instant yaw pan
            positions[4], // Frame 4: +30 deg pitch pan (poisoned splat sanitized)
            positions[0], // Frame 5: return to 0 deg yaw (temporal stability check)
        ];
        let mut frame0_hdr: Option<Vec<[f32; 4]>> = None;
        for (frame_idx, &target) in sweep_targets.iter().enumerate() {
            let mut cam = PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 1.0);
            cam.look_at(target, Vec3::Y);
            let relight_u = SplatRelightUniforms {
                sun_dir_intensity: [0.0, 1.0, 0.0, 0.0],
                sun_color_ambient: [0.0, 0.0, 0.0, 0.0],
                haar_nrc_indirect: [0.0, 0.0, 0.0, 0.0],
                camera_pos_count: [0.0, 0.0, 0.0, gpu_splats.len() as f32],
            };
            let out = relight_pipe
                .execute_frame(
                    &device,
                    &queue,
                    &gpu_splats,
                    &bindings,
                    &deltas,
                    &cards,
                    &relight_u,
                    &cam,
                    32,
                    32,
                    None,
                )
                .expect("fast-pan execute_frame must succeed on strict Limits::default()");
            let non_finite = out
                .hdr_rgba
                .iter()
                .flat_map(|px| px.iter())
                .filter(|v| !v.is_finite())
                .count();
            assert_eq!(non_finite, 0, "frame {frame_idx} emitted non-finite HDR pixel");
            let max_energy = out
                .hdr_rgba
                .iter()
                .map(|px| px[0] + px[1] + px[2])
                .fold(0.0f32, f32::max);
            assert!(
                max_energy > 0.5,
                "frame {frame_idx} disoccluded surfel must render converged world-space radiance immediately (got max_energy={max_energy})"
            );
            if frame_idx == 0 {
                frame0_hdr = Some(out.hdr_rgba);
            } else if frame_idx == sweep_targets.len() - 1 {
                let ref_hdr = frame0_hdr.as_ref().unwrap();
                let max_drift = out
                    .hdr_rgba
                    .iter()
                    .zip(ref_hdr)
                    .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    max_drift, 0.0,
                    "returning to 0 deg yaw after rapid 360+pitch sweep must be bit-exact (drift={max_drift})"
                );
            }
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "WorldSplatRadianceCache fast-pan validation error: {err:?}"
        );
    }

    #[test]
    fn world_splat_radiance_cache_multi_encode_before_submit_preserves_counts() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("world_splat_cache_multi_encode"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict Limits::default() device creation must succeed");

        const N: usize = 64;
        let base_splats: Vec<RelightableCausalSplat48> = (0..N)
            .map(|i| {
                RelightableCausalSplat48::new(
                    Vec3::new(i as f32 * 0.1, 0.0, -3.0),
                    Quat::IDENTITY,
                    Vec3::splat(0.2),
                    0.9,
                    [0.0; 3],
                    Vec3::Y,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    i as u32,
                    [0.0; 3],
                    0,
                    0,
                    CausalMaterialKind::Foliage,
                )
            })
            .collect();
        let nrc_batch_64: Vec<[f32; 4]> = (0..N)
            .map(|i| [0.5 + (i as f32) * 0.02, 0.75, 0.25, 1.0])
            .collect();
        let nrc_batch_1: Vec<[f32; 4]> = vec![[2.5, 0.25, 1.25, 1.0]; N];

        let cfg = WorldSplatRadianceCacheConfig {
            ema_alpha: 0.5,
            max_radiance: 64.0,
        };
        let mut cache = WorldSplatRadianceCache::new(&device, N as u32, cfg);
        cache.seed_base_emissive(&queue, &base_splats);

        let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_encode_splats"),
            contents: bytemuck::cast_slice(&base_splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let nrc_buf_64 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_encode_nrc_64"),
            contents: bytemuck::cast_slice(&nrc_batch_64),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let nrc_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_encode_nrc_1"),
            contents: bytemuck::cast_slice(&nrc_batch_1),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let splat_bytes = (N * std::mem::size_of::<RelightableCausalSplat48>()) as u64;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("multi_encode_rb"),
            size: splat_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Encode BOTH a 64-splat pass AND a 1-splat pass into the SAME encoder before submitting!
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multi_encode_enc"),
        });
        cache.encode_update_from_nrc_buffer(&device, &queue, &mut enc, &splats_buf, &nrc_buf_64, N as u32);
        cache.encode_update_from_nrc_buffer(&device, &queue, &mut enc, &splats_buf, &nrc_buf_1, 1);
        enc.copy_buffer_to_buffer(&splats_buf, 0, &rb, 0, splat_bytes);
        queue.submit(std::iter::once(enc.finish()));

        // Mirror both passes on CPU for exact bit-for-bit verification.
        let mut expected_splats = base_splats.clone();
        update_splat_radiance_from_nrc(&mut cache, &mut expected_splats, &nrc_batch_64);
        update_splat_radiance_from_nrc(&mut cache, &mut expected_splats[..1], &nrc_batch_1[..1]);

        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("multi_encode readback poll failed");
        rx.recv()
            .expect("multi_encode channel closed")
            .expect("multi_encode map_async failed");
        let gpu_splats: Vec<RelightableCausalSplat48> = {
            let view = slice.get_mapped_range().expect("mapped range");
            let mut out = vec![RelightableCausalSplat48::default(); N];
            bytemuck::cast_slice_mut::<RelightableCausalSplat48, u8>(&mut out)
                .copy_from_slice(&view);
            out
        };
        rb.unmap();

        for i in 0..N {
            assert_eq!(
                gpu_splats[i].emissive_rg11b10, expected_splats[i].emissive_rg11b10,
                "splat {i} failed to preserve per-dispatch count across multi-encode submit"
            );
            assert!(
                gpu_splats[i].emissive_rgb()[0] > 0.4,
                "splat {i} must not be left stale at 0 when second pass had count=1"
            );
        }
    }
}
