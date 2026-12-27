// SPDX-License-Identifier: MPL-2.0
//! Relightable 48-byte Canopy Splats (`RelightableFloraSplat48`), `LightFieldKan2KiB`
//! (`2 KiB`/species), Blue-Noise Stochastic LOD Continuity (`35–140 m` -> `140–200+ m`),
//! and Hierarchical Far-Canopy Voxel Aggregates (`FarCanopyAggregate64`).
//!
//! Layout of [`RelightableFloraSplat48`] matches `RelightableCausalSplat48` /
//! `CanopyGaussianSplat48` (`48 B`, `#[repr(C, align(16))]` `Pod + Zeroable`) using
//! `KHR_spz` **10-10-10-2** smallest-3 quaternions, `fp16` scales + opacity,
//! `R11G11B10F` intrinsic albedo & emissive, octahedral normals, PBR `u8x4`, and
//! `cluster_binding_idx` for CausalField + Rays House CWBVH8 integration.

use crate::grow::{TreeModel, oct};
use crate::species::{self, Form, Species};
use crate::world::{Forest, Life};
use bevy_math::{Mat3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};

/// Start of rank-pruned foliage band (m).
pub const FOLIAGE_RANK_PRUNE_START_M: f32 = 35.0;
/// End of rank-pruned foliage band (m) -> enters relightable splat transition.
pub const FOLIAGE_RANK_PRUNE_END_M: f32 = 140.0;
/// Start of blue-noise transition from rank-pruned leaves to `RelightableFloraSplat48` (m).
pub const FAR_CANOPY_SPLAT_START_M: f32 = 140.0;
/// End of blue-noise transition band into far `RelightableFloraSplat48` / `LightFieldKan2KiB` (m).
pub const FAR_CANOPY_SPLAT_END_M: f32 = 200.0;
/// Exact byte size of [`LightFieldKan2KiB`] per species (`2 KiB`).
pub const LIGHT_FIELD_KAN_BYTES: usize = 2048;

/// Instance flag bit matching `Rays House` `INSTANCE_FLAG_LEANS` so wind-swaying
/// canopies preserve temporal shadow/TAA history.
pub const SPLAT_FLAG_LEANS: u32 = 1 << 0;
/// Instance flag bit indicating `SoftwareOmm64` cutout evaluation.
pub const SPLAT_FLAG_CUTOUT_OMM: u32 = 1 << 2;

// ============================================================================
// 1. Exact GPU Packing Utilities (KHR_spz 10-10-10-2, FP16, R11G11B10F, PBR)
// ============================================================================

/// Encode an `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        let nan_bits = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_bits;
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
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

/// Decode IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f_exp = exp + 127 - 15;
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

/// Pack two `f32` values into `u32` matching WGSL `pack2x16float`.
#[inline]
#[must_use]
pub fn pack_f16x2(x: f32, y: f32) -> u32 {
    u32::from(f32_to_f16(x)) | (u32::from(f32_to_f16(y)) << 16)
}

/// Unpack two `f32` values from `u32` matching WGSL `unpack2x16float`.
#[inline]
#[must_use]
pub fn unpack_f16x2(packed: u32) -> [f32; 2] {
    [
        f16_to_f32((packed & 0xFFFF) as u16),
        f16_to_f32(((packed >> 16) & 0xFFFF) as u16),
    ]
}

/// Encode a unit quaternion using `KHR_spz` **10-10-10-2** smallest-3 representation.
///
/// Bits `30..32` store `largest_idx` (`0=x, 1=y, 2=z, 3=w`), and bits `0..10`, `10..20`, `20..30`
/// store the remaining three components scaled by `sqrt(2)` onto `[0, 1022]` centered at `511`
/// (giving exact `0.0` round-trip and `~5.6×` higher angular precision than `snorm8x4`).
#[inline]
#[must_use]
pub fn pack_quat_spz_10_10_10_2(quat: Quat) -> u32 {
    let qn = quat.normalize();
    let mut c = [qn.x, qn.y, qn.z, qn.w];
    let mut largest_idx = 0usize;
    let mut max_abs = c[0].abs();
    for (i, &val) in c.iter().enumerate().skip(1) {
        if val.abs() > max_abs {
            max_abs = val.abs();
            largest_idx = i;
        }
    }
    if c[largest_idx] < 0.0 {
        for v in &mut c {
            *v = -*v;
        }
    }
    let mut rem = [0.0f32; 3];
    let mut out_i = 0usize;
    for (i, &val) in c.iter().enumerate() {
        if i != largest_idx {
            rem[out_i] = val;
            out_i += 1;
        }
    }
    let encode_10 = |v: f32| -> u32 {
        let scaled = (v * std::f32::consts::SQRT_2).clamp(-1.0, 1.0);
        ((scaled * 511.0).round() as i32 + 511).clamp(0, 1022) as u32
    };
    encode_10(rem[0])
        | (encode_10(rem[1]) << 10)
        | (encode_10(rem[2]) << 20)
        | ((largest_idx as u32) << 30)
}

/// Decode a `KHR_spz` **10-10-10-2** smallest-3 quaternion back to a unit [`Quat`].
#[inline]
#[must_use]
pub fn unpack_quat_spz_10_10_10_2(packed: u32) -> Quat {
    let decode_10 = |bits: u32| -> f32 {
        let signed = ((bits & 0x3FF) as i32 - 511) as f32 / 511.0;
        signed * std::f32::consts::FRAC_1_SQRT_2
    };
    let a = decode_10(packed);
    let b = decode_10(packed >> 10);
    let c = decode_10(packed >> 20);
    let largest_idx = ((packed >> 30) & 0x3) as usize;
    let sum_sq = a * a + b * b + c * c;
    let reconstructed = (1.0 - sum_sq).max(0.0).sqrt();

    let rem = [a, b, c];
    let mut comps = [0.0f32; 4];
    let mut r_i = 0usize;
    for (i, dst) in comps.iter_mut().enumerate() {
        if i == largest_idx {
            *dst = reconstructed;
        } else {
            *dst = rem[r_i];
            r_i += 1;
        }
    }
    Quat::from_xyzw(comps[0], comps[1], comps[2], comps[3]).normalize()
}

/// Encode an unsigned `f32` into an IEEE `R11G11B10F` channel (`5` exponent bits, `mant_bits` 5 or 6).
#[inline]
fn encode_uf11_uf10(val: f32, mant_bits: u32) -> u32 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let clamped = val.min(65024.0);
    let f_bits = clamped.to_bits();
    let f_exp = ((f_bits >> 23) & 0xFF) as i32 - 127 + 15;
    let f_mant = f_bits & 0x007F_FFFF;
    let mant_mask = (1u32 << mant_bits) - 1;
    let shift = 23 - mant_bits;

    if f_exp <= 0 {
        if f_exp < -(mant_bits as i32) {
            return 0;
        }
        let m = (f_mant | 0x0080_0000) >> ((1 - f_exp) as u32 + shift);
        return m & mant_mask;
    }
    if f_exp >= 31 {
        return (30u32 << mant_bits) | mant_mask;
    }
    let round = (f_mant + (1u32 << (shift - 1))) >> shift;
    if round > mant_mask {
        let next_exp = (f_exp + 1) as u32;
        if next_exp >= 31 {
            return (30u32 << mant_bits) | mant_mask;
        }
        return next_exp << mant_bits;
    }
    ((f_exp as u32) << mant_bits) | (round & mant_mask)
}

#[inline]
fn decode_uf11_uf10(bits: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (bits >> mant_bits) & 0x1F;
    let mant = bits & mant_mask;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        return (mant as f32) * 2.0_f32.powi(-14 - mant_bits as i32);
    }
    if exp == 31 {
        return 65024.0;
    }
    let f_exp = (exp + 127 - 15) << 23;
    let f_mant = mant << (23 - mant_bits);
    f32::from_bits(f_exp | f_mant)
}

/// Pack HDR RGB into standard `R11G11B10F` (`u32`).
#[inline]
#[must_use]
pub fn pack_r11g11b10f(rgb: [f32; 3]) -> u32 {
    let r = encode_uf11_uf10(rgb[0], 6);
    let g = encode_uf11_uf10(rgb[1], 6);
    let b = encode_uf11_uf10(rgb[2], 5);
    r | (g << 11) | (b << 22)
}

/// Unpack `R11G11B10F` (`u32`) back to linear HDR RGB `[f32; 3]`.
#[inline]
#[must_use]
pub fn unpack_r11g11b10f(packed: u32) -> [f32; 3] {
    [
        decode_uf11_uf10(packed & 0x7FF, 6),
        decode_uf11_uf10((packed >> 11) & 0x7FF, 6),
        decode_uf11_uf10((packed >> 22) & 0x3FF, 5),
    ]
}

/// Decode octahedral normal encoded by [`crate::grow::oct`].
#[inline]
#[must_use]
pub fn oct_decode_cpu(packed: u32) -> Vec3 {
    let ix = (packed & 0xFFFF) as u16 as i16;
    let iy = ((packed >> 16) & 0xFFFF) as u16 as i16;
    let vx = (f32::from(ix) / 32767.0).clamp(-1.0, 1.0);
    let vy = (f32::from(iy) / 32767.0).clamp(-1.0, 1.0);
    let mut n = Vec3::new(vx, 1.0 - vx.abs() - vy.abs(), vy);
    if n.y < 0.0 {
        let ox = n.x;
        n.x = (1.0 - n.z.abs()) * ox.signum();
        n.z = (1.0 - ox.abs()) * n.z.signum();
    }
    n.normalize_or_zero()
}

/// Pack PBR `[roughness, translucency, porosity, ao]` (`[0.0, 1.0]`) into `u8x4` (`u32`).
#[inline]
#[must_use]
pub fn pack_pbr_u8x4(roughness: f32, translucency: f32, porosity: f32, ao: f32) -> u32 {
    let q = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0).round() as u32 };
    q(roughness) | (q(translucency) << 8) | (q(porosity) << 16) | (q(ao) << 24)
}

/// Unpack `u8x4` PBR channels into `[roughness, translucency, porosity, ao]`.
#[inline]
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
// 2. RelightableFloraSplat48 (Exact 48 B GPU Struct Matching RelightableCausalSplat48)
// ============================================================================

/// Exact `48`-byte relightable anisotropic canopy Gaussian splat (`#[repr(C, align(16))]` `Pod`).
///
/// Bit-compatible with `RelightableCausalSplat48` / `CanopyGaussianSplat48` for Rays House
/// CWBVH8 tracing and CausalField cluster coupling:
/// - `pos`: `[f32; 3]` (`12 B`)
/// - `quat_spz`: `KHR_spz` **10-10-10-2** smallest-3 quaternion (`4 B`)
/// - `scale_opacity_fp16`: `fp16` `[sx, sy, sz, opacity]` (`8 B`)
/// - `albedo_r11g11b10f`: `R11G11B10F` intrinsic albedo (`4 B`)
/// - `normal_oct`: octahedral surface normal (`4 B`)
/// - `pbr_u8x4`: PBR `[roughness, translucency, porosity, ao]` (`4 B`)
/// - `cluster_binding_idx`: `CausalClusterBinding16` / `WorldField` index (`4 B`)
/// - `emissive_r11g11b10f`: `R11G11B10F` HDR emissive radiance (`4 B`)
/// - `flags_lod`: `species_id (8) | lod_tier (4) | flags (8) | rank_12 (12)` (`4 B`)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RelightableFloraSplat48 {
    pub pos: [f32; 3],
    pub quat_spz: u32,
    pub scale_opacity_fp16: [u32; 2],
    pub albedo_r11g11b10f: u32,
    pub normal_oct: u32,
    pub pbr_u8x4: u32,
    pub cluster_binding_idx: u32,
    pub emissive_r11g11b10f: u32,
    pub flags_lod: u32,
}

const _: () = assert!(std::mem::size_of::<RelightableFloraSplat48>() == 48);
const _: () = assert!(std::mem::align_of::<RelightableFloraSplat48>() == 16);

impl RelightableFloraSplat48 {
    /// Construct a `48 B` [`RelightableFloraSplat48`] from geometric and PBR attributes.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        pos: Vec3,
        quat: Quat,
        scale: Vec3,
        opacity: f32,
        albedo: [f32; 3],
        normal: Vec3,
        pbr_rough_trans_porosity_ao: [f32; 4],
        cluster_binding_idx: u32,
        emissive: [f32; 3],
        species_id: u8,
        lod_tier: u8,
        flags: u8,
        stochastic_rank: f32,
    ) -> Self {
        let rank_12 = ((stochastic_rank.clamp(0.0, 1.0) * 4095.0).round() as u32) & 0xFFF;
        let flags_lod = u32::from(species_id)
            | (u32::from(lod_tier & 0xF) << 8)
            | (u32::from(flags) << 12)
            | (rank_12 << 20);
        Self {
            pos: pos.to_array(),
            quat_spz: pack_quat_spz_10_10_10_2(quat),
            scale_opacity_fp16: [
                pack_f16x2(scale.x.max(1e-3), scale.y.max(1e-3)),
                pack_f16x2(scale.z.max(1e-3), opacity.clamp(0.0, 1.0)),
            ],
            albedo_r11g11b10f: pack_r11g11b10f(albedo),
            normal_oct: oct(normal.normalize_or(Vec3::Y)),
            pbr_u8x4: pack_pbr_u8x4(
                pbr_rough_trans_porosity_ao[0],
                pbr_rough_trans_porosity_ao[1],
                pbr_rough_trans_porosity_ao[2],
                pbr_rough_trans_porosity_ao[3],
            ),
            cluster_binding_idx,
            emissive_r11g11b10f: pack_r11g11b10f(emissive),
            flags_lod,
        }
    }

    #[inline]
    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::from_array(self.pos)
    }

    #[inline]
    #[must_use]
    pub fn quat(&self) -> Quat {
        unpack_quat_spz_10_10_10_2(self.quat_spz)
    }

    #[inline]
    #[must_use]
    pub fn scale_and_opacity(&self) -> (Vec3, f32) {
        let [sx, sy] = unpack_f16x2(self.scale_opacity_fp16[0]);
        let [sz, op] = unpack_f16x2(self.scale_opacity_fp16[1]);
        (
            Vec3::new(sx.max(1e-3), sy.max(1e-3), sz.max(1e-3)),
            op.clamp(0.0, 1.0),
        )
    }

    #[inline]
    #[must_use]
    pub fn albedo(&self) -> [f32; 3] {
        unpack_r11g11b10f(self.albedo_r11g11b10f)
    }

    #[inline]
    #[must_use]
    pub fn normal(&self) -> Vec3 {
        oct_decode_cpu(self.normal_oct)
    }

    /// Returns `[roughness, translucency, porosity, ao]`.
    #[inline]
    #[must_use]
    pub fn pbr(&self) -> [f32; 4] {
        unpack_pbr_u8x4(self.pbr_u8x4)
    }

    #[inline]
    #[must_use]
    pub fn emissive(&self) -> [f32; 3] {
        unpack_r11g11b10f(self.emissive_r11g11b10f)
    }

    #[inline]
    #[must_use]
    pub const fn species_id(&self) -> u8 {
        (self.flags_lod & 0xFF) as u8
    }

    #[inline]
    #[must_use]
    pub const fn lod_tier(&self) -> u8 {
        ((self.flags_lod >> 8) & 0xF) as u8
    }

    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u8 {
        ((self.flags_lod >> 12) & 0xFF) as u8
    }

    #[inline]
    #[must_use]
    pub fn stochastic_rank(&self) -> f32 {
        ((self.flags_lod >> 20) & 0xFFF) as f32 / 4095.0
    }
}

/// Closed-form anisotropic 3D Gaussian peak-density intersection `(t_star, alpha)` matching WGSL.
#[must_use]
pub fn intersect_relightable_splat(
    ray_origin: Vec3,
    ray_dir: Vec3,
    splat: &RelightableFloraSplat48,
) -> Option<(f32, f32)> {
    let center = splat.position();
    let q_inv = splat.quat().conjugate();
    let (scale, opacity) = splat.scale_and_opacity();
    if opacity < 0.01 {
        return None;
    }
    let inv_scale = Vec3::new(1.0 / scale.x, 1.0 / scale.y, 1.0 / scale.z);
    let o_local = (q_inv * (ray_origin - center)) * inv_scale;
    let d_local = (q_inv * ray_dir) * inv_scale;
    let dd = d_local.length_squared();
    if dd < 1e-8 {
        return None;
    }
    let t_star = -o_local.dot(d_local) / dd;
    if t_star <= 0.0 {
        return None;
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = closest.length_squared();
    if dist_sq > 9.0 {
        return None;
    }
    let alpha = opacity * (-0.5 * dist_sq).exp();
    if alpha < 0.01 {
        return None;
    }
    Some((t_star, alpha))
}

/// Physically based relighting of a [`RelightableFloraSplat48`] under arbitrary dynamic lights
/// (sun, flashlights, campfires, water caustics) and wetness.
#[must_use]
pub fn relight_flora_splat(
    splat: &RelightableFloraSplat48,
    view_dir: Vec3,
    light_dir: Vec3,
    light_col: Vec3,
    sky_col: Vec3,
    wetness: f32,
) -> [f32; 3] {
    let v = view_dir.normalize_or(Vec3::Z);
    let l = light_dir.normalize_or(Vec3::Y);
    let n = splat.normal();
    let albedo = Vec3::from_array(splat.albedo());
    let [rough_base, translucency, porosity, ao] = splat.pbr();
    let wet = wetness.clamp(0.0, 1.0);

    // Porosity darkening + wet cuticle sheen drop in roughness
    let dark = 1.0 - wet * porosity * 0.45;
    let base = albedo * dark;
    let rough = (rough_base * (1.0 - 0.65 * wet)).clamp(0.06, 1.0);

    let ndl = n.dot(l);
    let diff = ndl.max(0.0);
    let back_trans =
        ((-ndl).max(0.0) * 0.5 + ((-v).dot(l).max(0.0)).powf(4.0) * 0.8) * translucency;

    let h = (v + l).normalize_or(n);
    let ndh = n.dot(h).max(0.0);
    let spec_pow = (2.0 / (rough * rough)).min(256.0);
    let spec = ndh.powf(spec_pow) * (0.04 + 0.22 * wet) * diff;

    let trans_tint = base * Vec3::new(1.5, 1.85, 0.85);
    let direct = (base * diff + trans_tint * back_trans) * light_col + light_col * spec;
    let ambient = base * sky_col * ao * 0.75 + trans_tint * sky_col * translucency * ao * 0.3;
    let emissive = Vec3::from_array(splat.emissive());
    (direct + ambient + emissive).to_array()
}

// ============================================================================
// 3. Blue-Noise Stochastic LOD Continuity & Tier Selection
// ============================================================================

/// Low-discrepancy R2 quasirandom blue-noise value in `[0.0, 1.0)`.
#[inline]
#[must_use]
pub fn r2_blue_noise(px_x: u32, px_y: u32) -> f32 {
    let v = (px_x as f32) * 0.754_877_7 + (px_y as f32) * 0.569_840_3;
    v - v.floor()
}

/// Blue-noise stochastic transition predicate (`start_m..end_m`), matching WGSL.
#[inline]
#[must_use]
pub fn blue_noise_lod_transition(
    px_x: u32,
    px_y: u32,
    dist_m: f32,
    start_m: f32,
    end_m: f32,
) -> bool {
    let t = ((dist_m - start_m) / (end_m - start_m).max(1e-3)).clamp(0.0, 1.0);
    t > r2_blue_noise(px_x, px_y)
}

/// Stochastic rank-pruning decision inside the `35–140 m` band.
#[inline]
#[must_use]
pub fn blue_noise_rank_keep(px_x: u32, px_y: u32, dist_m: f32, leaf_rank: f32) -> bool {
    if dist_m <= FOLIAGE_RANK_PRUNE_START_M {
        return true;
    }
    let u = ((dist_m - FOLIAGE_RANK_PRUNE_START_M)
        / (FOLIAGE_RANK_PRUNE_END_M - FOLIAGE_RANK_PRUNE_START_M))
        .clamp(0.0, 1.0);
    // Target kept leaf fraction falls smoothly from 1.0 at 35 m down to 0.06 at 140 m.
    let target_frac = 1.0 - 0.94 * u * u;
    let jitter = (r2_blue_noise(px_x, px_y) - 0.5) * 0.06;
    leaf_rank <= (target_frac + jitter).clamp(0.01, 1.0)
}

/// Smooth stochastic transition factor `[0.0, 1.0]` across `140–200 m`.
#[inline]
#[must_use]
pub fn blue_noise_splat_blend(px_x: u32, px_y: u32, dist_m: f32) -> f32 {
    if dist_m < FAR_CANOPY_SPLAT_START_M {
        return 0.0;
    }
    if dist_m >= FAR_CANOPY_SPLAT_END_M {
        return 1.0;
    }
    let t =
        (dist_m - FAR_CANOPY_SPLAT_START_M) / (FAR_CANOPY_SPLAT_END_M - FAR_CANOPY_SPLAT_START_M);
    if t > r2_blue_noise(px_x, px_y) {
        1.0
    } else {
        0.0
    }
}

/// 4-tier botanical continuity selector across distance (`< 35 m`, `35–140 m`, `140–200 m`, `> 200 m`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoliageTier {
    /// Full detail leaves + bark + OMM (`< 35 m`).
    NearMesh,
    /// Blue-noise / stochastic rank-pruned leaves (`35–140 m`).
    StochasticRankPruned,
    /// Relightable 48 B canopy splats (`140–200 m`).
    RelightableSplat48,
    /// `LightFieldKan2KiB` + hierarchical far-canopy voxel aggregates (`>= 200 m`).
    FarKanAggregate,
}

/// Select the active representation tier for a screen pixel `(px_x, px_y)` at distance `dist_m`.
#[inline]
#[must_use]
pub fn select_foliage_tier(dist_m: f32, px_x: u32, px_y: u32) -> FoliageTier {
    if dist_m < FOLIAGE_RANK_PRUNE_START_M {
        FoliageTier::NearMesh
    } else if dist_m < FAR_CANOPY_SPLAT_START_M {
        FoliageTier::StochasticRankPruned
    } else if dist_m < FAR_CANOPY_SPLAT_END_M {
        if blue_noise_lod_transition(
            px_x,
            px_y,
            dist_m,
            FAR_CANOPY_SPLAT_START_M,
            FAR_CANOPY_SPLAT_END_M,
        ) {
            FoliageTier::RelightableSplat48
        } else {
            FoliageTier::StochasticRankPruned
        }
    } else if dist_m < 320.0 {
        FoliageTier::RelightableSplat48
    } else {
        FoliageTier::FarKanAggregate
    }
}

// ============================================================================
// 4. LightFieldKan2KiB (Exact 2,048 B Per-Species Chebyshev-KAN Evaluator)
// ============================================================================

/// Exact `2 KiB` (`2,048`-byte) Chebyshev-KAN distant tree light-field table per species.
///
/// Replaces multi-megabyte octahedral impostor atlases for far forests (`>= 200 m`) with
/// analytical `fp16` Chebyshev-KAN evaluation (`512 × u32 = 2,048 B`).
/// Words `[0..4]` match `foreplay_render::arbor_nanite_gpu::LightFieldKanTableGpu` bit-for-bit;
/// words `[4..512]` encode seasonal color modulation and an `8×8` view-elevation × sun-angle
/// Chebyshev directional residual grid.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct LightFieldKan2KiB {
    pub packed_weights_fp16: [u32; 512],
}

impl Default for LightFieldKan2KiB {
    fn default() -> Self {
        Self {
            packed_weights_fp16: [0; 512],
        }
    }
}

const _: () = assert!(std::mem::size_of::<LightFieldKan2KiB>() == LIGHT_FIELD_KAN_BYTES);

impl LightFieldKan2KiB {
    /// Construct a `2 KiB` Chebyshev-KAN table calibrated directly from a [`Species`]
    /// and optional grown [`TreeModel`].
    #[must_use]
    pub fn from_species(sp: &Species, model: Option<&TreeModel>) -> Self {
        let mut table = Self::default();
        let albedo = sp.leaf_summer;
        let density = match sp.form {
            Form::Conifer => 0.96,
            Form::Broadleaf => 0.88,
            Form::Shrub => 0.82,
            Form::Fern => 0.72,
        };
        let aspect_fill = model
            .map(|m| (m.leaves.len() as f32 / 12_000.0).clamp(0.55, 1.0))
            .unwrap_or(0.85);
        let eff_density = (density * (0.7 + 0.3 * aspect_fill)).clamp(0.4, 0.99);

        // Words 0..4: fast-path Chebyshev T0..T3 weights matching WGSL_LIGHT_FIELD_KAN_EVAL.
        table.packed_weights_fp16[0] = pack_f16x2(albedo[0], albedo[1]);
        table.packed_weights_fp16[1] = pack_f16x2(albedo[2], eff_density);
        let (c1, c2, c3, rim) = match sp.form {
            Form::Conifer => (0.10, -0.04, 0.05, 0.16),
            Form::Broadleaf => (0.08, -0.05, 0.04, 0.14),
            Form::Shrub => (0.06, -0.03, 0.02, 0.12),
            Form::Fern => (0.05, -0.02, 0.02, 0.10),
        };
        table.packed_weights_fp16[2] = pack_f16x2(c1, c2);
        table.packed_weights_fp16[3] = pack_f16x2(c3, rim);

        // Words 4..8: seasonal spring & autumn RGB deltas + translucency & evergreen flag.
        table.packed_weights_fp16[4] = pack_f16x2(sp.leaf_spring[0], sp.leaf_spring[1]);
        table.packed_weights_fp16[5] = pack_f16x2(sp.leaf_spring[2], sp.leaf_autumn[0]);
        table.packed_weights_fp16[6] = pack_f16x2(sp.leaf_autumn[1], sp.leaf_autumn[2]);
        let trans = if sp.evergreen { 0.25 } else { 0.52 };
        table.packed_weights_fp16[7] = pack_f16x2(trans, if sp.evergreen { 1.0 } else { 0.0 });

        // Words 8..512: 8x8 directional view-elevation x sun-angle KAN basis spline residuals
        // (63 cells x 8 words = 504 words filling the entire 2 KiB budget cleanly).
        for cell in 0..63usize {
            let elev_t = (cell / 8) as f32 / 7.0;
            let sun_t = (cell % 8) as f32 / 7.0;
            let forward_scatter = (1.0 - sun_t).powf(2.0) * trans * 0.45;
            let crown_ao = 0.72 + 0.28 * elev_t;
            let base = 8 + cell * 8;
            for k in 0..8usize {
                let harmonic = ((k as f32 + 1.0) * (elev_t + sun_t) * 0.75).cos() * 0.025;
                let w_a = crown_ao + forward_scatter + harmonic;
                let w_b = (crown_ao - 0.1 * sun_t) - harmonic;
                table.packed_weights_fp16[base + k] = pack_f16x2(w_a, w_b);
            }
        }
        table
    }

    /// Evaluate the `2 KiB` Chebyshev-KAN distant tree light field for `(view_dir, light_dir, local_uv, season_phase)`.
    ///
    /// Returns `[r, g, b, alpha]` matching WGSL `eval_light_field_kan_2kib`.
    #[must_use]
    pub fn evaluate(
        &self,
        view_dir: Vec3,
        light_dir: Vec3,
        local_uv: [f32; 2],
        season_phase: f32,
    ) -> [f32; 4] {
        let d = view_dir.normalize_or(Vec3::Z);
        let l = light_dir.normalize_or(Vec3::Y);
        let [r0, g0] = unpack_f16x2(self.packed_weights_fp16[0]);
        let [b0, dens] = unpack_f16x2(self.packed_weights_fp16[1]);
        let [c1, c2] = unpack_f16x2(self.packed_weights_fp16[2]);
        let [c3, rim] = unpack_f16x2(self.packed_weights_fp16[3]);
        let [sp_r, sp_g] = unpack_f16x2(self.packed_weights_fp16[4]);
        let [sp_b, au_r] = unpack_f16x2(self.packed_weights_fp16[5]);
        let [au_g, au_b] = unpack_f16x2(self.packed_weights_fp16[6]);
        let [trans, evergreen] = unpack_f16x2(self.packed_weights_fp16[7]);

        // Chebyshev T0..T3 on elevation
        let x = d.y.clamp(-1.0, 1.0);
        let t1 = x;
        let t2 = 2.0 * x * x - 1.0;
        let t3 = 4.0 * x * x * x - 3.0 * x;
        let mod_val = (1.0 + c1 * t1 + c2 * t2 + c3 * t3).max(0.1);

        let ndl = (d.dot(l) * 0.5 + 0.5).clamp(0.0, 1.0);
        let back_scatter = ((-d.dot(l)).max(0.0)).powf(3.0) * trans * 0.6;
        let du = local_uv[0] - 0.5;
        let dv = local_uv[1] - 0.5;
        let radial_sq = 4.0 * (du * du + dv * dv);
        let alpha = (dens * (1.0 - radial_sq).max(0.0)).clamp(0.0, 1.0);

        // Directional residual lookup from the 8x8 grid
        let ei = ((d.y.clamp(0.0, 1.0) * 7.0).round() as usize).min(7);
        let si = ((ndl * 7.0).round() as usize).min(7);
        let cell = (ei * 8 + si).min(62);
        let [dir_gain, _] = unpack_f16x2(self.packed_weights_fp16[8 + cell * 8]);

        // Seasonal color blend (0 spring -> 0.25 summer -> 0.5 autumn)
        let ph = season_phase.rem_euclid(1.0);
        let spring_w = if ph < 0.25 {
            (1.0 - ph / 0.25).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let autumn_w = if evergreen < 0.5 && ph > 0.35 && ph < 0.80 {
            ((ph - 0.35) / 0.25).clamp(0.0, 1.0) * (1.0 - ((ph - 0.65) / 0.15).clamp(0.0, 1.0))
        } else {
            0.0
        };
        let mut base = Vec3::new(r0, g0, b0).lerp(Vec3::new(sp_r, sp_g, sp_b), spring_w);
        base = base.lerp(Vec3::new(au_r, au_g, au_b), autumn_w);

        let scale =
            mod_val * dir_gain.max(0.4) * (0.45 + 0.55 * ndl + rim * (1.0 - ndl) + back_scatter);
        [
            (base.x * scale).clamp(0.0, 4.0),
            (base.y * scale).clamp(0.0, 4.0),
            (base.z * scale).clamp(0.0, 4.0),
            alpha,
        ]
    }
}

/// Bake one [`LightFieldKan2KiB`] table for every species in [`crate::species::ALL`].
#[must_use]
pub fn bake_all_species_light_field_kan(models: Option<&[TreeModel]>) -> Vec<LightFieldKan2KiB> {
    species::ALL
        .iter()
        .enumerate()
        .map(|(si, sp)| {
            let model = models.and_then(|ms| {
                let offset: usize = species::VARIANTS[..si].iter().sum();
                ms.get(offset)
            });
            LightFieldKan2KiB::from_species(sp, model)
        })
        .collect()
}

// ============================================================================
// 5. Hierarchical Far Canopy Aggregates (ToniMacaroni Chlorophyll Trick)
// ============================================================================

/// `64`-byte hierarchical far-canopy voxel aggregate (`#[repr(C, align(16))]` `Pod + Zeroable`).
///
/// Summarizes distant forest canopy tiles (`>= 200 m`) at two hierarchical levels (fine cells and
/// `2×2` macro cells) with `LightFieldKan2KiB` species mix weights, leaf-area index, and PBR.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FarCanopyAggregate64 {
    /// `xyz` = world-space voxel center, `w` = half-extent (meters).
    pub center_extent: [f32; 4],
    /// Mean canopy `R11G11B10F` albedo.
    pub albedo_r11g11b10f: u32,
    /// Mean HDR `R11G11B10F` emissive (e.g. fire/embers).
    pub emissive_r11g11b10f: u32,
    /// Mean octahedral canopy normal.
    pub normal_oct: u32,
    /// `pack_f16x2(mean_height_m, leaf_area_index)`.
    pub height_lai_fp16: u32,
    /// Packed PBR `[roughness, translucency, porosity, ao]`.
    pub pbr_u8x4: u32,
    /// `dominant_species (0..8) | lod_level (8..16) | tree_count (16..32)`.
    pub species_lod_count: u32,
    /// `8 × u8` species blend weights (`0..255`) indexing [`LightFieldKan2KiB`] tables.
    pub kan_mix_weights_u8: [u32; 2],
    /// First child index in fine voxel array (for `lod_level > 0`, else `0`).
    pub child_start: u32,
    /// Number of fine child voxels (for `lod_level > 0`, else `0`).
    pub child_count: u32,
    /// CausalField cluster binding (`u32::MAX` if static).
    pub causal_cluster_idx: u32,
    /// `pack_f16x2(volume_density, aggregate_opacity)`.
    pub density_opacity_fp16: u32,
}

const _: () = assert!(std::mem::size_of::<FarCanopyAggregate64>() == 64);

/// Two-level hierarchical far-canopy aggregate structure built from [`Forest`].
#[derive(Clone, Debug, Default)]
pub struct FarCanopyHierarchy {
    pub fine_cell_m: f32,
    pub macro_cell_m: f32,
    pub fine: Vec<FarCanopyAggregate64>,
    pub macro_cells: Vec<FarCanopyAggregate64>,
}

impl FarCanopyHierarchy {
    /// Build a 2-level hierarchical far-canopy aggregate grid from `forest` and `models`.
    #[must_use]
    pub fn build_from_forest(forest: &Forest, models: &[TreeModel], fine_cell_m: f32) -> Self {
        let fine_cell = fine_cell_m.max(8.0);
        let macro_cell = fine_cell * 2.0;
        let mut accum: std::collections::BTreeMap<(i32, i32), CellAccum> =
            std::collections::BTreeMap::new();

        for p in &forest.plants {
            if !matches!(p.life, Life::Growing) || p.species as usize >= species::FIRST_UNDERSTORY {
                continue;
            }
            let gx = (p.pos.x / fine_cell).floor() as i32;
            let gz = (p.pos.z / fine_cell).floor() as i32;
            let a = &forest.archs[p.arch as usize];
            let s = forest.scale_of(p);
            let h = a.height * s;
            let crown_r = a.crown_radius * s;
            let sp_idx = (p.species as usize).min(species::ALL.len() - 1);
            let sp = &species::ALL[sp_idx];
            let leaf_cnt = models
                .get(p.arch as usize)
                .map(|m| m.leaves.len() as f32)
                .unwrap_or(4000.0);

            let entry = accum.entry((gx, gz)).or_default();
            entry.count += 1;
            entry.sum_pos += Vec3::new(p.pos.x, p.pos.y + h * 0.65, p.pos.z);
            entry.sum_height += h;
            entry.sum_crown_area += std::f32::consts::PI * crown_r * crown_r;
            entry.sum_albedo += Vec3::from_array(sp.leaf_summer);
            entry.sum_leaf_area += leaf_cnt * sp.leaf_len * sp.leaf_len * sp.leaf_aspect * s * s;
            // The far-canopy mix packs 8 species weights; species past the 8th
            // (Douglas fir, redwood, hazel...) share the last slot.
            entry.species_counts[sp_idx.min(7)] += 1;
        }

        let cell_area = fine_cell * fine_cell;
        let mut fine = Vec::with_capacity(accum.len());
        let mut macro_map: std::collections::BTreeMap<(i32, i32), Vec<usize>> =
            std::collections::BTreeMap::new();

        for (&(gx, gz), c) in &accum {
            let n = c.count as f32;
            let center = c.sum_pos / n;
            let mean_h = c.sum_height / n;
            let lai = (c.sum_leaf_area / cell_area).clamp(0.05, 12.0);
            let cover = (c.sum_crown_area / cell_area).clamp(0.05, 1.0);
            let albedo = (c.sum_albedo / n).to_array();
            let (dom_sp, mix_words) = pack_species_mix(&c.species_counts, c.count);
            let fine_idx = fine.len();
            fine.push(FarCanopyAggregate64 {
                center_extent: [center.x, center.y, center.z, fine_cell * 0.5],
                albedo_r11g11b10f: pack_r11g11b10f(albedo),
                emissive_r11g11b10f: 0,
                normal_oct: oct(Vec3::Y),
                height_lai_fp16: pack_f16x2(mean_h, lai),
                pbr_u8x4: pack_pbr_u8x4(0.55, 0.42, 0.45, 0.80),
                species_lod_count: (dom_sp as u32) | ((c.count.min(65535)) << 16),
                kan_mix_weights_u8: mix_words,
                child_start: 0,
                child_count: 0,
                causal_cluster_idx: u32::MAX,
                density_opacity_fp16: pack_f16x2(
                    cover,
                    (1.0 - (-lai * 0.5).exp()).clamp(0.1, 0.99),
                ),
            });
            macro_map
                .entry((gx.div_euclid(2), gz.div_euclid(2)))
                .or_default()
                .push(fine_idx);
        }

        // Reorder `fine` so each macro cell's children are contiguous (`child_start..child_start+child_count`).
        let mut sorted_fine = Vec::with_capacity(fine.len());
        let mut macro_cells = Vec::with_capacity(macro_map.len());
        for children in macro_map.values() {
            let child_start = sorted_fine.len() as u32;
            let child_count = children.len() as u32;
            let mut sum_pos = Vec3::ZERO;
            let mut sum_alb = Vec3::ZERO;
            let mut sum_h = 0.0f32;
            let mut sum_lai = 0.0f32;
            let mut sum_op = 0.0f32;
            let mut total_trees = 0u32;
            let mut sp_votes = [0u32; 8];

            for &ci in children {
                let f = fine[ci];
                sorted_fine.push(f);
                let w = ((f.species_lod_count >> 16) & 0xFFFF).max(1);
                total_trees = total_trees.saturating_add(w);
                sum_pos += Vec3::new(f.center_extent[0], f.center_extent[1], f.center_extent[2]);
                sum_alb += Vec3::from_array(unpack_r11g11b10f(f.albedo_r11g11b10f));
                let [h, lai] = unpack_f16x2(f.height_lai_fp16);
                let [_, op] = unpack_f16x2(f.density_opacity_fp16);
                sum_h += h;
                sum_lai += lai;
                sum_op += op;
                let dom = (f.species_lod_count & 0xFF) as usize;
                if dom < 8 {
                    sp_votes[dom] += w;
                }
            }
            let fc = child_count as f32;
            let (dom_sp, mix_words) = pack_species_mix(&sp_votes, total_trees.max(1));
            let center = sum_pos / fc;
            macro_cells.push(FarCanopyAggregate64 {
                center_extent: [center.x, center.y, center.z, macro_cell * 0.5],
                albedo_r11g11b10f: pack_r11g11b10f((sum_alb / fc).to_array()),
                emissive_r11g11b10f: 0,
                normal_oct: oct(Vec3::Y),
                height_lai_fp16: pack_f16x2(sum_h / fc, sum_lai / fc),
                pbr_u8x4: pack_pbr_u8x4(0.58, 0.40, 0.45, 0.78),
                species_lod_count: (dom_sp as u32) | (1u32 << 8) | ((total_trees.min(65535)) << 16),
                kan_mix_weights_u8: mix_words,
                child_start,
                child_count,
                causal_cluster_idx: u32::MAX,
                density_opacity_fp16: pack_f16x2(
                    (fc / 4.0).clamp(0.1, 1.0),
                    (sum_op / fc).clamp(0.1, 0.99),
                ),
            });
        }

        Self {
            fine_cell_m: fine_cell,
            macro_cell_m: macro_cell,
            fine: sorted_fine,
            macro_cells,
        }
    }
}

#[derive(Default)]
struct CellAccum {
    count: u32,
    sum_pos: Vec3,
    sum_height: f32,
    sum_crown_area: f32,
    sum_albedo: Vec3,
    sum_leaf_area: f32,
    species_counts: [u32; 8],
}

fn pack_species_mix(counts: &[u32; 8], total: u32) -> (u8, [u32; 2]) {
    let denom = total.max(1) as f32;
    let mut dom_idx = 0usize;
    let mut dom_c = 0u32;
    let mut w = [0u32; 8];
    for i in 0..8 {
        if counts[i] > dom_c {
            dom_c = counts[i];
            dom_idx = i;
        }
        w[i] = ((counts[i] as f32 / denom) * 255.0).round() as u32;
    }
    let lo = w[0] | (w[1] << 8) | (w[2] << 16) | (w[3] << 24);
    let hi = w[4] | (w[5] << 8) | (w[6] << 16) | (w[7] << 24);
    (dom_idx as u8, [lo, hi])
}

// ============================================================================
// 6. Canopy Splat Baker (TreeModel -> Vec<RelightableFloraSplat48>)
// ============================================================================

/// Cluster a [`TreeModel`]'s leaves into `target_splats` anisotropic [`RelightableFloraSplat48`]
/// elements using spatial crown-cell covariance + Jacobi principal-axis fitting.
#[must_use]
pub fn bake_tree_canopy_splats(
    model: &TreeModel,
    sp: &Species,
    species_id: u8,
    target_splats: usize,
) -> Vec<RelightableFloraSplat48> {
    if model.leaves.is_empty() || target_splats == 0 {
        return Vec::new();
    }
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for l in &model.leaves {
        let p = Vec3::from_array(l.pos);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let ext = (hi - lo).max(Vec3::splat(0.2));
    let side = (target_splats as f32).cbrt().ceil().max(2.0);
    let cell = ext / side;

    let mut cells: std::collections::BTreeMap<(i32, i32, i32), Vec<usize>> =
        std::collections::BTreeMap::new();
    for (idx, l) in model.leaves.iter().enumerate() {
        let q = ((Vec3::from_array(l.pos) - lo) / cell).floor();
        cells
            .entry((q.x as i32, q.y as i32, q.z as i32))
            .or_default()
            .push(idx);
    }

    let mut buckets: Vec<Vec<usize>> = cells.into_values().collect();
    // Keep densest clusters if cell grid produced slightly more than target_splats.
    buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));
    buckets.truncate(target_splats);

    let porosity = match sp.form {
        Form::Conifer => 0.48,
        Form::Broadleaf => 0.42,
        Form::Shrub => 0.45,
        Form::Fern => 0.55,
    };
    let translucency = if sp.evergreen { 0.30 } else { 0.55 };
    let roughness = if sp.evergreen { 0.42 } else { 0.48 };

    let total_clusters = buckets.len().max(1) as f32;
    buckets
        .into_iter()
        .enumerate()
        .map(|(ci, idxs)| {
            let n = idxs.len() as f32;
            let mut mean = Vec3::ZERO;
            let mut mean_n = Vec3::ZERO;
            let mut mean_ao = 0.0f32;
            let mut mean_size = 0.0f32;
            for &li in &idxs {
                let l = &model.leaves[li];
                mean += Vec3::from_array(l.pos);
                mean_n += oct_decode_cpu(l.normal);
                mean_ao += ((l.rank_ao >> 16) & 0xFF) as f32 / 255.0;
                mean_size += l.size;
            }
            mean /= n;
            mean_n = mean_n.normalize_or(Vec3::Y);
            mean_ao /= n;
            mean_size /= n;

            let mut cov = Mat3::ZERO;
            for &li in &idxs {
                let d = Vec3::from_array(model.leaves[li].pos) - mean;
                cov.x_axis += d * d.x;
                cov.y_axis += d * d.y;
                cov.z_axis += d * d.z;
            }
            cov /= n;
            let (quat, std_devs) = jacobi_cov_to_quat_scale(cov, mean_size);
            let opacity = (0.35 + (n / 18.0).min(0.60)).clamp(0.3, 0.96);

            RelightableFloraSplat48::new(
                mean,
                quat,
                std_devs,
                opacity,
                sp.leaf_summer,
                mean_n,
                [roughness, translucency, porosity, mean_ao],
                u32::MAX,
                [0.0, 0.0, 0.0],
                species_id,
                2,
                (SPLAT_FLAG_LEANS | SPLAT_FLAG_CUTOUT_OMM) as u8,
                (ci as f32 + 0.5) / total_clusters,
            )
        })
        .collect()
}

/// 3×3 symmetric Jacobi eigensolver converting covariance matrix to orientation `Quat` + 1-sigma radii.
fn jacobi_cov_to_quat_scale(cov: Mat3, leaf_size: f32) -> (Quat, Vec3) {
    let mut a = [
        [cov.x_axis.x, cov.x_axis.y, cov.x_axis.z],
        [cov.y_axis.x, cov.y_axis.y, cov.y_axis.z],
        [cov.z_axis.x, cov.z_axis.y, cov.z_axis.z],
    ];
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..10 {
        for p in 0..2 {
            for q in (p + 1)..3 {
                let apq = a[p][q];
                if apq.abs() < 1e-8 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..3 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut basis = Mat3::from_cols(
        Vec3::new(v[0][0], v[1][0], v[2][0]).normalize_or(Vec3::X),
        Vec3::new(v[0][1], v[1][1], v[2][1]).normalize_or(Vec3::Y),
        Vec3::new(v[0][2], v[1][2], v[2][2]).normalize_or(Vec3::Z),
    );
    if basis.determinant() < 0.0 {
        basis.z_axis = -basis.z_axis;
    }
    let min_r = (leaf_size * 0.85).max(0.08);
    let scale = Vec3::new(
        a[0][0].max(0.0).sqrt().max(min_r),
        a[1][1].max(0.0).sqrt().max(min_r),
        a[2][2].max(0.0).sqrt().max(min_r),
    );
    (Quat::from_mat3(&basis).normalize(), scale)
}

// ============================================================================
// 7. ImpostorSilhouetteStrip (impostor-outline.js 16×18 LUT + Depth-Parallax)
// ============================================================================

/// Number of horizontal silhouette strips per direction in [`ImpostorOutlineLut`].
pub const IMPOSTOR_OUTLINE_STRIPS: usize = 8;
/// Azimuth bins in the `16×18` impostor silhouette direction LUT (`impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_TURNS: usize = 16;
/// Elevation bins in the `16×18` impostor silhouette direction LUT (`impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_ROWS: usize = 18;
/// Perspective near-radius parallax factor (`outlineNear` in `impostor-outline.js`).
pub const IMPOSTOR_OUTLINE_NEAR: f32 = 0.2;
/// Fitted card reach in units of capture radius (`1.021` accounts for 2% perspective growth).
pub const IMPOSTOR_OUTLINE_REACH: f32 = 1.021;

/// `16`-byte tight horizontal silhouette strip `[left, right, low, high]` for distant impostor quads
/// (`#[repr(C, align(16))]` `Pod + Zeroable`).
///
/// Empty strips store `[9.0, -9.0, 9.0, -9.0]` (`left > right`) and collapse to zero-area triangles
/// in the vertex shader so empty sky pixels never enter rasterization.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ImpostorSilhouetteStrip {
    /// `[left, right, low, high]` in `[-IMPOSTOR_OUTLINE_REACH, IMPOSTOR_OUTLINE_REACH]`.
    pub bounds: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ImpostorSilhouetteStrip>() == 16);

impl Default for ImpostorSilhouetteStrip {
    fn default() -> Self {
        Self::empty()
    }
}

impl ImpostorSilhouetteStrip {
    /// Empty strip sentinel (`left > right`, collapsed in vertex shader).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            bounds: [9.0, -9.0, 9.0, -9.0],
        }
    }

    /// Construct a strip from explicit `[left, right, low, high]` bounds.
    #[inline]
    #[must_use]
    pub const fn from_bounds(left: f32, right: f32, low: f32, high: f32) -> Self {
        Self {
            bounds: [left, right, low, high],
        }
    }

    /// True if this horizontal strip contains no occupied tree silhouette texels.
    #[inline]
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.bounds[1] <= self.bounds[0] || self.bounds[3] <= self.bounds[2]
    }

    /// Area of the strip in normalized `[-1, 1]^2` card units (`4.0` = full square).
    #[inline]
    #[must_use]
    pub fn area(self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            (self.bounds[1] - self.bounds[0]) * (self.bounds[3] - self.bounds[2])
        }
    }
}

/// `16×18` direction lookup table of tight `8`-strip impostor bounds (`2,304` strips = `36,864 B`).
///
/// Mirrors `ProcThreeTree`'s `impostor-outline.js` (`measureOutline` + `outlineTable`) to eliminate
/// empty-sky overdraw before fragment shading on distant impostor quads.
#[derive(Clone, Debug)]
pub struct ImpostorOutlineLut {
    /// Row-major `(row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS + strip_idx`.
    pub strips: Vec<ImpostorSilhouetteStrip>,
}

impl Default for ImpostorOutlineLut {
    fn default() -> Self {
        Self::full_square()
    }
}

impl ImpostorOutlineLut {
    /// Unculled fallback table (`8` full-width horizontal strips spanning `[-1.021, 1.021]`).
    #[must_use]
    pub fn full_square() -> Self {
        let step = (2.0 * IMPOSTOR_OUTLINE_REACH) / IMPOSTOR_OUTLINE_STRIPS as f32;
        let total = IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS;
        let mut strips = Vec::with_capacity(total);
        for _ in 0..(IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS) {
            for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                let low = s as f32 * step - IMPOSTOR_OUTLINE_REACH;
                let high = (s + 1) as f32 * step - IMPOSTOR_OUTLINE_REACH;
                strips.push(ImpostorSilhouetteStrip::from_bounds(
                    -IMPOSTOR_OUTLINE_REACH,
                    IMPOSTOR_OUTLINE_REACH,
                    low,
                    high,
                ));
            }
        }
        Self { strips }
    }

    /// Bake a `16×18 × 8` tight silhouette LUT directly from captured `grid×grid` impostor RGBA + depth
    /// atlases (`impostor-outline.js` `measureOutline` + `outlineTable`).
    ///
    /// - `rgba`: `grid*tile × grid*tile × 4` RGBA8 coverage/pigment atlas.
    /// - `depth_rg`: `grid*tile × grid*tile × 4` details atlas where `.b` (`offset+2`) stores normalized depth.
    #[must_use]
    pub fn from_atlas_views(rgba: &[u8], depth_rgba: &[u8], grid: u32, tile: u32) -> Self {
        let grid_usize = grid.max(1) as usize;
        let tile_usize = tile.max(1) as usize;
        let atlas_w = grid_usize * tile_usize;
        if rgba.len() < atlas_w * atlas_w * 4 || depth_rgba.len() < atlas_w * atlas_w * 4 {
            return Self::full_square();
        }

        let step_px = tile_usize.div_ceil(32).max(1);
        let across = tile_usize.div_ceil(step_px).max(1);
        let half = step_px as f32 / tile_usize as f32;
        let n_views = grid_usize * grid_usize;

        struct ViewOutline {
            blocks: Vec<[f32; 4]>, // x, y, near_z, far_z
            rows: Vec<[f32; 3]>,   // left, right, y
        }
        let place = |v: f32| -> f32 { ((v + 0.5) * step_px as f32 * 2.0) / tile_usize as f32 - 1.0 };

        let mut views = Vec::with_capacity(n_views);
        let mut low = vec![2.0f32; across * across];
        let mut high = vec![-2.0f32; across * across];

        for id in 0..n_views {
            low.fill(2.0);
            high.fill(-2.0);
            let left_px = (id % grid_usize) * tile_usize;
            let bottom_px = (id / grid_usize) * tile_usize;
            for y in 0..tile_usize {
                let row = (y / step_px) * across;
                for x in 0..tile_usize {
                    let at = 4 * ((bottom_px + y) * atlas_w + left_px + x);
                    let a = f32::from(rgba[at + 3]);
                    if a < 6.0 {
                        continue;
                    }
                    let d_norm = f32::from(depth_rgba[at + 2]) / a.max(1.0);
                    let z = (1.0 - 2.0 * d_norm).clamp(-1.0, 1.0);
                    let cell = row + (x / step_px);
                    low[cell] = low[cell].min(z);
                    high[cell] = high[cell].max(z);
                }
            }
            let mut rows = Vec::new();
            for j in 0..across {
                let mut first = None;
                let mut last = 0usize;
                for i in 0..across {
                    let cell = j * across + i;
                    if high[cell] >= low[cell] {
                        if first.is_none() {
                            first = Some(i);
                        }
                        last = i;
                    }
                }
                if let Some(f) = first {
                    rows.push([place(f as f32), place(last as f32), place(j as f32)]);
                }
            }
            let mut blocks = Vec::new();
            for j in (0..across).step_by(2) {
                for i in (0..across).step_by(2) {
                    let mut near = 2.0f32;
                    let mut far = -2.0f32;
                    for k in 0..4usize {
                        let ix = i + (k & 1);
                        let iy = j + (k >> 1);
                        if ix < across && iy < across {
                            let cell = iy * across + ix;
                            near = near.min(low[cell]);
                            far = far.max(high[cell]);
                        }
                    }
                    if far >= near {
                        blocks.push([place(i as f32 + 0.5), place(j as f32 + 0.5), near, far]);
                    }
                }
            }
            views.push(ViewOutline { blocks, rows });
        }

        // Hemi-octahedral capture directions + local bases
        let frame_of = |d: Vec3| -> (Vec3, Vec3) {
            let up = if d.y > 0.999 {
                Vec3::new(0.0, 0.0, -1.0)
            } else {
                Vec3::Y
            };
            let right = up.cross(d).normalize_or(Vec3::X);
            (right, d.cross(right))
        };
        let mut axes = Vec::with_capacity(n_views);
        let g_max = (grid_usize - 1).max(1) as f32;
        for gy in 0..grid_usize {
            for gx in 0..grid_usize {
                let ex = gx as f32 / g_max * 2.0 - 1.0;
                let ey = gy as f32 / g_max * 2.0 - 1.0;
                let px = (ex + ey) * 0.5;
                let pz = (ex - ey) * 0.5;
                let d = Vec3::new(px, 1.0 - px.abs() - pz.abs(), pz).normalize_or(Vec3::Y);
                let (r, u) = frame_of(d);
                axes.push((r, u, d));
            }
        }

        let dir_at = |turn: f32, row: f32| -> Vec3 {
            let a = std::f32::consts::TAU * turn / IMPOSTOR_OUTLINE_TURNS as f32;
            let e = std::f32::consts::PI * row / IMPOSTOR_OUTLINE_ROWS as f32
                - std::f32::consts::FRAC_PI_2;
            Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos()).normalize()
        };
        let shown_views = |d: Vec3| -> [usize; 4] {
            let y = d.y.max(0.0);
            let l = (d.x.abs() + y + d.z.abs()).max(1e-6);
            let ex = d.x / l;
            let ez = d.z / l;
            let u = (0.5 + 0.5 * (ex + ez)).clamp(0.0, 1.0) * g_max;
            let v = (0.5 + 0.5 * (ex - ez)).clamp(0.0, 1.0) * g_max;
            let a = (u.floor() as usize).min(grid_usize.saturating_sub(2));
            let b = (v.floor() as usize).min(grid_usize.saturating_sub(2));
            [
                a + grid_usize * b,
                (a + 1).min(grid_usize - 1) + grid_usize * b,
                a + grid_usize * (b + 1).min(grid_usize - 1),
                (a + 1).min(grid_usize - 1) + grid_usize * (b + 1).min(grid_usize - 1),
            ]
        };

        let pad = half + 1.5 / tile_usize as f32 + 0.012;
        let strip_step = (2.0 * IMPOSTOR_OUTLINE_REACH) / IMPOSTOR_OUTLINE_STRIPS as f32;
        let total = IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS;
        let mut strips = vec![ImpostorSilhouetteStrip::empty(); total];

        for row in 0..IMPOSTOR_OUTLINE_ROWS {
            for turn in 0..IMPOSTOR_OUTLINE_TURNS {
                let at = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
                let eyes = [
                    dir_at(
                        turn as f32,
                        (row as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        (turn + 1) as f32,
                        (row as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        turn as f32,
                        ((row + 1) as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                    dir_at(
                        (turn + 1) as f32,
                        ((row + 1) as f32).clamp(0.01, IMPOSTOR_OUTLINE_ROWS as f32 - 0.01),
                    ),
                ];
                let eye_axes: Vec<(Vec3, Vec3)> = eyes.iter().map(|&e| frame_of(e)).collect();

                let mut taps = Vec::with_capacity(16);
                let mut far = false;
                for &eye in eyes
                    .iter()
                    .chain(std::iter::once(&dir_at(turn as f32 + 0.5, row as f32 + 0.5)))
                {
                    for id in shown_views(eye) {
                        if !taps.contains(&id) {
                            taps.push(id);
                        }
                        if axes[id].2.dot(eye) < 0.72 {
                            far = true;
                        }
                    }
                }
                if far {
                    for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                        let lo_y = s as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        let hi_y = (s + 1) as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        strips[at + s] = ImpostorSilhouetteStrip::from_bounds(
                            -IMPOSTOR_OUTLINE_REACH,
                            IMPOSTOR_OUTLINE_REACH,
                            lo_y,
                            hi_y,
                        );
                    }
                    continue;
                }

                let mut put_rect = |left_in: f32, right_in: f32, low_in: f32, high_in: f32| {
                    let lo_y = (low_in - pad).max(-IMPOSTOR_OUTLINE_REACH);
                    let hi_y = (high_in + pad).min(IMPOSTOR_OUTLINE_REACH);
                    let lf_x = (left_in - pad).max(-IMPOSTOR_OUTLINE_REACH);
                    let rt_x = (right_in + pad).min(IMPOSTOR_OUTLINE_REACH);
                    if rt_x <= lf_x || hi_y <= lo_y {
                        return;
                    }
                    let s0 = (((lo_y + IMPOSTOR_OUTLINE_REACH) / strip_step).floor() as isize)
                        .clamp(0, IMPOSTOR_OUTLINE_STRIPS as isize - 1)
                        as usize;
                    let s1 = (((hi_y + IMPOSTOR_OUTLINE_REACH) / strip_step).floor() as isize)
                        .clamp(0, IMPOSTOR_OUTLINE_STRIPS as isize - 1)
                        as usize;
                    for s in s0..=s1 {
                        let bottom = s as f32 * strip_step - IMPOSTOR_OUTLINE_REACH;
                        let cur = &mut strips[at + s].bounds;
                        cur[0] = cur[0].min(lf_x);
                        cur[1] = cur[1].max(rt_x);
                        cur[2] = cur[2].min(lo_y.max(bottom));
                        cur[3] = cur[3].max(hi_y.min(bottom + strip_step));
                    }
                };

                for &id in &taps {
                    let (r, up, d) = axes[id];
                    let v_out = &views[id];
                    let mut lay = [[0.0f32; 4]; 4];
                    for (c, &(u, v)) in eye_axes.iter().enumerate() {
                        let a = r.dot(u);
                        let b = r.dot(v);
                        let e = up.dot(u);
                        let f = up.dot(v);
                        let det = (a * f - b * e).max(0.5);
                        lay[c] = [f / det, -b / det, -e / det, a / det];
                    }
                    for row_span in &v_out.rows {
                        let mut lf = 9.0f32;
                        let mut rt = -9.0f32;
                        let mut lo = 9.0f32;
                        let mut hi = -9.0f32;
                        for mat in &lay {
                            for e in 0..2 {
                                let rx = row_span[e];
                                let ry = row_span[2];
                                let x = rx * mat[0] + ry * mat[1];
                                let y = rx * mat[2] + ry * mat[3];
                                lf = lf.min(x);
                                rt = rt.max(x);
                                lo = lo.min(y);
                                hi = hi.max(y);
                            }
                        }
                        put_rect(lf, rt, lo, hi);
                    }
                    for blk in &v_out.blocks {
                        let mut lf = 9.0f32;
                        let mut rt = -9.0f32;
                        let mut lo = 9.0f32;
                        let mut hi = -9.0f32;
                        let px = blk[0];
                        let py = blk[1];
                        for (c, &(u, v)) in eye_axes.iter().enumerate() {
                            let eye = eyes[c];
                            for z in [blk[2], blk[3]] {
                                let mut x = px * r.dot(u) + py * up.dot(u) + z * d.dot(u);
                                let mut y = px * r.dot(v) + py * up.dot(v) + z * d.dot(v);
                                let denom = (1.0
                                    - IMPOSTOR_OUTLINE_NEAR
                                        * (px * r.dot(eye) + py * up.dot(eye) + z * d.dot(eye)))
                                .max(0.2);
                                let zoom = 1.0 / denom;
                                lf = lf.min(x).min(x * zoom);
                                rt = rt.max(x).max(x * zoom);
                                lo = lo.min(y).min(y * zoom);
                                hi = hi.max(y).max(y * zoom);
                                x *= zoom;
                                y *= zoom;
                                lf = lf.min(x);
                                rt = rt.max(x);
                                lo = lo.min(y);
                                hi = hi.max(y);
                            }
                        }
                        put_rect(lf - half, rt + half, lo - half, hi + half);
                    }
                }
            }
        }
        Self { strips }
    }

    /// Bake a tight `16×18 × 8` silhouette LUT directly from a [`TreeModel`]'s bark + leaf geometry
    /// by projecting points onto an `8×8` hemi-octahedral software coverage/depth atlas (`64×64` cells).
    #[must_use]
    pub fn bake_from_tree_model(model: &TreeModel) -> Self {
        let grid = 8u32;
        let tile = 64u32;
        let atlas_w = (grid * tile) as usize;
        let mut rgba = vec![0u8; atlas_w * atlas_w * 4];
        let mut depth_rgba = vec![0u8; atlas_w * atlas_w * 4];
        let centre = Vec3::new(0.0, model.height * 0.5, 0.0);
        let rad = model.radius.max(0.5);

        let mut pts: Vec<Vec3> = Vec::new();
        for bv in model.bark.iter().step_by(4) {
            pts.push(Vec3::from_array(bv.pos) - centre);
        }
        for lv in model.leaves.iter().step_by(2) {
            pts.push(Vec3::from_array(lv.pos) - centre);
        }

        for gy in 0..grid {
            for gx in 0..grid {
                let ex = gx as f32 / (grid - 1) as f32 * 2.0 - 1.0;
                let ey = gy as f32 / (grid - 1) as f32 * 2.0 - 1.0;
                let px = (ex + ey) * 0.5;
                let pz = (ex - ey) * 0.5;
                let d = Vec3::new(px, 1.0 - px.abs() - pz.abs(), pz).normalize_or(Vec3::Y);
                let up = if d.y > 0.999 {
                    Vec3::new(0.0, 0.0, -1.0)
                } else {
                    Vec3::Y
                };
                let right = up.cross(d).normalize_or(Vec3::X);
                let upv = d.cross(right);

                for &p in &pts {
                    let u = (p.dot(right) / rad) * 0.5 + 0.5;
                    let v = (p.dot(upv) / rad) * 0.5 + 0.5;
                    let z = (0.5 - p.dot(d) / (2.0 * rad)).clamp(0.0, 1.0);
                    let tx = (u * tile as f32).floor() as i32;
                    let ty = (v * tile as f32).floor() as i32;
                    if tx >= 0 && ty >= 0 && tx < tile as i32 && ty < tile as i32 {
                        let ax = (gx * tile) as usize + tx as usize;
                        let ay = (gy * tile) as usize + ty as usize;
                        let off = (ay * atlas_w + ax) * 4;
                        let z_u8 = (z * 255.0).round() as u8;
                        if rgba[off + 3] == 0 || z_u8 < depth_rgba[off + 2] {
                            rgba[off] = 90;
                            rgba[off + 1] = 150;
                            rgba[off + 2] = 60;
                            rgba[off + 3] = 255;
                            depth_rgba[off + 2] = z_u8;
                            depth_rgba[off + 3] = 255;
                        }
                    }
                }
            }
        }

        Self::from_atlas_views(&rgba, &depth_rgba, grid, tile)
    }

    /// Lookup the `8` horizontal silhouette strips for normalized camera-from-tree direction `view_dir`.
    #[must_use]
    pub fn lookup_strips(&self, view_dir: Vec3) -> [ImpostorSilhouetteStrip; IMPOSTOR_OUTLINE_STRIPS] {
        let d = view_dir.normalize_or(Vec3::Z);
        let az = d.x.atan2(d.z).rem_euclid(std::f32::consts::TAU);
        let el = d.y.clamp(-1.0, 1.0).asin();
        let turn = ((az / std::f32::consts::TAU) * IMPOSTOR_OUTLINE_TURNS as f32).floor() as usize
            % IMPOSTOR_OUTLINE_TURNS;
        let row = (((el + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI)
            * IMPOSTOR_OUTLINE_ROWS as f32)
            .floor()
            .clamp(0.0, (IMPOSTOR_OUTLINE_ROWS - 1) as f32) as usize;
        let base = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
        let mut out = [ImpostorSilhouetteStrip::empty(); IMPOSTOR_OUTLINE_STRIPS];
        out.copy_from_slice(&self.strips[base..base + IMPOSTOR_OUTLINE_STRIPS]);
        out
    }

    /// Average fraction of the square card covered across all azimuths at `elevation_rad` (`outlineCover`).
    #[must_use]
    pub fn average_coverage(&self, elevation_rad: f32) -> f32 {
        let row = (((elevation_rad + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI)
            * IMPOSTOR_OUTLINE_ROWS as f32)
            .floor()
            .clamp(0.0, (IMPOSTOR_OUTLINE_ROWS - 1) as f32) as usize;
        let mut sum = 0.0f32;
        for turn in 0..IMPOSTOR_OUTLINE_TURNS {
            let base = (row * IMPOSTOR_OUTLINE_TURNS + turn) * IMPOSTOR_OUTLINE_STRIPS;
            for s in 0..IMPOSTOR_OUTLINE_STRIPS {
                sum += self.strips[base + s].area();
            }
        }
        (sum / IMPOSTOR_OUTLINE_TURNS as f32 / 4.0).clamp(0.0, 1.0)
    }
}

/// Result of iterative depth-parallax view reconstruction on an impostor card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorParallaxHit {
    pub uv: [f32; 2],
    pub depth: f32,
    pub alpha: f32,
    pub steps_taken: u32,
}

/// Iterative depth-parallax view reconstruction (`impostor.js` `PARALLAX_STEPS`, `damp = 0.65`)
/// matching [`WGSL_IMPOSTOR_SILHOUETTE_STRIP`].
///
/// `sample_depth_alpha(uv)` returns `(normalized_depth_0_to_1, coverage_alpha_0_to_1)`.
#[must_use]
pub fn reconstruct_impostor_parallax_cpu<F: Fn([f32; 2]) -> (f32, f32)>(
    start_uv: [f32; 2],
    view_local: Vec3,
    steps: u32,
    sample_depth_alpha: F,
) -> Option<ImpostorParallaxHit> {
    let vz = view_local.z.abs().max(0.25);
    let ray_step = [view_local.x / vz, -view_local.y / vz];
    let mut uv = start_uv;
    let max_steps = steps.clamp(1, 8);
    let mut last_hit = None;

    for i in 0..max_steps {
        if uv[0] < 0.0 || uv[0] > 1.0 || uv[1] < 0.0 || uv[1] > 1.0 {
            break;
        }
        let (d, a) = sample_depth_alpha(uv);
        if a <= 0.05 {
            break;
        }
        last_hit = Some(ImpostorParallaxHit {
            uv,
            depth: d,
            alpha: a,
            steps_taken: i + 1,
        });
        let delta = (0.5 - d) * 0.65 / max_steps as f32;
        uv[0] = (uv[0] + ray_step[0] * delta).clamp(0.0, 1.0);
        uv[1] = (uv[1] + ray_step[1] * delta).clamp(0.0, 1.0);
    }
    last_hit
}

/// WGSL `ImpostorSilhouetteStrip` (`16×18` LUT 8-strip vertex puller + iterative depth-parallax
/// view reconstruction), eliminating empty-sky overdraw on distant impostor quads.
pub const WGSL_IMPOSTOR_SILHOUETTE_STRIP: &str = r#"
struct ImpostorSilhouetteStrip {
    bounds: vec4<f32>, // left, right, low, high
};

fn impostor_lut_index(view_dir: vec3<f32>, strip_idx: u32) -> u32 {
    let d = normalize(view_dir);
    let pi = 3.14159265;
    let tau = 6.28318530;
    var az = atan2(d.x, d.z);
    if (az < 0.0) {
        az = az + tau;
    }
    let el = asin(clamp(d.y, -1.0, 1.0));
    let turn = u32(floor((az / tau) * 16.0)) % 16u;
    let row = min(u32(floor(((el + pi * 0.5) / pi) * 18.0)), 17u);
    return (row * 16u + turn) * 8u + min(strip_idx, 7u);
}

fn impostor_strip_corner(strip: ImpostorSilhouetteStrip, corner: u32) -> vec2<f32> {
    if (strip.bounds.y <= strip.bounds.x || strip.bounds.w <= strip.bounds.z) {
        return vec2<f32>(0.0, 0.0);
    }
    let x = select(strip.bounds.x, strip.bounds.y, (corner == 1u) || (corner == 3u) || (corner == 4u));
    let y = select(strip.bounds.z, strip.bounds.w, (corner == 2u) || (corner == 4u) || (corner == 5u));
    return vec2<f32>(x, y);
}

fn impostor_parallax_uv_step(uv: vec2<f32>, view_local: vec3<f32>, sampled_depth: f32, steps: u32) -> vec2<f32> {
    let vz = max(abs(view_local.z), 0.25);
    let ray_step = vec2<f32>(view_local.x / vz, -view_local.y / vz);
    let delta = (0.5 - sampled_depth) * 0.65 / f32(max(steps, 1u));
    return clamp(uv + ray_step * delta, vec2<f32>(0.0), vec2<f32>(1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grow;
    use crate::world::{ArchInfo, WorldConfig};

    #[test]
    fn splat48_and_kan2kib_and_aggregate64_sizes_match_abi() {
        assert_eq!(std::mem::size_of::<RelightableFloraSplat48>(), 48);
        assert_eq!(std::mem::size_of::<LightFieldKan2KiB>(), 2048);
        assert_eq!(std::mem::size_of::<FarCanopyAggregate64>(), 64);
        assert_eq!(std::mem::size_of::<ImpostorSilhouetteStrip>(), 16);
    }

    #[test]
    fn impostor_silhouette_strip_eliminates_sky_overdraw_and_naga_validates() {
        let spruce = grow::grow(&species::SPRUCE, 17);
        let lut = ImpostorOutlineLut::bake_from_tree_model(&spruce);
        assert_eq!(
            lut.strips.len(),
            IMPOSTOR_OUTLINE_ROWS * IMPOSTOR_OUTLINE_TURNS * IMPOSTOR_OUTLINE_STRIPS
        );
        let cover = lut.average_coverage(0.0);
        assert!(
            cover > 0.05 && cover < 0.70,
            "tight silhouette strip coverage should beat full quad (1.0), got {cover}"
        );

        let birch = grow::grow(&species::BIRCH, 17);
        let birch_lut = ImpostorOutlineLut::bake_from_tree_model(&birch);
        let birch_cover = birch_lut.average_coverage(0.0);
        assert!(
            birch_cover > 0.05 && birch_cover < 0.85,
            "birch impostor strips should tighten relative to full square, got {birch_cover}"
        );

        let oak = grow::grow(&species::OAK, 17);
        let oak_lut = ImpostorOutlineLut::bake_from_tree_model(&oak);
        let oak_strips = oak_lut.lookup_strips(Vec3::Z);
        assert!(
            oak_strips[0].area() < oak_strips[4].area() + 0.05,
            "oak trunk strip should not exceed crown strip area"
        );

        let hit = reconstruct_impostor_parallax_cpu(
            [0.5, 0.5],
            Vec3::new(0.25, 0.1, 0.96),
            5,
            |uv| {
                let r = ((uv[0] - 0.5).powi(2) + (uv[1] - 0.5).powi(2)).sqrt();
                if r < 0.45 { (0.35, 0.95) } else { (0.5, 0.0) }
            },
        )
        .expect("center parallax ray hits crown");
        assert_eq!(hit.steps_taken, 5);
        assert!(hit.alpha > 0.9);

        let module = naga::front::wgsl::parse_str(WGSL_IMPOSTOR_SILHOUETTE_STRIP)
            .unwrap_or_else(|e| panic!("WGSL_IMPOSTOR_SILHOUETTE_STRIP parse failed: {}", e.emit_to_string(WGSL_IMPOSTOR_SILHOUETTE_STRIP)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL_IMPOSTOR_SILHOUETTE_STRIP validation failed: {}", e.emit_to_string(WGSL_IMPOSTOR_SILHOUETTE_STRIP)));
    }

    #[test]
    fn khr_spz_10_10_10_2_quaternion_round_trips_with_high_precision() {
        let samples = [
            Quat::IDENTITY,
            Quat::from_euler(bevy_math::EulerRot::YXZ, 0.72, -0.41, 1.15),
            Quat::from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 2.45),
            Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
            Quat::from_xyzw(0.92, -0.15, 0.31, -0.18).normalize(),
        ];
        for q in samples {
            let packed = pack_quat_spz_10_10_10_2(q);
            let unpacked = unpack_quat_spz_10_10_10_2(packed);
            let dot = q.normalize().dot(unpacked).abs();
            assert!(dot > 0.99999, "SPZ quaternion precision loss: dot={dot}");
        }
    }

    #[test]
    fn r11g11b10f_round_trips_ldr_and_hdr_values() {
        for rgb in [
            [0.0, 0.0, 0.0],
            [0.08, 0.22, 0.04],
            [1.0, 0.94, 0.86],
            [12.5, 4.25, 0.75],
        ] {
            let p = pack_r11g11b10f(rgb);
            let u = unpack_r11g11b10f(p);
            for c in 0..3 {
                let tol = (rgb[c] * 0.04).max(1e-4);
                assert!(
                    (u[c] - rgb[c]).abs() <= tol,
                    "R11G11B10F channel {c}: in={}, out={}",
                    rgb[c],
                    u[c]
                );
            }
        }
    }

    #[test]
    fn splat_bake_relight_and_blue_noise_tiers_work() {
        let birch = grow::grow(&species::BIRCH, 7);
        let splats = bake_tree_canopy_splats(&birch, &species::BIRCH, 2, 48);
        assert!(!splats.is_empty() && splats.len() <= 48);

        let s = &splats[0];
        assert_eq!(s.species_id(), 2);
        assert_ne!(s.flags() & (SPLAT_FLAG_LEANS as u8), 0);

        let ro = s.position() + Vec3::new(0.0, 0.0, 5.0);
        let rd = -Vec3::Z;
        let hit = intersect_relightable_splat(ro, rd, s);
        assert!(hit.is_some(), "ray aimed at splat center should hit");
        let (t, alpha) = hit.unwrap();
        assert!((t - 5.0).abs() < 0.25 && alpha > 0.2);

        let dry_lit = relight_flora_splat(
            s,
            Vec3::Z,
            Vec3::new(0.4, 0.8, 0.4),
            Vec3::splat(3.0),
            Vec3::new(0.2, 0.3, 0.5),
            0.0,
        );
        let wet_lit = relight_flora_splat(
            s,
            Vec3::Z,
            Vec3::new(0.4, 0.8, 0.4),
            Vec3::splat(3.0),
            Vec3::new(0.2, 0.3, 0.5),
            1.0,
        );
        assert!(
            dry_lit[1] > dry_lit[0],
            "healthy birch foliage should be green-dominant"
        );
        assert!(
            wet_lit != dry_lit,
            "wet porosity should modulate splat relighting"
        );

        assert_eq!(select_foliage_tier(15.0, 10, 10), FoliageTier::NearMesh);
        assert_eq!(
            select_foliage_tier(80.0, 10, 10),
            FoliageTier::StochasticRankPruned
        );
        assert_eq!(
            select_foliage_tier(240.0, 10, 10),
            FoliageTier::RelightableSplat48
        );
        assert_eq!(
            select_foliage_tier(400.0, 10, 10),
            FoliageTier::FarKanAggregate
        );
    }

    #[test]
    fn light_field_kan_and_far_canopy_hierarchy_build_cleanly() {
        let birch = grow::grow(&species::BIRCH, 11);
        let kan = LightFieldKan2KiB::from_species(&species::BIRCH, Some(&birch));
        let summer = kan.evaluate(
            Vec3::new(0.0, 0.3, 1.0),
            Vec3::new(0.3, 0.9, 0.2),
            [0.5, 0.5],
            0.25,
        );
        let autumn = kan.evaluate(
            Vec3::new(0.0, 0.3, 1.0),
            Vec3::new(0.3, 0.9, 0.2),
            [0.5, 0.5],
            0.55,
        );
        assert!(summer[1] > summer[0] && summer[3] > 0.5);
        assert!(
            autumn[0] > autumn[1],
            "autumn birch KAN should turn gold/yellow"
        );

        // Build a compact mini-forest and verify 2-level hierarchical voxel aggregates
        let mut archs = Vec::new();
        let mut models = Vec::new();
        for (si, sp) in species::ALL.iter().enumerate() {
            let m = grow::grow(sp, 1 + si as u64);
            let info = ArchInfo::of(si as u8, &m);
            for _ in 0..species::VARIANTS[si] {
                archs.push(info);
                models.push(m.clone());
            }
        }
        let cfg = WorldConfig {
            seed: 42,
            size: 512.0,
            grid: 65,
            trees: 400,
            understory: 100,
        };
        let forest = Forest::new(cfg, archs);
        let hier = FarCanopyHierarchy::build_from_forest(&forest, &models, 32.0);
        assert!(!hier.fine.is_empty());
        assert!(!hier.macro_cells.is_empty());
        for mc in &hier.macro_cells {
            assert!(mc.child_count > 0);
            assert!((mc.child_start + mc.child_count) as usize <= hier.fine.len());
        }
    }
}
