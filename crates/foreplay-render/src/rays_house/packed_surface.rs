// SPDX-License-Identifier: MPL-2.0
//! Compact 32-byte GPU-aligned surface record ([`PackedRaysHouseSurface`]) halving
//! [`RaysHouseSurface`] from `64 B/px` (`126.56 MiB` @ 1080p, `98.9%` of Metal/WebGPU's
//! `128 MiB` storage binding cap) to `32 B/px` (`63.28 MiB` @ 1080p, `112.50 MiB` @ 1440p).
//!
//! ## Bit layout (`32 B = 8 × u32`, `align = 4`)
//! - words `0..=2` (`12 B`): `pos: [f32; 3]` — exact IEEE-754 world position (`0.0` error).
//! - word `3` (`4 B`): `depth_f16_instance_u16: u32` — low 16 bits = `f16` linear view depth
//!   (preserves `< 0.0` sky/miss sentinel, `0.049%` rel. error, range `[-65504, 65504]`);
//!   high 16 bits = `u16` `instance_id` (`0..=65535`).
//! - word `4` (`4 B`): `normal_oct: u32` — octahedral `snorm16x2` unit shading normal
//!   (max component error `<= 0.00015`, angular error `< 0.009 deg`).
//! - word `5` (`4 B`): `albedo_rgb9e5: u32` — `RGB9E5` shared-exponent linear HDR albedo
//!   (range `[0.0, 65408.0]`, max abs error in `[0, 1]` `<= 0.000977 <= 0.0015`, `0.195%` rel.).
//! - word `6` (`4 B`): `motion_f16x2: u32` — `f16x2` screen-space motion vector in pixels.
//! - word `7` (`4 B`): `rough_metal_flags: u32` — bits `0..=9` = `unorm10` roughness
//!   (max err `<= 0.000489`), bits `10..=19` = `unorm10` metallic (max err `<= 0.000489`),
//!   bits `20..=31` = exact 12-bit surface flags (`0x0FFF`, covering `INSTANCE_FLAG_*`
//!   bits `0..=4` and `SURFACE_FLAG_*` bits `8..=11`).
//!
//! ## Footprint math (vs. `128 MiB` single-binding cap)
//! - 1080p (`2,073,600 px`): `126.5625 MiB` → `63.28125 MiB` (`49.4%` of cap, `64.7 MiB` headroom)
//! - 1440p (`3,686,400 px`): `225.0000 MiB` → `112.5000 MiB` (`87.9%` of cap, fits single binding!)
//! - 4K    (`8,294,400 px`): `506.2500 MiB` → `253.1250 MiB` (2.0× smaller; single-binding 4K
//!   under `128 MiB` requires a follow-up `16 B/px` SoA split = `126.5625 MiB`).

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

use super::RaysHouseSurface;
use crate::gaussian_causal_splats::{
    pack_f16x2, pack_oct_normal_snorm16x2, unpack_f16x2, unpack_oct_normal_snorm16x2,
};

/// Size of [`PackedRaysHouseSurface`] in bytes.
pub const PACKED_SURFACE_BYTES: usize = 32;

/// Bit mask of surface flags preserved exactly in [`PackedRaysHouseSurface::rough_metal_flags`].
/// Covers `INSTANCE_FLAG_*` (`0..=4`) and `SURFACE_FLAG_*` (`8..=11`).
pub const PACKED_SURFACE_FLAGS_MASK: u32 = 0x0FFF;

/// Largest finite value representable by `RGB9E5`: `((2^9 - 1) / 2^9) * 2^(31 - 15) = 65408.0`.
pub const RGB9E5_MAX: f32 = 65_408.0;

const RGB9E5_MANT_BITS: i32 = 9;
const RGB9E5_EXP_BIAS: i32 = 15;
const RGB9E5_EXP_MAX: i32 = 31;
const UNORM10_MAX: f32 = 1023.0;
const INV_UNORM10_MAX: f32 = 1.0 / UNORM10_MAX;
const F16_MAX_FINITE: f32 = 65_504.0;

/// Exact power-of-two `f32` for integer exponents in `[-126, 127]`.
#[inline]
fn pow2_f32(exp: i32) -> f32 {
    debug_assert!((-126..=127).contains(&exp));
    f32::from_bits(((exp + 127) as u32) << 23)
}

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn clamp_rgb9e5(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, RGB9E5_MAX)
    }
}

/// Pack linear HDR RGB into Khronos `RGB9E5` shared-exponent format (`32` bits).
///
/// Negative and `NaN` channels clamp to `0.0`; `+inf` and values above [`RGB9E5_MAX`] clamp to `65408.0`.
#[must_use]
pub fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    let r = clamp_rgb9e5(rgb[0]);
    let g = clamp_rgb9e5(rgb[1]);
    let b = clamp_rgb9e5(rgb[2]);
    let max_c = r.max(g).max(b);
    if max_c == 0.0 {
        return 0;
    }

    let mut exp_shared = (max_c.log2().floor() as i32 + RGB9E5_EXP_BIAS + 1).clamp(0, RGB9E5_EXP_MAX);
    let mut denom = pow2_f32(exp_shared - RGB9E5_EXP_BIAS - RGB9E5_MANT_BITS);
    let max_s = (max_c / denom + 0.5).floor() as u32;
    if max_s == (1u32 << RGB9E5_MANT_BITS) {
        denom *= 2.0;
        exp_shared += 1;
    }

    let r_i = (r / denom + 0.5).floor() as u32;
    let g_i = (g / denom + 0.5).floor() as u32;
    let b_i = (b / denom + 0.5).floor() as u32;
    debug_assert!(r_i < 512 && g_i < 512 && b_i < 512 && exp_shared <= RGB9E5_EXP_MAX);
    r_i | (g_i << 9) | (b_i << 18) | ((exp_shared as u32) << 27)
}

/// Unpack Khronos `RGB9E5` shared-exponent format back to linear HDR `[r, g, b]`.
#[must_use]
pub fn unpack_rgb9e5(packed: u32) -> [f32; 3] {
    let exp_shared = ((packed >> 27) & 0x1F) as i32;
    let scale = pow2_f32(exp_shared - RGB9E5_EXP_BIAS - RGB9E5_MANT_BITS);
    [
        (packed & 0x1FF) as f32 * scale,
        ((packed >> 9) & 0x1FF) as f32 * scale,
        ((packed >> 18) & 0x1FF) as f32 * scale,
    ]
}

/// Pack linear view depth (`f16`, preserving `< 0.0` sky/miss sentinel) and `instance_id` (`u16`).
#[inline]
#[must_use]
pub fn pack_depth_instance(depth: f32, instance_id: u32) -> u32 {
    let d = if depth.is_nan() {
        -1.0
    } else {
        depth.clamp(-F16_MAX_FINITE, F16_MAX_FINITE)
    };
    let depth_f16 = pack_f16x2(d, 0.0) & 0xFFFF;
    let id_u16 = instance_id.min(u16::MAX as u32);
    depth_f16 | (id_u16 << 16)
}

/// Unpack `(depth, instance_id)` from [`pack_depth_instance`].
#[inline]
#[must_use]
pub fn unpack_depth_instance(packed: u32) -> (f32, u32) {
    let depth = unpack_f16x2(packed & 0xFFFF)[0];
    let instance_id = (packed >> 16) & 0xFFFF;
    (depth, instance_id)
}

/// Pack `roughness` (`unorm10`), `metallic` (`unorm10`), and 12-bit surface `flags`.
#[inline]
#[must_use]
pub fn pack_rough_metal_flags(roughness: f32, metallic: f32, flags: u32) -> u32 {
    let r = (finite_or_zero(roughness).clamp(0.0, 1.0) * UNORM10_MAX).round() as u32;
    let m = (finite_or_zero(metallic).clamp(0.0, 1.0) * UNORM10_MAX).round() as u32;
    let f = flags & PACKED_SURFACE_FLAGS_MASK;
    r | (m << 10) | (f << 20)
}

/// Unpack `(roughness, metallic, flags)` from [`pack_rough_metal_flags`].
#[inline]
#[must_use]
pub fn unpack_rough_metal_flags(packed: u32) -> (f32, f32, u32) {
    let roughness = (packed & 0x3FF) as f32 * INV_UNORM10_MAX;
    let metallic = ((packed >> 10) & 0x3FF) as f32 * INV_UNORM10_MAX;
    let flags = (packed >> 20) & PACKED_SURFACE_FLAGS_MASK;
    (roughness, metallic, flags)
}

/// Compact 32-byte per-pixel surface record matching [`RaysHouseSurface`] at half the bandwidth.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PackedRaysHouseSurface {
    /// Exact IEEE-754 world-space hit position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Low 16 bits: `f16` linear view depth (`< 0.0` = sky/miss). High 16 bits: `u16` `instance_id`.
    pub depth_f16_instance_u16: u32,
    /// Octahedral `snorm16x2` unit shading normal.
    pub normal_oct: u32,
    /// `RGB9E5` shared-exponent linear HDR albedo (`[0.0, 65408.0]`).
    pub albedo_rgb9e5: u32,
    /// `f16x2` screen-space motion vector `(dx, dy)` in pixels.
    pub motion_f16x2: u32,
    /// Bits `0..=9` = `unorm10` roughness, `10..=19` = `unorm10` metallic, `20..=31` = flags (`0x0FFF`).
    pub rough_metal_flags: u32,
}

const _: () = assert!(std::mem::size_of::<PackedRaysHouseSurface>() == PACKED_SURFACE_BYTES);
const _: () = assert!(std::mem::align_of::<PackedRaysHouseSurface>() == 4);

impl PackedRaysHouseSurface {
    /// Storage buffer byte size for `pixel_count` pixels.
    #[inline]
    #[must_use]
    pub const fn byte_size_for_pixels(pixel_count: usize) -> u64 {
        (pixel_count as u64) * (PACKED_SURFACE_BYTES as u64)
    }

    /// Pack a full 64-byte [`RaysHouseSurface`] into 32 bytes.
    #[must_use]
    pub fn from_surface(s: &RaysHouseSurface) -> Self {
        let pos = [s.pos_depth[0], s.pos_depth[1], s.pos_depth[2]];
        let depth = s.pos_depth[3];
        let normal = Vec3::new(
            s.normal_roughness[0],
            s.normal_roughness[1],
            s.normal_roughness[2],
        );
        let roughness = s.normal_roughness[3];
        let albedo = [
            s.albedo_metallic[0],
            s.albedo_metallic[1],
            s.albedo_metallic[2],
        ];
        let metallic = s.albedo_metallic[3];
        let mx = finite_or_zero(s.motion_flags_id[0]).clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
        let my = finite_or_zero(s.motion_flags_id[1]).clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
        let flags = s.motion_flags_id[2].to_bits();
        let instance_id = if s.motion_flags_id[3].is_finite() {
            s.motion_flags_id[3].clamp(0.0, u16::MAX as f32).round() as u32
        } else {
            0
        };
        Self {
            pos,
            depth_f16_instance_u16: pack_depth_instance(depth, instance_id),
            normal_oct: pack_oct_normal_snorm16x2(normal),
            albedo_rgb9e5: pack_rgb9e5(albedo),
            motion_f16x2: pack_f16x2(mx, my),
            rough_metal_flags: pack_rough_metal_flags(roughness, metallic, flags),
        }
    }

    /// Unpack back into a 64-byte [`RaysHouseSurface`].
    #[must_use]
    pub fn to_surface(self) -> RaysHouseSurface {
        let (depth, instance_id) = unpack_depth_instance(self.depth_f16_instance_u16);
        let n = unpack_oct_normal_snorm16x2(self.normal_oct);
        let albedo = unpack_rgb9e5(self.albedo_rgb9e5);
        let [mx, my] = unpack_f16x2(self.motion_f16x2);
        let (roughness, metallic, flags) = unpack_rough_metal_flags(self.rough_metal_flags);
        RaysHouseSurface {
            pos_depth: [self.pos[0], self.pos[1], self.pos[2], depth],
            normal_roughness: [n.x, n.y, n.z, roughness],
            albedo_metallic: [albedo[0], albedo[1], albedo[2], metallic],
            motion_flags_id: [mx, my, f32::from_bits(flags), instance_id as f32],
        }
    }
}

/// WGSL twin for [`PackedRaysHouseSurface`] and field pack/unpack helpers.
///
/// Self-contained (`struct RaysHouseSurface` not required). Append
/// [`WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC`] after `struct RaysHouseSurface` for
/// `rh_pack_surface` / `rh_unpack_surface`.
pub const WGSL_PACKED_RAYS_HOUSE_SURFACE: &str = r#"
struct PackedRaysHouseSurface {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    depth_f16_instance_u16: u32,
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    rough_metal_flags: u32,
};

fn rh_oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

fn rh_pack_oct_snorm16x2(n_in: vec3<f32>) -> u32 {
    let l2 = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(l2), l2 > 1e-12);
    let l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / l1;
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * rh_oct_sign_not_zero(p);
    }
    return pack2x16snorm(clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0)));
}

fn rh_unpack_oct_snorm16x2(packed: u32) -> vec3<f32> {
    let p = unpack2x16snorm(packed);
    var v = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (v.z < 0.0) {
        let folded = (1.0 - abs(v.yx)) * rh_oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v * inverseSqrt(l2), l2 > 1e-12);
}

fn rh_pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let r = select(0.0, clamp(rgb_in.r, 0.0, 65408.0), rgb_in.r > 0.0);
    let g = select(0.0, clamp(rgb_in.g, 0.0, 65408.0), rgb_in.g > 0.0);
    let b = select(0.0, clamp(rgb_in.b, 0.0, 65408.0), rgb_in.b > 0.0);
    let max_c = max(r, max(g, b));
    if (max_c <= 0.0) {
        return 0u;
    }
    var exp_s = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    var denom = exp2(f32(exp_s - 24));
    if (u32(floor(max_c / denom + 0.5)) == 512u) {
        denom *= 2.0;
        exp_s += 1;
    }
    let ri = u32(floor(r / denom + 0.5));
    let gi = u32(floor(g / denom + 0.5));
    let bi = u32(floor(b / denom + 0.5));
    return ri | (gi << 9u) | (bi << 18u) | (u32(exp_s) << 27u);
}

fn rh_unpack_rgb9e5(packed: u32) -> vec3<f32> {
    let exp_s = i32((packed >> 27u) & 0x1Fu);
    let scale = exp2(f32(exp_s - 24));
    return vec3<f32>(
        f32(packed & 0x1FFu),
        f32((packed >> 9u) & 0x1FFu),
        f32((packed >> 18u) & 0x1FFu),
    ) * scale;
}

fn rh_pack_depth_instance(depth: f32, instance_id_f: f32) -> u32 {
    let d = select(-1.0, clamp(depth, -65504.0, 65504.0), depth == depth);
    let depth_f16 = pack2x16float(vec2<f32>(d, 0.0)) & 0xFFFFu;
    let id_clean = select(0.0, instance_id_f, (instance_id_f > -1e30) && (instance_id_f < 1e30));
    let id_u16 = u32(clamp(round(id_clean), 0.0, 65535.0));
    return depth_f16 | (id_u16 << 16u);
}

fn rh_unpack_depth_instance(packed: u32) -> vec2<f32> {
    let depth = unpack2x16float(packed & 0xFFFFu).x;
    let instance_id = f32((packed >> 16u) & 0xFFFFu);
    return vec2<f32>(depth, instance_id);
}

fn rh_pack_rough_metal_flags(roughness: f32, metallic: f32, flags: u32) -> u32 {
    let r_f = select(0.0, clamp(roughness, 0.0, 1.0), (roughness > -1e30) && (roughness < 1e30));
    let m_f = select(0.0, clamp(metallic, 0.0, 1.0), (metallic > -1e30) && (metallic < 1e30));
    let r = u32(round(r_f * 1023.0));
    let m = u32(round(m_f * 1023.0));
    return r | (m << 10u) | ((flags & 0x0FFFu) << 20u);
}

fn rh_unpack_rough_metal_flags(packed: u32) -> vec3<f32> {
    let roughness = f32(packed & 0x3FFu) * (1.0 / 1023.0);
    let metallic = f32((packed >> 10u) & 0x3FFu) * (1.0 / 1023.0);
    let flags = bitcast<f32>((packed >> 20u) & 0x0FFFu);
    return vec3<f32>(roughness, metallic, flags);
}

fn rh_surface_flags(p: PackedRaysHouseSurface) -> u32 {
    return (p.rough_metal_flags >> 20u) & 0x0FFFu;
}
"#;

/// WGSL `rh_pack_surface` / `rh_unpack_surface` bridge (requires both `struct RaysHouseSurface`
/// and [`WGSL_PACKED_RAYS_HOUSE_SURFACE`] in scope).
pub const WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC: &str = r#"
fn rh_pack_surface(s: RaysHouseSurface) -> PackedRaysHouseSurface {
    let mx = select(0.0, clamp(s.motion_flags_id.x, -65504.0, 65504.0), (s.motion_flags_id.x > -1e30) && (s.motion_flags_id.x < 1e30));
    let my = select(0.0, clamp(s.motion_flags_id.y, -65504.0, 65504.0), (s.motion_flags_id.y > -1e30) && (s.motion_flags_id.y < 1e30));
    return PackedRaysHouseSurface(
        s.pos_depth.x,
        s.pos_depth.y,
        s.pos_depth.z,
        rh_pack_depth_instance(s.pos_depth.w, s.motion_flags_id.w),
        rh_pack_oct_snorm16x2(s.normal_roughness.xyz),
        rh_pack_rgb9e5(s.albedo_metallic.rgb),
        pack2x16float(vec2<f32>(mx, my)),
        rh_pack_rough_metal_flags(s.normal_roughness.w, s.albedo_metallic.a, bitcast<u32>(s.motion_flags_id.z)),
    );
}

fn rh_unpack_surface(p: PackedRaysHouseSurface) -> RaysHouseSurface {
    let di = rh_unpack_depth_instance(p.depth_f16_instance_u16);
    let n = rh_unpack_oct_snorm16x2(p.normal_oct);
    let albedo = rh_unpack_rgb9e5(p.albedo_rgb9e5);
    let motion = unpack2x16float(p.motion_f16x2);
    let rmf = rh_unpack_rough_metal_flags(p.rough_metal_flags);
    return RaysHouseSurface(
        vec4<f32>(p.pos_x, p.pos_y, p.pos_z, di.x),
        vec4<f32>(n, rmf.x),
        vec4<f32>(albedo, rmf.y),
        vec4<f32>(motion.x, motion.y, rmf.z, di.y),
    );
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT_128_MIB: u64 = 128 * 1024 * 1024;
    const TOL: f32 = 0.0015;

    #[test]
    fn size_and_resolution_budgets() {
        assert_eq!(std::mem::size_of::<PackedRaysHouseSurface>(), 32);
        assert_eq!(std::mem::align_of::<PackedRaysHouseSurface>(), 4);

        let px_1080p = 1920 * 1080;
        let full_1080p = (px_1080p * std::mem::size_of::<RaysHouseSurface>()) as u64;
        let pack_1080p = PackedRaysHouseSurface::byte_size_for_pixels(px_1080p);
        assert_eq!(full_1080p, 132_710_400); // 126.5625 MiB
        assert_eq!(pack_1080p, 66_355_200); // 63.28125 MiB
        assert!(pack_1080p * 2 == full_1080p);
        assert!(pack_1080p < LIMIT_128_MIB / 2);

        let px_1440p = 2560 * 1440;
        let pack_1440p = PackedRaysHouseSurface::byte_size_for_pixels(px_1440p);
        assert_eq!(pack_1440p, 117_964_800); // 112.50 MiB
        assert!(pack_1440p < LIMIT_128_MIB);

        // 4K at 32 B/px halves 506.25 -> 253.125 MiB (single-binding 4K < 128 MiB needs 16 B/px SoA).
        let px_4k = 3840 * 2160;
        let pack_4k = PackedRaysHouseSurface::byte_size_for_pixels(px_4k);
        assert_eq!(pack_4k, 265_420_800); // 253.125 MiB
        assert!(pack_4k > LIMIT_128_MIB);
    }

    #[test]
    fn rgb9e5_preserves_ldr_precision_and_hdr_range() {
        // Exact zero and clamping edges.
        assert_eq!(unpack_rgb9e5(pack_rgb9e5([0.0, 0.0, 0.0])), [0.0; 3]);
        assert_eq!(
            unpack_rgb9e5(pack_rgb9e5([f32::NEG_INFINITY, f32::NAN, f32::INFINITY])),
            [0.0, 0.0, RGB9E5_MAX]
        );

        // LDR [0, 1] absolute error strictly <= 0.0015 (theoretical bound: 2^-10 = 0.0009765625).
        let mut worst_ldr = 0.0f32;
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            let src = [v, 1.0 - v, (v * 0.37).min(1.0)];
            let dst = unpack_rgb9e5(pack_rgb9e5(src));
            for c in 0..3 {
                worst_ldr = worst_ldr.max((src[c] - dst[c]).abs());
            }
        }
        assert!(
            worst_ldr <= TOL,
            "RGB9E5 LDR max abs error {worst_ldr} > {TOL}"
        );

        // HDR [1, 65408]: shared exponent step is bound by max_c (`<= 2^-10 = 0.000977` of `hdr`).
        for &hdr in &[1.5f32, 12.75, 100.0, 4096.5, 32_000.0, RGB9E5_MAX] {
            let src = [hdr, hdr * 0.5, hdr * 0.125];
            let dst = unpack_rgb9e5(pack_rgb9e5(src));
            for c in 0..3 {
                let rel = (src[c] - dst[c]).abs() / hdr;
                assert!(rel <= TOL, "RGB9E5 HDR rel err {rel} (vs max={hdr}) at {}", src[c]);
            }
        }
    }

    #[test]
    fn surface_bit_roundtrip_all_fields() {
        let samples = [
            // Opaque lit PBR hit with SSS + instance flags and sub-pixel motion.
            RaysHouseSurface {
                pos_depth: [1234.5625, -42.125, 891.03125, 14.5],
                normal_roughness: [0.26726124, 0.5345225, 0.8017837, 0.34],
                albedo_metallic: [0.82, 0.41, 0.13, 0.77],
                motion_flags_id: [-1.25, 0.375, f32::from_bits(0x0915), 42.0],
            },
            // Negative hemisphere normal + HDR emissive-like albedo + max u16 instance_id.
            RaysHouseSurface {
                pos_depth: [-50.0, 3.25, 18.75, 1.0],
                normal_roughness: [-0.57735026, -0.57735026, -0.57735026, 0.02],
                albedo_metallic: [12.5, 3.25, 0.9999, 1.0],
                motion_flags_id: [128.0, -64.5, f32::from_bits(0x0FFF), 65_535.0],
            },
            // Sky / miss sentinel (depth < 0.0).
            RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, -1.0],
                normal_roughness: [0.0, 1.0, 0.0, 1.0],
                albedo_metallic: [0.0, 0.0, 0.0, 0.0],
                motion_flags_id: [0.0, 0.0, f32::from_bits(0), 0.0],
            },
        ];

        for s in samples {
            let p = PackedRaysHouseSurface::from_surface(&s);
            let out = p.to_surface();

            // Exact IEEE-754 world position.
            assert_eq!(out.pos_depth[0], s.pos_depth[0]);
            assert_eq!(out.pos_depth[1], s.pos_depth[1]);
            assert_eq!(out.pos_depth[2], s.pos_depth[2]);

            // Depth preserves sign sentinel and <= 0.1% relative error.
            assert_eq!(out.pos_depth[3].is_sign_negative(), s.pos_depth[3].is_sign_negative());
            let depth_rel = (out.pos_depth[3] - s.pos_depth[3]).abs() / s.pos_depth[3].abs().max(1.0);
            assert!(depth_rel <= 0.001, "depth rel err {depth_rel}");

            // Unit normal component error well below 0.0015.
            for c in 0..3 {
                assert!(
                    (out.normal_roughness[c] - s.normal_roughness[c]).abs() <= TOL,
                    "normal[{c}] {} vs {}",
                    out.normal_roughness[c],
                    s.normal_roughness[c]
                );
            }

            // Roughness & metallic unorm10 error <= 0.0005 <= 0.0015.
            assert!((out.normal_roughness[3] - s.normal_roughness[3]).abs() <= TOL);
            assert!((out.albedo_metallic[3] - s.albedo_metallic[3]).abs() <= TOL);

            // Albedo LDR abs / HDR rel error <= 0.0015 / 0.002.
            for c in 0..3 {
                let src = s.albedo_metallic[c];
                let dst = out.albedo_metallic[c];
                let err = (dst - src).abs();
                let ok = if src <= 1.0 { err <= TOL } else { err / src <= 0.002 };
                assert!(ok, "albedo[{c}] {dst} vs {src}");
            }

            // Exact 12-bit flags & u16 instance_id.
            assert_eq!(
                out.motion_flags_id[2].to_bits(),
                s.motion_flags_id[2].to_bits() & PACKED_SURFACE_FLAGS_MASK
            );
            assert_eq!(out.motion_flags_id[3], s.motion_flags_id[3]);

            // Sub-pixel / large motion vector precision.
            for c in 0..2 {
                assert!(
                    (out.motion_flags_id[c] - s.motion_flags_id[c]).abs() <= 0.0625,
                    "motion[{c}] {} vs {}",
                    out.motion_flags_id[c],
                    s.motion_flags_id[c]
                );
            }
        }
    }

    #[test]
    fn wgsl_packed_surface_codec_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let src = format!(
            "struct RaysHouseSurface {{\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n}};\n{WGSL_PACKED_RAYS_HOUSE_SURFACE}\n{WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC}\n\
             @group(0) @binding(0) var<storage, read> src: array<RaysHouseSurface>;\n\
             @group(0) @binding(1) var<storage, read_write> packed: array<PackedRaysHouseSurface>;\n\
             @group(0) @binding(2) var<storage, read_write> dst: array<RaysHouseSurface>;\n\
             @compute @workgroup_size(64, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
                 let p = rh_pack_surface(src[gid.x]);\n\
                 packed[gid.x] = p;\n\
                 let u = rh_unpack_surface(p);\n\
                 let f = rh_surface_flags(p);\n\
                 dst[gid.x] = RaysHouseSurface(u.pos_depth, u.normal_roughness, u.albedo_metallic, vec4<f32>(u.motion_flags_id.xy, bitcast<f32>(f), u.motion_flags_id.w));\n\
             }}\n"
        );
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|err| panic!("Naga parse failed:\n{}", err.emit_to_string(&src)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("WGSL packed surface codec must validate in Naga");
    }
}
