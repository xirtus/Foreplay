// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Packed `16 B/bone` dual-bone transform encoding (`DualBone16`) — **50% smaller**
//! than `32 B` `DualBone` (`flesh_gpu.rs`) with zero extra crate dependencies.
//!
//! Layout (`#[repr(C)]`, 16 bytes, zero padding) — promoted `snorm16q_rel` format:
//! - `quat_snorm16: [i16; 4]` (8 B) — canonicalized unit quaternion (`largest >= 0`), each
//!   component quantized as 16-bit signed normalized (`1/32767 ≈ 3.05e-5` step, `45×` finer
//!   component quantization than 10-bit smallest-3 and `31×` lower skin error in M5 benchmarks).
//! - `t_xyz: [u16; 3]` (6 B) — translation in one of two modes:
//!   - **Raw IEEE-754 `f16` mode** (`mode == DUAL16_MODE_RAW_F16`): `(tx, ty, tz)` as
//!     half-precision floats. Works at any world range up to `65504 m`, with `~1.95 mm`
//!     quantization step at `2..4 m`.
//!   - **Root-relative `snorm16x3` mode** (`mode == DUAL16_MODE_REL_SNORM16`):
//!     `t - root_t` encoded as 16-bit signed normalized integers over
//!     `[-REL_SNORM16_RANGE_M, +REL_SNORM16_RANGE_M]` (`[-4.0, +4.0]` m -> **`0.122 mm`**
//!     step, **`16×` sharper** than raw `f16` at `2..4 m`!). Requires one `[f32; 3]`
//!     `root_t` per person (`12 B/person`).
//! - `mode: u16` (2 B) — mode tag (`DUAL16_MODE_RAW_F16` or `DUAL16_MODE_REL_SNORM16`).
//!
//! Works with and without `--features gpu` (zero `half` crate dependency).

use foreplay_anatomy::pose::Affine;

/// Encoding mode: `t_xyz` stores raw IEEE-754 `f16` world translation.
pub const DUAL16_MODE_RAW_F16: u16 = 0;
/// Encoding mode: `t_xyz` stores root-relative `snorm16x3` over
/// `[-REL_SNORM16_RANGE_M, +REL_SNORM16_RANGE_M]`.
pub const DUAL16_MODE_REL_SNORM16: u16 = 1;
/// Half-range (metres) for root-relative `snorm16x3` translation encoding (`0.122 mm` step).
pub const REL_SNORM16_RANGE_M: f32 = 4.0;

const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const SM3_MAX: f32 = 511.0;
const SNORM16_MAX: f32 = 32767.0;

/// Packed `16 B/bone` rigid transform (`snorm16x4` unit quaternion + `f16` or root-relative `snorm16x3` translation).
#[repr(C)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DualBone16 {
    /// Canonicalized unit quaternion (`largest >= 0`) as 4 × `snorm16` (`1/32767` step).
    pub quat_snorm16: [i16; 4],
    /// Translation `(tx, ty, tz)` as raw IEEE-754 `f16` bits or root-relative `snorm16` bits.
    pub t_xyz: [u16; 3],
    /// Encoding mode tag (`DUAL16_MODE_RAW_F16` or `DUAL16_MODE_REL_SNORM16`), aligning to 16 B.
    pub mode: u16,
}

const _: () = assert!(size_of::<DualBone16>() == 16);

/// Pure-Rust IEEE-754 `f32 -> f16` conversion (round-to-nearest-even, clamps inf/NaN safely).
#[inline]
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let clamped = if x.is_nan() { 0.0 } else { x.clamp(-65504.0, 65504.0) };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        return sign | (((m + half + ((m >> shift) & 1) - 1) >> shift) as u16);
    }
    let rem = mant & 0x1fff;
    let mut h_mant = (mant >> 13) as u16;
    let mut h_exp = new_exp as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

/// Pure-Rust IEEE-754 `f16 -> f32` conversion (exact for normals, subnormals, zeros, infs, NaNs).
#[inline]
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_bits = if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        };
        return f32::from_bits(f_bits);
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn pack_snorm10(v: f32) -> u32 {
    let s = ((v / INV_SQRT2).clamp(-1.0, 1.0) * SM3_MAX).round() as i32;
    (s.clamp(-511, 511) as u32) & 0x3ff
}

#[inline]
fn unpack_snorm10(bits: u32) -> f32 {
    let s = ((bits & 0x3ff) << 22) as i32 >> 22;
    (s as f32 / SM3_MAX).clamp(-1.0, 1.0) * INV_SQRT2
}

#[inline]
fn pack_snorm16_range(v: f32, half_range: f32) -> u16 {
    let q = ((v / half_range).clamp(-1.0, 1.0) * SNORM16_MAX).round() as i32;
    q.clamp(-32767, 32767) as i16 as u16
}

#[inline]
fn unpack_snorm16_range(bits: u16, half_range: f32) -> f32 {
    let s = bits as i16;
    (f32::from(s) / SNORM16_MAX).clamp(-1.0, 1.0) * half_range
}

/// Encodes a unit quaternion `[x, y, z, w]` using smallest-3 compression (`2`-bit index + `3 × 10`-bit snorm).
#[inline]
#[must_use]
pub fn pack_quat_sm3(q: [f32; 4]) -> u32 {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-12 {
        return 3u32 << 30; // identity [0, 0, 0, 1]
    }
    let inv_n = n2.sqrt().recip();
    let mut u = [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n];
    let mut largest = 0usize;
    let mut best = u[0].abs();
    for i in 1..4 {
        let a = u[i].abs();
        if a > best {
            best = a;
            largest = i;
        }
    }
    if u[largest] < 0.0 {
        for c in &mut u {
            *c = -*c;
        }
    }
    let [i0, i1, i2] = match largest {
        0 => [1, 2, 3],
        1 => [0, 2, 3],
        2 => [0, 1, 3],
        _ => [0, 1, 2],
    };
    pack_snorm10(u[i0])
        | (pack_snorm10(u[i1]) << 10)
        | (pack_snorm10(u[i2]) << 20)
        | ((largest as u32) << 30)
}

/// Decodes a smallest-3 packed quaternion into a unit `[x, y, z, w]` with `q[largest] >= 0`.
#[inline]
#[must_use]
pub fn unpack_quat_sm3(packed: u32) -> [f32; 4] {
    let largest = (packed >> 30) & 0x3;
    let v0 = unpack_snorm10(packed);
    let v1 = unpack_snorm10(packed >> 10);
    let v2 = unpack_snorm10(packed >> 20);
    let w_largest = (1.0 - (v0 * v0 + v1 * v1 + v2 * v2)).max(0.0).sqrt();
    let q = match largest {
        0 => [w_largest, v0, v1, v2],
        1 => [v0, w_largest, v1, v2],
        2 => [v0, v1, w_largest, v2],
        _ => [v0, v1, v2, w_largest],
    };
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        let inv_n = n2.sqrt().recip();
        [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Encodes a unit quaternion `[x, y, z, w]` as canonicalized `snorm16x4` (`largest >= 0`).
#[inline]
#[must_use]
pub fn pack_quat_snorm16(q: [f32; 4]) -> [i16; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-12 {
        return [0, 0, 0, 32767]; // identity [0, 0, 0, 1]
    }
    let inv_n = n2.sqrt().recip();
    let mut u = [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n];
    let mut largest = 0usize;
    let mut best = u[0].abs();
    for i in 1..4 {
        let a = u[i].abs();
        if a > best {
            best = a;
            largest = i;
        }
    }
    if u[largest] < 0.0 {
        for c in &mut u {
            *c = -*c;
        }
    }
    u.map(|v| (v.clamp(-1.0, 1.0) * SNORM16_MAX).round().clamp(-32767.0, 32767.0) as i16)
}

/// Decodes a `snorm16x4` packed quaternion into a unit `[x, y, z, w]`.
#[inline]
#[must_use]
pub fn unpack_quat_snorm16(q: [i16; 4]) -> [f32; 4] {
    let f = q.map(|v| (f32::from(v) / SNORM16_MAX).clamp(-1.0, 1.0));
    let n2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
    if n2 > 1e-12 {
        let inv_n = n2.sqrt().recip();
        [f[0] * inv_n, f[1] * inv_n, f[2] * inv_n, f[3] * inv_n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Extracts `(unit_quat, translation)` from a rigid `Affine`, returning identity on
/// zero, degenerate, or non-finite inputs (matches `flesh_gpu.rs::affine_to_dual`).
#[inline]
fn affine_to_qt(m: &Affine, fallback_t: [f32; 3]) -> ([f32; 4], [f32; 3]) {
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return ([0.0, 0.0, 0.0, 1.0], fallback_t);
    }
    let row_l2 = |r: usize| m[r][0] * m[r][0] + m[r][1] * m[r][1] + m[r][2] * m[r][2];
    if row_l2(0) < 0.25 || row_l2(1) < 0.25 || row_l2(2) < 0.25 {
        return ([0.0, 0.0, 0.0, 1.0], fallback_t);
    }
    let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
    let q = if a + b + c > 0.0 {
        [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
    } else if a >= b && a >= c {
        [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
    } else if b >= c {
        [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
    } else {
        [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
    };
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-12 {
        return ([0.0, 0.0, 0.0, 1.0], fallback_t);
    }
    let inv_n = n2.sqrt().recip();
    (
        [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n],
        [m[0][3], m[1][3], m[2][3]],
    )
}

/// Packs a rigid `Affine` into a `16 B` `DualBone16` using raw IEEE-754 `f16` world translation.
#[inline]
#[must_use]
pub fn pack_affine_16(m: &Affine) -> DualBone16 {
    let (q, t) = affine_to_qt(m, [0.0; 3]);
    DualBone16 {
        quat_snorm16: pack_quat_snorm16(q),
        t_xyz: [f32_to_f16(t[0]), f32_to_f16(t[1]), f32_to_f16(t[2])],
        mode: DUAL16_MODE_RAW_F16,
    }
}

/// Packs a rigid `Affine` into a `16 B` `DualBone16` using root-relative `snorm16x3`
/// translation over `[-REL_SNORM16_RANGE_M, +REL_SNORM16_RANGE_M]` (`0.122 mm` step).
///
/// On zero/degenerate/`NaN` matrices, returns identity rotation at `root_t` (zero local offset).
#[inline]
#[must_use]
pub fn pack_affine_16_rel(m: &Affine, root_t: [f32; 3]) -> DualBone16 {
    let (q, t) = affine_to_qt(m, root_t);
    let rel = [t[0] - root_t[0], t[1] - root_t[1], t[2] - root_t[2]];
    DualBone16 {
        quat_snorm16: pack_quat_snorm16(q),
        t_xyz: [
            pack_snorm16_range(rel[0], REL_SNORM16_RANGE_M),
            pack_snorm16_range(rel[1], REL_SNORM16_RANGE_M),
            pack_snorm16_range(rel[2], REL_SNORM16_RANGE_M),
        ],
        mode: DUAL16_MODE_REL_SNORM16,
    }
}

/// Unpacks a `DualBone16` into `(unit_quat, translation)`.
/// For `DUAL16_MODE_REL_SNORM16`, pass the person's `root_t` via [`unpack_affine_16_rel`];
/// this function uses `root_t = [0.0; 3]`.
#[inline]
#[must_use]
pub fn unpack_affine_16(d: DualBone16) -> ([f32; 4], [f32; 3]) {
    unpack_affine_16_rel(d, [0.0; 3])
}

/// Unpacks a `DualBone16` into `(unit_quat, world_translation)`, adding `root_t` when
/// `d.mode == DUAL16_MODE_REL_SNORM16`.
#[inline]
#[must_use]
pub fn unpack_affine_16_rel(d: DualBone16, root_t: [f32; 3]) -> ([f32; 4], [f32; 3]) {
    let q = unpack_quat_snorm16(d.quat_snorm16);
    let t = if d.mode == DUAL16_MODE_REL_SNORM16 {
        [
            root_t[0] + unpack_snorm16_range(d.t_xyz[0], REL_SNORM16_RANGE_M),
            root_t[1] + unpack_snorm16_range(d.t_xyz[1], REL_SNORM16_RANGE_M),
            root_t[2] + unpack_snorm16_range(d.t_xyz[2], REL_SNORM16_RANGE_M),
        ]
    } else {
        [
            f16_to_f32(d.t_xyz[0]),
            f16_to_f32(d.t_xyz[1]),
            f16_to_f32(d.t_xyz[2]),
        ]
    };
    (q, t)
}

/// Exact WGSL-equivalent unpacker returning the `(real, dual)` dual quaternion pair
/// matching `shaders/flesh_resident.wgsl::DualBone`.
#[inline]
#[must_use]
pub fn unpack_dual16_wgsl_equivalent(d: DualBone16, root_t: [f32; 3]) -> ([f32; 4], [f32; 4]) {
    let (r, t) = unpack_affine_16_rel(d, root_t);
    let [x, y, z, w] = r;
    let h = [0.5 * t[0], 0.5 * t[1], 0.5 * t[2]];
    let dual = [
        h[0] * w + h[1] * z - h[2] * y,
        -h[0] * z + h[1] * w + h[2] * x,
        h[0] * y - h[1] * x + h[2] * w,
        -(h[0] * x + h[1] * y + h[2] * z),
    ];
    (r, dual)
}

/// Packs a slice of bone `Affine` matrices into `DualBone16` (raw IEEE-754 `f16` mode).
///
/// # Panics
/// Panics if `out.len() != mats.len()`.
pub fn pack_dual16_slice(mats: &[Affine], out: &mut [DualBone16]) {
    assert_eq!(mats.len(), out.len(), "pack_dual16_slice length mismatch");
    for (dst, m) in out.iter_mut().zip(mats) {
        *dst = pack_affine_16(m);
    }
}

/// Packs a slice of bone `Affine` matrices into `DualBone16` (root-relative `snorm16x3` mode).
///
/// # Panics
/// Panics if `out.len() != mats.len()`.
pub fn pack_dual16_rel_slice(mats: &[Affine], root_t: [f32; 3], out: &mut [DualBone16]) {
    assert_eq!(mats.len(), out.len(), "pack_dual16_rel_slice length mismatch");
    for (dst, m) in out.iter_mut().zip(mats) {
        *dst = pack_affine_16_rel(m, root_t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot_t(axis: [f32; 3], angle: f32, t: [f32; 3]) -> Affine {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let [x, y, z] = [axis[0] / len, axis[1] / len, axis[2] / len];
        let (s, c) = angle.sin_cos();
        let oc = 1.0 - c;
        [
            [oc * x * x + c, oc * x * y - z * s, oc * z * x + y * s, t[0]],
            [oc * x * y + z * s, oc * y * y + c, oc * y * z - x * s, t[1]],
            [oc * z * x - y * s, oc * y * z + x * s, oc * z * z + c, t[2]],
        ]
    }

    fn quat_angle_err(a: [f32; 4], b: [f32; 4]) -> f32 {
        // Compute angle via f64 atan2(|v|, |w|) of b * conj(a) to avoid f32 acos cancellation near 1.0.
        let (ax, ay, az, aw) = (f64::from(a[0]), f64::from(a[1]), f64::from(a[2]), f64::from(a[3]));
        let (bx, by, bz, bw) = (f64::from(b[0]), f64::from(b[1]), f64::from(b[2]), f64::from(b[3]));
        let w = (ax * bx + ay * by + az * bz + aw * bw).abs();
        let x = bw * -ax + bx * aw + by * -az - bz * -ay;
        let y = bw * -ay - bx * -az + by * aw + bz * -ax;
        let z = bw * -az + bx * -ay - by * -ax + bz * aw;
        let v = (x * x + y * y + z * z).sqrt();
        (2.0 * v.atan2(w)) as f32
    }

    #[test]
    fn f16_roundtrip_special_and_normal() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 0.25, 65504.0, -65504.0, 1.0 / 1024.0, 6.1035156e-5] {
            let dec = f16_to_f32(f32_to_f16(v));
            assert!((dec - v).abs() <= 1e-3, "v={v} dec={dec}");
        }
        assert_eq!(f16_to_f32(f32_to_f16(f32::NAN)), 0.0);
        assert_eq!(f16_to_f32(f32_to_f16(1e9)), 65504.0);
        assert_eq!(f16_to_f32(f32_to_f16(-1e9)), -65504.0);
    }

    #[test]
    fn zero_and_nan_guards_emit_identity() {
        let zero = [[0.0; 4]; 3];
        let (q0, t0) = unpack_affine_16(pack_affine_16(&zero));
        assert_eq!(q0, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(t0, [0.0, 0.0, 0.0]);

        let mut nan_m = rot_t([0.0, 1.0, 0.0], 0.5, [1.0, 2.0, 3.0]);
        nan_m[1][2] = f32::NAN;
        let (qn, tn) = unpack_affine_16(pack_affine_16(&nan_m));
        assert_eq!(qn, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(tn, [0.0, 0.0, 0.0]);

        let root_t = [100.0, 0.5, -25.0];
        let (qr, tr) = unpack_affine_16_rel(pack_affine_16_rel(&nan_m, root_t), root_t);
        assert_eq!(qr, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(tr, root_t);
    }

    #[test]
    fn smallest3_hemisphere_sign_flip() {
        let q_pos = [0.2_f32, -0.4, 0.3, 0.84261495];
        let q_neg = q_pos.map(|v| -v);
        assert_eq!(pack_quat_sm3(q_pos), pack_quat_sm3(q_neg));

        for idx in 0..4 {
            let mut q = [0.15_f32, -0.25, 0.2, 0.1];
            q[idx] = -0.9;
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            let q = q.map(|v| v / n);
            let dec = unpack_quat_sm3(pack_quat_sm3(q));
            assert!(dec[idx] >= 0.0, "largest component {idx} must be >= 0");
            assert!(quat_angle_err(q, dec) < 0.004, "idx={idx} err={}", quat_angle_err(q, dec));
        }
    }

    #[test]
    fn rigid_transforms_roundtrip_sub_half_mm() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let root_t = [12.0, 0.95, 103.5];
        let mut max_t_err_mm = 0.0_f32;
        let mut max_ang_err = 0.0_f32;
        for _ in 0..200 {
            let axis = [next() * 2.0 - 1.0 + 0.01, next() * 2.0 - 1.0, next() * 2.0 - 1.0];
            let angle = (next() * 2.0 - 1.0) * std::f32::consts::PI;
            let t = [
                root_t[0] + (next() * 2.0 - 1.0) * 1.8,
                root_t[1] + (next() * 2.0 - 1.0) * 1.8,
                root_t[2] + (next() * 2.0 - 1.0) * 1.8,
            ];
            let m = rot_t(axis, angle, t);
            let (q_ref, t_ref) = affine_to_qt(&m, root_t);
            let p = pack_affine_16_rel(&m, root_t);
            let (q_got, t_got) = unpack_affine_16_rel(p, root_t);
            let terr = ((t_ref[0] - t_got[0]).powi(2)
                + (t_ref[1] - t_got[1]).powi(2)
                + (t_ref[2] - t_got[2]).powi(2))
            .sqrt()
                * 1000.0;
            max_t_err_mm = max_t_err_mm.max(terr);
            max_ang_err = max_ang_err.max(quat_angle_err(q_ref, q_got));

            // Confirm WGSL-equivalent dual matches (q, t).
            let (r, d) = unpack_dual16_wgsl_equivalent(p, root_t);
            assert_eq!(r, q_got);
            let dec_t = [
                2.0 * (r[3] * d[0] - d[3] * r[0] + r[1] * d[2] - r[2] * d[1]),
                2.0 * (r[3] * d[1] - d[3] * r[1] + r[2] * d[0] - r[0] * d[2]),
                2.0 * (r[3] * d[2] - d[3] * r[2] + r[0] * d[1] - r[1] * d[0]),
            ];
            for k in 0..3 {
                assert!((dec_t[k] - t_got[k]).abs() < 1e-4, "dual translation mismatch");
            }
        }
        assert!(max_t_err_mm < 0.5, "max_t_err_mm={max_t_err_mm}");
        assert!(max_ang_err < 2e-4, "max_ang_err={max_ang_err}");
    }

    #[test]
    fn snorm16_hemisphere_sign_flip() {
        let q_pos = [0.2_f32, -0.4, 0.3, 0.84261495];
        let q_neg = q_pos.map(|v| -v);
        assert_eq!(pack_quat_snorm16(q_pos), pack_quat_snorm16(q_neg));

        for idx in 0..4 {
            let mut q = [0.15_f32, -0.25, 0.2, 0.1];
            q[idx] = -0.9;
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            let q = q.map(|v| v / n);
            let dec = unpack_quat_snorm16(pack_quat_snorm16(q));
            assert!(dec[idx] >= 0.0, "largest component {idx} must be >= 0");
            assert!(quat_angle_err(q, dec) < 2e-4, "idx={idx} err={}", quat_angle_err(q, dec));
        }
        assert_eq!(unpack_quat_snorm16([0, 0, 0, 0]), [0.0, 0.0, 0.0, 1.0]);
    }
}
