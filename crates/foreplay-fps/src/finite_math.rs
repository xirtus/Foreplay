#![forbid(unsafe_code)]
//! Shared finite-arithmetic, angle-wrapping, unconditionally stable spring integration,
//! and canonical FNV-1a hashing helpers for `foreplay-fps`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use core::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};

/// Returns `v` if finite, otherwise `fallback` (or `0.0` if `fallback` is non-finite).
#[inline]
pub(crate) fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else if fallback.is_finite() {
        fallback
    } else {
        0.0
    }
}

/// Returns `v` if finite, otherwise `fallback` (or `0.0` if `fallback` is non-finite).
#[inline]
pub(crate) fn sanitize_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else if fallback.is_finite() {
        fallback
    } else {
        0.0
    }
}

/// Sanitizes `v`, `lo`, and `hi` and clamps `v` into `[min(lo, hi), max(lo, hi)]`
/// without ever panicking on inverted or non-finite bounds.
#[inline]
pub(crate) fn safe_clamp_f32(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    let fb = if fallback.is_finite() { fallback } else { 0.0 };
    let lo_f = if lo.is_finite() { lo } else { fb };
    let hi_f = if hi.is_finite() { hi } else { fb };
    let (min_b, max_b) = if lo_f <= hi_f {
        (lo_f, hi_f)
    } else {
        (hi_f, lo_f)
    };
    let val = if v.is_finite() { v } else { fb };
    val.clamp(min_b, max_b)
}

/// Sanitizes an `f64` feel-knob value before clamping into `[lo, hi]` and narrowing to `f32`.
/// Non-finite inputs fall back to `fallback` (clamped into `[lo, hi]`).
#[inline]
pub(crate) fn sanitize_knob_f64(value: f64, lo: f32, hi: f32, fallback: f32) -> f32 {
    let (min_b, max_b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    let fb = safe_clamp_f32(fallback, min_b, max_b, min_b);
    let v = sanitize_f64(value, f64::from(fb));
    v.clamp(f64::from(min_b), f64::from(max_b)) as f32
}

/// Replaces any non-finite component of `v` with the corresponding component of `fallback`.
#[inline]
pub(crate) fn sanitize_vec2(v: Vec2, fallback: Vec2) -> Vec2 {
    Vec2::new(sanitize_f32(v.x, fallback.x), sanitize_f32(v.y, fallback.y))
}

/// Replaces any non-finite component of `v` with the corresponding component of `fallback`.
#[inline]
pub(crate) fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_f32(v.x, fallback.x),
        sanitize_f32(v.y, fallback.y),
        sanitize_f32(v.z, fallback.z),
    )
}

/// Normalizes `v` safely without overflowing on `f32::MAX` or yielding `NaN` on `±Inf`/`0`.
#[inline]
pub(crate) fn safe_normalize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if !v.is_finite() {
        return fallback;
    }
    let len_sq = v.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        let out = v / len_sq.sqrt();
        if out.is_finite() {
            return out;
        }
    }
    let max_c = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if max_c > 1e-6 && max_c.is_finite() {
        let scaled = v / max_c;
        let scaled_len_sq = scaled.length_squared();
        if scaled_len_sq > 0.0 && scaled_len_sq.is_finite() {
            let out = scaled / scaled_len_sq.sqrt();
            if out.is_finite() {
                return out;
            }
        }
    }
    fallback
}

/// Normalizes `q` safely, returning `Quat::IDENTITY` for zero or non-finite quaternions
/// and rescaling large finite components before squaring.
#[inline]
pub(crate) fn sanitize_quat(q: Quat) -> Quat {
    if !q.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = q.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv_len = 1.0 / len_sq.sqrt();
        let out = Quat::from_xyzw(q.x * inv_len, q.y * inv_len, q.z * inv_len, q.w * inv_len);
        if out.is_finite() {
            return out;
        }
    }
    let max_c = q.x.abs().max(q.y.abs()).max(q.z.abs()).max(q.w.abs());
    if max_c > 1e-6 && max_c.is_finite() {
        let sx = q.x / max_c;
        let sy = q.y / max_c;
        let sz = q.z / max_c;
        let sw = q.w / max_c;
        let slen = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
        if slen > 0.0 && slen.is_finite() {
            let out = Quat::from_xyzw(sx / slen, sy / slen, sz / slen, sw / slen);
            if out.is_finite() {
                return out;
            }
        }
    }
    Quat::IDENTITY
}

/// Clamps `dt` into `[0.0, max_dt]`, mapping non-finite (`NaN`, `±Inf`) or non-positive values to `0.0`.
#[inline]
pub(crate) fn safe_dt(dt: f32, max_dt: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    let cap = if max_dt.is_finite() && max_dt > 0.0 {
        max_dt
    } else {
        0.1
    };
    dt.min(cap)
}

/// Wraps `angle` into `[-PI, PI]` in O(1) time using `rem_euclid`.
/// Non-finite values (`NaN`, `±Inf`) map deterministically to `0.0`.
#[inline]
pub(crate) fn wrap_angle_rad(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    if (-PI..=PI).contains(&angle) {
        return angle;
    }
    let wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped.is_finite() { wrapped } else { 0.0 }
}

/// Unconditionally stable implicit-Euler step for a 1D damped harmonic oscillator:
/// `x'' = stiffness * (target - x) - damping * x'`.
///
/// Strictly energy-dissipative for all `stiffness >= 0`, `damping >= 0`, and `dt > 0`
/// (including stiff regimes such as `stiffness = 400.0, damping = 2.0, dt = 0.1`).
#[inline]
pub(crate) fn step_spring_1d(
    value: &mut f32,
    velocity: &mut f32,
    target: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
) {
    let target = sanitize_f32(target, 0.0);
    if !value.is_finite() {
        *value = target;
    }
    if !velocity.is_finite() {
        *velocity = 0.0;
    }
    let dt = safe_dt(dt, 1.0);
    if dt <= 0.0 {
        return;
    }
    let k = sanitize_f32(stiffness, 0.0).max(0.0);
    let c = sanitize_f32(damping, 0.0).max(0.0);
    let denom = 1.0 + c * dt + k * dt * dt;
    if !denom.is_finite() || denom <= 0.0 {
        *value = target;
        *velocity = 0.0;
        return;
    }
    let new_vel = (*velocity + k * dt * (target - *value)) / denom;
    let new_val = *value + new_vel * dt;
    if new_vel.is_finite() && new_val.is_finite() {
        *velocity = new_vel;
        *value = new_val;
    } else {
        *value = target;
        *velocity = 0.0;
    }
}

/// Unconditionally stable implicit-Euler step for an isotropic 2D damped harmonic spring.
#[inline]
pub(crate) fn step_spring_vec2(
    value: &mut Vec2,
    velocity: &mut Vec2,
    target: Vec2,
    stiffness: f32,
    damping: f32,
    dt: f32,
) {
    step_spring_1d(
        &mut value.x,
        &mut velocity.x,
        target.x,
        stiffness,
        damping,
        dt,
    );
    step_spring_1d(
        &mut value.y,
        &mut velocity.y,
        target.y,
        stiffness,
        damping,
        dt,
    );
}

/// Canonical `f32` bit representation: maps `-0.0 -> +0.0` and any `NaN -> 0x7fc0_0000`.
#[inline]
pub(crate) fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else if v.is_nan() {
        0x7fc0_0000
    } else {
        v.to_bits()
    }
}

/// Deterministic 64-bit FNV-1a hasher with `-0.0` and `NaN` float canonicalization.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    pub(crate) const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    pub(crate) fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    pub(crate) fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    pub(crate) fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn write_f32(&mut self, v: f32) {
        self.write_u32(canonical_f32_bits(v));
    }

    #[inline]
    pub(crate) fn write_vec2(&mut self, v: Vec2) {
        self.write_f32(v.x);
        self.write_f32(v.y);
    }

    #[inline]
    pub(crate) fn write_vec3(&mut self, v: Vec3) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
    }

    #[inline]
    pub(crate) fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wingsuit_aerial::WindShearConfig;

    #[test]
    fn o1_wrap_implicit_spring_and_aud3_wind_continuity_hold() {
        assert_eq!(wrap_angle_rad(f32::NAN), 0.0);
        assert_eq!(wrap_angle_rad(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_rad(f32::NEG_INFINITY), 0.0);
        assert!(wrap_angle_rad(1.5e9_f32).is_finite());

        // W4-FPS-G3: implicit-Euler spring must stay finite and converge at dt=0.1, k=400, c=2.
        let mut x = 1.0_f32;
        let mut v = 0.0_f32;
        for _ in 0..200 {
            step_spring_1d(&mut x, &mut v, 0.0, 400.0, 2.0, 0.1);
            assert!(x.is_finite() && v.is_finite());
        }
        assert!(x.abs() < 1e-2, "spring did not converge: x={x}");

        // AUD-3: WindShearConfig::sample must be smooth across position.z * k == PI (no gust jump).
        let wind = WindShearConfig::default();
        let k = wind.spatial_frequency.max(1e-4);
        let z_seam = PI / k;
        let (w_lo, _) = wind.sample(Vec3::new(0.0, 100.0, z_seam - 1e-3), 1.0);
        let (w_hi, _) = wind.sample(Vec3::new(0.0, 100.0, z_seam + 1e-3), 1.0);
        let jump = (w_hi - w_lo).length();
        assert!(
            w_lo.is_finite() && w_hi.is_finite() && jump < 0.05,
            "wind discontinuity across +/-PI seam: jump={jump}"
        );
        let (w_huge, i_huge) = wind.sample(Vec3::new(1e9, 100.0, -1e9), 1e9);
        assert!(w_huge.is_finite() && i_huge.is_finite());
    }
}
