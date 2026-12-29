// SPDX-License-Identifier: MPL-2.0
//! Shared deterministic finite-float sanitization, safe clamping, O(1) angle wrapping,
//! and NaN/overflow-safe vector normalization helpers (`foreplay-sim`).

use std::f32::consts::{PI, TAU};

/// Returns `value` if finite (normalizing `-0.0` to `+0.0`), otherwise returns `fallback`.
#[inline]
#[must_use]
pub(crate) fn sanitize_f32(value: f32, fallback: f32) -> f32 {
    let v = if value.is_finite() { value } else { fallback };
    if v == 0.0 { 0.0 } else { v }
}

/// Returns `value` if finite (normalizing `-0.0` to `+0.0`), otherwise returns `fallback`.
#[inline]
#[must_use]
pub(crate) fn sanitize_f64(value: f64, fallback: f64) -> f64 {
    let v = if value.is_finite() { value } else { fallback };
    if v == 0.0 { 0.0 } else { v }
}

/// Clamps `value` into `[min, max]` safely, handling non-finite values, inverted bounds,
/// and normalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub(crate) fn clamp_finite_f32(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let v = if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    };
    if v == 0.0 { 0.0 } else { v }
}

/// Clamps `value` into `[min, max]` safely, handling non-finite values, inverted bounds,
/// and normalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub(crate) fn clamp_finite_f64(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let v = if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    };
    if v == 0.0 { 0.0 } else { v }
}

/// Returns `value` when strictly finite and `> 0.0`, otherwise `fallback`.
#[inline]
#[must_use]
pub(crate) fn finite_pos_f32(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

/// Returns `value` when strictly finite and `> 0.0`, otherwise `fallback`.
#[inline]
#[must_use]
pub(crate) fn finite_pos_f64(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

/// Returns `value` when finite and `> 0.0`, otherwise `0.0`.
#[inline]
#[must_use]
pub(crate) fn finite_nonneg_f32(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Returns `value` when finite and `> 0.0`, otherwise `0.0`.
#[inline]
#[must_use]
pub(crate) fn finite_nonneg_f64(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Wraps an angle in radians into `[-PI, PI]` in O(1) using Euclidean remainder.
///
/// Maps non-finite inputs (`NaN`, `±Inf`) and `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub(crate) fn wrap_angle_rad_o1(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if !wrapped.is_finite() || wrapped == 0.0 {
        0.0
    } else {
        wrapped.clamp(-PI, PI)
    }
}

/// Returns `true` when all three vector components are finite.
#[inline]
#[must_use]
pub(crate) fn is_finite_vec3_f32(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// Sanitizes each component of a `[f32; 3]` vector against non-finite values.
#[inline]
#[must_use]
pub(crate) fn sanitize_vec3_f32(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        sanitize_f32(v[0], fallback[0]),
        sanitize_f32(v[1], fallback[1]),
        sanitize_f32(v[2], fallback[2]),
    ]
}

/// Normalizes `v` safely using `f64` squared-length accumulation so huge finite vectors
/// never overflow to `Inf`/`NaN`, returning `fallback` for non-finite or near-zero inputs.
#[inline]
#[must_use]
pub(crate) fn normalize3_safe(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !is_finite_vec3_f32(v) {
        return fallback;
    }
    let x = f64::from(v[0]);
    let y = f64::from(v[1]);
    let z = f64::from(v[2]);
    let len_sq = x * x + y * y + z * z;
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    let out = [(x * inv) as f32, (y * inv) as f32, (z * inv) as f32];
    if is_finite_vec3_f32(out) {
        out
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_angle_o1_handles_huge_and_non_finite_values() {
        assert_eq!(wrap_angle_rad_o1(f32::NAN), 0.0);
        assert_eq!(wrap_angle_rad_o1(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_rad_o1(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_rad_o1(-0.0).to_bits(), 0.0_f32.to_bits());

        let huge = wrap_angle_rad_o1(1.5e8_f32);
        assert!(huge.is_finite() && (-PI..=PI).contains(&huge));
        let neg_huge = wrap_angle_rad_o1(-1.5e8_f32);
        assert!(neg_huge.is_finite() && (-PI..=PI).contains(&neg_huge));
    }

    #[test]
    fn normalize3_safe_handles_nan_zero_and_huge_components() {
        assert_eq!(
            normalize3_safe([f32::NAN, 1.0, 0.0], [0.0, 0.0, 1.0]),
            [0.0, 0.0, 1.0]
        );
        assert_eq!(
            normalize3_safe([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0]
        );
        assert_eq!(
            normalize3_safe([1e30, 0.0, 0.0], [0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0]
        );
    }
}
