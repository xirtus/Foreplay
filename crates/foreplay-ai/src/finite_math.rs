//! Internal finite-math sanitization and deterministic FNV-1a digest helpers (`MPL-2.0`).
//!
//! Centralizes non-finite guards (`NaN` / `±Inf` / inverted clamp bounds / zero-length
//! vectors and quaternions) and canonical FNV-1a state hashing (`-0.0` -> `+0.0`,
//! canonical quiet `NaN`) across `foreplay-ai` subsystems.

use bevy_math::{Quat, Vec3};

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Upper bound applied by [`safe_dt`] so extreme finite deltas cannot overflow
/// single-precision timers (`elapsed_secs += dt`) or linear displacements (`vel * dt`).
const MAX_SAFE_DT_SECS: f32 = 86_400.0;

#[inline]
fn canonical_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canonical_zero_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Replaces non-finite `f32` values with `default` (falling back to `0.0` if `default` is
/// non-finite) and canonicalizes `-0.0` to `+0.0`.
#[inline]
pub(crate) fn sanitize_f32(value: f32, default: f32) -> f32 {
    if value.is_finite() {
        canonical_zero_f32(value)
    } else if default.is_finite() {
        canonical_zero_f32(default)
    } else {
        0.0
    }
}

/// Replaces non-finite `f64` values with `default` (falling back to `0.0` if `default` is
/// non-finite) and canonicalizes `-0.0` to `+0.0`.
#[inline]
pub(crate) fn sanitize_f64(value: f64, default: f64) -> f64 {
    if value.is_finite() {
        canonical_zero_f64(value)
    } else if default.is_finite() {
        canonical_zero_f64(default)
    } else {
        0.0
    }
}

/// Sanitizes `(min, max)` bounds into finite ordered `(lo, hi)` with `lo <= hi`.
#[inline]
fn sanitize_bounds_f32(min: f32, max: f32) -> (f32, f32) {
    let min_norm = if min.is_finite() {
        Some(min)
    } else if min.is_infinite() && min.is_sign_negative() {
        Some(-f32::MAX)
    } else {
        None
    };
    let max_norm = if max.is_finite() {
        Some(max)
    } else if max.is_infinite() && max.is_sign_positive() {
        Some(f32::MAX)
    } else {
        None
    };
    let (lo, hi) = match (min_norm, max_norm) {
        (Some(a), Some(b)) => {
            if a <= b {
                (a, b)
            } else {
                (b, a)
            }
        }
        (Some(a), None) => (a, a.max(0.0)),
        (None, Some(b)) => (b.min(0.0), b),
        (None, None) => (0.0, 0.0),
    };
    (canonical_zero_f32(lo), canonical_zero_f32(hi))
}

/// Sanitizes `(min, max)` bounds into finite ordered `(lo, hi)` with `lo <= hi`.
#[inline]
pub(crate) fn sanitize_bounds_f64(min: f64, max: f64) -> (f64, f64) {
    let min_norm = if min.is_finite() {
        Some(min)
    } else if min.is_infinite() && min.is_sign_negative() {
        Some(-f64::MAX)
    } else {
        None
    };
    let max_norm = if max.is_finite() {
        Some(max)
    } else if max.is_infinite() && max.is_sign_positive() {
        Some(f64::MAX)
    } else {
        None
    };
    let (lo, hi) = match (min_norm, max_norm) {
        (Some(a), Some(b)) => {
            if a <= b {
                (a, b)
            } else {
                (b, a)
            }
        }
        (Some(a), None) => (a, a.max(0.0)),
        (None, Some(b)) => (b.min(0.0), b),
        (None, None) => (0.0, 0.0),
    };
    (canonical_zero_f64(lo), canonical_zero_f64(hi))
}

/// Clamps `value` into sanitized finite bounds `[min, max]` without ever panicking on
/// inverted or `NaN` bounds.
#[inline]
pub(crate) fn safe_clamp_f32(value: f32, min: f32, max: f32) -> f32 {
    let (lo, hi) = sanitize_bounds_f32(min, max);
    let clamped = if value.is_finite() {
        value.clamp(lo, hi)
    } else if value.is_infinite() && value.is_sign_positive() {
        hi
    } else if value.is_infinite() && value.is_sign_negative() {
        lo
    } else {
        0.0_f32.clamp(lo, hi)
    };
    canonical_zero_f32(clamped)
}

/// Clamps `value` into sanitized finite bounds `[min, max]` without ever panicking on
/// inverted or `NaN` bounds.
#[inline]
pub(crate) fn safe_clamp_f64(value: f64, min: f64, max: f64) -> f64 {
    let (lo, hi) = sanitize_bounds_f64(min, max);
    let clamped = if value.is_finite() {
        value.clamp(lo, hi)
    } else if value.is_infinite() && value.is_sign_positive() {
        hi
    } else if value.is_infinite() && value.is_sign_negative() {
        lo
    } else {
        0.0_f64.clamp(lo, hi)
    };
    canonical_zero_f64(clamped)
}

/// Returns `v` with `-0.0` canonicalized when all components are finite, or `default`
/// (falling back to `Vec3::ZERO` if `default` is non-finite).
#[inline]
pub(crate) fn sanitize_vec3(v: Vec3, default: Vec3) -> Vec3 {
    let src = if v.is_finite() {
        v
    } else if default.is_finite() {
        default
    } else {
        Vec3::ZERO
    };
    Vec3::new(
        canonical_zero_f32(src.x),
        canonical_zero_f32(src.y),
        canonical_zero_f32(src.z),
    )
}

/// Safely normalizes a `Vec3` without producing `NaN` on zero, non-finite, or
/// squared-length-overflowing inputs, returning `default` when degenerate.
#[inline]
pub(crate) fn sanitize_unit_vec3(v: Vec3, default: Vec3) -> Vec3 {
    let fallback = if default.is_finite() {
        default
    } else {
        Vec3::NEG_Z
    };
    if !v.is_finite() {
        return fallback;
    }
    let len_sq = v.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        let n = v.normalize();
        if n.is_finite() {
            return n;
        }
    }
    let max_abs = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if !max_abs.is_finite() || max_abs <= 1e-18 {
        return fallback;
    }
    let scaled = Vec3::new(v.x / max_abs, v.y / max_abs, v.z / max_abs);
    let n = scaled.normalize();
    if n.is_finite() { n } else { fallback }
}

/// Sanitizes and normalizes a [`Quat`], substituting [`Quat::IDENTITY`] for any zero,
/// sub-epsilon, or non-finite quaternion without panicking.
#[inline]
pub(crate) fn sanitize_quat(q: Quat) -> Quat {
    if !q.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        let n = q.normalize();
        if n.is_finite() {
            return n;
        }
    }
    let max_abs = q.x.abs().max(q.y.abs()).max(q.z.abs()).max(q.w.abs());
    if !max_abs.is_finite() || max_abs <= 1e-18 {
        return Quat::IDENTITY;
    }
    let scaled = Quat::from_xyzw(q.x / max_abs, q.y / max_abs, q.z / max_abs, q.w / max_abs);
    let n = scaled.normalize();
    if n.is_finite() { n } else { Quat::IDENTITY }
}

/// Sanitizes a simulation timestep `dt` into `[0.0, MAX_SAFE_DT_SECS]`, mapping
/// non-finite and non-positive values to `0.0`.
#[inline]
pub(crate) fn safe_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 {
        dt.min(MAX_SAFE_DT_SECS)
    } else {
        0.0
    }
}

/// Initializes a canonical 64-bit FNV-1a digest state.
#[inline]
pub(crate) const fn fnv1a_init() -> u64 {
    FNV1A_OFFSET_BASIS
}

#[inline]
fn mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
pub(crate) fn mix_u8(hash: u64, value: u8) -> u64 {
    mix_bytes(hash, &[value])
}

#[inline]
pub(crate) fn mix_bool(hash: u64, value: bool) -> u64 {
    mix_u8(hash, u8::from(value))
}

#[inline]
pub(crate) fn mix_u16(hash: u64, value: u16) -> u64 {
    mix_bytes(hash, &value.to_le_bytes())
}

#[inline]
pub(crate) fn mix_u32(hash: u64, value: u32) -> u64 {
    mix_bytes(hash, &value.to_le_bytes())
}

#[inline]
pub(crate) fn mix_i32(hash: u64, value: i32) -> u64 {
    mix_bytes(hash, &value.to_le_bytes())
}

#[inline]
pub(crate) fn mix_u64(hash: u64, value: u64) -> u64 {
    mix_bytes(hash, &value.to_le_bytes())
}

#[inline]
pub(crate) fn mix_i64(hash: u64, value: i64) -> u64 {
    mix_bytes(hash, &value.to_le_bytes())
}

#[inline]
pub(crate) fn mix_usize(hash: u64, value: usize) -> u64 {
    mix_u64(hash, value as u64)
}

#[inline]
pub(crate) fn canonical_f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        0x7fc0_0000
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

#[inline]
pub(crate) fn canonical_f64_bits(value: f64) -> u64 {
    if value.is_nan() {
        0x7ff8_0000_0000_0000
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

#[inline]
pub(crate) fn mix_f32(hash: u64, value: f32) -> u64 {
    mix_bytes(hash, &canonical_f32_bits(value).to_le_bytes())
}

#[inline]
pub(crate) fn mix_f64(hash: u64, value: f64) -> u64 {
    mix_bytes(hash, &canonical_f64_bits(value).to_le_bytes())
}

#[inline]
pub(crate) fn mix_str(hash: u64, s: &str) -> u64 {
    let h = mix_u64(hash, s.len() as u64);
    mix_bytes(h, s.as_bytes())
}

#[inline]
pub(crate) fn mix_vec3(hash: u64, v: Vec3) -> u64 {
    let h = mix_f32(hash, v.x);
    let h = mix_f32(h, v.y);
    mix_f32(h, v.z)
}

#[inline]
pub(crate) fn mix_quat(hash: u64, q: Quat) -> u64 {
    let h = mix_f32(hash, q.x);
    let h = mix_f32(h, q.y);
    let h = mix_f32(h, q.z);
    mix_f32(h, q.w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_math_and_fnv1a_invariants_hold() {
        assert_eq!(sanitize_f32(f32::NAN, 1.5), 1.5);
        assert_eq!(sanitize_f32(f32::INFINITY, f32::NAN), 0.0);
        assert_eq!(sanitize_f32(-0.0, 1.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(safe_clamp_f32(f32::NAN, 10.0, 2.0), 2.0);
        assert_eq!(safe_clamp_f64(f64::INFINITY, 10.0, 2.0), 10.0);
        assert_eq!(
            sanitize_quat(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
            Quat::IDENTITY
        );
        assert_eq!(
            sanitize_quat(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0)),
            Quat::IDENTITY
        );
        assert_eq!(safe_dt(f32::INFINITY), 0.0);
        assert_eq!(safe_dt(f32::NAN), 0.0);
        assert_eq!(canonical_f32_bits(-0.0), canonical_f32_bits(0.0));
        assert_eq!(canonical_f32_bits(f32::NAN), canonical_f32_bits(-f32::NAN));
    }
}
