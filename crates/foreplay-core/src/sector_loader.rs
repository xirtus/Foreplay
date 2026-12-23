// SPDX-License-Identifier: MPL-2.0
//! Cross-ISA Deterministic `Q47.16` Fixed-Point Math & Priority Spiral Sector Streaming (`foreplay-core::sector_loader`).
//!
//! Combines two net-new architectural patterns harvested from our P2 comparative study:
//! 1. **[`FixedQ47_16`] & [`FixedVec3`] (`renew`-inspired):**
//!    64-bit `Q47.16` fixed-point scalar and 3D vector arithmetic (`i64` with `i128` widening,
//!    symmetric round-to-nearest ties away from zero, and exact `u128::isqrt` norms).
//!    Provides `±1.4 × 10¹⁴` representable range and `±1.2 × 10⁷` squarable physics range at
//!    `2⁻¹⁶` resolution with zero IEEE-754 floating-point instructions in simulation paths.
//! 2. **[`SpiralSectorStreamer`] (`Veloren`-inspired):**
//!    Deterministic multi-observer 2D `(cx, cz)` world chunk priority streamer using rectangular
//!    spiral discovery, exact Euclidean + view-cone forward-biased priority scoring, an explicit
//!    async-job lifecycle (`Unloaded -> Queued -> Generating -> Ready -> Evicting`), instant
//!    cancellation when observers teleport away before generation starts, cooperative in-flight
//!    abort predicates, and a per-tick GPU upload cap.

use bevy_ecs::prelude::Resource;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::{Add, Mul, Neg, Sub};

// ============================================================================
// 1. Q47.16 Cross-ISA Deterministic Fixed-Point Scalar & Vec3
// ============================================================================

/// Number of fractional bits in [`FixedQ47_16`].
pub const Q47_16_FRAC_BITS: u32 = 16;

/// Raw integer representation of `1.0` in `Q47.16` (`2¹⁶ = 65536`).
pub const Q47_16_ONE_RAW: i64 = 1_i64 << Q47_16_FRAC_BITS;

/// `2⁶³` exact in IEEE-754 `f64`, used as the strict exclusive upper bound for `i64` conversion.
const F64_TWO_POW_63: f64 = 9_223_372_036_854_775_808.0_f64;

/// Shift a `Q95.32` `i128` product down to `Q47.16`, rounding to nearest with ties away from zero.
#[inline]
const fn round_shift_q16(product: i128) -> i128 {
    let half = 1_i128 << (Q47_16_FRAC_BITS - 1);
    if product >= 0 {
        (product + half) >> Q47_16_FRAC_BITS
    } else {
        // Symmetric rounding on magnitude prevents directional bias under negation.
        -((-product + half) >> Q47_16_FRAC_BITS)
    }
}

/// Divide two `i128` integers, rounding to nearest with ties away from zero.
#[inline]
const fn round_div_i128(numerator: i128, denominator: i128) -> i128 {
    let negative = (numerator < 0) != (denominator < 0);
    let num = numerator.unsigned_abs();
    let den = denominator.unsigned_abs();
    let quotient = num / den;
    let remainder = num % den;
    // Compare 2 * remainder >= den in u128 without overflow using subtraction/comparison.
    let round_up = remainder >= (den - remainder);
    let mag = if round_up { quotient + 1 } else { quotient };
    // `mag` is <= i128::MAX + 1 only for `i128::MIN / -1`, which never occurs for shifted i64s.
    let mag_i128 = mag as i128;
    if negative { -mag_i128 } else { mag_i128 }
}

/// Saturate an `i128` value into `i64`.
#[inline]
const fn saturate_i128_to_i64(value: i128) -> i64 {
    if value > i64::MAX as i128 {
        i64::MAX
    } else if value < i64::MIN as i128 {
        i64::MIN
    } else {
        value as i64
    }
}

/// Deterministic `Q47.16` signed fixed-point scalar backed by an `i64`.
///
/// Resolution is `2⁻¹⁶ ≈ 1.526 × 10⁻⁵`; representable range is `[-2⁴⁷, 2⁴⁷ - 2⁻¹⁶]`.
/// All arithmetic in simulation paths operates exclusively on `i64`/`i128`/`u128` integers,
/// guaranteeing bit-identical results across x86_64, ARM64, WASM, and RISC-V.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct FixedQ47_16(i64);

impl FixedQ47_16 {
    /// Zero (`0.0`).
    pub const ZERO: Self = Self(0);
    /// One (`1.0`).
    pub const ONE: Self = Self(Q47_16_ONE_RAW);
    /// Negative one (`-1.0`).
    pub const MINUS_ONE: Self = Self(-Q47_16_ONE_RAW);
    /// Smallest positive step (`2⁻¹⁶`).
    pub const EPSILON: Self = Self(1);
    /// Minimum representable value.
    pub const MIN: Self = Self(i64::MIN);
    /// Maximum representable value.
    pub const MAX: Self = Self(i64::MAX);

    /// Wraps a raw `Q47.16` bit pattern.
    #[must_use]
    pub const fn from_bits(raw: i64) -> Self {
        Self(raw)
    }

    /// Returns the underlying raw `Q47.16` `i64` representation.
    #[must_use]
    pub const fn to_bits(self) -> i64 {
        self.0
    }

    /// Converts an `i32` integer losslessly into `Q47.16`.
    #[must_use]
    pub const fn from_int(value: i32) -> Self {
        Self((value as i64) << Q47_16_FRAC_BITS)
    }

    /// Constructs a `Q47.16` rational `numerator / denominator` with symmetric rounding,
    /// returning `None` if `denominator == 0`.
    #[must_use]
    pub const fn from_ratio(numerator: i32, denominator: i32) -> Option<Self> {
        if denominator == 0 {
            return None;
        }
        let scaled = (numerator as i128) << Q47_16_FRAC_BITS;
        let rounded = round_div_i128(scaled, denominator as i128);
        if rounded > i64::MAX as i128 || rounded < i64::MIN as i128 {
            None
        } else {
            Some(Self(rounded as i64))
        }
    }

    /// Converts an `f64` boundary value to `Q47.16`, returning `None` for `NaN`, `±Inf`,
    /// or values outside `Q47.16` representable bounds.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let scaled = (value * (Q47_16_ONE_RAW as f64)).round();
        if scaled < (i64::MIN as f64) || scaled >= F64_TWO_POW_63 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        Some(Self(scaled as i64))
    }

    /// Converts an `f64` boundary value to `Q47.16`, saturating out-of-range values
    /// (`NaN` maps to [`Self::ZERO`]).
    #[must_use]
    pub fn from_f64_saturating(value: f64) -> Self {
        if value.is_nan() {
            return Self::ZERO;
        }
        if value.is_infinite() {
            return if value.is_sign_positive() {
                Self::MAX
            } else {
                Self::MIN
            };
        }
        let scaled = (value * (Q47_16_ONE_RAW as f64)).round();
        if scaled < (i64::MIN as f64) {
            Self::MIN
        } else if scaled >= F64_TWO_POW_63 {
            Self::MAX
        } else {
            #[allow(clippy::cast_possible_truncation)]
            Self(scaled as i64)
        }
    }

    /// Converts this `Q47.16` scalar to `f64` for rendering/UI boundary output.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        (self.0 as f64) / (Q47_16_ONE_RAW as f64)
    }

    /// Truncated whole integer part toward zero.
    #[must_use]
    pub const fn trunc_int(self) -> i64 {
        self.0 / Q47_16_ONE_RAW
    }

    /// Floored whole integer part toward `-∞` (safe for negative world lattice indexing).
    #[must_use]
    pub const fn floor_int(self) -> i64 {
        self.0.div_euclid(Q47_16_ONE_RAW)
    }

    /// Signed fractional remainder after truncation toward zero.
    #[must_use]
    pub const fn fract(self) -> Self {
        Self(self.0 % Q47_16_ONE_RAW)
    }

    /// Signum as `-1.0`, `0.0`, or `1.0` in `Q47.16`.
    #[must_use]
    pub const fn signum(self) -> Self {
        Self(Q47_16_ONE_RAW * self.0.signum())
    }

    /// Returns the smaller of `self` and `other`.
    #[must_use]
    pub const fn min(self, other: Self) -> Self {
        if self.0 < other.0 { self } else { other }
    }

    /// Returns the larger of `self` and `other`.
    #[must_use]
    pub const fn max(self, other: Self) -> Self {
        if self.0 > other.0 { self } else { other }
    }

    /// Clamps `self` into `[low, high]`.
    ///
    /// # Panics
    ///
    /// Panics if `low > high`.
    #[must_use]
    pub const fn clamp(self, low: Self, high: Self) -> Self {
        assert!(low.0 <= high.0, "FixedQ47_16::clamp requires low <= high");
        self.max(low).min(high)
    }

    /// Checked addition, returning `None` on overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked subtraction, returning `None` on overflow.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked negation, returning `None` for [`Self::MIN`].
    #[must_use]
    pub const fn checked_neg(self) -> Option<Self> {
        match self.0.checked_neg() {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked absolute value, returning `None` for [`Self::MIN`].
    #[must_use]
    pub const fn checked_abs(self) -> Option<Self> {
        match self.0.checked_abs() {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked `i128`-widened multiplication with symmetric round-to-nearest (ties away from zero).
    #[must_use]
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        let rounded = round_shift_q16((self.0 as i128) * (rhs.0 as i128));
        if rounded > i64::MAX as i128 || rounded < i64::MIN as i128 {
            None
        } else {
            Some(Self(rounded as i64))
        }
    }

    /// Checked `i128`-widened division with symmetric round-to-nearest (ties away from zero).
    ///
    /// Returns `None` if `rhs` is zero or the quotient overflows `i64`.
    #[must_use]
    pub const fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.0 == 0 {
            return None;
        }
        let numerator = (self.0 as i128) << Q47_16_FRAC_BITS;
        let rounded = round_div_i128(numerator, rhs.0 as i128);
        if rounded > i64::MAX as i128 || rounded < i64::MIN as i128 {
            None
        } else {
            Some(Self(rounded as i64))
        }
    }

    /// Saturating addition (never wraps).
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction (never wraps).
    #[must_use]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }

    /// Saturating negation (clamps [`Self::MIN`] to [`Self::MAX`]).
    #[must_use]
    pub const fn saturating_neg(self) -> Self {
        Self(self.0.saturating_neg())
    }

    /// Saturating absolute value (clamps [`Self::MIN`] to [`Self::MAX`]).
    #[must_use]
    pub const fn saturating_abs(self) -> Self {
        Self(self.0.saturating_abs())
    }

    /// Saturating `i128`-widened multiplication with symmetric rounding.
    #[must_use]
    pub const fn saturating_mul(self, rhs: Self) -> Self {
        let rounded = round_shift_q16((self.0 as i128) * (rhs.0 as i128));
        Self(saturate_i128_to_i64(rounded))
    }

    /// Saturating `i128`-widened division with symmetric rounding.
    ///
    /// Returns `None` if `rhs` is zero; saturates to [`Self::MIN`]/[`Self::MAX`] on overflow.
    #[must_use]
    pub const fn saturating_div(self, rhs: Self) -> Option<Self> {
        if rhs.0 == 0 {
            return None;
        }
        let numerator = (self.0 as i128) << Q47_16_FRAC_BITS;
        let rounded = round_div_i128(numerator, rhs.0 as i128);
        Some(Self(saturate_i128_to_i64(rounded)))
    }

    /// Exact full-width `Q95.32` product in `i128` (never overflows for any pair of `FixedQ47_16`).
    #[must_use]
    pub const fn wide_mul(self, rhs: Self) -> i128 {
        (self.0 as i128) * (rhs.0 as i128)
    }

    /// Integer square root via `u128::isqrt`, floored to `Q47.16`. Returns `None` if negative.
    #[must_use]
    pub const fn checked_sqrt(self) -> Option<Self> {
        if self.0 < 0 {
            return None;
        }
        let scaled = (self.0 as u128) << Q47_16_FRAC_BITS;
        let root = scaled.isqrt();
        Some(Self(root as i64))
    }

    /// Integer square root via `u128::isqrt`.
    ///
    /// # Panics
    ///
    /// Panics if `self` is negative. Use [`Self::checked_sqrt`] for fallible evaluation.
    #[must_use]
    pub const fn sqrt(self) -> Self {
        assert!(self.0 >= 0, "FixedQ47_16::sqrt of a negative value");
        let scaled = (self.0 as u128) << Q47_16_FRAC_BITS;
        Self(scaled.isqrt() as i64)
    }

    /// Deterministic linear interpolation `self + (other - self) * t` with `t` clamped to `[0, 1]`.
    #[must_use]
    pub fn lerp(self, other: Self, t: Self) -> Self {
        let t = t.clamp(Self::ZERO, Self::ONE);
        self.saturating_add(other.saturating_sub(self).saturating_mul(t))
    }
}

impl Add for FixedQ47_16 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }
}

impl Sub for FixedQ47_16 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.saturating_sub(rhs)
    }
}

impl Neg for FixedQ47_16 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.saturating_neg()
    }
}

impl Mul for FixedQ47_16 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.saturating_mul(rhs)
    }
}

/// Deterministic `Q47.16` 3D vector for cross-ISA lockstep positions, velocities, and sector math.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug, Serialize, Deserialize)]
pub struct FixedVec3 {
    pub x: FixedQ47_16,
    pub y: FixedQ47_16,
    pub z: FixedQ47_16,
}

impl FixedVec3 {
    /// Zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: FixedQ47_16::ZERO,
        y: FixedQ47_16::ZERO,
        z: FixedQ47_16::ZERO,
    };
    /// Unit `+X` axis.
    pub const X: Self = Self {
        x: FixedQ47_16::ONE,
        y: FixedQ47_16::ZERO,
        z: FixedQ47_16::ZERO,
    };
    /// Unit `+Y` axis.
    pub const Y: Self = Self {
        x: FixedQ47_16::ZERO,
        y: FixedQ47_16::ONE,
        z: FixedQ47_16::ZERO,
    };
    /// Unit `+Z` axis.
    pub const Z: Self = Self {
        x: FixedQ47_16::ZERO,
        y: FixedQ47_16::ZERO,
        z: FixedQ47_16::ONE,
    };

    /// Constructs a `FixedVec3` from `Q47.16` components.
    #[must_use]
    pub const fn new(x: FixedQ47_16, y: FixedQ47_16, z: FixedQ47_16) -> Self {
        Self { x, y, z }
    }

    /// Constructs a `FixedVec3` from whole `i32` components.
    #[must_use]
    pub const fn from_ints(x: i32, y: i32, z: i32) -> Self {
        Self {
            x: FixedQ47_16::from_int(x),
            y: FixedQ47_16::from_int(y),
            z: FixedQ47_16::from_int(z),
        }
    }

    /// Converts an `[f64; 3]` boundary vector into `FixedVec3`, returning `None` if any axis overflows or is non-finite.
    #[must_use]
    pub fn from_f64s(x: f64, y: f64, z: f64) -> Option<Self> {
        Some(Self {
            x: FixedQ47_16::from_f64(x)?,
            y: FixedQ47_16::from_f64(y)?,
            z: FixedQ47_16::from_f64(z)?,
        })
    }

    /// Converts this vector to `[f64; 3]` for rendering/UI boundaries.
    #[must_use]
    pub fn to_f64_array(self) -> [f64; 3] {
        [self.x.to_f64(), self.y.to_f64(), self.z.to_f64()]
    }

    /// Checked component-wise addition.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let (Some(x), Some(y), Some(z)) = (
            self.x.checked_add(rhs.x),
            self.y.checked_add(rhs.y),
            self.z.checked_add(rhs.z),
        ) else {
            return None;
        };
        Some(Self { x, y, z })
    }

    /// Checked component-wise subtraction.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let (Some(x), Some(y), Some(z)) = (
            self.x.checked_sub(rhs.x),
            self.y.checked_sub(rhs.y),
            self.z.checked_sub(rhs.z),
        ) else {
            return None;
        };
        Some(Self { x, y, z })
    }

    /// Saturating component-wise addition.
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            x: self.x.saturating_add(rhs.x),
            y: self.y.saturating_add(rhs.y),
            z: self.z.saturating_add(rhs.z),
        }
    }

    /// Saturating component-wise subtraction.
    #[must_use]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self {
            x: self.x.saturating_sub(rhs.x),
            y: self.y.saturating_sub(rhs.y),
            z: self.z.saturating_sub(rhs.z),
        }
    }

    /// Saturating scalar multiplication.
    #[must_use]
    pub const fn saturating_mul_scalar(self, s: FixedQ47_16) -> Self {
        Self {
            x: self.x.saturating_mul(s),
            y: self.y.saturating_mul(s),
            z: self.z.saturating_mul(s),
        }
    }

    /// Checked scalar multiplication.
    #[must_use]
    pub const fn checked_mul_scalar(self, s: FixedQ47_16) -> Option<Self> {
        let (Some(x), Some(y), Some(z)) = (
            self.x.checked_mul(s),
            self.y.checked_mul(s),
            self.z.checked_mul(s),
        ) else {
            return None;
        };
        Some(Self { x, y, z })
    }

    /// Checked scalar division.
    #[must_use]
    pub const fn checked_div_scalar(self, s: FixedQ47_16) -> Option<Self> {
        let (Some(x), Some(y), Some(z)) = (
            self.x.checked_div(s),
            self.y.checked_div(s),
            self.z.checked_div(s),
        ) else {
            return None;
        };
        Some(Self { x, y, z })
    }

    /// Full-width `Q95.32` dot product without intermediate narrowing.
    #[must_use]
    pub const fn dot_wide(self, other: Self) -> i128 {
        self.x
            .wide_mul(other.x)
            .saturating_add(self.y.wide_mul(other.y))
            .saturating_add(self.z.wide_mul(other.z))
    }

    /// Saturating `Q47.16` dot product computed via `i128` accumulation before rounding.
    #[must_use]
    pub const fn dot(self, other: Self) -> FixedQ47_16 {
        let rounded = round_shift_q16(self.dot_wide(other));
        FixedQ47_16::from_bits(saturate_i128_to_i64(rounded))
    }

    /// Full-width `Q95.32` squared Euclidean length.
    #[must_use]
    pub const fn length_squared_wide(self) -> i128 {
        self.dot_wide(self)
    }

    /// Saturating `Q47.16` squared Euclidean length.
    #[must_use]
    pub const fn length_squared(self) -> FixedQ47_16 {
        self.dot(self)
    }

    /// Deterministic Euclidean vector length computed via `u128::isqrt` on `Q95.32` squared norm.
    #[must_use]
    pub const fn length(self) -> FixedQ47_16 {
        let wide_sq = self.length_squared_wide();
        // Sum of three squares is non-negative unless saturated; guard defensively.
        let unsigned_sq = if wide_sq <= 0 {
            0_u128
        } else {
            wide_sq as u128
        };
        let root = unsigned_sq.isqrt();
        if root > i64::MAX as u128 {
            FixedQ47_16::MAX
        } else {
            FixedQ47_16::from_bits(root as i64)
        }
    }

    /// Deterministic Euclidean distance between two `FixedVec3` points.
    #[must_use]
    pub const fn distance(self, other: Self) -> FixedQ47_16 {
        self.saturating_sub(other).length()
    }

    /// Returns a unit vector in the same direction, or `None` if `self == Self::ZERO`.
    ///
    /// Scales components up by exact bit-shift so short vectors retain unit precision.
    #[must_use]
    pub fn normalize(self) -> Option<Self> {
        let largest = self
            .x
            .to_bits()
            .unsigned_abs()
            .max(self.y.to_bits().unsigned_abs())
            .max(self.z.to_bits().unsigned_abs());
        if largest == 0 {
            return None;
        }
        // Target 2^38 for largest component: 3 * (2^38)^2 < 2^78, lossless in u128.
        let shift = largest.leading_zeros().saturating_sub(26);
        let scaled = Self::new(
            FixedQ47_16::from_bits(self.x.to_bits() << shift),
            FixedQ47_16::from_bits(self.y.to_bits() << shift),
            FixedQ47_16::from_bits(self.z.to_bits() << shift),
        );
        let len = scaled.length();
        scaled.checked_div_scalar(len)
    }

    /// 3D cross product `self × other`.
    #[must_use]
    pub const fn cross(self, other: Self) -> Self {
        let x = round_shift_q16(self.y.wide_mul(other.z) - self.z.wide_mul(other.y));
        let y = round_shift_q16(self.z.wide_mul(other.x) - self.x.wide_mul(other.z));
        let z = round_shift_q16(self.x.wide_mul(other.y) - self.y.wide_mul(other.x));
        Self::new(
            FixedQ47_16::from_bits(saturate_i128_to_i64(x)),
            FixedQ47_16::from_bits(saturate_i128_to_i64(y)),
            FixedQ47_16::from_bits(saturate_i128_to_i64(z)),
        )
    }
}

impl Add for FixedVec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }
}

impl Sub for FixedVec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.saturating_sub(rhs)
    }
}

impl Neg for FixedVec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

// ============================================================================
// 2. Spiral Sector Streamer (Priority 2D Chunk Queue + Async Job Lifecycle)
// ============================================================================

/// Integer `(cx, cz)` coordinate of a 2D terrain/world sector.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug, Serialize, Deserialize,
)]
pub struct SectorCoord {
    pub cx: i32,
    pub cz: i32,
}

impl SectorCoord {
    /// Creates a new sector coordinate `(cx, cz)`.
    #[must_use]
    pub const fn new(cx: i32, cz: i32) -> Self {
        Self { cx, cz }
    }

    /// Maps a continuous `(x, z)` world position onto its enclosing `(cx, cz)` sector via Euclidean floor.
    #[must_use]
    pub fn from_world_pos(x: f32, z: f32, sector_size_meters: f32) -> Self {
        let size = sector_size_meters.max(1e-3);
        Self {
            cx: (x / size).floor() as i32,
            cz: (z / size).floor() as i32,
        }
    }

    /// Deterministic fixed-point world-to-sector mapping using `floor_int()` (no IEEE floats).
    #[must_use]
    pub fn from_fixed_pos(pos: FixedVec3, sector_size_meters: FixedQ47_16) -> Option<Self> {
        let sx = pos.x.checked_div(sector_size_meters)?.floor_int();
        let sz = pos.z.checked_div(sector_size_meters)?.floor_int();
        let cx = i32::try_from(sx).ok()?;
        let cz = i32::try_from(sz).ok()?;
        Some(Self { cx, cz })
    }

    /// Returns the world-space XZ center `[x, z]` of this sector.
    #[must_use]
    pub fn center_world_xz(self, sector_size_meters: f32) -> [f32; 2] {
        let size = sector_size_meters.max(1e-3);
        [(self.cx as f32 + 0.5) * size, (self.cz as f32 + 0.5) * size]
    }
}

/// Async streaming lifecycle state of a 2D sector.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug, Serialize, Deserialize)]
pub enum SectorState {
    /// Not queued, generating, or resident.
    #[default]
    Unloaded,
    /// Waiting in the priority queue for a generation worker slot.
    Queued,
    /// Worker job is actively generating CPU sector geometry/data.
    Generating,
    /// CPU generation completed; awaiting GPU upload (`gpu_uploaded == false`) or uploaded (`true`).
    Ready { gpu_uploaded: bool },
    /// Outside eviction radius; awaiting resource teardown before returning to [`Self::Unloaded`].
    Evicting,
}

/// Monotonic generation job token used to reject stale completions after cancellation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct SectorJobId(pub u64);

/// Errors returned when updating a sector job's async lifecycle.
#[derive(Clone, Copy, PartialEq, Eq, Debug, thiserror::Error)]
pub enum SectorJobError {
    /// The sector is not currently in [`SectorState::Generating`].
    #[error("sector ({}, {}) is not in Generating state", .0.cx, .0.cz)]
    NotGenerating(SectorCoord),
    /// The supplied job token does not match the active job on this sector.
    #[error("stale job token {} for sector ({}, {})", .1.0, .0.cx, .0.cz)]
    StaleJobToken(SectorCoord, SectorJobId),
}

/// Observer driving sector prioritization and streaming around players/cameras.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SectorObserver {
    /// Unique observer slot / peer ID.
    pub id: u32,
    /// World-space observer position (XZ used for 2D sector streaming).
    pub position: Vec3,
    /// World-space look direction (projected to XZ for view-cone bias).
    pub forward: Vec3,
    /// Relative attention weight (`1.0` = standard; `> 1.0` prioritizes this observer's sectors).
    pub priority_weight: f32,
}

impl SectorObserver {
    /// Creates an observer with safely normalized XZ forward direction and default weight `1.0`.
    #[must_use]
    pub fn new(id: u32, position: Vec3, forward: Vec3) -> Self {
        let len_sq = forward.x * forward.x + forward.z * forward.z;
        let dir = if len_sq > 1e-8 {
            let inv = len_sq.sqrt().recip();
            Vec3::new(forward.x * inv, 0.0, forward.z * inv)
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        Self {
            id,
            position,
            forward: dir,
            priority_weight: 1.0,
        }
    }

    /// Builder helper to customize observer `priority_weight`.
    #[must_use]
    pub fn with_priority_weight(mut self, weight: f32) -> Self {
        self.priority_weight = weight.max(0.01);
        self
    }
}

/// Tuning parameters for [`SpiralSectorStreamer`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SectorStreamerConfig {
    /// World-space side length of one square `(cx, cz)` sector in meters.
    pub sector_size_meters: f32,
    /// Load radius in sector units around each observer.
    pub load_radius_sectors: f32,
    /// Eviction radius in sector units (`>= load_radius_sectors + 1.0` for anti-thrash hysteresis).
    pub evict_radius_sectors: f32,
    /// Cosine of the forward view-cone half-angle (default `cos(55°)`).
    pub view_cone_cos: f32,
    /// Priority score discount `[0.0, 0.85]` applied along the forward look vector inside the view cone.
    pub view_cone_forward_bias: f32,
    /// Effective distance multiplier (`>= 1.0`) for sectors outside every observer's view cone.
    pub out_of_cone_distance_scale: f32,
    /// Maximum concurrent sectors allowed in [`SectorState::Generating`].
    pub max_in_flight_jobs: usize,
    /// Maximum new generation jobs dispatched per tick.
    pub max_jobs_dispatched_per_tick: usize,
    /// Per-tick cap on `Ready { gpu_uploaded: false } -> Ready { gpu_uploaded: true }` transitions.
    pub max_gpu_uploads_per_tick: usize,
    /// Per-tick cap on `Ready -> Evicting` transitions.
    pub max_evictions_per_tick: usize,
}

impl Default for SectorStreamerConfig {
    fn default() -> Self {
        Self {
            sector_size_meters: 32.0,
            load_radius_sectors: 6.0,
            evict_radius_sectors: 8.0,
            view_cone_cos: 55.0_f32.to_radians().cos(),
            view_cone_forward_bias: 0.35,
            out_of_cone_distance_scale: 1.5,
            max_in_flight_jobs: 16,
            max_jobs_dispatched_per_tick: 4,
            max_gpu_uploads_per_tick: 2,
            max_evictions_per_tick: 8,
        }
    }
}

impl SectorStreamerConfig {
    /// Validated eviction radius enforcing at least a `1.0`-sector hysteresis buffer.
    #[must_use]
    pub fn effective_evict_radius(&self) -> f32 {
        let load = self.load_radius_sectors.max(0.5);
        self.evict_radius_sectors.max(load + 1.0)
    }

    /// Exports live-tunable `FeelSpecKnob` definitions for the Foreplay editor and AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "sector_loader.sector_size_meters".into(),
                intent: "World-space side length of one (cx, cz) terrain sector".into(),
                unit: "m".into(),
                min: 8.0,
                max: 256.0,
                default_value: f64::from(self.sector_size_meters),
            },
            FeelSpecKnob {
                key: "sector_loader.load_radius_sectors".into(),
                intent: "Euclidean radius in sectors around observers to stream in".into(),
                unit: "sectors".into(),
                min: 1.0,
                max: 48.0,
                default_value: f64::from(self.load_radius_sectors),
            },
            FeelSpecKnob {
                key: "sector_loader.evict_radius_sectors".into(),
                intent: "Outer hysteresis radius in sectors beyond which Ready sectors evict"
                    .into(),
                unit: "sectors".into(),
                min: 2.0,
                max: 64.0,
                default_value: f64::from(self.effective_evict_radius()),
            },
            FeelSpecKnob {
                key: "sector_loader.view_cone_forward_bias".into(),
                intent: "Priority discount for sectors directly ahead inside the view cone".into(),
                unit: "ratio".into(),
                min: 0.0,
                max: 0.85,
                default_value: f64::from(self.view_cone_forward_bias),
            },
            FeelSpecKnob {
                key: "sector_loader.max_gpu_uploads_per_tick".into(),
                intent: "Per-tick GPU mesh/texture upload budget cap".into(),
                unit: "sectors/tick".into(),
                min: 1.0,
                max: 64.0,
                default_value: self.max_gpu_uploads_per_tick as f64,
            },
        ]
    }
}

/// Per-sector tracked metadata inside [`SpiralSectorStreamer`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SectorEntry {
    pub coord: SectorCoord,
    pub state: SectorState,
    pub job_id: Option<SectorJobId>,
    pub cancelled_in_flight: bool,
    pub priority_score: f32,
    pub min_euclidean_sectors: f32,
    pub spiral_ring: u32,
    pub queued_tick: u64,
    pub ready_tick: Option<u64>,
}

/// Telemetry report emitted by [`SpiralSectorStreamer::step`].
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct SectorTickReport {
    pub tick: u64,
    pub newly_queued: Vec<SectorCoord>,
    pub cancelled_queued: Vec<SectorCoord>,
    pub flagged_in_flight_cancel: Vec<SectorCoord>,
    pub dispatched_jobs: Vec<(SectorCoord, SectorJobId)>,
    pub gpu_uploaded: Vec<SectorCoord>,
    pub evicting: Vec<SectorCoord>,
    pub total_queued: usize,
    pub total_generating: usize,
    pub total_ready_pending_gpu: usize,
    pub total_ready_uploaded: usize,
    pub total_evicting: usize,
}

/// Generates rectangular spiral `(dx, dz)` ring offsets from `(0, 0)` outward up to `radius_sectors`,
/// filtered by `dx^2 + dz^2 <= radius_sectors^2`.
#[must_use]
pub fn spiral_offsets(radius_sectors: i32) -> Vec<(i32, i32, u32)> {
    if radius_sectors < 0 {
        return Vec::new();
    }
    let r_sq = (radius_sectors as i64) * (radius_sectors as i64);
    let mut out = Vec::with_capacity(((radius_sectors * 2 + 1) as usize).pow(2));
    out.push((0, 0, 0));

    for ring in 1..=radius_sectors {
        // Bottom edge: z = -ring, x in [-ring, ring - 1]
        for x in -ring..ring {
            if (x as i64) * (x as i64) + (ring as i64) * (ring as i64) <= r_sq {
                out.push((x, -ring, ring as u32));
            }
        }
        // Right edge: x = ring, z in [-ring, ring - 1]
        for z in -ring..ring {
            if (ring as i64) * (ring as i64) + (z as i64) * (z as i64) <= r_sq {
                out.push((ring, z, ring as u32));
            }
        }
        // Top edge: z = ring, x in [ring, -ring + 1]
        for x in ((-ring + 1)..=ring).rev() {
            if (x as i64) * (x as i64) + (ring as i64) * (ring as i64) <= r_sq {
                out.push((x, ring, ring as u32));
            }
        }
        // Left edge: x = -ring, z in [ring, -ring + 1]
        for z in ((-ring + 1)..=ring).rev() {
            if (ring as i64) * (ring as i64) + (z as i64) * (z as i64) <= r_sq {
                out.push((-ring, z, ring as u32));
            }
        }
    }

    out
}

/// Priority candidate metrics computed for a sector across all active observers.
#[derive(Clone, Copy, Debug)]
struct CandidateMetrics {
    priority_score: f32,
    min_euclidean_sectors: f32,
    spiral_ring: u32,
}

/// Deterministic, lock-free 2D spiral sector streamer with view-cone bias, teleport cancellation,
/// and per-tick GPU upload budgeting.
#[derive(Resource, Clone, PartialEq, Debug)]
pub struct SpiralSectorStreamer {
    config: SectorStreamerConfig,
    tick: u64,
    next_job_id: u64,
    sectors: BTreeMap<SectorCoord, SectorEntry>,
}

impl Default for SpiralSectorStreamer {
    fn default() -> Self {
        Self::new(SectorStreamerConfig::default())
    }
}

impl SpiralSectorStreamer {
    /// Creates a new empty [`SpiralSectorStreamer`].
    #[must_use]
    pub fn new(config: SectorStreamerConfig) -> Self {
        Self {
            config,
            tick: 0,
            next_job_id: 1,
            sectors: BTreeMap::new(),
        }
    }

    /// Returns the streamer configuration.
    #[must_use]
    pub fn config(&self) -> &SectorStreamerConfig {
        &self.config
    }

    /// Returns a mutable reference to the streamer configuration.
    pub fn config_mut(&mut self) -> &mut SectorStreamerConfig {
        &mut self.config
    }

    /// Returns the current simulation tick.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Exports `FeelSpecKnob` controls for live editor/AI tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.config.to_feel_spec_knobs()
    }

    /// Returns the current lifecycle state of `coord` (`SectorState::Unloaded` if absent).
    #[must_use]
    pub fn state(&self, coord: SectorCoord) -> SectorState {
        self.sectors
            .get(&coord)
            .map_or(SectorState::Unloaded, |e| e.state)
    }

    /// Returns full metadata for `coord` if tracked.
    #[must_use]
    pub fn entry(&self, coord: SectorCoord) -> Option<&SectorEntry> {
        self.sectors.get(&coord)
    }

    /// Returns the number of tracked (non-`Unloaded`) sectors.
    #[must_use]
    pub fn tracked_count(&self) -> usize {
        self.sectors.len()
    }

    /// Cooperative cancellation check for worker threads (`true` if job is obsolete or cancelled).
    #[must_use]
    pub fn should_abort_job(&self, coord: SectorCoord, job_id: SectorJobId) -> bool {
        let Some(entry) = self.sectors.get(&coord) else {
            return true;
        };
        entry.state != SectorState::Generating
            || entry.job_id != Some(job_id)
            || entry.cancelled_in_flight
    }

    /// Marks an in-flight generation job as completed, moving `Generating -> Ready { gpu_uploaded: false }`.
    ///
    /// If the job was marked `cancelled_in_flight` while generating (e.g., observer teleported away),
    /// discards the result, transitions the sector back to `Unloaded`, and returns `Ok(false)`.
    pub fn complete_generation(
        &mut self,
        coord: SectorCoord,
        job_id: SectorJobId,
    ) -> Result<bool, SectorJobError> {
        let Some(entry) = self.sectors.get_mut(&coord) else {
            return Err(SectorJobError::NotGenerating(coord));
        };
        if entry.state != SectorState::Generating {
            return Err(SectorJobError::NotGenerating(coord));
        }
        if entry.job_id != Some(job_id) {
            return Err(SectorJobError::StaleJobToken(coord, job_id));
        }
        if entry.cancelled_in_flight {
            self.sectors.remove(&coord);
            return Ok(false);
        }
        entry.state = SectorState::Ready {
            gpu_uploaded: false,
        };
        entry.ready_tick = Some(self.tick);
        Ok(true)
    }

    /// Aborts or fails an active generation job, returning the sector to `Unloaded`.
    pub fn cancel_or_fail_generation(
        &mut self,
        coord: SectorCoord,
        job_id: SectorJobId,
    ) -> Result<(), SectorJobError> {
        let Some(entry) = self.sectors.get(&coord) else {
            return Err(SectorJobError::NotGenerating(coord));
        };
        if entry.state != SectorState::Generating {
            return Err(SectorJobError::NotGenerating(coord));
        }
        if entry.job_id != Some(job_id) {
            return Err(SectorJobError::StaleJobToken(coord, job_id));
        }
        self.sectors.remove(&coord);
        Ok(())
    }

    /// Finalizes teardown of an [`SectorState::Evicting`] sector (`Evicting -> Unloaded`).
    pub fn complete_eviction(&mut self, coord: SectorCoord) -> bool {
        if self.state(coord) == SectorState::Evicting {
            self.sectors.remove(&coord);
            true
        } else {
            false
        }
    }

    /// Finalizes all [`SectorState::Evicting`] sectors (`Evicting -> Unloaded`) in deterministic order.
    pub fn drain_evictions(&mut self) -> Vec<SectorCoord> {
        let evicting: Vec<SectorCoord> = self
            .sectors
            .iter()
            .filter_map(|(&coord, e)| (e.state == SectorState::Evicting).then_some(coord))
            .collect();
        for &coord in &evicting {
            self.sectors.remove(&coord);
        }
        evicting
    }

    /// Returns all currently [`SectorState::Queued`] sectors in exact priority order.
    #[must_use]
    pub fn queued_order(&self) -> Vec<SectorCoord> {
        let mut queued: Vec<&SectorEntry> = self
            .sectors
            .values()
            .filter(|e| e.state == SectorState::Queued)
            .collect();
        queued.sort_by(|a, b| compare_entries(a, b));
        queued.into_iter().map(|e| e.coord).collect()
    }

    /// Evaluates minimum Euclidean distance and view-cone forward-biased priority score for `coord`.
    fn score_sector(&self, coord: SectorCoord, observers: &[SectorObserver]) -> CandidateMetrics {
        if observers.is_empty() {
            return CandidateMetrics {
                priority_score: f32::INFINITY,
                min_euclidean_sectors: f32::INFINITY,
                spiral_ring: u32::MAX,
            };
        }

        let size = self.config.sector_size_meters.max(1e-3);
        let [wx, wz] = coord.center_world_xz(size);
        let forward_bias = self.config.view_cone_forward_bias.clamp(0.0, 0.85);
        let out_scale = self.config.out_of_cone_distance_scale.max(1.0);
        let fov_cos = self.config.view_cone_cos.clamp(-1.0, 1.0);

        let mut best_score = f32::INFINITY;
        let mut min_euclid = f32::INFINITY;
        let mut min_ring = u32::MAX;

        for obs in observers {
            let obs_coord = SectorCoord::from_world_pos(obs.position.x, obs.position.z, size);
            let ring = (coord.cx - obs_coord.cx)
                .unsigned_abs()
                .max((coord.cz - obs_coord.cz).unsigned_abs());
            if ring < min_ring {
                min_ring = ring;
            }

            let dx_m = wx - obs.position.x;
            let dz_m = wz - obs.position.z;
            let dist_sectors = (dx_m * dx_m + dz_m * dz_m).sqrt() / size;
            if dist_sectors < min_euclid {
                min_euclid = dist_sectors;
            }

            // Observer's current sector always gets maximum priority (`0.0`).
            let score = if ring == 0 {
                0.0
            } else {
                let len_xz = (dx_m * dx_m + dz_m * dz_m).sqrt();
                let alignment = if len_xz > 1e-4 {
                    ((dx_m / len_xz) * obs.forward.x + (dz_m / len_xz) * obs.forward.z)
                        .clamp(-1.0, 1.0)
                } else {
                    1.0
                };
                let cone_scale = if alignment >= fov_cos {
                    1.0 - forward_bias * alignment.max(0.0)
                } else {
                    out_scale + 0.5 * forward_bias * (1.0 - alignment)
                };
                (dist_sectors * cone_scale) / obs.priority_weight.max(0.01)
            };

            if score < best_score {
                best_score = score;
            }
        }

        CandidateMetrics {
            priority_score: best_score,
            min_euclidean_sectors: min_euclid,
            spiral_ring: min_ring,
        }
    }

    /// Advances the sector streamer by one deterministic tick:
    /// 1. Discovers desired `(cx, cz)` sectors in spiral rings around every [`SectorObserver`].
    /// 2. Cancels [`SectorState::Queued`] sectors if all observers teleported/moved outside load radius,
    ///    and flags out-of-evict-radius [`SectorState::Generating`] jobs for cooperative abort.
    /// 3. Transitions out-of-hysteresis [`SectorState::Ready`] sectors to [`SectorState::Evicting`].
    /// 4. Dispatches [`SectorState::Queued`] -> [`SectorState::Generating`] in priority order.
    /// 5. Uploads [`SectorState::Ready`] sectors to GPU up to `max_gpu_uploads_per_tick`.
    pub fn step(&mut self, observers: &[SectorObserver]) -> SectorTickReport {
        self.tick = self.tick.saturating_add(1);
        let current_tick = self.tick;

        let size = self.config.sector_size_meters.max(1e-3);
        let load_radius = self.config.load_radius_sectors.max(0.5);
        let evict_radius = self.config.effective_evict_radius();
        let spiral_radius = load_radius.ceil() as i32 + 1;

        // 1. Collect desired sectors across all observers via spiral discovery, filtered by exact Euclidean distance.
        let mut desired: BTreeMap<SectorCoord, CandidateMetrics> = BTreeMap::new();
        let offsets = spiral_offsets(spiral_radius);
        for obs in observers {
            let center = SectorCoord::from_world_pos(obs.position.x, obs.position.z, size);
            for &(dx, dz, _) in &offsets {
                let coord = SectorCoord::new(center.cx + dx, center.cz + dz);
                if desired.contains_key(&coord) {
                    continue;
                }
                let metrics = self.score_sector(coord, observers);
                if metrics.min_euclidean_sectors <= load_radius {
                    desired.insert(coord, metrics);
                }
            }
        }

        let mut report = SectorTickReport {
            tick: current_tick,
            ..Default::default()
        };

        // 2. Evaluate existing sectors for cancellation, in-flight abort flagging, eviction, or score refresh.
        let existing_coords: Vec<SectorCoord> = self.sectors.keys().copied().collect();
        let mut evictions_started = 0_usize;

        for coord in existing_coords {
            let metrics = desired
                .get(&coord)
                .copied()
                .unwrap_or_else(|| self.score_sector(coord, observers));
            let in_load_range = desired.contains_key(&coord);

            let state = self.sectors[&coord].state;
            match state {
                SectorState::Queued => {
                    if !in_load_range {
                        // Observer teleported/moved away before generation started -> cancel immediately.
                        self.sectors.remove(&coord);
                        report.cancelled_queued.push(coord);
                    } else if let Some(entry) = self.sectors.get_mut(&coord) {
                        entry.priority_score = metrics.priority_score;
                        entry.min_euclidean_sectors = metrics.min_euclidean_sectors;
                        entry.spiral_ring = metrics.spiral_ring;
                    }
                }
                SectorState::Generating => {
                    let entry = self.sectors.get_mut(&coord).expect("coord exists");
                    entry.priority_score = metrics.priority_score;
                    entry.min_euclidean_sectors = metrics.min_euclidean_sectors;
                    entry.spiral_ring = metrics.spiral_ring;
                    if metrics.min_euclidean_sectors > evict_radius && !entry.cancelled_in_flight {
                        entry.cancelled_in_flight = true;
                        report.flagged_in_flight_cancel.push(coord);
                    }
                }
                SectorState::Ready { .. } => {
                    if metrics.min_euclidean_sectors > evict_radius {
                        if evictions_started < self.config.max_evictions_per_tick {
                            if let Some(entry) = self.sectors.get_mut(&coord) {
                                entry.state = SectorState::Evicting;
                                entry.priority_score = metrics.priority_score;
                                entry.min_euclidean_sectors = metrics.min_euclidean_sectors;
                                entry.spiral_ring = metrics.spiral_ring;
                            }
                            evictions_started += 1;
                            report.evicting.push(coord);
                        }
                    } else if let Some(entry) = self.sectors.get_mut(&coord) {
                        entry.priority_score = metrics.priority_score;
                        entry.min_euclidean_sectors = metrics.min_euclidean_sectors;
                        entry.spiral_ring = metrics.spiral_ring;
                    }
                }
                SectorState::Evicting | SectorState::Unloaded => {}
            }
        }

        // 3. Queue newly discovered desired sectors in priority order.
        let mut new_candidates: Vec<(SectorCoord, CandidateMetrics)> = desired
            .iter()
            .filter(|(coord, _)| !self.sectors.contains_key(coord))
            .map(|(&coord, &m)| (coord, m))
            .collect();
        new_candidates.sort_by(|(ca, ma), (cb, mb)| compare_metrics(*ca, *ma, *cb, *mb));

        for (coord, metrics) in new_candidates {
            self.sectors.insert(
                coord,
                SectorEntry {
                    coord,
                    state: SectorState::Queued,
                    job_id: None,
                    cancelled_in_flight: false,
                    priority_score: metrics.priority_score,
                    min_euclidean_sectors: metrics.min_euclidean_sectors,
                    spiral_ring: metrics.spiral_ring,
                    queued_tick: current_tick,
                    ready_tick: None,
                },
            );
            report.newly_queued.push(coord);
        }

        // 4. Dispatch Queued -> Generating in exact priority order up to concurrency & per-tick caps.
        let current_generating = self
            .sectors
            .values()
            .filter(|e| e.state == SectorState::Generating)
            .count();
        let available_slots = self
            .config
            .max_in_flight_jobs
            .saturating_sub(current_generating)
            .min(self.config.max_jobs_dispatched_per_tick);

        if available_slots > 0 {
            let mut queued_entries: Vec<SectorEntry> = self
                .sectors
                .values()
                .filter(|e| e.state == SectorState::Queued)
                .cloned()
                .collect();
            queued_entries.sort_by(compare_entries);

            for entry in queued_entries.into_iter().take(available_slots) {
                let job_id = SectorJobId(self.next_job_id);
                self.next_job_id = self.next_job_id.saturating_add(1);
                if let Some(target) = self.sectors.get_mut(&entry.coord) {
                    target.state = SectorState::Generating;
                    target.job_id = Some(job_id);
                    target.cancelled_in_flight = false;
                }
                report.dispatched_jobs.push((entry.coord, job_id));
            }
        }

        // 5. Promote Ready { gpu_uploaded: false } -> Ready { gpu_uploaded: true } within GPU upload budget.
        let upload_cap = self.config.max_gpu_uploads_per_tick;
        if upload_cap > 0 {
            let mut pending_gpu: Vec<SectorEntry> = self
                .sectors
                .values()
                .filter(|e| {
                    e.state
                        == SectorState::Ready {
                            gpu_uploaded: false,
                        }
                })
                .cloned()
                .collect();
            pending_gpu.sort_by(compare_entries);

            for entry in pending_gpu.into_iter().take(upload_cap) {
                if let Some(target) = self.sectors.get_mut(&entry.coord) {
                    target.state = SectorState::Ready { gpu_uploaded: true };
                    report.gpu_uploaded.push(entry.coord);
                }
            }
        }

        // 6. Populate state counts in report.
        for entry in self.sectors.values() {
            match entry.state {
                SectorState::Unloaded => {}
                SectorState::Queued => report.total_queued += 1,
                SectorState::Generating => report.total_generating += 1,
                SectorState::Ready {
                    gpu_uploaded: false,
                } => report.total_ready_pending_gpu += 1,
                SectorState::Ready { gpu_uploaded: true } => report.total_ready_uploaded += 1,
                SectorState::Evicting => report.total_evicting += 1,
            }
        }

        report
    }
}

#[inline]
fn compare_metrics(
    ca: SectorCoord,
    ma: CandidateMetrics,
    cb: SectorCoord,
    mb: CandidateMetrics,
) -> Ordering {
    ma.priority_score
        .total_cmp(&mb.priority_score)
        .then_with(|| {
            ma.min_euclidean_sectors
                .total_cmp(&mb.min_euclidean_sectors)
        })
        .then_with(|| ma.spiral_ring.cmp(&mb.spiral_ring))
        .then_with(|| ca.cmp(&cb))
}

#[inline]
fn compare_entries(a: &SectorEntry, b: &SectorEntry) -> Ordering {
    a.priority_score
        .total_cmp(&b.priority_score)
        .then_with(|| a.min_euclidean_sectors.total_cmp(&b.min_euclidean_sectors))
        .then_with(|| a.spiral_ring.cmp(&b.spiral_ring))
        .then_with(|| a.coord.cmp(&b.coord))
}

// ============================================================================
// 3. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_q47_16_checked_and_saturating_arithmetic() {
        let a = FixedQ47_16::from_ratio(3, 2).unwrap(); // 1.5
        let b = FixedQ47_16::from_ratio(-5, 2).unwrap(); // -2.5
        assert_eq!((a + b).to_f64(), -1.0);
        assert_eq!(a.checked_mul(b).unwrap().to_f64(), -3.75);
        assert_eq!(b.checked_div(a).unwrap().to_f64(), -1.6666717529296875);

        // Division by zero returns None cleanly.
        assert_eq!(a.checked_div(FixedQ47_16::ZERO), None);
        assert_eq!(a.saturating_div(FixedQ47_16::ZERO), None);

        // Symmetric rounding under negation: (-a) * b == -(a * b).
        let x = FixedQ47_16::from_bits(3); // 3 * 2^-16
        let y = FixedQ47_16::from_bits(32768); // 0.5
        assert_eq!((-x).checked_mul(y), x.checked_mul(y).map(|v| -v));

        // Checked overflow vs saturating clamp.
        assert_eq!(FixedQ47_16::MAX.checked_add(FixedQ47_16::ONE), None);
        assert_eq!(
            FixedQ47_16::MAX.saturating_add(FixedQ47_16::ONE),
            FixedQ47_16::MAX
        );
        assert_eq!(FixedQ47_16::MAX.checked_mul(FixedQ47_16::from_int(2)), None);
        assert_eq!(
            FixedQ47_16::MAX.saturating_mul(FixedQ47_16::from_int(2)),
            FixedQ47_16::MAX
        );
    }

    #[test]
    fn fixed_q47_16_f64_conversions_and_floor_lattice() {
        assert_eq!(FixedQ47_16::from_f64(f64::NAN), None);
        assert_eq!(FixedQ47_16::from_f64(f64::INFINITY), None);
        assert_eq!(
            FixedQ47_16::from_f64_saturating(f64::NEG_INFINITY),
            FixedQ47_16::MIN
        );

        let neg_half = FixedQ47_16::from_f64(-0.5).unwrap();
        let pos_half = FixedQ47_16::from_f64(0.5).unwrap();
        assert_eq!(neg_half.floor_int(), -1);
        assert_eq!(neg_half.trunc_int(), 0);
        assert_eq!(pos_half.floor_int(), 0);

        // Integer isqrt exact checks
        assert_eq!(FixedQ47_16::from_int(9).sqrt(), FixedQ47_16::from_int(3));
        assert_eq!(
            FixedQ47_16::from_ratio(9, 4).unwrap().sqrt(),
            FixedQ47_16::from_ratio(3, 2).unwrap()
        );
        assert_eq!(FixedQ47_16::from_int(-1).checked_sqrt(), None);
    }

    #[test]
    fn fixed_vec3_dot_length_and_normalize_without_floats() {
        let v = FixedVec3::from_ints(3, 4, 0);
        assert_eq!(v.length(), FixedQ47_16::from_int(5));

        let w = FixedVec3::from_ints(2, -1, 7);
        assert_eq!(v.dot(w), FixedQ47_16::from_int(2));
        assert_eq!(v.distance(FixedVec3::ZERO), FixedQ47_16::from_int(5));

        // Short vector normalization preserves direction via bit-shift rescaling.
        let tiny = FixedVec3::new(
            FixedQ47_16::from_bits(5),
            FixedQ47_16::from_bits(0),
            FixedQ47_16::from_bits(0),
        );
        let unit = tiny.normalize().unwrap();
        assert_eq!(unit, FixedVec3::X);
        assert_eq!(FixedVec3::ZERO.normalize(), None);

        // Deterministic fixed-point world-to-sector mapping across negative coordinates.
        let neg_pos = FixedVec3::from_ints(-1, 0, -33);
        let sector = SectorCoord::from_fixed_pos(neg_pos, FixedQ47_16::from_int(32)).unwrap();
        assert_eq!(sector, SectorCoord::new(-1, -2));
    }

    #[test]
    fn spiral_discovery_and_view_cone_forward_bias() {
        let mut streamer = SpiralSectorStreamer::new(SectorStreamerConfig {
            sector_size_meters: 32.0,
            load_radius_sectors: 2.5,
            evict_radius_sectors: 4.0,
            view_cone_forward_bias: 0.4,
            out_of_cone_distance_scale: 1.5,
            max_jobs_dispatched_per_tick: 0, // keep all in Queued to inspect exact queue order
            ..Default::default()
        });

        // Observer at center of sector (0, 0) looking along -Z (`(0, 0, -1)`).
        let obs = SectorObserver::new(1, Vec3::new(16.0, 0.0, 16.0), Vec3::new(0.0, 0.0, -1.0));
        let report = streamer.step(&[obs]);
        assert!(!report.newly_queued.is_empty());

        let order = streamer.queued_order();
        // Observer's standing sector (0, 0) is strictly first.
        assert_eq!(order[0], SectorCoord::new(0, 0));
        // Forward sector (0, -1) MUST precede rear sector (0, 1) and side sectors (±1, 0).
        let pos_fwd = order
            .iter()
            .position(|&c| c == SectorCoord::new(0, -1))
            .unwrap();
        let pos_side = order
            .iter()
            .position(|&c| c == SectorCoord::new(1, 0))
            .unwrap();
        let pos_back = order
            .iter()
            .position(|&c| c == SectorCoord::new(0, 1))
            .unwrap();
        assert!(pos_fwd < pos_side);
        assert!(pos_side < pos_back);
    }

    #[test]
    fn async_lifecycle_gpu_upload_cap_and_teleport_cancellation() {
        let mut streamer = SpiralSectorStreamer::new(SectorStreamerConfig {
            sector_size_meters: 32.0,
            load_radius_sectors: 1.6,
            evict_radius_sectors: 3.0,
            max_in_flight_jobs: 8,
            max_jobs_dispatched_per_tick: 2,
            max_gpu_uploads_per_tick: 1,
            max_evictions_per_tick: 16,
            ..Default::default()
        });

        let obs = SectorObserver::new(1, Vec3::new(16.0, 0.0, 16.0), -Vec3::Z);
        let r1 = streamer.step(&[obs]);
        assert_eq!(r1.dispatched_jobs.len(), 2);
        assert!(r1.total_queued > 0);

        // Complete the first two dispatched jobs; GPU upload cap = 1 must upload only 1 this tick.
        let (c0, j0) = r1.dispatched_jobs[0];
        let (c1, j1) = r1.dispatched_jobs[1];
        assert_eq!(streamer.state(c0), SectorState::Generating);
        assert!(streamer.complete_generation(c0, j0).unwrap());
        assert!(streamer.complete_generation(c1, j1).unwrap());
        assert_eq!(
            streamer.state(c0),
            SectorState::Ready {
                gpu_uploaded: false
            }
        );

        let r2 = streamer.step(&[obs]);
        assert_eq!(r2.gpu_uploaded.len(), 1);
        assert_eq!(r2.total_ready_uploaded, 1);
        assert_eq!(r2.total_ready_pending_gpu, 1);

        // Teleport observer 10 km away:
        // - Queued sectors near origin must cancel immediately to Unloaded.
        // - Generating jobs near origin must be flagged cancelled_in_flight so complete_generation discards them.
        // - Ready sectors near origin must enter Evicting.
        let far_obs = SectorObserver::new(1, Vec3::new(10_000.0, 0.0, 10_000.0), -Vec3::Z);
        let r3 = streamer.step(&[far_obs]);
        assert!(!r3.cancelled_queued.is_empty());
        assert!(!r3.flagged_in_flight_cancel.is_empty());
        assert!(!r3.evicting.is_empty());

        // Completing a flagged in-flight job discards it back to Unloaded (returns Ok(false)).
        let (old_gen_coord, old_gen_job) = r2.dispatched_jobs[0];
        assert!(streamer.should_abort_job(old_gen_coord, old_gen_job));
        assert!(
            !streamer
                .complete_generation(old_gen_coord, old_gen_job)
                .unwrap()
        );
        assert_eq!(streamer.state(old_gen_coord), SectorState::Unloaded);

        // Draining evictions returns old Ready sectors to Unloaded.
        let drained = streamer.drain_evictions();
        assert!(!drained.is_empty());
        for c in drained {
            assert_eq!(streamer.state(c), SectorState::Unloaded);
        }
    }

    #[test]
    fn multi_observer_keeps_shared_and_distant_sectors_alive() {
        let mut streamer = SpiralSectorStreamer::new(SectorStreamerConfig {
            sector_size_meters: 32.0,
            load_radius_sectors: 1.5,
            evict_radius_sectors: 2.5,
            max_jobs_dispatched_per_tick: 16,
            max_gpu_uploads_per_tick: 16,
            ..Default::default()
        });

        let p1 = SectorObserver::new(1, Vec3::new(16.0, 0.0, 16.0), -Vec3::Z);
        let p2 = SectorObserver::new(2, Vec3::new(1_016.0, 0.0, 16.0), -Vec3::Z);

        let r1 = streamer.step(&[p1, p2]);
        assert!(
            r1.dispatched_jobs
                .iter()
                .any(|(c, _)| *c == SectorCoord::new(0, 0))
        );
        assert!(
            r1.dispatched_jobs
                .iter()
                .any(|(c, _)| *c == SectorCoord::new(31, 0))
        );

        for (c, j) in r1.dispatched_jobs {
            assert!(streamer.complete_generation(c, j).unwrap());
        }
        let r2 = streamer.step(&[p1, p2]);
        assert_eq!(
            streamer.state(SectorCoord::new(0, 0)),
            SectorState::Ready { gpu_uploaded: true }
        );
        assert_eq!(
            streamer.state(SectorCoord::new(31, 0)),
            SectorState::Ready { gpu_uploaded: true }
        );
        assert_eq!(r2.total_evicting, 0);

        // Drop p2: p2's sectors evict while p1's remain Ready.
        let r3 = streamer.step(&[p1]);
        assert!(!r3.evicting.is_empty());
        assert_eq!(
            streamer.state(SectorCoord::new(0, 0)),
            SectorState::Ready { gpu_uploaded: true }
        );
        assert_eq!(
            streamer.state(SectorCoord::new(31, 0)),
            SectorState::Evicting
        );
    }
}
